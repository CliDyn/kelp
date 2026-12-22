"""Exact merges of statistics stores.

Three kinds; each checks its inputs before anything is written and refuses
with a message that names the input and the field:

- ``shards``: the stores of the particle shards of one run.  Equal
  configuration (every section of the compatibility record; of the
  ``weights`` section the quantum and the units, and of a dynamic weight
  the property and ``max``), ``job``,
  ``realization``, clock and covered steps; disjoint particle ranges whose
  union is the expected full range (the stores' ``expected_particles``, a
  particle count, or the shard manifest ``shards_meta.npz``).
- ``legs``: consecutive legs of one particle set, ordered by their first
  step; every section of the compatibility record equal (the whole
  ``weights`` record: the same particles carry the same weights, or the
  weight is the same property).  Every
  input but the last is read through its complete generation that ends at
  the step before the next input's first step (a killed store
  and the store resumed from it are legs); a later original store must have
  been resumed from exactly that generation.
- ``jobs``: independent runs of one experiment (equal configuration except
  their time window and job key; of the ``weights`` section the quantum, the
  units and of a dynamic weight the property and ``max``) on a common step grid: whole-second
  ``t_g0`` and ``dt``, every job a whole number of steps after the first job
  in run order (the reference).  Every step ``g`` of a job becomes ``g +
  rebase`` on the reference's grid; rows and tables carry the job key, and
  each table row the last covered step of its own job.  A step column of a
  table gets the rebase where the rule its item class declares holds
  (``count``: where the table's ``count`` is > 0; ``nonneg``: where the value
  is >= 0, so a ``-1`` for "none" stays).

Before any arithmetic the merged result must fit the headroom scope, per
axis: the merged particles and the covered step span on the common grid
must not exceed the smallest ``headroom_scope`` of the inputs.

The output is a store of the same format with one generation, so the kinds
compose: ``legs`` (per shard and per job), then ``shards`` (per job), then
``jobs``.  Dense arrays are added on the union of their coordinate values
(cohorts by their cohort-table row, windows by key); event rows are written
in canonical order; the end-of-store tables follow each item's
``table_rule`` along the row dim its class declares (``table_row_dim``:
``particle`` for the set's table and one row per particle, else e.g.
``pending``), concatenated in the order of the inputs' particle ranges (jobs:
of their job keys).  Item attributes of a ``field_events`` item's pending
buffer combine by merge kind: ``legs`` keeps ``pending_now`` and
``pending_capacity_records`` from the last leg and the maximum
``pending_high_water`` across legs; ``shards`` and ``jobs`` sum
``pending_now`` (matching the merged pending table length) and
``pending_capacity_records`` and drop ``pending_high_water``.  A merged store's record keeps a list of coverages per item
(one per leg, or per job with its ``rebase``).  Its root attributes add
``merged_kind``, ``merged_from``, ``particle_ranges``,
``n_particles_total``, ``legs``, ``covered_span`` and ``jobs``; in a jobs
merge the ``covered_steps`` of each ``jobs`` entry are on that job's own
step grid, and the store has no single ``job``, ``particle_offset`` or
``particle_range``.  The compatibility record of a ``shards`` or ``jobs``
merge with weights carries the merged ``weights`` record
(``weights.merged_record``: the summed particles and ``sum_q``; for
``shards`` the digest of the inputs' ``(particle_offset, particle_count,
digest)``, for ``jobs`` none; of a dynamic weight the summed particles
alone); a ``legs`` merge keeps the reference's.

The command line is ``utils/concat_statistics.py``.
"""
from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import item_types as _registered_item_types  # noqa: F401  (registers the item types)
from . import store as _store
from .base import SET_TABLE, TABLE_STEP_RULES, DenseArray, StateArray, table_class
from .clock import StatsClock
from .records import SET_STEP_RULES
from . import pairs as _pairs
from .weights import merged_record, record_section

__all__ = ["KINDS", "JOB_TIME_KEYS", "concat_statistics", "fold_legs"]

#: The merge kinds.
KINDS = ("shards", "legs", "jobs")
#: The ``time`` keys of the ``run`` section that may differ between jobs.
JOB_TIME_KEYS = ("start_time_idx", "start_date", "n_steps", "end_time_idx", "duration_days",
                 "n_pulses", "pulse_interval", "release_dates")
#: The sections of the compatibility record (``weights``, ``pairs`` and
#: ``modules`` only when configured; a section missing in every input is equal).
_COMPAT_SECTIONS = ("run", "resolved", "data_stat", "statistics", "provenance", "weights",
                    "pairs", "modules")
#: The keys of the ``weights`` record a shards or jobs merge compares (the
#: particles, the sum and the digest differ between shards and jobs;
#: ``property`` and ``max`` are in the record of a dynamic weight only).
_WEIGHTS_COMPARED = ("quantum", "units", "property", "max")
#: The keys of the ``pairs`` record a shards or jobs merge compares (the
#: pair count and the digest differ between shards and jobs).
_PAIRS_COMPARED = ("max_cluster",)
#: The clock attributes of a store.
_CLOCK_KEYS = ("t_g0_hex", "dt", "direction", "time_units", "time_calendar")
#: The key columns of a cohort table, in their order.
_COHORT_KEYS = ("release_step", "release_bin", "release_depth", "release_label")
#: Root attributes a merge writes itself (an input's own are not carried over).
_MERGE_ATTRS = ("merged_kind", "merged_from", "particle_ranges", "n_particles_total", "legs",
                "covered_span", "jobs")
#: What the inputs of each kind are, for messages.
_WHAT = {"shards": "the shards of one run", "legs": "the legs of one particle set",
         "jobs": "the jobs of one experiment"}
_MISSING = object()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

class _Input:
    """One input store: its root attributes, its complete generations and
    the generation the merge reads (:meth:`use`)."""

    def __init__(self, path: str, kind: str) -> None:
        import zarr

        self.path = str(path)
        self.kind = kind
        if not os.path.isdir(self.path):
            raise _refusal(kind, f"the input {self.path} is not a statistics store (no such "
                                 "directory)")
        try:
            attrs = dict(zarr.open_group(self.path, mode="r").attrs)
        except Exception as exc:  # not a Zarr group
            raise _refusal(kind, f"the input {self.path} is not a statistics store "
                                 f"({type(exc).__name__}: {exc})") from None
        fmt = attrs.get("kelp_statistics_format")
        if fmt is None:
            raise _refusal(kind, f"the input {self.path} is not a statistics store (no "
                                 "kelp_statistics_format attribute)")
        if not _store.is_supported_format(fmt):
            raise _refusal(kind, f"the input {self.path}: {_store.format_refusal(fmt)}")
        self.format = int(fmt)
        if attrs.get("merged_kind") == "jobs":
            raise _refusal(kind, f"the input {self.path} is a jobs-merged store; a jobs merge "
                                 "is the last step (legs, then shards, then jobs); valid: merge "
                                 "the stores it was made from")
        self.attrs = attrs
        self.gens = _store.complete_generations(self.path)
        if not self.gens:
            raise _refusal(kind, f"the input {self.path} has no complete generation")
        self.gen: Optional[int] = None
        self.record: Optional[dict] = None

    def use(self, n: int) -> None:
        self.gen = int(n)
        self.record = _store.read_record(self.path, self.gen)

    def end_of(self, n: int) -> int:
        return int(_store.read_record(self.path, n)["covered_steps"][1])

    @property
    def uuid(self) -> Optional[str]:
        return self.attrs.get("store_uuid")

    @property
    def covered(self) -> Tuple[int, int]:
        g0, g1 = self.record["covered_steps"]
        return int(g0), int(g1)

    @property
    def first_step(self) -> int:
        return int(self.attrs["leg_first_step"])

    @property
    def particle_range(self) -> Tuple[int, int]:
        a, b = self.attrs["particle_range"]
        return int(a), int(b)

    @property
    def n_particles(self) -> int:
        return int(self.attrs["n_particles"])

    @property
    def job(self) -> int:
        return int(self.attrs["job"])

    @property
    def original(self) -> bool:
        """A store written by a run (not by a merge)."""
        return self.attrs.get("merged_kind") is None


class _Part:
    """An input in the output order, with its ``rebase`` (jobs) and job key."""

    def __init__(self, inp: _Input, rebase: int = 0, job: Optional[int] = None) -> None:
        self.inp = inp
        self.rebase = int(rebase)
        self.job = job


class _Plan:
    def __init__(self, kind: str, parts: List[_Part], ref: _Part,
                 expected: Optional[List[int]] = None) -> None:
        self.kind = kind
        self.parts = parts
        self.ref = ref
        self.expected = expected
        firsts = [p.inp.covered[0] + p.rebase for p in parts]
        lasts = [p.inp.covered[1] + p.rebase for p in parts]
        self.span = (min(firsts), max(lasts))


def _refusal(kind: str, text: str) -> ValueError:
    return ValueError(f"statistics merge (--kind {kind}): {text}")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _short(value: Any) -> str:
    text = "(missing)" if value is _MISSING else repr(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _difference(a: Any, b: Any, path: str) -> Tuple[str, Any, Any]:
    """The dotted path of the first difference of two JSON values (keys in
    sorted order, list entries by index when both lists have one length)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}"
            if k not in a or k not in b:
                return sub, a.get(k, _MISSING), b.get(k, _MISSING)
            if _canonical_json(a[k]) != _canonical_json(b[k]):
                return _difference(a[k], b[k], sub)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            if _canonical_json(x) != _canonical_json(y):
                return _difference(x, y, f"{path}[{i}]")
    return path, a, b


def _compat(inp: _Input, kind: str) -> Dict[str, Any]:
    """The compatibility record of an input as JSON values per section; a
    jobs merge leaves out the ``run.time`` keys of its time window and
    compares a set ``run.time.max_age_days`` only as set (each job may retire
    its particles at its own age; the expiry layout depends only on whether
    the key is set, so a job with it and one without it still differ), a
    shards or jobs merge keeps of the ``weights`` record only the quantum, the
    units and, of a dynamic weight, the property and ``max``, and of the ``pairs`` record only ``max_cluster`` (the pair
    count and the digest differ between shards and jobs)."""
    compat = inp.attrs.get("compat")
    if not isinstance(compat, dict):
        raise _refusal(kind, f"the input {inp.path} has no compatibility record (root "
                             "attribute compat)")
    out = {}
    for sec in _COMPAT_SECTIONS:
        entry = compat.get(sec)
        text = entry.get("text") if isinstance(entry, dict) else None
        value = None if text is None else json.loads(text)
        if kind == "jobs" and sec == "run" and isinstance(value, dict) \
                and isinstance(value.get("time"), dict):
            time_d = {k: v for k, v in value["time"].items() if k not in JOB_TIME_KEYS}
            if time_d.get("max_age_days") is not None:
                time_d["max_age_days"] = "set"
            value = dict(value, time=time_d)
        if kind in ("shards", "jobs") and sec == "weights" and isinstance(value, dict):
            value = {k: value.get(k) for k in _WEIGHTS_COMPARED}
        if kind in ("shards", "jobs") and sec == "pairs" and isinstance(value, dict):
            value = {k: value.get(k) for k in _PAIRS_COMPARED}
        out[sec] = value
    return out


def _check_equal(ins: Sequence[_Input], ref: _Input, kind: str, keys: Sequence[str]) -> None:
    """Every section of the compatibility record and the root attributes
    ``keys`` equal in all inputs."""
    mine = _compat(ref, kind)
    for inp in ins:
        if inp is ref:
            continue
        theirs = _compat(inp, kind)
        for sec in _COMPAT_SECTIONS:
            if _canonical_json(theirs[sec]) != _canonical_json(mine[sec]):
                path, va, vb = _difference(theirs[sec], mine[sec], sec)
                raise _refusal(kind, f"{inp.path} and {ref.path} differ in {path} "
                                     f"({_short(va)} and {_short(vb)}); {_WHAT[kind]} must "
                                     "agree on it")
        for key in keys:
            va, vb = inp.attrs.get(key, _MISSING), ref.attrs.get(key, _MISSING)
            if (va is _MISSING) != (vb is _MISSING) or (
                    va is not _MISSING and _canonical_json(va) != _canonical_json(vb)):
                raise _refusal(kind, f"{inp.path} and {ref.path} differ in {key} "
                                     f"({_short(va)} and {_short(vb)}); {_WHAT[kind]} must "
                                     "agree on it")


def _range_text(a: int, b: int) -> str:
    return f"[{int(a)}, {int(b)})"


# ---------------------------------------------------------------------------
# The plans: every check, before anything is written
# ---------------------------------------------------------------------------

def _plan_shards(ins: List[_Input], expected_particles: Optional[int],
                 manifest: Optional[str]) -> _Plan:
    kind = "shards"
    for inp in ins:
        inp.use(inp.gens[-1])
    order = sorted(ins, key=lambda i: i.particle_range)
    ref = order[0]
    _check_equal(order, ref, kind, ("job", "realization") + _CLOCK_KEYS)
    for inp in order[1:]:
        if inp.covered != ref.covered:
            raise _refusal(kind, f"{inp.path} covers the steps {list(inp.covered)}, {ref.path} "
                                 f"the steps {list(ref.covered)}; the shards of a merge must "
                                 "cover the same steps.  A killed store and the store resumed "
                                 "from it are legs of one shard: merge the legs of each shard "
                                 "first (--kind legs), then the shards")
    for a, b in zip(order, order[1:]):
        if b.particle_range[0] < a.particle_range[1]:
            raise _refusal(kind, f"the particle ranges {_range_text(*a.particle_range)} of "
                                 f"{a.path} and {_range_text(*b.particle_range)} of {b.path} "
                                 "overlap; valid: shards of disjoint particle ranges")
    sources: List[Tuple[str, Tuple[int, int]]] = []
    for inp in order:
        e = inp.attrs.get("expected_particles")
        if e is not None:
            sources.append((f"expected_particles of {inp.path}", (int(e[0]), int(e[1]))))
    if expected_particles is not None:
        first = order[0].particle_range[0]
        sources.append(("--expected-particles", (first, first + int(expected_particles))))
    if manifest is not None:
        with np.load(str(manifest)) as m:
            first, n_total = int(m["first_offset"]), int(m["n_total"])
        sources.append((f"--manifest {manifest}", (first, first + n_total)))
    if not sources:
        raise _refusal(kind, "no expected particle range: the stores carry none; valid: "
                             "--expected-particles N (expected_particles=N) or --manifest "
                             "shards_meta.npz")
    if len({r for _, r in sources}) > 1:
        listed = "; ".join(f"{name}: {_range_text(*r)}" for name, r in sources)
        raise _refusal(kind, f"the expected particle ranges disagree ({listed}); valid: the "
                             "count and manifest of this run")
    lo, hi = sources[0][1]
    missing, cur = [], lo
    for inp in order:
        a, b = inp.particle_range
        if a < lo or b > hi:
            raise _refusal(kind, f"the particles {_range_text(a, b)} of {inp.path} lie outside "
                                 f"the expected particles {_range_text(lo, hi)}")
        if a > cur:
            missing.append((cur, a))
        cur = max(cur, b)
    if cur < hi:
        missing.append((cur, hi))
    if missing:
        raise _refusal(kind, f"the shards do not cover the expected particles "
                             f"{_range_text(lo, hi)}: missing "
                             f"{', '.join(_range_text(a, b) for a, b in missing)}; valid: "
                             "every shard of the run")
    parts = [_Part(inp) for inp in order]
    return _Plan(kind, parts, parts[0], expected=[lo, hi])


def _refuse_same_start(order: List[_Input], step: int) -> None:
    kind = "legs"
    group = [i for i in order if i.first_step == step]
    named = {(i.attrs.get("resumed_from") or {}).get("store_uuid")
             for i in order if i.first_step > step and i.original}
    keep = [i for i in group if i.uuid in named]
    drop = [i for i in group if i.uuid not in named]
    advice = (f"drop {', '.join(i.path for i in drop)}" if len(keep) == 1
              else "drop all but one of them")
    raise _refusal(kind, f"the inputs {', '.join(i.path for i in group)} all start at step "
                         f"{step}, so all but one of them are superseded (a leg run again "
                         f"from the same restart); {advice}")


def _plan_legs(ins: List[_Input]) -> _Plan:
    kind = "legs"
    _check_equal(ins, ins[0], kind, ("job", "realization", "particle_range") + _CLOCK_KEYS)
    order = sorted(ins, key=lambda i: i.first_step)
    for a, b in zip(order, order[1:]):
        if a.first_step == b.first_step:
            _refuse_same_start(order, a.first_step)
    for a, b in zip(order, order[1:]):
        need = b.first_step - 1
        ends = {n: a.end_of(n) for n in a.gens}
        hit = [n for n, e in ends.items() if e == need]
        if hit:
            a.use(max(hit))
            continue
        listed = sorted(set(ends.values()))
        if max(listed) < need:
            raise _refusal(kind, f"{a.path} covers the steps through {max(listed)} and "
                                 f"{b.path} starts at step {b.first_step}: the steps "
                                 f"{max(listed) + 1} to {need} are in no input (a gap); valid: "
                                 "every leg of the chain")
        if min(listed) > need:
            raise _refusal(kind, f"every complete generation of {a.path} ends after step "
                                 f"{need} (they end at {listed}), and {b.path} starts at step "
                                 f"{b.first_step}: the legs overlap; valid: the legs of one "
                                 "chain, each resumed from the one before")
        raise _refusal(kind, f"no complete generation of {a.path} ends at step {need}, the "
                             f"step before {b.path} starts (they end at {listed}); valid: the "
                             "legs of one chain, each resumed from the one before")
    order[-1].use(order[-1].gens[-1])
    for a, b in zip(order, order[1:]):
        if not (a.original and b.original):
            continue
        rf = b.attrs.get("resumed_from")
        rf = rf if isinstance(rf, dict) else {}
        if rf.get("store_uuid") != a.uuid or rf.get("generation") != a.gen:
            raise _refusal(kind, f"{b.path} was resumed from store {rf.get('store_uuid')} "
                                 f"generation {rf.get('generation')}, not from {a.path} "
                                 f"(store_uuid {a.uuid}, generation {a.gen}, which ends at step "
                                 f"{a.covered[1]}); valid: the legs of one chain")
    parts = [_Part(inp) for inp in order]
    return _Plan(kind, parts, parts[0])


def _coverages(record: dict, item: str) -> List[dict]:
    cov = record["coverage"][item]
    return [dict(c) for c in (cov if isinstance(cov, list) else [cov])]


def _item_attrs(inp: _Input) -> Dict[str, dict]:
    import zarr

    grp = zarr.open_group(inp.path, mode="r")[_store._gen_name(inp.gen)]
    if "dense" not in grp:
        return {}
    return {item: dict(g.attrs) for item, g in grp["dense"].groups()}


def _plan_jobs(ins: List[_Input]) -> _Plan:
    kind = "jobs"
    for inp in ins:
        inp.use(inp.gens[-1])
    _check_equal(ins, ins[0], kind,
                 ("realization", "dt", "direction", "time_units", "time_calendar"))
    seen: Dict[int, _Input] = {}
    for inp in ins:
        if inp.job in seen:
            raise _refusal(kind, f"{seen[inp.job].path} and {inp.path} have the same job key "
                                 f"{inp.job}; the jobs of a merge need distinct statistics.job "
                                 "keys (the stores of one job are merged first: --kind legs, "
                                 "then --kind shards)")
        seen[inp.job] = inp
    for inp in ins:
        if not inp.attrs.get("time_units") or not inp.attrs.get("time_calendar"):
            raise _refusal(kind, f"{inp.path} has no calendar time axis; a jobs merge places "
                                 "the jobs on one time axis and needs a calendar epoch "
                                 "('seconds since' units and a calendar) in every job")
    clocks = {id(inp): StatsClock.from_attrs(inp.attrs) for inp in ins}
    for inp in ins:
        c = clocks[id(inp)]
        if not c.integer_valued:
            raise _refusal(kind, f"{inp.path}: t_g0 = {c.t_g0!r} s and dt = {c.dt!r} s must "
                                 "both be whole seconds; a jobs merge computes the common step "
                                 "grid exactly in integers")
    direction = clocks[id(ins[0])].direction
    ref = min(ins, key=lambda i: (direction * int(clocks[id(i)].t_g0), i.job))
    t_ref = int(clocks[id(ref)].t_g0)
    step = int(clocks[id(ref)].dt) * direction
    rebase: Dict[int, int] = {}
    for inp in ins:
        delta = int(clocks[id(inp)].t_g0) - t_ref
        q, r = divmod(delta, step)
        if r != 0 or q < 0:
            raise _refusal(kind, f"{inp.path}: t_g0 = {clocks[id(inp)].t_g0!r} s lies {delta} s "
                                 f"from the reference job's t_g0 = {float(t_ref)!r} s "
                                 f"({ref.path}), which is not a whole, non-negative number of "
                                 f"steps of dt = {clocks[id(ref)].dt!r} s in the run direction; "
                                 "valid: jobs on one step grid")
        rebase[id(inp)] = q
    order = sorted(ins, key=lambda i: i.job)
    in_run_order = sorted(ins, key=lambda i: (rebase[id(i)], i.job))
    for item in ref.record["coverage"]:
        ref_cov = _coverages(ref.record, item)[0]
        n = int(ref_cov.get("every_steps", 1))
        if n > 1:
            for inp in in_run_order:
                pj = int(_coverages(inp.record, item)[0]["phase"])
                want = (int(ref_cov["phase"]) + direction * rebase[id(inp)]) % n
                if pj != want:
                    raise _refusal(kind, f"item {item!r}: {inp.path} samples every {n} steps "
                                         f"with phase {pj}; the reference job's phase "
                                         f"{int(ref_cov['phase'])} moved by its rebase "
                                         f"{rebase[id(inp)]} gives {want}: the sampling grids "
                                         "differ; valid: one every_steps_origin")
        cuts = []
        for inp in in_run_order:
            lc = _coverages(inp.record, item)[0].get("last_counted_g")
            cuts.append(None if lc is None else int(lc) + rebase[id(inp)])
        if any(c is not None for c in cuts) and len(set(cuts)) > 1:
            listed = ", ".join(f"job {inp.job} ({inp.path}): {c}"
                               for inp, c in zip(in_run_order, cuts))
            raise _refusal(kind, f"item {item!r}: the follow-up cutoffs on the common step grid "
                                 f"(last_counted_g + rebase) differ: {listed}; jobs with "
                                 "different planned ends would count steps the combined run "
                                 "excludes; valid: jobs whose planned ends coincide on the "
                                 "common grid")
    attrs_ref = _item_attrs(ref)
    for inp in in_run_order:
        attrs = _item_attrs(inp)
        for item, a in attrs_ref.items():
            wd, wdj = a.get("window_definition"), attrs.get(item, {}).get("window_definition")
            if not wd or wd.get("kind") != "fixed":
                continue
            if wdj is None or float(wdj["origin"]).hex() != float(wd["origin"]).hex():
                raise _refusal(kind, f"item {item!r}: the fixed windows {wd['name']!r} of "
                                     f"{inp.path} start from origin "
                                     f"{None if wdj is None else wdj['origin']!r} s, those of "
                                     f"the reference job from {wd['origin']!r} s; jobs need "
                                     f"equal window origins (statistics.windows.{wd['name']}."
                                     "origin)")
    cohorts = (_compat(ref, kind)["statistics"] or {}).get("cohorts") or {}
    rt = cohorts.get("release_time")
    if "release_time" in (cohorts.get("by") or []) and isinstance(rt, dict) \
            and rt.get("bins_days") is not None and rt.get("origin") is None:
        for inp in ins:
            if int(clocks[id(inp)].t_g0) != t_ref:
                raise _refusal(kind, f"{inp.path}: statistics.cohorts.release_time has bins "
                                     "without an origin, which start at each job's own t_g0; "
                                     "jobs with different t_g0 need equal bin origins; valid: "
                                     "statistics.cohorts.release_time.origin")
    parts = [_Part(inp, rebase[id(inp)], inp.job) for inp in order]
    return _Plan(kind, parts, next(p for p in parts if p.inp is ref))


def _check_headroom(plan: _Plan) -> None:
    kind = plan.kind
    scope_p = min(int(p.inp.attrs["headroom_scope"][0]) for p in plan.parts)
    scope_s = min(int(p.inp.attrs["headroom_scope"][1]) for p in plan.parts)
    if kind == "legs":
        particles = plan.ref.inp.n_particles
    else:
        particles = sum(p.inp.n_particles for p in plan.parts)
    steps = plan.span[1] - plan.span[0] + 1
    advice = ("valid: declare the merged scope, statistics.headroom: {particles: P, steps: S}, "
              "in every run of the merge")
    if particles > scope_p:
        raise _refusal(kind, f"headroom: particles: the merged store holds {particles} "
                             f"particles, more than the {scope_p} particles of the headroom "
                             f"scope (the smallest of the inputs); {advice}")
    if steps > scope_s:
        raise _refusal(kind, f"headroom: steps: the merged store covers {steps} steps on the "
                             f"common grid, more than the {scope_s} steps of the headroom scope "
                             f"(the smallest of the inputs); {advice}")


# ---------------------------------------------------------------------------
# The arithmetic
# ---------------------------------------------------------------------------

def _generation_meta(inp: _Input) -> Dict[str, Any]:
    """The coordinates, dense dims and shapes, item attributes and cohort
    table of the generation an input is read through (no dense data)."""
    import zarr

    grp = zarr.open_group(inp.path, mode="r")[_store._gen_name(inp.gen)]
    out: Dict[str, Any] = {"items": {}, "cohort": {}}
    if "dense" in grp:
        for item, g in grp["dense"].groups():
            coords, arrays = {}, {}
            for name, arr in g.arrays():
                dims = _store._dim_names(arr)
                if arr.attrs.get("kelp_role") == "coordinate":
                    coords[name] = (_store._read_array(arr), dims)
                else:
                    arrays[name] = (dims, tuple(arr.shape))
            out["items"][item] = {"attrs": dict(g.attrs), "coords": coords, "arrays": arrays}
    if "tables" in grp and "_set" in grp["tables"]:
        for name, arr in grp["tables"]["_set"].arrays():
            if _store._dim_names(arr) == ("cohort",):
                out["cohort"][name] = _store._read_array(arr)
    return out


def _cohort_union(plan: _Plan, metas: List[Dict[str, Any]], clock: StatsClock):
    """The merged cohort table (the sorted union of the inputs' rows; in a
    jobs merge ``release_step + rebase``) and, per input, the map from its
    cohort index to the merged one."""
    ref_tab = metas[plan.parts.index(plan.ref)]["cohort"]
    if not ref_tab:
        return None, [None] * len(plan.parts)
    keys = [k for k in _COHORT_KEYS if k in ref_tab]
    unknown = sorted(set(ref_tab) - set(keys) - {"release_time"})
    if unknown:
        raise _refusal(plan.kind, f"the cohort table of {plan.ref.inp.path} has the columns "
                                  f"{unknown}, which this version does not merge")
    rows_per: List[List[tuple]] = []
    for p, meta in zip(plan.parts, metas):
        cols = []
        for k in keys:
            c = np.asarray(meta["cohort"][k])
            if k == "release_step" and p.rebase:
                c = c + np.int64(p.rebase)
            cols.append(c.tolist())
        rows_per.append(list(zip(*cols)) if cols else [])
    union = sorted(set().union(*rows_per))
    at = {r: i for i, r in enumerate(union)}
    maps = [np.array([at[r] for r in rows], dtype=np.int64) for rows in rows_per]
    table: Dict[str, np.ndarray] = {}
    for j, k in enumerate(keys):
        table[k] = np.array([r[j] for r in union], dtype=np.asarray(ref_tab[k]).dtype)
    if "release_step" in table:
        table["release_time"] = clock.t_g0 + (table["release_step"] * clock.direction) * clock.dt
    return table, maps


def _dense_layout(plan: _Plan, metas: List[Dict[str, Any]], cohort_table, cohort_maps):
    """Per item: the merged coordinates, their dims, the merged shape of
    every dense array and, per input, the index of each of its entries on
    the merged axes (``None``: the same axis)."""
    kind = plan.kind
    ref_meta = metas[plan.parts.index(plan.ref)]
    layout: Dict[str, Dict[str, Any]] = {}
    for item, rm in ref_meta["items"].items():
        coords: Dict[str, np.ndarray] = {}
        cdims: Dict[str, str] = {}
        dim_size: Dict[str, int] = {}
        index: List[Dict[str, Optional[np.ndarray]]] = [dict() for _ in plan.parts]
        by_dim: Dict[str, List[str]] = {}
        for name, (_a, dims) in rm["coords"].items():
            by_dim.setdefault(dims[0], []).append(name)
            cdims[name] = dims[0]
        all_dims = set(by_dim)
        for _name, (dims, _shape) in rm["arrays"].items():
            all_dims |= set(dims)
        for dim in sorted(all_dims):
            if dim == "cohort" and cohort_table is not None:
                for name in by_dim.get(dim, []):
                    coords[name] = cohort_table[name]
                dim_size[dim] = len(next(iter(cohort_table.values())))
                for k, m in enumerate(cohort_maps):
                    index[k][dim] = m
            elif dim == "window" and "window" in by_dim.get(dim, []):
                keys_per = [np.asarray(m["items"][item]["coords"]["window"][0], dtype=np.int64)
                            for m in metas]
                union = np.unique(np.concatenate(keys_per))
                dim_size[dim] = int(union.size)
                for k, kp in enumerate(keys_per):
                    index[k][dim] = np.searchsorted(union, kp)
                for name in by_dim[dim]:
                    if name == "window":
                        coords[name] = union
                        continue
                    ref_vals = np.asarray(rm["coords"][name][0])
                    vals = np.zeros(union.size, dtype=ref_vals.dtype)
                    filled = np.zeros(union.size, dtype=bool)
                    for k, m in enumerate(metas):
                        v = np.asarray(m["items"][item]["coords"][name][0])
                        idx = index[k][dim]
                        seen = filled[idx]
                        if not np.array_equal(vals[idx][seen], v[seen]):
                            raise _refusal(kind, f"item {item!r}: the window coordinate {name} "
                                                 f"of {plan.parts[k].inp.path} differs from "
                                                 "another input's for the same window key")
                        vals[idx], filled[idx] = v, True
                    coords[name] = vals
            else:
                sizes = set()
                for k, m in enumerate(metas):
                    im = m["items"][item]
                    for name in by_dim.get(dim, []):
                        a, b = np.asarray(im["coords"][name][0]), np.asarray(rm["coords"][name][0])
                        if a.dtype != b.dtype or not np.array_equal(a, b):
                            raise _refusal(kind, f"item {item!r}: the coordinate {name} of "
                                                 f"{plan.parts[k].inp.path} differs from "
                                                 f"{plan.ref.inp.path}'s")
                    for _n, (dims, shape) in im["arrays"].items():
                        if dim in dims:
                            sizes.add(shape[dims.index(dim)])
                    for name in by_dim.get(dim, []):
                        sizes.add(np.asarray(im["coords"][name][0]).shape[0])
                    index[k][dim] = None
                if len(sizes) > 1:
                    raise _refusal(kind, f"item {item!r}: the dim {dim} has the sizes "
                                         f"{sorted(sizes)} in the inputs")
                dim_size[dim] = sizes.pop()
                for name in by_dim.get(dim, []):
                    coords[name] = rm["coords"][name][0]
        shapes = {name: (dims, tuple(dim_size[d] for d in dims))
                  for name, (dims, _shape) in rm["arrays"].items()}
        attrs = _merge_item_attrs(kind, rm["attrs"], [m["items"][item]["attrs"] for m in metas])
        layout[item] = {"coords": coords, "coord_dims": cdims, "shapes": shapes,
                        "index": index, "attrs": attrs}
    return layout


def _merge_item_attrs(kind: str, ref_attrs: Dict[str, Any],
                      part_attrs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine per-item group attributes across merged parts.

    Most attributes are identical across inputs and come from ``ref_attrs``.
    When an item carries pending-buffer telemetry (``pending_now``):

    - ``legs``: ``pending_now`` and ``pending_capacity_records`` come from the
      last leg (matching the merged pending table and any capacity raised on
      resume), and ``pending_high_water`` is the maximum across legs.
    - ``shards`` / ``jobs``: ``pending_now`` and ``pending_capacity_records``
      are summed across parts (so ``pending_now`` equals the merged pending
      table length), and ``pending_high_water`` is dropped because per-part
      peaks occur at different steps.
    """
    attrs = dict(ref_attrs)
    if "pending_now" not in attrs:
        return attrs
    if kind == "legs":
        last = part_attrs[-1]
        attrs["pending_now"] = int(last["pending_now"])
        if "pending_capacity_records" in last:
            attrs["pending_capacity_records"] = int(last["pending_capacity_records"])
        if all("pending_high_water" in a for a in part_attrs):
            attrs["pending_high_water"] = max(int(a["pending_high_water"]) for a in part_attrs)
        else:
            attrs.pop("pending_high_water", None)
    else:
        attrs["pending_now"] = sum(int(a["pending_now"]) for a in part_attrs)
        if all("pending_capacity_records" in a for a in part_attrs):
            attrs["pending_capacity_records"] = sum(
                int(a["pending_capacity_records"]) for a in part_attrs
            )
        attrs.pop("pending_high_water", None)
    return attrs


def _item_types(inp: _Input) -> Dict[str, str]:
    cfg = json.loads(inp.attrs["statistics_config"])
    return {str(it["name"]): str(it["type"]) for it in cfg.get("items", [])}


def _rebased(a: np.ndarray, rule: str, rebase: int, table: dict, name: str,
             group: str) -> np.ndarray:
    """The step column ``a`` of a table plus ``rebase`` where its rule holds:
    ``count``, where the table's ``count`` is > 0; ``nonneg``, where the value
    is >= 0.  The ``count`` rule needs a ``count`` array of the column's
    shape, checked also when ``rebase`` is 0.  Non-integer columns are never
    step columns and are returned unchanged."""
    if not np.issubdtype(a.dtype, np.integer):
        return a
    if rule == "count":
        count = table.get("count")
        if count is None:
            raise ValueError(f"statistics merge: the step column {name!r} of the table "
                             f"{group!r} is rebased where the table's count is > 0, but the "
                             "table has no count array")
        has = np.asarray(count[0]) > 0
        if has.shape != a.shape:
            raise ValueError(f"statistics merge: the step column {name!r} of the table "
                             f"{group!r} has the shape {a.shape}, the table's count "
                             f"{has.shape}; the rule count needs the same shape")
    else:
        has = a >= 0
    if not rebase:
        return a
    return np.where(has, a + np.asarray(rebase, dtype=a.dtype), a)


def _merge_tables(plan: _Plan, tables: Dict[int, dict], cohort_table, cohort_maps,
                  types: Dict[str, str]) -> Dict[str, Dict[str, StateArray]]:
    """The merged end-of-store tables.

    Per table group, the item class (``_set``: the base class) declares the
    rule of the merge kind, the row dim and the step rules.  Under
    ``concat`` every array with the row dim is concatenated along it in the
    order of the parts (shards by particle range, jobs by job key); under
    ``last`` it comes from the last part.  In a jobs merge each step column
    gets the part's rebase where its rule holds, and the group gains ``job``
    and ``last_covered_step`` along the row dim.  Arrays without the row dim
    come from the last part (``_set``'s cohort table: the merged one).
    """
    kind = plan.kind
    base = len(plan.parts) - 1 if kind == "legs" else plan.parts.index(plan.ref)
    groups = set().union(*(tables[k] for k in tables))
    for k in sorted(tables):
        missing = sorted(groups - set(tables[k]))
        if missing:
            p = plan.parts[k]
            raise _refusal(kind, f"generation {p.inp.gen} of {p.inp.path} has no table "
                                 f"{missing[0]!r}, which other inputs have; every input "
                                 "must have the same tables (an empty table: zero-length "
                                 "arrays)")
    out: Dict[str, Dict[str, StateArray]] = {}
    for group, ref_arrays in tables[base].items():
        cls = table_class(group, types.get(group), context="statistics merge")
        rule = cls.table_rule[kind]
        if rule == "last":
            srcs = [len(plan.parts) - 1]
        elif rule == "concat":
            srcs = list(range(len(plan.parts)))
        else:
            raise ValueError(f"statistics merge: table rule {rule!r} of {group!r}; valid: "
                             "concat, last")
        row_dim = str(cls.table_row_dim)
        arrays: Dict[str, StateArray] = {}
        rows_per: Optional[List[int]] = None
        for name, (_a, dims) in ref_arrays.items():
            dims = tuple(dims)
            if row_dim in dims:
                step_rule = (SET_STEP_RULES.get(name) if group == SET_TABLE
                             else cls.table_step_rule(name))
                if step_rule is not None and step_rule not in TABLE_STEP_RULES:
                    raise ValueError(
                        f"statistics merge: the step column {name!r} of the table {group!r} has "
                        f"the rule {step_rule!r}; valid: {', '.join(TABLE_STEP_RULES)}")
                ax = dims.index(row_dim)
                pieces, sizes = [], []
                for k in srcs:
                    p = plan.parts[k]
                    t = tables[k][group]
                    a = np.asarray(t[name][0])
                    if group == SET_TABLE and name == "cohort" and cohort_maps[k] is not None:
                        mapped = np.full(a.shape, -1, dtype=a.dtype)
                        has = a >= 0
                        mapped[has] = cohort_maps[k][a[has]]
                        a = mapped
                    if kind == "jobs" and step_rule is not None and np.issubdtype(a.dtype, np.integer):
                        a = _rebased(a, step_rule, p.rebase, t, name, group)
                    pieces.append(a)
                    sizes.append(a.shape[ax])
                arrays[name] = StateArray(np.concatenate(pieces, axis=ax), dims)
                rows_per = sizes
            elif group == SET_TABLE and dims == ("cohort",) and cohort_table is not None:
                arrays[name] = StateArray(cohort_table[name], dims)
            else:
                arrays[name] = StateArray(np.asarray(tables[srcs[-1]][group][name][0]), dims)
        if kind == "jobs" and rows_per is not None:
            ps = [plan.parts[k] for k in srcs]
            arrays["job"] = StateArray(np.concatenate(
                [np.full(n, p.job, dtype=np.int64) for p, n in zip(ps, rows_per)]), (row_dim,))
            arrays["last_covered_step"] = StateArray(np.concatenate(
                [np.full(n, p.inp.covered[1] + p.rebase, dtype=np.int64)
                 for p, n in zip(ps, rows_per)]), (row_dim,))
        out[group] = arrays
    return out


def _part_dirs(p: _Part, sid: str, kind: str) -> List[Tuple[str, int, str]]:
    entries = p.inp.record.get("rows", {}).get(sid)
    if entries is None:
        raise _refusal(kind, f"generation {p.inp.gen} of {p.inp.path} has no rows of stream "
                               f"{sid!r}")
    base = os.path.join(p.inp.path, "rows", sid)
    return [(os.path.join(base, str(e[0])), int(e[1]),
             f"statistics store {p.inp.path}: part {sid}/{e[0]}") for e in entries]


def _write_rows(plan: _Plan, out_store, chunk_rows: int) -> None:
    """The rows of every stream, in canonical order (jobs: job by job, in
    ascending key, one job per part, every step column on the common grid:
    ``+ rebase`` where the value is >= 0, so a ``-1`` stays ``-1``), read in
    particle ranges of about ``chunk_rows`` rows (the output parts do not
    depend on it)."""
    for sid, info in plan.ref.inp.record.get("streams", {}).items():
        columns = [(c, np.dtype(dt)) for c, dt in info["columns"]]
        subkey = info["subkey"]
        for p in plan.parts:
            other = p.inp.record.get("streams", {}).get(sid)
            if other != info:
                raise _refusal(plan.kind, f"the rows of stream {sid!r} of {p.inp.path} have "
                                          f"the layout {other}, those of {plan.ref.inp.path} "
                                          f"{info}")
        step_columns = tuple(info.get("step_columns", ("g",)))
        stream = out_store.stream(info.get("item", sid), dict(columns), subkey,
                                  name=info.get("stream"), step_columns=step_columns)
        groups = ([[p] for p in plan.parts] if plan.kind == "jobs" else [plan.parts])
        for group in groups:
            if plan.kind == "jobs":
                stream.set_job(group[0].job)
            dirs = [d for p in group for d in _part_dirs(p, sid, plan.kind)]
            rebase = np.int64(group[0].rebase if plan.kind == "jobs" else 0)
            for block in _store.merge_sorted_parts(dirs, columns, subkey,
                                                   chunk_rows=chunk_rows):
                if rebase:
                    for c in step_columns:
                        v = block[c]
                        block[c] = np.where(v >= 0, v + rebase, v)
                stream.append(block)


def _root_attrs(plan: _Plan) -> Dict[str, Any]:
    kind, ref, parts = plan.kind, plan.ref.inp, plan.parts
    attrs = {k: v for k, v in ref.attrs.items()
             if k not in ("store_uuid", "kelp_statistics_format") and k not in _MERGE_ATTRS}
    scope = [min(int(p.inp.attrs["headroom_scope"][0]) for p in parts),
             min(int(p.inp.attrs["headroom_scope"][1]) for p in parts)]

    def ranges(inp: _Input) -> List[List[int]]:
        r = inp.attrs.get("particle_ranges")
        return [list(x) for x in r] if r is not None else [list(inp.particle_range)]

    def legs(p: _Part) -> List[List[int]]:
        own = p.inp.attrs.get("legs") if not p.inp.original else None
        own = [list(x) for x in own] if own is not None else [list(p.inp.covered)]
        return [[int(a) + p.rebase, int(b) + p.rebase] for a, b in own]

    total = (ref.n_particles if kind == "legs"
             else sum(p.inp.n_particles for p in parts))
    if kind == "shards":
        # a shard's release fingerprint covers its own particles only, never the job's
        attrs.pop("resumed_from", None)
        attrs.pop("release_fingerprint", None)
        lo, hi = parts[0].inp.particle_range[0], parts[-1].inp.particle_range[1]
        attrs.update(particle_offset=lo, n_particles=total, particle_range=[lo, hi],
                     expected_particles=list(plan.expected))
        particle_ranges = [r for p in parts for r in ranges(p.inp)]
        leg_list = legs(plan.ref)
    elif kind == "legs":
        particle_ranges = ranges(ref)
        leg_list = [x for p in parts for x in legs(p)]
    else:
        for key in ("resumed_from", "job", "particle_offset", "particle_range",
                    "expected_particles", "release_fingerprint"):
            attrs.pop(key, None)
        attrs.update(n_particles=total,
                     planned_steps=max(int(p.inp.attrs["planned_steps"]) + p.rebase
                                       for p in parts))
        particle_ranges = [r for p in parts for r in ranges(p.inp)]
        leg_list = [x for p in parts for x in legs(p)]
    attrs.update(leg_first_step=int(plan.span[0]), headroom_scope=scope)

    def _job_entry(job_id: int, inp_attrs: Dict[str, Any], rebase: int,
                   p_ranges: List[List[int]], covered: List[int]) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "job": job_id,
            "t_g0_hex": inp_attrs["t_g0_hex"],
            "rebase": rebase,
            "particle_ranges": p_ranges,
            "covered_steps": covered,
        }
        rfp = inp_attrs.get("release_fingerprint")
        if rfp is not None:
            entry["release_fingerprint"] = str(rfp)
        return entry

    if kind == "jobs":
        job_list = [_job_entry(p.job, p.inp.attrs, p.rebase, ranges(p.inp), list(p.inp.covered))
                    for p in parts]
    else:
        ref_attrs = (ref.attrs if kind == "legs" else
                     {k: v for k, v in ref.attrs.items() if k != "release_fingerprint"})
        job_list = [_job_entry(ref.job, ref_attrs, 0, particle_ranges, list(plan.span))]
    attrs.update(merged_kind=kind, merged_from=[p.inp.uuid for p in parts],
                 particle_ranges=particle_ranges, n_particles_total=total, legs=leg_list,
                 covered_span=[int(plan.span[0]), int(plan.span[1])], jobs=job_list)
    weights = (attrs.get("compat") or {}).get("weights")
    pairs_sec = (attrs.get("compat") or {}).get("pairs")
    if kind != "legs" and (weights is not None or pairs_sec is not None):
        compat = dict(attrs["compat"])
        if weights is not None:
            compat["weights"] = record_section(merged_record(kind, [
                (p.inp.particle_range[0] if kind == "shards" else 0, p.inp.n_particles,
                 json.loads(p.inp.attrs["compat"]["weights"]["text"])) for p in parts]))
        if pairs_sec is not None:
            compat["pairs"] = record_section(_pairs.merged_record(kind, [
                (p.inp.particle_range[0] if kind == "shards" else 0, p.inp.n_particles,
                 json.loads(p.inp.attrs["compat"]["pairs"]["text"])) for p in parts]))
        attrs["compat"] = compat
    return attrs


def _coverage(plan: _Plan) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for item in plan.ref.inp.record["coverage"]:
        if plan.kind == "shards":
            out[item] = _coverages(plan.ref.inp.record, item)
            continue
        covs = []
        for p in plan.parts:
            for c in _coverages(p.inp.record, item):
                c["rebase"] = int(c.get("rebase", 0)) + p.rebase
                covs.append(c)
        out[item] = covs
    return out


def _accumulate(layout: Dict[str, Dict[str, Any]], parts_dense) -> Dict[str, Dict[str, np.ndarray]]:
    """The int64 sums of the parts' dense arrays on the merged axes.

    ``parts_dense`` yields ``(k, dense)``: the index of the part among the merged inputs
    and its dense arrays ``{item: {name: (array, dims)}}`` (consumed one part
    at a time).  Each array is added at the index of its entries on the
    merged axes (``layout[item]["index"][k]``; ``None``: the same axis).
    """
    dense = {item: {name: np.zeros(shape, dtype=np.int64)
                    for name, (_dims, shape) in lay["shapes"].items()}
             for item, lay in layout.items()}
    for k, part in parts_dense:
        for item, arrays in part.items():
            lay = layout[item]
            for name, (a, dims) in arrays.items():
                a = np.asarray(a)
                target = dense[item][name]
                if a.ndim == 0:
                    target += a
                    continue
                ix = [lay["index"][k][d] if lay["index"][k].get(d) is not None
                      else np.arange(a.shape[ax]) for ax, d in enumerate(dims)]
                target[np.ix_(*ix)] += a
    return dense


class _FoldInput:
    """A generation in memory as one input of a two-part legs fold (only the
    label in messages; no store is read through it)."""

    def __init__(self, label: str) -> None:
        self.path = label
        self.covered = (0, -1)
        self.gen = None


def _fold_meta(part: Dict[str, Any]) -> Dict[str, Any]:
    """:func:`_generation_meta` of a generation given as arrays: the
    coordinates, dense dims and shapes, item attributes and the cohort table
    (``part["cohort"]``, else the arrays of ``tables["_set"]`` along the dim
    ``cohort``)."""
    items: Dict[str, Any] = {}
    item_attrs = part.get("item_attrs") or {}
    names = sorted(set(part.get("dense") or {}) | set(part.get("coords") or {}))
    for item in names:
        coords = {name: (np.asarray(a), tuple(dims))
                  for name, (a, dims) in (part.get("coords") or {}).get(item, {}).items()}
        arrays = {name: (tuple(dims), tuple(np.shape(a)))
                  for name, (a, dims) in (part.get("dense") or {}).get(item, {}).items()}
        items[item] = {"attrs": dict(item_attrs.get(item, {})), "coords": coords,
                       "arrays": arrays}
    if "cohort" in part:
        cohort = {k: np.asarray(v) for k, v in (part["cohort"] or {}).items()}
    else:
        cohort = {name: np.asarray(a) for name, (a, dims)
                  in ((part.get("tables") or {}).get(SET_TABLE) or {}).items()
                  if tuple(dims) == ("cohort",)}
    return {"items": items, "cohort": cohort}


def _identity_index(index: Dict[str, Optional[np.ndarray]], dims: Sequence[str],
                    shape: Sequence[int]) -> bool:
    """Whether the entries of an array of ``dims`` and ``shape`` sit at the
    same index on every merged axis (``index[d]`` is ``None`` or ``0 .. n-1``)."""
    for d, n in zip(dims, shape):
        ix = index.get(d)
        if ix is not None and not np.array_equal(ix, np.arange(int(n))):
            return False
    return True


def _range_slice(ix: Optional[np.ndarray], n: int) -> Optional[slice]:
    """The basic slice that selects the merged positions ``ix`` of an axis
    of ``n`` entries (``None``: the same axis), or None when ``ix`` is not a
    contiguous ascending range."""
    if ix is None:
        return slice(0, int(n))
    ix = np.asarray(ix)
    if ix.size == 0:
        return slice(0, 0)
    lo = int(ix[0])
    if ix.size > 1 and not (int(ix[-1]) - lo == ix.size - 1 and np.all(np.diff(ix) == 1)):
        return None
    return slice(lo, lo + int(ix.size))


def _add_into(target: np.ndarray, a: np.ndarray, dims: Sequence[str],
              index: Dict[str, Optional[np.ndarray]]) -> None:
    """``target`` += ``a`` at the index of ``a``'s entries on the merged axes
    (the rule of :func:`_accumulate`).  Where every index is a contiguous
    ascending range (always so in a two-part legs fold: the base's windows
    are a prefix of the union and the leg's a suffix, and both legs carry
    the same sorted cohort table) the sum goes into a view of ``target``
    without a gathered copy; any other index is gathered and scattered."""
    if a.ndim == 0:
        target += a
        return
    slices = [_range_slice(index.get(d), a.shape[ax]) for ax, d in enumerate(dims)]
    if all(s is not None for s in slices):
        view = target[tuple(slices)]
        view += a
        return
    ix = [index[d] if index.get(d) is not None else np.arange(a.shape[ax])
          for ax, d in enumerate(dims)]
    target[np.ix_(*ix)] += a


def _fold_dense(layout: Dict[str, Dict[str, Any]], base_dense: Dict[str, Any],
                leg_dense: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    """The int64 sums of a two-part fold, consuming ``base_dense``.

    Each array of the base is taken out of ``base_dense`` one at a time: an
    int64, writable array whose entries keep their index on the merged axes
    becomes the output array itself (the leg is added into it), any other is
    added into a new int64 array of the merged shape and dropped.  So the fold
    holds the base generation once, plus at most the merged arrays whose
    axes grow (windows or cohorts added by the leg).  The sums equal those of
    :func:`_accumulate` (int64 addition).
    """
    out: Dict[str, Dict[str, np.ndarray]] = {item: {} for item in layout}
    for item in list(base_dense):
        arrays = base_dense[item]
        lay = layout[item]
        for name in list(arrays):
            a, dims = arrays.pop(name)
            a = np.asarray(a)
            dims = tuple(dims)
            shape = tuple(lay["shapes"][name][1])
            if (a.ndim > 0 and a.dtype == np.int64 and a.shape == shape
                    and a.flags.writeable and a.flags.c_contiguous
                    and _identity_index(lay["index"][0], dims, shape)):
                out[item][name] = a
            else:
                target = np.zeros(shape, dtype=np.int64)
                _add_into(target, a, dims, lay["index"][0])
                out[item][name] = target
            del a
        del base_dense[item]
    dense = {item: {name: (out[item][name] if name in out[item]
                           else np.zeros(shape, dtype=np.int64))
                    for name, (_dims, shape) in lay["shapes"].items()}
             for item, lay in layout.items()}
    del out
    for item, arrays in leg_dense.items():
        lay = layout[item]
        for name, (a, dims) in arrays.items():
            _add_into(dense[item][name], np.asarray(a), tuple(dims), lay["index"][1])
    return dense


def fold_legs(base: Dict[str, Any], leg: Dict[str, Any], clock: StatsClock, *,
              consume_base: bool = False) -> Dict[str, Any]:
    """The dense content of two consecutive legs of one particle set, folded
    by the exact rule of a ``legs`` merge.

    Both are generations given as arrays in the layout of
    :func:`~kelp.statistics.store.read_generation`: ``{"dense": {item:
    {name: (array, dims)}}, "coords": {item: {name: (array, dims)}},
    "item_attrs": {item: dict}}``, with the cohort table as ``"cohort":
    {column: array}`` or, when that key is absent, as the arrays of
    ``tables["_set"]`` along the dim ``cohort``.  ``base`` holds the steps
    before ``leg``'s.  The cohort tables are joined (the sorted union of
    their rows), windows are joined by key and the window that holds the
    cut is summed, every other dim must be equal; the dense arrays are
    added in int64.  Item attributes follow the legs rule: those of
    ``leg``, with ``pending_now`` and ``pending_capacity_records`` from
    ``leg`` and ``pending_high_water`` the maximum of both.

    Parameters
    ----------
    base, leg : dict
    clock : StatsClock
        The clock of the run (the cohort table's ``release_time``).
    consume_base : bool
        Take the dense arrays out of ``base["dense"]`` (emptied on return)
        and add the leg into those of them that keep their index on the
        merged axes (:func:`_fold_dense`), so the fold holds the base
        generation once instead of beside a merged copy.  Default ``False``:
        ``base`` is left unchanged and every merged array is new.

    Returns
    -------
    dict
        ``{"dense", "coords", "item_attrs", "cohort", "coord_dims"}``:
        ``dense`` and ``coords`` as in the inputs, ``cohort`` the joined
        cohort table (empty without cohorts), ``coord_dims`` item ->
        coordinate name -> its dim.

    Raises
    ------
    ValueError
        A coordinate or a dim size that differs between the two (the
        message names the item).
    """
    parts = [_Part(_FoldInput("the base generation")), _Part(_FoldInput("this job"))]
    plan = _Plan("legs", parts, parts[1])
    metas = [_fold_meta(base), _fold_meta(leg)]
    cohort_table, cohort_maps = _cohort_union(plan, metas, clock)
    layout = _dense_layout(plan, metas, cohort_table, cohort_maps)
    del metas
    if consume_base:
        dense = _fold_dense(layout, base.get("dense") or {}, leg.get("dense") or {})
    else:
        dense = _accumulate(layout, ((k, part.get("dense") or {})
                                     for k, part in enumerate((base, leg))))
    return {
        "dense": {item: {name: (arr, tuple(layout[item]["shapes"][name][0]))
                         for name, arr in arrays.items()} for item, arrays in dense.items()},
        "coords": {item: {name: (np.asarray(c), (lay["coord_dims"][name],))
                          for name, c in lay["coords"].items()}
                   for item, lay in layout.items()},
        "item_attrs": {item: lay["attrs"] for item, lay in layout.items()},
        "cohort": {} if cohort_table is None else dict(cohort_table),
        "coord_dims": {item: dict(lay["coord_dims"]) for item, lay in layout.items()},
    }


def _write(plan: _Plan, out: pathlib.Path, chunk_rows: int) -> None:
    clock = StatsClock.from_attrs(plan.ref.inp.attrs)
    metas = [_generation_meta(p.inp) for p in plan.parts]
    cohort_table, cohort_maps = _cohort_union(plan, metas, clock)
    layout = _dense_layout(plan, metas, cohort_table, cohort_maps)
    del metas
    need_tables = (set(range(len(plan.parts))) if plan.kind != "legs"
                   else {len(plan.parts) - 1})
    tables: Dict[int, dict] = {}

    def parts_dense():
        for k, p in enumerate(plan.parts):
            gen = _store.read_generation(p.inp.path, p.inp.gen, verify=True)
            if k in need_tables:
                tables[k] = gen["tables"]
            part = gen["dense"]
            del gen
            yield k, part
    dense = _accumulate(layout, parts_dense())
    merged_tables = _merge_tables(plan, tables, cohort_table, cohort_maps,
                                  _item_types(plan.ref.inp))
    del tables
    st = _store.StatisticsStore.create(str(out), _root_attrs(plan), fmt=plan.ref.inp.format)
    _write_rows(plan, st, chunk_rows)
    st.commit_generation(
        1, covered=plan.span,
        dense={item: {name: DenseArray(arr, layout[item]["shapes"][name][0])
                      for name, arr in arrays.items()} for item, arrays in dense.items()},
        coords={item: lay["coords"] for item, lay in layout.items()},
        item_attrs={item: lay["attrs"] for item, lay in layout.items()},
        tables=merged_tables, coverage=_coverage(plan),
        coord_dims={item: lay["coord_dims"] for item, lay in layout.items()})


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def _check_output(out: pathlib.Path, inputs: Sequence[str], kind: str, force: bool) -> None:
    out_real = os.path.realpath(str(out))
    for p in inputs:
        real = os.path.realpath(p)
        if out_real == real or out_real.startswith(real + os.sep) \
                or real.startswith(out_real + os.sep):
            raise _refusal(kind, f"the output {out} is the input {p}, lies inside it or holds "
                                 "it; valid: an output path apart from every input")
    if os.path.lexists(str(out)):
        empty = os.path.isdir(str(out)) and not os.listdir(str(out))
        if not empty and not force:
            raise _refusal(kind, f"the output {out} exists; valid: another path, or --force "
                                 "(force=True) to replace it")


def concat_statistics(inputs: Sequence[str], out: str, *, kind: str,
                      expected_particles: Optional[int] = None, manifest: Optional[str] = None,
                      force: bool = False, chunk_rows: Optional[int] = None) -> pathlib.Path:
    """Merge statistics stores into one store of the same format.

    Parameters
    ----------
    inputs : sequence of str
        The input stores, in any order.
    out : str
        The output store.  An existing non-empty path is replaced only with
        ``force``; it may not be, lie inside or hold an input.
    kind : str
        ``"shards"`` (the particle shards of one run), ``"legs"`` (the
        consecutive legs of one particle set) or ``"jobs"`` (independent
        runs on a common step grid).
    expected_particles : int, optional
        ``shards``: the number of particles of the full run, counted from
        the first particle of the inputs.
    manifest : str, optional
        ``shards``: the ``shards_meta.npz`` of ``utils/split_seeds.py``.
    force : bool
        Replace an existing output.
    chunk_rows : int, optional
        About how many rows of a stream are read and sorted at a time
        (default None: ``4 * EVENT_FLUSH_ROWS``); the output does not depend
        on it.  Memory grows with it (of the order of three times the bytes
        of ``chunk_rows`` rows); the read cost falls: a part is one chunk,
        read whole by every particle range with rows in it, so the parts of
        a run's store (interleaved particles) are read about ``2 * rows /
        chunk_rows`` times, the parts of a merged store (canonical order)
        about ``1 + 2 * EVENT_FLUSH_ROWS / chunk_rows`` times (about 1.5 at
        the default).

    Returns
    -------
    pathlib.Path
        The output store.

    Raises
    ------
    ValueError
        Inputs that do not fit together (the message names the input and
        the field); nothing is written then.
    """
    if kind not in KINDS:
        raise ValueError(f"statistics merge: kind {kind!r}; valid: {', '.join(KINDS)}")
    if chunk_rows is None:
        chunk_rows = 4 * _store.EVENT_FLUSH_ROWS
    elif not isinstance(chunk_rows, (int, np.integer)) or isinstance(chunk_rows, bool) \
            or chunk_rows < 1:
        raise _refusal(kind, f"chunk_rows {chunk_rows!r}; valid: a whole number >= 1")
    paths = [str(p) for p in inputs]
    if not paths:
        raise _refusal(kind, "no input store")
    out_p = pathlib.Path(out)
    _check_output(out_p, paths, kind, force)
    if kind != "shards" and (expected_particles is not None or manifest is not None):
        raise _refusal(kind, "--expected-particles and --manifest belong to --kind shards")
    ins = [_Input(p, kind) for p in paths]
    seen: Dict[str, str] = {}
    for inp in ins:
        if inp.uuid in seen:
            raise _refusal(kind, f"the input {inp.path} is given twice (the store_uuid of "
                                 f"{seen[inp.uuid]}); drop one")
        seen[inp.uuid] = inp.path
    lo, hi = min(ins, key=lambda i: i.format), max(ins, key=lambda i: i.format)
    if lo.format != hi.format:
        raise _refusal(kind, f"the inputs {lo.path} and {hi.path} have kelp_statistics_format "
                             f"{lo.format} and {hi.format}; the stores of one merge have one "
                             "statistics configuration")
    if kind == "shards":
        plan = _plan_shards(ins, expected_particles, manifest)
    elif kind == "legs":
        plan = _plan_legs(ins)
    else:
        plan = _plan_jobs(ins)
    _check_headroom(plan)
    _write(plan, out_p, int(chunk_rows))
    return out_p
