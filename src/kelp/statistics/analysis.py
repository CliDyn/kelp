"""Post-run analysis helpers for statistics stores.

This module is optional post-processing code and is never imported by a
tracking run.  It operates on :class:`~kelp.statistics.read.StatisticsResult`
objects returned by :func:`~kelp.statistics.read.open_statistics` (or on
store paths for :func:`compare_statistics`):

- :func:`field_intervals` — reconstruct per-level intervals (side, start and
  end kinds, and per-offset passes and returns) from the exploratory
  ``values`` and ``status`` streams of a ``field_events`` item;
- :func:`dt_crossings` — apply any ``(offset, hold_days, hold, candidate)``
  rule interval by interval to those streams, returning confirmed, failed,
  unresolved, from-start and pending events;
- :func:`excursions` — extract intervals on the side other than a fixed or
  at-release home side with their duration, largest streamed offset reached
  and right-censoring flag;
- :func:`survival` — Kaplan–Meier survival curve with numbers at risk and
  censored fraction;
- :func:`eke` — eddy kinetic energy from a ``sums`` item about either the
  configured reference velocity or the bin's Lagrangian mean;
- :func:`first_stay_survival` — Kaplan–Meier survival curve of first stays in
  a labelled region from a ``regions`` item;
- :func:`stays` — all stays (or first stay of at least ``min_days``) in
  labelled regions from rows and the open-stay table;
- :func:`transit_times` — transit times from exits of an origin region to the
  first subsequent entry into a destination region;
- :func:`connectivity` — region connectivity by first entry, by mean time
  inside (from a ``counts`` item), at listed ages from a ``snapshots`` item's
  dense arrays, or at an age from a ``snapshots`` positions table with
  caller-supplied source and destination geometries or label arrays;
- :func:`positions_at_age` — per-particle positions and release coordinates at
  one listed age of a ``snapshots`` item with ``per_particle: true``;
- :func:`ftle_from_positions`, :func:`ftle` — finite-time Lyapunov exponent
  from a release lattice and positions at an age (tangent-plane finite
  differences, closed-form Cauchy–Green largest eigenvalue);
- :func:`class_spread` — ensemble total or ratio and standard error across
  hash classes (sample variance for sums, delete-one-class jackknife for
  ratios);
- :func:`bin_table` — post-run float64 binning (``n``, ``sum``, ``mean``,
  ``min``, ``max``) of any numeric column of a per-particle table by cohort,
  class, group, another per-particle table column or an integer array;
- :func:`dispersion`, :func:`diffusivity`, :func:`davis_diffusivity`,
  :func:`velocity_autocovariance` — displacement and cross-field moments,
  finite-difference diffusivity, Davis diffusivity tensor, and lagged
  velocity autocovariance with integral time scales from an ``age_moments``
  item;
- :func:`relative_dispersion`, :func:`fsle`, :func:`exit_times` — pair
  relative dispersion moments at listed ages, finite-size Lyapunov exponents
  (mean exit time and mean inverse exit time estimators), and per-pair scale
  exit times from a ``pair_separation`` item;
- :func:`write_groups` — write a per-particle NetCDF groups file from a
  first-pass statistics store for a two-pass ``statistics.groups`` run;
- :func:`compare_statistics` — validate configuration and input-provenance
  compatibility across multiple stores and stack their item datasets along
  a ``run`` dimension.
- :func:`face_divergence`, :func:`barotropic_streamfunction`,
  :func:`overturning_streamfunction` — the flux divergence of every cell, the
  barotropic streamfunction on the grid corners (two integration paths and
  their residual) and the overturning streamfunction from a
  ``face_transports`` item.

Every row-reading helper treats one ``particle`` as a track in single-run,
legs-merged and shards-merged stores (censored at ``(S + 1, 0.0)`` where ``S``
is the store's last covered step), and one ``(job, particle)`` pair as a
track in a jobs-merged store (carrying a ``job`` column and censored at
``(S_j + 1, 0.0)`` with ``S_j = covered_steps[1] + rebase`` of that track's
own job).
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
import math
import os
from dataclasses import dataclass, field as dc_field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from ..core.geometry import METERS_PER_DEG_LAT
from . import grids as _grids
from . import groups as _groups
from .base import table_class
from .config import GroupsSpec, status_names
from .field_events import (
    STATUS_AFTER_GAP,
    STATUS_BEACHED,
    STATUS_EXPIRED,
    STATUS_GAP,
    STATUS_OUTSIDE,
    STATUS_RELEASE,
    STATUS_RESUSPENDED,
    elapsed,
)
from .hashing import hash_classes
from .items import POSITION_STATES
from .read import StatisticsResult, open_statistics
from .regions import (CAUSE_BEACHED, CAUSE_EXPIRED, CAUSE_LEFT, CAUSE_OUTSIDE, KIND_ENTRY,
                      KIND_EXIT)
from .store import read_generation, stream_id

__all__ = [
    "field_intervals",
    "dt_crossings",
    "excursions",
    "survival",
    "eke",
    "first_stay_survival",
    "stays",
    "transit_times",
    "connectivity",
    "positions_at_age",
    "ftle_from_positions",
    "ftle",
    "class_spread",
    "bin_table",
    "dispersion",
    "diffusivity",
    "davis_diffusivity",
    "velocity_autocovariance",
    "relative_dispersion",
    "fsle",
    "exit_times",
    "write_groups",
    "compare_statistics",
    "face_divergence",
    "barotropic_streamfunction",
    "overturning_streamfunction",
]

_SECONDS_PER_DAY = 86400.0
_MISSING = object()
_COMPARED_MAPS = (
    "grids", "labels", "depth_bins", "age_bins", "windows",
    "quantities", "fields", "references",
)


# ---------------------------------------------------------------------------
# Internal helpers for field_events stream reading and interval reconstruction
# ---------------------------------------------------------------------------

def _item_config_map(result: StatisticsResult) -> Dict[str, dict]:
    cfg = json.loads(result.attrs["statistics_config"])
    return {str(it["name"]): it for it in cfg.get("items", [])}


def _require_field_events_streams(result: StatisticsResult, item: str) -> Tuple[Any, bool]:
    """Validate that ``item`` is a ``field_events`` item with ``values`` and
    ``status`` streams; return ``(ds, is_jobs)``."""
    if item not in result.items:
        valid = ", ".join(sorted(result.items)) or "none"
        raise ValueError(
            f"statistics item {item!r}: not found in {result.path}; valid: {valid}"
        )
    icfg = _item_config_map(result).get(item, {})
    itype = icfg.get("type")
    if itype != "field_events":
        raise ValueError(
            f"statistics item {item!r}: expected type 'field_events', got {itype!r}"
        )
    streams = result.record.get("streams") or {}
    val_sid = stream_id(item, "values")
    stat_sid = stream_id(item, "status")
    if val_sid not in streams or stat_sid not in streams:
        raise ValueError(
            f"statistics item {item!r}: exploratory 'values' and 'status' streams are "
            "not present in this store; valid: a field_events item run with stream enabled"
        )
    is_jobs = result.attrs.get("merged_kind") == "jobs"
    return result.items[item], is_jobs


def _censor_steps(result: StatisticsResult, is_jobs: bool) -> Tuple[int, Dict[int, int]]:
    """Return ``(default_last_step, per_job_last_step_on_common_grid)``."""
    if is_jobs:
        per_job: Dict[int, int] = {}
        for j in result.attrs["jobs"]:
            jb = int(j["job"])
            per_job[jb] = int(j["covered_steps"][1]) + int(j["rebase"])
        default_s = int(result.attrs["covered_steps"][1])
        return default_s, per_job
    return int(result.attrs["covered_steps"][1]), {}


def _validate_int_choice(name: str, value: Any, valid: Sequence[int], item: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"statistics item {item!r}: {name} must be an integer index, got {value!r}; "
            f"valid: {', '.join(str(v) for v in valid)}"
        )
    ival = int(value)
    if ival not in valid:
        raise ValueError(
            f"statistics item {item!r}: {name} {ival} is out of range; "
            f"valid: {', '.join(str(v) for v in valid)}"
        )
    return ival


class _TrackCursor:
    """Iterate canonical ``(job, particle, field)`` groups from one stream."""

    def __init__(self, blocks: Iterator[Dict[str, np.ndarray]], is_jobs: bool,
                 field_filter: Optional[int], keep_cols: Tuple[str, ...]) -> None:
        self._it = blocks
        self._is_jobs = is_jobs
        self._field_filter = field_filter
        self._cols = keep_cols
        self._buf: Optional[Dict[str, np.ndarray]] = None
        self._pos: int = 0
        self._n: int = 0
        self._done: bool = False
        self._fill()

    def _fill(self) -> None:
        while True:
            try:
                blk = next(self._it)
            except StopIteration:
                self._buf = None
                self._pos = 0
                self._n = 0
                self._done = True
                return
            if self._field_filter is not None:
                m = blk["field"] == self._field_filter
                if not m.any():
                    continue
                if not m.all():
                    blk = {c: blk[c][m] for c in blk}
            n = int(blk["particle"].size)
            if n == 0:
                continue
            self._buf = blk
            self._pos = 0
            self._n = n
            return

    def peek_key(self) -> Optional[Tuple[int, int, int]]:
        if self._done or self._buf is None:
            return None
        i = self._pos
        jb = int(self._buf["job"][i]) if self._is_jobs else -1
        return (jb, int(self._buf["particle"][i]), int(self._buf["field"][i]))

    def pop_group(self) -> Tuple[Tuple[int, int, int], Dict[str, np.ndarray]]:
        key = self.peek_key()
        assert key is not None
        jb_k, p_k, f_k = key
        parts: Dict[str, List[np.ndarray]] = {c: [] for c in self._cols}
        while not self._done and self._buf is not None:
            blk = self._buf
            start = self._pos
            if self._is_jobs:
                same = ((blk["job"][start:] == jb_k)
                        & (blk["particle"][start:] == p_k)
                        & (blk["field"][start:] == f_k))
            else:
                same = (blk["particle"][start:] == p_k) & (blk["field"][start:] == f_k)
            if same.all():
                end = self._n
            else:
                end = start + int(np.argmin(same))
            if end == start:
                break
            for c in self._cols:
                parts[c].append(blk[c][start:end])
            self._pos = end
            if self._pos >= self._n:
                self._fill()
                if self.peek_key() != key:
                    break
            else:
                break
        out = {c: (v[0] if len(v) == 1 else np.concatenate(v)) for c, v in parts.items()}
        return key, out


def _iter_stream_tracks(
    result: StatisticsResult,
    item: str,
    is_jobs: bool,
    field_filter: Optional[int],
) -> Iterator[Tuple[Tuple[int, int, int], Optional[Dict[str, np.ndarray]],
                    Optional[Dict[str, np.ndarray]]]]:
    """Merge-join ``values`` and ``status`` streams by ``(job, particle, field)``."""
    vcur = _TrackCursor(
        result.rows(item, stream="values"), is_jobs, field_filter,
        ("g", "frac", "value", "direction"),
    )
    scur = _TrackCursor(
        result.rows(item, stream="status"), is_jobs, field_filter,
        ("g", "frac", "kind", "value"),
    )
    while True:
        vk = vcur.peek_key()
        sk = scur.peek_key()
        if vk is None and sk is None:
            break
        if sk is None or (vk is not None and vk < sk):
            key, vg = vcur.pop_group()
            yield key, vg, None
        elif vk is None or sk < vk:
            key, sg = scur.pop_group()
            yield key, None, sg
        else:
            key, vg = vcur.pop_group()
            _, sg = scur.pop_group()
            yield key, vg, sg


@dataclass
class _Interval:
    begin_g: int
    begin_frac: float
    begin_kind: str
    side: int
    from_start: bool
    begin_direction: int
    end_g: int = 0
    end_frac: float = 0.0
    end_kind: str = "open"
    events: List[Tuple[bool, float, int, float, int]] = dc_field(default_factory=list)


def _pair_lookup_for_level(ds: Any, level: int) -> Tuple[Dict[int, List[Tuple[int, float]]],
                                                         List[float]]:
    """Build ``value_idx -> [(sign, offset), ...]`` and sorted positive offsets for ``level``."""
    pv = np.asarray(ds.coords["pair_value"].values, dtype=np.int64)
    pl = np.asarray(ds.coords["pair_level"].values, dtype=np.int64)
    ps = np.asarray(ds.coords["pair_sign"].values, dtype=np.int64)
    po = np.asarray(ds.coords["pair_offset"].values, dtype=np.float64)
    by_val: Dict[int, List[Tuple[int, float]]] = {}
    pos_offs = set()
    for vi, lv, sg, dd in zip(pv.tolist(), pl.tolist(), ps.tolist(), po.tolist()):
        if lv != level:
            continue
        by_val.setdefault(vi, []).append((sg, dd))
        if dd > 0.0:
            pos_offs.add(dd)
    return by_val, sorted(pos_offs)


def _reconstruct_intervals(
    val_group: Optional[Dict[str, np.ndarray]],
    stat_group: Optional[Dict[str, np.ndarray]],
    level_val: float,
    val_to_pairs: Mapping[int, Sequence[Tuple[int, float]]],
    fwd: bool,
    censor_g: int,
) -> List[_Interval]:
    """Reconstruct chronological intervals of one level for one track."""
    n_val = 0 if val_group is None else int(val_group["g"].size)
    n_stat = 0 if stat_group is None else int(stat_group["g"].size)
    if n_val == 0 and n_stat == 0:
        return []

    vg = val_group["g"] if n_val else None
    vf = val_group["frac"] if n_val else None
    vv = val_group["value"] if n_val else None
    vd = val_group["direction"] if n_val else None

    sg = stat_group["g"] if n_stat else None
    sk = stat_group["kind"] if n_stat else None
    sv = stat_group["value"] if n_stat else None

    iv_ptr = 0
    is_ptr = 0
    intervals: List[_Interval] = []
    cur: Optional[_Interval] = None

    while iv_ptr < n_val or is_ptr < n_stat:
        if iv_ptr < n_val and is_ptr < n_stat:
            g_v = int(vg[iv_ptr])
            g_s = int(sg[is_ptr])
            g = g_v if g_v <= g_s else g_s
        elif iv_ptr < n_val:
            g = int(vg[iv_ptr])
        else:
            g = int(sg[is_ptr])

        # Slice status rows of step g
        rel_val: Optional[float] = None
        has_rel = False
        has_gap = False
        end_status: Optional[str] = None
        ag_val: Optional[float] = None
        has_ag = False
        res_val: Optional[float] = None
        has_res = False
        while is_ptr < n_stat and int(sg[is_ptr]) == g:
            kind_code = int(sk[is_ptr])
            fval = float(sv[is_ptr])
            if kind_code == STATUS_RELEASE:
                has_rel = True
                rel_val = fval
            elif kind_code == STATUS_GAP:
                has_gap = True
            elif kind_code == STATUS_AFTER_GAP:
                has_ag = True
                ag_val = fval
            elif kind_code == STATUS_RESUSPENDED:
                has_res = True
                res_val = fval
            elif kind_code == STATUS_BEACHED:
                end_status = "beached"
            elif kind_code == STATUS_OUTSIDE:
                end_status = "outside"
            elif kind_code == STATUS_EXPIRED:
                end_status = "expired"
            is_ptr += 1

        # Slice value crossings of step g (in travel / ordinal order)
        iv0 = iv_ptr
        while iv_ptr < n_val and int(vg[iv_ptr]) == g:
            iv_ptr += 1
        iv1 = iv_ptr

        # 1. release at (g, 0.0)
        if has_rel:
            assert rel_val is not None
            if math.isfinite(rel_val):
                cur = _Interval(
                    begin_g=g, begin_frac=0.0, begin_kind="release",
                    side=1 if rel_val >= level_val else -1,
                    from_start=True, begin_direction=-1,
                )
            else:
                cur = None

        # 2. gap at (g, 0.0)
        if has_gap:
            if cur is not None:
                cur.end_g = g
                cur.end_frac = 0.0
                cur.end_kind = "gap"
                intervals.append(cur)
                cur = None

        # 3. value crossings of step g in travel order
        for j in range(iv0, iv1):
            vi = int(vv[j])
            pairs = val_to_pairs.get(vi)
            if pairs is None:
                continue
            fr = float(vf[j])
            pdir = int(vd[j])
            rising = (pdir == 0) if fwd else (pdir == 1)
            for sign, dd in pairs:
                if sign == 0:
                    if cur is not None:
                        cur.end_g = g
                        cur.end_frac = fr
                        cur.end_kind = "crossing"
                        intervals.append(cur)
                    cur = _Interval(
                        begin_g=g, begin_frac=fr, begin_kind="crossing",
                        side=1 if rising else -1,
                        from_start=False, begin_direction=pdir,
                    )
                else:
                    away = (sign > 0 and rising) or (sign < 0 and not rising)
                    if cur is not None:
                        cur.events.append((away, dd, g, fr, pdir))

        # 4. beached / outside / expired at (g, 1.0)
        if end_status is not None:
            if cur is not None:
                cur.end_g = g
                cur.end_frac = 1.0
                cur.end_kind = end_status
                intervals.append(cur)
                cur = None
        else:
            # 5. after_gap / resuspended at (g, 1.0)
            if has_ag:
                assert ag_val is not None
                if math.isfinite(ag_val):
                    cur = _Interval(
                        begin_g=g, begin_frac=1.0, begin_kind="after_gap",
                        side=1 if ag_val >= level_val else -1,
                        from_start=True, begin_direction=-1,
                    )
            if has_res:
                assert res_val is not None
                if math.isfinite(res_val):
                    cur = _Interval(
                        begin_g=g, begin_frac=1.0, begin_kind="resuspended",
                        side=1 if res_val >= level_val else -1,
                        from_start=True, begin_direction=-1,
                    )

    if cur is not None:
        cur.end_g = censor_g
        cur.end_frac = 0.0
        cur.end_kind = "open"
        intervals.append(cur)

    return intervals


# ---------------------------------------------------------------------------
# Public field_events helpers
# ---------------------------------------------------------------------------

def field_intervals(
    result: StatisticsResult,
    item: str,
    level: int,
    field: int = 0,
) -> Dict[str, Any]:
    """Reconstruct per-level intervals from the exploratory streams of a
    ``field_events`` item.

    **Estimator.**  Replays each track's canonical ``values`` and ``status``
    rows in step and travel order.  An interval begins at ``release``,
    ``after_gap``, ``resuspended``, or a crossing of ``level`` and ends at the
    next crossing of ``level`` or at ``gap``, ``beached``, ``outside``,
    ``expired`` (a store written with ``time.max_age_days``) or the end of the
    track (``open``).  ``side`` is ``+1`` where the field is at or
    above the level and ``-1`` below it.  Each streamed positive offset gets
    compressed sparse row (CSR) arrays of its passes and returns per interval.

    **Denominator.**  Every track present in the exploratory streams for
    ``field``.  On a store written with ``stream.sample < 1``, the result
    covers the hash-sampled particles only.

    **Censoring rule.**  An interval still open at the end of its track ends
    with ``end_kind == "open"`` at ``(S + 1, 0.0)``, where ``S`` is the
    store's last covered step (or, in a jobs-merged store,
    ``covered_steps[1] + rebase`` of the track's own job).  In a jobs-merged
    store, tracks are grouped by ``(job, particle)`` and the returned dict
    carries ``"job"``.

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a ``field_events`` item with ``values`` and ``status`` streams.
    level : int
        Index into the item's ``level`` coordinate.
    field : int, default 0
        Entry index into the item's ``field`` coordinate.

    Returns
    -------
    dict
        Pandas-free dict of NumPy arrays: ``particle`` (and ``job`` on
        jobs-merged stores), ``begin_g``, ``begin_frac``, ``begin_kind``,
        ``end_g``, ``end_frac``, ``end_kind``, ``side``, plus ``passes`` and
        ``returns`` dicts keyed by each streamed positive offset ``D`` with
        CSR arrays ``offsets``, ``g``, ``frac``, ``direction``.

    Raises
    ------
    ValueError
        Unknown item, wrong item type, missing streams, or out-of-range
        ``level`` or ``field``.
    """
    ds, is_jobs = _require_field_events_streams(result, item)
    valid_levels = list(range(int(ds.sizes["level"])))
    valid_fields = [int(x) for x in ds.coords["field"].values.tolist()]
    k = _validate_int_choice("level", level, valid_levels, item)
    e = _validate_int_choice("field", field, valid_fields, item)
    level_val = float(ds.coords["level"].values[k])
    val_to_pairs, pos_offsets = _pair_lookup_for_level(ds, k)
    fwd = result.clock.direction > 0
    default_s, per_job_s = _censor_steps(result, is_jobs)

    jobs_out: List[int] = []
    parts_out: List[int] = []
    bg_out: List[int] = []
    bf_out: List[float] = []
    bk_out: List[str] = []
    eg_out: List[int] = []
    ef_out: List[float] = []
    ek_out: List[str] = []
    side_out: List[int] = []

    p_offs: Dict[float, List[int]] = {d: [0] for d in pos_offsets}
    p_g: Dict[float, List[int]] = {d: [] for d in pos_offsets}
    p_f: Dict[float, List[float]] = {d: [] for d in pos_offsets}
    p_d: Dict[float, List[int]] = {d: [] for d in pos_offsets}

    r_offs: Dict[float, List[int]] = {d: [0] for d in pos_offsets}
    r_g: Dict[float, List[int]] = {d: [] for d in pos_offsets}
    r_f: Dict[float, List[float]] = {d: [] for d in pos_offsets}
    r_d: Dict[float, List[int]] = {d: [] for d in pos_offsets}

    for (jb, pid, _fe), vg, sg in _iter_stream_tracks(result, item, is_jobs, field_filter=e):
        censor_g = (per_job_s[jb] if is_jobs else default_s) + 1
        ivs = _reconstruct_intervals(vg, sg, level_val, val_to_pairs, fwd, censor_g)
        for iv in ivs:
            if is_jobs:
                jobs_out.append(jb)
            parts_out.append(pid)
            bg_out.append(iv.begin_g)
            bf_out.append(iv.begin_frac)
            bk_out.append(iv.begin_kind)
            eg_out.append(iv.end_g)
            ef_out.append(iv.end_frac)
            ek_out.append(iv.end_kind)
            side_out.append(iv.side)
            for is_pass, dd, ev_g, ev_f, ev_d in iv.events:
                if is_pass:
                    p_g[dd].append(ev_g)
                    p_f[dd].append(ev_f)
                    p_d[dd].append(ev_d)
                else:
                    r_g[dd].append(ev_g)
                    r_f[dd].append(ev_f)
                    r_d[dd].append(ev_d)
            for dd in pos_offsets:
                p_offs[dd].append(len(p_g[dd]))
                r_offs[dd].append(len(r_g[dd]))

    out: Dict[str, Any] = {}
    if is_jobs:
        out["job"] = np.array(jobs_out, dtype=np.int64)
    out.update({
        "particle": np.array(parts_out, dtype=np.int64),
        "begin_g": np.array(bg_out, dtype=np.int64),
        "begin_frac": np.array(bf_out, dtype=np.float64),
        "begin_kind": np.array(bk_out, dtype=str),
        "end_g": np.array(eg_out, dtype=np.int64),
        "end_frac": np.array(ef_out, dtype=np.float64),
        "end_kind": np.array(ek_out, dtype=str),
        "side": np.array(side_out, dtype=np.int8),
        "passes": {
            dd: {
                "offsets": np.array(p_offs[dd], dtype=np.int64),
                "g": np.array(p_g[dd], dtype=np.int64),
                "frac": np.array(p_f[dd], dtype=np.float64),
                "direction": np.array(p_d[dd], dtype=np.int8),
            }
            for dd in pos_offsets
        },
        "returns": {
            dd: {
                "offsets": np.array(r_offs[dd], dtype=np.int64),
                "g": np.array(r_g[dd], dtype=np.int64),
                "frac": np.array(r_f[dd], dtype=np.float64),
                "direction": np.array(r_d[dd], dtype=np.int8),
            }
            for dd in pos_offsets
        },
    })
    return out


def dt_crossings(
    result: StatisticsResult,
    item: str,
    offset: float,
    hold_days: float,
    level: Optional[int] = None,
    hold: str = "side",
    candidate: str = "first",
    field: Optional[int] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate a ``(offset, hold_days, hold, candidate)`` crossing rule on the
    exploratory streams of a ``field_events`` item.

    **Estimator.**  Reconstructs every interval per track, field entry and
    level from the ``values`` and ``status`` streams and evaluates the hold
    rule using :func:`~kelp.statistics.field_events.elapsed`: a candidate pass
    is confirmed when elapsed steps to its deciding instant are ``>= T_steps``
    (``hold_days * 86400 / dt``), failed on a disqualifying return or level
    crossing before ``T_steps``, unresolved on ``gap`` / ``beached`` /
    ``outside`` / ``expired`` before ``T_steps``, ``from_start`` on a pass in an interval
    begun by ``release`` / ``after_gap`` / ``resuspended``, and ``pending``
    when the interval is still open at censoring with elapsed steps
    ``< T_steps``.

    **Denominator.**  All tracks in the exploratory streams matching the
    selected ``field`` and ``level``.  On a store written with
    ``stream.sample < 1``, the result covers the hash-sampled particles only.

    **Censoring rule.**  Each track is censored at ``(S + 1, 0.0)`` where
    ``S`` is the store's last covered step (or ``covered_steps[1] + rebase``
    of the track's own job in a jobs-merged store).  Closures ``beached``,
    ``outside`` and ``expired`` at step ``g`` are evaluated at ``(g + 1, 0.0)``; ``gap`` at
    ``(g, 0.0)``.  In a jobs-merged store, tracks are grouped by
    ``(job, particle)`` and every returned category dict carries ``"job"``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``field_events`` item with ``values`` and ``status`` streams.
    offset : float
        Threshold offset ``D >= 0``; must be ``0`` or an offset present in the
        store's pair table.
    hold_days : float
        Minimum hold duration ``T >= 0`` in days.
    level : int, optional
        Single level index to evaluate, or ``None`` (default) for all levels.
    hold : {"side", "offset"}, default "side"
        Hold criterion (``"offset"`` requires ``offset > 0``).
    candidate : {"first", "any"}, default "first"
        Candidate selection rule (``"any"`` requires ``hold="offset"``).
    field : int, optional
        Single field entry index to evaluate, or ``None`` (default) for all
        entries.

    Returns
    -------
    dict
        Keys ``confirmed``, ``failed``, ``unresolved`` (adds ``cause``),
        ``from_start``, ``pending``; each maps to a dict of arrays
        (``job`` on jobs-merged stores, ``particle``, ``field``, ``level``,
        ``g``, ``frac``, ``direction``).

    Raises
    ------
    ValueError
        Unknown item, missing streams, invalid ``offset``, ``hold_days``,
        ``hold``, ``candidate``, ``level``, or ``field``.
    """
    ds, is_jobs = _require_field_events_streams(result, item)
    streamed_offsets = sorted({float(x) for x in ds.coords["pair_offset"].values.tolist()})
    try:
        off_f = float(offset)
    except (TypeError, ValueError):
        raise ValueError(
            f"statistics item {item!r}: offset must be a finite number, got {offset!r}; "
            f"valid: {', '.join(f'{o:g}' for o in streamed_offsets)}"
        ) from None
    if isinstance(offset, bool) or not math.isfinite(off_f) or off_f not in streamed_offsets:
        raise ValueError(
            f"statistics item {item!r}: offset {offset!r} was not streamed in this store; "
            f"valid: {', '.join(f'{o:g}' for o in streamed_offsets)}"
        )
    try:
        days_f = float(hold_days)
    except (TypeError, ValueError):
        raise ValueError(
            f"statistics item {item!r}: hold_days must be a finite number >= 0, "
            f"got {hold_days!r}"
        ) from None
    if isinstance(hold_days, bool) or not math.isfinite(days_f) or days_f < 0.0:
        raise ValueError(
            f"statistics item {item!r}: hold_days must be a finite number >= 0, "
            f"got {hold_days!r}"
        )
    if hold not in ("side", "offset"):
        raise ValueError(
            f"statistics item {item!r}: unknown hold {hold!r}; valid: side, offset"
        )
    if hold == "offset" and off_f == 0.0:
        raise ValueError(
            f"statistics item {item!r}: hold='offset' needs offset > 0"
        )
    if candidate not in ("first", "any"):
        raise ValueError(
            f"statistics item {item!r}: unknown candidate {candidate!r}; valid: first, any"
        )
    if candidate == "any" and hold != "offset":
        raise ValueError(
            f"statistics item {item!r}: candidate='any' needs hold='offset'"
        )

    valid_levels = list(range(int(ds.sizes["level"])))
    valid_fields = [int(x) for x in ds.coords["field"].values.tolist()]
    levels_to_run = (
        valid_levels if level is None
        else [_validate_int_choice("level", level, valid_levels, item)]
    )
    field_filter = (
        None if field is None
        else _validate_int_choice("field", field, valid_fields, item)
    )

    level_vals = [float(x) for x in ds.coords["level"].values.tolist()]
    pair_maps = {k: _pair_lookup_for_level(ds, k)[0] for k in levels_to_run}
    fwd = result.clock.direction > 0
    t_steps = days_f * _SECONDS_PER_DAY / float(result.clock.dt)
    default_s, per_job_s = _censor_steps(result, is_jobs)

    def _empty_bucket(with_cause: bool = False) -> Dict[str, list]:
        b: Dict[str, list] = {
            "particle": [], "field": [], "level": [],
            "g": [], "frac": [], "direction": [],
        }
        if is_jobs:
            b["job"] = []
        if with_cause:
            b["cause"] = []
        return b

    buckets = {
        "confirmed": _empty_bucket(),
        "failed": _empty_bucket(),
        "unresolved": _empty_bucket(with_cause=True),
        "from_start": _empty_bucket(),
        "pending": _empty_bucket(),
    }

    def _emit(name: str, jb: int, pid: int, fe: int, k: int,
              pg: int, pf: float, pdir: int, cause: Optional[str] = None) -> None:
        b = buckets[name]
        if is_jobs:
            b["job"].append(jb)
        b["particle"].append(pid)
        b["field"].append(fe)
        b["level"].append(k)
        b["g"].append(pg)
        b["frac"].append(pf)
        b["direction"].append(pdir)
        if cause is not None:
            b["cause"].append(cause)

    for (jb, pid, fe), vg, sg in _iter_stream_tracks(
        result, item, is_jobs, field_filter=field_filter
    ):
        censor_g = (per_job_s[jb] if is_jobs else default_s) + 1
        for k in levels_to_run:
            ivs = _reconstruct_intervals(
                vg, sg, level_vals[k], pair_maps[k], fwd, censor_g
            )
            for iv in ivs:
                if iv.end_kind in ("beached", "outside", "expired"):
                    eval_g, eval_f = iv.end_g + 1, 0.0
                else:
                    eval_g, eval_f = iv.end_g, iv.end_frac

                if off_f == 0.0:
                    if iv.from_start:
                        continue
                    pg, pf, pdir = iv.begin_g, iv.begin_frac, iv.begin_direction
                    if t_steps == 0.0:
                        _emit("confirmed", jb, pid, fe, k, pg, pf, pdir)
                        continue
                    if elapsed(pg, pf, eval_g, eval_f) >= t_steps:
                        _emit("confirmed", jb, pid, fe, k, pg, pf, pdir)
                    elif iv.end_kind == "crossing":
                        _emit("failed", jb, pid, fe, k, pg, pf, pdir)
                    elif iv.end_kind == "open":
                        _emit("pending", jb, pid, fe, k, pg, pf, pdir)
                    else:
                        _emit("unresolved", jb, pid, fe, k, pg, pf, pdir, cause=iv.end_kind)
                else:
                    done = False
                    pend: Optional[Tuple[int, float, int]] = None
                    for is_pass, dd, ev_g, ev_f, ev_d in iv.events:
                        if dd != off_f:
                            continue
                        if is_pass:
                            if done:
                                continue
                            done = True
                            if iv.from_start:
                                _emit("from_start", jb, pid, fe, k, ev_g, ev_f, ev_d)
                            elif t_steps == 0.0:
                                _emit("confirmed", jb, pid, fe, k, ev_g, ev_f, ev_d)
                            else:
                                pend = (ev_g, ev_f, ev_d)
                        elif hold == "offset" and pend is not None:
                            pg, pf, pdir = pend
                            pend = None
                            if elapsed(pg, pf, ev_g, ev_f) >= t_steps:
                                _emit("confirmed", jb, pid, fe, k, pg, pf, pdir)
                            else:
                                _emit("failed", jb, pid, fe, k, pg, pf, pdir)
                                if candidate == "any":
                                    done = False
                    if pend is not None:
                        pg, pf, pdir = pend
                        if elapsed(pg, pf, eval_g, eval_f) >= t_steps:
                            _emit("confirmed", jb, pid, fe, k, pg, pf, pdir)
                        elif iv.end_kind == "crossing":
                            _emit("failed", jb, pid, fe, k, pg, pf, pdir)
                        elif iv.end_kind == "open":
                            _emit("pending", jb, pid, fe, k, pg, pf, pdir)
                        else:
                            _emit("unresolved", jb, pid, fe, k, pg, pf, pdir, cause=iv.end_kind)

    def _pack(b: Dict[str, list], with_cause: bool = False) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if is_jobs:
            out["job"] = np.array(b["job"], dtype=np.int64)
        out["particle"] = np.array(b["particle"], dtype=np.int64)
        out["field"] = np.array(b["field"], dtype=np.int16)
        out["level"] = np.array(b["level"], dtype=np.int16)
        out["g"] = np.array(b["g"], dtype=np.int64)
        out["frac"] = np.array(b["frac"], dtype=np.float64)
        out["direction"] = np.array(b["direction"], dtype=np.int8)
        if with_cause:
            out["cause"] = np.array(b["cause"], dtype=str)
        return out

    return {
        "confirmed": _pack(buckets["confirmed"]),
        "failed": _pack(buckets["failed"]),
        "unresolved": _pack(buckets["unresolved"], with_cause=True),
        "from_start": _pack(buckets["from_start"]),
        "pending": _pack(buckets["pending"]),
    }


def excursions(
    result: StatisticsResult,
    item: str,
    level: int,
    home: Union[str, int] = "release",
    field: int = 0,
) -> Dict[str, np.ndarray]:
    """Extract intervals on the side other than ``home`` for one level.

    **Estimator.**  Reconstructs the intervals of ``level`` from the
    exploratory streams and selects every interval whose ``side`` differs from
    the track's home side.  ``duration_s`` is
    ``elapsed(begin_g, begin_frac, eval_end_g, eval_end_frac) * dt`` in
    seconds; ``max_offset`` is the largest streamed positive offset with at
    least one pass during the interval (``0.0`` when none was passed).

    **Denominator.**  Tracks in the exploratory streams for ``field`` that
    have a defined home side.  With ``home="release"``, a track's home side is
    the side of its ``release`` interval (tracks whose field value at release
    was non-finite or absent are omitted).  On a store written with
    ``stream.sample < 1``, the result covers the hash-sampled particles only.

    **Censoring rule.**  An excursion is uncensored (``censored == False``)
    only when it ends by crossing back across ``level``
    (``end_kind == "crossing"``).  Intervals ended by ``gap``, ``beached``,
    ``outside``, ``expired`` or the end of the track (``open`` at ``(S + 1, 0.0)``, per job
    in a jobs-merged store) are right-censored (``censored == True``).

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``field_events`` item with ``values`` and ``status`` streams.
    level : int
        Index into the item's ``level`` coordinate.
    home : {"release", -1, 1}, default "release"
        Home side: ``"release"`` uses each track's side at release; ``-1``
        (below the level) or ``1`` (at or above the level) fixes it for all
        tracks.
    field : int, default 0
        Entry index into the item's ``field`` coordinate.

    Returns
    -------
    dict
        Pandas-free dict of 1-D arrays: ``job`` (on jobs-merged stores),
        ``particle``, ``begin_g``, ``begin_frac``, ``begin_kind``, ``end_g``,
        ``end_frac``, ``end_kind``, ``side``, ``duration_s``, ``max_offset``,
        ``censored``.

    Raises
    ------
    ValueError
        Unknown item, missing streams, invalid ``level``, ``field`` or
        ``home``.
    """
    if home == "release":
        fixed_home: Optional[int] = None
    elif not isinstance(home, bool) and isinstance(home, (int, np.integer)) and int(home) in (-1, 1):
        fixed_home = int(home)
    else:
        raise ValueError(
            f"statistics item {item!r}: invalid home {home!r}; valid: 'release', -1, 1"
        )

    ds, is_jobs = _require_field_events_streams(result, item)
    valid_levels = list(range(int(ds.sizes["level"])))
    valid_fields = [int(x) for x in ds.coords["field"].values.tolist()]
    k = _validate_int_choice("level", level, valid_levels, item)
    e = _validate_int_choice("field", field, valid_fields, item)
    level_val = float(ds.coords["level"].values[k])
    val_to_pairs, _ = _pair_lookup_for_level(ds, k)
    fwd = result.clock.direction > 0
    dt = float(result.clock.dt)
    default_s, per_job_s = _censor_steps(result, is_jobs)

    jobs_out: List[int] = []
    parts_out: List[int] = []
    bg_out: List[int] = []
    bf_out: List[float] = []
    bk_out: List[str] = []
    eg_out: List[int] = []
    ef_out: List[float] = []
    ek_out: List[str] = []
    side_out: List[int] = []
    dur_out: List[float] = []
    moff_out: List[float] = []
    cens_out: List[bool] = []

    for (jb, pid, _fe), vg, sg in _iter_stream_tracks(result, item, is_jobs, field_filter=e):
        censor_g = (per_job_s[jb] if is_jobs else default_s) + 1
        ivs = _reconstruct_intervals(vg, sg, level_val, val_to_pairs, fwd, censor_g)
        if not ivs:
            continue
        if fixed_home is None:
            rel_iv = next((iv for iv in ivs if iv.begin_kind == "release"), None)
            if rel_iv is None:
                continue
            home_side = rel_iv.side
        else:
            home_side = fixed_home
        for iv in ivs:
            if iv.side == home_side:
                continue
            if iv.end_kind in ("beached", "outside", "expired"):
                eval_g, eval_f = iv.end_g + 1, 0.0
            else:
                eval_g, eval_f = iv.end_g, iv.end_frac
            dur_s = elapsed(iv.begin_g, iv.begin_frac, eval_g, eval_f) * dt
            max_off = 0.0
            for is_pass, dd, *_rest in iv.events:
                if is_pass and dd > max_off:
                    max_off = dd
            if is_jobs:
                jobs_out.append(jb)
            parts_out.append(pid)
            bg_out.append(iv.begin_g)
            bf_out.append(iv.begin_frac)
            bk_out.append(iv.begin_kind)
            eg_out.append(iv.end_g)
            ef_out.append(iv.end_frac)
            ek_out.append(iv.end_kind)
            side_out.append(iv.side)
            dur_out.append(dur_s)
            moff_out.append(max_off)
            cens_out.append(iv.end_kind != "crossing")

    out: Dict[str, np.ndarray] = {}
    if is_jobs:
        out["job"] = np.array(jobs_out, dtype=np.int64)
    out.update({
        "particle": np.array(parts_out, dtype=np.int64),
        "begin_g": np.array(bg_out, dtype=np.int64),
        "begin_frac": np.array(bf_out, dtype=np.float64),
        "begin_kind": np.array(bk_out, dtype=str),
        "end_g": np.array(eg_out, dtype=np.int64),
        "end_frac": np.array(ef_out, dtype=np.float64),
        "end_kind": np.array(ek_out, dtype=str),
        "side": np.array(side_out, dtype=np.int8),
        "duration_s": np.array(dur_out, dtype=np.float64),
        "max_offset": np.array(moff_out, dtype=np.float64),
        "censored": np.array(cens_out, dtype=bool),
    })
    return out


# ---------------------------------------------------------------------------
# Kaplan–Meier survival curve
# ---------------------------------------------------------------------------

def survival(durations: ArrayLike, censored: ArrayLike) -> Dict[str, Any]:
    """Kaplan–Meier product-limit survival estimator for right-censored durations.

    **Estimator.**  At each distinct uncensored event time ``t_i`` (ascending),
    ``S(t_i) = prod_{j <= i} (1 - d_j / n_j)`` where ``d_j`` is the count of
    uncensored events at ``t_j`` and ``n_j`` is the count of observations at
    risk at ``t_j``.

    **Denominator.**  ``at_risk[i] = n_i``, the number of observations
    (uncensored or censored) with ``duration >= t_i``; ``censored_fraction`` is
    ``sum(censored) / len(durations)`` (``NaN`` when ``durations`` is empty).

    **Censoring rule.**  Standard right-censoring tie convention: observations
    censored at ``t_i`` remain in the risk set at ``t_i`` and leave the risk
    set immediately after ``t_i``; times with censored observations only do
    not produce a step in ``time`` / ``survival``.

    Parameters
    ----------
    durations : array_like
        1-D non-negative finite durations.
    censored : array_like
        1-D boolean array of the same length (``True`` = right-censored).

    Returns
    -------
    dict
        ``{"time", "survival", "at_risk", "events", "censored_fraction"}``.

    Raises
    ------
    ValueError
        Shape mismatch, non-1-D inputs, non-finite or negative durations.
    """
    dur = np.asarray(durations, dtype=np.float64)
    cens = np.asarray(censored, dtype=bool)
    if dur.ndim != 1 or cens.ndim != 1 or dur.shape != cens.shape:
        raise ValueError(
            f"survival: durations {dur.shape} and censored {cens.shape} must be 1-D "
            "arrays of equal length"
        )
    if dur.size and (not np.all(np.isfinite(dur)) or np.any(dur < 0.0)):
        raise ValueError("survival: durations must be finite and >= 0")

    n = int(dur.size)
    if n == 0:
        return {
            "time": np.empty(0, dtype=np.float64),
            "survival": np.empty(0, dtype=np.float64),
            "at_risk": np.empty(0, dtype=np.int64),
            "events": np.empty(0, dtype=np.int64),
            "censored_fraction": float("nan"),
        }

    cens_frac = float(np.count_nonzero(cens)) / float(n)
    ev_dur = dur[~cens]
    if ev_dur.size == 0:
        return {
            "time": np.empty(0, dtype=np.float64),
            "survival": np.empty(0, dtype=np.float64),
            "at_risk": np.empty(0, dtype=np.int64),
            "events": np.empty(0, dtype=np.int64),
            "censored_fraction": cens_frac,
        }

    event_times, event_counts = np.unique(ev_dur, return_counts=True)
    sorted_all = np.sort(dur)
    at_risk = (n - np.searchsorted(sorted_all, event_times, side="left")).astype(np.int64)
    events = event_counts.astype(np.int64)
    factors = (at_risk - events).astype(np.float64) / at_risk.astype(np.float64)
    surv = np.cumprod(factors)
    return {
        "time": event_times.astype(np.float64),
        "survival": surv.astype(np.float64),
        "at_risk": at_risk,
        "events": events,
        "censored_fraction": cens_frac,
    }


# ---------------------------------------------------------------------------
# Eddy kinetic energy from a sums item
# ---------------------------------------------------------------------------

def _div_or_nan(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
    out = np.full(denom.shape, np.nan, dtype=np.float64)
    nz = denom != 0.0
    out[nz] = num[nz] / denom[nz]
    return out


def eke(
    result: StatisticsResult,
    item: str,
    about: str = "reference",
):
    """Eddy kinetic energy (m^2 s^-2) from a ``sums`` item.

    **Estimator.**
    - ``about="reference"``:
      ``(sum_u_eddy__u_eddy * q_u**2 + sum_v_eddy__v_eddy * q_v**2) / (2 * n)``,
      using each component's own quantum from the item's ``quantities``
      attribute (equivalent to
      ``(moment_u_eddy__u_eddy + moment_v_eddy__v_eddy) / 2``).
    - ``about="lagrangian_mean"``:
      ``(cov_u__u + cov_v__v) / 2`` computed from ``sum_u``, ``sum_v``,
      ``sum_u__u``, ``sum_v__v`` and ``n`` using each component's own quantum.

    **Denominator.**  ``n`` (matched valid particle-steps in each bin); bins
    with ``n == 0`` return ``NaN``.

    **Censoring rule.**  Follows the ``sums`` item's ``min_follow_up_days``
    and ``every_steps`` sampling; invalid or out-of-bound samples excluded
    into ``invalid`` / ``beyond`` do not enter ``n`` or the sums.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``sums`` item in ``result``.
    about : {"reference", "lagrangian_mean"}, default "reference"
        Mean flow relative to which EKE is computed.

    Returns
    -------
    xarray.DataArray
        float64 EKE with the dims and coordinates of ``n`` and
        ``units="m2 s-2"``.

    Raises
    ------
    ValueError
        Unknown ``about``, unknown or non-``sums`` item, or a missing
        required sum array or quantity quantum.
    """
    import xarray as xr

    if about not in ("reference", "lagrangian_mean"):
        raise ValueError(
            f"eke: unknown about {about!r}; valid: reference, lagrangian_mean"
        )
    if item not in result.items:
        valid = ", ".join(sorted(result.items)) or "none"
        raise ValueError(
            f"statistics item {item!r}: not found in {result.path}; valid: {valid}"
        )
    icfg = _item_config_map(result).get(item, {})
    if icfg.get("type") != "sums":
        raise ValueError(
            f"statistics item {item!r}: eke requires a 'sums' item, got {icfg.get('type')!r}"
        )

    ds = result.items[item]
    qinfo = ds.attrs.get("quantities") or {}

    if about == "reference":
        needed = ("n", "sum_u_eddy__u_eddy", "sum_v_eddy__v_eddy")
        missing = [a for a in needed if a not in ds]
        if missing:
            raise ValueError(
                f"statistics item {item!r}: eke(about='reference') requires "
                f"{', '.join(needed)}; missing: {', '.join(missing)}"
            )
        for qname in ("u_eddy", "v_eddy"):
            if qname not in qinfo:
                raise ValueError(
                    f"statistics item {item!r}: eke(about='reference') requires "
                    f"quantities attribute entry {qname!r}"
                )
        q_u = float(qinfo["u_eddy"]["quantum"])
        q_v = float(qinfo["v_eddy"]["quantum"])
        n = np.asarray(ds["n"].values, dtype=np.float64)
        suu = np.asarray(ds["sum_u_eddy__u_eddy"].values, dtype=np.float64)
        svv = np.asarray(ds["sum_v_eddy__v_eddy"].values, dtype=np.float64)
        vals = _div_or_nan(suu * (q_u ** 2) + svv * (q_v ** 2), 2.0 * n)
    else:
        needed = ("n", "sum_u", "sum_v", "sum_u__u", "sum_v__v")
        missing = [a for a in needed if a not in ds]
        if missing:
            raise ValueError(
                f"statistics item {item!r}: eke(about='lagrangian_mean') requires "
                f"{', '.join(needed)}; missing: {', '.join(missing)}"
            )
        for qname in ("u", "v"):
            if qname not in qinfo:
                raise ValueError(
                    f"statistics item {item!r}: eke(about='lagrangian_mean') requires "
                    f"quantities attribute entry {qname!r}"
                )
        q_u = float(qinfo["u"]["quantum"])
        q_v = float(qinfo["v"]["quantum"])
        n = np.asarray(ds["n"].values, dtype=np.float64)
        mu = _div_or_nan(np.asarray(ds["sum_u"].values, dtype=np.float64) * q_u, n)
        mv = _div_or_nan(np.asarray(ds["sum_v"].values, dtype=np.float64) * q_v, n)
        muu = _div_or_nan(np.asarray(ds["sum_u__u"].values, dtype=np.float64) * (q_u ** 2), n)
        mvv = _div_or_nan(np.asarray(ds["sum_v__v"].values, dtype=np.float64) * (q_v ** 2), n)
        vals = 0.5 * ((muu - mu * mu) + (mvv - mv * mv))

    n_da = ds["n"]
    return xr.DataArray(
        vals,
        dims=n_da.dims,
        coords=n_da.coords,
        name="eke",
        attrs={"units": "m2 s-2", "about": about, "denominator": "n"},
    )


# ---------------------------------------------------------------------------
# Cross-store comparison
# ---------------------------------------------------------------------------

def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _short(value: Any) -> str:
    text = "(missing)" if value is _MISSING else repr(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _difference(a: Any, b: Any, path: str) -> Tuple[str, Any, Any]:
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


def _prov_sha(prov: Mapping[str, Any], key: str, store_path: str) -> str:
    entry = prov.get(key)
    if not isinstance(entry, dict) or "sha256" not in entry:
        raise ValueError(
            f"compare_statistics: {store_path} lacks input_provenance entry {key!r}"
        )
    return str(entry["sha256"])


def _reduce_store_config(result: StatisticsResult) -> Dict[str, Any]:
    """Reduce a store's ``statistics_config`` and ``input_provenance`` to the
    comparable definitions: strip ``pending_capacity`` and replace file paths
    with their SHA-256 digests."""
    cfg = json.loads(result.attrs["statistics_config"])
    prov = json.loads(result.attrs.get("input_provenance") or "{}")
    spath = result.path

    grids: Dict[str, Any] = {}
    for n, g in (cfg.get("grids") or {}).items():
        gc = dict(g)
        if gc.get("file") is not None:
            gc["file"] = _prov_sha(prov, f"grids.{n}", spath)
        grids[n] = gc

    labels: Dict[str, Any] = {}
    for n, s in (cfg.get("labels") or {}).items():
        sc = dict(s)
        if sc.get("file") is not None:
            sc["file"] = _prov_sha(prov, f"labels.{n}", spath)
        if sc.get("polygons") is not None:
            sc["polygons"] = _prov_sha(prov, f"labels.{n}", spath)
        labels[n] = sc

    fields: Dict[str, Any] = {}
    for n, f in (cfg.get("fields") or {}).items():
        fc = dict(f)
        if fc.get("file") is not None:
            fc["file"] = _prov_sha(prov, f"fields.{n}", spath)
        fields[n] = fc

    references: Dict[str, Any] = {}
    for n, r in (cfg.get("references") or {}).items():
        rc = dict(r)
        if rc.get("file") is not None:
            rc["file"] = _prov_sha(prov, f"references.{n}", spath)
        references[n] = rc

    weights = cfg.get("weights")
    if isinstance(weights, dict):
        prop = weights.get("property")
        weights = {"quantum": weights.get("quantum"), "units": weights.get("units")}
        if prop is not None:                   # max only bounds the integers: not compared
            weights["property"] = prop

    pairs = cfg.get("pairs")
    if isinstance(pairs, dict):
        pairs = {"max_cluster": pairs.get("max_cluster")}

    classes = cfg.get("classes")
    if isinstance(classes, dict):
        classes = {"count": classes.get("count"), "seed": classes.get("seed")}

    items: Dict[str, Any] = {}
    for it in cfg.get("items") or []:
        ic = dict(it)
        opts = dict(ic.get("options") or {})
        opts.pop("pending_capacity", None)
        if ic.get("type") == "crossings" and isinstance(opts.get("lines"), dict):
            lines = dict(opts["lines"])
            if lines.get("file") is not None:
                lines["file"] = _prov_sha(prov, f"lines.{ic['name']}", spath)
            opts["lines"] = lines
        ic["options"] = opts
        items[str(ic["name"])] = ic

    return {
        "grids": grids,
        "labels": labels,
        "depth_bins": dict(cfg.get("depth_bins") or {}),
        "age_bins": dict(cfg.get("age_bins") or {}),
        "windows": dict(cfg.get("windows") or {}),
        "cohorts": cfg.get("cohorts"),
        "weights": weights,
        "pairs": pairs,
        "classes": classes,
        "quantities": dict(cfg.get("quantities") or {}),
        "beyond_max": cfg.get("beyond_max"),
        "fields": fields,
        "references": references,
        "items": items,
    }


def compare_statistics(
    paths: Sequence[Union[str, os.PathLike]],
    names: Optional[Sequence[str]] = None,
    *,
    items: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compare statistics stores side by side and stack their items on ``run``.

    **Estimator.**  Opens each store with
    :func:`~kelp.statistics.read.open_statistics`, verifies that their
    statistics definitions and file-input SHA-256 provenances agree, aligns
    each item dataset by coordinate value (outer join), and concatenates them
    along a new ``run`` dimension.

    **Denominator.**  Each run keeps its own counts, weights and
    ``steps_in_window`` denominators along the ``run`` axis.

    **Censoring rule.**  Preserves each store's own censoring and coverage;
    coordinate bins present in only a subset of runs are filled with ``NaN``
    on outer alignment.

    Compared definitions (any mismatch raises ``ValueError`` with the dotted
    key and both values): ``items`` (with inline lines, minus
    ``pending_capacity``), ``grids``, ``labels``, ``depth_bins``,
    ``age_bins``, ``windows``, ``cohorts``, ``weights`` (quantum, units
    and the property of a dynamic weight, not its ``max``),
    ``pairs`` (``max_cluster``; the cluster seed column is not compared),
    ``classes`` (``count`` and ``seed``),
    ``quantities``, ``beyond_max``, ``fields``, ``references``, and the
    SHA-256 provenance of every file-backed input (paths themselves are
    ignored).  Never compared: ``output_path``, ``max_memory_gb``,
    ``trajectories``, ``job``, ``headroom``, ``end_record``, ``seed_grid``,
    ``groups`` (the groups file path
    and SHA-256; differing ``group`` coordinate values on an item are refused
    by coordinate alignment), the run configuration or the forcing data.
    Stores of formats 1 and 2 may be mixed: items present in every store are
    stacked; an item missing in one store is refused by name when formats match
    or when named in ``items``.

    Parameters
    ----------
    paths : sequence of path-like
        Statistics store directories to compare (at least one).
    names : sequence of str, optional
        Coordinate values for the ``run`` dimension (defaults to
        ``[str(p) for p in paths]``).
    items : sequence of str, optional
        Explicit item names to compare and stack; every named item must exist
        in every store.

    Returns
    -------
    dict
        Item name -> :class:`xarray.Dataset` stacked along ``run``.

    Raises
    ------
    ValueError
        Empty ``paths``, mismatched ``names``, incompatible statistics
        definitions or input provenances, or an item missing from a store.
    """
    import xarray as xr

    path_list = [str(p) for p in paths]
    if not path_list:
        raise ValueError("compare_statistics: paths must be non-empty")
    if names is None:
        run_names = list(path_list)
    else:
        run_names = [str(n) for n in names]
        if len(run_names) != len(path_list):
            raise ValueError(
                f"compare_statistics: len(names) ({len(run_names)}) must equal "
                f"len(paths) ({len(path_list)})"
            )
        if len(set(run_names)) != len(run_names):
            raise ValueError(f"compare_statistics: duplicate names in {run_names!r}")

    results = [open_statistics(p) for p in path_list]
    reduced = [_reduce_store_config(r) for r in results]
    formats = {int(r.attrs["kelp_statistics_format"]) for r in results}
    mixed_formats = len(formats) > 1

    # Resolve target items and refuse missing items by name
    if items is not None:
        target_items = [str(x) for x in items]
        for name in target_items:
            for r, red in zip(results, reduced):
                if name not in red["items"] or name not in r.items:
                    raise ValueError(
                        f"compare_statistics: item {name!r} is missing from {r.path}"
                    )
    elif not mixed_formats:
        ref_items = list(reduced[0]["items"].keys())
        ref_set = set(ref_items)
        for r, red in zip(results[1:], reduced[1:]):
            other_set = set(red["items"].keys())
            missing_in_other = [n for n in ref_items if n not in other_set]
            if missing_in_other:
                raise ValueError(
                    f"compare_statistics: item {missing_in_other[0]!r} is missing from {r.path}"
                )
            missing_in_ref = [n for n in red["items"] if n not in ref_set]
            if missing_in_ref:
                raise ValueError(
                    f"compare_statistics: item {missing_in_ref[0]!r} is missing from "
                    f"{results[0].path}"
                )
        target_items = ref_items
    else:
        target_items = [
            name for name in reduced[0]["items"]
            if all(name in red["items"] and name in r.items
                   for r, red in zip(results[1:], reduced[1:]))
        ]
        if not target_items:
            all_names = sorted({n for red in reduced for n in red["items"]})
            raise ValueError(
                "compare_statistics: no shared items across stores; items present: "
                f"{', '.join(all_names) or 'none'}"
            )

    # Compare definitions against store 0
    ref_red = reduced[0]
    ref_path = results[0].path

    def _check_val(sec_path: str, va: Any, vb: Any, other_path: str) -> None:
        if _canonical_json(va) != _canonical_json(vb):
            dpath, xa, xb = _difference(va, vb, sec_path)
            raise ValueError(
                f"compare_statistics: {ref_path} and {other_path} differ in {dpath} "
                f"({_short(xa)} and {_short(xb)})"
            )

    strict_all = (not mixed_formats) and (items is None)
    for other_res, other_red in zip(results[1:], reduced[1:]):
        opath = other_res.path
        _check_val("cohorts", ref_red["cohorts"], other_red["cohorts"], opath)
        _check_val("weights", ref_red["weights"], other_red["weights"], opath)
        _check_val("statistics.pairs", ref_red["pairs"], other_red["pairs"], opath)
        _check_val("statistics.classes", ref_red["classes"], other_red["classes"], opath)
        if strict_all:
            _check_val("beyond_max", ref_red["beyond_max"], other_red["beyond_max"], opath)
        elif ref_red["beyond_max"] is not None and other_red["beyond_max"] is not None:
            _check_val("beyond_max", ref_red["beyond_max"], other_red["beyond_max"], opath)

        for sec in _COMPARED_MAPS:
            if strict_all:
                _check_val(sec, ref_red[sec], other_red[sec], opath)
            else:
                shared_keys = sorted(set(ref_red[sec]) & set(other_red[sec]))
                for k in shared_keys:
                    _check_val(f"{sec}.{k}", ref_red[sec][k], other_red[sec][k], opath)

        for name in target_items:
            _check_val(f"items.{name}", ref_red["items"][name], other_red["items"][name], opath)

    # Stack each target item dataset along the run dimension
    run_var = xr.Variable("run", np.asarray(run_names))
    out: Dict[str, Any] = {}
    for name in target_items:
        dsets = [r.items[name] for r in results]
        if any("group" in d.coords for d in dsets):
            ref_g = (np.asarray(dsets[0].coords["group"].values)
                     if "group" in dsets[0].coords else None)
            for other_res, d in zip(results[1:], dsets[1:]):
                oth_g = (np.asarray(d.coords["group"].values)
                         if "group" in d.coords else None)
                if ref_g is None or oth_g is None or not np.array_equal(ref_g, oth_g):
                    raise ValueError(
                        f"compare_statistics: item {name!r}: group coordinate differs "
                        f"between {ref_path} ({None if ref_g is None else ref_g.tolist()}) "
                        f"and {other_res.path} ({None if oth_g is None else oth_g.tolist()})"
                    )
        stacked = xr.concat(
            dsets,
            dim=run_var,
            data_vars="all",
            coords="different",
            join="outer",
            compat="equals",
            combine_attrs="override",
        )
        out[name] = stacked
    return out


# ---------------------------------------------------------------------------
# Region helpers: first_stay_survival, stays, transit_times, connectivity
# ---------------------------------------------------------------------------

def _require_item(result: StatisticsResult, item: str, expected_type: str, caller: str):
    """Validate that ``item`` exists in ``result`` and has ``expected_type``."""
    if item not in result.items:
        valid = ", ".join(sorted(result.items)) or "none"
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"item not found; valid: {valid}"
        )
    icfg = _item_config_map(result).get(item, {})
    itype = icfg.get("type")
    if itype != expected_type:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller} requires a "
            f"{expected_type!r} item, got {itype!r}"
        )
    return result.items[item]


def _resolve_region(
    result: StatisticsResult,
    ds: Any,
    region: Union[int, Tuple[int, int]],
    item: str,
    caller: str,
    arg_name: str = "region",
) -> int:
    """Resolve a region index or ``(layer, label)`` pair against a ``regions`` dataset."""
    n_regions = int(ds.sizes["region"])
    rlay = np.asarray(ds.coords["region_layer"].values, dtype=np.int64)
    rlab = np.asarray(ds.coords["region_label"].values, dtype=np.int64)
    if not isinstance(region, bool) and isinstance(region, (int, np.integer)):
        idx = int(region)
        if 0 <= idx < n_regions:
            return idx
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"{arg_name} {idx} is out of range; valid: 0 .. {n_regions - 1}"
        )
    if (isinstance(region, (tuple, list)) and len(region) == 2
            and not isinstance(region[0], bool) and not isinstance(region[1], bool)
            and isinstance(region[0], (int, np.integer))
            and isinstance(region[1], (int, np.integer))):
        lay, lab = int(region[0]), int(region[1])
        matches = np.flatnonzero((rlay == lay) & (rlab == lab))
        if matches.size == 1:
            return int(matches[0])
        n_layers = int(rlay.max()) + 1 if rlay.size else 0
        n_labels = int(rlab.max()) + 1 if rlab.size else 0
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"{arg_name} ({lay}, {lab}) is out of range; "
            f"valid: layer in 0 .. {n_layers - 1}, label in 0 .. {n_labels - 1}"
        )
    raise ValueError(
        f"statistics store {result.path}: item {item!r}: {caller}: "
        f"{arg_name} must be an integer index or (layer, label) pair, got {region!r}"
    )


def _has_unnamed_stream(result: StatisticsResult, item: str) -> bool:
    streams = result.record.get("streams") or {}
    return stream_id(item, None) in streams


def _reconstruct_region_stays(
    result: StatisticsResult,
    item: str,
    *,
    region_filter: Optional[int] = None,
    caller: str = "stays",
) -> Tuple[Dict[str, np.ndarray], bool]:
    """Reconstruct every region stay from the item's rows and open-stay table.

    Returns ``(stays_dict, is_jobs)`` where ``stays_dict`` holds ``particle``,
    ``job`` (when ``is_jobs``), ``region``, ``entry_n``, ``exit_n`` (``-1``
    when open), ``source``, ``cause`` (``-1`` when open) and ``censor_n``
    (``last_covered_step + 1`` of the track's own job).
    """
    ds = _require_item(result, item, "regions", caller)
    if not _has_unnamed_stream(result, item):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            "region rows are not present in this store; valid: a regions item run with log: true"
        )
    is_jobs = result.attrs.get("merged_kind") == "jobs"
    default_s, per_job_s = _censor_steps(result, is_jobs)

    jobs_out: List[int] = []
    parts_out: List[int] = []
    regs_out: List[int] = []
    en_out: List[int] = []
    ex_out: List[int] = []
    src_out: List[int] = []
    cause_out: List[int] = []
    cens_n_out: List[int] = []

    emitted_open: set = set()
    cur_key: Optional[Tuple[int, int, int, int]] = None
    open_entry: Optional[Tuple[int, int]] = None

    def _flush_open() -> None:
        nonlocal open_entry
        if open_entry is None or cur_key is None:
            return
        jb, pid, _lay, reg = cur_key
        censor_n = (per_job_s[jb] if is_jobs else default_s) + 1
        en_val, src_val = open_entry
        if is_jobs:
            jobs_out.append(jb)
        parts_out.append(pid)
        regs_out.append(reg)
        en_out.append(en_val)
        ex_out.append(-1)
        src_out.append(src_val)
        cause_out.append(-1)
        cens_n_out.append(censor_n)
        emitted_open.add((jb, pid, reg))
        open_entry = None

    for block in result.rows(item):
        n_rows = int(block["particle"].size)
        if n_rows == 0:
            continue
        reg_col = block["region"]
        if region_filter is not None:
            m = reg_col == region_filter
            if not m.any():
                continue
            p_col = block["particle"][m]
            lay_col = block["layer"][m]
            reg_col = reg_col[m]
            g_col = block["g"][m]
            frac_col = block["frac"][m]
            kind_col = block["kind"][m]
            code_col = block["code"][m]
            jb_col = block["job"][m] if is_jobs else None
        else:
            p_col = block["particle"]
            lay_col = block["layer"]
            g_col = block["g"]
            frac_col = block["frac"]
            kind_col = block["kind"]
            code_col = block["code"]
            jb_col = block["job"] if is_jobs else None

        n_col = g_col.astype(np.int64) + np.rint(frac_col).astype(np.int64)
        for i in range(int(p_col.size)):
            jb = int(jb_col[i]) if jb_col is not None else -1
            key = (jb, int(p_col[i]), int(lay_col[i]), int(reg_col[i]))
            if key != cur_key:
                _flush_open()
                cur_key = key
            kind = int(kind_col[i])
            n_val = int(n_col[i])
            code = int(code_col[i])
            if kind == KIND_ENTRY:
                open_entry = (n_val, code)
            elif kind == KIND_EXIT:
                if open_entry is not None:
                    en_val, src_val = open_entry
                    open_entry = None
                    censor_n = (per_job_s[jb] if is_jobs else default_s) + 1
                    if is_jobs:
                        jobs_out.append(jb)
                    parts_out.append(key[1])
                    regs_out.append(key[3])
                    en_out.append(en_val)
                    ex_out.append(n_val)
                    src_out.append(src_val)
                    cause_out.append(code)
                    cens_n_out.append(censor_n)
    _flush_open()

    # Cross-check open-stay table for any open stay whose entry preceded this store (e.g. unmerged leg)
    if item in result._tables and "_set" in result._tables:
        tab = result.table(item)
        set_tab = result.table("_set")
        if "open_region" in tab:
            open_reg = np.asarray(tab["open_region"].values, dtype=np.int64)
            open_en = np.asarray(tab["open_entry_n"].values, dtype=np.int64)
            open_src = np.asarray(tab["open_source"].values, dtype=np.int64)
            last_cov = np.asarray(tab["last_covered_step"].values, dtype=np.int64)
            particles = np.asarray(set_tab["particle"].values, dtype=np.int64)
            jobs_col = np.asarray(set_tab["job"].values, dtype=np.int64) if is_jobs else None
            n_regions = int(ds.sizes["region"])
            n_layers = int(open_reg.shape[1]) if open_reg.ndim == 2 else 0
            n_labels = n_regions // n_layers if n_layers > 0 else 0
            for lay in range(n_layers):
                active = np.flatnonzero(open_reg[:, lay] >= 0)
                for idx in active.tolist():
                    lab = int(open_reg[idx, lay])
                    reg = lay * n_labels + lab
                    if region_filter is not None and reg != region_filter:
                        continue
                    jb = int(jobs_col[idx]) if jobs_col is not None else -1
                    pid = int(particles[idx])
                    if (jb, pid, reg) in emitted_open:
                        continue
                    if is_jobs:
                        jobs_out.append(jb)
                    parts_out.append(pid)
                    regs_out.append(reg)
                    en_out.append(int(open_en[idx, lay]))
                    ex_out.append(-1)
                    src_out.append(int(open_src[idx, lay]))
                    cause_out.append(-1)
                    cens_n_out.append(int(last_cov[idx]) + 1)

    out: Dict[str, np.ndarray] = {}
    if is_jobs:
        out["job"] = np.array(jobs_out, dtype=np.int64)
    out.update({
        "particle": np.array(parts_out, dtype=np.int64),
        "region": np.array(regs_out, dtype=np.int32),
        "entry_n": np.array(en_out, dtype=np.int64),
        "exit_n": np.array(ex_out, dtype=np.int64),
        "source": np.array(src_out, dtype=np.int32),
        "cause": np.array(cause_out, dtype=np.int8),
        "censor_n": np.array(cens_n_out, dtype=np.int64),
    })
    return out, is_jobs


def first_stay_survival(
    result: StatisticsResult,
    item: str,
    region: Union[int, Tuple[int, int]],
    by: Optional[str] = "cohort",
) -> Dict[str, Any]:
    """Kaplan–Meier survival curve of first stays in a labelled region.

    **Estimator.**  Computes the product-limit survival curve (:func:`survival`)
    of first-stay durations ``(n_exit - n_entry) * dt`` (seconds) in ``region``,
    read from the item's per-particle table when ``per_particle: true`` was
    recorded and otherwise reconstructed from the event rows and open-stay
    table (``log: true``).

    **Denominator.**  All tracks that entered ``region`` at least once (per
    cohort when ``by="cohort"``, or all tracks when ``by=None``).  Tracks that
    never entered ``region`` are not in ``n``.  With ``by="cohort"``, particles
    without a cohort (``cohort == -1``) belong to no cohort group.

    **Censoring rule.**  A first stay is an uncensored event only when it ended
    with cause ``left``.  A first stay that is still open at the track's last
    covered step (duration to ``last_covered_step + 1``, per job in a
    jobs-merged store) or ended by ``beached``, ``outside`` or ``expired`` is
    right-censored; the counts ``censored_open``, ``censored_beached`` and
    ``censored_outside`` (and ``censored_expired`` when the item's ``cause``
    coordinate holds ``expired``: a store written with ``time.max_age_days``)
    are returned alongside ``censored_fraction`` and ``n``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``regions`` item in ``result``.
    region : int or (int, int)
        Region index on the ``region`` dimension or ``(layer, label)`` pair.
    by : {"cohort", None}, default "cohort"
        Group survival curves by cohort index (``"cohort"``) or pool all
        tracks into one curve (``None``).

    Returns
    -------
    dict
        When ``by=None``: dict with ``time`` (seconds), ``survival``,
        ``at_risk``, ``events``, ``censored_fraction``, ``n``,
        ``censored_open``, ``censored_beached``, ``censored_outside`` (and
        ``censored_expired`` on a store with the expired cause).
        When ``by="cohort"``: mapping ``cohort_index -> dict`` with the same
        keys for every cohort in ``tables/_set``.

    Raises
    ------
    ValueError
        Unknown item or non-``regions`` item, out-of-range ``region``, invalid
        ``by``, missing cohorts when ``by="cohort"``, or neither
        ``per_particle`` nor ``log`` present in the store.
    """
    if by not in (None, "cohort"):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: first_stay_survival: "
            f"unknown by {by!r}; valid: 'cohort', None"
        )
    ds = _require_item(result, item, "regions", "first_stay_survival")
    reg_idx = _resolve_region(result, ds, region, item, "first_stay_survival")
    dt = float(result.clock.dt)

    set_tab = result.table("_set") if "_set" in result._tables else None
    n_cohorts = 0
    if by == "cohort":
        if set_tab is None or "cohort" not in set_tab:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: first_stay_survival(by='cohort') "
                "requires cohorts in tables/_set; pass by=None or configure statistics.cohorts"
            )
        n_cohorts = int(set_tab.sizes["cohort"])

    tab = result.table(item) if item in result._tables else None
    has_table = tab is not None and "first_entry_n" in tab

    if has_table:
        entries = np.asarray(tab["entries"].values[:, reg_idx], dtype=np.int64)
        has = entries > 0
        n_entry = np.asarray(tab["first_entry_n"].values[has, reg_idx], dtype=np.int64)
        n_exit = np.asarray(tab["first_exit_n"].values[has, reg_idx], dtype=np.int64)
        cause = np.asarray(tab["first_cause"].values[has, reg_idx], dtype=np.int64)
        censor_n = np.asarray(tab["last_covered_step"].values[has], dtype=np.int64) + 1
        coh_sel = (
            np.asarray(set_tab["cohort"].values[has], dtype=np.int64)
            if by == "cohort" else None
        )
    else:
        if not _has_unnamed_stream(result, item):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: first_stay_survival requires "
                "either per_particle: true or log: true in the store"
            )
        raw, is_jobs = _reconstruct_region_stays(
            result, item, region_filter=reg_idx, caller="first_stay_survival",
        )
        # Keep the earliest stay (smallest entry_n) per track
        first_by_track: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
        jb_arr = raw["job"] if is_jobs else None
        p_arr = raw["particle"]
        en_arr = raw["entry_n"]
        ex_arr = raw["exit_n"]
        ca_arr = raw["cause"]
        cn_arr = raw["censor_n"]
        for i in range(int(p_arr.size)):
            tk = (int(jb_arr[i]) if jb_arr is not None else -1, int(p_arr[i]))
            en_v = int(en_arr[i])
            prev = first_by_track.get(tk)
            if prev is None or en_v < prev[0]:
                first_by_track[tk] = (en_v, int(ex_arr[i]), int(ca_arr[i]), int(cn_arr[i]))
        tracks = list(first_by_track.keys())
        n_entry = np.array([first_by_track[t][0] for t in tracks], dtype=np.int64)
        n_exit = np.array([first_by_track[t][1] for t in tracks], dtype=np.int64)
        cause = np.array([first_by_track[t][2] for t in tracks], dtype=np.int64)
        censor_n = np.array([first_by_track[t][3] for t in tracks], dtype=np.int64)
        if by == "cohort":
            assert set_tab is not None
            sp = np.asarray(set_tab["particle"].values, dtype=np.int64)
            sc = np.asarray(set_tab["cohort"].values, dtype=np.int64)
            if is_jobs:
                sj = np.asarray(set_tab["job"].values, dtype=np.int64)
                cmap = {(int(j), int(p)): int(c) for j, p, c in zip(sj.tolist(), sp.tolist(), sc.tolist())}
            else:
                cmap = {(-1, int(p)): int(c) for p, c in zip(sp.tolist(), sc.tolist())}
            coh_sel = np.array([cmap.get(t, -1) for t in tracks], dtype=np.int64)
        else:
            coh_sel = None

    is_open = n_exit < 0
    n_end = np.where(is_open, censor_n, n_exit)
    durations = (n_end - n_entry).astype(np.float64) * dt
    is_beached = (~is_open) & (cause == CAUSE_BEACHED)
    is_outside = (~is_open) & (cause == CAUSE_OUTSIDE)
    is_expired = (~is_open) & (cause == CAUSE_EXPIRED)
    censored = is_open | is_beached | is_outside | is_expired
    with_expired = ("cause" in ds.coords
                    and "expired" in [str(c) for c in ds.coords["cause"].values.tolist()])

    def _pack(m: Optional[np.ndarray]) -> Dict[str, Any]:
        if m is None:
            d, c, op, be, ou, ex = (durations, censored, is_open, is_beached, is_outside,
                                    is_expired)
        else:
            d, c = durations[m], censored[m]
            op, be, ou, ex = is_open[m], is_beached[m], is_outside[m], is_expired[m]
        res_km = survival(d, c)
        res_km["n"] = int(d.size)
        res_km["censored_open"] = int(np.count_nonzero(op))
        res_km["censored_beached"] = int(np.count_nonzero(be))
        res_km["censored_outside"] = int(np.count_nonzero(ou))
        if with_expired:
            res_km["censored_expired"] = int(np.count_nonzero(ex))
        return res_km

    if by is None:
        return _pack(None)
    assert coh_sel is not None
    return {c_idx: _pack(coh_sel == c_idx) for c_idx in range(n_cohorts)}


def stays(
    result: StatisticsResult,
    item: str,
    min_days: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Reconstruct region stays from event rows and the open-stay table.

    **Estimator.**  Pairs each track's canonical entry and exit rows per
    ``(layer, region)`` into stays of duration ``(n_exit - n_entry) * dt /
    86400`` days (integer step difference first).  When ``min_days`` is set,
    returns the first stay of each ``(particle, region)`` (or
    ``(job, particle, region)`` in a jobs-merged store) with
    ``duration_days >= min_days``.

    **Denominator.**  Every stay recorded in the item's rows and open-stay
    table (with ``min_days``: tracks and regions with at least one stay
    reaching ``min_days``).

    **Censoring rule.**  Follows :func:`first_stay_survival`: a stay is
    uncensored (``censored == False``) only when it ended with cause ``left``;
    open stays (``exit_n == -1``, ``cause == -1``, duration measured to
    ``last_covered_step + 1`` of the track's own job) and stays ended by
    ``beached``, ``outside`` or ``expired`` have ``censored == True``.  Open stays whose
    lower-bound duration reaches ``min_days`` are included with
    ``censored == True``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``regions`` item run with ``log: true``.
    min_days : float, optional
        Minimum stay duration in days (``>= 0``); when given, keep only the
        first stay per track and region meeting ``duration_days >= min_days``.

    Returns
    -------
    dict of str -> numpy.ndarray
        Arrays ``job`` (on jobs-merged stores), ``particle``, ``region``,
        ``entry_n``, ``exit_n``, ``source``, ``cause``, ``duration_days``,
        ``censored``.

    Raises
    ------
    ValueError
        Unknown or non-``regions`` item, missing rows stream, or invalid
        ``min_days``.
    """
    if min_days is not None:
        try:
            min_d = float(min_days)
        except (TypeError, ValueError):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: stays: "
                f"min_days must be a finite number >= 0, got {min_days!r}"
            ) from None
        if isinstance(min_days, bool) or not math.isfinite(min_d) or min_d < 0.0:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: stays: "
                f"min_days must be a finite number >= 0, got {min_days!r}"
            )
    else:
        min_d = None

    raw, is_jobs = _reconstruct_region_stays(result, item, caller="stays")
    dt = float(result.clock.dt)
    n_entry = raw["entry_n"]
    n_exit = raw["exit_n"]
    cause = raw["cause"]
    censor_n = raw["censor_n"]
    is_open = n_exit < 0
    n_end = np.where(is_open, censor_n, n_exit)
    dur_days = ((n_end - n_entry).astype(np.float64) * dt) / _SECONDS_PER_DAY
    censored = is_open | (cause != CAUSE_LEFT)

    if min_d is not None:
        # Select the first stay (smallest entry_n) per (job, particle, region) with dur_days >= min_d
        jb_arr = raw["job"] if is_jobs else None
        p_arr = raw["particle"]
        r_arr = raw["region"]
        best: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
        for i in range(int(p_arr.size)):
            if dur_days[i] < min_d:
                continue
            key = (int(jb_arr[i]) if jb_arr is not None else -1, int(p_arr[i]), int(r_arr[i]))
            en_v = int(n_entry[i])
            prev = best.get(key)
            if prev is None or en_v < prev[0]:
                best[key] = (en_v, i)
        keep = np.array(sorted(idx for _en, idx in best.values()), dtype=np.int64)
    else:
        keep = np.arange(int(n_entry.size), dtype=np.int64)

    out: Dict[str, np.ndarray] = {}
    if is_jobs:
        out["job"] = raw["job"][keep]
    out.update({
        "particle": raw["particle"][keep],
        "region": raw["region"][keep],
        "entry_n": n_entry[keep],
        "exit_n": n_exit[keep],
        "source": raw["source"][keep],
        "cause": cause[keep],
        "duration_days": dur_days[keep],
        "censored": censored[keep],
    })
    return out


def transit_times(
    result: StatisticsResult,
    item: str,
    origin: Union[int, Tuple[int, int]],
    destination: Union[int, Tuple[int, int]],
    which: str = "last",
) -> Dict[str, Any]:
    """Transit times from exits of ``origin`` to the first later entry into ``destination``.

    **Estimator.**  Orders each track's ``origin`` exits and ``destination``
    entries by step end ``n = g + int(frac)`` independently of the canonical
    region-grouped stream order.  Let ``n_o_first`` be the track's first exit
    of ``origin`` and ``n_d`` its first entry into ``destination`` with
    ``n_d >= n_o_first``.  The transit time is ``(n_d - n_o) * dt`` (seconds;
    also returned in days) where ``n_o`` is the last exit of ``origin`` with
    ``n_o <= n_d`` (``which="last"``, default) or ``n_o_first``
    (``which="first"``).  An exit of ``origin`` and an entry into
    ``destination`` in the same step share one step end and give time ``0.0``.

    **Denominator.**  ``n_exited``: every track (``particle``, or
    ``(job, particle)`` in a jobs-merged store) with at least one exit of
    ``origin``.

    **Censoring rule.**  Tracks that exited ``origin`` and have no entry into
    ``destination`` with ``n_d >= n_o_first`` are right-censored and returned
    under ``not_arrived`` (with their lower-bound elapsed time to
    ``last_covered_step + 1`` of their own job) alongside ``censored_fraction``
    (``len(not_arrived) / n_exited``, ``NaN`` when ``n_exited == 0``).

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``regions`` item run with ``log: true``.
    origin : int or (int, int)
        Origin region index or ``(layer, label)`` pair.
    destination : int or (int, int)
        Destination region index or ``(layer, label)`` pair.
    which : {"last", "first"}, default "last"
        Measure transit time from the last exit of ``origin`` at or before
        ``n_d`` (``"last"``) or from the first exit of ``origin``
        (``"first"``).

    Returns
    -------
    dict
        Arrived arrays ``job`` (on jobs-merged stores), ``particle``,
        ``exit_n``, ``entry_n``, ``transit_time_s``, ``transit_time_days``;
        ``not_arrived`` dict (``job`` on jobs-merged stores, ``particle``,
        ``exit_n``, ``censored_time_s``, ``censored_time_days``); plus
        ``n_exited`` and ``censored_fraction``.

    Raises
    ------
    ValueError
        Unknown or non-``regions`` item, missing rows stream, out-of-range
        ``origin`` or ``destination``, or unknown ``which``.
    """
    if which not in ("last", "first"):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: transit_times: "
            f"unknown which {which!r}; valid: 'last', 'first'"
        )
    ds = _require_item(result, item, "regions", "transit_times")
    if not _has_unnamed_stream(result, item):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: transit_times: "
            "region rows are not present in this store; valid: a regions item run with log: true"
        )
    orig_idx = _resolve_region(result, ds, origin, item, "transit_times", arg_name="origin")
    dest_idx = _resolve_region(result, ds, destination, item, "transit_times", arg_name="destination")
    is_jobs = result.attrs.get("merged_kind") == "jobs"
    default_s, per_job_s = _censor_steps(result, is_jobs)
    dt = float(result.clock.dt)

    arr_jobs: List[int] = []
    arr_parts: List[int] = []
    arr_ex: List[int] = []
    arr_en: List[int] = []
    arr_ts: List[float] = []

    na_jobs: List[int] = []
    na_parts: List[int] = []
    na_ex: List[int] = []
    na_cs: List[float] = []

    cur_track: Optional[Tuple[int, int]] = None
    orig_exits: List[int] = []
    dest_entries: List[int] = []

    def _finish_track() -> None:
        if cur_track is None or not orig_exits:
            return
        jb, pid = cur_track
        orig_exits.sort()
        dest_entries.sort()
        n_o_first = orig_exits[0]
        pos_d = bisect_left(dest_entries, n_o_first)
        if pos_d == len(dest_entries):
            censor_n = (per_job_s[jb] if is_jobs else default_s) + 1
            ref_exit = orig_exits[-1] if which == "last" else n_o_first
            if is_jobs:
                na_jobs.append(jb)
            na_parts.append(pid)
            na_ex.append(ref_exit)
            na_cs.append(float(censor_n - ref_exit) * dt)
            return
        n_d = dest_entries[pos_d]
        if which == "first":
            n_o = n_o_first
        else:
            n_o = orig_exits[bisect_right(orig_exits, n_d) - 1]
        if is_jobs:
            arr_jobs.append(jb)
        arr_parts.append(pid)
        arr_ex.append(n_o)
        arr_en.append(n_d)
        arr_ts.append(float(n_d - n_o) * dt)

    for block in result.rows(item):
        n_rows = int(block["particle"].size)
        if n_rows == 0:
            continue
        reg_col = block["region"]
        kind_col = block["kind"]
        keep = ((reg_col == orig_idx) & (kind_col == KIND_EXIT)) | (
            (reg_col == dest_idx) & (kind_col == KIND_ENTRY)
        )
        if not keep.any():
            continue
        p_col = block["particle"][keep]
        reg_col = reg_col[keep]
        kind_col = kind_col[keep]
        n_col = (block["g"][keep].astype(np.int64)
                 + np.rint(block["frac"][keep]).astype(np.int64))
        jb_col = block["job"][keep] if is_jobs else None
        for i in range(int(p_col.size)):
            tk = (int(jb_col[i]) if jb_col is not None else -1, int(p_col[i]))
            if tk != cur_track:
                _finish_track()
                cur_track = tk
                orig_exits = []
                dest_entries = []
            r_v = int(reg_col[i])
            k_v = int(kind_col[i])
            n_v = int(n_col[i])
            if r_v == orig_idx and k_v == KIND_EXIT:
                orig_exits.append(n_v)
            if r_v == dest_idx and k_v == KIND_ENTRY:
                dest_entries.append(n_v)
    _finish_track()

    arr_ts_a = np.array(arr_ts, dtype=np.float64)
    na_cs_a = np.array(na_cs, dtype=np.float64)
    not_arrived: Dict[str, np.ndarray] = {}
    if is_jobs:
        not_arrived["job"] = np.array(na_jobs, dtype=np.int64)
    not_arrived.update({
        "particle": np.array(na_parts, dtype=np.int64),
        "exit_n": np.array(na_ex, dtype=np.int64),
        "censored_time_s": na_cs_a,
        "censored_time_days": na_cs_a / _SECONDS_PER_DAY,
    })

    n_exited = len(arr_parts) + len(na_parts)
    cens_frac = float(len(na_parts)) / float(n_exited) if n_exited > 0 else float("nan")

    out: Dict[str, Any] = {}
    if is_jobs:
        out["job"] = np.array(arr_jobs, dtype=np.int64)
    out.update({
        "particle": np.array(arr_parts, dtype=np.int64),
        "exit_n": np.array(arr_ex, dtype=np.int64),
        "entry_n": np.array(arr_en, dtype=np.int64),
        "transit_time_s": arr_ts_a,
        "transit_time_days": arr_ts_a / _SECONDS_PER_DAY,
        "not_arrived": not_arrived,
        "n_exited": int(n_exited),
        "censored_fraction": cens_frac,
    })
    return out


def _cohort_sizes(result: StatisticsResult, n_cohorts: int, item: str, caller: str) -> np.ndarray:
    """Count rows of ``tables/_set`` per cohort index ``0 .. n_cohorts - 1``."""
    if "_set" not in result._tables:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            "store has no '_set' table for cohort sizes"
        )
    set_tab = result.table("_set")
    if "cohort" not in set_tab:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            "tables/_set has no 'cohort' column"
        )
    coh = np.asarray(set_tab["cohort"].values, dtype=np.int64)
    valid = (coh >= 0) & (coh < n_cohorts)
    return np.bincount(coh[valid], minlength=n_cohorts).astype(np.int64, copy=False)


def _positions_at_age_impl(
    result: StatisticsResult,
    item: str,
    age_days: float,
    *,
    caller: str,
):
    """Validate and assemble the per-particle positions dataset at one listed age."""
    import xarray as xr

    ds = _require_item(result, item, "snapshots", caller)
    if item not in result._tables:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller} requires a "
            "positions table (run snapshots with per_particle: true)"
        )
    tab = result.table(item)
    for col in ("lon", "lat", "state", "ages_days"):
        if col not in tab:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: {caller}: "
                f"positions table lacks column {col!r}"
            )
    if "_set" not in result._tables:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            "store has no '_set' table"
        )
    set_tab = result.table("_set")
    for col in ("particle", "release_lon", "release_lat", "release_z", "release_n"):
        if col not in set_tab:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: {caller}: "
                f"tables/_set lacks column {col!r}"
            )

    ages = np.asarray(tab["ages_days"].values, dtype=np.float64)
    valid_text = ", ".join(f"{a:g}" for a in ages.tolist()) or "none"
    if isinstance(age_days, bool):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"age_days {age_days!r} is not one of the item's ages_days; valid: {valid_text}"
        )
    try:
        age_f = float(age_days)
    except (TypeError, ValueError):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"age_days {age_days!r} is not one of the item's ages_days; valid: {valid_text}"
        ) from None
    if not math.isfinite(age_f):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"age_days {age_days!r} is not one of the item's ages_days; valid: {valid_text}"
        )
    matches = np.flatnonzero(ages == age_f)
    if matches.size != 1:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"age_days {age_days!r} is not one of the item's ages_days; valid: {valid_text}"
        )
    age_idx = int(matches[0])

    n_rows = int(tab.sizes["particle"])
    if int(set_tab.sizes["particle"]) != n_rows:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"positions table has {n_rows} rows but tables/_set has {int(set_tab.sizes['particle'])}"
        )

    data_vars: Dict[str, Any] = {
        "particle": (("particle",), np.asarray(set_tab["particle"].values, dtype=np.int64).copy()),
        "lon": (("particle",), np.asarray(tab["lon"].isel(snapshot_age=age_idx).values, dtype=np.float64).copy()),
        "lat": (("particle",), np.asarray(tab["lat"].isel(snapshot_age=age_idx).values, dtype=np.float64).copy()),
    }
    if "z" in tab:
        data_vars["z"] = (
            ("particle",),
            np.asarray(tab["z"].isel(snapshot_age=age_idx).values, dtype=np.float64).copy(),
        )
    data_vars["state"] = (
        ("particle",),
        np.asarray(tab["state"].isel(snapshot_age=age_idx).values, dtype=np.int8).copy(),
    )
    data_vars["release_lon"] = (
        ("particle",),
        np.asarray(set_tab["release_lon"].values, dtype=np.float64).copy(),
    )
    data_vars["release_lat"] = (
        ("particle",),
        np.asarray(set_tab["release_lat"].values, dtype=np.float64).copy(),
    )
    data_vars["release_z"] = (
        ("particle",),
        np.asarray(set_tab["release_z"].values, dtype=np.float64).copy(),
    )
    data_vars["release_n"] = (
        ("particle",),
        np.asarray(set_tab["release_n"].values, dtype=np.int64).copy(),
    )
    if "job" in set_tab:
        data_vars["job"] = (
            ("particle",),
            np.asarray(set_tab["job"].values, dtype=np.int64).copy(),
        )

    pos_states = list(ds.attrs.get("position_states", POSITION_STATES))
    status = ds.attrs.get("status", "alive")
    if not isinstance(status, str):
        status = [str(n) for n in status]
    return xr.Dataset(
        data_vars,
        attrs={
            "item": str(item),
            "age_days": float(ages[age_idx]),
            "position_states": pos_states,
            "status": status,
        },
    )


def positions_at_age(
    result: StatisticsResult,
    item: str,
    age_days: float,
):
    """Per-particle positions and release coordinates at one listed age.

    **Estimator.**  Extracts the ``snapshot_age`` slice matching ``age_days``
    from the ``per_particle`` positions table of a ``snapshots`` item and
    pairs it row for row with the release columns of ``tables/_set``.

    **Denominator.**  Every particle row of the store (one row per global
    ``particle``, or per ``(job, particle)`` in a jobs-merged store).

    **Censoring rule.**  Particles that did not reach ``age_days`` within the
    covered run carry ``state == 0`` (``not_reached``) with ``NaN`` positions;
    ended particles carry ``state == 2`` (``beached``), ``state == 3``
    (``outside``) or, in a store written with ``time.max_age_days``,
    ``state == 4`` (``expired``) with their retained geographic position;
    active particles carry ``state == 1`` (``alive``).  In a store of a run
    whose modules declare the statuses ``surfaced``, ``settled`` or
    ``retired``, ``position_states`` grows by them in this order and the
    code of a state is its position in that list (``surfaced`` is 4 without
    ``time.max_age_days`` and 5 with it): read the codes by name from the
    returned ``position_states`` attribute.  The attribute ``status`` is the
    item's status set (``alive``, ``alive_and_beached`` or a list of names;
    ``alive`` for an item without the attribute).

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a ``snapshots`` item run with ``per_particle: true``.
    age_days : float
        Age in days; must be one of the item's listed ``ages_days``.

    Returns
    -------
    xarray.Dataset
        Dataset along dimension ``particle`` containing ``lon``, ``lat``,
        ``z`` (3-D runs only), ``state``, ``release_lon``, ``release_lat``,
        ``release_z``, ``release_n``, ``particle`` (global index) and ``job``
        (in a jobs-merged store); attributes ``item``, ``age_days``,
        ``position_states`` and ``status``.

    Raises
    ------
    ValueError
        Unknown or non-``snapshots`` item, missing positions table or release
        columns, or ``age_days`` not in the item's ``ages_days``.
    """
    return _positions_at_age_impl(result, item, age_days, caller="positions_at_age")


def _classify_geometry(
    spec: Any,
    lon: np.ndarray,
    lat: np.ndarray,
    n_rows: int,
    *,
    arg_name: str,
    store_path: str,
    item: str,
    caller: str,
) -> Tuple[np.ndarray, List[str]]:
    """Classify ``n_rows`` positions by GeoJSON polygons, a box mapping, or an
    integer label array; returns ``(indices_in_0..M, names_ending_with_none)``."""
    if isinstance(spec, (str, os.PathLike)):
        polys = _grids._read_polygons(
            str(spec), f"statistics store {store_path}: item {item!r}: {caller} ({arg_name})",
        )
        names = [name for name, _ in polys]
        if "none" in names:
            raise ValueError(
                f"statistics store {store_path}: item {item!r}: {caller}: "
                f"{arg_name} polygon name 'none' is reserved"
            )
        raw = _grids._polygons_label(lon, lat, [rings for _, rings in polys])
        m = len(names)
        idx = np.where(raw >= 0, raw, m).astype(np.int64, copy=False)
        return idx, names + ["none"]

    if isinstance(spec, Mapping):
        names = []
        boxes = []
        for k, v in spec.items():
            name = str(k)
            if not name or name == "none":
                raise ValueError(
                    f"statistics store {store_path}: item {item!r}: {caller}: "
                    f"invalid {arg_name} box name {k!r}; valid: non-empty names other than 'none'"
                )
            if not isinstance(v, (list, tuple, np.ndarray)) or len(v) != 4:
                raise ValueError(
                    f"statistics store {store_path}: item {item!r}: {caller}: "
                    f"{arg_name}[{name!r}] must be [lon0, lon1, lat0, lat1], got {v!r}"
                )
            try:
                vals = [float(x) for x in v]
            except (TypeError, ValueError):
                raise ValueError(
                    f"statistics store {store_path}: item {item!r}: {caller}: "
                    f"{arg_name}[{name!r}] must contain four finite numbers, got {v!r}"
                ) from None
            if (any(isinstance(x, bool) for x in v)
                    or not all(math.isfinite(x) for x in vals)
                    or not (vals[0] < vals[1] <= vals[0] + 360.0
                            and -90.0 <= vals[2] < vals[3] <= 90.0)):
                raise ValueError(
                    f"statistics store {store_path}: item {item!r}: {caller}: "
                    f"{arg_name}[{name!r}] must be finite [lon0, lon1, lat0, lat1] with "
                    f"lon0 < lon1 <= lon0 + 360 and -90 <= lat0 < lat1 <= 90, got {v!r}"
                )
            names.append(name)
            boxes.append((vals[0], vals[1], vals[2], vals[3]))
        raw = _grids.boxes_label(lon, lat, boxes)
        m = len(names)
        idx = np.where(raw >= 0, raw, m).astype(np.int64, copy=False)
        return idx, names + ["none"]

    arr = np.asarray(spec)
    if arr.ndim != 1 or int(arr.shape[0]) != n_rows:
        raise ValueError(
            f"statistics store {store_path}: item {item!r}: {caller}: "
            f"{arg_name} must be a 1-D integer array of length {n_rows}, got shape {arr.shape}"
        )
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"statistics store {store_path}: item {item!r}: {caller}: "
            f"{arg_name} must have an integer dtype (values >= -1), got {arr.dtype}"
        )
    arr_i = arr.astype(np.int64, copy=False)
    if arr_i.size > 0:
        lo = int(arr_i.min())
        if lo < -1:
            raise ValueError(
                f"statistics store {store_path}: item {item!r}: {caller}: "
                f"{arg_name} holds value {lo}; valid: integers >= -1 (-1 for none)"
            )
    uniq = np.unique(arr_i[arr_i >= 0])
    m = int(uniq.size)
    idx = np.full(n_rows, m, dtype=np.int64)
    pos = arr_i >= 0
    if pos.any():
        idx[pos] = np.searchsorted(uniq, arr_i[pos])
    names = [str(int(v)) for v in uniq.tolist()] + ["none"]
    return idx, names


#: The particle states a ``snapshots`` positions table can name.
_AT_AGE_STATES: Tuple[str, ...] = ("not_reached", "alive", "beached", "outside", "expired",
                                   "surfaced", "settled", "retired")
#: The module statuses among them: counted when the item's status set names them.
_AT_AGE_MODULE_STATES: Tuple[str, ...] = ("surfaced", "settled", "retired")


def _at_age_partition(position_states, status) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The partition of the positions-table form of ``connectivity(kind='at_age')``.

    Parameters
    ----------
    position_states : sequence of str
        The ``position_states`` attribute of the ``snapshots`` item (the name
        of each per-particle code; the code is the position).
    status : str or sequence of str
        The item's ``status`` attribute (``alive``, ``alive_and_beached`` or a
        list of names).

    Returns
    -------
    (tuple of str, tuple of str)
        The names that go to ``count`` (``alive`` and every module status the
        set names) and the names of ``ended`` in order (``beached``,
        ``outside``, ``expired`` when ``position_states`` holds it, then each
        module status of ``position_states`` the set does not name).
        ``not_reached`` is in neither; every other name of
        ``position_states`` is in exactly one.

    Raises
    ------
    ValueError
        A name of ``position_states`` that is not a known particle state.
    """
    names = [str(n) for n in position_states]
    for name in names:
        if name not in _AT_AGE_STATES:
            raise ValueError(
                f"position_states names {name!r}, not a known particle state; "
                f"valid: {', '.join(_AT_AGE_STATES)}"
            )
    listed = set(status_names(status))
    count = ("alive",) + tuple(n for n in names if n in _AT_AGE_MODULE_STATES and n in listed)
    ended = (("beached", "outside") + (("expired",) if "expired" in names else ())
             + tuple(n for n in names if n in _AT_AGE_MODULE_STATES and n not in listed))
    return count, ended


def connectivity(
    result: StatisticsResult,
    item: str,
    kind: str = "first_entry",
    counts_item: Optional[str] = None,
    snapshots_item: Optional[str] = None,
    *,
    age_days: Optional[float] = None,
    sources: Any = None,
    destinations: Any = None,
):
    """Region connectivity from ``regions``, ``counts`` or ``snapshots`` items.

    **Estimator.**
    - ``kind="first_entry"``: ``first_entries.sum("source") / cohort_size``,
      the fraction of particles released in each cohort that entered each
      region at least once (dimensionless, units ``"1"``).
    - ``kind="time"``: ``count * dt * every_steps / cohort_size`` from the
      named ``counts`` item (``counts_item`` or ``item``), the mean time inside
      each label per released particle of each cohort (seconds, units ``"s"``);
      ``every_steps`` is taken from the item's attributes so a count of every
      ``N``-th step end stands for ``N`` steps.
    - ``kind="at_age"`` without ``sources`` / ``destinations``:
      ``count / (count.sum(<non-denominator dims>) + outside +
      ended.sum("end_state"))`` from the named ``snapshots`` item
      (``snapshots_item`` or ``item``), per age, cohort (and group / class
      when present) and layer (dimensionless, units ``"1"``).
    - ``kind="at_age"`` with ``age_days``, ``sources`` and ``destinations``:
      integer particle counts from the ``per_particle`` positions table of the
      named ``snapshots`` item, classifying each particle once by its source
      (at its release position or from the source label array) and the name
      of its state at ``age_days`` in the item's ``position_states``, as a
      partition by the item's ``status`` set: ``alive`` and every module
      status the set names (``surfaced``, ``settled``, ``retired``) into
      ``count[source, destination]``; every other reached state into
      ``ended[source, end_state]`` under its name, with ``end_state`` in
      ``position_states`` order: ``beached`` (also when the set names it, as
      under ``alive_and_beached``), ``outside``, ``expired`` (in a store
      written with ``time.max_age_days``, also when the set names it), then each module status of the
      store the set does not name; particles that did not reach ``age_days``
      into ``not_reached[source]``.

    **Denominator.**
    - ``first_entry`` and ``time``: number of particles in each cohort from
      ``tables/_set`` (``NaN`` where a cohort has size 0).
    - ``at_age`` (dense form): the item's row sum of particles that reached
      each age per cohort (and group / class when present) and layer (``NaN``
      where 0).
    - ``at_age`` (positions-table form): integer counts only; for each source
      row, ``count.sum("destination") + ended.sum("end_state") + not_reached``
      equals the number of particles assigned to that source.

    **Censoring rule.**  ``first_entry`` and ``time`` reflect the covered
    run window (and any ``first_entry_ages_days`` / ``min_follow_up_days``
    configured on the item); ``at_age`` (dense form) censors late-released
    particles that never reach a given age out of that age's denominator while
    retaining ended (``beached`` / ``outside`` / ``expired``) and out-of-label particles in
    it; ``at_age`` (positions-table form) reports particles that did not reach
    ``age_days`` explicitly in ``not_reached``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Item name (a ``regions`` item for ``first_entry``; also accepted as
        the target ``counts`` or ``snapshots`` item when ``counts_item`` /
        ``snapshots_item`` is omitted).
    kind : {"first_entry", "time", "at_age"}, default "first_entry"
        Connectivity measure.
    counts_item : str, optional
        Name of a ``counts`` item by ``[label, cohort]`` (for ``kind="time"``).
    snapshots_item : str, optional
        Name of a ``snapshots`` item (for ``kind="at_age"``).
    age_days : float, optional
        Keyword-only; listed age in days, required when ``sources`` and
        ``destinations`` are given with ``kind="at_age"``.
    sources : path-like, mapping, or array_like of int, optional
        Keyword-only; source classification for positions-table
        ``kind="at_age"`` (GeoJSON polygon file, mapping
        ``name -> [lon0, lon1, lat0, lat1]`` with ``lon0 < lon1 <= lon0 + 360``
        and ``-90 <= lat0 < lat1 <= 90``, or 1-D integer label array with
        ``-1`` for ``none``).
    destinations : path-like, mapping, or array_like of int, optional
        Keyword-only; destination classification for positions-table
        ``kind="at_age"``, in any of the same three forms.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        Float64 connectivity ``DataArray`` for ``first_entry``, ``time``, and
        dense ``at_age``; int64 ``Dataset`` (``count``, ``ended``,
        ``not_reached``) for positions-table ``at_age`` with ``sources`` and
        ``destinations``.

    Raises
    ------
    ValueError
        Unknown ``kind``, invalid keyword combination, wrong or missing item,
        missing required dimensions / tables, invalid geometry or label array,
        missing cohort sizes, or (positions-table form) a name in the item's
        ``position_states`` that is not a known particle state.
    """
    import xarray as xr

    if kind not in ("first_entry", "time", "at_age"):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: connectivity: "
            f"unknown kind {kind!r}; valid: first_entry, time, at_age"
        )

    has_geom_arg = (age_days is not None) or (sources is not None) or (destinations is not None)
    if kind != "at_age" and has_geom_arg:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: connectivity(kind={kind!r}): "
            "age_days, sources and destinations are valid only with kind='at_age'"
        )

    if kind == "first_entry":
        ds = _require_item(result, item, "regions", "connectivity(kind='first_entry')")
        if "first_entries" not in ds:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: connectivity(kind='first_entry') "
                "requires first_entries: true"
            )
        if "cohort" not in ds.dims:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: connectivity(kind='first_entry') "
                "requires 'cohort' in by"
            )
        sizes = _cohort_sizes(
            result, int(ds.sizes["cohort"]), item, "connectivity(kind='first_entry')",
        ).astype(np.float64)
        sizes_da = xr.DataArray(sizes, dims=("cohort",))
        safe_sizes = xr.where(sizes_da > 0.0, sizes_da, 1.0)
        num = ds["first_entries"].sum("source").astype(np.float64)
        out = (num / safe_sizes).where(sizes_da > 0.0)
        out = out.rename("connectivity")
        out.attrs = {"units": "1", "kind": "first_entry", "denominator": "cohort_size"}
        return out

    if kind == "time":
        target = counts_item if counts_item is not None else item
        ds = _require_item(result, target, "counts", "connectivity(kind='time')")
        if "label" not in ds.dims or "cohort" not in ds.dims:
            raise ValueError(
                f"statistics store {result.path}: item {target!r}: connectivity(kind='time') "
                "requires 'label' and 'cohort' in by"
            )
        every = int(ds.attrs.get("every_steps", 1))
        dt = float(result.clock.dt)
        sizes = _cohort_sizes(
            result, int(ds.sizes["cohort"]), target, "connectivity(kind='time')",
        ).astype(np.float64)
        sizes_da = xr.DataArray(sizes, dims=("cohort",))
        safe_sizes = xr.where(sizes_da > 0.0, sizes_da, 1.0)
        num = ds["count"].astype(np.float64) * (dt * float(every))
        out = (num / safe_sizes).where(sizes_da > 0.0)
        out = out.rename("connectivity")
        out.attrs = {
            "units": "s",
            "kind": "time",
            "every_steps": every,
            "denominator": "cohort_size",
        }
        return out

    # kind == "at_age"
    target = snapshots_item if snapshots_item is not None else item
    if (sources is None) != (destinations is None):
        raise ValueError(
            f"statistics store {result.path}: item {target!r}: connectivity(kind='at_age'): "
            "sources and destinations must both be provided together"
        )
    if sources is None and destinations is None:
        if age_days is not None:
            raise ValueError(
                f"statistics store {result.path}: item {target!r}: connectivity(kind='at_age'): "
                "age_days requires both sources and destinations"
            )
        ds = _require_item(result, target, "snapshots", "connectivity(kind='at_age')")
        if "label" not in ds.dims or "cohort" not in ds.dims:
            raise ValueError(
                f"statistics store {result.path}: item {target!r}: connectivity(kind='at_age') "
                "requires 'cohort' and 'label' in by"
            )
        count = ds["count"].astype(np.float64)
        keep_dims = {"snapshot_age", "cohort", "group", "class", "layer"}
        sum_dims = [d for d in count.dims if d not in keep_dims]
        denom = (
            count.sum(sum_dims)
            + ds["outside"].astype(np.float64)
            + ds["ended"].sum("end_state").astype(np.float64)
        )
        safe_denom = xr.where(denom > 0.0, denom, 1.0)
        out = (count / safe_denom).where(denom > 0.0)
        out = out.rename("connectivity")
        out.attrs = {"units": "1", "kind": "at_age", "denominator": "reached_age"}
        return out

    # Positions-table form: both sources and destinations provided
    if age_days is None:
        raise ValueError(
            f"statistics store {result.path}: item {target!r}: connectivity(kind='at_age'): "
            "age_days is required when sources and destinations are given"
        )
    pos = _positions_at_age_impl(result, target, age_days, caller="connectivity(kind='at_age')")
    n_rows = int(pos.sizes["particle"])
    rlon = np.asarray(pos["release_lon"].values, dtype=np.float64)
    rlat = np.asarray(pos["release_lat"].values, dtype=np.float64)
    lon = np.asarray(pos["lon"].values, dtype=np.float64)
    lat = np.asarray(pos["lat"].values, dtype=np.float64)
    state = np.asarray(pos["state"].values, dtype=np.int8)

    src_idx, src_names = _classify_geometry(
        sources, rlon, rlat, n_rows,
        arg_name="sources", store_path=result.path, item=target,
        caller="connectivity(kind='at_age')",
    )
    dst_idx, dst_names = _classify_geometry(
        destinations, lon, lat, n_rows,
        arg_name="destinations", store_path=result.path, item=target,
        caller="connectivity(kind='at_age')",
    )

    n_src = len(src_names)
    n_dst = len(dst_names)
    names = [str(n) for n in pos.attrs["position_states"]]
    try:
        count_names, end_states = _at_age_partition(names, pos.attrs["status"])
    except ValueError as exc:
        raise ValueError(
            f"statistics store {result.path}: item {target!r}: connectivity(kind='at_age'): {exc}"
        ) from None
    count_arr = np.zeros((n_src, n_dst), dtype=np.int64)
    ended_arr = np.zeros((n_src, len(end_states)), dtype=np.int64)
    not_reached_arr = np.zeros((n_src,), dtype=np.int64)

    for code, name in enumerate(names):
        m = state == code
        if not m.any():
            continue
        if name == "not_reached":
            not_reached_arr += np.bincount(src_idx[m], minlength=n_src).astype(np.int64, copy=False)
        elif name in count_names:
            flat = src_idx[m] * n_dst + dst_idx[m]
            count_arr += np.bincount(flat, minlength=n_src * n_dst).astype(
                np.int64, copy=False).reshape(n_src, n_dst)
        else:
            ended_arr[:, end_states.index(name)] += np.bincount(
                src_idx[m], minlength=n_src).astype(np.int64, copy=False)

    return xr.Dataset(
        {
            "count": (("source", "destination"), count_arr),
            "ended": (("source", "end_state"), ended_arr),
            "not_reached": (("source",), not_reached_arr),
        },
        coords={
            "source": np.array(src_names, dtype=str),
            "destination": np.array(dst_names, dtype=str),
            "end_state": np.array(end_states, dtype=str),
        },
        attrs={
            "kind": "at_age",
            "age_days": float(pos.attrs["age_days"]),
            "denominator": "source_count",
        },
    )


# ---------------------------------------------------------------------------
# FTLE helpers: ftle_from_positions, ftle
# ---------------------------------------------------------------------------

def _wrap180_arr(dlon: np.ndarray) -> np.ndarray:
    """Wrap longitude differences into ``(-180, 180]``."""
    r = np.fmod(dlon, 360.0)
    return r - 360.0 * (r > 180.0) + 360.0 * (r <= -180.0)


def _tangent_pair_diff(
    lon0: np.ndarray,
    lat0: np.ndarray,
    lon1: np.ndarray,
    lat1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tangent-plane vector ``(dx, dy)`` in metres at the pair's mean latitude."""
    c = np.cos(np.radians(0.5 * (lat0 + lat1)))
    dx = _wrap180_arr(lon1 - lon0) * c * METERS_PER_DEG_LAT
    dy = (lat1 - lat0) * METERS_PER_DEG_LAT
    return dx, dy


def _axis_lattice_diff(
    rlon: np.ndarray,
    rlat: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    valid: np.ndarray,
    axis: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Central or one-sided tangent-plane differences along ``axis`` (``-2`` or ``-1``)."""
    v = np.moveaxis(valid, axis, -1)
    rlo = np.moveaxis(rlon, axis, -1)
    rla = np.moveaxis(rlat, axis, -1)
    lo = np.moveaxis(lon, axis, -1)
    la = np.moveaxis(lat, axis, -1)

    has_m = np.zeros_like(v)
    has_m[..., 1:] = v[..., :-1]
    has_p = np.zeros_like(v)
    has_p[..., :-1] = v[..., 1:]

    cent = v & has_m & has_p
    fwd = v & (~has_m) & has_p
    bwd = v & has_m & (~has_p)
    ok = cent | fwd | bwd

    use_m = cent | bwd
    use_p = cent | fwd

    def _pair(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        a0 = np.zeros_like(a)
        a1 = np.zeros_like(a)
        # Left endpoint: i - 1 for cent/bwd, i for fwd
        a0[..., 1:] = np.where(use_m[..., 1:], a[..., :-1], a0[..., 1:])
        a0 = np.where(fwd, a, a0)
        # Right endpoint: i + 1 for cent/fwd, i for bwd
        a1[..., :-1] = np.where(use_p[..., :-1], a[..., 1:], a1[..., :-1])
        a1 = np.where(bwd, a, a1)
        return a0, a1

    rlo0, rlo1 = _pair(rlo)
    rla0, rla1 = _pair(rla)
    lo0, lo1 = _pair(lo)
    la0, la1 = _pair(la)

    rx, ry = _tangent_pair_diff(rlo0, rla0, rlo1, rla1)
    fx, fy = _tangent_pair_diff(lo0, la0, lo1, la1)

    return (
        np.moveaxis(rx, -1, axis),
        np.moveaxis(ry, -1, axis),
        np.moveaxis(fx, -1, axis),
        np.moveaxis(fy, -1, axis),
        np.moveaxis(ok, -1, axis),
    )


def ftle_from_positions(
    release_lon: ArrayLike,
    release_lat: ArrayLike,
    lon: ArrayLike,
    lat: ArrayLike,
    valid: ArrayLike,
    tau_s: float,
) -> np.ndarray:
    """Finite-time Lyapunov exponent (FTLE) on a 2-D lattice of particle positions.

    **Estimator.**  Operates over the last two axes ``(row, column)`` with any
    number of leading axes.  Along each lattice direction, differences the two
    valid neighbours (central), or the node and its single valid neighbour
    (one-sided at a lattice boundary or beside an invalid neighbour); a node
    that is itself invalid or lacks a valid pair in either direction receives
    ``NaN``.  Each pair difference is a local tangent-plane vector in metres
    at the pair's mean latitude (with longitude differences wrapped into
    ``(-180, 180]``).  With release vectors ``[X_a, X_b]`` and age vectors
    ``[x_a, x_b]``, computes the closed-form 2 × 2 deformation gradient
    ``F = [x_a, x_b] [X_a, X_b]^{-1}``, the largest eigenvalue
    ``lambda_max`` of ``C = F^T F``, and
    ``FTLE = ln(sqrt(lambda_max)) / |tau_s|`` in ``s-1``.  Degenerate nodes
    (``det == 0``, ``lambda_max <= 0``, or non-finite intermediate values)
    yield ``NaN`` without raising or warning.

    **Denominator.**  ``|tau_s|`` (integration duration in seconds).

    **Censoring rule.**  Nodes with ``valid == False`` (or non-finite
    coordinates) are excluded both as target nodes (returning ``NaN``) and as
    neighbours of adjacent nodes (triggering one-sided differences).

    Parameters
    ----------
    release_lon, release_lat : array_like of float
        Geographic release longitudes and latitudes in degrees, shape
        ``(..., row, column)`` with ``row >= 2`` and ``column >= 2``.
    lon, lat : array_like of float
        Geographic positions at age ``tau_s`` in degrees, same shape.
    valid : array_like of bool
        Boolean validity mask (``True`` for ALIVE particles at the age), same
        shape.
    tau_s : float
        Integration time in seconds (finite and non-zero).

    Returns
    -------
    numpy.ndarray of float64
        FTLE in ``s-1``, same shape as inputs.

    Raises
    ------
    ValueError
        Mismatched shapes, fewer than 2 dimensions, lattice axis shorter than
        2, or non-finite / zero ``tau_s``.
    """
    if isinstance(tau_s, bool):
        raise ValueError(f"ftle_from_positions: tau_s must be a finite non-zero number, got {tau_s!r}")
    try:
        tau_f = float(tau_s)
    except (TypeError, ValueError):
        raise ValueError(f"ftle_from_positions: tau_s must be a finite non-zero number, got {tau_s!r}") from None
    if not math.isfinite(tau_f) or tau_f == 0.0:
        raise ValueError(f"ftle_from_positions: tau_s must be a finite non-zero number, got {tau_s!r}")
    tau_abs = abs(tau_f)

    rlon = np.asarray(release_lon, dtype=np.float64)
    rlat = np.asarray(release_lat, dtype=np.float64)
    plon = np.asarray(lon, dtype=np.float64)
    plat = np.asarray(lat, dtype=np.float64)
    val = np.asarray(valid, dtype=bool)

    shape = rlon.shape
    if not (rlat.shape == shape and plon.shape == shape and plat.shape == shape and val.shape == shape):
        raise ValueError(
            "ftle_from_positions: all input arrays must have identical shapes, got "
            f"{shape}, {rlat.shape}, {plon.shape}, {plat.shape}, {val.shape}"
        )
    if rlon.ndim < 2 or shape[-2] < 2 or shape[-1] < 2:
        raise ValueError(
            f"ftle_from_positions: expected shape (..., row >= 2, column >= 2), got {shape}"
        )

    v = val & np.isfinite(rlon) & np.isfinite(rlat) & np.isfinite(plon) & np.isfinite(plat)
    xax_r, xay_r, xax_f, xay_f, ok_a = _axis_lattice_diff(rlon, rlat, plon, plat, v, axis=-2)
    xbx_r, xby_r, xbx_f, xby_f, ok_b = _axis_lattice_diff(rlon, rlat, plon, plat, v, axis=-1)
    ok = v & ok_a & ok_b

    det = xax_r * xby_r - xbx_r * xay_r
    ok_det = ok & np.isfinite(det) & (det != 0.0)
    safe_det = np.where(ok_det, det, 1.0)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f00 = np.where(ok_det, (xax_f * xby_r - xbx_f * xay_r) / safe_det, 0.0)
        f01 = np.where(ok_det, (-xax_f * xbx_r + xbx_f * xax_r) / safe_det, 0.0)
        f10 = np.where(ok_det, (xay_f * xby_r - xby_f * xay_r) / safe_det, 0.0)
        f11 = np.where(ok_det, (-xay_f * xbx_r + xby_f * xax_r) / safe_det, 0.0)

        a = f00 * f00 + f10 * f10
        b = f00 * f01 + f10 * f11
        d = f01 * f01 + f11 * f11
        disc = (a - d) * (a - d) + 4.0 * b * b
        lam_max = 0.5 * ((a + d) + np.sqrt(disc))

    ok_lam = ok_det & np.isfinite(lam_max) & (lam_max > 0.0)
    out = np.full(shape, np.nan, dtype=np.float64)
    if np.any(ok_lam):
        out[ok_lam] = np.log(np.sqrt(lam_max[ok_lam])) / tau_abs
    return out


def _contiguous_range_from_zero(ranges: Sequence[Sequence[int]]) -> Optional[int]:
    """If ``ranges`` joins into a single contiguous range ``[0, n)`` with
    ``n > 0``, return ``n``; otherwise ``None``."""
    if not ranges:
        return None
    pairs = sorted((int(r[0]), int(r[1])) for r in ranges)
    if pairs[0][0] != 0:
        return None
    cur = 0
    for lo, hi in pairs:
        if lo != cur or hi <= lo:
            return None
        cur = hi
    return cur


def ftle(
    result: StatisticsResult,
    item: str,
    age_days: float,
    *,
    job: Optional[int] = None,
):
    """Finite-time Lyapunov exponent (FTLE) from a ``snapshots`` positions table
    and the store's recorded ``seed_grid``.

    **Estimator.**  Reshapes the complete release lattice and positions at
    ``age_days`` into ``(pulse, [level,] row, column)`` in C order and applies
    :func:`ftle_from_positions` with ``valid = (state == 1)`` (code 1 is
    ``alive`` in every ``position_states`` list) and
    ``tau_s = age_days * 86400``.  In a backward run, this yields the backward
    FTLE; FTLE ridges are an indicator of attracting or repelling structures
    only and not a rigorous identification of hyperbolic material lines.

    **Denominator.**  Integration time ``|age_days| * 86400`` seconds.  For a
    single-job store, completeness is verified by requiring
    ``particle_range == expected_particles``; for a jobs-merged store,
    ``job=`` is required and its ``particle_ranges`` must join to ``[0, n_j)``
    with ``n_j`` a multiple of ``prod(seed_grid)`` (that each job's input
    store was itself complete is ensured by the merges before the jobs merge).

    **Censoring rule.**  Particles that are not ALIVE at ``age_days``
    (``not_reached``, ``beached``, ``outside``, ``expired`` and the module
    statuses ``surfaced``, ``settled``, ``retired``, whatever the item's
    ``status`` set) have ``valid = False``,
    producing ``NaN`` at their own lattice node and one-sided differences at
    adjacent nodes.

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a ``snapshots`` item run with ``per_particle: true``.
    age_days : float
        Age in days; must be a non-zero entry of the item's ``ages_days``.
    job : int, optional
        Keyword-only; job key required on a jobs-merged store.

    Returns
    -------
    xarray.DataArray
        Float64 FTLE in ``s-1`` with dims ``("pulse", "row", "column")`` or
        ``("pulse", "level", "row", "column")``.

    Raises
    ------
    ValueError
        Missing ``seed_grid`` attribute, incomplete lattice or unmerged shard,
        missing or invalid ``job=``, missing positions table, or invalid
        ``age_days``.
    """
    import xarray as xr

    _require_item(result, item, "snapshots", "ftle")
    raw_grid = result.attrs.get("seed_grid")
    if raw_grid is None:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: ftle requires root attribute "
            "'seed_grid' (configure statistics.seed_grid)"
        )
    grid_shape = tuple(int(x) for x in raw_grid)
    if (len(grid_shape) not in (2, 3)
            or grid_shape[-2] < 2 or grid_shape[-1] < 2
            or (len(grid_shape) == 3 and grid_shape[0] < 1)):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: ftle: "
            f"invalid seed_grid shape {list(grid_shape)}"
        )
    lattice_size = math.prod(grid_shape)

    pos = _positions_at_age_impl(result, item, age_days, caller="ftle")
    age_f = float(pos.attrs["age_days"])
    tau_s = age_f * _SECONDS_PER_DAY
    if tau_s == 0.0:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: ftle requires age_days > 0"
        )

    is_jobs = result.attrs.get("merged_kind") == "jobs"
    if is_jobs:
        jobs_meta = result.attrs.get("jobs") or []
        by_job = {int(j["job"]): j for j in jobs_meta}
        valid_jobs = sorted(by_job)
        if job is None:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"job= is required for a jobs-merged store; valid: {', '.join(str(j) for j in valid_jobs)}"
            )
        if isinstance(job, bool) or not isinstance(job, (int, np.integer)) or int(job) not in by_job:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"unknown job {job!r}; valid: {', '.join(str(j) for j in valid_jobs)}"
            )
        jb = int(job)
        j_ranges = by_job[jb].get("particle_ranges") or []
        n_j = _contiguous_range_from_zero(j_ranges)
        if n_j is None or n_j % lattice_size != 0:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"job {jb} does not hold a complete lattice "
                f"(particle_ranges={j_ranges}, seed_grid={list(grid_shape)})"
            )
        mask = np.asarray(pos["job"].values, dtype=np.int64) == jb
        pids = np.asarray(pos["particle"].values[mask], dtype=np.int64)
        if pids.size != n_j or not np.array_equal(pids, np.arange(n_j, dtype=np.int64)):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"rows of job {jb} do not match contiguous particle indices 0 .. {n_j - 1}"
            )
        rlon = np.asarray(pos["release_lon"].values[mask], dtype=np.float64)
        rlat = np.asarray(pos["release_lat"].values[mask], dtype=np.float64)
        plon = np.asarray(pos["lon"].values[mask], dtype=np.float64)
        plat = np.asarray(pos["lat"].values[mask], dtype=np.float64)
        state = np.asarray(pos["state"].values[mask], dtype=np.int8)
        n_rows = n_j
    else:
        if job is not None:
            store_job = int(result.attrs.get("job", 0))
            if isinstance(job, bool) or not isinstance(job, (int, np.integer)) or int(job) != store_job:
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: ftle: "
                    f"unknown job {job!r}; valid: {store_job}"
                )
        pr = result.attrs.get("particle_range")
        ep = result.attrs.get("expected_particles")
        if pr is None or ep is None:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                "store lacks 'particle_range' or 'expected_particles' to verify a complete lattice"
            )
        pr_pair = [int(pr[0]), int(pr[1])]
        ep_pair = [int(ep[0]), int(ep[1])]
        if pr_pair != ep_pair:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"incomplete lattice (particle_range {pr_pair} != expected_particles {ep_pair}); "
                "merge all shards before computing FTLE"
            )
        n_rows = int(pos.sizes["particle"])
        expected_n = pr_pair[1] - pr_pair[0]
        if n_rows != expected_n or n_rows == 0 or n_rows % lattice_size != 0:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"row count {n_rows} does not match expected whole pulses of seed_grid {list(grid_shape)}"
            )
        pids = np.asarray(pos["particle"].values, dtype=np.int64)
        if not np.array_equal(pids, np.arange(pr_pair[0], pr_pair[1], dtype=np.int64)):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: ftle: "
                f"particle indices are not contiguous over [{pr_pair[0]}, {pr_pair[1]})"
            )
        rlon = np.asarray(pos["release_lon"].values, dtype=np.float64)
        rlat = np.asarray(pos["release_lat"].values, dtype=np.float64)
        plon = np.asarray(pos["lon"].values, dtype=np.float64)
        plat = np.asarray(pos["lat"].values, dtype=np.float64)
        state = np.asarray(pos["state"].values, dtype=np.int8)

    n_pulses = n_rows // lattice_size
    full_shape = (n_pulses,) + grid_shape
    vals = ftle_from_positions(
        rlon.reshape(full_shape),
        rlat.reshape(full_shape),
        plon.reshape(full_shape),
        plat.reshape(full_shape),
        (state == 1).reshape(full_shape),
        tau_s,
    )
    dims = (
        ("pulse", "row", "column") if len(grid_shape) == 2
        else ("pulse", "level", "row", "column")
    )
    return xr.DataArray(
        vals,
        dims=dims,
        name="ftle",
        attrs={
            "units": "s-1",
            "age_days": age_f,
            "seed_grid": list(grid_shape),
            "direction": int(result.clock.direction),
            "denominator": "alive_lattice_neighbours",
        },
    )


# ---------------------------------------------------------------------------
# Hash-class spread: class_spread
# ---------------------------------------------------------------------------

_DECODED_SUM_ITEM_TYPES = ("sums", "age_moments")


def _decode_named_sum(result: StatisticsResult, ds: Any, item: str, name: str, da: Any):
    """Decode a named fixed-point accumulator of a ``sums`` / ``age_moments`` item.

    ``sum_<s>`` is multiplied by ``q(s)``, ``sum_<a>__<b>`` by ``q(a) * q(b)``
    (symbols resolved as :func:`_symbol_quantum` does), and ``wsum_*`` in
    addition by the item's ``weight_quantum``, so a weighted sum carries the
    same weight units as the decoded ``n_weight`` / ``n_*_weight``.  Any other
    array, or an item of another type, is returned unchanged.
    """
    if name.startswith("wsum_"):
        base, weighted = name[5:], True
    elif name.startswith("sum_"):
        base, weighted = name[4:], False
    else:
        return da
    attrs = getattr(result, "attrs", None)
    if not isinstance(attrs, Mapping) or "statistics_config" not in attrs:
        return da
    if _item_config_map(result).get(item, {}).get("type") not in _DECODED_SUM_ITEM_TYPES:
        return da
    scale = 1.0
    for sym in base.split("__"):
        scale *= _symbol_quantum(result, ds, sym, item, "class_spread")[0]
    if weighted:
        if "weight_quantum" not in ds.attrs:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: class_spread: "
                f"array {name!r} needs the item's weight_quantum, which is missing"
            )
        scale *= float(ds.attrs["weight_quantum"])
    out = da.astype(np.float64) * scale
    out.attrs = dict(da.attrs)
    return out


def _resolve_class_array(
    result: Optional[StatisticsResult],
    item: str,
    spec: Any,
    arg_name: str,
):
    """Resolve an array name, ``(item, array)`` pair, or ``DataArray`` carrying
    a ``class`` dimension of size >= 2; named fixed-point sums are decoded
    (:func:`_decode_named_sum`), a ``DataArray`` is taken as supplied."""
    import xarray as xr

    store_path = getattr(result, "path", "<memory>") if result is not None else "<memory>"
    if isinstance(spec, xr.DataArray):
        da = spec
        item_label = item
    elif isinstance(spec, str):
        if result is None or item not in result.items:
            valid = ", ".join(sorted(result.items)) if result is not None else "none"
            raise ValueError(
                f"statistics store {store_path}: item {item!r}: class_spread: "
                f"item not found; valid: {valid}"
            )
        ds = result.items[item]
        if spec not in ds:
            valid = ", ".join(sorted(str(k) for k in ds.data_vars)) or "none"
            raise ValueError(
                f"statistics store {store_path}: item {item!r}: class_spread: "
                f"array {spec!r} not found; valid: {valid}"
            )
        da = _decode_named_sum(result, ds, item, spec, ds[spec])
        item_label = item
    elif (isinstance(spec, tuple) and len(spec) == 2
          and isinstance(spec[0], str) and isinstance(spec[1], str)):
        it_name, arr_name = spec
        if result is None or it_name not in result.items:
            valid = ", ".join(sorted(result.items)) if result is not None else "none"
            raise ValueError(
                f"statistics store {store_path}: item {it_name!r}: class_spread: "
                f"item not found; valid: {valid}"
            )
        ds = result.items[it_name]
        if arr_name not in ds:
            valid = ", ".join(sorted(str(k) for k in ds.data_vars)) or "none"
            raise ValueError(
                f"statistics store {store_path}: item {it_name!r}: class_spread: "
                f"array {arr_name!r} not found; valid: {valid}"
            )
        da = _decode_named_sum(result, ds, it_name, arr_name, ds[arr_name])
        item_label = it_name
    else:
        raise ValueError(
            f"statistics store {store_path}: item {item!r}: class_spread: "
            f"{arg_name} must be an array name, (item, array) pair, or xarray.DataArray, "
            f"got {type(spec).__name__}"
        )

    if "class" not in da.dims:
        raise ValueError(
            f"statistics store {store_path}: item {item_label!r}: class_spread: "
            f"{arg_name} has no 'class' dim (dims: {da.dims})"
        )
    k = int(da.sizes["class"])
    if k < 2:
        raise ValueError(
            f"statistics store {store_path}: item {item_label!r}: class_spread: "
            f"{arg_name} requires at least 2 classes, got {k}"
        )
    return da


def class_spread(
    result: Optional[StatisticsResult],
    item: str,
    array: Any,
    ratio_to: Any = None,
):
    """Total or ratio and standard error across hash classes.

    The spread measures the sampling error due to finite particle sampling of
    release points and times across the ``K`` hash classes; it does not
    measure the physical variability of the flow.

    **Estimator.**
    - Sum (``ratio_to=None``): ``total = sum_k x_k`` and
      ``standard_error = sqrt(K * s^2)``, where ``s^2`` is the sample variance
      (``ddof=1``) of the ``K`` class values ``x_0, ..., x_{K-1}``.
    - Ratio (``ratio_to`` given): ``ratio = (sum_k A_k) / (sum_k B_k)`` and
      the delete-one-class jackknife
      ``standard_error = sqrt(((K - 1) / K) * sum_k (R_(k) - mean(R))^2)``
      with ``R_(k) = (sum A - A_k) / (sum B - B_k)``.

    **Denominator.**  ``K - 1`` for the sample variance of a sum; ``sum_k B_k``
    for ``ratio`` and each leave-one-out sum ``sum_k B_k - B_k`` for the
    jackknife standard error.

    **Censoring rule.**  For a ratio, ``ratio`` is ``NaN`` where
    ``sum B == 0`` (or non-finite), and ``standard_error`` is ``NaN`` where
    ``sum B == 0`` or any leave-one-out denominator ``sum B - B_k == 0`` (or
    non-finite), without emitting warnings.

    Parameters
    ----------
    result : StatisticsResult or None
        Opened statistics store (may be ``None`` when ``array`` and any
        ``ratio_to`` are already :class:`xarray.DataArray` objects).
    item : str
        Default item name used when ``array`` or ``ratio_to`` is passed as a
        string array name.
    array : str, (str, str), or xarray.DataArray
        Numerator or summed array carrying a ``class`` dimension.  A named
        fixed-point sum of a ``sums`` or ``age_moments`` item is decoded with
        the item's quanta before use: ``sum_<s>`` times ``q(s)``,
        ``sum_<a>__<b>`` times ``q(a) * q(b)`` (symbols through the item's
        ``symbols`` attribute when present), ``wsum_*`` in addition times the
        ``weight_quantum``, so ``("sum_u", ratio_to="n")`` is the mean of
        ``u`` and ``("wsum_u", ratio_to="n_weight")`` its weighted mean.  A
        :class:`xarray.DataArray` passed in is taken as supplied (no decoding).
    ratio_to : str, (str, str), or xarray.DataArray, optional
        Denominator array carrying the same ``class`` coordinate; names are
        resolved and decoded as for ``array``.

    Returns
    -------
    xarray.Dataset
        Over the dimensions without ``class``: ``total`` and
        ``standard_error`` (when ``ratio_to is None``), or ``ratio`` and
        ``standard_error`` (when ``ratio_to`` is given).

    Raises
    ------
    ValueError
        Missing item or array, missing ``class`` dimension, fewer than 2
        classes, mismatched ``class`` coordinates between ``array`` and
        ``ratio_to``, or another shared dimension whose coordinates differ
        between them.
    """
    import xarray as xr

    store_path = getattr(result, "path", "<memory>") if result is not None else "<memory>"
    da_a = _resolve_class_array(result, item, array, "array")

    if ratio_to is None:
        out_dims = tuple(d for d in da_a.dims if d != "class")
        order = ("class",) + out_dims
        a_vals = np.asarray(da_a.transpose(*order).values, dtype=np.float64)
        k = a_vals.shape[0]
        with np.errstate(invalid="ignore"):
            total = np.asarray(np.sum(a_vals, axis=0), dtype=np.float64)
            mean_a = total / float(k)
            diff = a_vals - mean_a[None, ...]
            s2 = np.sum(diff * diff, axis=0) / float(k - 1)
            se = np.asarray(np.sqrt(float(k) * s2), dtype=np.float64)
        coords = {c: v for c, v in da_a.coords.items() if "class" not in v.dims}
        return xr.Dataset(
            {
                "total": (out_dims, total, dict(da_a.attrs)),
                "standard_error": (out_dims, se, dict(da_a.attrs)),
            },
            coords=coords,
            attrs={"n_classes": int(k), "estimator": "sum"},
        )

    da_b = _resolve_class_array(result, item, ratio_to, "ratio_to")
    cls_a = (
        np.asarray(da_a.coords["class"].values)
        if "class" in da_a.coords else np.arange(int(da_a.sizes["class"]))
    )
    cls_b = (
        np.asarray(da_b.coords["class"].values)
        if "class" in da_b.coords else np.arange(int(da_b.sizes["class"]))
    )
    if cls_a.shape != cls_b.shape or not np.array_equal(cls_a, cls_b):
        raise ValueError(
            f"statistics store {store_path}: item {item!r}: class_spread: "
            f"class coordinates differ between array ({cls_a.tolist()}) "
            f"and ratio_to ({cls_b.tolist()})"
        )

    try:
        da_a_al, da_b_al = xr.align(da_a, da_b, join="exact")
    except ValueError as exc:
        raise ValueError(
            f"statistics store {store_path}: item {item!r}: class_spread: "
            f"array and ratio_to do not align on their other dimensions: {exc}"
        ) from None
    da_a_bc, da_b_bc = xr.broadcast(da_a_al, da_b_al)
    out_dims = tuple(d for d in da_a_bc.dims if d != "class")
    order = ("class",) + out_dims
    a_vals = np.asarray(da_a_bc.transpose(*order).values, dtype=np.float64)
    b_vals = np.asarray(da_b_bc.transpose(*order).values, dtype=np.float64)
    k = a_vals.shape[0]

    with np.errstate(invalid="ignore", divide="ignore"):
        sum_a = np.asarray(np.sum(a_vals, axis=0), dtype=np.float64)
        sum_b = np.asarray(np.sum(b_vals, axis=0), dtype=np.float64)
        ok_r = np.isfinite(sum_a) & np.isfinite(sum_b) & (sum_b != 0.0)
        ratio = np.asarray(
            np.where(ok_r, sum_a / np.where(ok_r, sum_b, 1.0), np.nan),
            dtype=np.float64,
        )

        loo_a = sum_a[None, ...] - a_vals
        loo_b = sum_b[None, ...] - b_vals
        ok_loo = ok_r & np.all(np.isfinite(loo_a) & np.isfinite(loo_b) & (loo_b != 0.0), axis=0)
        safe_loo_b = np.where(ok_loo[None, ...], loo_b, 1.0)
        r_k = np.where(ok_loo[None, ...], loo_a / safe_loo_b, 0.0)
        r_mean = np.sum(r_k, axis=0) / float(k)
        diff = r_k - r_mean[None, ...]
        var_jk = (float(k - 1) / float(k)) * np.sum(diff * diff, axis=0)
        se = np.asarray(np.where(ok_loo, np.sqrt(var_jk), np.nan), dtype=np.float64)

    coords = {c: v for c, v in da_a_bc.coords.items() if "class" not in v.dims}
    return xr.Dataset(
        {
            "ratio": (out_dims, ratio),
            "standard_error": (out_dims, se),
        },
        coords=coords,
        attrs={"n_classes": int(k), "estimator": "jackknife_ratio"},
    )


# ---------------------------------------------------------------------------
# Post-run table binning: bin_table
# ---------------------------------------------------------------------------

def bin_table(
    result: StatisticsResult,
    item: str,
    column: str,
    by: Any,
):
    """Bin a numeric column of a per-particle table in float64 after the run.

    Sums and means are computed in float64 after the run and are not the exact
    fixed-point integer sums accumulated inside a tracking run.

    **Estimator.**  Groups rows of ``result.table(item)[column]`` along the
    ``particle`` dimension by ``by`` and computes, over the finite entries of
    each bin and every trailing dimension of ``column``, ``n`` (int64 count),
    ``sum``, ``mean`` (``sum / n``), ``min`` and ``max`` (all float64).

    **Denominator.**  ``n``: the number of finite values in each bin (and
    trailing element).  A bin without a finite value keeps its place on the
    coordinate with ``n = 0``, ``sum = 0.0``, and ``mean``, ``min``, ``max``
    equal to ``NaN`` (without warnings).

    **Censoring rule.**  Non-finite table entries (``NaN``, ``+/-inf``) are
    excluded from ``n``, ``sum``, ``mean``, ``min`` and ``max``.  Rows without
    a bin (``cohort == -1`` for ``by="cohort"``, or negative integer labels
    for a table-column or array ``by``) are omitted from every bin and counted
    in the dataset attribute ``n_without_bin``.

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a table in ``result`` whose declared row dimension is
        ``"particle"`` (e.g. an ``along_path`` item, ``snapshots`` positions
        table, or ``"_set"``).
    column : str
        Name of a numeric column of that table carrying the ``particle``
        dimension.
    by : {"cohort", "class", "group"} or (str, str) or array_like of int
        Binning key:

        - ``"cohort"``: ``tables/_set["cohort"]``, coordinate ``0 .. C - 1``;
        - ``"class"``: recomputed via :func:`~kelp.statistics.hashing.hash_classes`
          from the store's ``statistics.classes``, each row's ``job`` and its
          global ``particle`` index, coordinate ``0 .. K - 1``;
        - ``"group"``: loaded from the groups file named in the store's
          ``statistics.groups`` after verifying its SHA-256 against
          ``input_provenance["groups"]``; coordinate is the file's sorted
          distinct group values;
        - ``(table_item, column)``: 1-D integer column of another per-particle
          table in ``result``; coordinate is its sorted distinct values
          ``>= 0``;
        - integer array: 1-D integer array with one value per row; coordinate
          (dim ``"bin"``) is its sorted distinct values ``>= 0``.

    Returns
    -------
    xarray.Dataset
        Dataset with variables ``n`` (int64), ``sum``, ``mean``, ``min``,
        ``max`` (float64) over ``(<bin_dim>, *trailing_dims)`` and attribute
        ``n_without_bin``.

    Raises
    ------
    ValueError
        Unknown table, table whose row dim is not ``"particle"``, missing or
        non-numeric column, missing required configuration or provenance
        (``classes``, ``groups``, cohorts), groups file SHA-256 mismatch, or
        invalid ``by``.
    """
    import xarray as xr

    if item not in result._tables:
        valid = ", ".join(sorted(result._tables)) or "none"
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: bin_table: "
            f"table not found; valid: {valid}"
        )
    cls = table_class(
        item, result._item_config.get(item, {}).get("type"),
        context=f"statistics store {result.path}",
    )
    row_dim = str(cls.table_row_dim)
    tab = result.table(item)
    if row_dim != "particle" or "particle" not in tab.dims:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: bin_table requires a "
            f"per-particle table (row dim 'particle'), got row dim {row_dim!r}"
        )
    if column not in tab:
        valid = ", ".join(sorted(str(k) for k in tab.variables)) or "none"
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: bin_table: "
            f"column {column!r} not found; valid: {valid}"
        )
    da_col = tab[column]
    if "particle" not in da_col.dims:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: bin_table: "
            f"column {column!r} has dims {da_col.dims}, which does not include 'particle'"
        )
    if not (np.issubdtype(da_col.dtype, np.number) or da_col.dtype == bool):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: bin_table: "
            f"column {column!r} has non-numeric dtype {da_col.dtype}"
        )
    if da_col.dims[0] != "particle":
        order = ("particle",) + tuple(d for d in da_col.dims if d != "particle")
        da_col = da_col.transpose(*order)

    vals = np.asarray(da_col.values, dtype=np.float64)
    n_rows = int(vals.shape[0])
    trail_dims = da_col.dims[1:]
    trail_shape = vals.shape[1:]

    def _require_set_tab() -> Any:
        if "_set" not in result._tables:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                "store has no '_set' table"
            )
        st = result.table("_set")
        if int(st.sizes["particle"]) != n_rows:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"table has {n_rows} rows but tables/_set has {int(st.sizes['particle'])}"
            )
        return st

    # Resolve binning vector -> (bin_dim, coord_vals, bin_idx, n_without_bin)
    if isinstance(by, str):
        if by == "cohort":
            set_tab = _require_set_tab()
            if "cohort" not in set_tab or "cohort" not in set_tab.dims:
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='cohort') "
                    "requires cohorts in tables/_set"
                )
            n_bins = int(set_tab.sizes["cohort"])
            coh = np.asarray(set_tab["cohort"].values, dtype=np.int64)
            valid_c = (coh >= 0) & (coh < n_bins)
            bin_idx = np.where(valid_c, coh, -1)
            n_without_bin = int(np.count_nonzero(~valid_c))
            bin_dim = "cohort"
            coord_vals = np.arange(n_bins, dtype=np.int64)

        elif by == "class":
            cfg = json.loads(result.attrs["statistics_config"])
            cls_cfg = cfg.get("classes")
            if (not isinstance(cls_cfg, Mapping)
                    or "count" not in cls_cfg or "seed" not in cls_cfg):
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='class') "
                    "requires statistics.classes in the store"
                )
            k_cls = int(cls_cfg["count"])
            seed = int(cls_cfg["seed"])
            set_tab = _require_set_tab()
            particles = np.asarray(set_tab["particle"].values, dtype=np.int64)
            if "job" in set_tab:
                jobs_col = np.asarray(set_tab["job"].values, dtype=np.int64)
                bin_idx = np.empty(n_rows, dtype=np.int64)
                for jb in np.unique(jobs_col).tolist():
                    m = jobs_col == jb
                    bin_idx[m] = hash_classes(seed, int(jb), particles[m], k_cls).astype(np.int64)
            else:
                jb = int(result.attrs["job"])
                bin_idx = hash_classes(seed, jb, particles, k_cls).astype(np.int64)
            n_without_bin = 0
            bin_dim = "class"
            coord_vals = np.arange(k_cls, dtype=np.int64)

        elif by == "group":
            cfg = json.loads(result.attrs["statistics_config"])
            grp_cfg = cfg.get("groups")
            if not isinstance(grp_cfg, Mapping) or not grp_cfg.get("file"):
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='group') "
                    "requires statistics.groups in the store"
                )
            prov = json.loads(result.attrs.get("input_provenance") or "{}")
            p_entry = prov.get("groups")
            if not isinstance(p_entry, Mapping) or "sha256" not in p_entry:
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='group'): "
                    "store lacks input_provenance entry 'groups'"
                )
            gfile = str(grp_cfg["file"])
            gvar = str(grp_cfg.get("var", "group"))
            if not os.path.exists(gfile):
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='group'): "
                    f"groups file {gfile!r} not found"
                )
            got_sha = _grids.input_sha256(gfile)
            want_sha = str(p_entry["sha256"])
            if got_sha != want_sha:
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='group'): "
                    f"groups file {gfile!r} SHA-256 ({got_sha}) differs from store provenance "
                    f"({want_sha})"
                )
            gspec = GroupsSpec(file=gfile, var=gvar)
            meta = _groups.read_group_values(gspec)
            group_values = meta["values"]
            if "jobs" in result.attrs and result.attrs["jobs"]:
                job_ranges = [
                    (int(j["job"]), [list(r) for r in j["particle_ranges"]])
                    for j in result.attrs["jobs"]
                ]
            else:
                job_ranges = [
                    (int(result.attrs["job"]), [list(result.attrs["particle_range"])])
                ]
            idx_parts: List[np.ndarray] = []
            p_parts: List[np.ndarray] = []
            j_parts: List[np.ndarray] = []
            for jb, ranges in job_ranges:
                for lo, hi in ranges:
                    lo_i, hi_i = int(lo), int(hi)
                    pg = _groups.load_groups(
                        gspec, group_values, job=jb,
                        particle_offset=lo_i, n_particles=hi_i - lo_i,
                    )
                    idx_parts.append(pg.index.astype(np.int64, copy=False))
                    p_parts.append(np.arange(lo_i, hi_i, dtype=np.int64))
                    j_parts.append(np.full(hi_i - lo_i, jb, dtype=np.int64))
            bin_idx = (
                np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int64)
            )
            exp_p = np.concatenate(p_parts) if p_parts else np.empty(0, dtype=np.int64)
            exp_j = np.concatenate(j_parts) if j_parts else np.empty(0, dtype=np.int64)
            set_tab = _require_set_tab()
            if (bin_idx.size != n_rows
                    or not np.array_equal(exp_p, np.asarray(set_tab["particle"].values, dtype=np.int64))
                    or ("job" in set_tab
                        and not np.array_equal(exp_j, np.asarray(set_tab["job"].values, dtype=np.int64)))):
                raise ValueError(
                    f"statistics store {result.path}: item {item!r}: bin_table(by='group'): "
                    "groups particle ranges do not match tables/_set row order"
                )
            n_without_bin = 0
            bin_dim = "group"
            coord_vals = np.array(group_values, dtype=np.int32, copy=True)

        else:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"unknown by {by!r}; valid: 'cohort', 'class', 'group', "
                "(table_item, column), or a 1-D integer array"
            )
    elif (isinstance(by, tuple) and len(by) == 2
          and isinstance(by[0], str) and isinstance(by[1], str)):
        t_item, t_col = by
        if t_item not in result._tables:
            valid = ", ".join(sorted(result._tables)) or "none"
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by table {t_item!r} not found; valid: {valid}"
            )
        t_cls = table_class(
            t_item, result._item_config.get(t_item, {}).get("type"),
            context=f"statistics store {result.path}",
        )
        other_tab = result.table(t_item)
        if str(t_cls.table_row_dim) != "particle" or "particle" not in other_tab.dims:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by table {t_item!r} is not a per-particle table"
            )
        if int(other_tab.sizes["particle"]) != n_rows:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by table {t_item!r} has {int(other_tab.sizes['particle'])} rows, expected {n_rows}"
            )
        if t_col not in other_tab:
            valid = ", ".join(sorted(str(k) for k in other_tab.variables)) or "none"
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"column {t_col!r} not found in table {t_item!r}; valid: {valid}"
            )
        by_da = other_tab[t_col]
        if by_da.dims != ("particle",):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by column {t_item}.{t_col} must have dims ('particle',), got {by_da.dims}"
            )
        raw_by = np.asarray(by_da.values)
        if raw_by.dtype == bool or not np.issubdtype(raw_by.dtype, np.integer):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by column {t_item}.{t_col} must have an integer dtype, got {raw_by.dtype}"
            )
        raw_i = raw_by.astype(np.int64, copy=False)
        nonneg = raw_i >= 0
        coord_vals = np.unique(raw_i[nonneg]).astype(np.int64, copy=False)
        bin_idx = np.full(n_rows, -1, dtype=np.int64)
        if nonneg.any():
            bin_idx[nonneg] = np.searchsorted(coord_vals, raw_i[nonneg])
        n_without_bin = int(np.count_nonzero(~nonneg))
        bin_dim = t_col if t_col not in trail_dims else "bin"
    else:
        raw_by = np.asarray(by)
        if raw_by.ndim != 1 or int(raw_by.shape[0]) != n_rows:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by array must be 1-D of length {n_rows}, got shape {raw_by.shape}"
            )
        if raw_by.dtype == bool or not np.issubdtype(raw_by.dtype, np.integer):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: bin_table: "
                f"by array must have an integer dtype, got {raw_by.dtype}"
            )
        raw_i = raw_by.astype(np.int64, copy=False)
        nonneg = raw_i >= 0
        coord_vals = np.unique(raw_i[nonneg]).astype(np.int64, copy=False)
        bin_idx = np.full(n_rows, -1, dtype=np.int64)
        if nonneg.any():
            bin_idx[nonneg] = np.searchsorted(coord_vals, raw_i[nonneg])
        n_without_bin = int(np.count_nonzero(~nonneg))
        bin_dim = "bin"

    n_bins = int(coord_vals.size)
    m_trail = int(math.prod(trail_shape)) if trail_shape else 1
    flat = vals.reshape(n_rows, m_trail)

    out_n = np.zeros((n_bins, m_trail), dtype=np.int64)
    out_sum = np.zeros((n_bins, m_trail), dtype=np.float64)
    out_mean = np.full((n_bins, m_trail), np.nan, dtype=np.float64)
    out_min = np.full((n_bins, m_trail), np.nan, dtype=np.float64)
    out_max = np.full((n_bins, m_trail), np.nan, dtype=np.float64)

    keep = bin_idx >= 0
    if n_bins > 0 and keep.any():
        b_k = bin_idx[keep]
        v_k = flat[keep]
        for j in range(m_trail):
            col_v = v_k[:, j]
            fin = np.isfinite(col_v)
            if not fin.any():
                continue
            bf = b_k[fin]
            vf = col_v[fin]
            cnt = np.bincount(bf, minlength=n_bins).astype(np.int64, copy=False)
            s = np.bincount(bf, weights=vf, minlength=n_bins).astype(np.float64, copy=False)
            out_n[:, j] = cnt
            out_sum[:, j] = s
            nz = cnt > 0
            out_mean[nz, j] = s[nz] / cnt[nz].astype(np.float64)
            mn = np.full(n_bins, np.inf, dtype=np.float64)
            mx = np.full(n_bins, -np.inf, dtype=np.float64)
            np.minimum.at(mn, bf, vf)
            np.maximum.at(mx, bf, vf)
            out_min[nz, j] = mn[nz]
            out_max[nz, j] = mx[nz]

    out_shape = (n_bins,) + trail_shape
    out_dims = (bin_dim,) + trail_dims
    coords: Dict[str, Any] = {bin_dim: coord_vals}
    trail_set = set(trail_dims)
    for vname, var in tab.variables.items():
        if vname in coords or not var.dims:
            continue
        if set(var.dims).issubset(trail_set):
            coords[str(vname)] = (tuple(var.dims), np.asarray(var.values).copy())

    return xr.Dataset(
        {
            "n": (out_dims, out_n.reshape(out_shape)),
            "sum": (out_dims, out_sum.reshape(out_shape)),
            "mean": (out_dims, out_mean.reshape(out_shape)),
            "min": (out_dims, out_min.reshape(out_shape)),
            "max": (out_dims, out_max.reshape(out_shape)),
        },
        coords=coords,
        attrs={
            "item": str(item),
            "column": str(column),
            "n_without_bin": int(n_without_bin),
        },
    )


# ---------------------------------------------------------------------------
# Moment helpers: dispersion, diffusivity, davis_diffusivity,
#                 velocity_autocovariance
# ---------------------------------------------------------------------------

def _age_moments_raw(
    result: StatisticsResult,
    item: str,
    weighted: bool,
    caller: str,
) -> Tuple[Any, Optional[Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]]]:
    """Validate an ``age_moments`` item and optionally read its raw integer arrays."""
    ds = _require_item(result, item, "age_moments", caller)
    if not weighted:
        return ds, None
    if "weight_quantum" not in ds.attrs:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            "weighted=True requires an item run with weighted: true"
        )
    gen = read_generation(result.path, result.generation, verify=False)
    return ds, gen["dense"][item]


def _symbol_quantum(
    result: StatisticsResult,
    ds: Any,
    sym: str,
    item: str,
    caller: str,
) -> Tuple[float, Optional[str]]:
    """Quantum and units of ``sym`` through the item's ``symbols`` attribute;
    an item without that attribute (``sums``) names its quantities directly."""
    qinfo = ds.attrs.get("quantities") or {}
    if "symbols" in ds.attrs:
        qname = (ds.attrs.get("symbols") or {}).get(sym)
    else:
        qname = sym
    if qname is None or qname not in qinfo:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: "
            f"missing quantum metadata for symbol {sym!r}"
        )
    return float(qinfo[qname]["quantum"]), qinfo[qname].get("units")


def _centered_moment(
    s_ab: np.ndarray,
    mi_a: np.ndarray,
    mi_b: np.ndarray,
    denom: np.ndarray,
    q_scale: float,
    single_mask: np.ndarray,
) -> np.ndarray:
    """Compute ``(s_ab / denom - mi_a * mi_b) * q_scale`` in integer units first.

    Bins with a single valid sample and non-zero denominator are masked to
    exact ``0.0`` so large weighted products cannot leave a float64 rounding
    residual.
    """
    out = (_div_or_nan(s_ab, denom) - mi_a * mi_b) * q_scale
    if np.any(single_mask):
        out = np.where(single_mask, 0.0, out)
    return out


def _sq_units(u: Optional[str]) -> Dict[str, str]:
    if not u:
        return {}
    if u == "m":
        return {"units": "m2"}
    return {"units": f"({u})^2"}


def _raw_arr(ds: Any, raw_dense: Optional[Mapping[str, Tuple[np.ndarray, Tuple[str, ...]]]],
             name: str, target_dims: Optional[Tuple[str, ...]] = None) -> np.ndarray:
    if raw_dense is not None:
        arr, dims = raw_dense[name]
        out = np.asarray(arr, dtype=np.float64)
        if target_dims is not None and tuple(dims) != tuple(target_dims):
            axes = [tuple(dims).index(d) for d in target_dims]
            out = np.transpose(out, axes)
        return out
    da = ds[name]
    if target_dims is not None and da.dims != tuple(target_dims):
        da = da.transpose(*target_dims)
    return np.asarray(da.values, dtype=np.float64)


def _dispersion_impl(
    result: StatisticsResult,
    item: str,
    weighted: bool,
    caller: str,
):
    import xarray as xr

    ds, raw_dense = _age_moments_raw(result, item, weighted, caller)
    blocks = ds.attrs.get("blocks") or {}
    has_disp = "displacement" in blocks
    has_field = "field" in blocks
    if not has_disp and not has_field:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller} requires a "
            "displacement or across block"
        )

    prefix = "wsum_" if weighted else "sum_"
    data_vars: Dict[str, Any] = {}
    ref_da = ds["n_disp"] if has_disp else ds["n_field"]
    dims = ref_da.dims

    if has_disp:
        n_da = ds["n_disp"]
        n_vals = np.asarray(n_da.values, dtype=np.int64)
        data_vars["n_disp"] = (n_da.dims, n_da.values.copy())
        if weighted:
            denom = _raw_arr(ds, raw_dense, "n_disp_weight")
            wd = ds["n_disp_weight"]
            data_vars["weight_disp"] = (wd.dims, wd.values.copy(), dict(wd.attrs))
        else:
            denom = n_vals.astype(np.float64)
        single = (n_vals == 1) & (denom != 0.0)
        qx, ux = _symbol_quantum(result, ds, "dx", item, caller)
        qy, uy = _symbol_quantum(result, ds, "dy", item, caller)
        sx = _raw_arr(ds, raw_dense, f"{prefix}dx")
        sy = _raw_arr(ds, raw_dense, f"{prefix}dy")
        sxx = _raw_arr(ds, raw_dense, f"{prefix}dx__dx")
        syy = _raw_arr(ds, raw_dense, f"{prefix}dy__dy")
        sxy = _raw_arr(ds, raw_dense, f"{prefix}dx__dy")
        mix = _div_or_nan(sx, denom)
        miy = _div_or_nan(sy, denom)
        mx = mix * qx
        my = miy * qy
        vxx = _centered_moment(sxx, mix, mix, denom, qx * qx, single)
        vyy = _centered_moment(syy, miy, miy, denom, qy * qy, single)
        cxy = _centered_moment(sxy, mix, miy, denom, qx * qy, single)
        data_vars["mean_dx"] = (dims, mx, {"units": ux or "m"})
        data_vars["mean_dy"] = (dims, my, {"units": uy or "m"})
        data_vars["var_xx"] = (dims, vxx, _sq_units(ux or "m"))
        data_vars["var_yy"] = (dims, vyy, _sq_units(uy or "m"))
        data_vars["cov_xy"] = (dims, cxy, _sq_units(ux or "m"))

    if has_field:
        n_da = ds["n_field"]
        n_vals = np.asarray(n_da.values, dtype=np.int64)
        data_vars["n_field"] = (n_da.dims, n_da.values.copy())
        if weighted:
            denom = _raw_arr(ds, raw_dense, "n_field_weight")
            wf = ds["n_field_weight"]
            data_vars["weight_field"] = (wf.dims, wf.values.copy(), dict(wf.attrs))
        else:
            denom = n_vals.astype(np.float64)
        single = (n_vals == 1) & (denom != 0.0)
        qc, uc = _symbol_quantum(result, ds, "c", item, caller)
        sc = _raw_arr(ds, raw_dense, f"{prefix}c")
        scc = _raw_arr(ds, raw_dense, f"{prefix}c__c")
        mic = _div_or_nan(sc, denom)
        mc = mic * qc
        vcc = _centered_moment(scc, mic, mic, denom, qc * qc, single)
        c_u = {} if uc is None else {"units": str(uc)}
        data_vars["mean_c"] = (dims, mc, c_u)
        data_vars["var_cc"] = (dims, vcc, _sq_units(uc))
        if f"{prefix}a" in ds:
            qa, ua = _symbol_quantum(result, ds, "a", item, caller)
            sa = _raw_arr(ds, raw_dense, f"{prefix}a")
            saa = _raw_arr(ds, raw_dense, f"{prefix}a__a")
            sac = _raw_arr(ds, raw_dense, f"{prefix}a__c")
            mia = _div_or_nan(sa, denom)
            ma = mia * qa
            vaa = _centered_moment(saa, mia, mia, denom, qa * qa, single)
            cac = _centered_moment(sac, mia, mic, denom, qa * qc, single)
            a_u = {} if ua is None else {"units": str(ua)}
            data_vars["mean_a"] = (dims, ma, a_u)
            data_vars["var_aa"] = (dims, vaa, _sq_units(ua))
            data_vars["cov_ac"] = (dims, cac, {})

    coords = {k: v for k, v in ref_da.coords.items()}
    return xr.Dataset(data_vars, coords=coords, attrs={"weighted": bool(weighted)})


def dispersion(
    result: StatisticsResult,
    item: str,
    weighted: bool = False,
):
    """Mean displacements and variance/covariance tensors from an ``age_moments`` item.

    **Estimator.**  For the ``displacement`` block: ``mean_dx = (sum_dx /
    n_disp) * q_dx``, ``var_xx = (sum_dx__dx / n_disp - (sum_dx / n_disp)^2) *
    q_dx^2`` (and similarly ``mean_dy``, ``var_yy``, ``cov_xy``), forming the
    centered second moments in integer sample units before scaling by the
    quanta so constant-value and single-sample bins give exact ``0.0``.  For
    the ``across`` (and optional ``along``) block: ``mean_c``, ``var_cc`` (and
    ``mean_a``, ``var_aa``, ``cov_ac``) over ``n_field``.  The quantization
    rounding term ``q^2 / 12`` is not subtracted.  With ``weighted=True``,
    means and covariances are formed from ``wsum_*`` and the raw integer count
    twins read from the store generation (so the weight quantum cancels
    exactly), and the decoded weight sums are returned alongside as
    ``weight_disp`` and ``weight_field``.

    **Denominator.**  Each block keeps its own matched validity count
    (``n_disp``, ``n_field``; or raw integer ``n_disp_weight``,
    ``n_field_weight`` when ``weighted=True``).  Bins with zero denominator
    return ``NaN``.

    **Censoring rule.**  Each particle contributes at most once per listed age
    when post-hook status is ``ALIVE`` and all values of the block are finite
    and within bounds; late-released, ended, invalid and beyond-bound
    particles are excluded from the block's denominator and tracked separately
    in ``ended``, ``invalid_*``, ``beyond_*``, ``no_cohort`` and ``no_field``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of an ``age_moments`` item with ``displacement`` and/or ``across``.
    weighted : bool, default False
        Use particle-weighted sums and raw integer weight denominators.

    Returns
    -------
    xarray.Dataset
        Counts (``n_disp``, ``n_field``), moments (``mean_*``, ``var_*``,
        ``cov_*``), and with ``weighted=True`` the decoded weight twins
        (``weight_disp``, ``weight_field``).

    Raises
    ------
    ValueError
        Unknown or non-``age_moments`` item, neither ``displacement`` nor
        ``field`` block present, or ``weighted=True`` on an unweighted item.
    """
    return _dispersion_impl(result, item, weighted, "dispersion")


def _nan_reduce_axis0(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and population std (``ddof=0``) along axis 0, returning ``NaN`` for
    all-NaN slices without emitting warnings."""
    fin = np.isfinite(arr)
    cnt = np.sum(fin, axis=0)
    safe = np.where(fin, arr, 0.0)
    mean = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    std = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    nz = cnt > 0
    if np.any(nz):
        if arr.ndim == 1:
            m_val = float(np.sum(safe) / cnt)
            diff = np.where(fin, arr - m_val, 0.0)
            mean = np.asarray(m_val, dtype=np.float64)
            std = np.asarray(math.sqrt(float(np.sum(diff * diff) / cnt)), dtype=np.float64)
        else:
            mean[nz] = np.sum(safe, axis=0)[nz] / cnt[nz]
            diff = np.where(fin, arr - mean[None, ...], 0.0)
            var = np.sum(diff * diff, axis=0)
            std[nz] = np.sqrt(var[nz] / cnt[nz])
    return mean, std


def diffusivity(
    result: StatisticsResult,
    item: str,
    component: str,
    plateau_days: Optional[Tuple[float, float]] = None,
    *,
    weighted: bool = False,
):
    """Finite-difference Lagrangian diffusivity ``(1/2) d(var)/dt`` at listed ages.

    **Estimator.**  On the listed ages ``t_k = ages_days * 86400`` (evenly
    spaced or uneven), computes ``K_k = (var[k+1] - var[k-1]) / (2 * (t[k+1] -
    t[k-1]))`` at interior ages, ``(var[1] - var[0]) / (2 * (t[1] - t[0]))``
    at the first age and ``(var[-1] - var[-2]) / (2 * (t[-1] - t[-2]))`` at
    the last age.  Values are never clipped (negative diffusivities of a
    contracting ensemble are returned as they are).  When ``plateau_days =
    (lo, hi)`` is given, also computes ``plateau_mean`` and ``plateau_std``
    (population standard deviation, ``ddof=0``) over all listed ages with
    ``lo <= ages_days <= hi``.  In backward runs differentiation is with
    respect to ``|tau| = t_k``.

    **Denominator.**  Inherits the block's denominator from :func:`dispersion`
    (``n_disp`` for ``xx`` / ``yy``, ``n_field`` for ``cc`` / ``aa``, or raw
    integer weights when ``weighted=True``).

    **Censoring rule.**  Inherits the per-age eligibility and censoring of
    :func:`dispersion`; an age with zero denominator produces ``NaN`` in its
    variance and any adjacent finite difference.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of an ``age_moments`` item with at least two listed ages.
    component : {"xx", "yy", "cc", "aa"}
        Variance component to differentiate.
    plateau_days : (float, float), optional
        Inclusive age window ``(lo, hi)`` in days over which ``plateau_mean``
        and ``plateau_std`` are returned.
    weighted : bool, default False
        Use particle-weighted variances from :func:`dispersion`.

    Returns
    -------
    xarray.Dataset
        ``K`` along ``(moment_age, <by>)``, the block's count (and weight twin
        when ``weighted=True``), plus ``plateau_mean`` and ``plateau_std`` when
        ``plateau_days`` is set.

    Raises
    ------
    ValueError
        Unknown ``component``, missing variance block, fewer than 2 listed
        ages, or invalid/empty ``plateau_days`` range.
    """
    import xarray as xr

    if component not in ("xx", "yy", "cc", "aa"):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: diffusivity: "
            f"unknown component {component!r}; valid: xx, yy, cc, aa"
        )
    disp = _dispersion_impl(result, item, weighted, "diffusivity")
    vname = f"var_{component}"
    if vname not in disp:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            f"diffusivity(component={component!r}) requires {vname!r}, which is not in this item"
        )
    var_da = disp[vname]
    if var_da.dims[0] != "moment_age":
        var_da = var_da.transpose("moment_age", *[d for d in var_da.dims if d != "moment_age"])
    ages_days = np.asarray(var_da.coords["ages_days"].values, dtype=np.float64)
    m_ages = int(ages_days.size)
    if m_ages < 2:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            f"diffusivity requires at least 2 ages, got {m_ages}"
        )

    t = ages_days * _SECONDS_PER_DAY
    var = np.asarray(var_da.values, dtype=np.float64)
    k_arr = np.empty_like(var, dtype=np.float64)
    k_arr[0] = (var[1] - var[0]) / (2.0 * (t[1] - t[0]))
    k_arr[-1] = (var[-1] - var[-2]) / (2.0 * (t[-1] - t[-2]))
    if m_ages > 2:
        dt_mid = (t[2:] - t[:-2]).reshape((-1,) + (1,) * (var.ndim - 1))
        k_arr[1:-1] = (var[2:] - var[:-2]) / (2.0 * dt_mid)

    k_units = {"units": "m2 s-1"} if component in ("xx", "yy") else {}
    cnt_name = "n_disp" if component in ("xx", "yy") else "n_field"
    w_name = "weight_disp" if component in ("xx", "yy") else "weight_field"
    data_vars: Dict[str, Any] = {
        "K": (var_da.dims, k_arr, {**k_units, "component": component, "denominator": cnt_name}),
        cnt_name: (disp[cnt_name].dims, disp[cnt_name].values.copy()),
    }
    if weighted and w_name in disp:
        data_vars[w_name] = (
            disp[w_name].dims, disp[w_name].values.copy(), dict(disp[w_name].attrs),
        )
    attrs: Dict[str, Any] = {"component": component, "weighted": bool(weighted)}

    if plateau_days is not None:
        if not isinstance(plateau_days, (tuple, list)) or len(plateau_days) != 2:
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: diffusivity: "
                f"plateau_days must be a (lo, hi) pair, got {plateau_days!r}"
            )
        try:
            lo, hi = float(plateau_days[0]), float(plateau_days[1])
        except (TypeError, ValueError):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: diffusivity: "
                f"plateau_days must satisfy finite lo <= hi, got {plateau_days!r}"
            ) from None
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: diffusivity: "
                f"plateau_days must satisfy finite lo <= hi, got {plateau_days!r}"
            )
        sel = (ages_days >= lo) & (ages_days <= hi)
        if not np.any(sel):
            raise ValueError(
                f"statistics store {result.path}: item {item!r}: diffusivity: "
                f"no ages in plateau_days ({lo:g}, {hi:g}); valid ages_days: {ages_days.tolist()}"
            )
        pmean, pstd = _nan_reduce_axis0(k_arr[sel])
        trail_dims = var_da.dims[1:]
        data_vars["plateau_mean"] = (trail_dims, pmean, dict(k_units))
        data_vars["plateau_std"] = (trail_dims, pstd, dict(k_units))
        attrs["plateau_days"] = [lo, hi]
        attrs["plateau_n_ages"] = int(np.count_nonzero(sel))

    coords = {k: v for k, v in var_da.coords.items()}
    return xr.Dataset(data_vars, coords=coords, attrs=attrs)


def davis_diffusivity(
    result: StatisticsResult,
    item: str,
    *,
    weighted: bool = False,
):
    """Davis (1991) diffusivity tensors from an ``age_moments`` item with ``davis: true``.

    **Estimator.**  Computes ``K_end[i, j] = cov(u_t,i, d_j)`` and
    ``K_release[i, j] = cov(u_r,i, d_j)`` (m^2 s^-1, means removed using the
    Davis block's own marginal sums ``sum_davis_*``), never clipped.

    **Denominator.**  ``n_davis`` (or raw integer ``n_davis_weight`` when
    ``weighted=True``, so the weight quantum cancels exactly); bins with zero
    denominator return ``NaN``.

    **Censoring rule.**  Each sample contributes only when both its
    displacement and velocity blocks are valid at the listed age (matched
    validity across both blocks); ended, invalid and beyond-bound samples are
    excluded from ``n_davis``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of an ``age_moments`` item with ``davis: true``.
    weighted : bool, default False
        Use particle-weighted Davis sums and raw integer weight denominators.

    Returns
    -------
    xarray.Dataset
        ``n_davis`` (and ``weight_davis`` when ``weighted=True``), plus
        ``K_end_xx``, ``K_end_xy``, ``K_end_yx``, ``K_end_yy``,
        ``K_release_xx``, ``K_release_xy``, ``K_release_yx``, ``K_release_yy``
        (units ``"m2 s-1"``).

    Raises
    ------
    ValueError
        Unknown or non-``age_moments`` item, missing ``davis`` block, or
        ``weighted=True`` on an unweighted item.
    """
    import xarray as xr

    ds, raw_dense = _age_moments_raw(result, item, weighted, "davis_diffusivity")
    blocks = ds.attrs.get("blocks") or {}
    if "davis" not in blocks:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            "davis_diffusivity requires a davis block"
        )
    n_da = ds["n_davis"]
    n_vals = np.asarray(n_da.values, dtype=np.int64)
    dims = n_da.dims
    prefix = "wsum_" if weighted else "sum_"
    denom = (
        _raw_arr(ds, raw_dense, "n_davis_weight")
        if weighted else n_vals.astype(np.float64)
    )
    single = (n_vals == 1) & (denom != 0.0)
    qu, _ = _symbol_quantum(result, ds, "davis_ut", item, "davis_diffusivity")
    qv, _ = _symbol_quantum(result, ds, "davis_vt", item, "davis_diffusivity")
    qdx, _ = _symbol_quantum(result, ds, "davis_dx", item, "davis_diffusivity")
    qdy, _ = _symbol_quantum(result, ds, "davis_dy", item, "davis_diffusivity")

    mi_ut = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}davis_ut"), denom)
    mi_vt = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}davis_vt"), denom)
    mi_ur = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}davis_ur"), denom)
    mi_vr = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}davis_vr"), denom)
    mi_dx = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}davis_dx"), denom)
    mi_dy = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}davis_dy"), denom)

    u_attr = {"units": "m2 s-1", "denominator": "n_davis"}
    data_vars: Dict[str, Any] = {
        "n_davis": (dims, n_da.values.copy()),
        "K_end_xx": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ut__dx"), mi_ut, mi_dx, denom, qu * qdx, single), dict(u_attr)),
        "K_end_xy": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ut__dy"), mi_ut, mi_dy, denom, qu * qdy, single), dict(u_attr)),
        "K_end_yx": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vt__dx"), mi_vt, mi_dx, denom, qv * qdx, single), dict(u_attr)),
        "K_end_yy": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vt__dy"), mi_vt, mi_dy, denom, qv * qdy, single), dict(u_attr)),
        "K_release_xx": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ur__dx"), mi_ur, mi_dx, denom, qu * qdx, single), dict(u_attr)),
        "K_release_xy": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ur__dy"), mi_ur, mi_dy, denom, qu * qdy, single), dict(u_attr)),
        "K_release_yx": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vr__dx"), mi_vr, mi_dx, denom, qv * qdx, single), dict(u_attr)),
        "K_release_yy": (dims, _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vr__dy"), mi_vr, mi_dy, denom, qv * qdy, single), dict(u_attr)),
    }
    if weighted:
        wd = ds["n_davis_weight"]
        data_vars["weight_davis"] = (wd.dims, wd.values.copy(), dict(wd.attrs))
    coords = {k: v for k, v in n_da.coords.items()}
    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={
            "velocity": ds.attrs.get("velocity"),
            "denominator": "n_davis",
            "weighted": bool(weighted),
        },
    )


def _integral_time_scale_1d(ages_days: np.ndarray, rho: np.ndarray) -> Tuple[float, bool]:
    """Trapezoidal integral of autocorrelation ``rho`` from ``(0, 1)`` to the
    first zero crossing (linearly interpolated), or to the last age."""
    prev_t = 0.0
    prev_r = 1.0
    area = 0.0
    for i in range(int(ages_days.size)):
        t_i = float(ages_days[i])
        r_i = float(rho[i])
        if not math.isfinite(r_i):
            return float("nan"), False
        if r_i <= 0.0:
            t_zero = prev_t + (t_i - prev_t) * prev_r / (prev_r - r_i)
            area += 0.5 * prev_r * (t_zero - prev_t)
            return area, True
        area += 0.5 * (prev_r + r_i) * (t_i - prev_t)
        prev_t = t_i
        prev_r = r_i
    return area, False


def _integral_time_scale_nd(ages_days: np.ndarray, rho: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply :func:`_integral_time_scale_1d` along axis 0 of ``rho``."""
    trail = rho.shape[1:]
    if not trail:
        t_val, rz = _integral_time_scale_1d(ages_days, rho)
        return np.asarray(t_val, dtype=np.float64), np.asarray(rz, dtype=bool)
    flat = rho.reshape(rho.shape[0], -1)
    n_col = flat.shape[1]
    t_out = np.empty(n_col, dtype=np.float64)
    rz_out = np.empty(n_col, dtype=bool)
    for j in range(n_col):
        t_out[j], rz_out[j] = _integral_time_scale_1d(ages_days, flat[:, j])
    return t_out.reshape(trail), rz_out.reshape(trail)


def velocity_autocovariance(
    result: StatisticsResult,
    item: str,
    *,
    weighted: bool = False,
):
    """Lagged velocity autocovariance, autocorrelation and integral time scale.

    **Estimator.**  Computes ``R_uu(tau_k) = cov(u_r, u_t)``, ``R_vv =
    cov(v_r, v_t)``, ``R_uv = cov(u_r, v_t)`` and ``R_vu = cov(v_r, u_t)``
    (m^2 s^-2, means removed), and the corresponding correlations
    ``rho_ab = R_ab / sqrt(var(a_r) * var(b_t))`` over the same samples.  For
    ``uu`` and ``vv`` only, computes the integral time scale in days as the
    trapezoidal integral of ``rho`` from ``(0, 1)`` over the listed ages to the
    first age with ``rho_k <= 0`` (zero crossing placed by linear interpolation
    between the last positive point and that age, including between ``(0, 1)``
    and the first age when ``rho_0 <= 0``), or to the last age with
    ``reached_zero = False`` when no age has ``rho_k <= 0``.

    **Denominator.**  ``n_vel`` (or raw integer ``n_vel_weight`` when
    ``weighted=True``, so the weight quantum cancels exactly); bins with
    ``n_vel <= 1``, zero denominator or zero variance have ``NaN`` correlation
    and ``NaN`` integral time scale.

    **Censoring rule.**  Each particle contributes once per listed age when
    both its release velocity and step-end velocity are finite and within
    bounds; ended, invalid and beyond-bound samples are excluded from
    ``n_vel``.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of an ``age_moments`` item with ``velocity: true``.
    weighted : bool, default False
        Use particle-weighted velocity sums and raw integer weight
        denominators.

    Returns
    -------
    xarray.Dataset
        ``n_vel`` (and ``weight_vel`` when ``weighted=True``),
        ``R_uu``, ``R_vv``, ``R_uv``, ``R_vu`` (units ``"m2 s-2"``),
        ``rho_uu``, ``rho_vv``, ``rho_uv``, ``rho_vu`` (units ``"1"``),
        ``integral_time_uu_days``, ``integral_time_vv_days`` (units
        ``"days"``), ``reached_zero_uu``, ``reached_zero_vv`` (bool).

    Raises
    ------
    ValueError
        Unknown or non-``age_moments`` item, missing ``velocity`` block, or
        ``weighted=True`` on an unweighted item.
    """
    import xarray as xr

    ds, raw_dense = _age_moments_raw(result, item, weighted, "velocity_autocovariance")
    blocks = ds.attrs.get("blocks") or {}
    if "velocity" not in blocks:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            "velocity_autocovariance requires a velocity block"
        )
    n_da = ds["n_vel"]
    if n_da.dims[0] != "moment_age":
        order = ("moment_age",) + tuple(d for d in n_da.dims if d != "moment_age")
        ds = ds.transpose(*order, ...)
        n_da = ds["n_vel"]
    n_vals = np.asarray(n_da.values, dtype=np.int64)
    dims = n_da.dims
    prefix = "wsum_" if weighted else "sum_"
    denom = (
        _raw_arr(ds, raw_dense, "n_vel_weight", dims)
        if weighted else n_vals.astype(np.float64)
    )
    single = (n_vals == 1) & (denom != 0.0)
    qu, _ = _symbol_quantum(result, ds, "ur", item, "velocity_autocovariance")
    qv, _ = _symbol_quantum(result, ds, "vr", item, "velocity_autocovariance")

    mi_ur = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}ur", dims), denom)
    mi_ut = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}ut", dims), denom)
    mi_vr = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}vr", dims), denom)
    mi_vt = _div_or_nan(_raw_arr(ds, raw_dense, f"{prefix}vt", dims), denom)

    var_ur = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ur__ur", dims), mi_ur, mi_ur, denom, qu * qu, single)
    var_ut = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ut__ut", dims), mi_ut, mi_ut, denom, qu * qu, single)
    var_vr = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vr__vr", dims), mi_vr, mi_vr, denom, qv * qv, single)
    var_vt = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vt__vt", dims), mi_vt, mi_vt, denom, qv * qv, single)

    r_uu = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ur__ut", dims), mi_ur, mi_ut, denom, qu * qu, single)
    r_vv = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vr__vt", dims), mi_vr, mi_vt, denom, qv * qv, single)
    r_uv = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}ur__vt", dims), mi_ur, mi_vt, denom, qu * qv, single)
    r_vu = _centered_moment(_raw_arr(ds, raw_dense, f"{prefix}vr__ut", dims), mi_vr, mi_ut, denom, qv * qu, single)

    def _corr(cov: np.ndarray, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        ok = (n_vals > 1) & np.isfinite(va) & np.isfinite(vb) & (va > 0.0) & (vb > 0.0)
        scale = np.zeros_like(cov, dtype=np.float64)
        scale[ok] = np.sqrt(va[ok] * vb[ok])
        return _div_or_nan(cov, scale)

    rho_uu = _corr(r_uu, var_ur, var_ut)
    rho_vv = _corr(r_vv, var_vr, var_vt)
    rho_uv = _corr(r_uv, var_ur, var_vt)
    rho_vu = _corr(r_vu, var_vr, var_ut)

    ages_days = np.asarray(n_da.coords["ages_days"].values, dtype=np.float64)
    t_uu, rz_uu = _integral_time_scale_nd(ages_days, rho_uu)
    t_vv, rz_vv = _integral_time_scale_nd(ages_days, rho_vv)
    trail_dims = dims[1:]

    r_attr = {"units": "m2 s-2", "denominator": "n_vel"}
    rho_attr = {"units": "1", "denominator": "n_vel"}
    data_vars: Dict[str, Any] = {
        "n_vel": (dims, n_da.values.copy()),
        "R_uu": (dims, r_uu, dict(r_attr)),
        "R_vv": (dims, r_vv, dict(r_attr)),
        "R_uv": (dims, r_uv, dict(r_attr)),
        "R_vu": (dims, r_vu, dict(r_attr)),
        "rho_uu": (dims, rho_uu, dict(rho_attr)),
        "rho_vv": (dims, rho_vv, dict(rho_attr)),
        "rho_uv": (dims, rho_uv, dict(rho_attr)),
        "rho_vu": (dims, rho_vu, dict(rho_attr)),
        "integral_time_uu_days": (trail_dims, t_uu, {"units": "days"}),
        "integral_time_vv_days": (trail_dims, t_vv, {"units": "days"}),
        "reached_zero_uu": (trail_dims, rz_uu),
        "reached_zero_vv": (trail_dims, rz_vv),
    }
    if weighted:
        wv = ds["n_vel_weight"]
        data_vars["weight_vel"] = (wv.dims, wv.values.copy(), dict(wv.attrs))
    coords = {k: v for k, v in n_da.coords.items()}
    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={
            "velocity": ds.attrs.get("velocity"),
            "denominator": "n_vel",
            "weighted": bool(weighted),
        },
    )


# ---------------------------------------------------------------------------
# Pair separation helpers: relative_dispersion, exit_times, fsle
# ---------------------------------------------------------------------------

def relative_dispersion(
    result: StatisticsResult,
    item: str,
):
    """Relative dispersion moments at listed ages from a ``pair_separation`` item.

    **Estimator.**  Computes ``mean_d = (sum_d / n) * q``,
    ``mean_d2 = (sum_d__d / n) * q^2``, ``mean_dx2 = (sum_dx__dx / n) * q^2``,
    ``mean_dy2 = (sum_dy__dy / n) * q^2`` and
    ``mean_dxdy = (sum_dx__dy / n) * q^2`` in float64 from the fixed-point
    integer sums divided by ``n`` before applying the ``separation`` quantum
    ``q``.  The quantization rounding term ``q^2 / 12`` (m^2) added by
    fixed-point rounding to each mean square is returned as the dataset
    attribute ``rounding_term`` and is not subtracted.  The closed-pair count
    ``closed`` is summed over ``cause``.

    **Denominator.**  ``n``: the number of pairs still open at each listed age
    with a finite, in-bound separation sample.  Closed pairs are excluded from
    the means and returned separately in ``closed``.  Bins with ``n == 0``
    return ``NaN``.

    **Censoring rule.**  Pairs that closed at or before an age (by beaching,
    leaving the domain or, with ``time.max_age_days``, expiry), pairs released too late to reach the age within the
    run, and invalid or beyond-bound samples are excluded from ``n``; closed
    pairs are counted in ``closed``.

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a ``pair_separation`` item run with ``moments: true``.

    Returns
    -------
    xarray.Dataset
        Dataset over ``(pair_age, <by>)`` with ``n``, ``closed``, ``mean_d``
        (m), ``mean_d2``, ``mean_dx2``, ``mean_dy2``, ``mean_dxdy`` (m^2),
        and attribute ``rounding_term``.

    Raises
    ------
    ValueError
        Unknown or non-``pair_separation`` item, or an item without
        ``moments: true``.
    """
    import xarray as xr

    ds = _require_item(result, item, "pair_separation", "relative_dispersion")
    needed = ("n", "sum_d", "sum_d__d", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy")
    if any(v not in ds for v in needed):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            "relative_dispersion requires moments: true"
        )
    qinfo = (ds.attrs.get("quantities") or {}).get("separation")
    if not isinstance(qinfo, Mapping) or "quantum" not in qinfo:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            "relative_dispersion requires separation quantum metadata in quantities"
        )

    n_da = ds["n"]
    dims = n_da.dims
    n_vals = np.asarray(n_da.values, dtype=np.int64)
    n_f = n_vals.astype(np.float64)

    if "closed" in ds:
        closed_da = ds["closed"].sum("cause")
        if closed_da.dims != dims:
            closed_da = closed_da.transpose(*dims)
        closed_vals = np.asarray(closed_da.values, dtype=np.int64).copy()
    else:
        closed_vals = np.zeros_like(n_vals, dtype=np.int64)

    q = float(qinfo["quantum"])
    q2 = q * q
    u = str(qinfo.get("units") or "m")
    sq_u = _sq_units(u)
    rounding_term = float(ds.attrs.get("rounding_term", q2 / 12.0))

    def _arr(name: str) -> np.ndarray:
        da = ds[name]
        if da.dims != dims:
            da = da.transpose(*dims)
        return np.asarray(da.values, dtype=np.float64)

    mean_d = _div_or_nan(_arr("sum_d"), n_f) * q
    mean_d2 = _div_or_nan(_arr("sum_d__d"), n_f) * q2
    mean_dx2 = _div_or_nan(_arr("sum_dx__dx"), n_f) * q2
    mean_dy2 = _div_or_nan(_arr("sum_dy__dy"), n_f) * q2
    mean_dxdy = _div_or_nan(_arr("sum_dx__dy"), n_f) * q2

    data_vars: Dict[str, Any] = {
        "n": (dims, n_vals.copy()),
        "closed": (dims, closed_vals),
        "mean_d": (dims, mean_d, {"units": u, "denominator": "n"}),
        "mean_d2": (dims, mean_d2, {**sq_u, "denominator": "n"}),
        "mean_dx2": (dims, mean_dx2, {**sq_u, "denominator": "n"}),
        "mean_dy2": (dims, mean_dy2, {**sq_u, "denominator": "n"}),
        "mean_dxdy": (dims, mean_dxdy, {**sq_u, "denominator": "n"}),
    }
    coords = {k: v for k, v in n_da.coords.items()}
    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={"rounding_term": rounding_term, "denominator": "n"},
    )


def _scan_pair_rows(
    result: StatisticsResult,
    item: str,
    n_scales: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Stream canonical passage rows of a ``pair_separation`` item once, returning
    per-scale row counts ``reached`` and completed exit-time arrays."""
    is_jobs = result.attrs.get("merged_kind") == "jobs"
    default_job = int(result.attrs.get("job", 0))
    dt = float(result.clock.dt)

    reached = np.zeros(n_scales, dtype=np.int64)
    job_parts: List[np.ndarray] = []
    part_parts: List[np.ndarray] = []
    partner_parts: List[np.ndarray] = []
    scale_parts: List[np.ndarray] = []
    tau_parts: List[np.ndarray] = []

    prev_key: Optional[Tuple[int, int, int]] = None
    prev_g = 0
    prev_frac = 0.0
    prev_scale = -1

    for block in result.rows(item):
        p_col = np.asarray(block["particle"], dtype=np.int64)
        n = int(p_col.size)
        if n == 0:
            continue
        q_col = np.asarray(block["partner"], dtype=np.int64)
        sc_col = np.asarray(block["scale"], dtype=np.int16)
        g_col = np.asarray(block["g"], dtype=np.int64)
        fr_col = np.asarray(block["frac"], dtype=np.float64)
        tv_col = np.asarray(block["tau_valid"], dtype=np.int8)
        jb_col = (
            np.asarray(block["job"], dtype=np.int64)
            if is_jobs else np.full(n, default_job, dtype=np.int64)
        )

        sc_i64 = sc_col.astype(np.int64, copy=False)
        valid_sc = (sc_i64 >= 0) & (sc_i64 < n_scales)
        if valid_sc.any():
            reached += np.bincount(sc_i64[valid_sc], minlength=n_scales).astype(
                np.int64, copy=False
            )

        same = np.zeros(n, dtype=bool)
        if prev_key is not None:
            same[0] = (
                (int(jb_col[0]), int(p_col[0]), int(q_col[0])) == prev_key
                and int(sc_col[0]) - 1 == prev_scale
            )
        if n > 1:
            same[1:] = (
                (jb_col[1:] == jb_col[:-1])
                & (p_col[1:] == p_col[:-1])
                & (q_col[1:] == q_col[:-1])
                & (sc_col[1:].astype(np.int32) - 1 == sc_col[:-1].astype(np.int32))
            )

        emit = (tv_col != 0) & same
        if emit.any():
            g_prev = np.empty(n, dtype=np.int64)
            fr_prev = np.empty(n, dtype=np.float64)
            g_prev[0] = prev_g
            fr_prev[0] = prev_frac
            if n > 1:
                g_prev[1:] = g_col[:-1]
                fr_prev[1:] = fr_col[:-1]
            tau_s = (
                (g_col[emit] - g_prev[emit]).astype(np.float64)
                + (fr_col[emit] - fr_prev[emit])
            ) * dt
            job_parts.append(jb_col[emit].copy())
            part_parts.append(p_col[emit].copy())
            partner_parts.append(q_col[emit].copy())
            scale_parts.append((sc_col[emit] - np.int16(1)).astype(np.int16, copy=False))
            tau_parts.append(tau_s)

        prev_key = (int(jb_col[-1]), int(p_col[-1]), int(q_col[-1]))
        prev_g = int(g_col[-1])
        prev_frac = float(fr_col[-1])
        prev_scale = int(sc_col[-1])

    if job_parts:
        et = {
            "job": np.concatenate(job_parts),
            "particle": np.concatenate(part_parts),
            "partner": np.concatenate(partner_parts),
            "scale": np.concatenate(scale_parts),
            "tau_s": np.concatenate(tau_parts),
        }
    else:
        et = {
            "job": np.empty(0, dtype=np.int64),
            "particle": np.empty(0, dtype=np.int64),
            "partner": np.empty(0, dtype=np.int64),
            "scale": np.empty(0, dtype=np.int16),
            "tau_s": np.empty(0, dtype=np.float64),
        }
    return reached, et


def exit_times(
    result: StatisticsResult,
    item: str,
) -> Dict[str, np.ndarray]:
    """Per-pair scale-to-scale exit times from the passage rows of a
    ``pair_separation`` item.

    **Estimator.**  Replays the item's canonical passage rows keyed by
    ``(job, particle, partner)`` and, for every row with ``tau_valid != 0``
    paired with that pair's immediately preceding passage row, computes
    ``tau_s = (float(g - g_prev) + (frac - frac_prev)) * dt`` (seconds) and
    labels the interval by its lower scale index ``scale - 1``.  ``job`` is
    the rows' ``job`` column on a jobs-merged store and the store's root
    ``job`` attribute otherwise (unmerged, legs-merged or shards-merged).

    **Denominator.**  Every completed scale interval recorded in the item's
    passage rows (across all pairs of the store, including pairs without a
    cohort).

    **Censoring rule.**  A pair that reached scale ``k`` and did not reach
    scale ``k + 1`` before the store's last covered step or its closure is
    censored at ``k`` and emits no completed interval; intervals started at
    scales already exceeded at release have ``tau_valid == 0`` and are not
    returned.  Because completed intervals exclude censored pairs, sample
    means of ``tau_s`` are biased towards fast separation when censoring is
    not small against the completed count.

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a ``pair_separation`` item run with ``scales_km`` and
        ``log: true``.

    Returns
    -------
    dict of str -> numpy.ndarray
        ``job`` (int64), ``particle`` (int64), ``partner`` (int64),
        ``scale`` (int16, lower scale index of the interval), ``tau_s``
        (float64, seconds).

    Raises
    ------
    ValueError
        Unknown or non-``pair_separation`` item, missing ``scales_km``, or
        missing passage rows (``log: false``).
    """
    ds = _require_item(result, item, "pair_separation", "exit_times")
    if "scale" not in ds.dims or "scale_km" not in ds.coords:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: exit_times requires scales_km"
        )
    if not _has_unnamed_stream(result, item):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            "exit_times needs the rows (run with log: true)"
        )
    n_scales = int(ds.sizes["scale"])
    _reached, et = _scan_pair_rows(result, item, n_scales)
    return et


def fsle(
    result: StatisticsResult,
    item: str,
    *,
    estimator: str = "mean_tau",
):
    """Finite-size Lyapunov exponent (FSLE) from a ``pair_separation`` item.

    **Estimator.**  With ``ratio[k] = scale_km[k + 1] / scale_km[k]``
    (``NaN`` at the last scale, where no next scale exists):

    - ``estimator="mean_tau"`` (Aurell et al. 1997): from the dense arrays
      over ``(scale, <by>)``, ``mean_tau_s = (sum_tau / completed) *
      tau_quantum_s`` and ``fsle_per_s = ln(ratio) / mean_tau_s`` (``NaN``
      where ``completed == 0``, where ``mean_tau_s == 0``, or at the last
      scale).
    - ``estimator="mean_inverse_tau"`` (Lumpkin & Elipot 2010): from the
      passage rows (``log: true``), ``fsle_per_s = ln(ratio) * mean(1 / tau)``
      over completed intervals with ``tau > 0``; intervals with ``tau == 0``
      are left out of the mean inverse and counted in the scalar ``zero_tau``.
      Every count (``reached``, ``completed``, ``censored``) comes from the
      rows across all pairs of the store (including pairs without a cohort),
      so the result has dimension ``("scale",)`` only.

    **Denominator.**  ``completed`` under ``mean_tau`` (per ``(scale, <by>)``
    bin); completed intervals with ``tau > 0`` from the rows under
    ``mean_inverse_tau``.

    **Censoring rule.**  A pair that reached scale ``k`` and did not reach
    scale ``k + 1`` before the store's last covered step or its closure is
    censored at ``k`` (``censored = reached - completed``, and ``0`` at the
    last scale where no interval exists).  Both estimators average over
    completed intervals only, so the estimated rate is biased towards fast
    separation when ``censored`` is not small against ``completed``.

    Parameters
    ----------
    result : StatisticsResult
        Store opened with :func:`~kelp.statistics.read.open_statistics`.
    item : str
        Name of a ``pair_separation`` item run with ``scales_km``.
    estimator : {"mean_tau", "mean_inverse_tau"}, default "mean_tau"
        FSLE estimator.

    Returns
    -------
    xarray.Dataset
        With ``estimator="mean_tau"``: dataset over ``(scale, <by>)`` with
        ``ratio``, ``reached``, ``completed``, ``censored``, ``mean_tau_s``,
        ``fsle_per_s``, and ``scale_km`` coordinate.
        With ``estimator="mean_inverse_tau"``: dataset over ``("scale",)``
        with ``ratio``, ``reached``, ``completed``, ``censored``,
        ``fsle_per_s``, scalar ``zero_tau``, and ``scale_km`` coordinate.

    Raises
    ------
    ValueError
        Unknown ``estimator``, unknown or non-``pair_separation`` item,
        missing ``scales_km``, or ``estimator="mean_inverse_tau"`` without
        logged passage rows.
    """
    import xarray as xr

    if estimator not in ("mean_tau", "mean_inverse_tau"):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: fsle: "
            f"unknown estimator {estimator!r}; valid: mean_tau, mean_inverse_tau"
        )
    ds = _require_item(result, item, "pair_separation", "fsle")
    if "scale" not in ds.dims or "scale_km" not in ds.coords or "reached" not in ds:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: fsle requires scales_km"
        )

    scales_km = np.asarray(ds.coords["scale_km"].values, dtype=np.float64)
    n_scales = int(scales_km.size)
    ratio = np.full(n_scales, np.nan, dtype=np.float64)
    if n_scales >= 2:
        ratio[:-1] = scales_km[1:] / scales_km[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_ratio = np.log(ratio)

    if estimator == "mean_tau":
        reached_da = ds["reached"]
        if reached_da.dims[0] != "scale":
            order = ("scale",) + tuple(d for d in reached_da.dims if d != "scale")
            ds = ds.transpose(*order, ...)
            reached_da = ds["reached"]
        dims = reached_da.dims
        reached_vals = np.asarray(reached_da.values, dtype=np.int64).copy()
        completed_vals = np.asarray(
            ds["completed"].transpose(*dims).values, dtype=np.int64
        ).copy()
        sum_tau_vals = np.asarray(
            ds["sum_tau"].transpose(*dims).values, dtype=np.float64
        )
        censored_vals = reached_vals - completed_vals
        censored_vals[-1, ...] = 0

        tau_q = float(ds.attrs.get("tau_quantum_s", 1.0))
        mean_tau_s = _div_or_nan(sum_tau_vals, completed_vals.astype(np.float64)) * tau_q
        mean_tau_s[-1, ...] = np.nan

        ln_r = ln_ratio.reshape((-1,) + (1,) * (mean_tau_s.ndim - 1))
        ok = (
            (completed_vals > 0)
            & np.isfinite(mean_tau_s)
            & (mean_tau_s > 0.0)
            & np.isfinite(ln_r)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            fsle_per_s = np.where(ok, ln_r / np.where(ok, mean_tau_s, 1.0), np.nan)
        fsle_per_s[-1, ...] = np.nan

        data_vars: Dict[str, Any] = {
            "ratio": (("scale",), ratio, {"units": "1"}),
            "reached": (dims, reached_vals),
            "completed": (dims, completed_vals),
            "censored": (dims, censored_vals),
            "mean_tau_s": (dims, mean_tau_s, {"units": "s", "denominator": "completed"}),
            "fsle_per_s": (
                dims,
                fsle_per_s,
                {"units": "s-1", "estimator": "mean_tau", "denominator": "completed"},
            ),
        }
        coords = {k: v for k, v in reached_da.coords.items()}
        return xr.Dataset(
            data_vars,
            coords=coords,
            attrs={
                "estimator": "mean_tau",
                "denominator": "completed",
                "tau_quantum_s": tau_q,
            },
        )

    # estimator == "mean_inverse_tau"
    if not _has_unnamed_stream(result, item):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: "
            "fsle(estimator='mean_inverse_tau') needs the rows (run with log: true)"
        )
    reached_rows, et = _scan_pair_rows(result, item, n_scales)
    et_sc = et["scale"].astype(np.int64, copy=False)
    et_tau = et["tau_s"]
    in_range = (et_sc >= 0) & (et_sc < n_scales - 1)
    et_sc_r = et_sc[in_range]
    et_tau_r = et_tau[in_range]

    completed_rows = np.bincount(et_sc_r, minlength=n_scales).astype(np.int64, copy=False)
    censored_rows = reached_rows - completed_rows
    censored_rows[-1] = 0

    is_zero = et_tau_r == 0.0
    n_zero = int(np.count_nonzero(is_zero))
    is_pos = et_tau_r > 0.0
    pos_cnt = np.bincount(et_sc_r[is_pos], minlength=n_scales).astype(np.int64, copy=False)
    if np.any(is_pos):
        inv_sum = np.bincount(
            et_sc_r[is_pos],
            weights=1.0 / et_tau_r[is_pos],
            minlength=n_scales,
        ).astype(np.float64, copy=False)
    else:
        inv_sum = np.zeros(n_scales, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_inv = _div_or_nan(inv_sum, pos_cnt.astype(np.float64))
        ok = (pos_cnt > 0) & np.isfinite(ln_ratio)
        fsle_per_s = np.where(ok, ln_ratio * np.where(ok, mean_inv, 0.0), np.nan)
    fsle_per_s[-1] = np.nan

    data_vars = {
        "ratio": (("scale",), ratio, {"units": "1"}),
        "reached": (("scale",), reached_rows),
        "completed": (("scale",), completed_rows),
        "censored": (("scale",), censored_rows),
        "fsle_per_s": (
            ("scale",),
            fsle_per_s,
            {
                "units": "s-1",
                "estimator": "mean_inverse_tau",
                "denominator": "completed_positive_tau",
            },
        ),
        "zero_tau": ((), np.int64(n_zero)),
    }
    coords = {"scale_km": ds.coords["scale_km"]}
    return xr.Dataset(
        data_vars,
        coords=coords,
        attrs={
            "estimator": "mean_inverse_tau",
            "denominator": "completed_positive_tau",
        },
    )


# ---------------------------------------------------------------------------
# Groups file writer (two-pass runs)
# ---------------------------------------------------------------------------

def write_groups(
    path: Union[str, os.PathLike],
    result: StatisticsResult,
    values: ArrayLike,
    var: str = "group",
) -> None:
    """Write a per-particle NetCDF groups file from a first-pass statistics store.

    **Estimator.**  Pairs each row of ``result.table("_set")`` (in its order)
    with its caller-supplied non-negative integer group label and records the
    store's trajectory key, KELP version, sorted distinct ``group_values`` and
    per-job metadata (``job``, ``n_particles``, ``t_g0_hex``, and
    ``release_fingerprint`` when present) so a second pass with
    ``statistics.groups`` can verify it runs the same trajectories, and the
    store's ``realization`` (global attribute ``realization``, every store),
    so a second pass that draws random numbers per realization refuses
    another realization.

    **Denominator.**  Every row of ``result.table("_set")`` (one row per
    ``particle``, or per ``(job, particle)`` in a jobs-merged store).

    **Censoring rule.**  No rows are dropped or filtered; ``values`` must
    assign a non-negative integer group to every particle of the store.

    Parameters
    ----------
    path : path-like
        Destination NetCDF file path.
    result : StatisticsResult
        First-pass store opened with :func:`~kelp.statistics.read.open_statistics`.
    values : array_like of int
        1-D sequence of non-negative integers, one per row of
        ``result.table("_set")`` in its order.
    var : str, default "group"
        Name of the group variable written to the NetCDF file.

    Raises
    ------
    ValueError
        Invalid ``var``, wrong shape/dtype/sign of ``values``, or missing
        ``_set`` table or ``compat`` metadata in ``result``.
    """
    import xarray as xr

    if not isinstance(var, str) or not var or var in ("particle", "job"):
        raise ValueError(
            f"statistics store {result.path}: write_groups: invalid variable name {var!r}; "
            "valid: a non-empty name other than 'particle' or 'job'"
        )
    if "_set" not in result._tables:
        raise ValueError(f"statistics store {result.path}: write_groups: store has no '_set' table")
    compat = result.attrs.get("compat")
    if not isinstance(compat, dict):
        raise ValueError(f"statistics store {result.path}: write_groups: store has no compat attribute")

    set_tab = result.table("_set")
    n_rows = int(set_tab.sizes["particle"])
    arr = np.asarray(values)
    if arr.ndim != 1 or int(arr.size) != n_rows:
        raise ValueError(
            f"statistics store {result.path}: write_groups: values must be 1-D of length {n_rows} "
            f"(matching tables/_set), got shape {arr.shape}"
        )
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"statistics store {result.path}: write_groups: values must be integers >= 0, "
            f"got dtype {arr.dtype}"
        )
    if arr.size > 0:
        if int(arr.min()) < 0:
            raise ValueError(f"statistics store {result.path}: write_groups: group values must be >= 0")
        if int(arr.max()) > int(np.iinfo(np.int32).max):
            raise ValueError(
                f"statistics store {result.path}: write_groups: group values must fit in int32"
            )
    vals_i32 = arr.astype(np.int32)

    particles = np.asarray(set_tab["particle"].values, dtype=np.int64)
    if "job" in set_tab:
        jobs_col = np.asarray(set_tab["job"].values, dtype=np.int64)
    else:
        jobs_col = np.full(n_rows, int(result.attrs["job"]), dtype=np.int64)

    tkey = _groups.trajectory_key(compat)
    resolved = json.loads(compat["resolved"]["text"])
    kelp_ver = str(resolved.get("kelp_version", result.attrs.get("kelp_version", "")))

    jobs_meta: List[Dict[str, Any]] = []
    if "jobs" in result.attrs and result.attrs["jobs"]:
        for j_entry in result.attrs["jobs"]:
            jb = int(j_entry["job"])
            entry: Dict[str, Any] = {
                "job": jb,
                "n_particles": int(np.count_nonzero(jobs_col == jb)),
                "t_g0_hex": str(j_entry["t_g0_hex"]),
            }
            if j_entry.get("release_fingerprint") is not None:
                entry["release_fingerprint"] = str(j_entry["release_fingerprint"])
            jobs_meta.append(entry)
    else:
        jb = int(result.attrs["job"])
        entry = {
            "job": jb,
            "n_particles": n_rows,
            "t_g0_hex": str(result.attrs["t_g0_hex"]),
        }
        if result.attrs.get("release_fingerprint") is not None:
            entry["release_fingerprint"] = str(result.attrs["release_fingerprint"])
        jobs_meta.append(entry)

    group_values = np.unique(vals_i32).astype(np.int32)
    file_attrs: Dict[str, Any] = {
        "group_values": group_values,
        "trajectory_key": tkey,
        "kelp_version": kelp_ver,
        "jobs": json.dumps(jobs_meta, sort_keys=True, separators=(",", ":")),
    }
    if result.attrs.get("realization") is not None:
        # random draws are keyed by the realization: the groups hold its fates
        file_attrs["realization"] = np.int32(result.attrs["realization"])
    ds = xr.Dataset(
        {
            "particle": (("row",), particles),
            "job": (("row",), jobs_col),
            var: (("row",), vals_i32),
        },
        attrs=file_attrs,
    )
    ds.to_netcdf(str(path))


# ---------------------------------------------------------------------------
# Transports on the faces of a lon-lat grid: face_transports helpers
# ---------------------------------------------------------------------------

#: The item's own dims; every other dim of a face array is a ``by`` dim.
_FACE_OWN_DIMS = ("vertical", "lat", "lon", "lat_edge", "lon_edge", "depth_edge")

#: The ``convention`` attribute of :func:`face_divergence`.
FACE_DIVERGENCE_CONVENTION = (
    "divergence = outflow minus inflow through the faces of every cell (east face minus "
    "west face of east, north face minus south face of north, lower minus upper face of "
    "down), counted toward larger longitude, latitude and depth in physical time; it equals "
    "the step starts minus the step ends in the cell in physical-time order (in a backward "
    "run the end of each step in physical time is its start in the run), for the crossings "
    "the slice holds; with a vertical axis and without down the faces are summed over the "
    "vertical axis first, which holds the identity only when no crossing fell outside the "
    "bins (outside)")

#: The ``convention`` attribute of :func:`barotropic_streamfunction`.
BAROTROPIC_CONVENTION = (
    "eastward transport = -dpsi/dy, northward transport = dpsi/dx; psi = 0 at the corner of "
    "the first latitude and longitude edges; with E = east and N = north summed over the "
    "vertical axis, EJ[J, I] = sum over j < J of E[j, I mod M], NI[J, I] = sum over i < I of "
    "N[J, i]: psi_north = -EJ[J, 0] + NI[J, I] (up the first meridian, then along the "
    "parallel), psi_east = NI[0, I] - EJ[J, I] (along the first parallel, then up the "
    "meridian), residual = psi_north - psi_east = the horizontal divergence (east and north "
    "faces only, summed over the vertical axis) summed over the cells south-west of the "
    "corner; with down listed this is not the sum of face_divergence over depth, which adds "
    "the down faces of the first and last depth edges; one horizontal family: psi_north = NI (the first meridian "
    "taken as a streamline) or psi_east = -EJ (the first parallel)")

#: The ``convention`` attribute of :func:`overturning_streamfunction`.
OVERTURNING_CONVENTION = (
    "psi[K, J] = sum over the vertical bins k < K and over longitude of north[k, J, lon]: "
    "the net northward transport through the latitude edge J between the first vertical "
    "edge and the vertical edge K; psi = 0 at the first edge: the shallowest configured "
    "depth edge for depth bins (the surface only when that edge is 0 m), the smallest edge "
    "for a scalar axis; crossings outside the axis are not in psi")


def _face_item(result: StatisticsResult, item: str, weighted: Optional[bool], caller: str):
    """The dataset of a ``face_transports`` item, whether the weight twins
    are read, the exact int64 arrays of the store (weighted) and the scale."""
    ds = _require_item(result, item, "face_transports", caller)
    has_twins = "outside_weight" in ds.data_vars
    if weighted is not None and not isinstance(weighted, (bool, np.bool_)):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: weighted must be "
            f"None, True or False, got {weighted!r}")
    if weighted is None:
        weighted = has_twins
    if weighted and (not has_twins or "weight_quantum" not in ds.attrs):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: weighted=True "
            "requires an item run with weighted: true; the item has no weight arrays")
    raw = None
    scale = None
    if weighted:
        raw = read_generation(result.path, result.generation, verify=False)["dense"][item]
        scale = float(ds.attrs["weight_quantum"])
    return ds, bool(weighted), raw, scale


def _listed_faces(ds) -> List[str]:
    if "face" in ds.coords:
        return [str(f) for f in np.asarray(ds["face"].values).tolist()]
    return [str(f) for f in (ds.attrs.get("faces") or [])]


def _face_array(ds, raw, name: str, weighted: bool) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """The int64 array of a family (its weight twin when weighted), with the
    ``by`` dims first and the item's own dims in the store's order."""
    key = f"{name}_weight" if weighted else name
    if raw is not None:
        arr, dims = raw[key]
        arr, dims = np.asarray(arr), tuple(dims)
    else:
        arr, dims = np.asarray(ds[key].values), tuple(ds[key].dims)
    by = tuple(d for d in dims if d not in _FACE_OWN_DIMS)
    own = tuple(d for d in dims if d in _FACE_OWN_DIMS)
    order = by + own
    if order != dims:
        arr = np.transpose(arr, [dims.index(d) for d in order])
    return np.asarray(arr, dtype=np.int64), order


def _require_faces(result: StatisticsResult, ds, item: str, caller: str,
                   need: Sequence[str], what: str) -> None:
    listed = _listed_faces(ds)
    missing = [f for f in need if f not in listed or f not in ds.data_vars]
    if missing:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: {what}; the item lists "
            f"{', '.join(listed) or 'none'}; missing: {', '.join(missing)}")


def _by_dims(dims: Tuple[str, ...]) -> Tuple[str, ...]:
    return tuple(d for d in dims if d not in _FACE_OWN_DIMS)


def _by_coords(ds, by: Tuple[str, ...]) -> Dict[str, Any]:
    """The coordinates of ``ds`` that lie on the ``by`` dims alone."""
    out: Dict[str, Any] = {}
    for name, c in ds.coords.items():
        if c.dims and set(c.dims) <= set(by):
            out[name] = c.variable
    return out


def _transport_attrs(ds, weighted: bool, convention: str) -> Dict[str, Any]:
    attrs: Dict[str, Any] = {}
    if weighted:
        if ds.attrs.get("weight_units") is not None:
            attrs["units"] = str(ds.attrs["weight_units"])
    else:
        attrs["units"] = "particles"
    attrs["convention"] = convention
    attrs["time_division"] = "none"
    return attrs


def _scaled(a: np.ndarray, scale: Optional[float]) -> np.ndarray:
    """int64 counts unchanged; exact int64 weight sums decoded to float64."""
    return a if scale is None else a.astype(np.float64) * scale


def _vertical_sum(a: np.ndarray, dims: Tuple[str, ...]) -> Tuple[np.ndarray, Tuple[str, ...]]:
    if "vertical" not in dims:
        return a, dims
    k = dims.index("vertical")
    return a.sum(axis=k, dtype=np.int64), dims[:k] + dims[k + 1:]


def face_divergence(result: StatisticsResult, item: str, *,
                    weighted: Optional[bool] = None):
    """Flux divergence of every cell of a ``face_transports`` item.

    ``divergence = outflow - inflow`` through the faces of each cell: the
    east face minus the west face of ``east``, the north face minus the
    south face of ``north`` and, with ``down`` listed, the lower face minus
    the upper face of ``down``.  The faces count toward larger longitude,
    latitude and depth in physical time, so by the item's cell identity the
    divergence equals the step starts minus the step ends in the cell **in
    physical-time order**: in a backward run each step's end in physical
    time is its start in the run, so a particle tracked backward from A to B
    is a source (+) at B and a sink (-) at A.  The identity covers the
    crossings the slice holds (a crossing outside the grid or the vertical
    bins, or with a ``by`` key of -1, is in ``outside`` instead).  A closed
    set of paths has zero divergence everywhere and an open stream tube is a
    source where it starts and a sink where it ends, in physical time.

    With ``down`` listed the result is per depth bin (the walk's bins).
    Otherwise the faces are summed over the item's vertical axis first, if it
    has one; that sum holds the identity only when no crossing fell outside
    the bins, so the item's ``outside`` is returned beside the divergence.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``face_transports`` item listing ``east`` and ``north``.
    weighted : bool, optional
        ``None`` (default): weighted when the item has weight twins.
        ``True``: the weight sums (exact int64 arithmetic on the stored
        integers, decoded to float64 by the item's ``weight_quantum``);
        ``False``: the signed particle counts (int64).

    Returns
    -------
    xarray.Dataset
        ``divergence`` on ``(<by>..., [vertical,] lat, lon)`` and ``outside``
        on ``face`` (``outside_weight`` when weighted, else ``outside``);
        attributes ``units`` (the item's ``weight_units`` when weighted and
        present, left out otherwise; ``"particles"`` when not weighted),
        ``convention``, ``time_division = "none"`` and ``vertical_sum`` (1
        when a vertical axis was summed, else 0).

    Raises
    ------
    ValueError
        Unknown item or an item of another type; an item without ``east`` or
        ``north`` (a missing family is never read as zero); ``weighted=True``
        on an item without weight twins.
    """
    import xarray as xr

    caller = "face_divergence"
    ds, weighted, raw, scale = _face_item(result, item, weighted, caller)
    _require_faces(result, ds, item, caller, ("east", "north"),
                   "the divergence of a cell needs its east and north faces")
    listed = _listed_faces(ds)
    E, e_dims = _face_array(ds, raw, "east", weighted)
    N, n_dims = _face_array(ds, raw, "north", weighted)
    by = _by_dims(e_dims)
    nlon = int(ds.sizes["lon"])
    full_turn = int(ds.sizes["lon_edge"]) == nlon
    down = "down" in listed
    if down:
        _require_faces(result, ds, item, caller, ("down",), "the down faces are listed")
        D, _d_dims = _face_array(ds, raw, "down", weighted)
        vertical_sum = 0
    else:
        vertical_sum = 1 if "vertical" in e_dims else 0
        E, e_dims = _vertical_sum(E, e_dims)
        N, n_dims = _vertical_sum(N, n_dims)
    if full_turn:
        div = np.roll(E, -1, axis=-1) - E                # E[(i + 1) mod nlon] - E[i]
    else:
        div = E[..., 1:] - E[..., :-1]
    div = div + (N[..., 1:, :] - N[..., :-1, :])
    if down:
        div = div + (D[..., 1:, :, :] - D[..., :-1, :, :])
    out_dims = by + (("vertical",) if down else ()) + ("lat", "lon")
    coords: Dict[str, Any] = _by_coords(ds, by)
    coords["lat"] = ds["lat"].variable
    coords["lon"] = ds["lon"].variable
    if down:
        for name in ("vertical_lo", "vertical_hi"):
            if name in ds.coords:
                coords[name] = ds[name].variable
    o_raw, _o_dims = _face_array(ds, raw, "outside", weighted)
    coords["face"] = ds["face"].variable
    attrs = _transport_attrs(ds, weighted, FACE_DIVERGENCE_CONVENTION)
    attrs["vertical_sum"] = vertical_sum
    return xr.Dataset({"divergence": (out_dims, _scaled(div, scale)),
                       "outside": (("face",), _scaled(o_raw, scale))},
                      coords=coords, attrs=attrs)


def barotropic_streamfunction(result: StatisticsResult, item: str, *,
                              weighted: Optional[bool] = None):
    """Barotropic streamfunction of a ``face_transports`` item on the grid corners.

    With ``E`` = ``east`` and ``N`` = ``north`` summed over the vertical axis,
    on the corners ``(lat_edge J, lon_corner I)``, ``I = 0 .. nlon``
    (``lon_corner`` holds all ``nlon + 1`` longitude edges; on a full-turn
    grid the last corner is the first one a turn later and ``E`` there is
    ``E`` at edge 0)::

        EJ[J, I] = sum over j < J of E[j, I mod M]
        NI[J, I] = sum over i < I of N[J, i]
        psi_north[J, I] = -EJ[J, 0] + NI[J, I]   # up the first meridian, then along parallel J
        psi_east[J, I]  =  NI[0, I] - EJ[J, I]   # along the first parallel, then up meridian I
        residual        = psi_north - psi_east

    so that the eastward transport is ``-dpsi/dy`` and the northward one
    ``dpsi/dx`` (the usual oceanographic sign: a counter-clockwise gyre is a
    minimum of ``psi``), and ``psi`` is zero at the corner of the grid's first
    latitude and longitude edges.  The residual is the **horizontal**
    divergence (the ``east`` and ``north`` faces only, summed over the
    vertical axis) summed over the cells south-west of each corner, so it is
    exactly zero for every set of paths whose vertically summed horizontal
    flow is divergence-free, also for circumpolar flow and flow through a
    regional grid.  With ``down`` listed it is not the sum over depth of
    :func:`face_divergence`, which also holds the ``down`` faces of the first
    and last depth edges: a closed overturning cell that crosses an outer
    depth edge has zero :func:`face_divergence` and a nonzero residual.  An item with one horizontal family has one path:
    ``psi_north = NI`` (``anchor = "first meridian"``: the first meridian is
    taken as a streamline) or ``psi_east = -EJ`` (``anchor = "first
    parallel"``).

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``face_transports`` item listing ``east`` or ``north``.
    weighted : bool, optional
        As in :func:`face_divergence`.

    Returns
    -------
    xarray.Dataset
        On ``(<by>..., lat_edge, lon_corner)``: ``psi_north``, ``psi_east``
        and ``residual`` (``anchor = "corner"``) with both horizontal
        families, else the one path; int64 counts, or float64 weight sums
        from exact int64 arithmetic.  Attributes ``units``, ``convention``,
        ``time_division = "none"``, ``anchor``.  No division by time.

    Raises
    ------
    ValueError
        Unknown item or an item of another type; an item with neither
        ``east`` nor ``north``; ``weighted=True`` without weight twins.
    """
    import xarray as xr

    caller = "barotropic_streamfunction"
    ds, weighted, raw, scale = _face_item(result, item, weighted, caller)
    listed = _listed_faces(ds)
    has_e = "east" in listed and "east" in ds.data_vars
    has_n = "north" in listed and "north" in ds.data_vars
    if not (has_e or has_n):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: the barotropic "
            f"streamfunction needs the east or the north faces; the item lists "
            f"{', '.join(listed) or 'none'}")
    nlat = int(ds.sizes["lat"])
    nlon = int(ds.sizes["lon"])
    m = int(ds.sizes["lon_edge"])
    full_turn = m == nlon
    columns = np.arange(nlon + 1) % m
    EJ = NI = None
    by: Tuple[str, ...] = ()
    if has_e:
        E, e_dims = _vertical_sum(*_face_array(ds, raw, "east", weighted))
        by = _by_dims(e_dims)
        cum = np.zeros(E.shape[:-2] + (nlat + 1, m), dtype=np.int64)
        cum[..., 1:, :] = np.cumsum(E, axis=-2)
        EJ = cum[..., columns]
    if has_n:
        N, n_dims = _vertical_sum(*_face_array(ds, raw, "north", weighted))
        by = _by_dims(n_dims)
        NI = np.zeros(N.shape[:-2] + (nlat + 1, nlon + 1), dtype=np.int64)
        NI[..., :, 1:] = np.cumsum(N, axis=-1)
    dims = by + ("lat_edge", "lon_corner")
    data: Dict[str, Any] = {}
    if has_e and has_n:
        psi_north = -EJ[..., :, :1] + NI
        psi_east = NI[..., :1, :] - EJ
        data["psi_north"] = (dims, _scaled(psi_north, scale))
        data["psi_east"] = (dims, _scaled(psi_east, scale))
        data["residual"] = (dims, _scaled(psi_north - psi_east, scale))
        anchor = "corner"
    elif has_n:
        data["psi_north"] = (dims, _scaled(NI, scale))
        anchor = "first meridian"
    else:
        data["psi_east"] = (dims, _scaled(-EJ, scale))
        anchor = "first parallel"
    lon_edge = np.asarray(ds["lon_edge"].values, dtype=np.float64)
    lon_corner = (np.append(lon_edge, lon_edge[0] + 360.0) if full_turn else lon_edge.copy())
    coords: Dict[str, Any] = _by_coords(ds, by)
    coords["lat_edge"] = ds["lat_edge"].variable
    coords["lon_corner"] = (("lon_corner",), lon_corner)
    attrs = _transport_attrs(ds, weighted, BAROTROPIC_CONVENTION)
    attrs["anchor"] = anchor
    return xr.Dataset(data, coords=coords, attrs=attrs)


def overturning_streamfunction(result: StatisticsResult, item: str, *,
                               weighted: Optional[bool] = None):
    """Overturning streamfunction of a ``face_transports`` item.

    ``psi[K, J]`` = the sum over the vertical bins ``k < K`` and over
    longitude of ``north[k, J, lon]``: the net northward transport through
    the latitude edge ``J`` between the first vertical edge and the vertical
    edge ``K``, on ``vertical_edge K = 0 .. V``.  ``psi[0, :]`` is zero at
    that reference: for depth bins the shallowest configured depth edge,
    which is the surface only when that edge is 0 m (with edges from 10 m
    the reference is 10 m, and crossings above it are in ``outside``, not in
    ``psi``); for a scalar axis its smallest edge.  With depth bins a
    northward upper flow over a southward deeper one gives a positive
    ``psi`` between them.

    Parameters
    ----------
    result : StatisticsResult
    item : str
        Name of a ``face_transports`` item listing ``north``, with a
        ``vertical`` axis (depth bins or a scalar).
    weighted : bool, optional
        As in :func:`face_divergence`.

    Returns
    -------
    xarray.DataArray
        ``psi`` on ``(<by>..., vertical_edge, lat_edge)``: int64 counts, or
        float64 weight sums from exact int64 arithmetic; attributes
        ``units``, ``convention``, ``time_division = "none"`` and the item's
        ``vertical``; ``vertical_edge`` carries the item's
        ``vertical_units`` when it has them.  No division by time.

    Raises
    ------
    ValueError
        Unknown item or an item of another type; an item without ``north``
        or without a vertical axis; ``weighted=True`` without weight twins.
    """
    import xarray as xr

    caller = "overturning_streamfunction"
    ds, weighted, raw, scale = _face_item(result, item, weighted, caller)
    _require_faces(result, ds, item, caller, ("north",),
                   "the overturning streamfunction needs the north faces")
    N, dims = _face_array(ds, raw, "north", weighted)
    if "vertical" not in dims or "vertical_lo" not in ds.coords:
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: {caller}: the overturning "
            "streamfunction needs a vertical axis (vertical: depth_bins or a variable); "
            "the item has none")
    by = _by_dims(dims)
    zonal = N.sum(axis=dims.index("lon"), dtype=np.int64)      # (by..., vertical, lat_edge)
    psi = np.zeros(zonal.shape[:-2] + (zonal.shape[-2] + 1, zonal.shape[-1]), dtype=np.int64)
    psi[..., 1:, :] = np.cumsum(zonal, axis=-2)
    lo = np.asarray(ds["vertical_lo"].values, dtype=np.float64)
    hi = np.asarray(ds["vertical_hi"].values, dtype=np.float64)
    vedge_attrs = ({"units": str(ds.attrs["vertical_units"])}
                   if ds.attrs.get("vertical_units") is not None else {})
    coords: Dict[str, Any] = _by_coords(ds, by)
    coords["vertical_edge"] = (("vertical_edge",), np.append(lo, hi[-1]), vedge_attrs)
    coords["lat_edge"] = ds["lat_edge"].variable
    attrs = _transport_attrs(ds, weighted, OVERTURNING_CONVENTION)
    attrs["vertical"] = str(ds.attrs.get("vertical", ""))
    return xr.DataArray(_scaled(psi, scale), dims=by + ("vertical_edge", "lat_edge"),
                        coords=coords, name="psi", attrs=attrs)
