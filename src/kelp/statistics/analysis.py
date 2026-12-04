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
  inside (from a ``counts`` item) or at listed ages (from a ``snapshots``
  item);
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

from .field_events import (
    STATUS_AFTER_GAP,
    STATUS_BEACHED,
    STATUS_GAP,
    STATUS_OUTSIDE,
    STATUS_RELEASE,
    STATUS_RESUSPENDED,
    elapsed,
)
from . import groups as _groups
from .read import StatisticsResult, open_statistics
from .regions import CAUSE_BEACHED, CAUSE_LEFT, CAUSE_OUTSIDE, KIND_ENTRY, KIND_EXIT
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
    "dispersion",
    "diffusivity",
    "davis_diffusivity",
    "velocity_autocovariance",
    "relative_dispersion",
    "fsle",
    "exit_times",
    "write_groups",
    "compare_statistics",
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

        # 4. beached / outside at (g, 1.0)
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
    next crossing of ``level`` or at ``gap``, ``beached``, ``outside`` or the
    end of the track (``open``).  ``side`` is ``+1`` where the field is at or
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
    ``outside`` before ``T_steps``, ``from_start`` on a pass in an interval
    begun by ``release`` / ``after_gap`` / ``resuspended``, and ``pending``
    when the interval is still open at censoring with elapsed steps
    ``< T_steps``.

    **Denominator.**  All tracks in the exploratory streams matching the
    selected ``field`` and ``level``.  On a store written with
    ``stream.sample < 1``, the result covers the hash-sampled particles only.

    **Censoring rule.**  Each track is censored at ``(S + 1, 0.0)`` where
    ``S`` is the store's last covered step (or ``covered_steps[1] + rebase``
    of the track's own job in a jobs-merged store).  Closures ``beached`` and
    ``outside`` at step ``g`` are evaluated at ``(g + 1, 0.0)``; ``gap`` at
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
                if iv.end_kind in ("beached", "outside"):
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
    ``outside`` or the end of the track (``open`` at ``(S + 1, 0.0)``, per job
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
            if iv.end_kind in ("beached", "outside"):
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
        weights = {"quantum": weights.get("quantum"), "units": weights.get("units")}

    pairs = cfg.get("pairs")
    if isinstance(pairs, dict):
        pairs = {"max_cluster": pairs.get("max_cluster")}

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
    ``age_bins``, ``windows``, ``cohorts``, ``weights`` (quantum and units),
    ``pairs`` (``max_cluster``; the cluster seed column is not compared),
    ``quantities``, ``beyond_max``, ``fields``, ``references``, and the
    SHA-256 provenance of every file-backed input (paths themselves are
    ignored).  Never compared: ``output_path``, ``max_memory_gb``,
    ``trajectories``, ``job``, ``headroom``, ``groups`` (the groups file path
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
    jobs-merged store) or ended by ``beached`` or ``outside`` is right-censored;
    the counts ``censored_open``, ``censored_beached`` and ``censored_outside``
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
        ``censored_open``, ``censored_beached``, ``censored_outside``.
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
    censored = is_open | is_beached | is_outside

    def _pack(m: Optional[np.ndarray]) -> Dict[str, Any]:
        if m is None:
            d, c, op, be, ou = durations, censored, is_open, is_beached, is_outside
        else:
            d, c = durations[m], censored[m]
            op, be, ou = is_open[m], is_beached[m], is_outside[m]
        res_km = survival(d, c)
        res_km["n"] = int(d.size)
        res_km["censored_open"] = int(np.count_nonzero(op))
        res_km["censored_beached"] = int(np.count_nonzero(be))
        res_km["censored_outside"] = int(np.count_nonzero(ou))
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
    ``beached`` or ``outside`` have ``censored == True``.  Open stays whose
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


def connectivity(
    result: StatisticsResult,
    item: str,
    kind: str = "first_entry",
    counts_item: Optional[str] = None,
    snapshots_item: Optional[str] = None,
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
    - ``kind="at_age"``: ``count / (count.sum(<non-denominator dims>) + outside
      + ended.sum("end_state"))`` from the named ``snapshots`` item
      (``snapshots_item`` or ``item``), per age, cohort (and group when
      present) and layer (dimensionless, units ``"1"``).

    **Denominator.**
    - ``first_entry`` and ``time``: number of particles in each cohort from
      ``tables/_set`` (``NaN`` where a cohort has size 0).
    - ``at_age``: the item's row sum of particles that reached each age per
      cohort (and group when present) and layer (``NaN`` where 0).

    **Censoring rule.**  ``first_entry`` and ``time`` reflect the covered
    run window (and any ``first_entry_ages_days`` / ``min_follow_up_days``
    configured on the item); ``at_age`` censors late-released particles that
    never reach a given age out of that age's denominator while retaining
    ended (``beached`` / ``outside``) and out-of-label particles in it.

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
        Name of a ``snapshots`` item by ``[cohort, label]`` (for
        ``kind="at_age"``).

    Returns
    -------
    xarray.DataArray
        Float64 connectivity array preserving the item's coordinates.

    Raises
    ------
    ValueError
        Unknown ``kind``, wrong or missing item, missing ``cohort`` /
        ``label`` / ``first_entries``, or missing cohort sizes.
    """
    import xarray as xr

    if kind not in ("first_entry", "time", "at_age"):
        raise ValueError(
            f"statistics store {result.path}: item {item!r}: connectivity: "
            f"unknown kind {kind!r}; valid: first_entry, time, at_age"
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
    ds = _require_item(result, target, "snapshots", "connectivity(kind='at_age')")
    if "label" not in ds.dims or "cohort" not in ds.dims:
        raise ValueError(
            f"statistics store {result.path}: item {target!r}: connectivity(kind='at_age') "
            "requires 'cohort' and 'label' in by"
        )
    count = ds["count"].astype(np.float64)
    keep_dims = {"snapshot_age", "cohort", "group", "layer"}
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
    symbols = ds.attrs.get("symbols") or {}
    qinfo = ds.attrs.get("quantities") or {}
    qname = symbols.get(sym)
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

    **Censoring rule.**  Pairs that closed at or before an age (by beaching or
    leaving the domain), pairs released too late to reach the age within the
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
    ``statistics.groups`` can verify it runs the same trajectories.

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
    ds = xr.Dataset(
        {
            "particle": (("row",), particles),
            "job": (("row",), jobs_col),
            var: (("row",), vals_i32),
        },
        attrs={
            "group_values": group_values,
            "trajectory_key": tkey,
            "kelp_version": kelp_ver,
            "jobs": json.dumps(jobs_meta, sort_keys=True, separators=(",", ":")),
        },
    )
    ds.to_netcdf(str(path))
