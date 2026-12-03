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
from .read import StatisticsResult, open_statistics
from .store import stream_id

__all__ = [
    "field_intervals",
    "dt_crossings",
    "excursions",
    "survival",
    "eke",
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
    ``quantities``, ``beyond_max``, ``fields``, ``references``, and the
    SHA-256 provenance of every file-backed input (paths themselves are
    ignored).  Never compared: ``output_path``, ``max_memory_gb``,
    ``trajectories``, ``job``, ``headroom``, the run configuration or the
    forcing data.  Stores of formats 1 and 2 may be mixed: items present in
    every store are stacked; an item missing in one store is refused by name
    when formats match or when named in ``items``.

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
