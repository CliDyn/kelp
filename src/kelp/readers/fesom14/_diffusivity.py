"""The vertical diffusivity of FESOM 1.4 (``Kv``): where its values stand in the column and in time.

**In the column.**  The model keeps ``Kv`` in a vector over the 3-D nodes, but an entry is the value
of a segment: entry ``k`` of a column belongs to the water between its levels ``k`` and ``k + 1``
(``oce_rhs_tra.F90``: "Kv(row) is the Kv for this segment"; the three mixing schemes fill it so).
The entry of the bottom node belongs to no water and holds 0 or a leftover of the scheme.
:func:`segments_to_levels` puts such a record on the levels, where KELP needs the field (linear in
depth between them).  A level-wise field ``(time, <depth>, <horizontal>)`` is not written by the
model: it is taken as given on its levels.

**In time.**  The model writes ``Kv`` to ``<runid>.<year>.oce.diag.nc`` at the end of every output
interval: snapshots, while the velocities are means.  :func:`onto_records` gives every record of u
the linear blend of the two snapshots around its instant, and the nearest one before the first and
after the last snapshot, as a lazy array of one record per chunk.

**The time of the model's file.**  The writer hands the integer number of seconds to a routine that
stores eight bytes as a float (``write_means_part1``), so ``time`` in these files holds numbers
like 1e-317.  The step counter ``iter`` is right, but the length of a step
is not in the file: such a file is refused until its ``time`` is written again.
"""
from __future__ import annotations

from datetime import timedelta
from typing import List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from ._layout import TIME_DIM, first_node_level, is_data
from ._timeaxis import (TOLERANCE, FileAxis, TimeOptions, _parse_offset, _recalendar,
                        _unify_calendars, decode_files, decoded_stamps)

__all__ = ["DIAG_VARS", "SEGMENT_DIM", "TIME_FIX", "segments_to_levels", "refuse_negative",
           "snapshot_stamps", "place_records", "onto_records"]

#: what the diagnostic file of the model may hold beside ``time`` and ``iter``
DIAG_VARS = ("Kv", "sgs_u", "sgs_v", "sgs_ut", "sgs_vt", "sgs_us", "sgs_vs")

#: the dimension of the diffusivity's vector over the 3-D nodes in the opened dataset: level-wise
#: velocities of the model use the name ``nodes_3d`` for the 2-D nodes
SEGMENT_DIM = "nodes_3d_segments"

#: how to repair the time of the model's diagnostic file
TIME_FIX = ("The model writes the time of <runid>.<year>.oce.diag.nc wrongly (an integer stored as "
            "the bytes of a float; in a job of several years it also starts again at 0 with each "
            "year). Write 'time' again: for each record 'iter', the steps since the start of the "
            "job, times the length of the model's time step in seconds, after the epoch in its units")


def segments_to_levels(seg: np.ndarray, levels: np.ndarray, last: np.ndarray) -> np.ndarray:
    """The values of the segments of each column on its levels.

    A level between two segments gets the value at its depth of the line through the middles of the
    two; the surface that of the first segment, the bed that of the deepest one.  A diffusivity
    linear in depth is so exact at every inner level.

    Parameters
    ----------
    seg : ndarray, (K, N)
        Entry ``k``: the segment between the levels ``k`` and ``k + 1``; the entry at ``last`` and
        those below it are not read.
    levels : ndarray, (K,)
        Depths, m.
    last : ndarray of int, (N,)
        The last wet level of each column.

    Returns
    -------
    ndarray, (K, N) float64
        0 below the bed, and in a column of one level (it holds no water).
    """
    k = np.arange(levels.size)[:, None]
    held = np.where(k < last, np.asarray(seg, dtype=np.float64), 0.0)
    above = np.vstack([np.zeros((1, held.shape[1])), held[:-1]])
    h = np.append(np.diff(levels), 0.0)[:, None]
    h_above = np.vstack([[[0.0]], h[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        inner = (above * h + held * h_above) / (h_above + h)
    return np.where(k == 0, held, np.where(k < last, inner, np.where(k == last, above, 0.0)))


def refuse_negative(values: np.ndarray, wet: np.ndarray, name: str, record: str) -> None:
    """Refuse a record ``(K, N)`` with a value below 0 in the water."""
    with np.errstate(invalid="ignore"):
        bad = wet & (np.asarray(values) < 0.0)
    if bad.any():
        n, k = first_node_level(bad)
        raise ValueError(
            f"fesom14: variable {name!r} (numerics.diffusion.var_az), record {record}: a negative "
            f"diffusivity ({float(values[k, n]):g}) at node {n}, level {k} (0-based; "
            f"{int(bad.sum())} value(s)). A diffusivity is 0 or more, in m2/s: set "
            "numerics.diffusion.var_az to the vertical diffusivity of the files")


def snapshot_stamps(axes: List[FileAxis], opts: TimeOptions, name: str) -> Tuple[list, list]:
    """The files of a variable of snapshots in time order (their indices in ``axes``) and the
    stamps of all their records.  ``data.time_offset`` counts; ``data.time_stamp`` and
    ``data.time_window`` describe the velocities and do not."""
    from ..streams import _check_file_order
    for a in axes:
        t = np.asarray(a.values)
        if t.dtype.kind == "f" and ((t != 0.0) & (np.abs(t) < 1e-300)).any():
            raise ValueError(f"fesom14: {a.path} (variable {name!r}): its 'time' holds no times "
                             f"({float(t.ravel()[0]):.4g} {a.units}). {TIME_FIX}")
    offset = _parse_offset(opts.offset) if opts.offset is not None else timedelta(0)
    try:
        decoded = decode_files(axes, offset, name)
        _unify_calendars(decoded, name)
        ordered, stamps = decoded_stamps(decoded, name)
        _check_file_order(ordered, name)
    except ValueError as exc:
        raise ValueError(f"fesom14: {exc}. {TIME_FIX}") from exc
    where = {id(d): i for i, d in enumerate(decoded)}
    return [where[id(d)] for d in ordered], stamps


def place_records(want: Sequence, windows: Optional[np.ndarray], have: Sequence, u: str, name: str,
                  hint: str = "") -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Where the instants ``want`` (records of ``u``) lie among the instants ``have``.

    Returns ``(i0, i1, w, outside)``: record ``t`` is ``(1 - w[t]) * have[i0[t]] + w[t] *
    have[i1[t]]``, with ``i0 == i1`` on a record (within 1 ms) and outside of all of them, and the
    number of records outside.
    """
    cal = want[0].calendar
    have_u = [_recalendar(t, cal) for t in have]
    if any(t is None for t in have_u):
        raise ValueError(
            f"fesom14: variable {name!r} (numerics.diffusion.var_az) is in the {have[0].calendar} "
            f"calendar and {u!r} in the {cal} calendar: dates of different calendars are different "
            "instants. Give both from the output of one run")
    first, last = (want[0], want[-1]) if windows is None else (windows[0, 0], windows[-1, 1])
    if have_u[-1] < first - TOLERANCE or have_u[0] > last + TOLERANCE:
        raise ValueError(
            f"fesom14: variable {name!r} (numerics.diffusion.var_az) has records from "
            f"{have_u[0].isoformat()} to {have_u[-1].isoformat()}, none of them in the time of "
            f"{u!r}, {first.isoformat()} to {last.isoformat()}. Add the files of that time to "
            f"data.ncinput{hint}")
    zero = have_u[0]
    at = np.array([(t - zero).total_seconds() for t in have_u])
    x = np.array([(t - zero).total_seconds() for t in want])
    above = np.minimum(np.searchsorted(at, x), at.size - 1)
    below = np.maximum(above - 1, 0)
    near = np.where(np.abs(at[below] - x) <= np.abs(at[above] - x), below, above)
    tol = TOLERANCE.total_seconds()
    i0 = np.clip(np.searchsorted(at, x, side="right") - 1, 0, at.size - 1)
    i1 = np.minimum(i0 + 1, at.size - 1)
    on = (np.abs(at[near] - x) <= tol) | (x <= at[0]) | (x >= at[-1])
    i0, i1 = np.where(on, near, i0), np.where(on, near, i1)
    w = np.where(on, 0.0, (x - at[i0]) / np.where(on, 1.0, at[i1] - at[i0]))
    return i0, i1, w, int(((x < at[0] - tol) | (x > at[-1] + tol)).sum())


def _mix(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """``(1 - w) a + w b`` in the type of ``a``; missing where one of the two is."""
    out = np.asarray((1.0 - w) * a.astype(np.float64) + w * b.astype(np.float64), dtype=a.dtype)
    out[~(is_data(a) & is_data(b))] = np.nan
    return out


def onto_records(da: xr.DataArray, i0: np.ndarray, i1: np.ndarray, w: np.ndarray) -> xr.DataArray:
    """The variable on the records of u (:func:`place_records`), lazy, one record per chunk; the
    variable itself where every record is its own."""
    if da.shape[0] == i0.size and np.array_equal(i0, np.arange(i0.size)) and not w.any():
        return da
    import dask.array

    x = da.data
    parts = [x[a:a + 1] if f == 0.0 else
             dask.array.map_blocks(_mix, x[a:a + 1], x[b:b + 1], float(f), dtype=x.dtype)
             for a, b, f in zip(i0.tolist(), i1.tolist(), w.tolist())]
    out = xr.DataArray(dask.array.concatenate(parts, axis=0), dims=da.dims, attrs=da.attrs, name=da.name)
    out.encoding = dict(da.encoding)
    return out
