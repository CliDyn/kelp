"""Files and records of a model with speeds on the cell sides.

How the files of a run are named and opened (:func:`files`, :func:`open_raw_file`), one variable
joined over its files in the order of their times (:func:`join`), sampled variables from files of
their own (:func:`open_scalars`), and one record brought to the sides and cells of the mesh
(:func:`side_speeds`, :func:`cell_scalars`).

``head`` is what the messages of a reader begin with, without the colon; ``time_dims`` are the
names its time dimension may have, in any letter case.
"""
from __future__ import annotations

import glob
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from . import SCALARS_HINT, _detect_engine, files_text
from ._sides import gather, refuse_other_times, refuse_speeds_on_land
from ._tiles import tile_dim, tiles_first

__all__ = ["cell_scalars", "decode", "files", "held", "holders", "is_time", "iso_date", "join", "once",
           "open_raw_file", "open_scalars", "open_stream_file", "side_speeds", "with_dims"]

#: a message lists no more variables of the files than this
MOST_NAMES = 15


def uneven_records(n: int) -> Tuple[int, ...]:
    """Up to six of ``n`` records that tell something about all of them.  Not evenly spaced: at the
    first, the middle and the last record alone a tide can be at mean water."""
    return tuple(dict.fromkeys((0, n // 2, n - 1, min(n // 2 + 1, n - 1), n // 3, n // 5)))


def files(spec, key: str, head: str) -> List[str]:
    """The paths of ``data.<key>``: a path, a glob, or a list of both."""
    out = []
    for p in spec if isinstance(spec, (list, tuple)) else [spec]:
        found = sorted(glob.glob(str(p))) if any(c in str(p) for c in "*?[") else [str(p)]
        if not found:
            raise FileNotFoundError(f"{head}: data.{key}: no file matches {p!r}")
        out += found
    for p in out:
        if "://" not in p and not Path(p).exists():
            raise FileNotFoundError(f"{head}: data.{key}: there is no file {p}")
        if Path(p).is_dir() and _detect_engine(p) != "zarr":
            raise ValueError(f"{head}: data.{key}: {p} is a folder; give its files, {p}/*.nc")
    return out


def open_raw_file(path, drop: Sequence[str] = ()) -> xr.Dataset:
    """One file as it is, without the variables ``drop``: only the variables of the run are decoded
    (:func:`decode`)."""
    return xr.open_dataset(path, engine=_detect_engine(path), decode_cf=False, drop_variables=list(drop))


def open_stream_file(path, time_dims: Sequence[str]) -> xr.Dataset:
    """One file of sea ice for :class:`kelp.readers._sides.SideStreams`: its numbers decoded, its times
    not, its time dimension named ``time``."""
    raw = xr.open_dataset(path, engine=_detect_engine(path), decode_times=False, decode_coords=False)
    dim = next((d for d in raw.dims if is_time(d, time_dims)), "time")
    return raw if dim == "time" else raw.rename({dim: "time"})


def iso_date(text, what: str, head: str) -> Optional[str]:
    """The date ``text`` of the key or attribute ``what`` as ISO text, None for none."""
    if text is None:
        return None
    try:
        return np.datetime64(str(text), "us").item().isoformat()
    except (ValueError, AttributeError):
        raise ValueError(f"{head}: {what} {text!r} is no date; write it as 2024-01-01T00:00:00") from None


def is_time(dim, time_dims: Sequence[str]) -> bool:
    """Whether ``dim`` is one of ``time_dims``; letter case does not count."""
    return str(dim).lower() in [t.lower() for t in time_dims]


def decode(raw: xr.Dataset, name: str, head: str, time_dims: Sequence[str]) -> xr.Dataset:
    """The variable ``name`` of one file with the epoch and calendar of that
    file; numbers of seconds without a date stay numbers."""
    dims = raw[name].dims
    if not dims or not is_time(dims[0], time_dims):
        raise ValueError(f"{head}: {name} has the dimensions {dims}; the first one "
                         f"must be the time ({' or '.join(time_dims)})")
    ds = xr.decode_cf(raw[[name]], decode_coords=False, decode_timedelta=False)
    return ds if dims[0] == "time" else ds.rename({dims[0]: "time"})


def decode_with_bounds(raw: xr.Dataset, name: str, head: str, time_dims: Sequence[str]) -> xr.Dataset:
    """:func:`decode` and the bounds of the time, which say where the stamps lie in their windows;
    closes ``raw`` when it is closed."""
    ds = decode(raw, name, head, time_dims)
    bounds = ds["time"].attrs.get("bounds") or ds["time"].encoding.get("bounds")
    if bounds in raw.variables:
        ds[bounds] = decode(raw, bounds, head, time_dims)[bounds]
    ds.set_close(raw.close)
    return ds


def join(raws: Sequence[xr.Dataset], name: str, head: str, time_dims: Sequence[str],
         three_d: bool = True) -> xr.DataArray:
    """The variable of all files that hold it, in the order of their times; read by
    records, in a 2-D run by levels too.  A dimension that counts tiles comes before the rows."""
    parts = sorted((decode(r, name, head, time_dims) for r in raws if name in r.variables),
                   key=lambda d: d["time"].values[0])
    dims = parts[0][name].dims
    one = dims[:1 if three_d else -2 if tile_dim(dims) is None else -3]
    if len(parts) == 1:
        return tiles_first(parts[0][name], single=one)
    out = xr.concat([p[name].chunk({d: 1 for d in one}) for p in parts], "time", coords="minimal", compat="override",
                    join="override", combine_attrs="override")
    out["time"].encoding = parts[0]["time"].encoding
    t = out["time"].values
    back = np.flatnonzero(~(t[1:] > t[:-1]))
    if back.size:
        raise ValueError(f"{head}: the times of {name} in {len(parts)} files do not increase: "
                         f"{t[back[0]]} is followed by {t[back[0] + 1]}; name only the files of one "
                         "output stream")
    return tiles_first(out)


def once(paths: list, raws: list, head: str, time_dims: Sequence[str]) -> tuple:
    """The files without a first record that repeats the last time of the file before it: the
    model writes one record at the end of a file and again at the start of the next.
    ``(paths, raws, skipped)``, ``skipped`` the paths of the files cut."""
    ends = []
    for k, r in enumerate(raws):
        name = next((v for v in r.data_vars if r[v].dims[:1] == ("time",) and r[v].size), None)
        if name is not None:
            time = decode(r.isel(time=[0, -1]), name, head, time_dims)["time"].values
            ends.append((time[0], time[1], k))
    last, cut = {}, set()                       # variable -> its last time so far
    for first, end, k in sorted(ends):
        names = [v for v in raws[k].data_vars if raws[k][v].dims[:1] == ("time",)]
        if any(v in last and last[v] == first for v in names):
            cut.add(k)
        last.update(dict.fromkeys(names, end))
    raws = [r.isel(time=slice(1, None)) if k in cut else r for k, r in enumerate(raws)]
    kept = [k for k, r in enumerate(raws) if r.sizes["time"]]
    return [paths[k] for k in kept], [raws[k] for k in kept], {paths[k] for k in cut}


def held(raws: Sequence[xr.Dataset], place: Optional[Callable] = None) -> str:
    """The variables of the files, for a message.  Of more than ``MOST_NAMES`` only the first: those
    for which ``place(variable)`` is true (they lie where the missing one should), then those with the
    most dimensions."""
    found = {str(n): r.variables[n] for r in reversed(raws) for n in r.data_vars}
    names = list(dict.fromkeys(str(n) for r in raws for n in r.data_vars))
    if len(names) <= MOST_NAMES:
        return ", ".join(names)
    names.sort(key=lambda n: (not (place is not None and place(found[n])), -found[n].ndim))
    return f"{', '.join(names[:MOST_NAMES])} and {len(names) - MOST_NAMES} more"


def holders(paths: Sequence[str], raws: Sequence[xr.Dataset], name: str, head: str,
            time_dims: Sequence[str]) -> List[Tuple[str, xr.Dataset]]:
    """``(path, dataset)`` of those that hold ``name``, in the order of their times."""
    found = [(p, r) for p, r in zip(paths, raws) if name in r.variables]
    return sorted(found, key=lambda h: decode(h[1], name, head, time_dims)["time"].values[0])


def with_dims(da: xr.DataArray, dims: tuple) -> xr.Variable:
    """The variable of ``da`` with other names of its dimensions, not copied."""
    out = da.variable.copy(deep=False)
    out.dims = dims
    return out


def open_scalars(names: Optional[Sequence[str]], main: tuple, own: tuple, u: xr.DataArray,
                 cells: Tuple[int, ...], take: Callable, *, head: str, time_dims: Sequence[str],
                 three_d: bool, remedy: Callable[[str, np.ndarray], str] = lambda name, times: ""
                 ) -> Tuple[dict, dict]:
    """The sampled variables of a run, on the times of U.

    Parameters
    ----------
    names : sequence of str, optional
        The variables to open.
    main, own : (list of str, list of xr.Dataset)
        The paths of ``data.ncinput`` and of ``data.ncinput_scalars`` with their datasets
        (:func:`open_raw_file`).  A variable of the first is taken from there.
    u : xr.DataArray
        U under its name in the files.
    cells : (int, int) or (int, int, int)
        Rows and columns of cells, with several tiles their number before; the size of a variable
        from files of its own.
    take : callable
        ``take(da, raws)``: the variable with the dimensions ``(time[, z][, tile], y, x)``; refuses
        one that the reader cannot sample.  ``raws`` are the datasets it was looked for in.
    remedy : callable
        The name and the times of a variable -> the end of the message about other times
        (:func:`refuse_other_times`).

    Returns
    -------
    variables : dict of str to xr.Variable
    sources : dict of str to list of str
        The files of those from ``own``, in the order of their times
        (:func:`kelp.readers.scalar_sources`).
    """
    (paths, raws), (own_paths, own_raws) = main, own
    variables, sources = {}, {}
    for name in dict.fromkeys(names or ()):
        what, u_what = name, u.name
        if any(name in r.variables for r in raws):
            found = raws
            da = join(found, name, head, time_dims, three_d)
        elif from_own := holders(own_paths, own_raws, name, head, time_dims):
            sources[name], found = map(list, zip(*from_own))
            da = join(found, name, head, time_dims, three_d)
            what = f"{name} ({files_text(sources[name])})"
            u_what = f"{u.name} ({files_text([p for p, _ in holders(paths, raws, u.name, head, time_dims)])})"
            if da.shape[-len(cells):] != tuple(cells):
                has, want = (" x ".join(map(str, n)) for n in (da.shape[-len(cells):], cells))
                raise ValueError(f"{head}: {what} has {has} points, the cells of {u_what} are {want}")
        else:
            def in_cells(v):
                return v.shape[-len(cells):] == tuple(cells)
            raise ValueError(f"{head}: the sampled variable {name!r} (mode.sample_vars, "
                             "statistics.variables or a module) is not in the files of "
                             f"data.ncinput, which hold {held(raws, in_cells)}"
                             + (", nor in those of data.ncinput_scalars, which hold "
                                f"{held(own_raws, in_cells)}"
                                if own_paths else SCALARS_HINT))
        times = da["time"].values
        refuse_other_times(head, what, times, u_what, u["time"].values, partial(remedy, name, times))
        variables[name] = take(da, found)
    return variables, sources


def _flat(rec: xr.DataArray, a: np.ndarray) -> np.ndarray:
    """The values ``a`` of one record with all dimensions but the levels ``z`` in one."""
    return a.reshape(a.shape[:"z" in rec.dims] + (-1,))


def side_speeds(ds: xr.Dataset, timestep: int, u_ids: np.ndarray, v_ids: np.ndarray,
                crop: Optional[Tuple[int, int]], closed: np.ndarray, *, head: str, three_d: bool,
                dtype, names: Tuple[str, str], keep_gaps: bool = False, look=None,
                dries: bool = False) -> np.ndarray:
    """One record of the speeds ``u`` and ``v`` on the sides of the mesh.

    Parameters
    ----------
    ds : xr.Dataset
        ``u`` and ``v`` with the dimensions ``(time[, z][, tile], row, column)``.
    timestep : int
    u_ids, v_ids : np.ndarray of int
        Flat indices of the sides in the raster (the tiles) of U and in that of V.
    crop : (int, int), optional
        Rows and columns of both rasters the indices count; None: all that the files hold.
    closed : np.ndarray of bool, (K, S) in 3-D, else (S,)
        Closed sides, U before V: their speed is 0, whatever the files hold.
    head : str
    three_d : bool
        False: the top level alone is read.
    dtype : data type of the result
    names : (str, str)
        U and V in the message on ice speeds (:func:`kelp.readers._sides.velocity_names`).
    keep_gaps : bool
        The speeds are those of the sea ice: an open side without a number stays NaN, and
        speeds that are not on the U and V points are refused.
    look : callable, optional
        Is given the speeds as the files hold them, before the closed sides are set to 0.
    dries : bool
        Cells of the run can fall dry: an open side without a number lies at one, its speed is 0.

    Returns
    -------
    np.ndarray, the shape of ``closed``

    Raises
    ------
    ValueError
        An open side without a number.
    """
    out, n_u = np.empty(closed.shape, dtype), u_ids.size
    for name, part, ids in (("u", np.s_[..., :n_u], u_ids), ("v", np.s_[..., n_u:], v_ids)):
        rec = ds[name].isel(time=timestep)
        if not three_d and "z" in rec.dims:
            rec = rec.isel(z=0)
        a = rec.values
        if crop is not None:
            a = a[..., :crop[0], :crop[1]]
        out[part] = gather(_flat(rec, a), ids)
        if dries:
            np.nan_to_num(out[part], copy=False, nan=0.0)
        gaps = int(np.count_nonzero(np.isnan(out[part]) & ~closed[part]))
        if gaps and not keep_gaps:
            raise ValueError(f"{head}: {name.upper()} has no number at {gaps} open sides in "
                             f"the record of {ds['time'].values[timestep]}: a grid file of "
                             "another run?")
    if keep_gaps:
        refuse_speeds_on_land(out[closed], names)
    if look is not None:
        look(out)
    out[closed] = 0.0
    return out


def cell_scalars(ds: xr.Dataset, timestep: int, cells: np.ndarray, levels: np.ndarray,
                 names: Sequence[str], three_d: bool) -> dict:
    """One record of variables ``(time[, z][, tile], y, x)`` in the cells of the mesh.

    Parameters
    ----------
    ds : xr.Dataset
    timestep : int
    cells : np.ndarray of int, (E,)
        Flat index of each cell in its raster or tiles.
    levels : np.ndarray of int, (E,)
        Wet levels of each cell.
    names : sequence of str
    three_d : bool
        False: the top level alone is read.

    Returns
    -------
    dict of str to np.ndarray, (E,) or (K, E) float64
        NaN on land and below the floor.
    """
    out = {}
    for name in names:
        rec = ds[name].isel(time=timestep)
        if "z" in rec.dims and not three_d:
            rec = rec.isel(z=0)
        a = gather(_flat(rec, rec.values), cells).astype(np.float64)
        land = levels == 0 if a.ndim == 1 else np.arange(a.shape[0])[:, None] >= levels
        out[name] = np.where(land, np.nan, a)
    return out
