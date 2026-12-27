"""NEMO reader (``mesh.type: nemo``): ``@register("nemo")``.

Two paths, chosen by ``mesh.nemo_grid``:

- ``cgrid``: the exact Arakawa C-grid path (user page ``docs/nemo.md``).  The
  mesh is built on the model's own staggering (F-point nodes, wet T-cell
  elements, one dry ring; :mod:`._mesh`) from the canonical form of every
  raster (:mod:`._layout`: E-W seam, T- and F-point-pivot north fold, with or
  without the halo); u/v stay on the faces, the cell sides of the mesh
  (``uv_layout="side"``, interpolated by :mod:`kelp.numerics.side_velocity`).  2-D, and 3-D on z-levels
  with partial bottom cells, W from continuity (:mod:`._vertical`); the layers move with
  the sea surface where the thickness ``e3t`` in grid_T does (``mesh.moving_layers``).
  ``mesh.rotation`` is supported.
- ``tpoint`` (default): 2-D, grids whose axes are aligned with east / north
  only (a grid whose axes deviate > 2 deg is refused).  The mesh is the
  generic T-point quad mesh of :mod:`kelp.readers.structured`; u/v are
  averaged from the faces to the T-points (node layout, the run needs
  ``numerics.uv_interp: barycentric``).  Scalars (temp/salt/ssh) are already at
  T-points.

File layout: NEMO splits output by C-grid point into ``*_grid_T.nc`` (temp/salt/
ssh), ``*_grid_U.nc`` (u), ``*_grid_V.nc`` (v), ``*_grid_W.nc`` (w).  Point
``data.ncinput`` at the **grid_T** file; the grid_U/grid_V siblings are derived by
swapping the ``grid_T`` token in the basename (override with
``data.ncinput_u`` / ``data.ncinput_v``).  In 3-D, W is recomputed from the u/v
fluxes: that of ``grid_W`` is never read (``data.ncinput_w`` / ``open_dataset``'s
``w_path`` are refused).  On the C-grid path scalars that grid_T does not hold, and the
vertical diffusivity of ``diffusion.var_az`` (a grid_W file), come from the files of
``data.ncinput_scalars``.  The land-sea mask + coordinates come from
``mesh.meshpath`` (``mesh_mask.nc`` / ``domain_cfg.nc``); the T-point path falls
back to the grid_T file's ``nav_lon``/``nav_lat`` with an all-wet mask.
"""
from __future__ import annotations

import dataclasses
import json
import warnings
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import xarray as xr

from ...core.config import az_kick_runs
from ...core.io import VelocityField
from ...core.mesh import Mesh
from ...core.side_grid import MovingLayers
from .. import (SCALARS_HINT, register, _detect_engine, extract_time_info, files_text,
                set_meshpath)
from .._records import uneven_records
from .._sides import (SIDE_RULES, SideStreams, az_at_interfaces, cell_stretch, close_surface,
                      gather, refuse_other_times, refuse_speeds_on_land, side_stretch,
                      surface_residual, velocity_names, w_from_side_fluxes)
from .._w_source import no_water_w
from ..structured import build_structured_mesh, c_grid_to_t, field_to_nodes
from ._declare import is_cgrid
from ._layout import _read_layout_flags, detect_nemo_cgrid_layout, nemo_cgrid_to_canonical
from ._mesh import NemoReaderData, build_nemo_cgrid_mesh
from ._vertical import _check_zps_rule, _refuse_unsupported_vertical


# Variable-name aliases (NEMO output naming varies by config / XIOS field defs).
_U_ALIASES = ("uo", "vozocrtx", "uos", "u", "ubar")
_V_ALIASES = ("vo", "vomecrty", "vos", "v", "vbar")
_W_ALIASES = ("wo", "vovecrtz", "w")
_SSH_ALIASES = ("ssh", "zos", "sossheig", "sshn")
_LON_ALIASES = ("nav_lon", "glamt", "longitude", "lon")
_LAT_ALIASES = ("nav_lat", "gphit", "latitude", "lat")
_TMASK_ALIASES = ("tmask", "tmaskutil", "mask")


def _engine(path):
    return _detect_engine(str(path))


_CALENDAR_ALIASES = {"360d": "360_day", "365d": "noleap", "366d": "all_leap"}


def _fix_calendars(raw) -> bool:
    """Give the undecoded times of ``raw`` the CF names of their calendars; whether one
    had another spelling."""
    fix = {n: _CALENDAR_ALIASES[str(v.attrs["calendar"]).lower()]
           for n, v in raw.variables.items()
           if str(v.attrs.get("calendar", "")).lower() in _CALENDAR_ALIASES}
    for n, cal in fix.items():
        raw[n].attrs["calendar"] = cal
    return bool(fix)


def _expand(spec) -> list:
    """One grid's files: a path, a glob, or a list of both; every entry with glob
    characters is expanded in its place (sorted; no match refuses)."""
    import glob
    files = []
    for entry in spec if isinstance(spec, (list, tuple)) else [spec]:
        found = (sorted(glob.glob(str(entry))) if any(c in str(entry) for c in "*?[")
                 else [str(entry)])
        if not found:
            raise FileNotFoundError(f"NEMO reader: no file matches {str(entry)!r}")
        files += found
    if not files:
        raise FileNotFoundError("NEMO reader: an empty file list")
    return files


def _refuse_other_variables(files) -> None:
    """Refuse a list of files that hold different fields (each on time, y and x)."""
    held = []
    for f in files:
        with xr.open_dataset(f, engine=_engine(f), decode_times=False) as raw:
            held.append([str(n) for n, v in raw.data_vars.items()
                         if v.ndim > 2 and str(v.dims[0]).lower().startswith("time")])
    other = next((k for k, names in enumerate(held) if set(names) != set(held[0])), None)
    if other is None:
        return
    first, second = (f"{', '.join(held[k]) or 'no field'} in {files[k]!r}" for k in (0, other))
    raise ValueError(
        f"NEMO reader: the {len(files)} files of one list hold different variables ({first}, "
        f"{second}); the files of a list are joined along time and must hold the same ones. Give "
        "the file of u as data.ncinput_u, that of v as data.ncinput_v, one file of T-points as "
        "data.ncinput and the other variables as data.ncinput_scalars")


def _open_nemo(spec, names=None) -> xr.Dataset:
    """Open one grid's file(s); ``xr.open_dataset`` that accepts NEMO/XIOS
    calendar spellings (``360d`` -> ``360_day``, ``365d`` -> ``noleap``,
    ``366d`` -> ``all_leap``), which cftime rejects.  Several files (a list or
    a glob) are joined along time with ``open_mfdataset`` (lazy, one chunk per
    file) and must be in strictly increasing time order.  A single file
    without such an alias opens as one dataset.  ``names``: join these variables
    of several files alone."""
    files = _expand(spec)
    eng = _engine(files[0])

    def decode(raw):
        fixed = _fix_calendars(raw)
        return xr.decode_cf(raw), fixed

    if len(files) == 1:
        raw = xr.open_dataset(files[0], engine=eng, decode_times=False)
        ds, fixed = decode(raw)
        if not fixed:
            raw.close()
            return xr.open_dataset(files[0], engine=eng)
        ds.set_close(raw.close)               # closing the dataset closes the raw handle
        return ds
    with xr.open_dataset(files[0], engine=eng, decode_times=False) as first:
        tname = next((d for d in first.dims if d.lower().startswith("time")), None)
    if tname is None:
        raise ValueError(f"NEMO reader: several files need a time dimension "
                         f"to be joined along; {files[0]!r} has none")
    # every file is decoded on its own (each carries its own time epoch)
    ds = xr.open_mfdataset(files, engine=eng, decode_times=False, combine="nested",
                           concat_dim=tname, data_vars="minimal", coords="minimal",
                           compat="override", chunks={},
                           preprocess=lambda d: decode(d)[0] if names is None
                           else decode(d)[0][names])
    if tname in ds.indexes:
        ix = ds.indexes[tname]
        if not (ix.is_monotonic_increasing and ix.is_unique):
            ds.close()
            _refuse_other_variables(files)
            raise ValueError(
                f"NEMO reader: the time axis of {len(files)} files (first "
                f"{files[0]!r}) is not strictly increasing: overlapping, repeated "
                "or out-of-order files")
    return ds


def _first(ds, aliases: Sequence[str], cfg_name: Optional[str] = None):
    """Return the variable name to use: an explicit ``cfg_name`` override if set,
    else the first present alias (``None`` if no alias matches).

    An explicit override is a REQUIREMENT, not a preference: if ``cfg_name`` is
    set but absent from the dataset it raises ``KeyError`` rather than silently
    falling back to an alias (a typoed ``var_u`` must not quietly read a
    different velocity product).
    """
    if cfg_name:
        if cfg_name in ds.variables:
            return cfg_name
        raise KeyError(
            f"NEMO reader: configured variable {cfg_name!r} not found in the "
            f"dataset (present: {list(ds.variables)[:12]}…).")
    for nm in aliases:
        if nm and nm in ds.variables:
            return nm
    return None


def _time_values(ds):
    """Return a NEMO dataset's time-coordinate values (``None`` if it has none)."""
    tn = next((d for d in ds.dims if d.lower().startswith("time")), None)
    if tn is not None and tn in ds.variables:
        return ds[tn].to_numpy()
    return None


def _time_len(ds):
    """Return the length of a NEMO dataset's time dimension (``None`` if none)."""
    tn = next((d for d in ds.dims if d.lower().startswith("time")), None)
    return int(ds.sizes[tn]) if tn is not None else None


def _squeeze_to_2d(arr: np.ndarray) -> np.ndarray:
    """Drop singleton leading axes (time/depth) to get a (y, x) field."""
    a = np.asarray(arr)
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(
            f"expected a 2-D (y, x) field after squeezing, got shape {a.shape}")
    return a


def _refuse_axes(ds, path) -> None:
    """Refuse a file with one axis of longitudes and one of latitudes: no output of the model
    on its own grid, but currents an ocean service has put on a regular one."""
    axes = [_first(ds, names) for names in (_LON_ALIASES, _LAT_ALIASES)]
    if "glamf" not in ds.variables and all(n is not None and ds[n].ndim == 1 for n in axes):
        raise ValueError(
            f"NEMO reader: {path} has one axis of longitudes and one of latitudes "
            f"({', '.join(axes)}, 1-D), which files on the grid of the model never have. Currents "
            "at the points of a longitude-latitude grid, as ocean services deliver them, are read "
            "with mesh.type: lonlat_centre (docs/lonlat_centre.md)")


def _surface_2d(da: xr.DataArray) -> np.ndarray:
    """Select the surface level + squeeze a NEMO field to (y, x).

    Picks index 0 of any vertical dim (deptht/depthu/depthv/z/nav_lev/...).
    """
    for d in da.dims:
        dl = d.lower()
        if dl.startswith("depth") or dl in ("z", "nav_lev", "lev", "deptht"):
            da = da.isel({d: 0})
    return _squeeze_to_2d(da.values)


def _read_raster(da, layout, kind, name, *, vector=False, check=False, surface=False,
                 keep_gaps=False):
    """The ONLY way the C-grid path reads a raster: ``da`` (a DataArray or array,
    trailing dims the raw ``(ny, nx)`` of ``layout``; ``surface`` takes the
    surface level of a depth dimension) -> its canonical float64 form
    (:func:`nemo_cgrid_to_canonical`), so no raw halo / fold array ever meets a
    canonical-shape one.  ``kind`` is the C-grid point (``"T"``, ``"U"``,
    ``"V"``), ``vector`` only for u and v.  ``check=True`` REFUSES when a halo /
    fold copy of the raw raster differs from its canonical point: used for
    every raster that defines the flux (u, v of every record, tmask, e1t / e2t,
    e2u / e1v, e3t_0 / e3u_0 / e3v_0).  The T / S samples, bathymetry
    and the file's ``e3t``, ``e3u``, ``e3v`` are canonicalised silently (their stale copies
    -- ``bathy_metry`` on the fold row, eddy-induced velocities -- are real).
    ``keep_gaps`` keeps missing values, which are 0 otherwise."""
    a = _surface_2d(da) if surface else np.asarray(da)
    return nemo_cgrid_to_canonical(a, layout, kind, vector=vector, check=check, name=name,
                                   keep_gaps=keep_gaps)


def _read_sides(ds, timestep, mesh, vd, *, surface, ice_names=None) -> np.ndarray:
    """u and v of one record on the sides of the mesh, ``(S,)`` (``surface``) or
    ``(K, S)``, dtype ``vd``.  Zero wherever the face mask (derived from tmask,
    not from what the file holds on land faces) says land.

    ``ice_names``: the record holds ice speeds, under these names in the file.  A side
    without a number stays NaN, and speeds that are not on the U and V points are refused."""
    rd, ice = mesh.reader_data, ice_names is not None
    if surface:
        closed = rd.face_levels == 0
    else:
        K = mesh.sides.vertical.zw.size - 1
        closed = np.arange(K)[:, None] >= rd.face_levels
    out = np.empty(closed.shape, vd)
    n_u, recs = rd.u_faces.size, []
    for nm, kind, faces, part in (("u", "U", rd.u_faces, np.s_[..., :n_u]),
                                  ("v", "V", rd.v_faces, np.s_[..., n_u:])):
        rec = ds[nm].isel(time=timestep)
        if ice:
            rec = rec.load()
            recs.append((rec, kind, nm))
        a = _read_raster(rec, rd.layout, kind, nm, vector=True, check=not ice, surface=surface,
                         keep_gaps=ice)
        if not surface and a.shape != (K,) + rd.layout.shape:
            raise ValueError(f"NEMO {nm} shape {a.shape} != (K, ny, nx) "
                             f"{(K,) + rd.layout.shape}")
        out[part] = gather(a.reshape(a.shape[:-2] + (-1,)), faces)
    if ice:
        refuse_speeds_on_land(out[closed], ice_names)
        for rec, kind, nm in recs:      # after it: at other points the copies across the fold differ too
            _read_raster(rec, rd.layout, kind, nm, vector=True, check=True, surface=surface,
                         keep_gaps=True)
    out[closed] = 0.0
    return out


#: layers whose stretch differs from 1 by no more than this in the records looked at are at rest
_AT_REST = 1e-4
#: one factor per column is said to miss layers that differ from it by more than this
_UNEVEN = 1e-3
#: a residual below this part of the motion of the surface does not question the side rule
_CLOSED = 0.01


def _read_stretch(ds, timestep, mesh) -> tuple:
    """``J`` of the cells in one record and the uneven part (:func:`.._sides.cell_stretch`), from
    ``e3t`` of ``ds``."""
    rd = mesh.reader_data
    a = _read_raster(ds["e3t"].isel(time=timestep), rd.layout, "T", "e3t", keep_gaps=True)
    return cell_stretch(gather(a.reshape(a.shape[0], -1), rd.cells[:mesh.sides.n_wet]), mesh.sides,
                        f"e3t of the record of {ds['time'].values[timestep]}")


def _read_side_stretch(ds, timestep, mesh) -> np.ndarray:
    """``e3u`` and ``e3v`` of one record over the thickness of the sides at rest, ``(K, S)``;
    1 where the file has no thickness: on land, also behind the edge of a crop (the speeds
    are 0 there)."""
    rd, zl = mesh.reader_data, mesh.sides.vertical
    K, n_u = zl.zw.size - 1, rd.u_faces.size
    out = np.empty((K, mesh.sides.n_sides))
    for nm, kind, faces, part in (("e3u", "U", rd.u_faces, np.s_[:, :n_u]),
                                  ("e3v", "V", rd.v_faces, np.s_[:, n_u:])):
        # a thickness: no change of sign across the fold
        a = _read_raster(ds[nm].isel(time=timestep), rd.layout, kind, nm, keep_gaps=True)
        out[part] = gather(a.reshape(a.shape[0], -1), faces)
    for k in range(K):
        rest = np.where(zl.side_kb == k, zl.side_e3, zl.zw[k + 1] - zl.zw[k])
        known = np.isfinite(out[k]) & (out[k] > 0) & (rest > 0)
        out[k] = np.divide(out[k], rest, out=np.ones_like(rest), where=known)
    return out


def _side_rule_residuals(ds, mesh, stretch, records, seconds) -> tuple:
    """``{rule: m/s}`` for every side rule, and the motion of the surface: the numbers of
    :func:`.._sides.surface_residual` between two neighbouring ``records``, ``seconds`` apart.
    ``stretch`` holds ``J`` of both."""
    sides, found, motion = mesh.sides, {}, 0.0
    J = [stretch[r] for r in records]
    speeds = [_read_sides(ds, r, mesh, np.float64, surface=False) for r in records]
    for rule in SIDE_RULES:
        top = [w_from_side_fluxes(u * side_stretch(j, sides, rule), sides)[0]
               for u, j in zip(speeds, J)]
        found[rule], motion = surface_residual(top, J, seconds, sides)
    return found, motion


def _decide_moving_layers(ds, thickness, mesh) -> xr.Dataset:
    """Whether the layers of a 3-D C-grid run move: once per opened dataset, from up to six records
    of ``e3t``, never record by record.

    ``thickness`` holds those of ``e3t``, ``e3u``, ``e3v`` that the files have with a time axis.
    Sets ``mesh.sides.moving`` when the layers move and returns ``ds`` with ``e3t``, and with
    ``e3u`` and ``e3v`` when both are there; else returns ``ds`` as it is.  Prints one line and
    warns; refuses nothing but a wet column without a thickness.
    """
    if "e3t" not in thickness:
        if "ssh" in ds:
            print("  moving layers: no thickness (e3t) in the grid_T files; the layers are taken at rest")
        return ds
    with_e3 = ds.assign({nm: da.variable for nm, da in thickness.items()
                         if nm == "e3t" or {"e3u", "e3v"} <= set(thickness)})
    n, stretch, uneven = ds.sizes["time"], {}, np.zeros(mesh.sides.n_wet)

    def look(record):
        if record not in stretch:
            stretch[record], part = _read_stretch(with_e3, record, mesh)
            np.maximum(uneven, part, out=uneven)

    def limits():
        return min(float(J.min()) for J in stretch.values()), max(float(J.max()) for J in stretch.values())

    for record in uneven_records(n):
        look(record)
    moves = max(abs(j - 1.0) for j in limits()) > _AT_REST
    if moves:
        source = mesh.reader_data.side_rule
        if "e3u" in with_e3:
            source = said = "files"
        else:
            (other,) = (r for r in SIDE_RULES if r != source)
            seconds = extract_time_info(ds)[0]
            if n < 2 or seconds is None:
                why = "one record" if n < 2 else "no readable time"
                said = f"{source} rule (not compared with the {other} rule: {why})"
            else:
                a = min(n // 2, n - 2)                      # the middle record and a neighbour
                look(a), look(a + 1)
                found, motion = _side_rule_residuals(ds, mesh, stretch, (a, a + 1),
                                                     float(seconds[a + 1] - seconds[a]))
                said = (f"{source} rule (surface residual {found[source]:.1e} m/s; {other} rule "
                        f"{found[other]:.1e})")
                if found[other] < 0.5 * found[source] and found[source] > _CLOSED * motion:
                    warnings.warn(
                        f"NEMO C-grid 3-D: mesh.nemo_side_thickness: {source} leaves a flow of "
                        f"{found[source]:.1e} m/s (rms) through the sea surface, the {other} rule "
                        f"{found[other]:.1e}: the model seems to use that one; valid: "
                        f"mesh.nemo_side_thickness: {other}", RuntimeWarning, stacklevel=2)
        least, most = limits()
        print(f"  moving layers: J from {least:.5f} to {most:.5f} ({len(stretch)} of {n} records), "
              f"side thickness: {said}; J = thickness of the layers over that at rest")
        mesh.sides = dataclasses.replace(mesh.sides, moving=MovingLayers(source, least, most))
    else:
        print(f"  moving layers: at rest (e3t of {len(stretch)} of {n} records is that of the mesh file)")
    bad = np.count_nonzero(uneven > _UNEVEN)
    if bad:
        warnings.warn(
            f"NEMO C-grid 3-D: {bad} column{'s are' if bad > 1 else ' is'} not stretched evenly (e3t of a "
            f"layer differs by up to {uneven.max():.1%} from that of its column); "
            + ("one factor per column is used" if moves else "the layers are taken at rest"),
            RuntimeWarning, stacklevel=2)
    return with_e3 if moves else ds


def _max_axis_misalignment_deg(lon2d: np.ndarray, lat2d: np.ndarray) -> float:
    """Max deviation (deg) of the grid i-axis from EAST and j-axis from NORTH.

    NEMO ``grid_U``/``grid_V`` velocities are along the local grid axes.  v1
    treats them as geographic east/north, which is only valid when the grid is
    locally aligned with E/N (regular lat/lon, or pre-rotated output).  A skewed
    / curvilinear (e.g. ORCA) grid needs vector rotation (a staged follow-up);
    this metric drives the fail-fast.
    """
    def _dev(dlon, dlat, latmid, want_east):
        e = ((dlon + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(latmid))
        n = dlat
        # SIGNED angle of the axis vector from the wanted geographic direction,
        # then |.|: an axis that points the WRONG WAY (i decreasing east -> west,
        # or j decreasing north -> south) reads ~180deg and is rejected. Using
        # abs(e)/abs(n) here would fold west onto east / south onto north and
        # silently flip the sign of the grid-relative u/v we read as east/north.
        ang = (np.degrees(np.arctan2(n, e)) if want_east           # from EAST
               else np.degrees(np.arctan2(e, n)))                  # from NORTH
        ang = np.abs(ang)
        return float(np.nanmax(ang)) if ang.size else 0.0

    # i-axis (along x): should point east
    di_lat = 0.5 * (lat2d[:, :-1] + lat2d[:, 1:])
    dev_i = _dev(np.diff(lon2d, axis=1), np.diff(lat2d, axis=1), di_lat, True)
    # j-axis (along y): should point north
    dj_lat = 0.5 * (lat2d[:-1, :] + lat2d[1:, :])
    dev_j = _dev(np.diff(lon2d, axis=0), np.diff(lat2d, axis=0), dj_lat, False)
    return max(dev_i, dev_j)


_ALIGN_TOL_DEG = 2.0


def _sibling(path: str, letter: str) -> Optional[str]:
    """Derive a NEMO grid sibling by swapping the grid_X token in the FILENAME.

    Only the basename is rewritten — never directory components, so a parent
    directory like ``grid_T_run/`` is left untouched (a whole-path replace would
    point ``data/grid_T_run/EXP_grid_T.nc`` at a different directory).
    """
    p = Path(str(path))
    name = p.name
    for src in ("grid_T", "grid_U", "grid_V", "grid_W",
                "gridT", "gridU", "gridV", "gridW"):
        if src in name:
            tgt = src[:-1] + letter
            cand = str(p.with_name(name.replace(src, tgt, 1)))
            if cand != str(p) and Path(cand).exists():
                return cand
    return None

def _siblings(files, letter):
    """The grid_<letter> file of every grid_T file (``None`` when one is missing)."""
    out = [_sibling(f, letter) for f in files]
    return None if None in out else out


def _rename_tz_da(da):
    """``da`` with its time and depth dimensions renamed ``time`` / ``z``."""
    ren = {}
    for d in da.dims:
        dl = d.lower()
        if dl.startswith("time"):
            ren[d] = "time"
        elif dl.startswith("depth") or dl in ("nav_lev", "lev", "z"):
            ren[d] = "z"
    return da.rename(ren) if ren else da


def _grid_point(da) -> str:
    """C-grid point of a field from its dimension / coordinate names
    (``depthu``, ``nav_lon_grid_U``, ...); ``"T"`` when nothing says otherwise."""
    import re
    names = [str(n).lower() for n in (*da.dims, *da.coords)]
    names += [str(da.attrs.get("coordinates", "")).lower()]
    for n in names:
        m = re.search(r"depth([uvwf])\b|grid_([uvwf])\b|_([uvwf])_(?:lon|lat)", n)
        if m:
            return next(g for g in m.groups() if g).upper()
    return "T"


def _holding(files, names) -> dict:
    """``{name: files}``: the files that hold each of ``names``, for those that are in one."""
    held = {}
    for f in files:
        with xr.open_dataset(f, engine=_engine(f), decode_times=False) as raw:
            for nm in names:
                if nm in raw.variables:
                    held.setdefault(nm, []).append(f)
    return held


def _open_scalars(spec, names, dsU, u, u_files) -> tuple:
    """The variables ``names`` from the files of ``data.ncinput_scalars``, each joined from
    the files that hold it: ``{name: DataArray}`` as opened, but the two last dimensions under
    the names of ``u``, and ``{name: files}``.  Refused: a name in no file, another raster
    than that of ``u``, other records than those of ``dsU``."""
    def stamps(ds):
        t = _time_values(ds)
        return np.full(_time_len(ds) or 0, "no time coordinate") if t is None else t

    held = _holding(files := _expand(spec), names)
    fields = {}
    for nm in names:
        if nm not in held:
            raise ValueError(f"NEMO reader: the variable {nm!r} is neither in the grid_T files of "
                             f"data.ncinput nor in those of data.ncinput_scalars ({files_text(files)})")
        if nm in fields:
            continue
        group = [n for n in dict.fromkeys(names) if held.get(n) == held[nm]]
        ds = _open_nemo(held[nm], group)
        for n in group:
            da, what = ds[n], f"{n} ({files_text(held[n])})"
            u_what = f"{u.name} ({files_text(u_files)})"
            if da.shape[-2:] != u.shape[-2:]:
                raise ValueError(f"NEMO reader: {what} has {' x '.join(map(str, da.shape[-2:]))} "
                                 f"points, {u_what} {' x '.join(map(str, u.shape[-2:]))}")
            refuse_other_times("NEMO reader", what, stamps(ds), u_what, stamps(dsU))
            fields[n] = da.rename({a: b for a, b in zip(da.dims[-2:], u.dims[-2:]) if a != b})
    return fields, held


def _join_az(merged, da, name) -> xr.Dataset:
    """``merged`` with the ``A_z`` field ``da`` of a file as it was opened: under ``name``, on
    ``(time, z_az, y, x)`` with the depths of its own levels, which may be one more than the
    layers.  The attributes ``nemo_point`` and ``nemo_axis`` keep the point and the name of the
    vertical dimension for :meth:`NemoReader.check_var_az`."""
    axis = da.dims[1:-2]
    var = da.variable.copy(deep=False)
    var.attrs = {**var.attrs, "nemo_point": _grid_point(da), "nemo_axis": ", ".join(axis)}
    var.dims = ("time", *(("z_az",) if len(axis) == 1 else axis), *merged["u"].dims[-2:])
    merged[name] = var
    if len(axis) == 1 and axis[0] in da.coords:
        merged = merged.assign_coords(z_az=("z_az", da[axis[0]].values))
    return merged


def _refuse_unsupported_mode(mode_cfg, where):
    """Fail fast on mode settings the T-point path cannot honour."""
    if mode_cfg is None:
        return
    if getattr(mode_cfg, "sigma_mean", False):
        raise NotImplementedError(
            "a 2-D run on NEMO output tracks the surface level only; "
            "mode.sigma_mean (a vertical mean) is not supported "
            "(3-D: mesh.nemo_grid: cgrid with mode.Fdrift3D).")
    layer = getattr(mode_cfg, "sigma_layer", None)
    if layer not in (None, 0):
        # _surface_2d always takes index 0 of every depth dimension.
        raise NotImplementedError(
            "a 2-D run on NEMO output tracks the surface level only; "
            f"mode.sigma_layer = {layer!r} is not supported (use 0 or null; "
            "3-D: mesh.nemo_grid: cgrid with mode.Fdrift3D).")


def _refuse_mesh_without_3d(mesh) -> None:
    """Refuse a C-grid mesh whose file lacks what a 3-D run needs."""
    if mesh.reader_data.zps_refusal:
        raise ValueError(mesh.reader_data.zps_refusal)
    if mesh.sides.vertical is None:
        raise ValueError("mode.Fdrift3D with mesh.nemo_grid: cgrid needs a "
                         "3-D mesh_mask (3-D tmask, e3t_1d, e1t, e2t)")


@register("nemo")
class NemoReader(SideStreams):
    """Reader for NEMO output: the exact C-grid path and the T-point path."""

    @staticmethod
    def load_mesh(mesh_cfg) -> Mesh:
        options = getattr(mesh_cfg, "options", {})
        if not is_cgrid(options):
            for name, default in (("moving_layers", "auto"), ("nemo_side_thickness", "layer")):
                if options.get(name, default) != default:
                    raise ValueError(f"mesh.{name}: {options[name]} is an option of 3-D runs with "
                                     "mesh.nemo_grid: cgrid; the T-point path has no layers")
        if (getattr(mesh_cfg, "rotation", None) is not None
                and not is_cgrid(options)):
            # The T-point path has no vector-rotation of its averaged u/v
            # (mirrors FESOM-C); the C-grid path needs none (its u/v come from
            # the cell geometry in the mesh frame).
            raise ValueError(
                "mesh.rotation is not supported by the NEMO reader with "
                "mesh.nemo_grid: tpoint (no vector-rotation path); use "
                "rotation: null, or mesh.nemo_grid: cgrid.")
        path = set_meshpath(mesh_cfg)
        ds = _open_nemo(path)
        try:
            _refuse_axes(ds, path)
            if is_cgrid(options):
                return NemoReader._load_nemo_cgrid_mesh(ds, path, mesh_cfg)
            lon_n = _first(ds, _LON_ALIASES)
            lat_n = _first(ds, _LAT_ALIASES)
            if lon_n is None or lat_n is None:
                raise KeyError(
                    f"NEMO mesh {path!r} must contain nav_lon/nav_lat "
                    f"(or glamt/gphit). Found: {list(ds.variables)[:12]}…")
            lon2d = _squeeze_to_2d(ds[lon_n].values)
            lat2d = _squeeze_to_2d(ds[lat_n].values)
            # Fail-fast: u/v are taken as geographic east/north, valid only on
            # a grid whose axes align with E/N. A curvilinear / rotated grid
            # (e.g. global ORCA) needs vector rotation, which the C-grid path avoids.
            mis = _max_axis_misalignment_deg(lon2d, lat2d)
            if mis > _ALIGN_TOL_DEG:
                raise NotImplementedError(
                    f"NEMO T-point path: the grid axes deviate {mis:.1f}° from "
                    f"geographic east/north (> {_ALIGN_TOL_DEG}°), so its "
                    "grid-relative u/v cannot be used as east/north without "
                    "vector rotation. The T-point path supports "
                    "geographic-aligned grids (regular lat/lon or pre-rotated "
                    "output) only; use mesh.nemo_grid: cgrid for this grid.")
            tmask_n = _first(ds, _TMASK_ALIASES)
            if tmask_n is not None:
                wet = _surface_2d(ds[tmask_n]) > 0.5
            else:
                wet = np.ones(lon2d.shape, dtype=bool)
            depth2d = None
            for dn in ("hdept", "hdepw", "bathy_meter", "bathy_metry",
                       "bathymetry", "Bathymetry"):
                if dn in ds.variables:
                    depth2d = _squeeze_to_2d(ds[dn].values)
                    break
            r_earth = getattr(mesh_cfg, "r_earth", None)
            mesh = build_structured_mesh(
                lon2d, lat2d, wet, depth2d=depth2d, name="nemo", r_earth=r_earth)
        finally:
            ds.close()
        return mesh

    @staticmethod
    def _load_nemo_cgrid_mesh(ds, path, mesh_cfg) -> Mesh:
        """Exact C-grid mesh (``mesh.nemo_grid: cgrid``): F-point cells from
        glamf/gphif + tmask.  No axis-alignment gate: the C-grid interpolator
        works in index space and returns geographic u/v itself."""
        try:
            glamf, gphif = _squeeze_to_2d(ds["glamf"].values), _squeeze_to_2d(ds["gphif"].values)
        except KeyError:
            raise KeyError(
                f"mesh.nemo_grid: cgrid needs glamf/gphif (F-point coordinates) "
                f"in the mesh file {path!r}; found: {list(ds.variables)[:12]}…"
            ) from None
        tl = _first(ds, ("glamt", "nav_lon"))
        tp = _first(ds, ("gphit", "nav_lat"))
        if tl is None or tp is None:
            raise KeyError(
                f"mesh.nemo_grid: cgrid needs the T-point coordinates "
                f"(glamt/gphit or nav_lon/nav_lat) in {path!r} to classify the "
                "grid (regional / global ORCA)")
        layout, notes = detect_nemo_cgrid_layout(
            _squeeze_to_2d(ds[tl].values), _squeeze_to_2d(ds[tp].values), glamf, gphif,
            _read_layout_flags(ds))
        for n in notes:
            print(f"  NEMO C-grid: {n}")

        def rd(nm, kind, check=True):
            return _read_raster(ds[nm].squeeze(), layout, kind, nm, check=check)
        glamf = nemo_cgrid_to_canonical(glamf, layout, "F", name="glamf")
        gphif = nemo_cgrid_to_canonical(gphif, layout, "F", name="gphif")
        _refuse_unsupported_vertical(ds, path)
        tmask_n = _first(ds, ("tmask",))
        if tmask_n is not None:
            tm3 = rd(tmask_n, "T") > 0.5          # boolean: no float64 3-D copy kept
        elif all(v in ds.variables for v in ("bottom_level", "top_level", "e3t_1d")):
            # domain_cfg.nc (NEMO 4.x): no tmask; wet levels 1..bottom_level
            bot = rd("bottom_level", "T")
            tm3 = ((np.arange(1, ds["e3t_1d"].size + 1)[:, None, None] <= bot)
                   & (bot > 0))
        else:
            raise KeyError(
                f"mesh.nemo_grid: cgrid needs tmask (mesh_mask.nc) or top_level, "
                f"bottom_level and e3t_1d (domain_cfg.nc) in the mesh file {path!r}")
        wet = tm3[0] if tm3.ndim == 3 else tm3
        depth2d = None
        vert = {}
        zps_refusal = None
        if tm3.ndim == 3 and all(
                v in ds.variables for v in ("e3t_1d", "e1t", "e2t")):
            # 3-D z-levels: interfaces from the 1-D e3t; partial (zps) bottom
            # cells from e3t_0 (without it: full reference cells)
            e3 = np.squeeze(ds["e3t_1d"].values).astype(np.float64)
            zw = np.r_[0.0, np.cumsum(e3)]   # not gdepw_1d: its differences are
            # up to 1e-3 off e3t_1d, which the model's fluxes use
            nlev = tm3.sum(0)
            if not (tm3 == (np.arange(tm3.shape[0])[:, None, None] < nlev)).all():
                raise ValueError("mesh.nemo_grid: cgrid 3-D: tmask is not a "
                                 "contiguous wet column from the surface "
                                 "(ice-shelf cavities are not supported)")
            e3b = e3u0 = e3v0 = None
            zps_refusal = None
            if all(v in ds.variables for v in ("e3t_0", "e3u_0", "e3v_0")):
                e3t0, e3u0, e3v0 = (rd(v, k) for v, k in
                                    (("e3t_0", "T"), ("e3u_0", "U"), ("e3v_0", "V")))
                jj, ii = np.nonzero(nlev > 0)
                e3b = np.zeros(nlev.shape)
                e3b[jj, ii] = e3t0[nlev[jj, ii] - 1, jj, ii]
                above = np.arange(e3.size)[:, None, None] < nlev - 1     # not the bottom cell
                ref = np.broadcast_to(e3[:, None, None], e3t0.shape)
                if (np.abs(e3t0 - ref)[above] > 1e-3 * ref[above]).any():
                    raise NotImplementedError(
                        f"mesh file {path!r}: e3t_0 differs from e3t_1d above the "
                        "bottom cell (s-coordinates / terrain-following levels); "
                        "only z-levels with partial bottom cells (zco / zps) are "
                        "supported")
                _check_zps_rule(zw, nlev, e3b, e3u0, e3v0)
            else:
                zps = str(ds.attrs.get("VertCoord", "")).strip().lower() == "zps"
                for src in (ds.attrs, ds.variables):
                    if "ln_zps" in src:
                        zps = zps or bool(np.asarray(getattr(src["ln_zps"], "values", src["ln_zps"])).any())
                if zps:
                    # only a 3-D run is affected: refused by check_run
                    zps_refusal = (
                        f"mesh file {path!r}: the vertical grid has partial steps (zps) but the "
                        "file lacks e3t_0 / e3u_0 / e3v_0; full reference cells would misplace the "
                        "floor and the fluxes (use a mesh_mask / domain_cfg that carries them)")
            for nm in ("e1t", "e2t"):
                if (np.asarray(ds[nm]) <= 0).any():
                    raise ValueError(
                        f"the mesh file's {nm} has non-positive entries: zero-filled "
                        "tiles (land-processor elimination when it was assembled)? "
                        "regenerate it without land elimination or use domain_cfg.nc")
            vert = dict(nlev2d=nlev, zw=zw, e3b=e3b, e3u0=e3u0, e3v0=e3v0,
                        area=rd("e1t", "T") * rd("e2t", "T"))
            print(f"  NEMO C-grid 3-D: {tm3.shape[0]} levels, "
                  + ("partial bottom cells (e3t_0, e3u_0, e3v_0)" if e3b is not None else
                     "full reference cells (no e3t_0 / e3u_0 / e3v_0 in the mesh file)"))
        for dn in (() if vert else ("hdept", "hdepw", "bathy_meter", "bathy_metry",
                                    "bathymetry", "Bathymetry")):
            if dn in ds.variables:
                depth2d = rd(dn, "T", check=False)
                break
        widths = {}
        if vert and not ("e2u" in ds.variables and "e1v" in ds.variables):
            raise KeyError(
                f"mesh.nemo_grid: cgrid 3-D needs the face widths e2u and e1v in the "
                f"mesh file {path!r} (mesh_mask.nc / domain_cfg.nc carry them)")
        if "e2u" in ds.variables and "e1v" in ds.variables:
            widths = dict(e2u=rd("e2u", "U"), e1v=rd("e1v", "V"))
            print("  NEMO C-grid: fluxes use the model face widths e2u/e1v")
        else:
            print("  NEMO C-grid: e2u/e1v not in the mesh file; fluxes use plane "
                  "edge lengths (cos at each edge's mean latitude)")
        from ..fesom2 import POLE_WARN_LAT, _resolve_rotation_angles
        angles = _resolve_rotation_angles(mesh_cfg)
        max_lat = float(np.nanmax(np.abs(gphif)))
        if angles is None and max_lat > POLE_WARN_LAT:
            warnings.warn(
                f"NEMO C-grid mesh reaches |lat| = {max_lat:.2f} deg - the "
                "lon/lat cell geometry degenerates near the pole (containment "
                "and the local plane fail there); set mesh.rotation: fesom2.",
                RuntimeWarning, stacklevel=2)
        if angles is not None:
            # Rotate the F-points AS POINTS; the interpolator builds u/v from
            # the cell geometry, so it returns them in the rotated frame with
            # no vector rotation (the face values are grid-relative normals;
            # the widths e2u/e1v are lengths, frame-free).
            from ...core.rotation import euler_matrix, rotate_lonlat
            glamf, gphif = rotate_lonlat(glamf, gphif, euler_matrix(*angles))
            print(f"    rotated frame: alpha/beta/gamma = {tuple(angles)} "
                  "(pole-safe)")
        mesh = build_nemo_cgrid_mesh(glamf, gphif, wet, depth2d=depth2d, name="nemo",
                                layout=layout,
                                partial_cells=mesh_cfg.options["nemo_partial_cells"],
                                r_earth=getattr(mesh_cfg, "r_earth", None),
                                zps_refusal=zps_refusal, **widths, **vert)
        mesh.rotation_angles = angles
        mesh.reader_data = dataclasses.replace(
            mesh.reader_data, moving_layers=mesh_cfg.options.get("moving_layers", "auto"),
            side_rule=mesh_cfg.options.get("nemo_side_thickness", "layer"))
        return mesh

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, u_path=None,
                     diffusion=None, scalar_paths=None, scalar_names=None,
                     mesh=None) -> xr.Dataset:
        """Assemble grid_T (+ derived/overridden grid_U, grid_V) into
        ONE dataset with vars u, v, ssh, temp, salt sharing (time, [z],
        y, x) — so the per-step reader and the prefetch ``isel(time=slice)`` work.

        Every path argument may be a glob or a list: the files of one grid are
        joined along time.  grid_U/grid_V default to the name-siblings of
        each grid_T file (the ``grid_T`` token swapped); ``u_path`` / ``v_path``
        replace that for files without the token.  grid_W is never looked for and
        ``w_path`` is refused (W comes from continuity).

        ``diffusion`` (a ``DiffusionConfig``): in a 3-D run whose vertical kick reads a
        field, ``var_az`` of grid_T is joined under its own name with a vertical dimension
        of its own (:func:`_join_az`); a name that is not there is left out.

        ``scalar_paths`` (``data.ncinput_scalars``): the files of the variables that the
        files above do not hold, of ``scalar_names`` (in place of ``mode_cfg.sample_vars``,
        ``var_az`` included); a name in none of them is refused.  The attribute
        ``scalar_sources`` names the files (:func:`kelp.readers.scalar_sources`).

        ``mesh``: the mesh of the run; ``mesh.sides.moving`` is set for this dataset, to None
        unless this is a 3-D run on the C-grid whose layers move
        (:func:`_decide_moving_layers`).  Without it the layers are at rest.
        """
        _refuse_unsupported_mode(mode_cfg, "open_dataset")
        if w_path:
            raise ValueError(
                "NEMO reader: data.ncinput_w is not used -- W is recomputed from "
                "the u/v fluxes (continuity); remove it.")
        t_files = _expand(path)
        u_files = _expand(u_path) if u_path else _siblings(t_files, "U")
        v_files = _expand(v_path) if v_path else _siblings(t_files, "V")
        if u_files is None or v_files is None:
            if Path(t_files[0]).exists():
                with _open_nemo(t_files[0]) as first:
                    _refuse_axes(first, t_files[0])
            raise FileNotFoundError(
                "NEMO reader: could not locate the grid_U / grid_V files of "
                f"{path!r}. They must be name-siblings of the grid_T files (the "
                "'grid_T' token swapped to 'grid_U'), or be given by "
                "data.ncinput_u / data.ncinput_v.")
        dsT = _open_nemo(t_files)
        dsU = _open_nemo(u_files)
        dsV = _open_nemo(v_files)

        # The merge below takes the time axis from grid_T only and indexes every
        # variable by the same integer timestep, so grid_U / grid_V MUST share
        # grid_T's timestamps. A mismatched (e.g. shifted / differently-sampled)
        # axis would silently pair u(t_i) with ssh(t_j) — fail fast instead.
        # Three layers: record COUNT (works even with no decodable time coord, so
        # a cadence mismatch can't slip through); ALL-OR-NONE coordinate presence
        # (a coord on one side but not the other can't be validated -> refuse,
        # never graft T's axis onto an unlabelled sibling); exact TIMESTAMP
        # comparison when both carry a coordinate.
        nT, tT = _time_len(dsT), _time_values(dsT)
        for nm, dsX in (("grid_U", dsU), ("grid_V", dsV)):
            nX = _time_len(dsX)
            if nT is not None and nX is not None and nX != nT:
                raise ValueError(
                    f"NEMO reader: {nm} has {nX} time records but grid_T has "
                    f"{nT}. U/V/T must be on the same time axis so a timestep "
                    "index refers to one physical time.")
            tX = _time_values(dsX)
            if nX is not None and (tT is None) != (tX is None):
                raise ValueError(
                    f"NEMO reader: {nm} and grid_T disagree on whether a time "
                    "coordinate is present, so their pairing cannot be "
                    "verified. Write all of grid_T/U/V with a time coordinate "
                    "(or none of them).")
            if tT is not None and tX is not None and (
                    tX.shape != tT.shape or not np.array_equal(tX, tT)):
                raise ValueError(
                    f"NEMO reader: {nm} time axis does not match grid_T "
                    f"({tX.shape} vs {tT.shape}; or differing timestamps). "
                    "U/V/T must be written on the same time axis so a "
                    "timestep index refers to one physical time.")

        cfg = mode_cfg
        u_n = _first(dsU, _U_ALIASES, getattr(cfg, "var_u", None) if cfg else None)
        v_n = _first(dsV, _V_ALIASES, getattr(cfg, "var_v", None) if cfg else None)
        if u_n is None or v_n is None:
            raise KeyError("NEMO reader: u/v variable not found in grid_U/grid_V "
                           f"(looked for {_U_ALIASES} / {_V_ALIASES}).")


        data = {"u": _rename_tz_da(dsU[u_n]), "v": _rename_tz_da(dsV[v_n])}
        ssh_n = _first(dsT, _SSH_ALIASES, getattr(cfg, "var_eta", None) if cfg else None)
        if ssh_n is not None:
            data["ssh"] = _rename_tz_da(dsT[ssh_n])
        # carry sampled T-point scalars (temp/salt/any) through under their names.
        # A missing/typoed sample_var is dropped silently HERE but refused by
        # check_scalar_fields before any output, in a run and in kelp info.
        var_az = (diffusion.var_az if getattr(cfg, "Fdrift3D", False) and az_kick_runs(diffusion)
                  else None)
        sampled = list(getattr(cfg, "sample_vars", None) or [])
        scalars, sources = {}, {}
        if scalar_paths:
            names = sampled + ([var_az] if var_az else []) if scalar_names is None else scalar_names
            sampled = [nm for nm in names if nm != var_az or nm in sampled]
            absent = [nm for nm in names if nm not in dsT.variables and (
                nm not in sampled or not (nm in dsU.variables or nm in dsV.variables))]
            if absent:
                scalars, sources = _open_scalars(scalar_paths, absent, dsU, dsU[u_n], u_files)
        for nm in sampled:
            for ds_x, g in ((dsT, "T"), (dsU, "U"), (dsV, "V"), (scalars, "T")):
                if nm in ds_x:
                    pt = _grid_point(ds_x[nm])
                    if g != "T" or pt != "T":
                        raise ValueError(
                            f"NEMO reader: the sampled variable {nm!r} "
                            "(mode.sample_vars or statistics.variables) lives on "
                            f"the {pt if g == 'T' else g}-points; only T-point "
                            "fields (grid_T: temperature, salinity, ...) can be "
                            "sampled")
                    data[nm] = _rename_tz_da(ds_x[nm])
                    break
        levels = data["u"].sizes.get("z")
        for nm in scalars.keys() & data.keys():
            if levels is not None and data[nm].sizes.get("z", levels) != levels:
                raise ValueError(f"NEMO reader: {nm} ({files_text(sources[nm])}) has "
                                 f"{data[nm].sizes['z']} levels, {u_n} ({files_text(u_files)}) {levels}")

        merged = xr.Dataset({k: v.variable for k, v in data.items()})
        for role, name in (("u", u_n), ("v", v_n)):
            merged[role].attrs["name_in_files"] = name
        three_d, sides = getattr(cfg, "Fdrift3D", False), None if mesh is None else mesh.sides
        if sides is not None and sides.moving is not None:
            mesh.sides = dataclasses.replace(sides, moving=None)       # of a dataset opened before
        decide = (three_d and sides is not None and sides.vertical is not None
                  and mesh.reader_data.moving_layers == "auto")
        if (three_d and not decide and "e3t" in dsT.variables
                and "time" in _rename_tz_da(dsT["e3t"]).dims):
            merged.attrs["nemo_t_files"] = t_files     # prepare() reads e3t from them (z*/vvl check)
        if sources:
            merged.attrs["scalar_sources"] = json.dumps(sources)
        if var_az and (var_az in dsT.variables or var_az in scalars):
            merged = _join_az(merged, (dsT if var_az in dsT.variables else scalars)[var_az], var_az)
        # Preserve a usable time axis (``.variable`` dropped coords) so dt
        # auto-detect / temporal_interp work, mirroring the other readers.
        tname = next((d for d in dsT.dims if d.lower().startswith("time")), None)
        if tname is not None and tname in dsT.variables:
            # keep attrs and encoding: the output's time:calendar comes from
            # them (bare values made a 'gregorian' axis 'proleptic_gregorian')
            tv = dsT[tname].variable
            merged = merged.assign_coords(time=xr.Variable(
                ("time",), tv.values, tv.attrs, tv.encoding))
        elif "time" in merged.dims and "time" not in merged.coords:
            # No decodable time coordinate anywhere: still give the merged "time"
            # dim an integer coordinate so ds["time"] exists downstream
            # (extract_time_info treats a plain arange as "no real time" ->
            # the run must set numerics.dt explicitly), instead of leaving a
            # bare dim that KeyErrors in extract_time_info / the writer.
            merged = merged.assign_coords(
                time=np.arange(merged.sizes["time"], dtype=np.int64))
        if decide:
            thickness = {nm: _rename_tz_da(d[nm]) for nm, d in (("e3t", dsT), ("e3u", dsU), ("e3v", dsV))
                         if nm in d.variables}
            merged = _decide_moving_layers(
                merged, {nm: da for nm, da in thickness.items() if "time" in da.dims}, mesh)
        return merged

    @staticmethod
    def check_run(mesh, config) -> None:
        """3-D only on the exact C-grid path, with the vertical grid in the mesh file."""
        if config.mode.Fdrift3D:
            if mesh.sides is None:
                raise NotImplementedError(
                    "the NEMO reader is 3-D only with mesh.nemo_grid: cgrid; set "
                    "mode.Fdrift3D: false for the T-point path.")
            _refuse_mesh_without_3d(mesh)

    @staticmethod
    def _open_stream_file(path) -> xr.Dataset:
        raw = xr.open_dataset(path, engine=_engine(path), decode_times=False)
        _fix_calendars(raw)
        name = next((d for d in raw.dims if str(d).lower().startswith("time")), "time")
        return raw if name == "time" else raw.rename({name: "time"})

    @staticmethod
    def _stream_shapes(mesh, role) -> list:
        rd = mesh.reader_data
        return [tuple(rd.layout.raw_shape)] if isinstance(rd, NemoReaderData) else []

    @staticmethod
    def mesh_layout(mesh) -> Optional[str]:
        """How a C-grid was read, the open edges included."""
        return None if mesh.sides is None else mesh.reader_data.layout.label()

    @staticmethod
    def variable_files(config, var) -> list:
        """The grid_T file(s), whose time axis the merged dataset takes; for a variable
        that only files of ``data.ncinput_scalars`` hold, each of these."""
        def opener(spec):
            ds = _open_nemo(spec)
            name = next((n for n in ds.dims if str(n).lower().startswith("time")), "time")
            return ds if name == "time" else ds.rename({name: "time"})
        spec, scalars = config.data.ncinput, getattr(config.data, "ncinput_scalars", "")
        if scalars and not _holding(_expand(spec), [var]):
            files = _holding(_expand(scalars), [var]).get(var, [])
            if files:
                return [(f, partial(opener, f)) for f in files]
        return [(str(spec), partial(opener, spec))]

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        # NEMO u/v are averaged onto T-points -> node layout (needs barycentric),
        # or kept on the faces for the exact C-grid scheme (mesh.nemo_grid: cgrid).
        # Surfacing it here lets run_tracking fail fast BEFORE creating a writer.
        if mesh is not None and mesh.sides is not None:
            return "side"
        return "node"

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None,
                        sample_vars=None, velocity_float32=False,
                        keep_gaps=False) -> VelocityField:
        """One record.  ``keep_gaps`` (C-grid path): u and v are ice speeds
        (:func:`_read_sides`, ``ice_names``)."""
        _refuse_unsupported_mode(mode_cfg, "read_velocities")
        # em/m1 spatial diffusion would need Kh fields read onto T-points (node
        # layout); not wired yet -> fail fast (uniform diffusion works: its Kh is
        # a config scalar, not read from the dataset).
        if (diffusion is not None
                and getattr(diffusion, "enabled", False)
                and getattr(diffusion, "scheme", "uniform") in ("em", "m1")):
            raise NotImplementedError(
                "NEMO T-point path: only uniform diffusion is supported "
                "(em/m1 read spatial Kh fields, not yet mapped to T-points).")
        vd = np.float32 if velocity_float32 else np.float64
        if mesh.sides is not None:
            scal = (NemoReader.read_scalar_fields(ds, timestep, mesh, sample_vars,
                                                  mode_cfg) if sample_vars else None)
            if getattr(mode_cfg, "Fdrift3D", False):
                vel = NemoReader._read_nemo_cgrid_3d(ds, timestep, mesh, vd, scal,
                                                     no_w=no_water_w(mode_cfg))
                if az_kick_runs(diffusion) and diffusion.var_az:
                    vel.az = NemoReader._az_field(ds, timestep, mesh, diffusion.var_az)
                return vel
            return VelocityField(
                u=_read_sides(ds, timestep, mesh, vd, surface=True,
                              ice_names=velocity_names(mode_cfg) if keep_gaps else None),
                v=np.empty(0, vd), eta=np.zeros(mesh.n_nodes), w=None, uv_layout="side", scalars=scal)
        if getattr(mode_cfg, "Fdrift3D", False):
            raise NotImplementedError(
                "NEMO reader: mode.Fdrift3D needs mesh.nemo_grid: cgrid; the T-point "
                "path is 2-D only. Use mesh.nemo_grid: cgrid or mode.Fdrift3D: false.")
        node_id = mesh._structured_node_id

        u2d = _surface_2d(ds["u"].isel(time=timestep))
        v2d = _surface_2d(ds["v"].isel(time=timestep))
        u_t, v_t = c_grid_to_t(u2d, v2d, node_id)   # node-indexed, float64

        eta = np.zeros(mesh.n_nodes, dtype=np.float64)
        if "ssh" in ds.variables:
            eta = field_to_nodes(
                _squeeze_to_2d(ds["ssh"].isel(time=timestep).values), node_id)
            # A wet T-node should carry valid ssh; guard against a grid_T mask
            # that disagrees with tmask (masked/NaN ssh at a wet node) poisoning
            # eta and, with beaching use_eta, the drying logic.
            eta = np.nan_to_num(eta, nan=0.0, posinf=0.0, neginf=0.0)

        scalars = None
        if sample_vars:
            scalars = NemoReader.read_scalar_fields(
                ds, timestep, mesh, sample_vars, mode_cfg)

        return VelocityField(
            u=u_t.astype(vd, copy=False), v=v_t.astype(vd, copy=False),
            eta=eta, w=None, uv_layout="node", scalars=scalars)

    @staticmethod
    def prepare(mesh, ds) -> None:
        """z*/vvl check of a 3-D C-grid run whose layers are taken at rest although ``grid_T``
        carries ``e3t`` (``mesh.moving_layers: off``, or a dataset opened without its mesh);
        changes nothing: ``e3t`` is read here from the files ``open_dataset`` recorded, never merged
        into the run's fields.  Warn if records 0 / last deviate from the reference
        thickness ``e3*_0``: the transports are then off by about eta/H."""
        sides = mesh.sides
        if sides is None or sides.vertical is None or "nemo_t_files" not in ds.attrs:
            return
        zl, n = sides.vertical, sides.n_wet
        cells, nlev = mesh.reader_data.cells[:n], sides.cell_levels[:n]
        lvl = np.arange(zl.zw.size - 1)[:, None]
        ref = np.where(lvl == nlev - 1, zl.cell_bottom_e3[:n], np.diff(zl.zw)[:, None])
        wet = lvl < nlev
        raw = _open_nemo(ds.attrs["nemo_t_files"])
        try:
            e3t = _rename_tz_da(raw["e3t"])
            dev = 0.0
            for r in (0, e3t.sizes["time"] - 1):
                a = _read_raster(e3t.isel(time=r), mesh.reader_data.layout, "T", "e3t")
                a = gather(a.reshape(a.shape[0], -1), cells)
                dev = max(dev, float(np.nanmax((np.abs(a - ref) / ref)[wet])))
        finally:
            raw.close()
        if dev > 1e-4:
            warnings.warn(
                f"NEMO C-grid 3-D: the file's e3t differs from the reference "
                f"e3t_0 by up to {dev:.1%} (records 0 and last): z*/vvl "
                "detected. The layers are taken at rest (e3*_0), so the "
                "transports are off by about eta/H; mesh.moving_layers: auto "
                "moves them.", RuntimeWarning, stacklevel=2)

    @staticmethod
    def _read_nemo_cgrid_3d(ds, timestep, mesh, vd, scalars, no_w=False):
        """3-D side speeds of one record on the partial-step cells, plus the W
        that makes them non-divergent up to float32 rounding
        (:func:`~kelp.readers._sides.w_from_side_fluxes`, on the stored speeds).

        Moving layers (``mesh.sides.moving``): the speeds are times the thickness of the side
        now over that at rest, so that they carry the model's transport through the sides at
        rest; W is the flow through the moving interfaces; ``stretch`` is that of the cells.

        ``no_w`` (``mode.w_source: zero``): W is 0, everything else as it is."""
        _refuse_mesh_without_3d(mesh)
        sides, stretch = mesh.sides, None
        u = _read_sides(ds, timestep, mesh, vd, surface=False)
        if sides.moving is not None:
            stretch, _ = _read_stretch(ds, timestep, mesh)
            rule = sides.moving.side_thickness
            u *= (_read_side_stretch(ds, timestep, mesh) if rule == "files"
                  else side_stretch(stretch, sides, rule))
        if no_w:
            w = np.zeros((u.shape[0] + 1, mesh.n_elements))
        else:
            w = w_from_side_fluxes(u, sides)
            if stretch is not None:
                w = close_surface(w, sides)
        return VelocityField(
            u=u, v=np.empty(0, vd), w=w.astype(vd, copy=False),
            eta=np.zeros(mesh.n_nodes), uv_layout="side", scalars=scalars, stretch=stretch)

    @staticmethod
    def check_var_az(mesh, ds, var_az: str, records: Sequence[int]) -> None:
        """Refuse an ``A_z`` field (``diffusion.var_az``) that is not on the W points, or has
        no value in the water at one of ``records``, the starting records of the run.

        On the W points: one row per layer (its top) or per interface, at the depths of the
        interfaces of the mesh within a tenth of a layer; without depths the names of the
        file decide.
        """
        zw, da = mesh.sides.vertical.zw, ds[var_az]
        point, axis = (da.attrs.get(k) for k in ("nemo_point", "nemo_axis"))
        rows, K = da.sizes.get("z_az", 0), zw.size - 1
        why = None
        if not rows:
            why = "has no levels"
        elif rows not in (K, K + 1):
            why = f"has {rows} levels ({axis}), the mesh has {K} layers"
        elif point in ("U", "V", "F"):
            why = f"lies on the {point} points ({axis})"
        elif "z_az" in da.coords:
            depth, thick = da["z_az"].values.astype(float), np.diff(zw)
            if (np.abs(depth - zw[:rows]) > 0.1 * np.append(thick, thick[-1])[:rows]).any():
                centres = ((zw[:-1] < depth[:K]) & (depth[:K] < zw[1:])).all()
                why = (f"lies on the layer centres ({axis})" if centres else
                       f"lies at other depths than the interfaces of the mesh ({axis})")
        elif point != "W":
            why = f"lies on the layer centres ({axis})"
        if why is not None:
            raise ValueError(f"diffusion.var_az={var_az!r} {why}; A_z must be given at the layer "
                             "interfaces (the W points: votkeavt, avt, difvho)")
        for record in records:
            NemoReader._az_field(ds, record, mesh, var_az)

    @staticmethod
    def _az_field(ds, timestep, mesh, var_az: str) -> np.ndarray:
        """``VelocityField.az`` of one record (:func:`~kelp.readers._sides.az_at_interfaces`)."""
        rd = mesh.reader_data
        a = _read_raster(ds[var_az].isel(time=timestep), rd.layout, "T", var_az, keep_gaps=True)
        a = gather(a.reshape(a.shape[0], -1), rd.cells[:mesh.sides.n_wet])
        return az_at_interfaces(a, mesh.sides, var_az,
                                f"the record of {ds['time'].values[timestep]}")

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        _refuse_unsupported_mode(mode_cfg, "read_scalar_fields")
        NemoReader.check_scalar_fields(ds, mesh, varnames, mode_cfg)
        if mesh.sides is not None:
            # the values of the wet cells, NaN on land (the files carry 0.0 there) and where a
            # wet cell has no number (the thickness of the ice where there is none)
            three, n = getattr(mode_cfg, "Fdrift3D", False), mesh.sides.n_wet
            rd, out = mesh.reader_data, {}
            for nm in varnames:
                a = _read_raster(ds[nm].isel(time=timestep), rd.layout, "T", nm,
                                 surface=not three, keep_gaps=True)
                a = a.reshape(a.shape[:-2] + (-1,))
                if three and a.ndim == 1:      # no depth axis (sea surface height): one level
                    a = a[None]
                out[nm] = np.full(a.shape[:-1] + (mesh.n_elements,), np.nan)
                out[nm][..., :n] = gather(a, rd.cells[:n])
                if three:
                    out[nm][np.arange(a.shape[0])[:, None] >= mesh.sides.cell_levels] = np.nan
            return out
        node_id = mesh._structured_node_id
        out = {}
        for nm in varnames:
            f2d = _surface_2d(ds[nm].isel(time=timestep))
            out[nm] = field_to_nodes(f2d, node_id)
        return out

    @staticmethod
    def check_scalar_fields(ds, mesh, varnames, mode_cfg=None) -> None:
        """Refuse a name that :meth:`open_dataset` did not find: the reads call it first,
        ``kelp info`` alone."""
        for nm in varnames:
            if nm in ds.variables:
                continue
            if mesh.sides is not None:
                raise ValueError(f"NEMO reader: sampled variable {nm!r} not "
                                 "in the dataset (grid_T, mode.sample_vars or "
                                 f"statistics.variables){SCALARS_HINT}")
            raise ValueError(
                f"NEMO reader: sampled variable {nm!r} not in the dataset "
                "(it must be a T-point field in grid_T and listed in "
                "mode.sample_vars or statistics.variables at open_dataset "
                "time).")
