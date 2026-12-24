"""MITgcm reader (``mesh.type: mitgcm``): one face of a longitude-latitude or
curvilinear grid with fixed z-levels, 2-D and 3-D.

The files are those of the model's NetCDF package (mnc), joined over the tiles,
or what xmitgcm writes (NetCDF or Zarr).  Velocities stay on the west and south
sides of the cells (``uv_layout="side"``); the vertical velocity comes from
their fluxes through the open sides, with the layer thicknesses at rest.
"""
from __future__ import annotations

import glob
import json
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr

from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import _detect_engine, files_text, register, set_meshpath
from .._sides import (SideStreams, gather, refuse_other_times, refuse_speeds_on_land, velocity_names,
                      w_from_side_fluxes)
from ._grid import GRID_NAMES, TIME_DIMS, ReaderData, build_mesh, find, load_grid

_U = ("UVEL", "U", "uVeltave")
_V = ("VVEL", "V", "vVeltave")


def _files(spec, key: str = "ncinput") -> list:
    """The paths of ``data.<key>``: a path, a glob, or a list of both."""
    out = []
    for p in spec if isinstance(spec, (list, tuple)) else [spec]:
        found = sorted(glob.glob(str(p))) if any(c in str(p) for c in "*?[") else [str(p)]
        if not found:
            raise FileNotFoundError(f"MITgcm reader: no file matches {p!r}")
        out += found
    for p in out:
        if Path(p).is_dir() and _detect_engine(p) != "zarr":
            raise ValueError(f"MITgcm reader: data.{key}: {p} is a folder; give its files, {p}/*.nc")
    return out


def _open(path) -> xr.Dataset:
    """One file as it is: only the variables of the run are decoded."""
    return xr.open_dataset(path, engine=_detect_engine(path), decode_cf=False)


def _decode(raw: xr.Dataset, name: str) -> xr.Dataset:
    """The variable ``name`` of one file with the epoch and calendar of that
    file; numbers of seconds without a date stay numbers."""
    dim = str(raw[name].dims[0]) if raw[name].dims else ""
    if dim.lower() not in TIME_DIMS:
        raise ValueError(f"MITgcm reader: {name} has the dimensions {raw[name].dims}; the first one "
                         "must be the time (time or T)")
    ds = xr.decode_cf(raw[[name]], decode_coords=False, decode_timedelta=False)
    return ds if dim == "time" else ds.rename({dim: "time"})


def _join(raws: list, name: str, three_d: bool = True) -> xr.DataArray:
    """The variable of all files that hold it, in the order of their times; read by
    records, in a 2-D run by levels too."""
    parts = sorted((_decode(r, name) for r in raws if name in r.variables),
                   key=lambda d: d["time"].values[0])
    if len(parts) == 1:
        return parts[0][name]
    one = parts[0][name].dims[:1 if three_d else -2]
    out = xr.concat([p[name].chunk({d: 1 for d in one}) for p in parts], "time", coords="minimal", compat="override",
                    join="override", combine_attrs="override")
    out["time"].encoding = parts[0]["time"].encoding
    t = out["time"].values
    back = np.flatnonzero(~(t[1:] > t[:-1]))
    if back.size:
        raise ValueError(f"MITgcm reader: the times of {name} in {len(parts)} files do not increase: "
                         f"{t[back[0]]} is followed by {t[back[0] + 1]}; name only the files of one "
                         "output stream")
    return out


def _held(raws: list) -> str:
    return ", ".join(dict.fromkeys(str(v) for r in raws for v in r.data_vars))


def _velocity_name(raws: list, names: tuple, key: str, given: Optional[str], hint: str = "") -> str:
    """The name of U or V in the files: the configured one, or the one that is there;
    ``hint``: what else to do when there is none."""
    if given and not any(given in r.variables for r in raws):
        raise KeyError(f"mode.{key}: {given!r} is not in the files, which hold {_held(raws)}{hint}")
    found = [given] if given else list(dict.fromkeys(
        v for n in names for r in raws for v in [find(r, n)] if v is not None))
    mass = found or [v for r in raws for v in [find(r, names[0] + "MASS")] if v is not None]
    if mass and mass[0].upper().endswith("MASS"):
        raise ValueError(f"MITgcm reader: {mass[0]} is the velocity times hFac, no velocity; give "
                         f"{names[0]}. Without it: divide UVELMASS by hFacW and VVELMASS by hFacS of the "
                         "grid file where these are above zero, and write the results as UVEL and VVEL "
                         "(docs/mitgcm/inputs.md section 2)")
    if not found:
        raise ValueError(f"MITgcm reader: none of {', '.join(names)} is in the files, which hold "
                         f"{_held(raws)}; set mode.{key}{hint}")
    if len(found) > 1:
        raise ValueError(f"MITgcm reader: the files hold {' and '.join(found)}; set mode.{key}")
    return found[0]


def _with_dims(da: xr.DataArray, dims: tuple) -> xr.Variable:
    out = da.variable.copy(deep=False)
    out.dims = dims
    return out


def _scalar(da: xr.DataArray, u: xr.DataArray, v: xr.DataArray, levels: dict) -> xr.Variable:
    """A sampled variable with the dimensions ``(time[, z], y, x)``; refused unless
    it lies at the cell centres, in U's layers or without levels."""
    layers = u.dims[1] if u.ndim == 4 else None
    if da.ndim == 4 and da.dims[1] != layers and da.shape[1] == 1:
        if "level" in levels and levels["level"][1][0] != 1:
            raise ValueError(f"MITgcm reader: {da.name} holds level {levels['level'][1][0]:g} alone; a "
                             "sampled variable has all layers, or is one of the surface")
        da = da[:, 0]                               # a surface field of mnc
    if da.dims[-1] == u.dims[-1] or da.dims[-2] == v.dims[-2]:
        raise ValueError(f"MITgcm reader: {da.name} {da.dims} lies on the sides or corners of the "
                         "cells; only variables at the cell centres can be sampled")
    if da.ndim == 4 and da.dims[1] != layers:
        raise ValueError(f"MITgcm reader: {da.name} has the levels {da.dims[1]}, U has "
                         f"{layers or 'none'}; only variables in the layers of U, or without levels, "
                         "can be sampled")
    return _with_dims(da, ("time", "z", "y", "x")[:da.ndim - 2] + ("y", "x"))


def _refuse_other_times(da: xr.DataArray, u: xr.DataArray, files=(), u_files=()) -> None:
    """``files``, ``u_files``: named in the message for a variable from files of its own."""
    what, u_what = (f"{a.name} ({files_text(f)})" if f else a.name
                    for a, f in ((da, files), (u, u_files)))
    refuse_other_times("MITgcm reader", what, da["time"].values, u_what, u["time"].values)


def _holders(files: list, raws: list, name: str) -> list:
    """``(file, dataset)`` of those that hold ``name``, in the order of their times."""
    found = [(f, r) for f, r in zip(files, raws) if name in r.variables]
    return sorted(found, key=lambda h: _decode(h[1], name)["time"].values[0])


def _levels(raws: list, da: xr.DataArray) -> dict:
    """What the file of a variable says about its levels: the depths ``z`` and the
    level numbers ``level`` (from 1) of a diagnostics stream."""
    raw = next(r for r in raws if da.name in r.variables)
    dims = da.dims[1:2] if da.ndim == 4 else ()
    names = {"z": find(raw, "Z", "RC"), "level": find(raw, "diag_levels")}
    return {k: (("z",)[:len(dims)], raw[n].values) for k, n in names.items()
            if n is not None and raw[n].dims == dims}


def _refuse_other_levels(da: xr.DataArray, levels: dict, u: xr.DataArray, want: dict) -> None:
    for key in levels.keys() & want.keys():
        a, b = levels[key][1], want[key][1]
        if a.shape != b.shape or not np.allclose(a, b):
            raise ValueError(f"MITgcm reader: {da.name} and {u.name} are at different levels: {a} "
                             f"against {b}")


@register("mitgcm")
class MitgcmReader(SideStreams):
    """Reader for the output of one MITgcm run."""

    @staticmethod
    def load_mesh(mesh_cfg) -> Mesh:
        if mesh_cfg.crop_bbox is not None:
            raise ValueError("mesh.crop_bbox is not supported by mesh.type mitgcm; cut the files")
        from ..fesom2 import _resolve_rotation_angles
        grid = load_grid(set_meshpath(mesh_cfg, holds=", ".join(GRID_NAMES)))
        angles = _resolve_rotation_angles(mesh_cfg)
        if angles is not None:
            # points only: the speeds are normal to the sides in any frame
            from ...core.rotation import euler_matrix, rotate_lonlat
            lon, lat = rotate_lonlat(grid.lon, grid.lat, euler_matrix(*angles))
            grid = replace(grid, lon=lon, lat=lat)
        mesh = build_mesh(grid, "mitgcm", r_earth=mesh_cfg.r_earth)
        mesh.rotation_angles = angles
        return mesh

    @staticmethod
    def mesh_layout(mesh) -> str:
        return mesh.reader_data.layout

    @staticmethod
    def check_run(mesh, config) -> None:
        """Refuse the keys of ``mode`` this reader does not act on."""
        mode = config.mode
        bad = [f"mode.{key}" for key, wrong in (
            ("sigma_layer", mode.sigma_layer not in (None, 0)), ("sigma_mean", mode.sigma_mean),
            ("var_w", mode.var_w), ("var_eta", mode.var_eta),
            ("w_positive", mode.w_positive != "auto")) if wrong]
        if bad:
            raise ValueError(f"mesh.type mitgcm does not support {', '.join(bad)}: a 2-D run uses the "
                             "top level, and W comes from the fluxes of U and V; remove the keys")
        if mode.Fdrift3D and not mesh.reader_data.has_levels:
            raise ValueError("mode.Fdrift3D: hFacC of the grid file has no levels; set "
                             "mode.Fdrift3D: false or give the grid with all levels")

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, scalar_paths=None,
                     scalar_names=None) -> xr.Dataset:
        """U, V and the sampled scalars of one run, lazily, on U's times.

        Parameters
        ----------
        path, v_path : str or list of str
            Files, stores or globs, in any order; ``v_path`` where V has files of
            its own.
        w_path : None
            Refused: W comes from continuity.
        mode_cfg : ModeConfig, optional
            ``var_u``, ``var_v`` and ``sample_vars`` are read.
        scalar_paths : str or list of str, optional
            Files, stores or globs with scalars that ``path`` does not hold
            (``data.ncinput_scalars``), on U's times and the same cells; the files of
            each variable are joined on their own.
        scalar_names : list of str, optional
            With ``scalar_paths``: the scalars to open, in place of ``sample_vars``.

        Returns
        -------
        xr.Dataset
            ``u (time[, z], y, xg)``, ``v (time[, z], yg, x)`` and the scalars
            ``(time[, z], y, x)`` under their own names; the attribute
            ``scalar_sources`` names the files of those from ``scalar_paths``
            (:func:`kelp.readers.scalar_sources`).
        """
        if w_path:
            raise ValueError("data.ncinput_w is not used by mesh.type mitgcm: W comes from the fluxes "
                             "of U and V; remove it")
        files = _files(path)
        raws = [_open(f) for f in files]
        v_raws = [_open(f) for f in _files(v_path, "ncinput_v")] if v_path else raws
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        u_name = _velocity_name(raws, _U, "var_u", getattr(mode_cfg, "var_u", None))
        v_name = _velocity_name(v_raws, _V, "var_v", getattr(mode_cfg, "var_v", None),
                                "" if v_path else "; where V has files of its own, set data.ncinput_v")
        u, v = _join(raws, u_name, three_d), _join(v_raws, v_name, three_d)
        if u.ndim not in (3, 4) or u.dims[1:-2] != v.dims[1:-2]:
            raise ValueError(f"MITgcm reader: {u_name} {u.dims} and {v_name} {v.dims} must both be "
                             "(time, level, y, x) or (time, y, x) with the same levels")
        _refuse_other_times(v, u)
        levels = _levels(raws, u)
        _refuse_other_levels(v, _levels(v_raws, v), u, levels)
        z = ("z",)[:u.ndim - 3]
        data = {"u": _with_dims(u, ("time", *z, "y", "xg")),
                "v": _with_dims(v, ("time", *z, "yg", "x"))}
        s_files = _files(scalar_paths, "ncinput_scalars") if scalar_paths else []
        s_raws, sources = [_open(f) for f in s_files], {}
        names = scalar_names if scalar_names is not None else getattr(mode_cfg, "sample_vars", None)
        for name in dict.fromkeys(names or ()):
            if any(name in r.variables for r in raws):
                held = raws
                da = _join(held, name, three_d)
                _refuse_other_times(da, u)
            elif held := _holders(s_files, s_raws, name):
                sources[name], held = map(list, zip(*held))
                da = _join(held, name, three_d)
                u_files = [f for f, _ in _holders(files, raws, u_name)]
                want = (u.shape[-2], v.shape[-1])       # U and V may have one column or row more
                if da.shape[-2:] != want:
                    raise ValueError(f"MITgcm reader: {name} ({files_text(sources[name])}) has "
                                     f"{da.shape[-2]} x {da.shape[-1]} points, the cells of {u_name} "
                                     f"({files_text(u_files)}) are {want[0]} x {want[1]}")
                _refuse_other_times(da, u, sources[name], u_files)
            else:
                raise ValueError(f"MITgcm reader: the sampled variable {name!r} (mode.sample_vars, "
                                 "statistics.variables or a module) is not in the files of "
                                 f"data.ncinput, which hold {_held(raws)}"
                                 + (f", nor in those of data.ncinput_scalars, which hold {_held(s_raws)}"
                                    if s_files else ""))
            own = _levels(held, da)
            data[name] = _scalar(da, u, v, own)
            if "z" in data[name].dims:
                _refuse_other_levels(da, own, u, levels)

        holders = [r for r in raws if u_name in r.variables]
        coords = {"time": u["time"].variable, **levels}
        coords.update({new: (new, da[old].values) for new, da, old in (
            ("xg", u, u.dims[-1]), ("yg", v, v.dims[-2])) if old in da.coords})
        t, step = u["time"].values, find(holders[0], "iter")
        if (t.size > 1 and np.issubdtype(t.dtype, np.number) and step is not None
                and holders[0][step].dims == holders[0][u_name].dims[:1]
                and np.array_equal(_join(holders, step).values, t)):
            warnings.warn("MITgcm reader: the time is the iteration number, not seconds; open the run "
                          "with delta_t (xmitgcm) and write the files again", RuntimeWarning,
                          stacklevel=2)
        out = xr.Dataset(data, coords=coords)
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in
                               {id(r): r for r in raws + v_raws + s_raws}.values()])
        return out

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of
        ``data.ncinput_scalars``, in the order of their times, with openers that name
        the time dimension ``time``.  ``"u"``, the run's velocity without ``mode.var_u``,
        goes by the names that U has in the files."""
        def held(raw):
            if var == "u":
                return find(raw, *_U)
            return var if var in raw.variables else None

        def opener(path):
            raw = _open(path)
            ds = _decode(raw, held(raw))
            ds.set_close(raw.close)
            return ds

        found = []
        for key in ("ncinput", "ncinput_scalars"):
            for path in _files(getattr(config.data, key), key) if getattr(config.data, key, "") else []:
                with _open(path) as raw:
                    if (name := held(raw)) is not None:
                        found.append((_decode(raw, name)["time"].values[0], path))
            if found:
                break
        return [(path, partial(opener, path)) for _, path in sorted(found, key=lambda f: f[0])]

    @staticmethod
    def _open_stream_file(path) -> xr.Dataset:
        raw = xr.open_dataset(path, engine=_detect_engine(path), decode_times=False)
        dim = next((d for d in raw.dims if str(d).lower() in TIME_DIMS), "time")
        return raw if dim == "time" else raw.rename({dim: "time"})

    @staticmethod
    def _stream_shapes(mesh, role) -> list:
        if not isinstance(mesh.reader_data, ReaderData):
            return []
        ny, nx = mesh.reader_data.shape
        more = (0, 1) if role in ("u", "v") else (0,)       # a joined file has one more corner
        return [(ny + a, nx + b) for a in more for b in more]

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        return "side"

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None, keep_gaps=False) -> None:
        """Refuse records of another grid or of the wrong levels; read the first one
        (``keep_gaps`` as for :meth:`read_velocities`)."""
        rd = mesh.reader_data
        ny, nx = rd.shape
        for name in ("u", "v"):
            got = ds[name].shape[-2:]
            if got[0] - ny not in (0, 1) or got[1] - nx not in (0, 1):
                raise ValueError(f"MITgcm reader: {name.upper()} has {got[0]} x {got[1]} points, the "
                                 f"grid {ny} x {nx} cells: files of another grid")
        for name, want in (("xg", rd.x1d), ("yg", rd.y1d)):
            if name in ds.coords and want is not None:
                cell = np.median(np.abs(np.diff(want)))
                # rtol: one of the two may be float32
                if not np.allclose(ds[name].values[:want.size], want, rtol=1e-7, atol=1e-3 * cell):
                    raise ValueError(f"MITgcm reader: the coordinate {name.upper()} of the velocities "
                                     "is not that of the grid file: files of another grid")
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        if rd.has_levels:
            zw = mesh.sides.vertical.zw
            n, K = ds.sizes.get("z", 0), zw.size - 1
            if three_d and n != K:
                raise ValueError(f"MITgcm reader: the velocities have {n or 'no'} levels, the grid has "
                                 f"{K}; a 3-D run needs all of them")
            k = np.arange(K if three_d else 1)          # the levels the run uses
            depth, level = (np.abs(np.atleast_1d(ds[c].values)[k].astype(float)) if c in ds.coords
                            else None for c in ("z", "level"))
            bad = np.zeros(k.size, bool)
            if depth is not None:
                bad |= (depth < zw[k] - 1e-3) | (depth > zw[k + 1] + 1e-3)
            if level is not None:
                bad |= level != k + 1
            if bad.any():
                b = int(np.argmax(bad))
                at = f"at {depth[b]:g} m" if depth is not None else f"level {level[b]:g}"
                raise ValueError(f"MITgcm reader: level {b + 1} of the velocities is {at}, that of the "
                                 f"grid goes from {zw[b]:g} to {zw[b + 1]:g} m")
        MitgcmReader.read_velocities(ds, 0, mesh, mode_cfg, keep_gaps=keep_gaps)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False) -> VelocityField:
        """One record.  ``keep_gaps``: U and V are ice speeds; an open side without a number
        stays NaN, and speeds that are not on the U and V points are refused."""
        rd, three_d = mesh.reader_data, bool(getattr(mode_cfg, "Fdrift3D", False))
        ny, nx = rd.shape
        closed = (np.arange(ds.sizes["z"])[:, None] >= rd.side_levels if three_d
                  else rd.side_levels == 0)
        out = np.empty(closed.shape, np.float32 if velocity_float32 else np.float64)
        n_u = int(np.searchsorted(rd.used, ny * nx))
        for name, part, ids in (("u", np.s_[..., :n_u], rd.used[:n_u]),
                                ("v", np.s_[..., n_u:], rd.used[n_u:] - ny * nx)):
            rec = ds[name].isel(time=timestep)
            if not three_d and "z" in rec.dims:
                rec = rec.isel(z=0)
            a = rec.values[..., :ny, :nx]
            out[part] = gather(a.reshape(a.shape[:-2] + (-1,)), ids)
            gaps = int(np.count_nonzero(np.isnan(out[part]) & ~closed[part]))
            if gaps and not keep_gaps:
                raise ValueError(f"MITgcm reader: {name.upper()} has no number at {gaps} open sides in "
                                 f"the record of {ds['time'].values[timestep]}: a grid file of "
                                 "another run?")
        if keep_gaps:
            refuse_speeds_on_land(out[closed], velocity_names(mode_cfg))
        out[closed] = 0.0
        return VelocityField(
            u=out, v=np.empty(0, out.dtype), eta=np.zeros(mesh.n_nodes), uv_layout="side",
            w=w_from_side_fluxes(out, mesh.sides).astype(out.dtype, copy=False) if three_d else None,
            scalars=(MitgcmReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land and below the floor."""
        cells, levels, out = mesh.reader_data.cells, mesh.sides.cell_levels, {}
        for name in varnames:
            rec = ds[name].isel(time=timestep)
            if "z" in rec.dims and not getattr(mode_cfg, "Fdrift3D", False):
                rec = rec.isel(z=0)
            a = gather(rec.values.reshape(rec.shape[:-2] + (-1,)), cells).astype(np.float64)
            land = levels == 0 if a.ndim == 1 else np.arange(a.shape[0])[:, None] >= levels
            out[name] = np.where(land, np.nan, a)
        return out
