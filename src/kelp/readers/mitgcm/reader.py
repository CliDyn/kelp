"""MITgcm reader (``mesh.type: mitgcm``): one face of a longitude-latitude or
curvilinear grid, or several tiles (cubed sphere, llc), with z-levels at rest or stretched with
the sea surface (r*), 2-D and 3-D.

The files are those of the model's NetCDF package (mnc), joined over the tiles,
or what xmitgcm writes (NetCDF or Zarr).  Velocities stay on the west and south
sides of the cells (``uv_layout="side"``); the vertical velocity comes from
their fluxes through the open sides.

``mesh.moving_layers: rstar`` (Adcroft and Campin 2004): a cell is ``J = 1 + ETAN / H`` times as
thick as at rest, a side by the mean of the change of its two cells, weighted by their areas.
``UVELMASS``, ``VVELMASS``, the speeds times the open part of the side at that moment, are divided
by the part at rest: with moving layers that is the speed the core asks for, with no rule for the
side, and it holds for means too.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import replace
from functools import partial
from typing import Optional

import numpy as np
import xarray as xr

from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import _detect_engine, register, set_meshpath
from .._az import AzField, check_az, off_levels, record_az, wanted, with_az
from .._records import (cell_scalars, decode, decode_with_bounds, files, held, is_time, join, open_raw_file,
                        open_scalars, side_speeds, uneven_records, with_dims)
from .._sides import (SideStreams, layers_that_move, refuse_other_times, side_stretch,
                      stretch_of_height, velocity_names, vertical_velocity)
from .._tiles import tile_dim, tiles_first
from ._grid import GRID_NAMES, TIME_DIMS, ReaderData, build_mesh, find, load_grid

_HEAD = "MITgcm reader"
_U = ("UVEL", "U", "uVeltave")
_V = ("VVEL", "V", "vVeltave")
_ETA = ("ETAN", "Eta")
#: sea level corrected for steric change, ice load or air pressure: not the surface of the layers
_NOT_ETA = ("SSH", "SSHIBC", "SSHNOIBC")
#: what the packages of the model call the diffusivities of heat, salt and tracers, and the viscosity
_AZ = ("KPPdiffT", "KPPdiffS", "GGL90Kr", "PPdiffKr", "KLdiffKr", "MYDIFFKR", "KPPdiffKzT", "KPPdiffKzS")
_VISCOSITY = ("KPPviscA", "KPPviscAz", "GGL90ArU", "GGL90ArV", "PPviscAr", "KLviscAr", "MYVISCAR")
#: the axis of the upper faces of the layers, or of all interfaces: of mnc, of its diagnostics, of xmitgcm
_FACES = re.compile(r"Zl|k_l|Zld\d+|Zp1|k_p1")
_WHICH = ("rstar if the model ran with r* (select_rStar above 0: all layers stretch with the sea "
          "surface; ECCO v4 did), off for any other run")


def _times_hfac(name: str) -> bool:
    """The variable is a velocity times the open part ``hFac`` of its side (transport form)."""
    return name.upper().endswith("MASS")


def _velocity_name(raws: list, names: tuple, key: str, given: Optional[str], hint: str = "") -> str:
    """The name of U or V in the files: the configured one, or the one that is there;
    ``hint``: what else to do when there is none."""
    if given and not any(given in r.variables for r in raws):
        raise KeyError(f"mode.{key}: {given!r} is not in the files, which hold {held(raws)}{hint}")
    found = [given] if given else list(dict.fromkeys(
        v for n in names for r in raws for v in [find(r, n)] if v is not None))
    found = found or [v for r in raws for v in [find(r, names[0] + "MASS")] if v is not None][:1]
    if not found:
        raise ValueError(f"MITgcm reader: none of {', '.join(names)} is in the files, which hold "
                         f"{held(raws)}; set mode.{key}{hint}")
    if len(found) > 1:
        raise ValueError(f"MITgcm reader: the files hold {' and '.join(found)}; set mode.{key}")
    return found[0]


def _level_dim(da: xr.DataArray) -> Optional[str]:
    """The dimension of the levels of ``(time[, z][, tile], y, x)``."""
    return da.dims[1] if da.ndim - (tile_dim(da.dims) is not None) == 4 else None


def _refuse_other_tiles(da: xr.DataArray, what: str, tile: Optional[str], want, of: str,
                        head: str = _HEAD) -> None:
    """Refuse a variable without the tiles of ``of``, or with other ones, told by their numbers."""
    own = tile_dim(da.dims)
    if (own is None) != (tile is None):
        raise ValueError(f"{head}: {what} has the dimensions {da.dims}, "
                         + (f"{of} has {tile!r}, which counts the tiles" if own is None else
                            f"but {of} has no tiles")
                         + ": all files of a run must have the same tiles")
    if own is None or want is None or own not in da.coords:
        return
    have = da[own].values
    if not np.array_equal(have, want):
        raise ValueError(f"{head}: {what} has the tiles {have}, {of} {want}: the tiles must be the "
                         "same ones in the same order")


def _refuse_transport_form(u_name: str, v_name: str, moving_layers: Optional[str]) -> None:
    """Refuse the transport form without ``mesh.moving_layers``, and beside a velocity."""
    mass = [n for n in (u_name, v_name) if _times_hfac(n)]
    if mass and moving_layers is None:
        raise ValueError(f"MITgcm reader: {mass[0]} is the velocity times hFac of that moment, and no "
                         "file tells how the layers of the run moved: set mesh.moving_layers, then the "
                         "reader will divide UVELMASS by hFacW and VVELMASS by hFacS of the grid file "
                         f"where these are above zero; valid: {_WHICH}. Or give {_U[0]} and {_V[0]}")
    if len(mass) == 1:
        raise ValueError(f"MITgcm reader: {mass[0]} is the velocity times hFac, "
                         f"{v_name if mass[0] == u_name else u_name} the velocity; name two variables "
                         "of one kind in mode.var_u and mode.var_v")


def _fields(raws: list) -> str:
    """The fields of the files, without coordinates and bounds, for a message."""
    return ", ".join(dict.fromkeys(str(n) for r in raws for n, da in r.data_vars.items()
                                   if da.ndim > 2 and is_time(da.dims[0], TIME_DIMS)))


def _height_name(raws: list, given: Optional[str]) -> str:
    """The name of the model's sea surface height in the files."""
    if given and given.upper() in _NOT_ETA:
        raise ValueError(f"MITgcm reader: mode.var_eta: {given} is the sea level corrected for steric "
                         "change, ice load or air pressure, not the surface that stretches the layers; "
                         "valid: ETAN")
    have = list(dict.fromkeys(v for n in ((given,) if given else _ETA) for r in raws
                              for v in [n if n in r.variables else None if given else find(r, n)] if v))
    if len(have) > 1:
        raise ValueError(f"MITgcm reader: the files hold {' and '.join(have)}; set mode.var_eta")
    if not have:
        raise ValueError(f"MITgcm reader: mesh.moving_layers: rstar needs the sea surface height of the "
                         f"model, {given or 'ETAN'}, on the times of U, in the files of data.ncinput or "
                         f"data.ncinput_scalars, which hold {_fields(raws)}; {', '.join(_NOT_ETA)} cannot "
                         "take its place")
    return have[0]


def _stretch(ds: xr.Dataset, timestep: int, mesh: Mesh) -> np.ndarray:
    """``J = 1 + ETAN / H`` of every cell in one record, 1 on land."""
    eta = cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, ["eta"], False)["eta"]
    return stretch_of_height(eta[:mesh.sides.n_wet], mesh.sides, _HEAD, ds["time"].values[timestep], mesh)


def _scalar(da: xr.DataArray, u: xr.DataArray, v: xr.DataArray, levels: dict) -> xr.Variable:
    """A sampled variable with the dimensions ``(time[, z][, tile], y, x)``; refused unless
    it lies at the cell centres, in U's layers or without levels."""
    layers, own = _level_dim(u), _level_dim(da)
    if own is not None and own != layers and da.shape[1] == 1:
        if "level" in levels and levels["level"][1][0] != 1:
            raise ValueError(f"MITgcm reader: {da.name} holds level {levels['level'][1][0]:g} alone; a "
                             "sampled variable has all layers, or is one of the surface")
        da = da[:, 0]                               # a surface field of mnc
    if da.dims[-1] == u.dims[-1] or da.dims[-2] == v.dims[-2]:
        raise ValueError(f"MITgcm reader: {da.name} {da.dims} lies on the sides or corners of the "
                         "cells; only variables at the cell centres can be sampled")
    own = _level_dim(da)
    if own is not None and own != layers:
        raise ValueError(f"MITgcm reader: {da.name} has the levels {own}, U has "
                         f"{layers or 'none'}; only variables in the layers of U, or without levels, "
                         "can be sampled")
    return with_dims(da, _names(da, "y", "x"))


def _names(da: xr.DataArray, row: str, column: str) -> tuple:
    """The dimensions of ``da`` under the names of the reader."""
    return (("time",) + ("z",) * (_level_dim(da) is not None)
            + ("tile",) * (tile_dim(da.dims) is not None) + (row, column))


def _off_the_interfaces(raw, var, sides: set, zw) -> Optional[str]:
    """Why a variable does not lie at the cell centres on the interfaces of the layers, None where it does;
    ``sides``: the dimensions along which u and v lie between the centres."""
    if var.ndim < 3 or sides & set(map(str, var.dims)):
        return f"{var.dims} does not lie at the cell centres"
    axis = _level_dim(var)

    def depth():
        # xmitgcm counts the levels along k, k_l, k_u, k_p1 and gives their depths beside them
        name = next((n for n in ("Zl", "Zp1", "Z", "Zu", *([] if axis.startswith("k") else [axis]))
                     if n in raw.variables and raw[n].dims == (axis,)), None)
        return None if name is None else np.abs(raw[name].values.astype(np.float64))

    return off_levels(var, axis, depth, zw, named=axis is not None and _FACES.fullmatch(axis) is not None)


def _levels(raws: list, da: xr.DataArray) -> dict:
    """What the file of a variable says about its levels: the depths ``z`` and the
    level numbers ``level`` (from 1) of a diagnostics stream."""
    raw = next(r for r in raws if da.name in r.variables)
    dims = tuple(filter(None, [_level_dim(da)]))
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
        mesh.reader_data = replace(mesh.reader_data,
                                   moving_layers=mesh_cfg.options.get("moving_layers"))
        mesh.rotation_angles = angles
        return mesh

    @staticmethod
    def mesh_layout(mesh) -> str:
        rd = mesh.reader_data
        return rd.layout + (f"; mesh.moving_layers: {rd.moving_layers}" if rd.moving_layers else "")

    @staticmethod
    def check_run(mesh, config) -> None:
        """Refuse the keys of ``mode`` this reader does not act on."""
        mode, rstar = config.mode, mesh.reader_data.moving_layers == "rstar"
        bad = [f"mode.{key}" for key, wrong in (
            ("sigma_layer", mode.sigma_layer not in (None, 0)), ("sigma_mean", mode.sigma_mean),
            ("var_w", mode.var_w), ("var_eta", mode.var_eta and not rstar),
            ("w_positive", mode.w_positive != "auto")) if wrong]
        if bad:
            raise ValueError(f"mesh.type mitgcm does not support {', '.join(bad)}: a 2-D run uses the "
                             "top level, and W comes from the fluxes of U and V; remove the keys"
                             + (" (mode.var_eta is read with mesh.moving_layers: rstar)"
                                if "mode.var_eta" in bad else ""))
        if mode.Fdrift3D and not mesh.reader_data.has_levels:
            raise ValueError("mode.Fdrift3D: hFacC of the grid file has no levels; set "
                             "mode.Fdrift3D: false or give the grid with all levels")

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, scalar_paths=None,
                     scalar_names=None, mesh=None, diffusion=None) -> xr.Dataset:
        """U, V and the sampled scalars of one run, lazily, on U's times.

        Parameters
        ----------
        path, v_path : str or list of str
            Files, stores or globs, in any order; ``v_path`` where V has files of
            its own.
        w_path : None
            Refused: W comes from continuity.
        mode_cfg : ModeConfig, optional
            ``var_u``, ``var_v``, ``var_eta`` and ``sample_vars`` are read.
        scalar_paths : str or list of str, optional
            Files, stores or globs with scalars that ``path`` does not hold
            (``data.ncinput_scalars``), on U's times and the same cells; the files of
            each variable are joined on their own.
        scalar_names : list of str, optional
            With ``scalar_paths``: the scalars to open, in place of ``sample_vars``.
        mesh : Mesh, optional
            The mesh of the run, with ``mesh.moving_layers``.  ``mesh.sides.moving`` is set for this
            dataset, to None unless this is a 3-D run with ``rstar``.  Without it the layers are at
            rest and the transport form is refused.
        diffusion : DiffusionConfig, optional
            ``var_az`` of a 3-D run with the vertical kick is opened too.

        Returns
        -------
        xr.Dataset
            ``u (time[, z], y, xg)``, ``v (time[, z], yg, x)`` and the scalars
            ``(time[, z], y, x)`` under their own names, where the layers move
            ``eta (time, y, x)``, and ``var_az (time, z_az, y, x)``, with several tiles all with the
            dimension ``tile`` before the rows; the attribute
            ``scalar_sources`` names the files of those from ``scalar_paths``
            (:func:`kelp.readers.scalar_sources`).
        """
        if w_path:
            raise ValueError("data.ncinput_w is not used by mesh.type mitgcm: W comes from the fluxes "
                             "of U and V; remove it")
        paths = files(path, "ncinput", _HEAD)
        raws = [open_raw_file(p) for p in paths]
        v_raws = [open_raw_file(p) for p in files(v_path, "ncinput_v", _HEAD)] if v_path else raws
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        u_name = _velocity_name(raws, _U, "var_u", getattr(mode_cfg, "var_u", None))
        v_name = _velocity_name(v_raws, _V, "var_v", getattr(mode_cfg, "var_v", None),
                                "" if v_path else "; where V has files of its own, set data.ncinput_v")
        moving = None if mesh is None else mesh.reader_data.moving_layers
        _refuse_transport_form(u_name, v_name, moving)
        u, v = (join(r, n, _HEAD, TIME_DIMS, three_d) for r, n in ((raws, u_name), (v_raws, v_name)))
        tile = tile_dim(u.dims)
        tiles = u[tile].values if tile is not None and tile in u.coords else None
        _refuse_other_tiles(v, v_name, tile, tiles, u_name)
        if u.ndim - (tile is not None) not in (3, 4) or u.dims[1:-2] != v.dims[1:-2]:
            raise ValueError(f"MITgcm reader: {u_name} {u.dims} and {v_name} {v.dims} must both be "
                             "(time, level, y, x) or (time, y, x) with the same levels")
        refuse_other_times(_HEAD, v_name, v["time"].values, u_name, u["time"].values)
        levels = _levels(raws, u)
        _refuse_other_levels(v, _levels(v_raws, v), u, levels)

        def take(da, found):
            _refuse_other_tiles(da, da.name, tile, tiles, u_name)
            own = _levels(found, da)
            out = _scalar(da, u, v, own)
            if "z" in out.dims:
                _refuse_other_levels(da, own, u, levels)
            return out

        s_paths = files(scalar_paths, "ncinput_scalars", _HEAD) if scalar_paths else []
        s_raws = [open_raw_file(p) for p in s_paths]
        # U and V may have one column or row more
        cells = (() if tile is None else u.shape[-3:-2]) + (u.shape[-2], v.shape[-1])
        sampled, az = getattr(mode_cfg, "sample_vars", None), wanted(mode_cfg, diffusion)
        if az:
            zw = None if mesh is None or mesh.sides.vertical is None else mesh.sides.vertical.zw
            between = {str(u.dims[-1]), str(v.dims[-2])}
            az = AzField(_HEAD, az, raws, s_raws, _AZ, lambda raw, var: _off_the_interfaces(raw, var, between, zw),
                         momentum=_VISCOSITY)
        names, take = with_az(
            az, sampled if scalar_names is None else scalar_names, sampled, take, cells,
            (("tile",) if tile is not None else ()) + ("y", "x"),
            first=lambda da, found: _refuse_other_tiles(da, da.name, tile, tiles, u_name))
        open_all = partial(open_scalars, main=(paths, raws), own=(s_paths, s_raws), u=u, cells=cells,
                           take=take, head=_HEAD, time_dims=TIME_DIMS, three_d=three_d)
        def remedy(name, times, always=False):
            if not always and set(times.tolist()) & set(u["time"].values.tolist()):
                return ""                           # records are missing
            return (f". Where U is a mean and {name} a snapshot, give the mean of the snapshots at both ends "
                    "of each averaging window, with the times of U (docs/mitgcm/ecco_v4r4.md)")

        scalars, sources = open_all(names, remedy=remedy)
        moves = three_d and moving == "rstar"
        if moves:
            name = _height_name(raws + s_raws, getattr(mode_cfg, "var_eta", None))
            found, source = open_all([name], remedy=partial(remedy, always=True))
            eta = found[name]
            if "z" in eta.dims:
                raise ValueError(f"MITgcm reader: {name} has {eta.shape[1]} levels, it is no sea surface "
                                 "height; set mode.var_eta")
            scalars, sources = {**scalars, "eta": eta}, {**sources, **source}
        elif three_d:
            if name := next((v for n in _ETA for r in raws + s_raws for v in [find(r, n)] if v), None):
                print("  moving layers: " + (
                    "mesh.moving_layers is not set, the layers are taken at rest; the "
                    f"files hold {name}: set {_WHICH}" if moving is None else
                    f"mesh.moving_layers is off, so the layers are taken at rest; the files hold {name}"))
        elif not three_d and moving == "rstar" and _times_hfac(u_name):
            print(f"  moving layers: a 2-D run takes {u_name}, {v_name} as they are, J times the speed of the "
                  f"water (J = 1 + {_ETA[0]} / depth)")
        data = {"u": with_dims(u, _names(u, "y", "xg")), "v": with_dims(v, _names(v, "yg", "x")),
                **scalars}

        holders = [r for r in raws if u_name in r.variables]
        coords = {"time": u["time"].variable, **levels}
        if tiles is not None:
            coords["tile"] = "tile", tiles
        coords.update({new: (new, da[old].values) for new, da, old in (
            ("xg", u, u.dims[-1]), ("yg", v, v.dims[-2])) if old in da.coords})
        t, step = u["time"].values, find(holders[0], "iter")
        if (t.size > 1 and np.issubdtype(t.dtype, np.number) and step is not None
                and holders[0][step].dims == holders[0][u_name].dims[:1]
                and np.array_equal(join(holders, step, _HEAD, TIME_DIMS).values, t)):
            warnings.warn("MITgcm reader: the time is the iteration number, not seconds; open the run "
                          "with delta_t (xmitgcm) and write the files again", RuntimeWarning,
                          stacklevel=2)
        out = xr.Dataset(data, coords=coords)
        for role, name in (("u", u_name), ("v", v_name)):
            out[role].attrs["name_in_files"] = name
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in
                               {id(r): r for r in raws + v_raws + s_raws}.values()])
        if mesh is not None:
            mesh.sides = replace(mesh.sides, moving=None)       # of a dataset opened before
            if moves:
                n = out.sizes["time"]
                of_sides = (("files", f"of the files ({u_name}, {v_name})") if _times_hfac(u_name)
                            else ("column", "column rule, area mean of eta"))
                layers = layers_that_move([_stretch(out, k, mesh) for k in uneven_records(n)], n, *of_sides)
                mesh.sides = replace(mesh.sides, moving=replace(layers, in_scalar_files=bool(source)))
        return out

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of
        ``data.ncinput_scalars``, in the order of their times, with openers that name
        the time dimension ``time`` and keep the bounds of the time.  ``"u"``, the run's
        velocity, goes by ``mode.var_u``, else by the names that U has in the files."""
        def opener(path, name):
            return decode_with_bounds(open_raw_file(path), name, _HEAD, TIME_DIMS)

        if var != "u" or config.mode.var_u:
            var = config.mode.var_u if var == "u" else var
            groups = [lambda raw: var if var in raw.variables else None]
        else:
            groups = [lambda raw: find(raw, *_U), lambda raw: find(raw, _U[0] + "MASS")]
        for key in ("ncinput", "ncinput_scalars"):
            spec = getattr(config.data, key, "")
            for name_in in groups if spec else ():
                found = []
                for path in files(spec, key, _HEAD):
                    with open_raw_file(path) as raw:
                        if (name := name_in(raw)) is not None:
                            found.append((decode(raw, name, _HEAD, TIME_DIMS)["time"].values[0], path, name))
                if found:
                    return [(path, partial(opener, path, name))
                            for _, path, name in sorted(found, key=lambda f: f[0])]
        return []

    @classmethod
    def open_stream(cls, spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        ds = super().open_stream(spec, mesh, mode_cfg, vector_roles=vector_roles)
        rd = mesh.reader_data
        for n in ds.data_vars:
            _refuse_other_tiles(ds[n], str(n), rd.tile, rd.tiles, "the grid",
                                f"data.aux_streams.{spec.name}")
        return ds

    @staticmethod
    def _open_stream_file(path) -> xr.Dataset:
        raw = xr.open_dataset(path, engine=_detect_engine(path), decode_times=False)
        dim = next((d for d in raw.dims if is_time(d, TIME_DIMS)), "time")
        for n in [n for n in raw.data_vars if raw[n].dims[:1] == (dim,) and tile_dim(raw[n].dims)]:
            raw[n] = tiles_first(raw[n], single=(dim,))
        return raw if dim == "time" else raw.rename({dim: "time"})

    @staticmethod
    def _stream_shapes(mesh, role) -> list:
        if not isinstance(mesh.reader_data, ReaderData):
            return []
        if mesh.reader_data.tile is not None:
            return [mesh.reader_data.shape]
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
        ny, nx = rd.shape[-2:]
        _refuse_other_tiles(ds["u"], "U", rd.tile, rd.tiles, "the grid")
        for name in ("u", "v") if rd.tile is not None else ():
            if ds[name].shape[-3:] != rd.shape:
                has, want = (" x ".join(map(str, n)) for n in (ds[name].shape[-3:], rd.shape))
                raise ValueError(f"MITgcm reader: {name.upper()} has {has} points, the grid {want} cells: "
                                 "files of another grid, or with the sides at the joints twice")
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

    check_var_az = staticmethod(check_az)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False) -> VelocityField:
        """One record.  ``keep_gaps``: U and V are ice speeds; an open side without a number
        stays NaN, and speeds that are not on the U and V points are refused.  Where the layers
        move, the speeds are times the thickness of the side now over that at rest, so that they
        carry the transport of the model through the sides at rest."""
        rd, three_d = mesh.reader_data, bool(getattr(mode_cfg, "Fdrift3D", False))
        closed = (np.arange(ds.sizes["z"])[:, None] >= rd.side_levels if three_d
                  else rd.side_levels == 0)
        out = side_speeds(ds, timestep, rd.used[:rd.n_u], rd.used[rd.n_u:] - int(np.prod(rd.shape)),
                          rd.shape[-2:], closed, head=_HEAD, three_d=three_d,
                          dtype=np.float32 if velocity_float32 else np.float64,
                          names=velocity_names(mode_cfg), keep_gaps=keep_gaps)
        in_transport_form, stretch = _times_hfac(ds["u"].attrs.get("name_in_files", "")), None
        if in_transport_form:
            low = rd.side_levels - 1                # only the lowest open level is partly open
            s = np.flatnonzero(low >= 0 if three_d else low == 0)
            out[(low[s], s) if three_d else s] /= rd.side_open[s]
        if three_d and mesh.sides.moving is not None:
            stretch = _stretch(ds, timestep, mesh)
            if not in_transport_form:
                out *= side_stretch(stretch, mesh.sides, "column")
        return VelocityField(
            u=out, v=np.empty(0, out.dtype), eta=np.zeros(mesh.n_nodes), uv_layout="side",
            w=vertical_velocity(out, mesh.sides, mode_cfg) if three_d else None, stretch=stretch,
            az=record_az(ds, timestep, mesh, mode_cfg, diffusion),
            scalars=(MitgcmReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land and below the floor."""
        return cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, varnames,
                            bool(getattr(mode_cfg, "Fdrift3D", False)))
