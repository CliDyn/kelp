"""MOM6 reader (``mesh.type: mom6``): NetCDF output on levels in metres (``z_l``) with the static
file of the run, 2-D and 3-D, on regional and global grids.

A 3-D run takes the transports of the model through the cell sides, ``umo`` and ``vmo``; they hold
the eddy transports too.  The vertical velocity comes from their continuity: the model writes none.
Velocities stay on the cell sides (``uv_layout="side"``).  The sea ice model SIS2 writes its speeds
there too (``UI``, ``VI``) or at the cell centres (``siu``, ``siv``), along the axes of the grid.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import replace
from functools import partial
from typing import Optional, Tuple

import numpy as np
import xarray as xr

from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import register, set_meshpath
from .._az import AzField, check_az, off_levels, record_az, wanted, with_az
from .._records import (cell_scalars, decode, decode_with_bounds, files, held, join, open_scalars,
                        open_stream_file, side_speeds, uneven_records, with_dims)
from .._sides import (SideStreams, gather, ice_from_centres, layers_that_move, refuse_other_times,
                      stretch_of_height, velocity_names, vertical_velocity)
from ._cmip6 import open_file, own_names
from ._grid import (CENTRE, FACES, HEAD, ON_U, ON_V, ReaderData, build_mesh, level_axis, lies, load_grid,
                    refuse_below_the_surface)

TIME_DIMS = ("time",)
#: u and v under the names of the model, the first pair in the files is taken: of a 3-D run (transports
#: before speeds) and of a 2-D run
PAIRS_3D = (("umo", "vmo"), ("uh", "vh"), ("uo", "vo"), ("u", "v"))
PAIRS_2D = (("ssu", "ssv"), ("uos", "vos"), ("uo", "vo"), ("u", "v"))
#: the diffusivities of heat, salt and tracers, under the names of the model and of CMIP6
_AZ = ("Kd_interface", "Kd_heat", "Kd_salt", "difvho", "difvso")
#: parts of the transports, and transports added up over time
_PARTS = re.compile(r"[uv]h(ml|gm|tr|_|bt)\w*", re.IGNORECASE)
#: ``u.attrs["kind"]`` by the units in the files
_KINDS = {"kg s-1": "mass", "kg/s": "mass", "m3 s-1": "volume", "m3/s": "volume", "m s-1": "speed", "m/s": "speed"}


def _names(raws: list, v_raws: list, mode_cfg, three_d: bool) -> Tuple[str, str]:
    """The names of u and v in the files: the configured ones, else the first pair of the model."""
    given = [getattr(mode_cfg, f"var_{c}", None) for c in "uv"]
    if any(given) and not all(given):
        raise ValueError(f"{HEAD}: set mode.var_u and mode.var_v together, or neither")
    pairs = (tuple(given),) if all(given) else PAIRS_3D if three_d else PAIRS_2D
    for u, v in pairs:
        if any(u in r.variables for r in raws) and any(v in r.variables for r in v_raws):
            return u, v
    hint = "" if v_raws is not raws else "; where v has files of its own, name them in data.ncinput too"
    raise ValueError(f"{HEAD}: {' or '.join(f'{u} and {v}' for u, v in pairs)} are not in the files, which hold "
                     f"{held([*raws, *v_raws], lambda x: x.ndim > 2 and not lies(x.dims, CENTRE))}{hint}")


def _kind(da: xr.DataArray, three_d: bool) -> str:
    units = re.sub(r"[ .*]+", " ", str(da.attrs.get("units", "")).replace("^", "")).strip()
    kind = _KINDS.get(units)
    if kind is None or _PARTS.fullmatch(da.name):
        what = f"has the units {units!r}" if kind is None else "is a part of the transport, or one added up over time"
        raise ValueError(f"{HEAD}: {da.name} {what}; the reader takes the transports umo, vmo (kg s-1) or the "
                         "speeds uo, vo (m s-1) of the model")
    if kind != "speed" and not three_d:
        raise ValueError(f"{HEAD}: {da.name} is a transport; a 2-D run takes the speeds at the surface: ssu and "
                         "ssv, or uo and vo")
    return kind


def _not_on_sides(name: str, dims) -> ValueError:
    return ValueError(f"{HEAD}: {name} {tuple(dims)} does not lie on the cell sides, (yh, xq) for u and (yq, xh) "
                      "for v: speeds turned to the east and north or brought to the cell centres are not "
                      "read, nor files with fewer points (_d2)")


def _at_centres(ds: xr.Dataset) -> bool:
    """Whether u and v lie at the cell centres, as the sea ice model may write them."""
    return all(ds[c].dims[-2:] == ("y", "x") or lies(ds[c].dims, CENTRE) for c in "uv")


def _on_sides(raws: list, name: str, place, three_d: bool) -> xr.DataArray:
    """u or v of the files.  In a 2-D run it may lie at the cell centres: the speeds of the sea ice, which
    :meth:`Mom6Reader.prepare` tells from those of the water."""
    da = join(raws, name, HEAD, TIME_DIMS, three_d)
    if da.ndim not in (3, 4) or not (lies(da.dims, place) or da.ndim == 3 and not three_d
                                     and lies(da.dims, CENTRE)):
        raise _not_on_sides(name, da.dims)
    if three_d and da.ndim != 4:
        raise ValueError(f"{HEAD}: {name} {da.dims} has no levels; a 3-D run needs them")
    if da.ndim == 4 and not three_d:
        refuse_below_the_surface(raws, da)
    return da


def _scalar(da: xr.DataArray, raws: list, levels: Optional[str], three_d: bool) -> xr.Variable:
    """A sampled variable ``(time[, z], y, x)``; refused unless it lies at the cell centres."""
    if da.ndim not in (3, 4) or not lies(da.dims, CENTRE):
        raise ValueError(f"{HEAD}: {da.name} {da.dims} does not lie at the cell centres (yh, xh); only "
                         "variables there can be sampled")
    if da.ndim == 4 and str(da.dims[1]) != (levels or str(da.dims[1])):
        raise ValueError(f"{HEAD}: {da.name} lies on {da.dims[1]} and the velocity on {levels}: a sampled "
                         "variable has the levels of the velocity, or none")
    if da.ndim == 4 and not three_d:
        refuse_below_the_surface(raws, da)
        da = da[:, 0]
    return with_dims(da, ("time", "z", "y", "x")[:da.ndim - 2] + ("y", "x"))


def _off_the_interfaces(raw, var, zw) -> Optional[str]:
    """Why a variable does not lie at the cell centres on the interfaces of the levels in metres, None where
    it does."""
    if var.ndim < 3 or not lies(var.dims, CENTRE):
        return f"{var.dims} does not lie at the cell centres (yh, xh)"
    axis = str(var.dims[1]) if var.ndim == 4 else None
    if axis in ("zi", "zl") or axis is not None and axis.endswith("_i") and not FACES.fullmatch(axis):
        return (f"lies on {axis}, the layers of the model itself or of another coordinate, not on the levels in "
                "metres (z_i, module ocean_model_z of the diag_table)")
    return off_levels(var, axis, lambda: raw[axis].values if axis in raw.variables else None, zw,
                      named=axis is not None and FACES.fullmatch(axis) is not None)


def _surface_height(raws: list, given: Optional[str], u: xr.DataArray) -> Optional[xr.Variable]:
    """The sea surface height ``(time, y, x)`` on the times of u; None where the files have none."""
    name = given or "ssh"
    if name == "zos":
        raise ValueError(f"{HEAD}: mode.var_eta: zos is the sea surface height without its mean over the area, "
                         "which the thickness of the layers needs; take ssh")
    if not any(name in r.variables for r in raws):
        if given:
            raise ValueError(f"{HEAD}: mode.var_eta: {given} is not in the files, which hold {held(raws)}")
        return None
    da = join(raws, name, HEAD, TIME_DIMS)
    if da.ndim != 3 or not lies(da.dims, CENTRE):
        raise ValueError(f"{HEAD}: {name} {da.dims} is no sea surface height at the cell centres")
    refuse_other_times(HEAD, name, da["time"].values, u.name, u["time"].values)
    return with_dims(da, ("time", "y", "x"))


def _stretch(ds: xr.Dataset, timestep: int, mesh: Mesh) -> np.ndarray:
    """``J = 1 + ssh / H`` of every cell in one record, 1 on land."""
    eta = ds["eta"].isel(time=timestep).values.reshape(-1)[mesh.reader_data.cells[:mesh.sides.n_wet]]
    return stretch_of_height(eta, mesh.sides, HEAD, ds["time"].values[timestep], mesh)


def _raw_sides(ds: xr.Dataset, timestep: int, rd, u: str = "u", v: str = "v") -> np.ndarray:
    """One record of all levels on the sides, ``(K, S)`` float64 as the files hold it, 0 for no number."""
    parts = [gather(ds[n].isel(time=timestep).values.reshape(ds.sizes["z"], -1), ids)
             for n, ids in ((u, rd.u_ids), (v, rd.v_ids))]
    out = np.concatenate(parts, axis=1).astype(np.float64)
    given = np.isfinite(out)
    wet, empty = rd.side_levels > 0, ~given.any(axis=0)
    out[~given] = 0.0
    for bad, what in ((wet & empty, "have no number at any level at {} open sides"),
                      (~wet & (out != 0).any(axis=0), "cross {} sides of land")):
        if bad.any():
            raise ValueError(f"{HEAD}: {ds[u].attrs['name_in_files']}, {ds[v].attrs['name_in_files']} "
                             f"{what.format(int(bad.sum()))} in the record of {ds['time'].values[timestep]}: a "
                             "static file of another run or region?")
    return out


class _ModelSides:
    """How thick the levels are, at rest, on the sides of the model and on those of the mesh.

    The model brings its transports to levels that are on a side as thick as the mean of the two cells
    (``MOM_diag_remap.F90``); a side of the mesh ends at the higher floor of the two.
    """

    def __init__(self, mesh: Mesh):
        sides, rd = mesh.sides, mesh.reader_data
        a, b = sides.side_cells.T
        self.a, self.b = a, np.where(b < 0, a, b)
        self.depth_a, self.depth_b = rd.depth[self.a], rd.depth[self.b]
        self.zw, self.levels, self.vertical = sides.vertical.zw, rd.side_levels, sides.vertical
        self.K = self.zw.size - 1

    def model(self, k: int, stretch: Optional[np.ndarray] = None) -> np.ndarray:
        """In the model (m); with the ``stretch`` of the cells now, else at rest."""
        a, b = (np.clip(d - self.zw[k], 0.0, self.zw[k + 1] - self.zw[k]) for d in (self.depth_a, self.depth_b))
        return 0.5 * (a + b) if stretch is None else 0.5 * (stretch[self.a] * a + stretch[self.b] * b)

    def mesh(self, k: int) -> np.ndarray:
        """Of the mesh (m), 0 below its floor and on land."""
        return np.where(k < self.levels, self.vertical.side_thickness(k), 0.0)


def bring_above_the_floor(flow: np.ndarray, sides: _ModelSides) -> Tuple[np.ndarray, np.ndarray]:
    """The transports of the model on the sides of the mesh.

    Of a level that is thinner in the mesh than in the model its share stays.  The rest passes just
    above the floor of the side, evenly over a layer as thick as the water it came from: the transport
    of the column is that of the model, and no thin layer gets a speed the model does not know.

    Parameters
    ----------
    flow : np.ndarray, (K, S)
        Transports (m3/s) on the levels of the model; changed in place.
    sides : _ModelSides

    Returns
    -------
    flow : np.ndarray, (K, S)
    moved : np.ndarray, (S,)
        What was brought up (m3/s).
    """
    S = flow.shape[1]
    moved, missing, floor = np.zeros((3, S))
    lowest = np.zeros(S)
    for k in range(sides.K):
        there, here = sides.model(k), sides.mesh(k)
        kept = flow[k] * np.divide(here, there, out=np.zeros(S), where=there > 0)
        moved += flow[k] - kept
        flow[k] = kept
        missing += there - here
        floor += here
        np.copyto(lowest, here, where=here > 0)
    layer = np.minimum(np.maximum(missing, lowest), floor)
    for k in range(sides.K):
        # the part of this level in the layer above the floor
        inside = np.minimum(sides.zw[k + 1], floor) - np.maximum(sides.zw[k], floor - layer)
        flow[k] += moved * np.divide(np.maximum(inside, 0.0), layer, out=np.zeros(S), where=layer > 0)
    return flow, moved


def _transports(ds, timestep: int, mesh: Mesh, sides: _ModelSides, stretch, kind: str, u="u", v="v") -> np.ndarray:
    """The volume transports (m3/s) through the sides on the levels of the model, ``(K, S)``."""
    flow = _raw_sides(ds, timestep, mesh.reader_data, u, v)
    if kind == "mass":
        flow /= mesh.reader_data.rho0
    elif kind == "speed":
        for k in range(sides.K):
            flow[k] *= mesh.sides.side_width * sides.model(k, stretch)
    return flow


@register("mom6")
class Mom6Reader(SideStreams):
    """Reader for the output of one MOM6 run."""
    ICE_AT_CENTRES = True

    @staticmethod
    def load_mesh(mesh_cfg, mode_cfg=None, data_cfg=None) -> Mesh:
        if mesh_cfg.crop_bbox is not None:
            raise ValueError("mesh.crop_bbox is not supported by mesh.type mom6; cut the files")
        from ...core.rotation import euler_matrix, rotate_lonlat
        from ..fesom2 import _resolve_rotation_angles
        path = set_meshpath(mesh_cfg, holds="the grid: the static file of the run (ocean_static.nc)")
        rho0 = mesh_cfg.options.get("rho0")
        if rho0 is not None and not (isinstance(rho0, (int, float)) and 900.0 < rho0 < 1100.0):
            raise ValueError(f"mesh.rho0 must be a density of sea water in kg m-3, got {rho0!r}")
        zw = None
        if getattr(mode_cfg, "Fdrift3D", False):
            if not getattr(data_cfg, "ncinput", None):
                raise ValueError(f"{HEAD}: a 3-D mesh needs data.ncinput, which holds the levels")
            raws = [open_file(p) for p in files(data_cfg.ncinput, "ncinput", HEAD)]
            v_spec = getattr(data_cfg, "ncinput_v", None)
            v_raws = [open_file(p) for p in files(v_spec, "ncinput_v", HEAD)] if v_spec else raws
            try:
                name, _ = _names(raws, v_raws, mode_cfg, True)
                if len(next(r for r in raws if name in r.variables)[name].dims) != 4:
                    raise ValueError(f"{HEAD}: {name} has no levels; a 3-D run needs them")
                zw = level_axis(raws, name)
            finally:
                for r in {id(r): r for r in (*raws, *v_raws)}.values():
                    r.close()
        angles = _resolve_rotation_angles(mesh_cfg)
        mesh = build_mesh(
            load_grid(path, zw), "mom6", r_earth=mesh_cfg.r_earth, rho0=rho0,
            # points only: the speeds are normal to the sides in any frame
            rotate=None if angles is None else lambda lon, lat: rotate_lonlat(lon, lat, euler_matrix(*angles)))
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
            ("var_w", mode.var_w), ("w_positive", mode.w_positive != "auto")) if wrong]
        if bad:
            raise ValueError(f"mesh.type mom6 does not support {', '.join(bad)}: a 2-D run uses the top level, "
                             "and W comes from the transports through the sides; remove the keys")

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, scalar_paths=None, scalar_names=None,
                     mesh=None, diffusion=None) -> xr.Dataset:
        """u, v and the sampled scalars of one run, lazily, on the times of u.

        Parameters
        ----------
        path, v_path : str or list of str
            Files or globs, in any order: each variable may have files of its own.  ``v_path`` is needed
            only where v shall not be looked for in ``path``.
        w_path : None
            Refused: W comes from continuity.
        mode_cfg : ModeConfig, optional
            ``var_u``, ``var_v``, ``var_eta`` and ``sample_vars`` are read.
        scalar_paths : str or list of str, optional
            Files or globs with scalars that ``path`` does not hold (``data.ncinput_scalars``).
        scalar_names : list of str, optional
            With ``scalar_paths``: the scalars to open, in place of ``sample_vars``.
        mesh : Mesh, optional
            The mesh of the run; in 3-D ``mesh.sides.moving`` is set for this dataset.
        diffusion : DiffusionConfig, optional
            ``var_az`` of a 3-D run with the vertical kick is opened too.

        Returns
        -------
        xr.Dataset
            ``u (time[, z], y, xq)``, ``v (time[, z], yq, x)`` as the files hold them, ``attrs["kind"]`` =
            ``mass`` (kg/s), ``volume`` (m3/s) or ``speed`` (m/s); the scalars ``(time[, z], y, x)`` under
            their own names, ``var_az (time, z_az, y, x)``; in 3-D ``eta (time, y, x)`` where the files have
            it and, beside transports, the speeds ``u_speed``, ``v_speed``.
        """
        if w_path:
            raise ValueError("data.ncinput_w is not used by mesh.type mom6: W comes from the transports "
                             "through the sides; remove it")
        paths = files(path, "ncinput", HEAD)
        raws = [open_file(p) for p in paths]
        v_raws = [open_file(p) for p in files(v_path, "ncinput_v", HEAD)] if v_path else raws
        s_paths = files(scalar_paths, "ncinput_scalars", HEAD) if scalar_paths else []
        s_raws = [open_file(p) for p in s_paths]
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        u_name, v_name = _names(raws, v_raws, mode_cfg, three_d)

        def pair(u_name, v_name):
            u, v = _on_sides(raws, u_name, ON_U, three_d), _on_sides(v_raws, v_name, ON_V, three_d)
            refuse_other_times(HEAD, v_name, v["time"].values, u_name, u["time"].values)
            if u.dims[1:-2] != v.dims[1:-2] or u.shape[1:-2] != v.shape[1:-2]:
                raise ValueError(f"{HEAD}: {u_name} {u.dims} and {v_name} {v.dims} have not the same levels")
            return u, v

        u, v = pair(u_name, v_name)
        kinds = _kind(u, three_d), _kind(v, three_d)
        if kinds[0] != kinds[1]:
            raise ValueError(f"{HEAD}: {u_name} is a {kinds[0]} and {v_name} a {kinds[1]}; both must be the same")
        centres = [lies(da.dims, CENTRE) for da in (u, v)]
        if centres[0] != centres[1]:
            raise _not_on_sides(*((u_name, u.dims) if centres[0] else (v_name, v.dims)))
        cells, levels = (u.shape[-2], v.shape[-1]), str(u.dims[1]) if u.ndim == 4 else None
        sampled, az = getattr(mode_cfg, "sample_vars", None), wanted(mode_cfg, diffusion)
        if az:
            zw = None if mesh is None or mesh.sides.vertical is None else mesh.sides.vertical.zw
            az = AzField(HEAD, az, raws, s_raws, _AZ, lambda raw, var: _off_the_interfaces(raw, var, zw))
        names, take = with_az(az, sampled if scalar_names is None else scalar_names, sampled,
                              lambda da, found: _scalar(da, found, levels, three_d), cells, ("y", "x"))
        scalars, sources = open_scalars(
            names, (paths, raws), (s_paths, s_raws), u, cells, take,
            head=HEAD, time_dims=TIME_DIMS, three_d=three_d)

        z = ("z",) if three_d else ()

        def taken(da, dims):
            return with_dims(da if three_d or da.ndim == 3 else da[:, 0], ("time", *z, *dims))

        data = {"u": taken(u, ("y", "x" if centres[0] else "xq")),
                "v": taken(v, ("y" if centres[1] else "yq", "x")), **scalars}
        eta = _surface_height(raws, getattr(mode_cfg, "var_eta", None), u) if three_d else None
        if eta is not None:
            data["eta"] = eta
        if three_d and kinds[0] != "speed" and all(any(n in r.variables for r in rs) for n, rs in
                                                   (("uo", raws), ("vo", v_raws))):
            su, sv = pair("uo", "vo")
            if su.dims == u.dims and su.shape == u.shape and su["time"].equals(u["time"]):
                data.update(u_speed=taken(su, ("y", "xq")), v_speed=taken(sv, ("yq", "x")))
        out = xr.Dataset(data, coords={"time": u["time"].variable})
        for role, name in (("u", u_name), ("v", v_name), ("u_speed", "uo"), ("v_speed", "vo")):
            if role in out:
                out[role].attrs["name_in_files"] = name
        out["u"].attrs["kind"] = out["v"].attrs["kind"] = kinds[0]
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in {id(r): r for r in (*raws, *v_raws, *s_raws)}.values()])
        if mesh is not None:
            Mom6Reader._refuse_other_grid(u, v, mesh)
            moving, n = None, out.sizes["time"]
            if three_d and eta is None:
                warnings.warn(f"{HEAD}: the layers of the model move with the sea surface, but the files hold no "
                              "ssh: the layers are taken at rest, and the speeds are off by about ssh over the "
                              "depth; add the files of ssh to data.ncinput", RuntimeWarning, stacklevel=2)
            elif three_d:
                moving = layers_that_move([_stretch(out, k, mesh) for k in uneven_records(n)], n, "files",
                                          "not needed, the files hold transports" if kinds[0] != "speed"
                                          else "plain mean of the two cells in each level")
            mesh.sides = replace(mesh.sides, moving=moving)
        return out

    @staticmethod
    def _refuse_other_grid(u, v, mesh) -> None:
        """The records must be those of the grid of ``mesh.meshpath``."""
        rd = mesh.reader_data
        got = (u.shape[-2], v.shape[-1]), (v.shape[-2], u.shape[-1])
        if got != (rd.shape, rd.shape if lies(u.dims, CENTRE) else rd.shape_q):
            raise ValueError(f"{HEAD}: the velocities have {got[0]} cells and {got[1]} corners, mesh.meshpath "
                             f"{rd.shape} and {rd.shape_q}: cut the static file and the output alike")
        for da in (u, v):
            Mom6Reader._refuse_other_axes(da, rd)

    @staticmethod
    def _refuse_other_axes(da, rd) -> None:
        for dim in map(str, da.dims[-2:]):
            # the sea ice model calls its axes T and B
            want = rd.axes.get(dim.replace("T", "h").replace("B", "q"))
            if want is not None and dim in da.coords and not np.allclose(da[dim].values, want, atol=1e-4):
                raise ValueError(f"{HEAD}: the axis {dim} of {da.name} runs from {da[dim].values[0]:g} to "
                                 f"{da[dim].values[-1]:g}, that of mesh.meshpath from {want[0]:g} to "
                                 f"{want[-1]:g}: files of another region")

    @staticmethod
    def _open_stream_file(path) -> xr.Dataset:
        return own_names(open_stream_file(path, TIME_DIMS))

    @staticmethod
    def _stream_shapes(mesh, role) -> list:
        rd = mesh.reader_data
        if not isinstance(rd, ReaderData):
            return []
        (ny, nx), (nyq, nxq) = rd.shape, rd.shape_q
        return [(ny, nx), *{"u": [(ny, nxq)], "v": [(nyq, nx)]}.get(role, [])]

    @classmethod
    def open_stream(cls, spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """:meth:`~kelp.readers._sides.SideStreams.open_stream`; refuses files of another region."""
        ds = super().open_stream(spec, mesh, mode_cfg, vector_roles=vector_roles)
        for name in ds.data_vars:
            try:
                cls._refuse_other_axes(ds[name], mesh.reader_data)
            except ValueError as exc:
                raise ValueError(f"{spec.prefix}{exc}") from None
        return ds

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of ``data.ncinput_scalars``,
        in the order of their times, with openers that keep the bounds of the time.  ``"u"`` is the velocity
        of the run, under the name it is read by."""
        def opener(path, name):
            return decode_with_bounds(open_file(path), name, HEAD, TIME_DIMS)

        for key in ("ncinput", "ncinput_scalars"):
            spec = getattr(config.data, key, "")
            if not spec:
                continue
            paths = files(spec, key, HEAD)
            raws, name = [open_file(p) for p in paths], var
            if var == "u" and key == "ncinput":
                v_spec = getattr(config.data, "ncinput_v", None)
                v_raws = [open_file(p) for p in files(v_spec, "ncinput_v", HEAD)] if v_spec else raws
                name, _ = _names(raws, v_raws, config.mode, bool(config.mode.Fdrift3D))
                for r in v_raws if v_spec else ():
                    r.close()
            found = sorted(((decode(r, name, HEAD, TIME_DIMS)["time"].values[0], p)
                            for p, r in zip(paths, raws) if name in r.variables), key=lambda f: f[0])
            for r in raws:
                r.close()
            if found:
                return [(p, partial(opener, p, name)) for _, p in found]
        return []

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        return "side"

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None, keep_gaps=False) -> None:
        """Refuse mass transports without a density; read the first record, say how much of the transport
        was brought above the floors, and compare the density with the speeds of the files."""
        rd, kind = mesh.reader_data, ds["u"].attrs.get("kind")
        if _at_centres(ds) and not keep_gaps:
            raise _not_on_sides(ds["u"].attrs["name_in_files"], ("yh", "xh"))
        if kind == "mass" and rd.rho0 is None:
            raise ValueError(f"{HEAD}: {ds['u'].attrs['name_in_files']} is a mass transport (kg s-1), and the "
                             "reference density of the run is not in the static file: set mesh.rho0. It is RHO_0 "
                             "in MOM_parameter_doc.all of the run, 1035.0 unless the run changed it")
        Mom6Reader.read_velocities(ds, 0, mesh, mode_cfg, keep_gaps=keep_gaps)
        if not bool(getattr(mode_cfg, "Fdrift3D", False)):
            return
        sides = _ModelSides(mesh)
        stretch = _stretch(ds, 0, mesh) if mesh.sides.moving is not None else np.ones(mesh.n_elements)
        flow = _transports(ds, 0, mesh, sides, stretch, kind)
        column, total = flow.sum(axis=0), np.abs(flow).sum()
        if "u_speed" in ds:
            own = _transports(ds, 0, mesh, sides, stretch, "speed", "u_speed", "v_speed").sum(axis=0)
            flows = np.abs(own) > 0
            strong = flows & (np.abs(own) >= np.median(np.abs(own[flows]))) if flows.any() else flows
            ratio = float(np.median(column[strong] / own[strong])) if flows.any() else 1.0
            if abs(ratio - 1.0) > 0.02:
                said = f"mesh.rho0 {rd.rho0:g}" if kind == "mass" else "the transports"
                warnings.warn(f"{HEAD}: the transports are {ratio:.3f} times the speeds uo, vo of the files times "
                              f"width and thickness (median of the columns): check {said}", RuntimeWarning,
                              stacklevel=2)
        _, moved = bring_above_the_floor(flow, sides)
        print(f"  transports: {ds['u'].attrs['name_in_files']}, {ds['v'].attrs['name_in_files']}"
              f"{f' / {rd.rho0:g} kg m-3' if kind == 'mass' else ''}; {100.0 * np.abs(moved).sum() / (total or 1.0):.2f} % "
              "brought above the higher floor of the sides (first record)")
        if kind == "speed":
            warnings.warn(f"{HEAD}: the run takes the speeds {ds['u'].attrs['name_in_files']}, "
                          f"{ds['v'].attrs['name_in_files']}: the eddy transports of the model are not in them; with "
                          "umo and vmo in data.ncinput they are", RuntimeWarning, stacklevel=2)

    check_var_az = staticmethod(check_az)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False, cover=None) -> VelocityField:
        """One record.  The speeds of a 3-D run are the transports of the model over the sides at rest.

        ``keep_gaps``: the speeds are those of the sea ice, on the sides, where those without a number stay
        so, or at the cell centres, from which a side takes them from its cells with ice alone: those with a
        number where the concentration ``cover`` (:class:`~kelp.readers._sides.IceCover`) reaches its floor.
        """
        three_d, dtype = bool(getattr(mode_cfg, "Fdrift3D", False)), np.float32 if velocity_float32 else np.float64
        rd, stretch = mesh.reader_data, None
        if three_d:
            sides = _ModelSides(mesh)
            if mesh.sides.moving is not None:
                stretch = _stretch(ds, timestep, mesh)
            flow = _transports(ds, timestep, mesh, sides,
                               np.ones(mesh.n_elements) if stretch is None else stretch, ds["u"].attrs["kind"])
            u, _ = bring_above_the_floor(flow, sides)
            for k in range(sides.K):
                face = mesh.sides.side_width * sides.mesh(k)
                u[k] = np.divide(u[k], face, out=np.zeros(face.size), where=face > 0)
            u = u.astype(dtype, copy=False)
        elif keep_gaps and _at_centres(ds):
            u = ice_from_centres(ds, timestep, mesh, rd.cells, rd.u_ids.size, rd.side_levels == 0, cover, dtype)
        else:
            for c, own, place, name in zip("uv", (("y", "xq"), ("yq", "x")), (ON_U, ON_V), velocity_names(mode_cfg)):
                if not (ds[c].dims[-2:] == own or lies(ds[c].dims, place)):
                    raise _not_on_sides(name, ds[c].dims[-2:])
            u = side_speeds(ds, timestep, rd.u_ids, rd.v_ids, None, rd.side_levels == 0, head=HEAD, three_d=False,
                            dtype=dtype, names=velocity_names(mode_cfg), keep_gaps=keep_gaps)
        return VelocityField(
            u=u, v=np.empty(0, u.dtype), eta=np.zeros(mesh.n_nodes), uv_layout="side",
            w=vertical_velocity(u, mesh.sides, mode_cfg) if three_d else None, stretch=stretch,
            az=record_az(ds, timestep, mesh, mode_cfg, diffusion),
            scalars=(Mom6Reader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land and below the floor."""
        return cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, varnames,
                            bool(getattr(mode_cfg, "Fdrift3D", False)))
