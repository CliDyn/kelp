"""ICON-O reader (``mesh.type: icon``): NetCDF output on the triangles of the model, 2-D and 3-D.

The speeds at the centres of the triangles become transports through their edges, the way the model
does it (:class:`~kelp.readers.icon._grid.Transfer`); the vertical velocity comes from the continuity
of these.  Velocities lie on the cell sides (``uv_layout="side"``).
"""
from __future__ import annotations

import json
import re
from dataclasses import replace
from functools import partial
from typing import Optional, Tuple

import cftime
import numpy as np
import xarray as xr

from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import register, set_meshpath
from .._az import AzField, check_az, off_levels, record_az, wanted, with_az
from .._records import (cell_scalars, decode, decode_with_bounds, files, held, join, open_raw_file, open_scalars,
                        uneven_records, with_dims)
from .._sides import SideStreams, refuse_other_times, vertical_velocity
from ._grid import HEAD, ReaderData, build_mesh, cell_centres, interfaces, load_triangles

TIME_DIMS = ("time",)
#: u and v at the cell centres: of the model, of CMIP6
PAIRS = (("u", "v"), ("uo", "vo"))
#: the diffusivities of heat and salt, of the model and of CMIP6
_AZ = ("A_tracer_v_to", "A_tracer_v_so", "difvho", "difvso")


def _open(path) -> xr.Dataset:
    """One file as it is, but with times that count from a date.

    In its usual mode the model writes a date as a number, 20100116.5 for noon on the 16th of January
    2010 (units ``day as %Y%m%d.%f``).
    """
    ds = open_raw_file(path)
    if "time" not in ds.variables:
        return ds
    attrs = ds["time"].attrs
    units = str(attrs.get("units", ""))
    if " as %" not in units:
        return ds
    if units != "day as %Y%m%d.%f":
        ds.close()
        raise ValueError(f"{HEAD}: the time of {path} has the units {units!r}; valid: a time since a date, or "
                         "'day as %Y%m%d.%f'. Convert the file with cdo -r copy")
    calendar, since = str(attrs.get("calendar", "proleptic_gregorian")), "seconds since 1850-01-01 00:00:00"

    def seconds(number: float) -> float:
        day = int(number)
        date = cftime.datetime(day // 10000, day // 100 % 100, day % 100, calendar=calendar)
        return float(cftime.date2num(date, since)) + round((number - day) * 86400.0)

    for name in ("time", attrs.get("bounds")):
        if name in ds.variables:
            var = ds[name]
            values = np.reshape([seconds(x) for x in var.values.astype(np.float64).ravel()], var.shape)
            said = {"units": since, "calendar": calendar} if name == "time" else {}
            ds[name] = (var.dims, values, {**var.attrs, **said})
    return ds


def _names(raws: list, v_raws: list, mode_cfg) -> Tuple[str, str]:
    """The names of u and v in the files: the configured ones, else the first pair of the model."""
    given = [getattr(mode_cfg, f"var_{c}", None) for c in "uv"]
    if any(given) and not all(given):
        raise ValueError(f"{HEAD}: set mode.var_u and mode.var_v together, or neither")
    pairs = (tuple(given),) if all(given) else PAIRS
    for u, v in pairs:
        if any(u in r.variables for r in raws) and any(v in r.variables for r in v_raws):
            return u, v
    hint = "" if v_raws is not raws else "; where v has files of its own, name them in data.ncinput too"
    raise ValueError(f"{HEAD}: {' or '.join(f'{u} and {v}' for u, v in pairs)} are not in the files, which hold "
                     f"{held([*raws, *v_raws], lambda x: x.ndim > 1)}{hint}")


def _velocity(raws: list, name: str, n_cells: Optional[int], three_d: bool) -> xr.DataArray:
    """``(time[, level], cell)`` of the files."""
    da = join(raws, name, HEAD, TIME_DIMS)
    if da.ndim not in (2, 3) or (n_cells is not None and da.shape[-1] != n_cells):
        raise ValueError(f"{HEAD}: {name} {da.dims} has the shape {da.shape}; a speed at the centres of the "
                         f"{n_cells} triangles of mesh.meshpath is needed (u and v of the model, uo and vo of "
                         "CMIP6): files of another grid, or speeds on the edges")
    units = re.sub(r"[ .*]+", " ", str(da.attrs.get("units", "")).replace("^", "")).strip()
    if units not in ("m s-1", "m/s"):
        raise ValueError(f"{HEAD}: {name} has the units {units!r}, not m s-1")
    if three_d and da.ndim != 3:
        raise ValueError(f"{HEAD}: {name} {da.dims} has no levels; a 3-D run needs them")
    return da


def _off_the_interfaces(raw, var, n_cells: int, zw) -> Optional[str]:
    """Why a variable does not lie at the centres of the triangles on the interfaces of the levels, None where
    it does.  The names of the axes tell nothing: in the output of the model they are ``depth`` and
    ``depth_2`` in the order of the variables, in CMIP6 both are ``lev``."""
    if var.ndim < 2 or var.shape[-1] != n_cells:
        return f"{var.dims} does not lie at the centres of the triangles"
    axis = str(var.dims[1]) if var.ndim == 3 else None
    return off_levels(var, axis, lambda: raw[axis].values if axis in raw.variables else None, zw)


def _numbers(rec) -> np.ndarray:
    """One level or record, float64; NaN where the file has no number."""
    a = np.asarray(rec.values, np.float64)
    return np.where(np.abs(a) < 1e19, a, np.nan)


def _wet_levels(u: xr.DataArray, v: xr.DataArray) -> Tuple[np.ndarray, str]:
    """``(C,)`` int32: how many levels of each cell are water, those above the first one without a number in
    the first record.  In files without missing values, which hold 0 on land, the water goes down to the
    deepest level that moves in one of up to six records: a run may start from rest, or its deep water move
    later than that at the surface.  With what to say about it."""
    a, b = u[0], v[0]
    layers = [(a[k], b[k]) for k in range(a.shape[0])] if a.ndim == 2 else [(a, b)]
    given = np.stack([np.isfinite(_numbers(a)) & np.isfinite(_numbers(b)) for a, b in layers])
    if not given.all():
        return np.logical_and.accumulate(given).sum(0).astype(np.int32), ""
    moves, records = np.zeros_like(given), uneven_records(min(u.shape[0], v.shape[0]))
    for k in records:
        for da in (u, v):
            moves |= (da[k].values != 0).reshape(moves.shape)
    return ((np.arange(1, len(layers) + 1)[:, None] * moves).max(0).astype(np.int32),
            f"; no missing values: land is where {u.name} and {v.name} are 0 in {len(records)} records")


@register("icon")
class IconReader(SideStreams):
    """Reader for the output of one ICON-O run."""
    ICE_AT_CENTRES = True

    @staticmethod
    def load_mesh(mesh_cfg, mode_cfg=None, data_cfg=None) -> Mesh:
        if mesh_cfg.crop_bbox is not None:
            raise ValueError("mesh.crop_bbox is not supported by mesh.type icon; cut the files (cdo sellonlatbox)")
        from ...core.rotation import euler_matrix, rotate_lonlat
        from ..fesom2 import _resolve_rotation_angles
        path = set_meshpath(mesh_cfg, holds="the cells: the grid file of the ocean, or a file of its output")
        if not getattr(data_cfg, "ncinput", None):
            raise ValueError(f"{HEAD}: the mesh needs data.ncinput, which says where water is")
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        tri = load_triangles(path)
        raws = [_open(p) for p in files(data_cfg.ncinput, "ncinput", HEAD)]
        v_spec = getattr(data_cfg, "ncinput_v", None)
        v_raws = [_open(p) for p in files(v_spec, "ncinput_v", HEAD)] if v_spec else raws
        try:
            names = _names(raws, v_raws, mode_cfg)
            u, v = (_velocity(rs, n, len(tri.corners), three_d) for rs, n in zip((raws, v_raws), names))
            if u.shape[1:] != v.shape[1:]:
                raise ValueError(f"{HEAD}: {names[0]} {u.shape} and {names[1]} {v.shape} have not the same levels")
            (levels, said), zw = _wet_levels(u, v), None
            if u.ndim == 3:
                axis = str(u.dims[1])
                # the file of u first: the axis of another variable may have the same name
                holder = next((r for r in sorted(raws, key=lambda r: names[0] not in r.variables)
                               if axis in r.variables), None)
                if holder is not None:
                    zw = interfaces(holder[axis].values.astype(np.float64), axis)
                elif three_d:
                    raise ValueError(f"{HEAD}: the files of data.ncinput hold no depths of the levels {axis}")
        finally:
            for r in {id(r): r for r in (*raws, *v_raws)}.values():
                r.close()
        angles = _resolve_rotation_angles(mesh_cfg)
        mesh = build_mesh(
            tri, levels, zw, three_d, r_earth=mesh_cfg.r_earth,
            # points only: the speeds are normal to the sides in any frame
            rotate=None if angles is None else lambda lon, lat: rotate_lonlat(lon, lat, euler_matrix(*angles)))
        mesh.rotation_angles = angles
        mesh.reader_data = replace(mesh.reader_data, layout=mesh.reader_data.layout + said, land_moves=bool(said))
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
            ("var_w", mode.var_w), ("var_eta", mode.var_eta), ("w_positive", mode.w_positive != "auto")) if wrong]
        if bad:
            raise ValueError(f"mesh.type icon does not support {', '.join(bad)}: a 2-D run uses the top level, the "
                             "layers are at rest, and W comes from the transports through the sides; remove the keys")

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
            ``var_u``, ``var_v`` and ``sample_vars`` are read.
        scalar_paths : str or list of str, optional
            Files or globs with scalars that ``path`` does not hold (``data.ncinput_scalars``).
        scalar_names : list of str, optional
            With ``scalar_paths``: the scalars to open, in place of ``sample_vars``.
        mesh : Mesh, optional
            The mesh of the run; files of another grid are refused.
        diffusion : DiffusionConfig, optional
            ``var_az`` of a 3-D run with the vertical kick is opened too.

        Returns
        -------
        xr.Dataset
            ``u``, ``v`` to the east and north and the scalars under their own names, all
            ``(time[, z], cell)``, and ``var_az (time, z_az, cell)``.
        """
        if w_path:
            raise ValueError("data.ncinput_w is not used by mesh.type icon: W comes from the transports "
                             "through the sides; remove it")
        paths = files(path, "ncinput", HEAD)
        raws = [_open(p) for p in paths]
        v_raws = [_open(p) for p in files(v_path, "ncinput_v", HEAD)] if v_path else raws
        s_paths = files(scalar_paths, "ncinput_scalars", HEAD) if scalar_paths else []
        s_raws = [_open(p) for p in s_paths]
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        n_cells = None if mesh is None else mesh.reader_data.n_cells
        u_name, v_name = _names(raws, v_raws, mode_cfg)
        u, v = _velocity(raws, u_name, n_cells, three_d), _velocity(v_raws, v_name, n_cells, three_d)
        refuse_other_times(HEAD, v_name, v["time"].values, u_name, u["time"].values)
        if u.shape != v.shape:
            raise ValueError(f"{HEAD}: {u_name} {u.shape} and {v_name} {v.shape} have not the same levels")
        if mesh is not None:
            IconReader._refuse_other_grid(raws, paths, u, mesh)

        def taken(da, raws_of_it=None):
            if da.ndim not in (2, 3) or da.shape[-1] != u.shape[-1]:
                raise ValueError(f"{HEAD}: {da.name} {da.dims} does not lie at the centres of the triangles; only "
                                 "variables there can be sampled")
            if da.ndim == 3 and not three_d:
                da = da[:, 0]
            if da.ndim == 3 and da.shape[1] != u.shape[1]:
                raise ValueError(f"{HEAD}: {da.name} has {da.shape[1]} levels and {u_name} {u.shape[1]}: a sampled "
                                 "variable has the levels of the velocity, or none")
            return with_dims(da, ("time", "z", "cell") if da.ndim == 3 else ("time", "cell"))

        sampled, az, cells = getattr(mode_cfg, "sample_vars", None), wanted(mode_cfg, diffusion), (u.shape[-1],)
        if az:
            zw = None if mesh is None or mesh.sides.vertical is None else mesh.sides.vertical.nominal
            az = AzField(HEAD, az, raws, s_raws, _AZ, lambda raw, var: _off_the_interfaces(raw, var, *cells, zw))
        names, take = with_az(az, sampled if scalar_names is None else scalar_names, sampled, taken, cells, ("cell",))
        scalars, sources = open_scalars(
            names, (paths, raws), (s_paths, s_raws), u, cells, take,
            head=HEAD, time_dims=TIME_DIMS, three_d=True)
        out = xr.Dataset({"u": taken(u), "v": taken(v), **scalars}, coords={"time": u["time"].variable})
        for role, name in (("u", u_name), ("v", v_name)):
            out[role].attrs["name_in_files"] = name
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in {id(r): r for r in (*raws, *v_raws, *s_raws)}.values()])
        return out

    @staticmethod
    def _refuse_other_grid(raws, paths, u, mesh) -> None:
        """The records must be those of the cells of ``mesh.meshpath``, in their order."""
        for raw, path in zip(raws, paths):
            if u.name in raw.variables:
                IconReader._refuse_other_cells(cell_centres(raw, path), mesh, path)

    @staticmethod
    def _refuse_other_cells(centre, mesh, path) -> None:
        """``centre``: those of a file; None where it does not hold them."""
        want = mesh.reader_data.centres
        if centre is not None and (centre.shape != want.shape or np.abs(centre - want).max() > 1e-5):
            raise ValueError(f"{HEAD}: the cells of {path} are not those of mesh.meshpath, or are in another "
                             "order: files of another grid or cut")

    @staticmethod
    def _open_stream_file(path) -> xr.Dataset:
        return xr.decode_cf(_open(path), decode_times=False, decode_coords=False)

    @staticmethod
    def _stream_shapes(mesh, role) -> list:
        rd = mesh.reader_data
        return [(rd.n_cells,)] if isinstance(rd, ReaderData) else []

    @classmethod
    def open_stream(cls, spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """:meth:`~kelp.readers._sides.SideStreams.open_stream`; refuses files of other triangles."""
        from ..streams import stream_paths
        if cls._stream_shapes(mesh, "u"):
            for path in stream_paths(spec):
                with _open(path) as raw:
                    if any(n in raw.variables for v in spec.variables for n in v.names):
                        try:
                            cls._refuse_other_cells(cell_centres(raw, path), mesh, path)
                        except ValueError as exc:
                            raise ValueError(f"{spec.prefix}{exc}") from None
        return super().open_stream(spec, mesh, mode_cfg, vector_roles=vector_roles)

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of ``data.ncinput_scalars``,
        in the order of their times, with openers that keep the bounds of the time: they tell
        the stamps of the model from those of CMIP6."""
        def opener(path, name):
            return decode_with_bounds(_open(path), name, HEAD, TIME_DIMS)

        for key in ("ncinput", "ncinput_scalars"):
            spec = getattr(config.data, key, "")
            if not spec:
                continue
            paths = files(spec, key, HEAD)
            raws, name = [_open(p) for p in paths], var
            if var == "u" and key == "ncinput":
                name = config.mode.var_u or next((u for u, _ in PAIRS if any(u in r.variables for r in raws)), var)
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
        """Read the first record, so that what is wrong with it stops the run before any output."""
        if keep_gaps and mesh.reader_data.land_moves:
            raise ValueError(f"{HEAD}: the files of the sea ice hold no missing values, so land and water without ice "
                             "cannot be told apart, and the ice cannot be the velocity of the run: take files with "
                             "missing values on land, or the currents for the run and the ice from data.aux_streams "
                             "(modules.sea_ice.mode: two_state)")
        if keep_gaps:
            given = [np.isfinite(_numbers(ds["u"].isel(time=k))) for k in uneven_records(ds.sizes["time"])]
            moved = int(np.count_nonzero(np.any(given, axis=0) & ~np.all(given, axis=0)))
            if moved:
                raise ValueError(f"{HEAD}: {moved} cells have a speed of the ice in one record and none in another: the "
                                 "files leave out water without ice, which cannot be told from land, and the ice "
                                 "cannot be the velocity of the run: take the currents for the run and the ice from "
                                 "data.aux_streams (modules.sea_ice.mode: two_state)")
        IconReader.read_velocities(ds, 0, mesh, mode_cfg, keep_gaps=keep_gaps)

    check_var_az = staticmethod(check_az)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False, cover=None) -> VelocityField:
        """One record: the speeds of the water normal to the sides.

        ``keep_gaps``: they are those of the sea ice.  An edge takes them from its triangles with ice
        alone: those with a number where the concentration ``cover``
        (:class:`~kelp.readers._sides.IceCover`) reaches its floor.
        """
        three_d, dtype = bool(getattr(mode_cfg, "Fdrift3D", False)), np.float32 if velocity_float32 else np.float64
        transfer, rec = mesh.reader_data.transfer, ds[["u", "v"]].isel(time=timestep)
        K = mesh.sides.vertical.n_layers if three_d else 1
        speeds = np.empty((K, mesh.sides.n_sides), dtype)
        whole = [rec[c].values for c in "uv"]
        for k in range(K):
            parts = [a[k] if three_d else a for a in whole]
            uv = [np.where(np.abs(a) < 1e19, a, np.nan).astype(np.float64) for a in parts]
            if keep_gaps:
                ice = np.isfinite(uv[0]) & np.isfinite(uv[1])
                if cover is not None:
                    ice &= cover.reached(ds, timestep)
                uv = [np.where(ice, a, np.nan) for a in uv]
            speeds[k], gaps = transfer.speeds(*uv, k, ice=keep_gaps)
            if gaps and not keep_gaps:
                raise ValueError(f"{HEAD}: u, v have no number at {gaps} edges between cells of water, level {k}, in "
                                 f"the record of {ds['time'].values[timestep]}: files of another run?")
        u = speeds if three_d else speeds[0]
        return VelocityField(
            u=u, v=np.empty(0, u.dtype), eta=np.zeros(mesh.n_nodes), uv_layout="side",
            w=vertical_velocity(u, mesh.sides, mode_cfg) if three_d else None,
            az=record_az(ds, timestep, mesh, mode_cfg, diffusion),
            scalars=(IconReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land and below the floor."""
        return cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, varnames,
                            bool(getattr(mode_cfg, "Fdrift3D", False)))
