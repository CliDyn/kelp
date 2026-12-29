"""Reader of currents given at the cell centres of a longitude-latitude grid
(``mesh.type: lonlat_centre``), 2-D and 3-D, regional or around the globe.

Ocean services deliver the eastward and northward velocity on the same points, averaged from
the grid of the model.  The cells of the run are the cells around these points
(:mod:`._grid`), and the speed through a side is the mean of the two centres
(``uv_layout="side"``), 0 against land.  What leaves one cell enters the next one, but the
averaged speeds do not close with the vertical velocity, so that one is read from the files.
"""
from __future__ import annotations

import json
import warnings
from functools import partial
from typing import Optional

import numpy as np
import xarray as xr

from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import files_text, register, resolve_w_sign
from .._az import AzField, check_az, off_levels, record_az, wanted, with_az
from .._records import (cell_scalars, decode, files, holders, join, open_raw_file, open_scalars,
                        open_stream_file, with_dims)
from .._sides import SideStreams, gather, ice_from_centres
from .._w_source import ZERO_HINT, no_water_w
from ._grid import (HEAD, TIME_DIMS, ReaderData, find_velocity, interfaces, load, open_currents, points,
                    same_points)

_NO_W = f"give data.ncinput_w, {ZERO_HINT}"
_NO_W_THERE = ("these are the files of data.ncinput_w: give those that hold it, name the variable in "
               f"mode.var_w, {ZERO_HINT}")


def _reads_w(mode_cfg) -> bool:
    """Whether the run takes the vertical velocity of the water from the files: the one place
    that decides it."""
    return bool(getattr(mode_cfg, "Fdrift3D", False)) and not no_water_w(mode_cfg)


def _name(ds: xr.Dataset, role: str) -> str:
    """The name of ``u``, ``v`` or ``w`` in the files, for a message."""
    return ds[role].attrs["name_in_files"]


def _warn_of_no_w(ds: xr.Dataset) -> None:
    """Warn when w is 0 everywhere, but u is not, in the first, the middle or the last record;
    the dataset then keeps their number, so that the reading does not say it again."""
    looked = sorted({0, ds.sizes["time"] // 2, ds.sizes["time"] - 1})
    still = [k for k in looked if not np.nan_to_num(ds["w"][k].values).any()
             and np.nan_to_num(ds["u"][k].values).any()]
    if still:
        ds["w"].attrs["records_at_rest"] = len(still)
        warnings.warn(f"{HEAD}: {_name(ds, 'w')} is 0 everywhere in {len(still)} of the "
                      f"{len(looked)} records looked at (first, middle, last), but the currents are "
                      "not: the water has no vertical motion there. Give data.ncinput_w with other "
                      "files, or set mode.w_source: zero to say that this is meant",
                      RuntimeWarning, stacklevel=3)


def _off_the_interfaces(raw, var, cells: tuple, z) -> Optional[str]:
    """Why a variable does not lie on the cells, at the interfaces that the mesh has between the levels
    ``z`` of the currents; None where it does."""
    if var.ndim < 3 or var.shape[-2:] != cells:
        return f"{var.dims} {var.shape} does not lie on the points of the currents"
    axis = str(var.dims[1]) if var.ndim == 4 else None
    return off_levels(var, axis, lambda: raw[axis].values if axis in raw.variables else None, interfaces(z))


def _wet_cells(ds: xr.Dataset, role: str, timestep: int, mesh: Mesh, three_d: bool) -> np.ndarray:
    """One record in the wet cells, ``([K,] n_wet)`` float64."""
    rec = ds[role].isel(time=timestep)
    if not three_d and "z" in rec.dims:
        rec = rec.isel(z=0)
    a = rec.values
    return gather(a.reshape(a.shape[:-2] + (-1,)),
                  mesh.reader_data.cells[:mesh.sides.n_wet]).astype(np.float64, copy=False)


def _refuse_gaps(ds: xr.Dataset, role: str, timestep: int, gaps: np.ndarray) -> None:
    """Refuse a record without a number in wet cells; ``gaps``: ``([K,] n_wet)`` bool."""
    n = int(np.count_nonzero(gaps.any(axis=0) if gaps.ndim == 2 else gaps))
    if n:
        raise ValueError(f"{HEAD}: {_name(ds, role)} has no number in {n} wet cells in the record of "
                         f"{ds['time'].values[timestep]}; land is what has none in the first record of "
                         "the currents")


def _to_sides(u: np.ndarray, v: np.ndarray, mesh: Mesh, dtype) -> np.ndarray:
    """The speeds through the sides, ``([K,] S)``: u on the sides W and E, v on S and N, each the
    mean of its two cells, 0 where one of them is closed; the one cell's own at the rim."""
    rd, (a, b) = mesh.reader_data, mesh.sides.side_cells.T
    b = np.where(b < 0, a, b)
    out = np.empty(u.shape[:-1] + a.shape, dtype)
    for speeds, part in ((u, slice(None, rd.n_u)), (v, slice(rd.n_u, None))):
        out[..., part] = 0.5 * (gather(speeds, a[part]) + gather(speeds, b[part]))
    n = rd.side_levels
    out[np.arange(u.shape[0])[:, None] >= n if u.ndim == 2 else n == 0] = 0.0
    return out


def _w_at_interfaces(w: np.ndarray, z: np.ndarray, mesh: Mesh) -> np.ndarray:
    """The vertical velocity at the interfaces of the layers, ``(K+1, E)``.

    Linear in depth between the levels ``z`` of ``w (Kw, n_wet)`` and from 0 at the surface to
    the first one.  Below the last level that lies above the floor and has a number it falls to
    0 at the floor.  Exactly 0 at the surface and at and below the lowest layer's bottom, so
    that nothing leaves the water there.
    """
    vertical, n_wet = mesh.sides.vertical, mesh.sides.n_wet
    zw, n = vertical.zw, mesh.sides.cell_levels[:n_wet]
    floor = zw[n - 1] + vertical.cell_bottom_e3[:n_wet]
    if z[0] > 0:
        z, w = np.r_[0.0, z], np.concatenate([np.zeros((1, n_wet)), w])
    good = np.isfinite(w) & (z[:, None] < floor)
    last = np.where(good.all(axis=0), z.size, np.argmin(good, axis=0)) - 1
    lowest = w[last, np.arange(n_wet)] / (floor - z[last])
    out = np.zeros((zw.size, mesh.n_elements))
    for k in range(1, int(n.max())):
        j = int(np.searchsorted(z, zw[k], side="right"))            # the first level below
        at = lowest * (floor - zw[k])
        if j < z.size:
            part = (zw[k] - z[j - 1]) / (z[j] - z[j - 1])
            at = np.where(j <= last, (1.0 - part) * w[j - 1] + part * w[j], at)
        out[k, :n_wet] = np.where(k < n, at, 0.0)
    return out


@register("lonlat_centre")
class LonLatCentreReader(SideStreams):
    """Reader of eastward and northward velocities at the cell centres."""
    ICE_AT_CENTRES = True

    @staticmethod
    def load_mesh(mesh_cfg, data_cfg, mode_cfg) -> Mesh:
        """The mesh from the first record of the currents and the static file
        (:func:`._grid.load`)."""
        if mesh_cfg.crop_bbox is not None:
            raise ValueError("mesh.crop_bbox is not supported by mesh.type lonlat_centre; cut the files")
        return load(mesh_cfg, data_cfg, mode_cfg)

    @staticmethod
    def mesh_layout(mesh) -> str:
        return mesh.reader_data.layout

    @staticmethod
    def check_run(mesh, config) -> None:
        """Require the meaning of the time stamps; refuse the keys of ``mode`` this reader does
        not act on."""
        mode, data = config.mode, config.data
        bad = [f"mode.{key}" for key, wrong in (
            ("sigma_layer", mode.sigma_layer not in (None, 0)), ("sigma_mean", mode.sigma_mean),
            ("var_eta", mode.var_eta)) if wrong]
        if bad:
            raise ValueError(f"mesh.type lonlat_centre does not support {', '.join(bad)}: a 2-D run "
                             "uses the top level, and the layers are at rest; remove the keys")
        if data.time_stamp is None or data.time_window is None:
            raise ValueError(f"{HEAD}: data.time_stamp and data.time_window are required: a cut-out "
                             "stamps a daily mean at 00:00, the original file at 12:00, and the files do "
                             "not say which. Examples: time_stamp: start, time_window: 1 d for the daily "
                             "means of a cut-out; time_stamp: instant, time_window: 1 h for hourly "
                             "snapshots")

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, scalar_paths=None,
                     scalar_names=None, diffusion=None) -> xr.Dataset:
        """u, v, w and the sampled scalars of one run, lazily, on the times of u.

        Parameters
        ----------
        path, v_path, w_path : str or list of str
            Files, stores or globs, in any order; ``v_path`` and ``w_path`` where v and w have
            files of their own.  w is opened in 3-D only.
        mode_cfg : ModeConfig, optional
            ``Fdrift3D``, ``var_u``, ``var_v``, ``var_w`` and ``sample_vars`` are read.
        scalar_paths : str or list of str, optional
            Files, stores or globs with scalars that ``path`` does not hold
            (``data.ncinput_scalars``), at the points, levels and times of u.
        scalar_names : list of str, optional
            With ``scalar_paths``: the scalars to open, in place of ``sample_vars``.
        diffusion : DiffusionConfig, optional
            ``var_az`` of a 3-D run with the vertical kick is opened too.

        Returns
        -------
        xr.Dataset
            ``u, v (time[, z], y, x)``, ``w (time, z_w, y, x)`` on its own levels,
            ``var_az (time, z_az, y, x)`` and the scalars under their own names; the attribute
            ``scalar_sources`` names the files of those from ``scalar_paths``
            (:func:`kelp.readers.scalar_sources`).
        """
        cur = open_currents(path, v_path, mode_cfg)
        three_d, opened = bool(getattr(mode_cfg, "Fdrift3D", False)), cur.raws + cur.v_raws
        z = ("z",)[:cur.u.ndim - 3]
        data = {"u": with_dims(cur.u, ("time", *z, "y", "x")), "v": with_dims(cur.v, ("time", *z, "y", "x"))}
        names = {"u": cur.u.name, "v": cur.v.name}
        coords = {"time": cur.u["time"].variable, "y": cur.lat, "x": cur.lon, **({"z": cur.z} if z else {})}

        if _reads_w(mode_cfg):
            w_paths = files(w_path, "ncinput_w", HEAD) if w_path else cur.paths
            w_raws = [open_raw_file(p) for p in w_paths] if w_path else cur.raws
            opened = opened + w_raws
            name = names["w"] = find_velocity(w_raws, "w", getattr(mode_cfg, "var_w", None),
                                              _NO_W_THERE if w_path else _NO_W)
            w = join(w_raws, name, HEAD, TIME_DIMS)
            what = f"{name} ({files_text(w_paths)})"
            coords["z_w"] = cur.check(w, w_raws, what)
            if coords["z_w"] is None:
                raise ValueError(f"{HEAD}: {what} has no levels")
            data["w"] = with_dims(w, ("time", "z_w", "y", "x"))

        def take(da, found):
            own = cur.check(da, found, da.name)
            if own is not None and cur.z is not None:
                k = slice(None if three_d else 1)       # a 2-D run reads the top level
                if not np.array_equal(own[k], cur.z[k]):
                    raise ValueError(f"{HEAD}: {da.name} has other levels than {cur.u.name}; only "
                                     "variables at the levels of the currents, or without levels, can "
                                     "be sampled")
            return with_dims(da, ("time", "z", "y", "x")[:da.ndim - 2] + ("y", "x"))

        s_paths = files(scalar_paths, "ncinput_scalars", HEAD) if scalar_paths else []
        s_raws = [open_raw_file(p) for p in s_paths]
        sampled, az, cells = (getattr(mode_cfg, "sample_vars", None), wanted(mode_cfg, diffusion),
                              (cur.lat.size, cur.lon.size))
        if az:                                      # the name is free: the standard_name tells it
            az = AzField(HEAD, az, cur.raws, s_raws, (),
                         lambda raw, var: _off_the_interfaces(raw, var, cells, cur.z))
        names_, take = with_az(az, sampled if scalar_names is None else scalar_names, sampled, take, cells,
                               ("y", "x"), first=lambda da, found: cur.check(da, found, da.name))
        scalars, sources = open_scalars(
            names_, (cur.paths, cur.raws), (s_paths, s_raws), cur.u, cells, take,
            head=HEAD, time_dims=TIME_DIMS, three_d=three_d)
        out = xr.Dataset({**data, **scalars}, coords=coords)
        for role, name in names.items():
            out[role].attrs["name_in_files"] = name
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in {id(r): r for r in opened + s_raws}.values()])
        if "w" in out:
            _warn_of_no_w(out)
        return out

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of
        ``data.ncinput_scalars``, in the order of their times, with openers that name the time
        dimension ``time``.  ``"u"``, the run's velocity without ``mode.var_u``, goes by its
        name in the files."""
        def opener(path, name):
            raw = open_raw_file(path)
            ds = decode(raw, name, HEAD, TIME_DIMS)
            ds.set_close(raw.close)
            return ds

        for key in ("ncinput", "ncinput_scalars"):
            spec = getattr(config.data, key, "")
            paths = files(spec, key, HEAD) if spec else []
            raws = [open_raw_file(p) for p in paths]
            try:
                name = var
                if var == "u" and not any("u" in r.variables for r in raws):
                    name = find_velocity(raws, "u", None)
                found = [p for p, _ in holders(paths, raws, name, HEAD, TIME_DIMS)]
            finally:
                for raw in raws:
                    raw.close()
            if found:
                return [(p, partial(opener, p, name)) for p in found]
        return []

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        return "side"

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None, keep_gaps=False) -> None:
        """Refuse records of another grid; read the first one."""
        rd = mesh.reader_data
        if keep_gaps and not rd.of_ice:
            raise ValueError(f"{HEAD}: {_name(ds, 'u')} is not known as the velocity of the sea ice, which has no "
                             "number in open water, and this would become land: its standard_name must be "
                             "eastward_sea_ice_velocity")
        if not (np.array_equal(ds["x"].values, rd.lon) and np.array_equal(ds["y"].values, rd.lat)
                and (rd.z is None or "z" in ds and np.array_equal(ds["z"].values, rd.z))):
            raise ValueError(f"{HEAD}: the currents are not on the points and levels of those the mesh "
                             "was made from")
        LonLatCentreReader.read_velocities(ds, 0, mesh, mode_cfg, keep_gaps=keep_gaps)

    @staticmethod
    def _open_stream_file(path) -> xr.Dataset:
        return open_stream_file(path, TIME_DIMS)

    @staticmethod
    def _stream_shapes(mesh, role) -> list:
        rd = mesh.reader_data
        return [(rd.lat.size, rd.lon.size)] if isinstance(rd, ReaderData) else []

    @classmethod
    def open_stream(cls, spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """:meth:`~kelp.readers._sides.SideStreams.open_stream`; refuses other points than those of the
        currents."""
        ds = super().open_stream(spec, mesh, mode_cfg, vector_roles=vector_roles)
        name = str(next(iter(ds.data_vars)))
        try:
            same_points(name, points(ds, name), "the mesh of the run", (mesh.reader_data.lon, mesh.reader_data.lat))
        except ValueError as exc:
            raise ValueError(f"{spec.prefix}{exc}") from None
        return ds

    check_var_az = staticmethod(check_az)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False, cover=None) -> VelocityField:
        """One record: the speeds on the sides, w at the interfaces of the layers.

        ``keep_gaps``: the speeds are those of the sea ice.  A side takes them from its cells with ice
        alone: those with a number where the concentration ``cover``
        (:class:`~kelp.readers._sides.IceCover`) reaches its floor.
        """
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        dtype, n = np.float32 if velocity_float32 else np.float64, mesh.sides.cell_levels[:mesh.sides.n_wet]
        if keep_gaps:
            rd = mesh.reader_data
            return VelocityField(
                u=ice_from_centres(ds, timestep, mesh, rd.cells, rd.n_u, rd.side_levels == 0, cover, dtype),
                v=np.empty(0, dtype), w=None, eta=np.zeros(mesh.n_nodes), uv_layout="side",
                scalars=(LonLatCentreReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                         if sample_vars else None))
        speeds = []
        for role in ("u", "v"):
            a = _wet_cells(ds, role, timestep, mesh, three_d)
            _refuse_gaps(ds, role, timestep, np.isnan(a) & ((np.arange(a.shape[0])[:, None] < n) if three_d
                                                            else True))
            speeds.append(a)
        u = _to_sides(*speeds, mesh, dtype)
        w = None
        if three_d:
            w = np.zeros((mesh.sides.vertical.zw.size, mesh.n_elements), dtype)
            if _reads_w(mode_cfg):
                w[:] = LonLatCentreReader._read_w(ds, timestep, mesh, mode_cfg, moves=bool(u.any()))
        return VelocityField(
            u=u, v=np.empty(0, dtype), w=w, eta=np.zeros(mesh.n_nodes), uv_layout="side",
            az=record_az(ds, timestep, mesh, mode_cfg, diffusion),
            scalars=(LonLatCentreReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def _read_w(ds, timestep, mesh, mode_cfg, *, moves: bool) -> np.ndarray:
        """w (m/s, positive down) of one record.  A record at rest while the currents are not
        (``moves``) is told once in a run, unless the opening has told it."""
        rd, z = mesh.reader_data, ds["z_w"].values
        a = _wet_cells(ds, "w", timestep, mesh, True)
        # a cell of one layer has no interface in the water
        _refuse_gaps(ds, "w", timestep, np.isnan(a[0]) & (mesh.sides.cell_levels[:mesh.sides.n_wet] > 1))
        if moves and not ("w" in rd.told or "records_at_rest" in ds["w"].attrs
                          or np.nan_to_num(a).any()):
            rd.told.add("w")
            warnings.warn(f"{HEAD}: {_name(ds, 'w')} is 0 everywhere in the record of "
                          f"{ds['time'].values[timestep]}, but the currents are not (said once): give "
                          "data.ncinput_w with other files, or set mode.w_source: zero to say that this "
                          "is meant", RuntimeWarning, stacklevel=2)
        return _w_at_interfaces(resolve_w_sign(ds["w"], mode_cfg, "up") * a, z, mesh)

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land and below the floor."""
        return cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, varnames,
                            bool(getattr(mode_cfg, "Fdrift3D", False)))
