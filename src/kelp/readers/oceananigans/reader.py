"""Oceananigans reader (``mesh.type: oceananigans``): NetCDF output of version 0.96 or later on a
``LatitudeLongitudeGrid`` with a sea floor, 2-D and 3-D, layers at rest or moving (z-star).

Velocities stay on the west and south sides of the cells (``uv_layout="side"``); the vertical
velocity comes from their fluxes, as the model computes its own.  Moving layers are stretched by
the sea surface height of the files, a side by the plain mean of its two cells: the rule of the
model.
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
from ...core.side_grid import MovingLayers
from .. import _render_datetime64, register, set_meshpath
from .._records import (cell_scalars, decode, files, join, open_raw_file, open_scalars, side_speeds,
                        uneven_records, with_dims)
from .._sides import (close_surface, refuse_other_times, side_stretch, velocity_names,
                      w_from_side_fluxes)
from .._w_source import no_water_w
from ._grid import (CENTRE, ETA, HEAD, MEANS, ON_U, ON_V, build_mesh, load_grid, means, outer_flow,
                    span, velocity_name)

TIME_DIMS = ("time",)
#: ``schedule`` of a file of snapshots
_SNAPSHOTS = ("TimeInterval", "IterationInterval", "WallTimeInterval")
_ADD_ETA = "eta = model.free_surface.displacement"


def _date(text, what: str) -> Optional[str]:
    """A date as ISO text, None for none."""
    if text is None:
        return None
    try:
        return np.datetime64(str(text), "us").item().isoformat()
    except (ValueError, AttributeError):
        raise ValueError(f"{HEAD}: {what} {text!r} is no date; write it as 2024-01-01T00:00:00") from None


def _dated(raw: xr.Dataset, origin: Optional[str]) -> xr.Dataset:
    """One file with the date of its second 0 in the units of its time: ``mesh.time_origin`` or the
    attribute ``start_date``; numbers of seconds without either."""
    time = raw["time"].variable
    if " since " in str(time.attrs.get("units", "")):
        if origin:
            raise ValueError(f"{HEAD}: the files hold dates ({time.attrs['units']}); remove "
                             "mesh.time_origin")
        return raw
    start = _date(raw.attrs.get("start_date"), "start_date")
    if origin and start and origin != start:
        raise ValueError(f"{HEAD}: mesh.time_origin {origin} differs from start_date {start} of the "
                         "file; remove the key")
    if not (origin or start):
        return raw
    dated = time.copy(deep=False)
    dated.attrs = {**time.attrs, "units": f"seconds since {origin or start}"}
    return raw.assign_coords(time=dated)


def _instant(raw: xr.Dataset, name: str):
    return decode(raw, name, HEAD, TIME_DIMS)["time"].values[0]


def _without_start(paths: list, raws: list) -> tuple:
    """The files without the first record of every mean: the model writes a snapshot of the start
    there.  ``(paths, raws, skipped)``, ``skipped`` the instants left out by path."""
    first = {}                              # variable -> instant and file of its first record
    for k, r in enumerate(raws):
        if r.attrs.get("schedule") != MEANS:
            continue
        names = [str(v) for v in r.data_vars if r[v].dims[:1] == ("time",) and r[v].size]
        if names:
            t = _instant(r, names[0])
            first.update({n: (t, k) for n in names if n not in first or t < first[n][0]})
    starts = dict((k, t) for t, k in first.values())
    raws = [r.isel(time=slice(1, None)) if k in starts else r for k, r in enumerate(raws)]
    kept = [k for k, r in enumerate(raws) if r.sizes.get("time", 1)]
    if first.keys() - {str(v) for k in kept for v in raws[k].data_vars}:
        raise ValueError(f"{HEAD}: the file holds only the snapshot of the start, no mean "
                         f"({', '.join(paths[k] for k in sorted(starts))})")
    return ([paths[k] for k in kept], [raws[k] for k in kept],
            {paths[k]: t for k, t in starts.items()})


def _open(spec, key: str, origin: Optional[str]) -> tuple:
    """The files of ``data.<key>``: paths, datasets, the start records left out, the open files."""
    paths = files(spec, key, HEAD)
    opened = [open_raw_file(p) for p in paths]
    return (*_without_start(paths, [_dated(r, origin) for r in opened]), opened)


def _said_of_means(raw: xr.Dataset, left_out) -> str:
    window, interval = means(raw.attrs)
    when = (_render_datetime64(left_out) if isinstance(left_out, np.datetime64)
            else f"{left_out:g} s" if isinstance(left_out, (float, np.floating)) else str(left_out))
    return (f"  means{f' over {span(window)}' if window else ''}"
            f"{f', every {span(interval)}' if interval and interval != window else ''}, stamped at the "
            f"end; the first record ({when}, a snapshot of the start) is left out")


def _on_sides(raws: list, name: str, dims: tuple, three_d: bool) -> xr.DataArray:
    da = join(raws, name, HEAD, TIME_DIMS, three_d)
    if da.dims[-2:] != dims or da.ndim not in (3, 4):
        raise ValueError(f"{HEAD}: {name} {da.dims} lies at {da.attrs.get('location', 'another place')}; "
                         f"the reader needs the speeds of the model on the cell sides, {dims}: "
                         "write model.velocities")
    return da


def _layers(da: xr.DataArray, three_d: bool) -> tuple:
    """The variable with its top layer first, in a 2-D run the top layer alone, and the depths
    (m) of its layers; None without layers."""
    if da.ndim == 3:
        return da, None
    z = da.dims[1]
    depth = 0.0 - da[z].values[::-1].astype(np.float64)
    if not three_d:
        return da.isel({z: -1}), depth[:1]
    return da.isel({z: slice(None, None, -1)}), depth


def _scalar(da: xr.DataArray, layers: Optional[str], depth, three_d: bool) -> xr.Variable:
    """A sampled variable with the dimensions ``(time[, z], y, x)``; refused unless it lies at the
    cell centres, in the ``layers`` of u at ``depth``, or at the surface."""
    if da.dims[-2:] != CENTRE:
        raise ValueError(f"{HEAD}: {da.name} {da.dims} lies on the sides or corners of the cells; only "
                         "variables at the cell centres can be sampled")
    if da.ndim == 4 and da.shape[1] == 1 and da.dims[1] != layers:
        z = 0.0 - float(da[da.dims[1]].values[0])
        if depth is not None and z > depth[0] + 1e-3:
            raise ValueError(f"{HEAD}: {da.name} holds the level at {z:g} m alone; a sampled variable "
                             "has all layers, or is one of the surface")
        da = da[:, 0]
    if da.ndim == 4 and re.match("[zr]_aaf", da.dims[1]):
        raise ValueError(f"{HEAD}: {da.name} {da.dims} lies on the interfaces of the layers; only "
                         "variables at the cell centres can be sampled")
    da, own = _layers(da, three_d)
    if own is not None and (depth is None or own.shape != depth.shape or not np.allclose(own, depth)):
        raise ValueError(f"{HEAD}: {da.name} and u are at different levels: {own} against {depth}")
    return with_dims(da, ("time", "z", "y", "x")[:da.ndim - 2] + ("y", "x"))


def _surface_height(raws: list, given: Optional[str], u: xr.DataArray) -> Optional[xr.Variable]:
    """The sea surface height ``(time, y, x)`` on the times of u; None where the files have none."""
    name = next((n for n in ((given,) if given else ETA) if any(n in r.variables for r in raws)), None)
    if name is None:
        return None
    da = join(raws, name, HEAD, TIME_DIMS)
    if da.dims[-2:] != CENTRE or (da.ndim == 4 and da.shape[1] != 1):
        raise ValueError(f"{HEAD}: {name} {da.dims} is no sea surface height at the cell centres; "
                         f"write {_ADD_ETA}")
    refuse_other_times(HEAD, name, da["time"].values, u.name, u["time"].values)
    return with_dims(da[:, 0] if da.ndim == 4 else da, ("time", "y", "x"))


def _stretch(ds: xr.Dataset, timestep: int, mesh: Mesh) -> np.ndarray:
    """``J = 1 + eta / H`` of every cell in one record, 1 on land."""
    n, J = mesh.sides.n_wet, np.ones(mesh.n_elements)
    eta = ds["eta"].isel(time=timestep).values.reshape(-1)[mesh.reader_data.cells[:n]]
    J[:n] += eta.astype(np.float64) / mesh.sides.az_columns[1][:n]
    bad = ~(np.isfinite(J) & (J > 0))
    if bad.any():
        e = int(np.argmax(bad))
        raise ValueError(f"{HEAD}: the sea surface is no number above the floor in "
                         f"{np.count_nonzero(bad)} cells of the record of {ds['time'].values[timestep]}, "
                         f"the first one at {mesh.elem_center_lon[e]:.4f}, {mesh.elem_center_lat[e]:.4f}")
    return J


def _decide_moving_layers(ds: xr.Dataset, mesh: Mesh) -> None:
    """Set ``mesh.sides.moving`` for the dataset; up to six uneven records tell how far the
    layers are stretched."""
    n = ds.sizes["time"]
    J = [_stretch(ds, k, mesh) for k in uneven_records(n)]
    least, most = min(float(a.min()) for a in J), max(float(a.max()) for a in J)
    print(f"  moving layers: J from {least:.5f} to {most:.5f} ({len(J)} of {n} records), side "
          "thickness: column rule, plain mean of eta")
    mesh.sides = replace(mesh.sides, moving=MovingLayers("column", least, most))


def _vertical_velocity(u: np.ndarray, mesh: Mesh, mode_cfg) -> np.ndarray:
    """w (m/s, positive down) from the fluxes of the speeds ``u`` on the sides; through the moving
    interfaces where the layers move; 0 under ``mode.w_source: zero``."""
    if no_water_w(mode_cfg):
        return np.zeros((u.shape[0] + 1, mesh.n_elements), u.dtype)
    w = w_from_side_fluxes(u, mesh.sides)
    return (close_surface(w, mesh.sides) if mesh.sides.moving is not None else w).astype(u.dtype,
                                                                                         copy=False)


@register("oceananigans")
class OceananigansReader:
    """Reader for the output of one Oceananigans run."""

    @staticmethod
    def load_mesh(mesh_cfg, mode_cfg=None) -> Mesh:
        if mesh_cfg.crop_bbox is not None:
            raise ValueError("mesh.crop_bbox is not supported by mesh.type oceananigans; cut the files")
        from ...core.rotation import euler_matrix, rotate_lonlat
        from ..fesom2 import _resolve_rotation_angles
        path = set_meshpath(mesh_cfg, holds="the grid: it is an output file of the run")
        grid = load_grid(path, *(getattr(mode_cfg, f"var_{c}", None) for c in ("u", "v", "eta")))
        angles, options = _resolve_rotation_angles(mesh_cfg), mesh_cfg.options
        mesh = build_mesh(
            grid, "oceananigans", r_earth=mesh_cfg.r_earth,
            # points only: the speeds are normal to the sides in any frame
            rotate=None if angles is None else lambda lon, lat: rotate_lonlat(lon, lat, euler_matrix(*angles)),
            moving_layers=options.get("moving_layers", "auto"),
            time_origin=_date(options.get("time_origin"), "mesh.time_origin"))
        mesh.rotation_angles = angles
        return mesh

    @staticmethod
    def mesh_layout(mesh) -> str:
        return mesh.reader_data.layout

    @staticmethod
    def check_run(mesh, config) -> None:
        """Refuse the keys of ``mode`` this reader does not act on, and a 3-D run on a file without
        whole layers; warn of means whose window is not the interval between them."""
        mode, rd = config.mode, mesh.reader_data
        bad = [f"mode.{key}" for key, wrong in (
            ("sigma_layer", mode.sigma_layer not in (None, 0)), ("sigma_mean", mode.sigma_mean),
            ("var_w", mode.var_w), ("w_positive", mode.w_positive != "auto")) if wrong]
        if bad:
            raise ValueError(f"mesh.type oceananigans does not support {', '.join(bad)}: a 2-D run uses "
                             "the top level, and W comes from the fluxes of u and v; remove the keys")
        if mode.Fdrift3D and not rd.has_levels:
            raise ValueError(f"mode.Fdrift3D: the grid of mesh.meshpath holds {rd.depth_c.size} "
                             f"level{'s'[:rd.depth_c.size != 1]} without both interfaces of each; a 3-D "
                             "run needs a file with all levels")
        window, interval = rd.window
        if config.data.time_averaging == "mean" and window and interval and window < interval:
            early = 0.5 * (interval - window)
            warnings.warn(
                f"{HEAD}: the means are over {span(window)}, one every {span(interval)}; "
                "data.time_averaging: mean takes the whole interval as their window and places them "
                f"{span(early)} too early. Set instead data.time_stamp: instant, data.time_window: "
                f"{interval / 3600.0:g} h and data.time_offset: -{window / 7200.0:g} h", RuntimeWarning,
                stacklevel=2)

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, scalar_paths=None,
                     scalar_names=None, mesh=None) -> xr.Dataset:
        """u, v and the sampled scalars of one run, lazily, on the times of u.

        Parameters
        ----------
        path, v_path : str or list of str
            Files or globs, in any order; ``v_path`` where v has files of its own.
        w_path : None
            Refused: W comes from continuity.
        mode_cfg : ModeConfig, optional
            ``var_u``, ``var_v``, ``var_eta`` and ``sample_vars`` are read.
        scalar_paths : str or list of str, optional
            Files or globs with scalars that ``path`` does not hold (``data.ncinput_scalars``).
        scalar_names : list of str, optional
            With ``scalar_paths``: the scalars to open, in place of ``sample_vars``.
        mesh : Mesh, optional
            The mesh of the run.  ``mesh.sides.moving`` is set for this dataset, to None unless this
            is a 3-D run whose layers move (:func:`_decide_moving_layers`).  Without it the layers
            are at rest, and only ``start_date`` gives a date.

        Returns
        -------
        xr.Dataset
            ``u (time[, z], y, xg)``, ``v (time[, z], yg, x)``, the scalars ``(time[, z], y, x)``
            under their own names and, where the layers move, ``eta (time, y, x)``; the top layer
            first, in a 2-D run alone.
        """
        if w_path:
            raise ValueError("data.ncinput_w is not used by mesh.type oceananigans: W comes from the "
                             "fluxes of u and v; remove it")
        rd = None if mesh is None else mesh.reader_data
        origin = None if rd is None else rd.time_origin
        paths, raws, skipped, opened = _open(path, "ncinput", origin)
        _, v_raws, _, v_opened = _open(v_path, "ncinput_v", origin) if v_path else (paths, raws, {}, [])
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        u_name = velocity_name(raws, "u", getattr(mode_cfg, "var_u", None))
        v_name = velocity_name(v_raws, "v", getattr(mode_cfg, "var_v", None),
                               "" if v_path else "; where v has files of its own, set data.ncinput_v")
        u, v = _on_sides(raws, u_name, ON_U, three_d), _on_sides(v_raws, v_name, ON_V, three_d)
        refuse_other_times(HEAD, v_name, v["time"].values, u_name, u["time"].values)
        (top_u, depth), (top_v, v_depth) = _layers(u, three_d), _layers(v, three_d)
        if (depth is None) != (v_depth is None) or (depth is not None and not np.array_equal(depth, v_depth)):
            raise ValueError(f"{HEAD}: {u_name} and {v_name} are at different levels: {depth} against "
                             f"{v_depth}")
        s_paths, s_raws, _, s_opened = (_open(scalar_paths, "ncinput_scalars", origin) if scalar_paths
                                        else ([], [], {}, []))
        scalars, sources = open_scalars(
            scalar_names if scalar_names is not None else getattr(mode_cfg, "sample_vars", None),
            (paths, raws), (s_paths, s_raws), u, (u.shape[-2], v.shape[-1]),
            lambda da, found: _scalar(da, u.dims[1] if u.ndim == 4 else None, depth, three_d),
            head=HEAD, time_dims=TIME_DIMS, three_d=three_d)
        z = ("z",)[:top_u.ndim - 3]
        data = {"u": with_dims(top_u, ("time", *z, "y", "xg")),
                "v": with_dims(top_v, ("time", *z, "yg", "x")), **scalars}

        moves = three_d and rd is not None and rd.moves
        if moves:
            eta = _surface_height(raws, getattr(mode_cfg, "var_eta", None), u)
            if eta is None:
                warnings.warn(f"{HEAD}: the layers of the model move with the sea surface (r axes), but "
                              "the files hold no eta: the layers are taken at rest, and the transports "
                              "are off by about eta/H; add the sea surface to the outputs: "
                              f"{_ADD_ETA}", RuntimeWarning, stacklevel=2)
                moves = False
            else:
                data["eta"] = eta
        of_u = next(r for r in raws if u_name in r.variables)
        schedule = of_u.attrs.get("schedule")
        if schedule == MEANS or schedule in _SNAPSHOTS:
            data["u"].attrs["cell_methods"] = f"time: {'mean' if schedule == MEANS else 'point'}"
        for p, r in zip(files(path, "ncinput", HEAD), opened):
            if p in skipped and u_name in r.variables:
                print(_said_of_means(r, skipped[p]))

        coords = {"time": u["time"].variable, "xg": u[ON_U[1]].values, "yg": v[ON_V[0]].values,
                  "x": v[ON_V[1]].values, "y": u[ON_U[0]].values}
        if depth is not None:
            coords["z"] = depth if z else depth[0]
        out = xr.Dataset(data, coords=coords)
        for role, name in (("u", u_name), ("v", v_name)):
            out[role].attrs["name_in_files"] = name
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in opened + v_opened + s_opened])
        if mesh is not None:
            mesh.sides = replace(mesh.sides, moving=None)       # of a dataset opened before
            if moves:
                _decide_moving_layers(out, mesh)
        return out

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of ``data.ncinput_scalars``,
        in the order of their times, with openers that give the times of the run: dated, and without
        the start record of means."""
        origin = _date(config.mesh.options.get("time_origin"), "mesh.time_origin")

        def opener(path, skip):
            opened = open_raw_file(path)
            ds = decode(_dated(opened, origin).isel(time=slice(skip, None)), var, HEAD, TIME_DIMS)
            ds.set_close(opened.close)
            return ds

        for key in ("ncinput", "ncinput_scalars"):
            spec = getattr(config.data, key, "")
            if not spec:
                continue
            paths, raws, skipped, opened = _open(spec, key, origin)
            found = sorted(((_instant(r, var), p) for p, r in zip(paths, raws) if var in r.variables),
                           key=lambda f: f[0])
            for r in opened:
                r.close()
            if found:
                return [(p, partial(opener, p, int(p in skipped))) for _, p in found]
        return []

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        return "side"

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None, keep_gaps=False) -> None:
        """Refuse records of another grid or of the wrong levels, warn of flow through an outer side
        that was taken as a wall, read the first record."""
        if keep_gaps:
            raise ValueError(f"{HEAD}: the speeds of the sea ice cannot be the velocity of the run: "
                             "this reader takes the currents of the model")
        rd, three_d = mesh.reader_data, bool(getattr(mode_cfg, "Fdrift3D", False))
        for name, want in rd.axes.items():
            got = ds[name].values
            if got.shape != want.shape or not np.allclose(got, want, rtol=1e-6, atol=1e-6):
                raise ValueError(f"{HEAD}: the axis {name} of the velocities ({got.size} points from "
                                 f"{got[0]:g} to {got[-1]:g}) is not that of mesh.meshpath ({want.size} "
                                 f"from {want[0]:g} to {want[-1]:g}): files of another grid")
        n, K = ds.sizes.get("z", 0), rd.depth_c.size
        if three_d and n != K:
            raise ValueError(f"{HEAD}: u holds {n or 'no'} of {K} levels; a 3-D run needs all of them")
        if "z" in ds.coords:
            depth = np.atleast_1d(ds["z"].values)
            if not np.allclose(depth, rd.depth_c[:depth.size], rtol=1e-6):
                raise ValueError(f"{HEAD}: the levels of the velocities begin at {depth[0]:g} m, those of "
                                 f"mesh.meshpath at {rd.depth_c[0]:g} m: files of another grid, or not "
                                 "the top level, which a 2-D run uses")
        flow = outer_flow(ds["u"], ds["v"], "west" not in rd.walls)
        shut = {e: int(np.count_nonzero(flow[e][at])) for e, at in rd.walls.items()}
        if any(shut.values()):
            warnings.warn(f"{HEAD}: the speeds are 0 at the edge of the grid in mesh.meshpath, a wall, "
                          "but not in data.ncinput: " + ", ".join(f"{e} {k} sides" for e, k in shut.items() if k)
                          + ". They stay walls; for an open boundary give as mesh.meshpath a file in "
                          "which water crosses it", RuntimeWarning, stacklevel=2)
        OceananigansReader.read_velocities(ds, 0, mesh, mode_cfg)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False) -> VelocityField:
        """One record.  Where the layers move, the speeds are times the thickness of the side now over
        that at rest, so that they carry the transport of the model through the sides at rest."""
        rd, three_d = mesh.reader_data, bool(getattr(mode_cfg, "Fdrift3D", False))
        closed = (np.arange(ds.sizes["z"])[:, None] >= rd.side_levels if three_d
                  else rd.side_levels == 0)
        u = side_speeds(ds, timestep, rd.u_ids, rd.v_ids, None, closed, head=HEAD, three_d=three_d,
                        dtype=np.float32 if velocity_float32 else np.float64,
                        names=velocity_names(mode_cfg))
        stretch = None
        if three_d and mesh.sides.moving is not None:
            stretch = _stretch(ds, timestep, mesh)
            u *= side_stretch(stretch, mesh.sides, "column", weights=np.ones(mesh.n_elements))
        return VelocityField(
            u=u, v=np.empty(0, u.dtype), eta=np.zeros(mesh.n_nodes), uv_layout="side",
            w=_vertical_velocity(u, mesh, mode_cfg) if three_d else None, stretch=stretch,
            scalars=(OceananigansReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land and below the floor."""
        return cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, varnames,
                            bool(getattr(mode_cfg, "Fdrift3D", False)))
