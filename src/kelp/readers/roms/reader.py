"""ROMS reader (``mesh.type: roms``): NetCDF output of ROMS (Rutgers, UCLA) and CROCO, history or
averages, 2-D and 3-D.

Velocities stay on the cell sides (``uv_layout="side"``).  The layers follow the bottom and move
with the sea surface height ``zeta`` (:mod:`._grid`).  The vertical velocity comes from the fluxes
through the sides, as the model computes its own (``omega.F``); ``w`` of the files is another one:
it holds the motion along the sloping layers.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import replace
from functools import partial
from typing import Optional

import numpy as np
import xarray as xr

from ...core.config import az_kick_runs
from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import register, set_meshpath
from .._records import (cell_scalars, decode, files, held, iso_date, join, open_raw_file, open_scalars,
                        side_speeds, uneven_records, with_dims)
from .._sides import (az_at_interfaces, gather, layers_that_move, refuse_other_times, side_stretch,
                      stretch_of_height, velocity_names, vertical_velocity)
from ._grid import HEAD, build_mesh, load_grid

#: the time of a file: the names of its dimension and of its variable
CLOCKS = ("ocean_time", "time", "scrum_time")
TIME_DIMS = ("time",)


def _on_time(raw: xr.Dataset, origin: Optional[str], path) -> xr.Dataset:
    """One file with the dimension and coordinate ``time``.  A clock without a date gets
    ``mesh.time_origin`` as the date of its second 0, or stays in seconds."""
    clocks = [n for n in CLOCKS if n in raw.variables and raw[n].ndim == 1
              and str(raw[n].dims[0]) in CLOCKS]
    if not clocks:
        raise ValueError(f"{HEAD}: {path} has no time ({', '.join(CLOCKS)})")

    def units(name):
        return str(raw[name].attrs.get("units", ""))

    name = next((n for n in clocks if " since " in units(n)), clocks[0])
    clock = raw[name].variable.to_base_variable().copy(deep=False)
    if " since " in units(name):
        if origin:
            raise ValueError(f"{HEAD}: the files hold dates ({units(name)}); remove mesh.time_origin")
    elif origin:
        if not units(name).lower().startswith("sec"):
            raise ValueError(f"{HEAD}: mesh.time_origin needs a time in seconds; {name} of {path} has the "
                             f"units {units(name)!r}")
        clock.attrs = {**clock.attrs, "units": f"seconds since {origin}"}
    dim = clock.dims[0]
    clock.dims = ("time",)
    raw = raw.drop_vars(clocks)
    return (raw if dim == "time" else raw.rename_dims({dim: "time"})).assign_coords(time=clock)


def _once(paths: list, raws: list) -> tuple:
    """The files without a first record that repeats the last time of the file before it: the
    model writes one record at the end of a file and again at the start of the next.
    ``(paths, raws, skipped)``, ``skipped`` the paths of the files cut."""
    ends = []
    for k, r in enumerate(raws):
        name = next((v for v in r.data_vars if r[v].dims[:1] == ("time",) and r[v].size), None)
        if name is not None:
            time = decode(r.isel(time=[0, -1]), name, HEAD, TIME_DIMS)["time"].values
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


def _open(spec, key: str, origin: Optional[str]) -> tuple:
    """The files of ``data.<key>``: paths, datasets, the files whose first record is left out, the open
    files."""
    paths = files(spec, key, HEAD)
    opened = [open_raw_file(p) for p in paths]
    return (*_once(paths, [_on_time(r, origin, p) for r, p in zip(opened, paths)]), opened)


def _find(raws: list, which: str, given: Optional[str], hint: str = "") -> str:
    """The name of u or v in the files: the configured one, else ``which`` itself."""
    name, axis, dim = given or which, *{"u": (-1, "xi_u"), "v": (-2, "eta_v")}[which]
    if any(name in r.variables for r in raws):
        return name
    if given and any(which in r.variables for r in raws):
        raise ValueError(f"{HEAD}: mode.var_{which}: {name} is not in the files. They hold {which}, the "
                         f"speed of the model on the cell sides, which this reader takes: remove "
                         "mode.var_u and mode.var_v")
    on_sides = held(raws, lambda v: v.ndim > 2 and v.dims[axis] == dim)
    raise ValueError(f"{HEAD}: {name} is not in the files, which hold {on_sides}; set mode.var_{which}{hint}")


def _check_mixing(raws: list, own_raws: list, var_az: str) -> None:
    """The variable of ``diffusion.var_az``: refused where no file holds it, a warning where it is the
    mixing of momentum."""
    raws = [*raws, *own_raws]
    fit = " or ".join(n for n in ("AKs", "AKt") if any(n in r.variables for r in raws))
    da = next((r[var_az] for r in raws if var_az in r.variables), None)
    if da is None:
        on_faces = held(raws, lambda v: v.ndim == 4 and str(v.dims[1]).startswith("s_w"))
        raise ValueError(f"{HEAD}: diffusion.var_az: {var_az} is not in the files of data.ncinput"
                         f"{' and data.ncinput_scalars' if own_raws else ''}, which hold {on_faces}; "
                         + (f"take {fit}" if fit else "take the constant az_const instead"))
    if var_az == "AKv" or "viscosity" in f"{var_az} {da.attrs.get('long_name', '')}".lower():
        warnings.warn(f"numerics.diffusion.var_az: {var_az} is a viscosity, the mixing of momentum. "
                      "Particles are mixed like salt and heat, by "
                      + (f"{fit}, which these files hold: take {fit}" if fit else
                         "AKs or AKt, which these files do not hold"), RuntimeWarning, stacklevel=2)


def _top_first(da: xr.DataArray, three_d: bool) -> xr.DataArray:
    """The files begin at the bottom.  In a 2-D run the top layer alone."""
    if da.ndim == 3:
        return da
    return da.isel({da.dims[1]: slice(None, None, -1) if three_d else -1})


def _scalar(da: xr.DataArray, cells: tuple, n_layers: Optional[int], three_d: bool) -> xr.Variable:
    """A sampled variable ``(time[, z], y, x)``; refused unless it lies at the rho points."""
    if da.shape[-2:] != cells or da.ndim not in (3, 4):
        raise ValueError(f"{HEAD}: {da.name} {da.dims} {da.shape} does not lie at the rho points "
                         f"{cells}; only variables of the cells can be sampled")
    if da.ndim == 4 and (str(da.dims[1]).startswith("s_w") or da.shape[1] != (n_layers or da.shape[1])):
        raise ValueError(f"{HEAD}: {da.name} {da.dims} lies on the interfaces of the layers, or has not "
                         f"those of u; only variables at the rho points can be sampled")
    da = _top_first(da, three_d)
    return with_dims(da, ("time", "z", "y", "x")[:da.ndim - 2] + ("y", "x"))


def _diffusivity(da: xr.DataArray, cells: tuple, n_layers: int, three_d: bool) -> xr.Variable:
    """``diffusion.var_az``, ``(time, z_az, y, x)``; refused unless it lies on the interfaces."""
    if da.ndim != 4 or da.shape[1:] != (n_layers + 1, *cells):
        raise ValueError(f"{HEAD}: diffusion.var_az: {da.name} {da.dims} {da.shape} does not lie on the "
                         f"interfaces of the layers, (s_w, eta_rho, xi_rho) = {(n_layers + 1, *cells)}; A_z of "
                         "this model is AKs or AKt")
    return with_dims(_top_first(da, three_d), ("time", "z_az", "y", "x"))


def _surface_height(raws: list, given: Optional[str], u: xr.DataArray, cells: tuple) -> xr.Variable:
    """The sea surface height ``(time, y, x)`` on the times of u."""
    name = given or "zeta"
    if not any(name in r.variables for r in raws):
        raise ValueError(f"{HEAD}: a 3-D run needs the sea surface height, with which the layers move: "
                         f"{name} is not in the files of data.ncinput, which hold "
                         + held(raws, lambda v: v.ndim == 3 and v.shape[1:] == cells)
                         + ("" if given else "; set mode.var_eta for another name"))
    da = join(raws, name, HEAD, TIME_DIMS)
    if da.shape[1:] != cells:
        raise ValueError(f"{HEAD}: {name} {da.dims} {da.shape} is no sea surface height at the rho points "
                         f"{cells}")
    refuse_other_times(HEAD, name, da["time"].values, u.name, u["time"].values)
    return with_dims(da, ("time", "y", "x"))


def _stretch(ds: xr.Dataset, timestep: int, mesh: Mesh) -> tuple:
    """``J = 1 + zeta / h`` in one record: of every cell, 1 on land, and of the rho points behind
    the rim (:class:`~._grid.Rim`)."""
    rd, record = mesh.reader_data, ds["time"].values[timestep]
    eta = ds["eta"].isel(time=timestep).values.reshape(-1)
    J = stretch_of_height(eta[rd.cells[:mesh.sides.n_wet]], mesh.sides, HEAD, record, mesh)
    on_land = np.isinf(rd.rim.h)
    outer = np.where(on_land, 1.0, 1.0 + eta[rd.rim.outside].astype(np.float64) / rd.rim.h)
    bad = ~(np.isfinite(outer) & (outer > 0))
    if bad.any():
        raise ValueError(f"{HEAD}: the sea surface is no number above the floor at "
                         f"{np.count_nonzero(bad)} points of the edge of the grid in the record of {record}")
    return J, outer


def _side_stretch(J: np.ndarray, outer: np.ndarray, mesh: Mesh) -> np.ndarray:
    """The thickness of the sides over that at rest, ``(K, S)``: the plain mean of the two rho points
    (``set_massflux.F``), at the rim with the point outside the mesh."""
    out = side_stretch(J, mesh.sides, "layer", weights=np.ones(mesh.n_elements))
    rim = mesh.reader_data.rim
    out[:, rim.sides] = rim.part * J[rim.inside] + (1.0 - rim.part) * outer
    return out


@register("roms")
class RomsReader:
    """Reader for the output of one run of ROMS or CROCO."""

    @staticmethod
    def load_mesh(mesh_cfg, mode_cfg=None, data_cfg=None) -> Mesh:
        if mesh_cfg.crop_bbox is not None:
            raise ValueError("mesh.crop_bbox is not supported by mesh.type roms; cut the files")
        from ...core.rotation import euler_matrix, rotate_lonlat
        from ..fesom2 import _resolve_rotation_angles
        path = set_meshpath(mesh_cfg, holds="the grid: a history or grid file of the run")
        options = mesh_cfg.options
        grid = load_grid(path, data_cfg, three_d=bool(getattr(mode_cfg, "Fdrift3D", False)),
                         var_u=getattr(mode_cfg, "var_u", None), var_v=getattr(mode_cfg, "var_v", None),
                         transform=options.get("vertical_transform"))
        angles = _resolve_rotation_angles(mesh_cfg)
        mesh = build_mesh(
            grid, "roms", r_earth=mesh_cfg.r_earth,
            # points only: the speeds are normal to the sides in any frame
            rotate=None if angles is None else lambda lon, lat: rotate_lonlat(lon, lat, euler_matrix(*angles)),
            time_origin=iso_date(options.get("time_origin"), "mesh.time_origin", HEAD))
        mesh.rotation_angles = angles
        return mesh

    @staticmethod
    def mesh_layout(mesh) -> str:
        return mesh.reader_data.layout

    @staticmethod
    def check_run(mesh, config) -> None:
        """Refuse the keys of ``mode`` this reader does not act on; ``sigma_layer: 0`` too, which is
        the layer at the bottom in the files and the top one in KELP."""
        mode = config.mode
        bad = [f"mode.{key}" for key, wrong in (
            ("sigma_layer", mode.sigma_layer is not None), ("sigma_mean", mode.sigma_mean),
            ("var_w", mode.var_w), ("w_positive", mode.w_positive != "auto")) if wrong]
        if bad:
            raise ValueError(f"mesh.type roms does not support {', '.join(bad)}: a 2-D run uses the top "
                             "layer, and W comes from the fluxes of u and v (w of the files holds the "
                             "motion along the sloping layers); remove the keys")

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, scalar_paths=None,
                     scalar_names=None, mesh=None, diffusion=None) -> xr.Dataset:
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
            The mesh of the run; in 3-D ``mesh.sides.moving`` is set for this dataset.
        diffusion : DiffusionConfig, optional
            ``var_az`` of a 3-D run with the vertical kick is opened too.

        Returns
        -------
        xr.Dataset
            ``u (time[, z], y, xu)``, ``v (time[, z], yv, x)``, the scalars ``(time[, z], y, x)`` under
            their own names, ``var_az (time, z_az, y, x)`` and, in 3-D, ``eta (time, y, x)``: all points
            of the files, the top layer first, in a 2-D run alone.
        """
        if w_path:
            raise ValueError("data.ncinput_w is not used by mesh.type roms: W comes from the fluxes of u "
                             "and v; remove it")
        origin = None if mesh is None else mesh.reader_data.time_origin
        paths, raws, _, opened = _open(path, "ncinput", origin)
        _, v_raws, _, v_opened = _open(v_path, "ncinput_v", origin) if v_path else (paths, raws, (), [])
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        u_name = _find(raws, "u", getattr(mode_cfg, "var_u", None))
        v_name = _find(v_raws, "v", getattr(mode_cfg, "var_v", None),
                       "" if v_path else "; where v has files of its own, set data.ncinput_v")
        u, v = (join(r, n, HEAD, TIME_DIMS, three_d) for r, n in ((raws, u_name), (v_raws, v_name)))
        ny, nx = cells = u.shape[-2], v.shape[-1]
        if (u.shape[-1], v.shape[-2]) != (nx - 1, ny - 1) or u.ndim not in (3, 4) or u.shape[1:-2] != v.shape[1:-2]:
            raise ValueError(f"{HEAD}: {u_name} {u.dims} {u.shape} and {v_name} {v.dims} {v.shape} do not lie "
                             "between the rho points; the reader needs the speeds of the model on the cell "
                             "sides, u (eta_rho, xi_u) and v (eta_v, xi_rho)")
        refuse_other_times(HEAD, v_name, v["time"].values, u_name, u["time"].values)
        s_paths, s_raws, _, s_opened = (_open(scalar_paths, "ncinput_scalars", origin) if scalar_paths
                                        else ([], [], (), []))
        sampled = list(getattr(mode_cfg, "sample_vars", None) or ())
        var_az = diffusion.var_az if three_d and az_kick_runs(diffusion) else None
        if var_az:
            _check_mixing(raws, s_raws, var_az)
        n_layers = u.shape[1] if u.ndim == 4 else None

        def take(da, found):
            if da.name == var_az and var_az not in sampled:
                return _diffusivity(da, cells, n_layers or 0, three_d)
            return _scalar(da, cells, n_layers, three_d)

        names = sampled if scalar_names is None else list(scalar_names)
        scalars, sources = open_scalars(
            names + ([var_az] if var_az else []), (paths, raws), (s_paths, s_raws), u, cells, take,
            head=HEAD, time_dims=TIME_DIMS, three_d=three_d)

        z = ("z",) if u.ndim == 4 and three_d else ()
        data = {"u": with_dims(_top_first(u, three_d), ("time", *z, "y", "xu")),
                "v": with_dims(_top_first(v, three_d), ("time", *z, "yv", "x")), **scalars}
        if three_d:
            data["eta"] = _surface_height(raws, getattr(mode_cfg, "var_eta", None), u, cells)
        out = xr.Dataset(data, coords={"time": u["time"].variable})
        for role, name in (("u", u_name), ("v", v_name)):
            out[role].attrs["name_in_files"] = name
        if sources:
            out.attrs["scalar_sources"] = json.dumps(sources)
        out.set_close(lambda: [r.close() for r in opened + v_opened + s_opened])
        if mesh is not None:
            RomsReader._refuse_other_shape(out, mesh, three_d)
            moving = None
            if three_d:
                n = out.sizes["time"]
                moving = layers_that_move([_stretch(out, k, mesh)[0] for k in uneven_records(n)], n, "layer",
                                          "plain mean of the two cells in each layer")
            mesh.sides = replace(mesh.sides, moving=moving)
        return out

    @staticmethod
    def _refuse_other_shape(ds, mesh, three_d: bool) -> None:
        """The records must be those of the grid of ``mesh.meshpath``."""
        rd, got = mesh.reader_data, (ds.sizes["y"], ds.sizes["x"])
        if got != rd.shape:
            raise ValueError(f"{HEAD}: the velocities have {got} rho points, mesh.meshpath {rd.shape}: files "
                             "of another grid")
        if three_d and ds.sizes.get("z", 0) != rd.n_layers:
            raise ValueError(f"{HEAD}: u holds {ds.sizes.get('z', 'no')} of {rd.n_layers} layers; a 3-D run "
                             "needs all of them")

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, else those of ``data.ncinput_scalars``,
        in the order of their times, with openers that give the times of the run."""
        origin = iso_date(config.mesh.options.get("time_origin"), "mesh.time_origin", HEAD)
        if var == "u":
            var = getattr(getattr(config, "mode", None), "var_u", None) or var

        def opener(path, skip):
            opened = open_raw_file(path)
            ds = decode(_on_time(opened, origin, path).isel(time=slice(skip, None)), var, HEAD, TIME_DIMS)
            ds.set_close(opened.close)
            return ds

        for key in ("ncinput", "ncinput_scalars"):
            spec = getattr(config.data, key, "")
            if not spec:
                continue
            paths, raws, skipped, opened = _open(spec, key, origin)
            found = sorted(((decode(r, var, HEAD, TIME_DIMS)["time"].values[0], p)
                            for p, r in zip(paths, raws) if var in r.variables), key=lambda f: f[0])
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
        """Refuse records of another grid, read the first record."""
        if keep_gaps:
            raise ValueError(f"{HEAD}: the speeds of the sea ice cannot be the velocity of the run: "
                             "this reader takes the currents of the model")
        RomsReader._refuse_other_shape(ds, mesh, bool(getattr(mode_cfg, "Fdrift3D", False)))
        RomsReader.read_velocities(ds, 0, mesh, mode_cfg)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False) -> VelocityField:
        """One record.  The speeds of a 3-D run are times the thickness of the side now over that at
        rest, so that they carry the transport of the model through the sides at rest.  Refused where
        water crosses a side of land that is not known as a river."""
        rd, three_d = mesh.reader_data, bool(getattr(mode_cfg, "Fdrift3D", False))

        def no_other_river(speeds):
            n = np.count_nonzero(np.nan_to_num(np.atleast_2d(speeds)[:, rd.walls]).any(axis=0))
            if n:
                raise ValueError(
                    f"{HEAD}: water crosses {n} sides of land in the record of {ds['time'].values[timestep]}, rivers "
                    "(LuvSrc) without a flow in the up to six records in which this reader looks for them: "
                    "give as mesh.meshpath a history file of the run in which all its rivers flow; one record "
                    "is enough")

        closed = np.broadcast_to(rd.closed, (rd.n_layers, rd.closed.size)) if three_d else rd.closed
        u = side_speeds(ds, timestep, rd.u_ids, rd.v_ids, None, closed, head=HEAD, three_d=three_d,
                        dtype=np.float32 if velocity_float32 else np.float64,
                        names=velocity_names(mode_cfg), look=no_other_river)
        stretch = None
        if three_d:
            stretch, outer = _stretch(ds, timestep, mesh)
            u *= _side_stretch(stretch, outer, mesh)
        var_az = diffusion.var_az if three_d and az_kick_runs(diffusion) else None
        return VelocityField(
            u=u, v=np.empty(0, u.dtype), eta=np.zeros(mesh.n_nodes), uv_layout="side",
            az=RomsReader._az_field(ds, timestep, mesh, var_az) if var_az else None,
            w=vertical_velocity(u, mesh.sides, mode_cfg) if three_d else None, stretch=stretch,
            scalars=(RomsReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def check_var_az(mesh, ds, var_az: str, records) -> None:
        """Refuse a diffusivity without a number in the water at one of ``records``, the first ones of the
        run."""
        for record in records:
            RomsReader._az_field(ds, record, mesh, var_az)

    @staticmethod
    def _az_field(ds, timestep, mesh, var_az: str) -> np.ndarray:
        """``VelocityField.az`` of one record (:func:`~kelp.readers._sides.az_at_interfaces`)."""
        rec = ds[var_az].isel(time=timestep).values
        return az_at_interfaces(gather(rec.reshape(len(rec), -1), mesh.reader_data.cells[:mesh.sides.n_wet]),
                                mesh.sides, var_az, f"the record of {ds['time'].values[timestep]}")

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """The values of the wet cells, NaN on land."""
        return cell_scalars(ds, timestep, mesh.reader_data.cells, mesh.sides.cell_levels, varnames,
                            bool(getattr(mode_cfg, "Fdrift3D", False)))
