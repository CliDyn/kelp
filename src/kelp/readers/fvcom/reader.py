"""FVCOM reader (``mesh.type: fvcom``): NetCDF output of FVCOM on triangles, 2-D and 3-D.

u and v lie at the centres of the triangles, everything else at the nodes.  The vertical velocity
is ``omega``, the flow through the sigma levels: positive up and in m/s, although its attribute
says s-1 (the model's own tracker, ``mod_lag.F``, divides it by the depth); with
``mode.w_source: continuity`` it is computed from u and v (:mod:`._continuity`).  ``ww`` of the files is
the vertical velocity in space, which also holds the motion along the sloping layers.
"""
from __future__ import annotations

import warnings
from functools import partial
from typing import Optional

import numpy as np
import xarray as xr

from ...core.config import az_kick_runs, kh_field
from ...core.io import VelocityField
from ...core.mesh import Mesh
from .. import _TIME_UNIT_SECONDS, _read_kh_fields, register, resolve_w_sign, set_meshpath
from .._node_streams import NodeStreams, element_areas, elements_to_nodes
from .._records import decode, files, held, join, once, open_raw_file
from .._sides import refuse_other_times
from .._sigma import layer_mean
from .._w_source import ZERO_HINT, no_water_w, w_from_flow
from ._continuity import w_from_continuity
from ._ice import elements_with_ice
from ._mesh import HEAD, load

TIME_DIMS = ("time",)
#: the variables of a file that tell its times, as numbers, texts and steps
CLOCKS = ("time", "Itime", "Itime2", "Times", "iint")
#: arrays over a dimension of their own name, which older versions of xarray refuse; the mesh reads them
LEVELS = ("siglay", "siglev")
#: the speed of the ice in the files, and what says where there is ice
ICE_SPEED, COVER = ("uuice", "vvice"), "aice"
#: 1 where a node is dry, made from ``wet_nodes`` of the files
DRY = "dry_nodes"
#: what the model writes of its horizontal mixing: without the coefficient of the namelist
VISCOFH = "viscofh"
KH_PAIR = ("var_kh_zonal", "var_kh_meridional")
#: (u, v) of the model, the first pair in the files is taken; the depth mean only by its name
PAIRS_2D = (("u", "v"), ("u_surface", "v_surface"))


def _clock(raw: xr.Dataset, path) -> xr.Variable:
    """The times of one file in whole milliseconds since its date, or in seconds without a date.
    ``Itime`` (days since a day) and ``Itime2`` (milliseconds of the day) are exact, ``time`` in days
    is not."""
    if "Itime" in raw.variables and "Itime2" in raw.variables:
        units = str(raw["Itime"].attrs.get("units", ""))
        ms = raw["Itime"].values.astype(np.int64) * 86_400_000 + raw["Itime2"].values.astype(np.int64)
        since = units.partition(" since ")[2].strip()[:10]      # the day alone, whatever its hour
    elif "time" in raw.variables:
        units = str(raw["time"].attrs.get("units", ""))
        unit, _, since = units.partition(" since ")
        seconds = _TIME_UNIT_SECONDS.get(unit.strip().lower())
        if seconds is None:
            raise ValueError(f"{HEAD}: the time of {path} has the units {units!r}; valid: days or seconds since a "
                             "date")
        ms = np.round(raw["time"].values.astype(np.float64) * seconds * 1000.0).astype(np.int64)
        since = since.strip()
    else:
        raise ValueError(f"{HEAD}: {path} has no time (Itime and Itime2, or time)")
    if not since or since.startswith("0.0"):
        return xr.Variable("time", ms / 1000.0, {"units": "seconds"})
    return xr.Variable("time", ms, {"units": f"milliseconds since {since}"})


def _on_time(raw: xr.Dataset, path) -> xr.Dataset:
    clock = _clock(raw, path)
    return raw.drop_vars([n for n in CLOCKS if n in raw.variables]).assign_coords(time=clock)


def _open(spec) -> tuple:
    """The files of ``data.ncinput``: paths, datasets, the files whose first record is left out, the
    open files."""
    paths = files(spec, "ncinput", HEAD)
    opened = [open_raw_file(p, drop=LEVELS) for p in paths]
    return (*once(paths, [_on_time(r, p) for r, p in zip(opened, paths)], HEAD, TIME_DIMS), opened)


def _in_files(raws, name: str) -> bool:
    return any(name in r.variables for r in raws)


def _velocity_names(raws: list, mode_cfg, three_d: bool) -> tuple:
    """``(u, v, turn)``: the names in the files, and whether the speeds lie along the axes of a
    projection and are to be turned."""
    systems = {str(r.attrs.get("CoordinateSystem", "")) for r in raws}
    plane = "Cartesian" in systems
    given = getattr(mode_cfg, "var_u", None), getattr(mode_cfg, "var_v", None)
    if any(given):
        if not all(given):
            raise ValueError(f"{HEAD}: set mode.var_u and mode.var_v together, or neither")
        turned = given[0].endswith("_EAST"), given[1].endswith("_NORTH")
        if turned[0] != turned[1]:
            u, v = given[0].removesuffix("_EAST"), given[1].removesuffix("_NORTH")
            raise ValueError(f"{HEAD}: mode.var_u: {given[0]} and mode.var_v: {given[1]} lie along other axes; set "
                             f"{u}_EAST and {v}_NORTH, or {u} and {v}")
        names = given
    else:
        names = next((p for p in (PAIRS_2D[:1] if three_d else PAIRS_2D) if _in_files(raws, p[0])), PAIRS_2D[0])
    east, north = f"{names[0]}_EAST", f"{names[1]}_NORTH"
    if plane and _in_files(raws, east) and _in_files(raws, north):
        names = east, north
    for which, name in zip("uv", names):
        if not _in_files(raws, name):
            mean = ("; the mean over the depth is ua and va: set mode.var_u and mode.var_v"
                    if not three_d and _in_files(raws, "ua") else "")
            raise ValueError(f"{HEAD}: {name} is not in the files of data.ncinput, which hold "
                             f"{held(raws, lambda v: v.dims[-1:] == ('nele',) and v.dims[0] == 'time')}; set "
                             f"mode.var_{which}{mean}")
    if systems == {""}:
        warnings.warn(f"{HEAD}: the files do not say in which coordinates the model ran (CoordinateSystem); "
                      f"{names[0]} and {names[1]} are taken as the speeds to the east and to the north",
                      RuntimeWarning, stacklevel=2)
    return *names, plane and not names[0].endswith("_EAST")


def _field(raws: list, name: str, what: str, place: str, levels: tuple, hint: str = "") -> xr.DataArray:
    """The variable ``(time[, levels], place)`` of the files; ``levels``: the dimensions of the layers it
    may have, "" for none."""
    if not _in_files(raws, name):
        raise ValueError(f"{HEAD}: {what}: {name} is not in the files of data.ncinput, which hold "
                         f"{held(raws, lambda v: v.dims[:1] == ('time',) and v.dims[-1:] == (place,))}{hint}")
    da = join(raws, name, HEAD, TIME_DIMS)
    middle = da.dims[1] if da.ndim == 3 else ""
    if da.dims[-1] != place or da.ndim not in (2, 3) or middle not in levels:
        valid = " or ".join(str(tuple(d for d in ("time", lev, place) if d)) for lev in levels)
        raise ValueError(f"{HEAD}: {what}: {name} has the dimensions {da.dims}; valid: {valid}")
    return da


def _kh_pair(diffusion) -> list:
    """The variables of the schemes ``em`` and ``m1``, which run in 2-D only."""
    if diffusion is None or not diffusion.enabled or diffusion.scheme not in ("em", "m1"):
        return []
    return [getattr(diffusion, key) for key in KH_PAIR]


def _check_diffusion(diffusion) -> None:
    """Refuse a field of the horizontal diffusivity that the run would not read, or read wrongly."""
    head, both = "numerics.diffusion.", " and ".join(KH_PAIR)
    pair = _kh_pair(diffusion)
    if pair and not all(pair):
        raise ValueError(f"{HEAD}: {head}scheme: {diffusion.scheme} needs the names of its fields: set {both} (one "
                         "name for both where the mixing is the same in all directions)")
    unread = [] if pair else [key for key in KH_PAIR if getattr(diffusion, key)]
    if unread:
        raise ValueError(f"{HEAD}: {head}{unread[0]} is read by scheme: em and m1 only; remove it, or set the scheme")
    if VISCOFH in (*pair, kh_field(diffusion)) and diffusion.var_kh_factor is None:
        raise ValueError(
            f"{HEAD}: {VISCOFH} is not yet a diffusivity: the model writes it without the coefficient of its "
            f"namelist. Set {head}var_kh_factor to HORIZONTAL_MIXING_COEFFICIENT of the run of the model (1.0 only "
            "where it is 1)")


def _refuse_layers_of_none(data: dict, names: dict, mode_cfg) -> None:
    """Refuse ``mode.sigma_layer`` and ``mode.sigma_mean`` of a 2-D run with speeds that have no layers."""
    flat = next((names[c] for c in "uv" if data[c].ndim == 2), None)
    layer = getattr(mode_cfg, "sigma_layer", None)
    if flat is None:
        return
    if layer:
        asked = f"mode.sigma_layer: {layer} asks for a layer below the surface"
    elif getattr(mode_cfg, "sigma_mean", False) and (names["u"], names["v"]) != ("ua", "va"):
        asked = "mode.sigma_mean asks for the mean over the layers"
    else:
        return
    raise ValueError(f"{HEAD}: {asked}, and {flat} has no layers; give files with u and v on siglay, or remove "
                     "the key")


def _one_layer(da: xr.DataArray, mode_cfg) -> xr.DataArray:
    """The layer of a 2-D run; the whole column where its mean is asked for."""
    if da.ndim == 2 or getattr(mode_cfg, "sigma_mean", False):
        return da
    return da.isel({da.dims[1]: getattr(mode_cfg, "sigma_layer", None) or 0})


@register("fvcom")
class FvcomReader(NodeStreams):
    """Reader for the output of one run of FVCOM."""

    STREAM_PLACES = {"node": "node", "nele": "element", "siglay": "layer", "siglev": "interface"}
    STREAM_ICE = ("vice", "vsno")
    _elements_with_ice = staticmethod(elements_with_ice)

    @staticmethod
    def _open_stream_files(paths) -> dict:
        raws = [_on_time(open_raw_file(p, drop=LEVELS), p) for p in paths]
        paths, raws, _ = once(paths, raws, HEAD, TIME_DIMS)
        return {p: xr.decode_cf(r, decode_times=False, decode_coords=False).chunk({"time": 1})
                for p, r in zip(paths, raws)}

    @staticmethod
    def _along_projection(ds) -> bool:
        return str(ds.attrs.get("CoordinateSystem", "")) == "Cartesian"

    @staticmethod
    def _stream_turn(mesh):
        return mesh.reader_data.turn

    @staticmethod
    def load_mesh(mesh_cfg, mode_cfg=None) -> Mesh:
        path = set_meshpath(mesh_cfg, holds="the mesh: an output file of the run")
        for key in ("rotation", "crop_bbox"):
            if getattr(mesh_cfg, key, None) is not None:
                raise ValueError(f"mesh.{key} is not supported by mesh.type fvcom; remove the key")
        return load(files(path, "meshpath", HEAD)[0], mode_cfg, mesh_cfg.r_earth)

    @staticmethod
    def check_run(mesh, config) -> None:
        """Refuse keys this reader does not act on, and rules on a bed that moves; warn where the model
        has thinner water than the run resolves."""
        mode, numerics, grid = config.mode, config.numerics, mesh.reader_data
        bad = [key for key, wrong in (
            ("mode.Vpuls", getattr(mode, "Vpuls", False)),) if wrong]
        if bad:
            raise ValueError(f"mesh.type fvcom does not support {', '.join(bad)}; remove the keys")
        _check_diffusion(numerics.diffusion)
        if mode.Fdrift3D and mode.var_w == "ww":
            raise ValueError("mode.var_w: ww is the vertical velocity in space, which holds the motion along the "
                             "sloping layers; the run needs omega, the flow through the sigma levels: remove "
                             "mode.var_w")
        beach = numerics.beaching
        if beach is not None and beach.enabled:
            if beach.dry_mask_var == "wet_nodes":
                raise ValueError("beaching.dry_mask_var must be above 0.5 where a node is DRY, and wet_nodes is 1 "
                                 f"where it is wet: set beaching.dry_mask_var: {DRY}, which this reader makes "
                                 "from it")
            if grid.moving_bed and {"depth", "stochastic"} & set(beach.criteria):
                raise ValueError(f"{HEAD}: the bed moves in this run of the model (h_morpho), and the beaching "
                                 "criteria depth and stochastic take it at rest; valid: beaching.dry_mask_var: "
                                 f"{DRY}")
        if mode.Fdrift3D and grid.thinnest is not None and grid.thinnest < numerics.Dmin:
            warnings.warn(f"the first record of mesh.meshpath has wet nodes with {grid.thinnest:.3g} m of water, but "
                          f"this run takes every water column as at least numerics.Dmin = {numerics.Dmin:g} m deep: "
                          "particles rise and sink too slowly where it is thinner. Set numerics.Dmin to the least "
                          "depth of the model (MIN_DEPTH in its namelist), and numerics.z0b_min below it",
                          RuntimeWarning, stacklevel=2)

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, mesh=None, diffusion=None,
                     dry_mask_var: Optional[str] = None) -> xr.Dataset:
        """The variables of a run, lazily, on the times of u.

        Parameters
        ----------
        path : str or list of str
            Files or globs, in any order.
        v_path, w_path : None
            Refused: the model writes all variables into one file.
        mode_cfg : ModeConfig, optional
        mesh : Mesh, optional
            The mesh of the run; needed where the speeds are to be turned to east and north.
        diffusion : DiffusionConfig, optional
            ``var_az`` of a 3-D run with the vertical kick is opened too, and the fields of ``em`` and
            ``m1`` in 2-D.
        dry_mask_var : str, optional
            ``beaching.dry_mask_var``.

        Returns
        -------
        xr.Dataset
            ``u``, ``v`` ``(time[, siglay], nele)``, in 3-D ``w (time, siglev, node)``, ``eta (time,
            node)`` where the files hold it, and the sampled variables under their own names.
        """
        for key, value in (("ncinput_v", v_path), ("ncinput_w", w_path)):
            if value:
                raise ValueError(f"data.{key} is not used by mesh.type fvcom: the files of data.ncinput hold u, v "
                                 "and omega; remove it")
        _, raws, _, opened = _open(path)
        three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
        u_name, v_name, turn = _velocity_names(raws, mode_cfg, three_d)
        layers = ("siglay",) if three_d else ("siglay", "")
        data = {"u": _field(raws, u_name, "u", "nele", layers), "v": _field(raws, v_name, "v", "nele", layers)}
        if turn and (mesh is None or mesh.reader_data.turn is None):
            raise ValueError(f"{HEAD}: the model ran in the coordinates of a projection, so {u_name} and {v_name} lie "
                             "along its axes; to turn them to east and north the mesh file must hold x and y of "
                             "the nodes. Give as mesh.meshpath an output file of the run with them")
        names = {"u": u_name, "v": v_name}
        if three_d and not no_water_w(mode_cfg) and not w_from_flow(mode_cfg):
            names["w"] = getattr(mode_cfg, "var_w", None) or "omega"
            data["w"] = _field(raws, names["w"], "the vertical velocity of a 3-D run", "node", ("siglev",),
                               f"; valid: a file with omega, mode.w_source: continuity (computed from u and v), {ZERO_HINT}")
        height = getattr(mode_cfg, "var_eta", None) or "zeta"
        if three_d or _in_files(raws, height):
            names["eta"] = height
            data["eta"] = _field(raws, height, "the sea surface height, with which the layers move", "node", ("",))
        var_az = diffusion.var_az if three_d and az_kick_runs(diffusion) else None
        if var_az:
            data[var_az] = _field(raws, var_az, "diffusion.var_az", "node", ("siglev",))
            if var_az == "km" or "momentum" in str(data[var_az].attrs.get("long_name", "")).lower():
                warnings.warn(f"numerics.diffusion.var_az: {var_az} is a viscosity, the mixing of momentum. "
                              "Particles are mixed like salt and heat: take kh", RuntimeWarning, stacklevel=2)
        for key, name in zip(KH_PAIR, _kh_pair(diffusion)):
            if name and name not in data:
                data[name] = _field(raws, name, f"numerics.diffusion.{key}", "node", ("", "siglay"))
        for name in dict.fromkeys([*(getattr(mode_cfg, "sample_vars", None) or ()),
                                   *([dry_mask_var] if dry_mask_var else [])]):
            if name in data:
                if name in names:
                    raise ValueError(f"{HEAD}: the sampled variable {name!r} is no variable at the nodes of the files")
                continue
            made = name == DRY and not _in_files(raws, DRY)
            da = _field(raws, "wet_nodes" if made else name, f"the sampled variable {name}", "node",
                        ("", "siglay", "siglev"))
            data[name] = 1 - da if made else da
        if u_name == ICE_SPEED[0]:
            what = "the speed of the ice needs the ice cover, which tells it from open water"
            for name in (COVER, *(n for n in FvcomReader.STREAM_ICE if _in_files(raws, n))):
                data.setdefault(name, _field(raws, name, what, "node", ("",)))
        times = data["u"]["time"].values
        for name, da in data.items():
            refuse_other_times(HEAD, names.get(name, name), da["time"].values, u_name, times)
        if not three_d:
            _refuse_layers_of_none(data, names, mode_cfg)
            data = {name: _one_layer(da, mode_cfg) for name, da in data.items()}
        out = xr.Dataset({n: da.variable for n, da in data.items()}, coords={"time": data["u"]["time"].variable})
        for role, name in names.items():
            out[role].attrs["name_in_files"] = name
        if any("average output file" in str(r.attrs.get("title", "")).lower() for r in raws):
            out["u"].attrs["cell_methods"] = "time: mean"
        out.attrs["along_projection"] = int(turn)
        if turn:
            out["v"].attrs["turned"] = "turned to east and north from the axes of the projection of the model"
        out.set_close(lambda: [r.close() for r in opened])
        return out

    @staticmethod
    def variable_files(config, var) -> list:
        """The files of ``data.ncinput`` that hold ``var``, in the order of their times, with openers that
        give the times of the run."""
        paths, raws, skipped, opened = _open(config.data.ncinput)
        if var == "u":
            var = _velocity_names(raws, config.mode, bool(config.mode.Fdrift3D))[0]
        elif var == DRY:
            var = "wet_nodes"

        def opener(path, skip):
            raw = open_raw_file(path, drop=LEVELS)
            ds = decode(_on_time(raw, path).isel(time=slice(skip, None)), var, HEAD, TIME_DIMS)
            ds.set_close(raw.close)
            return ds

        found = sorted(((decode(r, var, HEAD, TIME_DIMS)["time"].values[0], p)
                        for p, r in zip(paths, raws) if var in r.variables), key=lambda f: f[0])
        for r in opened:
            r.close()
        return [(p, partial(opener, p, int(p in skipped))) for _, p in found]

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        """``"node"`` for the speed of the ice, which :meth:`read_velocities` brings to the nodes."""
        return "node" if ds["u"].attrs["name_in_files"] == ICE_SPEED[0] else "element"

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None) -> None:
        """Refuse records of another mesh."""
        grid = mesh.reader_data
        for dim, want in (("nele", mesh.n_elements), ("node", mesh.n_nodes), ("siglay", grid.n_layers),
                          ("siglev", grid.n_layers + 1)):
            if dim in ds.sizes and ds.sizes[dim] != want and (want > 1 or not dim.startswith("sig")):
                raise ValueError(f"{HEAD}: the files of data.ncinput have {dim} = {ds.sizes[dim]}, mesh.meshpath "
                                 f"{want}: files of another mesh")

    @staticmethod
    def check_var_az(mesh, ds, var_az: str, records) -> None:
        """Nothing to refuse: :meth:`open_dataset` takes the field from the nodes and sigma levels only."""

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False) -> VelocityField:
        """One record: u to the east, v to the north, w through the sigma levels, positive down."""
        three_d, dtype = bool(getattr(mode_cfg, "Fdrift3D", False)), np.float32 if velocity_float32 else np.float64
        rec = ds.isel(time=timestep)
        n = mesh.sigma.size                     # the levels in use, after a cut by mode.max_levels

        def read(name, keep=None):
            return np.asarray(rec[name].values[:keep], dtype=np.float64)

        flow = three_d and w_from_flow(mode_cfg)        # then every layer has its part in w
        u, v = (read(c, n - 1) if three_d and not flow else read(c) for c in "uv")
        if u.ndim == 2 and not three_d:
            u, v = layer_mean(u, mesh.sigma), layer_mean(v, mesh.sigma)
        if ds.attrs["along_projection"]:
            a = mesh.reader_data.turn
            u, v = a[0] * u + a[1] * v, a[2] * u + a[3] * v
        layout = FvcomReader.probe_uv_layout(ds)
        if layout == "node":
            extra = {name: read(name) for name in FvcomReader.STREAM_ICE if name in ds}
            weights = element_areas(mesh) * elements_with_ice(read(COVER), extra, u, v, mesh)
            u, v = (elements_to_nodes(a, weights, np.asarray(mesh.elem_nodes), mesh.n_nodes) for a in (u, v))
        w = az = None
        if flow:
            w = w_from_continuity(u, v, np.asarray(mesh.depth) + read("eta"), mesh.reader_data.boxes)[:n]
            u, v = u[:n - 1], v[:n - 1]
        elif three_d:
            w = np.zeros((n, mesh.n_nodes)) if "w" not in ds else (
                resolve_w_sign(ds["w"], mode_cfg, "up") * read("w", n))
        if three_d:
            if az_kick_runs(diffusion) and diffusion.var_az:
                az = read(diffusion.var_az, n)
        kh = [None] * 3
        if pair := _kh_pair(diffusion):
            fields = {name: ("node", layer_mean(a, mesh.sigma) if a.ndim == 2 else a)
                      for name in pair for a in (read(name),)}
            kh = _read_kh_fields(xr.Dataset(fields), 0, mesh, diffusion)
        return VelocityField(
            kh_zonal=kh[0], kh_meridional=kh[1], kh_layout=kh[2],
            u=u.astype(dtype, copy=False), v=v.astype(dtype, copy=False),
            w=None if w is None else w.astype(dtype, copy=False), az=az, uv_layout=layout,
            eta=read("eta") if "eta" in ds else np.zeros(mesh.n_nodes),
            scalars=(FvcomReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
                     if sample_vars else None))

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        """``{name: (N,), (K-1, N) or (K, N)}`` at the nodes; in a 2-D run ``(N,)``."""
        out, n, three_d = {}, mesh.sigma.size, bool(getattr(mode_cfg, "Fdrift3D", False))
        for name in varnames:
            if name not in ds:
                raise ValueError(f"{HEAD}: the sampled variable {name!r} was not opened with the run")
            da = ds[name].isel(time=timestep)
            a = np.asarray(da.values, dtype=np.float64)
            if a.ndim == 2:
                a = a[:n - (da.dims[0] == "siglay")] if three_d else layer_mean(a, mesh.sigma)
            out[name] = np.ascontiguousarray(a)
        return out
