"""Reader registry for model-specific mesh and velocity I/O.

Each reader module must provide:
    load_mesh(mesh_cfg[, mode_cfg][, data_cfg]) -> Mesh
        :func:`load_run_mesh` passes the sections of the run whose names stand in the signature;
    open_dataset(path) -> xr.Dataset
    read_velocities(ds, timestep, mesh, mode) -> VelocityField

A reader may also provide the optional staticmethod
    read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None)
        -> {name: (N,) | (K-1, N) | (K, N) float64}
returning node-based scalar fields (vertical dim trimmed to ``mesh.sigma``)
for trajectory sampling; ``read_velocities`` attaches them to
``VelocityField.scalars`` when given a ``sample_vars`` list.

A reader may also provide the optional hook
    prepare(mesh, ds[, *, mode_cfg=None]) -> None
that checks a dataset against the mesh; every entry of a run (and ``kelp
info``) calls it through :func:`_prepare_dataset`, which passes the run's
mode to a hook whose signature names ``mode_cfg``.  A reader that resolves
what time each record represents (``_READER_RESOLVES_TIME``) takes the
``data.time_*`` stamp options as ``open_dataset`` keywords
(:func:`_time_option_kwargs`); for every other reader
:func:`apply_time_options` resolves the opened dataset's ``time`` coordinate
from them (:func:`_open_run_dataset` applies it once, at the open).  A reader
that opens only the variables a run consumes (``_READER_OPENS_CONSUMED``)
takes the beaching dry mask (:func:`_dry_mask_kwargs`).

More optional staticmethods; a reader without them needs no change:
    check_run(mesh, config) -> None
        raises for a run the reader does not support, before the dataset is
        opened (:func:`kelp.side_checks.refuse_run`);
    mesh_layout(mesh) -> str or None
        one line on how the grid was read, for ``kelp info`` and the global
        attribute ``mesh_layout`` of the trajectory file;
    velocity_variables(ds, mode_cfg) -> (u, v, w)
        the names of the velocities in the opened dataset, for the line ``Velocity:`` of
        a run and ``kelp info``; a reader that opens them as ``u``, ``v`` and ``w`` sets
        their attribute ``name_in_files`` instead (:mod:`kelp.readers._velocities`);
    variable_files(config, var) -> [(path, opener)]
        the files whose time axis is the record axis of ``var``, in time order,
        where that is not simply ``data.ncinput``; each opener gives a dataset
        with the time dimension named ``time``; ``"u"`` is the run's velocity where
        ``mode.var_u`` is not set, whatever its name in the files;
    check_var_az(mesh, ds, var_az, records) -> None
        raises for a variable of ``diffusion.var_az`` the reader cannot take as the
        vertical diffusivity; ``records`` are the starting records of the run
        (:func:`check_az_source`).  With a parameter ``mode_cfg`` it gets the mode of the run.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import functools
import gc
import inspect
import re
import warnings

import numpy as np

from ..core.config import kh_factor, kh_field

if TYPE_CHECKING:
    import xarray as xr

    from ._declare import ReaderDeclaration
    from .fesom14._timeaxis import TimeOptions

_READERS = {}
#: the declarations given to ``register`` or loaded by ``_declare.declaration``
_DECLARATIONS: Dict[str, ReaderDeclaration] = {}


def register(name: str, declaration: Optional[ReaderDeclaration] = None):
    """Decorator to register a reader module by model name, with what it
    declares (:mod:`kelp.readers._declare`) unless its row of
    ``_KNOWN_READERS`` names a module for that."""
    def decorator(cls):
        _READERS[name] = cls
        if declaration is not None:
            _DECLARATIONS[name] = declaration
        return cls
    return decorator


#: reader modules imported on first use by ``get_reader``; a pair: the reader
#: module and the light module of its declaration
_KNOWN_READERS = {"fesomc": (".fesomc", "._fesomc_declare"),
                  "fesom2": (".fesom2", "._fesom2_declare"),
                  "nemo": (".nemo.reader", ".nemo._declare"),
                  "mitgcm": (".mitgcm.reader", ".mitgcm._declare"),
                  "oceananigans": (".oceananigans.reader", ".oceananigans._declare"),
                  "lonlat_centre": (".lonlat_centre.reader", ".lonlat_centre._declare"),
                  "roms": (".roms.reader", ".roms._declare"),
                  "mom6": (".mom6.reader", ".mom6._declare"),
                  "fvcom": (".fvcom.reader", ".fvcom._declare"),
                  "icon": (".icon.reader", ".icon._declare"),
                  "healpix": (".healpix", "._healpix_declare"),
                  "fesom14": (".fesom14", "._fesom14_declare"),
                  "cf_latlon": ".cf_latlon"}


def no_reader_text(name: str) -> str:
    """The refusal of a name without a reader."""
    available = ", ".join(sorted(set(_READERS) | set(_KNOWN_READERS)))
    return (f"No reader registered for '{name}'. Available: {available}. The module of a "
            "reader outside the package must be imported before the configuration is read "
            "(docs/writing_a_cgrid_reader.md)")


def get_reader(name: str):
    """Get a registered reader by model name.

    Parameters
    ----------
    name : str
        Model name, e.g. "fesomc" or "fesom2".

    Returns
    -------
    Reader class with load_mesh, open_dataset, read_velocities methods.

    Raises
    ------
    KeyError
        If no reader is registered for the given name.
    """
    if name not in _READERS:
        # Auto-import known reader modules
        if name in _KNOWN_READERS:
            import importlib
            row = _KNOWN_READERS[name]
            importlib.import_module(row[0] if isinstance(row, tuple) else row, package=__name__)
    if name not in _READERS:
        raise KeyError(no_reader_text(name))
    return _READERS[name]


def stream_reader_names() -> list:
    """The readers that ``data.aux_streams`` can name: those with ``open_stream``."""
    return [n for n in sorted(set(_READERS) | set(_KNOWN_READERS)) if hasattr(get_reader(n), "open_stream")]


def refuse_stream_only(reader, name: str) -> None:
    """Refuse a reader that reads auxiliary streams only (``stream_only =
    True``, e.g. ``cf_latlon``) as the reader of ``mesh.type``.

    Raises
    ------
    ValueError
        ``mesh.type: <name> reads auxiliary streams only; ...``.
    """
    if getattr(reader, "stream_only", False):
        raise ValueError(
            f"mesh.type: {name} reads auxiliary streams only; name it as the reader of a "
            "stream under data.aux_streams and set mesh.type to the model of the run's own "
            "velocity data")


def mesh_reader(name: str):
    """The reader of ``mesh.type``: :func:`get_reader`, then
    :func:`refuse_stream_only`.

    Raises
    ------
    KeyError
        No reader of that name (the message of :func:`get_reader`).
    ValueError
        A stream-only reader.
    """
    reader = get_reader(name)
    refuse_stream_only(reader, name)
    return reader


def load_run_mesh(reader, config):
    """The mesh of a run: ``reader.load_mesh(config.mesh)``, for every entry that opens a run.

    A ``load_mesh`` whose signature names ``mode_cfg`` or ``data_cfg`` gets ``config.mode`` or
    ``config.data`` by keyword: a mesh may depend on what is read (the wet cells of a layer), or
    be described by the files of the velocities.  In a run of icebergs alone nothing looks below
    an ice shelf: the mesh says so (:func:`kelp.numerics.ceiling.layers_to_fill`).

    First the files of an earlier run in this process are let go.  Functions that refer to each
    other keep its auxiliary streams open until the garbage collector comes, and xarray 2026.12
    gives the data of the old file to all who open its path as long as one opening is alive, also
    when another file lies there now.
    """
    gc.collect()
    takes = inspect.signature(reader.load_mesh).parameters
    more = {key: getattr(config, section)
            for key, section in (("mode_cfg", "mode"), ("data_cfg", "data")) if key in takes}
    mesh = reader.load_mesh(config.mesh, **more)
    if set(config.modules or ()) == {"iceberg"}:
        mesh.metadata["ice_as_read"] = True
    return mesh


def set_meshpath(mesh_cfg, holds: str = "") -> str:
    """``mesh.meshpath``, for the readers that need it: refused when empty, before a
    file library (or the working directory) is asked for ``""``, and as a list; ``holds``
    says what the one file must hold."""
    if isinstance(mesh_cfg.meshpath, (list, tuple)):
        raise ValueError(f"mesh.meshpath is a list of {len(mesh_cfg.meshpath)} files, and the mesh "
                         "is read from one file" + (f", which must hold {holds}" if holds else "")
                         + ": put the variables of the list into one file")
    path = str(mesh_cfg.meshpath or "")
    if not path.strip():
        raise ValueError("mesh.meshpath is not set: give the mesh or grid file of the model run")
    return path


def _prepare_dataset(reader, mesh, ds, mode=None, *, ice: bool = False) -> None:
    """Run the reader's optional ``prepare(mesh, ds[, *, mode_cfg][, keep_gaps])`` hook.

    A hook whose signature has a parameter named ``mode_cfg`` (the
    convention of ``load_mesh``) gets ``mode`` — the run's ``ModeConfig``
    — by keyword; every other hook is called with ``(mesh, ds)``, so
    two-argument hooks work as before.  A call without a mode passes
    ``mode_cfg=None``, with which such a hook checks nothing that needs
    the mode (the HEALPix hook checks u, v and w of a 3-D run).  ``ice``: the
    run's own velocity is that of the sea ice (``ResolvedModules.primary_mask``);
    a hook with a parameter ``keep_gaps``, that of ``read_velocities``, gets it
    as True.

    The hook runs at every call: the engine keeps no record of what a mesh
    was prepared for (no dataset token, no level table, bed or reader
    stamp) and writes nothing into ``ds.attrs`` or ``mesh.metadata`` for
    it, so whatever the mesh, the dataset, the kept levels or the reader
    of this call, the hook sees exactly them.  ``run_single_realization``
    calls it at its entry, after the ``max_levels`` cut (the hook sees the
    levels in use): once per realization.  ``run_tracking`` calls it once
    more, right after ``open_dataset``, so a refusal of the hook comes
    before the sampling probes and before any output file exists; ``kelp
    info`` calls it once, after ``open_dataset``, as a run does.  A hook
    that raises leaves nothing behind in the engine.  Readers without the
    hook: nothing happens.  It lives next to the registry, not in
    ``tracking``, so that ``kelp info`` does not import the integrators.
    """
    prep = getattr(reader, "prepare", None)
    if prep is None:
        return
    takes = inspect.signature(prep).parameters
    kw = {"mode_cfg": mode} if "mode_cfg" in takes else {}
    if ice and "keep_gaps" in takes:
        kw["keep_gaps"] = True
    prep(mesh, ds, **kw)


def ice_read_kwargs(reader, mesh, *, conc_var: Optional[str] = None, floor: float = 0.0,
                    scale: float = 1.0, thick_var: Optional[str] = None,
                    thick_is_volume: bool = False) -> dict:
    """The keywords of ``read_velocities`` where the velocity of the run is that of the sea ice.

    A reader with a hook of this name gives them; any other one on velocities at cell sides
    leaves a side without a number as it is (``keep_gaps``).

    Parameters
    ----------
    reader, mesh
        Of the run.
    conc_var : str, optional
        The concentration; None: not decided yet, the hook is not asked.
    floor, scale : float
        The concentration (as a fraction) from which a place has ice, and the factor that makes
        a fraction of the values in the files.
    thick_var, thick_is_volume
        The thickness of the ice, or its volume per area.
    """
    hook = getattr(reader, "ice_read_kwargs", None)
    if hook is not None and conc_var is not None:
        return hook(conc_var=conc_var, floor=float(floor), scale=float(scale), thick_var=thick_var,
                    thick_is_volume=thick_is_volume)
    return {"keep_gaps": True} if mesh.sides is not None else {}


def _apply_max_levels(mesh, mode, verbose: bool = False) -> None:
    """Cut ``mesh.sigma`` to ``mode.max_levels`` interfaces from the surface.

    The uncut table is kept once in ``mesh.metadata["sigma_full"]`` and
    every cut is taken from it, so calls with different limits on one mesh
    (direct ``run_single_realization`` entries) each get their own table;
    ``max_levels`` None restores the full table of a mesh cut earlier.  A
    call that leaves the table as it is keeps the very array object, so a
    depth-point table built for it stays valid.  On a mesh never cut, None
    changes nothing and stores nothing.  It lives next to the registry, not
    in ``tracking``, so that ``kelp info`` cuts as a run does without
    importing the integrators (``_open_run_dataset``).

    Raises
    ------
    ValueError
        ``max_levels < 2`` in 3-D mode; ``sigma_mean`` over a cut column on sigma layers; a cut of
        levels that differ from node to node.
    """
    max_levels = getattr(mode, "max_levels", None)
    md = getattr(mesh, "metadata", None)
    if md is None:
        md = {}
    full = md.get("sigma_full")
    sig = mesh.sigma
    if full is not None and not (
            sig is full or (sig.size <= full.size
                            and np.array_equal(sig, full[:sig.size]))):
        # the table was replaced by someone else since: it is the new full
        full = None
        md.pop("sigma_full", None)
    if max_levels is None:
        if full is not None and sig.size != full.size:
            mesh.sigma = full
        return
    if full is None and sig.size == 0:
        return
    if getattr(mode, "Fdrift3D", False) and max_levels < 2:
        raise ValueError(
            f"max_levels must be >= 2 in 3D mode, got {max_levels}"
        )
    if full is None:
        full = sig
        if getattr(mesh, "metadata", None) is None:
            mesh.metadata = md
        md["sigma_full"] = full
    keep = min(int(max_levels), full.size)
    if (keep < full.size and getattr(mesh, "vertical_coord", "zlevel") == "sigma"
            and getattr(mode, "sigma_mean", False)):
        raise ValueError(
            f"mode.sigma_mean is the mean over all {full.size - 1} layers, and mode.max_levels: {max_levels} would "
            f"keep {max(keep - 1, 0)} of them; remove mode.max_levels")
    if keep < full.size and getattr(mesh, "sigma_nodes", None) is not None:
        raise ValueError(
            "the sigma levels of this run of the model differ from node to node, and there "
            f"mode.max_levels: {max_levels} (of {full.size}) would end the fields at another depth at every "
            "node. Valid: remove mode.max_levels")
    if sig.size != keep:
        mesh.sigma = full[:keep]
    if verbose:
        if getattr(mesh, "vertical_coord", "zlevel") == "sigma":
            print(f"Vertical interfaces limited to {keep} (sigma mesh)")
        else:
            print(f"Depth levels limited to {keep} "
                  f"(max depth {mesh.sigma[-1]:.1f}m)")


def _refuse_eta_file(reader, config) -> None:
    """Refuse ``data.ncinput_eta`` for a reader whose ``open_dataset`` has no ``eta_path``."""
    if "eta_path" not in inspect.signature(reader.open_dataset).parameters:
        raise ValueError(f"data.ncinput_eta: the reader of mesh.type {config.mesh.type!r} takes "
                         "no separate file for the sea surface height; remove the key")


def _refuse_lists(reader, config) -> None:
    """Refuse a list in ``data.ncinput*`` for a reader that takes one path in each
    (``one_path`` of the reader class: what that path may be)."""
    valid = getattr(reader, "one_path", None)
    if valid is None:
        return
    for key in ("ncinput", "ncinput_v", "ncinput_w", "ncinput_eta"):
        given = getattr(config.data, key, "")
        if isinstance(given, (list, tuple)):
            if key == "ncinput_eta":
                _refuse_eta_file(reader, config)
            raise ValueError(f"data.{key} takes {valid} (mesh.type {config.mesh.type!r}), got a list "
                             f"({list(given)!r})")


def _open_run_dataset(reader, mesh, config, verbose: bool = False, *,
                      extra_vars: Sequence[str] = (),
                      passive_vars: Sequence[str] = ()):
    """Cut the levels and open the dataset as a run does.

    One place for ``run_tracking`` and ``kelp info``: ``mode.max_levels``
    is applied to ``mesh.sigma`` (:func:`_apply_max_levels`), then
    ``open_dataset`` gets ``data.ncinput`` with the separate v / w paths and
    only the keywords that are set — ``eta_path`` (``data.ncinput_eta``;
    only readers with a separate surface-elevation store accept it, another
    reader fails loudly naming it), ``scalar_paths`` / ``scalar_names``
    (``data.ncinput_scalars``, refused before anything is cut or opened for a
    reader that does not declare ``scalar_files`` — with
    :func:`_scalar_names`, and ``diffusion.var_az`` in a 3-D run whose reader
    reads that field), the diffusion block for a ``var_az`` field (a
    reader whose ``open_dataset`` has a parameter ``diffusion``), the mesh (one with a
    parameter ``mesh``: it decides there whether the layers of the run move and sets
    ``mesh.sides.moving``), the stamp options
    (:func:`_time_option_kwargs`) and
    the beaching dry mask (:func:`_dry_mask_kwargs`) — so the other
    readers' signatures stay untouched.  The mode handed to ``open_dataset``
    is ``config.mode`` itself, or — when ``statistics.variables`` names
    scalars the run does not read already (``added_read_vars``) — a shallow
    copy whose ``sample_vars`` is ``mode.sample_vars`` followed by those
    names, so a reader that opens its scalars from ``mode.sample_vars``
    opens them too; ``config.mode`` is never changed.  For a reader that
    does not resolve
    its record times itself the stamp options are then applied to the
    opened dataset (:func:`apply_time_options`, once: a second call shifts
    again); a refusal there closes the dataset before it propagates.  With
    ``data.eddy_velocity`` its files are then opened too and hung on the
    dataset (:func:`kelp.readers._eddy.attach_eddy_velocity`).

    ``extra_vars`` (a pure-ice run: the concentration,
    ``(primary_mask[1],)``) are opened as the run's own scalars: the FESOM2
    reader gets them as ``extra_vars`` (assembled like ``mode.sample_vars``
    in the yearly layout, and the pure-ice layout rules), the HEALPix
    reader's ``scalar_names`` end with them (:func:`_scalar_names`); with
    velocities on the cell sides, and for a reader that opens only the variables it is
    named (:data:`_READER_OPENS_CONSUMED`), they are opened like ``passive_vars``.  With
    ``()`` (every other run) nothing changes.

    ``passive_vars`` (``ResolvedModules.primary_scalars``: the scalars of the
    run's own output its modules read once per step; ``diffusion.var_kh`` joins
    them) are opened the way the
    names of ``statistics.variables`` are: in the ``sample_vars`` of the open
    mode (:func:`_open_mode`) and among the HEALPix ``scalar_names``, never
    as ``extra_vars``, so the pure-ice layout rules do not apply to them.

    Parameters
    ----------
    reader : reader class
    mesh : Mesh
        Cut in place.
    config : AppConfig
    verbose : bool
        Print the cut.
    extra_vars : sequence of str
        Names the run reads besides those of the configuration.
    passive_vars : sequence of str
        The primary scalars the run's modules read once per step.

    Returns
    -------
    xr.Dataset
        The open dataset, its ``time`` resolved from the stamp options when
        they are set.

    Raises
    ------
    ValueError
        The rules of :func:`_time_option_kwargs`; a refusal of
        :func:`apply_time_options` (the dataset is closed first);
        ``data.ncinput_scalars`` for a reader that takes no such files;
        ``data.ncinput_u`` for a reader whose ``open_dataset`` has no ``u_path``;
        a list of paths for a reader that takes one.
    """
    _refuse_lists(reader, config)
    scalar_paths = getattr(config.data, "ncinput_scalars", "")
    if scalar_paths:
        from ._declare import declaration
        declared, options = declaration(config.mesh.type), getattr(config.mesh, "options", {})
        if not declared.scalar_files(options):
            # an option with another value of which the reader would take them
            because = "".join(f" with {o.name} {options.get(o.name, o.default)!r}"
                              for o in declared.mesh_options
                              if any(declared.scalar_files({**options, o.name: v}) for v in o.valid))
            raise ValueError(f"data.ncinput_scalars: the reader of mesh.type {config.mesh.type!r}"
                             f"{because} takes no separate files for scalars")
    _apply_max_levels(mesh, config.mode, verbose)
    extra = {}
    diff = config.numerics.diffusion
    reads_az = bool(diff.enabled and getattr(diff, "az_enabled", False)
                    and getattr(diff, "var_az", None))
    if scalar_paths:
        # the stores searched for exactly the variables the run reads as
        # scalars: a prefetch window loads every variable of the dataset
        extra["scalar_paths"] = scalar_paths
        extra["scalar_names"] = _scalar_names(config, extra=extra_vars,
                                              passive=passive_vars)
        if reads_az and config.mode.Fdrift3D:
            from ..core.config import var_az_refusal
            if (var_az_refusal(config.mesh.type, options) is None
                    and diff.var_az not in extra["scalar_names"]):
                extra["scalar_names"].append(diff.var_az)
    if getattr(config.data, "ncinput_eta", ""):
        _refuse_eta_file(reader, config)
        extra["eta_path"] = config.data.ncinput_eta
    reads_kh_pair = diff.enabled and diff.scheme in ("em", "m1")
    if ((reads_az or reads_kh_pair)
            and "diffusion" in inspect.signature(reader.open_dataset).parameters):
        # the reader finds the files of the fields from it (FESOM2: the
        # multi-year exact layout, Av.fesom.<year>.nc)
        extra["diffusion"] = diff
    if "mesh" in inspect.signature(reader.open_dataset).parameters:
        extra["mesh"] = mesh
    if getattr(config.data, "ncinput_u", ""):
        if "u_path" not in inspect.signature(reader.open_dataset).parameters:
            raise ValueError(f"data.ncinput_u: the reader of mesh.type {config.mesh.type!r} takes "
                             "no separate file for u; valid: data.ncinput")
        extra["u_path"] = config.data.ncinput_u
    if extra_vars and config.mesh.type == "fesom2":
        extra["extra_vars"] = tuple(str(n) for n in extra_vars)
    extra.update(_time_option_kwargs(config))
    extra.update(_dry_mask_kwargs(config))
    in_mode = passive_vars
    if extra_vars and (config.mesh.type in _READER_OPENS_CONSUMED or mesh.sides is not None):
        in_mode = (*extra_vars, *passive_vars)
    beach = getattr(config.numerics, "beaching", None)
    if beach is not None and beach.enabled and beach.dry_mask_var and mesh.sides is not None:
        in_mode = (*in_mode, str(beach.dry_mask_var))       # one value per cell
    var_kh = kh_field(diff)
    if var_kh is not None:
        in_mode = (*in_mode, var_kh)
    try:
        ds = reader.open_dataset(config.data.ncinput,
                                 v_path=config.data.ncinput_v or None,
                                 w_path=config.data.ncinput_w or None,
                                 mode_cfg=_open_mode(config, extra=in_mode), **extra)
    except (ValueError, NotImplementedError) as exc:
        if var_kh is None:                      # (a name for exc here would keep the files open)
            raise
        from ._kh import named_error
        if (named := named_error(exc, var_kh)) is exc:
            raise
        raise named from exc
    try:
        ds = apply_time_options(ds, config.data, config.mesh.type)
    except Exception:
        ds.close()
        raise
    if config.data.eddy_velocity is not None:
        from ._eddy import attach_eddy_velocity
        ds = attach_eddy_velocity(ds, reader, mesh, config)
    return ds


def scalar_sources(ds) -> Dict[str, List[str]]:
    """``{variable: [files of data.ncinput_scalars that hold it]}``, in time order, of the
    variables a reader joined from files of their own.

    Read from the attribute ``scalar_sources`` (JSON) of the opened dataset; ``{}`` when
    nothing was joined.  The HEALPix reader keeps its own record of its stores.
    """
    import json
    return json.loads(getattr(ds, "attrs", {}).get("scalar_sources", "{}"))


#: how the refusal of a missing sampled variable ends where a reader takes such files
SCALARS_HINT = "; if other files hold it, name them in data.ncinput_scalars"


def files_text(files: Sequence[str]) -> str:
    """The one file, or the first and the last of several and their number."""
    if len(files) == 1:
        return str(files[0])
    return f"{files[0]} … {files[-1]} ({len(files)} files)"


#: U in the dataset a reader opens, where ``mode.var_u`` does not name it
_U_NAMES = ("u2d", "avg_uoe", "uo", "uos", "u")

#: exact unit tokens of a numeric time axis without an epoch
_TIME_UNIT_SECONDS = {
    **{k: 86400.0 for k in ("days", "day", "d")},
    **{k: 3600.0 for k in ("hours", "hour", "h", "hr", "hrs")},
    **{k: 60.0 for k in ("minutes", "minute", "min", "mins")},
    **{k: 1.0 for k in ("seconds", "second", "s", "sec", "secs")},
    **{k: 1e-3 for k in ("milliseconds", "millisecond", "ms", "msec", "msecs")},
    **{k: 1e-6 for k in ("microseconds", "microsecond", "us", "usec", "usecs")},
}


def refuse_dates_as_numbers(units, where: str = "the time axis of the data") -> None:
    """Refuse a time whose numbers are dates (units like ``day as %Y%m%d.%f``, which
    ``cdo -a`` writes): 20100201.0 is no count of days or seconds since a date.

    ``units`` is the attribute of the time variable, ``where`` the start of the message.

    Raises
    ------
    ValueError
        The units hold ``as %``.
    """
    if " as %" in str(units):
        raise ValueError(
            f"{where} holds dates written as numbers (units {str(units)!r}), not a time since a "
            "date; convert the files with 'cdo -r copy in.nc out.nc'")


def extract_time_info(ds) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Extract time coordinate and compute file dt from a dataset.

    Parameters
    ----------
    ds : xr.Dataset
        Open velocity dataset with a ``time`` dimension.

    Returns
    -------
    (times, file_dt)
        ``times`` — 1-D array of seconds since first timestep (float64),
        or None if the time coordinate cannot be interpreted.
        ``file_dt`` — time step between consecutive records in seconds,
        or None if there are fewer than 2 timesteps or times are irregular.

    Raises
    ------
    ValueError
        :func:`refuse_dates_as_numbers`.
    """
    if "time" not in ds.dims:
        return None, None

    time_var = ds["time"]
    refuse_dates_as_numbers(time_var.attrs.get("units"))
    n = ds.sizes["time"]

    # Skip auto-generated integer indices (0, 1, 2, ...) — not real time —
    # unless the coordinate says it is time ("<unit> since <epoch>"): an
    # undecoded integer axis with physical units is a real axis.
    vals = time_var.values
    units_attr = str(time_var.attrs.get("units", "")).strip().lower()
    # physical: a CF epoch or an exact unit token ("h", "d", "ms", ... —
    # a substring test would miss the short ones)
    has_time_units = (" since " in units_attr
                      or units_attr in _TIME_UNIT_SECONDS)
    if np.issubdtype(vals.dtype, np.integer) and not has_time_units:
        expected_range = np.arange(n, dtype=vals.dtype)
        if np.array_equal(vals, expected_range):
            return None, None

    # Try to get numeric seconds from the coordinate
    try:
        if np.issubdtype(vals.dtype, np.datetime64):
            # numpy datetime64: float seconds from the native resolution
            # (casting to timedelta64[s] truncated sub-second steps)
            secs = ((vals - vals[0]) / np.timedelta64(1, "s")).astype(
                np.float64)
        elif vals.dtype == object:
            # cftime (any calendar) or Python datetimes: the calendar-aware
            # difference is a datetime.timedelta
            secs = np.array([(v - vals[0]).total_seconds() for v in vals],
                            dtype=np.float64)
        elif np.issubdtype(vals.dtype, np.number):
            # Numeric (undecoded) axis: CF "<unit> since <epoch>" goes through
            # xarray's CF decoder (calendar-aware); a bare unit is scaled by an
            # exact token match — a substring test would read "milliseconds"
            # as seconds; an unknown unit is not guessed.
            units = str(time_var.attrs.get("units", "")).strip()
            if " since " in units.lower():
                import xarray as _xr
                dec = _xr.coding.times.decode_cf_datetime(
                    np.asarray(vals), units,
                    calendar=time_var.attrs.get("calendar", "standard"))
                dec = np.asarray(dec)
                if np.issubdtype(dec.dtype, np.datetime64):
                    secs = ((dec - dec[0]) / np.timedelta64(1, "s")).astype(np.float64)
                else:
                    secs = np.array([(v - dec[0]).total_seconds() for v in dec],
                                    dtype=np.float64)
            else:
                scale = _TIME_UNIT_SECONDS.get(units.lower(), None) if units else 1.0
                if scale is None:
                    return None, None
                secs = np.asarray(vals, dtype=np.float64) * scale
                secs = secs - secs[0]
        else:
            return None, None
    except Exception:
        return None, None

    if n < 2:
        return secs, None

    diffs = np.diff(secs)
    dt0 = diffs[0]
    if dt0 <= 0:
        return secs, None

    # Check regularity (allow 0.1% tolerance)
    if np.allclose(diffs, dt0, rtol=1e-3):
        return secs, float(dt0)

    # Irregular spacing — return median as best guess but flag via None
    return secs, None


#: ``time_origin`` attribute of an output whose forcing has no calendar epoch
NO_EPOCH_NOTE = ("first record of the forcing time axis "
                 "(the forcing has no calendar epoch)")


def _render_fields(v) -> str:
    """``YYYY-MM-DD hh:mm:ss[.ffffff]`` from an object with datetime fields
    (cftime, datetime); trailing zeros of the fraction dropped."""
    s = (f"{v.year:04d}-{v.month:02d}-{v.day:02d} "
         f"{v.hour:02d}:{v.minute:02d}:{v.second:02d}")
    us = int(getattr(v, "microsecond", 0) or 0)
    if us:
        s += "." + f"{us:06d}".rstrip("0")
    return s


def _render_datetime64(t) -> str:
    """``YYYY-MM-DD hh:mm:ss[.f]`` of a datetime64 at its own resolution
    (calendar units coarser than a day are rendered at seconds)."""
    t = np.datetime64(t)
    if np.datetime_data(t.dtype)[0] in ("Y", "M", "W"):
        t = t.astype("datetime64[s]")
    s = np.datetime_as_string(t)
    date, _, clock = s.partition("T")
    if not clock:
        return f"{date} 00:00:00"
    hms, _, frac = clock.partition(".")
    hms = (hms + ":00:00")[:8]          # 'hh' / 'hh:mm' at coarse units
    frac = frac.rstrip("0")
    return f"{date} {hms}" + (f".{frac}" if frac else "")


def time_axis_epoch(ds) -> Optional[Tuple[str, str]]:
    """CF ``units`` and ``calendar`` for a time measured in seconds from the
    dataset's first RAW record — the origin :func:`extract_time_info`
    measures from — or ``None`` when the axis carries no calendar epoch
    (bare unit, index axis, no axis).  Format-2 trajectory outputs stamp
    ``time`` with it.

    Returns
    -------
    (units, calendar) or None
        ``units = "seconds since YYYY-MM-DD hh:mm:ss[.f]"``; ``calendar`` is
        the source's (``encoding["calendar"]`` when xarray kept it, the
        cftime object's calendar, ``proleptic_gregorian`` for datetime64,
        ``standard`` for Python datetimes, or the numeric axis's attribute).
    """
    if "time" not in ds.dims or ds.sizes["time"] < 1:
        return None
    tv = ds["time"]
    vals = tv.values
    enc_cal = (getattr(tv, "encoding", None) or {}).get("calendar")
    v0 = vals[0]
    if np.issubdtype(vals.dtype, np.datetime64):
        if np.isnat(v0):
            return None
        return (f"seconds since {_render_datetime64(v0)}",
                str(enc_cal or "proleptic_gregorian"))
    if vals.dtype == object:
        if not hasattr(v0, "year"):
            return None
        cal = getattr(v0, "calendar", None) or enc_cal or "standard"
        return f"seconds since {_render_fields(v0)}", str(cal)
    if np.issubdtype(vals.dtype, np.number):
        units = str(tv.attrs.get("units", "")).strip()
        if " since " not in units.lower():
            return None
        cal = str(tv.attrs.get("calendar", "standard"))
        # an axis xarray cannot decode (year 0 in a standard calendar, a bad
        # date, an unknown calendar) has no usable epoch — the output then
        # says so instead of crashing a run whose writer is already open
        try:
            import xarray as _xr
            dec = np.asarray(_xr.coding.times.decode_cf_datetime(
                np.asarray(vals[:1]), units, calendar=cal))
            d0 = dec[0]
            if np.issubdtype(dec.dtype, np.datetime64):
                if np.isnat(d0):
                    return None
                return f"seconds since {_render_datetime64(d0)}", cal
            return f"seconds since {_render_fields(d0)}", cal
        except Exception:
            return None
    return None


#: ``data.*`` keys that say what each record's time stamp means; the mesh
#: types listed in ``_READER_RESOLVES_TIME`` take them as ``open_dataset``
#: keywords, for any other :func:`apply_time_options` resolves the opened
#: dataset's axis from them
_TIME_OPTION_KEYS = ("time_stamp", "time_window", "time_offset")

#: name of the dataset coordinate ``(time, TIME_WINDOW_EDGE)`` that holds each
#: record's averaging window ``[start, end]``, attached where the record times
#: are resolved (:func:`apply_time_options`, the FESOM 1.4 reader) and read by
#: :func:`exact_cycle`; private to KELP, so that a store's own ``time_bnds``
#: is never mistaken for it
TIME_WINDOWS = "kelp_time_windows"

#: the edge dimension of ``TIME_WINDOWS`` (length 2: start, end); private to
#: KELP, so that a CF ``nv`` dimension of another size never collides with it
TIME_WINDOW_EDGE = "kelp_time_window_edge"

#: name of the dataset coordinate ``(time,)`` that says between which records of
#: the eddy-induced velocity each record of the current lies: ``k + a``, NaN
#: outside them (``data.eddy_velocity``, :mod:`kelp.readers._eddy`)
EDDY_POSITION = "kelp_eddy_position"

#: mesh types whose reader resolves what time each record represents (the
#: centre of its averaging window for means, the stamp for snapshots): no
#: midpoint shift, no ``data.time_averaging``, the stamp options above
_READER_RESOLVES_TIME = ("fesom14",)

#: the output's ``time_averaging`` attribute for those readers
RESOLVED_BY_READER = "resolved_by_reader"

#: the output's ``time_averaging`` attribute for another reader whose record
#: times were resolved from the stamp options (:func:`apply_time_options`)
RESOLVED_FROM_OPTIONS = "resolved_from_options"

#: windows of unequal length: means over them cycle with the sum of their
#: windows (:func:`exact_cycle`); snapshots at that cadence carry no window,
#: so the period after which they repeat is not known and ``cycle`` is
#: refused for them (:func:`_check_cycle_window`)
_UNEQUAL_WINDOWS = ("calendar_month", "calendar_year")

#: what resolved the record times, by ``ds.attrs["fesom14_time_source"]``
_TIME_SOURCE_TEXT = {
    "bounds": "the files' time bounds",
    "schedule": "the files' output_schedule",
    "options": "data.time_stamp and data.time_window",
}


def _time_option_kwargs(config) -> Dict[str, str]:
    """The stamp options set in ``config.data``, as ``open_dataset`` kwargs,
    checked before the mesh or any data is read.

    Only a reader that resolves its record times takes them (``mesh.type:
    fesom14``); it also takes the place of ``data.time_averaging``.  For
    any other mesh type the options are validated here
    (:func:`_check_time_options`) and no keyword is returned:
    :func:`_open_run_dataset` applies them to the opened dataset
    (:func:`apply_time_options`).  The cycle rule of snapshots
    (:func:`_check_cycle_window`) is checked for every mesh type.

    Parameters
    ----------
    config : AppConfig

    Returns
    -------
    dict
        For a mesh type in ``_READER_RESOLVES_TIME``: ``{key: value}`` for
        each of ``time_stamp``, ``time_window`` and ``time_offset`` that is
        set, and ``fill_gaps`` when it is true (empty when none is).
        For any other: empty.

    Raises
    ------
    ValueError
        For a reader that resolves its record times: ``data.time_averaging``
        is set; the message points to the stamp options.  For any other: the
        rules of :func:`_check_time_options` (an invalid key,
        ``data.time_averaging`` next to a key, ``data.time_offset`` without
        ``data.time_stamp`` and ``data.time_window``).  For every mesh type:
        the refusal of ``time.on_exhausted: cycle`` for snapshots
        (``data.time_stamp: instant``) with a calendar month or year window
        (:func:`_check_cycle_window`).
    """
    data = config.data
    mesh_type = config.mesh.type
    if mesh_type not in _READER_RESOLVES_TIME:
        _check_time_options(data, mesh_type)
        _check_cycle_window(config)
        return {}
    kw = _set_time_options(data)
    if getattr(data, "time_averaging", None) is not None:
        raise ValueError(
            f"data.time_averaging = {data.time_averaging!r} is set, but the "
            f"{mesh_type} reader resolves what time each record represents "
            "itself (the centre of its averaging window for means, from the "
            "files' time bounds or output schedule), and nothing shifts its "
            "time axis again. Remove data.time_averaging; when the files do "
            "not say what their stamps are, set data.time_stamp (start | "
            "centre | end | instant) and data.time_window (the averaging "
            "window or the snapshot cadence), and data.time_offset for "
            "stamps that sit early or late")
    _check_cycle_window(config)
    if getattr(data, "fill_gaps", False):
        kw["fill_gaps"] = True
    return kw


#: mesh types whose reader opens only the variables a run consumes: the
#: beaching dry mask is named to its ``open_dataset``
_READER_OPENS_CONSUMED = ("fesom14", "fvcom")


def _scalar_names(config, extra: Sequence[str] = (), *,
                  passive: Sequence[str] = ()) -> list:
    """The names a run reads as scalars: ``mode.sample_vars``, then
    ``beaching.dry_mask_var`` when beaching is enabled and it is set, then
    the names of ``statistics.variables`` not among them (the read set of
    ``run_tracking``), then the names of ``passive`` not among them (the
    primary scalars the run's modules read once per step), then the names of
    ``extra`` not among them (a pure-ice run's concentration), then
    ``diffusion.var_kh``.

    Parameters
    ----------
    config : AppConfig
    extra : sequence of str
        Names the run reads besides those of the configuration.
    passive : sequence of str
        ``ResolvedModules.primary_scalars``.

    Returns
    -------
    list of str
    """
    names = [str(n) for n in (getattr(config.mode, "sample_vars", None)
                              or [])]
    beach = getattr(config.numerics, "beaching", None)
    if (beach is not None and getattr(beach, "enabled", False)
            and getattr(beach, "dry_mask_var", None)):
        names.append(str(beach.dry_mask_var))
    names.extend(str(n) for n in _added_read_vars(config))
    var_kh = kh_field(config.numerics.diffusion)
    for group in (passive, extra, () if var_kh is None else (var_kh,)):
        names.extend(n for n in dict.fromkeys(str(n) for n in group) if n not in names)
    return names


def open_water_kwargs(mesh_type: str, primary_mask, thick=None) -> Dict[str, Tuple[str, ...]]:
    """The keyword of every read of a pure-ice run's concentration through
    ``read_scalar_fields``: ``{"open_water_ok": (conc_var,)}`` on
    ``mesh.type: healpix`` when ``primary_mask`` (the run's
    ``ResolvedModules.primary_mask``: module, concentration variable, floor)
    is set — a record with no finite concentration in the crop is open water
    there, not a joined store without data — else ``{}``, so the other
    readers never see the keyword.  ``thick`` (the thickness or volume
    variable of the run's ``conc_at`` requirement) is listed after it.

    Parameters
    ----------
    mesh_type : str
    primary_mask : tuple or None
    thick : str or None

    Returns
    -------
    dict
    """
    if primary_mask is None or mesh_type != "healpix":
        return {}
    names = (str(primary_mask[1]),)
    if thick is not None:
        names += (str(thick),)
    return {"open_water_ok": names}


def _added_read_vars(config) -> list:
    """The names of ``statistics.variables`` the run does not read already
    (``kelp.statistics.config.added_read_vars``); empty without a
    ``statistics`` section, whose parser is then not imported.

    Parameters
    ----------
    config : AppConfig

    Returns
    -------
    list of str
    """
    if getattr(config, "statistics", None) is None:
        return []
    from ..statistics.config import added_read_vars
    return list(added_read_vars(config))


def _open_mode(config, extra: Sequence[str] = ()):
    """The mode a run's dataset is opened with.

    ``config.mode`` itself when neither ``statistics.variables`` nor
    ``extra`` (the primary scalars the run's modules read once per step)
    adds a name to the scalars the run reads; else a shallow copy whose
    ``sample_vars`` is ``mode.sample_vars`` followed by the added names
    (``added_read_vars``) and the names of ``extra`` not among them, so a
    reader that opens or discovers its scalars from
    ``mode.sample_vars`` opens them too.  ``config.mode`` is never changed:
    trajectory output and the compatibility record read it.

    Parameters
    ----------
    config : AppConfig
    extra : sequence of str

    Returns
    -------
    ModeConfig
    """
    own = list(getattr(config.mode, "sample_vars", None) or [])
    names = own + list(_added_read_vars(config))
    names += [n for n in dict.fromkeys(str(n) for n in extra) if n not in names]
    if len(names) == len(own):
        return config.mode
    import dataclasses
    return dataclasses.replace(config.mode, sample_vars=names)


def _dry_mask_kwargs(config) -> Dict[str, str]:
    """``beaching.dry_mask_var`` as an ``open_dataset`` kwarg, for a reader
    that opens only the consumed variables (``mesh.type: fesom14``, ``fvcom``).

    Parameters
    ----------
    config : AppConfig

    Returns
    -------
    dict
        ``{"dry_mask_var": name}`` when the mesh type is in
        ``_READER_OPENS_CONSUMED``, beaching is enabled and
        ``beaching.dry_mask_var`` is set; else empty, so the other readers'
        ``open_dataset`` calls stay exactly as they are.
    """
    if config.mesh.type not in _READER_OPENS_CONSUMED:
        return {}
    beach = getattr(config.numerics, "beaching", None)
    name = (getattr(beach, "dry_mask_var", None)
            if beach is not None and beach.enabled else None)
    return {"dry_mask_var": name} if name else {}


def _describe_record_times(ds, data_cfg=None) -> Optional[str]:
    """One summary line on resolved record times, or None.

    Parameters
    ----------
    ds : xarray.Dataset
        A dataset whose reader resolved its record times (it carries
        ``attrs["fesom14_time_source"]``), or one whose time axis
        :func:`apply_time_options` resolved from the stamp options.
    data_cfg : DataConfig, optional
        ``config.data``: ``time_offset`` is named when set; for a dataset
        without ``attrs["fesom14_time_source"]``, ``time_stamp`` and
        ``time_window`` (both set) give the line, else None.

    Returns
    -------
    str or None
        What resolved the times and the first and last instants.
    """
    offset = getattr(data_cfg, "time_offset", None)
    source = getattr(ds, "attrs", {}).get("fesom14_time_source")
    if source is not None:
        text = (f"resolved by the reader from "
                f"{_TIME_SOURCE_TEXT.get(source, str(source))}")
        if offset is not None:
            text += f", data.time_offset {offset} applied"
    else:
        stamp = getattr(data_cfg, "time_stamp", None)
        window = getattr(data_cfg, "time_window", None)
        if stamp is None or window is None:
            return None
        text = (f"resolved from data.time_stamp={stamp}, "
                f"data.time_window={window}")
        if offset is not None:
            text += f", data.time_offset={offset}"
    t = ds["time"].values
    if len(t):
        text += f"; first {t[0]}, last {t[-1]}"
    return text


def _set_time_options(data_cfg) -> Dict[str, str]:
    """``{key: value}`` for each stamp option set in ``data_cfg``."""
    return {k: getattr(data_cfg, k) for k in _TIME_OPTION_KEYS
            if getattr(data_cfg, k, None) is not None}


def _keys_text(kw) -> str:
    """The set keys as ``data.<key>`` joined by ``", "``."""
    return ", ".join(f"data.{k}" for k in kw)


def _check_time_options(data_cfg,
                        mesh_type: str) -> Optional[TimeOptions]:
    """The one validation of the stamp options for a reader that does not
    resolve its record times itself.

    Parameters
    ----------
    data_cfg : DataConfig
    mesh_type : str
        ``mesh.type``.

    Returns
    -------
    TimeOptions or None
        None when no key is set or the mesh type's reader resolves the
        keys itself (``_READER_RESOLVES_TIME``); else the validated options
        with ``data.time_stamp`` and ``data.time_window`` both set.

    Raises
    ------
    ValueError
        An invalid key; ``data.time_averaging`` set next to any key (named
        first, so ``time_offset`` + ``time_averaging`` says to remove
        ``time_averaging``); ``data.time_offset`` without
        ``data.time_stamp`` and ``data.time_window``.
    """
    kw = _set_time_options(data_cfg)
    if not kw or mesh_type in _READER_RESOLVES_TIME:
        return None
    from .fesom14._timeaxis import TimeOptions
    opts = TimeOptions(stamp=kw.get("time_stamp"),
                       window=kw.get("time_window"),
                       offset=kw.get("time_offset"),
                       fill_gaps=bool(getattr(data_cfg, "fill_gaps", False)))
    opts.validate()
    value = getattr(data_cfg, "time_averaging", None)
    if value is not None:
        raise ValueError(
            f"data.time_averaging = {value!r} is set together with "
            f"{_keys_text(kw)}: the stamp options place every record at the "
            "time it represents, and nothing shifts the time axis again. "
            "Remove data.time_averaging")
    if not opts.explicit:
        raise ValueError(
            "data.time_offset is set without data.time_stamp and "
            f"data.time_window, but mesh.type is {mesh_type!r}: this reader "
            "has no time bounds or output schedule to resolve record times "
            "from, so an offset alone has nothing to act on. Set "
            "data.time_stamp (start | centre | end | instant) and "
            "data.time_window with it, or remove data.time_offset")
    return opts


def _check_cycle_window(config) -> None:
    """Refuse ``time.on_exhausted: cycle`` for snapshots
    (``data.time_stamp: instant``) with a calendar month or year window, for
    every mesh type (the FESOM 1.4 reader included).

    Means over calendar months or years cycle with the sum of their
    averaging windows, which the places that resolve record times attach to
    the dataset (:func:`exact_cycle`).  Snapshots carry no averaging window,
    and calendar months and years differ in length, so the period after
    which such records repeat is not known.  Fixed-duration and
    ``calendar_day`` windows cycle exactly with the legacy rule.

    Parameters
    ----------
    config : AppConfig

    Raises
    ------
    ValueError
        Naming ``time.on_exhausted: stop`` as the alternative.
    """
    if getattr(config.time, "on_exhausted", None) != "cycle":
        return None
    window = getattr(config.data, "time_window", None)
    if window is None or window.strip() not in _UNEQUAL_WINDOWS:
        return None
    stamp = getattr(config.data, "time_stamp", None)
    if stamp is None or stamp.strip() != "instant":
        return None
    raise ValueError(
        "time.on_exhausted: cycle with data.time_stamp: instant and "
        f"data.time_window: {window.strip()} is refused: snapshots carry no "
        "averaging window, and calendar months and years differ in length, "
        "so the period after which such records repeat is not known. Set "
        "time.on_exhausted: stop, or use a fixed-duration or calendar_day "
        "cadence")


def _record_time_mode(config) -> Optional[str]:
    """What resolved a run's record times, for the output's
    ``time_averaging`` attribute.

    Parameters
    ----------
    config : AppConfig

    Returns
    -------
    str or None
        ``RESOLVED_BY_READER`` for a mesh type in ``_READER_RESOLVES_TIME``;
        ``RESOLVED_FROM_OPTIONS`` for another one with the stamp options
        set (validated by :func:`_check_time_options`); else None — then
        ``data.time_averaging`` decides and the caller applies the midpoint
        shift.
    """
    if config.mesh.type in _READER_RESOLVES_TIME:
        return RESOLVED_BY_READER
    if _check_time_options(config.data, config.mesh.type) is not None:
        return RESOLVED_FROM_OPTIONS
    return None


def _time_metadata(config, time_averaging) -> Dict[str, object]:
    """The output attributes that say how a run's record times were
    resolved: ``time_averaging`` and the stamp options that are set.

    One helper for ``run_tracking`` and the chain-driver template, so both
    write the same attributes; the shard concat compares them like every
    other run attribute.

    Parameters
    ----------
    config : AppConfig
    time_averaging : str or None
        What the caller writes as ``time_averaging`` for a run without the
        stamp options (``run_tracking``: ``"mean"`` / ``"instant"``, or
        ``RESOLVED_BY_READER``; the chain-driver template:
        ``config.data.time_averaging``).

    Returns
    -------
    dict
        Without any of ``data.time_stamp`` / ``time_window`` /
        ``time_offset`` set: ``{"time_averaging": time_averaging}``, the
        caller's value unchanged, so such a run writes exactly the
        attributes it wrote before.  With one set: ``time_averaging`` from
        :func:`_record_time_mode` and each set key as a string; a key not
        set is absent (never ``"None"``, and the NetCDF writer cannot store
        a ``None`` value).
    """
    keys = _set_time_options(config.data)
    if not keys:
        return {"time_averaging": time_averaging}
    meta: Dict[str, object] = {"time_averaging": _record_time_mode(config)}
    meta.update({k: str(v) for k, v in keys.items()})
    return meta


def _time_axis_label(ds, data_cfg) -> str:
    """What messages about a dataset's time axis name: the configured paths
    (``data.ncinput``, ``ncinput_v``, ``ncinput_w``, ``ncinput_eta``,
    ``ncinput_scalars``; the set ones, each once, joined by ``", "``), else
    the dataset's ``source`` encoding, else ``"the dataset"``."""
    paths = []
    for key in ("ncinput", "ncinput_u", "ncinput_v", "ncinput_w", "ncinput_eta",
                "ncinput_scalars"):
        v = getattr(data_cfg, key, "") or ""
        for p in ([str(q) for q in v] if isinstance(v, (list, tuple)) else [str(v)]):
            if p and p not in paths:
                paths.append(p)
    if paths:
        return ", ".join(paths)
    source = (getattr(ds, "encoding", None) or {}).get("source")
    return str(source) if source else "the dataset"


@functools.lru_cache(maxsize=None)
def _xarray_keeps_us() -> bool:
    """Whether the xarray in use keeps a ``datetime64[us]`` coordinate at
    ``us`` (older versions store every datetime64 at ``ns``, which cannot
    hold a date beyond 2262-04-11)."""
    import xarray as xr
    t = np.array(["2000-01-01"], dtype="datetime64[us]")
    return xr.Dataset(coords={"t": t})["t"].dtype == np.dtype("datetime64[us]")


def apply_time_options(ds, data_cfg, mesh_type: str) -> xr.Dataset:
    """The dataset with its ``time`` coordinate resolved from the stamp
    options, for a reader that does not resolve its record times itself.

    The offset is added to the stamps first; each record then sits at the
    centre of its window (``start`` / ``centre`` / ``end``) or at its
    shifted stamp (``instant``) — the arithmetic and the refusals of the
    FESOM 1.4 reader's options (:func:`.fesom14._timeaxis.resolve_stamps`)
    on the dataset's one, already concatenated axis.  Nothing shifts the axis
    again: no midpoint shift follows.  Applying it to an already resolved
    dataset shifts again.

    Parameters
    ----------
    ds : xr.Dataset
        As the reader's ``open_dataset`` returned it; not mutated.
    data_cfg : DataConfig
    mesh_type : str
        ``mesh.type``.

    Returns
    -------
    xr.Dataset
        ``ds`` itself when no key is set or the mesh type's reader resolves
        the keys (``_READER_RESOLVES_TIME``).  Otherwise a new dataset whose
        ``time`` holds the resolved instants in the axis's form: cftime
        stays cftime of its calendar; datetime64 (read in
        ``proleptic_gregorian``) stays datetime64 at ``ns`` while every
        instant fits that range, else at ``us`` (never coarser, so a
        half-window centre is exact), with the input's
        ``encoding["calendar"]`` and attributes; the data variables are
        shared, the close hook is kept.  For means (every
        ``data.time_stamp`` but ``instant``) the new dataset also carries
        the coordinate ``TIME_WINDOWS`` with dimensions ``("time",
        TIME_WINDOW_EDGE)``: each record's averaging window ``[start,
        end]``, cftime of the axis's calendar on a cftime axis,
        ``datetime64[us]`` on a datetime64 axis whatever the unit of
        ``time``.  It is what :func:`exact_cycle` reads.  It is left out for
        snapshots, and when a window edge lies outside the ``ns`` range and
        the xarray in use stores datetime64 coordinates only at ``ns``.

    Raises
    ------
    ValueError
        The rules of :func:`_check_time_options`; no ``time`` dimension; an
        axis without calendar dates (numeric, an index); a stamp off the
        convention, a gap, an overlap or a broken cadence (the messages
        start with the label of :func:`_time_axis_label`);
        :func:`refuse_dates_as_numbers`.
    """
    opts = _check_time_options(data_cfg, mesh_type)
    if opts is None:
        return ds
    if "time" in ds.variables:
        refuse_dates_as_numbers(ds["time"].attrs.get("units"))
    from datetime import datetime

    import cftime
    import xarray as xr

    from .fesom14._timeaxis import resolve_stamps

    label = _time_axis_label(ds, data_cfg)
    keys = _keys_text(_set_time_options(data_cfg))
    if "time" not in ds.dims:
        raise ValueError(
            f"{label}: {keys} are set, but the dataset has no 'time' "
            "dimension, so there are no record times to resolve. Remove the "
            "stamp options")
    tv = ds["time"]
    vals = tv.values
    if np.issubdtype(vals.dtype, np.datetime64):
        # numpy's calendar is proleptic_gregorian
        py = vals.astype("datetime64[us]").astype(object)
        stamps = [cftime.DatetimeProlepticGregorian(
            p.year, p.month, p.day, p.hour, p.minute, p.second,
            p.microsecond) for p in py]
    elif vals.dtype == object and all(hasattr(v, "calendar")
                                      for v in vals[:1]):
        stamps = list(vals)
    else:
        from ._declare import declaration
        origin = any(o.name == "time_origin" for o in declaration(mesh_type).mesh_options)
        raise ValueError(
            f"{label}: {keys} are set, but the time axis carries no calendar "
            f"dates (dtype {vals.dtype}): the stamp options need a decoded "
            "axis (datetime64 or cftime), i.e. time units of the form "
            "'<unit> since <date>' in the files. "
            + ("Give the date of second 0 in mesh.time_origin, or remove the stamp options"
               if origin else "Remove the stamp options"))
    ax = resolve_stamps(stamps, opts, label=label)
    windows = (ax.windows if ax.windows is not None and len(ax.windows) > 0
               else None)
    win = None
    if vals.dtype == object:
        new = ax.instants
        win = windows
    else:
        us = np.array([np.datetime64(datetime(t.year, t.month, t.day, t.hour,
                                              t.minute, t.second,
                                              t.microsecond), "us")
                       for t in ax.instants], dtype="datetime64[us]")
        # ns only while every instant fits its range (1677-09-21 ..
        # 2262-04-11): a window centre can cross it.  numpy < 2.5 wraps on
        # overflow without an error (the round trip shows it), numpy >= 2.5
        # raises OverflowError
        try:
            fits_ns = bool((us.astype("datetime64[ns]")
                            .astype("datetime64[us]") == us).all())
        except OverflowError:
            fits_ns = False
        unit = ("ns" if np.datetime_data(vals.dtype)[0] == "ns" and fits_ns
                else "us")
        new = us.astype(f"datetime64[{unit}]")
        if windows is not None:
            # the windows always at us, whatever the unit of time: an edge
            # can lie beyond the ns range where no instant does
            win = np.array([[np.datetime64(datetime(t.year, t.month, t.day,
                                                    t.hour, t.minute, t.second,
                                                    t.microsecond), "us")
                             for t in row] for row in windows],
                           dtype="datetime64[us]")
            if not _xarray_keeps_us():
                # this xarray would store the edges at ns: leave them out
                # when one does not fit (the run keeps the legacy period)
                try:
                    edges_fit = bool((win.astype("datetime64[ns]")
                                      .astype("datetime64[us]") == win).all())
                except OverflowError:
                    edges_fit = False
                if not edges_fit:
                    win = None
    enc = {k: tv.encoding[k] for k in ("calendar",) if k in tv.encoding}
    coords = {"time": xr.Variable(("time",), new, dict(tv.attrs), enc)}
    if win is not None:
        coords[TIME_WINDOWS] = xr.Variable(("time", TIME_WINDOW_EDGE), win)
    # assign_coords drops the close hook: ONE call for both coordinates, then
    # set_close (a second assign_coords after it would lose the hook again)
    out = ds.assign_coords(coords)
    out.set_close(ds._close)
    return out


def exact_cycle(ds, file_times,
                n_time_total: int) -> Optional[Tuple[float, float]]:
    """The exact period and seam of ``time.on_exhausted: cycle``, or None
    for the legacy rule.

    Records that are means over windows of unequal length (calendar months
    or years) are not equally spaced, so the forcing repeats after the sum
    of the windows, not after the span of the records plus the last
    interval.  The windows come from the coordinate ``TIME_WINDOWS``, which
    the places that resolve record times attach (:func:`apply_time_options`,
    the FESOM 1.4 reader).

    Parameters
    ----------
    ds : xr.Dataset or None
        The run's dataset; anything without the ``TIME_WINDOWS`` coordinate
        (or without ``coords``) gives None.
    file_times : array_like of float or None
        The record times of the run's axis, seconds since its first record
        (:func:`extract_time_info`).
    n_time_total : int
        The number of records the run uses (the first ``n_time_total`` of
        the axis).

    Returns
    -------
    (period, seam) or None
        ``period``: from the start of the first window to the end of the last
        one of the first ``n_time_total`` records (the windows touch, but at a gap under
        ``data.fill_gaps``), in seconds; ``seam``: ``period -
        (file_times[n - 1] - file_times[0])``, the time from the last
        record to the first record of the next pass, in seconds.  A tuple
        only when (1) ``ds`` carries ``TIME_WINDOWS``; (2) ``n_time_total
        >= 2``; (3) ``file_times`` is given with at least ``n_time_total``
        entries and the coordinate has at least ``n_time_total`` rows; (4)
        the window lengths of those records differ by more than 1 ms or the
        windows leave a gap.  Without windows: only when a record is missing
        before the last one (the usual interval is then the seam).
        Otherwise None.  The selection is by window equality, never by
        comparing the two periods: a caller keeps its legacy arithmetic
        verbatim for ``None``.
    """
    coords = getattr(ds, "coords", None)
    n = int(n_time_total)
    if n < 2 or file_times is None or len(file_times) < n:
        return None
    if coords is None or TIME_WINDOWS not in coords:
        gaps = np.diff(np.asarray(file_times[:n], dtype=np.float64))
        usual = _usual_interval(gaps)
        # a gap before the last record is not repeated between two passes
        return (float(gaps.sum()) + usual, usual) if gaps[-1] > 1.5 * usual else None
    win = np.asarray(coords[TIME_WINDOWS].values)
    if win.shape[0] < n:
        return None
    win = win[:n]
    if win.dtype == object:                      # cftime: calendar-aware
        lengths = np.array([(e - s).total_seconds() for s, e in win],
                           dtype=np.float64)
        period = (win[-1, 1] - win[0, 0]).total_seconds()
    else:                                        # datetime64, overflow-safe
        lengths = ((win[:, 1].astype("datetime64[us]")
                    - win[:, 0].astype("datetime64[us]"))
                   / np.timedelta64(1, "s")).astype(np.float64)
        period = float((win[-1, 1].astype("datetime64[us]") - win[0, 0].astype("datetime64[us]"))
                       / np.timedelta64(1, "s"))
    # equal windows without a gap between them: legacy rule
    if lengths.max() - lengths.min() <= 1e-3 and abs(period - lengths.sum()) <= 1e-3:
        return None
    return period, period - float(file_times[n - 1] - file_times[0])


# ---------------------------------------------------------------------------
# The run clock start: time averaging, start_date, the start record.  Shared
# by run_tracking and `kelp info` (which never imports the tracking loop).
# ---------------------------------------------------------------------------

def default_time_averaging(mesh_type: str) -> str:
    """The ``data.time_averaging`` a run assumes when it is not set.

    Parameters
    ----------
    mesh_type : str
        ``config.mesh.type``.

    Returns
    -------
    str
        The reader's declared ``time_averaging_default``; without one
        ``"mean"`` for FESOM2 and HEALPix (output typically stamped at the
        END of an averaging window), ``"instant"`` for every other reader.
    """
    from ._declare import declaration
    declared = declaration(mesh_type).time_averaging_default
    if declared is not None:
        return declared
    mt = str(mesh_type).lower()
    if "fesom2" in mt or "healpix" in mt:
        return "mean"
    return "instant"


def _shift_to_midpoints(file_times: np.ndarray, window: Optional[float] = None) -> np.ndarray:
    """Shift end-of-window timestamps to midpoints of averaging windows.

    For time-averaged output (e.g. monthly means), file timestamps mark
    the *end* of each averaging window.  The effective velocity time is
    the *midpoint* of the window ``[t_{i-1}, t_i]``.

    Parameters
    ----------
    file_times : np.ndarray
        Seconds-since-first-record, shape ``(N,)``.
    window : float, optional
        Length (s) of the windows where the files declare it (:func:`declared_window`): every
        record then lies half of it before its stamp, whatever lies between the records.

    Returns
    -------
    np.ndarray
        Shifted times, same shape.  ``shifted[i] = (file_times[i-1] +
        file_times[i]) / 2`` for ``i > 0``; ``shifted[0]`` is
        extrapolated using the first interval.
    """
    if window is not None:
        return file_times - 0.5 * window
    shifted = np.empty_like(file_times)
    if len(file_times) < 2:
        return file_times.copy()
    # i > 0: midpoint of [t_{i-1}, t_i]
    shifted[1:] = 0.5 * (file_times[:-1] + file_times[1:])
    # i == 0: extrapolate back by half the first interval
    shifted[0] = file_times[0] - 0.5 * (file_times[1] - file_times[0])
    return shifted


def declared_window(ds) -> Optional[float]:
    """The length (s) of the averaging windows that the files of a dataset declare: its attribute
    ``averaging_window``, set by a reader whose files hold it; None without one."""
    return ds.attrs.get("averaging_window")


def resolved_time_averaging(config) -> Tuple[str, bool]:
    """The time averaging a run applies to the records, and whether it was
    assumed.

    A reader that resolves its record times, or the stamp options
    (:func:`_record_time_mode`), decide first (no midpoint shift); else
    ``data.time_averaging``; else the mesh type's default
    (:func:`default_time_averaging`, assumed).

    Returns
    -------
    (str, bool)

    Raises
    ------
    ValueError
        ``data.time_averaging`` other than ``mean`` or ``instant``.
    """
    resolved = _record_time_mode(config)
    if resolved is not None:
        return str(resolved), False
    value = config.data.time_averaging
    if value is None:
        return default_time_averaging(config.mesh.type), True
    if value not in ("mean", "instant"):
        raise ValueError(
            f"data.time_averaging must be 'mean' or 'instant', got '{value}'"
        )
    return str(value), False


def centred_mean_text(where: str, reader: str, centred: Optional[bool]) -> Optional[str]:
    """The warning of a clock with ``time_averaging: mean``, which takes a stamp as the END of
    its averaging window, on records stamped at the CENTRE; None without a sign of that.

    ``where``: the configuration keys' prefix (``"data."``, ``"data.aux_streams.<name>."``);
    ``reader``: the reader's name; ``centred``: what the time bounds of the files say
    (:func:`.fesom14._timeaxis.stamps_centred`), None without bounds, where the reader's
    declaration decides.
    """
    from ._declare import declaration
    remedy = (f"{where}time_stamp: centre and {where}time_window (calendar_year, calendar_month, "
              f"calendar_day or a length such as '5 d') in place of {where}time_averaging")
    if centred is None:
        declared = declaration(reader)
        if not declared.stamps_centred:
            return None
        if declared.always_instant:
            remedy = f"{where}time_averaging: instant"
        why = (f"{declared.time_stamp_hint[0]}. Unless these files are stamped otherwise, the "
               "records are placed half a window early")
    elif centred:
        why = ("the time bounds of the files put it at the CENTRE. The records are placed half a "
               "window early")
    else:
        return None
    return (f"{where}time_averaging is 'mean', which takes each stamp as the END of its averaging "
            f"window, but {why}. Set {remedy}")


def _stamps_centred(config, ds) -> Optional[bool]:
    """What the time bounds of the run's files say about its stamps
    (:func:`.fesom14._timeaxis.stamps_centred`); None without readable bounds.  They are
    read from ``ds``, or from the first file of U where the reader did not take them over."""
    time = ds["time"]
    name = time.attrs.get("bounds") or time.encoding.get("bounds")
    if not name:
        return None
    from ..engine.primary_cadence import _variable_files
    from ..engine.primary_ice import source_axis
    from .fesom14._timeaxis import stamps_centred

    def said(path, source):
        axis = source_axis([(path, source)])
        return None if axis.widths is None else stamps_centred(axis.leads, axis.widths)

    try:
        if name in ds.variables:
            return said("the dataset", ds)
        var = next((n for n in (config.mode.var_u, *_U_NAMES) if n in ds.variables), "u")
        path, opener = _variable_files(config, config.mesh.type, ds, var)[0]
        with opener() as first:
            return said(path, first)
    except Exception:       # a hint only: bounds that cannot be read never stop a run
        return None


def _usual_interval(gaps: np.ndarray) -> float:
    """The median of the intervals, of two in the middle the shorter."""
    return float(np.sort(gaps)[(gaps.size - 1) // 2])


def missing_records(seconds, label: Callable[[int], str],
                    read: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """Where an otherwise even series of records lacks one: the first interval of more than 1.5
    times the usual one (months and years differ by less), in words; None
    without one.  ``seconds``: the stamps as the files hold them; ``label(k)``: the stamp of
    record ``k`` in words; ``read``: only between these two records."""
    if seconds is None or len(seconds) < 3:
        return None
    gaps = np.diff(np.asarray(seconds, dtype=np.float64))
    usual = _usual_interval(gaps)
    wide = np.flatnonzero(gaps > 1.5 * usual)
    if read is not None:
        wide = wide[(wide >= read[0]) & (wide < read[1])]
    if not wide.size:
        return None
    k = int(wide[0])
    more = f" ({wide.size} such intervals, this is the first)" if wide.size > 1 else ""
    unit, length = ("days", 86400.0) if usual >= 86400.0 else ("hours", 3600.0)
    return (f"{gaps[k] / length:.6g} {unit} lie between the stamps {label(k)} and {label(k + 1)}"
            f"{more}, usually {usual / length:.6g}")


def gap_verdict(where: str, text: str, *, fill: bool, mean: bool = False) -> str:
    """What a run is told about the gap ``text`` (:func:`missing_records`) in the records of
    ``where``: the warning when ``data.fill_gaps`` is true.

    Raises
    ------
    ValueError
        Without the key, and with ``mean`` always: ``data.time_averaging: mean`` takes the window
        of the record behind the gap from the stamp that is missing.
    """
    if fill and not mean:
        return f"{where}: data.fill_gaps: {text}; the run interpolates in time across the gap"
    head = f"{where}: a record is missing: {text}; "
    beside = "valid: complete files, a run on one side of the gap, or "
    if mean:
        raise ValueError(f"{head}data.time_averaging: mean takes the averaging window of a record from the "
                         f"stamp before it, which is not there; {beside}data.time_stamp: end and "
                         "data.time_window (the length of the window) in place of "
                         "data.time_averaging, with data.fill_gaps: true")
    raise ValueError(f"{head}{beside}data.fill_gaps: true (interpolation in time across the gap)")


def check_missing_records(config, ds, *, starts: Optional[Sequence[tuple]] = None,
                          **clock) -> Optional[str]:
    """The rule on a record missing in the run's own currents, over the records that the
    realizations from ``starts`` read.  Nothing for record times that the reader or the stamp
    options resolved: there every gap was found when the files were opened.

    ``clock``: ``file_times``, ``n_time_total``, ``n_steps``, ``dt``, ``time_dir``,
    ``temporal_interp``, ``on_exhausted`` and ``cyc`` of the run
    (:func:`kelp.engine.primary_cadence.records_of_start`).  Without ``starts`` the records are
    not known and the whole axis gives a warning.

    Returns
    -------
    str or None
        The warning.

    Raises
    ------
    ValueError
        :func:`gap_verdict`.
    """
    if _record_time_mode(config) is not None:
        return None
    times = extract_time_info(ds)[0]
    epoch = time_axis_epoch(ds)

    def find(read=None):
        return missing_records(times, lambda k: _instant_text(float(times[k]), epoch), read)

    text = find()
    if text is None:
        return None
    fill = bool(config.data.fill_gaps)
    mean = resolved_time_averaging(config)[0] == "mean" and declared_window(ds) is None
    if starts is None:
        return f"data.ncinput: {text}; a run that reads both " + (
            "interpolates across the gap (data.fill_gaps: true)" if fill and not mean else
            "stops (docs/io_and_time/time_axis.md section 3, \"Missing records\")")
    from ..engine.primary_cadence import records_of_start
    for start in starts:
        records, _ = records_of_start(start, n_records=len(times), mean=mean,
                                      integrator=config.numerics.integrator, **clock)
        text = find((int(records[0]), int(records[-1]))) if records.size else None
        if text is not None:
            return gap_verdict("data.ncinput", text, fill=fill, mean=mean)
    return None


def averaging_warnings(config, ds) -> List[Tuple[str, type]]:
    """What ``kelp run`` and ``kelp info`` warn about ``data.time_averaging``, each text with
    its category: the key is not set, the ``cell_methods`` of U say the opposite, or the stamps of
    the means lie at the centre of their windows (:func:`centred_mean_text`).  Empty when the reader
    or the stamp options resolved the record times.

    Raises
    ------
    ValueError
        The key is not set, the reader declares ``time_averaging_default="mean"`` (its model
        stamps means at the END of their windows), and the time bounds of the files put the stamps
        at the centre: the files were not stamped by the model, and the assumption is wrong.
    """
    averaging, assumed = resolved_time_averaging(config)
    if averaging not in ("mean", "instant"):
        return []
    out = []
    from ._declare import declaration
    declared = declaration(config.mesh.type)
    if assumed:
        mesh_type = config.mesh.type.lower()
        declared_hint = declared.time_stamp_hint
        # the readers whose default is 'mean' point to the stamp options
        stamp_hint = (" If the stamps are not the END of the averaging "
                      "window, set data.time_stamp and data.time_window "
                      "instead.")
        if declared_hint is not None:
            hint, stamp_hint = declared_hint
        elif "fesom2" in mesh_type:
            hint = "FESOM2 typically writes time-averaged (monthly/daily mean) output"
        elif "healpix" in mesh_type:
            hint = ("healpix products are typically daily means stamped at "
                    "the END of the averaging window (ng5 convention)")
        else:
            hint = "The reader does not say how the model stamps its records"
        out.append((
            f"data.time_averaging is not set. {hint} — "
            f"assuming '{averaging}'. Please set data.time_averaging "
            f"explicitly to 'mean' or 'instant' in your config."
            f"{stamp_hint}", UserWarning))
    name = next((n for n in (config.mode.var_u, *_U_NAMES) if n in ds.variables), None)
    methods = "" if name is None else str(ds[name].attrs.get("cell_methods", ""))
    # 'time: mean (interval: 1 day)', 'area: mean time: point', 'lon: time: mean'
    said = set(re.findall(r"\btime:\s*(?:\w+:\s*)*(\w+)",
                          re.sub(r"\([^)]*\)", " ", methods.lower())))
    head = (f"data.time_averaging is '{averaging}', but the cell_methods of "
            f"U{'' if name == 'u' else f' ({name})'} are {methods!r}: the records are ")
    if averaging == "instant" and said == {"mean"}:
        out.append((head + "means, taken here as snapshots at their stamps. Set "
                    "data.time_averaging: mean when each stamp is the END of its averaging "
                    "interval, else data.time_stamp (centre: the stamps are right as they are) and "
                    "data.time_window", RuntimeWarning))
    elif averaging == "mean" and said == {"point"} and ds.sizes.get("time", 1) > 1:
        out.append((head + "snapshots, taken here as means, half an interval before their stamps. "
                    "Set data.time_averaging: instant", RuntimeWarning))
    elif averaging == "mean" and ds.sizes.get("time", 1) > 1:
        centred = _stamps_centred(config, ds)
        if assumed and centred:
            if declared.time_averaging_default == "mean":
                raise ValueError(
                    f"data.time_averaging is not set, and mesh.type {config.mesh.type} then takes each "
                    "stamp as the END of its averaging window, but the time bounds of the files put it "
                    "at the CENTRE: the records would be placed half a window early. Set "
                    "data.time_stamp: centre and data.time_window (calendar_year, calendar_month, calendar_day or a "
                    "length such as '5 d')")
        text = centred_mean_text("data.", config.mesh.type, centred)
        if text is not None:
            out.append((text, RuntimeWarning))
    elif averaging == "mean" and declared.always_instant:
        out.append((f"data.time_averaging is 'mean', but {declared.time_stamp_hint[0]}. The one record "
                    "of these files stays at its stamp; several records would be placed half a window "
                    "early. Set data.time_averaging: instant", RuntimeWarning))
    return out


def run_record_axis(file_times: Optional[np.ndarray], file_dt_detected: Optional[float],
                    n_time_total: int, *, time_averaging: str,
                    file_dt: Optional[float] = None, window: Optional[float] = None
                    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """``(file_times, file_dt)`` of a run from the decoded time axis
    (:func:`extract_time_info`).

    Under ``time_averaging: mean`` the times move to the window midpoints
    (:func:`_shift_to_midpoints`; ``window``: :func:`declared_window`), a
    single record only with a declared window; a configured
    ``numerics.file_dt`` takes the place of the detected interval and, when
    the axis could not be decoded, spaces the records by it.
    """
    if time_averaging == "mean" and file_times is not None:
        file_times = _shift_to_midpoints(file_times, window)
    if file_dt is not None:
        if file_times is None:
            file_times = np.arange(n_time_total, dtype=np.float64) * file_dt
        return file_times, file_dt
    return file_times, file_dt_detected


def run_auto_dt(file_dt: Optional[float],
                file_times: Optional[np.ndarray]) -> Optional[float]:
    """The step of a run without ``numerics.dt``: the record interval
    (:func:`run_record_axis`), else the median spacing of the record times,
    else None."""
    if file_dt is None and file_times is not None and len(file_times) > 1:
        return float(np.median(np.diff(file_times)))
    return file_dt


def refuse_unknown_clock(dt: Optional[float], temporal_interp: bool,
                         file_times: Optional[np.ndarray], file_dt: Optional[float]) -> None:
    """Refuse a run whose clock the files do not give, before any output: one between the
    records (``temporal_interp``) of unknown times, one without a step (``dt`` None) where
    :func:`run_auto_dt` finds none.  ``file_times``, ``file_dt``: :func:`run_axis`.
    ``run_tracking`` and ``kelp info`` call it."""
    if temporal_interp and file_times is None:
        raise ValueError(
            "temporal_interp: true needs a physical time axis, but the "
            "dataset's 'time' coordinate could not be decoded (missing, an "
            "index 0..N-1 without units, or unparseable); set "
            "numerics.file_dt to declare the snapshot interval, or set "
            "temporal_interp: false")
    if dt is None and run_auto_dt(file_dt, file_times) is None:
        raise ValueError(
            "Cannot auto-detect dt from file time coordinate. "
            "Please set numerics.dt (and optionally numerics.file_dt) in the config."
        )


def run_axis(config, ds) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """``(file_times, file_dt)`` of :func:`run_record_axis` for a configured run on the
    opened dataset ``ds`` (None: what the configuration alone says)."""
    time_avg, _assumed = resolved_time_averaging(config)
    times, file_dt = extract_time_info(ds) if ds is not None else (None, None)
    n_time = int(ds.sizes.get("time", 0)) if ds is not None else 0
    return run_record_axis(times, file_dt, n_time, time_averaging=time_avg,
                           file_dt=config.numerics.file_dt,
                           window=None if ds is None else declared_window(ds))


def _iso_components(text: str):
    """``(Y, M, D, h, m, s, us)`` of an ISO date string, not validated
    against any calendar (the caller builds the date in the axis calendar)."""
    from ..core.release import parse_iso_date
    return parse_iso_date(text, key="start_date")


def _resolve_start_date(ds, start_date_str: str, file_times: np.ndarray,
                        temporal_interp: bool):
    """Resolve a start_date string to a file index and optional sim_time.

    Parameters
    ----------
    ds : xr.Dataset
        Open dataset with a ``time`` dimension.
    start_date_str : str
        ISO-format datetime, e.g. ``"2020-01-15T00:00"``.
    file_times : np.ndarray
        Seconds-since-first-timestep array from ``extract_time_info``.
    temporal_interp : bool
        Whether temporal interpolation is enabled.

    Returns
    -------
    (start_idx, sim_time_start)
        ``start_idx`` — file time index to start reading from.
        ``sim_time_start`` — float seconds offset into ``file_times`` to
        begin the simulation.  Equals ``file_times[start_idx]`` when the
        requested time matches a file snapshot exactly, or a between-snapshot
        value when temporal interpolation is used.  With temporal
        interpolation it is the requested instant itself (seconds since the
        first raw stamp), exact stamp or not; in discrete mode (exact stamps
        only) it is the record's time, which under ``time_averaging: mean``
        is its window centre.

    Raises
    ------
    ValueError
        If ``start_date`` does not match any file time and
        ``temporal_interp`` is False, or if the requested time is outside
        the file time range, or if the dataset has no usable time coordinate.
    """
    import pandas as pd

    if file_times is None or "time" not in ds.dims:
        raise ValueError(
            "start_date requires a dataset with an interpretable time "
            "coordinate (extract_time_info returned None)."
        )

    file_datetimes = ds["time"].values
    tattrs = ds["time"].attrs
    if (np.issubdtype(file_datetimes.dtype, np.number)
            and " since " in str(tattrs.get("units", "")).lower()):
        # an undecoded numeric CF axis: decode it with its own units and
        # calendar
        import xarray as _xr
        file_datetimes = np.asarray(_xr.coding.times.decode_cf_datetime(
            np.asarray(file_datetimes), str(tattrs["units"]),
            calendar=tattrs.get("calendar", "standard")))
    # Seconds of every RAW stamp and of the target, relative to the first raw
    # stamp, in the axis' own calendar (cftime noleap / 360_day / ...: the
    # datetime64 path compared across calendars and raised a TypeError).
    if np.issubdtype(file_datetimes.dtype, np.datetime64):
        stamp = pd.Timestamp(start_date_str)
        if stamp.tzinfo is not None:                    # an offset from UTC, as in ...T18:00-07:00
            stamp = stamp.tz_convert("UTC").tz_localize(None)
        target = np.datetime64(stamp)
        raw_sec = (file_datetimes - file_datetimes[0]) / np.timedelta64(1, "s")
        target_sec = (target - file_datetimes[0]) / np.timedelta64(1, "s")
    elif file_datetimes.dtype == object:
        t0 = file_datetimes[0]
        cal = getattr(t0, "calendar", None)
        # parse the ISO components WITHOUT Gregorian validation: 2001-02-30
        # is a valid 360_day date
        comps = _iso_components(start_date_str)
        try:
            if cal is not None:
                import cftime
                target = cftime.datetime(*comps, calendar=cal)
            else:
                import datetime as _dt
                target = _dt.datetime(*comps)
        except ValueError as exc:
            raise ValueError(
                f"start_date '{start_date_str}' does not exist in the "
                f"dataset's '{cal}' calendar: {exc}") from exc
        raw_sec = np.array([(v - t0).total_seconds() for v in file_datetimes])
        target_sec = (target - t0).total_seconds()
    else:
        raise ValueError(
            "start_date needs a time axis of dates (datetime64, cftime or a "
            f"numeric CF axis '<unit> since <epoch>'); got dtype "
            f"{file_datetimes.dtype} with units "
            f"{tattrs.get('units', None)!r}.")

    # Check exact match.  Discrete mode reads whole records: an exact stamp
    # starts its record (at the record's time; under time_averaging: mean the
    # window centre).  With temporal interpolation the run starts at the
    # requested INSTANT, exact stamp or not (below): otherwise an exact
    # stamp would start half a window before the date and a date one second
    # later on time — a 12 h jump on daily means.
    exact = np.where(np.asarray(raw_sec, dtype=np.float64) == float(target_sec))[0]
    if len(exact) > 0 and not temporal_interp:
        idx = int(exact[0])
        return idx, file_times[idx]

    # No exact match — need temporal interpolation
    if not temporal_interp:
        raise ValueError(
            f"start_date '{start_date_str}' does not match any file timestep. "
            f"Either use an exact file time or set temporal_interp: true in "
            f"the config so the simulation can start between file snapshots."
        )

    # Offset in seconds from the first raw stamp: the physical instant (the
    # run clock's origin).  Under time_averaging: mean the records sit at
    # their window centres (file_times shifted) and the velocity at this
    # instant is interpolated between them.
    dt_offset = float(target_sec)
    if len(exact) > 0 and dt_offset > file_times[-1]:
        # The last stamp of time-averaged records lies past the last window
        # centre, where nothing is left to interpolate towards: keep the
        # record start it always had.
        idx = int(exact[0])
        warnings.warn(
            f"start_date '{start_date_str}' is the last stamp of time-"
            "averaged records: the run starts at that record's window "
            "centre, half a record earlier (there is no later record to "
            "interpolate towards)", RuntimeWarning, stacklevel=2)
        return idx, file_times[idx]
    if dt_offset < 0 or dt_offset > file_times[-1]:
        head = (f"start_date '{start_date_str}' is outside the file time range "
                f"({file_datetimes[0]} .. {file_datetimes[-1]})")
        if TIME_WINDOWS in ds.coords:
            win = ds.coords[TIME_WINDOWS].values
            raise ValueError(
                f"{head}: the records are means and stand at the centre of their averaging windows, "
                f"so the first half of the first window (from {win[0, 0]}) and the second half of the "
                f"last one (to {win[-1, 1]}) have a record on one side only; time.on_exhausted: cycle "
                "does not change that. Give one more file before or after, or a start_date between "
                f"{file_datetimes[0]} and {file_datetimes[-1]}")
        if abs(file_times[-1] - raw_sec[-1]) > 1.0:             # moved to the window centres
            raise ValueError(
                f"{head}; with temporal interpolation a start must lie between the first "
                "stamp and the last record's time (under time_averaging: mean, "
                "the last window centre) or be the last stamp itself.")
        raise ValueError(f"{head}; with temporal interpolation a start must lie between the first "
                         "and the last record.")

    # start_idx = index of the snapshot just before the target
    idx = int(np.searchsorted(file_times, dt_offset, side="right")) - 1
    idx = max(0, min(idx, len(file_times) - 1))

    return idx, float(dt_offset)


def run_clock_start(config, ds, *, dt: float
                    ) -> Tuple[Optional[np.ndarray], int, Optional[float],
                               Optional[int]]:
    """Where a configured run starts on the forcing time axis, resolved as
    ``run_tracking`` resolves it, without the tracking loop.

    The steps, in ``run_tracking``'s order: the record times of
    :func:`extract_time_info`; the midpoint shift of a decoded axis of more
    than one record when no record-time options resolved the times and
    ``data.time_averaging`` (or, unset, :func:`default_time_averaging`) is
    ``mean`` (an invalid value is refused with the run's message); an axis
    that does not decode becomes ``arange(n) * numerics.file_dt`` when that
    is set (never shifted); ``time.start_date`` through
    :func:`_resolve_start_date` with ``n_steps`` from ``time.duration_days``
    (``int(days * 86400 / dt)``) or :func:`~kelp.core.config.resolve_time_params`;
    without it ``resolve_time_params`` and the legacy backward rule (a
    backward run with ``end_time_idx`` and no ``n_steps`` starts at
    ``end_time_idx``).  Nothing is printed and no warning is issued.

    Parameters
    ----------
    config : AppConfig
    ds : xr.Dataset
        The dataset as :func:`_open_run_dataset` opens it (the record-time
        options already applied).
    dt : float
        The run's step (s), as ``run_tracking`` resolves ``numerics.dt``.

    Returns
    -------
    (file_times, start_idx, sim_time_start, n_steps)
        ``file_times`` as the run uses them (seconds from the first raw
        record, ``None`` when the axis is unknown); the start record;
        ``sim_time_start`` (``None`` without ``time.start_date``); the
        number of steps.

    Raises
    ------
    ValueError
        As the run raises: an invalid ``data.time_averaging``, a
        ``start_date`` that does not resolve, a time section without
        ``n_steps`` or ``end_time_idx``.
    """
    from ..core.config import resolve_time_params

    file_times, _ = extract_time_info(ds)
    n_time_total = int(ds.sizes["time"]) if "time" in ds.dims else 0

    if _record_time_mode(config) is not None:
        time_avg = None                       # the times are already resolved
    else:
        time_avg = config.data.time_averaging
        if time_avg is None:
            time_avg = default_time_averaging(config.mesh.type)
        elif time_avg not in ("mean", "instant"):
            raise ValueError(
                f"data.time_averaging must be 'mean' or 'instant', got '{time_avg}'"
            )
    if time_avg == "mean" and file_times is not None:
        file_times = _shift_to_midpoints(file_times, declared_window(ds))
    if config.numerics.file_dt is not None and file_times is None:
        file_times = (np.arange(n_time_total, dtype=np.float64)
                      * config.numerics.file_dt)

    t = config.time
    sim_time_start = None
    if t.start_date is not None:
        start_idx, sim_time_start = _resolve_start_date(
            ds, t.start_date, file_times, bool(config.numerics.temporal_interp))
        if t.duration_days is not None:
            n_steps = int(t.duration_days * 86400.0 / dt)
        else:
            _, n_steps = resolve_time_params(t)
    else:
        start_idx, n_steps = resolve_time_params(t)
    if (t.start_date is None and t.n_steps is None
            and t.end_time_idx is not None and config.mode.time_dir < 0):
        start_idx = t.end_time_idx
    return file_times, int(start_idx), sim_time_start, n_steps


def start_records(config, ds) -> List[int]:
    """The record the first step of every realization reads: one index per realization, in
    their order, without repeats.

    The start of :func:`run_clock_start`, ``time.run_interval`` further for each later
    realization, wrapped into the records (``on_exhausted: cycle``) or clipped into them, as
    :func:`kelp.engine.preflight.preflight_clock` gives it.  No step length is needed: only
    the number of steps depends on it.
    """
    dt = config.numerics.dt
    start = run_clock_start(config, ds, dt=1.0 if dt is None else dt)[1]
    n_time = int(ds.sizes["time"]) if "time" in ds.dims else 1
    t = config.time
    every = (start + i * int(t.run_interval) for i in range(int(t.num_runs)))
    return list(dict.fromkeys(i % n_time if t.on_exhausted == "cycle"
                              else max(0, min(i, n_time - 1)) for i in every))


def _levels_end(mesh) -> Optional[str]:
    """The depth in words at which ``mode.max_levels`` ends the fields of ``mesh`` above the sea
    floor, else None."""
    full = mesh.metadata.get("sigma_full")
    if full is not None and mesh.vertical_coord == "sigma":
        if mesh.sigma[-1] > full[-1]:
            return f"{1.0 - mesh.sigma[-1]:g} of the depth of the water"
    elif full is not None and mesh.sigma[-1] < min(float(np.max(mesh.depth)), full[-1]):
        return f"{mesh.sigma[-1]:g} m"
    return None


def check_scalars(reader, ds, mesh, mode, names: Sequence[str]) -> None:
    """Refuse the scalars ``names`` that ``reader`` cannot read, by the names and dimensions
    of ``ds``: its ``check_scalar_fields``, which its ``read_scalar_fields`` calls too.  No value
    is read (a record in 3-D may be gigabytes), so ``kelp info`` asks here where a run
    reads the start record.  A reader without that function refuses in ``open_dataset``."""
    check = getattr(reader, "check_scalar_fields", None)
    if check is not None and names:
        check(ds, mesh, [str(n) for n in names], mode)


def _statistics_variable_error(name: str, exc: Exception) -> ValueError:
    """The refusal of a name of ``statistics.variables`` the reader refused with ``exc``."""
    return ValueError(
        f"statistics.variables: {name!r} cannot be read from the "
        f"run's dataset at the start record ({exc}); valid: the "
        "name of a scalar variable the dataset holds")


def check_statistics_variables(reader, ds, mesh, config) -> None:
    """:func:`check_scalars` for the names ``statistics.variables`` adds to the run, with the
    text of the run (``tracking._statistics_variable_bytes``).  ``kelp info`` calls it."""
    for name in _added_read_vars(config):
        try:
            check_scalars(reader, ds, mesh, config.mode, [name])
        except (ValueError, KeyError) as exc:
            raise _statistics_variable_error(name, exc) from exc


def _refuse_beaching_inputs(config, ds) -> None:
    """The refusals of a beaching configuration on the opened dataset:
    ``beaching.use_eta`` without a sea-surface height.  ``run_tracking``,
    ``kelp info`` and ``kelp.statistics.FlowSampler`` call it (beaching enabled)."""
    beach_cfg = config.numerics.beaching
    eta_names = ["ssh", "eta", "zos"]
    cfg_eta = getattr(config.mode, "var_eta", None)
    if cfg_eta:
        eta_names.append(cfg_eta)
    if (beach_cfg.use_eta and "fesom14_has_eta" in ds.attrs
            and not int(ds.attrs["fesom14_has_eta"])):
        # the FESOM 1.4 reader opened no sea-surface height: eta = 0
        name = cfg_eta or "zos"
        raise ValueError(
            "beaching.use_eta: true needs the sea-surface height, but no "
            f"file under data.ncinput holds {name!r} (FESOM 1.4 data "
            "without it has eta = 0 everywhere, so eta never dries a "
            f"node). Add the {name!r} files to data.ncinput (or set "
            "mode.var_eta to the name the files use), or set "
            "beaching.use_eta: false")
    if beach_cfg.use_eta and not any(k in ds for k in eta_names):
        raise ValueError(
            "beaching.use_eta=true requires an ssh/eta/zos (or the "
            "configured mode.var_eta) variable in the dataset (the "
            "FESOM2 reader otherwise substitutes zeros, hiding all "
            "eta-driven drying).")


def check_az_source(config, reader, mesh, ds) -> None:
    """Refuse a run whose vertical kick (``numerics.diffusion.az_enabled``) has a source it
    cannot use.

    One check for ``run_tracking``, ``kelp info`` and ``FlowSampler``, right after the dataset
    is opened and prepared: before any preflight and any output.  A run without the kick
    (:func:`kelp.core.config.az_kick_runs`) returns at once.

    Raises
    ------
    ValueError
        A field on a reader that reads none; a 2-D run; the range of ``az_dt_sub_max``; a
        field that is not in the dataset; what the reader's ``check_var_az`` refuses.

    Warns
    -----
    RuntimeWarning
        ``mode.max_levels`` cuts the field above the sea floor.
    """
    from ..core.config import az_kick_runs, check_az_dt_sub_max, var_az_refusal
    diffusion = config.numerics.diffusion
    if not az_kick_runs(diffusion):
        return
    var_az = diffusion.var_az
    if var_az:
        refusal = var_az_refusal(config.mesh.type, config.mesh.options)
        if refusal is not None:
            raise ValueError(refusal)
    if not config.mode.Fdrift3D:
        raise ValueError(
            "diffusion.az_enabled requires 3-D tracking "
            "(mode.Fdrift3D: true): the vertical Az kick is "
            "meaningless in 2-D")
    check_az_dt_sub_max(diffusion)
    if not var_az:
        return
    if var_az not in ds:
        raise ValueError(
            f"diffusion.var_az={var_az!r} not found in "
            f"the dataset (variables: {sorted(ds.data_vars)})")
    check = getattr(reader, "check_var_az", None)
    if check is not None:
        mode = {"mode_cfg": config.mode} if "mode_cfg" in inspect.signature(check).parameters else {}
        check(mesh, ds, var_az, start_records(config, ds), **mode)
    end = _levels_end(mesh)
    if end is not None:
        warnings.warn(
            f"mode.max_levels: {config.mode.max_levels} with diffusion.var_az: the field ends at "
            f"{end}, which is the bottom of the vertical kick; a particle below it "
            "is moved up to it. Keep the levels down to the depths the particles reach",
            RuntimeWarning, stacklevel=2)


# ---------------------------------------------------------------------------
# The record clock of a realization: shared by run_tracking, the preflight
# of the physics modules and `kelp info`.
# ---------------------------------------------------------------------------


def _index_to_sim_time(
    idx: int,
    file_times: np.ndarray,
    n_time_total: int,
    on_exhausted: str,
    dt: Optional[float] = None,
    *,
    cycle: Optional[Tuple[float, float]],
) -> float:
    """Return the sim-time corresponding to file index ``idx``.

    For ``on_exhausted == "cycle"`` indices outside ``[0, n_time_total)``
    wrap with full-period offset, where the period equals
    ``file_times[-1] - file_times[0] + trailing_interval`` (``cycle`` None)
    or ``cycle[0]`` (a ``(period, seam)`` tuple of
    :func:`~kelp.readers.exact_cycle`: the sum of the averaging windows); a
    single record repeats with the period ``dt`` (the run's step, the
    output's ``forcing_cycle_period``) when given, else 1 s, whatever
    ``cycle`` says.  For ``"stop"`` out-of-range indices are clamped to the
    valid range and ``cycle`` is not read (``run_tracking`` refuses such a
    start before it gets here; direct discrete calls still reach the clamp
    through ``_record_clock_origin``).
    """
    if n_time_total <= 0:
        return 0.0
    if on_exhausted == "cycle":
        # Synthetic 1s period for single-snapshot cycling, matching
        # _resolve_time_bracket's treatment of the same degenerate case.
        if n_time_total == 1:
            period = float(dt) if dt is not None else 1.0
        elif cycle is not None:
            period = cycle[0]
        else:
            period = (file_times[-1] - file_times[0]
                      + (file_times[-1] - file_times[-2]))
        n_full, rem = divmod(int(idx), n_time_total)
        return n_full * period + float(file_times[rem])
    # stop: clamp
    clipped = max(0, min(int(idx), n_time_total - 1))
    return float(file_times[clipped])


def _realization_starts(
    start_idx: int,
    sim_time_start: Optional[float],
    *,
    num_runs: int,
    run_interval: int,
    file_times,
    n_time_total: int,
    on_exhausted: str,
    dt: float,
    cyc,
) -> List[Tuple[int, Optional[float]]]:
    """The ``(start_idx, sim_time_start)`` of every realization of a run.

    Realization ``ire`` starts after ``ire`` applications of the shift
    between realizations, operation for operation: ``start_idx +=
    run_interval``, then (when ``sim_time_start`` is set, with a time axis)
    ``sim_time_start +=`` the difference of the ``_index_to_sim_time``
    values of the new and the previous index.  ``run_tracking`` gives the
    same list to the module and statistics preflights and to the
    realization loop, and ``kelp info`` forms it here too, so all see
    bit-identical starts.
    """
    starts: List[Tuple[int, Optional[float]]] = []
    for ire in range(int(num_runs)):
        if ire > 0:
            prev_idx = start_idx
            start_idx += run_interval
            if (
                sim_time_start is not None
                and file_times is not None
                and n_time_total > 0
            ):
                sim_time_start += (
                    _index_to_sim_time(start_idx, file_times, n_time_total,
                                       on_exhausted, dt=dt, cycle=cyc)
                    - _index_to_sim_time(prev_idx, file_times, n_time_total,
                                         on_exhausted, dt=dt, cycle=cyc)
                )
        starts.append((start_idx, sim_time_start))
    return starts


def refuse_realization_starts(config, *, start_idx: int, sim_time_start: Optional[float],
                              file_times, n_time_total: int, on_exhausted: str,
                              temporal_interp: bool, dt: float, cyc) -> None:
    """Refuse a run whose realizations do not all start on the records.

    Under ``on_exhausted: stop`` realization ``ire`` starts at time index
    ``start_idx + ire * time.run_interval``: an index outside ``[0,
    n_time_total)`` is refused (an interpolated run would fail in that
    realization, a discrete one would run zero steps), and in a
    time-interpolated run with ``time.start_date`` between records each
    start, shifted as :func:`_realization_starts` shifts it, must lie within
    the record times.  Under ``cycle`` every start wraps and nothing is
    refused.  ``run_tracking`` (through its ``_refuse_run_starts``) and
    ``kelp info`` call it on the start :func:`run_clock_start` resolves, so
    both refuse with one message.

    Raises
    ------
    ValueError
        Naming the realization, its start and the records.
    """
    if on_exhausted == "stop":
        for ire in range(config.time.num_runs):
            idx = start_idx + ire * config.time.run_interval
            if not 0 <= idx < n_time_total and ire == 0:
                raise ValueError(
                    f"the run starts at time index {idx} (time.start_time_idx, "
                    f"or time.end_time_idx for a backward run), outside the "
                    f"records [0, {n_time_total}) of the forcing "
                    f"(on_exhausted: stop); move the start onto the records")
            if not 0 <= idx < n_time_total:
                raise ValueError(
                    f"realization {ire} of time.num_runs = "
                    f"{config.time.num_runs} (time.run_interval = "
                    f"{config.time.run_interval}) starts at time index {idx}, "
                    f"outside the records [0, {n_time_total}) of the forcing "
                    f"(on_exhausted: stop); lower num_runs or run_interval, "
                    f"move the start, or set on_exhausted: cycle")
        # A start_date between records shifts every realization's start by
        # the record times between the start indices (the shift at the end
        # of the realization loop, repeated operation for operation): an
        # index on the records can still start past them, and that
        # realization would write no record.  Bound as _resolve_time_bracket's.
        if temporal_interp and sim_time_start is not None and n_time_total > 0:
            t_run = sim_time_start
            idx = start_idx
            for ire in range(config.time.num_runs):
                if ire > 0:
                    t_run += (
                        _index_to_sim_time(idx + config.time.run_interval,
                                           file_times, n_time_total,
                                           on_exhausted, dt=dt, cycle=cyc)
                        - _index_to_sim_time(idx, file_times, n_time_total,
                                             on_exhausted, dt=dt, cycle=cyc))
                    idx += config.time.run_interval
                if not (file_times[0] - 1e-6 <= t_run
                        <= file_times[-1] + 1e-6):
                    raise ValueError(
                        f"realization {ire} of time.num_runs = "
                        f"{config.time.num_runs} (time.run_interval = "
                        f"{config.time.run_interval}) starts {t_run:g} s "
                        f"after the first time stamp (time.start_date "
                        f"{config.time.start_date!r} plus {ire} x "
                        f"run_interval records), outside the record times "
                        f"[{file_times[0]:g}, {file_times[-1]:g}] s of the "
                        f"forcing (on_exhausted: stop); lower num_runs or "
                        f"run_interval, move time.start_date, or set "
                        f"on_exhausted: cycle")



def off_the_records(sim_time: float, file_times, tol: float = 1e-6) -> bool:
    """Whether a time-interpolated step that starts at ``sim_time`` has no forcing
    under ``on_exhausted: stop``."""
    return bool(sim_time < file_times[0] - tol or sim_time > file_times[-1] + tol)


def _instant_text(t: float, epoch: Optional[Tuple[str, str]]) -> str:
    """A time of the run clock as a date of the axis, else in seconds."""
    if epoch is None:
        return f"{t:.10g} s"
    import cftime
    return _render_fields(cftime.num2date(round(t, 3), epoch[0], calendar=epoch[1],
                                          only_use_cftime_datetimes=True))


def forcing_end_text(ds, file_times, direction: int) -> str:
    """Where the forcing of a run in ``direction`` ends: its last instant, backward its first."""
    what = "the forcing ends" if direction >= 0 else "the forcing begins"
    if file_times is None:
        return f"{what} at its {'last' if direction >= 0 else 'first'} record"
    return f"{what} at " + _instant_text(float(file_times[-1 if direction >= 0 else 0]),
                                         time_axis_epoch(ds))


def run_lines(config, ds, *, file_times, n_time_total: int, start_idx: int,
              sim_time_start: Optional[float], n_steps: int, dt: float,
              temporal_interp: bool, cyc) -> List[str]:
    """The ``Run:`` line of the run log and of ``kelp info``: the first instant, the last
    one the run can reach, its steps, and at which instants the records lie.  With several
    realizations a line for the first and for the last one (every start between them lies
    between theirs).

    Parameters
    ----------
    config : AppConfig
    ds : xr.Dataset
        The run's dataset: the calendar of its axis.
    file_times, n_time_total, start_idx, sim_time_start, n_steps, dt, temporal_interp, cyc
        As the run resolves them, after its refusals.

    Returns
    -------
    list of str
        Empty for a time-interpolated run without a time axis (the run refuses it).
    """
    from bisect import bisect_left
    if temporal_interp and file_times is None:
        return []
    direction = 1 if config.mode.time_dir >= 0 else -1
    on_exhausted, dt = config.time.on_exhausted, abs(float(dt))
    epoch = None if file_times is None else time_axis_epoch(ds)
    averaging, _ = resolved_time_averaging(config)
    if averaging == RESOLVED_FROM_OPTIONS:
        how = "records at the instants of data.time_stamp and data.time_window"
    elif averaging == RESOLVED_BY_READER:
        how = "records at the instants the reader resolved"
    elif extract_time_info(ds)[0] is None:
        how = f"records {'numerics.file_dt' if file_times is not None else 'one step'} apart"
    elif n_time_total == 1:
        windowed = averaging == "mean" and declared_window(ds) is not None
        how = f"one record, at {'the centre of its window' if windowed else 'its stamp'} ({averaging})"
    elif averaging == "mean":
        how = ("records at the centres of their windows, half "
               f"{'an interval' if declared_window(ds) is None else 'a window'} before the stamps (mean)")
    else:
        how = f"records at their stamps ({averaging})"
    if epoch is None:
        how += "; seconds from the first " + ("record" if file_times is None else "stamp")
    if n_time_total == 1 and on_exhausted == "cycle":
        how += "; the only record is held for the whole run"
    # a step of a time-interpolated RK run that ends near a record ends on it
    tol = (_snapshot_band(dt) if config.numerics.integrator in ("rk2", "rk4", "rk45") else 1e-6)

    def line(label, idx, t0):
        if not (temporal_interp and t0 is not None):
            t0 = (idx * dt if file_times is None else
                  _index_to_sim_time(idx, file_times, n_time_total, on_exhausted, dt=dt, cycle=cyc))
        fit = int(n_steps)
        if on_exhausted == "stop" and temporal_interp:
            # no more steps than the records span
            reach = min(fit, int((file_times[-1] - file_times[0]) / dt) + 3)
            fit = bisect_left(range(reach), True, key=lambda k: off_the_records(
                t0 + k * dt * direction, file_times, tol))
        elif on_exhausted == "stop":                    # a record a step
            fit = min(fit, n_time_total - idx if direction > 0 else idx + 1)
        text = (f"  {label:<19}{_instant_text(t0, epoch)} -> "
                f"{_instant_text(t0 + fit * dt * direction, epoch)}, ")
        if fit < n_steps:
            text += (f"only {fit} of {n_steps} steps: {forcing_end_text(ds, file_times, direction)} "
                     "(time.on_exhausted: stop; cycle repeats the records)")
        else:
            text += f"{n_steps} steps"
        return f"{text}; {how}"

    n = int(config.time.num_runs)
    starts = _realization_starts(
        start_idx, sim_time_start, num_runs=n, run_interval=config.time.run_interval,
        file_times=file_times, n_time_total=n_time_total, on_exhausted=on_exhausted, dt=dt, cyc=cyc)
    if n == 1:
        return [line("Run:", *starts[0])]
    return [line(f"Run {k + 1} of {n}:", *starts[k]) for k in (0, n - 1)]


def _snapshot_band(dt) -> float:
    """Seconds within which a step of ``dt`` that reaches a record is ON it.

    The run clock (``sim_time += dt``) carries roundoff when ``dt`` is not a
    whole number of seconds, and decoded stamps carry up to a microsecond.
    A step that ends within this band of a record ends exactly on it (its
    length is the distance to the record, the clock is set to the record),
    and a query this close below a record starts on it
    (``_resolve_time_bracket``).  On the step grid that
    :func:`_check_step_grid` enforces, nothing but roundoff ends this close
    to a record.
    """
    return 1e-5 * max(abs(float(dt)), 1.0)


def _cycle_period(file_times, n_time_total, cycle):
    """The period of ``on_exhausted: cycle``: the exact period ``cycle[0]``,
    else the span of the records plus the last interval."""
    if cycle is not None:
        return cycle[0]
    last_dt = file_times[-1] - file_times[-2] if n_time_total > 1 else 1.0
    return file_times[-1] - file_times[0] + last_dt


def _reached_records(ft, *, on_exhausted, cycle, dt, sim_time, n_steps, direction):
    """``(records, period)``: the times of the records a run reaches from ``sim_time``, in the
    order it does, to within :func:`_snapshot_band`; ``n_steps`` None: to the end of the
    records (one period under ``cycle``).  ``period`` is None without ``cycle``."""
    band = _snapshot_band(dt)
    d = 1.0 if direction >= 0 else -1.0
    t0 = float(sim_time)
    if on_exhausted == "cycle":
        period = float(_cycle_period(ft, len(ft), cycle))
        span = period if n_steps is None else float(n_steps) * dt
    else:
        period = None
        span = (float(ft[-1] - t0) if d > 0 else float(t0 - ft[0])) \
            if n_steps is None else float(n_steps) * dt
    t1 = t0 + d * span
    lo, hi = min(t0, t1), max(t0, t1)
    if period is not None:
        m0 = int(np.floor((lo - ft[0]) / period)) - 1
        m1 = int(np.floor((hi - ft[0]) / period)) + 1
        rec = (ft[None, :] + period * np.arange(m0, m1 + 1)[:, None]).ravel()
    else:
        rec = ft
    rec = np.unique(rec[(rec >= lo - band) & (rec <= hi + band)])
    return (rec if d > 0 else rec[::-1]), period


def _whole_second_steps(offs) -> Tuple[int, List[int]]:
    """``(gcd, its divisors)`` of distances to records in seconds: the whole-second steps that
    land on every one of them; ``(0, [])`` when a distance is no whole number of seconds."""
    if not offs.size or not np.all(np.abs(offs - np.rint(offs)) <= 1e-6):
        return 0, []
    gcd = int(np.gcd.reduce(np.rint(offs).astype(np.int64)))
    small = [q for q in range(1, int(np.sqrt(gcd)) + 1) if gcd % q == 0]
    return gcd, sorted(set(small + [gcd // q for q in small]))


def fitting_dt(limit, *, temporal_interp, file_times, n_time_total, on_exhausted, cycle, dt,
               starts, n_steps, direction) -> Optional[str]:
    """``"dt = <s> s"``: the largest whole-second step of at most ``limit`` seconds that lands on
    every record a run of the length ``n_steps * dt`` reaches, as :func:`_check_step_grid` wants
    it.  Discrete mode takes no step but the record interval: the text then names
    ``numerics.temporal_interp: true`` too.

    ``starts`` are pairs of a record index and a clock (None: the clock of that record), one per
    realization.  A run that reaches no record is taken to the end of the records.  None where
    there is no such step: no usable time axis, records that are not whole seconds away.
    """
    n = int(n_time_total)
    if file_times is None or n < 2:
        return None
    ft = np.asarray(file_times, dtype=np.float64)[:n]
    dt = abs(float(dt))
    away = []
    for idx, t0 in starts:
        if t0 is None:
            t0 = _index_to_sim_time(idx, ft, n, on_exhausted, dt=dt, cycle=cycle)
        # one step more: a run of a set duration may end up to one old step later with a new one
        for steps in (None if n_steps is None else n_steps + 1, None):
            rec, _ = _reached_records(ft, on_exhausted=on_exhausted, cycle=cycle, dt=dt,
                                      sim_time=t0, n_steps=steps, direction=direction)
            offs = np.abs(rec - float(t0))
            offs = offs[offs > _snapshot_band(dt)]
            if offs.size:
                break
        away.append(offs)
    fit = [q for q in _whole_second_steps(np.concatenate(away))[1] if q <= limit]
    if not fit:
        return None
    return f"dt = {fit[-1]} s" + ("" if temporal_interp else
                                  " with numerics.temporal_interp: true")


def _check_step_grid(*, integrator, temporal_interp, file_times, n_time_total,
                     on_exhausted, cycle, dt, sim_time, n_steps, direction):
    """Refuse a time-interpolated RK run whose steps do not land on the records.

    A time-interpolated RK step (RK2, RK4, RK45) takes the field at its start
    and the record ahead; a step that crosses a record without ending on it
    would need the next pair for its later stages and runs on the steady
    velocity of its start instead.  So every record the run reaches must lie
    on the step grid: a whole number of steps from the start (``sim_time``)
    and from the previous record, to within :func:`_snapshot_band` (under
    ``cycle`` the records of every pass, so the seam too).  From the start so
    that the output's record times (start + n dt) stay on the records however
    long the run; from the previous record because the loop sets the clock to
    each record it reaches.  Euler (one stage) and discrete mode are
    not checked.  ``n_steps`` None checks to the end of the records (one
    period under ``cycle``).
    """
    if (not temporal_interp or integrator not in ("rk2", "rk4", "rk45")
            or file_times is None or dt is None or sim_time is None):
        return
    n = int(n_time_total if n_time_total is not None else len(file_times))
    if n < 2:
        return
    ft = np.asarray(file_times, dtype=np.float64)[:n]
    dt = abs(float(dt))
    band = _snapshot_band(dt)
    t0 = float(sim_time)
    rec, period = _reached_records(ft, on_exhausted=on_exhausted, cycle=cycle, dt=dt,
                                   sim_time=t0, n_steps=n_steps, direction=direction)
    if rec.size == 0:
        return
    # from the start (the output's record times, start + n dt, stay on the
    # records) and from the previous record (the loop sets the clock to each
    # record it reaches, so the misses of two records must not add up)
    offs = np.abs(rec - t0)
    gaps = np.abs(np.diff(np.r_[t0, rec]))
    miss_o = np.abs(offs - np.rint(offs / dt) * dt)
    miss_g = np.abs(gaps - np.rint(gaps / dt) * dt)
    bad = np.flatnonzero((miss_o > band) | (miss_g > band))
    if bad.size == 0:
        return
    i = int(bad[0])
    if i == 0:
        where = (f"the run starts {offs[0]:.10g} s from the record at "
                 f"{rec[0]:.10g} s, which is {offs[0] / dt:.9g} steps")
    elif miss_o[i] > band:
        where = (f"the record at {rec[i]:.10g} s lies {offs[i]:.10g} s from "
                 f"the start at {t0:.10g} s, which is {offs[i] / dt:.9g} "
                 "steps")
    else:
        where = (f"the records at {rec[i - 1]:.10g} s and {rec[i]:.10g} s "
                 f"are {gaps[i]:.10g} s apart, which is {gaps[i] / dt:.9g} "
                 "steps")
    if period is not None and not (ft[0] <= rec[i] <= ft[-1]):
        where += (" (a record of another pass of on_exhausted: cycle, times "
                  "counted from the first record of the axis)")
    # suggest whole-second steps that fit every record, when the distances
    # are whole seconds
    hint = ""
    gcd, divs = _whole_second_steps(offs[offs > band])
    if divs:
        above = [q for q in divs if q > dt][:2]
        below = [q for q in divs if q < dt][-2:]
        fits = sorted(above + below, reverse=True)
        if fits:
            hint = (f" Steps that fit a run of the same duration (divisors "
                    f"of {gcd} s near dt): "
                    + ", ".join(f"{q} s" for q in fits) + ".")
    raise ValueError(
        f"numerics.dt = {dt:.10g} s does not land on the records: {where}. "
        f"With temporal_interp: true, {integrator} takes the velocity at the "
        "start of each step and at the record ahead, so a step that crosses "
        "a record would run on the steady velocity of its start; every "
        "record the run reaches must be a whole number of steps away from "
        f"the start.{hint} Move time.start_date "
        "onto the step grid when the start is the problem, or use integrator: "
        "euler.")


def _check_discrete_dt(dt, temporal_interp, file_dt, file_times, n_records=None):
    """Refuse a step unlike the record spacing in discrete mode.

    Discrete mode (``temporal_interp`` off) reads the next record every step
    while the particles move by ``dt``; a ``dt`` unlike the record spacing
    runs the forcing at another speed than the particles.  The spacing is
    that of ``file_times`` whenever two or more record times are known (a
    configured ``numerics.file_dt`` describes a file WITHOUT a usable axis
    and cannot override a decoded one — it would let calendar months pass),
    else ``file_dt``; ``max(0.1 s, 1e-3 spacing)`` of stamp
    jitter is allowed.  Irregular record times (calendar months, a gap) fit no
    single ``dt`` and are refused -- interpolated mode handles them.  Fewer
    than two records, or no time axis at all: nothing to compare.
    """
    if temporal_interp or dt is None:
        return
    n = len(file_times) if file_times is not None else n_records
    if n is not None and n < 2:
        return
    dt = float(dt)
    d = (np.abs(np.diff(np.asarray(file_times, dtype=np.float64)))
         if file_times is not None and len(file_times) >= 2 else None)
    if d is not None and d.max() > 0.0:
        # the axis decides unless it has no positive spacing at all (all
        # stamps equal: a repeated-snapshot file, which the docs send to
        # numerics.file_dt); one repeated stamp in a moving axis is
        # irregular and refused below
        if not np.allclose(d, d[0], rtol=1e-3, atol=0.0):
            raise ValueError(
                f"the record times are irregular ({d.min():g}..{d.max():g} s "
                "between records), which no single numerics.dt matches in "
                "discrete mode (temporal_interp: false), where every step "
                "reads the next record while the particles move by dt; set "
                "temporal_interp: true")
        file_dt = float(d[0])
    elif file_dt is None:
        return
    file_dt = float(file_dt)
    if abs(dt - file_dt) <= max(0.1, 1e-3 * file_dt):
        return
    raise ValueError(
        f"numerics.dt = {dt:g} s differs from the file step {file_dt:g} s in "
        "discrete mode (temporal_interp: false), where every step reads the "
        "next record while the particles move by dt; set dt equal to the "
        "file step, or set temporal_interp: true to sub-step between records")


def _refuse_discrete_exact_cycle(cycle) -> None:
    """Refuse discrete mode on a cycle whose records have unequal windows.

    ``cycle`` is the run's value of :func:`~kelp.readers.exact_cycle`
    (None under ``stop`` or for the legacy rule: nothing to refuse).  A
    ``(period, seam)`` tuple means the forcing repeats after the sum of the
    averaging windows, with a seam unlike the record spacing; discrete mode
    reads one record per step of ``dt`` and cannot follow it.  Called by
    ``run_tracking`` before any output exists and by
    ``run_single_realization`` for direct callers, both before
    :func:`_check_discrete_dt`.
    """
    if cycle is None:
        return
    period, seam = cycle
    raise ValueError(
        "time.on_exhausted: cycle with numerics.temporal_interp: false is "
        "refused: the records' averaging windows differ in length, so the "
        f"forcing repeats after {period / 86400.0:g} d with a seam of "
        f"{seam / 86400.0:g} d between the last and the first record, which "
        "a discrete run (one record per step of dt) cannot follow. Set "
        "numerics.temporal_interp: true")


def refuse_step_grid_starts(config, *, start_idx: int, sim_time_start: Optional[float],
                            file_times, n_time_total: int, on_exhausted: str,
                            temporal_interp: bool, dt: float, cyc, n_steps) -> None:
    """Refuse a time-interpolated RK run whose steps do not land on the
    records, for every realization's start (:func:`_check_step_grid`).

    Realization ``ire`` starts at index ``start_idx + ire * time.run_interval``
    (its record time, or with ``time.start_date`` the start time shifted by
    the record times between the indices).  ``run_tracking`` (through its
    ``_refuse_run_starts``) calls it before any output exists, and ``kelp
    info`` for every run, so both refuse with one message.  Euler, discrete mode and a run without a time
    axis are not checked.

    Raises
    ------
    ValueError
        :func:`_check_step_grid`'s message.
    """
    if temporal_interp and file_times is not None and n_time_total > 0:
        _dir = 1 if config.mode.time_dir >= 0 else -1

        def _start_time(idx):
            if 0 <= idx < n_time_total:
                return float(file_times[idx])
            return _index_to_sim_time(idx, file_times, n_time_total,
                                      on_exhausted, dt=dt, cycle=cyc)

        for ire in range(config.time.num_runs):
            idx = start_idx + ire * config.time.run_interval
            t_run = (_start_time(idx) if sim_time_start is None
                     else sim_time_start + _start_time(idx)
                     - _start_time(start_idx))
            _check_step_grid(integrator=config.numerics.integrator,
                             temporal_interp=True, file_times=file_times,
                             n_time_total=n_time_total,
                             on_exhausted=on_exhausted, cycle=cyc, dt=dt,
                             sim_time=t_run, n_steps=n_steps, direction=_dir)


def info_release_offsets(config, ds, *, dt: float) -> Optional[np.ndarray]:
    """The release offsets of ``time.release_dates`` for ``kelp info``.

    Parameters
    ----------
    config : AppConfig
    ds : xr.Dataset
        The dataset as :func:`_open_run_dataset` opens it.
    dt : float
        The run's step (s).

    Returns
    -------
    np.ndarray or None
        ``None`` without ``time.release_dates``; else the float64 offsets
        ``k * |dt|`` of :func:`~kelp.core.release.release_date_offsets`,
        measured from the run clock's origin
        (:func:`~kelp.core.release.release_clock_origin` of
        :func:`run_clock_start`) on the calendar epoch of
        :func:`time_axis_epoch`, along the run direction.

    Raises
    ------
    ValueError
        The refusals of :func:`run_clock_start`, ``release_clock_origin``
        and ``release_date_offsets``.
    """
    dates = config.time.release_dates
    if dates is None:
        return None
    from ..core.release import release_clock_origin, release_date_offsets

    file_times, start_idx, sim_time_start, n_steps = run_clock_start(
        config, ds, dt=dt)
    n_time_total = int(ds.sizes["time"]) if "time" in ds.dims else 0
    t_g0 = release_clock_origin(
        temporal_interp=bool(config.numerics.temporal_interp),
        sim_time_start=sim_time_start, start_idx=start_idx,
        file_times=file_times, n_time_total=n_time_total, dt=dt)
    return release_date_offsets(
        dates, t_g0=t_g0, epoch=time_axis_epoch(ds), dt=dt,
        direction=1 if config.mode.time_dir >= 0 else -1, n_steps=n_steps)


# ---------------------------------------------------------------------------
# Diffusivity (Kh) loading helper — shared between readers
# ---------------------------------------------------------------------------

# Default Kh variable names tried in order when the user does not set
# ``DiffusionConfig.var_kh_zonal`` / ``var_kh_meridional`` explicitly.
_DEFAULT_KH_X_NAMES = ("Kh_zonal", "kh_zonal", "kh_x", "Kh")
_DEFAULT_KH_Y_NAMES = ("Kh_meridional", "kh_meridional", "kh_y")

#: one-time dedup for the anisotropic-Kh-under-rotation warning
_ANISO_KH_ROT_WARNED = set()

# Dim-name hints used to detect whether a Kh array is at nodes or elements.
# These match both FESOM-C (``node``, ``nele``) and FESOM2 (``nod2``,
# ``elem``) conventions.  Any unrecognised dim falls through to a
# shape-based fallback against ``mesh.n_nodes`` / ``mesh.n_elements``.
_NODE_DIM_HINTS = frozenset(("node", "nodes", "nod2", "nod2d", "nodes_2d"))
_ELEM_DIM_HINTS = frozenset(
    ("nele", "elem", "elem2", "elements", "elements_2d")
)


# Vertical / time dims that carry no horizontal location info; stripped
# before a metadata-only spatial-dim classification.
_VERTICAL_DIM_HINTS = frozenset(
    ("time", "nz1", "nz", "sigma", "sigmam1", "sigma_lay", "siglay", "siglev", "depth", "level")
)


def _detect_field_layout(da, mesh) -> str:
    """Classify a mesh-located DataArray as ``"node"`` or ``"element"``.

    Used for both diffusivity (Kh) and velocity (u/v) fields.  Tries
    dim-name hints first; falls back to a shape comparison against
    ``mesh.n_nodes`` / ``mesh.n_elements`` if the dim names are not
    recognised (handles ad-hoc test datasets).  Raises if neither check
    succeeds — silently picking one would smuggle an averaging /
    nearest-projection error all the way downstream.  The shape fallback
    reads ``da.values`` and therefore assumes any ``time`` axis has already
    been ``isel``'d away; use :func:`_classify_layout_meta` when a
    metadata-only (no data load) classification is required.
    """
    dims = set(da.dims)
    if dims & _NODE_DIM_HINTS:
        return "node"
    if dims & _ELEM_DIM_HINTS:
        return "element"
    # Fallback: shape match.  After ``isel(time=...)`` the array is 1D.
    arr = da.values
    n_nodes = getattr(mesh, "n_nodes", mesh.nodes_lon.shape[0])
    n_elems = getattr(mesh, "n_elements", mesh.elem_nodes.shape[0])
    if arr.size == n_nodes and arr.size != n_elems:
        return "node"
    if arr.size == n_elems and arr.size != n_nodes:
        return "element"
    raise ValueError(
        f"Field layout cannot be inferred from variable {da.name!r}: "
        f"dims={tuple(da.dims)}, shape={arr.shape}, "
        f"n_nodes={n_nodes}, n_elems={n_elems}.  "
        "Add a recognised dim name "
        f"({sorted(_NODE_DIM_HINTS)} or {sorted(_ELEM_DIM_HINTS)})."
    )


# kept for backwards compatibility (external callers); in-repo callers use either name
_detect_kh_layout = _detect_field_layout


def _classify_layout_meta(da, mesh) -> str:
    """Classify a DataArray's horizontal layout from METADATA only.

    Unlike :func:`_detect_field_layout`, this never touches ``da.values``
    — it inspects ``da.dims`` / ``da.sizes`` only, so it is safe for a
    pre-I/O probe (``probe_uv_layout``).  After stripping known
    vertical/time dims, a remaining dim is classified by name hint, or —
    for the single leftover spatial dim — by its size against
    ``mesh.n_nodes`` / ``mesh.n_elements``.  Raises if the layout is
    ambiguous (both/neither size match) or no spatial dim remains.
    """
    spatial = [d for d in da.dims if d not in _VERTICAL_DIM_HINTS]
    for d in spatial:
        if d in _NODE_DIM_HINTS:
            return "node"
        if d in _ELEM_DIM_HINTS:
            return "element"
    n_nodes = getattr(mesh, "n_nodes", mesh.nodes_lon.shape[0])
    n_elems = getattr(mesh, "n_elements", mesh.elem_nodes.shape[0])
    if len(spatial) != 1:
        raise ValueError(
            f"u/v layout cannot be inferred from variable {da.name!r}: "
            f"dims={tuple(da.dims)} leave spatial dims {spatial!r}; "
            "expected exactly one recognised or size-matchable spatial dim."
        )
    dim = spatial[0]
    size = da.sizes[dim]      # metadata — no data load
    if size == n_nodes and size != n_elems:
        return "node"
    if size == n_elems and size != n_nodes:
        return "element"
    raise ValueError(
        f"u/v layout cannot be inferred from variable {da.name!r}: "
        f"dim {dim!r} has size {size}, ambiguous against "
        f"n_nodes={n_nodes}, n_elems={n_elems}."
    )


def _resolve_kh_var_name(ds, override: Optional[str], defaults):
    """Return the dataset variable name for one Kh component, or None.

    ``override`` is the user-set ``DiffusionConfig.var_kh_*`` field; when
    provided, that exact name *must* exist in the dataset — otherwise we
    raise loudly so the user gets a clear error rather than a silent
    no-op.  When unset, the helper tries each entry in ``defaults`` in
    order and returns the first match.  Returns ``None`` if no override
    and no default name is found.
    """
    if override is not None:
        if override in ds:
            return override
        raise KeyError(
            f"Kh variable {override!r} not found in dataset; "
            f"available variables: {sorted(ds.data_vars)}"
        )
    for name in defaults:
        if name in ds:
            return name
    return None


def _read_kh_fields(ds, timestep, mesh, diffusion):
    """Load (kh_zonal, kh_meridional, kh_layout) from a dataset, times ``diffusion.var_kh_factor``.

    Returns ``None`` when ``diffusion`` is None, disabled, or no Kh
    variables are present.  Reader call sites can pass the result
    straight into ``VelocityField(kh_zonal=..., kh_meridional=...,
    kh_layout=...)``.

    Raises
    ------
    KeyError
        If the user explicitly set ``var_kh_zonal`` / ``var_kh_meridional``
        in the config but the corresponding variable is missing.
    ValueError
        If the two Kh variables disagree on layout or shape, or if the
        layout cannot be inferred.
    """
    if diffusion is None:
        return None
    if not getattr(diffusion, "enabled", False) or getattr(diffusion, "scheme", None) == "hastings1970":
        return None                             # (hastings1970 has its one field, var_kh)

    name_x = _resolve_kh_var_name(
        ds, getattr(diffusion, "var_kh_zonal", None), _DEFAULT_KH_X_NAMES
    )
    name_y = _resolve_kh_var_name(
        ds, getattr(diffusion, "var_kh_meridional", None), _DEFAULT_KH_Y_NAMES
    )
    if name_x is None or name_y is None:
        return None

    da_x = ds[name_x]
    da_y = ds[name_y]
    if "time" in da_x.dims:
        da_x = da_x.isel(time=timestep)
    if "time" in da_y.dims:
        da_y = da_y.isel(time=timestep)

    layout_x = _detect_kh_layout(da_x, mesh)
    layout_y = _detect_kh_layout(da_y, mesh)
    if layout_x != layout_y:
        raise ValueError(
            f"Kh layout mismatch: {name_x!r} is {layout_x}-based but "
            f"{name_y!r} is {layout_y}-based.  Re-export both fields on "
            "the same mesh location."
        )

    kh_x = np.asarray(da_x.values, dtype=np.float64)
    kh_y = np.asarray(da_y.values, dtype=np.float64)
    # Squeeze singleton extra dims (e.g. a vertical layer slice arriving
    # with an unsqueezed depth=1 axis).  Anything beyond a single
    # horizontal dim remains a hard error — the integrator kernels
    # assume 1-D Kh on the mesh.
    kh_x = np.squeeze(kh_x)
    kh_y = np.squeeze(kh_y)
    # C-order explicitly: with a non-leading time dim the isel above leaves a
    # STRIDED float64 view that asarray keeps, and the parallel Kh lerp in
    # VelocityField gates on contiguity.  No-op when C.
    kh_x = np.ascontiguousarray(kh_x)
    kh_y = np.ascontiguousarray(kh_y)

    n_nodes = getattr(mesh, "n_nodes", mesh.nodes_lon.shape[0])
    n_elems = getattr(mesh, "n_elements", mesh.elem_nodes.shape[0])
    expected_size = n_nodes if layout_x == "node" else n_elems
    for nm, arr in ((name_x, kh_x), (name_y, kh_y)):
        if arr.ndim != 1:
            raise ValueError(
                f"Kh variable {nm!r} must be 1-D after squeezing "
                f"(got shape {arr.shape}).  The reader expects a single "
                "horizontal dim matching the mesh."
            )
        if arr.size != expected_size:
            raise ValueError(
                f"Kh variable {nm!r} has size {arr.size} but layout "
                f"{layout_x!r} expects {expected_size} "
                f"(n_nodes={n_nodes}, n_elements={n_elems})."
            )
    if kh_x.shape != kh_y.shape:
        raise ValueError(
            f"Kh shape mismatch: {name_x!r} {kh_x.shape} vs "
            f"{name_y!r} {kh_y.shape}"
        )
    # Reject NaN/Inf — they would silently propagate into the SDE step
    # and quietly NaN out particle positions one step later.
    if not (np.all(np.isfinite(kh_x)) and np.all(np.isfinite(kh_y))):
        raise ValueError(
            f"Kh fields must be finite; {name_x!r} / {name_y!r} contain "
            "NaN or Inf values."
        )
    if np.any(kh_x < 0) or np.any(kh_y < 0):
        raise ValueError(
            "Kh fields must be non-negative; "
            f"min({name_x!r})={kh_x.min()}, min({name_y!r})={kh_y.min()}"
        )
    # Rotated frame + ANISOTROPIC pair: the two fields are a diagonal
    # diffusion tensor whose axes are the FRAME's east/north — under
    # mesh.rotation the ellipse turns with the frame instead of staying
    # geographic (declared behaviour; isotropic Kh is exactly
    # frame-invariant, spatial variation included).  Warn once per
    # (fields, frame) so the run is not silently mis-oriented.
    if (getattr(mesh, "rotation_angles", None) is not None
            and not np.array_equal(kh_x, kh_y)):
        key = (name_x, name_y, tuple(mesh.rotation_angles))
        if key not in _ANISO_KH_ROT_WARNED:
            _ANISO_KH_ROT_WARNED.add(key)
            warnings.warn(
                f"ANISOTROPIC Kh ({name_x!r} != {name_y!r}) under "
                "mesh.rotation: the pair is applied along the ROTATED "
                "axes, not geographic east/north. Use isotropic Kh "
                "(equal fields) under rotation; see "
                "docs/coordinate_frame.md §3.",
                RuntimeWarning,
            )
    if (factor := kh_factor(diffusion)) != 1.0:
        kh_x, kh_y = kh_x * factor, kh_y * factor
    return kh_x, kh_y, layout_x


def _detect_engine(path) -> str:
    """Return xarray engine name based on file path.

    Parameters
    ----------
    path : str or Path
        Path to a dataset file or directory.

    Returns
    -------
    str
        ``"zarr"`` for ``.zarr`` paths or directories containing ``.zattrs``
        (Zarr v2) or ``zarr.json`` (Zarr v3), ``"netcdf4"`` otherwise.
    """
    from pathlib import Path as _Path
    p = _Path(path)
    if p.suffix == ".zarr":
        return "zarr"
    if p.is_dir() and ((p / ".zattrs").exists() or (p / "zarr.json").exists()):
        return "zarr"
    return "netcdf4"


def _time_instants(obj):
    """Comparable form of ``obj``'s time coordinate: ``(kind, values)``.

    ``None`` when ``obj`` has no ``time`` index.  Instants that xarray
    would align are made equal here: a datetime64 index and a
    standard-calendar cftime index become ``datetime64[ns]``; an undecoded
    CF axis (``<unit> since <epoch>``) is decoded; a numeric axis with a bare
    unit token is scaled to seconds.  Anything else keeps its raw values,
    tagged with its units, so equal numbers in other units never match.
    """
    if "time" not in obj.dims or "time" not in obj.indexes:
        return None
    import pandas as pd
    idx = obj.indexes["time"]
    if isinstance(idx, pd.DatetimeIndex):
        return "datetime", np.asarray(idx.values).astype("datetime64[ns]")
    cal = getattr(idx, "calendar", None)
    if cal is not None:                                  # CFTimeIndex
        if cal in ("standard", "gregorian", "proleptic_gregorian"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        dti = idx.to_datetimeindex(time_unit="ns")
                    except TypeError:            # xarray < 2025.01: no time_unit
                        dti = idx.to_datetimeindex()
                return "datetime", np.asarray(dti.values).astype("datetime64[ns]")
            except Exception:                            # out of datetime64 range
                pass
        return f"cftime:{cal}", np.asarray(list(idx), dtype=object)
    vals = np.asarray(idx.values)
    attrs = obj["time"].attrs
    units = str(attrs.get("units", "")).strip()
    if np.issubdtype(vals.dtype, np.number) and " since " in units.lower():
        import xarray as _xr
        dec = _xr.coding.times.decode_cf_datetime(
            vals, units, calendar=attrs.get("calendar", "standard"))
        tmp = _xr.DataArray(np.zeros(len(vals)), dims="time",
                            coords={"time": np.asarray(dec)})
        return _time_instants(tmp)
    scale = _TIME_UNIT_SECONDS.get(units.lower())
    if scale is not None and np.issubdtype(vals.dtype, np.number):
        # integer microseconds: 0.1 s and 100 ms are one instant, and float
        # scaling must not split them
        us = vals.astype(np.float64) * (scale * 1e6)
        if np.isfinite(us).all():
            return "microseconds", np.round(us).astype(np.int64)
        return "microseconds", us
    return f"raw:{units}", vals


def _instant_keys(inst):
    """Hashable, ordered keys of a :func:`_time_instants` result."""
    kind, vals = inst
    return (vals.astype("int64") if kind == "datetime" else vals).tolist()


def _match_records(base, other):
    """Position in ``other`` of each of ``base``'s records.

    Returns ``(pos, why)``: ``pos`` is an int array over ``base``'s records
    (-1 where ``other`` has no such record), ``why`` a reason string when
    the two axes cannot be matched (``pos`` then None).  Rules:

    * either side without a ``time`` dimension: ``(None, None)``;
    * either side without a time coordinate: records pair by position,
      which needs equal counts;
    * identical axes (also with repeated stamps, e.g. concatenated segments
      with an overlap): records pair by position;
    * otherwise by instant (:func:`_time_instants`); refused when the kinds
      differ, a stamp is invalid (NaT/NaN), a side repeats a stamp, no stamp
      is shared, or — for numeric axes without an epoch, where a shared
      number can be a coincidence (0 days == 0 hours) — ``other`` holds a
      record inside ``base``'s span that is not one of ``base``'s.  Dates
      (datetime64 / cftime) are unambiguous instants, so a finer ``other``
      (a daily W next to a 2-day u extract) matches.
    """
    if "time" not in base.dims or "time" not in other.dims:
        return None, None
    nb, no = int(base.sizes["time"]), int(other.sizes["time"])
    if no == 0 and nb > 0:
        return None, "it has no records"
    tb, to = _time_instants(base), _time_instants(other)
    if tb is None or to is None:
        if nb != no:
            return None, f"{no} records against {nb} (no time coordinate to match them by)"
        return np.arange(nb), None
    (kb, vb), (ko, vo) = tb, to
    if kb != ko:
        return None, (f"time axes of another kind ({ko} against {kb}; "
                      f"{type(other.indexes['time']).__name__} against "
                      f"{type(base.indexes['time']).__name__})")
    kb_list, ko_list = _instant_keys(tb), _instant_keys(to)
    if nb == no and kb_list == ko_list:
        return np.arange(nb), None
    for v in (vb, vo):
        if (kb == "datetime" and np.isnat(v).any()) or (
                v.dtype.kind == "f" and np.isnan(v).any()):
            return None, "invalid time stamps (NaT/NaN)"
    if len(set(kb_list)) < nb or len(set(ko_list)) < no:
        return None, ("repeated time stamps that the other file does not "
                      "repeat identically: records cannot be matched by instant")
    lookup = {v: i for i, v in enumerate(ko_list)}
    pos = np.array([lookup.get(v, -1) for v in kb_list], dtype=np.int64)
    if nb and (pos < 0).all():
        return None, (f"no common time stamp ({vo[0]} .. {vo[-1]} against "
                      f"{vb[0]} .. {vb[-1]})")
    is_date = kb == "datetime" or kb.startswith("cftime:")
    if nb:
        lo, hi = min(kb_list), max(kb_list)
        known = set(kb_list)
        foreign = sum(1 for v in ko_list if lo <= v <= hi and v not in known)
        if foreign and not is_date:
            return None, (f"{foreign} of its records inside the span "
                          f"{vb[0]} .. {vb[-1]} are not records of it "
                          "(another cadence, origin or unit)")
        if foreign:
            # dates are unambiguous instants: a finer cadence is sub-sampled
            # onto base's records -- but say so, since a time-MEAN base next
            # to a finer field takes that field at single instants
            warnings.warn(
                f"{foreign} of its records lie between the records it is "
                f"attached to ({vb[0]} .. {vb[-1]}): a finer cadence is "
                "sub-sampled onto those records (if they are time means over "
                "a longer window, the attached values are not their mean)",
                RuntimeWarning, stacklevel=4)
    return pos, None


def _time_axis_mismatch(base, other) -> Optional[str]:
    """Why ``other`` is not on exactly ``base``'s records, or ``None``.

    xarray attaches one field onto another dataset by aligning the ``time``
    INDEX: a file whose stamps differ (another epoch, numeric seconds without
    units, another cadence, a sub-range) is silently padded with NaN at every
    unmatched record.  The answer is ``None`` when either side has no
    ``time`` dimension, or when both hold the same records in the same order
    (compared as instants, see :func:`_time_instants`; without a time
    coordinate on one side, by position).
    """
    pos, why = _match_records(base, other)
    if why is not None:
        return why
    if pos is None:
        return None
    nb, no = int(base.sizes["time"]), int(other.sizes["time"])
    if nb != no:
        return f"{no} records against {nb}"
    if not np.array_equal(pos, np.arange(nb)):
        return "the same number of records but other time stamps"
    return None


def _require_same_time_axis(base, other, what: str,
                            base_what: str = "the velocity file") -> None:
    """Raise ``ValueError`` unless ``other`` holds exactly ``base``'s records.

    For inputs that are paired by record POSITION (e.g. the u/v/ssh files of
    ``utils/reconstruct_w.py``); attachment by label uses
    :func:`_align_onto_time_axis`.
    """
    why = _time_axis_mismatch(base, other)
    if why is not None:
        raise ValueError(
            f"{what} does not share the time axis of {base_what}: {why}.")


def _align_onto_time_axis(base, other, what: str,
                          base_what: str = "the velocity file", *,
                          allow_missing: bool = False,
                          require_time: bool = False,
                          hint: str = "",
                          warn_missing: bool = False):
    """``other`` re-positioned onto ``base``'s records, or ``ValueError``.

    xarray attaches a field by its time labels and pads every unmatched
    record with NaN; this returns ``other`` with exactly ``base``'s records
    (and ``base``'s time coordinate), so the attachment is exact:

    * every record of ``base`` found in ``other`` (``other`` may hold more,
      e.g. a full-year W next to a cropped u file) -> those records;
    * ``allow_missing`` -> records of ``base`` absent from ``other`` become
      NaN (a W reconstructed for a ``time_range`` only; the reader refuses
      such a record when a run asks for it); without it they are refused;
    * no common stamp, another kind of axis, other units -> refused;
    * missing records may lie only outside ``other``'s own first..last
      stamp: a record of ``base`` inside that range that ``other`` lacks is
      another cadence (a daily W next to 6-hourly u), not the edge of a
      ``time_range``, and is refused;
    * ``require_time`` -> ``other`` without a ``time`` dimension is refused
      (a time-varying field must vary in time).

    The NaN fill of missing records is lazy (dask), so a partly covering
    file is not read into memory at open.
    """
    if "time" not in base.dims:
        return other
    if "time" not in other.dims:
        if require_time:
            raise ValueError(
                f"{what} has no time dimension, but {base_what} has "
                f"{int(base.sizes['time'])} records")
        return other
    pos, why = _match_records(base, other)
    if why is not None:
        raise ValueError(
            f"{what} does not share the time axis of {base_what}: {why}. "
            "Attached by label, its unmatched records would be NaN."
            + (f" {hint}" if hint else ""))
    missing = pos < 0
    if missing.any() and not allow_missing:
        raise ValueError(
            f"{what} does not cover the time axis of {base_what}: it lacks "
            f"{int(missing.sum())} of its {int(base.sizes['time'])} records; "
            "attached by label they would be NaN.")
    if missing.any():
        # Missing records may lie only OUTSIDE other's own first..last stamp
        # (the edges of a time_range block).  A velocity record between two
        # of other's stamps that other lacks is another cadence (a daily W
        # next to 6-hourly u, a monthly field next to daily u).
        kb = _instant_keys(_time_instants(base))
        ko = _instant_keys(_time_instants(other))
        lo, hi = min(ko), max(ko)
        holes = sum(1 for k, m in zip(kb, missing) if m and lo <= k <= hi)
        if holes:
            raise ValueError(
                f"{what} lacks {holes} records of {base_what} inside its own "
                "time range (another cadence): only a block of the velocity "
                "file's records (a reconstruct_w time_range) can be attached "
                "partly.")
    out = other.isel(time=np.where(missing, 0, pos))
    if "time" in base.coords:
        out = out.drop_vars("time", errors="ignore")
        out = out.assign_coords(time=base["time"].variable)
    # else: base has no clock — keep other's dates (the records paired by
    # position), as the label attach did; they may be the only time axis
    if missing.any() and warn_missing:
        idx = np.flatnonzero(missing)
        shown = ", ".join(str(int(i)) for i in idx[:6]) + (", ..." if idx.size > 6 else "")
        warnings.warn(
            f"{what} covers only part of the time axis of {base_what}: its "
            f"records {shown} ({idx.size} of {missing.size}) are NaN — a run "
            "that reads them (e.g. the sea surface for beaching.use_eta) "
            "sees no value there", RuntimeWarning, stacklevel=3)
    if missing.any():
        import xarray as _xr
        try:
            out = out.chunk({"time": 1})     # keep the NaN fill lazy
        except Exception:                    # no dask: fill eagerly
            pass
        out = out.where(_xr.DataArray(~missing, dims="time"))
        # a gap may now be a record the file does not have: FESOM2's mark that
        # a missing value is a zero (``fesom2._zero_is_missing``) no longer holds
        out.attrs = {k: v for k, v in out.attrs.items() if k != "mesh"}
    return out


_W_POSITIVE_VALUES = ("up", "down")


def resolve_w_sign(da, mode_cfg, family_default: str) -> float:
    """Factor that turns the file's vertical velocity into KELP's internal one.

    KELP integrates ``z += W * dt`` with ``z`` the positive-DOWN depth, so
    the internal ``VelocityField.w`` is positive downward.  Ocean models
    write the opposite: FESOM2 ``w`` (``oce_ale.F90``: ``dh/dt + div(hu)
    + (w^t - w^b) = 0``), FESOM-C ``w`` (``Wvel``, the flux through the
    sigma interfaces) and the HEALPix products (``wo``/``avg_wo``,
    "upward sea water velocity") are positive UP.

    The file's convention is resolved in this order: ``mode.w_positive``
    when it is ``"up"`` or ``"down"``; else the variable's ``positive``
    attribute; else a CF ``standard_name`` starting with ``upward`` /
    ``downward`` (``upward_sea_water_velocity``); else ``family_default``
    (the reader's verified producer convention).

    Parameters
    ----------
    da : xarray.DataArray
        The vertical-velocity variable as opened (only ``attrs`` is read).
    mode_cfg : ModeConfig or namespace
        May lack ``w_positive`` (direct callers) — treated as ``"auto"``.
    family_default : {"up", "down"}
        Convention of the reader's producer when nothing else says.

    Returns
    -------
    float
        ``-1.0`` for a positive-up file, ``+1.0`` for positive-down.
    """
    choice = str(getattr(mode_cfg, "w_positive", "auto") or "auto").lower()
    if choice not in _W_POSITIVE_VALUES:
        attrs = getattr(da, "attrs", {})
        attr = str(attrs.get("positive", "")).strip().lower()
        std = str(attrs.get("standard_name", "")).strip().lower()
        if attr in _W_POSITIVE_VALUES:
            choice = attr
        elif std.startswith("upward"):          # CF: upward_sea_water_velocity
            choice = "up"
        elif std.startswith("downward"):
            choice = "down"
        else:
            choice = family_default
    if choice not in _W_POSITIVE_VALUES:
        raise ValueError(f"family_default must be 'up' or 'down', got "
                         f"{family_default!r}")
    return -1.0 if choice == "up" else 1.0


#: the FESOM2 global attributes of the vector frame (``io_meandata.F90``
#: writes them with the prefix ``FESOM_``): the vectors were rotated back to
#: geographic east/north before writing; the model ran on a rotated grid
FESOM_FRAME_ATTRS = ("FESOM_autorotate_back_to_geo", "FESOM_force_rotation")


def check_fesom_frame(attrs, where: str) -> str:
    """The FESOM2 vector-frame rule on the global attributes of one opened
    source file or store of ``u`` or ``v``.

    FESOM2 stores a Fortran logical as an integer: older versions write
    ``.true.`` as -1 (the CORE2 output), newer ones as 1
    (``io_meandata.F90``: ``merge(1, 0, ...)``), so both flags are compared
    with ``!= 0``.  ``FESOM_autorotate_back_to_geo != 0``: the vectors are
    geographic.  ``FESOM_autorotate_back_to_geo == 0`` with
    ``FESOM_force_rotation == 0`` (or absent): the mesh is not rotated, so
    the vectors are geographic.  ``FESOM_autorotate_back_to_geo == 0`` with
    ``FESOM_force_rotation != 0``: the vectors are in the model's rotated
    frame, which cannot be rotated back (the Euler angles are not in the
    output) — refused.  Only ``FESOM_force_rotation`` present, or neither
    attribute: accepted.  ``mesh.rotation`` (KELP's own tracking frame) is a
    different thing and is not read here.

    Only reads ``attrs``; the readers call it on each source file before
    they take bare variables out of it (an assembled dataset keeps no
    global attributes).

    Parameters
    ----------
    attrs : Mapping
        The global attributes of the opened file or store.
    where : str
        The file or store, named in the refusal.

    Returns
    -------
    str
        ``"geographic (<name> = <value>, ...)"`` naming the attributes
        present, or ``"no FESOM attributes"``.

    Raises
    ------
    ValueError
        Vectors in the model's rotated frame.
    """
    auto_key, force_key = FESOM_FRAME_ATTRS
    present = [(k, attrs[k]) for k in FESOM_FRAME_ATTRS if k in attrs]
    if not present:
        return "no FESOM attributes"
    if auto_key in attrs and force_key in attrs:
        auto, force = attrs[auto_key], attrs[force_key]
        if not bool(auto != 0) and bool(force != 0):
            raise ValueError(
                f"{where}: {auto_key} = 0 and {force_key} = {force}: the "
                "vectors are in the model's rotated frame, which KELP cannot "
                "rotate back (the Euler angles are not in the output); write "
                "the output with autorotate on")
    return "geographic (" + ", ".join(f"{k} = {v}" for k, v in present) + ")"


__all__ = [
    "register",
    "get_reader",
    "extract_time_info",
    "exact_cycle",
    "default_time_averaging",
    "resolved_time_averaging",
    "declared_window", "run_record_axis",
    "run_auto_dt",
    "refuse_realization_starts",
    "refuse_step_grid_starts",
    "run_clock_start",
    "start_records",
    "check_az_source",
    "info_release_offsets",
    "resolve_w_sign",
    "check_fesom_frame",
    "open_water_kwargs",
    "_detect_engine",
    "_read_kh_fields",
    "_detect_kh_layout",
    "_detect_field_layout",
    "_classify_layout_meta",
]
