"""Resuming a run and the wall-clock budget: the pure parts.

A run in *resume mode* (``numerics.resume: auto`` or
``numerics.max_wall_minutes`` set, :func:`resume_mode`) writes one standalone
restart file at a fixed path (:func:`run_destinations`) as its checkpoint and
can be continued by the next job of the same run.  This module holds what
needs no tracking loop:

- the wall budget: :func:`parse_wall` (the ``--max-wall`` text) and
  :class:`WallBudget` (when to stop at a step boundary), :func:`install_sigterm`;
- the run record (:func:`run_record`): the canonical JSON that makes two jobs
  the same run, compared section by section with :func:`first_difference`;
  :func:`run_sections` builds the ``run``, ``resolved`` and ``data_stat``
  sections the statistics compatibility record shares, :func:`modules_section`
  the ``modules`` section both records carry for a run with physics modules;
- the destinations of a run (:class:`RunDestinations`) and the discovery and
  check of the latest complete checkpoint (:func:`find_checkpoint`,
  :func:`read_checkpoint_header`, :func:`verify_checkpoint`,
  :func:`remove_partial_files`).

The module is import-light (standard library and numpy; ``netCDF4``,
``zarr`` and ``kelp.statistics`` only inside functions, the module registry
only for a run with a ``modules:`` section): ``kelp info``
imports it, and it never imports ``kelp.tracking``, the numerics or
``kelp.statistics.collection``.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import math
import os
import re
import signal
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

#: Exit status of a job that stopped on its wall budget with a complete
#: checkpoint (the run continues with the next job).
EXIT_BUDGET = 75

#: Keys of the run sections the run record leaves out: the destinations, the
#: seed file and its place in the release (both recorded in other sections),
#: the I/O settings that change no trajectory, and the resume keys
#: themselves.  ``numerics.output_freq`` stays in: an appended trajectory
#: store depends on it.  ``numerics.output_float32`` is recorded in the
#: ``outputs`` section instead (``trajectory_dtype``, only when set), so a
#: run without it keeps its record.  ``data.fill_gaps`` decides only whether a
#: run with a missing record goes on.  ``data.ts_convention`` changes the
#: derived densities of the statistics and the modules that read it, and is
#: recorded only as ``teos10``, so a run without it and a run with an explicit
#: ``eos80`` keep one record: for the densities in ``outputs.statistics``
#: (inside each ``derived`` entry), for a module whose
#: ``reads_ts_convention()`` is true in ``run.data`` (:func:`run_sections`
#: puts it back).
RUN_RECORD_SKIP: Dict[str, Tuple[str, ...]] = {
    "data": ("output_path", "inicloud", "particle_offset", "ts_convention", "fill_gaps"),
    "numerics": ("output_flush_every", "checkpoint_freq", "prefetch_size",
                 "prefetch_background",
                 "shared_fields_dir", "shared_fields_generation", "resume",
                 "max_wall_minutes", "stop_every", "output_float32"),
}
#: Keys dropped from the run sections while at their ``None`` default, so a
#: run without them keeps the record it had before they existed (the same
#: keys the statistics compatibility record drops).
RUN_RECORD_DROP_IF_NONE: Dict[str, Tuple[str, ...]] = {
    "mode": ("w_source",),
    "time": ("max_age_days", "release_dates"),
    "mesh": ("wet_mask_vars",),
    "data": ("aux_streams", "maps", "eddy_velocity"),
}
#: The configuration sections of the ``run`` section, in this order.
_RUN_SECTIONS = ("mode", "numerics", "mesh", "data", "time")
#: The dataset paths ``data_stat`` fingerprints (those that are set).
_DATA_PATHS = ("ncinput", "ncinput_u", "ncinput_v", "ncinput_w", "ncinput_eta",
               "ncinput_scalars")
#: The order :func:`first_difference` compares the sections of a run record
#: in: a changed setting is named in ``run`` or ``modules`` before its resolved value.
_RECORD_ORDER = ("run", "modules", "resolved", "data_stat", "selection", "outputs")
#: What :func:`first_difference` reports for a key present on one side only.
ABSENT = "<absent>"

_WALL_FORMS = ("valid: a number of minutes > 0 written as '<N>m' (minutes), '<N>h' "
               "(hours) or a plain number of minutes, e.g. 55m, 1.5h, 40")
_WALL_RE = re.compile(r"^(\d+(?:\.\d*)?|\.\d+)([mh]?)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# keys and the wall budget text
# ---------------------------------------------------------------------------

def parse_wall(text: str) -> float:
    """The wall budget of ``--max-wall`` in minutes.

    Parameters
    ----------
    text : str
        ``"<N>m"`` (minutes), ``"<N>h"`` (hours) or ``"<N>"`` (minutes);
        ``N`` a decimal number > 0 (``"1.5h"``), surrounding blanks ignored.

    Returns
    -------
    float
        Minutes.

    Raises
    ------
    ValueError
        Any other text, zero, or a non-finite value; the message lists the
        valid forms.
    """
    s = str(text).strip()
    m = _WALL_RE.match(s)
    if m is None:
        raise ValueError(f"the wall budget {text!r} is not understood; {_WALL_FORMS}")
    value = float(m.group(1))
    if m.group(2).lower() == "h":
        value *= 60.0
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"the wall budget {text!r} is not > 0; {_WALL_FORMS}")
    return value


def resume_mode(numerics) -> bool:
    """Whether a run writes the resumable layout: ``numerics.resume`` is
    ``"auto"``, ``numerics.max_wall_minutes`` is set, or
    ``numerics.stop_every`` is set."""
    return (getattr(numerics, "resume", "never") == "auto"
            or getattr(numerics, "max_wall_minutes", None) is not None
            or getattr(numerics, "stop_every", None) is not None)


# ---------------------------------------------------------------------------
# the run record
# ---------------------------------------------------------------------------

def path_fingerprint(path, *, nested: bool = False) -> list:
    """(name, size, mtime_ns) of a file, or of each top-level entry of a
    directory (a Zarr store, a multi-year directory); 'missing' otherwise.
    ``nested``: of every file below the directory, so that a store whose chunks
    were written again differs (for a small store: each file is looked at)."""
    if isinstance(path, (list, tuple)):          # a YAML list: each entry in turn
        return [f for p in path for f in path_fingerprint(p)]
    if any(c in str(path) for c in "*?["):      # a glob: its files, each stat'ed
        return [[os.path.basename(f), os.stat(f).st_size, os.stat(f).st_mtime_ns]
                for f in sorted(glob.glob(str(path)))] or ["missing"]
    try:
        st = os.stat(path)
    except OSError:
        return ["missing"]
    if not os.path.isdir(path):
        return [[os.path.basename(str(path)), st.st_size, st.st_mtime_ns]]
    if nested:
        files = sorted(os.path.join(d, f) for d, _, names in os.walk(path) for f in names)
        return [[os.path.relpath(f, path), os.stat(f).st_size, os.stat(f).st_mtime_ns]
                for f in files]
    out = []            # the directory's own mtime churns while it is written
    try:
        with os.scandir(path) as it:
            for e in sorted(it, key=lambda e: e.name):
                try:
                    es = e.stat()
                    out.append([e.name, es.st_size, es.st_mtime_ns])
                except OSError:
                    out.append([e.name, "unreadable"])
    except OSError:
        pass
    return out


def _canonical_json(obj: Any) -> str:
    """Canonical JSON text: mapping keys sorted, lists in their order."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def run_sections(config, mesh=None, *, temporal_interp: Optional[bool] = None,
                 composition: Optional[str] = None, time_averaging: Optional[str] = None,
                 skip: Mapping[str, Sequence[str]],
                 drop_if_none: Optional[Mapping[str, Sequence[str]]] = None
                 ) -> Dict[str, dict]:
    """The run sections shared by the statistics compatibility record and the
    run record.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh, optional
        The run's mesh (its rotation angles and grid-hash cell); ``None``
        leaves the ``resolved`` section out.
    temporal_interp : bool, optional
        The run's resolved temporal interpolation (``resolved`` only).
    composition : str, optional
        The resolved diffusion composition (``resolved`` only).
    time_averaging : str, optional
        The resolved time averaging (``resolved`` only).
    skip : mapping
        ``{section: keys}`` left out of ``run``.
    drop_if_none : mapping, optional
        ``{section: keys}`` left out of ``run`` while ``None``.

    Returns
    -------
    dict
        ``{"run": ..., "resolved": ..., "data_stat": ...}`` (no
        ``"resolved"`` without a mesh):

        - ``run``: ``mode``, ``numerics``, ``mesh``, ``data`` and ``time``
          (``dataclasses.asdict``; the mesh section by
          :func:`kelp.readers._declare.record_mesh_section`) without the
          ``skip`` keys;
          ``numerics.diffusion.az_dt_sub_max`` only in a 3-D run with the
          ``A_z`` kick, as the longest sub-step in effect
          (:func:`kelp.numerics.az_substeps.az_dt_sub_max`; none: no key);
          ``numerics.diffusion.var_kh`` and ``var_kh_factor`` only where they are set;
          ``data.ts_convention`` only as ``teos10`` with a module that reads it;
        - ``resolved``: ``dt``, ``integrator``, ``temporal_interp``, the
          diffusion composition, the time averaging, ``uv_interp``,
          ``w_interp``, ``sample_interp`` (3-D runs with velocities on the cell
          sides: the rule in depth, :func:`kelp.side_checks.sample_rule`, so that
          a run of a version with another rule is not continued),
          ``temporal_reconstruction``, the
          rotation angles, the grid-hash cell, ``exact_nearest``,
          ``track_failure_reason`` (the effective value,
          :func:`effective_track_failure_reason`), the kelp version and, only
          when the layers move, ``moving_layers``: where the thickness of the
          cell sides comes from (``MovingLayers.side_thickness``);
        - ``data_stat``: :func:`path_fingerprint` of the mesh path and of
          every set ``data.ncinput*`` path, and ``aux_streams.<name>``, the
          fingerprint of every path of each configured auxiliary stream,
          ``maps.<name>``, that of the file of each map, and ``eddy_velocity``, that
          of the files of the eddy-induced velocity.

        ``run.data.aux_streams`` (present when set) holds
        ``AuxStreamConfig.canonical()`` of each stream, ``run.data.maps``
        ``MapConfig.canonical()`` of each map, ``run.data.eddy_velocity``
        ``EddyVelocityConfig.canonical()``.
    """
    from . import __version__
    from .readers._declare import record_mesh_section

    drop = drop_if_none or {}
    run: Dict[str, Any] = {}
    for name in _RUN_SECTIONS:
        section = getattr(config, name)
        d = record_mesh_section(section) if name == "mesh" else dataclasses.asdict(section)
        for key in skip.get(name, ()):
            d.pop(key, None)
        for key in drop.get(name, ()):
            if d.get(key) is None:
                d.pop(key, None)
        run[name] = d
    # the auxiliary streams in their canonical form (asdict would give the
    # variables as a list of dicts)
    streams = getattr(config.data, "aux_streams", None)
    if streams is not None and "aux_streams" in run["data"]:
        run["data"]["aux_streams"] = {name: spec.canonical() for name, spec in streams.items()}
    maps = getattr(config.data, "maps", None)
    if maps is not None and "maps" in run["data"]:
        run["data"]["maps"] = {name: spec.canonical() for name, spec in maps.items()}
    eddy = getattr(config.data, "eddy_velocity", None)
    if eddy is not None:
        run["data"]["eddy_velocity"] = eddy.canonical()
    # The longest sub-step of the vertical kick, as in effect, where it runs.
    diffusion = run.get("numerics", {}).get("diffusion")
    if isinstance(diffusion, dict):
        from .core.config import az_kick_runs
        from .numerics.az_substeps import az_dt_sub_max
        longest = diffusion.pop("az_dt_sub_max", None)
        if config.mode.Fdrift3D and az_kick_runs(config.numerics.diffusion):
            longest = az_dt_sub_max(longest, diffusion.get("var_az"))
            if longest is not None:
                diffusion["az_dt_sub_max"] = longest
        for key in ("var_kh", "var_kh_factor"):
            if diffusion.get(key) is None:
                diffusion.pop(key, None)
    # The meaning of temperature and salinity: only as teos10, and only when a
    # module's physics reads it.
    if (getattr(config, "modules", None)
            and getattr(config.data, "ts_convention", "eos80") == "teos10"):
        from .engine.registry import reads_ts_convention_config
        if reads_ts_convention_config(config):
            run["data"]["ts_convention"] = "teos10"
    num, mesh_cfg = config.numerics, config.mesh
    from .side_checks import sample_rule
    rule = sample_rule(config)
    out: Dict[str, dict] = {"run": run}
    if mesh is not None:
        angles = getattr(mesh, "rotation_angles", None)
        cell = getattr(mesh, "_gh_cell_size", None)
        out["resolved"] = {
            "dt": None if num.dt is None else float(num.dt),
            "integrator": num.integrator,
            "temporal_interp": bool(temporal_interp),
            "diffusion_composition": composition,
            "time_averaging": None if time_averaging is None else str(time_averaging),
            "uv_interp": num.uv_interp,
            "w_interp": getattr(num, "w_interp", None),
            "sample_interp": num.sample_interp if rule == "cell value" else rule,
            "temporal_reconstruction": getattr(num, "temporal_reconstruction", None),
            "rotation_angles": None if angles is None else [float(a) for a in angles],
            "grid_hash_cell": None if cell is None else float(cell),
            "exact_nearest": bool(getattr(mesh_cfg, "exact_nearest", False)),
            "track_failure_reason": effective_track_failure_reason(config),
            "kelp_version": __version__,
        }
        moving = getattr(getattr(mesh, "sides", None), "moving", None)
        if moving is not None:
            out["resolved"]["moving_layers"] = moving.side_thickness
    data_stat = {"mesh.meshpath": path_fingerprint(getattr(mesh_cfg, "meshpath", "") or "")}
    for key in _DATA_PATHS:
        value = getattr(config.data, key, "")
        if value:
            data_stat[f"data.{key}"] = path_fingerprint(value)
    for name, spec in (streams or {}).items():   # only the configured streams
        data_stat[f"aux_streams.{name}"] = path_fingerprint(list(spec.path))
    for name, spec in (maps or {}).items():
        data_stat[f"maps.{name}"] = path_fingerprint(spec.path, nested=True)
    if eddy is not None:
        from .core.config import eddy_velocity_paths
        data_stat["eddy_velocity"] = path_fingerprint(list(eddy_velocity_paths(config.data)))
    if getattr(config, "modules", None):
        from .engine.registry import resolve_config
        use = getattr(resolve_config(config), "harmonics", None)
        if use is not None:                       # the files of the atlas that are read
            from .readers.tides import atlas_files
            data_stat[f"modules.{use.module}"] = path_fingerprint(
                list(atlas_files(use.atlas, use.path, use.constituents)))
    out["data_stat"] = data_stat
    return out


def _is_zarr_path(path: str) -> bool:
    """The trajectory writer's rule: a ``.zarr`` path is a Zarr store."""
    p = str(path).rstrip("/")
    return os.path.splitext(p)[1].lower() == ".zarr" or p.endswith(".zarr")


def _trajectory_tag(stats) -> str:
    """The trajectory selection as a thinned file's ``statistics_trajectories``
    attribute writes it; ``all`` / ``none`` for those kinds."""
    if stats is None:
        return "all"
    sel = stats.trajectories
    if sel.kind == "every_nth":
        return f"every_nth:{int(sel.n)}"
    if sel.kind == "sample":
        p = float(sel.p)
        return f"sample:{p!r}" if sel.seed is None else f"sample:{p!r}:{int(sel.seed)}"
    return str(sel.kind)


def outputs_section(config, *, output_path: Optional[str], particle_offset: int,
                    temporal_interp: bool) -> Dict[str, Any]:
    """The ``outputs`` section of the run record: what decides the content of
    the stores a resumed job appends to, without the mesh.

    Parameters
    ----------
    config : AppConfig
    output_path : str or None
        The trajectory path the run uses (a command-line override included).
    particle_offset : int
        The run's first global particle index (the config's or the seed
        file header's).
    temporal_interp : bool
        The effective temporal interpolation (after a command-line override).

    Returns
    -------
    dict
        ``statistics`` (``StatisticsConfig.compat_dict(ts_convention=
        config.data.ts_convention)`` plus ``job``, or ``None``),
        ``trajectories`` (``all``, ``none``, ``every_nth:<n>``,
        ``sample:<p>`` or ``sample:<p>:<seed>``), ``trajectory_format``
        (``netcdf``, ``zarr``, or ``None`` when no trajectory store is
        written), ``data.particle_offset`` and ``temporal_interp``; plus
        ``trajectory_dtype = "float32"`` only when
        ``numerics.output_float32`` is set and a trajectory store is
        written (a run without the key keeps its record bit for bit).
    """
    stats = getattr(config, "statistics", None)
    tag = _trajectory_tag(stats)
    fmt = None
    if output_path and tag != "none":
        fmt = "zarr" if _is_zarr_path(output_path) else "netcdf"
    stats_dict = None
    if stats is not None:
        stats_dict = stats.compat_dict(ts_convention=config.data.ts_convention)
        stats_dict["job"] = int(stats.job)
    out = {"statistics": stats_dict, "trajectories": tag, "trajectory_format": fmt,
           "data.particle_offset": int(particle_offset),
           "temporal_interp": bool(temporal_interp)}
    numerics = getattr(config, "numerics", None)
    if fmt is not None and bool(getattr(numerics, "output_float32", False)):
        out["trajectory_dtype"] = "float32"
    return out


_KEEP = object()


def modules_section(config) -> Optional[Dict[str, Any]]:
    """The ``modules`` section of the run record and the statistics compatibility record, or None
    when the run has no module (``config.modules`` empty or missing): the registry is imported only then.

    ``{name: {"config": <canonical config>, "id": <module id>, "version": <version>}}``
    (``kelp.engine.registry.ResolvedModules.record``).
    """
    raw = getattr(config, "modules", None)
    if not raw:
        return None
    from .engine.registry import resolve_config
    return resolve_config(config).record


_RESOLVE = object()


def effective_track_failure_reason(config, run_modules=_RESOLVE) -> bool:
    """mode.track_failure_reason, or True when the run's modules need reasons (ResolvedModules.needs_reasons).
    run_modules: the run's ResolvedModules or None; omitted: resolved from config, the registry imported only
    when config.modules is non-empty."""
    if bool(getattr(config.mode, "track_failure_reason", False)):
        return True
    if run_modules is _RESOLVE:
        if not getattr(config, "modules", None):
            return False
        from .engine.registry import resolve_config
        run_modules = resolve_config(config)
    return bool(run_modules is not None and run_modules.needs_reasons)


def run_record(config, mesh, *, temporal_interp: Optional[bool] = None,
               composition: Optional[str] = None, time_averaging: Optional[str] = None,
               selection: Mapping[str, object], outputs: Mapping[str, object],
               configured_dt: Any = _KEEP) -> str:
    """The run record: what makes two jobs the same run, as canonical JSON
    (keys sorted, separators ``(",", ":")``).

    Sections: ``run``, ``resolved`` (only with a mesh) and ``data_stat`` of
    :func:`run_sections` with :data:`RUN_RECORD_SKIP` and
    :data:`RUN_RECORD_DROP_IF_NONE` (``data_stat`` also fingerprints
    ``data.inicloud``, the seed file), ``selection`` and ``outputs``
    (:func:`outputs_section`) as given, and ``modules``
    (:func:`modules_section`) only when the run configures a module.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh or None
        ``None``: no ``resolved`` section (a check that needs no mesh).
    temporal_interp, composition, time_averaging
        As in :func:`run_sections`.
    selection : mapping
        The particles of the run (e.g. ``{"n_particles": P}``).
    outputs : mapping
        The ``outputs`` section.
    configured_dt : float or None, optional
        ``numerics.dt`` as configured (``None`` when unset), written to
        ``run.numerics.dt`` in place of the value ``config`` holds, for a
        config whose ``dt`` was resolved from the data in place; omitted:
        ``config.numerics.dt``.

    Returns
    -------
    str
    """
    sections = run_sections(config, mesh, temporal_interp=temporal_interp,
                            composition=composition, time_averaging=time_averaging,
                            skip=RUN_RECORD_SKIP, drop_if_none=RUN_RECORD_DROP_IF_NONE)
    if configured_dt is not _KEEP:
        sections["run"]["numerics"]["dt"] = (None if configured_dt is None
                                             else float(configured_dt))
    inicloud = getattr(config.data, "inicloud", "")
    if inicloud:
        sections["data_stat"]["data.inicloud"] = path_fingerprint(inicloud)
    sections["selection"] = dict(selection)
    sections["outputs"] = dict(outputs)
    mods = modules_section(config)
    if mods is not None:
        sections["modules"] = mods
    return _canonical_json(sections)


def _first_diff(a: Any, b: Any, path: str, *, exact: bool = False
                ) -> Optional[Tuple[str, Any, Any]]:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            sub = f"{path}.{key}" if path else str(key)
            if key not in a:
                return sub, ABSENT, b[key]
            if key not in b:
                return sub, a[key], ABSENT
            found = _first_diff(a[key], b[key], sub, exact=exact)
            if found is not None:
                return found
        return None
    if exact:
        # a module's settings: as the record's text (1 and 1.0, true and 1 differ, also in a list)
        if _canonical_json(a) != _canonical_json(b):
            return path, a, b
        return None
    if a != b or isinstance(a, bool) != isinstance(b, bool):
        return path, a, b
    return None


def first_difference(a_text: str, b_text: str, *, sections: Optional[Sequence[str]] = None
                     ) -> Optional[Tuple[str, object, object]]:
    """The first key path where two run records differ.

    Parameters
    ----------
    a_text, b_text : str
        Two run records (:func:`run_record`).
    sections : sequence of str, optional
        Compare only these top-level sections, in this order (a section
        absent from both is equal); default: every section, in the order
        :data:`_RECORD_ORDER`, then any other in sorted order.

    Returns
    -------
    tuple or None
        ``(dotted path, value in a, value in b)`` of the first difference
        (sections in the order above, keys within a section sorted) (a list counts as one value; a key present on one
        side only gives :data:`ABSENT` on the other); ``None`` when equal.
        A value under ``modules`` is compared as canonical JSON text (``1`` and
        ``1.0``, ``true`` and ``1`` differ, also inside a list), as the record
        itself is; the other sections compare values by Python equality, a
        bool never equal to a number.
    """
    a, b = json.loads(a_text), json.loads(b_text)
    names = list(sections) if sections is not None else (
        [k for k in _RECORD_ORDER if k in a or k in b]
        + sorted((set(a) | set(b)) - set(_RECORD_ORDER)))
    for name in names:
        if name not in a and name not in b:
            continue
        found = _first_diff({name: a[name]} if name in a else {},
                            {name: b[name]} if name in b else {}, "",
                            exact=name == "modules")
        if found is not None:
            return found
    return None


# ---------------------------------------------------------------------------
# destinations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunDestinations:
    """The files of a run in resume mode: the restart file (the checkpoint),
    the trajectory store and the statistics store (``None`` when not
    written)."""
    restart: str
    trajectory: Optional[str]
    statistics: Optional[str]


def realization_path(output_path: str, realization: int, num_runs: int) -> str:
    """``output_path``, with ``_r<realization>`` added to its stem when the run has more than
    one realization."""
    if num_runs <= 1:
        return output_path
    from pathlib import Path
    p = Path(output_path)
    return str(p.with_stem(f"{p.stem}_r{realization}"))


def replaced_stores(config, output_path: Optional[str]) -> List[str]:
    """The trajectory files and statistics stores of a run that starts at step 0 which exist
    already and which the run replaces, in the order of its realizations."""
    stats, n = getattr(config, "statistics", None), int(config.time.num_runs)
    out = []
    for k in range(n):
        path = realization_path(str(output_path), k, n) if output_path else None
        if path is not None and (stats is None or stats.trajectories.kind != "none"):
            out.append(path)
        if stats is not None:
            from .statistics.config import resolve_destination
            out.append(resolve_destination(stats, path, k, n))
    return [p for p in out if os.path.lexists(p)]


def refuse_output_over_input(config, output_path: Optional[str]) -> None:
    """Refuse a trajectory file or statistics store in place of a file or folder the run reads, which
    would be lost when the output is opened."""
    data, inputs = config.data, {"mesh.meshpath": getattr(config.mesh, "meshpath", "")}
    inputs.update({f"data.{key}": getattr(data, key, "") for key in ("inicloud", *_DATA_PATHS)})
    for kind in ("aux_streams", "maps"):
        for name, spec in (getattr(data, kind, None) or {}).items():
            inputs[f"data.{kind}.{name}"] = spec.path
    if getattr(data, "eddy_velocity", None) is not None:
        from .core.config import eddy_velocity_paths
        inputs["data.eddy_velocity"] = list(eddy_velocity_paths(data))
    for out in replaced_stores(config, output_path):
        place = os.path.realpath(out)
        for key, value in inputs.items():
            for path in value if isinstance(value, (list, tuple)) else [value]:
                files = glob.glob(str(path)) if any(c in str(path) for c in "*?[") else [str(path or "")]
                if any(f and (os.path.realpath(f) + os.sep).startswith(place + os.sep) for f in files):
                    raise ValueError(f"the output {out} would replace what the run reads ({key}); give the output "
                                     "another name")


def run_destinations(config, output_path: Optional[str], *, trajectories: bool
                     ) -> RunDestinations:
    """The destinations of a run in resume mode.

    Parameters
    ----------
    config : AppConfig
        Only ``config.statistics`` is read.
    output_path : str or None
        The trajectory path the run uses (a command-line override included).
    trajectories : bool
        Whether the run writes a trajectory store (``False`` under
        ``statistics.trajectories: none``).

    Returns
    -------
    RunDestinations
        With statistics the restart is the standalone statistics restart
        ``<store without .zarr>_restart.nc`` (``check_destinations``);
        without, ``<trajectory path without .nc / .zarr>_restart.nc``.

    Raises
    ------
    ValueError
        No destination at all (no trajectory store and no statistics
        section), or destinations ``check_destinations`` refuses.
    """
    stats = getattr(config, "statistics", None)
    if stats is not None:
        from .statistics.config import check_destinations
        d = check_destinations(stats, [output_path], checkpointing=True)[0]
        return RunDestinations(restart=d.restart,
                               trajectory=d.trajectory if trajectories else None,
                               statistics=d.store)
    if not output_path or not trajectories:
        se_set = getattr(getattr(config, "numerics", None), "stop_every", None) is not None
        label = ("numerics.resume / numerics.max_wall_minutes / numerics.stop_every"
                 if se_set else "numerics.resume / numerics.max_wall_minutes")
        raise ValueError(f"resume mode ({label}) needs a destination: valid: a trajectory "
                         "output path (data.output_path or -o) or a statistics section")
    p = str(output_path).rstrip("/")
    stem, ext = os.path.splitext(p)
    base = stem if ext.lower() in (".nc", ".zarr") else p
    return RunDestinations(restart=base + "_restart.nc", trajectory=str(output_path),
                           statistics=None)


# ---------------------------------------------------------------------------
# checkpoint discovery and check
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CheckpointRef:
    """The header of a complete resume-mode restart file.

    ``step_i`` is the last global step done, ``n_records`` the records the
    trajectory store holds after it, ``sim_time`` the exact clock after it
    (interpolated mode; else ``None``), ``t_g0`` the record clock origin,
    ``store_uuid`` / ``generation`` the statistics store and generation it
    names (``None`` without statistics).
    """
    path: str
    step_i: int
    file_idx: int
    n_records: int
    run_complete: bool
    run_record: str
    sim_time: Optional[float]
    t_g0: float
    store_uuid: Optional[str]
    generation: Optional[int]


def _not_complete(path: str, reason: str) -> ValueError:
    return ValueError(f"the checkpoint {path} is not complete ({reason}); valid: remove "
                      f"{path} and the stores to start fresh")


def read_checkpoint_header(path: str) -> CheckpointRef:
    """Read the header of a restart file: its resume attributes and the
    scalars ``restart_step_i``, ``restart_file_idx``, ``restart_valid``
    (no per-particle array is read).

    Raises
    ------
    ValueError
        The file cannot be read, ``restart_valid`` is not 1, or a resume
        attribute (``restart_run_record``, ``restart_n_records``,
        ``restart_t_g0``) is missing: ``"the checkpoint <path> is not
        complete (<reason>); valid: remove <path> and the stores to start
        fresh"``.
    """
    import netCDF4
    import numpy as np

    try:
        ds = netCDF4.Dataset(path, "r")
    except (OSError, RuntimeError, ValueError) as exc:
        raise _not_complete(path, f"unreadable: {exc}") from exc
    try:
        attrs = set(ds.ncattrs())

        def scalar(name: str) -> Optional[int]:
            if name not in ds.variables:
                return None
            v = np.ma.filled(ds.variables[name][:], -1).ravel()
            return int(v[0]) if v.size else None

        if scalar("restart_valid") != 1:
            raise _not_complete(path, "restart_valid is not 1: the write was interrupted")
        for name in ("restart_run_record", "restart_n_records", "restart_t_g0"):
            if name not in attrs:
                raise _not_complete(path, f"no {name}: not written by a run in resume mode")
        step_i, file_idx = scalar("restart_step_i"), scalar("restart_file_idx")
        if step_i is None or file_idx is None:
            raise _not_complete(path, "no restart_step_i / restart_file_idx")
        sim_time = (float(ds.getncattr("restart_sim_time"))
                    if "restart_sim_time" in attrs else None)
        complete = ("restart_run_complete" in attrs
                    and int(ds.getncattr("restart_run_complete")) == 1)
        uuid = gen = None
        if "restart_statistics" in attrs:
            meta = json.loads(ds.getncattr("restart_statistics"))
            uuid = meta.get("store_uuid")
            g = meta.get("generation")
            gen = None if g is None else int(g)
        return CheckpointRef(path=str(path), step_i=step_i, file_idx=file_idx,
                             n_records=int(ds.getncattr("restart_n_records")),
                             run_complete=bool(complete),
                             run_record=str(ds.getncattr("restart_run_record")),
                             sim_time=sim_time, t_g0=float(ds.getncattr("restart_t_g0")),
                             store_uuid=None if uuid is None else str(uuid), generation=gen)
    except (OSError, RuntimeError, KeyError, TypeError) as exc:
        raise _not_complete(path, f"unreadable: {exc}") from exc
    finally:
        ds.close()


def find_checkpoint(candidates: Sequence[str]) -> Optional[CheckpointRef]:
    """The complete checkpoint with the largest ``restart_step_i`` among the
    restart paths ``candidates``.

    A path with no file under its final name is skipped (partly written
    ``<path>.tmp*`` siblings are never read); a file that exists but is not
    complete is refused, never skipped (starting fresh would destroy the
    stores' progress).

    Returns
    -------
    CheckpointRef or None
        ``None`` when no candidate exists.

    Raises
    ------
    ValueError
        From :func:`read_checkpoint_header`.
    """
    best: Optional[CheckpointRef] = None
    for path in candidates:
        if not os.path.exists(path):
            continue
        ref = read_checkpoint_header(path)
        if best is None or ref.step_i > best.step_i:
            best = ref
    return best


def _trajectory_header(path: str) -> Tuple[int, Optional[str]]:
    """``(len(time), kelp_run_record or None)`` of a trajectory store."""
    if _is_zarr_path(path):
        import zarr
        root = zarr.open_group(path, mode="r")
        rec = root.attrs.get("kelp_run_record")
        return int(root["time"].shape[0]), None if rec is None else str(rec)
    import netCDF4
    with netCDF4.Dataset(path, "r") as ds:
        rec = ds.getncattr("kelp_run_record") if "kelp_run_record" in ds.ncattrs() else None
        return int(ds.dimensions["time"].size), None if rec is None else str(rec)


def verify_checkpoint(ref: CheckpointRef, dests: RunDestinations) -> None:
    """Check that the stores of a run agree with its checkpoint, reading
    only (before any byte is written).

    - statistics present on both sides or on neither (the destinations and
      the restart's ``restart_statistics``);
    - the statistics store's root ``store_uuid`` is the restart's and the
      generation it names is complete;
    - the trajectory store exists, holds at least ``ref.n_records`` records
      and carries the restart's run record as ``kelp_run_record``.

    The record labels are checked when the trajectory store is reopened.

    Raises
    ------
    ValueError
        Naming the store and what differs.
    """
    tail = f"; valid: the stores of the checkpoint {ref.path}, or remove it and the stores " \
           "to start fresh"
    if dests.statistics is not None and ref.store_uuid is None:
        raise ValueError(f"the run writes statistics ({dests.statistics}) but the checkpoint "
                         f"{ref.path} holds no statistics state{tail}")
    if dests.statistics is None and ref.store_uuid is not None:
        raise ValueError(f"the checkpoint {ref.path} holds statistics state but the run "
                         f"writes no statistics{tail}")
    if dests.statistics is not None:
        import zarr
        from .statistics.store import read_record
        spath = dests.statistics
        if not os.path.isdir(spath):
            raise ValueError(f"the statistics store {spath} is missing{tail}")
        try:
            uuid = zarr.open_group(spath, mode="r").attrs.get("store_uuid")
        except Exception as exc:  # noqa: BLE001 - any unreadable store is refused
            raise ValueError(f"the statistics store {spath} cannot be read ({exc}){tail}") \
                from exc
        if uuid != ref.store_uuid:
            raise ValueError(f"the statistics store {spath} has store_uuid {uuid!r}, the "
                             f"checkpoint names {ref.store_uuid!r}: a store of another "
                             f"run{tail}")
        if ref.generation is None:
            raise ValueError(f"the checkpoint {ref.path} names no statistics generation{tail}")
        try:
            read_record(spath, ref.generation)
        except ValueError as exc:
            raise ValueError(f"{exc}{tail}") from exc
    if dests.trajectory is not None:
        tpath = dests.trajectory
        if not os.path.exists(tpath):
            raise ValueError(f"the trajectory store {tpath} is missing{tail}")
        try:
            n, rec = _trajectory_header(tpath)
        except Exception as exc:  # noqa: BLE001 - any unreadable store is refused
            raise ValueError(f"the trajectory store {tpath} cannot be read ({exc}){tail}") \
                from exc
        if rec is None or rec != ref.run_record:
            what = "has no kelp_run_record" if rec is None else "has another kelp_run_record"
            raise ValueError(f"the trajectory store {tpath} {what}: a store of another "
                             f"run{tail}")
        if n < ref.n_records:
            raise ValueError(f"the trajectory store {tpath} holds {n} records, the "
                             f"checkpoint {ref.n_records}{tail}")


def remove_partial_files(path: str) -> List[str]:
    """Remove the partly written ``<path>.tmp*`` siblings of a restart path.

    Returns
    -------
    list of str
        The removed paths, sorted.
    """
    removed = []
    for p in sorted(glob.glob(glob.escape(str(path)) + ".tmp*")):
        try:
            os.remove(p)
        except FileNotFoundError:
            continue
        removed.append(p)
    return removed


# ---------------------------------------------------------------------------
# the wall budget clock
# ---------------------------------------------------------------------------

class WallBudget:
    """When a job with a wall budget stops, at a step boundary.

    ``should_stop`` is true when a stop was requested (:meth:`request_stop`,
    e.g. by SIGTERM) or when ``elapsed() + margin() > budget_s``, with
    ``margin = max(last 20 step durations) + 1.5 x max(checkpoint durations
    of this job, else max(60 s, 0.05 x budget)) + max(background read
    durations of this job, else 0 s) + 10 s``. The allowance includes
    finishing one read in flight before the checkpoint.

    Parameters
    ----------
    minutes : float
        The budget (> 0, finite).
    start : float, optional
        The clock value the budget counts from (default: now).
    clock : callable
        Seconds, monotonic (default ``time.monotonic``).
    """

    _STEPS_KEPT = 20

    def __init__(self, minutes: float, *, start: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        m = float(minutes)
        if not math.isfinite(m) or m <= 0.0:
            raise ValueError(f"WallBudget: minutes {minutes!r}; valid: a finite number > 0")
        self.budget_s = m * 60.0
        self._clock = clock
        self._start = clock() if start is None else float(start)
        self._steps: deque = deque(maxlen=self._STEPS_KEPT)
        self._checkpoints: List[float] = []
        self._longest_read = 0.0
        self._stop_requested = False
        #: The global step ``should_stop`` first returned True at (None before).
        self.stopped_at: Optional[int] = None

    def elapsed(self) -> float:
        """Seconds since the start."""
        return self._clock() - self._start

    def note_step(self, seconds: float) -> None:
        """Record the duration of one step."""
        self._steps.append(float(seconds))

    def note_checkpoint(self, seconds: float) -> None:
        """Record the duration of one checkpoint written in this job."""
        self._checkpoints.append(float(seconds))

    def note_read(self, seconds: float) -> None:
        """Record a background read duration from the serial reader."""
        self._longest_read = max(self._longest_read, float(seconds))

    def margin(self) -> float:
        """Seconds for the next step, one read, a checkpoint and closing."""
        step = max(self._steps) if self._steps else 0.0
        ckpt = (max(self._checkpoints) if self._checkpoints
                else max(60.0, 0.05 * self.budget_s))
        return step + 1.5 * ckpt + self._longest_read + 10.0

    @property
    def stop_requested(self) -> bool:
        """Whether the run has been asked to stop at the step boundary."""
        return self._stop_requested

    def request_stop(self) -> None:
        """Stop at the next step boundary, whatever the budget."""
        self._stop_requested = True

    def should_stop(self, g: int) -> bool:
        """Whether to stop after global step ``g`` (checked at a step boundary)."""
        stop = self._stop_requested or self.elapsed() + self.margin() > self.budget_s
        if stop and self.stopped_at is None:
            self.stopped_at = int(g)
        return stop


class StopFlag:
    """Minimal SIGTERM stop target when a job has no :class:`WallBudget`."""

    def __init__(self) -> None:
        self._stop_requested = False

    @property
    def stop_requested(self) -> bool:
        """Whether a stop has been requested (e.g. by SIGTERM)."""
        return self._stop_requested

    def request_stop(self) -> None:
        """Request a stop at the next step boundary."""
        self._stop_requested = True


def install_sigterm(budget) -> Callable[[], None]:
    """Make SIGTERM request a stop of ``budget`` at the next step boundary.

    Returns
    -------
    callable
        Restores the previous handler.  Outside the main thread no handler
        can be installed: nothing is changed and the restore does nothing.
    """
    def _handler(signum, frame):  # noqa: ARG001 - the signal interface
        budget.request_stop()

    try:
        previous = signal.signal(signal.SIGTERM, _handler)
    except ValueError:            # not the main thread
        return lambda: None

    def _restore() -> None:
        signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)

    return _restore
