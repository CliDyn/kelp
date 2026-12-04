"""kelp CLI entrypoint.

Usage::

    kelp run config.yaml          # run tracking from a YAML config
    kelp info config.yaml         # show mesh stats and time range
    kelp --version
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .. import __version__


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute ``kelp run config.yaml``."""
    from ..core.config import load_config
    from ..tracking import run_tracking

    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        print(f"error: config file not found: {config_path}", file=sys.stderr)
        return 2

    config = load_config(str(config_path))
    output = args.output if args.output else None
    if args.seed is not None:
        # CLI override of the diffusion RNG seed.  Use
        # ``dataclasses.replace`` so the new ``DiffusionConfig`` runs
        # ``__post_init__`` validation (e.g. negative seeds raise).
        from dataclasses import replace
        config.numerics.diffusion = replace(
            config.numerics.diffusion, seed=args.seed,
        )
    if args.flush_every is not None:
        # CLI override of numerics.output_flush_every.  ``replace`` re-runs
        # NumericsConfig validation (rejects negative / non-int).
        from dataclasses import replace
        config.numerics = replace(
            config.numerics, output_flush_every=args.flush_every,
        )
    run_tracking(
        config,
        output_path=output,
        verbose=args.verbose,
        checkpoint_freq=args.checkpoint_freq,
        temporal_interp=args.temporal_interp,
    )
    return 0


#: Pulse rows printed in full by ``kelp info``; a longer table prints the
#: first ``_PULSE_HEAD`` rows, ``...`` and the last row.
_PULSE_ROWS_MAX = 12
_PULSE_HEAD = 10


def _num(x: float) -> str:
    """A number of days or seconds for ``kelp info``: whole values as integers."""
    x = float(x)
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return f"{x:.10g}"


def _release_lines(config, ds) -> list:
    """The ``Max age`` and ``Release pulses`` lines of ``kelp info``.

    Empty without ``time.max_age_days``, ``time.release_dates`` and a pulsed
    release (``time.n_pulses > 1``).  The step length is the one of
    :func:`kelp.statistics.config._info_steps` (``numerics.dt``, else
    ``numerics.file_dt``, else the time axis); when none is known the steps are
    left to the run.  The release dates are resolved against the run clock's
    start (:func:`kelp.readers.info_release_offsets`).

    Raises
    ------
    ValueError
        The refusals of :func:`kelp.core.release.resolve_max_age_steps`, of the
        release dates and of the run clock start.
    """
    t = config.time
    dates = t.release_dates
    n_pulses = int(t.n_pulses)
    pulsed = dates is not None or n_pulses > 1
    if t.max_age_days is None and not pulsed:
        return []
    from ..core.release import release_schedule_rows, resolve_max_age_steps
    from ..readers import info_release_offsets
    from ..statistics.config import _info_steps

    _n_steps, dt = _info_steps(config, ds)
    dt = float(dt) if dt else None
    unknown = "steps known at run start: numerics.dt not set"
    lines = []
    n_max = None
    if t.max_age_days is not None:
        days = _num(t.max_age_days)
        if dt is None:
            lines.append(f"  {'Max age:':<19}{days} d ({unknown})")
        else:
            n_max = resolve_max_age_steps(t.max_age_days, dt)
            lines.append(f"  {'Max age:':<19}{days} d = {n_max} steps of "
                         f"{_num(abs(dt))} s")
    if not pulsed:
        return lines

    if dt is None:
        offsets = (None if dates is not None
                   else [p * float(t.pulse_interval) for p in range(n_pulses)])
        rows = [(p, None if offsets is None else offsets[p], None, None)
                for p in range(n_pulses)]
        cols = f"({unknown})"
    else:
        offsets = info_release_offsets(config, ds, dt=dt)
        rows = release_schedule_rows(
            n_pulses=n_pulses, pulse_interval=float(t.pulse_interval),
            release_offsets=offsets, dt=dt, max_age_steps=n_max)
        cols = ("(release step, last step of motion)" if n_max is not None
                else "(release step)")
    head = (f"{n_pulses} at dates" if dates is not None
            else f"{n_pulses} every {_num(t.pulse_interval)} s")
    lines.append(f"  {'Release pulses:':<19}{head} {cols}:")

    def _row(p, off, step, last):
        text = f"    pulse {p}  " + (dates[p] if dates is not None
                                     else f"+{_num(off)} s")
        if step is not None:
            text += f"  step {step}"
        if last is not None:
            text += f"  last step {last}"
        return text

    if len(rows) > _PULSE_ROWS_MAX:
        lines.extend(_row(*r) for r in rows[:_PULSE_HEAD])
        lines.append("    ...")
        lines.append(_row(*rows[-1]))
    else:
        lines.extend(_row(*r) for r in rows)
    if _seed_release_column(config):
        lines.append("    (each seed adds its own release_sec from the seed file)")
    return lines


def _seed_release_column(config) -> bool:
    """Whether the seed file's fourth column delays any seed (``False`` when the
    file is missing or unreadable: the summary only)."""
    import os

    import numpy as np

    path = config.data.inicloud
    if not path or not os.path.isfile(path):
        return False
    try:
        from ..core.release import read_seeds_with_release
        _lon, _lat, _z, sec = read_seeds_with_release(path)
    except Exception:
        return False
    return bool(np.any(sec != 0.0))


def _check_particle_offset(config) -> None:
    """The run's ``particle_offset`` rules (a sharded pulsed release is refused),
    when a seed file exists or ``data.particle_offset`` is set."""
    import os

    inicloud = config.data.inicloud
    cfg_offset = getattr(config.data, "particle_offset", None)
    has_file = bool(inicloud) and os.path.isfile(inicloud)
    if not has_file and cfg_offset is None:
        return
    from ..core.release import resolve_particle_offset
    resolve_particle_offset(inicloud if has_file else None, cfg_offset,
                            n_pulses=int(config.time.n_pulses))


def _cmd_info(args: argparse.Namespace) -> int:
    """Execute ``kelp info config.yaml``."""
    from ..core.config import load_config
    # the helpers a run uses too, from the registry: info never imports the
    # tracking loop and its integrators
    from ..readers import (get_reader, _describe_record_times,
                           _open_run_dataset, _prepare_dataset,
                           _scalar_names, _time_option_kwargs)

    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        print(f"error: config file not found: {config_path}", file=sys.stderr)
        return 2

    config = load_config(str(config_path))
    try:
        reader = get_reader(config.mesh.type)
    except KeyError as exc:
        print(f"error: unknown mesh type {config.mesh.type!r}: {exc}",
              file=sys.stderr)
        return 1
    try:
        # the stamp options and their rules, refused before the mesh is read
        # as in a run (_open_run_dataset passes them on or applies them)
        _time_option_kwargs(config)
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Config: {config_path}")
    print(f"  Mesh type: {config.mesh.type}")
    print(f"  Mesh path: {config.mesh.meshpath}")
    print(f"  Data path: {config.data.ncinput}")

    # review finding #2 (round 2): the mesh-load path used to bubble
    # tracebacks while the dataset path silently returned 0.  Now both
    # surface to stderr + return 1, so CI / scripts get a clean failure
    # signal regardless of which half of the config is broken.
    try:
        import inspect as _inspect
        if "mode_cfg" in _inspect.signature(reader.load_mesh).parameters:
            mesh = reader.load_mesh(config.mesh, mode_cfg=config.mode)
        else:
            mesh = reader.load_mesh(config.mesh)
    except Exception as exc:
        print(f"error: could not load mesh {config.mesh.meshpath!r}: {exc}",
              file=sys.stderr)
        return 1
    print(f"  Mesh stats:")
    print(f"    nodes:    {mesh.n_nodes}")
    print(f"    elements: {mesh.n_elements}")
    print(f"    sigma:    {mesh.sigma.shape[0]} interfaces"
          f" ({mesh.vertical_coord})")
    if getattr(mesh, "_nemo_cgrid_layout", None) is not None:
        print(f"    NEMO C-grid layout: {mesh._nemo_cgrid_layout.label()}")
    # the grid-hash cell the run would use (explicit pin, or the rule under
    # the exact-nearest flag), with its window statistics
    try:
        from ..core.mesh import (set_exact_nearest, set_grid_hash_cell,
                                 apply_grid_hash_cell_rule, describe_grid_hash)
        set_exact_nearest(mesh, bool(getattr(config.mesh, "exact_nearest", False)))
        if getattr(config.mesh, "grid_hash_cell_size", None) is not None:
            set_grid_hash_cell(mesh, config.mesh.grid_hash_cell_size)
            apply_grid_hash_cell_rule(mesh)              # pinned: labels it explicit
        else:
            apply_grid_hash_cell_rule(
                mesh, getattr(config.mesh, "grid_hash_cell_rule", "occupancy"))
        print(f"    {describe_grid_hash(mesh)}")
    except Exception as exc:                       # stats only — never fail `info` on them
        print(f"    grid hash: (not evaluated: {exc})")

    try:
        # the levels and the open_dataset keywords of a run (the max_levels
        # cut, separate v/w/eta paths, the var_az diffusion block, the stamp
        # options, the beaching dry mask): one helper with run_tracking
        ds = _open_run_dataset(reader, mesh, config)
    except Exception as exc:
        print(f"error: could not open dataset {config.data.ncinput!r}: {exc}",
              file=sys.stderr)
        return 1

    try:
        # the reader's mesh-relative checks, as a run makes them, with the
        # run's mode (a reader without the hook: nothing happens)
        try:
            _prepare_dataset(reader, mesh, ds, config.mode)
        except Exception as exc:
            print(f"error: the dataset {config.data.ncinput!r} does not "
                  f"fit the mesh: {exc}", file=sys.stderr)
            return 1
        if config.mesh.type == "healpix":
            # the store of every variable the run reads, when v, w or the
            # scalars come from separate stores; the wet mask from u alone
            from ..readers.healpix import describe_stores
            for line in describe_stores(ds, mesh, config.mode,
                                        config.data.ncinput,
                                        _scalar_names(config)):
                print(line)
        if "time" in ds.dims:
            n_time = ds.sizes["time"]
            print(f"  Time range: {n_time} steps")
            if "time" in ds.coords:
                t0 = ds["time"].values[0]
                t1 = ds["time"].values[-1]
                print(f"    {t0}  →  {t1}")
            record_times = _describe_record_times(ds, config.data)
            if record_times is not None:
                print(f"    record times {record_times}")
        # the maximum age and the release pulses as the run resolves them
        # (refused here as the run refuses them)
        try:
            _check_particle_offset(config)
            lines = _release_lines(config, ds)
        except ValueError as exc:
            print(f"error: time: {exc}", file=sys.stderr)
            return 1
        for line in lines:
            print(line)
        if config.statistics is not None:
            # the section's items and the inputs' estimate from metadata (no
            # label value read, nothing of the tracking loop imported)
            from ..statistics.config import info_lines
            try:
                lines = info_lines(config, ds)
            except Exception as exc:
                print(f"error: statistics: {exc}", file=sys.stderr)
                return 1
            for line in lines:
                print(line)
    finally:
        ds.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point — installed as ``kelp`` console script."""
    parser = argparse.ArgumentParser(
        prog="kelp",
        description="Lagrangian particle tracker for unstructured ocean meshes",
    )
    parser.add_argument(
        "--version", action="version",
        version=f"kelp {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run tracking from a YAML config")
    p_run.add_argument("config", help="path to YAML config file")
    p_run.add_argument(
        "-o", "--output", help="trajectory output path (.nc or .zarr)"
    )
    p_run.add_argument(
        "-v", "--verbose", action="store_true", help="verbose progress",
    )
    p_run.add_argument(
        "--checkpoint-freq", type=int, default=None,
        help="write a restart checkpoint every N steps "
             "(default: use config; 0 = disabled)",
    )
    # Use ``store_const`` (default None) instead of ``store_true``
    # (default False) so the YAML's ``numerics.temporal_interp`` is
    # respected when the flag is absent.  ``run_tracking`` only falls
    # back to the config value when this kwarg is None.
    p_run.add_argument(
        "--temporal-interp", action="store_const", const=True, default=None,
        help="enable linear temporal interpolation between file snapshots "
             "(default: use config)",
    )
    p_run.add_argument(
        "--seed", type=int, default=None,
        help="override numerics.diffusion.seed (RNG seed for diffusion)",
    )
    p_run.add_argument(
        "--flush-every", type=int, default=None,
        help="NetCDF only: buffer N record points, then open/append/close so "
             "the file is readable mid-run (default: use config; 0 = keep "
             "file open the whole run)",
    )
    p_run.set_defaults(func=_cmd_run)

    p_info = sub.add_parser(
        "info", help="show mesh stats and time range for a config",
    )
    p_info.add_argument("config", help="path to YAML config file")
    p_info.set_defaults(func=_cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
