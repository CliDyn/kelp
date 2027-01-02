"""kelp CLI entrypoint.

Usage::

    kelp run config.yaml          # run tracking from a YAML config
    kelp run config.yaml --resume --max-wall 55m
                                  # continue from the last checkpoint, stop
                                  # before 55 min (exit 75: run again)
    kelp info config.yaml         # show mesh stats and time range
    kelp --version
"""
from __future__ import annotations

import argparse
import dis
import sys
from pathlib import Path
from typing import Sequence

from .. import __version__


def _cmd_run(args: argparse.Namespace) -> int:
    """Execute ``kelp run config.yaml``.

    Returns 0, or :data:`kelp.resume.EXIT_BUDGET` (75) when the run stopped
    at its wall budget after writing a checkpoint (the next ``kelp run
    --resume`` continues it).  With a wall budget (``--max-wall`` or
    ``numerics.max_wall_minutes``) the budget counts from the start of this
    function, and SIGTERM asks the run to stop at the next step boundary.
    A refusal (:func:`_refused_by_kelp`) is one line ``error: ...`` on stderr
    and 1, as in ``kelp info``; every other error keeps its traceback.
    """
    try:
        return _run(args)
    except (KeyError, NotImplementedError, ValueError) as exc:
        if not _refused_by_kelp(exc):
            raise
        print(f"error: {_message(exc)}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    """The run of :func:`_cmd_run`, its refusals still raised."""
    import time
    t0 = time.monotonic()           # the wall budget counts from here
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
    if args.resume:
        from dataclasses import replace
        config.numerics = replace(config.numerics, resume="auto")
    if args.max_wall is not None:
        from dataclasses import replace
        config.numerics = replace(config.numerics,
                                  max_wall_minutes=args.max_wall)
    if args.stop_every is not None:
        from dataclasses import replace
        config.numerics = replace(config.numerics,
                                  stop_every=args.stop_every)
    extra = {}
    restore = None
    if config.numerics.max_wall_minutes is not None:
        from ..resume import WallBudget, install_sigterm
        budget = WallBudget(config.numerics.max_wall_minutes, start=t0)
        extra["budget"] = budget
        restore = install_sigterm(budget)
    elif config.numerics.stop_every is not None:
        from ..resume import StopFlag, install_sigterm
        stop_flag = StopFlag()
        extra["stop_flag"] = stop_flag
        restore = install_sigterm(stop_flag)
    try:
        records = run_tracking(
            config,
            output_path=output,
            verbose=args.verbose,
            checkpoint_freq=args.checkpoint_freq,
            temporal_interp=args.temporal_interp,
            **extra,
        )
    finally:
        if restore is not None:
            restore()
    if any(r.stopped_by_budget for r in records):
        from ..resume import EXIT_BUDGET
        return EXIT_BUDGET
    return 0


def _wall_minutes(text: str) -> float:
    """The ``--max-wall`` value in minutes (argparse type: exit 2 on a bad value)."""
    from ..resume import parse_wall
    try:
        return parse_wall(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _stop_every_int(text: str) -> int:
    """The ``--stop-every`` value as an integer >= 1 (argparse type: exit 2 on a bad value)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--stop-every {text!r} is not an integer; valid: an integer >= 1"
        ) from None
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"--stop-every {value} must be >= 1; valid: an integer >= 1"
        )
    return value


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


def _read_seeds(config):
    """``(lon, lat, z, release_sec)`` of the seed file, or ``None`` when the
    configuration names none.

    Raises
    ------
    OSError, ValueError
        The run's refusal of a file that is not there or is not a table of numbers.
    """
    path = config.data.inicloud
    if not path:
        return None
    from ..core.release import read_seeds_with_release
    return read_seeds_with_release(path)


def _goes_on(config, resume: bool) -> bool:
    """Whether the next run (``resume``: with ``--resume``) goes on from a checkpoint."""
    if not resume and config.numerics.resume != "auto":
        return False
    from .. import resume as R
    writes_traj = config.statistics is None or config.statistics.trajectories.kind != "none"
    try:
        dests = R.run_destinations(config, config.data.output_path or None,
                                   trajectories=writes_traj)
        return R.find_checkpoint([dests.restart]) is not None
    except ValueError:
        return False                    # the Resume: block says why


def _print_seeds(config, mesh, seeds, goes_on: bool, stretch=None) -> None:
    """The ``Seeds:`` line of the run (or why the seeds are not compared with the mesh)
    and, on stderr, the run's warnings about them.  ``stretch``: that of the first record."""
    from .. import seedcheck
    from ..side_checks import particle_ceiling

    lon, lat, z = seeds[:3]
    n_pulses = int(config.time.n_pulses)
    why = None
    if goes_on:
        why = "the run goes on from its checkpoint"
    elif lon.size > seedcheck.INFO_MAX_SEEDS:
        why = f"more than {seedcheck.INFO_MAX_SEEDS:,} seeds; kelp run compares them"
    if why is not None:
        print(seedcheck.unchecked_seeds_line(lon.size, why, n_pulses))
        return
    num = config.numerics
    check = seedcheck.check_seeds(
        mesh, lon, lat, z, three_d=bool(config.mode.Fdrift3D), dmin=num.Dmin,
        periodic_lon=num.periodic_lon, periodic_lat=num.periodic_lat,
        ceiling=particle_ceiling(config.mode, config.modules, mesh), stretch=stretch)
    print(seedcheck.seeds_line(check, n_pulses))
    for text in seedcheck.seed_warnings(check, lon, lat, z):
        print(f"warning: {text}", file=sys.stderr)


def _az_lines(config, ds, resolved) -> list:
    """The ``A_z kick:`` line of a 3-D run whose step function makes the kick (no column step of
    physics modules): its sub-steps, with an ``A_z`` field always, else when there are several.

    Raises
    ------
    ValueError
        The run's refusal of ``az_dt_sub_max``.
    """
    from ..core.config import az_kick_runs, check_az_dt_sub_max
    diffusion = config.numerics.diffusion
    if not config.mode.Fdrift3D or not az_kick_runs(diffusion):
        return []
    if resolved is not None:
        from ..engine.registry import column_active
        if column_active(resolved):
            return []                           # the modules' preflight says it
    check_az_dt_sub_max(diffusion)
    from ..numerics.az_substeps import az_sub_steps, sub_steps_text
    from ..statistics.config import _info_steps
    _n_steps, dt = _info_steps(config, ds)
    if not dt:
        return []
    n_sub = az_sub_steps(dt, diffusion.az_dt_sub_max, diffusion.var_az)
    if n_sub == 1 and not diffusion.var_az:
        return []
    of = f", A_z = {diffusion.var_az}" if diffusion.var_az else ""
    return [f"  {'A_z kick:':<19}{sub_steps_text(dt, n_sub)} in each step{of}"]


def _needs_preflight_lines(resolved, diffusion) -> bool:
    """Whether the preflight of ``resolved`` can print anything: an init,
    a ``post_step``, an ``update_state``, a ``velocity_add``, a ``post_resolve`` or a
    ``velocity_lock`` kernel, or a field of an
    auxiliary stream (the driver-folder line, and the refusals the
    run gives, e.g. a ``const.<name>`` no ``Preflight.constants`` gives), a
    column step that runs, an active column step with
    ``numerics.diffusion.az_dt_sub_max`` set (checked, or without effect), or
    a module with its own ``preflight`` or ``attributes``; or a masked primary field (pure ice: the data checks of
    its preflight); or a field of the run's own output a module reads."""
    from ..core.config import az_kick_runs
    from ..engine.registry import column_active

    if getattr(resolved, "primary_mask", None) is not None:
        return True
    hooks = {spec.hook for m in resolved.modules for spec in m.kernels}
    if ("init_particles" in hooks or "post_step" in hooks or "velocity_add" in hooks
            or "update_state" in hooks or "post_resolve" in hooks
            or "velocity_lock" in hooks):
        return True
    if any(getattr(resolved, name, ())
           for name in ("stream_fields", "primary_fields", "column_fields")):
        return True
    if column_active(resolved) and (
            "vertical_velocity" in hooks or az_kick_runs(diffusion)
            or getattr(diffusion, "az_dt_sub_max", None) is not None):
        return True
    return any(hasattr(m.module, "preflight") or hasattr(m.module, "attributes")
               for m in resolved.modules)


def _stream_lines(config, mesh, resolved, ds, seeds=None):
    """The ``Auxiliary streams`` block of ``kelp info`` (a generator whose
    return value is ``stream_field_infos`` of the streams): the streams
    resolved as the run resolves them (``engine.streams.resolve_streams`` on
    the run's clock and realization starts); without a step or a step count
    the coverage and the cadence are not checked.

    Raises
    ------
    ValueError
        The run's refusals, each beginning ``data.aux_streams.<name>:``.
    """
    import os

    import numpy as np

    from ..engine.streams import StreamClock, resolve_streams, stream_field_infos
    from ..engine.streams import info_lines as stream_info_lines
    from ..readers import _realization_starts, exact_cycle, run_clock_start
    from ..statistics.config import _info_steps

    n_steps, dt = _info_steps(config, ds)
    clock, starts = None, []
    if n_steps is not None and dt:
        dt = abs(float(dt))
        direction = 1 if config.mode.time_dir >= 0 else -1
        n_time = int(ds.sizes["time"]) if "time" in ds.dims else 1
        times, start_idx, sim_time_start, n_clock = run_clock_start(config, ds, dt=dt)
        on_exhausted = config.time.on_exhausted
        cyc = exact_cycle(ds, times, n_time) if on_exhausted == "cycle" else None
        starts = _realization_starts(
            start_idx, sim_time_start, num_runs=config.time.num_runs,
            run_interval=config.time.run_interval, file_times=times, n_time_total=n_time,
            on_exhausted=on_exhausted, dt=dt, cyc=cyc)
        clock = StreamClock(temporal_interp=bool(config.numerics.temporal_interp),
                            integrator=config.numerics.integrator, file_times=times,
                            n_time_total=n_time, on_exhausted=on_exhausted, cycle=cyc,
                            dt=dt, direction=direction, n_steps=int(n_clock))
    particles = None
    path = config.data.inicloud
    if path and os.path.isfile(path):
        if seeds is None:
            from ..core.release import read_seeds_with_release
            seeds = read_seeds_with_release(path)
        particles = tuple(np.tile(a, int(config.time.n_pulses)) for a in seeds[:2])
    plans = resolve_streams(config, mesh, resolved, ds, starts=starts, clock=clock, warn=False,
                            particles=particles)
    yield from stream_info_lines(plans, config.mode)
    return stream_field_infos(plans)


def _map_lines(config, mesh, resolved, seeds=None):
    """The ``Maps`` block of ``kelp info``: the map of the bed over the mesh, and the release
    points on it.

    Raises
    ------
    ValueError
        The run's refusals, each beginning ``data.maps.<name>:``.
    """
    import os

    import numpy as np

    from ..engine.maps import info_lines, load_run_map
    path = config.data.inicloud
    if seeds is None and path and os.path.isfile(path):
        from ..core.release import read_seeds_with_release
        seeds = read_seeds_with_release(path)
    if seeds is not None:
        seeds = tuple(np.tile(a, int(config.time.n_pulses)) for a in seeds[:2])
    return info_lines(load_run_map(config, mesh, resolved), seeds, warn=False)


def _tide_lines(config, mesh, ds, resolved, seeds=None):
    """The ``Tides`` block of ``kelp info``: the atlas over the mesh, and the release points on it.

    Raises
    ------
    ValueError
        The run's refusals, each beginning ``modules.<name>:``.
    """
    import os

    import numpy as np

    from ..engine.harmonics import info_lines, load_run_harmonics
    from ..readers import _usual_interval, run_axis, time_axis_epoch
    from ..statistics.config import _info_steps
    path = config.data.inicloud
    if seeds is None and path and os.path.isfile(path):
        from ..core.release import read_seeds_with_release
        seeds = read_seeds_with_release(path)
    source = load_run_harmonics(config, mesh, resolved, time_axis_epoch(ds))
    times, record_dt = run_axis(config, ds)
    if record_dt is None and times is not None and len(times) > 1:      # uneven records, or one is missing
        record_dt = _usual_interval(np.diff(times))
    return info_lines(source, None if seeds is None else tuple(seeds[:2]),
                      dt=_info_steps(config, ds)[1], record_dt=record_dt, warn=False)


def _module_lines(config, reader, mesh, ds, primary_units=None, seeds=None):
    """The ``Modules:`` block of ``kelp info`` and the preflight lines of the
    run's modules, one by one (the resolution's lines come before a refusal
    of the preflight).  No folder is created, no driver written.  ``seeds``: the columns of the seed file the caller has read
    (None: read here).  ``primary_units``: the units of the scalars of the run's own
    output the modules read (``engine.preflight.primary_units``); a limit on
    their record interval is checked as the run checks it, or, without a step
    count, named as not checked (``engine.primary_cadence``).

    Raises
    ------
    ValueError
        The refusals of the resolution and of the preflight.
    """
    import os

    import numpy as np

    from ..engine.preflight import (build_context, preflight_clock, preflight_realizations,
                                    primary_depths, realization_lines, run_folder_of)
    from ..engine.registry import info_lines, resolve_config, velocity_terms_line
    from ..readers import (_realization_starts, exact_cycle, extract_time_info, fitting_dt,
                           info_release_offsets, run_clock_start, time_axis_epoch)
    from ..statistics.config import _info_steps

    resolved = resolve_config(config)
    yield from info_lines(resolved)
    # the auxiliary streams, as the run resolves them: after the modules,
    # before their preflight (whose context carries the streams' roles)
    stream_fields = {}
    if getattr(config.data, "aux_streams", None):
        stream_fields = yield from _stream_lines(config, mesh, resolved, ds, seeds)
    # the map of the bed (only with data.maps), read as the run reads it
    if getattr(resolved, "bed_map", None) is not None:
        yield from _map_lines(config, mesh, resolved, seeds)
    # the atlas of tidal currents, read as the run reads it
    if getattr(resolved, "harmonics", None) is not None:
        yield from _tide_lines(config, mesh, ds, resolved, seeds)
    # the velocity terms (only with a velocity_add kernel)
    terms_line = velocity_terms_line(resolved)
    if terms_line is not None:
        yield terms_line
    diffusion = config.numerics.diffusion
    if not _needs_preflight_lines(resolved, diffusion):
        return
    n_steps, dt = _info_steps(config, ds)
    limited = resolved is not None and bool(resolved.primary_cadence)
    if limited and (not dt or n_steps is None):
        from ..engine.primary_cadence import not_checked_lines
        yield from not_checked_lines(resolved, config, ds)
    dt = abs(float(dt))             # known: _run_clock_lines refuses a run without it
    direction = 1 if config.mode.time_dir >= 0 else -1
    # the seeds (none without a seed file: n_particles = 0)
    n_particles, release_step, release_z, offset = 0, None, None, 0
    path = config.data.inicloud
    if path and os.path.isfile(path):
        from ..core.release import (build_release_state, read_seeds_with_release,
                                    resolve_particle_offset)
        lon, lat, z, sec = read_seeds_with_release(path) if seeds is None else seeds
        offsets = info_release_offsets(config, ds, dt=dt)
        state = build_release_state(
            lon, lat, z, sec, n_pulses=int(config.time.n_pulses),
            pulse_interval=(0.0 if offsets is not None else float(config.time.pulse_interval)),
            dt=dt, **({"release_offsets": offsets} if offsets is not None else {}))
        n_particles, release_step = state.n_particles, state.release_step
        release_z = state.z
        offset = resolve_particle_offset(path, getattr(config.data, "particle_offset", None),
                                         n_pulses=int(config.time.n_pulses))
    # the clock: the run's own (run_clock_start, the run's rule for t_first,
    # each realization at its own start, as the run forms them); a time
    # section without a step count or an end: time.start_time_idx on the raw
    # time axis, one realization
    n_time = int(ds.sizes["time"]) if "time" in ds.dims else 1
    epoch = time_axis_epoch(ds)
    units, calendar = epoch if epoch is not None else ("seconds", None)

    # a pure-ice run (a masked primary field): the data decisions of every
    # realization's own window, as the run makes them (once per start)
    ice_decisions = {}
    ice_clock = {}

    ice_warned = []

    def decision_of(start, k):
        if start not in ice_decisions:
            import warnings
            from ..engine.primary_ice import preflight_ice
            times_, n_clock_ = ice_clock["times"], ice_clock["n_steps"]
            # the warnings of the data checks (units attribute, step length)
            # as one line each, "warning: ...", on stderr like the errors
            # (also those given before a refusal)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    ice_decisions[start] = preflight_ice(
                        config, mesh, reader, ds, resolved, start_idx=start[0],
                        sim_time_start=start[1], file_times=times_, n_steps=n_clock_,
                        dt=dt, time_dir=direction,
                        temporal_interp=bool(config.numerics.temporal_interp),
                        realization=k)
                finally:
                    for w in caught:
                        text = str(w.message)
                        if text not in ice_warned:
                            ice_warned.append(text)
                            print(f"warning: {text}", file=sys.stderr)
        return ice_decisions[start]

    scalar_depths = primary_depths(resolved, ds, config.mesh.type, mesh.sides is not None)

    def context(idx0, t_first, t_last, start=None):
        def first_record():
            kw = {}
            if resolved.primary_mask is not None:
                from ..readers import ice_read_kwargs
                if start is not None:
                    d = decision_of(start, starts.index(start))
                    src = getattr(resolved, "ice_source", None)
                    thick = src.thick if src is not None and src.kind == "primary" else None
                    kw = dict(conc_var=d.conc_var, floor=d.floor, scale=d.scale, thick_var=thick,
                              thick_is_volume=thick is not None and src.thick_is_volume)
                kw = ice_read_kwargs(reader, mesh, **kw)
            return reader.read_velocities(ds, idx0, mesh, config.mode, diffusion=diffusion,
                                          **kw)

        return build_context(
            config, mesh, dt=dt, time_dir=float(direction),
            integrator=config.numerics.integrator, time_units=units, calendar=calendar,
            t_first=t_first, t_last=t_last, n_particles=n_particles,
            particle_offset=int(offset or 0),
            release_step=(None if release_step is None else np.asarray(release_step)),
            seed_path=path, first_record=first_record, stream_fields=stream_fields,
            primary_units=primary_units, release_z=release_z, primary_depths=scalar_depths)

    if n_steps is not None:
        times, start_idx, sim_time_start, n_clock = run_clock_start(config, ds, dt=dt)
        on_exhausted = config.time.on_exhausted
        cyc = exact_cycle(ds, times, n_time) if on_exhausted == "cycle" else None
        starts = _realization_starts(
            start_idx, sim_time_start, num_runs=config.time.num_runs,
            run_interval=config.time.run_interval, file_times=times, n_time_total=n_time,
            on_exhausted=on_exhausted, dt=dt, cyc=cyc)
        ice_clock.update(times=times, n_steps=n_clock)
        if limited:
            from ..engine.primary_cadence import check_primary_cadence
            for text in check_primary_cadence(
                    config, config.mesh.type, ds, resolved, starts=starts, file_times=times,
                    n_time_total=n_time, n_steps=n_clock, dt=dt, time_dir=direction,
                    temporal_interp=bool(config.numerics.temporal_interp),
                    on_exhausted=on_exhausted, cyc=cyc):
                yield f"  warning: {text}"

        def fits(limit):
            return fitting_dt(limit, temporal_interp=bool(config.numerics.temporal_interp),
                              file_times=times, n_time_total=n_time, on_exhausted=on_exhausted,
                              cycle=cyc, dt=dt, starts=starts, n_steps=n_clock,
                              direction=direction)

        def context_of(start):
            return context(*preflight_clock(
                temporal_interp=bool(config.numerics.temporal_interp),
                sim_time_start=start[1], start_idx=start[0], file_times=times,
                n_time_total=n_time, n_steps=n_clock, dt=dt, time_dir=direction,
                on_exhausted=on_exhausted, cycle=cyc), start=start)
    else:
        times, _file_dt = extract_time_info(ds)
        idx0 = max(0, min(int(getattr(config.time, "start_time_idx", 0) or 0), n_time - 1))
        t_first = float(times[idx0]) if times is not None and len(times) > idx0 else idx0 * dt
        t_last = t_first + float(n_steps or 0) * dt * direction
        starts, fits = [None], None

        def context_of(start):
            return context(idx0, t_first, t_last)

    plans = preflight_realizations(resolved, starts, context_of, diffusion=diffusion, warn=False,
                                   fits=fits)
    if resolved.primary_mask is not None and ice_clock:
        # every realization start the run preflights (a refusal: exit 1)
        for k, start in enumerate(starts):
            decision_of(start, k)
    yield from realization_lines(
        plans, run_folder=run_folder_of(config.data.output_path or None, config.statistics),
        folder_line=True)
    if resolved.primary_mask is not None and ice_decisions:
        yield from _ice_lines(config, resolved, [decision_of(s, k) for k, s in enumerate(starts)],
                              dt)


def _ice_lines(config, resolved, decisions, dt):
    """The pure-ice block of ``kelp info`` (``engine.primary_ice.info_block``)
    after the ``Modules:`` block: one block when every realization made the
    same decisions, else one per realization (its index in the header)."""
    from ..engine.primary_ice import info_block

    name = resolved.primary_mask[0]
    module = next((m.module for m in resolved.modules if m.name == name), None)
    blocks = [info_block(d, config, module, dt=dt) for d in decisions]
    if all(b == blocks[0] for b in blocks):
        yield from blocks[0]
        return
    for k, block in enumerate(blocks):
        yield block[0][:-1] + f", realization {k}:"
        yield from block[1:]


def _masked_primary(config) -> bool:
    """Whether the run's modules mask its primary velocity (pure sea ice);
    False without modules or when they do not resolve (the ``Modules:``
    block reports that)."""
    if not config.modules:
        return False
    from ..engine.registry import resolve_config
    try:
        resolved = resolve_config(config)
    except Exception:
        return False
    return resolved is not None and resolved.primary_mask is not None


def _run_clock_lines(config, ds) -> list:
    """The ``Run:`` line of the run (:func:`kelp.readers.run_lines`), after the run's own
    refusals of its clock, with the functions the run calls: times or a step that the files
    do not give, a ``time.start_date`` off the axis, a step unlike the records of a discrete run,
    a realization that starts outside the records, a time-interpolated RK step grid that misses
    them, records of the current outside those of the eddy-induced velocity.  Empty when the step or the step count is unknown.

    Raises
    ------
    ValueError
        The run's message.
    """
    from ..readers import (_check_discrete_dt, _realization_starts, _refuse_discrete_exact_cycle,
                           check_missing_records, exact_cycle,
                           refuse_realization_starts, refuse_step_grid_starts, refuse_unknown_clock,
                           run_axis, run_clock_start, run_lines)
    from ..statistics.config import _info_steps

    refuse_unknown_clock(config.numerics.dt, bool(config.numerics.temporal_interp),
                         *run_axis(config, ds))
    n_steps, dt = _info_steps(config, ds)
    if n_steps is None or not dt:
        if text := check_missing_records(config, ds):
            print(f"warning: {text}", file=sys.stderr)
        return []
    dt = abs(float(dt))
    times, start_idx, sim_time_start, n_clock = run_clock_start(config, ds, dt=dt)
    n_time = int(ds.sizes["time"]) if "time" in ds.dims else 0
    on_exhausted = config.time.on_exhausted
    temporal_interp = bool(config.numerics.temporal_interp)
    cyc = exact_cycle(ds, times, n_time) if on_exhausted == "cycle" else None
    if not temporal_interp:
        _refuse_discrete_exact_cycle(cyc)
    if not _masked_primary(config):     # a pure-ice run checks its records in its preflight
        _check_discrete_dt(dt, temporal_interp, config.numerics.file_dt, times, n_records=n_time)
    clock = dict(start_idx=start_idx, sim_time_start=sim_time_start, file_times=times,
                 n_time_total=n_time, temporal_interp=temporal_interp, dt=dt, cyc=cyc)
    refuse_realization_starts(config, on_exhausted=on_exhausted, **clock)
    refuse_step_grid_starts(config, on_exhausted=on_exhausted, n_steps=n_clock, **clock)
    text = check_missing_records(
        config, ds, file_times=times, n_time_total=n_time, n_steps=n_clock, dt=dt,
        time_dir=config.mode.time_dir, temporal_interp=temporal_interp, on_exhausted=on_exhausted,
        cyc=cyc, starts=_realization_starts(
            start_idx, sim_time_start, num_runs=config.time.num_runs,
            run_interval=config.time.run_interval, file_times=times, n_time_total=n_time,
            on_exhausted=on_exhausted, dt=dt, cyc=cyc))
    if text is not None:
        print(f"warning: {text}", file=sys.stderr)
    if config.data.eddy_velocity is not None:
        from ..readers._eddy import refuse_outside_eddy_records
        refuse_outside_eddy_records(config, ds, n_steps=n_clock, **clock)
    return run_lines(config, ds, n_steps=n_clock, **clock)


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


def _info_resume(config, ds) -> list:
    """The ``Resume:`` block of ``kelp info``: the resume keys, the restart
    file, the last checkpoint with the steps done and left, the records the
    trajectory store holds at it, the statistics generation it names, and
    the state of the run.

    The state is one of ``resumable``, ``run complete (exit 0 without
    work)``, ``no checkpoint: the next run starts at step 0`` and ``not
    resumable: <reason>`` (a refusal of resume mode, an incomplete
    checkpoint, stores that do not agree with it, or the first key of the
    ``run``, ``modules``, ``data_stat`` and ``outputs`` sections of the run record that
    differs from the checkpoint's; it wins over ``run complete``).  The step
    count is the one of :func:`kelp.statistics.config._info_steps`.  Nothing
    is written and the tracking loop is not imported.
    """
    import os

    from .. import resume as R
    from ..statistics.config import _info_steps

    num = config.numerics
    mw = num.max_wall_minutes
    se = num.stop_every
    head = f"numerics.resume {num.resume}, " + (
        f"max wall {_num(mw)} min" if mw is not None else "no max wall")
    if se is not None:
        unit = "step" if se == 1 else "steps"
        head += f", stop every {se} {unit}"
    if num.resume != "auto":
        head += " (a run without --resume starts at step 0)"
    lines = [f"  {'Resume:':<19}{head}"]

    def row(label: str, value: str) -> None:
        lines.append(f"    {label + ':':<17}{value}")

    def state(text: str) -> list:
        row("state", text)
        return lines

    n_runs = int(config.time.num_runs)
    if n_runs > 1:
        label = ("numerics.resume / numerics.max_wall_minutes / numerics.stop_every"
                 if se is not None
                 else "numerics.resume / numerics.max_wall_minutes")
        return state(
            f"not resumable: resume mode ({label}) runs one "
            f"realization per command, time.num_runs is {n_runs}; "
            "valid: time.num_runs: 1")
    stats = config.statistics
    output_path = config.data.output_path or None
    writes_traj = stats is None or stats.trajectories.kind != "none"
    try:
        dests = R.run_destinations(config, output_path, trajectories=writes_traj)
    except ValueError as exc:
        return state(f"not resumable: {exc}")
    row("restart file", dests.restart)

    problem = None
    try:
        ref = R.find_checkpoint([dests.restart])
    except ValueError as exc:
        ref, problem = None, str(exc)
    if ref is not None:
        n_steps, _dt = _info_steps(config, ds)
        done = ref.step_i + 1
        steps = (f"steps done {done}, left unknown" if n_steps is None else
                 f"steps done {done} of {n_steps}, left {max(n_steps - done, 0)}")
        row("last checkpoint", f"global step {ref.step_i} ({steps})")
    else:
        row("last checkpoint", "not complete" if problem else "none")

    if dests.trajectory is not None:
        text = dests.trajectory
        if ref is not None:
            text += f", {ref.n_records} records at the checkpoint"
            held = None
            if os.path.exists(dests.trajectory):
                try:
                    held = R._trajectory_header(dests.trajectory)[0]
                except Exception:          # the summary only: the state says why
                    held = None
            else:
                text += " (the store is missing)"
            if held is not None and held > ref.n_records:
                text += f" (the store holds {held}; the next run truncates it)"
            elif held is not None and held < ref.n_records:
                text += f" (the store holds {held})"
        row("trajectories", text)
    if dests.statistics is not None:
        text = dests.statistics
        if ref is not None and ref.generation is not None:
            from ..statistics.store import read_record
            try:
                read_record(dests.statistics, ref.generation)
                done_gen = "complete"
            except Exception:
                done_gen = "not complete"
            text += f", generation {ref.generation} ({done_gen})"
        row("statistics", text)

    if problem is not None:
        return state(f"not resumable: {problem}")
    if ref is None:
        return state("no checkpoint: the next run starts at step 0")
    try:
        R.verify_checkpoint(ref, dests)
    except ValueError as exc:
        return state(f"not resumable: {exc}")
    try:
        from ..core.release import resolve_particle_offset
        inicloud = config.data.inicloud
        offset = resolve_particle_offset(
            inicloud if inicloud and os.path.isfile(inicloud) else None,
            getattr(config.data, "particle_offset", None),
            n_pulses=int(config.time.n_pulses))
        outputs = R.outputs_section(config, output_path=output_path,
                                    particle_offset=offset,
                                    temporal_interp=bool(num.temporal_interp))
        record = R.run_record(config, None, selection={}, outputs=outputs)
    except ValueError as exc:
        return state(f"not resumable: {exc}")
    diff = R.first_difference(ref.run_record, record,
                              sections=("run", "modules", "data_stat", "outputs"))
    if diff is not None:
        key, then, now = diff
        return state(f"not resumable: {key} is {then!r} at the checkpoint, "
                     f"{now!r} in this configuration")
    if ref.run_complete:
        return state("run complete (exit 0 without work)")
    return state("resumable")


def _names_data(exc: Exception) -> bool:
    """The message says itself which key of ``data:`` is meant: a missing file, or a refusal of
    the eddy-induced velocity."""
    return (isinstance(exc, FileNotFoundError) and "data.ncinput" in str(exc)
            or str(exc).startswith("data.eddy_velocity"))


def _refused_by_kelp(exc: Exception) -> bool:
    """The error is a sentence of KELP, not of a library that could not read a file: it says itself
    what is wrong with the configuration or the files.  It comes from a ``raise`` in KELP's source;
    one that NumPy or a compiled kernel raised there has no frame of its own and is a failure."""
    if (not isinstance(exc, (ValueError, NotImplementedError, KeyError)) or " " not in str(exc)
            or isinstance(exc.__cause__, OSError)):
        return False
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return (tb is not None and tb.tb_frame.f_globals.get("__name__", "").startswith("kelp.")
            and dis.opname[tb.tb_frame.f_code.co_code[tb.tb_lasti]] == "RAISE_VARARGS")


def _message(exc: Exception) -> str:
    """The text of an error; that of a ``KeyError`` without the quotes ``str`` puts around it."""
    return str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)


def _cmd_info(args: argparse.Namespace) -> int:
    """Execute ``kelp info config.yaml``."""
    from ..core.config import load_config
    # the helpers a run uses too, from the registry: info never imports the
    # tracking loop and its integrators
    from ..readers import (averaging_warnings, get_reader, _describe_record_times,
                           _open_run_dataset, _prepare_dataset, _refuse_beaching_inputs,
                           check_az_source, check_scalars,
                           check_statistics_variables, _scalar_names,
                           _time_option_kwargs, files_text, load_run_mesh,
                           refuse_stream_only, scalar_sources)

    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        print(f"error: config file not found: {config_path}", file=sys.stderr)
        return 2

    try:
        config = load_config(str(config_path))
    except ValueError as exc:
        # a configuration refusal (each message names its section): one
        # line, exit 1, as the later refusals of info
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.temporal_interp:
        config.numerics.temporal_interp = True
    try:
        reader = get_reader(config.mesh.type)
    except KeyError as exc:
        print(f"error: unknown mesh type {config.mesh.type!r}: {exc}",
              file=sys.stderr)
        return 1
    try:
        refuse_stream_only(reader, config.mesh.type)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        # the stamp options and their rules, refused before the mesh is read
        # as in a run (_open_run_dataset passes them on or applies them)
        _time_option_kwargs(config)
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    # auxiliary streams with no module to read them (load_config refuses them
    # for a YAML file; one function with the run)
    from ..core.config import refuse_unread_streams
    from ..resume import refuse_output_over_input
    try:
        refuse_unread_streams(config)
        refuse_output_over_input(config, config.data.output_path or None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    # the physics modules resolved before the mesh is read (and again for the
    # Modules: block): a pure-ice run (a masked primary field) opens its
    # concentration with the dataset, and scalars of the run's own output the
    # modules read once per step are opened with it too
    extra_vars = passive_vars = ()
    resolved = None
    if config.modules:
        try:
            from ..engine.registry import resolve_config
            resolved = resolve_config(config)
        except ValueError as exc:
            head = "" if str(exc).startswith(("modules.", "modules:")) else "modules: "
            print(f"error: {head}{exc}", file=sys.stderr)
            return 1
        passive_vars = resolved.primary_scalars
        if resolved.primary_mask is not None:
            extra_vars = (str(resolved.primary_mask[1]),)
            # the thickness or volume of a pure-ice run's conc_at requirement
            src = getattr(resolved, "ice_source", None)
            if src is not None and src.kind == "primary" and src.thick is not None:
                extra_vars += (str(src.thick),)

    # the release depths, refused as the run refuses them; a run that goes on from
    # its checkpoint placed its seeds at its first start
    try:
        seeds = _read_seeds(config)
    except (OSError, ValueError) as exc:
        head = "data.inicloud: " if isinstance(exc, OSError) else ""
        print(f"error: {head}{exc}", file=sys.stderr)
        return 1
    goes_on = seeds is not None and _goes_on(config, args.resume)
    if seeds is not None and config.mode.Fdrift3D and not goes_on:
        from ..seedcheck import negative_depth_text
        text = negative_depth_text(seeds[2])
        if text is not None:
            print(f"error: data.inicloud: {text}", file=sys.stderr)
            return 1

    print(f"Config: {config_path}")
    print(f"  Mesh type: {config.mesh.type}")
    print(f"  Mesh path: {config.mesh.meshpath}")
    print(f"  Data path: {config.data.ncinput}")

    # The mesh-load path and the dataset path both
    # surface to stderr + return 1, so CI / scripts get a clean failure
    # signal regardless of which half of the config is broken.
    try:
        mesh = load_run_mesh(reader, config)
    except Exception as exc:
        # a reader may take the mesh from the files of the velocities too
        head = "" if _names_data(exc) else f"could not load mesh {config.mesh.meshpath!r}: "
        print(f"error: {head}{exc}", file=sys.stderr)
        return 1
    print("  Mesh stats:")
    print(f"    nodes:    {mesh.n_nodes}")
    print(f"    elements: {mesh.n_elements}")
    own = "" if mesh.sigma_nodes is None else ", each node with levels of its own"
    print(f"    sigma:    {mesh.sigma.shape[0]} interfaces"
          f" ({mesh.vertical_coord}{own})")
    layout = reader.mesh_layout(mesh) if hasattr(reader, "mesh_layout") else None
    if layout is not None:
        print(f"    mesh layout: {layout}")
    from ..core.config import diffusion_3d_refusal, resolve_composition
    from ..side_checks import (_check_uv_vertical_option, ice_shelf_line, long_step_text,
                               refuse_run, refuse_run_options, unread_sampling_text)
    try:
        refuse_run(config, reader, mesh)
        _check_uv_vertical_option(config.mode.uv_vertical, fdrift3d=bool(config.mode.Fdrift3D),
                                  mesh=mesh, uv_interp=config.numerics.uv_interp, reader=reader)
        # the diffusion: spatially varying Kh in 3-D, then the scheme, integrator
        # and composition, by the run's own rules
        diffusion = config.numerics.diffusion
        refusal = diffusion_3d_refusal(diffusion, config.numerics.integrator, config.mode)
        if refusal is not None:
            raise ValueError(refusal)
        resolve_composition(diffusion, config.numerics.integrator)
    except (NotImplementedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    from ..readers._w_source import w_source_line
    if (w_line := w_source_line(config.mode)) is not None:
        print(f"  {w_line}")
    if (ice_line := ice_shelf_line(config, mesh)) is not None:
        print(ice_line)
    if (text := unread_sampling_text(config)) is not None:
        print(f"warning: {text}", file=sys.stderr)
    if config.data.eddy_velocity is not None:
        from ..readers._eddy import eddy_velocity_warnings
        for text in eddy_velocity_warnings(config):
            print(f"warning: {text}", file=sys.stderr)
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
        ds = _open_run_dataset(reader, mesh, config, extra_vars=extra_vars,
                               **({"passive_vars": passive_vars} if passive_vars else {}))
    except Exception as exc:
        head = ("" if _names_data(exc) or _refused_by_kelp(exc)
                else f"could not open dataset {config.data.ncinput!r}: ")
        print(f"error: {head}{exc}", file=sys.stderr)
        return 1

    try:
        # the reader's mesh-relative checks, as a run makes them, with the
        # run's mode (a reader without the hook: nothing happens)
        try:
            _prepare_dataset(reader, mesh, ds, config.mode,
                             ice=resolved is not None and resolved.primary_mask is not None)
        except Exception as exc:
            print(f"error: the dataset {config.data.ncinput!r} does not "
                  f"fit the mesh: {exc}", file=sys.stderr)
            return 1
        from ..readers._velocities import exchanged_uv_text, velocity_line
        if (v_line := velocity_line(reader, ds, config)) is not None:
            print(v_line)
        if config.data.eddy_velocity is not None:
            from ..readers._eddy import eddy_velocity_line
            try:
                print(eddy_velocity_line(ds, mesh, config.mode))
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
        if (text := exchanged_uv_text(reader, ds, config)) is not None:
            print(f"warning: {text}", file=sys.stderr)
        # the sampled variables, the options against the mesh and the layout of the currents, the
        # inputs of beaching, as the run refuses them
        beach = config.numerics.beaching
        try:
            check_scalars(reader, ds, mesh, config.mode, config.mode.sample_vars or ())
            refuse_run_options(config, reader, mesh, ds, resolved)
            if beach is not None and beach.enabled:
                _refuse_beaching_inputs(config, ds)
                check_scalars(reader, ds, mesh, config.mode,
                              [beach.dry_mask_var] if beach.dry_mask_var else ())
            check_statistics_variables(reader, ds, mesh, config)
        except (KeyError, NotImplementedError, ValueError) as exc:
            print(f"error: {_message(exc)}", file=sys.stderr)
            return 1
        # the source of the vertical A_z kick, refused as the run refuses it
        try:
            check_az_source(config, reader, mesh, ds)
            from ..readers._kh import check_kh_source
            kh_max = check_kh_source(config, reader, mesh, ds)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if config.mesh.type == "healpix":
            # the store of every variable the run reads, when v, w or the
            # scalars come from separate stores; the wet mask from u alone
            from ..core.config import az_kick_runs
            from ..readers.healpix import describe_stores
            diffusion = config.numerics.diffusion
            read = _scalar_names(config, extra=extra_vars, passive=passive_vars)
            if diffusion.var_az and az_kick_runs(diffusion):
                read = [*read, diffusion.var_az]
            for line in describe_stores(ds, mesh, config.mode, config.data.ncinput, read):
                print(line)
        # the variables a reader joined from the files of data.ncinput_scalars
        joined = scalar_sources(ds)
        if joined:
            print("  Separate files:")
            for name, files in joined.items():
                print(f"    {name}: {files_text(files)}")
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
        try:
            for text, _category in averaging_warnings(config, ds):
                print(f"warning: {text}", file=sys.stderr)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        # the first record of the run: for the seeds where the layers move, and for the step
        first = None
        if mesh.sides is not None and not goes_on:
            from ..seedcheck import first_record
            first = first_record(config, reader, mesh, ds,
                                 ice=resolved is not None and resolved.primary_mask is not None)
        # the seeds against the mesh, as the run counts them
        if seeds is not None:
            _print_seeds(config, mesh, seeds, goes_on, getattr(first, "stretch", None))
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
        # the start, the step and the records of the run, refused as the run
        # refuses them, and what the run can reach
        try:
            for line in _run_clock_lines(config, ds):
                print(line)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if first is not None:
            from ..statistics.config import _info_steps
            dt = _info_steps(config, ds)[1]
            text = dt and long_step_text(mesh, first, abs(float(dt)),
                                         bool(config.numerics.temporal_interp))
            if text:
                print(f"warning: {text}", file=sys.stderr)
        if kh_max:
            from ..side_checks import kick_size_line
            from ..statistics.config import _info_steps
            dt = _info_steps(config, ds)[1]
            if dt:
                line, text = kick_size_line(mesh, kh_max, float(dt))
                print(line)
                if text is not None:
                    print(f"warning: {text}", file=sys.stderr)
        # the auxiliary streams of the run (only with data.aux_streams), before
        # the modules that read them
        try:
            refuse_unread_streams(config)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        # the physics modules of the run (only with a modules: section; the
        # registry, never the tracking loop): the resolution, then the
        # preflight (sub-steps, guards, attributes, the driver folder) as the
        # run makes it; a refusal is one line, exit 1
        if config.modules:
            try:
                units = {}
                if passive_vars:
                    # refused here as the run refuses it, before the modules' preflight
                    from ..engine.preflight import primary_units
                    units = {"primary_units": primary_units(resolved, ds)}
                for line in _module_lines(config, reader, mesh, ds, seeds=seeds, **units):
                    print(line)
            except ValueError as exc:
                # a stream's refusal names its stream (data.aux_streams.<name>: ...)
                # and a map's its map
                own = ("data.aux_streams.", "data.maps.", "modules.", "modules:")
                head = "" if str(exc).startswith(own) else "modules: "
                print(f"error: {head}{exc}", file=sys.stderr)
                return 1
        if config.numerics.diffusion.enabled:
            from ..tracking import diffusion_line
            print(diffusion_line(config))
        # the vertical A_z kick of a run without a vertical module
        try:
            for line in _az_lines(config, ds, resolved):
                print(line)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        # only when a trajectory store is written (not with
        # statistics.trajectories: none; the path may still come from -o)
        if getattr(config.numerics, "output_float32", False) and (
                config.statistics is None
                or config.statistics.trajectories.kind != "none"):
            print("  Trajectory output: float32 (lon, lat, z, velocities, "
                  "sampled fields; time, release and restart in float64)")
        if config.statistics is not None:
            # the section's items and the inputs' estimate from metadata (no
            # label value read, nothing of the tracking loop imported)
            from ..statistics.config import info_lines
            try:
                lines = info_lines(config, ds, mesh)
            except Exception as exc:
                print(f"error: statistics: {exc}", file=sys.stderr)
                return 1
            for line in lines:
                print(line)
        from ..resume import replaced_stores, resume_mode
        if not (goes_on or _goes_on(config, args.resume)):
            for path in replaced_stores(config, config.data.output_path or None):
                print(f"  Output: replaces the existing {path}")
        if args.resume or resume_mode(config.numerics):
            for line in _info_resume(config, ds):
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
    p_run.add_argument(
        "--resume", action="store_true",
        help="continue from the latest complete checkpoint of this run, or "
             "start at step 0 when there is none (sets numerics.resume: auto)",
    )
    p_run.add_argument(
        "--max-wall", type=_wall_minutes, default=None, metavar="TIME",
        help="wall budget of this job: '<N>m', '<N>h' or plain minutes "
             "(e.g. 55m, 1.5h); the run stops at a step boundary before it "
             "with a complete checkpoint and exit status 75 (sets "
             "numerics.max_wall_minutes)",
    )
    p_run.add_argument(
        "--stop-every", type=_stop_every_int, default=None, metavar="N",
        help="stop each leg at the first global step g > start_step with "
             "g %% N == 0, with a complete checkpoint and exit status 75 "
             "(integer >= 1; SIGTERM and --max-wall still stop immediately; "
             "sets numerics.stop_every)",
    )
    p_run.set_defaults(func=_cmd_run)

    p_info = sub.add_parser(
        "info", help="show mesh stats and time range for a config",
    )
    p_info.add_argument("config", help="path to YAML config file")
    p_info.add_argument(
        "--temporal-interp", action="store_true",
        help="describe the run that 'kelp run --temporal-interp' makes",
    )
    p_info.add_argument(
        "--resume", action="store_true",
        help="print the resume state (checkpoint, steps done and left) even "
             "when the config sets neither numerics.resume nor "
             "numerics.max_wall_minutes",
    )
    p_info.set_defaults(func=_cmd_info)

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):      # a log file grows line by line, also when the job is killed
        sys.stdout.reconfigure(line_buffering=True)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
