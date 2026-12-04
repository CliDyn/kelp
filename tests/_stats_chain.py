"""The leg driver of the campaign templates, run in process (no external data).

* :func:`driver_code` — the fenced ``leg_driver.py`` block of
  ``.claude/skills/kelp-experiment/references/campaign-templates.md``;
* :func:`exec_driver` — that block run as it is, in this process: one call is
  one process-run of the driver (one job of a chain);
* :func:`budget_stop` — makes the driver's leg budget run out after a given
  number of chunks (the way a job of a chain ends);
* :func:`run_legs` — the driver's loop re-written with the same library calls
  in the same order, for what the template cannot produce: checkpoints inside
  a chunk, a kill at a commit point of a chosen generation, and a resume from
  the killed chunk's own standalone restart.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The campaign templates, relative to the repository root.
TEMPLATES = (Path(__file__).resolve().parents[1] / ".claude" / "skills" / "kelp-experiment"
             / "references" / "campaign-templates.md")
#: The file name the driver block is compiled with: the frames of the
#: driver's own lines carry it (:func:`budget_stop` tells them by it).
DRIVER_FILE = "leg_driver.py"
#: The fault points that lie inside the commit of a generation (the others,
#: ``restart`` and ``retire``, come after it).
_IN_COMMIT = ("rows", "snapshot", "tables", "record")


def driver_code() -> str:
    """The fenced python block of the campaign templates that starts with
    ``# leg_driver.py``."""
    text = TEMPLATES.read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(# leg_driver\.py.*?)^```", text, flags=re.M | re.S)
    if len(blocks) != 1:
        raise AssertionError(f"{TEMPLATES.name}: {len(blocks)} fenced blocks start with "
                             "'# leg_driver.py'; expected 1")
    return blocks[0]


def exec_driver(config_yaml, seg_dir, restart_dir, every: int, budget_s: float = 1e9) -> None:
    """Run the driver block itself, in this process.

    ``sys.argv`` is set to the driver's five arguments (``<config>
    <segment_dir> <restart_dir> <restart_every_steps> <leg_budget_s>``) for
    the call and restored afterwards; the block runs in a fresh namespace, so
    every call is a new process-run of the driver.  Its exceptions propagate.
    """
    code = compile(driver_code(), DRIVER_FILE, "exec")
    argv = sys.argv
    sys.argv = [DRIVER_FILE, str(config_yaml), str(seg_dir), str(restart_dir),
                str(int(every)), repr(float(budget_s))]
    try:
        exec(code, {"__name__": "__main__", "__file__": DRIVER_FILE})
    finally:
        sys.argv = argv


def budget_stop(monkeypatch, n_chunks: int, budget_s: float = 100.0) -> float:
    """Make the driver's budget run out after ``n_chunks`` chunks.

    ``time.time`` called from the driver's own lines reads 0 at its start and
    at its first ``n_chunks`` loop checks, then ``2 * budget_s``; every other
    caller gets the real clock.  Pass the returned ``budget_s`` to
    :func:`exec_driver`.
    """
    import time as _time
    real = _time.time
    calls = {"n": 0}

    def clock() -> float:
        if sys._getframe(1).f_code.co_filename != DRIVER_FILE:
            return real()
        calls["n"] += 1                       # 1: T0; k + 1: the k-th loop check
        return 0.0 if calls["n"] <= n_chunks + 1 else 2.0 * float(budget_s)
    monkeypatch.setattr(_time, "time", clock)
    return float(budget_s)


# ---------------------------------------------------------------------------
# The driver's loop in process
# ---------------------------------------------------------------------------

class Killed(Exception):
    """A simulated kill of the process at a commit point (raised by :func:`run_legs`)."""


class _KillHook:
    """The statistics store's ``_fault`` during :func:`run_legs`: raises
    :class:`Killed` once, at ``point`` of generation ``generation`` of the
    chunk ``chunk`` (inside the chunk's ``run_single_realization`` call only)."""

    def __init__(self, kill: Optional[Tuple[int, int, str]]) -> None:
        self.kill = kill
        self.fired = False
        self.chunk = -1                       # index of the current chunk in the chain
        self.stats = None
        self.store: Optional[str] = None
        self.first_step: Optional[int] = None
        self.in_call = False

    def __call__(self, point: str) -> None:
        if self.kill is None or self.fired or not self.in_call or self.stats is None:
            return
        chunk, generation, kill_point = self.kill
        if point != kill_point or self.chunk != int(chunk):
            return
        # inside the commit of generation N the set's counter still reads N - 1
        n = self.stats.generation + (1 if point in _IN_COMMIT else 0)
        if n == int(generation):
            self.fired = True
            raise Killed(f"{point} of generation {generation} in chunk {chunk}")


def _store_uuid(path: str) -> Optional[str]:
    import zarr
    try:
        return zarr.open_group(path, mode="r").attrs.get("store_uuid")
    except Exception:
        return None


def run_legs(cfg, workdir, *, every: int, cuts: Sequence[int] = (),
             checkpoint_freq: Optional[int] = None,
             kill: Optional[Tuple[int, int, str]] = None,
             resume: str = "numbered") -> Dict[str, object]:
    """The leg driver's loop in process, as a chain of jobs.

    Each job does what one process-run of the driver does, with the same
    library calls in the same order (the mesh and the dataset are loaded
    again for every job); the chunks are ``every`` steps long, the segments,
    the statistics stores (``stats_<first step>.zarr``) and the standalone
    restarts (``part_<first step>.restart.nc``) go to ``workdir/segments``,
    the numbered restarts to ``workdir/restarts``.

    Parameters
    ----------
    cfg : AppConfig
        A forward configuration with ``on_exhausted: stop``, an explicit
        ``numerics.dt`` and ``time.start_date``.
    workdir : path-like
    every : int
        Steps per chunk.
    cuts : sequence of int
        Global steps at which a job ends: the job stops when the chain
        reaches the step (its last chunk is shortened to end there), and the
        next job resumes from the newest numbered restart.
    checkpoint_freq : int, optional
        ``checkpoint_freq`` of every chunk (default: the chunk's length, as
        the template); smaller values put checkpoints inside a chunk.
    kill : (int, int, str), optional
        ``(chunk index, generation, fault point)``: raise once at that point
        (``rows``, ``snapshot``, ``tables``, ``record``: during the commit of
        that generation of the chunk's store; ``restart``: while the
        standalone restart naming it is written; ``retire``: when the
        generation before it is removed); the chunks are counted from 0 over
        the whole chain.  Then a new job resumes.
    resume : str
        How the job after a kill resumes: ``"numbered"`` from the newest
        numbered restart, as the template does (the killed chunk is run
        again and its store and segment, named by its first step, are
        replaced; a fresh start when there is no restart); ``"checkpoint"``
        from the killed chunk's own standalone restart when it exists (the
        killed store and segment are kept and the new ones start at the step
        after the restart), else as ``"numbered"``.

    Returns
    -------
    dict
        ``stores``, ``segments``: paths in leg order (a replaced one appears
        once); ``restarts``: the numbered restarts in step order; ``jobs``:
        one ``{"restart": path or None, "first_step": int}`` per job (the
        restart it started from, None for a fresh start); ``killed``: None,
        or ``{"chunk", "store", "store_uuid", "first_step"}`` of the killed
        chunk, read right after the kill.
    """
    if resume not in ("numbered", "checkpoint"):
        raise ValueError(f"run_legs: resume {resume!r}; valid: numbered, checkpoint")
    if checkpoint_freq is not None and int(checkpoint_freq) <= 0:
        raise ValueError("run_legs: checkpoint_freq must be positive (the chunks resume "
                         "from their checkpoints)")
    if kill is not None and cfg.statistics is None:
        raise ValueError("run_legs: a kill at a commit point needs a statistics section")
    from kelp.statistics import store as sstore

    work = Path(workdir)
    seg_dir, rdir = work / "segments", work / "restarts"
    out: Dict[str, Any] = {"stores": {}, "segments": {}, "restarts": {}, "jobs": [],
                           "killed": None}
    hook = _KillHook(kill)
    original = sstore._fault
    sstore._fault = hook
    try:
        sidecar: Optional[str] = None
        n_jobs = 0
        while True:
            n_jobs += 1
            if n_jobs > 1000:
                raise AssertionError("run_legs: no progress after 1000 jobs")
            try:
                done = _job(cfg, str(seg_dir), str(rdir), int(every), checkpoint_freq,
                            sorted(int(c) for c in cuts), hook, sidecar, out)
            except Killed:
                out["killed"] = {"chunk": hook.chunk, "store": hook.store,
                                 "store_uuid": _store_uuid(hook.store) if hook.store else None,
                                 "first_step": hook.first_step}
                own = os.path.join(str(seg_dir), f"part_{hook.first_step:08d}.restart.nc")
                sidecar = own if (resume == "checkpoint" and os.path.exists(own)) else None
                continue
            sidecar = None
            if done:
                break
    finally:
        sstore._fault = original
    if kill is not None and not hook.fired:
        raise AssertionError(f"run_legs: the kill {kill} never fired")
    return {"stores": [out["stores"][k] for k in sorted(out["stores"])],
            "segments": [out["segments"][k] for k in sorted(out["segments"])],
            "restarts": [out["restarts"][k] for k in sorted(out["restarts"])],
            "jobs": out["jobs"], "killed": out["killed"]}


def _job(cfg, SEG: str, RDIR: str, EVERY: int, checkpoint_freq: Optional[int],
         cuts: List[int], hook: _KillHook, sidecar: Optional[str], out: Dict[str, Any]) -> bool:
    """One process-run of the driver (see :func:`run_legs`); True when the
    chain is complete (all steps, or the forcing exhausted)."""
    import inspect
    import warnings

    from kelp.core.mesh import apply_grid_hash_cell_rule, set_exact_nearest, set_grid_hash_cell
    from kelp.core.release import (release_clock_origin, release_date_offsets,
                                   resolve_max_age_steps)
    from kelp.readers import (_open_run_dataset, _prepare_dataset, _record_time_mode,
                              _time_metadata, _time_option_kwargs, default_time_averaging,
                              extract_time_info, get_reader, time_axis_epoch)
    from kelp.statistics import build_statistics_set
    from kelp.statistics.config import added_read_vars
    from kelp.tracking import (_resolve_particle_offset, _resolve_start_date,
                               _shared_fields_tag, _shift_to_midpoints, _validate_restart_frame,
                               _validate_restart_max_age, _validate_restart_uv_vertical,
                               run_single_realization)
    from kelp.writers import TrajectoryWriter, load_restart, write_restart_file

    os.makedirs(SEG, exist_ok=True)
    os.makedirs(RDIR, exist_ok=True)
    reader = get_reader(cfg.mesh.type)
    _time_option_kwargs(cfg)
    poff = _resolve_particle_offset(cfg)
    mesh = (reader.load_mesh(cfg.mesh, mode_cfg=cfg.mode)
            if "mode_cfg" in inspect.signature(reader.load_mesh).parameters
            else reader.load_mesh(cfg.mesh))
    set_exact_nearest(mesh, bool(cfg.mesh.exact_nearest))
    if cfg.mesh.grid_hash_cell_size is not None:
        set_grid_hash_cell(mesh, cfg.mesh.grid_hash_cell_size)
        cell_rule = "explicit"
    else:
        cell_rule = apply_grid_hash_cell_rule(mesh, cfg.mesh.grid_hash_cell_rule)["rule"]
    d = cfg.numerics.diffusion
    ds = _open_run_dataset(reader, mesh, cfg)
    _prepare_dataset(reader, mesh, ds, cfg.mode)
    user_sv = list(cfg.mode.sample_vars or [])
    b = cfg.numerics.beaching
    read_sv = user_sv + ([b.dry_mask_var] if b.enabled and b.dry_mask_var
                         and b.dry_mask_var not in user_sv else []) + added_read_vars(cfg)
    n_time_total = ds.sizes["time"]
    ft, file_dt = extract_time_info(ds)
    tavg = (_record_time_mode(cfg) or cfg.data.time_averaging
            or default_time_averaging(cfg.mesh.type))
    ft = (_shift_to_midpoints(ft) if tavg == "mean" and ft is not None and len(ft) > 1 else ft)
    shared = None
    if cfg.numerics.shared_fields_dir:
        from kelp.core.shared_fields import SharedFieldCache
        try:
            shared = SharedFieldCache(cfg.numerics.shared_fields_dir, _shared_fields_tag(cfg))
        except Exception as exc:
            warnings.warn(f"shared_fields disabled: {exc!r}", RuntimeWarning)
    dt = float(cfg.numerics.dt)
    start_idx, t_start = _resolve_start_date(ds, cfg.time.start_date, ft,
                                             cfg.numerics.temporal_interp)
    nmax = resolve_max_age_steps(cfg.time.max_age_days, dt)
    assert cfg.mode.time_dir == 1.0, "run_legs is forward-only, as the driver"
    assert cfg.time.on_exhausted == "stop", "run_legs does not resume cycled forcing"

    def resume_point(gstep):
        sim_t = t_start + gstep * dt
        if not cfg.numerics.temporal_interp:
            return start_idx + int(gstep), sim_t
        return int(np.searchsorted(ft, sim_t, side="right") - 1), sim_t

    weights = None
    if cfg.statistics is not None and cfg.statistics.weights is not None:   # the fifth seed column, on every leg
        from kelp.core.release import read_seed_weights
        weights = np.tile(read_seed_weights(cfg.data.inicloud), cfg.time.n_pulses)
    pairs = None
    if cfg.statistics is not None and cfg.statistics.pairs is not None:     # the sixth seed column, on every leg
        from kelp.core.release import read_seed_pairs
        pairs = np.tile(read_seed_pairs(cfg.data.inicloud), cfg.time.n_pulses)
    files = glob.glob(os.path.join(RDIR, "restart_step*.nc"))
    started = sidecar if sidecar is not None else (
        max(files, key=lambda f: int(re.search(r"step(\d+)", os.path.basename(f)).group(1)))
        if files else None)
    if started is not None:                   # RESUME
        r = load_restart(started)
        _validate_restart_frame(r["rotation_angles"], mesh)
        _validate_restart_uv_vertical(r["uv_vertical"], cfg.mode)
        _validate_restart_max_age(r["max_age_steps"], nmax)
        if (r["particle_offset"] or 0) != poff:
            raise ValueError(f"restart keyed with particle_offset {r['particle_offset']}, "
                             f"config gives {poff}")
        state, gstep, wet = r["state"], r["step_i"] + 1, r["wet_streak"]
        st_restart = r["statistics"]
    else:                                     # FRESH START
        from kelp.core.release import build_release_state, read_seeds_with_release
        from kelp.tracking import _maybe_rotate_seeds
        lon, lat, z, rel = read_seeds_with_release(cfg.data.inicloud)
        offs = None if not cfg.time.release_dates else release_date_offsets(
            cfg.time.release_dates,
            t_g0=release_clock_origin(temporal_interp=cfg.numerics.temporal_interp,
                                      sim_time_start=t_start, start_idx=start_idx,
                                      file_times=ft, n_time_total=n_time_total, dt=dt),
            epoch=time_axis_epoch(ds), dt=dt, direction=1, n_steps=cfg.time.n_steps)
        state = build_release_state(lon, lat, z, rel, n_pulses=cfg.time.n_pulses,
                                    pulse_interval=cfg.time.pulse_interval, dt=dt,
                                    start_step_i=0, release_offsets=offs)
        state, gstep, wet = _maybe_rotate_seeds(state, mesh), 0, None
        if cfg.mode.track_failure_reason:
            state = state.replace(failure_reason=np.zeros(state.n_particles, dtype=np.int8))
        st_restart = None
    out["jobs"].append({"restart": started, "first_step": int(gstep)})
    n_steps = int(cfg.time.n_steps)
    stop_at = min([c for c in cuts if c > gstep] + [n_steps])
    angles = mesh.rotation_angles
    while gstep < stop_at:
        chunk = min(EVERY, stop_at - gstep)
        seg = os.path.join(SEG, f"part_{gstep:08d}.zarr")
        fidx, sim_t = resume_point(gstep)
        meta = {"integrator": cfg.numerics.integrator, "dt": dt,
                "mode_3d": int(bool(cfg.mode.Fdrift3D)),
                **_time_metadata(cfg, tavg),
                "exact_nearest": int(bool(cfg.mesh.exact_nearest)),
                "grid_hash_cell": float(mesh._gh_cell_size), "grid_hash_cell_rule": cell_rule,
                **({"n_pulses": int(cfg.time.n_pulses)} if cfg.time.n_pulses > 1 else {}),
                **({"max_age_days": float(cfg.time.max_age_days)}
                   if cfg.time.max_age_days is not None else {}),
                **({"release_dates": ",".join(cfg.time.release_dates)}
                   if cfg.time.release_dates else {}),
                **({"diffusion_enabled": 1, "diffusion_seed": int(d.seed)} if d.enabled else {}),
                **({"beaching_enabled": 1, "beaching_criteria": ",".join(b.criteria),
                    "beaching_resuspension": b.resuspension,
                    "beaching_seed": int(b.seed if b.seed is not None else d.seed)}
                   if b.enabled else {}),
                **({"rotation_angles": list(angles)} if angles else {})}
        stats = rpath = None
        if cfg.statistics is not None:
            stats = build_statistics_set(
                cfg, mesh, ds, n_particles=state.n_particles, particle_offset=poff,
                planned_steps=cfg.time.n_steps, start_step_i=gstep,
                output_path=os.path.join(SEG, f"stats_{gstep:08d}.zarr"), restart=st_restart,
                particle_weights=weights, particle_pairs=pairs)
            stats.preflight(state=state, mesh=mesh, mode=cfg.mode, numerics=cfg.numerics, ds=ds,
                            sim_time_start=sim_t, start_time_idx=fidx, file_times=ft,
                            n_time_total=n_time_total, on_exhausted=cfg.time.on_exhausted,
                            temporal_interp=cfg.numerics.temporal_interp, dt=dt, direction=1,
                            start_step_i=gstep, n_steps=chunk, particle_offset=poff,
                            realization_id=0)
            rpath = os.path.join(SEG, f"part_{gstep:08d}.restart.nc")
            if os.path.exists(rpath):
                os.remove(rpath)
            meta.update(stats.trajectory_attrs(poff, state.n_particles))
        n_out = (state.n_particles if stats is None
                 else stats.n_trajectories(poff, state.n_particles))
        hook.chunk += 1
        hook.stats, hook.first_step = stats, int(gstep)
        hook.store = None if stats is None else stats.store_path
        if stats is not None:
            out["stores"][int(gstep)] = stats.store_path
        w = None
        if n_out is not None:
            w = TrajectoryWriter(seg, n_out, metadata=meta)
            w.open()
            out["segments"][int(gstep)] = seg
        try:
            hook.in_call = True
            run_single_realization(
                mesh, ds, reader, state, cfg.mode, cfg.numerics, start_time_idx=fidx,
                n_steps=chunk, n_time_total=n_time_total, on_exhausted=cfg.time.on_exhausted,
                verbose=False, writer=w, shared_cache=shared,
                checkpoint_freq=chunk if checkpoint_freq is None else int(checkpoint_freq),
                temporal_interp=cfg.numerics.temporal_interp, file_times=ft, file_dt=file_dt,
                sim_time_start=sim_t, start_step_i=gstep, start_wet_streak=wet,
                sample_vars=read_sv, sample_interp=cfg.numerics.sample_interp,
                output_sample_vars=user_sv, particle_offset=poff, stats=stats,
                restart_path=rpath, max_age_steps=nmax)
        finally:
            hook.in_call = False
            if w is not None:
                w.close()
        try:
            rr = load_restart(rpath or seg)
        except (ValueError, FileNotFoundError):
            return True                       # the forcing ended before this chunk
        state, wet = rr["state"], rr["wet_streak"]
        rfile = os.path.join(RDIR, f"restart_step{rr['step_i']:08d}.nc")
        write_restart_file(rfile + ".tmp", state, rr["step_i"], rr["file_idx"], wet_streak=wet,
                           rotation_angles=angles, release_step=state.release_step,
                           particle_offset=poff, uv_vertical=cfg.mode.uv_vertical,
                           statistics=rr["statistics"], max_age_steps=nmax)
        os.replace(rfile + ".tmp", rfile)
        out["restarts"][int(rr["step_i"])] = rfile
        st_restart = rr["statistics"]
        exhausted = rr["step_i"] + 1 < gstep + chunk
        gstep = rr["step_i"] + 1
        if exhausted:
            return True
    return gstep >= n_steps
