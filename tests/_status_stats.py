"""Shared helpers of the tests of the statistics items next to module statuses.

The statuses SURFACED (6), SETTLED (7) and RETIRED (8) exist only in a run
whose modules declare them; nothing in this version of KELP sets one, so the
tests put them in place by hand.  This module holds:

* :data:`GRID` — the lon-lat grid of the 2-D case (3 to 7 degrees at 0.5);
* :data:`SURFACED_ONLY`, :data:`RETIRED_ONLY`, :data:`ALL_THREE` — ``modules``
  sections of the test module ``tests._module_probe.Outcomes`` that declare
  SURFACED; RETIRED; and SURFACED, SETTLED and RETIRED;
* :func:`hand` — a statistics set begun by hand, with a ``modules`` section
  (so the set's ``declared`` codes are those of the section), in 2-D or 3-D,
  with or without failure reasons;
* :func:`drive_steps` — the steps of such a set, each given by its post-hook
  positions, statuses and (optionally) depths and reasons.

The ``Outcomes`` module must be registered in the caller's registry sandbox
(``monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})`` then
``registry.register_module(Outcomes)``); :func:`hand` registers it when it is
missing, as ``tests._module_probe.outcomes_resolved`` does.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from kelp.core.particles import ParticleStatus

#: The lon-lat grid ``g`` of the 2-D case: 8 x 8 cells of 0.5 degrees.
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
#: Modules that declare SURFACED (6): the surface outcome ``to_surfaced``.
SURFACED_ONLY = {"outcomes": {"surface": "to_surfaced"}}
#: Modules that declare RETIRED (8): the surface outcome ``to_retired``.
RETIRED_ONLY = {"outcomes": {"surface": "to_retired"}}
#: Modules that declare SURFACED (6), SETTLED (7) and RETIRED (8).
ALL_THREE = {"outcomes": {"surface": "to_surfaced", "bottom": "to_settled",
                          "proposals": [["retired", "surface_hit"]]}}

_ALIVE = int(ParticleStatus.ALIVE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)


def _register_outcomes(modules: Optional[Mapping[str, Any]]) -> None:
    """Register ``Outcomes`` when the section names it and no module of its
    name is registered (inside the caller's registry sandbox)."""
    if not modules:
        return
    from kelp.engine import registry
    from tests._module_probe import Outcomes
    if Outcomes.name in modules and Outcomes.name not in registry._RUNTIME_MODULES:
        registry.register_module(Outcomes)


def hand(tmp_path, section, lon, lat, release, *, modules=None, max_age_steps=None,
         three_d=False, z=None, track_reason=False, n_steps: int = 10, direction: int = 1,
         dt: float = 3600.0, **kw: Any):
    """A statistics set begun by hand with a ``modules`` section.

    As ``tests._stats_synth.hand_set`` (the state at ``(lon, lat)``,
    ``NOT_RELEASED`` where the release step is > 0, else ``ALIVE``; Euler,
    temporal interpolation, step ``dt``; ``begin`` without a preflight at
    global step 0 with the record clock origin 0.0), with the configuration's
    ``modules`` section set to ``modules`` (``stats_for(..., modules=...)``),
    so the set's ``declared`` codes are those of the section.

    Parameters
    ----------
    tmp_path : path-like
        The configuration directory of ``section``.
    section : dict or StatisticsConfig
        The ``statistics:`` section.
    lon, lat : array_like
        Initial positions (degrees).
    release : array_like of int
        Release step per particle.
    modules : dict, optional
        The ``modules`` section (e.g. :data:`SURFACED_ONLY`); None: none.
    max_age_steps : int, optional
        ``time.max_age_days = max_age_steps * dt / 86400`` (merged into a
        ``time=`` section of ``kw``), and ``begin`` gets it.
    three_d : bool
        The case is ``tests._stats_synth.case_3d`` (``mode.Fdrift3D`` true,
        so the items that need 3-D run: ``horizon_crossings``, ``sums`` of
        ``z`` or ``delta_z``) in place of ``case_2d``.
    z : array_like, optional
        Initial depths (m, positive down) of a 3-D case (default 10 m for
        every particle); ignored in 2-D (depth 0).
    track_reason : bool
        The configuration's ``mode.track_failure_reason`` is true and the
        initial state carries ``failure_reason`` (int8 zeros), so the set
        tracks reasons (the ``reason`` dimension of ``failures``, the end
        record's ``end_reason``).
    n_steps, direction : int
        Planned steps and time direction of ``begin``.
    dt : float
        Step length (s).
    **kw
        Keywords of ``build_statistics_set`` (through ``stats_for``), and
        ``data=`` / ``time=`` sections.

    Returns
    -------
    (StatisticsSet, ParticleState)
        The set and the initial state.
    """
    from kelp.core.config import NumericsConfig, TimeConfig
    from kelp.core.particles import make_state
    from tests import _stats_synth as synth

    _register_outcomes(modules)
    case = synth.case_3d(n_time=4) if three_d else synth.case_2d(n_time=4)
    if track_reason:
        case = dataclasses.replace(
            case, mode=dataclasses.replace(case.mode, track_failure_reason=True))
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    if three_d:
        depth = (np.full(lon.shape, 10.0) if z is None
                 else np.broadcast_to(np.asarray(z, dtype=np.float64), lon.shape).copy())
        init = make_state(lon, lat, depth)
    else:
        init = make_state(lon, lat)
    rs = np.asarray(release, dtype=np.int32)
    init = init.replace(release_step=rs, status=np.where(
        rs > 0, _NOT_RELEASED, _ALIVE).astype(init.status.dtype))
    if track_reason:
        init = init.replace(failure_reason=np.zeros(init.n_particles, dtype=np.int8))
    numerics = NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True)
    begin_kw: Dict[str, Any] = {}
    if max_age_steps is not None:
        days = int(max_age_steps) * float(dt) / 86400.0
        kw["time"] = (dataclasses.replace(kw["time"], max_age_days=days)
                      if kw.get("time") is not None else TimeConfig(max_age_days=days))
        begin_kw["max_age_steps"] = int(max_age_steps)
    if modules is not None:
        kw["modules"] = modules
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics, **kw)
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(dt), direction=direction, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0, **begin_kw)
    return stats, init


def drive_steps(stats, init, steps: Sequence[Mapping[str, Any]], *, start_step: int = 0) -> None:
    """Drive ``stats.update`` along ``steps``, as ``tests._stats_tracks.drive``
    with a depth and a reason per step.

    Parameters
    ----------
    stats : StatisticsSet
        A begun set (:func:`hand`).
    init : ParticleState
        The state before step ``start_step``.
    steps : sequence of dict
        One dict per step, ``{"lon", "lat", "status"}`` and optionally
        ``"z"`` (depths, m) and ``"reason"`` (``failure_reason`` codes, int8;
        needs a state with reasons, ``hand(..., track_reason=True)``): the
        post-hook state of the step.  The pre-step state of step ``g`` is the
        post-hook state of step ``g - 1`` (``init`` at the first) with
        ``NOT_RELEASED`` turned to ``ALIVE`` where ``g >= release_step``.
    start_step : int
        Global step index of ``steps[0]``.
    """
    cur = init
    for k, step in enumerate(steps):
        g = int(start_step) + k
        prev = cur
        not_rel = prev.status == _NOT_RELEASED
        if not_rel.any():
            r = (prev.release_step if prev.release_step is not None
                 else np.zeros(prev.n_particles, dtype=np.int32))
            act = not_rel & (g >= r)
            if act.any():
                prev = prev.replace(
                    status=np.where(act, _ALIVE, prev.status).astype(prev.status.dtype))
        new: Dict[str, Any] = {
            "lon": np.asarray(step["lon"], dtype=np.float64),
            "lat": np.asarray(step["lat"], dtype=np.float64),
            "status": np.asarray(step["status"], dtype=prev.status.dtype),
        }
        if step.get("z") is not None:
            new["z"] = np.asarray(step["z"], dtype=np.float64)
        if step.get("reason") is not None:
            if prev.failure_reason is None:
                raise ValueError("drive_steps: a step gives 'reason' but the state has no "
                                 "failure_reason; valid: hand(..., track_reason=True)")
            new["failure_reason"] = np.asarray(step["reason"], dtype=np.int8)
        state = prev.replace(**new)
        stats.update(prev, state, g)
        cur = state
