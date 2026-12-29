"""Sea ice on meshes with velocities on the cell sides (``mesh.sides``).

The ice speeds of a record are the speeds normal to the cell sides, as the ocean's are, and
the same scheme interpolates them
(:func:`~kelp.numerics.side_velocity.interp_side_velocity_3d`); the concentration and the
thickness are those of the cell that contains the particle.  That cell also decides whether
there is an ice velocity: its concentration reaches the floor and its four side speeds are
numbers.  Its neighbours are not asked, so the ice moves up to the outer side of the last cell
with ice; a closed side has the speed 0, so it moves along a coast and not across.  Between two
records the speeds are blended where the cell has ice in both, and then both must have numbers;
where it has ice in one of them alone, the speeds of that record hold.

:func:`side_ice` gives the ice at every particle.  The locks of the state
(:func:`side_lock_stage`) and of the field (:func:`kelp.engine.velocity_terms.stage_field_lock`),
the step of pure ice (:func:`side_ice_step`) and the inputs of the end of a step
(:func:`side_ice_inputs`) are built on it; the functions of :mod:`~kelp.numerics.ice_drift` and
:mod:`kelp.engine.primary_ice` for ice on the nodes call them where ``mesh.sides`` is set.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..core.io import LazyLerpField, VelocityField
from ..core.mesh import build_boundary_info
from ..core.particles import ParticleStatus
from . import integrators as _ig
from .ice_drift import (
    _STAGE_C,
    VOLUME_CONC_FLOOR,
    IceStreamRecords,
    LockTerms,
    _conc_of,
    _field_lock_select,
    _stream_bracket,
    lock_stage_time,
)
from .side_velocity import interp_side_velocity_3d, locate_cells


class SideIce(NamedTuple):
    """The ice at every particle, arrays of length ``P``; a value is 0 where its flag is False.

    Attributes
    ----------
    cell : int32
        The cell that contains the particle; 0 where ``found`` is False.
    u, v : float64
        The ice velocity to the east and north (m/s) times ``time_dir``; flag ``uv_ok``.
    found : bool
        A cell contains the particle and the records cover the time.
    uv_ok : bool
        The cell has an ice velocity.
    conc, conc_ok : float64, bool
        The concentration of the cell as a fraction; False on land.
    thick, thick_ok : float64, bool
        The thickness of the ice (m); False on land and without a thickness in the records.
    """
    cell: np.ndarray
    u: np.ndarray
    v: np.ndarray
    found: np.ndarray
    uv_ok: np.ndarray
    conc: np.ndarray
    conc_ok: np.ndarray
    thick: np.ndarray
    thick_ok: np.ndarray


def side_ice(mesh, records: IceStreamRecords, s: float, time_dir: float, lon, lat,
             mask, *, hint=None) -> SideIce:
    """The ice of the cell that contains each particle, at the time ``s`` of the records.

    The velocity is formed on each of the two records around ``s`` and then blended: the scheme
    is linear in the speeds, so this is the velocity of the blended record.  A record in which the
    cell has no ice (its concentration is below the floor) has no part in it: what stands there as
    a speed is no speed of ice.

    Parameters
    ----------
    mesh : Mesh
        A mesh with ``sides``.
    records : IceStreamRecords
        ``u`` one speed per side ``(R, S)``, ``conc`` and ``thick`` one value per cell
        ``(R, E)``, NaN where the model has none; ``v`` is not read.  A concentration without
        a number counts as 0 in the water, a thickness stays unknown.
    s : float
        The time, on the clock of ``records.times`` (s).
    time_dir : float
        ``+1`` forward, ``-1`` backward in time (the sign of the velocity).
    lon, lat : ndarray (P,)
        Positions (deg, tracking frame).
    mask : ndarray of bool or uint8 (P,)
        The particles to evaluate; ``found`` is False for the others.
    hint : ndarray of int (P,) or None
        A cell near each position, from which the search starts
        (:func:`~kelp.numerics.side_velocity.locate_cells`).
    """
    ia, ib, a = _stream_bracket(float(s), records.times, float(records.band))
    weights = ((ia, 1.0),) if ia == ib else ((ia, 1.0 - a), (ib, a))
    cell, inside, nearest = locate_cells(mesh, lon, lat, hint)
    found = np.asarray(mask, dtype=bool) & inside & (ia >= 0)
    cell = np.where(found, cell, 0).astype(np.int32)

    u, v, part = np.zeros(len(cell)), np.zeros(len(cell)), np.zeros(len(cell))
    none = np.empty(0)
    for k, weight in weights:
        field = VelocityField(u=records.u[k], v=none, eta=none, w=None, uv_layout="side")
        du, dv, _w, _ok = interp_side_velocity_3d(lon, lat, lon, found, mesh, field, nearest,
                                                  float(time_dir), elems=cell)
        iced = records.conc[k][cell] * records.scale >= records.floor
        u += np.where(iced, weight * du, 0.0)
        v += np.where(iced, weight * dv, 0.0)
        part += np.where(iced, weight, 0.0)
    alone = (part > 0.0) & (part < 1.0) & (len(weights) == 2)
    for one in (u, v):
        np.divide(one, part, out=one, where=alone)
    wet = found & (mesh.sides.cell_levels[cell] > 0)

    def of_the_cell(values, missing=np.nan):
        def record(k):
            at = values[k][cell]
            return np.where(np.isnan(at), missing, at)
        x = record(ia)
        if ia != ib:
            x = x + a * (record(ib) - x)
        ok = wet & np.isfinite(x)
        return np.where(ok, x, 0.0), ok
    conc, conc_ok = of_the_cell(records.conc, missing=0.0)      # water without a number: no ice
    conc *= records.scale
    uv_ok = conc_ok & (part > 0.0) & (conc >= records.floor) & np.isfinite(u) & np.isfinite(v)
    if records.thick is None:
        thick, thick_ok = np.zeros(len(cell)), np.zeros(len(cell), dtype=bool)
    else:
        thick, thick_ok = of_the_cell(records.thick)
        if records.thick_is_volume:
            thick_ok &= of_the_cell(records.conc)[1]
            thick = np.where(thick_ok, thick / np.maximum(conc, VOLUME_CONC_FLOOR), 0.0)
    return SideIce(cell, np.where(uv_ok, u, 0.0), np.where(uv_ok, v, 0.0), found, uv_ok, conc,
                   conc_ok, thick, thick_ok)


def side_lock_stage(lock: LockTerms, mesh, s: float, time_dir: float, lon, lat, U, V, ok, mask,
                    *, am: np.ndarray):
    """:func:`kelp.numerics.ice_drift.lock_stage` on a mesh with ``sides``: the same arguments
    (whole arrays), the same choices, the ice of :func:`side_ice`.  A stage on land has the speed
    0, as the water has there, and is no stage without ice (``am``)."""
    on = np.asarray(mask, dtype=bool) & (lock.alpha != 0.0)
    ice = side_ice(mesh, lock.records, s, time_dir, lon, lat, on, hint=lock.hint)
    wet = ice.found & (mesh.sides.cell_levels[ice.cell] > 0)
    am[(lock.alpha == 1.0) & wet & ~ice.uv_ok] = 1
    return _field_lock_select(np.where(on, lock.alpha, 0.0), ice.u, ice.v,
                              ice.found.astype(np.uint8),
                              np.ascontiguousarray(U, dtype=np.float64),
                              np.ascontiguousarray(V, dtype=np.float64),
                              np.ascontiguousarray(ok))


def side_step_records(ice, vel, vel_next, dt_to_next, dt: float,
                      time_dir: float) -> IceStreamRecords:
    """The fields of one step of pure ice as records, the step starting at the time 0.

    Two fields stand at 0 and ``time_dir * dt_to_next``, in rising order.  One field holds at
    every time: ``vel`` without a next one, in discrete mode (``ice.discrete``) the field at
    the end of the step.

    Parameters
    ----------
    ice : IceStepArgs
        Names the concentration and the thickness among the scalars of the fields.
    vel, vel_next, dt_to_next, dt, time_dir
        As for the step functions.  Without ``vel_next`` the records are for the start of the step alone.
    """
    if ice.discrete and vel_next is not None:
        fields = [(0.0, vel_next)]
    elif isinstance(vel, LazyLerpField) and not ice.discrete:
        # a step that starts between two records: the records themselves, the blend of their speeds is that
        # of no ice where the cell has ice in one of them alone
        ahead = vel.alpha if time_dir < 0 else 1.0 - vel.alpha
        gap = float(dt_to_next) / ahead if vel_next is not None else 1.0e3 * max(abs(float(dt)), 1.0)
        fields = [(-vel.alpha * gap, vel.vel_a), ((1.0 - vel.alpha) * gap, vel.vel_b)]
    elif vel_next is None:
        fields = [(0.0, vel)]
    else:
        fields = sorted([(0.0, vel), (float(time_dir) * float(dt_to_next), vel_next)],
                        key=lambda f: f[0])

    def stack(arrays):
        return np.stack([np.asarray(x, dtype=np.float64) for x in arrays])
    thick = None
    if ice.thick_name is not None:
        thick = stack(_conc_of(f, ice.thick_name, "thickness") for _t, f in fields)
    return IceStreamRecords(
        times=np.array([t for t, _f in fields]), u=stack(f.u for _t, f in fields),
        v=stack(f.v for _t, f in fields),
        conc=stack(_conc_of(f, ice.conc_name) for _t, f in fields), thick=thick,
        thick_is_volume=ice.thick_is_volume, scale=ice.scale, floor=ice.floor,
        # the band of the auxiliary streams (kelp.engine.streams.stream_band)
        band=np.inf if len(fields) == 1 else 1e-5 * max(abs(float(dt)), 1.0))


def side_ice_step(state, vel, vel_next, dt_to_next, mesh, dt: float, time_dir: float, ice,
                  order: int):
    """:func:`kelp.numerics.ice_drift.ice_step_2d` on a mesh with ``sides``: the unfused 2-D step
    with every particle locked to the ice of the run's own fields.  The arguments are checked
    there; the scratch of ``ice`` is filled as there."""
    P, alive = state.n_particles, state.alive_mask
    lock = LockTerms(
        alpha=np.ones(P), kh_scale=None, all_masked=ice.all_masked, time_dir=float(time_dir),
        hint=state.elem,
        records=side_step_records(ice, vel, vel_next, dt_to_next, dt, time_dir))
    am = np.zeros(P, dtype=np.uint8)

    def stage(k, lon, lat, z, U, V, ok, mask):
        s = lock_stage_time(0.0, dt, time_dir, _STAGE_C[order], k)
        return side_lock_stage(lock, mesh, s, time_dir, lon, lat, U, V, ok, mask, am=am)

    def hold(lon_new, lat_new, z_new, any_failed):
        held = (am != 0) & alive & ~np.asarray(any_failed, dtype=bool)
        ice.all_masked[:] = held
        return held

    start = side_ice(mesh, side_step_records(ice, vel, None, None, dt, time_dir), 0.0, time_dir,
                     state.lon, state.lat, alive, hint=state.elem)
    ice.conc0[:], ice.conc0_ok[:] = start.conc, start.conc_ok
    if ice.thick_name is not None:
        ice.thick0[:], ice.thick0_ok[:] = start.thick, start.thick_ok
    step = {1: _ig._euler_step_unfused, 2: _ig._rk2_step_unfused, 4: _ig._rk4_step_unfused}[order]
    # the velocity the step itself reads from ``vel`` is replaced at every stage
    out = step(state, vel, mesh, dt, time_dir, 0, False, uv_interp="side", stage_hook=stage,
               final_hook=hold)
    ice.outside[:] = alive & (out.status == ParticleStatus.OUTSIDE)
    return out


def side_ice_inputs(mesh, records: IceStreamRecords, s: float, time_dir: float, lon, lat,
                    mask) -> dict:
    """The ice inputs of the ``post_step`` kernels at the end of a step, on a mesh with
    ``sides``: :func:`side_ice` at the time ``s``.

    Returns
    -------
    dict
        ``ice_conc``, ``ice_conc_ok``, ``ice_speed`` (0 without an ice velocity), ``coastal``
        (the flag of the cell), ``ice_end_all_masked`` (the cell has no ice velocity) and, with
        a thickness in the records, ``ice_thick``, ``ice_thick_ok``: float64 arrays of length
        ``P``, 0 outside ``mask``.
    """
    build_boundary_info(mesh)
    ice = side_ice(mesh, records, s, time_dir, lon, lat, mask)
    out = {"ice_conc": ice.conc, "ice_conc_ok": ice.conc_ok, "ice_speed": np.hypot(ice.u, ice.v),
           "coastal": ice.found & mesh._elem_is_coastal[ice.cell],
           "ice_end_all_masked": ice.found & ~ice.uv_ok}
    if records.thick is not None:
        out["ice_thick"], out["ice_thick_ok"] = ice.thick, ice.thick_ok
    return {name: x.astype(np.float64) for name, x in out.items()}


__all__ = ["SideIce", "side_ice", "side_ice_inputs", "side_ice_step", "side_lock_stage",
           "side_step_records"]
