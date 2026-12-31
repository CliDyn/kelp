"""The base of an ice shelf as the upper limit of the particles of a 3-D run.

The limit of a particle is the top of the element it is in
(:class:`kelp.numerics.ceiling.Ceiling`).  The step functions know nothing of
it.  The step loop asks :func:`keep_below` directly after them, on a mesh with
ice-shelf cavities only:

- **The face of the ice is a wall** for a particle that came from open water into
  an element where it lies above the top.  Under the ice the face of a step of
  the base is one too where the step is higher than the first wet layer of the
  element behind it.  The particle keeps the part of its way along the wall
  (:func:`kelp.engine.coast.along_the_ice`); where that leads into the ice, off
  the mesh or over land it goes back to where the step began.  So does a
  floating (``SURFACED``) particle that came under ice.
- **Any other step under the ice is followed**: the particle is put on the base.
  So is one that rose into the base within its element.  It stays ``ALIVE``.

A horizontal random walk is no part of that step: its kick is made afterwards, from
where the rule has left the particle, and :func:`refuse_kicks` takes it back as a
whole where it ends above the top.

Only the two ends of the step are compared, and both elements are found from the
positions: nothing is carried from step to step.  Icebergs are held before that
(:func:`kelp.engine.coast.hold_at_coast`); a run with icebergs has no random walk.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..core.mesh import find_nearest_nodes
from ..core.particles import (IMMOBILE_STATUSES, MOBILE_STATUSES, ParticleState, ParticleStatus,
                              StatusReason, in_set)
from ..numerics.ceiling import Ceiling, tops_at
from ..numerics.integrators import _restore_locked_kick
from .bed import BedRule
from .coast import SLID, along_the_ice, water_neighbors

#: what :func:`keep_below` did with a particle: a wall of ice was in its way, put on the base
WALL, BASE = 1, 2

#: the particles in the water, also those at rest
_IN_WATER = MOBILE_STATUSES + IMMOBILE_STATUSES


def place_released(state: ParticleState, mask: np.ndarray, mesh, ceiling: Ceiling
                   ) -> Tuple[ParticleState, int, np.ndarray]:
    """Put the particles of ``mask`` that lie above the top of their element on it.

    Where ``mode.max_levels`` keeps no wet layer below the ice there is no water in the run:
    a particle there becomes ``OUTSIDE`` (``OUT_OF_BOUNDS``).

    Parameters
    ----------
    state : ParticleState
        At the start of a step, before the modules set the released particles up.
    mask : bool (P,)
        The particles released now.
    mesh : Mesh
    ceiling : Ceiling
        Of ``mesh``.

    Returns
    -------
    state : ParticleState
        ``state`` itself when nothing changes.
    n : int
        How many were put on the base.
    tops : float64 (P,)
        The top of the water (m) at the particles of ``mask``, 0.0 elsewhere.
    """
    nearest = np.full(state.n_particles, -1, dtype=np.int32)    # a released one has none yet
    nearest[mask] = find_nearest_nodes(mesh, state.lon[mask], state.lat[mask])
    tops, _elem = tops_at(mesh, ceiling, state.lon, state.lat, nearest, mask)
    dry = np.isinf(tops)
    low = (state.z < tops) & ~dry
    if dry.any():
        status = np.where(dry, ParticleStatus.OUTSIDE, state.status).astype(state.status.dtype)
        reason = state.failure_reason
        if reason is not None:
            reason = np.where(dry, StatusReason.OUT_OF_BOUNDS, reason).astype(reason.dtype)
        state = state.replace(status=status, failure_reason=reason)
    if low.any():
        state = state.replace(z=np.where(low, tops, state.z))
    return state, int(np.count_nonzero(low)), tops


def _in_the_ice(state: ParticleState, i: np.ndarray, tops: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Of the particles ``i``, which float (no icebergs) and which are ``ALIVE`` above ``tops``."""
    status = state.status[i]
    floats = status == ParticleStatus.SURFACED
    if state.failure_reason is not None:
        floats &= state.failure_reason[i] != StatusReason.ICEBERG
    return floats, (status == ParticleStatus.ALIVE) & (tops[i] > state.z[i])


def keep_below(before: ParticleState, state: ParticleState, mesh, ceiling: Ceiling, bed: BedRule
               ) -> Tuple[ParticleState, np.ndarray, np.ndarray]:
    """The rule of the module text for one step.

    A particle at the wall gets the place that its way along the wall leads to, or that of the
    start of the step, with its nearest node and element; an ``ALIVE`` one keeps its new depth as
    far as the water column there goes.  A way that leads to a place where the bed lies above the
    particle is not made.

    Parameters
    ----------
    before, state : ParticleState
        The state before the step function and after it (and after the rules of the coast), without
        a kick of the random walk.
    mesh : Mesh
    ceiling : Ceiling
        Of ``mesh``.
    bed : BedRule
        That of the step function, which has kept the particles above the bed.  Its ``end_elem``
        holds the elements of ``state`` (-1: searched) and gets those of the new places.

    Returns
    -------
    state : ParticleState
        ``state`` itself when no particle is changed; otherwise with new arrays.
    tops : float64 (P,)
        The top of the water (m) where each ``ALIVE``, ``SURFACED``, ``SETTLED`` and
        ``BEACHED`` particle now is; 0.0 in the open sea and for every other particle.
    what : int8 (P,)
        :data:`WALL`, :data:`BASE` or 0.
    """
    tops, elem = tops_at(mesh, ceiling, state.lon, state.lat, state.nearest_node,
                         in_set(state.status, _IN_WATER), elem=bed.end_elem)
    what = np.zeros(state.n_particles, dtype=np.int8)
    i = np.flatnonzero(tops > 0.0)
    floats, in_ice = _in_the_ice(state, i, tops)
    if not (floats.any() or in_ice.any()):
        return state, tops, what
    what[i[in_ice]] = BASE

    # the element before the step
    k = i[floats | in_ice]
    lon0, lat0 = before.lon[k], before.lat[k]
    node0 = find_nearest_nodes(mesh, lon0, lat0)
    top0, elem0 = tops_at(mesh, ceiling, lon0, lat0, node0, np.ones(k.size, dtype=bool))
    bed0 = bed.beds_of(lon0, lat0, node0, elem0)
    floating = state.status[k] == ParticleStatus.SURFACED
    # how deep the particle came to the wall: within its own element the base and the bed have held it
    depth = np.where(floating, 0.0, np.maximum(np.minimum(state.z[k], bed0), top0))
    high = tops[k] - depth              # the height of the ice in its way
    wall = floating | ((elem0 != elem[k]) & (high > 0.0)
                       & ((top0 == 0.0) | (high > ceiling.layer[elem[k]])))
    k, lon0, lat0, node0, top0, bed0, elem0, depth = (
        a[wall] for a in (k, lon0, lat0, node0, top0, bed0, elem0, depth))
    what[k] = WALL
    if k.size:
        lon1, lat1, found = along_the_ice(
            lon0, lat0, state.lon[k], state.lat[k], elem0, depth, ceiling.top, mesh.elem_nodes,
            mesh.nodes_lon, mesh.nodes_lat, water_neighbors(mesh), np.full(k.size, np.inf))
        along = found == SLID
        node1 = find_nearest_nodes(mesh, lon1, lat1)
        top1, elem1 = tops_at(mesh, ceiling, lon1, lat1, node1, along)
        bed1 = bed.beds_of(lon1, lat1, node1, elem1)
        along &= (elem1 >= 0) & (top1 <= depth) & (bed1 >= depth)
        lon0, lat0, node0, top0, bed0, elem0 = (
            np.where(along, new, old) for new, old in (
                (lon1, lon0), (lat1, lat0), (node1, node0), (top1, top0), (bed1, bed0),
                (elem1, elem0)))
    tops[k] = top0

    out = {name: getattr(state, name).copy() for name in ("lon", "lat", "z", "nearest_node")}
    out["lon"][k], out["lat"][k] = lon0, lat0
    out["nearest_node"][k] = node0
    bed.end_elem[k] = elem0
    if state.elem is not None:
        out["elem"] = state.elem.copy()
        out["elem"][k] = elem0
    base = what == BASE
    out["z"][base] = tops[base]
    alive = state.status[k] == ParticleStatus.ALIVE
    out["z"][k[alive]] = np.maximum(np.minimum(state.z[k], bed0), top0)[alive]
    return state.replace(**out), tops, what


def refuse_kicks(state: ParticleState, kicked: ParticleState, mesh, ceiling: Ceiling,
                 tops: np.ndarray, bed: BedRule) -> Tuple[ParticleState, np.ndarray, np.ndarray]:
    """Take back the horizontal kicks of a random walk that end in the ice, each as a whole.

    A kick knows no water.  Refused in full, it is refused from either side of a face alike, so
    water that fills the sea evenly stays even; with the part along the face kept, or with the
    particle put on the base, it does not.  So every step of the base is a wall for a kick.

    Parameters
    ----------
    state, kicked : ParticleState
        Before and after the kick, ``state`` as :func:`keep_below` left it.
    mesh : Mesh
    ceiling : Ceiling
        Of ``mesh``.
    tops : float64 (P,)
        The tops of :func:`keep_below`.
    bed : BedRule
        That of the step; its ``end_elem`` holds the elements of ``kicked`` and gets -1 where a kick
        is taken back.

    Returns
    -------
    state : ParticleState
        ``kicked``, with the particles of refused kicks as in ``state``.
    tops : float64 (P,)
        As for :func:`keep_below`, at the new places.
    refused : bool (P,)
    """
    refused = np.zeros(state.n_particles, dtype=bool)
    if kicked is state:
        return state, tops, refused
    new, _elem = tops_at(mesh, ceiling, kicked.lon, kicked.lat, kicked.nearest_node,
                         in_set(kicked.status, _IN_WATER), elem=bed.end_elem)
    i = np.flatnonzero(new > 0.0)
    refused[i] = np.logical_or(*_in_the_ice(kicked, i, new))
    return (_restore_locked_kick(state, kicked, np.where(refused, 0.0, 1.0), bed=bed),
            np.where(refused, tops, new), refused)


def under_ice(state: ParticleState, mesh, ceiling: Ceiling) -> np.ndarray:
    """Which particles in the water lie under ice, bool ``(P,)``, at any point of the step loop:
    a particle released in this step has no nearest node yet."""
    mask = in_set(state.status, _IN_WATER)
    nearest, new = state.nearest_node, mask & (state.nearest_node < 0)
    if new.any():
        nearest = nearest.copy()
        nearest[new] = find_nearest_nodes(mesh, state.lon[new], state.lat[new])
    return tops_at(mesh, ceiling, state.lon, state.lat, nearest, mask)[0] > 0.0


def points_under_ice(mesh, ceiling: Ceiling, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Which points, in the frame of the mesh, lie under ice, bool."""
    lon, lat = np.ascontiguousarray(lon), np.ascontiguousarray(lat)
    nearest = find_nearest_nodes(mesh, lon, lat)
    return tops_at(mesh, ceiling, lon, lat, nearest, np.ones(lon.size, dtype=bool))[0] > 0.0
