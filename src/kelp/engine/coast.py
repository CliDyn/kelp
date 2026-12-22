"""Icebergs at a coast and at the front of an ice shelf.

An iceberg is a particle ``SURFACED`` with the reason ``ICEBERG``.  A passive
particle whose step fails at the edge of the mesh leaves the run; an iceberg
is stopped by the coast and may drift away later.  :func:`hold_at_coast`
therefore puts it back to where the step began.  An ice shelf stops an
iceberg in the same way: the mesh goes on under the shelf, where the first
wet layer lies below the ice (:func:`shelf_elements`).

The step loop calls :func:`hold_at_coast` directly after the step function,
only in a run whose modules give the reason ``ICEBERG``.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..core.mesh import find_containing_elements, find_nearest_nodes
from ..core.particles import ParticleState, ParticleStatus, StatusReason

__all__ = ["shelf_elements", "hold_at_coast"]


def shelf_elements(mesh) -> Optional[np.ndarray]:
    """The elements under an ice shelf, bool ``(E,)``.

    An element is under a shelf when its first level is not the sea surface
    (``mesh.metadata["elem_ulevels"]`` above 1) or when one of its vertices
    lies under a shelf (``mesh.metadata["node_first_layer"]`` above 0).
    ``None`` when the mesh has neither array or no such element.
    """
    md = mesh.metadata or {}
    ulevels, first_layer = md.get("elem_ulevels"), md.get("node_first_layer")
    shelf = np.zeros(mesh.n_elements, dtype=bool)
    if ulevels is not None:
        shelf |= np.asarray(ulevels) > 1
    if first_layer is not None:
        nodes = np.asarray(mesh.elem_nodes)      # padded with -1
        shelf |= ((nodes >= 0) & (np.asarray(first_layer)[nodes] > 0)).any(axis=1)
    return shelf if shelf.any() else None


def _locate(mesh, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
    """The containing element (-1: none) and the nearest node of each position."""
    nodes = find_nearest_nodes(mesh, lon, lat)
    elems, _inside = find_containing_elements(mesh, lon, lat, nodes)
    return elems, nodes


def _under(mesh, shelf: Optional[np.ndarray], elems, nodes) -> np.ndarray:
    """Which positions lie under a shelf: by the element, without one by the nearest node."""
    if shelf is None:
        return np.zeros(elems.shape, dtype=bool)
    first_layer = (mesh.metadata or {}).get("node_first_layer")
    by_node = False if first_layer is None else np.asarray(first_layer)[nodes] > 0
    return np.where(elems >= 0, shelf[elems], by_node)


def hold_at_coast(before: ParticleState, after: ParticleState, status0: np.ndarray,
                  reason0: np.ndarray, mesh, *, shelf: Optional[np.ndarray],
                  first: np.ndarray) -> Tuple[ParticleState, np.ndarray]:
    """Put icebergs that ran into a coast or an ice shelf back to the start of the step.

    An iceberg is held when its step failed (``OUTSIDE``) or ended under a
    shelf, if the step began in an element that is not under a shelf: it gets
    its position at the step start, the depth 0 and its status and reason
    back.  One that starts in no element stays ``OUTSIDE``; one released
    under a shelf becomes ``OUTSIDE`` (``OUT_OF_BOUNDS``) at its release
    position in its first step.  Other particles are never changed.

    Parameters
    ----------
    before, after : ParticleState
        The state before and after the step function (reasons tracked).
    status0, reason0 : np.ndarray, shape (P,)
        Status and reason of each particle at the step start.
    mesh : Mesh
    shelf : bool (E,) or None
        :func:`shelf_elements` of the mesh.
    first : bool (P,)
        The particles in the step of their release.

    Returns
    -------
    state : ParticleState
        ``after`` itself when nothing changes.  ``u`` and ``v`` are kept: for
        a held iceberg the velocity it was pushed with.
    held : uint8 (P,)
        1 for the icebergs put back.
    """
    berg = (status0 == ParticleStatus.SURFACED) & (reason0 == StatusReason.ICEBERG)
    failed = berg & (after.status == ParticleStatus.OUTSIDE)
    stopped = failed.copy()             # failed, or ended under a shelf
    look = failed                       # the icebergs whose start is looked at
    if shelf is not None:
        i = np.flatnonzero(berg & ~failed)
        stopped[i] = _under(mesh, shelf, *_locate(mesh, after.lon[i], after.lat[i]))
        look = stopped | (berg & first)
    held = np.zeros(berg.shape, dtype=np.uint8)
    i = np.flatnonzero(look)
    if not i.size:
        return after, held
    elems, nodes = _locate(mesh, before.lon[i], before.lat[i])
    under = _under(mesh, shelf, elems, nodes)
    hold = stopped[i] & (elems >= 0) & ~under
    gone = first[i] & ~failed[i] & under
    changed = hold | gone
    if not changed.any():
        return after, held

    lon, lat, z = after.lon.copy(), after.lat.copy(), after.z.copy()
    status, reason = after.status.copy(), after.failure_reason.copy()
    nearest = after.nearest_node.copy()
    back, out, both = i[hold], i[gone], i[changed]
    lon[both], lat[both], nearest[both] = before.lon[both], before.lat[both], nodes[changed]
    z[back], z[out] = 0.0, before.z[out]
    status[back], reason[back] = ParticleStatus.SURFACED, StatusReason.ICEBERG
    status[out], reason[out] = ParticleStatus.OUTSIDE, StatusReason.OUT_OF_BOUNDS
    held[back] = 1
    return after.replace(lon=lon, lat=lat, z=z, status=status, failure_reason=reason,
                         nearest_node=nearest), held
