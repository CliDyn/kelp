"""The bed as the lower limit of the particles of a 3-D run on z-levels.

The limit of a particle is the bed of the cell it is in (:mod:`kelp.numerics.bed`).  The step
functions do not hold a particle at it: they hand over the depth that the flow gave it and the
element in which it ended, and call :meth:`BedRule.keep` between the flow and the kicks of a random
walk:

- **A step of the bed is a wall** for a particle that came into a cell whose bed lies above it.
  The particle keeps its depth and the part of its way along the wall
  (:func:`kelp.engine.coast.along_the_ice`, :func:`kelp.engine.coast.along_the_pixels`).  Where that
  leads into another such cell, the part of the way along the wall of this one is taken; where that
  is not free either, in a corner, and off the mesh or over land it goes back to where the step
  began.
  How deep it came to the wall, its own bed has decided first.
- **In every other case it is put on the bed**: one that sank onto it within its cell or over flat
  ground, a seed below it.  So is one whose way comes to land before the wall: whether it may pass
  there is the matter of the rules of the coast.

Only the two ends of the step are compared: nothing is carried from step to step.  There is no
tolerance and no limit in metres.
"""
from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - the package depends on numba
    prange = range

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from ..core.mesh import find_containing_elements, find_nearest_nodes
from ..core.particles import ParticleState, ParticleStatus
from ..numerics.bed import CellBed, bed_of, beds_at
from .coast import LAND_FIRST, SLID, along_the_ice, along_the_pixels, water_neighbors

_ALIVE = int(ParticleStatus.ALIVE)


@njit(parallel=True, cache=True)
def _to_look_at(z, cell, bed, status, skip):
    """The ``ALIVE`` particles that lie on or below the bed of their cell, or whose cell is not
    known (-1)."""
    out = np.zeros(z.shape[0], dtype=np.bool_)
    for i in prange(z.shape[0]):
        if status[i] == _ALIVE and not skip[i]:
            out[i] = cell[i] < 0 or z[i] >= bed[cell[i]]
    return out


class BedRule:
    """What holds the particles of a 3-D run on z-levels above the bed of their cell.

    Parameters
    ----------
    mesh : Mesh
    bed : CellBed
        Of ``mesh``.
    n : int
        The number of particles of the run.

    Attributes
    ----------
    end_elem : int32 (n,)
        The element of every particle after the last thing that moved it, -1 where it is not known.
        Valid from the step function to the ``post_step`` kernels.
    steps : int64 (3,)
        Steps of particles so far: along the wall, back to the start, put on the bed.
    ever : bool (2, n)
        Which particles have met a wall, and which were put on the bed.
    """

    def __init__(self, mesh, bed: CellBed, n: int):
        self.bed = bed
        self.end_elem = np.full(n, -1, dtype=np.int32)
        self.steps = np.zeros(3, dtype=np.int64)
        self.ever = np.zeros((2, n), dtype=bool)
        self._mesh = mesh
        self._skip = np.zeros(n, dtype=bool)
        self._tops = None if bed.of_node else -bed.depth     # for along_the_ice

    def room(self, n: int) -> np.ndarray:
        """:attr:`end_elem`, emptied: the step function writes the elements of its ends into it."""
        if n != self.end_elem.shape[0]:
            raise ValueError(f"the bed rule was made for {self.end_elem.shape[0]} particles, not {n}")
        self.end_elem.fill(-1)
        return self.end_elem

    def without(self, mask: np.ndarray) -> "BedRule":
        """The same rule, with the same arrays, that passes over the particles of ``mask``."""
        view = copy.copy(self)
        view._skip = mask
        return view

    def moved(self, before: ParticleState, after: ParticleState) -> None:
        """Empty :attr:`end_elem` where another rule has moved a particle from ``before`` to
        ``after``: the elements there are searched when they are asked for."""
        if after is not before:
            self.end_elem[(after.lon != before.lon) | (after.lat != before.lat)] = -1

    def beds_of(self, lon, lat, nearest, elem) -> np.ndarray:
        """The beds (m) of places in the elements ``elem`` (-1: searched), on an edge the deepest
        that meets there; infinite outside the mesh."""
        return beds_at(self._mesh, self.bed, lon, lat, nearest, np.ones(lon.size, dtype=bool),
                       elem=elem)[0]

    def _at(self, lon, lat, z) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest nodes, elements (-1: none) and beds of places; ``z`` as for ``beds_at``."""
        node = find_nearest_nodes(self._mesh, lon, lat)
        beds, elem = beds_at(self._mesh, self.bed, lon, lat, node, np.ones(lon.size, dtype=bool), z=z)
        if self.bed.of_node:
            elem = find_containing_elements(self._mesh, lon, lat, node)[0]
        return node, elem, beds

    def _along(self, lon, lat, lon1, lat1, node, elem, depth):
        """The way along the wall: ``(lon, lat, found)``."""
        mesh, neighbors = self._mesh, water_neighbors(self._mesh)
        if self.bed.of_node:
            return along_the_pixels(
                lon, lat, lon1, lat1, node, elem, depth, self.bed.depth, mesh.node_to_elems,
                mesh.node_to_elems_count, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, neighbors)
        return along_the_ice(lon, lat, lon1, lat1, elem, -depth, self._tops, mesh.elem_nodes,
                             mesh.nodes_lon, mesh.nodes_lat, neighbors, -depth)

    def keep(self, before: ParticleState, after: ParticleState) -> ParticleState:
        """The rule of the module text for one step.

        A particle at a wall gets the place that its way along the wall leads to, or that of the
        start of the step, with its nearest node and element.  On an edge the element with the
        deepest bed is written into :attr:`end_elem` and the state, also where nothing else changes.

        Parameters
        ----------
        before, after : ParticleState
            The state before the step function, and after the flow with its depths not held at the
            bed; the elements of ``after`` are in :attr:`end_elem`.

        Returns
        -------
        ParticleState
            ``after`` itself when nothing changes; otherwise with new arrays.
        """
        by_node = self.bed.of_node
        cell = after.nearest_node if by_node else self.end_elem
        i = np.flatnonzero(_to_look_at(after.z, cell, self.bed.depth, after.status, self._skip))
        if not i.size:
            return after
        beds, cells = beds_at(self._mesh, self.bed, after.lon[i], after.lat[i], after.nearest_node[i],
                              np.ones(i.size, dtype=bool), z=after.z[i], elem=self.end_elem[i])
        out = {}
        if not by_node:
            known = cells >= 0
            at, cells = i[known], cells[known]
            self.end_elem[at] = cells
            if after.elem is not None and (after.elem[at] != cells).any():
                out["elem"] = after.elem.copy()
                out["elem"][at] = cells
        low = after.z[i] > beds
        if not low.any():
            return after.replace(**out) if out else after

        k, bed1 = i[low], beds[low]
        lon0, lat0 = before.lon[k], before.lat[k]
        node0, elem0, bed0 = self._at(lon0, lat0, after.z[k])
        depth = np.minimum(after.z[k], bed0)
        wall = (elem0 >= 0) & (bed1 < depth)         # so the cell is another one
        w = np.flatnonzero(wall)
        lon0, lat0, node0, elem0, own = (a[w] for a in (lon0, lat0, node0, elem0, depth))
        if w.size:
            lon1, lat1, found = self._along(lon0, lat0, after.lon[k[w]], after.lat[k[w]], node0,
                                            elem0, own)
            node1, elem1, beds1 = self._at(lon1, lat1, own)
            along = (found == SLID) & (elem1 >= 0) & (beds1 >= own)
            lon0, lat0, node0, elem0 = (np.where(along, new, old) for new, old in (
                (lon1, lon0), (lat1, lat0), (node1, node0), (elem1, elem0)))
            held = found != LAND_FIRST
            wall[w[~held]] = False
            self.steps[:2] += np.count_nonzero(along), np.count_nonzero(held & ~along)
            lon0, lat0, node0, elem0, own = (a[held] for a in (lon0, lat0, node0, elem0, own))
        at_wall, on_bed = k[wall], k[~wall]
        self.steps[2] += on_bed.size
        self.ever[0, at_wall] = True
        self.ever[1, on_bed] = True

        out["z"] = after.z.copy()
        out["z"][on_bed] = bed1[~wall]
        if not at_wall.size:
            return after.replace(**out)
        for name in ("lon", "lat", "nearest_node"):
            out[name] = getattr(after, name).copy()
        out["z"][at_wall] = own
        out["lon"][at_wall], out["lat"][at_wall] = lon0, lat0
        out["nearest_node"][at_wall] = node0
        self.end_elem[at_wall] = elem0
        if after.elem is not None:
            out.setdefault("elem", after.elem.copy())[at_wall] = elem0
        return after.replace(**out)

    def beds(self, state: ParticleState, mask: np.ndarray, *,
             elem: Optional[np.ndarray] = None) -> np.ndarray:
        """The bed (m) at the particles of ``mask``, float64 ``(n,)``; infinite elsewhere and
        outside the mesh.

        ``elem``: their elements, by default :attr:`end_elem`; -1 is searched.  On an edge the
        deepest bed counts for a particle on or below the bed of its element
        (:func:`kelp.numerics.bed.beds_at`).
        """
        return beds_at(self._mesh, self.bed, state.lon, state.lat, state.nearest_node, mask,
                       z=state.z, elem=self.end_elem if elem is None else elem)[0]


def bed_rule_of(mesh, mode, n: int) -> Optional[BedRule]:
    """The rule of a run with ``n`` particles; None in 2-D, on sigma layers and with velocities on
    the cell sides."""
    bed = bed_of(mesh) if mode.Fdrift3D else None
    return None if bed is None else BedRule(mesh, bed, n)
