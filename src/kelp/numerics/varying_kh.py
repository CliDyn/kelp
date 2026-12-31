"""The horizontal kick of a random walk with a diffusivity that varies from place to place
(``numerics.diffusion.scheme: hastings1970``), in 3-D runs.

After the flow of a step a particle at ``x`` gets the kick of the scheme ``uniform`` with the ``K``
of its place, at constant depth.  The kick is done or not done as a whole:

- not where its end has no water at that depth (off the mesh, on land, below the bed, ``K = 0``),
  or where its straight line meets a coast or an open edge of the mesh, unless the water leads
  round it (:func:`kelp.engine.coast.stopped_on_the_way`);
- else with the probability of :func:`kelp.numerics.diffusion.hastings_ratio` (Hastings 1970,
  https://doi.org/10.1093/biomet/57.1.97).

Both rules are the same for a kick and the one back, so water that is filled evenly stays even at any
time step, beside every coast and slope, and no derivative of ``K`` is needed.  A particle whose kick
is not done stays where the flow has left it; the walk ends no particle.

``K`` is that of the layer the particle is in (or the one of the column), of the nearest node, or of
the cell where the velocities lie on the cell sides.  On sigma layers the same depth lies in other
layers at the two ends of a kick, and the layers are those of the end of the step; where the water at
the nearest node is not deeper than ``numerics.Dmin`` the place is dry: no kick starts or ends there.  The base of an ice shelf is no matter of the
kick: the step loop takes back what ends in the ice (:func:`kelp.engine.ceiling.refuse_kicks`).
"""
from __future__ import annotations

import numpy as np

from ..core.io import LazyLerpField, _blend
from ..core.mesh import find_containing_elements, find_nearest_nodes
from .diffusion import (DiffusionStepArgs, diffusion_uniform_step_meters, horizontal_kick_accepted,
                        sphere_displace_arrays)

try:
    from numba import njit, prange
except ImportError:                                                     # pragma: no cover
    prange = range

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return args[0] if args and callable(args[0]) else decorator

__all__ = ["node_kick", "cell_kick"]


@njit(parallel=True, cache=True)
def _fill_kicks(k, mask, dt, seed, real_id, step_i, pid_offset):
    """The kicks (m, east and north) with the diffusivity ``k`` of every particle of ``mask``; the
    same numbers as those of ``diffusion._fill_uniform_kicks``."""
    dx, dy = np.zeros(k.shape[0]), np.zeros(k.shape[0])
    for i in prange(k.shape[0]):
        if mask[i]:
            dx[i], dy[i] = diffusion_uniform_step_meters(
                k[i], k[i], dt, seed, real_id, np.uint64(i) + np.uint64(pid_offset), step_i)
    return dx, dy


@njit(parallel=True, cache=True)
def _accept(done, k0, k1, dx, dy, h, seed, real_id, step_i, pid_offset):
    """``done`` with the kicks that are not accepted taken out."""
    out = np.zeros(done.shape[0], dtype=np.bool_)
    for i in prange(done.shape[0]):
        if done[i]:
            out[i] = horizontal_kick_accepted(
                k0[i], k1[i], dx[i] * dx[i] + dy[i] * dy[i], h, seed, real_id,
                np.uint64(i) + np.uint64(pid_offset), step_i)
    return out


@njit(parallel=True, cache=True)
def _of_the_layer(field, column, layer, first, last, mask):
    """The value of ``field (layers, columns)`` in the layer, which is held in the wet ones; 0 in a
    column without water and outside ``mask``."""
    out = np.zeros(column.shape[0])
    for i in prange(column.shape[0]):
        if mask[i]:
            c = column[i]
            if last[c] >= first[c]:
                k = 0 if field.shape[0] == 1 else min(max(layer[i], first[c]), last[c])
                out[i] = field[k, c]
    return out


def _scalar(vel, name):
    """The scalar ``name`` of a record or, between two records, blended without the other scalars; None
    where there is none."""
    if isinstance(vel, LazyLerpField) and "scalars" not in vars(vel):
        a, b = _scalar(vel.vel_a, name), _scalar(vel.vel_b, name)
        return None if a is None or b is None else _blend(a, b, vel.alpha)
    return (getattr(vel, "scalars", None) or {}).get(name)


class _Diffusivity:
    """The diffusivity of a step at any place: the field of the run at the start of the step, or its
    one number."""

    def __init__(self, diffusion: DiffusionStepArgs, vel):
        self.field, self.number, self.factor = None, float(diffusion.kh_x), diffusion.kh_factor
        if diffusion.var_kh is None:
            if diffusion.kh_x != diffusion.kh_y:
                raise ValueError("diffusion.scheme hastings1970: kh_x and kh_y must be equal, got "
                                 f"{diffusion.kh_x} and {diffusion.kh_y}")
            return
        field = _scalar(vel, diffusion.var_kh)
        if field is None or diffusion.kh_columns is None:
            raise ValueError(f"diffusion.scheme hastings1970: the velocity of the step carries no field "
                             f"{diffusion.var_kh!r}, or the arguments no wet layers (kh_columns)")
        self.field = np.ascontiguousarray(np.atleast_2d(field), dtype=np.float64)
        self.first, self.last = diffusion.kh_columns

    def at(self, column, layer, mask):
        if self.field is None:
            return np.where(mask, self.number, 0.0)
        k = _of_the_layer(self.field, np.asarray(column, dtype=np.int64),
                          np.asarray(layer, dtype=np.int64), self.first, self.last, mask)
        return k if self.factor == 1.0 else k * self.factor


def _walk(state, mesh, dt, diffusion, k0, elem0, mask, look, closed):
    """The kicks of the particles of ``mask`` with the diffusivity ``k0``.

    ``look(lon, lat, idx)`` gives of the ends of the kicks of the particles ``idx`` whether there is
    water at their depth, the diffusivity, and what the caller wants to have back.

    Returns ``(done, lon, lat, idx, found)``, ``found`` the last of these for ``idx``.
    """
    from ..engine.coast import FREE, stopped_on_the_way, water_neighbors
    key = (np.uint64(diffusion.seed), np.uint64(diffusion.real_id), np.uint64(diffusion.step_i),
           np.uint64(diffusion.pid_offset))
    mask = mask & (k0 > 0.0)
    dx, dy = _fill_kicks(k0, mask, float(dt), *key)
    lon0, lat0 = (np.ascontiguousarray(a, dtype=np.float64) for a in (state.lon, state.lat))
    lon, lat = sphere_displace_arrays(lon0, lat0, dx, dy, mask)
    idx = np.flatnonzero(mask)
    water, k_end, found = look(lon[idx], lat[idx], idx)
    done, k1 = np.zeros(mask.size, dtype=bool), np.zeros(mask.size)
    done[idx], k1[idx] = water, k_end
    done = _accept(done, k0, k1, dx, dy, abs(float(dt)), *key)
    i = np.flatnonzero(done)
    if i.size:
        done[i] = stopped_on_the_way(mesh, lon0[i], lat0[i], lon[i], lat[i], elem0[i],
                                     neighbors=water_neighbors(mesh), closed=closed) == FREE
    return done, lon, lat, idx, found


def node_kick(state, mesh, dt: float, diffusion: DiffusionStepArgs, vel, water_of, z_top: float,
              end_elem=None):
    """The kick on a mesh with the velocities on nodes or elements.

    Parameters
    ----------
    state : ParticleState
        The end of the flow.  Its ``ALIVE`` particles are kicked, those of ``diffusion.surfaced`` as
        particles at the surface.
    mesh : Mesh
    dt : float
        The step (s).
    diffusion : DiffusionStepArgs
        ``var_kh`` with ``kh_columns``, or ``kh_x = kh_y``.
    vel : VelocityField
        At the start of the step; ``scalars`` holds the field.
    water_of : callable
        ``water_of(lon, lat, z, nodes, elem) -> (z, below, dry, layer)``, ``nodes`` the nearest ones and
        ``elem`` the elements (-1 outside the mesh): the depths held in the water of the places, which of
        them lay below the bed there, which places are dry (or False), and the layers the depths lie in.
    z_top : float
        The depth of the surface (m).
    end_elem : ndarray of int (P,) or None
        Gets the elements where the kicks end that are done.

    Returns
    -------
    ParticleState
        ``state`` itself when no kick is done.
    """
    alive = state.alive_mask
    kh = _Diffusivity(diffusion, vel)
    if not alive.any() or (kh.field is None and not kh.number > 0.0):
        return state
    z = state.z
    if diffusion.surfaced is not None:
        z = np.where(diffusion.surfaced, z_top, z)
    # the place of the start by the same search as that of the end
    node, elem = np.zeros(z.size, dtype=np.int64), np.full(z.size, -1, dtype=np.int32)
    i = np.flatnonzero(alive)
    node[i] = find_nearest_nodes(mesh, state.lon[i], state.lat[i])
    elem[i], inside = find_containing_elements(mesh, state.lon[i], state.lat[i], node[i])
    alive = alive.copy()
    layer = np.zeros(z.size, dtype=np.int64)
    _, _, dry, layer[i] = water_of(state.lon[i], state.lat[i], z[i], node[i], elem[i])
    alive[i] = inside & np.logical_not(dry)
    k0 = kh.at(node, layer, alive)

    def look(lon, lat, idx):
        nn = find_nearest_nodes(mesh, lon, lat)
        el, water = find_containing_elements(mesh, lon, lat, nn)
        held, below, dry, layer = water_of(lon, lat, z[idx], nn, el)
        water = water & ~(below | dry)
        return water, kh.at(nn, layer, water), (nn, el, held)

    done, lon, lat, idx, (nn, el, held) = _walk(
        state, mesh, dt, diffusion, k0, elem, alive, look, np.zeros(mesh.n_elements, dtype=bool))
    if not done.any():
        return state
    ok = done[idx]
    out = {name: getattr(state, name).copy() for name in ("nearest_node", "z")}
    out["nearest_node"][idx[ok]] = nn[ok]
    keep = ok if diffusion.surfaced is None else ok & ~diffusion.surfaced[idx]
    out["z"][idx[keep]] = held[keep]
    if state.elem is not None:
        out["elem"] = state.elem.copy()
        out["elem"][idx[ok]] = el[ok]
    if end_elem is not None:
        end_elem[idx[ok]] = el[ok]
    return state.replace(lon=np.where(done, lon, state.lon), lat=np.where(done, lat, state.lat), **out)


def cell_kick(state, mesh, dt: float, diffusion: DiffusionStepArgs, vel, column, z_top: float,
              stretch=None):
    """The kick on a mesh with the velocities on the cell sides.

    Parameters
    ----------
    state, mesh, dt, diffusion, vel
        As for :func:`node_kick`; the depths of ``state`` lie in ``column``.
    column : SideColumn
        The cell and the bed of every particle.
    z_top : float
        The depth of the surface (m).
    stretch : ndarray (E,) or None
        Moving layers: the stretch at the end of the step, for both ends of the kick.

    Returns
    -------
    state : ParticleState
    column : SideColumn
        Of the new places.
    """
    from .side_velocity import SideColumn, level_coord, locate_cells, side_column
    kh, z = _Diffusivity(diffusion, vel), np.asarray(state.z, dtype=np.float64)

    def value(cell, wet, z):
        layer = np.floor(level_coord(mesh, cell, wet, z=z, stretch=stretch)).astype(np.int64)
        return kh.at(cell, layer, wet)

    def look(lon, lat, idx):
        cell, inside, nn = locate_cells(
            mesh, lon, lat, None if state.elem is None else column.cell[idx])
        end = side_column(mesh, cell, inside, z_top, stretch)
        water = end.wet & (z[idx] <= end.bed)
        return water, value(end.cell, water, z[idx]), (nn, end)

    done, lon, lat, idx, (nn, end) = _walk(
        state, mesh, dt, diffusion, value(column.cell, column.wet, z), column.cell, column.wet, look,
        mesh.sides.cell_levels == 0)
    if not done.any():
        return state, column
    ok = done[idx]
    i = idx[ok]

    def put(old, new):
        out = old.copy()
        out[i] = new[ok]
        return out
    if nn is None:
        nn = find_nearest_nodes(mesh, lon[idx], lat[idx])
    out = state.replace(
        lon=np.where(done, lon, state.lon), lat=np.where(done, lat, state.lat),
        nearest_node=put(state.nearest_node, nn),
        elem=None if state.elem is None else put(state.elem, end.cell))
    return out, SideColumn(put(column.cell, end.cell), column.wet, put(column.bed, end.bed),
                           None if stretch is None else put(column.stretch, end.stretch))
