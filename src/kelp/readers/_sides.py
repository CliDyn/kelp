"""Helpers for readers of models with the normal velocity on cell sides.

A reader names, for each wet cell, the four points of its raster where the
speeds through the cell's sides are stored (order W, E, S, N) and the sign that
turns each stored speed into the cell's own axes.  :func:`compact_sides` makes
the arrays of :class:`~kelp.core.side_grid.SideGrid` from them, :func:`gather`
brings a record into the same compact form, :func:`w_from_side_fluxes` gives the
vertical velocity.

The identity of a side is the point the reader names, not the edge of the mesh
it lies on: where a model stores one side twice (a halo, a fold), both cells
must name the same one of the copies; two different points on one edge stay two
sides.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..core.side_grid import E, N, S, W, SideGrid


def compact_sides(point_ids: np.ndarray, signs: np.ndarray, n_ring: int
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Number the sides that wet cells use from 0, in the order of their points.

    Parameters
    ----------
    point_ids : np.ndarray of int, (n_wet, 4)
        The point that stores the speed of each cell's side W, E, S, N: any
        integer that is one and the same for the two cells of a side.
    signs : np.ndarray, (n_wet, 4)
        ``+1`` / ``-1``: the stored speed times the sign is the speed along the
        cell's own +xi (W, E) or +eta (S, N) axis.
    n_ring : int
        Number of dry cells to append after the wet ones.

    Returns
    -------
    cell_sides : np.ndarray, (n_wet + n_ring, 4) int32
        Side ids; -1 in the dry cells.
    cell_side_sign : np.ndarray, (n_wet + n_ring, 4) int8
        The signs; 0 in the dry cells.
    used : np.ndarray, (S,)
        The point of each side, sorted: the ``ids`` of :func:`gather`.
    """
    point_ids, signs = np.asarray(point_ids), np.asarray(signs)
    if point_ids.ndim != 2 or point_ids.shape[1] != 4 or signs.shape != point_ids.shape:
        raise ValueError("point_ids and signs must both have shape (n_wet, 4), got "
                         f"{point_ids.shape} and {signs.shape}")
    n_wet = point_ids.shape[0]
    used, ids = np.unique(point_ids.reshape(-1), return_inverse=True)
    cell_sides = np.full((n_wet + n_ring, 4), -1, dtype=np.int32)
    cell_sides[:n_wet] = ids.reshape(n_wet, 4)
    cell_side_sign = np.zeros((n_wet + n_ring, 4), dtype=np.int8)
    cell_side_sign[:n_wet] = signs
    return cell_sides, cell_side_sign, used


def gather(a: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The values of ``a`` at the points ``ids`` of its last axis.

    Parameters
    ----------
    a : np.ndarray, (..., R)
        One value per raster point.
    ids : np.ndarray of int, (n,)
        Points, e.g. ``used`` of :func:`compact_sides`.

    Returns
    -------
    np.ndarray, (..., n)
        A new C-contiguous array of the dtype of ``a``.
    """
    return np.take(a, ids, axis=-1)


def w_from_side_fluxes(u: np.ndarray, sides: SideGrid) -> np.ndarray:
    """Vertical velocity from the continuity of the fluxes through the sides.

    The fluxes ``u * width * thickness`` out of each cell are summed upward from
    ``w = 0`` at the sea floor, so every cell is free of divergence; what is
    left at the surface is the motion of the surface.

    Parameters
    ----------
    u : np.ndarray, (K, S)
        Speeds on the sides (m/s), 0 on land; float32 speeds are taken as they
        are, the fluxes are float64.
    sides : SideGrid
        The cells, with ``vertical``, ``side_width`` and ``cell_area``.

    Returns
    -------
    np.ndarray, (K+1, E) float64
        ``w`` (m/s, positive down) on the interfaces of the levels; 0 at and
        below the floor and in dry cells.
    """
    zl = sides.vertical
    if zl is None:
        raise ValueError("w from continuity needs a 3-D SideGrid (vertical is None)")
    for name in ("side_width", "cell_area"):
        if getattr(sides, name).size == 0:
            raise ValueError(f"w from continuity needs the model's {name}")
    K, n = zl.zw.size - 1, sides.n_wet
    if u.shape != (K, sides.n_sides):
        raise ValueError(f"u has shape {u.shape}, the sides need {(K, sides.n_sides)}")
    ids, sign = sides.cell_sides[:n], sides.cell_side_sign[:n]
    levels, area = sides.cell_levels[:n], sides.cell_area[:n]
    w = np.zeros((K + 1, sides.cell_sides.shape[0]))
    total = np.zeros(n)
    # The order of the operations fixes the last bit of w:
    # (speed * width) * thickness; E + N, then - W, then - S; summed from the floor.
    for k in range(K - 1, -1, -1):
        flux = u[k] * sides.side_width
        flux *= np.where(zl.side_kb == k, zl.side_e3, zl.zw[k + 1] - zl.zw[k])
        out = sign[:, E] * flux[ids[:, E]]
        out += sign[:, N] * flux[ids[:, N]]
        out -= sign[:, W] * flux[ids[:, W]]
        out -= sign[:, S] * flux[ids[:, S]]
        out *= k < levels
        total += out
        w[k, :n] = total / area
    return w
