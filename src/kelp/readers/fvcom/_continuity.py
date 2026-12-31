"""``mode.w_source: continuity``: the flow through the sigma levels from u and v, for files without
``omega``.

As in the model (Chen, Liu and Beardsley 2003) the box around a node is bounded by the lines from
the middles of the edges to the centres of the triangles.  The water that leaves it is summed layer
by layer from the surface down, and what the column gains lifts the surface: every layer takes its
share of it, so that nothing crosses the surface and the bed."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.geometry import METERS_PER_DEG_LAT as METRES


#: what may be left of the gains of the layers at an open edge of the mesh; at a coast, where little water
#: crosses the edge, more is left (against ``omega`` in the Gulf of Maine and Lake Erie)
OPEN = 0.4


@dataclass(frozen=True)
class Boxes:
    """The boxes around the nodes, one part in each triangle.

    Attributes
    ----------
    tri : np.ndarray (E, 3)
        The nodes of the triangles.
    into : np.ndarray (2, E, 3)
        Speed east and north times these (m) is the flow into the box of the node, per metre of depth.
    rim_tri, rim_nodes : np.ndarray (R,), (R, 2)
        The triangle and the two nodes of every edge of the mesh.
    rim_out : np.ndarray (2, R)
        The same as ``into`` for the flow out through half of such an edge.
    area : np.ndarray (N,)
        Area of the boxes (m2).
    levels : np.ndarray (K, N) or (K, 1)
        Share of the water above each level: 0 at the surface, 1 at the bed; every level of the file,
        also with ``mode.max_levels``.
    """
    tri: np.ndarray
    into: np.ndarray
    rim_tri: np.ndarray
    rim_nodes: np.ndarray
    rim_out: np.ndarray
    area: np.ndarray
    levels: np.ndarray


def boxes(lon, lat, lat_centre, tri, siglev) -> Boxes:
    """The boxes of a mesh; ``siglev (K, N)`` as in the files, from 0 down to -1."""
    first = tri[:, :1]
    x = ((lon[tri] - lon[first] + 180.0) % 360.0 - 180.0) * METRES * np.cos(np.radians(lat_centre))[:, None]
    y = (lat[tri] - lat[first]) * METRES
    after, before = [1, 2, 0], [2, 0, 1]
    twice = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    # half the side opposite to a node, turned to point at the node
    into = 0.5 * np.sign(twice)[:, None] * np.stack([y[:, after] - y[:, before], x[:, before] - x[:, after]])
    sides = np.sort(np.stack([tri[:, after], tri[:, before]], axis=2), axis=2).astype(np.int64)
    _, which, count = np.unique(sides[..., 0] * lon.size + sides[..., 1], return_inverse=True, return_counts=True)
    e, corner = np.nonzero(count[which.reshape(tri.shape)] == 1)
    levels = -siglev if np.ptp(siglev, axis=1).any() else -siglev[:, :1]
    return Boxes(tri=tri, into=into, rim_tri=e, rim_nodes=sides[e, corner], rim_out=-into[:, e, corner],
                 area=np.bincount(tri.ravel(), np.repeat(np.abs(twice) / 6.0, 3), lon.size), levels=levels)


def w_from_continuity(u, v, water, box: Boxes) -> np.ndarray:
    """The vertical velocity through the levels, m/s, positive down.

    Parameters
    ----------
    u, v : np.ndarray (K-1, E)
        Speed east and north of every layer.
    water : np.ndarray (N,)
        Depth with the elevation of the surface (m).

    Returns
    -------
    np.ndarray (K, N)

    Notes
    -----
    The files do not say which edges of the mesh are coast and which are open.  The box of a node there
    is taken with the water that crosses the edge where this leaves less than the part :data:`OPEN` of what
    its layers, one by one, gain and lose without it.
    """
    n, k = water.size, box.levels.shape[0]
    share = np.diff(box.levels, axis=0)
    share = share[:, box.tri].mean(axis=2) if share.shape[1] > 1 else share
    thick = share * np.maximum(water, 0.0)[box.tri].mean(axis=1)
    gain, lost = np.empty((k - 1, n)), np.empty((k - 1, n))
    for i in range(k - 1):
        east, north = u[i] * thick[i], v[i] * thick[i]
        gain[i] = np.bincount(box.tri.ravel(), (east[:, None] * box.into[0] + north[:, None] * box.into[1]).ravel(), n)
        out = east[box.rim_tri] * box.rim_out[0] + north[box.rim_tri] * box.rim_out[1]
        lost[i] = np.bincount(box.rim_nodes.ravel(), np.repeat(out, 2), n)
    is_open = np.abs(gain - lost).sum(axis=0) < OPEN * np.abs(gain).sum(axis=0)
    gain = np.where(is_open, gain - lost, gain) / box.area
    w = np.zeros((k, n))
    np.cumsum(gain, axis=0, out=w[1:])
    return w - box.levels * w[-1]
