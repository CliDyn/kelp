"""An ice shelf over the synthetic shelf of ``tests/_shelf_case.py``: 0-2 E, 60-60.4 N, 400 m deep,
21 x 5 nodes, with a base of the ice that depends on the longitude.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Optional

import numpy as np
import xarray as xr

from tests import _shelf_case as shelf_case
from tests._fesom2_synth import grid_geometry

LEVELS = shelf_case.LEVELS
N_LAYERS = LEVELS.size - 1


def FRONT(x):
    """The face of the ice at 1 E: several layers at once, the first wet layer 50 m thick."""
    return np.where(x > 1.0, 100.0, 0.0)


def STEP1(x):
    """The same with a base one layer deep."""
    return np.where(x > 1.0, 5.0, 0.0)


def RAMP(x):
    """A base that falls from 0 at 1 E to 200 m at 1.5 E."""
    return 200.0 * np.clip((x - 1.0) / 0.5, 0.0, 1.0)


class Case(NamedTuple):
    shelf: shelf_case.Shelf     # for shelf_case.config
    top: np.ndarray             # (E,) base of the ice of every element, m; 0 in the open sea
    node_top: np.ndarray        # (N,) the shallowest of the elements around the node

    def top_at(self, lon, lat) -> np.ndarray:
        """The base of the ice (m) of the element that contains each point, NaN outside the mesh.
        On an edge or a node: the shallowest of the elements that meet there."""
        x, y, tri = _grid()
        lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
        inside = np.ones((lon.size, len(tri)), dtype=bool)
        for a, b in ((0, 1), (1, 2), (2, 0)):           # counter-clockwise: left of every edge
            xa, ya, xb, yb = x[tri[:, a]], y[tri[:, a]], x[tri[:, b]], y[tri[:, b]]
            inside &= ((xb - xa) * (lat.reshape(-1, 1) - ya)
                       - (yb - ya) * (lon.reshape(-1, 1) - xa)) >= -1e-10
        top = np.where(inside, self.top, np.inf).min(axis=1)
        return np.where(np.isfinite(top), top, np.nan).reshape(lon.shape)


def _grid():
    """The grid of ``shelf_case.build``: node positions and 0-based triangles."""
    lon, lat, tri = grid_geometry(21, 5, 0.0, 60.0, 0.1)
    return lon, lat, (tri - 1).astype(int)


def build(folder, draft: Callable, u: Any = 0.0, v: Any = 0.0, w: Any = 0.0, az=None,
          scalars: Optional[Dict[str, Any]] = None, above: float = np.nan, layout: str = "node",
          n_records: int = 8) -> Case:
    """Write the mesh and ``n_records`` daily means.

    Parameters
    ----------
    draft : callable
        ``draft(longitude of the centre of an element)``: the base of the ice in m, put on the
        nearest level.
    u, v, w, scalars
        Numbers, or one number per layer (``w``: per interface); ``scalars`` by variable name.
        ``w`` as the file holds it, positive up; it is 0 at the base of the ice and at the bed.
    az
        As for ``shelf_case.build``, the same in every column, also inside the ice.
    above : float
        What the file holds above the base: NaN as the model writes, or 0.0.
    layout : str
        ``"node"`` (``unod``, ``vnod``) or ``"element"`` (``u``, ``v``).
    """
    scalars = dict(scalars or {})
    shelf = shelf_case.build(folder, n_records=n_records, extra=dict.fromkeys(scalars, 0.0), az=az)
    lon, _lat, tri = _grid()
    first = np.abs(LEVELS[None, :] - np.asarray(draft(lon[tri].mean(axis=1)), float)[:, None]
                   ).argmin(axis=1)
    node_first = np.full(lon.size, N_LAYERS)
    for k in range(3):
        np.minimum.at(node_first, tri[:, k], first)

    ds = xr.load_dataset(shelf.mesh)
    ds["ulevels"] = (ds["nlevels"].dims, (first + 1).astype("int32"))
    ds["ulevels_nod2D"] = (ds["nlevels_nod2D"].dims, (node_first + 1).astype("int32"))
    ds.to_netcdf(shelf.mesh)

    def rewrite(name, value, start, *, as_name=None, interfaces=False):
        path = shelf.data / f"{name}.fesom.2010.nc"
        old = xr.load_dataset(path)
        dims = old[name].dims if as_name is None else ("time", "nz1", "elem")
        k = np.arange(N_LAYERS + interfaces)[:, None]
        a = np.broadcast_to(np.asarray(value, dtype=float).reshape(-1, 1), (k.size, start.size))
        if interfaces:
            a = np.where((k == start) | (k == N_LAYERS), 0.0, a)
        a = np.where(k < start, above, a)
        out = xr.Dataset({as_name or name: (dims, np.repeat(a[None], n_records, axis=0))},
                         coords=old.coords)
        path.unlink()
        out.to_netcdf(shelf.data / f"{as_name or name}.fesom.2010.nc",
                      encoding={"time": {"units": "seconds since 2010-01-01"}})

    for name, value in (("unod", u), ("vnod", v)):
        if layout == "element":
            rewrite(name, value, first, as_name=name[0])
        else:
            rewrite(name, value, node_first)
    rewrite("w", w, node_first, interfaces=True)
    for name, value in scalars.items():
        rewrite(name, value, node_first)
    return Case(shelf, LEVELS[first], LEVELS[node_first])
