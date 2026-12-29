"""Files of a CMIP6 archive in the names of the model's own output.

The archive writes every variable of the model's own grid with the dimensions ``(y, x)``, also ``uo``
and ``vo``, which stay on the east and the north sides of the cells (a grid that is *not symmetric*,
:mod:`kelp.readers.mom6._grid`); their ``lon``, ``lat`` are those of the cell centres all the same.  The
levels are ``lev`` with ``lev_bnds``.  There is no static file: its place takes a file of ``deptho``, whose
``lon_bnds``, ``lat_bnds`` hold the corners of the cells.

A file that is not such one passes unchanged.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import xarray as xr

from .._records import open_raw_file, with_dims

__all__ = ["open_file", "own_names", "static_of"]

#: the dimensions of the archive on the model's own grid
CELLS = ("y", "x")
#: what lies on the sides; everything else lies at the centres
_ON_U, _ON_V = ("uo", "umo"), ("vo", "vmo")
#: radius of the Earth in the model (m), for lengths and areas the archive does not hold
RADIUS = 6.378e6


def open_file(path) -> xr.Dataset:
    """One file as :func:`~kelp.readers._records.open_raw_file` gives it, with :func:`own_names`."""
    return own_names(open_raw_file(path))


def own_names(raw: xr.Dataset) -> xr.Dataset:
    """A file of the archive with the names of the model for the dimensions and the levels (``z_l``,
    interfaces ``z_i``); the speeds of the sea ice lie at the cell centres there."""
    if not all(n in raw.variables and raw[n].dims == CELLS for n in ("lon", "lat")):
        return raw
    levels = "lev" in raw.variables and "lev_bnds" in raw.variables and raw["lev"].ndim == 1
    out = {}
    for name, da in raw.variables.items():
        if name in (*CELLS, "lon", "lat", "lon_bnds", "lat_bnds", "lev_bnds"):
            continue
        dims = tuple(map(str, da.dims))
        if dims[-2:] == CELLS:
            dims = (*dims[:-2], *(("yh", "xq") if name in _ON_U else ("yq", "xh") if name in _ON_V else ("yh", "xh")))
        if levels:
            dims = tuple("z_l" if d == "lev" else d for d in dims)
        out["z_l" if levels and name == "lev" else name] = with_dims(raw[name], dims)
    if levels:
        bounds = raw["lev_bnds"].values.astype(np.float64)
        out["z_i"] = xr.Variable("z_i", np.append(bounds[:, 0], bounds[-1, 1]), {"units": "m"})
        out["z_l"].attrs = {"units": "m", **out["z_l"].attrs, "edges": "z_i"}
    ds = xr.Dataset(out, attrs=raw.attrs)
    ds.set_close(raw.close)
    return ds


def _xyz(lon, lat) -> np.ndarray:
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _arc(a, b) -> np.ndarray:
    return RADIUS * 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(a - b, axis=-1), 0.0, 1.0))


def _triangle(a, b, c) -> np.ndarray:
    """The area (m2) of a triangle on the sphere (Van Oosterom and Strackee 1983)."""
    def dot(p, q):
        return np.einsum("...i,...i", p, q)
    return 2.0 * RADIUS ** 2 * np.arctan2(np.abs(dot(a, np.cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a))


def static_of(raw: xr.Dataset, joints: Callable) -> xr.Dataset:
    """The static file of the model from a file of ``deptho`` (and ``areacello``) of the archive.

    The lengths of the sides, and the areas where the file holds none, are those between the corners on
    the sphere.  A side is open where both of its cells are water, at an edge of the file where its one cell is.
    ``joints``: :func:`kelp.readers.mom6._grid._joints`.
    """
    if "deptho" not in raw.variables or raw["deptho"].dims != CELLS or "lon_bnds" not in raw.variables:
        return raw
    lon, lat = (raw[n].values.astype(np.float64) for n in ("lon", "lat"))
    corners = _xyz(*(raw[f"{n}_bnds"].values.astype(np.float64) for n in ("lon", "lat")))     # (y, x, 4, 3)
    # which corner is the north-east one: it lies between a cell and the one north-east of it
    centre = _xyz(lon, lat)

    def nearest(dj, di):
        here, there = centre[1:-1, 1:-1], centre[1 + dj:centre.shape[0] - 1 + dj, 1 + di:centre.shape[1] - 1 + di]
        far = np.linalg.norm(corners[1:-1, 1:-1] - 0.5 * (here + there)[:, :, None], axis=-1)
        return int(np.argmin(np.median(far.reshape(-1, 4), axis=0)))
    ne, nw, sw, se = (corners[:, :, nearest(*at)] for at in ((1, 1), (1, -1), (-1, -1), (-1, 1)))
    depth = np.asarray(raw["deptho"].values, np.float64)
    wet = np.isfinite(depth) & (depth > 0) & (np.abs(depth) < 1e19)
    given = "areacello" in raw.variables and raw["areacello"].dims == CELLS
    area = raw["areacello"].values.astype(np.float64) if given else _triangle(sw, se, ne) + _triangle(sw, ne, nw)
    q_lon, q_lat = np.rad2deg(np.arctan2(ne[..., 1], ne[..., 0])), np.rad2deg(np.arcsin(np.clip(ne[..., 2], -1.0, 1.0)))
    # around the Earth the last cell has the first one behind it, at the fold the same row the other way round
    wrap, fold = joints(lon, q_lon, lat, q_lat, 1)
    at_u = np.concatenate([wet[:, 1:], wet[:, :1] if wrap else wet[:, -1:]], axis=1)
    at_v = np.concatenate([wet[1:], wet[-1:] if fold is None else wet[-1:, ::-1]])
    h, u, v, q = ("yh", "xh"), ("yh", "xq"), ("yq", "xh"), ("yq", "xq")
    ds = xr.Dataset({
        "geolon": (h, lon), "geolat": (h, lat), "geolon_c": (q, q_lon), "geolat_c": (q, q_lat),
        "deptho": (h, np.where(wet, depth, 0.0)), "areacello": (h, area), "wet": (h, wet.astype(float)),
        "dyCu": (u, _arc(se, ne)), "dxCv": (v, _arc(nw, ne)),
        "wet_u": (u, (wet & at_u).astype(float)), "wet_v": (v, (wet & at_v).astype(float))})
    ds.set_close(raw.close)
    return ds
