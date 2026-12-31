"""The mesh of an FVCOM run from one of its output files: triangles, bathymetry, sigma levels, and
what turns speeds along the axes of a projection to east and north."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Optional

import netCDF4
import numpy as np

from ...core.mesh import Mesh, build_node_to_elems, build_search
from ...numerics.sigma_nodes import nominal_table
from .._w_source import w_from_flow
from ._continuity import Boxes, boxes

HEAD = "FVCOM reader"
#: radius of the earth in the model (``mod_main.F``, REARTH), metres
REARTH = 6_371_000.0
#: the largest difference of one sigma level between nodes that is still one table for all of them
#: (the files hold it in single precision)
SAME_TABLE = 1.0e-6
#: how far the ends of the levels of a node may miss 0 and -1: they are sums in single precision
ENDS = 1.0e-5
#: the lon/lat step loses its accuracy beyond this latitude
POLE_WARN_LAT = 88.0


@dataclass(frozen=True)
class FvcomGrid:
    """What the reader keeps of the mesh file (``Mesh.reader_data``).

    Attributes
    ----------
    n_layers : int
        Sigma layers; 0 for a file without them.
    one_table : bool
        The sigma levels are the same at all nodes.
    turn : np.ndarray (4, E), optional
        ``east = turn[0] u + turn[1] v``, ``north = turn[2] u + turn[3] v`` for speeds along the axes
        of the projection of the model; None where the file has no positions ``x`` and ``y``.
    moving_bed : bool
        The model moves the bed (``h_morpho``).
    thinnest : float, optional
        The least water (m) over a wet node in the first record of the file.
    boxes : Boxes, optional
        The boxes around the nodes, with ``mode.w_source: continuity``.
    """
    n_layers: int
    one_table: bool
    turn: Optional[np.ndarray]
    moving_bed: bool
    thinnest: Optional[float]
    boxes: Optional[Boxes] = None


def _wrapped(d):
    return (d + 180.0) % 360.0 - 180.0


def _turn(x, y, lon, lat, lat_centre, r_earth: float) -> Optional[np.ndarray]:
    """The coefficients of ``SETUP_UV_PROJECTION`` (``mod_vector_projection.F``); None where ``x`` and
    ``y`` are no positions (all 0 in files of a run in longitude and latitude)."""
    x2, x3, y2, y3 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]
    lon2, lon3 = _wrapped(lon[:, 1] - lon[:, 0]), _wrapped(lon[:, 2] - lon[:, 0])
    lat2, lat3 = lat[:, 1] - lat[:, 0], lat[:, 2] - lat[:, 0]
    area = x2 * y3 - x3 * y2
    if np.any(area == 0):
        return None
    metres = r_earth * np.pi / 180.0 / area
    cos = np.cos(np.deg2rad(lat_centre))
    return np.array([metres * cos * (lon2 * y3 - lon3 * y2), -metres * cos * (lon2 * x3 - lon3 * x2),
                     metres * (lat2 * y3 - lat3 * y2), -metres * (lat2 * x3 - lat3 * x2)])


def _triangles(nc, path, n_nodes: int) -> np.ndarray:
    """``(E, 3)`` from 0.  The model counts from 1 in both layouts it writes, also where the
    attribute ``start_index`` says something else."""
    name = next((n for n in ("nv", "grid1") if n in nc.variables), None)
    if name is None:
        raise ValueError(f"{HEAD}: {path} holds no triangles (nv); give as mesh.meshpath an output file of the "
                         "run")
    nv = np.asarray(nc[name][:], dtype=np.int64)
    if nc[name].dimensions[-1] == "nele":
        nv = nv.T
    if nv.ndim != 2 or nv.shape[1] != 3 or nv.min() < 1 or nv.max() > n_nodes:
        raise ValueError(f"{HEAD}: {name} of {path} {nv.shape} does not hold three nodes of 1 … {n_nodes} for "
                         "each triangle")
    return np.ascontiguousarray(nv - 1).astype(np.int32)


def _thinnest_water(nc, h) -> Optional[float]:
    if "zeta" not in nc.variables or not nc["zeta"].shape[0]:
        return None
    water = h + np.asarray(nc["zeta"][0], dtype=np.float64)
    if "wet_nodes" in nc.variables:
        water = water[np.asarray(nc["wet_nodes"][0]) > 0]
    return float(water.min()) if water.size else None


def _refuse_layers(grid: FvcomGrid, table, mode_cfg, path) -> None:
    """The refusals of the layers a run asks for."""
    three_d = bool(getattr(mode_cfg, "Fdrift3D", False))
    layer = getattr(mode_cfg, "sigma_layer", None)
    if (three_d or getattr(mode_cfg, "sigma_mean", False)) and not grid.n_layers:
        raise ValueError(f"{HEAD}: {path} holds no sigma levels (siglev), which this run needs; give as "
                         "mesh.meshpath an output file with them")
    if layer is not None and grid.n_layers and not 0 <= layer < grid.n_layers:
        raise ValueError(f"{HEAD}: mode.sigma_layer: {layer} is none of the {grid.n_layers} layers, counted from "
                         "0 at the surface")
    if three_d and grid.moving_bed:
        raise ValueError(f"{HEAD}: the bed moves in this run of the model (h_morpho); a 3-D run needs a bed at "
                         "rest. Valid: a 2-D run (mode.Fdrift3D: false)")
    if grid.one_table:
        ends = (table[0, 0], table[-1, 0]) if grid.n_layers else (0.0, -1.0)
        if three_d and (abs(ends[0]) > SAME_TABLE or abs(ends[1] + 1.0) > SAME_TABLE
                        or np.any(np.diff(table[:, 0]) >= 0)):
            raise ValueError(f"{HEAD}: siglev of {path} does not go from 0 at the surface down to -1 at the bed")
        return
    if getattr(mode_cfg, "sigma_mean", False):
        raise ValueError(f"{HEAD}: mode.sigma_mean needs the same sigma levels at all nodes, and here they differ. "
                         "Valid: mode.var_u: ua and mode.var_v: va, the mean over the depth that the model writes")


def _levels_of_nodes(table, path) -> np.ndarray:
    """``Mesh.sigma_nodes`` from ``siglev``; refuses a node whose levels do not go from 0 down to -1."""
    wrong = ((np.abs(table[0]) > ENDS) | (np.abs(table[-1] + 1.0) > ENDS)
             | np.any(np.diff(table, axis=0) >= 0, axis=0))
    if wrong.any():
        raise ValueError(f"{HEAD}: siglev of {path} does not go from 0 at the surface down to -1 at the bed at "
                         f"node {int(np.argmax(wrong)) + 1}")
    levels = np.ascontiguousarray(1.0 + table)
    levels[0], levels[-1] = 1.0, 0.0
    return levels


def load(path, mode_cfg=None, r_earth: Optional[float] = None) -> Mesh:
    """The mesh of ``path``.

    Raises
    ------
    ValueError
        No triangles or no positions on the earth; layers this run cannot use
        (:func:`_refuse_layers`).
    """
    with netCDF4.Dataset(str(path)) as nc:
        nc.set_auto_mask(False)

        def read(name):
            return np.asarray(nc[name][:], dtype=np.float64) if name in nc.variables else None

        lon, lat, h, x, y, lonc, latc, table = map(read, ("lon", "lat", "h", "x", "y", "lonc", "latc", "siglev"))
        if lon is None or lat is None or not (np.any(lon) or np.any(lat)) or np.abs(lat).max() > 90:
            raise ValueError(f"{HEAD}: {path} holds no longitude and latitude of the nodes (lon, lat): a run on a "
                             "plane without a place on the earth cannot be used")
        if h is None:
            raise ValueError(f"{HEAD}: {path} holds no bathymetry (h)")
        tri = _triangles(nc, path, lon.size)
        moving_bed, thinnest = "h_morpho" in nc.variables, _thinnest_water(nc, h)
    if np.abs(lat).max() > POLE_WARN_LAT:
        warnings.warn(f"the mesh reaches the latitude {np.abs(lat).max():.2f}; steps in longitude and latitude "
                      "lose their accuracy near the pole", RuntimeWarning, stacklevel=2)
    if lon.max() >= 180.0:
        lon = _wrapped(lon)
    clon, clat = lon[tri], lat[tri]
    lonc = clon[:, 0] + _wrapped(clon - clon[:, :1]).mean(axis=1) if lonc is None else lonc
    latc = clat.mean(axis=1) if latc is None else latc
    n_layers = 0 if table is None else table.shape[0] - 1
    grid = FvcomGrid(
        n_layers=n_layers, one_table=not n_layers or bool(np.ptp(table, axis=1).max() <= SAME_TABLE),
        turn=None if x is None or y is None else _turn(x[tri], y[tri], clon, clat, latc, r_earth or REARTH),
        moving_bed=moving_bed, thinnest=thinnest)
    _refuse_layers(grid, table, mode_cfg, path)
    if w_from_flow(mode_cfg):
        grid = replace(grid, boxes=boxes(lon, lat, latc, tri, table))
    sigma = 1.0 + table[:, 0] if n_layers and grid.one_table else np.zeros(1)
    if sigma.size > 1 and abs(sigma[-1]) <= SAME_TABLE:
        sigma[-1] = 0.0
    nodes = None
    # a 2-D run takes one layer by its number and needs no table
    if not grid.one_table and (mode_cfg is None or getattr(mode_cfg, "Fdrift3D", False)):
        nodes = _levels_of_nodes(table, path)
        sigma = nominal_table(n_layers + 1)
    n2e, n2e_count = build_node_to_elems(lon.size, tri)
    mesh = Mesh(name="fvcom", nodes_lon=lon, nodes_lat=lat, depth=h, elem_nodes=tri,
                elem_center_lon=_wrapped(lonc), elem_center_lat=latc, node_to_elems=n2e,
                node_to_elems_count=n2e_count, sigma=sigma, sigma_nodes=nodes, vertical_coord="sigma",
                r_earth=r_earth or REARTH, metadata={"path": str(path)}, reader_data=grid)
    build_search(mesh)
    return mesh
