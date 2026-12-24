"""A small reader of an invented C-grid model, for ``tests/test_side_reader_contract.py``.

The model stores its speeds on the WEST (``U``) and SOUTH (``V``) side of a cell.
Its grid is a mosaic of four square tiles, each with rows and columns of its own
direction; :data:`JOINTS` says which edges of two tiles are one line of water::

        +-----------+-----------+
        |  tile 1   |   tile 3  |      +xi / +eta of the tiles:
        |        W -|- N        |        0: east  / north
        |     N     |     W     |        1: west  / south
        +-----|-----+-----|-----+        2: south / east
        |     N     |     W     |        3: north / west
        |        E -|- S        |
        |  tile 0   |   tile 2  |
        +-----------+-----------+

Every array has the dimensions ``(tile, y, x)`` with the points of both edges, so
a joint is stored twice, with opposite signs where the axes turn round (tiles
0/1 and 2/3).  The record of a joint is taken from the tile named first.

The reader is what ``kelp.readers`` asks for and nothing more: ``load_mesh``,
``open_dataset``, ``read_velocities`` and, for sampling, ``read_scalar_fields``;
``read_velocities`` hands over a field of ``A_z`` (``(time, zi, tile, y, x)``, at the
interfaces) when the run has one.
The data file holds the bathymetry too, and the sides are numbered again for every record;
a file of the sea ice (``SideStreams``) has none, and the numbers kept in
``mesh.reader_data`` serve.  A reader for real output takes them from there always.
"""
from typing import NamedTuple

import numpy as np
import xarray as xr

from kelp.core.config import az_kick_runs
from kelp.core.io import VelocityField
from kelp.core.mesh import Mesh, build_node_to_elems, build_search
from kelp.core.side_grid import SideGrid, ZLevelSides, check_side_grid
from kelp.readers._declare import ReaderDeclaration
from kelp.readers._sides import (SideStreams, az_at_interfaces, compact_sides, gather,
                                 refuse_speeds_on_land, velocity_names, w_from_side_fluxes)

DECLARATION = ReaderDeclaration(velocity_layout=lambda options: "side",
                                var_az=lambda options: None)

#: (tile, edge) that owns the points, (tile, edge) of their copies, the sign between
#: their axes; the points of the two edges run in opposite order at every joint
JOINTS = ((0, "N", 1, "N", -1), (0, "E", 2, "S", 1), (1, "W", 3, "N", 1), (2, "W", 3, "W", -1))
EDGE = {"W": np.s_[:, 0], "E": np.s_[:, -1], "S": np.s_[0], "N": np.s_[-1]}


class Topology(NamedTuple):
    cells: np.ndarray           # (E,) file position of every cell, the wet ones first
    corners: np.ndarray         # (E, 4) file positions of the corners SW, SE, NE, NW
    cell_sides: np.ndarray
    cell_side_sign: np.ndarray
    points: np.ndarray          # (S,) file position of every side: all of U, then all of V
    side_levels: np.ndarray     # (S,) open levels, 0 = land on one side


def topology(levels: np.ndarray) -> Topology:
    """Cells, corners and sides from the wet levels ``(tile, y, x)``."""
    nt, n = levels.shape[:2]
    u = np.arange(nt * n * (n + 1)).reshape(nt, n, n + 1)
    v = u.size + np.arange(u.size).reshape(nt, n + 1, n)
    c = np.arange(nt * (n + 1) ** 2).reshape(nt, n + 1, n + 1)
    su, sv = np.ones_like(u), np.ones_like(v)
    ids, signs = {"W": u, "E": u, "S": v, "N": v}, {"W": su, "E": su, "S": sv, "N": sv}
    for a, ea, b, eb, sign in JOINTS:
        ids[eb][b][EDGE[eb]] = ids[ea][a][EDGE[ea]][::-1]
        signs[eb][b][EDGE[eb]] = sign
        c[b][EDGE[eb]] = c[a][EDGE[ea]][::-1]

    def per_cell(*parts):
        return np.stack(parts, axis=-1).reshape(-1, 4)
    points = per_cell(u[:, :, :-1], u[:, :, 1:], v[:, :-1], v[:, 1:])
    sign = per_cell(su[:, :, :-1], su[:, :, 1:], sv[:, :-1], sv[:, 1:])
    corners = per_cell(c[:, :-1, :-1], c[:, :-1, 1:], c[:, 1:, 1:], c[:, 1:, :-1])
    lev = levels.reshape(-1)
    cells = np.argsort(lev == 0, kind="stable")
    n_wet = int(np.count_nonzero(lev))
    sides, side_sign, used = compact_sides(points[cells[:n_wet]], sign[cells[:n_wet]],
                                           lev.size - n_wet)
    # a side is open down to the shallower of its cells; past an open edge there is none
    open_to = np.full(2 * u.size, np.iinfo(np.int32).max)
    np.minimum.at(open_to, points, lev[:, None])
    return Topology(cells, corners[cells], sides, side_sign, used, open_to[used])


def _numbers(ds, mesh) -> Topology:
    return topology(ds["levels"].values) if "levels" in ds else mesh.reader_data


def _flat(ds, name: str) -> np.ndarray:
    """``(..., tile, y, x)`` -> ``(..., points)``."""
    a = ds[name].values
    return a.reshape(a.shape[:-3] + (-1,))


class SideReader(SideStreams):
    """2-D and, with layer thicknesses ``dz`` in the grid file, 3-D."""

    @staticmethod
    def load_mesh(mesh_cfg) -> Mesh:
        if mesh_cfg.rotation is not None or mesh_cfg.crop_bbox is not None:
            raise ValueError("this reader has no mesh.rotation and no mesh.crop_bbox")
        with xr.open_dataset(mesh_cfg.meshpath) as ds:
            t = topology(ds["levels"].values)
            nodes, elem = np.unique(t.corners, return_inverse=True)
            elem = elem.reshape(-1, 4).astype(np.int32)
            lon, lat = _flat(ds, "corner_lon")[nodes], _flat(ds, "corner_lat")[nodes]
            lev = _flat(ds, "levels")[t.cells].astype(np.int32)
            n_wet = int(np.count_nonzero(lev))
            width = np.concatenate([_flat(ds, "u_width"), _flat(ds, "v_width")])[t.points]
            area, zw, vertical = np.empty(0), np.empty(0), None
            if "dz" in ds:
                dz, area = ds["dz"].values, _flat(ds, "area")[t.cells]
                zw = np.r_[0.0, np.cumsum(dz)]
                bottom = np.where(lev > 0, _flat(ds, "bottom_dz")[t.cells], 0.0)
                # the thickness of a side at the lowest level it is open: the smaller of its cells
                kb = np.where(t.side_levels > 0, t.side_levels - 1, -1).astype(np.int32)
                k = kb[t.cell_sides[:n_wet]]
                own = np.where(k == lev[:n_wet, None] - 1, bottom[:n_wet, None], dz[k])
                thick = np.full(kb.size, np.inf)
                np.minimum.at(thick, t.cell_sides[:n_wet], own)
                vertical = ZLevelSides(zw, bottom, kb, thick, "shrunk")
        n2e, count = build_node_to_elems(nodes.size, elem)
        mesh = Mesh(name="mosaic", nodes_lon=lon, nodes_lat=lat, depth=np.zeros(nodes.size),
                    elem_nodes=elem, elem_center_lon=lon[elem].mean(1),
                    elem_center_lat=lat[elem].mean(1), node_to_elems=n2e,
                    node_to_elems_count=count, sigma=zw)
        mesh.sides = SideGrid(t.cell_sides, t.cell_side_sign, width, area, lev, n_wet,
                              t.side_levels == 0, vertical)
        check_side_grid(mesh.sides, elem)
        build_search(mesh)
        mesh.reader_data = t
        return mesh

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None):
        if v_path or w_path:
            raise ValueError("this model writes one file: data.ncinput_v and ncinput_w must be empty")
        return xr.open_dataset(path)

    @staticmethod
    def _open_stream_file(path):
        return xr.open_dataset(path, decode_times=False)

    @staticmethod
    def _stream_shapes(mesh, role):
        nt = 1 + max(max(a, b) for a, _, b, _, _ in JOINTS)
        n = round((mesh.n_elements / nt) ** 0.5)
        return [(nt, n + (role == "v"), n + (role == "u"))]

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False) -> VelocityField:
        rec, t = ds.isel(time=timestep), _numbers(ds, mesh)
        pair = ("u", "v") if keep_gaps else ("U", "V")
        u = np.atleast_2d(gather(np.concatenate([_flat(rec, n) for n in pair], axis=-1), t.points))
        u = u.astype(np.float32 if velocity_float32 else np.float64)
        if keep_gaps:
            refuse_speeds_on_land(u[0, t.side_levels == 0], velocity_names(mode_cfg))
        u[np.arange(u.shape[0])[:, None] >= t.side_levels] = 0.0       # land holds no number
        three_d, az = mode_cfg is not None and mode_cfg.Fdrift3D, None
        if az_kick_runs(diffusion) and diffusion.var_az:
            az = az_at_interfaces(gather(_flat(rec, diffusion.var_az), t.cells[:mesh.sides.n_wet]),
                                  mesh.sides, diffusion.var_az, str(rec["time"].values))
        return VelocityField(
            u=u if three_d else u[0], v=np.empty(0, u.dtype), eta=np.zeros(mesh.n_nodes),
            w=w_from_side_fluxes(u, mesh.sides).astype(u.dtype) if three_d else None,
            az=az, uv_layout="side", scalars=SideReader.read_scalar_fields(
                ds, timestep, mesh, sample_vars, mode_cfg) if sample_vars else None)

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None) -> dict:
        t, lev, out = _numbers(ds, mesh), mesh.sides.cell_levels, {}
        for name in varnames:
            a = np.atleast_2d(gather(_flat(ds.isel(time=timestep), name), t.cells))
            a[np.arange(a.shape[0])[:, None] >= lev] = np.nan
            out[name] = a if mode_cfg is not None and mode_cfg.Fdrift3D else a[0]
        return out
