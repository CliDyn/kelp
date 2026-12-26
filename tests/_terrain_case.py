"""A small C-grid whose layers follow the bottom: its files, and a reader of them.

The water is NY x NX cells inside a frame of land, on the sphere at the equator.  The layers come
from the transform of Shchepetkin and McWilliams (2005) with a critical depth ``hc``::

    depth(sigma) = h (hc |sigma| + h C(sigma)) / (hc + h)

so with ``hc > 0`` they are not the same parts of every column.  A side is as thick as the mean of
its two cells.  :func:`grid` gives the thicknesses on the raster, :func:`write` the files,
:class:`TerrainReader` reads them, :func:`mesh_of` is its mesh without a file.
"""
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import xarray as xr

from kelp.core.config import az_kick_runs
from kelp.core.io import VelocityField
from kelp.core.side_grid import MovingLayers
from kelp.readers._declare import ReaderDeclaration
from kelp.readers._raster import RasterGrid, build_raster_mesh
from kelp.readers._sides import (SideStreams, az_at_interfaces, close_surface, follow_the_bottom, gather, side_stretch,
                                 w_from_side_fluxes)

DECLARATION = ReaderDeclaration(velocity_layout=lambda options: "side",
                                vertical=lambda options: "terrain", var_az=lambda options: None)
D = 0.01                            # size of a cell (deg)
M = 111120.0 * D                    # the same (m) at the equator


class Grid(NamedTuple):
    """Rasters ``(ny, nx)`` of the corners; cell (j, i) has corner (j, i) in its south-west."""
    lon: np.ndarray
    lat: np.ndarray
    wet: np.ndarray
    cell_h: np.ndarray              # (K, ny, nx) m, layer 0 at the top
    h_u: np.ndarray                 # (K, ny, nx) m, west sides
    h_v: np.ndarray                 # (K, ny, nx) m, south sides


def layers(h, K: int, hc: float) -> np.ndarray:
    """Thickness (m) of ``K`` layers, the top one first, ``(K,) + h.shape``; crowded at the top."""
    s = np.linspace(0.0, 1.0, K + 1).reshape((-1,) + (1,) * np.ndim(h))
    stretched = (1.0 - np.cosh(3.0 * s)) / (1.0 - np.cosh(3.0))
    return np.diff(h * (hc * s + h * stretched) / (hc + h), axis=0)


def grid(h, K: int = 5, hc: float = 20.0) -> Grid:
    """The grid of the depths ``h (NY, NX)`` of the water; 0 is land."""
    h = np.pad(np.asarray(h, float), ((1, 2), (1, 2)))
    wet = h > 0
    lat, lon = D * np.mgrid[:h.shape[0], :h.shape[1]]
    cell = layers(np.where(wet, h, 5.0), K, hc)
    h_u, h_v = cell.copy(), cell.copy()
    h_u[:, :, 1:] = 0.5 * (cell[:, :, 1:] + cell[:, :, :-1])
    h_v[:, 1:] = 0.5 * (cell[:, 1:] + cell[:, :-1])
    return Grid(lon, lat - D * h.shape[0] / 2, wet, cell, h_u, h_v)


def mesh_of(g: Grid):
    """Mesh of ``g`` and the numbers of its cells and sides in the raster."""
    ny, nx = g.wet.shape
    has = np.zeros((ny, nx), bool)
    has[:-1, :-1] = True
    lat_mid = g.lat + 0.5 * D
    raster = RasterGrid(g.lon, g.lat, False, has, g.wet, np.ones((ny, nx), bool),
                        np.full((ny, nx), M), M * np.cos(np.deg2rad(g.lat)),
                        M * M * np.cos(np.deg2rad(lat_mid)), None)
    wet = g.wet.reshape(-1)

    def columns(cells, u, v):
        ones = [wet[cells], wet[u] & wet[u - 1], wet[v] & wet[v - nx]]
        return [(a.astype(np.int32), a.astype(float)) for a in ones]
    mesh, ids = build_raster_mesh(raster, "slope", "slope", columns)
    follow_the_bottom(mesh, gather(g.cell_h.reshape(len(g.cell_h), -1), ids.cells),
                      gather(np.concatenate([a.reshape(len(a), -1) for a in (g.h_u, g.h_v)], axis=1),
                             ids.used))
    mesh.reader_data, mesh.raster_shape = ids, (ny, nx)
    return mesh, ids


def on_sides(u, v, ids) -> np.ndarray:
    """Rasters ``([K,] ny, nx)`` of U and V -> ``(K, S)``, 0 on land."""
    out = gather(np.concatenate([a.reshape(-1, a.shape[-2] * a.shape[-1])
                                 for a in (u, v)], axis=1), ids.used)
    return np.where(ids.side_levels > 0, out, 0.0)


def write(folder, g: Grid, u, v, *, stretch=None, seconds=3600.0, units=None, **scalars) -> None:
    """``grid.nc`` and ``data.nc``: speeds and scalars ``(time, K, ny, nx)``, ``J`` ``(time, ny, nx)``;
    a scalar with ``K + 1`` levels lies on the interfaces; ``units``: name -> units of a scalar."""
    folder = Path(folder)
    xr.Dataset({n: (("z", "y", "x")[3 - a.ndim:], a) for n, a in g._asdict().items()}
               ).to_netcdf(folder / "grid.nc")
    fields = {n: np.asarray(a, float) for n, a in {"U": u, "V": v, **scalars}.items()}
    data = {n: (("time", "z" if a.shape[1] == len(g.cell_h) else "zi", "y", "x"), a,
                {"units": units[n]} if n in (units or {}) else {}) for n, a in fields.items()}
    if stretch is not None:
        data["J"] = ("time", "y", "x"), stretch
    time = np.datetime64("2020-01-01", "ns") + np.arange(len(u)) * np.timedelta64(int(seconds), "s")
    xr.Dataset(data, coords={"time": time}).to_netcdf(folder / "data.nc")


class TerrainReader(SideStreams):
    """What ``kelp.readers`` asks for and nothing more."""

    @staticmethod
    def load_mesh(mesh_cfg):
        with xr.open_dataset(mesh_cfg.meshpath) as ds:
            return mesh_of(Grid(*(ds[n].values for n in Grid._fields)))[0]

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None):
        return xr.open_dataset(path)

    @staticmethod
    def _open_stream_file(path):
        return xr.open_dataset(path, decode_times=False)

    @staticmethod
    def _stream_shapes(mesh, role):
        return [mesh.raster_shape]

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None):
        moving = MovingLayers("layer", float(ds["J"].min()), float(ds["J"].max())) if "J" in ds else None
        mesh.sides = replace(mesh.sides, moving=moving)

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None,
                        velocity_float32=False, keep_gaps=False):
        rec, ids, stretch = ds.isel(time=timestep), mesh.reader_data, None
        u = on_sides(*(rec[n].values for n in (("u", "v") if keep_gaps else ("U", "V"))), ids)
        three_d = mode_cfg is not None and mode_cfg.Fdrift3D
        if three_d and "J" in ds:
            stretch = np.ones(mesh.n_elements)
            n = mesh.sides.n_wet
            stretch[:n] = rec["J"].values.reshape(-1)[ids.cells[:n]]
            u *= side_stretch(stretch, mesh.sides, "layer", weights=np.ones(mesh.n_elements))
        w = w_from_side_fluxes(u, mesh.sides) if three_d else None
        if stretch is not None:
            w = close_surface(w, mesh.sides)
        az = None
        if az_kick_runs(diffusion) and diffusion.var_az:
            a = rec[diffusion.var_az].values
            az = az_at_interfaces(gather(a.reshape(len(a), -1), ids.cells[:mesh.sides.n_wet]), mesh.sides,
                                  diffusion.var_az, str(timestep))
        kind = np.float32 if velocity_float32 else np.float64
        return VelocityField(
            u=(u if three_d else u[0]).astype(kind), v=np.empty(0, kind), eta=np.zeros(mesh.n_nodes),
            w=None if w is None else w.astype(kind), uv_layout="side", stretch=stretch, az=az,
            scalars=TerrainReader.read_scalar_fields(ds, timestep, mesh, sample_vars, mode_cfg)
            if sample_vars else None)

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None):
        out = {}
        for name in varnames:
            a = ds[name].isel(time=timestep).values
            a = gather(a.reshape(-1, a.shape[-2] * a.shape[-1]), mesh.reader_data.cells)
            a[:, mesh.sides.n_wet:] = np.nan
            out[name] = a if mode_cfg is not None and mode_cfg.Fdrift3D else a[0]
        return out
