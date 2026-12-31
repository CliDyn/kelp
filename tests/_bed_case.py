"""A bed in steps for the tests of the bed of a cell: :func:`stair` is a mesh with its currents in
memory, :func:`write_case` one in files and :func:`run_case` a run on it through ``kelp run``.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, Sequence

import numpy as np
import xarray as xr

from kelp.core.io import VelocityField
from kelp.core.mesh import Mesh, find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleState, make_state
from kelp.readers.fesom2 import _elem_level_metadata
from tests import _shelf_case as shelf_case
from tests.test_integrators_diffusion import _build_grid_mesh

LEVELS = shelf_case.LEVELS


class Stair(NamedTuple):
    mesh: Mesh
    vel: VelocityField
    bed: np.ndarray             # (E,) the bed of every element as it was asked for, m
    walk: bool

    def seeds(self, lon, lat, z) -> ParticleState:
        """Particles at these places; with ``walk`` they carry their element."""
        lon, lat, z = (np.array(a, dtype=np.float64) for a in np.broadcast_arrays(
            np.atleast_1d(lon), lat, z))
        state = make_state(lon, lat, z)
        if not self.walk:
            return state
        near = find_nearest_nodes(self.mesh, lon, lat)
        return state.replace(elem=find_containing_elements(self.mesh, lon, lat, near)[0])


def stair(depths, *, layout: str, elem_bed: bool = True, spacing: float = 0.1, walk: bool = False,
          lat0: float = 0.0, levels: Sequence[float] = LEVELS, u: float = 0.1, v: float = 0.0,
          w: float = 0.0) -> Stair:
    """A mesh of right triangles whose bed is given cell by cell.

    Parameters
    ----------
    depths : sequence
        The bed (m) of the columns of cells from west to east, 4 rows of them; or ``(rows, columns)``.
        A cell is two triangles.  A node is as deep as the deepest of its elements.
    layout : str
        ``"node"`` or ``"element"``: where ``u`` and ``v`` lie.  They are 0 in the layers below the bed.
    elem_bed : bool
        Whether the mesh holds the beds of its elements.
    spacing : float
        The width of a cell in degrees; the grid begins at 0 E, ``lat0``.
    walk : bool
        Particles made by :meth:`Stair.seeds` carry their element.
    levels : sequence of float
        The interfaces of the layers.
    u, v, w : float
        The current in the water, ``w`` positive down.
    """
    depths = np.asarray(depths, dtype=np.float64)
    if depths.ndim == 1:
        depths = np.tile(depths, (4, 1))
    rows, columns = depths.shape
    mesh = _build_grid_mesh(spacing * np.arange(columns + 1), lat0 + spacing * np.arange(rows + 1))
    levels = np.array(levels, dtype=np.float64)
    bed = np.repeat(depths.ravel(), 2)
    for k in range(3):
        np.maximum.at(mesh.depth, mesh.elem_nodes[:, k], bed)
    mesh.sigma = levels
    if elem_bed:
        diagnostic = {"zbar_e_bottom": -bed, "nlevels": np.searchsorted(levels, bed) + 1}
        mesh.metadata.update(_elem_level_metadata(diagnostic.get, levels, bed.size))
    wet = levels[:-1, None] < (bed if layout == "element" else mesh.depth)
    vel = VelocityField(u=np.where(wet, float(u), 0.0), v=np.where(wet, float(v), 0.0),
                        eta=np.zeros(mesh.n_nodes), w=np.full((levels.size, mesh.n_nodes), float(w)),
                        uv_layout=layout)
    return Stair(mesh, vel, bed, walk)


def write_case(folder, depths, *, u: float = 0.1, v: float = 0.0, w: float = 0.0,
               layout: str = "node", az=None) -> shelf_case.Shelf:
    """The mesh of ``tests/_shelf_case.py``, 0-2 E and 60-60.4 N in cells of 0.1 degree, with a bed
    of ``len(depths)`` equal steps from west to east, each on the nearest level, and its currents.

    ``w`` as the file holds it, positive up, on every interface; ``layout`` ``"element"`` writes
    ``u`` and ``v`` on the elements, 0 below the bed of each.
    """
    depths = np.asarray(depths, dtype=np.float64)

    def bed(lon, _lat):
        return depths[np.minimum((lon / 2.0 * depths.size).astype(int), depths.size - 1)]

    shelf = shelf_case.build(folder, depth=bed, u=u, az=az, at_centres=True)

    def rewrite(name, change):
        path = shelf.data / f"{name}.fesom.2010.nc"
        old = xr.load_dataset(path)
        path.unlink()
        new = change(old)
        new.to_netcdf(shelf.data / f"{list(new.data_vars)[0]}.fesom.2010.nc",
                      encoding={"time": {"units": "seconds since 2010-01-01"}})

    if w:
        rewrite("w", lambda ds: ds + w)
    if v and layout == "node":
        u_file = xr.load_dataset(shelf.data / "unod.fesom.2010.nc")
        rewrite("vnod", lambda _ds: u_file.rename(unod="vnod") * (v / u))
    if layout == "element":
        last = xr.load_dataset(shelf.mesh)["nlevels"].values - 1
        wet = np.arange(LEVELS.size - 1)[:, None] < last
        for name, speed in (("u", u), ("v", v)):
            rewrite(name + "nod", lambda ds: xr.Dataset(
                {name: (("time", "nz1", "elem"),
                        np.repeat(np.where(wet, speed, 0.0)[None], ds.sizes["time"], axis=0))},
                coords=ds.coords))
    return shelf


def bed_at(depths, lon) -> np.ndarray:
    """The bed (m) of :func:`write_case` at these longitudes: on a line between two steps, within
    the tolerance of the element search, the deeper one."""
    depths = np.asarray(depths, dtype=np.float64)
    step = [np.clip(((np.asarray(lon) + off) / 2.0 * depths.size).astype(int), 0, depths.size - 1)
            for off in (-1e-9, 1e-9)]
    return np.maximum(depths[step[0]], depths[step[1]])


def case_config(folder, shelf, seeds, *, dt: float = 1800.0, n_steps: int = 6, layout: str = "node",
                linear: bool = False, **sections: Any):
    """The configuration of a run on :func:`write_case`; ``linear``: ``mode.uv_vertical: linear``.
    Currents on elements are read by ``leastsq``.  ``seeds`` are rows of longitude, latitude, depth;
    ``sections`` as for ``_shelf_case.config``."""
    mode, numerics = dict(sections.pop("mode", {})), dict(sections.pop("numerics", {}))
    if layout == "element":
        mode = {"var_u": "u", "var_v": "v", **mode}
        numerics = {"uv_interp": "leastsq", **numerics}
    if linear:
        mode["uv_vertical"] = "linear"
    return shelf_case.config(shelf, folder, seeds, dt=dt, n_steps=n_steps, mode=mode,
                             numerics=numerics, **sections)


def run_case(folder, depths, seeds, *, u: float = 0.1, v: float = 0.0, w: float = 0.0, az=None,
             layout: str = "node", shelf=None, **config: Any) -> SimpleNamespace:
    """``kelp run`` of :func:`case_config` on :func:`write_case`, or on ``shelf`` when it is given.

    Returns the variables of the output, with a record after every step, ``out``, the printed text,
    and ``mesh_file``.
    """
    if shelf is None:
        shelf = write_case(folder, depths, u=u, v=v, w=w, layout=layout, az=az)
    ran = shelf_case.kelp("run", case_config(folder, shelf, seeds, layout=layout, **config))
    assert ran.code == 0, ran.err
    with xr.open_dataset(Path(folder) / "tracks.nc", decode_times=False) as ds:
        return SimpleNamespace(out=ran.out, mesh_file=shelf.mesh,
                               **{str(k): ds[k].values for k in ds.variables})
