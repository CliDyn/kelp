"""Water whose layers move, for the tests of moving layers on C-grids: velocity records in memory
(:func:`flow`) and a set of model files (:func:`nemo_files`).

Both use the closed basin of ``tests.test_nemo_cgrid3d._box``: ``(NY, NX) = (6, 10)`` cells of
``D`` = 0.1 degrees at the equator, wet for ``j = 1 .. 4`` and ``i = 1 .. 8``, ``K`` = 5 layers of
``DZ`` = 10 m at rest.  A cell is ``D (i - 1) < lon < D i``, ``D (j - 1) < lat < D j``.

The motion is a seesaw.  In the western half (``i <= 4``, ``lon < 0.4``) the surface rises and all
cells are stretched alike; in the eastern half it falls so that the water of every row stays the
same.  The stretch ``J`` of a cell is its thickness divided by that at rest, one factor per column.

Speeds are transports: ``u'`` = speed times the thickness of the side now over that at rest.
Then ``F_0``, the sum of the outflow of a cell over its area, gives ``dJ/dt = -F_0 / H0``.
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np

from kelp.core.io import VelocityField
from kelp.readers._sides import w_from_side_fluxes
from tests.test_nemo_cgrid import _field, _grid, _widths
from tests.test_nemo_cgrid3d import (D, DZ, K, NX, NY, ZW, _box, _face_levels, _on_raster,
                                     _write_case, _zps)

#: the last column of the western half
WEST = 4


class _Basin(NamedTuple):
    """The geometry at rest on the raster, and the seesaw of 1/s in the west."""
    levels: np.ndarray      # (NY, NX) wet levels
    wet: np.ndarray         # (NY, NX)
    area: np.ndarray        # (NY, NX) m^2
    e3t: np.ndarray         # (K, NY, NX) m, 0 below the floor
    e3u: np.ndarray         # (K, NY, NX) m of the east side of T(j, i), 0 where it is closed
    e3v: np.ndarray         # (K, NY, NX) m of the north side, 0 where it is closed
    e2u: np.ndarray         # (NY, NX) m, width of the east side
    e1v: np.ndarray         # (NY, NX) m, width of the north side
    pattern: np.ndarray     # (NY, NX) dJ/dt: 1 in the west, below 0 in the east, 0 on land
    across: np.ndarray      # (NY, NX) m^3 through the east side of T(j, i) that makes it


def _basin(levels, bottom) -> _Basin:
    """``levels`` (NY, NX) int, ``bottom`` (NY, NX) m: thickness of the lowest wet cell."""
    (flon, flat), _ = _grid(NY, NX)
    e2u, e1v = _widths(flon, flat)
    k = np.arange(K)[:, None, None]
    e3t, e3u, e3v = _zps(levels, bottom)
    open_ = _face_levels(levels)
    e3t, e3u, e3v = (np.where(k < n, e3, 0.0) for n, e3 in
                     ((levels, e3t), (open_["U"], e3u), (open_["V"], e3v)))
    wet, area = levels > 0, e2u * e1v
    assert wet[1:-1, 1:-1].all() and np.count_nonzero(wet) == (NY - 2) * (NX - 2), "an island"
    water = area * e3t.sum(axis=0)
    west = np.arange(NX) <= WEST
    fall = (water * west).sum(axis=1)[1:-1] / (water * ~west).sum(axis=1)[1:-1]
    pattern = np.zeros((NY, NX))
    pattern[1:-1] = np.where(west, 1.0, -fall[:, None])
    pattern *= wet
    across = -np.cumsum(water * pattern, axis=1)
    across[:, NX - 2:] = 0.0                                  # the closed east wall
    return _Basin(levels, wet, area, e3t, e3u, e3v, e2u, e1v, pattern, across)


class Flow(NamedTuple):
    """The two records of :func:`flow` around one interval."""
    first: VelocityField
    second: VelocityField
    seconds: float
    #: (E,) 1/s, ``(second.stretch - first.stretch) / seconds``
    rate: np.ndarray


def flow(mesh, ds_dt, layer=None, *, start=1.0, seconds=3600.0) -> Flow:
    """Two records between which the layers of a basin move.

    Parameters
    ----------
    mesh : Mesh
        The mesh of ``tests.test_nemo_cgrid3d._box`` (its first result), with any ``nlev``,
        ``e3b`` and ``partial`` that leave no island.
    ds_dt : float
        ``dJ/dt`` (1/s) of the cells in the west; positive: their surface rises.
    layer : int or None
        None: the water comes in over the whole depth, with one speed ``u'`` on all open levels
        of a side.  Else the level (0 = top) through which all of it comes; every wet column
        needs more levels than ``layer``.
    start : float or np.ndarray, (E,)
        ``J`` of the wet cells at the first record.  To go on after a pair ``p`` with another
        rate: ``flow(mesh, other, start=p.second.stretch)``.
    seconds : float
        From the first record to the second (s): ``dt_to_next`` of a step that starts at the
        first, with ``first`` as ``vel`` and ``second`` as ``vel_next``.

    Returns
    -------
    Flow
        ``first`` and ``second`` are float64 ``VelocityField`` of layout ``"side"``: ``u``
        ``(K, S)`` m/s, which is ``u'``; ``w`` ``(K+1, E)`` m/s, positive down, through the
        moving interfaces; ``stretch`` ``(E,)``, 1 in dry cells; ``eta`` ``(N,)`` zeros, ``v`` empty.

    Notes
    -----
    Guaranteed (``test_moving_layers_core.py::test_flow_keeps_its_promises``):

    - ``J`` is linear between the records: ``u`` and ``w`` are the same in both, so
      ``dJ/dt = rate`` at every instant.  In the west ``J`` is one number, to the last bit.
    - ``w[0]`` is exactly 0, and ``w`` is exactly 0 at and below the floor of a cell.
    - Every layer of every cell keeps its budget: ``area h0 dJ/dt`` = inflow through the sides
      (``u' width h0_side``) + ``area (w[k] - w[k+1])``, ``h0`` the thickness at rest.
    - With ``layer=None`` and columns of equal thickness (the default ``_box``) ``w`` is 0 to
      rounding: a particle keeps its fractional level.
    """
    sides = mesh.sides
    n, zl = sides.n_wet, sides.vertical
    b = _basin(_on_raster(mesh, sides.cell_levels).astype(int), _on_raster(mesh, zl.cell_bottom_e3))
    through = b.e3u
    if layer is not None:
        assert (b.levels[b.wet] > layer).all(), f"a column has no level {layer}"
        through = np.where(np.arange(K)[:, None, None] == layer, b.e3u, 0.0)
    column = through.sum(axis=0)
    speed = np.divide(ds_dt * b.across, b.e2u * column, out=np.zeros((NY, NX)), where=column > 0)
    u = np.where(through > 0, speed, 0.0)
    vel = _field(mesh, u, np.zeros_like(u))

    # the flow through the moving interfaces: nothing passes the surface
    f = w_from_side_fluxes(vel.u, sides)[:, :n]
    levels = sides.cell_levels[:n]
    floor = zl.zw[levels - 1] + zl.cell_bottom_e3[:n]
    above = np.arange(K + 1)[:, None] < levels
    vel.w = np.zeros((K + 1, mesh.n_elements))
    vel.w[:, :n] = np.where(above, f - (1.0 - zl.zw[:, None] / floor) * f[0], 0.0)

    rate, first = np.zeros(mesh.n_elements), np.ones(mesh.n_elements)
    rate[:n] = ds_dt * b.pattern.reshape(-1)[mesh.reader_data.cells[:n]]
    first[:n] = np.broadcast_to(start, mesh.n_elements)[:n]
    second = first + float(seconds) * rate
    assert (second > 0).all(), "a column runs dry before the second record"

    def record(stretch):
        return VelocityField(u=vel.u, v=vel.v, eta=vel.eta, w=vel.w, uv_layout="side", stretch=stretch)
    return Flow(record(first), record(second), float(seconds), rate)


class NemoFiles(NamedTuple):
    """What :func:`nemo_files` wrote, and the truth behind it (rasters of the files)."""
    data: str               # the grid_T file: data.ncinput
    mesh: str               # the mesh mask: mesh.meshpath
    stretch: np.ndarray     # (records, NY, NX) J of the cells, 1 on land
    u: np.ndarray           # (records, K, NY, NX) m/s, u' of the U points
    v: np.ndarray           # (records, K, NY, NX) m/s, u' of the V points


def nemo_files(folder, *, stretch, side="files", records=3, seconds=3600.0, current=0.2,
               nlev=None, e3b=None) -> NemoFiles:
    """Write ``E_grid_T.nc``, ``E_grid_U.nc``, ``E_grid_V.nc`` and ``mesh_mask.nc`` with a tide.

    Parameters
    ----------
    folder : path
        An existing folder without such files.
    stretch : float, sequence of ``records`` floats, or None
        ``J`` of the western cells at each record; the eastern cells follow from the volume of
        their row.  One number at all records gives layers that stand still.  None: layers at
        rest and no ``e3t`` in grid_T.
    side : "files" or None
        ``"files"``: grid_U and grid_V hold ``e3u`` and ``e3v``, the thickness at rest times the
        SMALLER ``J`` of the two cells: on purpose the result of no averaging rule.  None (and
        always when ``stretch`` is None): they hold none, and the speeds belong to the layer rule,
        a side is thicker than at rest by the area mean of the change of its two cells, level
        by level.
    records : int
        Number of records, from 2020-01-01 00:00.
    seconds : float
        From one record to the next.
    current : float
        Fastest speed (m/s, at rest) of a steady gyre that fills the basin and carries as much
        water out of every column as into it; it goes on where the tide stops.
    nlev : np.ndarray, (NY, NX) int, or None
        Wet levels of the columns (default ``K``); no island.
    e3b : np.ndarray, (NY, NX) m, or None
        Thickness of the lowest wet cells at rest (default ``DZ``).

    Returns
    -------
    NemoFiles

    Notes
    -----
    Contents: ``uo``, ``vo`` (m/s, the speeds of the model, not ``u'``; 0 on land) and ``thetao``
    (the number of the layer, 0 = top) on ``(time_counter, depth, y, x)``; ``ssh`` (m, ``(J - 1) H0``);
    ``e3t``, ``e3u``, ``e3v`` (m, at rest on land); all float64, instants.  The mesh mask is that of
    ``test_nemo_cgrid3d._write_case``.

    Guaranteed (``test_moving_layers_core.py::test_nemo_files_keep_their_promises``): the reader
    opens them; ``u' = u e3u / e3u_0`` closes the volume of every column between two records, with
    ``u'`` linear in time as KELP blends it: ``H0 (J_b - J_a) / seconds = -(F_0(a) + F_0(b)) / 2``.
    So ``J`` has the values of the files at the records; between them it is a parabola, not a line,
    where the current changes.
    """
    nl = np.full((NY, NX), K) if nlev is None else np.array(nlev)
    nl[[0, -1]] = nl[:, [0, -1]] = 0
    bottom = np.full((NY, NX), DZ) if e3b is None else np.asarray(e3b, dtype=float)
    b = _basin(nl, bottom)
    west = np.broadcast_to(1.0 if stretch is None else stretch, (records,)).astype(float)
    J = np.where(b.wet, 1.0 + (west[:, None, None] - 1.0) * b.pattern, 1.0)
    assert (J > 0).all(), "a column runs dry"

    # dJ/dt at the records whose means over the intervals are the changes of J: the smallest such
    means = 0.5 * (np.eye(records - 1, records) + np.eye(records - 1, records, 1))
    rate = np.linalg.lstsq(means, np.diff(west) / seconds, rcond=None)[0] if records > 1 else [0.0]

    # transports (m^3/s) of the sides over the whole column, spread evenly over its open levels
    j, i = np.mgrid[:NY, :NX]
    psi = np.sin(np.pi * j / (NY - 2)) * np.sin(np.pi * i / (NX - 2))        # at the F points
    psi[[0, NY - 2, NY - 1]] = psi[:, [0, NX - 2, NX - 1]] = 0.0
    gyre = {"u": np.zeros((NY, NX)), "v": np.zeros((NY, NX))}
    gyre["u"][1:] = -np.diff(psi, axis=0)
    gyre["v"][:, 1:] = np.diff(psi, axis=1)

    def speeds(e3, width, transport):
        column = width * e3.sum(axis=0)
        return np.where(e3 > 0, np.divide(transport, column, out=np.zeros((NY, NX)),
                                          where=column > 0), 0.0)
    gu, gv = speeds(b.e3u, b.e2u, gyre["u"]), speeds(b.e3v, b.e1v, gyre["v"])
    scale = current / max(np.abs(gu).max(), np.abs(gv).max())
    tide = speeds(b.e3u, b.e2u, b.across)
    u = np.stack([scale * gu + r * tide for r in rate])
    v = np.stack([scale * gv] * records)

    # the ratio of the thickness of a side to that at rest
    def ratio(e3, axis):
        a = [slice(None)] * 3
        c = [slice(None)] * 3
        a[axis], c[axis] = slice(None, -1), slice(1, None)
        a, c = tuple(a), tuple(c)
        out = np.ones((records, K, NY, NX))
        for r in range(records):
            if side == "files":
                out[r][a] = np.minimum(np.broadcast_to(J[r], e3.shape)[a],
                                       np.broadcast_to(J[r], e3.shape)[c])
            else:
                area = np.broadcast_to(b.area, e3.shape)
                change = area * (J[r] - 1.0) * b.e3t
                mean = (change[a] + change[c]) / (area[a] + area[c])
                out[r][a] += np.divide(mean, e3[a], out=np.zeros(mean.shape), where=e3[a] > 0)
        return np.where(e3 > 0, out, 1.0)
    ru, rv = ratio(b.e3u, 2), ratio(b.e3v, 1)

    layer = np.broadcast_to(np.arange(float(K))[:, None, None], (K, NY, NX))
    folder = Path(folder)
    data, mask = _write_case(folder, nl, bottom, u[0], v[0], thetao=layer, n_time=records)
    import pandas as pd
    import xarray as xr
    time = {"time_counter": pd.date_range("2020-01-01", periods=records, freq=pd.Timedelta(seconds=seconds))}
    at_rest = _zps(nl, bottom)
    write = {"T": {"thetao": np.broadcast_to(layer, u.shape)}, "U": {"uo": u / ru}, "V": {"vo": v / rv}}
    if stretch is not None:
        write["T"]["e3t"] = J[:, None] * at_rest[0]
        if side == "files":
            write["U"]["e3u"], write["V"]["e3v"] = ru * at_rest[1], rv * at_rest[2]
    for g, fields in write.items():
        ds = xr.Dataset({name: (("time_counter", f"depth{g.lower()}", "y", "x"), a)
                         for name, a in fields.items()}, coords=time)
        if g == "T":
            ds["ssh"] = ("time_counter", "y", "x"), (J - 1.0) * b.e3t.sum(axis=0)
        ds.to_netcdf(folder / f"E_grid_{g}.nc")
    return NemoFiles(data, mask, J, u, v)


__all__ = ["D", "DZ", "K", "NX", "NY", "WEST", "ZW", "Flow", "NemoFiles", "_box", "flow", "nemo_files"]
