"""Helpers for readers of models with the normal velocity on cell sides.

A reader names, for each wet cell, the four points of its raster where the
speeds through the cell's sides are stored (order W, E, S, N) and the sign that
turns each stored speed into the cell's own axes.  :func:`compact_sides` makes
the arrays of :class:`~kelp.core.side_grid.SideGrid` from them, :func:`gather`
brings a record into the same compact form, :func:`follow_the_bottom` gives the mesh layers of its
own thickness in every cell, :func:`w_from_side_fluxes` gives the
vertical velocity, :func:`az_at_interfaces` the vertical diffusivity down to the
floor of every cell.  For layers that move with the sea surface :func:`cell_stretch`
gives the stretch of the cells from the thickness of their layers, :func:`stretch_of_height`
from the sea surface height, :func:`side_stretch` that of the sides, and
:func:`close_surface` the flow through the moving interfaces; :func:`vertical_velocity`
and :func:`layers_that_move` do what is the same in every reader of such layers.
:func:`refuse_other_times` compares the records of a variable from files of its own
with those of U.  :class:`SideStreams` gives a reader the auxiliary
stream on the run's own cells and sides: the sea ice of the model.

The identity of a side is the point the reader names, not the edge of the mesh
it lies on: where a model stores one side twice (a halo, a fold), both cells
must name the same one of the copies; two different points on one edge stay two
sides.
"""
from __future__ import annotations

import dataclasses
from typing import Callable, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from ..core.mesh import Mesh
from ..core.side_grid import (E, MovingLayers, N, S, W, SideGrid, TerrainSides,
                              check_side_grid)
from ._w_source import no_water_w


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


def follow_the_bottom(mesh: Mesh, cell_h: np.ndarray, side_h: np.ndarray) -> None:
    """Give a mesh with ``sides`` and no levels layers that follow the bottom.

    Parameters
    ----------
    mesh : Mesh
        As built without levels; changed in place: its ``sides`` get the layers, ``sigma`` a nominal
        axis, ``vertical_coord`` ``"terrain"``, and ``depth`` the deepest floor around each node.
    cell_h, side_h : np.ndarray, (K, E) and (K, S)
        The thickness (m) at rest of the layers, the top one first, of all cells and sides
        (:class:`~kelp.core.side_grid.TerrainSides`).

    Raises
    ------
    ValueError
        :func:`~kelp.core.side_grid.check_side_grid`.
    """
    layers = TerrainSides(*(np.ascontiguousarray(h, dtype=np.float64) for h in (cell_h, side_h)))
    levels = np.where(mesh.sides.cell_levels > 0, layers.n_layers, 0).astype(np.int32)
    mesh.sides = dataclasses.replace(mesh.sides, cell_levels=levels, vertical=layers)
    check_side_grid(mesh.sides, mesh.elem_nodes)
    mesh.sigma, mesh.vertical_coord = layers.nominal, "terrain"
    wet = slice(mesh.sides.n_wet)
    mesh.depth = np.zeros(mesh.n_nodes)
    np.maximum.at(mesh.depth, mesh.elem_nodes[wet], layers.floor(wet, levels[wet])[:, None])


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


def refuse_other_times(reader: str, what: str, times: np.ndarray, u_what: str,
                       want: np.ndarray, remedy: Callable[[], str] = str) -> None:
    """Refuse a variable whose records are not those of U, which every record index of a run
    means.

    Parameters
    ----------
    reader, what, u_what : str
        The head of the message, the variable and U with their files.
    times, want : np.ndarray
        The time coordinate of the variable and that of U.
    remedy : callable
        Gives what to do about it, for the end of the message; asked only for a refusal.

    Raises
    ------
    ValueError
        With both numbers of records and the first difference.
    """
    alike = times.dtype.kind == want.dtype.kind
    if alike and np.array_equal(times, want):
        return
    k = next((k for k, (a, b) in enumerate(zip(times, want)) if a != b),
             min(times.size, want.size)) if alike else 0
    a, b = (x[k] if k < x.size else "missing" for x in (times, want))
    raise ValueError(f"{reader}: {what} has {times.size} records and {u_what} {want.size}; the "
                     f"first difference is record {k}: {a} against {b}. All variables of a run must "
                     f"have the same times{remedy()}")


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
    K, n = zl.n_layers, sides.n_wet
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
        flux *= zl.side_thickness(k)
        out = sign[:, E] * flux[ids[:, E]]
        out += sign[:, N] * flux[ids[:, N]]
        out -= sign[:, W] * flux[ids[:, W]]
        out -= sign[:, S] * flux[ids[:, S]]
        out *= k < levels
        total += out
        w[k, :n] = total / area
    return w


def _depth_at_rest(sides: SideGrid) -> np.ndarray:
    """The depth (m) of the water in the wet cells at rest."""
    wet = slice(sides.n_wet)
    return sides.vertical.floor(wet, sides.cell_levels[wet], true=True)


def cell_stretch(e3: np.ndarray, sides: SideGrid, record: str) -> Tuple[np.ndarray, np.ndarray]:
    """The stretch ``J`` of every column: its thickness now over that at rest.

    Parameters
    ----------
    e3 : np.ndarray, (K, n_wet)
        Thickness (m) of the levels of the wet cells at one instant; at and below the floor
        it is not read.
    sides : SideGrid
        The cells, with ``vertical``.
    record : str
        The record, for the message.

    Returns
    -------
    stretch : np.ndarray, (E,) float64
        ``VelocityField.stretch``; 1 in dry cells.
    uneven : np.ndarray, (n_wet,) float64
        The largest ``|h / (J h0) - 1|`` over the levels of a cell, ``h0`` the thickness at
        rest: 0 where one factor describes the column.

    Raises
    ------
    ValueError
        A wet cell whose thickness is not a number above 0.
    """
    zl, n = sides.vertical, sides.n_wet
    K, levels = zl.n_layers, sides.cell_levels[:n]
    if e3.shape != (K, n):
        raise ValueError(f"the thickness of the layers has shape {e3.shape}, the cells need {(K, n)}")
    total = np.zeros(n)
    for k in range(K):
        np.add(total, e3[k], out=total, where=k < levels)
    stretch = np.ones(sides.cell_levels.size)
    stretch[:n] = J = total / _depth_at_rest(sides)
    bad = ~(np.isfinite(J) & (J > 0))
    if bad.any():
        raise ValueError(f"moving layers: {np.count_nonzero(bad)} wet cells have no thickness above 0 "
                         f"in {record}")
    uneven = np.zeros(n)
    for k in range(K):
        h0 = zl.thickness(k, slice(n), levels, true=True)
        np.maximum(uneven, np.abs(e3[k] / (J * h0) - 1.0), out=uneven, where=k < levels)
    return stretch, uneven


def stretch_of_height(eta: np.ndarray, sides: SideGrid, head: str, record, mesh) -> np.ndarray:
    """The stretch ``J = 1 + eta / H`` of every column, ``H`` its depth at rest.

    Parameters
    ----------
    eta : np.ndarray, (n_wet,)
        Sea surface height (m) of the wet cells at one instant, 0 at rest.
    sides : SideGrid
        The cells, with ``vertical``.
    head, record, mesh
        For the message: what it begins with, the time of the record, the positions.

    Returns
    -------
    np.ndarray, (E,) float64
        ``VelocityField.stretch``; 1 in dry cells.

    Raises
    ------
    ValueError
        A wet cell whose surface is no number above its floor.
    """
    n, J = sides.n_wet, np.ones(sides.cell_levels.size)
    J[:n] += eta.astype(np.float64) / _depth_at_rest(sides)
    bad = ~(np.isfinite(J) & (J > 0))
    if bad.any():
        e = int(np.argmax(bad))
        raise ValueError(f"{head}: the sea surface is no number above the floor in "
                         f"{np.count_nonzero(bad)} cells of the record of {record}, "
                         f"the first one at {mesh.elem_center_lon[e]:.4f}, {mesh.elem_center_lat[e]:.4f}")
    return J


def layers_that_move(stretches: Sequence[np.ndarray], n_records: int, source: str, said: str
                     ) -> MovingLayers:
    """``SideGrid.moving`` of a run from the stretch of the cells in some of its ``n_records``
    records, with the line of the log.  ``source``: where the thickness of the sides comes from
    (``MovingLayers.side_thickness``); ``said``: the same for the line."""
    least, most = min(float(J.min()) for J in stretches), max(float(J.max()) for J in stretches)
    print(f"  moving layers: J from {least:.5f} to {most:.5f} ({len(stretches)} of {n_records} "
          f"records), side thickness: {said}; J = thickness of the layers over that at rest")
    return MovingLayers(source, least, most)


#: the rules of :func:`side_stretch`
SIDE_RULES = ("layer", "column")


def side_stretch(stretch: np.ndarray, sides: SideGrid, rule: str,
                 weights: Optional[np.ndarray] = None) -> np.ndarray:
    """The thickness of the sides over that at rest, made from the stretch of the cells.

    The change of thickness of a side is the mean over its two cells, weighted by ``weights``:
    of the change of the same level (``"layer"``), or of the change of the whole column, shared
    out over the open levels of the side as they are at rest (``"column"``: one factor per side).
    A side of one cell, the edge of a cut-out, takes the change of that cell.

    Parameters
    ----------
    stretch : np.ndarray, (E,)
        ``J`` of the cells (:func:`cell_stretch`).
    sides : SideGrid
        The cells, with ``vertical`` and ``cell_area``.
    rule : {"layer", "column"}
    weights : np.ndarray, (E,), optional
        The weight of each cell, above 0 in the wet ones; by default its area.  Ones give the plain
        mean of the two.

    Returns
    -------
    np.ndarray, (K, S) float64
        1 on closed sides and at levels where a cell of the side has its floor above.
    """
    if rule not in SIDE_RULES:
        raise ValueError(f"the side rule must be {' or '.join(map(repr, SIDE_RULES))}, got {rule!r}")
    zl, K = sides.vertical, sides.vertical.n_layers
    a, b = sides.side_cells.T
    alone = b < 0
    b = np.where(alone, a, b)
    weight = sides.cell_area if weights is None else weights
    share = np.where(alone, 1.0, weight[a] / (weight[a] + weight[b]))
    # the change of a cell per metre at rest, times its weight
    by_a, by_b = share * (stretch[a] - 1.0), (1.0 - share) * (stretch[b] - 1.0)
    n_a, n_b = sides.cell_levels[a], sides.cell_levels[b]
    n_open = np.where(sides.closed_sides, 0, np.minimum(n_a, n_b))

    out = np.ones((K, sides.n_sides))
    if rule == "column":
        depth, rest = np.append(_depth_at_rest(sides), 0.0), np.zeros(sides.n_sides)
        for k in range(K):
            np.add(rest, zl.side_thickness(k), out=rest, where=k < n_open)
        change = by_a * depth[a] + by_b * depth[b]
        factor = 1.0 + np.divide(change, rest, out=np.zeros_like(rest), where=rest > 0)
        for k in range(K):
            np.copyto(out[k], factor, where=k < n_open)
        return out
    for k in range(K):
        h = zl.side_thickness(k)
        change = sum(by * zl.thickness(k, c, n, true=True)
                     for by, n, c in ((by_a, n_a, a), (by_b, n_b, b)))
        np.add(1.0, np.divide(change, h, out=np.zeros_like(h), where=h > 0), out=out[k], where=k < n_open)
    return out


def close_surface(w: np.ndarray, sides: SideGrid) -> np.ndarray:
    """The flow through the interfaces of evenly stretched layers that move with the surface.

    ``w`` from continuity on layers at rest leaves at the surface the motion of the surface,
    ``w[0] = -H0 dJ/dt``.  An interface at the depth ``d0`` at rest moves by the part
    ``1 - d0 / H0`` of it; what is left passes through the interface, nothing passes the surface.

    Parameters
    ----------
    w : np.ndarray, (K+1, E)
        :func:`w_from_side_fluxes` of transports with the thickness of the moving sides
        (m/s, positive down).
    sides : SideGrid
        The cells, with ``vertical``.

    Returns
    -------
    np.ndarray, (K+1, E) float64
        Exactly 0 at the surface, at and below the floor and in dry cells.
    """
    n, zl = sides.n_wet, sides.vertical
    levels, depth, top = sides.cell_levels[:n], _depth_at_rest(sides), w[0, :n]
    out = np.zeros(w.shape)
    for k in range(zl.n_layers):
        np.subtract(w[k, :n], (1.0 - zl.top(k, slice(n)) / depth) * top, out=out[k, :n], where=k < levels)
    return out


def vertical_velocity(u: np.ndarray, sides: SideGrid, mode_cfg) -> np.ndarray:
    """w (m/s, positive down, ``(K+1, E)`` of the dtype of ``u``) from the fluxes of the speeds
    ``u`` on the sides; through the moving interfaces where the layers move; 0 under
    ``mode.w_source: zero``."""
    if no_water_w(mode_cfg):
        return np.zeros((u.shape[0] + 1, sides.cell_levels.size), u.dtype)
    w = w_from_side_fluxes(u, sides)
    return (close_surface(w, sides) if sides.moving is not None else w).astype(u.dtype, copy=False)


def surface_residual(top: Tuple[np.ndarray, np.ndarray], stretch: Tuple[np.ndarray, np.ndarray],
                     seconds: float, sides: SideGrid) -> Tuple[float, float]:
    """How well the transports of two neighbouring records explain the change of thickness between them.

    Parameters
    ----------
    top : (np.ndarray, np.ndarray), each (E,)
        :func:`w_from_side_fluxes` at the surface (m/s) at the two records, before
        :func:`close_surface`.
    stretch : (np.ndarray, np.ndarray), each (E,)
        ``J`` of the cells at the records.
    seconds : float
        From the first to the second.
    sides : SideGrid
        The cells, with ``vertical``.

    Returns
    -------
    residual, motion : float
        Root mean squares (m/s) of ``(top_a + top_b) / 2 + H0 (J_b - J_a) / seconds``, the water
        that would have to pass through the surface, and of its last term, the motion of the
        surface.  Over the wet cells without an open edge of the mesh, where there are any.
    """
    n = sides.n_wet
    motion = _depth_at_rest(sides) * (stretch[1][:n] - stretch[0][:n]) / seconds
    residual = 0.5 * (top[0][:n] + top[1][:n]) + motion
    edge = (sides.side_cells[:, 1] < 0) & ~sides.closed_sides
    inner = ~edge[sides.cell_sides[:n]].any(axis=1)
    if not inner.any():
        inner[:] = True
    return tuple(float(np.sqrt(np.mean(a[inner] ** 2))) for a in (residual, motion))


def az_at_interfaces(a: np.ndarray, sides: SideGrid, name: str, record: str) -> np.ndarray:
    """``VelocityField.az`` from the ``A_z`` of the model at the interfaces of its layers.

    The model holds ``A_z`` at the interfaces above the floor of a cell and 0 at the
    floor.  The kick interpolates linearly between two interfaces and takes the slope of
    that segment, and the floor of a partial cell lies between two of them.  So every
    interface at or below the floor carries the line of the lowest wet layer, from the
    value at its top to 0 at the floor and on: it is negative below the floor, on
    purpose, and no depth in the water reads that part.

    Parameters
    ----------
    a : np.ndarray, (K, n_wet) or (K+1, n_wet)
        ``A_z`` (m^2/s) of the wet cells at the tops of the K layers, or at all interfaces
        of the layers.  What it holds at and below the floor is not read; a negative
        value above the floor counts as 0.
    sides : SideGrid
        The cells, with ``vertical``.
    name, record : str
        ``diffusion.var_az`` and the record, for the message.

    Returns
    -------
    np.ndarray, (M, E) float64
        On the interfaces of ``sides.az_columns``; 0 in dry cells.

    Raises
    ------
    ValueError
        Another shape; no finite value at an interface above the floor.
    """
    z, floor = sides.az_columns
    K, n_wet = sides.vertical.n_layers, sides.n_wet
    if a.shape not in ((K, n_wet), (K + 1, n_wet)):
        raise ValueError(f"diffusion.var_az={name!r} has shape {a.shape}, the cells need "
                         f"{(K, n_wet)} or {(K + 1, n_wet)}")
    n, b = sides.cell_levels[:n_wet], floor[:n_wet]
    missing = np.zeros(n_wet, dtype=bool)
    for k in range(K):
        missing |= (k < n) & ~np.isfinite(a[k])
    if missing.any():
        raise ValueError(f"diffusion.var_az={name!r}: {np.count_nonzero(missing)} wet cells have "
                         f"no value at an interface above their sea floor in {record}")
    z = z.reshape(len(z), -1)[:, :n_wet]                     # one column for all cells, or each its own
    t = sides.vertical.top(n - 1, np.arange(n_wet))
    lowest = np.maximum(a[n - 1, np.arange(n_wet)].astype(np.float64), 0.0)
    az = np.zeros((len(z), sides.cell_levels.size))
    for k in range(len(z)):
        az[k, :n_wet] = lowest * ((b - z[k]) / (b - t))      # exactly 0 at the floor
        if k < K:
            np.copyto(az[k, :n_wet], np.maximum(a[k], 0.0), where=k < n)
    return az


def velocity_names(mode_cfg) -> Tuple[str, str]:
    """``mode.var_u`` and ``mode.var_v``, ``"u"`` and ``"v"`` where not set: for messages."""
    return tuple(getattr(mode_cfg, f"var_{c}", None) or c for c in "uv")


def refuse_speeds_on_land(speeds: np.ndarray, names: Tuple[str, str]) -> None:
    """Refuse ice speeds that are not on the U and V points.

    A C-grid model masks them there: ``speeds``, those of the closed sides, are 0 or no
    number.  Speeds at the cell centres or corners, read as if they were on the sides,
    are not.

    Raises
    ------
    ValueError
        With the number of such sides and the ``names`` of the variables.
    """
    n = int(np.count_nonzero(np.isfinite(speeds) & (speeds != 0)))
    if n:
        raise ValueError(f"sea ice: {n} closed cell sides have a speed: these are not the normal "
                         f"speeds at the U and V points of the grid ({', '.join(names)})")


class IceCover(NamedTuple):
    """Which cells of a file have sea ice."""
    names: Tuple[str, ...]      #: the variables whose sum is the concentration
    scale: float                #: the factor that makes a fraction of it
    floor: float                #: a cell with this fraction, or more, has ice

    def reached(self, ds: xr.Dataset, timestep: int) -> np.ndarray:
        """bool, one value for each cell of the file, in its order; False where it has no number."""
        parts = (np.asarray(ds[n].isel(time=timestep).values, np.float64).reshape(-1) for n in self.names)
        return sum(map(np.nan_to_num, parts)) * self.scale >= self.floor


def side_of_ice(first: np.ndarray, second: np.ndarray, part_first, part_second) -> np.ndarray:
    """The speeds of the ice through the sides between two cells each.

    A model that writes the ice speeds at the cell centres holds in water without ice the speed 0, an
    old one or no number.  None of them is a speed of the ice, so a side takes it from its cells with
    ice alone.

    Parameters
    ----------
    first, second : np.ndarray, (S,)
        The speed of each cell normal to the side, times its weight; NaN without ice.
    part_first, part_second : float or np.ndarray, (S,)
        The weights; their sum is 1.

    Returns
    -------
    np.ndarray, (S,)
        NaN where neither cell has ice.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isnan(second), first / part_first,
                        np.where(np.isnan(first), second / part_second, first + second))


def _against_the_side(sides: SideGrid) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """For the two cells of ``side_cells``: whether the speed stored for the side is positive against the own
    axis of the cell, as beyond a fold.  None where it is so for no cell."""
    n = sides.n_wet
    against = sides.cell_side_sign[:n] < 0
    if not against.any():
        return None
    cell, slot = np.nonzero(against)
    side = sides.cell_sides[cell, slot]
    return tuple(np.isin(np.arange(len(sides.side_cells)), side[sides.side_cells[side, k] == cell]) for k in (0, 1))


def ice_from_centres(ds: xr.Dataset, timestep: int, mesh: Mesh, cells: np.ndarray, n_u: int,
                     closed: np.ndarray, cover: Optional[IceCover], dtype=np.float64) -> np.ndarray:
    """One record of ice speeds at the centres of a raster, on the sides of the mesh.

    Parameters
    ----------
    ds : xr.Dataset
        ``u`` and ``v`` along the axes of the cells, ``(time[, z], row, column)``, and the variables of
        ``cover``.
    timestep : int
    mesh : Mesh
    cells : np.ndarray of int, (E,)
        Flat index of each cell in the raster.
    n_u : int
        The first sides carry u (W, E), the others v.
    closed : np.ndarray of bool, (S,)
    cover : IceCover, optional
        None: a cell has ice where its speeds are numbers.

    Returns
    -------
    np.ndarray, (S,)
        0 on closed sides, else that of the cells with ice (:func:`side_of_ice`), of both the mean.
    """
    ids = cells[:mesh.sides.n_wet]
    first = ds.isel(time=timestep, **({"z": 0} if "z" in ds.dims else {}))
    u, v = (np.asarray(first[c].values, np.float64).reshape(-1)[ids] for c in "uv")
    ice = np.isfinite(u) & np.isfinite(v)
    if cover is not None:
        ice &= cover.reached(ds, timestep)[ids]
    a, b = mesh.sides.side_cells.T
    b = np.where(b < 0, a, b)
    out = np.empty(a.size, dtype)
    turned = _against_the_side(mesh.sides)
    for speeds, part in ((u, slice(None, n_u)), (v, slice(n_u, None))):
        speeds = np.where(ice, speeds, np.nan)
        ab = [0.5 * speeds[c[part]] for c in (a, b)]
        if turned is not None:
            ab = [np.where(t[part], -s, s) for t, s in zip(turned, ab)]
        out[part] = side_of_ice(*ab, 0.5, 0.5)
    out[closed] = 0.0
    return out


class SideStreams:
    """The sea ice of a C-grid model as an auxiliary stream (:mod:`kelp.readers.streams`) on the
    run's own mesh: a mixin of its reader.

    The roles ``u`` and ``v`` are the ice speeds at the U and V points, every other role lies on
    the cells; all are 2-D.  The class it is mixed into has ``read_scalar_fields``,
    ``read_velocities`` with the keyword ``keep_gaps`` (an open side without a number stays NaN;
    :func:`refuse_speeds_on_land`), which finds the speeds of a dataset as ``u`` and ``v``, and

    - ``_open_stream_file(path) -> xr.Dataset``: one file, its times not decoded, its time
      dimension named ``time``;
    - ``_stream_shapes(mesh, role) -> list of tuple``: the raster shapes a variable of the role
      may have; empty for a mesh that this reader did not make.

    A model that writes the ice speeds at the cell centres sets ``ICE_AT_CENTRES``; its
    ``read_velocities`` has the keyword ``cover`` too (:class:`IceCover`; None: a cell has ice where its
    speed is a number) and brings them to the sides by :func:`side_of_ice`.
    """
    ICE_AT_CENTRES = False

    @classmethod
    def ice_read_kwargs(cls, *, conc_var: str, floor: float, scale: float, thick_var=None,
                        thick_is_volume=False) -> dict:
        """The keywords of ``read_velocities`` where the velocity of the run is that of the ice."""
        return {"keep_gaps": True, **cls._cover_kwargs((conc_var,), scale, floor)}

    @classmethod
    def _cover_kwargs(cls, names, scale: float, floor: float) -> dict:
        return {"cover": IceCover(tuple(names), scale, floor)} if cls.ICE_AT_CENTRES else {}

    @classmethod
    def open_stream(cls, spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """The variables of ``spec``, combined over their files.

        Refused, before the run writes anything: a mesh of another reader or without sides, a
        raster of another size, a variable with levels (a level dimension of length 1 is
        dropped), and speeds that are not on the U and V points, told by the first record that
        has any.
        """
        from .streams import combine_source_variables
        prefix = f"data.aux_streams.{spec.name}: "
        names = {v.role: v.names for v in spec.variables}
        roles = {n: r for r, members in names.items() for n in members}
        if mesh.sides is None or not cls._stream_shapes(mesh, "u"):
            raise ValueError(f"{prefix}reader {spec.reader} reads sea ice on the run's own cells: it "
                             "must be the reader of the run's mesh, and the mesh one with velocities "
                             "on the cell sides")
        for role in ("u", "v"):
            if len(names.get(role, ("one",))) != 1:
                raise ValueError(f"{prefix}variables.{role}: the ice velocity is one variable, got "
                                 f"{', '.join(names[role])}")

        def open_file(path: str) -> xr.Dataset:
            try:
                ds = cls._open_stream_file(path)
            except Exception as exc:  # the backend's own error, any type
                raise ValueError(f"{prefix}cannot open {path}: {exc}") from exc
            for n in (n for n in roles if n in ds.data_vars):
                want = cls._stream_shapes(mesh, roles[n])
                var, ndim = ds[n].variable, len(want[0])
                if var.shape[-ndim:] not in want:
                    raise ValueError(f"{prefix}{n} ({path}) has the raster {var.shape[-ndim:]}, the "
                                     f"run's mesh {want[0]}")
                for d in [d for d in var.dims[:-ndim] if d != "time"]:
                    if ds.sizes[d] != 1:
                        raise ValueError(f"{prefix}{n} ({path}) has {ds.sizes[d]} levels ({d}); sea "
                                         "ice on the run's own cells has none")
                    var = var.isel({d: 0})
                ds[n] = var
            return ds

        ds, _ = combine_source_variables(spec, list(roles), open_file)
        if "u" in names and "v" in names:
            grid, pair = cls.stream_grid(ds, spec, mesh, mode_cfg), {r: names[r] for r in ("u", "v")}
            for k in range(ds.sizes["time"]):
                if np.nan_to_num(cls.read_stream_record(ds, k, grid, pair, None, mode_cfg)["u"]).any():
                    break
        return ds

    @staticmethod
    def stream_grid(ds, spec, mesh, mode_cfg):
        """The grid ``"side"``: 2-D values on the cells and sides of ``mesh``."""
        from .streams import MeshGrid
        return MeshGrid(kind="side", layouts={str(n): "2d" for n in ds.data_vars},
                        n_nodes=int(mesh.n_elements), mesh=mesh)

    @classmethod
    def read_stream_record(cls, ds, index, grid, names, level, mode_cfg, *, open_water_ok=(),
                           ice_guard=None) -> dict:
        """One record, float64.

        ``u``: the speeds of all sides ``(S,)``, NaN where the file has no number, 0 on closed
        sides; ``v``: empty; every other role: the cells ``(E,)``, its variables summed.
        ``ice_guard`` ``(role of the cover, "u", "v", factor to a fraction, floor)`` says which cells
        have ice, for speeds at the cell centres.  ``open_water_ok`` changes nothing: a missing side is
        not refused.
        """
        from .streams import role_names, stream_record, surface_view
        members, mode, out = role_names(names), surface_view(mode_cfg), {}

        def record(**variables) -> xr.Dataset:
            recs = {new: stream_record(ds, n, index).variable for new, n in variables.items()}
            return xr.Dataset({n: r.set_dims(("time", *r.dims)) for n, r in recs.items()}).load()

        if "u" in members and "v" in members:
            (u,), (v,), more = members.pop("u"), members.pop("v"), {}
            if ice_guard is not None:
                role, _, _, scale, floor = ice_guard
                more = cls._cover_kwargs(members[role], scale, floor)
            cover = more["cover"].names if more else ()
            try:
                out["u"] = cls.read_velocities(
                    record(u=u, v=v, **{n: n for n in cover}), 0, grid.mesh,
                    dataclasses.replace(mode, var_u=u, var_v=v), keep_gaps=True, **more).u
            except ValueError as exc:
                raise ValueError(f"data.aux_streams.{ds.attrs.get('kelp_stream', '?')}: {exc}") from None
            out["v"] = out["u"][:0]
        for role, group in members.items():
            got = cls.read_scalar_fields(record(**{n: n for n in group}), 0, grid.mesh, group, mode)
            out[role] = sum(got[n] for n in group)
        return out
