"""Quadrilateral cells with the normal velocity on their sides (Arakawa C-grid).

A :class:`SideGrid` hangs on ``Mesh.sides``.  It names the four sides of every
cell and says how a side's speed is seen from the cell; it knows no rows,
columns, halos or folds.  The corners of a cell are its nodes in the order SW,
SE, NE, NW (``mesh.elem_nodes``) in the cell's own axes: +xi points from the
side W to the side E, +eta from S to N::

        NW ---- N ---- NE
        |               |
        W    + eta      E        cell_sides[e] = (W, E, S, N)
        |    |__ xi     |
        SW ---- S ---- SE

A record holds one number per side, ``u[side]``.  ``cell_side_sign[e, k] *
u[side]`` is the speed along the cell's own +xi (sides W, E) or +eta (S, N).
Two cells that share a side may see it in different places and along different
axes (an east side of one cell can be a north side of the next), but what flows
out of one flows into the other: :func:`check_side_grid` tests that.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Optional, Tuple

import numpy as np

#: position of a side in ``SideGrid.cell_sides[e]``
W, E, S, N = 0, 1, 2, 3

_NAMES = "WESN"
#: the two corners (positions in ``elem_nodes[e]``) of the sides W, E, S, N
_CORNERS = np.array([[0, 3], [1, 2], [0, 1], [3, 2]])
#: speed along +xi / +eta leaves the cell through E and N, enters through W and S
_OUTWARD = np.array([-1, 1, -1, 1])
#: a floor this far (m) below the last interface lies below it, a smaller one by rounding
_BELOW = 1e-3
_NO_TABLE = np.empty((0, 0))


class SideLayers:
    """The layers of a 3-D :class:`SideGrid` at rest, and all questions the rest of the code asks
    about them (metres, positive down, layer 0 at the surface).

    A layer is a number ``k`` with cells ``e`` (indices or a slice), or an array ``k`` with one cell
    for each.  ``levels`` are the wet levels of these cells, 0 where a cell is dry or none was found.
    Depths are measured as ``z`` of a particle is; ``true=True`` takes the thickness the water has
    where the two differ (``ZLevelSides.cell_metres``).

    - ``n_layers``, ``n_sides``; ``tables``: what the compiled kernels read
    - ``top(k, e)``, ``thickness(k, e, levels, true=False)``: of the layer of a cell
    - ``side_thickness(k)``: of the layer of every side
    - ``open_levels(n)``: the open levels of every side, of the ``n`` both of its cells have
    - ``floor(e, levels, true=False)``: the depth where a cell ends, 0 with 0 levels
    - ``level_of(z, e, levels)``: the depth as a fractional level, ``s = k + `` the part of layer
      ``k`` above it; ``depth_of(s, e, levels)`` is its inverse
    - ``thinnest(z_lo, z_hi, levels, least=1.0)``: the smallest thickness of a wet layer that
      overlaps the range, ``inf`` without one; every layer as thick, and as deep, as ``least`` times
      at rest.  ``levels`` of the cells ``0, 1, ...``
    - ``nominal``: an axis of interfaces, for its size and its first value, the surface
    - ``interfaces``: the depths of the interfaces at rest, ``(K+1,)`` where every cell has the same
      ones, else ``(K+1, E)``, of each cell its own;
    - ``common_axis(what)``: the interfaces as depths of every cell, for a use named ``what``;
      refused where the layers of the cells lie at depths of their own
    """


@dataclass(frozen=True)
class ZLevelSides(SideLayers):
    """Fixed z-levels with at most one partial level per cell and per side.

    Attributes
    ----------
    zw : np.ndarray, (K+1,) float64
        Interfaces of the reference layers (m, positive down).
    cell_bottom_e3 : np.ndarray, (E,) float64
        Thickness (m) of each cell's lowest wet level; 0 in dry cells.
    side_kb : np.ndarray, (S,) int32
        The one level at which a side is not as thick as the reference layer, its lowest
        open one; -1 = none.
    side_e3 : np.ndarray, (S,) float64
        Thickness (m) of the side at that level; not read where ``side_kb`` is -1.
    cell_metres : str
        How depth in metres is measured in a partial bottom cell: ``"shrunk"``
        (on its own thickness) or ``"porous"`` (on the reference layer).
    """
    zw: np.ndarray
    cell_bottom_e3: np.ndarray
    side_kb: np.ndarray
    side_e3: np.ndarray
    cell_metres: str

    @property
    def n_layers(self) -> int:
        return self.zw.size - 1

    @property
    def n_sides(self) -> int:
        return int(self.side_kb.shape[0])

    @property
    def tables(self) -> tuple:
        return self.zw, self.cell_bottom_e3, self.side_kb, self.side_e3, _NO_TABLE, _NO_TABLE

    @property
    def nominal(self) -> np.ndarray:
        return self.zw

    @property
    def interfaces(self) -> np.ndarray:
        return self.zw

    def common_axis(self, what: str) -> np.ndarray:
        return self.zw

    def top(self, k, e):
        return self.zw[k]

    def thickness(self, k, e, levels, true: bool = False) -> np.ndarray:
        own = (k == levels - 1) & (true or self.cell_metres == "shrunk")
        return np.where(own, self.cell_bottom_e3[e], self.zw[k + 1] - self.zw[k])

    def side_thickness(self, k: int) -> np.ndarray:
        return np.where(self.side_kb == k, self.side_e3, self.zw[k + 1] - self.zw[k])

    def open_levels(self, n: np.ndarray) -> np.ndarray:
        kb = self.side_kb
        return np.where(kb >= 0, np.minimum(n, kb + (self.side_e3 > 0)), n)

    def floor(self, e, levels, true: bool = False) -> np.ndarray:
        k = np.maximum(levels - 1, 0)
        return np.where(levels > 0, self.zw[k] + self.thickness(k, e, levels, true), 0.0)

    def _overhang(self, k, e, levels):
        """Where ``k`` lies below the reference layer of a lowest cell that is thicker than it (not
        by rounding), and the floors there."""
        low = (levels > 0) & (k >= levels)
        if not np.any(low):
            return low, 0.0
        floor = self.floor(e, levels)
        return low & (floor - self.zw[levels] >= _BELOW), floor

    def level_of(self, z, e, levels) -> np.ndarray:
        k = np.searchsorted(self.zw, z, side="right") - 1
        low, floor = self._overhang(k, e, levels)
        k = np.clip(np.where(low & (z < floor), levels - 1, k), 0, self.n_layers - 1)
        return k + (z - self.zw[k]) / self.thickness(k, e, levels)

    def depth_of(self, s, e, levels) -> np.ndarray:
        k = np.floor(s).astype(int)
        low, floor = self._overhang(k, e, levels)
        k = np.clip(k, 0, self.n_layers - 1)
        depth = self.zw[k] + (s - k) * self.thickness(k, e, levels)
        return np.where(low, np.maximum(depth, floor), depth)

    def thinnest(self, z_lo: float, z_hi: float, levels, least: float = 1.0) -> float:
        lowest = levels - 1
        above = int(lowest.max())           # reference layers with a wet layer below them
        top = np.concatenate([self.zw[lowest], self.zw[:above]]) * least
        thick = np.concatenate([self.thickness(lowest, slice(levels.size), levels),
                                np.diff(self.zw)[:above]]) * least
        keep = (top < z_hi) & (top + thick > z_lo)
        return float(thick[keep].min()) if keep.any() else np.inf


@dataclass(frozen=True)
class TerrainSides(SideLayers):
    """Layers that follow the bottom: a wet cell has all of them, each cell and each side with
    thicknesses of its own.

    A side is open in all layers or closed.  What flows through it in a layer flows into the same
    layer of the next cell, so a particle that crosses it keeps its layer, and its depth in metres
    steps where the bottom slopes.

    Attributes
    ----------
    cell_h : np.ndarray, (K, E) float64
        Thickness (m) of the layers of every cell.  Above 0 in dry cells too: in them a depth is
        measured that a particle takes ashore.
    side_h : np.ndarray, (K, S) float64
        Thickness (m) of the layers of every side, above 0 where it is open.
    """
    cell_h: np.ndarray
    side_h: np.ndarray

    @property
    def n_layers(self) -> int:
        return int(self.cell_h.shape[0])

    @property
    def n_sides(self) -> int:
        return int(self.side_h.shape[1])

    @cached_property
    def interfaces(self) -> np.ndarray:
        out = np.zeros((self.n_layers + 1, self.cell_h.shape[1]))
        np.cumsum(self.cell_h, axis=0, out=out[1:])
        return out

    @cached_property
    def tables(self) -> tuple:
        no_level = np.full(self.n_sides, -1, np.int32)
        return self.nominal, np.empty(0), no_level, np.empty(0), self.cell_h, self.side_h

    @cached_property
    def nominal(self) -> np.ndarray:
        """The interfaces of the deepest cell."""
        return self.interfaces[:, np.argmax(self.interfaces[-1])].copy()

    def common_axis(self, what: str) -> np.ndarray:
        raise NotImplementedError(f"{what} needs layers at the same depths in every cell; those of "
                                  "this mesh follow the bottom")

    def top(self, k, e):
        return self.interfaces[k, e]

    def thickness(self, k, e, levels, true: bool = False) -> np.ndarray:
        return self.cell_h[k, e]

    def side_thickness(self, k: int) -> np.ndarray:
        return self.side_h[k]

    def open_levels(self, n: np.ndarray) -> np.ndarray:
        return n

    def floor(self, e, levels, true: bool = False) -> np.ndarray:
        return np.where(levels > 0, self.interfaces[-1, e], 0.0)

    def level_of(self, z, e, levels) -> np.ndarray:
        # the last interface not below z, by halving the steps
        k = np.zeros(np.shape(z), dtype=int)
        step = 1 << (self.n_layers - 1).bit_length()
        while step := step >> 1:
            on = np.minimum(k + step, self.n_layers - 1)
            k = np.where(self.interfaces[on, e] <= z, on, k)
        return k + (z - self.interfaces[k, e]) / self.cell_h[k, e]

    def depth_of(self, s, e, levels) -> np.ndarray:
        k = np.clip(np.floor(s).astype(int), 0, self.n_layers - 1)
        return self.interfaces[k, e] + (s - k) * self.cell_h[k, e]

    def thinnest(self, z_lo: float, z_hi: float, levels, least: float = 1.0) -> float:
        wet = slice(levels.size)
        top, thick = self.interfaces[:-1, wet] * least, self.cell_h[:, wet] * least
        keep = (top < z_hi) & (top + thick > z_lo)
        return float(thick[keep].min()) if keep.any() else np.inf


@dataclass(frozen=True)
class MovingLayers:
    """Layers that move with the sea surface: every cell stretched evenly by one factor
    ``J`` (``VelocityField.stretch``), its thickness divided by that at rest.

    Attributes
    ----------
    side_thickness : str
        Where the thickness of the sides comes from: ``"files"``, or the name of the rule
        that makes it from the thickness of the cells.
    least, most : float
        The smallest and the largest ``J`` in the records that were looked at.
    in_scalar_files : bool
        ``J`` comes from the files of ``data.ncinput_scalars``, so these move the particles.
    """
    side_thickness: str
    least: float
    most: float
    in_scalar_files: bool = False


@dataclass(frozen=True)
class SideGrid:
    """The sides of quadrilateral cells and the speeds they carry.

    The cells are the elements of the mesh, the wet ones first.  The arrays are
    shared, not copied: do not change them in place.

    Attributes
    ----------
    cell_sides : np.ndarray, (E, 4) int32
        Side ids of each cell in the order W, E, S, N; -1 in dry cells.
    cell_side_sign : np.ndarray, (E, 4) int8
        ``+1`` / ``-1``: times ``u[side]`` it is the speed along the cell's own
        +xi (W, E) or +eta (S, N) axis; 0 in dry cells.
    side_width : np.ndarray, (S,) or (0,) float64
        The model's side lengths (m); empty = plane edge lengths are used.
    cell_area : np.ndarray, (E,) or (0,) float64
        The model's cell areas (m^2); needed with ``vertical``.
    cell_levels : np.ndarray, (E,) int32
        Wet levels of each cell (1 for a wet cell of a 2-D mesh); 0 = dry.
    n_wet : int
        The wet cells are ``0 .. n_wet - 1``; dry cells (velocity zero) follow.
    closed_sides : np.ndarray, (S,) bool
        True where a side carries no flow at any level: land lies behind it, with or without
        a dry cell in the mesh.  A side of one wet cell that is not closed is the open edge
        of a regional mesh.
    vertical : SideLayers or None
        The layers at rest; None = a 2-D mesh.
    moving : MovingLayers or None
        The layers of the run move, ``vertical`` is their state at rest; None = layers at rest.
    """
    cell_sides: np.ndarray
    cell_side_sign: np.ndarray
    side_width: np.ndarray
    cell_area: np.ndarray
    cell_levels: np.ndarray
    n_wet: int
    closed_sides: np.ndarray
    vertical: Optional[SideLayers] = None
    moving: Optional[MovingLayers] = None

    @cached_property
    def n_sides(self) -> int:
        """Number of sides ``S``, the length of a record's side axis."""
        if self.side_width.size:
            return int(self.side_width.shape[0])
        if self.vertical is not None:
            return self.vertical.n_sides
        return int(self.cell_sides.max(initial=-1)) + 1

    @cached_property
    def side_cells(self) -> np.ndarray:
        """The wet cells of every side, ``(S, 2)`` int32; -1 in the second place where there is
        one cell only (land, or the open edge of the mesh, lies behind the side)."""
        ids = self.cell_sides[:self.n_wet].reshape(-1)
        first, last = np.empty((2, self.n_sides), np.int64)
        places = np.arange(ids.size)
        first[ids[::-1]] = places[::-1]
        last[ids] = places
        return np.stack([first // 4, np.where(last > first, last // 4, -1)], axis=1).astype(np.int32)

    @cached_property
    def side_levels(self) -> np.ndarray:
        """The open levels of every side, ``(S,)`` int32, 0 where it is closed: those above the
        higher floor of its two cells and not below its partial level.  Of the cell behind the
        edge of a cut-out nothing is known, the one cell counts there."""
        a, b = self.side_cells.T
        n = np.minimum(self.cell_levels[a], self.cell_levels[np.where(b < 0, a, b)])
        if self.vertical is not None:
            n = self.vertical.open_levels(n)
        return np.where(self.closed_sides, 0, n).astype(np.int32)

    @cached_property
    def az_columns(self) -> Tuple[np.ndarray, np.ndarray]:
        """The interfaces and the floors on which the vertical diffusivity ``A_z`` lives.

        Returns
        -------
        z : np.ndarray, (M,) or (M, E) float64
            The interfaces of the layers, of all cells or of each its own (``SideLayers.interfaces``).
            In the first case one more interface at the deepest floor of the mesh where a
            floor lies below the last one (a last layer thicker than the reference layer), so
            that ``A_z`` falls to 0 at that floor.  Of ``A_z`` only: the layers, ``w`` and
            the records do not see it.
        floor : np.ndarray, (E,) float64
            The floor (m) of every cell; 0 in dry cells.

        Raises
        ------
        ValueError
            A 2-D mesh.
        """
        if self.vertical is None:
            raise ValueError("the axis of A_z needs a 3-D SideGrid (vertical is None)")
        zw = self.vertical.interfaces
        floor = self.vertical.floor(slice(None), self.cell_levels)
        if zw.ndim == 2:
            return zw, floor
        deepest = floor.max()
        return (np.append(zw, deepest) if deepest - zw[-1] >= _BELOW else zw), floor


def _first(bad: np.ndarray) -> Optional[int]:
    """Flat index of the first True of ``bad``, None without one."""
    k = int(np.argmax(bad)) if bad.size else 0
    return k if bad.size and bad.flat[k] else None


def _slot(k: int) -> str:
    """The cell and side of position ``k`` of the flat ``cell_sides``."""
    return f"cell {k // 4} side {_NAMES[k % 4]}"


def _check_array(name: str, a: np.ndarray, shape: tuple, dtype: type) -> None:
    if a.shape != shape or a.dtype != dtype:
        raise ValueError(f"SideGrid: {name} must be {np.dtype(dtype).name} of shape {shape}, "
                         f"got {a.dtype} of shape {a.shape}")


def coast_cells(sides: SideGrid, elem_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The cells at the coast.

    Parameters
    ----------
    sides : SideGrid
    elem_nodes : np.ndarray, (E, 4) int
        Corner nodes of the cells in the order SW, SE, NE, NW.

    Returns
    -------
    at_side : np.ndarray, (E,) bool
        The wet cells with a closed side.
    near : np.ndarray, (E,) bool
        The wet cells that touch a closed side with a side or a corner and have no open edge
        of the mesh among their own sides: a step from one of them that leaves the mesh went
        over land, unless its line meets an open edge first
        (:func:`kelp.engine.coast.left_the_mesh`).
    """
    n, ids = sides.n_wet, sides.cell_sides[:sides.n_wet]
    closed = sides.closed_sides[ids]
    one_cell = np.bincount(ids.ravel(), minlength=sides.n_sides)[ids] == 1
    on_coast = np.zeros(int(elem_nodes.max()) + 1, dtype=bool)
    on_coast[elem_nodes[:n][:, _CORNERS][closed]] = True
    at_side, near = np.zeros((2, elem_nodes.shape[0]), dtype=bool)
    at_side[:n] = closed.any(axis=1)
    near[:n] = on_coast[elem_nodes[:n]].any(axis=1) & ~(one_cell & ~closed).any(axis=1)
    return at_side, near


def check_side_grid(sides: SideGrid, elem_nodes: np.ndarray) -> None:
    """Check a :class:`SideGrid` against the cells it belongs to.

    Finds a cell that is no quadrilateral and a wrong side or sign of single cells:
    every side belongs to one or two
    wet cells, two cells of one side name the same two corner nodes for it, and
    what flows out of one flows into the other.  Two sides with one wet cell each
    may lie on the same two nodes only when both are closed: else they are one open
    side under two names.  A reader that turns the sign of every side round
    passes: only a flow with a known answer shows that.

    Parameters
    ----------
    sides : SideGrid
        The sides to check.
    elem_nodes : np.ndarray, (E, 4) int
        Corner nodes of the cells in the order SW, SE, NE, NW.

    Raises
    ------
    ValueError
        With the first cell and side at fault.
    """
    n_elem = elem_nodes.shape[0]
    if elem_nodes.ndim != 2 or elem_nodes.shape[1] != 4:
        raise ValueError(f"SideGrid: elem_nodes must have shape (E, 4), got {elem_nodes.shape}")
    n, S_ = sides.n_wet, sides.n_sides
    zl = sides.vertical
    _check_array("cell_sides", sides.cell_sides, (n_elem, 4), np.int32)
    _check_array("cell_side_sign", sides.cell_side_sign, (n_elem, 4), np.int8)
    _check_array("cell_levels", sides.cell_levels, (n_elem,), np.int32)
    if sides.side_width.size:
        _check_array("side_width", sides.side_width, (S_,), np.float64)
    if sides.cell_area.size or zl is not None:
        _check_array("cell_area", sides.cell_area, (n_elem,), np.float64)
    _check_array("closed_sides", sides.closed_sides, (S_,), np.bool_)
    if not 1 <= n <= n_elem:
        raise ValueError(f"SideGrid: n_wet = {n} of {n_elem} cells; at least one cell must be wet")

    e = _first(np.where(np.arange(n_elem) < n, sides.cell_levels <= 0, sides.cell_levels != 0))
    if e is not None:
        raise ValueError(f"SideGrid: cell {e} has {sides.cell_levels[e]} levels, but n_wet = {n}: "
                         "the wet cells come first, the dry ones after them have 0 levels")
    e = _first(~(np.isfinite(sides.cell_area[:n]) & (sides.cell_area[:n] > 0)))
    if e is not None:
        raise ValueError(f"SideGrid: cell {e} is wet and has the area {sides.cell_area[e]:g}")

    c = np.sort(elem_nodes[:n], axis=1)
    e = _first((c[:, 0] < 0) | (c[:, 1:] == c[:, :-1]).any(axis=1))
    if e is not None:
        raise ValueError(f"SideGrid: cell {e} has the corner nodes {elem_nodes[e].tolist()}; a cell "
                         "with velocities on its sides is a quadrilateral with four different corners")

    ids = sides.cell_sides[:n].reshape(-1)
    k = _first((ids < 0) | (ids >= S_))
    if k is not None:
        raise ValueError(f"SideGrid: {_slot(k)} names side {ids[k]}; a wet cell has four sides "
                         f"0 .. {S_ - 1}")
    k = _first(sides.cell_sides[n:] != -1)
    if k is not None:
        raise ValueError(f"SideGrid: dry {_slot(4 * n + k)} names side {sides.cell_sides[n:].flat[k]}; "
                         "dry cells have no sides (-1)")
    k = _first(sides.cell_side_sign[n:] != 0)
    if k is not None:
        raise ValueError(f"SideGrid: dry {_slot(4 * n + k)} has sign "
                         f"{sides.cell_side_sign[n:].flat[k]}; dry cells have sign 0")
    sign = sides.cell_side_sign[:n].reshape(-1)
    k = _first(np.abs(sign) != 1)
    if k is not None:
        raise ValueError(f"SideGrid: {_slot(k)} has sign {sign[k]}, not +1 or -1")
    if sides.side_width.size:
        bad = ~(np.isfinite(sides.side_width) & (sides.side_width > 0))
        k = _first(bad[ids]) if bad.any() else None
        if k is not None:
            raise ValueError(f"SideGrid: {_slot(k)} (side {ids[k]}) has the width "
                             f"{sides.side_width[ids[k]]:g}")

    count = np.bincount(ids, minlength=S_)
    if (count > 2).any():
        i = ids[_first(count[ids] > 2)]
        raise ValueError(f"SideGrid: side {i} belongs to {count[i]} wet cells: "
                         + ", ".join(_slot(k) for k in np.flatnonzero(ids == i)))
    i = _first(count == 0)
    if i is not None:
        raise ValueError(f"SideGrid: side {i} belongs to no wet cell")
    # the two places p < q of every shared side
    first = np.empty(S_, np.int64)
    last = np.empty(S_, np.int64)
    first[ids[::-1]] = np.arange(ids.size)[::-1]
    last[ids] = np.arange(ids.size)
    shared = np.flatnonzero(count == 2)
    p, q = first[shared], last[shared]

    def ends(k):
        a, b = (elem_nodes[k // 4, _CORNERS[k % 4, c]] for c in (0, 1))
        return np.minimum(a, b), np.maximum(a, b)

    def refuse(bad, why):
        if bad.any():
            i = int(np.argmin(np.where(bad, p, ids.size)))
            raise ValueError(f"SideGrid: {_slot(p[i])} and {_slot(q[i])} share side {shared[i]} "
                             + why(i))

    (pa, pb), (qa, qb) = ends(p), ends(q)
    refuse((pa != qa) | (pb != qb), lambda i: (
        f"but not its corner nodes ({pa[i]}, {pb[i]} and {qa[i]}, {qb[i]}): one of them names "
        "a wrong side, or its corners are not in the order SW, SE, NE, NW"))
    refuse(_OUTWARD[p % 4] * sign[p] == _OUTWARD[q % 4] * sign[q], lambda i: (
        "with the same outward sign: what flows out of one cell must flow into the other "
        "(cell_side_sign)"))

    # sides with one wet cell: equal edges are neighbours once sorted
    k = last[count == 1]
    a, b = ends(k)
    order = np.lexsort((k, b, a))
    k, a, b = k[order], a[order], b[order]
    twin = (a[1:] == a[:-1]) & (b[1:] == b[:-1])
    closed = sides.closed_sides[ids[k]]
    twin &= ~(closed[1:] & closed[:-1])
    if twin.any():
        i = int(np.argmin(np.where(twin, k[:-1], ids.size)))
        c, d = k[i], k[i + 1]
        raise ValueError(f"SideGrid: {_slot(c)} (side {ids[c]}) and {_slot(d)} (side {ids[d]}) lie on "
                         "the same edge but are two sides; an open side has one id in both cells, "
                         "two sides on one edge must both be closed (closed_sides)")
    if isinstance(zl, TerrainSides):
        _check_terrain(sides, zl)
    elif zl is not None:
        _check_levels(sides, zl, shared, p, q)


def _check_terrain(sides: SideGrid, layers: TerrainSides) -> None:
    """The vertical part of :func:`check_side_grid` for layers that follow the bottom."""
    K = layers.cell_h.shape[0]
    _check_array("cell_h", layers.cell_h, (K, sides.cell_levels.size), np.float64)
    _check_array("side_h", layers.side_h, (K, sides.n_sides), np.float64)
    e = _first(sides.cell_levels[:sides.n_wet] != K)
    if e is not None:
        raise ValueError(f"SideGrid: cell {e} has {sides.cell_levels[e]} levels; with layers that "
                         f"follow the bottom a wet cell has all {K}")
    k = _first(~(np.isfinite(layers.cell_h) & (layers.cell_h > 0)))
    if k is not None:
        k, e = divmod(k, sides.cell_levels.size)
        raise ValueError(f"SideGrid: layer {k} of cell {e} has the thickness {layers.cell_h[k, e]:g}")
    k = _first(~(np.isfinite(layers.side_h) & (layers.side_h >= 0)
                 & ((layers.side_h > 0) | sides.closed_sides)))
    if k is not None:
        k, i = divmod(k, sides.n_sides)
        raise ValueError(f"SideGrid: layer {k} of side {i} has the thickness {layers.side_h[k, i]:g}; "
                         "an open side is open in all layers")


def _check_levels(sides: SideGrid, zl: ZLevelSides, shared: np.ndarray, p: np.ndarray,
                  q: np.ndarray) -> None:
    """The vertical part of :func:`check_side_grid`; ``shared`` are the sides of
    two wet cells, ``p`` and ``q`` their places in the flat ``cell_sides``."""
    n, S_, lev = sides.n_wet, sides.n_sides, sides.cell_levels
    if zl.cell_metres not in ("shrunk", "porous"):
        raise ValueError(f"SideGrid: cell_metres must be 'shrunk' or 'porous', got {zl.cell_metres!r}")
    if zl.zw.ndim != 1 or zl.zw.size < 2 or not (np.diff(zl.zw) > 0).all():
        raise ValueError("SideGrid: zw must hold at least two interfaces that increase downward")
    K = zl.zw.size - 1
    _check_array("zw", zl.zw, (K + 1,), np.float64)
    _check_array("cell_bottom_e3", zl.cell_bottom_e3, lev.shape, np.float64)
    _check_array("side_kb", zl.side_kb, (S_,), np.int32)
    _check_array("side_e3", zl.side_e3, (S_,), np.float64)
    e = _first(lev > K)
    if e is not None:
        raise ValueError(f"SideGrid: cell {e} has {lev[e]} levels, zw has {K}")
    e = _first(~(np.isfinite(zl.cell_bottom_e3[:n]) & (zl.cell_bottom_e3[:n] > 0)))
    if e is not None:
        raise ValueError(f"SideGrid: the lowest wet level of cell {e} has the thickness "
                         f"{zl.cell_bottom_e3[e]:g}")
    i = _first((zl.side_kb < -1) | (zl.side_kb >= K))
    if i is not None:
        raise ValueError(f"SideGrid: side {i} has its partial level at level {zl.side_kb[i]} of {K}")
    i = _first((zl.side_kb >= 0) & ~(np.isfinite(zl.side_e3) & (zl.side_e3 >= 0)))
    if i is not None:
        raise ValueError(f"SideGrid: side {i} has the thickness {zl.side_e3[i]:g} at its partial level")
    # water on both sides of it: the side is open there
    kb = zl.side_kb[shared]
    k = _first((kb >= 0) & (kb < np.minimum(lev[p // 4], lev[q // 4])) & (zl.side_e3[shared] == 0))
    if k is not None:
        raise ValueError(f"SideGrid: {_slot(p[k])} and {_slot(q[k])} are open to each other at level "
                         f"{kb[k]}, but their side {shared[k]} has the thickness 0 there")
