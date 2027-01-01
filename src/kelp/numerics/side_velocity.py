"""Velocity on the sides of quadrilateral cells: interpolation, 3-D step, sampling.

For meshes with ``mesh.sides`` (:mod:`kelp.core.side_grid`); a record holds one
speed per side (``uv_layout="side"``).

- **Interpolation** (Delandmeter & van Sebille 2019): the Numba kernel
  ``_interp_side_core`` and its entries ``interp_side_velocity`` (2-D, in the
  interpolator registry of :mod:`.interpolate`), ``interp_side_single`` and
  ``interp_side_velocity_3d``.  A 2-D evaluation (a field without ``w``) reads
  the surface speeds without the 3-D thicknesses, also on a 3-D mesh.
- **3-D step** ``side_step_3d`` (``mode.Fdrift3D``), called by the Euler /
  RK2 / RK4 steps of :mod:`.integrators`.
- **Sampling** ``sample_side_cells``: the value of a scalar in the containing
  cell, in 3-D linear in depth between the centres of its layers (NaN at or
  below the cell's floor, where the velocity is zero; for the scalars a module
  reads the lowest wet layer holds there).
- **The column of a particle** ``side_column`` / ``side_column_at``: the cell that
  contains it and the bed of that cell; ``module_bed`` / ``module_layer`` give the
  physics modules the bed, the layer and its thickness.
- **Diffusion** ``apply_side_kicks``: the uniform horizontal kick and the vertical
  ``A_z`` kick after the flow of the 3-D step.  A kick that would lead over land, end on
  land or below the bed of its end cell is not done, so a cloud that fills the water uniformly keeps
  doing so.

The 3-D step runs in the fractional level coordinate ``s = k + zeta`` (level ``k``,
``zeta`` the fraction within the containing cell's own thickness; the porous /
TRACMASS view of the C-grid): inside a cell the kernel is the index-space
scheme ``dxi/dt = Uflux/Vol``, ``dzeta/dt = Wflux/Vol``, and a side
crossing keeps ``s`` (the same flux per unit ``zeta`` on both sides), so a
crossing into a thinner partial bottom cell at the same level lands inside it,
above its floor.  A side that is closed at the particle's level (a neighbour
with fewer levels) carries no flux, but a large step can overshoot it, and a velocity term
knows of none.  Such a side is a wall: :func:`_along_the_closed_side`.  On
land the run ends the particle (``tracking._end_on_land``).  ``state.z`` stays metres everywhere else:
``z`` -> ``s`` with the start cell, ``s`` -> ``z`` with the end cell (an unchanged
``s`` in an unchanged cell keeps ``z``).  The metres are measured on the layers of
the cell (:class:`kelp.core.side_grid.SideLayers`), a diagnostic of ``s``: the dynamics use
the thicknesses.  With z-levels depth in metres
therefore jumps at a side between cells of different bottom thickness (bottom
level only), with layers that follow the bottom at every side where it slopes.
``cell_metres = "porous"`` measures the bottom cell on the full
reference layer instead: only metres change, never ``s``, lon or lat.

**In depth** the speed of a side is constant in a layer, or (``mode.uv_vertical: linear``, a
field with ``uv_vertical = "layer_linear"``) on the straight lines between the centres of the
layers of this side (:func:`_side_speed`).  ``w`` is the same in both.  With the lines the flow
into a layer no longer balances ``w`` at every depth: the tracks follow the shear, the layer
form keeps the volumes.

**The wall** is counted in layers, not in metres: closed is a cell without the layer the
particle is in, the same side that stops the flow.  Where a step ends in one, the part of the
way along the first closed side on the straight line is kept; where that is not possible the
particle goes back to the start of the step.  A lowest cell of another thickness is no
wall.  On layers that follow the bottom all cells have the same layers: there is none.
A particle that began the step in the water and ends at or below a floor without a wall, its
own or one behind land, is put on the bed there, :data:`BED_GAP` above the floor.  Only one
that begins below the floor of its cell rests there.
On the line between two cells, within the tolerance of the search, a particle is in the one
with more levels (:func:`_deeper_at_the_side`), at every stage: which one the search finds
depends on their numbers, and the flow brings a particle to a closed side as near as that.
The column, the layer and the scalars at a particle are those of the same cell (:func:`_cells_at`).

Each stage reads ``(U, V, ds/dt)`` from ONE containment search.  No stage
clamping, no pull-back: a stage or end point in a dry cell reads zero
velocity; a stage beyond the dry ring fails (``INTERPOLATION_FAILED``) and an end
outside the mesh is ``OUT_OF_BOUNDS``, as in every other path.  ``s`` is
clamped at the surface only (``s >= 0``; the continuity W leaves a surface
residual), never at the bottom of a stage: a level at or below a column's floor is land,
zero velocity.

**Moving layers** (``VelocityField.stretch``, the factor ``J`` of every cell; None: at rest,
and nothing below happens).  ``u`` is the speed of the model times the thickness of the side
over that at rest, ``w`` the flow through the moving interfaces, so the kernel, which weights
with the thicknesses at rest, returns transports; the three rates of a stage are divided by the
``J`` its field has in the cell of the stage.  ``z`` is the depth below the moving surface:
``z`` -> ``s`` with the ``J`` of the start of the step, ``s`` -> ``z`` with that of its end
(``stretch_end``).  A particle whose layer only rises and falls keeps ``s`` and moves in metres.

**Velocity terms** (wind and wave drift; ``stage_hook``) are added to ``U`` and
``V`` of every stage, at the stage's position and at the depth in metres its
``s`` has in the cell it lies in; ``s`` is kept at a side crossing, as for the
flow.  At a trial point on land or under a floor only the terms count.  In a step with
terms every end below the bed of a wet cell is put on that bed (:func:`into_column`), before
any kick, also that of a seed below the floor; an end in a dry cell is left to the caller.
"""
from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import numpy as np
try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    def prange(*args, **kwargs):
        return range(*args)

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT, clamp_lat, wrap_lon
from ..core.io import LazyLerpField, _probe_field
from ..core.mesh import (_find_containing_element_local, find_containing_elements,
                         find_containing_elements_walk, find_nearest_nodes)
from ..core.particles import FailureReason, ParticleState, ParticleStatus
from ..core.side_grid import E, N, S, W, ZLevelSides
from .bed import _deepest


# ---------------------------------------------------------------------------
# u/v from the normal speeds on the sides (Delandmeter & van Sebille 2019).
# The flux through each side is the speed times the side length; inside the
# cell the logical velocity is linear along its own axis,
# d(xi)/dt = ((1-xi)U0 + xi U1)/detJ, which keeps the interpolated field
# divergence-free where the fluxes are, and gives zero normal flow through
# land sides.
# ---------------------------------------------------------------------------
@njit(cache=True)
def _layer_thickness(zw, partial, own, table, i, k):
    """Thickness at rest of layer ``k`` of one cell or side ``i``: ``table[k, i]`` where the layers
    follow the bottom; with z-levels (an empty ``table``) that of the reference layer, or
    ``own[i]`` at its level ``partial``."""
    if table.shape[0] > 0:
        return table[k, i]
    if k == partial:
        return own[i]
    return zw[k + 1] - zw[k]


@njit(cache=True)
def _at(f, i):
    """Value ``i`` of a field ``f = (a, b, alpha, d, c)`` of flat arrays: ``a``, blended with
    ``b`` at ``alpha``, that blended with ``d`` at ``c``; an empty ``b`` or ``d`` leaves its blend
    out.  The arithmetic is that of :func:`kelp.core.io._blend`: the same bits as in the field
    blended whole."""
    a, b, alpha, d, c = f
    x = float(a[i])
    if b.shape[0] > 0:
        x = (1.0 - alpha) * x + alpha * float(b[i])
    if d.shape[0] > 0:
        x = (1.0 - c) * x + c * float(d[i])
    return x


@njit(cache=True)
def _side_speed(u_f, n_sides, zw, side_kb, side_e3, side_h, side_levels, i, k, zeta):
    """Speed of side ``i`` at the fraction ``zeta`` of its level ``k``, on the straight lines
    between the centres of its own layers: ``u_k`` at the centre, and at the interface to the next
    layer ``j`` the value ``(u_j h_k + u_k h_j) / (h_j + h_k)``, ``h`` the thickness of the side.
    Constant above the first centre and below the last (``side_levels``: the open levels)."""
    u = _at(u_f, k * n_sides + i)
    j = k - 1 if zeta < 0.5 else k + 1
    if j < 0 or max(j, k) >= side_levels[i]:
        return u
    h = _layer_thickness(zw, side_kb[i], side_e3, side_h, i, k)
    hj = _layer_thickness(zw, side_kb[i], side_e3, side_h, i, j)
    return u + (_at(u_f, j * n_sides + i) - u) * (abs(1.0 - 2.0 * zeta) * h / (h + hj))


@njit(cache=True)
def _interp_side_core(xp, yp, zp, nn_node, elem_hint, time_dir,
                      node_to_elems, node_to_elems_count, elem_nodes,
                      nodes_lon, nodes_lat, cell_sides, cell_side_sign, cell_levels,
                      n_sides, side_width, cell_area, zw, cell_bottom_e3, side_kb, side_e3,
                      cell_h, side_h, side_levels, u_f, w_f):
    """u/v(/w) at one point; ``u_f`` holds the values (:func:`_at`) of ``(S,)``, one speed per
    side, or ``(K*S,)`` layer-wise with ``zw`` (K+1 interfaces) given; so does ``w_f``.

    3-D (``zw`` non-empty): ``zp`` is the FRACTIONAL LEVEL ``s = k + zeta``
    (level ``k = floor(s)``, ``zeta`` the fraction within the containing
    cell's own thickness; see :func:`side_step_3d`).  u/v are the 2-D formula
    on the sides at level ``k``: constant within the level (``side_levels`` empty), or
    :func:`_side_speed` with the open levels ``side_levels`` of the sides; ``w_f``
    ``((K+1)*E,)`` is linear in ``zeta``, and the third return value is
    ``ds/dt = ((1-zeta) w_k + zeta w_k+1) * area / (|detJ| e3cell)`` in levels
    per second: inside the cell ``dxi/dt = Uflux/Vol`` and ``dzeta/dt =
    Wflux/Vol`` with ``Vol = |detJ| e3cell``, so the field with constant speeds in a
    level is non-divergent (up to float32 rounding of the stored record).  Partial bottom cells: the
    lowest wet cell has the thickness ``cell_bottom_e3``; a side's thickness at
    level ``k`` is the reference layer except at its one partial level
    (``side_kb`` / ``side_e3``), and the fluxes are weighted by
    ``e3side/e3cell``.  Layers that follow the bottom: both thicknesses come from ``cell_h``
    ``(K, E)`` and ``side_h`` ``(K, S)``, which are empty for z-levels
    (:func:`_layer_thickness`).  ``s >= cell_levels`` (the floor) and the levels below
    are land: zero velocity, as dry cells are in 2-D.

    ``side_width`` holds the model's side lengths (empty = absent): with them
    the model's discrete continuity carries over (the Jacobian stays that of
    the local plane).  Without them the fluxes use plane edge lengths, each
    edge at the cosine of ITS OWN mean latitude.

    Returns ``(U, V, W, ok)`` in geographic m/s (east, north), consistent with
    the integrators' ``METERS_PER_DEG_LAT`` metric (``W``: see above).
    """
    if elem_hint >= 0:
        e = int(elem_hint)
    else:
        e, in_dom = _find_containing_element_local(
            xp, yp, nn_node, node_to_elems, node_to_elems_count,
            elem_nodes, nodes_lon, nodes_lat)
        if not in_dom:
            return 0.0, 0.0, 0.0, False
    if cell_levels[e] <= 0:
        # dry cell: zero velocity (land, as in Parcels)
        return 0.0, 0.0, 0.0, True
    iW = int(cell_sides[e, W]); iE = int(cell_sides[e, E])
    iS = int(cell_sides[e, S]); iN = int(cell_sides[e, N])
    kz = 0
    fW = 1.0; fE = 1.0; fS = 1.0; fN = 1.0
    e3c = 1.0
    if zw.shape[0] > 0:
        if zp >= cell_levels[e]:
            return 0.0, 0.0, 0.0, True
        kz = min(max(int(np.floor(zp)), 0), zw.shape[0] - 2)
        e3c = _layer_thickness(zw, cell_levels[e] - 1, cell_bottom_e3, cell_h, e, kz)
        fW = _layer_thickness(zw, side_kb[iW], side_e3, side_h, iW, kz) / e3c
        fE = _layer_thickness(zw, side_kb[iE], side_e3, side_h, iE, kz) / e3c
        fS = _layer_thickness(zw, side_kb[iS], side_e3, side_h, iS, kz) / e3c
        fN = _layer_thickness(zw, side_kb[iN], side_e3, side_h, iN, kz) / e3c
    # speeds along the cell's own axes
    if side_levels.shape[0] > 0:
        line = (u_f, n_sides, zw, side_kb, side_e3, side_h, side_levels)
        uW = cell_side_sign[e, W] * _side_speed(*line, iW, kz, zp - kz)
        uE = cell_side_sign[e, E] * _side_speed(*line, iE, kz, zp - kz)
        vS = cell_side_sign[e, S] * _side_speed(*line, iS, kz, zp - kz)
        vN = cell_side_sign[e, N] * _side_speed(*line, iN, kz, zp - kz)
    else:
        ko = kz * n_sides
        uW = cell_side_sign[e, W] * _at(u_f, ko + iW)
        uE = cell_side_sign[e, E] * _at(u_f, ko + iE)
        vS = cell_side_sign[e, S] * _at(u_f, ko + iS)
        vN = cell_side_sign[e, N] * _at(u_f, ko + iN)
    M = METERS_PER_DEG_LAT
    cosl = np.cos(yp * DEG2RAD)
    px = np.empty(4); py = np.empty(4)
    for k in range(4):
        nd = int(elem_nodes[e, k])
        px[k] = (((nodes_lon[nd] - xp + 180.0) % 360.0) - 180.0) * cosl * M
        py[k] = (nodes_lat[nd] - yp) * M
    # closed-form bilinear inverse of the point (0, 0) (Parcels v4)
    a0 = px[0]; a1 = px[1] - px[0]; a2 = px[3] - px[0]
    a3 = px[0] - px[1] + px[2] - px[3]
    b0 = py[0]; b1 = py[1] - py[0]; b2 = py[3] - py[0]
    b3 = py[0] - py[1] + py[2] - py[3]
    scale = max(abs(a1), abs(a2), abs(b1), abs(b2), 1e-30)
    aa = a3 * b2 - a2 * b3
    bb = a3 * b0 - a0 * b3 + a1 * b2 - a2 * b1
    cc = a1 * b0 - a0 * b1
    eta = 0.0
    if abs(aa) < 1e-12 * scale * scale:
        if abs(bb) < 1e-300:
            return 0.0, 0.0, 0.0, False
        eta = -cc / bb
    else:
        disc = bb * bb - 4.0 * aa * cc
        if disc < 0.0:
            disc = 0.0
        sq = np.sqrt(disc)
        r1 = (-bb + sq) / (2.0 * aa)
        r2 = (-bb - sq) / (2.0 * aa)
        d1 = max(0.0, -r1, r1 - 1.0)       # distance outside [0, 1]
        d2 = max(0.0, -r2, r2 - 1.0)
        eta = r1 if d1 <= d2 else r2
    eta = min(max(eta, 0.0), 1.0)
    den = a1 + a3 * eta
    den2 = b1 + b3 * eta
    if abs(den) >= abs(den2):
        xi = (0.0 - a0 - a2 * eta) / den
    else:
        xi = (0.0 - b0 - b2 * eta) / den2
    xi = min(max(xi, 0.0), 1.0)
    # edge lengths and normal fluxes (positive towards +xi / +eta)
    if side_width.shape[0] > 0:
        U0 = fW * uW * side_width[iW]; U1 = fE * uE * side_width[iE]
        V0 = fS * vS * side_width[iS]; V1 = fN * vN * side_width[iN]
    else:
        # true edge lengths: each edge at the cosine of its mean latitude
        L = np.empty(4)
        for k in range(4):
            na = int(elem_nodes[e, k]); nb = int(elem_nodes[e, (k + 1) % 4])
            dl = ((nodes_lon[nb] - nodes_lon[na] + 180.0) % 360.0) - 180.0
            cm = np.cos(0.5 * (nodes_lat[na] + nodes_lat[nb]) * DEG2RAD)
            L[k] = np.hypot(dl * cm * M, (nodes_lat[nb] - nodes_lat[na]) * M)
        # edges: 0 = S (c0-c1), 1 = E (c1-c2), 2 = N (c2-c3), 3 = W (c3-c0)
        U0 = fW * uW * L[3]; U1 = fE * uE * L[1]; V0 = fS * vS * L[0]; V1 = fN * vN * L[2]
    dxdxi = (1.0 - eta) * a1 + eta * (px[2] - px[3])
    dydxi = (1.0 - eta) * b1 + eta * (py[2] - py[3])
    dxdeta = (1.0 - xi) * a2 + xi * (px[2] - px[1])
    dydeta = (1.0 - xi) * b2 + xi * (py[2] - py[1])
    det = dxdxi * dydeta - dxdeta * dydxi
    adet = abs(det)                       # either index-space handedness
    if adet < 1e-12 * scale * scale:
        return 0.0, 0.0, 0.0, False
    dxi = ((1.0 - xi) * U0 + xi * U1) / adet
    deta = ((1.0 - eta) * V0 + eta * V1) / adet
    U = dxdxi * dxi + dxdeta * deta
    V = dydxi * dxi + dydeta * deta
    ds = 0.0
    if w_f[0].shape[0] > 0:
        n_elem = cell_levels.shape[0]
        zeta = min(max(zp - kz, 0.0), 1.0)
        ds = ((1.0 - zeta) * _at(w_f, kz * n_elem + e)
              + zeta * _at(w_f, (kz + 1) * n_elem + e)) * cell_area[e] / (adet * e3c)
    return time_dir * U, time_dir * V, time_dir * ds, True


@njit(parallel=True, cache=True)
def _loop_interp_side(P, alive_mask, lons, lats, zs, nn_nodes, elems, time_dir,
                      node_to_elems, node_to_elems_count, elem_nodes,
                      nodes_lon, nodes_lat, cell_sides, cell_side_sign, cell_levels,
                      n_sides, side_width, cell_area, zw, cell_bottom_e3, side_kb, side_e3,
                      cell_h, side_h, side_levels, u_f, w_f, out_u, out_v, out_w, ok):
    for i in prange(P):
        if not alive_mask[i]:
            continue
        u, v, w, success = _interp_side_core(
            lons[i], lats[i], zs[i], int(nn_nodes[i]), int(elems[i]), time_dir,
            node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat,
            cell_sides, cell_side_sign, cell_levels, n_sides, side_width, cell_area,
            zw, cell_bottom_e3, side_kb, side_e3, cell_h, side_h, side_levels, u_f, w_f)
        out_u[i] = u
        out_v[i] = v
        out_w[i] = w
        ok[i] = success


_ABSENT = np.empty(0)     # stands in for an absent w field (and, in 2-D, for zw)
#: the vertical arguments of a 2-D mesh
_FLAT = ZLevelSides(_ABSENT, _ABSENT, np.empty(0, np.int32), _ABSENT, "shrunk").tables
_ALL_LEVELS = np.empty(0, np.int32)     # no ``side_levels``: constant in the layers


@njit(cache=True)
def one_record(a):
    """The flat array ``a`` as a field of :func:`_at` without a blend.  Its own empty part stands for the
    records that are not there: one type for Numba, so the kernels are compiled once."""
    return a, a[:0], 0.0, a[:0], 0.0


def _point_values(vel, name):
    """The array ``name`` (``u`` or ``w``) of ``vel`` for :func:`_at`; an absent one is empty.

    A :class:`~kelp.core.io.LazyLerpField` gives the arrays of its records, also where its first
    parent is lazy (a later stage of a step between two records), so that a step costs by the
    particles and not by the mesh.  A blend that exists already is taken as it is."""
    def flat(x):
        return np.ascontiguousarray(x).reshape(-1)

    def blends(x):
        return isinstance(x, LazyLerpField) and name not in vars(x)

    if _probe_field(vel, name) is None:
        return one_record(_ABSENT)
    if not blends(vel) or blends(vel.vel_b):
        return one_record(flat(getattr(vel, name)))
    start, last = vel.vel_a, flat(getattr(vel.vel_b, name))
    if not blends(start):
        return flat(getattr(start, name)), last, vel.alpha, last[:0], 0.0
    a, b = (flat(getattr(x, name)) for x in (start.vel_a, start.vel_b))
    return a, b, start.alpha, last, vel.alpha


def _side_mesh_args(mesh, three_d, linear=False):
    """The mesh arguments of :func:`_interp_side_core`.  A 2-D evaluation
    (``three_d`` false: the record has no layers) gets an empty ``zw``, so it never
    takes the kernel's 3-D thickness branch, also on a 3-D mesh (whose partial cells
    would weight the surface fluxes by ``e3side / e3cell``).  ``linear``: the speeds are
    linear in depth between the centres of the layers."""
    sides = mesh.sides
    return (mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes,
            mesh.nodes_lon, mesh.nodes_lat, sides.cell_sides, sides.cell_side_sign,
            sides.cell_levels, sides.n_sides, sides.side_width, sides.cell_area,
            *(sides.vertical.tables if three_d else _FLAT),
            sides.side_levels if linear else _ALL_LEVELS)


def _side_args(mesh, vel, three_d):
    """:func:`_side_mesh_args` for the record ``vel`` (``three_d``: it has a ``w``);
    refuses a record that does not fit the mesh."""
    sides = mesh.sides
    if sides is None:
        raise ValueError("uv_interp 'side' needs a mesh with velocities on the cell "
                         "sides (mesh.sides)")
    if vel.uv_layout != "side":
        raise ValueError(
            f"uv_interp 'side' needs uv_layout='side', got {vel.uv_layout!r}")
    n_if = 0 if sides.vertical is None else sides.vertical.n_layers + 1
    n_sides, n_elem = sides.n_sides, mesh.n_elements
    u, w = _probe_field(vel, "u"), _probe_field(vel, "w")
    if not (u.shape == (n_if - 1, n_sides) and w.shape == (n_if, n_elem) if three_d
            else u.shape[-1] == n_sides):
        raise ValueError(
            f"the record does not fit the mesh: u {u.shape}"
            + (f", w {w.shape}" if three_d else "")
            + f" for {n_sides} sides, {n_elem} cells and {n_if} interfaces")
    return _side_mesh_args(mesh, three_d,
                           three_d and getattr(vel, "uv_vertical", "layer") == "layer_linear")


def interp_side_single(xp: float, yp: float, layer: int, mesh, vel, node_idx: int,
                       time_dir: float = 1.0, *, elem: int = -1
                       ) -> Tuple[float, float, bool]:
    """u/v from the side speeds at one point (signature of ``interp_barycentric_single``).

    Parameters
    ----------
    xp, yp : float
        Position (deg).
    layer : int
        Unused (the 2-D path reads one layer).
    mesh : Mesh
        A mesh with ``sides``.
    vel : VelocityField
        ``u`` on the sides (``uv_layout="side"``).
    node_idx : int
        Nearest-node hint for the containment search.
    time_dir : float
        ``+1`` forward, ``-1`` backward in time (flips the velocity sign).
    elem : int
        Pre-validated containing element, ``-1`` = search.

    Returns
    -------
    U, V : float
        East / north velocity (m/s).
    ok : bool
        False outside every element.
    """
    a = _side_args(mesh, vel, False)
    U, V, _W, ok = _interp_side_core(xp, yp, 0.0, int(node_idx), int(elem),
                                     time_dir, *a, _point_values(vel, "u"), one_record(_ABSENT))
    return U, V, ok


def interp_side_velocity_3d(lon, lat, z, mask, mesh, vel, nn_nodes, time_dir=1.0, *,
                            elems=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """u/v(/w) from the side speeds for the ``mask`` particles (Delandmeter & van
    Sebille 2019).

    Parameters
    ----------
    lon, lat : ndarray (P,)
        Positions (deg).
    z : ndarray (P,)
        Fractional level ``s`` for a 3-D field (``vel.w`` set); ignored for a
        2-D one, which reads the surface speeds without the 3-D thicknesses.
    mask : ndarray of bool (P,)
        Particles to evaluate.
    mesh : Mesh
        A mesh with ``sides``.
    vel : VelocityField
        ``u`` on the sides, ``(S,)`` or ``(K, S)``, and in 3-D ``w`` ``(K+1, E)``
        on the level interfaces of the cells.  Checked against the mesh.  In 3-D its
        ``uv_vertical`` says how ``u`` runs in depth: ``"layer"`` or ``"layer_linear"``.
        Of a :class:`~kelp.core.io.LazyLerpField` only the values the particles read are blended.
    nn_nodes : ndarray of int (P,) or None
        Nearest-node hints for the containment search; None where ``elems`` names the
        element of every ``mask`` particle.
    time_dir : float
        ``+1`` forward, ``-1`` backward in time.
    elems : ndarray of int (P,) or None
        Pre-validated containing elements (edge-walk tracker), ``-1`` = search.

    Returns
    -------
    U, V : ndarray (P,)
        East / north velocity (m/s).
    W : ndarray (P,)
        Zero in 2-D; ``ds/dt`` (levels per second) in 3-D.
    ok : ndarray of bool (P,)
        False for a point outside every element, or beyond the dry ring.
    """
    a = _side_args(mesh, vel, _probe_field(vel, "w") is not None)
    P = lon.shape[0]
    U = np.zeros(P); V = np.zeros(P); W = np.zeros(P)
    ok = np.zeros(P, dtype=bool)
    el = (np.full(P, -1, dtype=np.int32) if elems is None
          else np.asarray(elems, dtype=np.int32))
    if nn_nodes is None:
        nn_nodes = el                            # not read
    _loop_interp_side(P, mask, lon, lat, np.asarray(z, dtype=np.float64), nn_nodes, el,
                      time_dir, *a, _point_values(vel, "u"), _point_values(vel, "w"), U, V, W, ok)
    return U, V, W, ok


def interp_side_velocity(state, mesh, vel, nn_nodes, time_dir=1.0, layer=0, *,
                         elems=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """u/v from the side speeds for all active particles (2-D).

    Parameters
    ----------
    state : ParticleState
        Particles; the alive ones are evaluated.
    mesh, vel, nn_nodes, time_dir, elems
        As for :func:`interp_side_velocity_3d`.
    layer : int
        Unused (the 2-D path reads one layer).

    Returns
    -------
    U, V : ndarray (P,)
        East / north velocity (m/s).
    ok : ndarray of bool (P,)
        False for a particle outside every element.
    """
    U, V, _W, ok = interp_side_velocity_3d(state.lon, state.lat, np.zeros(state.n_particles),
                                           state.alive_mask, mesh, vel, nn_nodes,
                                           time_dir, elems=elems)
    return U, V, ok


# ---------------------------------------------------------------------------
# 3-D step (fractional level coordinate)
# ---------------------------------------------------------------------------
# scheme -> (stage fractions a_n: stage n starts at x + a_n * dt * k_{n-1},
#            weights b_n)
_BUTCHER = {"euler": ((0.0,), (1.0,)),
            "rk2": ((0.0, 0.5), (0.0, 1.0)),
            "rk4": ((0.0, 0.5, 0.5, 1.0), (1 / 6, 1 / 3, 1 / 3, 1 / 6))}


def _stretch_of(stretch, e, ok):
    """The stretch of the cells ``e``, 1 where no cell was found (``ok`` False)."""
    return np.where(ok, stretch[np.where(ok, e, 0)], 1.0)


def _stretch_at_end(vel, stretch_end):
    """The stretch at the end of a step that starts with ``vel``: ``stretch_end``, or that of
    the start where none is given; None for layers at rest."""
    return vel.stretch if vel.stretch is None or stretch_end is None else stretch_end


def _layers_of(mesh, e, ok):
    """The layers of the mesh, the cells ``e`` with 0 where none was found (``ok`` False), and their
    wet levels, 0 there: the arguments of the questions of :class:`~kelp.core.side_grid.SideLayers`."""
    e = np.where(ok, e, 0)
    return mesh.sides.vertical, e, np.where(ok, mesh.sides.cell_levels[e], 0)


def cell_thickness(mesh, e, ok, k, stretch=None):
    """Thickness (m) of level ``k`` (clipped to the valid range) in the cell
    ``e`` (``ok``: found); returns ``(k, e3)``
    (:class:`~kelp.core.side_grid.SideLayers`, ``thickness``).

    ``stretch`` ((E,), here and in the functions below): moving layers,
    ``VelocityField.stretch`` at the instant asked for; all levels of a cell are thicker
    by this factor than at rest.  None: layers at rest."""
    vertical, e, levels = _layers_of(mesh, e, ok)
    k = np.clip(k, 0, vertical.n_layers - 1)
    e3 = vertical.thickness(k, e, levels)
    return k, e3 if stretch is None else e3 * _stretch_of(stretch, e, ok)


def cell_floor(mesh, e, ok, stretch=None):
    """Floor (m) of the cell ``e`` (``ok``: found): the depth of the fractional
    level coordinate ``s = cell_levels``, at and below which the velocity is zero;
    0 in a dry cell, NaN where no cell was found.  ``stretch``: the floor below the
    moving surface."""
    ok = np.asarray(ok, dtype=bool)
    vertical, e, levels = _layers_of(mesh, e, ok)
    floor = vertical.floor(e, levels)
    if stretch is not None:
        floor = floor * _stretch_of(stretch, e, ok)
    return np.where(ok, floor, np.nan)


def level_coord(mesh, e, ok, z=None, s=None, stretch=None):
    """Metres <-> fractional level in the cell ``e`` (``ok``: found):
    ``z -> s`` (given ``z``) or ``s -> z`` (given ``s``), measured with the
    thickness of :func:`cell_thickness`.  The water of a cell has ``s < cell_levels`` down to its
    floor, and an ``s`` at or below the floor gives no depth above the floor.

    ``stretch``: ``z`` is the depth below the moving surface.  The levels are those of the
    column at rest: ``z`` is divided by the stretch first, or the depth multiplied by it last."""
    if stretch is not None:
        by = _stretch_of(stretch, e, ok)
        if s is None:
            return level_coord(mesh, e, ok, z=z / by)
        return level_coord(mesh, e, ok, s=s) * by
    vertical, e, levels = _layers_of(mesh, e, ok)
    return vertical.level_of(z, e, levels) if s is None else vertical.depth_of(s, e, levels)


def locate_cells(mesh, lon, lat, hint=None):
    """``(cell, found, nearest)`` of the positions ``lon, lat`` (deg): the cell that contains
    each, int32, -1 where none does.

    Without ``hint`` the cells are searched from the nearest nodes, which are returned too.
    With ``hint``, a cell near each position (``numerics.elem_search: walk``; -1: none known),
    the search crosses edges from there; it finds the same cells, and ``nearest`` is None.
    """
    if hint is not None:
        return *find_containing_elements_walk(mesh, lon, lat, hint), None
    nearest = find_nearest_nodes(mesh, lon, lat)
    return *find_containing_elements(mesh, lon, lat, nearest), nearest


def _deeper_at_the_side(mesh, lon, lat, s, e, ok):
    """The cells ``e`` (``ok``: found) of the points at the levels ``s``.  Where ``s`` lies at or
    below the floor of a wet cell and the point on its edge, within the tolerance of the search:
    the cell with the most levels of those that meet there.  ``e`` itself when none changes."""
    levels = _layers_of(mesh, e, ok)[2]
    i = np.flatnonzero((levels > 0) & (s >= levels))
    if not i.size:
        return e
    cell = e[i]
    _deepest(lon[i], lat[i], cell, mesh.sides.cell_levels, mesh.node_to_elems,
             mesh.node_to_elems_count, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat)
    if (cell == e[i]).all():
        return e
    e = e.copy()
    e[i] = cell
    return e


def _cells_at(mesh, lon, lat, z, nearest, stretch=None):
    """``(cell, found, s)`` of particles at the depths ``z`` (m): the cell that contains each, searched
    from the nearest node, at a closed side the one in which the step has the particle
    (:func:`_deeper_at_the_side`), and the level there.  ``z`` None: the cell of the search and no
    level.  ``stretch`` as for :func:`cell_thickness`, at the instant of ``z``."""
    e, ok = find_containing_elements(mesh, lon, lat, nearest)
    if z is None:
        return e, ok, None
    s = level_coord(mesh, e, ok, z=z, stretch=stretch)
    deeper = _deeper_at_the_side(mesh, lon, lat, s, e, ok)
    if deeper is not e:
        e, s = deeper, level_coord(mesh, deeper, ok, z=z, stretch=stretch)
    return e, ok, s


def _along_the_closed_side(mesh, state, e0, lon, lat, s, e1, mask):
    """The rule for a step that ends in a wet cell without the layer of the particle.

    That layer is the one of the end, or the lowest of the start cell where the step went through
    its floor.  Kept is the part of the way along the first closed side
    (:func:`kelp.engine.coast.along_the_ice`); where that leads over land, over the edge of the
    mesh or into another cell without the layer, the particle goes back to the start of the step.  Its
    level stays that of the end, not below the floor of the start cell.  A step whose line comes to
    land first is left to the rules of the coast.

    Parameters
    ----------
    mesh, state
        ``state`` at the start of the step; with ``elem`` the cells are searched by the edge walk.
    e0, e1 : ndarray (P,) int32
        The cells of the two ends.
    lon, lat, s : ndarray (P,)
        The end of the step: degrees and fractional level.
    mask : ndarray (P,) bool
        Particles whose step was made; both cells were found.

    Returns
    -------
    lon, lat, s, e1 : ndarray (P,)
        The new end; the arrays themselves when no particle meets a wall.
    """
    own = _layers_of(mesh, e0, mask)[2]
    k = np.minimum(np.floor(s), own - 1)
    e1 = _deeper_at_the_side(mesh, lon, lat, k, e1, mask)
    there = _layers_of(mesh, e1, mask)[2]
    i = np.flatnonzero((e1 != e0) & (there > 0) & (k >= there))
    if not i.size:
        return lon, lat, s, e1
    from ..engine.coast import LAND_FIRST, SLID, along_the_ice, water_neighbors
    depth = -(k[i] + 1.0)
    lon0, lat0 = state.lon[i], state.lat[i]
    lon1, lat1, found = along_the_ice(
        lon0, lat0, lon[i], lat[i], e0[i], depth, mesh.sides.level_tops, mesh.elem_nodes,
        mesh.nodes_lon, mesh.nodes_lat, water_neighbors(mesh), depth)
    i, lon0, lat0, lon1, lat1, found = (
        a[found != LAND_FIRST] for a in (i, lon0, lat0, lon1, lat1, found))
    cell, inside, _ = locate_cells(mesh, lon1, lat1, None if state.elem is None else e0[i])
    cell = _deeper_at_the_side(mesh, lon1, lat1, k[i], cell, inside)
    along = (found == SLID) & (_layers_of(mesh, cell, inside)[2] > k[i])
    lon, lat, s, e1 = lon.copy(), lat.copy(), s.copy(), e1.copy()
    lon[i], lat[i] = np.where(along, lon1, lon0), np.where(along, lat1, lat0)
    s[i] = np.minimum(s[i], own[i])
    e1[i] = np.where(along, cell, e0[i])
    return lon, lat, s, e1


def side_step_3d(state: ParticleState, vel, mesh, dt: float, time_dir: float,
                 scheme: str, kwargs: dict) -> ParticleState:
    """One Euler / RK2 / RK4 step in 3-D with velocities on the cell sides.

    Parameters
    ----------
    state : ParticleState
        Particles with ``z`` in metres (positive down).  With ``elem`` (the edge walk) every
        search of a cell starts from the last one known, and the new state has the end cells.
    vel : VelocityField
        Side speeds and interface w of the current record.
    mesh : Mesh
        A mesh with ``sides`` and ``sides.vertical``.
    dt : float
        Step (s), positive.
    time_dir : float
        ``+1`` forward, ``-1`` backward in time.
    scheme : {"euler", "rk2", "rk4"}
        Stage scheme.
    kwargs : dict
        Integrator options: ``vel_next`` / ``dt_to_next`` (temporal
        interpolation between two records), ``stretch_end`` (moving layers: ``J`` of all
        cells, (E,), at the end of the step; absent: that of ``vel``), ``diffusion``
        (:func:`apply_side_kicks`) and ``stage_hook`` (the velocity terms,
        ``stage_hook(n, lon, lat, z, U, V, ok, mask) -> (U, V, ok)`` with ``z``
        in metres below the surface of that stage; from the generic RK driver).  ``U``,
        ``V`` and what the hook adds or puts in their place are speeds in m/s: the
        division by ``J`` is done before it.  With a velocity lock also
        ``w_hold`` (no vertical motion where True), ``final_hook`` (the hold of
        ``_rk4_step_unfused``, its ``z_new`` in levels) and ``kh_scale`` (no kick
        where 0, or None).  ``recon`` (PCHIP) is refused.

    Returns
    -------
    ParticleState
        New state.  A step into a cell without the layer of the particle ends along the
        closed side or at its start (:func:`_along_the_closed_side`).
        A stage or end point that leaves the mesh keeps the start
        position and gets ``status = OUTSIDE`` with the matching
        ``FailureReason``.  ``u``, ``v`` are the first stage's velocities (m/s),
        the terms included, and ``w`` is dz/dt (m/s) in the start cell (moving layers:
        relative to the layer, ``ds/dt`` times its thickness).

    Raises
    ------
    NotImplementedError
        ``kwargs`` carries PCHIP reconstruction, or diffusion other than the schemes
        ``uniform`` and ``hastings1970`` with one ``Kh`` for both axes.
    ValueError
        ``em`` / ``m1`` together with the ``A_z`` kick.
    """
    from . import integrators as I
    if kwargs.get("recon") is not None:
        raise NotImplementedError(
            "the 3-D step on cell sides does not support temporal (PCHIP) reconstruction")
    diffusion = kwargs.get("diffusion")
    if diffusion is not None:
        I._reject_em_m1_az(diffusion)
        if (diffusion.scheme not in ("uniform", "hastings1970")
                or diffusion.kh_x != diffusion.kh_y):
            raise NotImplementedError(
                "the 3-D step on cell sides supports diffusion of the scheme 'uniform' or "
                f"'hastings1970' with kh_x == kh_y only; got {diffusion.scheme!r}, {diffusion.kh_x} and "
                f"{diffusion.kh_y}")
    alive = state.alive_mask
    if not alive.any():
        return I._zero_dead_velocity(state)
    a, b = _BUTCHER[scheme]
    stages = I._make_stage_vels(vel, kwargs.get("vel_next"),
                                kwargs.get("dt_to_next"), dt, a, lazy=True)
    ok = alive.copy()
    walk = state.elem is not None
    # start cell: s0 and stage 1; from a fresh nearest node, a carried one may be stale (-1)
    e0, ok0, nn = locate_cells(mesh, state.lon, state.lat, state.elem)
    moving, end_stretch = vel.stretch is not None, _stretch_at_end(vel, kwargs.get("stretch_end"))
    s0 = level_coord(mesh, e0, ok0, z=state.z, stretch=vel.stretch)
    e = _deeper_at_the_side(mesh, state.lon, state.lat, s0, e0, ok0)
    if e is not e0:
        e0, s0 = e, level_coord(mesh, e, ok0, z=state.z, stretch=vel.stretch)
    found = ok0

    def metres(e, found, s, stretch):
        # an unchanged s in the start cell keeps z (a particle at rest, or on land or below a
        # floor, is not re-measured) and moves with its layer only; after a side crossing the
        # same s has another depth where the bottom cell is thinner (shrunk)
        z = state.z
        if moving:
            z = z * (_stretch_of(stretch, e, found) / _stretch_of(vel.stretch, e0, ok0))
        return np.where((s == s0) & (e == e0), z,
                        level_coord(mesh, e, found, s=s, stretch=stretch))
    hook, w_hold = kwargs.get("stage_hook"), kwargs.get("w_hold")
    ks, first = [], None
    for n, sv in enumerate(stages):
        if n:
            lon = wrap_lon(state.lon + a[n] * ks[-1][0])
            lat = clamp_lat(state.lat + a[n] * ks[-1][1])
            s = s0 + a[n] * ks[-1][2]
            e, found, nn = locate_cells(mesh, lon, lat, e if walk else None)
            e = _deeper_at_the_side(mesh, lon, lat, s, e, found)
        else:
            lon, lat, s = state.lon, state.lat, s0
        U, V, W, ok_n = interp_side_velocity_3d(lon, lat, s, ok & found, mesh, sv, nn, time_dir,
                                                elems=e)
        if moving:                               # transports -> rates, before any speed is added
            by = _stretch_of(sv.stretch, e, found)
            U, V, W = U / by, V / by, W / by
        if w_hold is not None:
            W = np.where(w_hold, 0.0, W)
        if hook is not None:
            U, V, ok_n = hook(n, lon, lat, metres(e, found, s, sv.stretch), U, V, ok_n, ok)
        if n == 0:
            first = (U, V, W)
        I._note_tried(state, ok & ~ok_n, lon, lat)
        ok = ok & ok_n
        ks.append((dt * U / I._z0(lat), dt * V / METERS_PER_DEG_LAT, dt * W))
    d = [sum(bn * k[c] for bn, k in zip(b, ks)) for c in range(3)]
    lon = np.where(ok, wrap_lon(state.lon + d[0]), state.lon)
    lat = np.where(ok, clamp_lat(state.lat + d[1]), state.lat)
    s = np.where(ok, np.maximum(s0 + d[2], 0.0), s0)
    held = np.zeros(ok.size, dtype=bool)
    if kwargs.get("final_hook") is not None:
        held = kwargs["final_hook"](lon, lat, s, alive & ~ok)
        lon, lat, s = (np.where(held, o, n_) for o, n_ in
                       ((state.lon, lon), (state.lat, lat), (s0, s)))
    e1, in_dom, _ = locate_cells(mesh, lon, lat, e if walk else None)   # end cell: the domain check and s -> z
    if held.any():
        e1 = np.where(held, e0, e1)          # it has not moved, and its level is one of this cell
    interp_failed = alive & ~ok
    domain_failed = ok & ~in_dom
    failed = interp_failed | domain_failed
    I._note_tried(state, domain_failed, lon, lat)
    lon, lat, s = (np.where(failed, o, n_) for o, n_ in
                   ((state.lon, lon), (state.lat, lat), (s0, s)))
    made = in_dom & alive & ~(failed | held)
    lon, lat, s, e1 = _along_the_closed_side(mesh, state, e0, lon, lat, s, e1, made)
    nn = find_nearest_nodes(mesh, lon, lat)
    status = state.status.copy()
    status[failed] = ParticleStatus.OUTSIDE
    z = np.where(~alive | failed, state.z, metres(e1, in_dom, s, end_stretch))
    # who began in the water does not come to rest at a floor, where the velocity is zero; in the
    # flow alone a seed below its floor stays where it is, a step with terms lifts it onto the bed.
    # A level above the floor can be the depth of the floor: 1e-9 m is more than any rounding
    low = made
    if hook is None:
        low = made & (s0 < _layers_of(mesh, e0, made)[2])
        low &= (s >= _layers_of(mesh, e1, made)[2]) | (z > cell_floor(mesh, e1, made, end_stretch) - 1e-9)
    if low.any():
        z_top = float(mesh.sides.vertical.nominal[0])
        z = into_column(z, side_column(mesh, e1, low, z_top, end_stretch), z_top)
    # vel_w in m/s: the first stage's ds/dt times the start cell's thickness
    _, e3 = cell_thickness(mesh, e0, ok0, np.floor(s0).astype(int), vel.stretch)
    w_ms = first[2] * e3
    reason = I._update_failure_reason(
        state.failure_reason, {FailureReason.INTERPOLATION_FAILED: interp_failed,
                               FailureReason.OUT_OF_BOUNDS: domain_failed})
    out = state.replace(lon=lon, lat=lat, z=z, status=status, nearest_node=nn,
                        u=first[0], v=first[1], w=w_ms, failure_reason=reason,
                        elem=np.where(failed, e0, e1) if walk else None)
    if diffusion is None:
        return out
    kicked = apply_side_kicks(state.replace(elem=e0) if walk else state, out, mesh, vel, dt,
                              time_dir, diffusion, e1, in_dom, end_stretch)
    kh_scale = kwargs.get("kh_scale")
    return kicked if kh_scale is None else I._restore_locked_kick(out, kicked, kh_scale)


# ---------------------------------------------------------------------------
# The column of a particle and the diffusion kicks
# ---------------------------------------------------------------------------
#: how far above the floor of its cell a module or a kick holds a particle (m).  At the
#: floor itself (``s = cell_levels``) the velocity is zero, and rounding would decide on
#: which side of it a particle lies; 1 mm above, it moves with the bottom current.
BED_GAP = 1e-3


class SideColumn(NamedTuple):
    """The water column of every particle.

    Attributes
    ----------
    cell : ndarray (P,) int32
        The cell that contains the particle; 0 where ``wet`` is False.
    wet : ndarray (P,) bool
        A wet cell contains the particle.
    bed : ndarray (P,) float64
        :data:`BED_GAP` above the floor of that cell, not above ``z_top``; ``z_top`` where
        ``wet`` is False.
    stretch : ndarray (P,) float64 or None
        Moving layers: the stretch of that cell at the instant of ``bed``, 1 where no cell was
        found; None for layers at rest.
    """
    cell: np.ndarray
    wet: np.ndarray
    bed: np.ndarray
    stretch: Optional[np.ndarray] = None


def side_column(mesh, e, ok, z_top: float, stretch=None) -> SideColumn:
    """The :class:`SideColumn` of the cells ``e`` (``ok``: found) under a surface at
    ``z_top`` (m); ``stretch`` as for :func:`cell_floor` (:data:`BED_GAP` stays in metres)."""
    cell = np.where(ok, e, 0)
    wet = ok & (mesh.sides.cell_levels[cell] > 0)
    bed = np.where(wet, np.fmax(cell_floor(mesh, e, ok, stretch) - BED_GAP, z_top), float(z_top))
    return SideColumn(np.where(wet, cell, 0).astype(np.int32), wet, bed,
                      None if stretch is None else _stretch_of(stretch, e, ok))


def side_column_at(mesh, lon, lat, nearest, mask, z_top: float, stretch=None, z=None) -> SideColumn:
    """The :class:`SideColumn` of the positions ``lon, lat`` (deg): the cells are searched
    from the nearest nodes ``nearest`` where ``mask`` is True; elsewhere ``wet`` is False.
    ``stretch`` as for :func:`side_column`.  ``z``: the depths of the particles (m) at the instant
    of ``stretch``; with them a particle at a closed side has the column of the cell with its layer
    (:func:`_cells_at`)."""
    e, ok = np.zeros(len(lon), dtype=np.int32), np.zeros(len(lon), dtype=bool)
    idx = np.flatnonzero(mask)
    if idx.size:
        e[idx], ok[idx], _ = _cells_at(mesh, lon[idx], lat[idx], None if z is None else z[idx],
                                       nearest[idx], stretch)
    return side_column(mesh, e, ok, z_top, stretch)


def into_column(z, column: SideColumn, z_top: float) -> np.ndarray:
    """The depths ``z`` (m) with those of particles in a wet cell put between ``z_top`` and the
    bed of their :class:`SideColumn`: where a vertical kick may start from, and where a step
    with velocity terms ends."""
    return np.where(column.wet, np.minimum(np.maximum(z, z_top), column.bed), z)


def apply_side_kicks(start: ParticleState, post_det: ParticleState, mesh, vel, dt: float,
                     time_dir: float, diffusion, e: np.ndarray, ok: np.ndarray,
                     stretch_end=None) -> ParticleState:
    """The diffusion kicks after the flow of a 3-D step: horizontal, then vertical.

    Both work in the wet column of the cell that contains the particle, from the surface to
    the bed (:class:`SideColumn`).  First the depth is put into that column, the particles
    of ``diffusion.surfaced`` at the surface.  The horizontal kick (great circle, the draws
    of every other mesh) keeps the depth in metres.  Where it would end on land or below
    the bed of its end cell, or lead over land into the water behind
    (:func:`kelp.engine.coast.stopped_on_the_way`, the same for a kick and the one back), it is
    not done: the particle keeps the end of the flow.  Land at the border of the raster has no
    cells: a kick out of the mesh whose line comes to a closed side first is one onto land.  Any
    other kick out of the mesh ends the particle at the start of the step, as the flow does.
    The kick of the scheme ``hastings1970`` is that of :func:`.varying_kh.cell_kick`, which ends no
    particle.  The vertical ``A_z`` kick then folds at the surface and the bed of the cell the particle is
    in now; SURFACED particles get none.  On land nothing moves.

    Parameters
    ----------
    start : ParticleState
        The start of the step; with the edge walk ``elem`` holds its cells.
    post_det : ParticleState
        The end of the flow.
    mesh, vel, dt, time_dir
        As for :func:`side_step_3d`.
    diffusion : DiffusionStepArgs
        Scheme ``uniform`` or ``hastings1970``, ``kh_x == kh_y``.
    e, ok : ndarray (P,)
        The cell of every particle at the end of the flow, and whether one was found.
    stretch_end : ndarray (E,) or None
        Moving layers: the stretch at the end of the step, which gives the beds of both
        kicks (None: that of ``vel``).

    Returns
    -------
    ParticleState
        ``post_det`` itself without a source (``Kh`` = 0 and no ``A_z``).
    """
    from . import integrators as I
    if not diffusion.has_horizontal_kick and I._az_source(diffusion, vel) is None:
        return post_det
    z_top = float(mesh.sides.vertical.nominal[0])
    stretch = _stretch_at_end(vel, stretch_end)
    column = side_column(mesh, e, ok & post_det.alive_mask, z_top, stretch)
    z = into_column(post_det.z, column, z_top)
    if diffusion.surfaced is not None:
        z = np.where(column.wet & diffusion.surfaced, z_top, z)
    out = post_det.replace(z=z)
    if diffusion.scheme == "hastings1970":
        from .varying_kh import cell_kick
        out, column = cell_kick(out, mesh, dt, diffusion, vel, column, z_top, stretch)
    elif diffusion.has_horizontal_kick:
        out, column = _horizontal_side_kick(start, out, mesh, dt, diffusion, column, z_top,
                                            stretch)
    return I._apply_split_az_kick(start, out, mesh, dt, diffusion, vel, time_dir=time_dir,
                                  column=column)


def _horizontal_side_kick(start, state, mesh, dt, diffusion, column, z_top, stretch):
    """The horizontal part of :func:`apply_side_kicks`: the new state and its column."""
    from ..engine.coast import COAST, shelf_elements, stopped_on_the_way, water_neighbors
    from .diffusion import _fill_uniform_kicks, sphere_displace_arrays
    from .integrators import _note_tried, _update_failure_reason
    kh = float(diffusion.kh_x)
    dx, dy = _fill_uniform_kicks(
        kh, kh, float(dt), np.uint64(diffusion.seed), np.uint64(diffusion.real_id),
        np.uint64(diffusion.step_i), state.alive_mask, state.n_particles,
        np.uint64(diffusion.pid_offset))
    lon, lat = sphere_displace_arrays(np.ascontiguousarray(state.lon, dtype=np.float64),
                                      np.ascontiguousarray(state.lat, dtype=np.float64),
                                      dx, dy, column.wet)
    nn, idx = state.nearest_node.copy(), np.flatnonzero(column.wet)
    e, inside = np.zeros(nn.size, dtype=np.int32), np.zeros(nn.size, dtype=bool)
    e[idx], inside[idx], near = locate_cells(
        mesh, lon[idx], lat[idx], None if state.elem is None else column.cell[idx])
    nn[idx] = find_nearest_nodes(mesh, lon[idx], lat[idx]) if near is None else near
    end = side_column(mesh, e, inside, z_top, stretch)
    done, lost = end.wet & (state.z <= end.bed), column.wet & ~inside
    idx = np.flatnonzero(done | lost)
    free = stopped_on_the_way(
        mesh, state.lon[idx], state.lat[idx], lon[idx], lat[idx], column.cell[idx],
        neighbors=water_neighbors(mesh), closed=shelf_elements(mesh)) != COAST
    done[idx] &= free
    lost[idx] &= free               # out of the mesh over a closed side: onto land
    _note_tried(state, lost, lon, lat, (state.lon, state.lat))

    def pick(kicked, name):
        old = getattr(state, name)
        return np.where(done, kicked, np.where(lost, getattr(start, name), old))
    status = state.status.copy()
    status[lost] = ParticleStatus.OUTSIDE
    nn = np.where(done, nn, state.nearest_node)
    nn[lost] = find_nearest_nodes(mesh, start.lon[lost], start.lat[lost])
    out = state.replace(
        lon=pick(lon, "lon"), lat=pick(lat, "lat"), z=pick(state.z, "z"), status=status,
        nearest_node=nn, elem=None if state.elem is None else pick(e, "elem"),
        failure_reason=_update_failure_reason(
            state.failure_reason, {FailureReason.OUT_OF_BOUNDS: lost}))
    return out, SideColumn(np.where(done, end.cell, column.cell), column.wet & ~lost,
                           np.where(done, end.bed, column.bed), None if stretch is None else
                           np.where(done, end.stretch, column.stretch))


# ---------------------------------------------------------------------------
# The column of a physics module
# ---------------------------------------------------------------------------


def module_bed(mesh, lon, lat, nearest, mask, z_top, stretch=None, z=None) -> np.ndarray:
    """The bed (m) at which the modules hold a particle: :data:`BED_GAP` above the floor of
    the cell that contains it, not above ``z_top``.

    Parameters
    ----------
    mesh : Mesh
        A mesh with ``sides`` and ``sides.vertical``.
    lon, lat : ndarray (P,)
        Positions (deg).
    nearest : ndarray of int (P,)
        Nearest-node hints for the containment search.
    mask : ndarray of bool (P,)
        Particles to evaluate.
    z_top : float
        The depth of the sea surface (m).
    stretch : ndarray (E,) or None
        Moving layers: ``VelocityField.stretch`` at the instant; None = layers at rest.
    z : ndarray (P,) or None
        The depths of the particles (m), as for :func:`side_column_at`.

    Returns
    -------
    ndarray (P,)
        Depths, float64; ``z_top`` outside ``mask``, in a dry cell and outside every cell.
    """
    return side_column_at(mesh, lon, lat, nearest, mask, z_top, stretch, z).bed


def module_bed_layer(mesh, lon, lat, nearest, mask, stretch=None, z=None) -> np.ndarray:
    """The thickness (m) of the lowest wet layer of the cell that contains a particle
    (:func:`cell_thickness`); the arguments are those of :func:`module_bed`.  Float64, 0 outside
    ``mask``, in a dry cell and outside every cell."""
    out = np.zeros(len(lon))
    idx = np.flatnonzero(mask)
    if idx.size:
        e, ok, _ = _cells_at(mesh, lon[idx], lat[idx], None if z is None else z[idx], nearest[idx],
                             stretch)
        levels = np.where(ok, mesh.sides.cell_levels[np.where(ok, e, 0)], 0)
        thick = cell_thickness(mesh, e, ok, np.maximum(levels - 1, 0), stretch)[1]
        out[idx] = np.where(levels > 0, thick, 0.0)
    return out


def module_layer(mesh, lon, lat, z, nearest, mask, stretch=None) -> Tuple[np.ndarray, np.ndarray]:
    """The layer a particle is in and the thickness (m) of that layer in its own cell
    (:func:`cell_thickness`); at and below the floor of the cell its lowest wet layer.

    Parameters
    ----------
    mesh, lon, lat, nearest, mask, stretch
        As for :func:`module_bed`.
    z : ndarray (P,)
        Depths (m).

    Returns
    -------
    layer, layer_dz : ndarray (P,)
        Both float64; layer 0 and its thickness at rest outside ``mask``.
    """
    layer = np.zeros(len(lon))
    layer_dz = np.full(len(lon), mesh.sides.vertical.thickness(0, 0, 0))
    idx = np.flatnonzero(mask)
    if idx.size:
        e, ok, s = _cells_at(mesh, lon[idx], lat[idx], z[idx], nearest[idx], stretch)
        k = np.floor(s).astype(int)
        lowest = mesh.sides.cell_levels[np.where(ok, e, 0)] - 1
        layer[idx], layer_dz[idx] = cell_thickness(mesh, e, ok, np.minimum(k, lowest), stretch)
    return layer, layer_dz


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample_side_cells(values, mesh, lons, lats, zs=None, *, alive=None,
                      nearest=None, hold_bed=False, stretch=None, method="linear"):
    """Value of a cell scalar at particle positions: that of the containing cell, never
    interpolated from cell to cell.

    At a closed side, within the tolerance of the search, that is the cell with the layer of the
    particle, as in the step (:func:`_cells_at`).  Decided where one of the fields is layer-wise,
    then for all of them.

    A field on the layers (``K`` rows) is linear in depth between the centres of the layers of
    this cell, constant above the first and below the last centre; the lowest layer counts with
    its own thickness (:func:`cell_thickness`).  Where the next layer has no number the value of
    the layer holds.  Any other field gives the value of the cell, or of its row.

    Parameters
    ----------
    values : ndarray (E,) or (K, E), or a sequence of them
        One value per cell (land NaN), 2-D or layer-wise.  A list or tuple of
        such fields is sampled with one containment search.
    mesh : Mesh
        A mesh with ``sides``.
    lons, lats : ndarray (P,)
        Particle positions (deg).
    zs : ndarray (P,) or None
        Depths (m); required for layer-wise ``values``.  The depth is converted
        to the fractional level ``s`` of the containing cell (as the 3-D step
        does, :func:`level_coord`): the layer is ``floor(s)``, and a depth at
        or below the column's floor (``s >= cell_levels``: below the bottom
        cell's own thickness) samples NaN.
    alive : ndarray of bool (P,) or None
        Particles to sample (default: all).
    nearest : ndarray of int (P,) or None
        Nearest-node hints for the containment search.
    hold_bed : bool
        The rule of the scalars a module reads: at and below the floor of a wet
        cell the value of its lowest wet layer holds.  False (sampled scalars,
        statistics): NaN there.
    stretch : ndarray (E,) or None
        Moving layers: ``VelocityField.stretch`` at the instant of ``values``; None = layers at rest.
    method : str
        ``numerics.sample_interp``: ``"nearest"`` gives the value of the layer; every other name
        the lines in depth.

    Returns
    -------
    ndarray (P,), or a list of them for a sequence of fields
        The value in the wet cell containing the particle; NaN
        outside every cell, for a dry cell, at or below the column's
        floor (layer-wise ``values`` without ``hold_bed``), or for a dead particle.
    """
    many = isinstance(values, (list, tuple))
    fields = list(values) if many else [values]
    for v in fields:
        if v.shape[-1] != mesh.n_elements:
            raise ValueError(f"values.shape[-1]={v.shape[-1]} does not match the "
                             f"{mesh.n_elements} cells of the mesh")
    P = len(lons)
    alive = np.ones(P, dtype=bool) if alive is None else np.asarray(alive)
    outs = [np.full(P, np.nan) for _ in fields]
    idx = np.nonzero(alive)[0]
    if idx.size == 0:
        return outs if many else outs[0]
    nn = (find_nearest_nodes(mesh, lons[idx], lats[idx]) if nearest is None
          else np.asarray(nearest)[idx])
    layered = any(v.ndim == 2 for v in fields)
    e, ok, s = _cells_at(mesh, lons[idx], lats[idx],
                         np.asarray(zs, dtype=np.float64)[idx] if layered else None, nn, stretch)
    e = np.where(ok, e, 0)
    levels = mesh.sides.cell_levels[e]
    land = ~ok | (levels == 0)
    if layered:
        # at or below the column's floor (s >= cell_levels) is land, NaN, or (hold_bed) the
        # lowest wet layer
        layer = np.floor(s).astype(int)
        if hold_bed:
            layer, below = np.minimum(layer, levels - 1), land
        else:
            below = land | (s >= levels)
        # the next layer towards the particle and its share: at the centre 0, half way 1/2
        # between layers of one thickness
        near = layer + np.where(s - layer < 0.5, -1, 1)
        h, h_near = (cell_thickness(mesh, e, ok, k)[1] for k in (layer, near))
        share = np.where((method != "nearest") & (near >= 0) & (near < levels),
                         np.abs(1.0 - 2.0 * (s - layer)) * h / (h + h_near), 0.0)
    for v, out in zip(fields, outs):
        if v.ndim == 2:
            k = np.clip(layer, 0, v.shape[0] - 1)
            x = v[k, e].astype(np.float64)
            if v.shape[0] == mesh.sides.vertical.n_layers:
                rows = np.flatnonzero(share > 0)
                other = v[near[rows], e[rows]].astype(np.float64)
                rows, other = rows[np.isfinite(other)], other[np.isfinite(other)]
                x[rows] += share[rows] * (other - x[rows])
            out[idx] = np.where(below, np.nan, x)
        else:
            out[idx] = np.where(land, np.nan, v[e])
    return outs if many else outs[0]


__all__ = [
    "BED_GAP",
    "SideColumn",
    "apply_side_kicks",
    "cell_floor",
    "cell_thickness",
    "interp_side_single",
    "interp_side_velocity",
    "interp_side_velocity_3d",
    "locate_cells",
    "into_column",
    "level_coord",
    "module_bed",
    "module_bed_layer",
    "module_layer",
    "sample_side_cells",
    "side_column",
    "side_column_at",
    "side_step_3d",
]
