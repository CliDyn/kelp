"""Kernels of pure sea-ice drift (``numerics/ice_drift.py``).

The ice velocity is interpolated with a concentration mask: a stencil node
counts only where its concentration ``A``, ``u`` and ``v`` are finite and
``A >= floor`` (inclusive), the barycentric or Wachspress weights are clamped
at zero and renormalised over the valid nodes.  The concentration at the
point uses every finite node, zeros included.  The ice step evaluates every
RK stage; an outside stage ends the step at once, an all-masked stage adds
zero velocity and the step then reverts the particle with the ``all_masked``
scratch flag; otherwise the arrival gets the containment check of the fused
kernels.

Plane cases are put on the equator (node columns at ``x / 111 120 m``
degrees, the particle on latitude 0 with ``v = 0``), where the KELP metric
moves a particle ``U * dt`` metres per step and the weights equal the plane
ones.  Every expected number below is stated in the docstring of its test.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.mesh import (
    _find_containing_element_local,
    _polygon_weights,
    build_boundary_info,
    find_nearest_nodes,
)
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.numerics.interpolate import _interp_barycentric_core_tinterp
from kelp.numerics.ice_drift import (
    IceStepArgs,
    _ice_fields,
    _masked_bary_core,
    _masked_bary_elem,
    _masked_combine,
    ice_post_eval,
    ice_step_2d,
)

from tests._sea_ice_meshes import (
    equator_strip_mesh,
    lonlat_mesh,
    quad_mesh,
    strip_column,
)

DAY = 86400.0
CONC = "siconc"
FLOOR = 0.01
NO_JIT = os.environ.get("NUMBA_DISABLE_JIT", "0") == "1"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _combine(w, u, v, A, floor=FLOOR, time_dir=1.0, nv=None):
    w = np.asarray(w, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    return _masked_combine(w, u, v, A, len(w) if nv is None else nv,
                           float(floor), float(time_dir))


def _field(u, v, A):
    u = np.asarray(u, dtype=np.float64)
    return VelocityField(u=u, v=np.asarray(v, dtype=np.float64),
                         eta=np.zeros_like(u), uv_layout="node",
                         scalars={CONC: np.asarray(A, dtype=np.float64)})


def _uniform(mesh, u, v, A):
    n = mesh.n_nodes
    return _field(np.full(n, u), np.full(n, v), np.full(n, A))


def _state(lons, lats):
    st = make_state(np.atleast_1d(np.asarray(lons, dtype=np.float64)),
                    np.atleast_1d(np.asarray(lats, dtype=np.float64)))
    return st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8))


def _ice(P, discrete=False, floor=FLOOR, scale=1.0):
    return IceStepArgs.make(P, CONC, floor, scale, discrete)


def _core_args(mesh):
    return (mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes,
            mesh.nodes_lon, mesh.nodes_lat)


def _core(mesh, lon, lat, alpha0, alpha, a, b, t, time_dir=1.0, floor=FLOOR,
          scale=1.0):
    """``_masked_bary_core`` at one point with the fields of three records."""
    nn = int(find_nearest_nodes(mesh, np.array([lon]), np.array([lat]))[0])
    return _masked_bary_core(
        lon, lat, nn, time_dir, alpha0, alpha, *_core_args(mesh),
        a.u, a.v, b.u, b.v, t.u, t.v,
        a.scalars[CONC], b.scalars[CONC], t.scalars[CONC],
        scale, floor, float(mesh.r_earth))


def _march(state, mesh, rec_at, t0, dt, n_steps, time_dir, order, ice,
           record_dt=DAY):
    """Steps of a time-interpolated run as the loop forms them: the bracket
    of the step start in travel direction (a ``LazyLerpField``), the record
    ahead as ``vel_next`` and the distance to it as ``dt_to_next``."""
    for n in range(n_steps):
        t = t0 + time_dir * n * dt
        if time_dir > 0:
            k = int(math.floor(t / record_dt + 1e-9))
            t_a, t_b, k_b = k * record_dt, (k + 1) * record_dt, k + 1
            alpha = (t - t_a) / record_dt
            dt_to_next = t_b - t
        else:
            k = int(math.ceil(t / record_dt - 1e-9))
            t_a, t_b, k_b = k * record_dt, (k - 1) * record_dt, k - 1
            alpha = (t_a - t) / record_dt
            dt_to_next = t - t_b
        a, b = rec_at(k), rec_at(k_b)
        vel = LazyLerpField(a, b, alpha)
        state = ice_step_2d(state, vel, b, dt_to_next, mesh, dt,
                            float(time_dir), ice, order)
    return state


def _plane_stencil(fx, eta=0.3):
    """Columns and plane barycentric weights of a point at ``fx`` element
    widths and ``eta`` element heights in a rectangle split along its SW-NE
    diagonal (lower triangle ``xi >= eta``)."""
    i = int(math.floor(fx))
    xi = fx - i
    if xi >= eta:     # (SW, SE, NE)
        return (i, i + 1, i + 1), (1.0 - xi, xi - eta, eta)
    return (i, i + 1, i), (1.0 - eta, xi, eta - xi)   # (SW, NE, NW)


# ---------------------------------------------------------------------------
# 1-7: the masked combination on given weights
# ---------------------------------------------------------------------------

def test_masked_combine_edge_element_speeds():
    """Ice edge on a plane with 25 km elements: ice (``A = 0.9``,
    ``u = 0.10 m/s``) on columns ``<= 4``, open water (``A = 0``, ``u = 0``)
    beyond.  The masked speed is 0.10 m/s at every fraction ``f = 0.25, 0.5,
    0.75, 0.8333, 0.9`` of the edge element and at 81.25, 87.5, 93.75 km in
    the element upstream (tolerance 1e-15), where the plain weights give
    ``(1 - f) * 0.10``.  With a smeared column 5 (``A = 0.005``,
    ``u = 0.02 m/s``) the masked speed stays 0.10 where the plain blend gives
    0.08, 0.06, 0.04, 0.028.  The same holds through the full masked core on
    the equator strip.  Mutant: no concentration mask -> red (the plain
    ``(1 - f) u0``); no renormalisation -> red (``W u0``)."""
    u0 = 0.10
    dx = 25000.0
    cols_u = np.where(np.arange(11) <= 4, u0, 0.0)
    cols_A = np.where(np.arange(11) <= 4, 0.9, 0.0)
    smear_u = cols_u.copy(); smear_u[5] = 0.02
    smear_A = cols_A.copy(); smear_A[5] = 0.005
    x_nodes = dx * np.arange(11)
    mesh = equator_strip_mesh(x_nodes)
    col = np.arange(mesh.n_nodes) % 11
    for cu, cA, fxs, plain in (
            (cols_u, cols_A, (3.25, 3.5, 3.75), lambda f: u0),
            (cols_u, cols_A, (4.25, 4.5, 4.75, 4.8333, 4.9),
             lambda f: (1.0 - f) * u0),
            (smear_u, smear_A, (4.25, 4.5, 4.75, 4.9),
             lambda f: (1.0 - f) * u0 + f * 0.02)):
        for fx in fxs:
            cols, lam = _plane_stencil(fx)
            u = cu[list(cols)]
            A = cA[list(cols)]
            U, V, allm, _, _ = _combine(lam, u, np.zeros(3), A)
            assert not allm
            assert abs(U - u0) <= 1e-15, (fx, U)
            assert V == 0.0
            f = fx - math.floor(fx)
            assert abs(float(np.dot(lam, u)) - plain(f)) <= 1e-15
            # the same through the masked core on the equator strip
            rec = _field(cu[col], np.zeros(mesh.n_nodes), cA[col])
            lon = fx * dx / METERS_PER_DEG_LAT
            Uc, Vc, ok, allc, _, _ = _core(mesh, lon, 0.0, 0.0, 0.0,
                                           rec, rec, rec)
            assert ok and not allc
            assert abs(Uc - u0) <= 1e-15, (fx, Uc)
            nn = int(find_nearest_nodes(mesh, np.array([lon]),
                                        np.array([0.0]))[0])
            Up, _, okp = _interp_barycentric_core_tinterp(
                lon, 0.0, nn, 1.0, 0.0, 0.0, *_core_args(mesh),
                rec.u, rec.v, rec.u, rec.v, rec.u, rec.v,
                float(mesh.r_earth))
            assert okp and abs(Up - plain(f)) <= 1e-12


def test_masked_combine_clamps_negative_weights():
    """Weights ``(2e-6, -1e-6, 1 - 1e-6)`` (inside the containment tolerance
    of -1e-6), node 3 masked (``A = 0``), ``u = (0.10, 0.05, 0.30)``: the
    clamped masked speed is 0.10 m/s (tolerance 1e-15).  Mutant: no clamp
    -> red (renormalising the raw weights gives ``2 * 0.10 - 0.05 = 0.15``)."""
    U, V, allm, _, _ = _combine((2e-6, -1e-6, 1.0 - 1e-6), (0.10, 0.05, 0.30),
                                (0.0, 0.0, 0.0), (0.9, 0.9, 0.0))
    assert not allm
    assert abs(U - 0.10) <= 1e-15
    assert V == 0.0


def test_masked_combine_inclusive_floor():
    """Weights ``(0.5, 0.3, 0.2)``, ``u = (0.02, 0.10, 0)``,
    ``A = (0.01, 0.9, 0)``, floor 0.01: node 1 at exactly the floor is valid,
    ``(0.5 * 0.02 + 0.3 * 0.10) / 0.8 = 0.05 m/s``; with
    ``A_1 = 0.01 - 1e-12`` it is masked, 0.10 m/s (tolerance 1e-15).
    Mutant: ``A > floor`` -> red (0.10 at the floor)."""
    lam = (0.5, 0.3, 0.2)
    u = (0.02, 0.10, 0.0)
    U, _, _, _, _ = _combine(lam, u, (0, 0, 0), (0.01, 0.9, 0.0))
    assert abs(U - 0.05) <= 1e-15
    U, _, _, _, _ = _combine(lam, u, (0, 0, 0), (0.01 - 1e-12, 0.9, 0.0))
    assert abs(U - 0.10) <= 1e-15


def test_masked_combine_near_edge_quad():
    """Unit square, point ``(0.5, -5e-7)`` just outside the south edge (the
    fan containment accepts it): Wachspress weights
    ``(0.50000025, 0.50000025, -2.5e-7, -2.5e-7)``.  With
    ``u = (0.12, 0.08, 0.30, 0.30)``: all valid 0.10; corner 2 NaN 0.12 (raw
    renormalisation 0.1199998, below every valid node); corner 3 NaN 0.10;
    the concentration with corner 2 NaN and ``A = (0.9, NaN, 0.5, 0.5)`` is
    0.9; all corners below the floor -> all-masked, ``U = V = 0``.
    Tolerance 1e-15.  Mutant: no clamp -> red (0.1199998)."""
    sx = np.array([0.0, 1.0, 1.0, 0.0])
    sy = np.array([0.0, 0.0, 1.0, 1.0])
    w = _polygon_weights(0.5, -5e-7, sx, sy, 4)
    np.testing.assert_allclose(
        w, [0.50000025, 0.50000025, -2.5e-7, -2.5e-7], rtol=0, atol=1e-15)
    nan = float("nan")
    uq = (0.12, 0.08, 0.30, 0.30)
    z4 = (0.0, 0.0, 0.0, 0.0)
    U, _, allm, _, _ = _combine(w, uq, z4, (0.9,) * 4)
    assert not allm and abs(U - 0.10) <= 1e-15
    U, _, _, _, _ = _combine(w, (0.12, nan, 0.30, 0.30), z4,
                             (0.9, nan, 0.9, 0.9))
    assert abs(U - 0.12) <= 1e-15
    U, _, _, _, _ = _combine(w, (0.12, 0.08, nan, 0.30), z4,
                             (0.9, 0.9, nan, 0.9))
    assert abs(U - 0.10) <= 1e-15
    _, _, _, Ap, Aok = _combine(w, uq, z4, (0.9, nan, 0.5, 0.5))
    assert Aok and abs(Ap - 0.9) <= 1e-15
    U, V, allm, _, _ = _combine(w, uq, z4, (0.005,) * 4)
    assert allm and U == 0.0 and V == 0.0


def test_masked_combine_nan_land_and_nan_velocity():
    """Weights ``(0.3, 0.3, 0.4)``.  A NaN land node (``u = (0.05, 0.05,
    NaN)``, ``A = (0.9, 0.9, NaN)``): masked 0.05 m/s, finite, concentration
    0.9.  An ice node with a NaN velocity (``A_3 = 0.9``, ``u_3 = NaN``): it
    is invalid too, 0.05 m/s (zeroing the NaN would give 0.03), and the
    concentration is 0.9.  Mutant: the mask without the velocity's finite
    test -> red (NaN)."""
    nan = float("nan")
    lam = (0.3, 0.3, 0.4)
    U, V, allm, Ap, Aok = _combine(lam, (0.05, 0.05, nan), (0.0, 0.0, nan),
                                   (0.9, 0.9, nan))
    assert not allm and math.isfinite(U) and math.isfinite(V)
    assert abs(U - 0.05) <= 1e-15 and V == 0.0
    assert Aok and abs(Ap - 0.9) <= 1e-15
    U, V, allm, Ap, Aok = _combine(lam, (0.05, 0.05, nan), (0.0, 0.0, 0.0),
                                   (0.9, 0.9, 0.9))
    assert not allm and abs(U - 0.05) <= 1e-15 and V == 0.0
    assert Aok and abs(Ap - 0.9) <= 1e-15


def _reference_vector(lam, u, v, A, floor, time_dir):
    """The mask and the concentration at the point in NumPy over many
    three-node stencils at once, sums left to right (the order of the scalar
    kernel)."""
    m = np.isfinite(A) & np.isfinite(u) & np.isfinite(v)
    m &= np.where(np.isfinite(A), A, 0.0) >= floor
    w = np.where(m, np.maximum(lam, 0.0), 0.0)
    W = w[:, 0] + w[:, 1] + w[:, 2]
    su = (w[:, 0] * np.where(m[:, 0], u[:, 0], 0.0)
          + w[:, 1] * np.where(m[:, 1], u[:, 1], 0.0)
          + w[:, 2] * np.where(m[:, 2], u[:, 2], 0.0))
    sv = (w[:, 0] * np.where(m[:, 0], v[:, 0], 0.0)
          + w[:, 1] * np.where(m[:, 1], v[:, 1], 0.0)
          + w[:, 2] * np.where(m[:, 2], v[:, 2], 0.0))
    has = W > 0.0
    D = np.where(has, W, 1.0)
    U = time_dir * np.where(has, su / D, 0.0)
    V = time_dir * np.where(has, sv / D, 0.0)
    f = np.isfinite(A)
    wf = np.where(f, np.maximum(lam, 0.0), 0.0)
    Wf = wf[:, 0] + wf[:, 1] + wf[:, 2]
    sa = (wf[:, 0] * np.where(f[:, 0], A[:, 0], 0.0)
          + wf[:, 1] * np.where(f[:, 1], A[:, 1], 0.0)
          + wf[:, 2] * np.where(f[:, 2], A[:, 2], 0.0))
    ok = Wf > 0.0
    Ap = np.where(ok, sa / np.where(ok, Wf, 1.0), 0.0)
    return U, V, ~has, Ap, ok


def _all_stencils(lam, u, v, A, nv, floor, time_dir):
    n = lam.shape[0]
    out = np.zeros((n, 5))
    for k in range(n):
        U, V, allm, Ap, ok = _masked_combine(lam[k], u[k], v[k], A[k], nv,
                                             floor, time_dir)
        out[k, 0] = U
        out[k, 1] = V
        out[k, 2] = 1.0 if allm else 0.0
        out[k, 3] = Ap
        out[k, 4] = 1.0 if ok else 0.0
    return out


def test_masked_combine_random_stencils():
    """200 000 seeded random stencils (Dirichlet weights, ``A`` uniform in
    ``[-0.005, 0.05)`` so many nodes are below the floor 0.01, ``u``, ``v``
    normal with sigma 0.2; seed 20261214): 195 924 have a valid node.  Every
    masked value lies within the valid nodes' range (1e-15), equals ``u0``
    when the valid nodes hold ``u0`` (1e-15), ``time_dir = -1`` flips the
    sign exactly, all values are finite, the result is bit-identical to the
    NumPy form of the equations, and a triangle padded with a fourth slot of
    weight 0 and ``A = NaN`` gives bit-identical ``U, V, A_p``.  (The
    weights here are non-negative; the clamp is pinned by the clamp and the
    near-edge quad tests.)  Mutant: ``time_dir`` dropped -> red (the backward
    values equal the forward ones)."""
    rng = np.random.default_rng(20261214)
    n = 200000
    lam = rng.dirichlet((1.0, 1.0, 1.0), size=n)
    A = rng.uniform(-0.005, 0.05, size=(n, 3))
    u = rng.normal(0.0, 0.2, size=(n, 3))
    v = rng.normal(0.0, 0.2, size=(n, 3))
    fwd = _all_stencils(lam, u, v, A, 3, FLOOR, 1.0)
    bwd = _all_stencils(lam, u, v, A, 3, FLOOR, -1.0)
    U, V, allm = fwd[:, 0], fwd[:, 1], fwd[:, 2] == 1.0
    assert np.isfinite(fwd[:, :2]).all()
    assert int((~allm).sum()) == 195924
    np.testing.assert_array_equal(bwd[:, 0], -U)
    np.testing.assert_array_equal(bwd[:, 1], -V)
    rU, rV, rall, rAp, rok = _reference_vector(lam, u, v, A, FLOOR, 1.0)
    np.testing.assert_array_equal(U, rU)
    np.testing.assert_array_equal(V, rV)
    np.testing.assert_array_equal(allm, rall)
    np.testing.assert_array_equal(fwd[:, 3], rAp)
    np.testing.assert_array_equal(fwd[:, 4] == 1.0, rok)
    m = A >= FLOOR
    assert not m[allm].any()
    assert (U[allm] == 0.0).all() and (V[allm] == 0.0).all()
    lo = np.where(m, u, np.inf).min(axis=1)
    hi = np.where(m, u, -np.inf).max(axis=1)
    val = ~allm
    assert (U[val] >= lo[val] - 1e-15).all()
    assert (U[val] <= hi[val] + 1e-15).all()
    u_const = np.where(m, 0.10, u)
    cst = _all_stencils(lam, u_const, v, A, 3, FLOOR, 1.0)
    assert (np.abs(cst[val, 0] - 0.10) <= 1e-15).all()
    # four slots: weight 0, A = NaN, u = v = 0 in the padded slot
    lam4 = np.concatenate([lam, np.zeros((n, 1))], axis=1)
    A4 = np.concatenate([A, np.full((n, 1), np.nan)], axis=1)
    u4 = np.concatenate([u, np.zeros((n, 1))], axis=1)
    v4 = np.concatenate([v, np.zeros((n, 1))], axis=1)
    pad = _all_stencils(lam4, u4, v4, A4, 4, FLOOR, 1.0)
    np.testing.assert_array_equal(pad, fwd)


def test_conc_at_point_finite_nodes():
    """Concentration at the point on given weights ``(0.3, 0.3, 0.4)``:
    ``A = (0.9, 0.0, NaN)`` -> ``A_p = (0.3 * 0.9) / 0.6 = 0.45``, valid;
    zeros count (the linear field) and NaN nodes drop out.  Every node NaN ->
    not valid, ``A_p = 0``.  Mutant: the concentration not NaN-aware -> red
    (NaN)."""
    nan = float("nan")
    lam = (0.3, 0.3, 0.4)
    _, _, _, Ap, ok = _combine(lam, (0.1, 0.1, 0.1), (0, 0, 0), (0.9, 0.0, nan))
    assert ok and abs(Ap - 0.45) <= 1e-15
    _, _, _, Ap, ok = _combine(lam, (0.1, 0.1, 0.1), (0, 0, 0), (0.9, 0.0, 0.3))
    assert ok and abs(Ap - (0.27 + 0.12)) <= 1e-15
    _, _, allm, Ap, ok = _combine(lam, (0.1, 0.1, 0.1), (0, 0, 0),
                                  (nan, nan, nan))
    assert not ok and Ap == 0.0 and allm


# ---------------------------------------------------------------------------
# 8: the geometry of the masked core
# ---------------------------------------------------------------------------

def test_masked_core_geometry_matches_plain_barycentric():
    """On a 1-degree lon/lat patch with ``A = 1`` everywhere and points well
    inside their triangles (non-negative weights), the masked core equals the
    plain time-interpolating barycentric core at 1 000 points to 1e-15
    relative (``u, v`` positive random node fields of three records, random
    bracket fraction and stage fraction incl. the endpoint shortcuts) and
    finds the same element.  On the convex quad ``(0, 0), (1, 0.1),
    (1.3, 1.2), (0.1, 0.9)`` the Wachspress weights reproduce the linear field
    ``0.05 + 0.02 lon - 0.03 lat`` at five interior points to 1e-14.
    Mutant: the vertex blend without the bracket fraction (``u_a`` only) ->
    red."""
    mesh = lonlat_mesh(0.0, 10.0, 40.0, 50.0, 1.0)
    rng = np.random.default_rng(7)
    N = mesh.n_nodes
    recs = [_field(rng.uniform(0.05, 0.15, N), rng.uniform(0.05, 0.15, N),
                   np.ones(N)) for _ in range(3)]
    a, b, t = recs
    E = mesh.n_elements
    alphas = [(0.0, 0.0), (0.0, 1.0), (0.3, 0.0), (0.3, 1.0), (0.0, 0.4)]
    for k in range(1000):
        e = int(rng.integers(E))
        bc = rng.uniform(0.05, 1.0, 3)
        bc /= bc.sum()
        verts = mesh.elem_nodes[e]
        lon = float(np.dot(bc, mesh.nodes_lon[verts]))
        lat = float(np.dot(bc, mesh.nodes_lat[verts]))
        if k < len(alphas):
            alpha0, alpha = alphas[k]
        else:
            alpha0, alpha = float(rng.uniform()), float(rng.uniform())
        nn = int(find_nearest_nodes(mesh, np.array([lon]), np.array([lat]))[0])
        elem, U, V, ok, allm, Ap, Aok = _masked_bary_elem(
            lon, lat, nn, 1.0, alpha0, alpha, *_core_args(mesh),
            a.u, a.v, b.u, b.v, t.u, t.v,
            a.scalars[CONC], b.scalars[CONC], t.scalars[CONC],
            1.0, FLOOR, float(mesh.r_earth))
        Up, Vp, okp = _interp_barycentric_core_tinterp(
            lon, lat, nn, 1.0, alpha0, alpha, *_core_args(mesh),
            a.u, a.v, b.u, b.v, t.u, t.v, float(mesh.r_earth))
        e_ref, in_dom = _find_containing_element_local(
            lon, lat, nn, *_core_args(mesh))
        assert ok and okp and in_dom and not allm and Aok
        assert elem == e_ref
        assert abs(U - Up) <= 1e-15 * abs(Up)
        assert abs(V - Vp) <= 1e-15 * abs(Vp)
        assert abs(Ap - 1.0) <= 1e-15
    # the quad
    qlon = [0.0, 1.0, 1.3, 0.1]
    qlat = [0.0, 0.1, 1.2, 0.9]
    qm = quad_mesh(qlon, qlat, [[0, 1, 2, 3]])
    lin = lambda x, y: 0.05 + 0.02 * x - 0.03 * y
    uq = np.array([lin(x, y) for x, y in zip(qlon, qlat)])
    rec = _field(uq, np.zeros(4), np.full(4, 0.9))
    for px, py in ((0.5, 0.5), (0.2, 0.3), (1.0, 0.8), (0.6, 0.2), (0.4, 0.8)):
        U, V, ok, allm, Ap, Aok = _core(qm, px, py, 0.0, 0.0, rec, rec, rec)
        assert ok and not allm
        assert abs(U - lin(px, py)) <= 1e-14
        assert abs(Ap - 0.9) <= 1e-14


# ---------------------------------------------------------------------------
# 9-10: analytic ends on the sphere
# ---------------------------------------------------------------------------

@pytest.mark.skipif(NO_JIT, reason="hundreds of steps; run with the JIT")
@pytest.mark.parametrize("order,dt,tol", [(4, 10800.0, 1e-9), (2, 3600.0, 5e-8)])
def test_uniform_ice_analytic_ends(order, dt, tol):
    """Uniform ice (``A = 0.9``) on 1-degree lon/lat patches (40W-40E,
    60-88N and 80-50S), daily records, 30 days: u only 0E 75N ``(0.10, 0)``
    -> ``9.0125260682, 75``; v only ``(0, 0.05)`` -> ``0, 76.1663066955``;
    10W 70N ``(0.10, 0.05)`` -> ``-2.9812502464, 71.1663066955`` (the rhumb
    line); 0E 65S ``(-0.08, 0.03)`` -> ``-4.3588173566, -64.3002159827``.
    RK4 ``dt = 10 800 s`` within 1e-9 degrees, RK2 ``dt = 3 600 s`` within
    5e-8; every particle stays ``ALIVE`` without a flag."""
    north = lonlat_mesh(-40.0, 40.0, 60.0, 88.0, 1.0)
    south = lonlat_mesh(-40.0, 40.0, -80.0, -50.0, 1.0)
    cases = [(north, 0.0, 75.0, 0.10, 0.0, 9.0125260682, 75.0),
             (north, 0.0, 75.0, 0.0, 0.05, 0.0, 76.1663066955),
             (north, -10.0, 70.0, 0.10, 0.05, -2.9812502464, 71.1663066955),
             (south, 0.0, -65.0, -0.08, 0.03, -4.3588173566, -64.3002159827)]
    n_steps = int(round(30 * DAY / dt))
    for mesh, lon0, lat0, u, v, lon_e, lat_e in cases:
        rec = _uniform(mesh, u, v, 0.9)
        ice = _ice(1)
        st = _march(_state(lon0, lat0), mesh, lambda k: rec, 0.0, dt,
                    n_steps, 1, order, ice)
        assert st.status[0] == ParticleStatus.ALIVE
        assert st.failure_reason[0] == 0
        assert ice.all_masked[0] == 0 and ice.outside[0] == 0
        assert abs(st.lon[0] - lon_e) <= tol, (u, v, st.lon[0])
        assert abs(st.lat[0] - lat_e) <= tol, (u, v, st.lat[0])


@pytest.mark.skipif(NO_JIT, reason="hundreds of steps; run with the JIT")
@pytest.mark.parametrize("order,dt,tol", [(4, 10800.0, 1e-9), (2, 3600.0, 1e-6)])
def test_backward_time_varying_rhumb_line(order, dt, tol):
    """Velocity ``s(t) (0.10, 0.05) m/s`` with ``s = 0.5 + t / T``,
    ``T = 30 d``, on daily records (the linear time blend reproduces it);
    release at 5E 74N at ``t = T``, tracked backward (``time_dir = -1``) to
    ``t = 0``: ``∫ s dt = T``, so the end is ``-3.1762748261, 72.8336933045``
    (RK4 within 1e-9 degrees, RK2 ``dt = 3 600 s`` within 1e-6).  Mutant:
    the stage times taken forward in time (the later record as the stage
    target) -> red (-4.9e-3 degrees in latitude with RK4)."""
    mesh = lonlat_mesh(-40.0, 40.0, 60.0, 88.0, 1.0)
    T = 30 * DAY
    recs = {}

    def rec_at(k):
        if k not in recs:
            s = 0.5 + k * DAY / T
            recs[k] = _uniform(mesh, s * 0.10, s * 0.05, 0.9)
        return recs[k]

    ice = _ice(1)
    st = _march(_state(5.0, 74.0), mesh, rec_at, T, dt,
                int(round(T / dt)), -1, order, ice)
    assert st.status[0] == ParticleStatus.ALIVE
    assert abs(st.lon[0] - (-3.1762748261)) <= tol, st.lon[0]
    assert abs(st.lat[0] - 72.8336933045) <= tol, st.lat[0]


# ---------------------------------------------------------------------------
# 11-13: the stage flags and the arrival
# ---------------------------------------------------------------------------

def test_all_masked_stage_reverts_and_flags():
    """RK4, one step of 1 h ending on a record whose every node is below the
    floor (``A = 0.005``; the step's own record ``A = 0.9``): the last stage
    is all-masked, so the particle stays at its start position, ``ALIVE``,
    ``all_masked = 1``, ``outside = 0``, no failure reason.  On a strip with
    ice on the first two columns (0 and 10 km) and open water up to the edge
    at 40 km (``u = 1 m/s``, ``dt = 40 000 s``, release at 5 km): stage 2 at
    25 km is all-masked, stage 3 is back at 5 km, stage 4 at 45 km is outside
    the mesh, which wins: ``OUTSIDE``, ``INTERPOLATION_FAILED``,
    ``outside = 1``, ``all_masked = 0``, the position reverted."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    a = _uniform(mesh, 0.10, 0.02, 0.9)
    b = _uniform(mesh, 0.10, 0.02, 0.005)
    ice = _ice(1)
    st0 = _state(5.3, 75.4)
    st = ice_step_2d(st0, a, b, 3600.0, mesh, 3600.0, 1.0, ice, 4)
    assert st.lon[0] == st0.lon[0] and st.lat[0] == st0.lat[0]
    assert st.status[0] == ParticleStatus.ALIVE
    assert ice.all_masked[0] == 1 and ice.outside[0] == 0
    assert st.failure_reason[0] == 0
    # an outside stage after an all-masked one wins
    x = 10000.0 * np.arange(5)
    strip = equator_strip_mesh(x)
    col = np.arange(strip.n_nodes) % 5
    rec = _field(np.full(strip.n_nodes, 1.0), np.zeros(strip.n_nodes),
                 np.where(col <= 1, 0.9, 0.0))
    ice = _ice(1)
    lon0 = 5000.0 / METERS_PER_DEG_LAT
    st = ice_step_2d(_state(lon0, 0.0), rec, rec, 40000.0, strip, 40000.0,
                     1.0, ice, 4)
    assert st.status[0] == ParticleStatus.OUTSIDE
    assert st.failure_reason[0] == FailureReason.INTERPOLATION_FAILED
    assert ice.outside[0] == 1 and ice.all_masked[0] == 0
    assert st.lon[0] == lon0 and st.lat[0] == 0.0


@pytest.mark.parametrize("order,dt", [(1, 8000.0), (2, 8000.0)])
def test_arrival_outside_is_out_of_bounds(order, dt):
    """Strip 0-40 km, ice everywhere, ``u = 1 m/s``, release at 35 km,
    ``dt = 8 000 s``: the stages are inside (the RK2 midpoint at 39 km), the
    arrival at 43 km is beyond the mesh edge -> position reverted,
    ``OUTSIDE``, ``OUT_OF_BOUNDS``, ``outside = 1``.  Mutant: the arrival
    check dropped -> red (``ALIVE`` at 43 km)."""
    x = 10000.0 * np.arange(5)
    strip = equator_strip_mesh(x)
    rec = _uniform(strip, 1.0, 0.0, 0.9)
    ice = _ice(1)
    lon0 = 35000.0 / METERS_PER_DEG_LAT
    st = ice_step_2d(_state(lon0, 0.0), rec, rec, dt, strip, dt, 1.0, ice,
                     order)
    assert st.status[0] == ParticleStatus.OUTSIDE
    assert st.failure_reason[0] == FailureReason.OUT_OF_BOUNDS
    assert ice.outside[0] == 1 and ice.all_masked[0] == 0
    assert st.lon[0] == lon0
    assert abs(st.u[0] - 1.0) <= 1e-15


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_euler_metric_off_equator(time_dir):
    """One Euler step at (5.3 E, 75.4 N), ice everywhere (``A = 0.9``),
    uniform ``(u, v) = (0.10, 0.05) m/s``, ``dt = 3 600 s``: the new position
    is ``lon0 + s dt u / (cos(lat0) 111 120)`` and ``lat0 + s dt v / 111 120``
    with ``s`` the time direction, followed by the longitude wrap
    ``(lon + 180) mod 360 - 180``; the latitude to two units in the last
    place, the longitude to two units in the last place of ``180 + lon``
    (where the wrap rounds).  Mutant:
    the Euler metric without ``cos(lat)`` -> red (the longitude moves
    0.0032 deg in place of 0.0129 deg)."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    rec = _uniform(mesh, 0.10, 0.05, 0.9)
    lon0, lat0, dt = 5.3, 75.4, 3600.0
    st = ice_step_2d(_state(lon0, lat0), rec, rec, dt, mesh, dt, time_dir,
                     _ice(1), 1)
    lon_exp = lon0 + time_dir * dt * 0.10 / (
        math.cos(math.radians(lat0)) * 111120.0)
    lon_exp = (lon_exp + 180.0) % 360.0 - 180.0
    lat_exp = lat0 + time_dir * dt * 0.05 / 111120.0
    assert st.status[0] == ParticleStatus.ALIVE
    assert abs(st.lon[0] - lon_exp) <= 2.0 * np.spacing(180.0 + lon_exp)
    assert abs(st.lat[0] - lat_exp) <= 2.0 * np.spacing(lat_exp)
    assert abs(st.lon[0] - lon0) > 0.012


def test_rk4_arrival_outside_with_stages_inside():
    """Strip 0-40 km, ice everywhere, ``u`` by column ``(1, 1, 1, 1, 10)
    m/s`` (linear in x inside an element), release at 20 km, one RK4 step of
    ``dt = 15 000 s``: ``K1 = 1`` at 20 km, ``K2 = K3 = 1`` at 27.5 km,
    ``K4 = 1 + 9 * 0.5 = 5.5`` at 35 km -- every stage inside -- and the
    arrival at ``20 + 15 (1 + 2 + 2 + 5.5) / 6 = 46.25`` km beyond the edge
    -> position reverted, ``OUTSIDE``, ``OUT_OF_BOUNDS``, ``outside = 1``,
    stage-1 velocity 1.  Mutant: the RK4 arrival check dropped -> red
    (``ALIVE`` at 46.25 km)."""
    x = 10000.0 * np.arange(5)
    strip = equator_strip_mesh(x)
    col = strip_column(strip, x)
    u = np.array([1.0, 1.0, 1.0, 1.0, 10.0])[col]
    rec = _field(u, np.zeros_like(u), np.full_like(u, 0.9))
    ice = _ice(1)
    lon0 = 20000.0 / METERS_PER_DEG_LAT
    st = ice_step_2d(_state(lon0, 0.0), rec, rec, 15000.0, strip, 15000.0,
                     1.0, ice, 4)
    assert st.status[0] == ParticleStatus.OUTSIDE
    assert st.failure_reason[0] == FailureReason.OUT_OF_BOUNDS
    assert ice.outside[0] == 1 and ice.all_masked[0] == 0
    assert st.lon[0] == lon0 and st.lat[0] == 0.0
    assert abs(st.u[0] - 1.0) <= 1e-15


@pytest.mark.parametrize("order", [1, 2, 4])
def test_discrete_fields_use_end_record(order):
    """Discrete mode, one daily step: the step's own record has ice
    (``A = 0.9``, ``u = 0.10 m/s``), the next record not (``A = 0.005``).
    Every stage reads the next record, so every stage is all-masked: the
    stage-1 velocity is 0, ``all_masked = 1``, the particle stays; the
    step-start concentration comes from the own record, 0.9.  Mutant:
    blending the two records over the step -> red (stage 1 keeps ice,
    ``u = 0.10``)."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    own = _uniform(mesh, 0.10, 0.0, 0.9)
    nxt = _uniform(mesh, 0.10, 0.0, 0.005)
    ice = _ice(1, discrete=True)
    st0 = _state(5.3, 75.4)
    st = ice_step_2d(st0, own, nxt, DAY, mesh, DAY, 1.0, ice, order)
    assert st.u[0] == 0.0 and st.v[0] == 0.0
    assert ice.all_masked[0] == 1 and ice.outside[0] == 0
    assert st.lon[0] == st0.lon[0] and st.lat[0] == st0.lat[0]
    assert st.status[0] == ParticleStatus.ALIVE
    assert ice.conc0_ok[0] == 1 and abs(ice.conc0[0] - 0.9) <= 1e-15


# ---------------------------------------------------------------------------
# 14-16: the step-start values, the end-of-step evaluation, threads
# ---------------------------------------------------------------------------

def _patchy_records(mesh, seed):
    """Two records with partial ice, NaN land nodes and NaN velocities."""
    rng = np.random.default_rng(seed)
    N = mesh.n_nodes
    out = []
    for _ in range(2):
        A = rng.uniform(-0.2, 1.0, N).clip(0.0, None)
        u = rng.normal(0.0, 0.1, N)
        v = rng.normal(0.0, 0.1, N)
        land = rng.uniform(size=N) < 0.05
        A[land] = np.nan
        u[land] = np.nan
        v[land] = np.nan
        u[rng.uniform(size=N) < 0.02] = np.nan
        out.append(_field(u, v, A))
    return out


def _points_inside(mesh, n, seed):
    rng = np.random.default_rng(seed)
    e = rng.integers(mesh.n_elements, size=n)
    bc = rng.uniform(0.05, 1.0, (n, 3))
    bc /= bc.sum(axis=1, keepdims=True)
    verts = mesh.elem_nodes[e]
    lons = (bc * mesh.nodes_lon[verts]).sum(axis=1)
    lats = (bc * mesh.nodes_lat[verts]).sum(axis=1)
    return lons, lats


def test_conc0_and_stage1_velocity():
    """On patchy ice (partial ice, NaN land, NaN velocities) at 200 points:
    ``conc0`` and ``conc0_ok`` equal the masked core at the step-start field
    (the bracket at its fraction 0.3, stage fraction 0), and ``state.u``,
    ``state.v`` equal the masked core of stage 1, bit for bit.  In discrete
    mode ``state.u`` is the end record's masked velocity at the start
    position and ``conc0`` the own record's concentration.  Mutant: ``conc0``
    from the end-of-step field -> red."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    a, b = _patchy_records(mesh, 11)
    lons, lats = _points_inside(mesh, 200, 12)
    P = lons.shape[0]
    vel = LazyLerpField(a, b, 0.3)
    ice = _ice(P)
    st = ice_step_2d(_state(lons, lats), vel, b, 0.7 * DAY, mesh, 3600.0,
                     1.0, ice, 4)
    dice = _ice(P, discrete=True)
    sd = ice_step_2d(_state(lons, lats), a, b, DAY, mesh, DAY, 1.0, dice, 2)
    n_masked = 0
    for p in range(P):
        U, V, ok, allm, Ap, Aok = _core(mesh, lons[p], lats[p], 0.3, 0.0,
                                        a, b, a)
        assert ok
        n_masked += allm
        assert st.u[p] == U and st.v[p] == V
        assert ice.conc0_ok[p] == int(Aok)
        assert ice.conc0[p] == (Ap if Aok else 0.0)
        Ud, Vd, okd, _, _, _ = _core(mesh, lons[p], lats[p], 0.0, 1.0, b, b, b)
        assert sd.u[p] == Ud and sd.v[p] == Vd
        _, _, _, _, Apa, Aoka = _core(mesh, lons[p], lats[p], 0.0, 0.0,
                                      a, a, a)
        assert dice.conc0_ok[p] == int(Aoka)
        assert dice.conc0[p] == (Apa if Aoka else 0.0)
    assert 0 < n_masked < P
    assert 0 < int(ice.all_masked.sum()) < P


def test_post_eval_end_of_step_field():
    """``ice_post_eval`` at ``alpha = dt / dt_to_next = 1`` on the bracket
    ``(a, b)`` at fraction 0.5 with ``b`` as the stage target equals the
    record ``b``: its concentration is linear in longitude
    (``0.2 + 0.05 lon``) and is reproduced to 1e-12, the values are bit for
    bit those of the masked core on ``b``, and the speed is ``hypot(U, V)``
    (to one rounding of the hypot routine).  A particle outside the mesh
    (its nearest node given) and a particle not in the run mask get zeros.  ``coastal`` equals the
    mesh's coastal flag of the containing element (both values occur).
    Mutant: the post evaluation at the bracket fraction only (the stage
    fraction ignored) -> red."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    build_boundary_info(mesh)
    N = mesh.n_nodes
    a = _field(np.full(N, 0.3), np.full(N, -0.1), 0.6 + 0.0 * mesh.nodes_lon)
    b = _field(0.05 + 0.01 * mesh.nodes_lon, 0.02 * mesh.nodes_lat - 1.5,
               0.2 + 0.05 * mesh.nodes_lon)
    lons, lats = _points_inside(mesh, 300, 3)
    lons = np.concatenate([lons, [5.0, 12.0]])
    lats = np.concatenate([lats, [75.0, 75.0]])
    P = lons.shape[0]
    nn = find_nearest_nodes(mesh, lons, lats).astype(np.int32)
    run = np.ones(P, dtype=np.uint8)
    run[P - 2] = 0
    conc = np.full(P, -1.0)
    conc_ok = np.full(P, 7, dtype=np.uint8)
    speed = np.full(P, -1.0)
    coastal = np.full(P, 7, dtype=np.uint8)
    ice_post_eval(P, lons, lats, nn, run, *_core_args(mesh),
                  a.u, a.v, b.u, b.v, b.u, b.v,
                  a.scalars[CONC], b.scalars[CONC], b.scalars[CONC],
                  0.5, 1.0, 1.0, FLOOR, 1.0, float(mesh.r_earth),
                  mesh._elem_is_coastal, conc, conc_ok, speed, coastal)
    flags = set()
    for p in range(P - 2):
        U, V, ok, allm, Ap, Aok = _core(mesh, lons[p], lats[p], 0.0, 0.0,
                                        b, b, b)
        assert ok and Aok
        assert conc_ok[p] == 1
        assert conc[p] == Ap
        assert abs(conc[p] - (0.2 + 0.05 * lons[p])) <= 1e-12
        sp = math.hypot(U, V)
        assert abs(speed[p] - sp) <= 1e-15 * sp
        e, _ = _find_containing_element_local(lons[p], lats[p], int(nn[p]),
                                              *_core_args(mesh))
        assert coastal[p] == int(mesh._elem_is_coastal[e])
        flags.add(int(coastal[p]))
    assert flags == {0, 1}
    for p in (P - 2, P - 1):
        assert conc[p] == 0.0 and conc_ok[p] == 0
        assert speed[p] == 0.0 and coastal[p] == 0


@pytest.mark.parametrize("order", [1, 2, 4])
def test_scratch_reset_every_step(order):
    """Scratch left from an earlier step (``all_masked = outside = conc0_ok
    = 1``, ``conc0 = 7``) is cleared before the step: an ``ALIVE`` particle
    on uniform ice (``A = 0.9``, ``(u, v) = (0.10, 0.05) m/s``) ends with
    ``all_masked = outside = 0``, ``conc0 = 0.9``, ``conc0_ok = 1``; a
    ``BEACHED``, an ``OUTSIDE`` and a ``NOT_RELEASED`` particle end with all
    four scratch values 0 and keep position, status and nearest node, with
    zero velocity.  Mutant: the scratch not cleared -> red (the stale 1 and
    7 survive)."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    rec = _uniform(mesh, 0.10, 0.05, 0.9)
    lons = np.array([5.3, 3.4, 6.7, 2.2])
    lats = np.array([75.4, 72.6, 77.1, 73.8])
    st0 = _state(lons, lats)
    status = np.array([ParticleStatus.ALIVE, ParticleStatus.BEACHED,
                       ParticleStatus.OUTSIDE, ParticleStatus.NOT_RELEASED],
                      dtype=st0.status.dtype)
    nn0 = find_nearest_nodes(mesh, lons, lats).astype(st0.nearest_node.dtype)
    st0 = st0.replace(status=status, nearest_node=nn0)
    ice = _ice(4)
    ice.all_masked[:] = 1
    ice.outside[:] = 1
    ice.conc0[:] = 7.0
    ice.conc0_ok[:] = 1
    st = ice_step_2d(st0, rec, rec, 3600.0, mesh, 3600.0, 1.0, ice, order)
    assert st.status[0] == ParticleStatus.ALIVE and st.lon[0] != lons[0]
    assert ice.all_masked[0] == 0 and ice.outside[0] == 0
    assert ice.conc0_ok[0] == 1 and abs(ice.conc0[0] - 0.9) <= 1e-15
    for p in (1, 2, 3):
        assert ice.all_masked[p] == 0 and ice.outside[p] == 0
        assert ice.conc0[p] == 0.0 and ice.conc0_ok[p] == 0
        assert st.status[p] == status[p]
        assert st.lon[p] == lons[p] and st.lat[p] == lats[p]
        assert st.nearest_node[p] == nn0[p]
        assert st.u[p] == 0.0 and st.v[p] == 0.0


def test_percent_scale_matches_fraction():
    """A concentration stored in percent with ``scale = 0.01`` gives what
    the same concentration stored as a fraction gives with ``scale = 1``.
    Node values (fraction / percent): 0 / 0, 0.005 / 0.5, 0.01 / 1 (on the
    floor 0.01, valid), ``0.01 - 1e-12`` / ``1 - 1e-10`` (below it, masked),
    0.15 / 15, 0.5 / 50, 0.9 / 90, 1 / 100.  The mask, the velocities, the
    positions and statuses after a discrete RK4 step and the post-step
    values are equal; the concentrations agree to 1e-15.  On a uniform
    percent field the value 1 is valid (``A_p = 0.01``) and ``1 - 1e-10``
    all-masked.  Mutant: the scale dropped -> red (percent values 0.5 and
    ``1 - 1e-10`` pass the floor, ``A_p`` is 100 times larger)."""
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    build_boundary_info(mesh)
    N = mesh.n_nodes
    frac_vals = np.array([0.0, 0.005, 0.01, 0.01 - 1e-12, 0.15, 0.5, 0.9,
                          1.0])
    pct_vals = np.array([0.0, 0.5, 1.0, 1.0 - 1e-10, 15.0, 50.0, 90.0,
                         100.0])
    rng = np.random.default_rng(20261220)
    recs = {"frac": [], "pct": []}
    for _ in range(2):
        idx = rng.integers(frac_vals.shape[0], size=N)
        u = rng.normal(0.0, 0.1, N)
        v = rng.normal(0.0, 0.1, N)
        recs["frac"].append(_field(u, v, frac_vals[idx]))
        recs["pct"].append(_field(u, v, pct_vals[idx]))
    lons, lats = _points_inside(mesh, 300, 31)
    P = lons.shape[0]
    fa, fb = recs["frac"]
    pa, pb = recs["pct"]

    n_masked = 0
    for p in range(P):
        rf = _core(mesh, lons[p], lats[p], 0.0, 0.0, fa, fa, fa, scale=1.0)
        rp = _core(mesh, lons[p], lats[p], 0.0, 0.0, pa, pa, pa, scale=0.01)
        assert rp[:4] == rf[:4] and rp[5] == rf[5]
        assert abs(rp[4] - rf[4]) <= 1e-15
        n_masked += rf[3]
    assert 0 < n_masked < P

    out = {}
    for name, (a, b), sc in (("frac", (fa, fb), 1.0),
                             ("pct", (pa, pb), 0.01)):
        ice = _ice(P, discrete=True, scale=sc)
        st = ice_step_2d(_state(lons, lats), a, b, DAY, mesh, 3600.0, 1.0,
                         ice, 4)
        post = [np.zeros(P), np.zeros(P, np.uint8), np.zeros(P),
                np.zeros(P, np.uint8)]
        ice_post_eval(P, lons, lats,
                      find_nearest_nodes(mesh, lons, lats).astype(np.int32),
                      np.ones(P, dtype=np.uint8), *_core_args(mesh),
                      b.u, b.v, b.u, b.v, b.u, b.v,
                      b.scalars[CONC], b.scalars[CONC], b.scalars[CONC],
                      0.0, 1.0, sc, FLOOR, 1.0, float(mesh.r_earth),
                      mesh._elem_is_coastal, *post)
        out[name] = (st, ice, post)
    sf, icf, postf = out["frac"]
    sp, icp, postp = out["pct"]
    for x, y in ((sf.lon, sp.lon), (sf.lat, sp.lat), (sf.status, sp.status),
                 (sf.u, sp.u), (sf.v, sp.v), (icf.all_masked, icp.all_masked),
                 (icf.outside, icp.outside), (icf.conc0_ok, icp.conc0_ok),
                 (postf[1], postp[1]), (postf[2], postp[2]),
                 (postf[3], postp[3])):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(icp.conc0, icf.conc0, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(postp[0], postf[0], rtol=0.0, atol=1e-15)
    assert 0 < int(icf.all_masked.sum()) < P
    assert 0 < int((postf[2] == 0.0).sum()) < P

    for pct, valid in ((1.0, True), (1.0 - 1e-10, False)):
        rec = _uniform(mesh, 0.10, 0.0, pct)
        U, V, ok, allm, Ap, Aok = _core(mesh, 5.3, 75.4, 0.0, 0.0,
                                        rec, rec, rec, scale=0.01)
        assert ok and allm == (not valid)
        assert Aok
        assert abs(Ap - 0.01 * pct) <= 1e-17
        if valid:
            assert abs(U - 0.10) <= 1e-16 and V == 0.0
        else:
            assert U == 0.0 and V == 0.0


@pytest.mark.skipif(NO_JIT, reason="Numba threads")
def test_thread_count_invariance():
    """10 000 particles on patchy ice, three RK4 steps and the post
    evaluation: one Numba thread and the most threads available (up to 8)
    give identical arrays (positions, statuses, nearest nodes, velocities,
    reasons, every scratch flag, the post values)."""
    import numba
    mesh = lonlat_mesh(0.0, 10.0, 70.0, 80.0, 1.0)
    build_boundary_info(mesh)
    a, b = _patchy_records(mesh, 21)
    lons, lats = _points_inside(mesh, 10000, 22)
    P = lons.shape[0]

    def run():
        ice = _ice(P)
        st = _state(lons, lats)
        for k in range(3):
            vel = LazyLerpField(a, b, k / 8.0)
            st = ice_step_2d(st, vel, b, DAY * (1 - k / 8.0), mesh, 10800.0,
                             1.0, ice, 4)
        out = [np.zeros(P), np.zeros(P, np.uint8), np.zeros(P),
               np.zeros(P, np.uint8)]
        ice_post_eval(P, st.lon, st.lat, st.nearest_node,
                      st.alive_mask.astype(np.uint8), *_core_args(mesh),
                      a.u, a.v, b.u, b.v, b.u, b.v,
                      a.scalars[CONC], b.scalars[CONC], b.scalars[CONC],
                      3 / 8.0, 0.125, 1.0, FLOOR, 1.0, float(mesh.r_earth),
                      mesh._elem_is_coastal, *out)
        return [st.lon, st.lat, st.status, st.nearest_node, st.u, st.v,
                st.failure_reason, ice.all_masked, ice.outside, ice.conc0,
                ice.conc0_ok] + out

    n_max = min(8, numba.config.NUMBA_NUM_THREADS)
    old = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = run()
        numba.set_num_threads(n_max)
        many = run()
    finally:
        numba.set_num_threads(old)
    for x, y in zip(one, many):
        np.testing.assert_array_equal(x, y)
    assert len(set(one[2].tolist())) > 1


# ---------------------------------------------------------------------------
# the field selection and the argument checks
# ---------------------------------------------------------------------------

def test_ice_fields_selection():
    """Interpolation mode: the raw bracket of a lazy field and its fraction,
    the next record as the stage target (the bracket's first record without
    one); a plain field is its own bracket at fraction 0.  Discrete mode: the
    next record three times (the step's record without one), fraction 0; the
    step start reads the step's record.  A missing concentration raises."""
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 1.0)
    a = _uniform(mesh, 0.1, 0.0, 0.9)
    b = _uniform(mesh, 0.2, 0.0, 0.8)
    c = _uniform(mesh, 0.3, 0.0, 0.7)
    lazy = LazyLerpField(a, b, 0.25)
    f = _ice_fields(lazy, c, CONC, discrete=False, start=False)
    assert f[0] is a.u and f[3] is b.u and f[6] is c.u and f[9] == 0.25
    assert f[2] is a.scalars[CONC] and f[8] is c.scalars[CONC]
    f = _ice_fields(lazy, None, CONC, discrete=False, start=False)
    assert f[6] is a.u and f[9] == 0.25
    f = _ice_fields(a, b, CONC, discrete=False, start=False)
    assert f[0] is a.u and f[3] is a.u and f[6] is b.u and f[9] == 0.0
    f = _ice_fields(a, b, CONC, discrete=True, start=False)
    assert f[0] is b.u and f[3] is b.u and f[6] is b.u and f[9] == 0.0
    f = _ice_fields(a, None, CONC, discrete=True, start=False)
    assert f[0] is a.u and f[6] is a.u
    f = _ice_fields(a, b, CONC, discrete=True, start=True)
    assert f[0] is a.u and f[6] is a.u and f[8] is a.scalars[CONC]
    with pytest.raises(ValueError, match="sic"):
        _ice_fields(a, b, "sic", discrete=False, start=False)


def test_ice_step_argument_checks():
    """``ice_step_2d`` refuses an order other than 1, 2, 4, scratch arrays of
    another length, element-layout fields and field arrays of another
    length; ``IceStepArgs.make`` zeroes its scratch."""
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 1.0)
    rec = _uniform(mesh, 0.1, 0.0, 0.9)
    st = _state([1.3], [71.4])
    ice = _ice(1)
    assert ice.all_masked.dtype == np.uint8 and ice.conc0.dtype == np.float64
    assert ice.all_masked[0] == 0 and ice.conc0_ok[0] == 0
    with pytest.raises(ValueError, match="order"):
        ice_step_2d(st, rec, rec, DAY, mesh, 3600.0, 1.0, ice, 3)
    with pytest.raises(ValueError, match="particles"):
        ice_step_2d(st, rec, rec, DAY, mesh, 3600.0, 1.0, _ice(2), 2)
    elem = VelocityField(u=np.zeros(mesh.n_elements), v=np.zeros(mesh.n_elements),
                         eta=np.zeros(mesh.n_nodes),
                         scalars={CONC: np.full(mesh.n_nodes, 0.9)})
    with pytest.raises(ValueError, match="node"):
        ice_step_2d(st, elem, elem, DAY, mesh, 3600.0, 1.0, ice, 2)
    short = _field(np.zeros(3), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="nodes"):
        ice_step_2d(st, short, short, DAY, mesh, 3600.0, 1.0, ice, 2)
