"""The generic RK driver: one integrator step with velocity terms.

A step function (``euler_step``, ``rk2_step``, ``rk4_step``) given
``terms=`` (a :class:`kelp.engine.velocity_terms.VelocityTerms`) runs the
family :func:`kelp.numerics.integrators._fused_choice` names through
:func:`kelp.backends.numba.rk_driver.generic_step`: the fused twin of a fused
family in blocks of particle slots, the unfused function with the terms as its
stage hook, a refusal for the families without a twin.  With every term zero
the result equals the step without terms bit for bit: positions, depths,
velocities, statuses, failure reasons, anchors and tracked elements, compared
as unsigned integer views after every step.

The cases:

- **2-D**: a strip of 201 x 41 nodes over 10 x 2 degrees (triangles
  alternating by cell parity), sixteen-plus hourly snapshots of a flow that
  crosses the strip's edges (out-of-bounds arrivals; stages beyond an edge fail the
  interpolation, and so do twenty particles that start just off it), 2 000 particles of which a twentieth are
  ``BEACHED`` or ``NOT_RELEASED``; time-interpolated steps of a third of the
  record interval (steps enter at ``alpha0 = 0, 1/3, 2/3``);
- **3-D**: a HEALPix dual mesh (nside 8) over a wet band with a dry gap and
  shallow columns, flows strong enough to carry particles out of the band and
  vertical velocities that reach the surface and the bed;
- **unfused**: the 7 x 7 node patch of the dispatch tests with the
  interpolations and diffusion compositions that have no fused twin;
- the zero term is the conformance module ``stage_probe`` (``tests/_stage_probe.py``)
  with ``const_u = const_v = 0``; with ``mesh.rotation: fesom2`` (the Euler
  angles of the terms) it reads a wind of an active latitude-longitude stream
  with ``alpha = 0``, so the aux pass samples and rotates at every stage.

Only synthetic data.  Each test names in its docstring the mutants of the
source that turn it red (the mutant runner lives beside the task report).
"""
from __future__ import annotations

import dataclasses
import warnings
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

import kelp.numerics.integrators as integ
from kelp.api import ops
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.mesh import (Mesh, build_node_to_elems, build_search, find_containing_elements,
                            find_nearest_nodes, set_exact_nearest)
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.core.rotation import FESOM2_ANGLES
from kelp.numerics.diffusion import DiffusionStepArgs

ALIVE, BEACHED, OUTSIDE, NOT_RELEASED = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                                         int(ParticleStatus.OUTSIDE),
                                         int(ParticleStatus.NOT_RELEASED))
INTERP = int(FailureReason.INTERPOLATION_FAILED)
OOB = int(FailureReason.OUT_OF_BOUNDS)
FIELDS = ("lon", "lat", "z", "u", "v", "w", "status", "failure_reason", "nearest_node", "elem")
C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
STEP = {"euler": integ.euler_step, "rk2": integ.rk2_step, "rk4": integ.rk4_step}


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture(scope="module")
def gen(tmp_path_factory):
    """The folder of the add drivers of this module's tests."""
    return tmp_path_factory.mktemp("kelp_generated")


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def _bits(a):
    a = np.ascontiguousarray(a)
    return a.dtype.str, a.view(np.uint8).tobytes()


def _differs(a, b):
    """The fields of :data:`FIELDS` whose bytes differ between two states."""
    out = []
    for name in FIELDS:
        va, vb = getattr(a, name), getattr(b, name)
        if (va is None) != (vb is None):
            out.append(name)
        elif va is not None and _bits(va) != _bits(vb):
            out.append(name)
    return out


# ---------------------------------------------------------------------------
# terms
# ---------------------------------------------------------------------------

_DRIVERS = {}


def _probe(folder, **settings):
    """``(AddDriver, constants)`` of ``stage_probe`` with ``settings``."""
    key = (str(folder), tuple(sorted(settings.items())))
    if key not in _DRIVERS:
        from kelp.backends.numba.driver_gen import bind_kernel
        from kelp.backends.numba.hook_drivers import AddDriver, layout_of
        from tests._stage_probe import StageProbe
        module = StageProbe.parse_config(settings)
        (spec,) = module.kernels()
        kernel = bind_kernel(spec, module.module_id)
        layout = layout_of((kernel,), "velocity_add")
        consts = module.preflight(None).constants
        values = np.array([float(consts[k.split(":", 1)[1]]) for k in layout.constants])
        _DRIVERS[key] = (AddDriver((kernel,), layout, folder=folder), values)
    return _DRIVERS[key]


class _ConstAdd:
    """A stand-in add driver returning the same ``(du, dv)`` everywhere."""

    def __init__(self, du, dv=0.0):
        self.du, self.dv = float(du), float(dv)

    def __call__(self, mask, **kw):
        n = mask.size
        return np.full(n, self.du), np.full(n, self.dv), np.zeros(n, dtype=np.uint8)


@lru_cache(maxsize=None)
def _wind_grid():
    """A global 2-degree latitude-longitude grid and two records of a random wind."""
    from kelp.readers.streams import LatLonGrid
    lon = np.arange(0.0, 360.0, 2.0)
    lat = np.arange(-90.0, 90.5, 2.0)
    grid = LatLonGrid(lon=lon, lat=lat, periodic=True, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)
    rng = np.random.default_rng(3)
    recs = tuple({"u10": rng.uniform(-9, 9, (lat.size, lon.size)),
                  "v10": rng.uniform(-9, 9, (lat.size, lon.size))} for _ in range(2))
    return grid, recs


def _terms(integrator, state, t, folder, *, rotation=False, adds=None, active=(), **settings):
    """The terms of a step from ``t``: the zero ``stage_probe`` (or ``settings``),
    with ``rotation`` reading an active wind (``alpha = 0``) under the FESOM2 angles."""
    from kelp.engine.velocity_terms import ActiveSource, VelocityTerms
    angles = None
    if adds is not None:
        constants = (None,) * len(adds)
    elif rotation:
        grid, recs = _wind_grid()
        drv, consts = _probe(folder, stream="atmos", **settings)
        adds, constants = (drv,), (consts,)
        active = (ActiveSource(stream="atmos", grid=grid, times=np.array([-1e7, 1e7]),
                               records=recs, band=1e-5, fields=((90, "u10", "v10"),)),)
        angles = FESOM2_ANGLES
    else:
        drv, consts = _probe(folder, **settings)
        adds, constants = (drv,), (consts,)
    age0 = np.full(state.n_particles, 1000.0) + np.arange(state.n_particles) * 0.5
    return VelocityTerms(adds=adds, active=active, constants=constants, t_start=float(t),
                         age0=age0, c=C[integrator], status=state.status.astype(np.float64),
                         needs_geo_pos=rotation, angles=angles)


def _gstep(integrator, state, vel, mesh, dt, td, terms, block=None, **kw):
    """A step with ``terms``: through the step function (``block`` None) or through
    ``generic_step`` with that block size."""
    if block is None:
        return STEP[integrator](state, vel, mesh, dt, td, 0, terms=terms, **kw)
    from kelp.backends.numba.rk_driver import generic_step
    family = integ._fused_choice(state, vel, kw.get("vel_next"), mesh, integrator,
                                 uv_interp=kw.get("uv_interp", "leastsq"),
                                 w_interp=kw.get("w_interp", "leastsq"))
    return generic_step(family, state, vel, mesh, dt, td, 0, terms, block=block,
                        integrator=integrator, **kw)


# ---------------------------------------------------------------------------
# the 2-D strip
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _strip():
    nx, ny = 201, 41
    xs = np.linspace(0.0, 10.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = gx.ravel(), gy.ravel()
    elems = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            n0 = j * nx + i
            if (i + j) % 2 == 0:
                elems += [[n0, n0 + 1, n0 + nx + 1], [n0, n0 + nx + 1, n0 + nx]]
            else:
                elems += [[n0, n0 + 1, n0 + nx], [n0 + 1, n0 + nx + 1, n0 + nx]]
    en = np.array(elems, dtype=np.int32)
    n2e, cnt = build_node_to_elems(lon.size, en)
    mesh = Mesh(name="strip", nodes_lon=lon, nodes_lat=lat, depth=np.full(lon.size, 100.0),
                elem_nodes=en, elem_center_lon=lon[en].mean(1), elem_center_lat=lat[en].mean(1),
                node_to_elems=n2e, node_to_elems_count=cnt)
    build_search(mesh)
    set_exact_nearest(mesh, True)
    return mesh


REC = 3600.0
N_REC = 20
TIMES = np.arange(N_REC) * REC


@lru_cache(maxsize=None)
def _strip_snaps(layout):
    mesh = _strip()
    x, y = ((mesh.nodes_lon, mesh.nodes_lat) if layout == "node"
            else (mesh.elem_center_lon, mesh.elem_center_lat))
    out = []
    for k in range(N_REC):
        ph = 0.9 * k
        u = 0.4 * (1 + 0.3 * np.cos(ph)) + 0.2 * np.sin(2 * np.pi * y / 0.7 + ph)
        v = 1.0 * np.sin(2 * np.pi * x / 0.3 + ph) * (1 + 0.2 * (k % 3))
        out.append(VelocityField(u=u, v=v, eta=np.zeros(mesh.n_nodes), uv_layout=layout))
    return tuple(out)


def _bracket(snaps, t, td):
    """``(vel, vel_next, dt_to_next)`` of the step from ``t`` in direction ``td``."""
    if td > 0:
        a = int(np.searchsorted(TIMES, t, side="right")) - 1
        n = a + 1
        alpha = (t - TIMES[a]) / (TIMES[n] - TIMES[a])
        dtn = TIMES[n] - t
    else:
        a = int(np.searchsorted(TIMES, t, side="left"))
        n = a - 1
        alpha = (TIMES[a] - t) / (TIMES[a] - TIMES[n])
        dtn = t - TIMES[n]
    vel = snaps[a] if alpha == 0.0 else LazyLerpField(snaps[a], snaps[n], alpha)
    return vel, snaps[n], float(dtn)


def _strip_state(n=2000, seed=1):
    mesh = _strip()
    rng = np.random.default_rng(seed)
    lon = rng.uniform(0.3, 9.7, n)
    lat = rng.uniform(0.03, 0.97, n)
    lat[: n // 20] = rng.uniform(0.0, 0.004, n // 20)     # on the southern edge
    # just off the mesh: half of the edge nodes have two elements, no plane, and no element
    # contains the particle, so the interpolation fails at the step start
    lat[n // 20 : n // 20 + 20] = -0.003
    st = make_state(lon, lat)
    status = st.status.copy()
    status[::40] = BEACHED
    status[7::40] = NOT_RELEASED
    # the incoming anchors of a third of the particles are stale (a kick or a
    # release moved them): the twins anchor anew at the step start
    nn = find_nearest_nodes(mesh, lon, lat)
    nn[::3] = (nn[::3] + 1) % mesh.n_nodes
    return st.replace(status=status, nearest_node=nn,
                      failure_reason=np.zeros(n, dtype=np.int8))


# ---------------------------------------------------------------------------
# the 3-D HEALPix band
# ---------------------------------------------------------------------------

NSIDE = 8
Z3 = np.array([0.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0])
K3 = Z3.size


@lru_cache(maxsize=None)
def _band():
    healpy = pytest.importorskip("healpy")
    from kelp.readers.healpix import build_healpix_dual_mesh
    npix = 12 * NSIDE * NSIDE
    lon, lat = healpy.pix2ang(NSIDE, np.arange(npix), nest=True, lonlat=True)
    wet = (np.abs(lat) < 50.0) & ~((lon > 100.0) & (lon < 150.0))
    depth = 40.0 + 900.0 * np.abs(np.sin(np.deg2rad(lon * 3.0)))
    depth[::11] = 18.0
    return build_healpix_dual_mesh(NSIDE, wet_mask=wet, depth=depth, z_levels=Z3)


@lru_cache(maxsize=None)
def _band_snaps(layout):
    mesh = _band()
    n = mesh.n_nodes if layout == "node" else mesh.n_elements
    out = []
    for k in range(N_REC):
        rng = np.random.default_rng(100 + k)
        u = 6.0 * rng.standard_normal((K3 - 1, n))
        v = 6.0 * rng.standard_normal((K3 - 1, n))
        w = 4e-3 * rng.standard_normal((K3, mesh.n_nodes))
        out.append(VelocityField(u=u, v=v, eta=np.zeros(mesh.n_nodes), w=w, uv_layout=layout))
    return tuple(out)


def _band_state(n=3000, seed=5):
    mesh = _band()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, mesh.n_nodes, n)
    lon = mesh.nodes_lon[pick] + rng.uniform(-0.5, 0.5, n)
    lat = mesh.nodes_lat[pick] + rng.uniform(-0.5, 0.5, n)
    nn = find_nearest_nodes(mesh, lon, lat)
    _e, ok = find_containing_elements(mesh, lon, lat, nn)
    lon, lat, nn = lon[ok], lat[ok], nn[ok]
    z = rng.uniform(0.0, 900.0, lon.size)
    st = make_state(lon, lat, z)
    status = st.status.copy()
    status[::40] = BEACHED
    return st.replace(status=status, nearest_node=nn,
                      failure_reason=np.zeros(lon.size, dtype=np.int8))


# ---------------------------------------------------------------------------
# the fused cells
# ---------------------------------------------------------------------------

#: family -> (integrator, case, layout, uv_interp, time-aware, w_interp)
FUSED = {
    "euler_2d_ls": ("euler", "strip", "element", "leastsq", False, None),
    "euler_2d_ls_pair": ("euler", "strip", "element", "leastsq", True, None),
    "euler_3d": ("euler", "band", "element", "leastsq", False, "leastsq"),
    "rk2_2d_ls": ("rk2", "strip", "element", "leastsq", False, None),
    "rk2_2d_ls_tinterp": ("rk2", "strip", "element", "leastsq", True, None),
    "rk2_2d_bary_tinterp": ("rk2", "strip", "node", "barycentric", True, None),
    "rk2_3d_bary_tinterp": ("rk2", "band", "node", "barycentric", True, "barycentric"),
    "rk4_2d_ls": ("rk4", "strip", "element", "leastsq", False, None),
    "rk4_2d_ls_tinterp": ("rk4", "strip", "element", "leastsq", True, None),
    "rk4_2d_bary_tinterp": ("rk4", "strip", "node", "barycentric", True, None),
}


def _case(family):
    integrator, case, layout, uv, aware, w_interp = FUSED[family]
    if case == "strip":
        mesh, snaps, state, dt = _strip(), _strip_snaps(layout), _strip_state(), REC / 3.0
    else:
        mesh, snaps, state, dt = _band(), _band_snaps(layout), _band_state(), REC / 3.0
    kw = {"uv_interp": uv}
    if w_interp is not None:
        kw["w_interp"] = w_interp
    return integrator, mesh, snaps, state, dt, aware, kw


def _run_pair(family, td, folder, *, n_steps, rotation=False, block=None, settings=None,
              check=None):
    """Run ``family`` with ``terms=None`` and with the terms side by side;
    ``check(n, ref, got)`` after every step (default: bit for bit)."""
    integrator, mesh, snaps, state, dt, aware, kw = _case(family)
    t = 0.0 if td > 0 else TIMES[-1]
    ref = got = state
    families = set()
    for n in range(n_steps):
        vel, vn, dtn = _bracket(snaps, t, td)
        if family == "euler_2d_ls" and isinstance(vel, LazyLerpField):
            vel = vel.vel_a                 # steady: the bracket's record
        step_kw = dict(kw)
        if aware:
            step_kw.update(vel_next=vn, dt_to_next=dtn)
        families.add(integ._fused_choice(got, vel, step_kw.get("vel_next"), mesh, integrator,
                                         uv_interp=kw["uv_interp"],
                                         w_interp=kw.get("w_interp", "leastsq")))
        terms = _terms(integrator, got, t, folder, rotation=rotation, **(settings or {}))
        ref = STEP[integrator](ref, vel, mesh, dt, td, 0, **step_kw)
        got = _gstep(integrator, got, vel, mesh, dt, td, terms, block, **step_kw)
        if check is None:
            bad = _differs(ref, got)
            assert not bad, (family, td, n, bad)
        elif check(n, ref, got):
            return families, ref, got
        t += td * dt
    return families, ref, got


@pytest.mark.parametrize("block", [None, 777], ids=["default", "b777"])
@pytest.mark.parametrize("rotation", [False, True], ids=["plain", "fesom2"])
@pytest.mark.parametrize("td", [1.0, -1.0], ids=["fwd", "bwd"])
@pytest.mark.parametrize("family", sorted(FUSED))
def test_parity_fused_twins(family, td, rotation, block, gen):
    """Fifty steps of each fused family with the zero term equal the steps
    without terms bit for bit after every step, forward and backward, with
    and without the rotated aux pass, in one block and in blocks of 777
    slots; both failure kinds and frozen particles occur.

    Mutants (rk_driver.py): the RK4 weights reordered; the stage metric
    taken at the step start; the fourth stage at the midpoint time; the two
    failure codes swapped; a failed particle keeping the incoming anchor;
    ``alpha0`` taken as 0; the last slot of each block dropped -> red."""
    families, ref, _got = _run_pair(family, td, gen, n_steps=50, rotation=rotation, block=block)
    if family == "euler_2d_ls_pair":
        assert families == {"euler_2d_ls", "euler_2d_ls_pair"}
    else:
        assert families == {family}
    assert (ref.status == OUTSIDE).any()
    codes = set(np.unique(ref.failure_reason).tolist())
    if family == "rk4_2d_bary_tinterp":
        # a barycentric RK4 stage fails before an arrival can leave the strip
        assert INTERP in codes
    elif FUSED[family][1] == "strip":
        assert {INTERP, OOB} <= codes


# ---------------------------------------------------------------------------
# the unfused cells
# ---------------------------------------------------------------------------

def _patch_case(cell):
    """``(integrator, mesh, state, vels, kw, per_step)`` of an unfused cell on the
    7 x 7 patch of the dispatch tests (300 particles, flow strong enough to leave)."""
    from tests.test_integrator_dispatch import _mesh, _rng_field
    mesh = _mesh(metadata={"healpix_geometry": "pixel"}, cell=0.01) if "no_exact" in cell \
        else _mesh()
    three_d = "3d" in cell or "az" in cell
    rng = np.random.default_rng(11)
    lon = rng.uniform(-0.13, 0.13, 300)
    lat = rng.uniform(-0.13, 0.13, 300)
    z = rng.uniform(1.0, 190.0, 300) if three_d else None
    st = make_state(lon, lat, z)
    nn = find_nearest_nodes(mesh, lon, lat)
    st = st.replace(nearest_node=nn, failure_reason=np.zeros(300, dtype=np.int8))
    if "walk" in cell:
        e, ok = find_containing_elements(mesh, lon, lat, nn)
        st = st.replace(elem=e.astype(np.int32))
    layout = "node" if ("bary" in cell and "element" not in cell) else "element"
    kh = "split_rk" in cell
    a = _rng_field(mesh, 1, layout=layout, three_d=three_d, kh=kh, scale=2.0)
    b = _rng_field(mesh, 2, layout=layout, three_d=three_d, kh=kh, scale=2.0)
    integrator = cell.split("_")[0]
    kw, per_step = {}, None
    if "bary" in cell:
        kw["uv_interp"] = "barycentric"
    if "edge" in cell:
        kw["uv_interp"] = "edge_leastsq"
    if three_d:
        kw["w_interp"] = "nearest"
    aware = "steady" not in cell and integrator != "euler"
    if "split_uniform" in cell:
        per_step = lambda k: {"diffusion": DiffusionStepArgs(
            scheme="uniform", kh_x=3.0, kh_y=3.0, seed=7, real_id=0, step_i=k)}
    elif "split_rk" in cell:
        per_step = lambda k: {"diffusion": DiffusionStepArgs(
            scheme="em", kh_x=0.0, kh_y=0.0, seed=7, real_id=0, step_i=k,
            composition="split_rk", dres_m=500.0)}
    elif "az" in cell:
        per_step = lambda k: {"diffusion": DiffusionStepArgs(
            scheme="uniform", kh_x=0.0, kh_y=0.0, seed=7, real_id=0, step_i=k,
            az_enabled=True, az_const=1e-3)}
    return integrator, mesh, st, (a, b), kw, per_step, aware


UNFUSED = ("euler_2d_bary", "rk4_3d_leastsq", "euler_leastsq_no_exact", "rk4_leastsq_no_exact",
           "euler_edge_leastsq", "rk2_edge_leastsq", "rk4_bary_walk", "rk2_bary_element",
           "rk2_split_uniform", "rk4_split_rk_em", "rk4_3d_az")
#: the cells whose diffusion keeps a fused family (the kicks run after the twin)
_KICK_CELLS = ("rk2_split_uniform", "rk4_split_rk_em", "rk4_3d_az")


def _run_unfused(cell, td, folder, *, n_steps=20, settings=None, first_only=False):
    integrator, mesh, st, (a, b), kw, per_step, aware = _patch_case(cell)
    ref = got = st
    t = 0.0 if td > 0 else 2 * REC
    dt = 600.0
    families = set()
    for n in range(n_steps):
        step_kw = dict(kw)
        alpha = ((t % REC) / REC) if td > 0 else (((2 * REC - t) % REC) / REC)
        vel = a if alpha == 0.0 else LazyLerpField(a, b, alpha)
        if aware:
            step_kw.update(vel_next=b, dt_to_next=REC - (alpha * REC))
        if per_step is not None:
            step_kw.update(per_step(n))
        families.add(integ._fused_choice(got, vel, step_kw.get("vel_next"), mesh, integrator,
                                         uv_interp=kw.get("uv_interp", "leastsq"),
                                         w_interp=kw.get("w_interp", "leastsq"),
                                         diffusion=step_kw.get("diffusion")))
        terms = _terms(integrator, got, t, folder, **(settings or {}))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref = STEP[integrator](ref, vel, mesh, dt, td, 0, **step_kw)
            got = STEP[integrator](got, vel, mesh, dt, td, 0, terms=terms, **step_kw)
        if first_only:
            return families, ref, got
        bad = _differs(ref, got)
        assert not bad, (cell, td, n, bad)
        t += td * dt
    return families, ref, got


@pytest.mark.parametrize("td", [1.0, -1.0], ids=["fwd", "bwd"])
@pytest.mark.parametrize("cell", UNFUSED)
def test_parity_unfused_cells(cell, td, gen):
    """The cells without a fused twin (2-D barycentric Euler, 3-D RK4,
    leastsq without the exact anchor, ``edge_leastsq``, element walk,
    element-layout barycentric) and the split diffusion compositions
    (uniform Kh, ``split_rk`` Euler-Maruyama, the Az kick): twenty steps
    with the zero term equal the steps without terms bit for bit.

    Mutant: the unfused twin called without its stage hook's terms
    (``terms.stage`` replaced by the identity) stays green here and is
    caught by ``test_tiny_term_differs``."""
    families, ref, _got = _run_unfused(cell, td, gen)
    if cell not in _KICK_CELLS:
        assert families == {"unfused"}, families
    assert (ref.status == ALIVE).any()


def test_parity_direct_lazy_alpha0(gen):
    """``rk2_step`` called directly on a 3-D barycentric patch with a
    ``LazyLerpField`` at ``alpha = 0.0`` (the fused 3-D kernel refuses it):
    the unfused twin with the zero term equals the step without terms bit for
    bit."""
    from tests.test_integrator_dispatch import _mesh, _rng_field, _state
    m = _mesh()
    a = _rng_field(m, 1, layout="node", three_d=True)
    b = _rng_field(m, 2, layout="node", three_d=True)
    vel = LazyLerpField(a, b, 0.0)
    st = _state(m, three_d=True)
    kw = dict(uv_interp="barycentric", w_interp="nearest", vel_next=b, dt_to_next=3600.0)
    assert integ._fused_choice(st, vel, b, m, "rk2", uv_interp="barycentric",
                               w_interp="nearest") == "unfused"
    for td in (1.0, -1.0):
        ref = got = st
        for n in range(3):
            terms = _terms("rk2", got, 0.0, gen)
            ref = integ.rk2_step(ref, vel, m, 600.0, td, 0, **kw)
            got = integ.rk2_step(got, vel, m, 600.0, td, 0, terms=terms, **kw)
            assert not _differs(ref, got), (td, n, _differs(ref, got))


# ---------------------------------------------------------------------------
# a tiny term moves every cell
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cell", sorted(FUSED) + list(UNFUSED))
def test_tiny_term_differs(cell, gen):
    """``const_u = 1e-9`` m/s: the positions after the first step differ
    from the step without terms in every fused and unfused cell, and the
    written ``u`` is the stage-1 ocean velocity plus the term (``v``
    unchanged).

    Mutants: the terms ignored (``_run_generic`` bypassed) -> red; the fused
    twin writing the stage-1 ocean ``U, V`` instead of ``U_eff, V_eff``
    (``written_u_raw_ocean``) -> red."""
    tiny = {"const_u": 1e-9}

    def first(n, ref, got):
        return True

    if cell in FUSED:
        _f, ref, got = _run_pair(cell, 1.0, gen, n_steps=1, settings=tiny, check=first)
    else:
        _f, ref, got = _run_unfused(cell, 1.0, gen, settings=tiny, first_only=True)
    moved = (ref.status == ALIVE) & (got.status == ALIVE)
    assert moved.any()
    assert (ref.lon[moved] != got.lon[moved]).any(), cell
    # the written velocity is stage 1's U_eff = U + 1e-9 (forward), V_eff = V
    np.testing.assert_allclose(got.u[moved] - ref.u[moved], 1e-9, rtol=1e-5, atol=0.0,
                               err_msg=cell)
    assert np.array_equal(got.v[moved], ref.v[moved]), cell


# ---------------------------------------------------------------------------
# threads and blocks
# ---------------------------------------------------------------------------

def _set_threads(n):
    import numba
    n = min(n, numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(n)
    return n


@pytest.mark.parametrize("cell", ["rk4_2d_bary_tinterp", "euler_2d_ls_pair", "rk2_2d_ls",
                                  "rk2_3d_bary_tinterp", "euler_3d", "euler_2d_bary",
                                  "rk4_bary_walk"])
def test_threads_and_blocks(cell, gen):
    """With a non-zero term (``const_u = 0.05``, ``age_beta = 1e-6``): the
    fused twins give the same bits on one thread and on many, and in blocks
    of 777, 16 384 and more slots than particles; the unfused twin the same
    on one thread and on many."""
    import numba
    settings = {"const_u": 0.05, "age_beta": 1e-6}
    saved = numba.get_num_threads()
    runs = {}
    try:
        for threads in (1, 8):
            got_threads = _set_threads(threads)
            blocks = (None, 777, 16384, 10 ** 6) if cell in FUSED else (None,)
            for block in blocks:
                if cell in FUSED:
                    _f, _r, got = _run_pair(cell, 1.0, gen, n_steps=6, block=block,
                                            settings=settings, check=lambda *a: False)
                else:
                    got = _unfused_terms_only(cell, gen, settings)
                runs[(got_threads, block)] = got
    finally:
        numba.set_num_threads(saved)
    first = next(iter(runs.values()))
    for key, got in runs.items():
        assert not _differs(first, got), (cell, key, _differs(first, got))


def _unfused_terms_only(cell, folder, settings, n_steps=6):
    """Six steps of an unfused cell with ``settings`` (no reference run)."""
    integrator, mesh, st, (a, b), kw, per_step, aware = _patch_case(cell)
    t, dt = 0.0, 600.0
    for n in range(n_steps):
        step_kw = dict(kw)
        alpha = (t % REC) / REC
        vel = a if alpha == 0.0 else LazyLerpField(a, b, alpha)
        if aware:
            step_kw.update(vel_next=b, dt_to_next=REC - alpha * REC)
        terms = _terms(integrator, st, t, folder, **settings)
        st = STEP[integrator](st, vel, mesh, dt, 1.0, 0, terms=terms, **step_kw)
        t += dt
    return st


# ---------------------------------------------------------------------------
# signed zeros
# ---------------------------------------------------------------------------

def _zero_field_case():
    """The strip with node velocities ``u = 0`` everywhere and ``v = 0`` west of
    5 E (two records 4 h apart, the second half the first); 1 002 particles."""
    mesh = _strip()
    x = mesh.nodes_lon
    v = np.where(x < 5.0, 0.0, 0.3 * np.sin(2 * np.pi * x / 0.4))
    a = VelocityField(u=np.zeros(mesh.n_nodes), v=v, eta=np.zeros(mesh.n_nodes),
                      uv_layout="node")
    b = VelocityField(u=np.zeros(mesh.n_nodes), v=0.5 * v, eta=np.zeros(mesh.n_nodes),
                      uv_layout="node")
    return mesh, a, b, _strip_state(n=1002, seed=9)


ZERO_SPAN = 24 * 600.0


def _zero_step(state, a, b, mesh, n, td, terms=None):
    """Step ``n`` of the RK4 run over the two records (fused barycentric twin)."""
    alpha = n * 600.0 / ZERO_SPAN
    vel = a if alpha == 0.0 else LazyLerpField(a, b, alpha)
    kw = dict(uv_interp="barycentric", vel_next=b, dt_to_next=ZERO_SPAN - n * 600.0)
    if terms is not None:
        kw["terms"] = terms
    return integ.rk4_step(state, vel, mesh, 600.0, td, 0, **kw)


@pytest.mark.parametrize("td", [1.0, -1.0], ids=["fwd", "bwd"])
def test_signed_zero_identity(td, gen):
    """1 002 particles over a field with exact zeros, 24 RK4 steps of 600 s
    (the fused barycentric twin): the terms ``+0.0``, ``-0.0`` and
    ``time_dir·0.0`` (the zero ``stage_probe``) give positions and stage-1
    ``u, v`` bit-identical to the run without terms; backward, the written
    ``u`` holds ``-0.0`` where the ocean's does.  A term of ``1e-9`` m/s moves
    the particles whose ocean velocity is exactly zero.

    Mutants (velocity_terms.py): the plain sum ``U + S`` -> red (``-0.0 +
    0.0 = +0.0``); the guard on ``U == 0`` in place of ``S == 0`` -> red (the
    term lost where the ocean is at rest)."""
    from kelp.engine.velocity_terms import VelocityTerms
    mesh, a, b, st = _zero_field_case()
    variants = {"plus": (_ConstAdd(0.0, 0.0),), "minus": (_ConstAdd(-0.0, -0.0),), "probe": None}
    ref = st
    got = {k: st for k in variants}
    for n in range(24):
        assert integ._fused_choice(ref, a, b, mesh, "rk4", uv_interp="barycentric") \
            == "rk4_2d_bary_tinterp"
        ref = _zero_step(ref, a, b, mesh, n, td)
        for key, adds in variants.items():
            terms = _terms("rk4", got[key], 0.0, gen, adds=adds)
            got[key] = _zero_step(got[key], a, b, mesh, n, td, terms)
            assert not _differs(ref, got[key]), (key, n, _differs(ref, got[key]))
    alive = ref.status == ALIVE
    assert alive.sum() > 500
    rest = alive & (ref.u == 0.0)
    assert rest.sum() > 100
    if td < 0:
        assert np.signbit(ref.u[rest]).all()
    # a tiny term moves the particles at rest
    tiny = VelocityTerms(adds=(_ConstAdd(td * 1e-9, 0.0),), c=C["rk4"])
    moved = _zero_step(ref, a, b, mesh, 0, td, tiny)
    plain = _zero_step(ref, a, b, mesh, 0, td)
    assert (moved.lon[rest] != plain.lon[rest]).all()


# ---------------------------------------------------------------------------
# a failing term
# ---------------------------------------------------------------------------

def test_fail_output(gen):
    """``stage_probe`` with ``fail_on_missing`` on a wind present at the step
    start and missing east of 5 E at the step end: the second RK4 stage
    (half way, half the missing record) fails there.  Those particles end
    ``OUTSIDE`` with ``INTERPOLATION_FAILED``, at their start position and
    anchor; the others move.  The fused and the unfused twin agree.

    The kept particles write ``u, v`` of the term (``alpha = 0.01`` of a
    unit wind): equal in both twins, different from the run without terms.

    Mutants: ``fail`` ignored (``ok_eff = ok``) -> red; the fused twin
    writing the stage-1 ocean ``U, V`` (``written_u_raw_ocean``) -> red."""
    from kelp.backends.numba.rk_driver import generic_step
    from kelp.engine.velocity_terms import ActiveSource, VelocityTerms
    from kelp.readers.streams import LatLonGrid
    mesh = _strip()
    snaps = _strip_snaps("node")
    st = _strip_state(n=1500, seed=4)
    lon = np.arange(-2.0, 12.01, 0.5)
    lat = np.arange(-2.0, 4.01, 0.5)
    grid = LatLonGrid(lon=lon, lat=lat, periodic=False, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)
    ones = np.ones((lat.size, lon.size))
    late = ones.copy()
    late[:, lon > 5.0] = np.nan
    dt = 1200.0
    src = ActiveSource(stream="atmos", grid=grid, times=np.array([0.0, dt]),
                       records=({"u10": ones, "v10": ones}, {"u10": late, "v10": late}),
                       band=1e-5, fields=((90, "u10", "v10"),))
    drv, consts = _probe(gen, stream="atmos", fail_on_missing=True, alpha=0.01)
    terms = VelocityTerms(adds=(drv,), active=(src,), constants=(consts,), t_start=0.0,
                          c=C["rk4"], status=st.status.astype(np.float64))
    kw = dict(uv_interp="barycentric", vel_next=snaps[1], dt_to_next=REC)
    fam = integ._fused_choice(st, snaps[0], snaps[1], mesh, "rk4", uv_interp="barycentric")
    assert fam == "rk4_2d_bary_tinterp"
    fused = integ.rk4_step(st, snaps[0], mesh, dt, 1.0, 0, terms=terms, **kw)
    unfused = generic_step("unfused", st, snaps[0], mesh, dt, 1.0, 0, terms, **kw)
    plain = integ.rk4_step(st, snaps[0], mesh, dt, 1.0, 0, **kw)
    alive0 = st.status == ALIVE
    ok_plain = alive0 & (plain.status == ALIVE)
    for got in (fused, unfused):
        failed = ok_plain & (got.failure_reason == INTERP) & (plain.failure_reason == 0)
        assert failed.sum() > 100
        assert (got.status[failed] == OUTSIDE).all()
        assert np.array_equal(got.lon[failed], st.lon[failed])
        assert np.array_equal(got.lat[failed], st.lat[failed])
        assert np.array_equal(got.nearest_node[failed], _start_anchor(mesh, st)[failed])
        assert (st.lon[failed] > 4.9).all()
        kept = ok_plain & (st.lon < 4.5)
        assert (got.status[kept] == ALIVE).all()
        assert (got.lon[kept] != st.lon[kept]).all()
    assert np.array_equal(fused.status, unfused.status)
    assert np.array_equal(fused.failure_reason, unfused.failure_reason)
    kept = ok_plain & (st.lon < 4.5)
    assert np.array_equal(fused.u[kept], unfused.u[kept])
    assert np.array_equal(fused.v[kept], unfused.v[kept])
    # the term at stage 1 is 0.01 (unit wind, alpha 0.01) on both components
    np.testing.assert_allclose(fused.u[kept] - plain.u[kept], 0.01, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(fused.v[kept] - plain.v[kept], 0.01, rtol=1e-9, atol=0.0)


def _start_anchor(mesh, st):
    return find_nearest_nodes(mesh, st.lon, st.lat)


# ---------------------------------------------------------------------------
# two drivers in one step; a backward RK4 step against the stage formula
# ---------------------------------------------------------------------------

def add_scaled_wind(time_dir, q, wind, wind_ok):
    """``du = time_dir·q·wind``, ``dv = time_dir·0.5·q`` (``wind`` a scalar field)."""
    return (time_dir * q * wind, time_dir * 0.5 * q)


def add_or_fail(time_dir, g, g_ok):
    """``du = time_dir·0.25``, ``dv = −time_dir·0.125·g``; ``fail`` where ``g`` is missing."""
    return (time_dir * 0.25, time_dir * (-0.125) * g, ops.select(g_ok > 0.5, 0.0, 1.0))


def _add_driver(func, inputs, outputs, module_id, folder):
    from kelp.api import KernelSpec
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import AddDriver, layout_of
    kernel = bind_kernel(KernelSpec("velocity_add", func, inputs, outputs), module_id)
    return AddDriver((kernel,), layout_of((kernel,), "velocity_add"), folder=folder)


def _linear_wind_grid():
    """A latitude-longitude grid over the strip (0.5 degrees)."""
    from kelp.readers.streams import LatLonGrid
    lon = np.arange(-2.0, 12.01, 0.5)
    lat = np.arange(-2.0, 4.01, 0.5)
    return LatLonGrid(lon=lon, lat=lat, periodic=False, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)


@pytest.mark.parametrize("td", [1.0, -1.0], ids=["fwd", "bwd"])
def test_two_drivers_sum_fail_and_precedence(td, gen):
    """Two ``velocity_add`` drivers in one ``VelocityTerms`` at one stage: the
    first fails where its passive field ``g`` is missing, the second reads
    the property ``q`` and the field ``wind`` of an active stream, which also
    has a held passive entry (999 everywhere).  ``U_eff = U + du_1 + du_2``
    (``V`` likewise) where the stage moves, ``U`` elsewhere; ``ok_eff = ok``
    cleared where the first driver fails; the active stage sample wins over
    the passive entry.

    Mutant: each driver overwriting the sum and the failure flags of the
    drivers before it (``multi_driver_overwrites``) -> red."""
    from kelp.engine.velocity_terms import ActiveSource, VelocityTerms, stage_terms
    from kelp.backends.numba.hook_drivers import field_key, field_ok_key
    rng = np.random.default_rng(21)
    n = 400
    lon = rng.uniform(0.5, 9.5, n)
    lat = rng.uniform(0.05, 0.95, n)
    z = np.zeros(n)
    U = td * rng.uniform(-0.8, 0.8, n)
    V = td * rng.uniform(-0.8, 0.8, n)
    ok = rng.random(n) > 0.1
    mask = rng.random(n) > 0.1
    q = rng.uniform(0.5, 2.0, n)
    g = rng.uniform(-1.0, 1.0, n)
    g_ok = (rng.random(n) > 0.3).astype(np.float64)
    fail_drv = _add_driver(add_or_fail, ("time_dir", "field.g", "field_ok.g"),
                           ("du", "dv", "fail"), 97, gen)
    wind_drv = _add_driver(add_scaled_wind, ("time_dir", "q", "field.wind", "field_ok.wind"),
                           ("du", "dv"), 96, gen)
    assert set(wind_drv.particle) == {"q", field_key(96, "wind"), field_ok_key(96, "wind")}
    grid = _linear_wind_grid()
    gx, gy = np.meshgrid(grid.lon, grid.lat)
    wa = 2.0 + 0.3 * gx + 0.2 * gy
    times = np.array([-3600.0, 3600.0])
    src = ActiveSource(stream="atmos", grid=grid, times=times,
                       records=({"wind": wa}, {"wind": wa + 7.0}), band=1e-5,
                       fields=((96, "wind", None),))
    t_start = 900.0
    passive = {("atmos", 96, "wind"): (np.full(n, 999.0), np.ones(n)),
               ("ice", 97, "g"): (np.where(g_ok > 0, g, 0.0), g_ok)}
    terms = VelocityTerms(adds=(fail_drv, wind_drv), active=(src,), passive=passive,
                          properties={"q": q}, t_start=t_start, c=C["rk2"])
    U_eff, V_eff, ok_eff = stage_terms(terms, 0, lon, lat, z, U, V, ok, mask, 600.0, td)

    sel = mask & ok
    wind = 2.0 + 0.3 * lon + 0.2 * lat + 7.0 * (t_start - times[0]) / (times[1] - times[0])
    g_val = np.where(g_ok > 0, g, 0.0)
    S_u = np.where(sel, td * 0.25 + td * q * wind, 0.0)
    S_v = np.where(sel, td * (-0.125) * g_val + td * 0.5 * q, 0.0)
    np.testing.assert_allclose(U_eff[sel], U[sel] + S_u[sel], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(V_eff[sel], V[sel] + S_v[sel], rtol=0.0, atol=1e-12)
    assert np.array_equal(U_eff[~sel], U[~sel])
    assert np.array_equal(V_eff[~sel], V[~sel])
    fails = sel & (g_ok == 0)
    assert fails.sum() > 50 and (sel & ~fails).sum() > 50
    assert np.array_equal(np.asarray(ok_eff, dtype=bool), ok & ~fails)
    # the passive 999 would give a term of q·999 > 400 m/s
    assert np.abs(U_eff - U).max() < 30.0


def _uniform_flow(mesh, u, v):
    n = mesh.n_elements
    return VelocityField(u=np.full(n, u), v=np.full(n, v), eta=np.zeros(mesh.n_nodes),
                         uv_layout="element")


@pytest.mark.parametrize("path", ["fused", "unfused"])
def test_backward_rk4_stage_formula(path, gen):
    """One backward RK4 step (``time_dir = −1``, 600 s) with ``stage_probe``
    (``relative``, ``alpha = 0.5``, ``age_beta = 1e-4``) reading a wind of an
    active latitude-longitude stream that is linear in position and time,
    over a uniform ocean (0.3, 0.05) m/s: positions and the written ``u, v``
    equal the RK4 stage formula written out here — stage ``k`` at time
    ``t_start − c_k·dt`` and age ``age0 + c_k·dt``, the physical velocity
    ``u + alpha·(wind − u) + age_beta·age``, signed by ``time_dir``.

    Mutants (velocity_terms.py): ``u_base = U`` without ``time_dir``
    (``u_base_signed``); the stage age taken at the step start
    (``stage_age_at_start``); the stage time ignoring the direction
    (``stage_time_ignores_bwd``) -> red."""
    from kelp.backends.numba.rk_driver import generic_step
    from kelp.engine.velocity_terms import ActiveSource, VelocityTerms
    td, dt, t_start = -1.0, 600.0, 1800.0
    alpha, beta, u0, v0 = 0.5, 1e-4, 0.3, 0.05
    mesh = _strip()
    vel = _uniform_flow(mesh, u0, v0)
    rng = np.random.default_rng(8)
    n = 200
    lon0 = rng.uniform(2.0, 8.0, n)
    lat0 = rng.uniform(0.3, 0.7, n)
    st = make_state(lon0, lat0)
    st = st.replace(nearest_node=find_nearest_nodes(mesh, lon0, lat0),
                    failure_reason=np.zeros(n, dtype=np.int8))
    age0 = rng.uniform(0.0, 5e4, n)
    grid = _linear_wind_grid()
    gx, gy = np.meshgrid(grid.lon, grid.lat)
    times = np.array([-3600.0, 3600.0])
    ea, na = 2.0 + 0.3 * gx + 0.2 * gy, -1.0 + 0.1 * gx - 0.4 * gy
    src = ActiveSource(stream="atmos", grid=grid, times=times,
                       records=({"u10": ea, "v10": na}, {"u10": ea + 7.0, "v10": na - 4.0}),
                       band=1e-5, fields=((90, "u10", "v10"),))
    drv, consts = _probe(gen, stream="atmos", alpha=alpha, relative=True, age_beta=beta)
    terms = VelocityTerms(adds=(drv,), active=(src,), constants=(consts,), t_start=t_start,
                          age0=age0, c=C["rk4"], status=st.status.astype(np.float64))
    assert integ._fused_choice(st, vel, None, mesh, "rk4") == "rk4_2d_ls"
    if path == "fused":
        got = integ.rk4_step(st, vel, mesh, dt, td, 0, terms=terms)
    else:
        got = generic_step("unfused", st, vel, mesh, dt, td, 0, terms)

    def wind(lon, lat, t):
        w = (t - times[0]) / (times[1] - times[0])
        return (2.0 + 0.3 * lon + 0.2 * lat + 7.0 * w, -1.0 + 0.1 * lon - 0.4 * lat - 4.0 * w)

    slm = integ._SLM
    lon_k, lat_k = lon0.copy(), lat0.copy()
    dls, das, written = [], [], None
    for k, ck in enumerate(C["rk4"]):
        fu, fv = wind(lon_k, lat_k, t_start + td * ck * dt)
        age = age0 + ck * dt
        U = td * (u0 + alpha * (fu - u0) + beta * age)
        V = td * (v0 + alpha * (fv - v0))
        if k == 0:
            written = (U, V)
        dl = dt * U / (np.cos(np.deg2rad(lat_k)) * slm)
        da = dt * V / slm
        dls.append(dl)
        das.append(da)
        if k < 3:
            h = 0.5 if k < 2 else 1.0
            lon_k, lat_k = lon0 + h * dl, lat0 + h * da
    lon_ref = lon0 + (dls[0] + 2 * dls[1] + 2 * dls[2] + dls[3]) / 6.0
    lat_ref = lat0 + (das[0] + 2 * das[1] + 2 * das[2] + das[3]) / 6.0
    assert (got.status == ALIVE).all()
    np.testing.assert_allclose(got.u, written[0], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(got.v, written[1], rtol=0.0, atol=1e-11)
    # 1e-9 degree is 0.1 mm; the mutants move the particles by metres
    np.testing.assert_allclose(got.lon, lon_ref, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(got.lat, lat_ref, rtol=0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# no add drivers; refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cell", ["rk4_2d_bary_tinterp", "euler_2d_ls_pair", "euler_2d_bary"])
def test_empty_adds(cell, gen):
    """``VelocityTerms(adds=())`` (no ``velocity_add`` kernel: the term pass
    forms ``S = 0``) equals ``terms=None`` bit for bit."""
    from kelp.engine.velocity_terms import VelocityTerms
    if cell in FUSED:
        integrator, mesh, snaps, state, dt, aware, kw = _case(cell)
        state = _strip_state(n=200)
        t = 0.0
        ref = got = state
        for n in range(4):
            vel, vn, dtn = _bracket(snaps, t, 1.0)
            step_kw = dict(kw)
            if aware:
                step_kw.update(vel_next=vn, dt_to_next=dtn)
            ref = STEP[integrator](ref, vel, mesh, dt, 1.0, 0, **step_kw)
            got = STEP[integrator](got, vel, mesh, dt, 1.0, 0,
                                   terms=VelocityTerms(c=C[integrator]), **step_kw)
            assert not _differs(ref, got), (n, _differs(ref, got))
            t += dt
    else:
        integrator, mesh, st, (a, b), kw, _p, _aware = _patch_case(cell)
        ref = STEP[integrator](st, a, mesh, 600.0, 1.0, 0, **kw)
        got = STEP[integrator](st, a, mesh, 600.0, 1.0, 0,
                               terms=VelocityTerms(c=C[integrator]), **kw)
        assert not _differs(ref, got)


def test_rk45_and_refused_families(gen):
    """``rk45_step`` refuses terms; ``generic_step`` refuses a family without
    a twin (``pchip_rk4_2d``) naming it; a 3-D step on cell sides with a
    velocity lock is refused; terms with the pure-ice step are refused."""
    from kelp.backends.numba.rk_driver import generic_step
    from kelp.engine.velocity_terms import VelocityTerms
    from tests.test_integrator_dispatch import _mesh, _rng_field, _state
    m = _mesh()
    st = _state(m)
    vel = _rng_field(m, 1)
    with pytest.raises(ValueError, match="rk45 has no step with velocity terms"):
        integ.rk45_step(st, vel, m, 600.0, 1.0, 0, terms=VelocityTerms(c=C["rk4"]))
    with pytest.raises(ValueError, match="pchip_rk4_2d"):
        generic_step("pchip_rk4_2d", st, vel, m, 600.0, 1.0, 0, VelocityTerms(c=C["rk4"]))
    vel3 = dataclasses.replace(_rng_field(m, 1, three_d=True), uv_layout="side")
    st3 = _state(m, three_d=True)
    lock = SimpleNamespace(alpha=np.zeros(st3.n_particles), time_dir=1.0,
                           all_masked=np.zeros(st3.n_particles, np.uint8))
    with pytest.raises(ValueError, match="a velocity lock has no 3-D step with velocities on the "
                                         "cell sides"):
        integ.rk2_step(st3, vel3, m, 600.0, 1.0, 0, uv_interp="side",
                       terms=VelocityTerms(c=C["rk2"], lock=lock))
    with pytest.raises(ValueError, match="terms and ice cannot be combined"):
        integ.euler_step(st, vel, m, 600.0, 1.0, 0, ice=object(),
                         terms=VelocityTerms(c=C["euler"]))
    with pytest.raises(ValueError, match="stage fractions"):
        integ.rk4_step(st, vel, m, 600.0, 1.0, 0, terms=VelocityTerms(c=C["rk2"]))


# ---------------------------------------------------------------------------
# the add driver in the plan
# ---------------------------------------------------------------------------

@pytest.fixture
def bare_sandbox(monkeypatch):
    """A registry with ``bare_add`` only; the drivers beside the run."""
    from kelp.engine import registry
    from tests._velocity_add_bare import BareAdd
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(BareAdd)
    return monkeypatch


def test_add_driver_in_the_plan(bare_sandbox, tmp_path, capsys):
    """A run whose only module (``bare_add``, ``tests/_velocity_add_bare.py``)
    has a ``velocity_add`` kernel and neither ``preflight`` nor
    ``attributes``: ``kelp info`` prints the driver-folder line and creates
    no folder; ``preflight_modules`` renders one add driver,
    ``ColumnPlan.add``, named among the driver fingerprints; a direct
    ``run_single_realization`` without the preflight is refused.

    Mutants: ``_needs_preflight_lines`` without the ``velocity_add`` clause
    -> red (no folder line); ``check_preflighted`` without it -> red (the
    direct call runs)."""
    from kelp.engine import registry
    from kelp.engine.preflight import _driver_names, build_context, preflight_modules
    from tests import _column_mesh as cm
    from tests.test_column_step_runs import _direct_inputs, _direct_run, _info
    from tests.test_post_step_runs import _case as _zcase
    from tests.test_post_step_runs import _config as _zconfig
    mesh, data = _zcase(tmp_path / "data")
    cfg = _zconfig(tmp_path / "run", mesh, data, cm.seed_rows([5.0]), n_steps=2,
                   modules={"bare_add": {}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    folder = tmp_path / "run" / "kelp_generated"
    assert f"Driver folder:     {folder}" in out, out
    assert not folder.exists()

    cfgd, mesh_d, ds, reader, state = _direct_inputs(tmp_path / "s",
                                                     {"modules": {"bare_add": {}}})
    resolved = registry.resolve_config(cfgd)
    assert resolved.plan is None
    with pytest.raises(ValueError, match="modules that need a preflight"):
        _direct_run(cfgd, mesh_d, ds, reader, state, resolved)

    ctx = build_context(cfgd, mesh_d, dt=600.0, time_dir=1.0, integrator="rk2",
                        time_units="seconds", calendar=None, t_first=0.0, t_last=600.0,
                        n_particles=0, particle_offset=0, release_step=None, seed_path=None,
                        first_record=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        planned = preflight_modules(resolved, ctx, diffusion=cfgd.numerics.diffusion)
    plan = planned.plan
    assert plan.add is not None and len(plan.add) == 1
    source, fp, _layout, _kernels = plan.add[0]
    assert "def drive(mask, t, dt, time_dir, stage, c_stage, age" in source
    assert fp in _driver_names(planned)
    assert plan.init is None and plan.post is None
