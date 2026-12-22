"""The drift of an oil slick: the wind drag and the share of the ice velocity.

At every integrator stage a slick (``SURFACED``) moves with

    (1 - alpha)·(current + alpha_w·U10) + alpha·U_ice,    alpha = clip((A - 0.3)/0.5, 0, 1)

with the 10-m wind ``U10`` and the ice concentration ``A`` and velocity ``U_ice`` at the stage's
position and time.  A droplet in the water feels neither.  A missing wind fails a slick, unless
the ice carries it fully (``alpha = 1``); a missing ice sample gives ``alpha = 0`` and no failure.

The kernels are taken from the declaration of the configured module.  Expected values come from
``tests/_oil_reference.py`` or are written out here.  Each test names the change of the source
that turns it red; before the feature the module declares no kernel of either hook.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.api import RunShape
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.io import VelocityField
from kelp.core.particles import FailureReason, ParticleState, ParticleStatus
from kelp.engine.velocity_terms import ActiveSource, VelocityTerms, stage_field_lock
from kelp.modules.oil import MODULE_ID, Oil
from kelp.readers.streams import LatLonGrid
from tests import _field_lock_probe as fp
from tests import _oil_reference as ref
from tests.test_velocity_add import H, _atmos, _case, _mesh, _out, _run, _track, _wind
from tests.test_velocity_lock import _ice_file, _same_bits
from tests.test_velocity_lock_field import (CONC, ICE_U, ROW_STATUS, WANT, _field_lock, _records,
                                            _slicks, _terms, _uniform)

ALIVE, SURFACED = int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
INTERPOLATION_FAILED = int(FailureReason.INTERPOLATION_FAILED)
RAW = {"rho_kgm3": 880.0, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
       "salt_var": "salt", "evaporation": "none", "atmos_stream": "atmos", "windage": 0.03,
       "ice_ramp": True, "ice_stream": "ice"}
FACTOR = 0.03


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# helpers: the drivers of the module's kernels
# ---------------------------------------------------------------------------

def _oil(**kw) -> Oil:
    return Oil.parse_config({**RAW, **kw}).for_run(RunShape("2d"))


def _kernel(hook):
    """The one kernel of ``hook`` the module declares, bound to its id, and its layout."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    (spec,) = [k for k in _oil().kernels() if k.hook == hook]
    kernel = bind_kernel(spec, MODULE_ID)
    return kernel, hd.layout_of((kernel,), hook)


def _drag(folder):
    """``(AddDriver, constants)`` of the wind drag with the factor :data:`FACTOR`."""
    from kelp.backends.numba.hook_drivers import AddDriver
    kernel, layout = _kernel("velocity_add")
    assert layout.constants == (f"{MODULE_ID}:alpha_w",)
    return AddDriver((kernel,), layout, folder=folder), np.array([FACTOR])


def _lock(folder):
    """The ``FieldLock`` of the module's ice kernel, without a run."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.fingerprint import fingerprint_from_walk, walk_for_driver
    from kelp.engine.column import FieldLock
    kernel, layout = _kernel("velocity_lock")
    source = hd.render_field_lock_driver((kernel,), layout)
    walked = walk_for_driver([kernel.spec.function], hd.TEMPLATE_ROOTS["field_lock"])
    plan = SimpleNamespace(lock=(source, fingerprint_from_walk(source, walked), layout, (kernel,)))
    return FieldLock(plan, folder, constants=np.zeros(0), module_name="oil",
                     statuses=kernel.spec.statuses)


def _wind_source(grid_lon, grid_lat, times, u10, v10):
    """The wind of the stages: ``u10``, ``v10`` give a record ``(lat, lon)`` of a time."""
    lon, lat = np.asarray(grid_lon, dtype=np.float64), np.asarray(grid_lat, dtype=np.float64)
    grid = LatLonGrid(lon=lon, lat=lat, periodic=False, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    recs = tuple({"u10": u10(t, LON, LAT), "v10": v10(t, LON, LAT)} for t in times)
    return ActiveSource(stream="atmos", grid=grid, times=np.asarray(times, dtype=np.float64),
                        records=recs, band=1e-6, fields=((MODULE_ID, "u10", "v10"),))


# ---------------------------------------------------------------------------
# 1. the rows of the two kernels
# ---------------------------------------------------------------------------

def test_lock_rows_oil(tmp_path):
    """Eleven rows of concentration, status and ice velocity through the field lock with the
    module's kernel: ``alpha`` is 1 at 0.8, 0.5 at 0.55, exactly +0.0 at or below 0.3, without a
    concentration, for a droplet and at 0.6 without an ice velocity, the bits of the test
    module's ramp.  The kernel alone gives 0 without an ice velocity or a concentration too
    (values the core never hands on beside ``ok = 0``).

    Mutants: the lock declared for ``ALIVE`` too -> rows 6 and 8 red; the ramp to 0.9 -> red;
    ``lock_uv_ok`` or ``lock_conc_ok`` not read -> the kernel alone red."""
    lock, probe = _lock(tmp_path / "gen"), _field_lock(tmp_path / "gen", fp.lock_spec("ramp"))
    assert lock.statuses == ("SURFACED",)
    n = CONC.size
    sel = np.isin(ROW_STATUS, [int(ParticleStatus[s]) for s in lock.statuses])
    kw = dict(dt=H, time_dir=1.0, g=0, status=ROW_STATUS.astype(np.float64),
              reason=np.zeros(n), lon=np.zeros(n), lat=np.zeros(n), z=np.zeros(n),
              pid_offset=0, release_g=np.zeros(n, dtype=np.uint64), real_id=0)
    rows = dict(lock_conc=np.where(np.isfinite(CONC), CONC, 0.0),
                lock_conc_ok=np.isfinite(CONC).astype(np.float64),
                lock_uv_ok=np.isfinite(ICE_U).astype(np.float64))
    alpha = lock.stage(sel, 2, 5400.0, 0.5, **rows, **kw)
    np.testing.assert_allclose(alpha, WANT, rtol=0, atol=1e-15)
    zero = WANT == 0.0
    _same_bits(alpha[zero], np.zeros(zero.sum()), "alpha of the zero rows")
    _same_bits(alpha, probe.stage(sel, 2, 5400.0, 0.5, **rows, **kw), "the test module's ramp")
    _same_bits(alpha, ref.ice_share(CONC, ICE_U, ROW_STATUS), "the reference")

    bare = dict(lock_conc=np.full(n, 0.55), lock_conc_ok=np.ones(n), lock_uv_ok=np.ones(n))
    bare["lock_conc_ok"][3], bare["lock_uv_ok"][4] = 0.0, 0.0
    alpha = lock.driver(np.ones(n, dtype=bool), t=0.0, stage=0, c_stage=0.0,
                        consts=np.zeros(0), **bare, **kw)
    want = np.full(n, 0.5)
    want[[3, 4]] = 0.0
    np.testing.assert_allclose(alpha, want, rtol=0, atol=1e-15)


@pytest.mark.parametrize("td", [1.0, -1.0])
def test_wind_drag_rows(tmp_path, td):
    """Statuses 1, 2, 6, 6, 1 under a wind of (-5, 3) m/s, missing in the last two rows, and one
    slick for which a single component is missing: ``time_dir·0.03`` times the wind for the slick
    with a wind, exactly +0.0 in every other row; only the slicks without a wind fail.

    Mutants: the zero formed by a product with the status or with the wind's ``ok`` -> red
    (-0.0); the drag for every status -> red; ``time_dir`` left out -> red; ``u10`` and ``v10``
    exchanged -> red; one component's ``ok`` not read -> red; a missing wind fails every
    status -> red."""
    driver, consts = _drag(tmp_path / "gen")
    assert driver.reads_fail
    status = np.array([ALIVE, 2, SURFACED, SURFACED, ALIVE, SURFACED, SURFACED])
    u10 = np.array([-5.0, -5.0, -5.0, np.nan, np.nan, np.nan, -5.0])
    v10 = np.array([3.0, 3.0, 3.0, 1.0, np.nan, 3.0, np.nan])
    n = status.size
    zeros = np.zeros(n)

    def filled(a):
        return np.where(np.isfinite(a), a, 0.0), np.isfinite(a).astype(np.float64)

    (u, u_ok), (v, v_ok) = filled(u10), filled(v10)
    fields = {f"field:{MODULE_ID}:u10": u, f"field:{MODULE_ID}:v10": v,
              f"field_ok:{MODULE_ID}:u10": u_ok, f"field_ok:{MODULE_ID}:v10": v_ok}
    du, dv, fail = driver(np.ones(n, dtype=bool), t=0.0, age=zeros, dt=H, time_dir=td, stage=0,
                          c_stage=0.0, lon=zeros, lat=zeros, z=zeros, lon_geo=zeros,
                          lat_geo=zeros, u_base=zeros, v_base=zeros,
                          status=status.astype(np.float64), fields=fields, consts=consts)
    want_u, want_v, failed = ref.wind_drag(u10, v10, FACTOR, status, td)
    _same_bits(du, want_u, "du")
    _same_bits(dv, want_v, "dv")
    np.testing.assert_array_equal(fail != 0, failed)
    np.testing.assert_array_equal(failed, [False, False, False, True, False, True, True])
    assert (du[2], dv[2]) == (td * 0.03 * -5.0, td * 0.03 * 3.0)


# ---------------------------------------------------------------------------
# 2. a stencil with an open-water node
# ---------------------------------------------------------------------------

def test_lock_stencil_oil(tmp_path):
    """A triangle with two ice nodes (``A = 0.8``, ``u = 0.2``) and an open-water node (``A =
    0``, ``u`` missing) at the weights (0.4, 0.3, 0.3): the ice velocity is 0.2, the
    concentration 0.56 and ``alpha = 0.52``; a droplet at the same place has ``alpha = 0``.
    Mutant: another start or width of the ramp -> red."""
    mesh = _mesh()
    weights = np.array([0.4, 0.3, 0.3])
    nodes = np.asarray(mesh.elem_nodes)[7, :3]
    conc, u = np.full(mesh.n_nodes, np.nan), np.full(mesh.n_nodes, np.nan)
    conc[nodes], u[nodes] = [0.8, 0.8, 0.0], [0.2, 0.2, np.nan]
    lon = np.full(2, weights @ mesh.nodes_lon[nodes])
    lat = np.full(2, weights @ mesh.nodes_lat[nodes])
    terms = _terms(_lock(tmp_path / "gen"), mesh, _records(mesh, u, conc),
                   SimpleNamespace(n_particles=2), [SURFACED, ALIVE]).lock.field
    alpha, U_lk, _V, _ok = stage_field_lock(terms, 0, lon, lat, np.zeros(2),
                                            np.ones(2, dtype=bool), H, 1.0)
    assert U_lk[0] == pytest.approx(0.2, abs=1e-12)
    assert alpha[0] == pytest.approx(0.52, abs=1e-12)
    _same_bits(alpha[1:], [0.0], "the droplet")


# ---------------------------------------------------------------------------
# 3. four hours of drift under a wind that is missing in the east
# ---------------------------------------------------------------------------

DT, N_STEPS = 600.0, 24


@lru_cache(maxsize=None)
def _wide_mesh():
    return _mesh(lon=(-22.0, 22.0), lat=(-7.0, 62.0))


def _current(t):
    """The current on the nodes: exactly zero north of 50 N and within 1 degree of the equator."""
    mesh = _wide_mesh()
    lon, lat = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    still = (lat > 50.0) | (np.abs(lat) < 1.0)
    u = 0.3 * np.cos(2 * np.pi * t / 44700.0) + 0.1 * np.sin(np.deg2rad(3.0 * lon))
    v = 0.2 * np.sin(2 * np.pi * t / 86400.0) * np.cos(np.deg2rad(2.0 * lat))
    return VelocityField(u=np.where(still, 0.0, u), v=np.where(still, 0.0, v),
                         eta=np.zeros(lon.size), uv_layout="node")


def _released():
    from kelp.core.mesh import find_nearest_nodes
    rng = np.random.default_rng(12345)
    lon = np.concatenate([rng.uniform(-20.0, 20.0, 1000), [-0.0, 0.0]])
    lat = np.concatenate([rng.uniform(-5.0, 60.0, 1000), [-0.0, 0.0]])
    n = lon.size
    return ParticleState(lon=lon, lat=lat, z=np.zeros(n), status=np.full(n, ALIVE, np.int8),
                         nearest_node=find_nearest_nodes(_wide_mesh(), lon, lat),
                         failure_reason=np.zeros(n, dtype=np.int8))


class _Recorder:
    """The driver ``inner``; every call is kept with its inputs and outputs."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def __call__(self, mask, **kw):
        out = self.inner(mask, **kw)
        self.calls.append((np.array(mask, dtype=bool), kw, out))
        return out


def _drift(family, td, status, driver=None, consts=None):
    """24 RK4 steps of 600 s of 1002 particles whose real status is ``status``, from 0 s
    forward or from the end backward: ``(state, [(u, v) of each step])``."""
    from kelp.backends.numba.rk_driver import generic_step
    mesh, state = _wide_mesh(), _released()
    active = ()
    if driver is not None:
        def missing(lon, a):
            return np.where(lon > 15.0, np.nan, a)

        # a record at every stage time; no wind east of 15 E
        active = (_wind_source(
            np.arange(-25.0, 25.5), np.arange(-10.0, 65.5), np.arange(-1, 2 * N_STEPS + 2) * 300.0,
            lambda t, lon, lat: missing(lon, -6.0 + 2.0 * np.sin(2 * np.pi * t / 86400.0)),
            lambda t, lon, lat: missing(lon, -4.0)),)
    uv, t = [], 0.0 if td > 0 else N_STEPS * DT
    for _ in range(N_STEPS):
        terms = VelocityTerms(adds=() if driver is None else (driver,), active=active,
                              constants=() if driver is None else (consts,), t_start=t,
                              c=(0.0, 0.5, 0.5, 1.0),
                              status=np.full(state.n_particles, float(status)))
        state = generic_step(family, state, _current(t), mesh, DT, td, 0, terms,
                             integrator="rk4", uv_interp="barycentric",
                             vel_next=_current(t + td * DT), dt_to_next=DT)
        uv.append((state.u.copy(), state.v.copy()))
        t += td * DT
    return state, uv


@pytest.mark.parametrize("td", [1.0, -1.0], ids=["forward", "backward"])
@pytest.mark.parametrize("family", ["rk4_2d_bary_tinterp", "unfused"])
def test_wind_drag_runs(tmp_path, family, td):
    """24 steps of 1002 particles over a current with still regions and a wind from the
    north-east that is missing east of 15 E.

    Droplets: the term is +0.0 at every stage, positions and velocities are the bits of the run
    without the kernel (the -0.0 of the backward run included), and none fails.  Slicks: 125 meet
    the missing wind and fail; at every stage of every step the term is the reference's, +0.0
    where the wind is missing, and the same inputs with the other ``time_dir`` give its negation
    bit for bit.

    Mutants: ``select(on, f·u10, 0)·ok`` -> red backward (-0.0 for a slick without a wind); a
    missing wind fails droplets -> red (failures); the drag for every status -> red."""
    inner, consts = _drag(tmp_path / "gen")
    base, uv_base = _drift(family, td, ALIVE)
    still = sum(int(np.count_nonzero((u == 0.0) & np.signbit(u))) for u, _v in uv_base)
    assert (still > 0) is (td < 0)

    drag = _Recorder(inner)
    drops, uv = _drift(family, td, ALIVE, drag, consts)
    assert len(drag.calls) >= 4 * N_STEPS
    for mask, _kw, (du, dv, fail) in drag.calls:
        _same_bits(du, np.zeros(mask.size), "du of the droplets")
        _same_bits(dv, np.zeros(mask.size), "dv of the droplets")
        assert not np.any(fail)
    _same_bits(drops.lon, base.lon, "lon")
    _same_bits(drops.lat, base.lat, "lat")
    for step, (got, want) in enumerate(zip(uv, uv_base)):
        _same_bits(got[0], want[0], f"u of step {step}")
        _same_bits(got[1], want[1], f"v of step {step}")
    np.testing.assert_array_equal(drops.status, ALIVE)

    drag = _Recorder(inner)
    slicks, _uv = _drift(family, td, SURFACED, drag, consts)
    lost = slicks.status != ALIVE
    assert int(lost.sum()) == 125
    np.testing.assert_array_equal(slicks.status[lost], OUTSIDE)
    np.testing.assert_array_equal(slicks.failure_reason[lost], INTERPOLATION_FAILED)
    assert np.abs(slicks.lon - base.lon)[~lost].min() > 1e-3
    missed = 0
    for mask, kw, (du, dv, fail) in drag.calls:
        ok = kw["fields"][f"field_ok:{MODULE_ID}:u10"] != 0
        u10, v10 = (np.where(ok, kw["fields"][f"field:{MODULE_ID}:{c}"], np.nan)
                    for c in ("u10", "v10"))
        want_u, want_v, failed = ref.wind_drag(u10, v10, FACTOR, np.where(mask, SURFACED, 0), td)
        _same_bits(du, want_u, "du of the slicks")
        _same_bits(dv, want_v, "dv of the slicks")
        np.testing.assert_array_equal(fail != 0, failed)
        missed += int(failed.sum())
        other_u, other_v, _f = inner(mask, **{**kw, "time_dir": -td})
        blows = mask & ok
        _same_bits(other_u[blows], -du[blows], "du of the other direction")
        _same_bits(other_v[blows], -dv[blows], "dv of the other direction")
    assert missed >= 125


# ---------------------------------------------------------------------------
# 4. wind and ice together
# ---------------------------------------------------------------------------

WATER, WIND, ICE = (0.1, -0.05), (5.0, -4.0), (0.3, -0.2)


@pytest.mark.parametrize("td", [1.0, -1.0], ids=["forward", "backward"])
@pytest.mark.parametrize("conc,share", [(0.2, 0.0), (0.55, 0.5), (0.9, 1.0)])
def test_drag_and_lock_together(tmp_path, conc, share, td):
    """The velocity of a stage in a wind and in ice, for four slicks and a droplet.  At 55 % ice
    a slick moves at ``0.5·(U + 0.03·U10) + 0.5·U_ice``: the wind drag belongs to the drift in
    the water.  The droplet keeps the current.  Without a wind the slick fails, except at 90 %
    ice, where it moves with the ice whatever the wind is.

    Mutants: the wind drag added after the mix, ``0.5·U + 0.5·U_ice + 0.03·U10`` -> red; the mix
    formed with the current alone -> red; the failed wind kept at ``alpha = 1`` -> red; the lock
    or the drag for a droplet -> red."""
    mesh, _vel = _uniform(False)
    state = _slicks(mesh, 5)
    status = np.array([SURFACED] * 4 + [ALIVE])
    driver, consts = _drag(tmp_path / "gen")
    ice = _records(mesh, ICE[0], conc, v=ICE[1], times=(-1e6, 1e6))   # the step goes both ways
    base = _terms(_lock(tmp_path / "gen"), mesh, ice, state, status, td=td)
    n = state.n_particles
    water = [np.full(n, td * w) for w in WATER]
    want = [td * ref.slick_velocity(WATER[i], WIND[i], FACTOR, ICE[i], share) for i in (0, 1)]
    if share == 0.5:
        assert want[0] == pytest.approx(td * 0.275, abs=1e-15)
    for blows in (True, False):
        def record(value):
            return lambda t, lon, lat: np.full(lon.shape, value if blows else np.nan)
        source = _wind_source(np.arange(-4.0, 4.5), np.arange(-3.0, 3.5), (-1e6, 1e6),
                              record(WIND[0]), record(WIND[1]))
        terms = dataclasses.replace(base, adds=(driver,), constants=(consts,), active=(source,))
        for k in range(4):
            U, V, ok = terms.stage(k, state.lon, state.lat, state.z, *water,
                                   np.ones(n, dtype=bool), np.ones(n, dtype=bool), H, td)
            assert ok[4]
            _same_bits([U[4], V[4]], [td * WATER[0], td * WATER[1]], "the droplet")
            np.testing.assert_array_equal(ok[:4], blows or share == 1.0)
            if blows or share == 1.0:
                np.testing.assert_allclose(U[:4], want[0], rtol=0, atol=1e-12)
                np.testing.assert_allclose(V[:4], want[1], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. the declaration, and a configured run
# ---------------------------------------------------------------------------

def test_drift_kernels_declared():
    """The wind drag is declared with ``windage`` above 0 (both defaults are) and the ice lock
    with ``ice_ramp``, each with the resource it writes; the drag reads the wind of the stages.

    Mutants: the drag declared at ``windage: 0`` -> red; a resource left out -> red; the lock
    declared without ``ice_ramp`` -> red."""
    dry = {"windage": 0, "atmos_stream": None}
    for change, drag, ice in (({}, True, True), ({"windage": None}, True, True),
                              (dry, False, True),
                              ({"ice_ramp": False, "ice_stream": None}, True, False),
                              ({**dry, "ice_ramp": False, "ice_stream": None}, False, False)):
        module = Oil.parse_config({k: v for k, v in {**RAW, **change}.items() if v is not None})
        for shape in (RunShape("2d"), RunShape("z_level")):
            if shape.vertical != "2d":
                module = Oil({**module.settings, "vertical": False})
            m = module.for_run(shape)
            hooks = [k.hook for k in m.kernels()]
            assert (hooks.count("velocity_add"), hooks.count("velocity_lock")) == (drag, ice)
            writes = m.resources().writes
            assert ("velocity.add" in writes, "velocity.lock" in writes) == (drag, ice)
            staged = {f.var for f in m.required_fields() if f.role == "active_stage"}
            assert staged == ({"u10"} if drag else set()) | ({"conc"} if ice else set())


@pytest.mark.parametrize("path", [{}, {"elem_search": "walk"}], ids=["fused", "walk"])
def test_slick_in_wind_and_ice_run(tmp_path, path):
    """Configured 2-D runs, 4 steps of an hour: current 0.1 m/s, wind 5 m/s and ice 0.3 m/s, all
    to the east.  A slick moves at 0.25 m/s at 20 % ice, 0.275 m/s at 55 % and 0.3 m/s at 90 %;
    without a wind it is lost at 55 % and moves with the ice at 90 %.

    Mutant: the lock declared for ``ALIVE`` alone -> red."""
    times = np.arange(8) * H
    winds = {"wind": _wind(tmp_path / "wind.nc", times, 5.0, step=0.25),
             "none": _wind(tmp_path / "none.nc", times, np.nan, np.nan, step=0.25)}
    for name, conc, speed in (("wind", 0.2, 0.25), ("wind", 0.55, 0.275), ("wind", 0.9, 0.3),
                              ("none", 0.55, None), ("none", 0.9, 0.3)):
        tmp = tmp_path / f"{name}{int(100 * conc)}"
        tmp.mkdir()
        ice = _ice_file(tmp / "ice.nc", times, u=0.3, conc=conc)
        streams = {**_atmos(winds[name]),
                   "ice": {"reader": "fesom2", "path": str(ice), "time_averaging": "instant",
                           "variables": {"u": "u", "v": "v", "conc": "a_ice"}}}
        cfg = _case(tmp, n_rec=8, u0=0.1, seeds=((0.2, 0.0),), numerics=path,
                    modules={"oil": RAW}, streams=streams)
        with xr.open_dataset(tmp / "uv.nc", decode_times=False) as ds:
            shape = ds["u"].shape
            full = ds.load().assign(
                temp=(ds["u"].dims, np.full(shape, 1.0), {"units": "degC"}),
                salt=(ds["u"].dims, np.full(shape, 34.0), {"units": "psu"}))
        full.to_netcdf(tmp / "uv.nc")
        _run(cfg)
        ds = _out(tmp / "out.nc")
        if speed is None:
            assert int(ds["status"].values[0, -1]) == OUTSIDE
            assert int(ds["failure_reason"].values[0, -1]) == INTERPOLATION_FAILED
            continue
        lon, _lat = _track(ds)
        np.testing.assert_allclose(np.diff(lon[0]), speed * H / METERS_PER_DEG_LAT, rtol=0,
                                   atol=1e-12, err_msg=f"{name} {conc}")
        np.testing.assert_array_equal(ds["status"].values[0], SURFACED)
