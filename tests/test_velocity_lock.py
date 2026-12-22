"""The velocity lock of a configured run (the ``velocity_lock`` hook, kind ``state``).

A module that writes ``velocity.lock`` gives every particle of the step's mask (step-start
status ``ALIVE`` or ``SURFACED``, the real pair, never the integrator's view) a lock
``alpha`` of 0 or 1 for the whole step, from the step-start state.  At every integrator
stage, after the velocity terms and their guard, a particle with ``alpha = 1`` takes the ice
velocity of the run's ``masked_uv`` requirement at the stage position and the stage time
``t_start + time_dir·c_k·step_len`` (``ok`` = a containing element was found, whatever the
ocean's verdict); ``alpha = 0`` keeps the ocean velocity and its terms bit for bit.  A
locked stage without a valid ice node contributes 0 and marks the particle; after the last
stage a marked particle without a failed stage is held at the step start (position, depth,
anchor, status) and the step's ``ice_all_masked`` is 1 for it.  In 3-D the ocean ``w`` of a
locked particle is 0 at every stage.

Only synthetic files in ``tmp_path``: the FESOM2 equator patch of
``tests/test_velocity_add.py`` (nodes every 0.5 degrees, lon -3..3, lat -2..2) with an ocean
file and an ice stream file (``u``, ``v``, ``a_ice`` on the nodes) beside it, and a 3-D
z-level version of the same patch.  The test module is ``tests/_lock_probe.py`` (id 171).
Expected displacements come from the plain arithmetic of a uniform velocity at the equator
(111 120 m per degree), and the all-masked case from a hand-computed reference case
(ice 0.05 m/s, ``A = 1`` to day 5 and 0 from day 6, RK4 with daily steps from 100 km: the
step from day 5 to day 6 is held at 121.6 km, not moved to 125.2 km).  Each test names the
mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import glob
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.api import KernelSpec, ParticleStatus, StatusReason
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.engine import registry
from tests._lock_probe import LockProbe
from tests.test_velocity_add import (H, ORIGIN, _atmos, _case, _edit, _info, _mesh, _out,
                                     _run, _track, _wind)

DAY = 86400.0
SURFACED = int(ParticleStatus.SURFACED)
ALIVE = int(ParticleStatus.ALIVE)
OUTSIDE = int(ParticleStatus.OUTSIDE)
FROZEN_IN = int(StatusReason.FROZEN_IN)
TOL = 1e-9          # degrees (0.1 mm)
HALF = ("modules.lock_probe: kernel lock_half returned alpha 0.5; valid: 0 or 1 for "
        "vel_lock_kind state")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def mods(monkeypatch):
    """A registry holding only the lock probe (the built-in modules stay)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(LockProbe)
    return monkeypatch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ice_file(path, secs, *, u, v=0.0, conc=0.9, n=None):
    """A FESOM2 stream file of ``u``, ``v``, ``a_ice`` on the nodes of :func:`_mesh` at
    ``secs`` seconds since the epoch; each value a number, an ``(N,)`` array or ``fn(k)``
    of the record ``k``."""
    n = _mesh().n_nodes if n is None else n

    def rows(val):
        out = np.empty((len(secs), n))
        for k in range(len(secs)):
            out[k] = val(k) if callable(val) else val
        return out

    xr.Dataset({"u": (("time", "nod2"), rows(u)), "v": (("time", "nod2"), rows(v)),
                "a_ice": (("time", "nod2"), rows(conc))},
               coords={"time": ("time", np.asarray(secs, dtype=np.float64),
                                {"units": ORIGIN, "calendar": "standard"})}).to_netcdf(path)
    return Path(path)


def _ice_stream(path):
    return {"ice": {"reader": "fesom2", "path": str(path), "time_averaging": "instant",
                    "variables": {"u": "u", "v": "v", "a_ice": "a_ice"}}}


def _seeds(rows):
    """Seed rows ``(lon, lat, release s, column 7)``: the 2-D seven-column form."""
    return tuple((lon, lat, 0.0, rel, 1.0, 0.0, c7) for lon, lat, rel, c7 in rows)


def _bits(a):
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return a.view(np.int64)


def _same_bits(a, b, label):
    assert np.array_equal(_bits(a), _bits(b)), f"{label}: {np.asarray(a)!r} != {np.asarray(b)!r}"


def _deg(metres):
    return metres / METERS_PER_DEG_LAT


#: the two paths of the generic RK driver: a fused twin (RK2/RK4: node velocities,
#: barycentric; Euler: element velocities, leastsq) and the unfused functions (element
#: velocities, edge_leastsq; ``bary_unfused``: Euler on node velocities, barycentric)
PATHS = {"fused": {"layout": "node", "numerics": {"uv_interp": "barycentric"}},
         "fused_euler": {"layout": "elem", "numerics": {"uv_interp": "leastsq"}},
         "unfused": {"layout": "elem", "numerics": {"uv_interp": "edge_leastsq"}},
         "bary_unfused": {"layout": "node", "numerics": {"uv_interp": "barycentric"}}}
#: the family each (path, integrator) runs
FAMILY = {("fused", "rk2"): "rk2_2d_bary_tinterp", ("fused", "rk4"): "rk4_2d_bary_tinterp",
          ("fused", "euler"): "euler_2d_ls"}


def _path(path, integrator):
    """The fused path of Euler is the element one."""
    return "fused_euler" if (path, integrator) == ("fused", "euler") else path


def _lock_case(tmp, *, path="fused", integrator="rk4", direction=1, n_rec=8, step=H, u0=0.05,
               v0=0.0, seeds=((0.0, 0.0),), ice=None, module=None, n_steps=4, streams=None,
               extra_modules=None, numerics=None):
    """A run of the equator patch with the lock probe on an ice stream (``module`` None:
    no module and no stream; ``ice``: the keywords of :func:`_ice_file`)."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    modules = dict(extra_modules or {})
    all_streams = dict(streams or {})
    if module is not None:
        secs = np.arange(n_rec) * step
        ice_path = _ice_file(tmp / "ice.nc", secs, **(ice or {"u": -0.10}))
        all_streams.update(_ice_stream(ice_path))
        modules["lock_probe"] = dict(module)
    p = PATHS[_path(path, integrator)]
    num = {"integrator": integrator, **p["numerics"], **(numerics or {})}
    return _case(tmp, n_rec=n_rec, step=step, u0=u0, v0=v0, layout=p["layout"],
                 seeds=seeds, numerics=num, mode={"time_dir": float(direction)},
                 time={"start_time_idx": 0 if direction > 0 else n_rec - 1, "n_steps": n_steps},
                 modules=modules or None, streams=all_streams or None)


def _jit_off():
    import numba
    return bool(numba.config.DISABLE_JIT)


def _families(log):
    return sorted({line.split("family ")[1].strip() for line in log.splitlines()
                   if "velocity terms: step" in line and "family " in line})


# ---------------------------------------------------------------------------
# 1. alpha = 0 everywhere: the run without the lock, bit for bit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["fused", "unfused"])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_alpha_zero_identity(tmp_path, mods, integrator, path):
    """The probe never locking (``alpha = 0`` for every particle): the trajectories, the
    written velocities, statuses and reasons equal those of the run without the module, bit
    for bit, forward and backward, on the fused twin and on the unfused path.  The ocean
    ``v`` is zero, so a backward stage-1 velocity is a signed zero whose bits are compared.
    Mutant: the arithmetic blend for every particle (``(1 - alpha)·U + alpha·U_lock``) ->
    red backward (the signed zeros change)."""
    def flow(k, lon, lat):
        return 0.05 + 0.02 * np.sin(lon) * np.cos(lat) + 0.001 * k

    seeds = ((0.1, 0.2), (-0.7, -0.3), (1.2, 0.6))
    for direction in (1, -1):
        on = _lock_case(tmp_path / f"on{direction}", path=path, integrator=integrator,
                        direction=direction, u0=flow, seeds=seeds,
                        module={"lock": "never"})
        off = _lock_case(tmp_path / f"off{direction}", path=path, integrator=integrator,
                         direction=direction, u0=flow, seeds=seeds)
        log = _run(on)
        _run(off)
        assert _families(log) == [FAMILY.get((path, integrator), "unfused")], log
        a, b = _out(Path(on).parent / "out.nc"), _out(Path(off).parent / "out.nc")
        for name in ("lon", "lat", "vel_u", "vel_v"):
            _same_bits(a[name].values, b[name].values, f"{name} direction {direction}")
        for name in ("status", "failure_reason"):
            if name in b:
                np.testing.assert_array_equal(a[name].values, b[name].values)


# ---------------------------------------------------------------------------
# 2. a locked particle moves with the ice
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["fused", "unfused"])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_locked_moves_with_ice(tmp_path, mods, integrator, path):
    """Ocean +0.05 m/s, ice -0.10 m/s, a particle started ``(SURFACED, FROZEN_IN)`` at the
    equator: every step moves it by exactly ``-0.10·dt`` (111 120 m per degree), it stays
    ``SURFACED`` and the written stage-1 velocity is -0.10 m/s.  Mutant: the lock pass
    dropped -> red (+0.05·dt per step)."""
    cfg = _lock_case(tmp_path, path=path, integrator=integrator, u0=0.05,
                     module={"lock": "frozen", "initial": "frozen"})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    lon, lat = _track(ds)
    np.testing.assert_allclose(np.diff(lon[0]), _deg(-0.10 * H), rtol=0, atol=TOL)
    np.testing.assert_array_equal(lat[0], 0.0)
    np.testing.assert_array_equal(ds["status"].values[0], [SURFACED] * 4)
    np.testing.assert_allclose(ds["vel_u"].values[0], -0.10, rtol=0, atol=1e-15)


# ---------------------------------------------------------------------------
# 3. alpha other than 0 or 1 refused
# ---------------------------------------------------------------------------

def test_alpha_validation(tmp_path, mods):
    """A lock kernel returning 0.5: the run is refused at its first step with the message
    naming the module, the kernel and the value.  Mutant: the check of the values dropped
    -> red (the run goes on)."""
    cfg = _lock_case(tmp_path, module={"lock": "half"})
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value) == HALF


def test_lock_step_kh_validation(tmp_path):
    """``LockStep`` checks ``kh_scale`` as it checks ``alpha``: a kernel giving
    ``(alpha, kh_scale) = (1, 0.25)`` is refused naming ``kh_scale``; ``(1, 0)`` and
    ``(0, 1)`` come back as given, 0.0 outside the mask (status not ``ALIVE`` or
    ``SURFACED``).  Mutant: ``kh_scale`` not checked -> red."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.fingerprint import fingerprint_from_walk, walk_for_driver
    from kelp.backends.numba import hook_drivers as hd
    from kelp.core.particles import ParticleState
    from kelp.engine.column import LockStep
    from tests import _lock_probe as lp

    def plan_of(fn):
        kernel = bind_kernel(KernelSpec("velocity_lock", fn, ("status", "reason"),
                                        ("alpha", "kh_scale"), vel_lock_kind="state"), 171)
        layout = hd.layout_of((kernel,), "velocity_lock")
        source = hd.render_lock_driver((kernel,), layout)
        walked = walk_for_driver([fn], hd.TEMPLATE_ROOTS["lock"])
        return SimpleNamespace(lock=(source, fingerprint_from_walk(source, walked), layout,
                                     (kernel,)))

    n = 3
    state = ParticleState(lon=np.zeros(n), lat=np.zeros(n), z=np.zeros(n),
                          status=np.array([SURFACED, ALIVE, OUTSIDE], dtype=np.int8),
                          nearest_node=np.full(n, -1, dtype=np.int32))
    status0 = state.status
    reason0 = np.array([FROZEN_IN, 0, FROZEN_IN], dtype=np.int8)
    step = LockStep(plan_of(lp.lock_frozen_kh), tmp_path, constants=np.zeros(0),
                    module_name="lock_probe")
    alpha, kh = step.run(state, status0, reason0, t=0.0, g=0, dt=H, time_dir=1.0, real_id=0,
                         particle_offset=0)
    np.testing.assert_array_equal(alpha, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(kh, [0.0, 1.0, 0.0])
    bad = LockStep(plan_of(lp.lock_kh_quarter), tmp_path, constants=np.zeros(0),
                   module_name="lock_probe")
    with pytest.raises(ValueError) as exc:
        bad.run(state, status0, reason0, t=0.0, g=0, dt=H, time_dir=1.0, real_id=0,
                particle_offset=0)
    assert str(exc.value) == ("modules.lock_probe: kernel lock_kh_quarter returned kh_scale "
                              "0.25; valid: 0 or 1 for vel_lock_kind state")


# ---------------------------------------------------------------------------
# 4. the lock from the real step-start status
# ---------------------------------------------------------------------------

def test_alpha_from_real_status(tmp_path, mods):
    """Two particles, seed column 7 putting the first ``(SURFACED, FROZEN_IN)`` and the
    second ``(ALIVE, NONE)``: the step function sees the first as ``ALIVE`` (the run moves
    a surfaced particle as an alive one), yet the lock reads the real pair, so the first
    moves with the ice (-0.10 m/s) and the second with the ocean (+0.05 m/s).  Mutant: the
    lock fed the integrator's view (``SURFACED`` shown as ``ALIVE``) -> red (both with the
    ocean)."""
    seeds = _seeds([(0.0, 0.0, 0.0, 0.9), (0.6, 0.0, 0.0, 0.1)])
    cfg = _lock_case(tmp_path, u0=0.05, seeds=seeds,
                     module={"lock": "frozen", "initial": "column"})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    lon, _lat = _track(ds)
    np.testing.assert_allclose(np.diff(lon[0]), _deg(-0.10 * H), rtol=0, atol=TOL)
    np.testing.assert_allclose(np.diff(lon[1]), _deg(0.05 * H), rtol=0, atol=TOL)
    np.testing.assert_array_equal(ds["status"].values[:, -1], [SURFACED, ALIVE])


# ---------------------------------------------------------------------------
# 5. an all-masked stage holds the particle at the step start
# ---------------------------------------------------------------------------

#: the start of the reference case: 100 km east of longitude 0 on the equator
X0 = 100000.0


def _g4_case(tmp, path):
    """RK4, daily steps, ice 0.05 m/s east, ``A = 1`` on the records of days 0-5 and 0
    from day 6 on; the particle starts ``(SURFACED, FROZEN_IN)`` at 100 km; 7 steps."""
    conc = lambda k: 1.0 if k <= 5 else 0.0      # noqa: E731
    return _lock_case(tmp, path=path, integrator="rk4", n_rec=9, step=DAY, u0=0.0,
                      seeds=((_deg(X0), 0.0),), ice={"u": 0.05, "conc": conc}, n_steps=7,
                      module={"lock": "frozen", "initial": "frozen", "post": True})


def test_all_masked_revert_fused_and_unfused(tmp_path, mods):
    """The reference case: steps 1-5 move the particle 4320 m each; in step 6 (day 5 to 6)
    the stages at days 5, 5.5, 5.5 are valid and the stage at day 6 has no valid ice node,
    so the step is held at its start, 121.6 km (125.2 km without the hold), the status stays
    ``SURFACED`` and ``ice_all_masked`` is 1 in steps 6 and 7.  The unfused path (element
    velocities, ``edge_leastsq``) gives the same bits as the fused twin.  Mutants: the hold
    dropped -> red (125.2 km); the all-masked flag not handed to ``post_step`` -> red."""
    want_km = [100.0 + 4.32 * g for g in range(6)] + [121.6, 121.6]
    got = {}
    for path in ("fused", "unfused"):
        cfg = _g4_case(tmp_path / path, path)
        _run(cfg)
        ds = _out(tmp_path / path / "out.nc")
        lon, lat = _track(ds)
        np.testing.assert_allclose(lon[0] * METERS_PER_DEG_LAT / 1000.0, want_km, rtol=0,
                                   atol=1e-6)
        np.testing.assert_array_equal(lat[0], 0.0)
        np.testing.assert_array_equal(ds["status"].values[0], [SURFACED] * 7)
        np.testing.assert_array_equal(ds["lk_am"].values[0], [0, 0, 0, 0, 0, 1, 1])
        got[path] = ds
    for name in ("lon", "lat", "vel_u", "vel_v", "lk_am", "lk_endm"):
        _same_bits(got["fused"][name].values, got["unfused"][name].values, name)
    np.testing.assert_array_equal(got["fused"]["status"].values,
                                  got["unfused"]["status"].values)


# ---------------------------------------------------------------------------
# 6. the lock does not read the ocean's verdict
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cause,path,integrator", [
    ("ocean_nan", "fused", "rk2"), ("ocean_nan", "fused", "rk4"),
    ("term_nan", "fused", "rk4"), ("term_nan", "unfused", "rk4"),
    ("term_nan", "fused", "euler")])
def test_lock_ignores_ocean_ok(tmp_path, mods, cause, path, integrator):
    """A locked particle at the origin and a free one beside it, where the water velocity
    has no valid value within 0.75 degrees of the origin: the ocean velocity NaN there
    (``ocean_nan``: node velocities, barycentric) or the 10-m wind NaN there with
    ``windage`` (``term_nan``: the term guard sets ``ok`` false).  The locked particle
    moves with the ice, -0.10 m/s, and stays ``SURFACED``; the free one is lost
    (``OUTSIDE``).  Mutant: ``ok`` of a locked stage taken from the water -> red
    (``term_nan``: the locked particle lost)."""
    if cause == "ocean_nan" and _jit_off():
        pytest.skip("the fused twins in pure Python stop on the NaN stage position of the "
                    "free particle (a Numba run carries it to the failed-stage verdict)")
    seeds = _seeds([(0.0, 0.0, 0.0, 0.9), (0.1, 0.1, 0.0, 0.1)])
    near = lambda la, lo: np.hypot(lo, la) < 0.75          # noqa: E731
    n_rec = 8
    if cause == "ocean_nan":
        def flow(k, lon, lat):
            return np.where(near(lat, lon), np.nan, 0.05)
        extra, streams = None, None
    else:
        flow = 0.05
        tmp_path.mkdir(parents=True, exist_ok=True)
        wind = _wind(tmp_path / "wind.nc", np.arange(n_rec) * H,
                     lambda k, la, lo: np.where(near(la, lo), np.nan, 5.0), step=0.25)
        extra, streams = {"windage": {"stream": "atmos", "wind_factor": 0.03}}, _atmos(wind)
    cfg = _lock_case(tmp_path, path=path, integrator=integrator, u0=flow, seeds=seeds,
                     n_rec=n_rec, module={"lock": "frozen", "initial": "column"},
                     extra_modules=extra, streams=streams)
    log = _run(cfg)
    assert _families(log) == [FAMILY.get((path, integrator), "unfused")], log
    ds = _out(tmp_path / "out.nc")
    lon, _lat = _track(ds)
    np.testing.assert_allclose(np.diff(lon[0]), _deg(-0.10 * H), rtol=0, atol=TOL)
    np.testing.assert_array_equal(ds["status"].values[0], [SURFACED] * 4)
    assert int(ds["status"].values[1, -1]) == OUTSIDE


def test_lock_stage_selects():
    """``lock_stage`` on four particles of one stage, ice 0.3 m/s east and ``A = 0.9`` on
    every node except a NaN-free open-water corner: ``alpha = 1`` with the ocean's ``ok``
    false and a NaN ocean velocity -> the ice velocity (times ``time_dir``) and ``ok``
    true; ``alpha = 0`` -> the inputs bit for bit (NaN, a signed zero, ``ok`` false
    kept); ``alpha = 1`` outside the stage mask -> the inputs; ``alpha = 1`` outside the
    mesh -> 0 and ``ok`` false; ``am`` never set.  The same selects serve the fused twins
    and the unfused functions.  Mutants: ``ok`` of a locked stage from the ocean -> red;
    the blend for ``alpha = 0`` -> red (``-0.0 + 0·x`` is ``+0.0``)."""
    from kelp.numerics.ice_drift import IceStreamRecords, LockTerms, lock_stage
    mesh = _mesh()
    N = mesh.n_nodes
    rec = IceStreamRecords(times=np.array([0.0, H]), u=np.full((2, N), 0.3),
                           v=np.zeros((2, N)), conc=np.full((2, N), 0.9), thick=None,
                           thick_is_volume=False, scale=1.0, floor=0.15, band=1e-6)
    for td in (1.0, -1.0):
        lock = LockTerms(alpha=np.array([1.0, 0.0, 1.0, 1.0]), kh_scale=None, records=rec,
                         all_masked=np.zeros(4, dtype=np.uint8), time_dir=td)
        lon = np.array([0.1, 0.2, 0.3, 9.0])
        lat = np.array([0.1, -0.2, 0.0, 9.0])
        U = np.array([np.nan, -0.0, 0.7, 0.7])
        V = np.array([np.nan, 0.0, -0.2, -0.2])
        ok = np.array([False, False, True, True])
        mask = np.array([True, True, False, True])
        am = np.zeros(4, dtype=np.uint8)
        Ue, Ve, oke = lock_stage(lock, mesh, 0.5 * H, td, lon, lat, U, V, ok, mask, am=am)
        assert oke.dtype == np.bool_
        np.testing.assert_array_equal(oke, [True, False, True, False])
        _same_bits(Ue[:3], [td * 0.3, -0.0, 0.7], f"U {td}")
        _same_bits(Ve[:3], [0.0 * td, 0.0, -0.2], f"V {td}")
        assert Ue[3] == 0.0 and Ve[3] == 0.0
        np.testing.assert_array_equal(am, 0)


# ---------------------------------------------------------------------------
# 7. the open-water conventions of the ice velocity do not reach the water particles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("open_water", ["nan", "zero"])
def test_nan_open_water_does_not_touch_water(tmp_path, mods, open_water):
    """Ice west of longitude 0 (``A = 0.9``), open water east of it (``A = 0``) with the ice
    velocity NaN there (the HEALPix convention) or zero (FESOM2's): water particles near
    and in the open water equal the run without the module bit for bit; the frozen-in
    particle moves with the ice.  Mutant: the lock pass for every particle (no
    ``alpha == 0`` select: the blend, the lock's ``ok`` and its all-masked flag for water
    particles too) -> red (a water particle in open water held)."""
    nodes = np.asarray(_mesh().nodes_lon)
    west = nodes < 0.0
    u_ice = np.where(west, -0.10, np.nan if open_water == "nan" else 0.0)
    conc = np.where(west, 0.9, 0.0)
    rows = [(-1.2, 0.0, 0.0, 0.9), (0.6, 0.2, 0.0, 0.1), (0.05, -0.4, 0.0, 0.1),
            (1.3, 0.7, 0.0, 0.1)]
    seeds = _seeds(rows)
    for direction in (1, -1):
        on = _lock_case(tmp_path / f"on{direction}", direction=direction, u0=0.05,
                        seeds=seeds, ice={"u": u_ice, "conc": conc},
                        module={"lock": "frozen", "initial": "column"})
        off = _lock_case(tmp_path / f"off{direction}", direction=direction, u0=0.05,
                         seeds=seeds)
        _run(on)
        _run(off)
        a, b = _out(Path(on).parent / "out.nc"), _out(Path(off).parent / "out.nc")
        for name in ("lon", "lat", "vel_u", "vel_v"):
            _same_bits(a[name].values[1:], b[name].values[1:], f"{name} {direction}")
        np.testing.assert_array_equal(a["status"].values[1:], b["status"].values[1:])
        lon, _lat = _track(a)
        np.testing.assert_allclose(np.diff(lon[0]), direction * _deg(-0.10 * H), rtol=0,
                                   atol=TOL)


# ---------------------------------------------------------------------------
# 8. a velocity term is discarded for a locked particle
# ---------------------------------------------------------------------------

def test_windage_discarded_for_locked(tmp_path, mods):
    """``windage`` (``wind_factor 0.03``, wind 10 m/s east) beside the lock probe: the
    frozen-in particle's trajectory equals that of the run with the lock and without
    windage bit for bit; the free particle's equals that of the run with windage and
    without the lock.  Mutant: the lock applied before the terms (the term added to the ice
    velocity) -> red."""
    seeds = _seeds([(0.0, 0.0, 0.0, 0.9), (0.3, 0.4, 0.0, 0.1)])
    n_rec = 8

    def atmos(tmp):
        tmp.mkdir(parents=True, exist_ok=True)
        return _atmos(_wind(tmp / "wind.nc", np.arange(n_rec) * H, 10.0))

    windage = {"windage": {"stream": "atmos", "wind_factor": 0.03}}
    both = _lock_case(tmp_path / "both", u0=0.05, seeds=seeds, n_rec=n_rec,
                      module={"lock": "frozen", "initial": "column"},
                      streams=atmos(tmp_path / "both"), extra_modules=windage)
    lock = _lock_case(tmp_path / "lock", u0=0.05, seeds=seeds, n_rec=n_rec,
                      module={"lock": "frozen", "initial": "column"})
    wind = _lock_case(tmp_path / "wind", u0=0.05, seeds=seeds, n_rec=n_rec,
                      streams=atmos(tmp_path / "wind"), extra_modules=windage)
    for cfg in (both, lock, wind):
        _run(cfg)
    a, b, c = (_out(Path(cfg).parent / "out.nc") for cfg in (both, lock, wind))
    for name in ("lon", "lat", "vel_u", "vel_v"):
        _same_bits(a[name].values[0], b[name].values[0], f"locked {name}")
        _same_bits(a[name].values[1], c[name].values[1], f"free {name}")
    lon_w, _ = _track(c)
    lon_l, _ = _track(b)
    assert not np.array_equal(lon_w[1], lon_l[1])       # the wind does move a free particle


# ---------------------------------------------------------------------------
# 9. the lock driver of the preflight
# ---------------------------------------------------------------------------

LOCK_DRIVER = """\
# Generated by kelp.backends.numba.hook_drivers; do not edit.
import numpy as np
from numba import njit, prange
from kelp.backends.numba import ops_numba as _ops_numba
import tests._lock_probe as _m0
_ops_numba.register_physics_modules(("tests._lock_probe",))
_k0 = _m0.lock_frozen_kh

@njit(parallel=True, cache=True)
def drive(mask, status, reason, release_g, pid_offset, g, real_id, t, dt, time_dir, consts, alpha_out, kh_out):
    for i in prange(mask.shape[0]):
        alpha_out[i] = 0.0
        kh_out[i] = 0.0
        if mask[i]:
            pid = np.uint64(pid_offset) + np.uint64(i)
            a, k = _k0(status[i], reason[i])
            alpha_out[i] = np.float64(a)
            kh_out[i] = np.float64(k)
    return 0
"""


def test_lock_driver_rendered(tmp_path, mods):
    """A run whose only module kernel is the lock: ``kelp info`` prints the driver folder
    (the preflight has a lock driver), the run writes the driver file there, and its text
    is the template (a kernel with ``kh_scale``); ``check_preflighted`` refuses a run with a
    lock kernel and no lock driver, with or without a plan.  Mutants: ``plan.lock`` not
    rendered -> red (no folder line, no file); ``check_preflighted`` without the lock ->
    red."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.engine.preflight import _UNPREFLIGHTED, ColumnPlan, check_preflighted
    from tests import _lock_probe as lp

    cfg = _lock_case(tmp_path, module={"lock": "frozen", "kh": True})
    rc, out, _err = _info(cfg)
    assert rc == 0, out
    assert "Driver folder:" in out, out
    _run(cfg)
    files = [Path(f) for f in glob.glob(str(tmp_path / "kelp_generated" / "*.py"))]
    texts = [f.read_text() for f in files]
    assert any("_k0 = _m0.lock_frozen_kh" in t for t in texts), [f.name for f in files]

    kernel = bind_kernel(KernelSpec("velocity_lock", lp.lock_frozen_kh, ("status", "reason"),
                                    ("alpha", "kh_scale"), vel_lock_kind="state"), 171)
    assert hd.render_lock_driver((kernel,), hd.layout_of((kernel,), "velocity_lock")) \
        == LOCK_DRIVER

    spec = KernelSpec("velocity_lock", lp.lock_never, ("time_dir",), ("alpha",),
                      vel_lock_kind="state")
    plan = ColumnPlan(active=False, runs=False, kick=False, n_sub=1, dt_sub=H, curvature=None,
                      attributes={}, lines=(), init=None, column=None, constants={})
    module = SimpleNamespace(kernels=(spec,))
    for p in (plan, None):
        resolved = SimpleNamespace(modules=(module,), plan=p, primary_mask=None,
                                   stream_fields=())
        with pytest.raises(ValueError) as exc:
            check_preflighted(resolved, kick_runs=False)
        assert str(exc.value) == _UNPREFLIGHTED
    ok = SimpleNamespace(modules=(module,), primary_mask=None, stream_fields=(),
                         plan=dataclasses.replace(plan, lock=("src", "fp", None, ())))
    check_preflighted(ok, kick_runs=False)


# ---------------------------------------------------------------------------
# 10. the ocean w of a locked particle is 0 in 3-D
# ---------------------------------------------------------------------------

LEVELS = (0.0, 10.0, 25.0, 50.0, 100.0)


def _case3d(tmp, *, integrator, module, n_rec=12, seeds, uv_interp="barycentric",
            w_interp="barycentric", ice=None, depth=None, n_steps=10):
    """A 3-D z-level run on the equator patch (90 m deep unless ``depth`` gives the bed of
    each node, levels 0/10/25/50/100 m): ocean ``unod = 0.05``, ``vnod = 0`` (with
    ``uv_interp: leastsq`` element ``u = 0.05``, ``v = 0``), ``w = 1e-3`` m/s (NaN at the
    node nearest the origin), hourly; ``uv_interp`` and ``w_interp`` as given; the ice
    stream ``ice`` (the keywords of :func:`_ice_file`; default ``u = -0.10``,
    ``A = 0.9``); ``n_steps`` steps."""
    import yaml
    from tests._fesom2_synth import write_meshdiag
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh = _mesh()
    N = mesh.n_nodes
    depth = np.full(N, 90.0) if depth is None else np.asarray(depth, dtype=np.float64)
    levels = np.asarray(LEVELS)
    mp = write_meshdiag(tmp / "fesom.mesh.diag.nc", "ugrid",
                        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                                  np.asarray(mesh.elem_nodes)[:, :3].astype(np.int32) + 1),
                        zbar=-levels, zbar_n_bottom=-depth)
    K = levels.size
    secs = np.arange(n_rec) * H
    w = np.full((n_rec, K, N), 1e-3)
    origin = int(np.argmin(np.hypot(mesh.nodes_lon, mesh.nodes_lat)))
    w[:, :, origin] = np.nan
    if uv_interp == "leastsq":
        E = mesh.n_elements
        names = ("u", "v")
        uv = {"u": (("time", "nz1", "elem"), np.full((n_rec, K - 1, E), 0.05)),
              "v": (("time", "nz1", "elem"), np.zeros((n_rec, K - 1, E)))}
    else:
        names = ("unod", "vnod")
        uv = {"unod": (("time", "nz1", "nod2"), np.full((n_rec, K - 1, N), 0.05)),
              "vnod": (("time", "nz1", "nod2"), np.zeros((n_rec, K - 1, N)))}
    ds = xr.Dataset({**uv,
                     "w": (("time", "nz", "nod2"), w),
                     "ssh": (("time", "nod2"), np.zeros((n_rec, N)))},
                    coords={"time": ("time", secs, {"units": ORIGIN, "calendar": "standard"})})
    ds.to_netcdf(tmp / "uvw.nc")
    (tmp / "seeds.dat").write_text("".join(" ".join(f"{x:.9f}" for x in r) + "\n"
                                           for r in seeds))
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0, "var_u": names[0],
                    "var_v": names[1], "var_w": "w", "var_eta": "ssh"},
           "numerics": {"output_freq": 1, "dt": H, "integrator": integrator,
                        "uv_interp": uv_interp, "w_interp": w_interp,
                        "temporal_interp": True},
           "mesh": {"type": "fesom2", "meshpath": str(mp)},
           "data": {"ncinput": str(tmp / "uvw.nc"), "inicloud": str(tmp / "seeds.dat"),
                    "output_path": str(tmp / "out.nc"), "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    if module is not None:
        _ice_file(tmp / "ice.nc", secs, **(ice or {"u": -0.10, "conc": 0.9}))
        doc["data"]["aux_streams"] = _ice_stream(tmp / "ice.nc")
        doc["modules"] = {"lock_probe": dict(module)}
    cfg = tmp / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


@pytest.mark.parametrize("integrator,uv_interp,w_interp,family", [
    ("euler", "barycentric", "barycentric", "unfused"),
    ("rk4", "barycentric", "barycentric", "unfused"),
    ("rk2", "barycentric", "leastsq", "unfused"),
    ("rk2", "barycentric", "barycentric", "rk2_3d_bary_tinterp"),
    ("euler", "leastsq", "leastsq", "euler_3d")])
def test_locked_w_zero_3d(tmp_path, mods, integrator, uv_interp, w_interp, family):
    """3-D, ``w = 1e-3`` m/s everywhere and NaN at the node of the origin: the particle the
    probe locks (``pid = 0``, ``ALIVE`` at 20 m on the origin) keeps ``z = 20`` m over 10
    steps and moves with the ice (-0.10 m/s); a water particle away from the NaN node has
    the trajectory and depth of the run without the module, bit for bit (its depth moves
    with ``w``); on the unfused functions (Euler, RK2 with ``w_interp: leastsq``, RK4) and
    on the two fused 3-D twins.  The depth every stage hands to the velocity terms is 20 m
    for the locked particle (its ``w`` is 0 at every stage, also at a stage whose ``w``
    only moves the next stage's depth, as RK2's first).  Mutants: ``w_hold`` ignored (each
    unfused function, also on RK2's first stage alone), the fused twins' ``W`` not zeroed
    -> red (the locked particle's depth moves, at a stage or at the step end, or it is lost
    to the NaN)."""
    import kelp.engine.velocity_terms as vt
    stage_z = []
    real_stage = vt.VelocityTerms.stage

    def spy_stage(self, k, lon, lat, z, *a, **kwargs):
        stage_z.append((k, float(np.asarray(z)[0])))
        return real_stage(self, k, lon, lat, z, *a, **kwargs)

    mods.setattr(vt.VelocityTerms, "stage", spy_stage)
    seeds = ((0.0, 0.0, 20.0), (1.6, 0.9, 80.0))
    kw = {"integrator": integrator, "seeds": seeds, "uv_interp": uv_interp,
          "w_interp": w_interp}
    on = _case3d(tmp_path / "on", module={"lock": "first"}, **kw)
    off = _case3d(tmp_path / "off", module=None, **kw)
    log = _run(on)
    _run(off)
    assert _families(log) == [family], log
    n_stages = {"euler": 1, "rk2": 2, "rk4": 4}[integrator]
    assert sorted({k for k, _z in stage_z}) == list(range(n_stages)), stage_z
    assert all(zk == 20.0 for _k, zk in stage_z), stage_z
    a, b = _out(tmp_path / "on" / "out.nc"), _out(tmp_path / "off" / "out.nc")
    np.testing.assert_array_equal(a["status"].values[0], [ALIVE] * 10)
    np.testing.assert_array_equal(a["z"].values[0], [20.0] * 10)
    lon, _lat = _track(a)
    np.testing.assert_allclose(np.diff(lon[0]), _deg(-0.10 * H), rtol=0, atol=TOL)
    for name in ("lon", "lat", "z", "vel_u", "vel_v"):
        _same_bits(a[name].values[1], b[name].values[1], f"water {name}")
    assert np.all(np.diff(b["z"].values[1]) != 0.0)


# ---------------------------------------------------------------------------
# 11. the ice requirements are no active stream source
# ---------------------------------------------------------------------------

def test_conc_at_not_an_active_source(tmp_path, mods):
    """A module with the ``masked_uv`` requirement and a ``conc_at`` beside it on the same
    stream: the step's velocity terms carry no active source (the stream sampler of the
    terms is never called) and the generic driver runs for the lock alone.  Mutant: the
    ``evaluator is None`` filter of the active fields dropped -> red (the sampler called at
    every stage)."""
    import kelp.engine.velocity_terms as vt
    calls = []
    built = []
    real_sample = vt._sample_source
    real_init = vt.VelocityTerms.__post_init__

    def spy_sample(*a, **k):
        calls.append(1)
        return real_sample(*a, **k)

    def spy_init(self):
        built.append(self)
        real_init(self)

    mods.setattr(vt, "_sample_source", spy_sample)
    mods.setattr(vt.VelocityTerms, "__post_init__", spy_init)
    n_rec = 8
    cfg = _lock_case(tmp_path, n_rec=n_rec, module={"lock": "frozen", "initial": "frozen"},
                     ice={"u": -0.10, "conc": 0.9})
    ice = Path(cfg).parent / "ice.nc"
    with xr.open_dataset(ice) as ds:
        ds = ds.load()
    ds["h_ice"] = (("time", "nod2"), np.full(ds["a_ice"].shape, 1.5))
    ds.to_netcdf(Path(cfg).parent / "ice2.nc")
    _edit(cfg, lambda d: (d["data"]["aux_streams"]["ice"].update(
        path=str(Path(cfg).parent / "ice2.nc"),
        variables={"u": "u", "v": "v", "a_ice": "a_ice", "h_ice": "h_ice"}),
        d["modules"]["lock_probe"].update(thick_var="h_ice")))
    log = _run(cfg)
    assert "velocity terms: step 0: family rk4_2d_bary_tinterp" in log, log
    assert calls == []
    assert built and all(t.active == () and t.lock is not None for t in built)
    lon, _lat = _track(_out(tmp_path / "out.nc"))
    np.testing.assert_allclose(np.diff(lon[0]), _deg(-0.10 * H), rtol=0, atol=TOL)


# ---------------------------------------------------------------------------
# 12. the step-start reason of a run with a lock and no post_step
# ---------------------------------------------------------------------------

def test_reason_after_activation_for_lock_only(tmp_path, mods):
    """A module with the lock and the initial state ``(SURFACED, FROZEN_IN)`` and no
    ``post_step`` kernel: a particle released at step 2 is locked from its first step
    (moves with the ice from its release); one released at step 0 likewise.  Mutant: the
    step-start reason taken only with a ``post_step`` or ``post_resolve`` kernel -> red
    (``NameError``, or the reason of an earlier step: the particle unlocked)."""
    seeds = _seeds([(0.0, 0.0, 0.0, 0.0), (0.3, 0.0, 2 * H, 0.0)])
    cfg = _lock_case(tmp_path, u0=0.05, seeds=seeds, n_steps=6,
                     module={"lock": "frozen", "initial": "frozen"})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    lon, _lat = _track(ds)
    np.testing.assert_allclose(np.diff(lon[0]), _deg(-0.10 * H), rtol=0, atol=TOL)
    moved = np.diff(lon[1])[~np.isnan(np.diff(lon[1]))]
    assert moved.size >= 2
    np.testing.assert_allclose(moved[-2:], _deg(-0.10 * H), rtol=0, atol=TOL)


# ---------------------------------------------------------------------------
# 13. the hold against a failed stage and against an arrival outside the mesh
# ---------------------------------------------------------------------------

INTERP_FAILED = int(StatusReason.INTERPOLATION_FAILED)


def _one_step_lock(tmp, path, *, x0, ice):
    """RK4, one daily step from ``(x0, 0.1)`` with ``(SURFACED, FROZEN_IN)`` and the step's
    all-masked flag written (``lk_am``); ocean at rest; the ice stream ``ice``."""
    return _lock_case(tmp, path=path, integrator="rk4", n_rec=3, step=DAY, u0=0.0,
                      seeds=((x0, 0.1),), ice=ice, n_steps=1,
                      module={"lock": "frozen", "initial": "frozen", "post": True})


@pytest.mark.parametrize("path", ["fused", "unfused"])
def test_all_masked_then_failed_stage(tmp_path, mods, path):
    """Ice 0.5 m/s east, ``A = 0`` on the record of the step start and 0.9 on the next: the
    first RK4 stage (at the step start) has no valid ice node and contributes 0, the second
    (at the start position, half a day later) is valid, and the third, 0.5·86400·0.5 m =
    0.194 degrees east of the start at 2.9 degrees, lies outside the mesh (east edge at 3
    degrees).  The failed stage wins over the all-masked one: the particle is lost
    (``OUTSIDE``, ``INTERPOLATION_FAILED``) and the step's ``ice_all_masked`` is 0.
    Mutants: the hold without the failed-stage guard (fused ``_hold_block``, unfused
    ``_LockHooks.final``) -> red (held ``SURFACED`` at 2.9 degrees, ``lk_am = 1``)."""
    cfg = _one_step_lock(tmp_path, path, x0=2.9,
                         ice={"u": 0.5, "conc": lambda k: 0.0 if k == 0 else 0.9})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    assert int(ds["status"].values[0, -1]) == OUTSIDE, ds["status"].values
    assert int(ds["failure_reason"].values[0, -1]) == INTERP_FAILED, \
        ds["failure_reason"].values
    lk_am = ds["lk_am"].values[0]
    assert not np.any(lk_am[np.isfinite(lk_am)] == 1.0), lk_am


@pytest.mark.parametrize("path", ["fused", "unfused"])
def test_all_masked_hold_wins_over_arrival_outside(tmp_path, mods, path):
    """``A = 0`` on the nodes east of 2.5 degrees (every record) and 0.9 west of it; the ice
    velocity 0 on the record of the step start and ``2a`` on the next, ``a·86400 s`` = one
    degree.  From 2.4 degrees the RK4 stages are: stage 1 at 2.4 (``u = 0``), stage 2 at
    2.4 (``u = a``), stage 3 at 2.9 (no valid ice node: 0 and marked), stage 4 at 2.4
    (``u = 2a``); the weighted arrival, 2.4 + (2 + 2)/6 = 3.07 degrees, is outside the mesh.
    The hold wins over the arrival check: the particle stays at 2.4 degrees,
    ``(SURFACED, FROZEN_IN)``, and ``lk_am = 1``.  Mutant: the hold restoring the
    position only (status, reason, anchor and depth dropped) -> red (``OUTSIDE``)."""
    a = METERS_PER_DEG_LAT / DAY
    east = np.asarray(_mesh().nodes_lon) >= 2.5 - 1e-9
    cfg = _one_step_lock(tmp_path, path, x0=2.4,
                         ice={"u": lambda k: 0.0 if k == 0 else 2.0 * a,
                              "conc": np.where(east, 0.0, 0.9)})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    lon, lat = _track(ds)
    np.testing.assert_allclose(lon[0], 2.4, rtol=0, atol=1e-12)
    np.testing.assert_allclose(lat[0], 0.1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ds["status"].values[0], [SURFACED] * ds.sizes["time"])
    np.testing.assert_array_equal(ds["failure_reason"].values[0, -1], FROZEN_IN)
    assert float(ds["lk_am"].values[0, -1]) == 1.0, ds["lk_am"].values


#: the node of the shallow bed (10 m) in the 3-D hold case
SHALLOW = (0.5, 0.0)


@pytest.mark.parametrize("integrator,family", [("rk2", "rk2_3d_bary_tinterp"),
                                               ("rk4", "unfused")])
def test_all_masked_hold_3d(tmp_path, mods, integrator, family):
    """3-D, the probe locking ``pid = 0`` (``ALIVE`` at 20 m, 0.2 degrees east of the
    origin), ice 0.1 degrees per hour east, ``A = 0`` on the record of the step start and
    0.9 on the next: the first stage has no valid ice node, the later ones move the
    particle to about 0.3 degrees, whose anchor is the node with a 10 m bed, where the
    arrival depth is clamped to 10 m.  The held particle keeps 0.2 degrees, 20 m, ``ALIVE``;
    the same run with ``A = 0.9`` on both records moves to the shallow node and to 10 m
    (the case discriminates).  Mutant: the hold restoring the position only (depth, status,
    reason and anchor dropped) -> red (fused: 10 m)."""
    mesh = _mesh()
    lon_n, lat_n = np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat)
    shallow = int(np.argmin(np.hypot(lon_n - SHALLOW[0], lat_n - SHALLOW[1])))
    depth = np.full(mesh.n_nodes, 90.0)
    depth[shallow] = 10.0
    u = 0.1 * METERS_PER_DEG_LAT / H
    kw = {"integrator": integrator, "module": {"lock": "first"}, "seeds": ((0.2, 0.1, 20.0),),
          "depth": depth, "n_steps": 1}
    held = _case3d(tmp_path / "held", ice={"u": u, "conc": lambda k: 0.0 if k == 0 else 0.9},
                   **kw)
    moved = _case3d(tmp_path / "moved", ice={"u": u, "conc": 0.9}, **kw)
    log = _run(held)
    _run(moved)
    assert _families(log) == [family], log
    a, b = _out(tmp_path / "held" / "out.nc"), _out(tmp_path / "moved" / "out.nc")
    np.testing.assert_allclose(a["lon"].values[0], 0.2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["lat"].values[0], 0.1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a["z"].values[0], 20.0)
    np.testing.assert_array_equal(a["status"].values[0], ALIVE)
    assert float(b["lon"].values[0, -1]) > 0.28, b["lon"].values
    assert float(b["z"].values[0, -1]) == 10.0, b["z"].values


# ---------------------------------------------------------------------------
# 14. a lock's time_dir must be the step's
# ---------------------------------------------------------------------------

def test_generic_step_lock_time_dir(monkeypatch):
    """``generic_step`` called directly with a ``LockTerms`` of ``time_dir = -1`` and a step
    of ``time_dir = +1`` (and the reverse) is refused naming both; with matching directions
    it goes on to the step.  Red on the source before the check: the lock's direction was
    ignored (the step ran)."""
    from kelp.backends.numba import rk_driver as rk
    from kelp.numerics.ice_drift import IceStreamRecords, LockTerms
    ran = []
    monkeypatch.setattr(rk, "_unfused", lambda *a, **k: ran.append(a[5]) or "stepped")
    rec = IceStreamRecords(times=np.array([0.0, H]), u=np.zeros((2, 3)), v=np.zeros((2, 3)),
                           conc=np.full((2, 3), 0.9), thick=None, thick_is_volume=False,
                           scale=1.0, floor=0.15, band=1e-6)
    state = SimpleNamespace(n_particles=2)
    for lock_dir, step_dir in ((-1.0, 1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0)):
        lock = LockTerms(alpha=np.ones(2), kh_scale=None, records=rec,
                         all_masked=np.zeros(2, dtype=np.uint8), time_dir=lock_dir)
        terms = SimpleNamespace(c=(0.0,), lock=lock, t_start=0.0, stage=None)
        if lock_dir != step_dir:
            with pytest.raises(ValueError) as exc:
                rk.generic_step("unfused", state, None, None, H, step_dir, 0, terms)
            assert str(exc.value) == (f"the velocity lock's time_dir {lock_dir:+g} is not the "
                                      f"step's time_dir {step_dir:+g}")
        else:
            assert rk.generic_step("unfused", state, None, None, H, step_dir, 0,
                                   terms) == "stepped"
    assert ran == [1.0, -1.0]


# ---------------------------------------------------------------------------
# 15. the lock on a non-autonomous ice field: the stage times
# ---------------------------------------------------------------------------

#: the RK weight of the stages at the half step, per integrator
HALF_WEIGHT = {"euler": 0.0, "rk2": 1.0, "rk4": 4.0 / 6.0}


@pytest.mark.parametrize("path", ["fused", "unfused"])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_lock_stage_times_non_autonomous(tmp_path, mods, integrator, path):
    """Ice records every half hour, ``u = 0.2`` m/s on the record half an hour after the
    first ocean record and half an hour before the last (3 h), 0 on every other: one step
    forward from 0 h and one backward from 3 h each sample 0 at the step start and the step
    end and 0.2 at the half step, so a locked particle moves ``time_dir·0.2·dt·w`` with
    ``w`` = 0 (Euler), 1 (RK2), 4/6 (RK4).  Mutants: the stage time at the step start -> red
    (RK2, RK4: 0); the stage time without ``time_dir`` -> red backward (the half step past
    the start, 0 there)."""
    for direction in (1, -1):
        tmp = tmp_path / f"d{direction}"
        cfg = _lock_case(tmp, path=path, integrator=integrator, direction=direction, n_rec=4,
                         u0=0.05, n_steps=1, module={"lock": "frozen", "initial": "frozen"})
        _ice_file(tmp / "ice.nc", np.arange(7) * (H / 2),
                  u=lambda k: 0.2 if k in (1, 5) else 0.0)
        _run(cfg)
        lon, _lat = _track(_out(tmp / "out.nc"))
        np.testing.assert_allclose(lon[0, -1] - lon[0, 0],
                                   direction * _deg(0.2 * H * HALF_WEIGHT[integrator]),
                                   rtol=0, atol=TOL)


# ---------------------------------------------------------------------------
# 16. the lock driver with a property and a constant
# ---------------------------------------------------------------------------

def test_lock_driver_property_and_constant(tmp_path):
    """A lock kernel reading the property ``lk_x`` and the constant ``const.cap``
    (``alpha = 1`` where ``lk_x > cap``): the layout has one particle array and one
    constant, and the driver gives the kernel's value per particle of the mask, 0.0 outside
    it, for two values of the constant.  Mutants: the constants not handed to the driver
    (zeros) -> red; the property arrays not handed (zeros) -> red."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    from tests import _lock_probe as lp

    kernel = bind_kernel(KernelSpec("velocity_lock", lp.lock_above, ("lk_x", "const.cap"),
                                    ("alpha",), vel_lock_kind="state"), 171)
    layout = hd.layout_of((kernel,), "velocity_lock")
    assert tuple(layout.particle) == ("lk_x",)
    assert tuple(layout.constants) == (hd.constant_key(171, "cap"),)
    driver = hd.LockDriver((kernel,), layout, folder=tmp_path / "gen")
    assert driver.particle == ("lk_x",) and not driver.writes_kh
    n = 4
    mask = np.array([True, True, True, False])
    lk_x = np.array([0.1, 0.5, 0.9, 0.9])
    kw = dict(t=0.0, g=0, dt=H, time_dir=1.0, status=np.full(n, SURFACED, dtype=np.int8),
              reason=np.full(n, FROZEN_IN, dtype=np.int8), pid_offset=0,
              release_g=np.zeros(n, dtype=np.uint64), real_id=0, particle={"lk_x": lk_x})
    for cap, want in ((0.4, [0.0, 1.0, 1.0, 0.0]), (0.7, [0.0, 0.0, 1.0, 0.0])):
        alpha, kh = driver(mask, consts=np.array([cap]), **kw)
        assert kh is None
        _same_bits(alpha, want, f"alpha cap {cap}")
