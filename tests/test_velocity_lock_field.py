"""The velocity lock of kind ``field``: a blending factor from the ice field at every stage.

A ``velocity_lock`` kernel with ``vel_lock_kind="field"`` runs at every integrator stage for
the particles whose step-start status is one of its ``KernelSpec.statuses``.  At the stage
position ``x_k`` and the stage time ``t_k`` the core samples, with one containment, the
masked ice velocity ``U_lk`` (nodes with a concentration at or above the floor, renormalised)
and the concentration ``A_k`` (nodes with a finite concentration, renormalised); the kernel
returns ``alpha_k`` in ``[0, 1]`` and the stage velocity is

    U_k                                   alpha_k = 0 (the ocean and its terms, bit for bit)
    (1 - alpha_k)·U_k + alpha_k·U_lk      0 < alpha_k < 1 (both samples must exist)
    U_lk                                  alpha_k = 1 (whatever the ocean and its terms do)

``alpha_k`` is 0 where no lock velocity exists.  The test module is
``tests/_field_lock_probe.py`` (id 172): the ramp ``alpha = clip((A - 0.3)/0.5, 0, 1)`` of
surface oil in ice (free drift below 30 % ice, with the ice above 80 %).

The runs use the equator patch and the ice stream of ``tests/test_velocity_lock.py`` (nodes
every 0.5 degrees, synthetic files in ``tmp_path``); the expected displacements are Runge-Kutta
sums written out here (111 120 m per degree on the equator), never a value of the package.
Each test names the change of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import glob
import hashlib
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.api import KernelSpec, ParticleStatus, StatusReason
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.engine import registry
from tests import _field_lock_probe as fp
from tests._field_lock_probe import FieldLockProbe
from tests._lock_probe import LockProbe
from tests.test_velocity_add import (H, _atmos, _case, _edit, _info, _mesh, _out, _run, _track,
                                     _wind)
from tests.test_velocity_lock import (_case3d, _families, _ice_file, _ice_stream,
                                      _lock_case, _same_bits)

SURFACED = int(ParticleStatus.SURFACED)
ALIVE = int(ParticleStatus.ALIVE)
OUTSIDE = int(ParticleStatus.OUTSIDE)
SURFACE_HIT = int(StatusReason.SURFACE_HIT)
INTERPOLATION_FAILED = int(StatusReason.INTERPOLATION_FAILED)
C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
ALPHA_TEXT = ("modules.field_lock_probe: kernel {fn} returned alpha {value} for particle {pid} "
              "at step {g}, stage {k}; valid: a value in [0, 1] for vel_lock_kind field")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def mods(monkeypatch):
    """A registry holding the two lock probes (the built-in modules stay)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(FieldLockProbe)
    registry.register_module(LockProbe)
    return monkeypatch


# ---------------------------------------------------------------------------
# helpers: a run
# ---------------------------------------------------------------------------

#: the paths of a 2-D run: a fused twin, and the unfused functions on the same node velocities
#: (the element tracked across edges has no fused twin)
PATHS = {"fused": {}, "walk": {"elem_search": "walk"}}


def _field_case(tmp, *, path="fused", integrator="rk4", direction=1, n_rec=8, step=H, u0=0.1,
                v0=0.0, seeds=((0.0, 0.0),), ice=None, module=None, n_steps=4, streams=None,
                extra_modules=None, numerics=None):
    """A run of the equator patch (node velocities, barycentric) with the field-lock probe
    ``module`` on the ice stream ``ice`` (the keywords of ``_ice_file``)."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    module = dict(module or {})
    streams = dict(streams or {})
    if module.get("mode") != "none":
        streams.update(_ice_stream(_ice_file(tmp / "ice.nc", np.arange(n_rec) * step,
                                             **(ice or {"u": 0.3}))))
    return _case(tmp, n_rec=n_rec, step=step, u0=u0, v0=v0, layout="node", seeds=seeds,
                 numerics={"integrator": integrator, **PATHS[path], **(numerics or {})},
                 mode={"time_dir": float(direction)},
                 time={"start_time_idx": 0 if direction > 0 else n_rec - 1, "n_steps": n_steps},
                 modules={"field_lock_probe": module, **(extra_modules or {})},
                 streams=streams or None)


def _seeds7(rows):
    """Seed rows ``(lon, lat, column 7)``: the 2-D seven-column form."""
    return tuple((lon, lat, 0.0, 0.0, 1.0, 0.0, c7) for lon, lat, c7 in rows)


def _ramp(conc):
    """The probe's rule, written again for the hand computations."""
    return min(max((conc - 0.3) / 0.5, 0.0), 1.0)


def _hand_rk4(x0, t0, conc_at, *, td=1.0, u_w=0.1, u_i=0.3, dt=H):
    """The end longitude of one RK4 step on the equator from ``x0`` (degrees) at ``t0``:
    ``conc_at(x, t)`` the concentration, ``u_w`` and ``u_i`` the water and the ice (m/s)."""
    def vel(x, t):
        k = _ramp(conc_at(x, t))
        return td * ((1.0 - k) * u_w + k * u_i)

    f = dt / METERS_PER_DEG_LAT
    v1 = vel(x0, t0)
    v2 = vel(x0 + 0.5 * f * v1, t0 + td * 0.5 * dt)
    v3 = vel(x0 + 0.5 * f * v2, t0 + td * 0.5 * dt)
    v4 = vel(x0 + f * v3, t0 + td * dt)
    return x0 + f * (v1 + 2.0 * v2 + 2.0 * v3 + v4) / 6.0


def _slope(x):
    """``A = 0.3 + (x - 0)`` per degree east in the cell 0 to 0.5 degrees: from 0.3 at its
    west edge to 0.8 at its east edge (node values, clipped to ``[0, 1]`` elsewhere)."""
    return np.clip(0.3 + x, 0.0, 1.0)


# ---------------------------------------------------------------------------
# helpers: the lock without a run
# ---------------------------------------------------------------------------

def _plan_of(spec):
    """A plan with the rendered field driver of ``spec`` only."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.fingerprint import fingerprint_from_walk, walk_for_driver
    kernel = bind_kernel(spec, fp.MODULE_ID)
    layout = hd.layout_of((kernel,), "velocity_lock")
    source = hd.render_field_lock_driver((kernel,), layout)
    walked = walk_for_driver([spec.function], hd.TEMPLATE_ROOTS["field_lock"])
    return SimpleNamespace(lock=(source, fingerprint_from_walk(source, walked), layout,
                                 (kernel,)))


def _field_lock(folder, spec, **constants):
    """The ``FieldLock`` of ``spec`` with the values of its run constants."""
    from kelp.engine.column import FieldLock
    plan = _plan_of(spec)
    names = [key.split(":", 1)[1] for key in plan.lock[2].constants]
    return FieldLock(plan, folder, constants=np.array([float(constants[n]) for n in names]),
                     module_name="field_lock_probe", statuses=spec.statuses)


def _records(mesh, u, conc, v=0.0, times=(0.0, 1e6)):
    """Ice records on ``mesh`` (numbers or node arrays, the same on every record)."""
    from kelp.numerics.ice_drift import IceStreamRecords

    def rows(a):
        return np.tile(np.broadcast_to(np.asarray(a, dtype=np.float64), (mesh.n_nodes,)),
                       (len(times), 1))
    return IceStreamRecords(times=np.asarray(times, dtype=np.float64), u=rows(u), v=rows(v),
                            conc=rows(conc), thick=None, thick_is_volume=False, scale=1.0,
                            floor=0.01, band=1e-6)


def _terms(lock, mesh, records, state, status0, *, integrator="rk4", td=1.0, pid_offset=0,
           properties=(), adds=()):
    """``VelocityTerms`` with the field lock on the step from 0 s."""
    from kelp.engine.velocity_terms import VelocityTerms
    from kelp.numerics.ice_drift import FieldLockTerms, LockTerms
    P = state.n_particles
    status0 = np.asarray(status0)
    codes = [int(ParticleStatus[s]) for s in lock.statuses]
    field = FieldLockTerms(
        lock=lock, mesh=mesh, records=records,
        in_statuses=np.isin(status0, codes).astype(np.uint8),
        status=status0.astype(np.float64), reason=np.full(P, float(SURFACE_HIT)),
        properties=tuple(properties), release_g=np.zeros(P, dtype=np.uint64),
        pid_offset=pid_offset, real_id=0, g=0, t_start=0.0, c=C[integrator])
    return VelocityTerms(
        adds=adds, t_start=0.0, c=C[integrator], status=status0.astype(np.float64),
        lock=LockTerms(alpha=np.zeros(P), kh_scale=None, records=records,
                       all_masked=np.zeros(P, dtype=np.uint8), time_dir=td, field=field))


# ---------------------------------------------------------------------------
# 1. the rule, row by row
# ---------------------------------------------------------------------------

CONC = np.array([0.0, 0.3, np.nan, 0.25, 0.8, 0.8, 0.55, 0.55, 0.2, 0.6, np.nan])
ROW_STATUS = np.array([SURFACED] * 5 + [ALIVE, SURFACED, ALIVE, SURFACED, SURFACED, ALIVE])
ICE_U = np.array([0.2] * 8 + [np.nan, np.nan, 0.2])
WANT = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("mode", ["ramp", "conc"])
def test_field_lock_rule_rows(tmp_path, monkeypatch, mode):
    """Eleven rows of concentration, status and ice velocity.  Through ``FieldLock.stage``
    (``lock_uv_ok`` from the ice velocity): ``alpha`` is 1 at 0.8, 0.5 at 0.55, and exactly
    +0.0 at or below 0.3, without a concentration, for an ``ALIVE`` particle, and at 0.6
    without an ice velocity, also when the kernel does not look at ``lock_uv_ok`` (``conc``).
    Then through ``stage_field_lock`` on a mesh, each row in a cell of its own: the ``ALIVE``
    rows are not evaluated.

    Red before the feature: no ``render_field_lock_driver``.  Mutants: the core's ``alpha =
    0`` without a lock velocity dropped -> row 10 of ``conc`` red; the statuses ignored ->
    rows 6 and 8 red."""
    from kelp.engine.velocity_terms import stage_field_lock
    from kelp.numerics import ice_drift
    n = CONC.size
    lock = _field_lock(tmp_path / "gen", fp.lock_spec(mode))
    sel = ROW_STATUS == SURFACED
    alpha = lock.stage(
        sel, 2, 5400.0, 0.5, dt=H, time_dir=1.0, g=0, status=ROW_STATUS.astype(np.float64),
        reason=np.zeros(n), lon=np.zeros(n), lat=np.zeros(n), z=np.zeros(n),
        lock_conc=np.where(np.isfinite(CONC), CONC, 0.0),
        lock_conc_ok=np.isfinite(CONC).astype(np.float64),
        lock_uv_ok=np.isfinite(ICE_U).astype(np.float64), pid_offset=0,
        release_g=np.zeros(n, dtype=np.uint64), real_id=0)
    np.testing.assert_allclose(alpha, WANT, rtol=0, atol=1e-15)
    zero = WANT == 0.0
    _same_bits(alpha[zero], np.zeros(zero.sum()), "alpha of the zero rows")

    # each row in a cell of its own: no node shared between two of them
    mesh = _mesh()
    conc, u = np.full(mesh.n_nodes, np.nan), np.full(mesh.n_nodes, np.nan)
    west, south = np.array([(-3.0 + (i % 6), -2.0 + (i // 6)) for i in range(n)]).T
    for i in range(n):
        cell = ((np.abs(mesh.nodes_lon - west[i] - 0.25) < 0.3)
                & (np.abs(mesh.nodes_lat - south[i] - 0.25) < 0.3))
        assert cell.sum() == 4
        conc[cell], u[cell] = CONC[i], ICE_U[i]
    seen = []
    real = ice_drift._stream_masked_stage

    def spy(*args):
        out = real(*args)
        seen.append(np.asarray(out[0]).copy())
        return out

    monkeypatch.setattr(ice_drift, "_stream_masked_stage", spy)
    state = SimpleNamespace(n_particles=n)
    terms = _terms(lock, mesh, _records(mesh, u, conc), state, ROW_STATUS).lock.field
    alpha, U_lk, _V, ok_lock = stage_field_lock(terms, 0, west + 0.2, south + 0.1, np.zeros(n),
                                                np.ones(n, dtype=bool), H, 1.0)
    np.testing.assert_array_equal(seen, [sel])
    np.testing.assert_allclose(alpha, WANT, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(ok_lock, sel)
    np.testing.assert_allclose(U_lk, np.where(sel & np.isfinite(ICE_U) & (CONC >= 0.01),
                                              0.2, 0.0), rtol=0, atol=1e-15)


def test_field_driver_inputs(tmp_path):
    """Every input the call names reaches the kernel: a kernel that returns 1 when its
    input number ``code`` has the value given here, for each of the eighteen, and 0.0 for the
    particles outside the mask.  Red before the feature: no ``FieldLockDriver``.  Mutant: two
    scalars or two arrays of the call exchanged -> red."""
    from kelp import api
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    names = api.HOOK_INPUTS["velocity_lock"][:18]
    # the thickness pair is an array pair of the layout (tests/test_step_inputs.py)
    assert api.HOOK_INPUTS["velocity_lock"][18:] == ("lock_thick", "lock_thick_ok")
    kernel = bind_kernel(KernelSpec("velocity_lock", fp.field_all, (*names, "const.code"),
                                    ("alpha",), vel_lock_kind="field"), fp.MODULE_ID)
    layout = hd.layout_of((kernel,), "velocity_lock")
    assert layout.particle == ()
    driver = hd.FieldLockDriver((kernel,), layout, folder=tmp_path / "gen")
    n = 4
    mask = np.array([False, False, True, False])

    def row(x):
        return np.where(mask, x, -1.0)

    for code in range(18):
        alpha = driver(mask, t=5400.0, stage=2, c_stage=0.5, dt=3600.0, time_dir=-1.0, g=7,
                       status=row(6.0), reason=row(3.0), lon=row(11.0), lat=row(12.0),
                       z=row(13.0), lock_conc=row(0.75), lock_conc_ok=row(1.0),
                       lock_uv_ok=row(1.0), pid_offset=1000,
                       release_g=np.array([0, 0, 4, 0], dtype=np.uint64), real_id=9,
                       consts=np.array([float(code)]))
        _same_bits(alpha, [0.0, 0.0, 1.0, 0.0], names[code])


def test_stage_forwards_inputs(tmp_path):
    """Stage 1 of a backward RK4 step from 7200 s: ``stage_field_lock`` hands the lock the
    particles in its statuses, the stage number, the stage time 5400 s (not the step start),
    ``c = 0.5`` and the stage position, depth and step values, all different from each other.
    Mutants: ``c_stage`` 0, the step start as ``t``, ``lon`` and ``lat`` exchanged, ``z``
    zeroed -> red."""
    from kelp.engine.velocity_terms import stage_field_lock
    mesh = _mesh()
    calls = []

    class Spy:
        statuses = ("SURFACED",)

        def stage(self, sel, k, t, c_stage, **kw):
            calls.append((np.asarray(sel).copy(), k, t, c_stage, kw))
            return np.zeros(2)

    terms = _terms(Spy(), mesh, _records(mesh, 0.3, 0.9), SimpleNamespace(n_particles=2),
                   [SURFACED, ALIVE], td=-1.0, pid_offset=1000,
                   properties=(np.array([0.25, 0.75]),)).lock.field
    terms = dataclasses.replace(terms, t_start=7200.0, g=7, real_id=9,
                                release_g=np.array([4, 5], dtype=np.uint64))
    lon, lat, z = np.array([0.2, -0.7]), np.array([0.4, -0.3]), np.array([12.5, 3.0])
    stage_field_lock(terms, 1, lon, lat, z, np.ones(2, dtype=bool), H, -1.0)
    ((sel, k, t, c_stage, kw),) = calls
    np.testing.assert_array_equal(sel, [True, False])
    assert (k, t, c_stage) == (1, 5400.0, 0.5)
    for name, want in (("lon", lon), ("lat", lat), ("z", z), ("status", [SURFACED, ALIVE]),
                       ("reason", [SURFACE_HIT, SURFACE_HIT]), ("release_g", [4, 5])):
        np.testing.assert_array_equal(kw[name], want, err_msg=name)
    np.testing.assert_array_equal(kw["properties"], [[0.25, 0.75]])
    assert (kw["dt"], kw["time_dir"], kw["g"], kw["pid_offset"], kw["real_id"]) == (
        H, -1.0, 7, 1000, 9)


# ---------------------------------------------------------------------------
# 2. a stencil with an open-water node
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("td", [1.0, -1.0])
def test_stencil_masked_sample(tmp_path, td):
    """A triangle with two ice nodes (``A = 0.8``, ``u = 0.2``) and an open-water node (``A =
    0``, ``u`` NaN) at the weights (0.4, 0.3, 0.3): the ice velocity is 0.2 (times
    ``time_dir``), the concentration 0.56, ``alpha = 0.52``; the plain weighted velocity is
    NaN.  Red before the feature: no ``stage_field_lock``.  Mutants: the concentration over
    the ice nodes only -> red (0.8, ``alpha = 1``); ``U_lk`` without ``time_dir`` -> red
    backward."""
    from kelp.engine.velocity_terms import stage_field_lock
    mesh = _mesh()
    weights = np.array([0.4, 0.3, 0.3])
    nodes = np.asarray(mesh.elem_nodes)[7, :3]
    conc, u = np.full(mesh.n_nodes, np.nan), np.full(mesh.n_nodes, np.nan)
    conc[nodes], u[nodes] = [0.8, 0.8, 0.0], [0.2, 0.2, np.nan]
    assert np.isnan(weights @ u[nodes])
    lon = np.array([weights @ mesh.nodes_lon[nodes]])
    lat = np.array([weights @ mesh.nodes_lat[nodes]])
    seen = {}

    class Lock:
        statuses = ("SURFACED",)
        real = _field_lock(tmp_path / "gen", fp.lock_spec("ramp"))

        def stage(self, *args, **kw):
            seen.update(kw)
            return self.real.stage(*args, **kw)

    terms = _terms(Lock(), mesh, _records(mesh, u, conc), SimpleNamespace(n_particles=1),
                   [SURFACED], td=td).lock.field
    alpha, U_lk, _V, ok_lock = stage_field_lock(terms, 0, lon, lat, np.zeros(1),
                                                np.ones(1, dtype=np.uint8), H, td)
    assert U_lk[0] == pytest.approx(td * 0.2, abs=1e-12)
    assert seen["lock_conc"][0] == pytest.approx(0.56, abs=1e-12)
    assert alpha[0] == pytest.approx(0.52, abs=1e-12)
    assert ok_lock[0] == 1


# ---------------------------------------------------------------------------
# 3. alpha = 0 everywhere: the run without the lock, bit for bit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["fused", "walk"])
@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_open_water_identity(tmp_path, mods, integrator, path):
    """At most 25 % ice everywhere, with and without an ice velocity, and slicks: the run
    with the ramp equals the run whose module only makes the slicks, bit for bit, forward and
    backward.  The ocean ``v`` is zero, so a backward stage velocity is a signed zero.

    Red before the feature: the kernel is refused.  Mutant: the blend formed for ``alpha = 0``
    too (``1·U + 0·U_lk``) -> red (the signed zero of ``v`` lost beside the southward ice)."""
    def flow(k, lon, lat):
        return 0.05 + 0.02 * np.sin(lon) * np.cos(lat) + 0.001 * k

    lon_n = np.asarray(_mesh().nodes_lon)
    ice = {"u": np.where(lon_n > 1.0, np.nan, 0.2), "v": -0.05,
           "conc": 0.25 * (np.asarray(_mesh().nodes_lat) < 0.4)}
    seeds = ((0.1, 0.2), (-0.7, -0.3), (1.2, 0.6))
    for direction in (1, -1):
        kw = dict(path=path, integrator=integrator, direction=direction, u0=flow, seeds=seeds)
        on = _field_case(tmp_path / f"on{direction}", ice=ice, module={"mode": "ramp"}, **kw)
        off = _field_case(tmp_path / f"off{direction}", module={"mode": "none"}, **kw)
        _run(on)
        _run(off)
        a, b = _out(Path(on).parent / "out.nc"), _out(Path(off).parent / "out.nc")
        np.testing.assert_array_equal(a["status"].values, SURFACED)
        for name in ("lon", "lat", "vel_u", "vel_v"):
            _same_bits(a[name].values, b[name].values, f"{name} direction {direction}")
        np.testing.assert_array_equal(b["status"].values, SURFACED)


# ---------------------------------------------------------------------------
# 4. alpha at every stage
# ---------------------------------------------------------------------------

def test_rk4_per_stage_blend(tmp_path, mods):
    """Water 0.1 m/s, ice 0.3 m/s east; the concentration grows eastward (0.3 to 0.8 over the
    cell) and by 0.1 to the second record.  One RK4 step equals the hand combination of the
    four stage velocities, each blended with the concentration at its own position and time.

    Red before the feature: the kernel is refused.  Mutants: the concentration of the step
    start for every stage -> red (differs by more than 1e-6 degrees, checked here); ``t_k``
    at the step start -> red; the select without the middle branch -> red."""
    lon_n = np.asarray(_mesh().nodes_lon)
    cfg = _field_case(tmp_path, n_steps=1, n_rec=3, seeds=((0.2, 0.0),),
                      ice={"u": 0.3, "conc": lambda k: _slope(lon_n) + (0.1 if k else 0.0)
                           * (lon_n <= 0.5)})
    log = _run(cfg)
    assert _families(log) == ["rk4_2d_bary_tinterp"], log
    lon, lat = _track(_out(tmp_path / "out.nc"))
    want = _hand_rk4(0.2, 0.0, lambda x, t: 0.3 + x + 0.1 * t / H)
    frozen = _hand_rk4(0.2, 0.0, lambda x, t: 0.5)
    assert abs(want - frozen) > 1e-6
    np.testing.assert_allclose(lon[0], [0.2, want], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(lat[0], 0.0)


# ---------------------------------------------------------------------------
# 5. alpha outside [0, 1]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module,value,g,k", [
    ({"mode": "const", "a": 1.5}, "1.5", 0, 0), ({"mode": "const", "a": -0.25}, "-0.25", 0, 0),
    ({"mode": "nan"}, "nan", 0, 0), ({"mode": "late", "a": 1.5}, "1.5", 2, 0),
    ({"mode": "stage2", "a": 1.5}, "1.5", 0, 2)])
def test_alpha_checked(tmp_path, mods, module, value, g, k):
    """A kernel returning 1.5, -0.25 or NaN stops the run, naming the first particle, the
    step and the stage; the particle by its global number (``data.particle_offset``).

    Red before the feature: the kernel is refused.  Mutants: the check dropped -> red; the
    check written as ``alpha < 0 or alpha > 1`` -> red for NaN; the step's ``g`` not handed on
    -> red (``late``); the stage written as 0 -> red (``stage2``)."""
    cfg = _field_case(tmp_path, seeds=((0.0, 0.0), (0.1, 0.0)), module=module)
    _edit(cfg, lambda doc: doc["data"].update(particle_offset=40))
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    fn = f"field_{module['mode']}"
    assert str(exc.value) == ALPHA_TEXT.format(fn=fn, value=value, pid=40, g=g, k=k)


# ---------------------------------------------------------------------------
# 6. refusals at resolution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module,message", [
    ({"mode": "kh"},
     "modules.field_lock_probe: kernel field_kh: a velocity lock of kind field has no kh_scale "
     "output in this version of KELP; a kh_scale that changes with position needs a drift term "
     "(Kh times its gradient) that KELP does not have; valid: no kh_scale output (horizontal "
     "diffusion unchanged), or vel_lock_kind state"),
    ({"mode": "state"},
     "modules.field_lock_probe: kernel state_conc: input lock_conc is read only by a velocity "
     "lock of kind field; valid: t, g, dt, time_dir, status, reason, pid, release_g, real_id, "
     "module_id, the module's properties and constants"),
    ({"mode": "ramp", "statuses": ["BEACHED"]},
     "modules.field_lock_probe: kernel field_ramp: statuses ('BEACHED',); valid: a non-empty "
     "set of ALIVE, SURFACED for vel_lock_kind field")], ids=["kh", "state", "statuses"])
def test_field_kh_refused(tmp_path, mods, module, message):
    """A field lock with a ``kh_scale`` output, a state lock that reads a stage input and a
    field lock for ``BEACHED`` particles are refused before any output.  Red before the
    feature: other messages (the kind arrives later; an unknown input)."""
    cfg = _field_case(tmp_path, module=module)
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value) == message
    assert not (tmp_path / "out.nc").exists()


# ---------------------------------------------------------------------------
# 7. runs without a field lock
# ---------------------------------------------------------------------------

#: of the source before the field lock: the SHA-256 of the rendered text of the state-lock
#: driver and of a velocity_add driver, and the end longitudes of two runs (degrees)
LOCK_SHA = "25be8ff0db1a59dba05a2720de15959dd6e2684cbca9379a44bc196991152fd2"
ADD_SHA = "d6ca7337d502490c335e17d5bf6597ccb2e92f87dd6722b0b32aefec8dfa69ff"
LOCK_LON = (-0.0032397408207316403, -0.0064794816414632805, -0.00971922246219492,
            -0.012958963282926561)
ADD_LON = (0.002267818574523517, 0.004535637149047034, 0.006803455723570551,
           0.009071274298094067)


def test_no_field_lock_no_change(tmp_path, mods):
    """A run with a state lock and one with a ``velocity_add`` term keep their driver texts and
    their trajectories (constants recorded on the source before the field lock), and no part
    of the field lock is reached.  Mutants: ``make_field_lock`` built for a state kernel ->
    red; the state kernel rendered by the field template -> red."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.engine import column, velocity_terms
    from kelp.numerics import ice_drift
    from tests._stage_probe import StageProbe

    def never(*_a, **_k):
        raise AssertionError("the field lock was reached")

    for owner, name in ((velocity_terms, "stage_field_lock"), (column, "FieldLock"),
                        (ice_drift, "_field_lock_select"), (ice_drift, "_stream_masked_stage"),
                        (hd, "render_field_lock_driver")):
        mods.setattr(owner, name, never)
    registry.register_module(StageProbe)
    lock = _lock_case(tmp_path / "lock", module={"lock": "frozen", "initial": "frozen"})
    add = _case(tmp_path / "add", modules={"stage_probe": {"const_u": 0.02}}, u0=0.05)
    got = {}
    for name, cfg, kernel in (("lock", lock, "_m0.lock_frozen\n"), ("add", add, ".add_const\n")):
        _run(cfg)
        texts = [Path(f).read_text()
                 for f in glob.glob(str(tmp_path / "kelp_generated" / "*.py"))]
        (text,) = [t for t in texts if kernel in t]
        got[name] = (hashlib.sha256(text.encode()).hexdigest(),
                     _out(tmp_path / name / "out.nc")["lon"].values[0])
    assert (got["lock"][0], got["add"][0]) == (LOCK_SHA, ADD_SHA)
    np.testing.assert_allclose(got["lock"][1], LOCK_LON, rtol=0, atol=1e-13)
    np.testing.assert_allclose(got["add"][1], ADD_LON, rtol=0, atol=1e-13)


# ---------------------------------------------------------------------------
# 8. the fused twins and the unfused functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", [1, -1])
def test_unfused_and_fused_agree(tmp_path, mods, direction):
    """RK4 on varying water, ice and concentration, slicks and ``ALIVE`` particles together:
    the fused twin and the unfused functions give the same bits; the ``ALIVE`` particles move
    as in the run without the lock and the slicks do not.  Red before the feature: the kernel
    is refused.  Mutants: the unfused hook without the field lock -> red; the statuses
    ignored -> red (the ``ALIVE`` particles)."""
    lon_n, lat_n = np.asarray(_mesh().nodes_lon), np.asarray(_mesh().nodes_lat)
    ice = {"u": lambda k: 0.2 + 0.1 * np.sin(2 * lon_n + k), "v": 0.1 * np.cos(lat_n),
           "conc": lambda k: 0.55 + 0.4 * np.sin(3 * lon_n + 2 * lat_n + 0.3 * k)}
    seeds = _seeds7([(-2.1 + 0.4 * i, -1.3 + 0.27 * i, float(i % 2)) for i in range(10)])

    def flow(k, lon, lat):
        return 0.1 + 0.05 * np.sin(lon + 0.2 * k)

    runs = {}
    for name, path, mode in (("fused", "fused", "ramp"), ("walk", "walk", "ramp"),
                             ("off", "fused", "none")):
        cfg = _field_case(tmp_path / name, path=path, direction=direction, u0=flow, v0=0.03,
                          seeds=seeds, ice=ice, module={"mode": mode, "initial": "column"})
        log = _run(cfg)
        if name != "off":
            assert _families(log) == [{"fused": "rk4_2d_bary_tinterp",
                                       "walk": "unfused"}[name]], log
        runs[name] = _out(tmp_path / name / "out.nc")
    slick = np.arange(10) % 2 == 1
    for name in ("lon", "lat", "vel_u", "vel_v"):
        a = runs["fused"][name].values
        _same_bits(a, runs["walk"][name].values, name)
        _same_bits(a[~slick], runs["off"][name].values[~slick], f"{name} of ALIVE")
    moved = np.abs(runs["fused"]["lon"].values - runs["off"]["lon"].values)[slick, -1]
    assert np.all(moved > 1e-5), moved


def test_unfused_3d_per_stage(tmp_path, mods):
    """3-D, RK4 (the unfused functions): over three steps a slick at the surface moves by the
    hand combination of :func:`test_rk4_per_stage_blend`, water 0.05 and ice 0.3 m/s, and
    stays ``SURFACED`` at depth 0.  Red before the feature: the kernel is refused.  Mutant: the
    unfused field lock gated on a lock formed before the step (``LockTerms.alpha``) -> red
    (the water's displacement)."""
    lon_n = np.asarray(_mesh().nodes_lon)
    cfg = _case3d(tmp_path, integrator="rk4", module=None, seeds=((1.7, 0.0, 0.0),), n_steps=3)
    n_rec = 12
    _ice_file(tmp_path / "ice.nc", np.arange(n_rec) * H, u=0.3,
              conc=lambda k: np.clip(0.3 + (lon_n - 1.5), 0.0, 0.85) + 0.01 * k)

    def add(doc):
        doc["data"]["aux_streams"] = _ice_stream(tmp_path / "ice.nc")
        doc["modules"] = {"field_lock_probe": {"mode": "ramp"}}

    log = _run(_edit(cfg, add))
    assert _families(log) == ["unfused"], log
    ds = _out(tmp_path / "out.nc")
    lon, _lat = _track(ds)
    want = [1.7]
    for g in range(3):
        want.append(_hand_rk4(want[-1], g * H, lambda x, t: 0.3 + (x - 1.5) + 0.01 * t / H,
                              u_w=0.05))
    np.testing.assert_allclose(lon[0], want, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ds["status"].values[0], SURFACED)
    np.testing.assert_array_equal(ds["z"].values[0], 0.0)


@pytest.mark.parametrize("path", ["fused", "walk"])
def test_missing_wind_under_the_lock(tmp_path, mods, path):
    """Wind drag with the wind missing east of 0.1 degrees and a slick at 0.6 degrees: at 90 %
    ice (``alpha = 1``) it moves with the ice, 0.3 m/s, and nothing fails; at 55 %
    (``alpha = 0.5``) and at 20 % (``alpha = 0``) the failed wind sample fails it
    (``OUTSIDE``, ``INTERPOLATION_FAILED``).  Red before the feature: the kernel is refused.
    Mutants: ``ok = ok_ocean and ok_lock`` at ``alpha = 1`` -> red (the slick at 90 % lost);
    ``ok = ok_lock`` in the middle branch -> red (the slick at 55 % kept)."""
    wind = _wind(tmp_path / "wind.nc", np.arange(8) * H,
                 lambda k, la, lo: np.where(lo > 0.1, np.nan, 5.0), step=0.25)
    for conc in (0.9, 0.55, 0.2):
        tmp = tmp_path / f"a{int(100 * conc)}"
        cfg = _field_case(tmp, path=path, seeds=((0.6, 0.0),), ice={"u": 0.3, "conc": conc},
                          streams=_atmos(wind), module={"mode": "ramp"},
                          extra_modules={"windage": {"stream": "atmos", "wind_factor": 0.03}})
        _run(cfg)
        ds = _out(tmp / "out.nc")
        if conc == 0.9:
            lon, _lat = _track(ds)
            np.testing.assert_allclose(np.diff(lon[0]), 0.3 * H / METERS_PER_DEG_LAT, rtol=0,
                                       atol=1e-12)
            np.testing.assert_array_equal(ds["status"].values[0], SURFACED)
        else:
            assert int(ds["status"].values[0, -1]) == OUTSIDE
            assert int(ds["failure_reason"].values[0, -1]) == INTERPOLATION_FAILED


@pytest.mark.parametrize("path", ["fused", "walk"])
def test_finite_wind_in_the_blend(tmp_path, mods, path):
    """At 55 % ice (``alpha = 0.5``) a slick under a 5 m/s east wind (factor 0.03) moves at
    ``0.5·(0.1 + 0.15) + 0.5·0.3 = 0.275`` m/s: the wind term belongs to the water.  Mutants:
    the blend with the ocean velocity without its terms -> red; the term added after the
    blend -> red."""
    wind = _wind(tmp_path / "wind.nc", np.arange(8) * H, 5.0, step=0.25)
    cfg = _field_case(tmp_path, path=path, seeds=((0.2, 0.0),), ice={"u": 0.3, "conc": 0.55},
                      streams=_atmos(wind), module={"mode": "ramp"},
                      extra_modules={"windage": {"stream": "atmos", "wind_factor": 0.03}})
    _run(cfg)
    ds = _out(tmp_path / "out.nc")
    lon, _lat = _track(ds)
    np.testing.assert_allclose(np.diff(lon[0]), 0.275 * H / METERS_PER_DEG_LAT, rtol=0,
                               atol=1e-12)
    np.testing.assert_array_equal(ds["status"].values[0], SURFACED)


@pytest.mark.parametrize("path", ["fused", "walk"])
def test_field_lock_rotated_frame(tmp_path, mods, path):
    """Water and ice with different directions, 55 % ice: the run in the rotated frame
    ``(50, 15, -90)`` gives the geographic positions of the unrotated run to 1e-6 degrees (the
    two frames interpolate a uniform geographic vector slightly differently).  Mutant: the
    ice velocity of the stream left unrotated -> red."""
    ends = {}
    for name, rotation in (("plain", None), ("rotated", [50.0, 15.0, -90.0])):
        cfg = _field_case(tmp_path / name, path=path, seeds=((0.2, 0.1), (-0.7, -0.3)), v0=0.05,
                          ice={"u": 0.3, "v": -0.2, "conc": 0.55}, module={"mode": "ramp"})
        if rotation:
            _edit(cfg, lambda doc: doc["mesh"].update(rotation=rotation))
        _run(cfg)
        ds = _out(tmp_path / name / "out.nc")
        np.testing.assert_array_equal(ds["status"].values, SURFACED)
        ends[name] = _track(ds)
    for plain, rotated in zip(ends["plain"], ends["rotated"]):
        np.testing.assert_allclose(rotated, plain, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ends["plain"][1][:, -1] - ends["plain"][1][:, 0],
                               (0.5 * 0.05 - 0.5 * 0.2) * 4 * H / METERS_PER_DEG_LAT, rtol=0,
                               atol=1e-9)


# ---------------------------------------------------------------------------
# 9. backward
# ---------------------------------------------------------------------------

def test_field_lock_backward(tmp_path, mods):
    """A steady concentration symmetric about longitude 0 (``0.3 + 4·|lon|`` near it): 24
    steps backward end where 24 steps forward end, mirrored; the backward run is also the hand
    combination with ``time_dir = -1``.  Red before the feature: the kernel is refused.
    Mutant: the ice velocity not multiplied by ``time_dir`` -> red."""
    lon_n = np.asarray(_mesh().nodes_lon)
    conc = np.clip(0.3 + np.abs(lon_n), 0.0, 1.0)
    ends = {}
    for direction in (1, -1):
        tmp = tmp_path / f"d{direction}"
        _run(_field_case(tmp, direction=direction, n_rec=26, n_steps=24, u0=0.1,
                         ice={"u": 0.3, "conc": conc}, module={"mode": "ramp"}))
        ends[direction] = _track(_out(tmp / "out.nc"))[0][0]
    np.testing.assert_allclose(ends[-1], -ends[1], rtol=0, atol=1e-12)
    x = 0.0
    for want in ends[-1][1:]:
        x = _hand_rk4(x, 0.0, lambda p, _t: 0.3 + abs(p), td=-1.0)
        assert want == pytest.approx(x, abs=1e-12)
    assert ends[1][-1] > 24 * 0.1 * H / METERS_PER_DEG_LAT + 1e-3


# ---------------------------------------------------------------------------
# 10. the driver in the plan
# ---------------------------------------------------------------------------

def test_field_lock_driver_named(tmp_path, mods):
    """A run whose only driver is the field lock (``ALIVE`` particles, no init kernel):
    ``kelp info`` names the driver folder, the preflight holds the field template's text in
    ``ColumnPlan.lock``, ``build_drivers`` writes that one file, ``make_lock_step`` gives None
    and ``make_field_lock`` the lock with the kernel's statuses; ``check_preflighted`` refuses
    the plan without the driver.  Red before the feature: the kernel is refused.  Mutants:
    rendered by the state template -> red (no ``lock_conc`` argument); ``make_lock_step``
    without its look at the kind -> red."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.engine.column import FieldLock, build_drivers, make_field_lock, make_lock_step
    from kelp.engine.preflight import _UNPREFLIGHTED, check_preflighted
    from kelp.engine import preflight
    cfg = _field_case(tmp_path, seeds=((0.2, 0.0),), ice={"u": 0.3, "conc": 0.55},
                      module={"mode": "ramp", "initial": "none", "statuses": ["ALIVE"]})
    rc, out, _err = _info(cfg)
    assert rc == 0, out
    assert "Driver folder:" in out, out
    plans = []
    real = preflight.preflight_modules

    def spy(*args, **kw):
        plans.append(real(*args, **kw))
        return plans[-1]

    mods.setattr(preflight, "preflight_modules", spy)
    _run(cfg)
    lon, _lat = _track(_out(tmp_path / "out.nc"))
    np.testing.assert_allclose(np.diff(lon[0]), 0.2 * H / METERS_PER_DEG_LAT, rtol=0, atol=1e-12)
    resolved = plans[0]
    source, _fp, layout, kernels = resolved.plan.lock
    assert source == hd.render_field_lock_driver(kernels, layout)
    assert "lock_conc[i]" in source
    folder = build_drivers(resolved, tmp_path / "again")
    files = [f for f in glob.glob(str(Path(folder) / "*.py")) if Path(f).read_text() == source]
    assert len(files) == 1
    assert make_lock_step(resolved, folder) is None
    lock = make_field_lock(resolved, folder)
    assert isinstance(lock, FieldLock) and lock.statuses == ("ALIVE",)
    bare = dataclasses.replace(resolved, plan=dataclasses.replace(resolved.plan, lock=None))
    with pytest.raises(ValueError) as exc:
        check_preflighted(bare, kick_runs=False)
    assert str(exc.value) == _UNPREFLIGHTED


def test_field_lock_property_and_shards(tmp_path, mods):
    """The kernel reading a property of its module (``fl_gain = 0.5``, 90 % ice, so ``alpha =
    0.5``) moves a slick at the mean of water and ice; two shards of the particles give the
    bits of the whole run.  Red before the feature: the kernel is refused.  Mutant: the
    property arrays not handed to the driver -> red."""
    seeds = ((0.2, 0.0), (-0.4, 0.3), (0.9, -0.6))
    kw = dict(ice={"u": 0.3, "conc": 0.9}, module={"mode": "scaled", "gain": 0.5})
    _run(_field_case(tmp_path / "all", seeds=seeds, **kw))
    whole = _out(tmp_path / "all" / "out.nc")
    lon, _lat = _track(whole)
    np.testing.assert_allclose(np.diff(lon[0]), 0.2 * H / METERS_PER_DEG_LAT, rtol=0, atol=1e-12)
    part = _field_case(tmp_path / "part", seeds=seeds[1:], **kw)
    _run(_edit(part, lambda doc: doc["data"].update(particle_offset=1)))
    for name in ("lon", "lat"):
        _same_bits(_out(tmp_path / "part" / "out.nc")[name].values, whole[name].values[1:], name)


# ---------------------------------------------------------------------------
# 11. the blocks of the fused twins
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _uniform(three_d):
    """The strip mesh of the driver parity tests (3-D: levels every 10 m to 100 m) and a
    uniform eastward flow of 0.1 m/s on its nodes."""
    from kelp.core.io import VelocityField
    from tests.test_generic_driver_parity import _strip
    mesh = _strip()
    zeros = np.zeros(mesh.n_nodes)
    if not three_d:
        return mesh, VelocityField(u=zeros + 0.1, v=zeros, eta=zeros, uv_layout="node")
    levels = np.arange(0.0, 101.0, 10.0)
    mesh = dataclasses.replace(mesh, sigma=levels)
    shape = (levels.size - 1, mesh.n_nodes)
    return mesh, VelocityField(u=np.full(shape, 0.1), v=np.zeros(shape), eta=zeros,
                               w=np.zeros((levels.size, mesh.n_nodes)), uv_layout="node")


def _slicks(mesh, P, z=0.0):
    from kelp.core.mesh import find_nearest_nodes
    from kelp.core.particles import ParticleState
    lon = 0.52 + 0.3 * np.arange(P)
    lat = 0.21 + 0.02 * np.arange(P)
    return ParticleState(lon=lon, lat=lat, z=np.full(P, z), status=np.full(P, ALIVE, np.int8),
                         nearest_node=find_nearest_nodes(mesh, lon, lat),
                         failure_reason=np.zeros(P, dtype=np.int8))


def test_blocks_slice_and_pid(tmp_path):
    """One fused RK4 step over 25 slicks whose lock reads a property that differs between
    them, particle numbers from 1000: blocks of 8 slots give the bits of one block, each
    slick moves by its own ``alpha``, and an ``alpha`` of 1.5 for particle 1019 alone (slot
    19, the third block) is reported with that number.  Red before the feature: no
    ``FieldLockTerms``.  Mutants: the properties not cut to the block -> red; the particle
    numbers of a block not moved by its first slot -> red (no particle or another one is
    named)."""
    from kelp.backends.numba.rk_driver import generic_step
    mesh, vel = _uniform(False)
    P = 25
    state = _slicks(mesh, P)
    status0 = np.full(P, SURFACED)
    rec = _records(mesh, 0.3, 0.9)
    kw = dict(vel_next=vel, dt_to_next=H, uv_interp="barycentric", integrator="rk4")
    gain = np.linspace(0.0, 1.0, P)
    lock = _field_lock(tmp_path / "gen", fp.lock_spec("scaled"))
    out = {}
    for block in (8, 25):
        terms = _terms(lock, mesh, rec, state, status0, pid_offset=1000, properties=(gain,))
        out[block] = generic_step("rk4_2d_bary_tinterp", state, vel, mesh, H, 1.0, 0, terms,
                                  block=block, **kw)
    for name in ("lon", "lat", "u", "v"):
        _same_bits(getattr(out[8], name), getattr(out[25], name), name)
    np.testing.assert_allclose(out[8].u, (1.0 - gain) * 0.1 + gain * 0.3, rtol=0, atol=1e-14)

    lock = _field_lock(tmp_path / "gen", fp.lock_spec("one"), a=1.5, only=1019)
    terms = _terms(lock, mesh, rec, state, status0, pid_offset=1000)
    with pytest.raises(ValueError) as exc:
        generic_step("rk4_2d_bary_tinterp", state, vel, mesh, H, 1.0, 0, terms, block=8, **kw)
    assert str(exc.value) == ALPHA_TEXT.format(fn="field_one", value="1.5", pid=1019, g=0, k=0)


# ---------------------------------------------------------------------------
# 12. the exact rerun of the fused 3-D RK2 twin
# ---------------------------------------------------------------------------

def test_exact_rerun_gets_the_lock(tmp_path, monkeypatch):
    """The fused 3-D RK2 step hands the slots whose stage anchor it could not settle to the
    unfused functions.  With slots 4 and 9 reported so (and their kernel output spoiled), they
    get the bits of an unfused step with the same lock; slot 4 (``alpha = 1``) moves with the
    ice, 0.3 m/s, slot 9 (``alpha = 0.5``) at 0.2 m/s.  Red before the feature: no
    ``FieldLockTerms``.  Mutant: the rerun's hook without the field lock -> red (both with the
    water, 0.1 m/s)."""
    from kelp.backends.numba.rk_driver import generic_step
    from kelp.numerics import integrators
    mesh, vel = _uniform(True)
    P = 12
    state = _slicks(mesh, P)
    gain = np.full(P, 0.25)
    gain[4], gain[9] = 1.0, 0.5
    lock = _field_lock(tmp_path / "gen", fp.lock_spec("scaled"))
    kw = dict(vel_next=vel, dt_to_next=H, uv_interp="barycentric", w_interp="barycentric",
              integrator="rk2")

    def terms():
        return _terms(lock, mesh, _records(mesh, 0.3, 0.9), state, np.full(P, SURFACED),
                      integrator="rk2", properties=(gain,))

    ref = generic_step("unfused", state, vel, mesh, H, 1.0, 0, terms(), **kw)

    def flagging(run_kernel, state_, mesh_, n):
        none = np.full(n, -1, dtype=np.int32)
        outs = run_kernel(state_.alive_mask, none, none)
        assert not outs["need_exact"].any()
        flagged = np.isin(np.arange(n), (4, 9))
        outs["lon"][flagged] = 99.0
        return outs, flagged

    monkeypatch.setattr(integrators, "_run_fused_3d_with_heal", flagging)
    got = generic_step("rk2_3d_bary_tinterp", state, vel, mesh, H, 1.0, 0, terms(), **kw)
    for name in ("lon", "lat", "z", "u", "v"):
        _same_bits(getattr(got, name), getattr(ref, name), name)
    np.testing.assert_allclose(got.u[[4, 9]], [0.3, 0.2], rtol=0, atol=1e-14)
    moved = (got.lon - state.lon) * METERS_PER_DEG_LAT * np.cos(np.deg2rad(state.lat)) / H
    np.testing.assert_allclose(moved[[4, 9]], [0.3, 0.2], rtol=0, atol=1e-6)
