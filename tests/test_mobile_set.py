"""The mobile set of particle statuses in a run: a SURFACED particle drifts with
the flow at ``z = 0`` (``tracking._step_mobile`` around the step function), is
folded at a periodic window, re-anchored at the start of a call and sampled at
the record like an ALIVE one; SETTLED and RETIRED particles stay where they
are.  ``run_single_realization(..., modules=...)`` takes the properties and the
declared module statuses from the run's modules and refuses an initial state
holding a module status the modules do not declare; the progress line counts
the module statuses only when a particle holds one.

The statuses are put in place by the tests: a state built by hand for the
helpers and the direct runs, and ``tests._module_probe.inject_statuses`` for a
configured run.  Each test names in its docstring the faulty implementation
(mutant) that turns it red.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest

import kelp.tracking as tracking
from kelp.core.config import NumericsConfig
from kelp.core.mesh import find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason, make_state
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.numerics.integrators import euler_step, rk2_step
from tests import _stats_synth as synth
from tests._module_probe import Outcomes, Probe, inject_statuses, outcomes_resolved

FACTS_3D = RunFacts(backend="numba", mesh="fesom2", vertical="z_level", integrator="rk2",
                    diffusion="off", composition=None, time_dir=1.0)


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _state(mesh, lon, lat, status, z=None, *, reasons=True, dtype=np.int32):
    """A state at ``(lon, lat[, z])`` with the given statuses, fresh anchors and
    (with ``reasons``) a zero ``failure_reason``."""
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    st = st.replace(status=np.asarray([int(s) for s in status], dtype=dtype),
                    nearest_node=find_nearest_nodes(mesh, st.lon, st.lat))
    if reasons:
        st = st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8))
    return st


def _vel(case, record=0, sample_vars=None):
    return case.reader.read_velocities(case.ds, record, case.mesh, case.mode,
                                       sample_vars=sample_vars)


def _numerics_2d(**kw):
    return NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True, **kw)


def _numerics_3d():
    from tests._gen_golden_3d import RUN_DT
    return NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                          w_interp="barycentric", temporal_interp=True)


def _case_3d_sinking(n_time=8, w=-2e-3):
    """The 3-D case with a uniform vertical velocity ``w`` (file convention,
    positive up) at every level, the surface included: an ALIVE particle at
    ``z = 0`` leaves the surface."""
    case = synth.case_3d(n_time=n_time)
    ds = case.ds.copy(deep=True)
    ds["w"][:] = float(w)
    return dataclasses.replace(case, ds=ds)


class _NoWriter:
    """A writer that fails on any use: a refusal must come before any output."""
    n_particles = 0

    def __getattr__(self, name):
        raise AssertionError(f"writer.{name} used before the refusal")


def _direct(case, init, numerics, *, n_steps, path=None, checkpoint_freq=0, writer=None,
            **kw):
    """One ``run_single_realization`` call (temporal interpolation, forward,
    from record 0); ``kw`` goes to the call unchanged."""
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter
    n_time = int(case.ds.sizes["time"])
    if path is not None:
        writer = TrajectoryWriter(str(path), init.n_particles)
        writer.open()
    try:
        return run_single_realization(
            case.mesh, case.ds, case.reader, init, case.mode, numerics,
            start_time_idx=0, n_steps=n_steps, n_time_total=n_time,
            temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
            writer=writer, checkpoint_freq=checkpoint_freq, **kw)
    finally:
        if path is not None:
            writer.close()


# ---------------------------------------------------------------------------
# the wrapper, on states built by hand
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("step_fn", [euler_step, rk2_step], ids=["euler", "rk2"])
def test_step_mobile_moves_like_alive(step_fn):
    """A SURFACED particle ends a step bit for bit where the same particle ends
    as ALIVE, and is SURFACED again afterwards; the other particles are those
    of the plain step.

    Mutant: the status restore dropped (the particle comes back ALIVE): red."""
    case = synth.case_2d()
    vel = _vel(case)
    lon, lat = [4.2, 4.2, 5.1], [4.4, 4.4, 5.3]
    st = _state(case.mesh, lon, lat, [S.ALIVE, S.SURFACED, S.ALIVE])
    twin = st.replace(status=np.full(3, int(S.ALIVE), dtype=np.int32))
    out = tracking._step_mobile(step_fn, st, vel, case.mesh, 3600.0, 1.0, layer=0)
    ref = step_fn(twin, vel, case.mesh, 3600.0, 1.0, layer=0)
    assert out.status.tolist() == [S.ALIVE, S.SURFACED, S.ALIVE]
    assert out.lon[1] != st.lon[1]
    for name in ("lon", "lat", "z"):
        np.testing.assert_array_equal(getattr(out, name), getattr(ref, name))
    assert out.z[1] == 0.0


def test_step_mobile_resets_z():
    """3-D, a uniform sinking ``w`` (non-zero at the surface), RK2: the SURFACED
    particle ends on ``z == 0.0`` exactly and SURFACED, its ALIVE neighbour at
    the same start leaves the surface; both moved the same horizontal way.

    Mutant: the ``z`` reset dropped (the SURFACED particle sinks too): red."""
    case = _case_3d_sinking()
    vel = _vel(case)
    st = _state(case.mesh, [4.8, 4.8], [5.0, 5.0], [S.SURFACED, S.ALIVE], z=[0.0, 0.0])
    from tests._gen_golden_3d import RUN_DT
    out = tracking._step_mobile(rk2_step, st, vel, case.mesh, RUN_DT, 1.0, layer=0,
                                uv_interp="barycentric", w_interp="barycentric")
    assert out.status.tolist() == [S.SURFACED, S.ALIVE]
    assert out.z[0] == 0.0
    assert out.z[1] > 0.0          # the step moves an ALIVE particle off the surface
    assert out.lon[0] != st.lon[0]


def test_step_mobile_failed_stays_outside():
    """A SURFACED particle at the east edge of the 2-D mesh leaves it in the
    step: it is OUTSIDE with the reason OUT_OF_BOUNDS and its position
    reverted, as the step function leaves an ALIVE particle there.

    Mutant: ``kept = surfaced`` (no test of ALIVE after the step; the particle
    comes back SURFACED): red."""
    case = synth.case_2d()
    vel = _vel(case)
    st = _state(case.mesh, [6.999, 5.0], [5.0, 5.0], [S.SURFACED, S.ALIVE])
    out = tracking._step_mobile(euler_step, st, vel, case.mesh, 3600.0, 1.0, layer=0)
    assert out.status.tolist() == [S.OUTSIDE, S.ALIVE]
    assert int(out.failure_reason[0]) == int(StatusReason.OUT_OF_BOUNDS)
    assert out.lon[0] == 6.999 and out.lat[0] == 5.0


@pytest.mark.parametrize("dtype", [np.int32, np.int8], ids=["int32", "int8"])
def test_step_mobile_dtype(dtype):
    """The status array keeps its dtype through the wrapper (int32 from
    ``make_state``, int8 in some restored states), with the codes in place.

    Mutant: the restore written as ``np.where(kept, ParticleStatus.SURFACED,
    out.status)`` without a cast: red (int8)."""
    case = synth.case_2d()
    vel = _vel(case)
    st = _state(case.mesh, [4.2, 5.1], [4.4, 5.3], [S.SURFACED, S.ALIVE], dtype=dtype)
    plain = euler_step(st.replace(status=np.full(2, int(S.ALIVE), dtype=dtype)), vel,
                       case.mesh, 3600.0, 1.0, layer=0)
    out = tracking._step_mobile(euler_step, st, vel, case.mesh, 3600.0, 1.0, layer=0)
    assert out.status.dtype == plain.status.dtype == np.dtype(dtype)
    assert out.status.tolist() == [S.SURFACED, S.ALIVE]


def test_step_mobile_same_call():
    """Without a SURFACED particle the wrapper is the step function's call
    itself: the step function receives the input state object and the
    arguments as given, and its result object comes back.  With one, the step
    function sees the particle as ALIVE.

    Mutant: the early return removed (a copy of the state is passed and a new
    state returned): red."""
    case = synth.case_2d()
    seen = []
    result = _state(case.mesh, [4.0, 4.0], [4.0, 4.0], [S.OUTSIDE, S.OUTSIDE])

    def recording(state, *args, **kwargs):
        seen.append((state, args, kwargs, state.status.copy()))
        return result

    st = _state(case.mesh, [4.2, 5.1], [4.4, 5.3], [S.ALIVE, S.BEACHED])
    out = tracking._step_mobile(recording, st, "vel", "mesh", 3600.0, 1.0, layer=0, x=2)
    assert out is result
    assert seen[0][0] is st
    assert seen[0][1:3] == (("vel", "mesh", 3600.0, 1.0), {"layer": 0, "x": 2})
    st6 = _state(case.mesh, [4.2, 5.1], [4.4, 5.3], [S.SURFACED, S.BEACHED])
    tracking._step_mobile(recording, st6, "vel", "mesh", 3600.0, 1.0, layer=0)
    assert seen[1][3].tolist() == [S.ALIVE, S.BEACHED]
    assert st6.status.tolist() == [S.SURFACED, S.BEACHED]   # the caller's state unchanged


def test_step_functions_called_directly_unchanged():
    """The step functions called directly see no SURFACED handling: like every
    status other than ALIVE, a SURFACED particle is left where it is.  The
    wrapper lives in the loop.

    Mutant: the step functions moving SURFACED particles themselves: red."""
    case = synth.case_2d()
    vel = _vel(case)
    st = _state(case.mesh, [4.2, 5.1], [4.4, 5.3], [S.SURFACED, S.ALIVE])
    out = euler_step(st, vel, case.mesh, 3600.0, 1.0, layer=0)
    assert int(out.status[0]) == S.SURFACED
    assert out.lon[0] == st.lon[0] and out.lat[0] == st.lat[0] and out.z[0] == st.z[0]
    assert out.lon[1] != st.lon[1]


# ---------------------------------------------------------------------------
# the wrapper in the loop
# ---------------------------------------------------------------------------

def test_loop_moves_surfaced_2d(sandbox):
    """2-D, a module with the surface outcome ``to_surfaced``: the SURFACED
    particle is SURFACED in every record, on ``z = 0``, and its positions are
    those of its ALIVE twin bit for bit.

    Mutant: the gated branch calls ``step_fn`` directly (the SURFACED particle
    does not move): red."""
    case = synth.case_2d(n_time=8)
    init = _state(case.mesh, [4.2, 4.2], [4.4, 4.4], [S.SURFACED, S.ALIVE])
    rec = synth.run(case, init, _numerics_2d(), n_steps=6,
                    modules=outcomes_resolved(surface="to_surfaced"))["record"].to_arrays()
    assert np.all(rec["status"][:, 0] == S.SURFACED)
    assert np.all(rec["status"][:, 1] == S.ALIVE)
    assert np.all(rec["z"][:, 0] == 0.0)
    np.testing.assert_array_equal(rec["lon"][:, 0], rec["lon"][:, 1])
    np.testing.assert_array_equal(rec["lat"][:, 0], rec["lat"][:, 1])
    assert np.all(np.diff(rec["lon"][:, 0]) > 0.0)


def test_loop_moves_surfaced_3d(sandbox):
    """3-D, a uniform sinking ``w``: the SURFACED particle is SURFACED on
    ``z == 0`` in every record and drifts with the flow; its ALIVE twin leaves
    the surface.

    Mutant: the gated branch calls ``step_fn`` directly (the SURFACED particle
    stays at its start): red."""
    case = _case_3d_sinking(n_time=8)
    from tests._gen_golden_3d import _init_state
    init = _init_state(case.mesh, [4.8, 4.8], [5.0, 5.0], [0.0, 0.0])
    init = init.replace(status=np.array([S.SURFACED, S.ALIVE], dtype=np.int32))
    rec = synth.run(case, init, _numerics_3d(), n_steps=6,
                    modules=outcomes_resolved(surface="to_surfaced",
                                              facts=FACTS_3D))["record"].to_arrays()
    assert np.all(rec["status"][:, 0] == S.SURFACED)
    assert np.all(rec["z"][:, 0] == 0.0)
    assert np.all(np.diff(np.concatenate([[4.8], rec["lon"][:, 0]])) > 0.0)
    assert np.all(rec["status"][:, 1] == S.ALIVE)
    assert rec["z"][-1, 1] > 0.0


def test_no_wrap_without_surfaced(sandbox):
    """The loop calls the wrapper only when the modules declare SURFACED: a run
    whose module declares SETTLED only, and a run without modules, never call
    it (``_step_mobile`` replaced by a function that raises).  The SETTLED
    particle stays where it is.

    Mutant: ``wrap_mobile`` from every module status (6-8) in place of
    SURFACED (the SETTLED run wraps): red."""
    def boom(*args, **kwargs):
        raise AssertionError("_step_mobile called")

    sandbox.setattr(tracking, "_step_mobile", boom)
    case = synth.case_2d(n_time=8)
    init = _state(case.mesh, [4.2, 4.6], [4.4, 4.4], [S.SETTLED, S.ALIVE])
    rec = synth.run(case, init, _numerics_2d(), n_steps=4,
                    modules=outcomes_resolved(bottom="to_settled"))["record"].to_arrays()
    assert np.all(rec["status"][:, 0] == S.SETTLED)
    assert np.all(rec["lon"][:, 0] == 4.2)
    assert np.all(np.diff(rec["lon"][:, 1]) > 0.0)
    plain = _state(case.mesh, [4.2], [4.4], [S.ALIVE], reasons=False)
    synth.run(case, plain, _numerics_2d(), n_steps=2)


# ---------------------------------------------------------------------------
# the periodic fold, the re-anchor, the record sampling
# ---------------------------------------------------------------------------

def test_wrap_folds_surfaced(sandbox):
    """The periodic fold covers the mobile set.  The helper folds a SURFACED
    particle in the ghost band (with a fresh anchor at the folded position) as
    it folds an ALIVE one, and leaves SETTLED and RETIRED particles there.  In
    the loop (``numerics.periodic_lon``, flow east across the seam) every
    recorded longitude of the SURFACED particle lies in the window.

    Mutant: the fold on ALIVE alone: red."""
    case = synth.case_2d(n_time=14)
    window = (3.5, 6.5)
    st = _state(case.mesh, [6.6] * 4, [5.0] * 4,
                [S.ALIVE, S.SURFACED, S.SETTLED, S.RETIRED])
    out = tracking._apply_periodic_wrap(st, case.mesh, window, None)
    folded = 3.5 + np.mod(6.6 - 3.5, 3.0)
    np.testing.assert_array_equal(out.lon, [folded, folded, 6.6, 6.6])
    fresh = find_nearest_nodes(case.mesh, np.array([folded]), np.array([5.0]))[0]
    assert out.nearest_node[0] == out.nearest_node[1] == fresh
    np.testing.assert_array_equal(out.nearest_node[2:], st.nearest_node[2:])

    init = _state(case.mesh, [6.45, 6.45], [5.0, 5.0], [S.SURFACED, S.ALIVE])
    rec = synth.run(case, init, _numerics_2d(periodic_lon=window), n_steps=12,
                    modules=outcomes_resolved(surface="to_surfaced"))["record"].to_arrays()
    lon = rec["lon"][:, 0]
    assert np.all(rec["status"][:, 0] == S.SURFACED)
    assert np.all((lon >= window[0]) & (lon < window[1]))
    assert lon.min() < 4.0                       # it crossed the seam
    np.testing.assert_array_equal(lon, rec["lon"][:, 1])


def test_reanchor_mobile(sandbox):
    """With the exact nearest-node guard on, a call re-anchors the mobile set
    once at its start: at the first step-function call the SURFACED particle
    carries ``find_nearest_nodes``' node, the SETTLED one its stale anchor.

    Mutants: the re-anchor on ALIVE alone (the SURFACED anchor stays stale):
    red; SETTLED included (its anchor refreshed): red."""
    from kelp.core.mesh import set_exact_nearest
    case = synth.case_2d(n_time=6)
    set_exact_nearest(case.mesh, True)
    init = _state(case.mesh, [5.2, 4.7, 4.3], [5.1, 4.6, 4.4],
                  [S.SURFACED, S.SETTLED, S.ALIVE])
    stale = np.array([0, 1, 2], dtype=np.int32)
    fresh = find_nearest_nodes(case.mesh, init.lon, init.lat)
    assert np.all(stale != fresh)
    init = init.replace(nearest_node=stale)
    seen = []
    real = tracking.get_integrator

    def recording(name):
        fn = real(name)

        def step(state, *args, **kwargs):
            seen.append(state.nearest_node.copy())
            return fn(state, *args, **kwargs)
        return step

    sandbox.setattr(tracking, "get_integrator", recording)
    synth.run(case, init, _numerics_2d(), n_steps=2,
              modules=outcomes_resolved(surface="to_surfaced", bottom="to_settled"))
    first = seen[0]
    assert first[0] == fresh[0]
    assert first[1] == stale[1]
    assert first[2] == fresh[2]


def test_record_sampling_mobile(sandbox):
    """The record sampling covers the mobile set.  The helper gives a SURFACED
    particle the value of its ALIVE twin (the linear field at ``z = 0``) and
    NaN to BEACHED and SETTLED particles; in a run every record of the
    SURFACED particle carries its ALIVE twin's value, the SETTLED one NaN.

    Mutant: the sampling on ALIVE alone (NaN for the SURFACED particle): red."""
    case = synth.case_2d(n_time=8, scalars=True)
    vel = _vel(case, sample_vars=["thetao"])
    st = _state(case.mesh, [4.2] * 4, [4.4] * 4, [S.ALIVE, S.SURFACED, S.BEACHED, S.SETTLED])
    got = tracking._sample_record_fields(st, case.mesh, vel, "leastsq", names=["thetao"])
    th = got["thetao"]
    assert th[1] == th[0]
    assert th[0] == pytest.approx(float(synth.linear_value("thetao", 4.2, 4.4, 0.0, 0.0)),
                                  abs=1e-9)
    assert np.isnan(th[2]) and np.isnan(th[3])

    init = _state(case.mesh, [4.2, 4.2, 4.6], [4.4, 4.4, 4.4],
                  [S.SURFACED, S.ALIVE, S.SETTLED])
    rec = synth.run(case, init, _numerics_2d(), n_steps=5, sample_vars=["thetao"],
                    modules=outcomes_resolved(surface="to_surfaced", bottom="to_settled")
                    )["record"].to_arrays()
    assert np.all(np.isfinite(rec["thetao"][:, 0]))
    np.testing.assert_array_equal(rec["thetao"][:, 0], rec["thetao"][:, 1])
    assert np.all(np.isnan(rec["thetao"][:, 2]))


# ---------------------------------------------------------------------------
# run_single_realization(modules=...), its refusals, run_tracking
# ---------------------------------------------------------------------------

def _probe_modules():
    registry.register_module(Probe)
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                     diffusion="off", composition=None, time_dir=1.0)
    return registry.resolve_modules({"probe": {"level": 0.5}}, facts)


def _store_arrays(path):
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as ds:
        return {k: ds[k].values.copy() for k in ds.variables}, dict(ds.attrs)


def test_modules_keyword(sandbox, tmp_path):
    """``modules=`` with the Probe module writes bit for bit what
    ``properties=`` with its specs writes (trajectory and restart); both
    non-empty are refused before any output; ``run_tracking`` passes
    ``modules=`` to every realization (``num_runs: 2``) and no ``properties``.

    Mutants: ``_run_tracking`` keeps ``properties=`` (the recorder sees no
    ``modules``): red; the properties not taken from ``modules`` (the restart
    lacks ``restart_extra_*``): red."""
    from kelp.writers import load_restart
    mods = _probe_modules()
    case = synth.case_2d(n_time=8)
    init = _state(case.mesh, [4.2, 5.1, 4.6], [4.4, 5.3, 4.9], [S.ALIVE] * 3, reasons=False)
    a, b = tmp_path / "a.nc", tmp_path / "b.nc"
    _direct(case, init, _numerics_2d(), n_steps=4, path=a, checkpoint_freq=2, modules=mods)
    _direct(case, init, _numerics_2d(), n_steps=4, path=b, checkpoint_freq=2,
            properties=mods.properties)
    va, _ = _store_arrays(a)
    vb, _ = _store_arrays(b)
    assert sorted(va) == sorted(vb)
    assert any(k.startswith("restart_extra_probe") for k in va)
    for k in va:
        np.testing.assert_array_equal(va[k], vb[k], err_msg=k)
    ra, rb = load_restart(str(a)), load_restart(str(b))
    assert sorted(ra["state"].extras) == ["probe_count", "probe_flag", "probe_level"]
    for k in ra["state"].extras:
        np.testing.assert_array_equal(ra["state"].extras[k], rb["state"].extras[k])

    with pytest.raises(ValueError, match="modules and properties"):
        _direct(case, init, _numerics_2d(), n_steps=2, writer=_NoWriter(), modules=mods,
                properties=mods.properties)

    calls = []
    real = tracking._run_single_realization

    def recorder(*args, **kwargs):
        calls.append((kwargs.get("modules", "absent"), kwargs.get("properties", "absent")))
        return real(*args, **kwargs)

    sandbox.setattr(tracking, "_run_single_realization", recorder)
    cfg = synth.case_2d_config(tmp_path / "cfg", n_particles=3, n_steps=3, num_runs=2,
                               run_interval=2)
    cfg = dataclasses.replace(cfg, modules={"probe": {"level": 0.5}})
    tracking.run_tracking(cfg)
    assert len(calls) == 2
    for got_modules, got_properties in calls:
        assert got_properties == "absent"
        assert isinstance(got_modules, registry.ResolvedModules)
        assert got_modules.properties == mods.properties


def test_initial_state_refusals(sandbox):
    """An initial state holding SURFACED is refused before any output (the
    writer untouched) without modules and with modules that declare SETTLED
    only, the message naming ``surfaced``; it is accepted with ``to_surfaced``.
    With both ``modules`` (declaring no module status) and a non-empty
    ``properties``, the refusal of the two keywords comes first.

    Mutants: the check removed (the first refused call starts): red; the two
    refusals in the other order (the status refusal is raised): red."""
    case = synth.case_2d(n_time=6)
    init = _state(case.mesh, [4.2, 4.6], [4.4, 4.4], [S.SURFACED, S.ALIVE])
    pmods = _probe_modules()
    with pytest.raises(ValueError, match="modules and properties"):
        _direct(case, init, _numerics_2d(), n_steps=2, writer=_NoWriter(), modules=pmods,
                properties=pmods.properties)
    with pytest.raises(ValueError, match=r"surfaced \(6\).*modules section of the run"):
        _direct(case, init, _numerics_2d(), n_steps=2, writer=_NoWriter())
    with pytest.raises(ValueError, match=r"surfaced \(6\).*declared: settled"):
        _direct(case, init, _numerics_2d(), n_steps=2, writer=_NoWriter(),
                modules=outcomes_resolved(bottom="to_settled"))
    rec = _direct(case, init, _numerics_2d(), n_steps=2,
                  modules=outcomes_resolved(surface="to_surfaced"))
    assert rec.to_arrays()["status"][:, 0].tolist() == [S.SURFACED, S.SURFACED]


_LINE_1C = re.compile(r"^  step +\d+/\d+  \S+  alive=\d+/\d+  \d+\.\dms"
                      r"  \(io=\d+\.\d step=\d+\.\d rec=\d+\.\d\)$")


def _step_lines(out):
    return [ln for ln in out.splitlines() if ln.startswith("  step ")]


def test_progress_line(sandbox, capsys):
    """``verbose``: the step lines of a run with two SURFACED particles carry
    ``surfaced=2``; a run with the Probe module prints the line it printed
    before (the whole line by a regular expression, no ``surfaced=``).

    Mutant: the labels printed with zero counts (``surfaced=0`` in the Probe
    run): red."""
    case = synth.case_2d(n_time=6)
    init = _state(case.mesh, [4.2, 4.6, 5.0], [4.4, 4.4, 4.4],
                  [S.SURFACED, S.SURFACED, S.ALIVE])
    synth.run(case, init, _numerics_2d(), n_steps=3, verbose=True,
              modules=outcomes_resolved(surface="to_surfaced"))
    lines = _step_lines(capsys.readouterr().out)
    assert len(lines) == 3
    for ln in lines:
        assert "  alive=1/3  surfaced=2  " in ln, ln
        assert "settled=" not in ln and "retired=" not in ln

    mods = _probe_modules()
    plain = _state(case.mesh, [4.2, 4.6], [4.4, 4.4], [S.ALIVE] * 2, reasons=False)
    _direct(case, plain, _numerics_2d(), n_steps=3, verbose=True, modules=mods)
    lines = _step_lines(capsys.readouterr().out)
    assert len(lines) == 3
    for ln in lines:
        assert _LINE_1C.match(ln), ln


def test_injector_switch(sandbox, tmp_path):
    """A configured run (``run_tracking``) with the module ``outcomes``
    (``surface: to_surfaced``), ``mode.track_failure_reason: true`` and the
    test injector rule "lon >= 5.05": a particle is ALIVE while its recorded
    longitude is below 5.05 and SURFACED from the record of the step it
    crosses on, then drifts on with the flow at ``z = 0``, with the reason
    SURFACE_HIT; the store's status column shows the switch.

    Mutants: the injector selecting nothing, or the loop not wrapping the step
    (SURFACED particles stop): red."""
    registry.register_module(Outcomes)
    inject_statuses(sandbox, ("surfaced", lambda lon, lat, z: lon >= 5.05))
    cfg = synth.case_2d_config(tmp_path, n_particles=6, n_steps=16, track_failure_reason=True)
    cfg = dataclasses.replace(cfg, modules={"outcomes": {"surface": "to_surfaced"}})
    tracking.run_tracking(cfg)
    import xarray as xr
    with xr.open_dataset(tmp_path / "out.nc", decode_times=False) as ds:
        dims = ds["status"].dims
        status = ds["status"].values
        lon = ds["lon"].values
        z = ds["z"].values
        reason = ds["failure_reason"].values
    assert dims == ("trajectory", "time")
    surfaced = status == S.SURFACED
    np.testing.assert_array_equal(surfaced, lon >= 5.05)
    assert np.all(status[~surfaced] == S.ALIVE)
    assert np.all(z[surfaced] == 0.0)
    switched = [p for p in range(status.shape[0])
                if not surfaced[p, 0] and surfaced[p, -1]]
    assert switched, "no particle crosses 5.05 during the run"
    for p in range(status.shape[0]):
        if surfaced[p].any():
            assert np.all(np.diff(lon[p][surfaced[p]]) > 0.0)   # drifts on
    assert np.all(reason[surfaced] == int(StatusReason.SURFACE_HIT))
    assert np.all(reason[~surfaced] == int(StatusReason.NONE))
