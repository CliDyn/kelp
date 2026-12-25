"""In-run statistics: the item contract, the set, preflight and the step hook.

A test-local item ``_Probe`` stores copies of the ``StepView`` fields of
every call.  Without a ``statistics`` set the run must be the run of the
source before the hook: ``test_dormant_matches_the_base_baseline`` compares
it with ``tests/data/statistics_dormant_baseline.json``
(``tests/_gen_statistics_dormant_baseline.py``).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import weakref
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import BeachingConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import clock as sclock
from kelp.statistics.base import (Accumulator, DenseArray, ResolvedInputs, Statistic,
                                  check_headroom, register_item)
from kelp.statistics.collection import resolve_inputs
from kelp.statistics.config import ItemSpec, parse_statistics
from tests import _gen_statistics_dormant_baseline as gen
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise, env_fingerprint

BASELINE = Path(__file__).resolve().parent / "data" / "statistics_dormant_baseline.json"
ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
_FIELDS = ("status0", "status1", "reason1", "lon0", "lat0", "z0", "lon1", "lat1", "z1", "moved")


@register_item("test_probe")
class _Probe(Statistic):
    """Stores a copy of every ``StepView`` field per call."""

    def __init__(self, spec, inputs):
        super().__init__(spec, inputs)
        self.calls = []
        self.ctx = None

    def sample_spec(self):
        n = int(self.spec.options.get("every_steps", 1))
        return (n, self.spec.options.get("every_steps_origin")) if n > 1 else None

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"calls": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("calls", 1, 1)]

    def start(self, ctx, state_in):
        self.ctx = ctx
        self._n = np.zeros((), dtype=np.int64)

    def update(self, view):
        rec = {"g": view.g}
        for k in _FIELDS:
            a = getattr(view, k)
            rec[k] = None if a is None else np.array(a, copy=True)
        self.calls.append(rec)
        self._n += 1

    def commit(self):
        return {"calls": DenseArray(self._n.copy(), ())}


def _probe_config(tmp_path, options=None, **section):
    """A parsed section whose one item is the probe (the parser knows no
    probe type: a parsed ``failures`` item is replaced)."""
    raw = {"items": [{"name": "probe", "type": "failures", "by": []}], **section}
    parsed = parse_statistics(raw, Path(tmp_path))
    return dataclasses.replace(parsed, items=(
        ItemSpec(name="probe", type="test_probe", options=dict(options or {})),))


def _probe_set(case, tmp_path, *, n_particles, planned_steps, numerics, options=None,
               section=None, **kw):
    cfg = _probe_config(tmp_path, options, **(section or {}))
    return synth.stats_for(cfg, case, tmp_path, n_particles=n_particles,
                           planned_steps=planned_steps, numerics=numerics, **kw)


def _euler(**kw):
    return NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, **kw)


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _preflight_kw(case, state, numerics, *, n_steps, direction=1, sim_time_start=None,
                  start_step_i=0, ds=None, temporal_interp=True):
    n_time = int(case.ds.sizes["time"])
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    return dict(state=state, mesh=case.mesh, mode=mode, numerics=numerics,
                ds=case.ds if ds is None else ds, sim_time_start=sim_time_start,
                start_time_idx=0 if direction > 0 else n_time - 1,
                file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
                temporal_interp=temporal_interp, dt=float(numerics.dt), direction=direction,
                start_step_i=start_step_i, n_steps=n_steps, particle_offset=0,
                realization_id=0)


def _canon(obj):
    """Canonical JSON text (NaN attributes compare equal)."""
    return json.dumps(obj, sort_keys=True)


# ---------------------------------------------------------------------------
# Without statistics: the run of the source before the hook
# ---------------------------------------------------------------------------

#: the lines a run prints about its particles since the baseline, and how often in one call
#: of ``runs`` realizations
_SINCE = {"  Seeds:             6, of them 0 outside the mesh\n": lambda runs: 1,
          "  Velocity:          u = u, v = v (vel.nc)\n": lambda runs: 1,
          "  Particles at end:  alive 6\n": lambda runs: runs}
#: the line of the run's instants: one, or one for the first and one for the last realization
_INSTANTS = re.compile(r"  Run(:| \d+ of \d+:) .* steps; records at their stamps \(instant\)\n")


def _without_the_later_lines(text, runs):
    """``text`` without the lines of :data:`_SINCE`, each found as often as it must be."""
    lines = text.splitlines(keepends=True)
    for line, times in _SINCE.items():
        assert lines.count(line) == times(runs), (line, text)
    assert sum(bool(_INSTANTS.fullmatch(x)) for x in lines) == runs, text
    return "".join(x for x in lines if x not in _SINCE and not _INSTANTS.fullmatch(x))


@pytest.mark.parametrize("name", sorted(gen.CASES))
def test_dormant_matches_the_base_baseline(name, tmp_path):
    base = json.loads(BASELINE.read_text())
    want = base["cases"][name]
    got = json.loads(json.dumps(gen.run_case(name, str(tmp_path))))
    assert _without_the_later_lines(got["stdout"], gen.CASES[name][1]) == want["stdout"]
    assert sorted(got["files"]) == sorted(want["files"])
    for fname, w in want["files"].items():
        g = got["files"][fname]
        layout = {k: (v["dims"], v["dtype"], v["shape"]) for k, v in g["vars"].items()}
        assert layout == {k: (v["dims"], v["dtype"], v["shape"]) for k, v in w["vars"].items()}, fname
        assert _canon(g["attrs"]) == _canon(w["attrs"]), fname
        assert _canon(g["var_attrs"]) == _canon(w["var_attrs"]), fname
    if gen.CASES[name][1] == 2:      # each realization's own start record
        starts = [got["files"][f]["attrs"]["start_time_idx"] for f in sorted(got["files"])]
        assert starts == [0, 2]
    stray = [p for p in os.listdir(tmp_path)
             if p.endswith("_stats.zarr") or p.endswith("_restart.nc")]
    assert stray == []
    if json.loads(json.dumps(env_fingerprint())) != base["env"]:
        pytest.skip("per-variable hashes not compared: this environment differs from the "
                    "baseline's (tests/_bitwise.env_fingerprint); layout, attributes and "
                    "printed lines matched")
    for fname, w in want["files"].items():
        for var, v in w["vars"].items():
            assert got["files"][fname]["vars"][var]["sha256"] == v["sha256"], (fname, var)


# ---------------------------------------------------------------------------
# With statistics: the trajectories are untouched
# ---------------------------------------------------------------------------

def _beaching_case():
    """The case of ``tests/_gen_golden_3d.py::_beaching_resuspension_rk2``
    (forward): a shallow strip falls dry and rewets."""
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0]
    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth)
    lon = np.concatenate([np.repeat([5.22, 5.3, 5.45, 5.6], 3),
                          np.repeat([4.3, 4.7], 4), [5.97, 5.985] * 2])
    lat = np.concatenate([np.tile([4.6, 5.0, 5.4], 4),
                          np.tile([4.3, 4.8, 5.2, 5.7], 2), [4.4, 4.4, 5.6, 5.6]])
    z = np.concatenate([np.tile([0.2, 0.5, 0.8], 4),
                        np.tile([5.0, 30.0, 60.0, 85.0], 2), [20.0] * 4])
    beach = BeachingConfig(
        enabled=True, criteria=["depth", "stochastic"], depth_min=0.3, use_eta=True,
        t_beach=10800.0, resuspension="auto_or_stochastic", t_resuspend=7200.0,
        min_wet_steps=1, seed=4242)
    numerics = NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, beaching=beach)
    return case, _init_state(case.mesh, lon, lat, z), numerics, 14


def _euler_2d_case():
    case = synth.case_2d(n_time=8)
    init = _state([3.6, 4.2, 5.0, 5.9, 6.3], [3.7, 4.4, 5.1, 6.2, 4.9])
    return case, init, _euler(), 7


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
@pytest.mark.parametrize("kind", ["2d_euler", "3d_rk2_beaching"])
def test_trajectories_untouched_with_statistics(kind, ext, tmp_path):
    case, init, numerics, n_steps = (_euler_2d_case() if kind == "2d_euler"
                                     else _beaching_case())
    plain = tmp_path / f"plain{ext}"
    synth.run(case, init, numerics, n_steps=n_steps, path=plain, checkpoint_freq=3)
    stats = _probe_set(case, tmp_path, n_particles=init.n_particles, planned_steps=n_steps,
                       numerics=numerics)
    with_stats = tmp_path / f"stats{ext}"
    synth.run(case, init, numerics, n_steps=n_steps, path=with_stats, checkpoint_freq=3,
              stats=stats, restart_path=str(tmp_path / f"stats_restart{ext}.nc"))
    assert len(stats.item("probe").calls) == n_steps
    a, b = gen.read_file(str(with_stats)), gen.read_file(str(plain))
    assert sorted(a["vars"]) == sorted(b["vars"])
    assert _canon(a["attrs"]) == _canon(b["attrs"])
    assert _canon(a["var_attrs"]) == _canon(b["var_attrs"])
    for name in b["vars"]:
        assert a["vars"][name]["dims"] == b["vars"][name]["dims"], name
        assert_bitwise(a["vars"][name]["data"], b["vars"][name]["data"], name)


# ---------------------------------------------------------------------------
# The status contract: which pair of states the hook sees
# ---------------------------------------------------------------------------

def test_hook_sees_pre_step_after_activation(tmp_path):
    case = synth.case_2d(n_time=8)
    numerics = _euler()
    init = _state([4.0, 4.5, 5.0], [4.0, 4.5, 5.0], [0.0, 0.0, 0.0],
                  release_step=np.array([0, 2, 0], dtype=np.int32),
                  status=np.array([ALIVE, NOT_RELEASED, ALIVE], dtype=np.int32))
    stats = _probe_set(case, tmp_path, n_particles=3, planned_steps=5, numerics=numerics)
    synth.run(case, init, numerics, n_steps=5, stats=stats)
    calls = stats.item("probe").calls
    assert [c["g"] for c in calls] == [0, 1, 2, 3, 4]
    for c in calls[:2]:
        assert c["status0"][1] == NOT_RELEASED
        assert c["status1"][1] == NOT_RELEASED
    c2 = calls[2]
    assert c2["status0"][1] == ALIVE
    assert (c2["lon0"][1], c2["lat0"][1], c2["z0"][1]) == (4.5, 4.5, 0.0)
    assert c2["moved"][1] and c2["lon1"][1] > 4.5
    assert not calls[1]["moved"][1]


def test_hook_sees_post_hook_state(tmp_path):
    case, init, numerics, n_steps = _beaching_case()
    stats = _probe_set(case, tmp_path, n_particles=init.n_particles,
                       planned_steps=n_steps, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=n_steps, stats=stats)["record"].to_arrays()
    status = rec["status"]                                  # (T, P), every step recorded
    calls = stats.item("probe").calls
    hits = np.argwhere(status == BEACHED)
    assert hits.size, "the case must beach a particle"
    g, p = (int(x) for x in hits[0])
    assert calls[g]["g"] == g
    assert calls[g]["status1"][p] == BEACHED
    assert calls[g]["status0"][p] == ALIVE
    for k in range(n_steps):
        assert_bitwise(calls[k]["status1"], status[k].astype(calls[k]["status1"].dtype),
                       f"status1 of step {k}")


def test_hook_runs_every_step(tmp_path):
    case = synth.case_2d(n_time=32)
    numerics = _euler(output_freq=24)
    init = _state([4.0, 5.0], [4.0, 5.0])
    stats = _probe_set(case, tmp_path, n_particles=2, planned_steps=30, numerics=numerics)
    synth.run(case, init, numerics, n_steps=30, stats=stats)
    assert [c["g"] for c in stats.item("probe").calls] == list(range(30))


def test_geographic_view_under_rotation(tmp_path):
    from kelp.core.rotation import euler_matrix
    from kelp.statistics.grids import geographic_positions
    from kelp.tracking import _geo_view_for_record
    case = synth.case_2d(n_time=8)
    m = case.mesh
    m.rotation_angles = (50.0, 15.0, -90.0)
    # the mesh is taken as given in the rotated frame; identity vector factors
    # (the reader rotates u/v with them on a rotated mesh)
    m._vec_rot_factors = {"node": (np.ones(m.n_nodes), np.zeros(m.n_nodes)),
                          "element": (np.ones(m.n_elements), np.zeros(m.n_elements))}
    numerics = _euler()
    init = _state([4.0, 5.0, 6.0], [4.5, 5.0, 5.5])
    stats = _probe_set(case, tmp_path, n_particles=3, planned_steps=6, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=6, stats=stats)["record"].to_arrays()
    calls = stats.item("probe").calls
    assert len(calls) == 6
    R = euler_matrix(*m.rotation_angles)
    for g, c in enumerate(calls):
        # the record holds the writer's conversion: equal to rounding, not in bits
        np.testing.assert_allclose(c["lon1"], rec["lon"][g], rtol=0.0, atol=1e-9,
                                   err_msg=f"lon1 of step {g}")
        np.testing.assert_allclose(c["lat1"], rec["lat"][g], rtol=0.0, atol=1e-9,
                                   err_msg=f"lat1 of step {g}")
    # a direct update: the view is the per-particle conversion of the two
    # states, the states are not touched
    # positions where the two conversions round differently in both states,
    # so the bitwise check below tells geographic_positions from
    # unrotate_lonlat at each of the two call sites
    prev = _state([4.01, 5.01, 6.01], [4.48, 4.98, 5.48])
    nxt = prev.replace(lon=prev.lon + 0.01, lat=prev.lat - 0.02)
    from kelp.core.rotation import unrotate_lonlat
    for tag, st in (("prev", prev), ("state", nxt)):
        a_lon, a_lat = unrotate_lonlat(st.lon, st.lat, R)
        b_lon, b_lat = geographic_positions(st.lon, st.lat, R)
        assert not (np.array_equal(a_lon, b_lon) and np.array_equal(a_lat, b_lat)), \
            f"{tag}: the case must separate the two conversions"
    keep = {k: np.array(getattr(s, k), copy=True)
            for s, k in ((prev, "lon"), (prev, "lat"))}
    keep.update({"nlon": nxt.lon.copy(), "nlat": nxt.lat.copy()})
    stats.update(prev, nxt, 6)
    last = stats.item("probe").calls[-1]
    for tag, st in (("0", prev), ("1", nxt)):
        lon_k, lat_k = geographic_positions(st.lon, st.lat, R)
        assert_bitwise(last["lon" + tag], lon_k, "lon" + tag)
        assert_bitwise(last["lat" + tag], lat_k, "lat" + tag)
        geo = _geo_view_for_record(st, case.mesh)
        np.testing.assert_allclose(last["lon" + tag], geo.lon, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(last["lat" + tag], geo.lat, rtol=0.0, atol=1e-9)
    assert_bitwise(prev.lon, keep["lon"], "prev.lon")
    assert_bitwise(prev.lat, keep["lat"], "prev.lat")
    assert_bitwise(nxt.lon, keep["nlon"], "state.lon")
    assert_bitwise(nxt.lat, keep["nlat"], "state.lat")
    assert not np.array_equal(last["lon1"], nxt.lon)       # geographic, not the frame


def test_rotated_release_positions_do_not_depend_on_the_batch():
    """A shard of one particle sees the release position the whole run sees
    (the cohort key ``release_label`` is read at it)."""
    from types import SimpleNamespace

    from kelp.core.rotation import FESOM2_ANGLES, euler_matrix
    from kelp.statistics.collection import _release_positions
    from kelp.statistics.grids import geographic_positions
    lon, lat = np.meshgrid(np.linspace(-179.0, 179.0, 64), np.linspace(-89.0, 89.0, 64))
    lon, lat = lon.ravel().copy(), lat.ravel().copy()
    mesh = SimpleNamespace(rotation_angles=FESOM2_ANGLES)

    def released(a, b):
        return _state(a, b, release_lon=a.copy(), release_lat=b.copy())

    whole = _release_positions(released(lon, lat), mesh, None)
    want = geographic_positions(lon, lat, euler_matrix(*FESOM2_ANGLES))
    assert_bitwise(whole[0], want[0], "release lon")
    assert_bitwise(whole[1], want[1], "release lat")
    for i in range(0, lon.size, 37):
        alone = _release_positions(released(lon[i:i + 1], lat[i:i + 1]), mesh, None)
        assert_bitwise(alone[0], whole[0][i:i + 1], f"release lon of particle {i} alone")
        assert_bitwise(alone[1], whole[1][i:i + 1], f"release lat of particle {i} alone")
    rest = _release_positions(released(lon[1:], lat[1:]), mesh, None)
    assert_bitwise(rest[0], whole[0][1:], "release lon of the shard [1:]")
    assert_bitwise(rest[1], whole[1][1:], "release lat of the shard [1:]")


# ---------------------------------------------------------------------------
# The statistics clock is the record clock
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["record_start", "between_records", "discrete", "backward"])
def test_statistics_clock_is_the_record_clock(variant, tmp_path):
    from kelp.tracking import run_single_realization
    case = synth.case_2d(n_time=8)
    init = _state([4.0, 5.0, 6.0], [4.5, 5.0, 5.5])
    n_steps = 5
    if variant == "discrete":
        numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=False)
        stats = _probe_set(case, tmp_path, n_particles=3, planned_steps=n_steps,
                           numerics=numerics)
        kw = _preflight_kw(case, init, numerics, n_steps=n_steps, temporal_interp=False)
        stats.preflight(**kw)
        rec = run_single_realization(
            case.mesh, case.ds, case.reader, init, kw["mode"], numerics,
            start_time_idx=0, n_steps=n_steps, n_time_total=8, temporal_interp=False,
            file_times=case.file_times, stats=stats).to_arrays()
    else:
        numerics = _euler()
        direction = -1 if variant == "backward" else 1
        sim_time_start = (case.file_times[1] + 1800.0 if variant == "between_records"
                          else None)
        stats = _probe_set(case, tmp_path, n_particles=3, planned_steps=n_steps,
                           numerics=numerics)
        rec = synth.run(case, init, numerics, n_steps=n_steps, direction=direction,
                        stats=stats, sim_time_start=sim_time_start)["record"].to_arrays()
    times = rec["time"]
    assert times.size == n_steps
    for g in range(n_steps):
        assert_bitwise(np.float64(stats.plan.clock.step_end(g)), times[g], f"step end {g}")
    if variant == "between_records":
        assert stats.plan.clock.t_g0 == case.file_times[1] + 1800.0
    assert stats.ctx is not None


# ---------------------------------------------------------------------------
# Preflight and begin
# ---------------------------------------------------------------------------

def test_preflight_does_every_check(tmp_path):
    numerics = _euler()
    plain = synth.case_2d(n_time=10)
    dated = synth.case_2d(n_time=10, calendar="proleptic_gregorian")
    init6 = _state(np.linspace(4.0, 6.0, 6), np.full(6, 5.0))

    # a calendar window, and a call whose dataset has no epoch
    stats = _probe_set(dated, tmp_path, n_particles=6, planned_steps=8, numerics=numerics,
                       section={"windows": {"daily": {"every": "1D"}}})
    with pytest.raises(ValueError, match="needs a calendar axis"):
        stats.preflight(**_preflight_kw(plain, init6, numerics, n_steps=8))
    assert stats.plan is None

    # every_steps: 2 on a run that starts half past the hour
    stats = _probe_set(plain, tmp_path, n_particles=6, planned_steps=8, numerics=numerics,
                       options={"every_steps": 2})
    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.every_steps: 2"):
        stats.preflight(**_preflight_kw(plain, init6, numerics, n_steps=8,
                                        sim_time_start=plain.file_times[0] + 1800.0))

    # the int64 bound over a declared scope
    stats = _probe_set(plain, tmp_path, n_particles=6, planned_steps=8, numerics=numerics,
                       section={"headroom": {"particles": 2 ** 40, "steps": 2 ** 23}})
    with pytest.raises(ValueError, match=r"probe.*calls.*2\*\*63"):
        stats.preflight(**_preflight_kw(plain, init6, numerics, n_steps=8))

    # each axis of the scope on its own
    stats = _probe_set(plain, tmp_path, n_particles=6, planned_steps=8, numerics=numerics,
                       section={"headroom": {"particles": 3, "steps": 100}})
    with pytest.raises(ValueError, match=r"headroom\.particles"):
        stats.preflight(**_preflight_kw(plain, init6, numerics, n_steps=8))
    stats = _probe_set(plain, tmp_path, n_particles=6, planned_steps=8, numerics=numerics,
                       section={"headroom": {"particles": 100, "steps": 4}})
    with pytest.raises(ValueError, match=r"headroom\.steps"):
        stats.preflight(**_preflight_kw(plain, init6, numerics, n_steps=8))


def _begin_kw(case, state, numerics, plan, *, t_g0=None):
    return dict(mesh=case.mesh, state=state, mode=case.mode, numerics=numerics,
                t_g0=plan.clock.t_g0 if t_g0 is None else t_g0, on_axis=True, epoch=None,
                dt=float(numerics.dt), direction=1, start_step_i=0, n_steps=plan.n_steps,
                particle_offset=0, realization_id=0)


def test_begin_reuses_preflight(tmp_path, monkeypatch):
    case = synth.case_2d(n_time=10)
    # release depths are 3-D only (a 2-D run is refused): the mode says 3-D,
    # which preflight and begin read; no step is made on the flat mesh
    case = dataclasses.replace(case, mode=dataclasses.replace(case.mode, Fdrift3D=True))
    numerics = _euler()
    init = _state([4.0, 5.0, 6.0], [5.0, 5.0, 5.0], [0.0, 10.0, 0.0])
    section = {"windows": {"quarter": {"every_days": 0.25}},
               "cohorts": {"by": ["release_depth"]}}

    def build():
        s = _probe_set(case, tmp_path, n_particles=3, planned_steps=6, numerics=numerics,
                       options={"every_steps": 2}, section=section)
        s.preflight(**_preflight_kw(case, init, numerics, n_steps=6))
        return s

    stats = build()
    assert stats.plan.phases == {"probe": 0}
    assert list(stats.plan.windows) == ["quarter"]

    def boom(*a, **k):
        raise AssertionError("begin resolved again")
    with monkeypatch.context() as m:
        m.setattr(sclock, "resolve_windows", boom)
        m.setattr(sclock, "sample_phase", boom)
        stats.begin(**_begin_kw(case, init, numerics, stats.plan))
    assert stats.ctx is not None
    assert stats.ctx.windows is stats.plan.windows

    stats = build()
    t0 = stats.plan.clock.t_g0
    off = float(np.nextafter(t0, np.inf))
    with pytest.raises(RuntimeError) as err:
        stats.begin(**_begin_kw(case, init, numerics, stats.plan, t_g0=off))
    assert float.hex(t0) in str(err.value) and float.hex(off) in str(err.value)

    stats = build()
    other = init.replace(z=np.array([0.0, 20.0, 0.0]))
    with pytest.raises(RuntimeError, match="cohort table"):
        stats.begin(**_begin_kw(case, other, numerics, stats.plan))


def _arrays_in(obj, seen=None, depth=0):
    """Every numpy array reachable from ``obj`` (attributes, mappings, sequences)."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 6:
        return []
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        out = [obj]
        while isinstance(out[-1].base, np.ndarray):      # what a view keeps alive
            out.append(out[-1].base)
        return out
    if isinstance(obj, (str, bytes, int, float, bool, type(None))):
        return []
    out = []
    if isinstance(obj, dict) or hasattr(obj, "items") and callable(obj.items):
        try:
            for v in obj.values():
                out += _arrays_in(v, seen, depth + 1)
        except TypeError:
            pass
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            out += _arrays_in(v, seen, depth + 1)
    if hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            out += _arrays_in(v, seen, depth + 1)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            out += _arrays_in(getattr(obj, f.name), seen, depth + 1)
    return out


def test_preflight_keeps_no_particle_arrays(tmp_path):
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    n = 10_000
    rng = np.random.default_rng(3)
    init = _state(rng.uniform(4.0, 6.0, n), rng.uniform(4.0, 6.0, n),
                  release_step=(np.arange(n) % 3).astype(np.int32),
                  status=np.where(np.arange(n) % 3 == 0, ALIVE, NOT_RELEASED).astype(np.int32))
    stats = _probe_set(case, tmp_path, n_particles=n, planned_steps=6, numerics=numerics,
                       section={"cohorts": {"by": ["release_time"]},
                                "windows": {"quarter": {"every_days": 0.25}}})
    stats.preflight(**_preflight_kw(case, init, numerics, n_steps=6))
    assert stats.ctx is None
    for where, obj in (("plan", stats.plan), ("set", stats)):
        big = [a.shape for a in _arrays_in(obj) if n in a.shape]
        assert big == [], f"{where} keeps arrays of particle length: {big}"
    assert stats.plan.nbytes_plan < 100_000
    assert stats.plan.cohort_table["release_step"].tolist() == [0, 1, 2]
    stats.begin(**_begin_kw(case, init, numerics, stats.plan))
    assert stats.ctx is not None and stats.ctx.cohort.shape == (n,)


def test_cohorts_from_the_state_before_the_run(tmp_path):
    case = synth.case_3d(n_time=8)
    numerics = _euler(uv_interp="barycentric", w_interp="barycentric")
    z = np.array([10.0, 30.0, 10.0])
    rs = np.array([0, 0, 2], dtype=np.int32)
    init = _state([4.8, 5.0, 5.2], [5.0, 5.1, 4.9], z, release_step=rs,
                  status=np.array([ALIVE, ALIVE, NOT_RELEASED], dtype=np.int32))
    section = {"cohorts": {"by": ["release_time", "release_depth"]}}
    stats = _probe_set(case, tmp_path, n_particles=3, planned_steps=4, numerics=numerics,
                       section=section)
    stats.preflight(**_preflight_kw(case, init, numerics, n_steps=4))
    clock = stats.plan.clock
    index, table = sclock.cohort_table(rs, z, None, stats.cfg.cohorts, clock)
    assert sorted(stats.plan.cohort_table) == sorted(table)
    for k in table:
        assert_bitwise(stats.plan.cohort_table[k], table[k], k)
    synth.run(case, init, numerics, n_steps=4, stats=stats, preflight=False)
    assert_bitwise(stats.ctx.cohort, index, "cohort")
    assert_bitwise(stats.ctx.release_step, np.array([0, 0, 2], dtype=np.int64), "release_step")

    # a periodic window: the release label is the label of the folded seed
    flat = synth.case_2d(n_time=8)
    numerics = _euler(periodic_lon=(3.5, 6.5))
    init = _state([6.8, 6.0], [5.0, 5.0])         # 6.8 lies in the ghost band: -> 3.8
    section = {"grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "labels": {"sides": {"grid": "g", "boxes": {"west": [3.0, 5.0, 3.0, 7.0],
                                                          "east": [5.0, 7.0, 3.0, 7.0]}}},
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "sides"}}}
    stats = _probe_set(flat, tmp_path, n_particles=2, planned_steps=3, numerics=numerics,
                       section=section)
    stats.preflight(**_preflight_kw(flat, init, numerics, n_steps=3))
    assert stats.plan.cohort_table["release_label"].tolist() == [0, 1]
    synth.run(flat, init, numerics, n_steps=3, stats=stats, preflight=False)
    assert stats.ctx.cohort.tolist() == [0, 1]


def test_headroom_bound():
    one = [("presence", Accumulator("count", 1, 1))]
    with pytest.raises(ValueError, match="presence"):
        check_headroom(one, run_particles=10, run_steps=10, scope_particles=2 ** 40,
                       scope_steps=2 ** 23)
    check_headroom(one, run_particles=10, run_steps=10, scope_particles=2 ** 40,
                   scope_steps=2 ** 23 - 1)
    check_headroom([("sections", Accumulator("count", 68_000, 1))], run_particles=10,
                   run_steps=10, scope_particles=20_000_000, scope_steps=9000)


def test_unknown_item_type_refused(tmp_path):
    case = synth.case_2d(n_time=8)
    cfg = dataclasses.replace(_probe_config(tmp_path), items=(
        ItemSpec(name="x", type="no_such_type"),))
    with pytest.raises(ValueError, match="unknown item type 'no_such_type'"):
        synth.stats_for(cfg, case, tmp_path, n_particles=2, planned_steps=4,
                        numerics=_euler())


def test_resume_without_state_refused(tmp_path):
    case = synth.case_2d(n_time=12)
    numerics = _euler()
    init = _state([4.0, 5.0], [5.0, 5.0])
    stats = _probe_set(case, tmp_path, n_particles=2, planned_steps=10, numerics=numerics,
                       start_step_i=5)
    with pytest.raises(ValueError, match="restart"):
        stats.preflight(**_preflight_kw(case, init, numerics, n_steps=5, start_step_i=5))
    assert stats.plan is None


def test_builder_refusals(tmp_path):
    flat = synth.case_2d(n_time=8)
    deep = synth.case_3d(n_time=8)
    line = {"inline": [{"name": "a", "coords": [[5.0, 3.0], [5.0, 7.0]]}]}

    def build(case, section, numerics):
        return synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                               numerics=numerics)
    with pytest.raises(ValueError, match=r"items\[0\]\.by: depth needs a 3-D run"):
        build(flat, {"depth_bins": {"d": [0, 10, 100]},
                     "items": [{"name": "c", "type": "counts", "by": ["depth"],
                                "depth_bins": "d"}]}, _euler())
    with pytest.raises(ValueError, match="crossings.*periodic_lon"):
        build(flat, {"items": [{"name": "s", "type": "crossings", "by": ["line"],
                                "lines": line}]}, _euler(periodic_lon=(3.5, 6.5)))
    with pytest.raises(ValueError, match="horizon_crossings.*periodic_lat"):
        build(deep, {"items": [{"name": "h", "type": "horizon_crossings", "depth": 20.0,
                                "by": ["direction"]}]}, _euler(periodic_lat=(4.6, 5.4)))
    with pytest.raises(ValueError, match=r"windows\.daily.*calendar"):
        build(flat, {"windows": {"daily": {"every": "1D"}},
                     "items": [{"name": "c", "type": "counts", "by": ["window"],
                                "window": "daily"}]}, _euler())


def test_inputs_are_shared(tmp_path):
    case = synth.case_2d(n_time=8)
    raw = {"grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
           "labels": {"sides": {"grid": "g", "boxes": {"west": [3.0, 5.0, 3.0, 7.0]}}},
           "items": [{"name": "sec", "type": "crossings", "by": ["line"],
                      "lines": {"inline": [{"name": "a", "coords": [[5.0, 3.0], [5.0, 7.0]]}]}}]}
    parsed = parse_statistics(raw, tmp_path)
    inputs = resolve_inputs(parsed)
    probe_cfg = dataclasses.replace(parsed, items=(ItemSpec(name="probe", type="test_probe"),))
    s1 = synth.stats_for(probe_cfg, case, tmp_path, n_particles=2, planned_steps=4,
                         numerics=_euler(), inputs=inputs)
    s2 = synth.stats_for(probe_cfg, case, tmp_path, n_particles=2, planned_steps=4,
                         numerics=_euler(), inputs=inputs, realization_id=1)
    assert s1.inputs is inputs and s2.inputs is inputs
    assert s1.inputs.labels["sides"] is s2.inputs.labels["sides"]
    assert s1.inputs.line_sets["sec"] is s2.inputs.line_sets["sec"]
    assert isinstance(inputs, ResolvedInputs) and inputs.nbytes > 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        inputs.labels = {}
    with pytest.raises(TypeError):
        inputs.labels["other"] = None


def test_view_arrays_are_read_only(tmp_path):
    case = synth.case_2d(n_time=8)
    numerics = _euler()
    init = _state([4.0, 5.0], [5.0, 5.0])
    seen = []

    class _Writer(_Probe):
        def update(self, view):
            seen.append(view)
            for k in ("status0", "status1", "lon0", "lat0", "z0", "lon1", "lat1", "z1"):
                with pytest.raises(ValueError):
                    getattr(view, k)[0] = 0
    register_item("test_writer")(_Writer)
    cfg = dataclasses.replace(_probe_config(tmp_path), items=(
        ItemSpec(name="w", type="test_writer"),))
    stats = synth.stats_for(cfg, case, tmp_path, n_particles=2, planned_steps=2,
                            numerics=numerics)
    synth.run(case, init, numerics, n_steps=2, stats=stats)
    assert len(seen) == 2


def test_scatter_add_counts_nonnegative_indices():
    from kelp.statistics.base import scatter_add
    acc = np.zeros((2, 3), dtype=np.int64)
    scatter_add(acc, np.array([0, 5, 5, -1, 3], dtype=np.int64))
    assert acc.tolist() == [[1, 0, 0], [1, 0, 2]]
    with pytest.raises(IndexError):
        scatter_add(acc, np.array([6], dtype=np.int64))


def test_scatter_add_weighted():
    from kelp.statistics.base import scatter_add
    acc = np.zeros(4, dtype=np.int64)
    scatter_add(acc, np.array([0, 2, 2, -1, 3], dtype=np.int64),
                np.array([5, -2, 7, 100, 0], dtype=np.int64))
    assert acc.tolist() == [5, 0, 5, 0]
    with pytest.raises(TypeError, match="weights must be int64"):
        scatter_add(acc, np.array([0], dtype=np.int64), np.array([1.0]))
    with pytest.raises(ValueError, match="shape"):
        scatter_add(acc, np.array([0, 1], dtype=np.int64), np.array([1], dtype=np.int64))
    with pytest.raises(IndexError, match="index 4 at position 1"):
        scatter_add(acc, np.array([1, 4, 1], dtype=np.int64), np.array([3, 9, 3], dtype=np.int64))
    assert acc.tolist() == [5, 3, 5, 0]                    # the entries before it are added


def test_verbose_line_names_the_statistics_phase(tmp_path, capsys):
    case = synth.case_2d(n_time=8)
    numerics = _euler()
    init = _state([4.0, 5.0], [5.0, 5.0])
    synth.run(case, init, numerics, n_steps=2, verbose=True)
    plain = capsys.readouterr().out
    assert "stat=" not in plain                            # step lines and the summary alike
    assert len([ln for ln in plain.splitlines() if "Phases (mean ms):" in ln]) == 1
    stats =_probe_set(case, tmp_path, n_particles=2, planned_steps=2, numerics=numerics)
    synth.run(case, init, numerics, n_steps=2, verbose=True, stats=stats)
    out = capsys.readouterr().out
    steps = [ln for ln in out.splitlines() if ln.lstrip().startswith("step ")]
    assert len(steps) == 2 and all(re.search(r" stat=\d+\.\d rec=", ln) for ln in steps)
    # the timing summary at the end names the statistics phase too
    phases = [ln for ln in out.splitlines() if "Phases (mean ms):" in ln]
    assert len(phases) == 1 and re.search(r" beach=\d+\.\d  stat=\d+\.\d  rec=\d+\.\d$", phases[0])


# ---------------------------------------------------------------------------
# Review round 1
# ---------------------------------------------------------------------------

def test_empty_cohort_table_keeps_no_particle_buffer(tmp_path):
    # every seed outside the labelled boxes: an empty table that keeps nothing alive
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    n = 10_000
    rng = np.random.default_rng(5)
    init = _state(rng.uniform(5.2, 6.8, n), rng.uniform(3.2, 6.8, n),
                  release_step=(np.arange(n) % 3).astype(np.int32))
    section = {"grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "labels": {"west": {"grid": "g", "boxes": {"w": [3.0, 5.0, 3.0, 7.0]}}},
               "cohorts": {"by": ["release_time", "release_label"],
                           "release_label": {"labels": "west"}}}
    stats = _probe_set(case, tmp_path, n_particles=n, planned_steps=6, numerics=numerics,
                       section=section)
    stats.preflight(**_preflight_kw(case, init, numerics, n_steps=6))
    table = stats.plan.cohort_table
    assert sorted(table) == ["release_label", "release_step", "release_time"]
    for name, col in table.items():
        assert col.shape == (0,), name
        assert col.base is None, f"{name} keeps a buffer of {col.base.nbytes} bytes alive"
    kept = sum(a.nbytes for a in _arrays_in(stats.plan))
    assert kept < 100_000 and stats.plan.nbytes_plan < 100_000
    big = [a.shape for a in _arrays_in(stats) if n in a.shape]
    assert big == []


@register_item("test_shape_only")
class _ShapeOnly(Statistic):
    """Declares one huge dense array and allocates nothing (preflight only)."""
    SHAPE = (805306368, 64, 512, 512, 4096)            # product 3 * 2**64: wraps int64 to 0

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"count": (("cell", "depth", "window", "cohort", "age"), self.SHAPE)}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("count", 1, 1)]

    def start(self, ctx, state_in):
        raise AssertionError("not started in this test")

    def update(self, view):
        raise AssertionError("not updated in this test")

    def commit(self):
        return {}


def test_dense_bytes_do_not_wrap(tmp_path):
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    dense = 8 * math.prod(_ShapeOnly.SHAPE)
    init = _state([4.0, 4.5, 5.0, 5.5], [5.0, 5.0, 5.0, 5.0])
    # under the default cap: refused with the exact (unwrapped) byte count
    cfg = dataclasses.replace(_probe_config(tmp_path), items=(
        ItemSpec(name="huge", type="test_shape_only"),))
    stats = synth.stats_for(cfg, case, tmp_path, n_particles=4, planned_steps=6,
                            numerics=numerics)
    with pytest.raises(ValueError, match=f"huge.count {dense} B"):
        stats.preflight(**_preflight_kw(case, init, numerics, n_steps=6))
    # under a cap above it: the plan holds the exact sum
    cfg = dataclasses.replace(_probe_config(tmp_path, max_memory_gb=1e12), items=(
        ItemSpec(name="huge", type="test_shape_only"),))
    stats = synth.stats_for(cfg, case, tmp_path, n_particles=4, planned_steps=6,
                            numerics=numerics)
    stats.preflight(**_preflight_kw(case, init, numerics, n_steps=6))
    state = 8 * 4                                            # the release steps
    assert stats.plan.nbytes_working == (dense + 8 * 4       # dense + scratch (no keys)
                                         + 32 * 4            # prev_state
                                         + state             # per-particle state
                                         + state + dense)    # the checkpoint copies
    assert stats.plan.shapes["huge"]["count"][1] == _ShapeOnly.SHAPE


@pytest.mark.parametrize("with_stats", [False, True])
def test_dormant_run_drops_the_previous_state(with_stats, monkeypatch, tmp_path):
    # the loop holds no extra reference: the state a step started from is gone
    # when the next step starts, as before the hook (with statistics too: the
    # reference is dropped after the update)
    import kelp.tracking as tr
    case = synth.case_2d(n_time=8)
    numerics = _euler()
    init = _state([4.0, 4.5, 5.0], [4.5, 5.0, 5.5])
    stats = (_probe_set(case, tmp_path, n_particles=3, planned_steps=4, numerics=numerics)
             if with_stats else None)
    refs, alive = [], []
    real = tr.activate_released

    def spy(state, g):
        if refs:
            st, lon = refs[-1]
            alive.append((g, st() is not None, lon() is not None))
        out = real(state, g)
        refs.append((weakref.ref(out), weakref.ref(out.lon)))
        return out
    monkeypatch.setattr(tr, "activate_released", spy)
    synth.run(case, init, numerics, n_steps=4, stats=stats)
    assert [g for g, *_ in alive] == [1, 2, 3]
    assert alive == [(g, False, False) for g in (1, 2, 3)], alive


def test_begin_compares_bitwise_and_reason(tmp_path):
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    init = _state([4.0, 5.0, 6.0], [5.0, 5.0, 5.0])

    def build():
        s = _probe_set(case, tmp_path, n_particles=3, planned_steps=6, numerics=numerics)
        s.preflight(**_preflight_kw(case, init, numerics, n_steps=6))
        assert float.hex(s.plan.clock.t_g0) == "0x0.0p+0"
        return s
    stats = build()
    with pytest.raises(RuntimeError) as err:
        stats.begin(**_begin_kw(case, init, numerics, stats.plan, t_g0=-0.0))
    assert "-0x0.0p+0" in str(err.value) and stats.ctx is None
    stats = build()
    tracked = init.replace(failure_reason=np.zeros(3, dtype=np.int8))
    with pytest.raises(RuntimeError, match="track_reason"):
        stats.begin(**_begin_kw(case, tracked, numerics, stats.plan))
    assert stats.ctx is None and stats.item("probe").ctx is None


def test_headroom_each_factor_counts():
    for acc in (Accumulator("count", 2, 1), Accumulator("count", 1, 2)):
        with pytest.raises(ValueError, match="'item'"):
            check_headroom([("item", acc)], run_particles=1, run_steps=1,
                           scope_particles=2 ** 62, scope_steps=1)
    check_headroom([("item", Accumulator("count", 1, 1))], run_particles=1, run_steps=1,
                   scope_particles=2 ** 62, scope_steps=1)


def test_synth_passes_restart_path(tmp_path):
    # the helper hands restart_path to the engine, which refuses it without statistics
    case = synth.case_2d(n_time=8)
    with pytest.raises(ValueError, match="restart_path"):
        synth.run(case, _state([4.0], [5.0]), _euler(), n_steps=2, checkpoint_freq=1,
                  path=tmp_path / "t.nc", restart_path=str(tmp_path / "r.nc"))


def test_synth_cases_on_360_day():
    from kelp.readers import time_axis_epoch
    for c in (synth.case_2d(calendar="360_day"), synth.case_3d(calendar="360_day")):
        assert time_axis_epoch(c.ds) == ("seconds since 2001-01-30 00:00:00", "360_day")
    for cal in ("noleap", "proleptic_gregorian"):
        assert time_axis_epoch(synth.case_3d(calendar=cal).ds)[0] == \
            "seconds since 2001-01-31 00:00:00"
