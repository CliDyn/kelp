"""In-run statistics: row properties on crossings and logged horizon crossings.

Tests cover:
- :func:`kelp.statistics.items.event_property` interpolation and exact endpoint
  handling at ``frac`` 0 and 1;
- ``log_properties`` on ``crossings`` (analytic linear field in space and time,
  sampling only particles that emit a row in the step, BEACHED step ends,
  dataset units and velocity units, empty list, format-1 compatibility);
- ``log`` and ``log_properties`` on ``horizon_crossings`` (unnamed stream with
  empty subkey, columns and ``ordinal == 0``, canonical order ``(particle, g)``,
  rows kept outside configured areas, backward direction keeping physical flow
  sign, format-1 compatibility without ``log``).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import open_statistics
from kelp.statistics.base import Bracket, StepFields
from kelp.statistics.config import parse_statistics
from kelp.statistics.store import read_record
from kelp.tracking import run_single_realization
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)

CROSSING_BASE_COLUMNS = [
    "particle", "line", "segment", "piece", "g", "frac", "ordinal",
    "direction", "lon", "lat", "z",
]
HORIZON_BASE_COLUMNS = [
    "particle", "g", "frac", "ordinal", "direction", "lon", "lat", "z",
]


def _euler(dt=3600.0, **kw):
    return NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True,
                          sample_interp="barycentric", **kw)


def _numerics_3d(**kw):
    return NumericsConfig(dt=1800.0, integrator="euler", uv_interp="barycentric",
                          w_interp="barycentric", sample_interp="barycentric",
                          temporal_interp=True, **kw)


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _parallel(name, lat, lon0=3.5, lon1=6.5, **kw):
    return {"name": name, "coords": [[lon0, lat], [lon1, lat]], **kw}


def _meridian(name, lon, lat0=3.5, lat1=6.5, **kw):
    return {"name": name, "coords": [[lon, lat0], [lon, lat1]], **kw}


def _crossings(name, by, lines, **kw):
    return {"name": name, "type": "crossings", "by": by, "lines": {"inline": lines}, **kw}


def _steady_3d(n_time, *, w=-2e-3, u=0.3, v=0.0, scalars=True):
    """3-D FESOM2 node case with steady velocity and optional linear scalars."""
    case = synth.case_3d(n_time=n_time, scalars=scalars)
    ds = case.ds.copy(deep=True)
    ds["unod"][:] = u
    ds["vnod"][:] = v
    ds["w"][:] = w
    return dataclasses.replace(case, ds=ds)


def _run(case, init_state, numerics, *, n_steps, direction=1, stats=None,
         particle_offset=0):
    """Run ``run_single_realization`` forwarding ``stats.read_vars()``."""
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1
    sample_vars = list(mode.sample_vars)
    if stats is not None:
        for name in stats.read_vars():
            if name not in sample_vars:
                sample_vars.append(name)
        stats.preflight(
            state=init_state, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
            sim_time_start=None, start_time_idx=start_time_idx,
            file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
            temporal_interp=True, dt=float(numerics.dt), direction=int(direction),
            start_step_i=0, n_steps=n_steps, particle_offset=particle_offset,
            realization_id=0)
    return run_single_realization(
        case.mesh, case.ds, case.reader, init_state, mode, numerics,
        start_time_idx=start_time_idx, n_steps=n_steps, n_time_total=n_time,
        verbose=False, temporal_interp=True, file_times=case.file_times,
        file_dt=case.file_dt, particle_offset=particle_offset,
        sample_vars=sample_vars or None, stats=stats)


def _all_rows(result, item):
    blocks = list(result.rows(item))
    if not blocks:
        return {}
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


# ---------------------------------------------------------------------------
# event_property helper
# ---------------------------------------------------------------------------

def test_frac_0_and_1_give_the_end_samples_exactly():
    from kelp.statistics.items import event_property

    assert event_property(np.array([1.1]), np.array([np.nan]), np.array([0.0]))[0] == 1.1
    assert event_property(np.array([np.nan]), np.array([2.2]), np.array([1.0]))[0] == 2.2
    assert np.isnan(event_property(np.array([1.1]), np.array([np.nan]), np.array([0.5]))[0])
    assert np.isnan(event_property(np.array([np.nan]), np.array([2.2]), np.array([0.5]))[0])
    assert np.isnan(event_property(np.array([np.nan]), np.array([2.2]), np.array([0.0]))[0])
    assert np.isnan(event_property(np.array([1.1]), np.array([np.nan]), np.array([1.0]))[0])
    got = event_property(np.array([10.0, 20.0]), np.array([14.0, 28.0]),
                         np.array([0.25, 0.75]))
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, [11.0, 26.0], rtol=0, atol=1e-15)
    empty = event_property(np.zeros(0), np.zeros(0), np.zeros(0))
    assert empty.dtype == np.float64 and empty.shape == (0,)


# ---------------------------------------------------------------------------
# Crossings: log_properties
# ---------------------------------------------------------------------------

def test_property_of_a_linear_field_at_the_event(tmp_path):
    # thetao = 10 + 0.5 * (lat - 5) + 2e-5 * t; particle crosses lat = 5.2 at frac = 0.4 of step 3
    dt = 3600.0
    v = 0.3
    dlat = dt * v / 111120.0
    case = synth.case_2d(n_time=8, u=0.0, v=v, scalars=True)
    init = _state([5.0], [5.2 - 3.4 * dlat])
    store = tmp_path / "stats.zarr"
    section = {
        "variables": ["thetao", "so"],
        "items": [_crossings("sec", ["line"], [_parallel("p52", 5.2)],
                             log=True, log_properties=["thetao", "so", "v"])],
    }
    num = _euler(dt=dt)
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=6,
                            numerics=num, output_path=str(store))
    assert stats.item("sec").sample_needs() == (frozenset({"thetao", "so", "v"}), True)
    _run(case, init, num, n_steps=6, stats=stats)

    res = open_statistics(str(store))
    rows = _all_rows(res, "sec")
    assert rows["g"].tolist() == [3]
    assert abs(rows["frac"][0] - 0.4) < 1e-12
    t_event = (3.0 + rows["frac"][0]) * dt
    want_t = 10.0 + 0.5 * 0.2 + 2e-5 * t_event
    want_s = 35.0 + 1e-5 * t_event
    assert abs(rows["prop_thetao"][0] - want_t) < 1e-11
    assert abs(rows["prop_so"][0] - want_s) < 1e-11
    assert abs(rows["prop_v"][0] - v) < 1e-12
    col_order = [c for c in rows if c != "time"]
    assert col_order == CROSSING_BASE_COLUMNS + ["prop_thetao", "prop_so", "prop_v"]


def test_rows_without_the_key_have_the_format1_columns(tmp_path):
    case = synth.case_2d(n_time=6, u=0.3, v=0.0, scalars=True)
    init = _state([4.995], [5.0])
    store = tmp_path / "stats.zarr"
    section = {"items": [_crossings("sec", ["line"], [_meridian("m5", 5.0)], log=True)]}
    num = _euler()
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=4,
                            numerics=num, output_path=str(store))
    assert stats.item("sec").sample_needs() == (frozenset(), False)
    assert stats.sample_needs == frozenset()
    assert list(stats.item("sec").stream_columns()) == CROSSING_BASE_COLUMNS
    _run(case, init, num, n_steps=4, stats=stats)

    res = open_statistics(str(store))
    rows = _all_rows(res, "sec")
    assert [c for c in rows if c != "time"] == CROSSING_BASE_COLUMNS


def test_only_particles_with_a_row_are_sampled(tmp_path):
    # 5 particles: 0 crosses in step 0; 2 crosses twice in step 0 (two close lines);
    # 4 crosses a line whose depth_range excludes it -> dropped, must not be sampled;
    # 1 and 3 cross nothing.
    case = _steady_3d(n_time=6, u=0.3, v=0.0, w=0.0, scalars=True)
    num = _numerics_3d()
    dlon = num.dt * 0.3 / (np.cos(np.deg2rad(5.0)) * 111120.0)
    l_a = _meridian("a", 5.0 + 0.3 * dlon, 4.5, 5.5, depth_range=[0.0, 50.0])
    l_b = _meridian("b", 5.0 + 0.7 * dlon, 4.9, 5.3, depth_range=[0.0, 50.0])
    init = _state(
        [5.0, 4.2, 5.0, 4.4, 5.0],
        [4.7, 5.0, 5.1, 5.2, 4.8],
        [20.0, 20.0, 20.0, 20.0, 80.0],
    )
    dump = []
    store = tmp_path / "stats.zarr"
    section = {
        "variables": ["thetao"],
        "items": [_crossings("sec", ["line"], [l_a, l_b], log=True,
                             log_properties=["thetao"])],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=5, planned_steps=3,
                            numerics=num, output_path=str(store), sample_dump=dump)
    _run(case, init, num, n_steps=3, stats=stats)

    # Step 0 has rows for particles 0 (one crossing) and 2 (two crossings); steps 1 and 2 have none
    assert [rec["g"] for rec in dump] == [0, 0]
    assert {rec["where"] for rec in dump} == {"start", "end"}
    for rec in dump:
        assert rec["quantity"] == "thetao"
        assert rec["index"].tolist() == [0, 2]

    res = open_statistics(str(store))
    rows = _all_rows(res, "sec")
    assert rows["particle"].tolist() == [0, 2, 2]
    assert rows["ordinal"].tolist() == [0, 0, 1]
    for k in range(3):
        t_ev = (rows["g"][k] + rows["frac"][k]) * num.dt
        want = synth.linear_value("thetao", rows["lon"][k], rows["lat"][k], rows["z"][k], t_ev)
        assert abs(rows["prop_thetao"][k] - want) < 1e-11


def test_beached_end_gets_its_property(tmp_path):
    case = synth.case_2d(n_time=4, u=0.0, v=0.3, scalars=True)
    num = _euler()
    section = {
        "variables": ["thetao"],
        "items": [_crossings("sec", ["line"], [_parallel("p52", 5.2)],
                             log=True, log_properties=["thetao"])],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=3, planned_steps=1,
                            numerics=num)
    prev = _state([5.0, 5.0, 5.0], [5.16, 5.16, 5.16])
    post = prev.replace(
        lat=np.array([5.26, 5.26, 5.26]),
        status=np.array([BEACHED, ALIVE, OUTSIDE], dtype=prev.status.dtype),
        nearest_node=np.array([-1, -1, -1], dtype=np.int32),
    )
    stats.begin(mesh=case.mesh, state=prev, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(num.dt), direction=1,
                start_step_i=0, n_steps=1, particle_offset=0, realization_id=0)
    s0 = case.reader.read_velocities(case.ds, 0, case.mesh, case.mode, sample_vars=["thetao"])
    s1 = case.reader.read_velocities(case.ds, 1, case.mesh, case.mode, sample_vars=["thetao"])
    fields = StepFields(Bracket(s0, s0, 0.0), Bracket(s1, s1, 0.0), case.mesh, num)
    stats.update(prev, post, 0, fields=fields)

    rows = stats.item("sec").take_rows()
    assert rows["particle"].tolist() == [0, 1]  # BEACHED and ALIVE get rows; OUTSIDE does not
    want_frac = (5.2 - 5.16) / (5.26 - 5.16)
    want_t = synth.linear_value("thetao", 5.0, 5.2, 0.0, want_frac * num.dt)
    np.testing.assert_allclose(rows["prop_thetao"], [want_t, want_t], rtol=0, atol=1e-11)


# ---------------------------------------------------------------------------
# HorizonCrossings: log and log_properties
# ---------------------------------------------------------------------------

def test_horizon_rows(tmp_path):
    # w = -2e-3 (positive up in file -> +2e-3 m/s down), 3.6 m per 1800 s step.
    # Particle 0 starts at 18.2 m -> crosses z = 20.0 in step 0 at frac = 0.5 (inside box).
    # Particle 1 starts at 14.6 m -> crosses z = 20.0 in step 1 at frac = 0.5 (outside box).
    # Particle 2 starts at 19.1 m -> crosses z = 20.0 in step 0 at frac = 0.25 (inside box).
    # Order of steps: g=0 emits particles 0 and 2; g=1 emits particle 1.
    # Canonical order in the store: (particle, g) -> particle 0 (g=0), 1 (g=1), 2 (g=0).
    case = _steady_3d(n_time=8, w=-2e-3, u=0.3, v=0.0, scalars=True)
    num = _numerics_3d()
    init = _state([4.8, 4.2, 4.9], [5.0, 4.2, 5.2], [18.2, 14.6, 19.1])
    store = tmp_path / "h_stats.zarr"
    section = {
        "variables": ["thetao"],
        "items": [{
            "name": "h", "type": "horizon_crossings", "depth": 20.0,
            "by": ["direction"],
            "area": {"boxes": {"inner": [4.5, 5.5, 4.5, 5.5]}},
            "log": True, "log_properties": ["thetao", "w"],
        }],
    }
    dump = []
    stats = synth.stats_for(section, case, tmp_path, n_particles=3, planned_steps=4,
                            numerics=num, output_path=str(store), particle_offset=10,
                            sample_dump=dump)
    assert stats.item("h").sample_needs() == (frozenset({"thetao", "w"}), True)
    _run(case, init, num, n_steps=4, stats=stats, particle_offset=10)

    # Only particles with a horizon crossing in a step are sampled (steps 2 and 3 sample none)
    by_step = {(rec["g"], rec["where"], rec["quantity"]): rec["index"].tolist() for rec in dump}
    assert set(g for g, _, _ in by_step) == {0, 1}
    assert by_step[(0, "start", "thetao")] == [0, 2]
    assert by_step[(0, "end", "thetao")] == [0, 2]
    assert by_step[(1, "start", "thetao")] == [1]
    assert by_step[(1, "end", "thetao")] == [1]

    rec = read_record(str(store), 1)
    assert rec["streams"]["h"]["subkey"] == []
    res = open_statistics(str(store))
    # Particle 1 is outside the box: dense outside == 1, yet all 3 crossings have rows
    assert res.items["h"]["count"].values.tolist() == [2, 0]
    assert int(res.items["h"]["outside"].values) == 1
    rows = _all_rows(res, "h")
    assert [c for c in rows if c != "time"] == HORIZON_BASE_COLUMNS + ["prop_thetao", "prop_w"]
    assert rows["particle"].tolist() == [10, 11, 12]
    assert rows["g"].tolist() == [0, 1, 0]
    assert rows["ordinal"].tolist() == [0, 0, 0]
    assert rows["ordinal"].dtype == np.int32
    assert rows["direction"].tolist() == [0, 0, 0]
    assert rows["direction"].dtype == np.int8
    np.testing.assert_allclose(rows["frac"], [0.5, 0.5, 0.25], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows["z"], [20.0, 20.0, 20.0], rtol=0, atol=1e-12)
    for k in range(3):
        t_ev = (rows["g"][k] + rows["frac"][k]) * num.dt
        want_t = synth.linear_value("thetao", rows["lon"][k], rows["lat"][k], 20.0, t_ev)
        assert abs(rows["prop_thetao"][k] - want_t) < 1e-11
        assert abs(rows["prop_w"][k] - 2e-3) < 1e-12  # w positive down


def test_horizon_rows_backward_keeps_property_sign(tmp_path):
    case = _steady_3d(n_time=8, w=-2e-3, u=0.3, v=0.0, scalars=True)
    num = _numerics_3d()
    # Backward run: water moves down (+2e-3), so backward trajectory moves UP through 20 m
    init = _state([5.0], [5.0], [21.8])
    store = tmp_path / "hb.zarr"
    section = {
        "variables": ["thetao"],
        "items": [{
            "name": "h", "type": "horizon_crossings", "depth": 20.0,
            "by": ["direction"], "log": True, "log_properties": ["u", "w", "thetao"],
        }],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=4,
                            numerics=num, output_path=str(store))
    _run(case, init, num, n_steps=4, direction=-1, stats=stats)

    res = open_statistics(str(store))
    rows = _all_rows(res, "h")
    assert rows["g"].tolist() == [0]
    assert rows["direction"].tolist() == [0]           # physical direction: downward
    assert abs(rows["prop_u"][0] - 0.3) < 1e-12        # physical flow sign unchanged
    assert abs(rows["prop_w"][0] - 2e-3) < 1e-12       # physical w positive down
    t_ev = case.file_times[-1] - (rows["g"][0] + rows["frac"][0]) * num.dt
    want_t = synth.linear_value("thetao", rows["lon"][0], rows["lat"][0], 20.0, t_ev)
    assert abs(rows["prop_thetao"][0] - want_t) < 1e-11


def test_horizon_without_log_has_no_stream_or_sample_needs(tmp_path):
    case = _steady_3d(n_time=6, w=-2e-3, scalars=False)
    num = _numerics_3d()
    store = tmp_path / "h_nolog.zarr"
    section = {"items": [{"name": "h", "type": "horizon_crossings", "depth": 20.0,
                          "by": ["direction"]}]}
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=3,
                            numerics=num, output_path=str(store))
    item = stats.item("h")
    assert item.streams() == {}
    assert item.stream_columns() is None
    assert item.take_rows() is None
    assert item.sample_needs() == (frozenset(), False)
    assert stats.sample_needs == frozenset()
    _run(case, _state([4.8], [5.0], [18.2]), num, n_steps=3, stats=stats)

    rec = read_record(str(store), 1)
    assert "h" not in rec.get("streams", {})
    assert "h" not in rec.get("rows", {})
    res = open_statistics(str(store))
    assert "log_properties" not in res.items["h"].attrs


# ---------------------------------------------------------------------------
# Refusal, units and attribute rules
# ---------------------------------------------------------------------------

def test_log_properties_without_log_is_refused(tmp_path):
    sec_c = {
        "variables": ["thetao"],
        "items": [_crossings("sec", ["line"], [_meridian("m", 5.0)],
                             log=False, log_properties=["thetao"])],
    }
    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.log_properties.*log: true"):
        parse_statistics(sec_c, tmp_path)

    sec_h = {
        "variables": ["thetao"],
        "items": [{"name": "h", "type": "horizon_crossings", "depth": 20.0,
                   "by": ["direction"], "log_properties": ["thetao"]}],
    }
    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.log_properties.*log: true"):
        parse_statistics(sec_h, tmp_path)


def test_property_units_come_from_the_dataset(tmp_path):
    case = _steady_3d(n_time=6, w=-2e-3, scalars=True)
    # Add a scalar without a ``units`` attribute to verify None
    ds = case.ds.copy(deep=True)
    ds["tracer"] = (ds["thetao"].dims, np.ones_like(ds["thetao"].values))
    case = dataclasses.replace(case, ds=ds)
    num = _numerics_3d()
    store = tmp_path / "units.zarr"
    section = {
        "variables": ["thetao", "tracer"],
        "items": [
            _crossings("sec", ["line"], [_meridian("m", 5.05, 4.5, 5.5)],
                       log=True, log_properties=["thetao", "u", "w", "tracer"]),
            {"name": "h", "type": "horizon_crossings", "depth": 20.0, "by": ["direction"],
             "log": True, "log_properties": ["thetao", "v", "tracer"]},
        ],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=3,
                            numerics=num, output_path=str(store))
    _run(case, _state([5.0], [5.0], [18.2]), num, n_steps=3, stats=stats)

    res = open_statistics(str(store))
    assert res.items["sec"].attrs["log_properties"] == [
        ["thetao", "degC"], ["u", "m s-1"], ["w", "m s-1"], ["tracer", None],
    ]
    assert res.items["h"].attrs["log_properties"] == [
        ["thetao", "degC"], ["v", "m s-1"], ["tracer", None],
    ]


def test_format1_crossings_group_has_no_new_attribute(tmp_path):
    case = synth.case_2d(n_time=6, u=0.3, v=0.0)
    num = _euler()
    store = tmp_path / "f1.zarr"
    section = {"items": [_crossings("sec", ["line"], [_meridian("m", 5.0)], log=True)]}
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=3,
                            numerics=num, output_path=str(store))
    _run(case, _state([4.995], [5.0]), num, n_steps=3, stats=stats)

    res = open_statistics(str(store))
    assert "log_properties" not in res.items["sec"].attrs
    assert res.attrs["kelp_statistics_format"] == 1


def test_empty_log_properties_needs_no_samples_and_writes_empty_attr(tmp_path):
    case = _steady_3d(n_time=6, w=-2e-3, scalars=False)
    num = _numerics_3d()
    store = tmp_path / "empty_props.zarr"
    section = {
        "items": [
            _crossings("sec", ["line"], [_meridian("m", 5.01, 4.5, 5.5)],
                       log=True, log_properties=[]),
            {"name": "h", "type": "horizon_crossings", "depth": 20.0, "by": ["direction"],
             "log": True, "log_properties": []},
        ],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=3,
                            numerics=num, output_path=str(store))
    assert stats.item("sec").sample_needs() == (frozenset(), False)
    assert stats.item("h").sample_needs() == (frozenset(), False)
    assert stats.sample_needs == frozenset()
    _run(case, _state([5.0], [5.0], [18.2]), num, n_steps=3, stats=stats)

    res = open_statistics(str(store))
    assert res.attrs["kelp_statistics_format"] == 2
    assert res.items["sec"].attrs["log_properties"] == []
    assert res.items["h"].attrs["log_properties"] == []
    assert [c for c in _all_rows(res, "sec") if c != "time"] == CROSSING_BASE_COLUMNS
    assert [c for c in _all_rows(res, "h") if c != "time"] == HORIZON_BASE_COLUMNS
