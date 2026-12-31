"""In-run statistics: derived scalars (``statistics.derived``, TEOS-10 sigma2).

Tests cover:
- the theta units rule: ``K``, ``kelvin``, ``Kelvin`` (minus 273.15) and the
  degree-Celsius spellings (as is) are accepted, anything else or no ``units``
  attribute is refused before any output and by ``kelp info``; the salinity
  units are not read (``1e-3`` or ``psu``);
- ``StepView.sample`` of a derived name: sigma2 of the cached samples of its
  inputs, cached per end, bit for bit independent of the batch and of
  ``sample_many``;
- a derived name as a row property, a ``sums`` quantity and an ``along_path``
  extremum, with the units ``kg m-3``;
- the read set (``StatisticsSet.read_vars``) holds the inputs, never the
  derived name; the sampler memory counts the inputs of a derived name.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.particles import make_state
from kelp.statistics import collection, open_statistics
from kelp.statistics.base import Bracket, StepFields, StepView
from kelp.statistics.config import parse_statistics
from kelp.statistics.eos import sigma2_teos10
from tests import _stats_synth as synth

KELVIN = 273.15
DERIVED = {"sigma2": {"formula": "sigma2_teos10", "theta": "thetao", "salinity": "so"}}
QUANTA = {"sigma2": {"quantum": 1e-5, "max": 50.0}}
VALID_THETA = ("K", "kelvin", "Kelvin", "degC", "deg_C", "degree_C", "degrees_C", "degree_Celsius",
               "degrees_Celsius", "celsius", "Celsius", "C", "grad C", "°C")


def _numerics(dt=3600.0):
    return NumericsConfig(dt=float(dt), integrator="euler", temporal_interp=True,
                          sample_interp="barycentric")


def _case(*, theta_units="K", salinity_units="1e-3", n_time=8, u=0.0, v=0.3):
    """:func:`synth.case_2d` with scalars, theta written in the given units
    (kelvin values for the kelvin spellings, the Celsius values otherwise;
    ``None`` drops the attribute) and the salinity with ``salinity_units``."""
    case = synth.case_2d(n_time=n_time, u=u, v=v, scalars=True)
    ds = case.ds.copy(deep=True)
    if theta_units in ("K", "kelvin", "Kelvin"):
        ds["thetao"] = ds["thetao"] + KELVIN
    ds["thetao"].attrs = {} if theta_units is None else {"units": theta_units}
    ds["so"].attrs = {} if salinity_units is None else {"units": salinity_units}
    return dataclasses.replace(case, ds=ds)


def _crossings(**kw):
    return {"name": "sec", "type": "crossings", "by": ["line"],
            "lines": {"inline": [{"name": "p52", "coords": [[3.5, 5.2], [6.5, 5.2]]}]},
            "log": True, **kw}


def _section(items, **top):
    return {"variables": ["thetao", "so"], "derived": DERIVED, "items": items, **top}


def _state(lon, lat):
    return make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))


def _rows(res, item):
    blocks = list(res.rows(item))
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def _run(case, init, numerics, *, n_steps, stats):
    """``run_single_realization`` from record 0 with ``stats.read_vars()`` read."""
    from kelp.tracking import run_single_realization

    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(numerics.dt), direction=1, start_step_i=0, n_steps=n_steps,
        particle_offset=0, realization_id=0)
    sample_vars = list(case.mode.sample_vars or []) + [
        n for n in stats.read_vars() if n not in (case.mode.sample_vars or [])]
    return run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, numerics, start_time_idx=0,
        n_steps=n_steps, n_time_total=n_time, verbose=False, temporal_interp=True,
        file_times=case.file_times, file_dt=case.file_dt, sample_vars=sample_vars or None,
        stats=stats)


def _crossing_run(tmp_path, case, *, name="stats.zarr", dump=None, n_steps=6, props=None,
                  data=None):
    """One particle crossing the parallel 5.2 at frac 0.4 of step 3 (``data``:
    the configuration's ``data`` section, default none)."""
    dt = 3600.0
    dlat = dt * 0.3 / 111120.0
    init = _state([5.0], [5.2 - 3.4 * dlat])
    store = tmp_path / name
    num = _numerics(dt)
    section = _section([_crossings(log_properties=props or ["sigma2"])])
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=n_steps,
                            numerics=num, output_path=str(store), sample_dump=dump,
                            data=data)
    _run(case, init, num, n_steps=n_steps, stats=stats)
    return stats, open_statistics(str(store))


# ---------------------------------------------------------------------------
# Units of theta
# ---------------------------------------------------------------------------

def test_theta_units_of_the_documented_stores(tmp_path):
    # theta in kelvin with units "K", salinity with units "1e-3": accepted, and the
    # sigma2 of the rows equals that of the same temperatures in degrees Celsius
    _, res_k = _crossing_run(tmp_path, _case(theta_units="K", salinity_units="1e-3"),
                             name="k.zarr")
    _, res_c = _crossing_run(tmp_path, _case(theta_units="degC", salinity_units="psu"),
                             name="c.zarr")
    sk = _rows(res_k, "sec")["prop_sigma2"]
    sc = _rows(res_c, "sec")["prop_sigma2"]
    assert sk.size == 1 and np.isfinite(sk).all()
    # the kelvin values round once more (t + 273.15 - 273.15): equal to that rounding
    np.testing.assert_allclose(sk, sc, rtol=0, atol=1e-11)
    # theta 10 + 0.5 * 0.2 + 2e-5 t degC and S 35 + 1e-5 t at the event: the row
    # interpolates sigma2 of the step ends linearly, which differs from sigma2 of the
    # event's values by the curvature of the equation of state over one step (~1e-5)
    t_event = 3.4 * 3600.0
    want = sigma2_teos10(np.array([10.1 + 2e-5 * t_event]), np.array([35.0 + 1e-5 * t_event]))
    np.testing.assert_allclose(sc, want, rtol=0, atol=1e-4)


@pytest.mark.parametrize("units", VALID_THETA)
def test_every_theta_spelling_resolves_its_offset(tmp_path, units):
    case = _case(theta_units=units)
    stats = parse_statistics(_section([_crossings(log_properties=["sigma2"])]), tmp_path)
    got = collection._resolve_derived(stats, case.ds)
    want = KELVIN if units in ("K", "kelvin", "Kelvin") else 0.0
    assert got == {"sigma2": ("thetao", "so", want)}


def test_fesom2_temp_in_C_is_accepted(tmp_path):
    """FESOM2 writes ``temp`` with ``units = "C"``: accepted as degrees
    Celsius, the rows equal those of ``degC``, ``kelp info`` names it."""
    from kelp.statistics.config import info_lines

    def fesom2_names(case):
        return dataclasses.replace(case, ds=case.ds.rename({"thetao": "temp", "so": "salt"}))

    derived = {"sigma2": {"formula": "sigma2_teos10", "theta": "temp", "salinity": "salt"}}
    dt = 3600.0
    dlat = dt * 0.3 / 111120.0
    num = _numerics(dt)
    section = {"variables": ["temp", "salt"], "derived": derived,
               "items": [_crossings(log_properties=["sigma2"])]}
    rows = {}
    for units in ("C", "degC"):
        case = fesom2_names(_case(theta_units=units))
        store = tmp_path / f"{units}.zarr"
        stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=6,
                                numerics=num, output_path=str(store))
        _run(case, _state([5.0], [5.2 - 3.4 * dlat]), num, n_steps=6, stats=stats)
        rows[units] = _rows(open_statistics(str(store)), "sec")["prop_sigma2"]
    assert rows["C"].size == 1 and np.isfinite(rows["C"]).all()
    assert rows["C"].tobytes() == rows["degC"].tobytes()
    case = fesom2_names(_case(theta_units="C"))
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    data=DataConfig(), time=TimeConfig(n_steps=6),
                    statistics=parse_statistics(section, tmp_path))
    lines = info_lines(cfg, case.ds)
    assert any("of temp [C] and salt, kg m-3" in ln for ln in lines), lines


def test_theta_units_kelvin_and_celsius(tmp_path):
    _, res_k = _crossing_run(tmp_path, _case(theta_units="kelvin"), name="k.zarr")
    _, res_c = _crossing_run(tmp_path, _case(theta_units="degree_Celsius"), name="c.zarr")
    sk = _rows(res_k, "sec")["prop_sigma2"]
    sc = _rows(res_c, "sec")["prop_sigma2"]
    assert np.isfinite(sc).all() and 30.0 < float(sc[0]) < 40.0
    np.testing.assert_allclose(sk, sc, rtol=0, atol=1e-11)


@pytest.mark.parametrize("units,shown", [("degF", "has units 'degF'"),
                                         (None, "has no units attribute")])
def test_theta_units_refused(tmp_path, units, shown):
    from kelp.statistics.config import info_lines

    case = _case(theta_units=units)
    store = tmp_path / "refused.zarr"
    section = _section([_crossings(log_properties=["sigma2"])])
    with pytest.raises(ValueError) as exc:
        synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=4,
                        numerics=_numerics(), output_path=str(store))
    msg = str(exc.value)
    assert msg.startswith(f"statistics.derived.sigma2.theta: variable thetao {shown}; "
                          "valid: K, kelvin, Kelvin, degC, deg_C, degree_C, degrees_C, degree_Celsius, "
                          "degrees_Celsius, celsius, Celsius"), msg
    assert not store.exists()
    # kelp info refuses it with the same message
    cfg = AppConfig(mode=case.mode, numerics=_numerics(), mesh=MeshConfig(type="fesom2"),
                    data=DataConfig(), time=TimeConfig(n_steps=4),
                    statistics=parse_statistics(section, tmp_path))
    with pytest.raises(ValueError) as exc_info:
        info_lines(cfg, case.ds)
    assert str(exc_info.value) == msg
    # without an open dataset the configuration alone decides nothing about units
    collection._config_refusals(cfg.statistics, cfg.mode, cfg.numerics, None)


# ---------------------------------------------------------------------------
# StepView.sample of a derived name
# ---------------------------------------------------------------------------

def test_derived_sigma2_in_row_properties(tmp_path):
    dump = []
    stats, res = _crossing_run(tmp_path, _case(theta_units="K"), dump=dump)
    rows = _rows(res, "sec")
    assert rows["g"].tolist() == [3]
    frac = rows["frac"]
    assert abs(frac[0] - 0.4) < 1e-12
    # the derived name is answered from its inputs: the sampler sees thetao and so only
    assert {rec["quantity"] for rec in dump} == {"thetao", "so"}

    def hand(q, where):
        (rec,) = [r for r in dump if r["quantity"] == q and r["where"] == where]
        assert rec["g"] == 3 and rec["index"].tolist() == [0]
        return rec["value"]

    from kelp.statistics.field_events import _event_property
    s0 = sigma2_teos10(hand("thetao", "start") - KELVIN, hand("so", "start"))
    s1 = sigma2_teos10(hand("thetao", "end") - KELVIN, hand("so", "end"))
    assert s0[0] != s1[0]
    want = _event_property(s0, s1, frac)
    assert rows["prop_sigma2"].tobytes() == want.tobytes()


def _bound_views(tmp_path, n=120, theta_units="K"):
    """A begun set with a derived sigma2 and a bound sampler on step 0 of
    ``n`` particles; returns a factory of fresh step views (empty caches)."""
    case = _case(theta_units=theta_units, u=0.2, v=0.1)
    num = _numerics()
    rng = np.random.default_rng(7)
    lon = rng.uniform(3.6, 6.4, n)
    lat = rng.uniform(3.6, 6.4, n)
    section = _section([_crossings(log_properties=["sigma2"])])
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=1,
                            numerics=num)
    prev = _state(lon, lat)
    post = prev.replace(lon=lon + 0.01, lat=lat + 0.005)
    stats.begin(mesh=case.mesh, state=prev, mode=case.mode, numerics=num, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(num.dt), direction=1, start_step_i=0,
                n_steps=1, particle_offset=0, realization_id=0)
    assert dict(stats.ctx.derived) == {"sigma2": ("thetao", "so", KELVIN)}
    s0 = case.reader.read_velocities(case.ds, 0, case.mesh, case.mode,
                                     sample_vars=["thetao", "so"])
    s1 = case.reader.read_velocities(case.ds, 1, case.mesh, case.mode,
                                     sample_vars=["thetao", "so"])
    fields = StepFields(Bracket(s0, s1, 0.25), Bracket(s0, s1, 0.75), case.mesh, num)
    stats._sampler.bind(0, prev, post, fields)

    def view():
        return StepView(0, stats.ctx, prev, post, prev.lon, prev.lat, post.lon, post.lat,
                        sampler=stats._sampler)
    return view, n


def test_derived_sample_is_independent_of_the_batch(tmp_path):
    view, n = _bound_views(tmp_path)
    k = 37
    alone = np.zeros(n, dtype=bool)
    alone[k] = True
    batch = np.zeros(n, dtype=bool)
    batch[:100] = True
    for where in ("start", "end"):
        a = view().sample("sigma2", where, alone)
        b = view().sample("sigma2", where, batch)
        many = view().sample_many(["thetao", "sigma2", "so", "u"], where, batch)
        # the derived name after its inputs were cached in the same view
        v = view()
        v.sample("thetao", where, alone)
        v.sample("so", where, batch)
        d = v.sample("sigma2", where, batch)
        # a second call of a covered particle answers from the cache
        e = v.sample("sigma2", where, alone)
        assert np.isfinite(a[k])
        for got in (b, many["sigma2"], d, e):
            assert got[k].tobytes() == a[k].tobytes()
        assert np.isnan(a[~alone]).all() and np.isnan(b[~batch]).all()
        assert many["sigma2"].tobytes() == b.tobytes() == d.tobytes()
        # and sigma2 of the inputs as the view samples them
        t = view().sample("thetao", where, batch)
        s = view().sample("so", where, batch)
        want = sigma2_teos10(t[batch] - KELVIN, s[batch])
        assert b[batch].tobytes() == want.tobytes()
    # the two ends are cached apart
    v = view()
    start = v.sample("sigma2", "start", batch)
    end = v.sample("sigma2", "end", batch)
    assert not np.array_equal(start[batch], end[batch])


def test_derived_not_in_read_set(tmp_path):
    case = _case()
    section = _section([_crossings(log_properties=["sigma2"])])
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=4,
                            numerics=_numerics())
    assert stats.read_vars() == ["thetao", "so"]
    assert "sigma2" not in stats.read_vars()
    assert stats.sample_needs == frozenset({"sigma2"})


def test_sampler_bytes_count_derived_inputs(tmp_path):
    n = 3
    case = _case()
    num = _numerics()
    section = _section([{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                         "quantities": ["sigma2"]}],
                       grids={"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
                       quantities=QUANTA)
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=2,
                            numerics=num)
    assert stats.sample_needs == frozenset({"sigma2"})
    init = _state([4.5, 5.0, 5.5], [4.5, 5.0, 5.5])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=int(case.ds.sizes["time"]), on_exhausted="stop", temporal_interp=True,
        dt=float(num.dt), direction=1, start_step_i=0, n_steps=2, particle_offset=0,
        realization_id=0)
    # sigma2, thetao and so: three sampled names of 16 B per particle
    assert stats._memory_kw["sampler_bytes"] == 16 * 3 * n


# ---------------------------------------------------------------------------
# Units and consumers of a derived name
# ---------------------------------------------------------------------------

def _sums_and_extrema_run(tmp_path, dump):
    case = _case(theta_units="K", u=0.2, v=0.1)
    num = _numerics()
    init = _state([4.6, 5.2], [4.7, 5.1])
    store = tmp_path / "se.zarr"
    section = _section(
        [_crossings(log_properties=["sigma2", "thetao"]),
         {"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
          "quantities": ["sigma2"]},
         {"name": "ext", "type": "along_path", "extrema": ["sigma2"]}],
        grids={"g": {"lonlat": {"lon": [3.0, 7.0, 4.0], "lat": [3.0, 7.0, 4.0]}}},
        quantities=QUANTA)
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=1,
                            numerics=num, output_path=str(store), sample_dump=dump)
    _run(case, init, num, n_steps=1, stats=stats)
    return open_statistics(str(store))


def test_derived_units_attribute(tmp_path):
    res = _sums_and_extrema_run(tmp_path, [])
    assert res.items["sec"].attrs["log_properties"] == [["sigma2", "kg m-3"],
                                                         ["thetao", "K"]]
    assert res.items["s"].attrs["quantities"]["sigma2"]["units"] == "kg m-3"
    assert res.items["ext"].attrs["extrema_units"]["sigma2"] == "kg m-3"


def test_derived_in_sums_and_extrema(tmp_path):
    dump = []
    res = _sums_and_extrema_run(tmp_path, dump)

    def hand(q, where):
        recs = [r for r in dump if r["quantity"] == q and r["where"] == where]
        val = np.full(2, np.nan)
        for r in recs:
            val[r["index"]] = r["value"]
        return val

    s_start = sigma2_teos10(hand("thetao", "start") - KELVIN, hand("so", "start"))
    s_end = sigma2_teos10(hand("thetao", "end") - KELVIN, hand("so", "end"))
    assert np.isfinite(s_start).all() and np.isfinite(s_end).all()
    # along_path: the release instant (n = 0) and the step end (n = 1)
    t = res.table("ext")
    for p in range(2):
        lo, hi = sorted([(s_start[p], 0), (s_end[p], 1)])
        assert (float(t["min_sigma2"][p]), int(t["min_n_sigma2"][p])) == lo
        assert (float(t["max_sigma2"][p]), int(t["max_n_sigma2"][p])) == hi
    # sums: the step-end values in units of the quantum
    s = res.items["s"]
    assert int(s["n"].sum()) == 2
    assert int(s["sum_sigma2"].sum()) == int(np.rint(s_end / 1e-5).astype(np.int64).sum())
