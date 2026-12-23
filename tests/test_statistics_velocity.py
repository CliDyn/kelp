"""The velocity a configured run reads: ``kelp.statistics.sample_velocity`` and
``kelp.statistics.FlowSampler``.

The cases are the on-disk FESOM2 cases of ``_stats_synth`` with node
velocities (2-D, and a 3-D twin), whose fields the tests rewrite: linear in
longitude, latitude and time (barycentric interpolation reproduces them to
rounding), or quadratic in time where the time blend is the point.  The
run's own step-start sample is taken from a statistics set's sample dump of
a probe item.  The NEMO case is the on-disk 3-D C-grid box of
``tests/test_nemo_cgrid3d.py``.

The names under test are reached as ``kelp.statistics.<name>``, so this file
is collected on a source without them.  All data is synthetic.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus
from kelp.statistics.base import Accumulator, DenseArray, Statistic, register_item
from tests import _stats_synth as synth

T0 = synth.T0                       # first record: 2001-01-31T00:00
FILE_DT = synth.FILE_DT             # 3600 s
ALIVE = int(ParticleStatus.ALIVE)
#: points inside the 2-D mesh (3..7 degrees E and N), away from its edges
LON = np.array([4.7, 5.1, 5.3])
LAT = np.array([4.8, 5.2, 4.95])
#: the linear field: (a0, a_lon, a_lat, a_t) of a0 + a_lon (lon - 5) + a_lat (lat - 5) + a_t t
COEF = {"u": (0.1, 0.02, 0.0, 1e-5), "v": (-0.05, 0.0, 0.01, -2e-6)}


def _lin(name, lon, lat, t):
    a0, a_lon, a_lat, a_t = COEF[name]
    return (a0 + a_lon * (np.asarray(lon, dtype=np.float64) - 5.0)
            + a_lat * (np.asarray(lat, dtype=np.float64) - 5.0)
            + a_t * np.asarray(t, dtype=np.float64))


def _quad(name, lon, lat, t):
    """Uniform in space, quadratic in time."""
    t = np.asarray(t, dtype=np.float64)
    base = 0.2 if name == "u" else -0.1
    return base + 1e-9 * t * t + 0.0 * np.asarray(lon, dtype=np.float64)


def _rev(name, lon, lat, t):
    """A flow that reverses at every hourly record, plus 1e-9 m/s per record:
    the blend half-way between two records is a small difference of large
    values."""
    k = np.rint(np.asarray(t, dtype=np.float64) / FILE_DT)
    sign = np.where(k % 2 == 0, 1.0, -1.0)
    c = ((0.17 + 0.027 * (np.asarray(lon, dtype=np.float64) - 5.0)
          - 0.011 * (np.asarray(lat, dtype=np.float64) - 5.0))
         * (1.0 if name == "u" else 2.0))
    return sign * c + k * 1e-9


def _api():
    import kelp.statistics as ks
    return ks.sample_velocity, ks.FlowSampler


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def _write_field(path, field, *, shift=0.0, time=None, mesh3d=None):
    """Rewrite ``unod`` / ``vnod`` of the data file: ``field(name, lon, lat, t +
    shift)`` with ``t`` the file's seconds since its first stamp; ``time``
    replaces the time coordinate (values, attrs)."""
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as src:
        ds = src.load()
    t = np.asarray(ds["time"].values, dtype=np.float64)
    if mesh3d is None:
        gx, gy = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)
        lon, lat = gx.ravel(), gy.ravel()
        for name, var in (("u", "unod"), ("v", "vnod")):
            ds[var] = (("time", "nod2"), field(name, lon[None, :], lat[None, :],
                                               (t + shift)[:, None]))
    if time is not None:
        values, attrs = time
        ds = ds.drop_vars("time").assign_coords(time=("time", values, attrs))
    ds.to_netcdf(path)


def _cfg2d(tmp_path, *, field=_lin, n_time=8, shift=0.0, time=None, **overrides):
    """The 2-D node-velocity case on disk, started at :data:`T0` by date, with
    the field ``field``."""
    overrides.setdefault("start_date", T0)
    cfg = synth.case_2d_config(tmp_path, node_velocity=True, n_time=n_time, n_steps=4,
                               **overrides)
    _write_field(cfg.data.ncinput, field, shift=shift, time=time)
    return cfg


def _cfg3d(tmp_path, n_time=8):
    """The 3-D node case of the golden runs on disk (unod / vnod linear, by
    layer), started at :data:`T0`."""
    import xarray as xr
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests._fesom2_synth import write_meshdiag
    tmp = Path(tmp_path)
    tmp.mkdir(parents=True, exist_ok=True)
    case = synth.case_3d(n_time=n_time, node_velocity=True)
    mesh = case.mesh
    mesh_path = write_meshdiag(
        tmp / "fesom.mesh.diag.nc", "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes, dtype=np.int32) + 1),
        zbar=-np.asarray(mesh.sigma, dtype=np.float64),
        zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64))
    times = np.arange(n_time, dtype=np.float64) * FILE_DT
    ds = case.ds.copy(deep=True).assign_coords(
        time=("time", times, {"units": "seconds since 2001-01-31 00:00:00",
                              "calendar": "proleptic_gregorian"}))
    nc = tmp / "vel3d.nc"
    ds.to_netcdf(nc)
    (tmp / "seeds3d.dat").write_text("5.0 5.0 10.0\n")
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod",
                        var_w="w", var_eta="ssh"),
        numerics=NumericsConfig(dt=FILE_DT, integrator="rk2", uv_interp="barycentric",
                                w_interp="barycentric", temporal_interp=True),
        mesh=MeshConfig(type="fesom2", meshpath=str(mesh_path)),
        data=DataConfig(ncinput=str(nc), inicloud=str(tmp / "seeds3d.dat"),
                        output_path=str(tmp / "out3d.nc"), time_averaging="instant"),
        time=TimeConfig(start_date=T0, n_steps=4))
    sig = np.asarray(mesh.sigma, dtype=np.float64)
    return cfg, sig


def _spy_reads(monkeypatch, cfg):
    """Record the record indices the reader of ``cfg`` reads."""
    from kelp.readers import get_reader
    cls = get_reader(cfg.mesh.type)
    orig = cls.read_velocities
    calls = []

    def spy(ds, timestep, *a, **k):
        calls.append(int(timestep))
        return orig(ds, timestep, *a, **k)

    monkeypatch.setattr(cls, "read_velocities", staticmethod(spy))
    return calls


# ---------------------------------------------------------------------------
# The run's own step-start sample (a probe item and the set's sample dump)
# ---------------------------------------------------------------------------

@register_item("test_velocity_start_probe")
class _StartProbe(Statistic):
    """Samples u and v at the start of every step for the particles alive there."""

    def sample_needs(self):
        return frozenset({"u", "v"}), True

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"calls": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("calls", 1, 1)]

    def start(self, ctx, state_in):
        self._n = np.zeros((), dtype=np.int64)

    def update(self, view):
        m0 = np.asarray(view.status0) == ALIVE
        view.sample("u", "start", m0)
        view.sample("v", "start", m0)
        self._n += 1

    def commit(self):
        return {"calls": DenseArray(self._n.copy(), ())}


def _integrator_steps(cfg):
    """Run the configuration; returns ``[(state_in, state_out)]`` of every call of
    the run's step function (``state_out.u`` / ``v``: the velocity the step read
    at its start, in the step's sense)."""
    from contextlib import redirect_stdout
    from io import StringIO
    from unittest.mock import patch

    from kelp import tracking
    calls = []
    orig = tracking.get_integrator

    def get(name):
        step_fn = orig(name)

        def spy(st, *a, **k):
            out = step_fn(st, *a, **k)
            calls.append((st, out))
            return out
        return spy

    with patch.object(tracking, "get_integrator", get), redirect_stdout(StringIO()):
        tracking.run_tracking(cfg)
    return calls


def _run_step_uv(cfg, tmp_path, release_sec, step, lon=LON, lat=LAT):
    """The start velocity of the run's step ``step`` (its step function's own
    ``u`` / ``v``) for seeds at ``lon``, ``lat`` released at ``release_sec``."""
    tmp = Path(tmp_path)
    tmp.mkdir(parents=True, exist_ok=True)
    seeds = tmp / "seeds_release.dat"
    seeds.write_text("".join(f"{float(a)!r} {float(b)!r} 0.0 {float(release_sec)!r}\n"
                             for a, b in zip(lon, lat)))
    cfg = dataclasses.replace(
        cfg, data=dataclasses.replace(cfg.data, inicloud=str(seeds),
                                      output_path=str(tmp / "out_release.nc")),
        time=dataclasses.replace(cfg.time, n_steps=max(int(cfg.time.n_steps), step + 1)))
    st, out = _integrator_steps(cfg)[step]
    assert np.all(st.status == ParticleStatus.ALIVE)
    return out.u, out.v


def _run_start_samples(cfg, tmp_path, release_sec, n_steps):
    """Run the configuration with every seed of :data:`LON`, :data:`LAT` released
    at ``release_sec``; returns ``{g: (u, v)}`` of the step-start samples."""
    import inspect

    from kelp.core.mesh import apply_grid_hash_cell_rule, set_exact_nearest
    from kelp.core.release import build_release_state
    from kelp.readers import (_open_run_dataset, _prepare_dataset, _resolve_start_date,
                              extract_time_info, get_reader)
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import ItemSpec, parse_statistics
    from kelp.tracking import _maybe_rotate_seeds, run_single_realization

    reader = get_reader(cfg.mesh.type)
    mesh = (reader.load_mesh(cfg.mesh, mode_cfg=cfg.mode)
            if "mode_cfg" in inspect.signature(reader.load_mesh).parameters
            else reader.load_mesh(cfg.mesh))
    set_exact_nearest(mesh, bool(cfg.mesh.exact_nearest))
    apply_grid_hash_cell_rule(mesh, cfg.mesh.grid_hash_cell_rule)
    ds = _open_run_dataset(reader, mesh, cfg)
    try:
        _prepare_dataset(reader, mesh, ds, cfg.mode)
        ft, fdt = extract_time_info(ds)
        start_idx, t0 = _resolve_start_date(ds, cfg.time.start_date, ft, True)
        dt = float(cfg.numerics.dt)
        init = build_release_state(LON, LAT, np.zeros(LON.size), np.full(LON.size, release_sec),
                                   n_pulses=1, pulse_interval=0.0, dt=dt, start_step_i=0)
        init = _maybe_rotate_seeds(init, mesh)
        parsed = parse_statistics({"items": [{"name": "probe", "type": "failures", "by": []}]},
                                  Path(tmp_path))
        parsed = dataclasses.replace(parsed, items=(
            ItemSpec(name="probe", type="test_velocity_start_probe", options={}),))
        dump = []
        stats = build_statistics_set(dataclasses.replace(cfg, statistics=parsed), mesh, ds,
                                     n_particles=init.n_particles, particle_offset=0,
                                     planned_steps=n_steps,
                                     output_path=str(Path(tmp_path) / "probe_stats.zarr"),
                                     sample_dump=dump)
        n_time = int(ds.sizes["time"])
        stats.preflight(state=init, mesh=mesh, mode=cfg.mode, numerics=cfg.numerics, ds=ds,
                        sim_time_start=t0, start_time_idx=start_idx, file_times=ft,
                        n_time_total=n_time, on_exhausted="stop", temporal_interp=True, dt=dt,
                        direction=1, start_step_i=0, n_steps=n_steps, particle_offset=0,
                        realization_id=0)
        run_single_realization(mesh, ds, reader, init, cfg.mode, cfg.numerics,
                               start_time_idx=start_idx, n_steps=n_steps, n_time_total=n_time,
                               on_exhausted="stop", temporal_interp=True, file_times=ft,
                               file_dt=fdt, sim_time_start=t0, stats=stats)
    finally:
        ds.close()
    out = {}
    for e in dump:
        if e["where"] == "start" and e["quantity"] in ("u", "v"):
            full = np.full(LON.size, np.nan)
            full[e["index"]] = e["value"]
            out.setdefault(e["g"], {}).setdefault(e["quantity"], full)
    return {g: (d["u"], d["v"]) for g, d in out.items()}


# ---------------------------------------------------------------------------
# The instant
# ---------------------------------------------------------------------------

def test_linear_field_in_space_and_time(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, dt=FILE_DT / 4.0)
    rel = 1.25 * FILE_DT
    u, v = sample_velocity(cfg, LON, LAT, release_sec=rel)
    assert u.shape == v.shape == (3,) and u.dtype == np.float64
    np.testing.assert_allclose(u, _lin("u", LON, LAT, rel), rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, _lin("v", LON, LAT, rel), rtol=0, atol=1e-11)


def test_configuration_file_is_accepted_in_place_of_the_object(tmp_path):
    sample_velocity, _ = _api()
    yml = synth.case_2d_yaml(tmp_path, node_velocity=True, n_time=8, n_steps=4)
    _write_field(tmp_path / "vel.nc", _lin)
    u, v = sample_velocity(str(yml), LON, LAT, release_sec=2 * FILE_DT)
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 2 * FILE_DT), rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, _lin("v", LON, LAT, 2 * FILE_DT), rtol=0, atol=1e-11)


def test_release_offset_is_rounded_to_whole_steps(tmp_path):
    sample_velocity, FlowSampler = _api()
    cfg = _cfg2d(tmp_path)                                    # dt = 3600 s
    with FlowSampler(cfg) as fs:
        assert fs.release_instant(5300.0) == (1, 3600.0)
        u, _ = fs.velocity(LON, LAT, release_sec=5300.0)
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 3600.0), rtol=0, atol=1e-11)
    # the unrounded instant (5300 s) would differ by 1e-5 * 1700 s
    assert np.all(np.abs(u - _lin("u", LON, LAT, 5300.0)) > 1e-2)


def test_equals_the_runs_release_sample_on_a_record(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path)                                    # rk2, dt = file_dt
    rel = 2 * FILE_DT
    run = _run_start_samples(cfg, tmp_path / "run", rel, n_steps=4)
    u_run, v_run = run[2]
    assert 0 not in run and 1 not in run                      # released at step 2
    u, v = sample_velocity(cfg, LON, LAT, release_sec=rel)
    np.testing.assert_array_equal(u, u_run)
    np.testing.assert_array_equal(v, v_run)


def test_between_records_equals_the_run_bit_for_bit(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, dt=FILE_DT / 2.0)
    rel = 2.5 * FILE_DT                                       # r = 5, half way to record 3
    u_run, v_run = _run_step_uv(cfg, tmp_path / "run", rel, 5)
    u, v = sample_velocity(cfg, LON, LAT, release_sec=rel)
    np.testing.assert_array_equal(u, u_run)                  # the instant is the run's clock
    np.testing.assert_array_equal(v, v_run)
    # between the records: not the value of either record
    assert np.all(np.abs(u - _lin("u", LON, LAT, 2 * FILE_DT)) > 1e-3)


def test_backward_run_counts_the_instants_backward(tmp_path):
    _, FlowSampler = _api()
    cfg = _cfg2d(tmp_path, time_dir=-1.0, start_date="2001-01-31T05:00")
    t_start = 5 * FILE_DT
    with FlowSampler(cfg) as fs:
        assert fs.direction == -1
        assert fs.release_instant(FILE_DT) == (1, t_start - FILE_DT)
        u, v = fs.velocity(LON, LAT, release_sec=FILE_DT)
    # the flow at 4 h, in the sense of the flow (not reversed by the run direction)
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 4 * FILE_DT), rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, _lin("v", LON, LAT, 4 * FILE_DT), rtol=0, atol=1e-11)


def test_start_by_index_is_refused_with_the_key(tmp_path, monkeypatch):
    _, FlowSampler = _api()
    from kelp.readers import get_reader
    fwd = _cfg2d(tmp_path / "fwd")
    fwd = dataclasses.replace(fwd, time=dataclasses.replace(fwd.time, start_date=None,
                                                            start_time_idx=2))
    bwd = _cfg2d(tmp_path / "bwd", time_dir=-1.0)
    bwd = dataclasses.replace(bwd, time=dataclasses.replace(
        bwd.time, start_date=None, n_steps=None, start_time_idx=0, end_time_idx=5))

    def no_mesh(*a, **k):
        raise AssertionError("the mesh was loaded before the refusal")

    monkeypatch.setattr(get_reader("fesom2"), "load_mesh", staticmethod(no_mesh))
    for cfg in (fwd, bwd):
        with pytest.raises(ValueError, match=r"^time\.start_date"):
            FlowSampler(cfg)


def test_backward_run_with_a_start_date_samples_the_records_before_it(tmp_path, monkeypatch):
    sample_velocity, _ = _api()
    start = "2001-01-31T05:00"
    temporal = _cfg2d(tmp_path / "t", time_dir=-1.0, start_date=start, dt=FILE_DT / 2.0)
    u, v = sample_velocity(temporal, LON, LAT, release_sec=FILE_DT)        # r = 2: 4 h
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 4 * FILE_DT), rtol=0, atol=1e-11)
    discrete = _cfg2d(tmp_path / "d", time_dir=-1.0, start_date=start, temporal_interp=False)
    calls = _spy_reads(monkeypatch, discrete)
    u, v = sample_velocity(discrete, LON, LAT, release_sec=2 * FILE_DT)    # record 5 - 2
    assert calls == [3, 2]                     # and the next record along, as the run's step
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 3 * FILE_DT), rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, _lin("v", LON, LAT, 3 * FILE_DT), rtol=0, atol=1e-11)


def test_cycle_wraps_an_instant_past_the_records(tmp_path):
    sample_velocity, _ = _api()
    # eight hourly records: the forcing repeats after 8 h
    temporal = _cfg2d(tmp_path / "t", on_exhausted="cycle", dt=FILE_DT / 2.0)
    u, v = sample_velocity(temporal, LON, LAT, release_sec=9.5 * FILE_DT)
    u1, v1 = sample_velocity(temporal, LON, LAT, release_sec=1.5 * FILE_DT)
    np.testing.assert_array_equal(u, u1)
    np.testing.assert_array_equal(v, v1)
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 1.5 * FILE_DT), rtol=0, atol=1e-11)
    discrete = _cfg2d(tmp_path / "d", on_exhausted="cycle", temporal_interp=False)
    u, v = sample_velocity(discrete, LON, LAT, release_sec=10 * FILE_DT)    # record 10 mod 8
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 2 * FILE_DT), rtol=0, atol=1e-11)


def test_undecodable_time_axis_is_refused_before_the_shift(tmp_path):
    _, FlowSampler = _api()
    cfg = _cfg2d(tmp_path, time=(np.arange(8, dtype=np.int64), {}),
                 file_dt=FILE_DT, time_averaging="mean")
    with pytest.raises(ValueError, match=r"^data\.ncinput") as err:
        FlowSampler(cfg)
    assert "time coordinate" in str(err.value) and "'time'" in str(err.value)


def test_stamp_options_place_the_records_without_a_shift(tmp_path):
    sample_velocity, _ = _api()
    # records stamped at the START of hourly windows: each holds the field of
    # its window centre (stamp + 30 min)
    cfg = _cfg2d(tmp_path, shift=0.5 * FILE_DT, time_averaging=None, time_stamp="start",
                 time_window="1 h", start_date="2001-01-31T00:30", dt=FILE_DT / 2.0)
    u, v = sample_velocity(cfg, LON, LAT, release_sec=2.5 * FILE_DT)
    phys = 0.5 * FILE_DT + 2.5 * FILE_DT                      # seconds after the first stamp
    np.testing.assert_allclose(u, _lin("u", LON, LAT, phys), rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, _lin("v", LON, LAT, phys), rtol=0, atol=1e-11)


def test_pchip_configuration_gives_the_linear_blend(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, field=_quad, integrator="rk4", temporal_reconstruction="pchip",
                 dt=FILE_DT / 2.0)
    u, v = sample_velocity(cfg, LON, LAT, release_sec=2.5 * FILE_DT)
    blend = 0.5 * (_quad("u", LON, LAT, 2 * FILE_DT) + _quad("u", LON, LAT, 3 * FILE_DT))
    np.testing.assert_allclose(u, blend, rtol=0, atol=1e-12)
    assert np.all(np.abs(u - _quad("u", LON, LAT, 2.5 * FILE_DT)) > 3e-3)


def test_time_averaging_mean_shifts_the_axis_as_the_run_does(tmp_path):
    sample_velocity, _ = _api()
    inst = _cfg2d(tmp_path / "i", dt=FILE_DT / 2.0, time_averaging="instant")
    mean = dataclasses.replace(inst, data=dataclasses.replace(inst.data, time_averaging="mean"))
    ui, vi = sample_velocity(inst, LON, LAT, release_sec=2.5 * FILE_DT)
    um, vm = sample_velocity(mean, LON, LAT, release_sec=2.5 * FILE_DT)
    # each record of means sits half an interval earlier: the field of half an interval later
    np.testing.assert_allclose(um - ui, COEF["u"][3] * 0.5 * FILE_DT, rtol=0, atol=1e-11)
    np.testing.assert_allclose(vm - vi, COEF["v"][3] * 0.5 * FILE_DT, rtol=0, atol=1e-11)


def test_unset_time_averaging_takes_the_mesh_types_default(tmp_path):
    sample_velocity, _ = _api()
    inst = _cfg2d(tmp_path, dt=FILE_DT / 2.0, time_averaging="instant")
    unset = dataclasses.replace(inst, data=dataclasses.replace(inst.data, time_averaging=None))
    mean = dataclasses.replace(inst, data=dataclasses.replace(inst.data, time_averaging="mean"))
    uu, vu = sample_velocity(unset, LON, LAT, release_sec=2.5 * FILE_DT)
    um, vm = sample_velocity(mean, LON, LAT, release_sec=2.5 * FILE_DT)
    ui, _ = sample_velocity(inst, LON, LAT, release_sec=2.5 * FILE_DT)
    # FESOM2 records are means unless the configuration says otherwise, as in a run
    np.testing.assert_array_equal(uu, um)
    np.testing.assert_array_equal(vu, vm)
    np.testing.assert_allclose(uu - ui, COEF["u"][3] * 0.5 * FILE_DT, rtol=0, atol=1e-11)
    assert unset.data.time_averaging is None


def test_release_instant_follows_the_runs_clock_onto_each_record(tmp_path):
    """A dt that is not a whole number of seconds: the run's clock is set onto
    each record its step reaches, so the release steps after the first record
    sit on the run's clock, not on t_start + r dt, up to the last record."""
    sample_velocity, FlowSampler = _api()
    dt = 1800.001
    cfg = _cfg2d(tmp_path / "cfg", dt=dt)
    cfg = dataclasses.replace(cfg, time=dataclasses.replace(cfg.time, n_steps=15))
    run = _run_step_uv(cfg, tmp_path / "run", 14 * dt, 14)
    with FlowSampler(cfg) as fs:
        assert fs.release_instant(3 * dt)[1] == 3600.0 + dt      # not 3 dt
        assert fs.release_instant(14 * dt)[1] == 7 * FILE_DT      # the last record
        u, v = fs.velocity(LON, LAT, release_sec=14 * dt)
    np.testing.assert_array_equal(u, run[0])
    np.testing.assert_array_equal(v, run[1])
    for r in (3, 5):
        run_r = _run_step_uv(cfg, tmp_path / f"run{r}", r * dt, r)
        u_r, v_r = sample_velocity(cfg, LON, LAT, release_sec=r * dt)
        np.testing.assert_array_equal(u_r, run_r[0])
        np.testing.assert_array_equal(v_r, run_r[1])


def test_sigma_mesh_between_records_takes_the_layer_of_the_surface_at_the_instant(tmp_path):
    """FESOM-C, 10 m column, surface 0 -> 2 m -> 0 over hourly records, two
    layers (0.1 above, 0.7 below mid-depth): at 5.3 m half-way to the second
    record the run's surface is 1 m, so the point is in the upper layer; each
    record alone puts it in the other layer at one of the two records."""
    sample_velocity, _ = _api()
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests.test_fesomc_w_contract import _write
    t = np.arange(3) * 3600.0
    eta = np.broadcast_to(np.array([0.0, 2.0, 0.0])[:, None], (3, 9)).copy()
    u = np.broadcast_to(np.array([0.1, 0.7])[None, None, :], (3, 8, 2)).copy()
    nc = _write(tmp_path / "sigma.nc", t, eta, np.zeros((3, 3, 9)),
                sig=np.array([1.0, 0.5, 0.0]), u_elem=u)
    (tmp_path / "seed.dat").write_text("4.85 0.1 5.3 1800\n")
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        mesh=MeshConfig(type="fesomc", meshpath=str(nc)),
        numerics=NumericsConfig(dt=1800.0, integrator="rk2", temporal_interp=True),
        data=DataConfig(ncinput=str(nc), inicloud=str(tmp_path / "seed.dat"),
                        output_path=str(tmp_path / "out.nc")),
        time=TimeConfig(start_date="2000-01-01", n_steps=2))
    st, out = _integrator_steps(cfg)[1]
    assert st.status[0] == ParticleStatus.ALIVE
    us, vs = sample_velocity(cfg, 4.85, 0.1, 5.3, release_sec=1800.0)
    np.testing.assert_array_equal(us, out.u[:1])
    np.testing.assert_array_equal(vs, out.v[:1])
    np.testing.assert_allclose(us, 0.1, rtol=0, atol=1e-12)


@pytest.mark.parametrize("float32", [False, True], ids=["float64", "float32"])
def test_between_records_the_field_is_blended_before_it_is_interpolated(tmp_path, float32):
    """The run's step blends the field values of the two records and then
    interpolates in space; on a reversing flow the other order differs in the
    last bits.  Pinned against the step function's own start velocity, with
    the run's kernels (JIT on, the fused path of node velocities)."""
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, field=_rev, dt=FILE_DT / 2.0, velocity_float32=float32)
    lon, lat = np.array([4.11, 4.7, 5.3]), np.array([4.23, 4.8, 4.95])
    Path(cfg.data.inicloud).write_text("".join(
        f"{float(a)!r} {float(b)!r} 0.0 {FILE_DT / 2.0!r}\n" for a, b in zip(lon, lat)))
    st, out = _integrator_steps(cfg)[1]
    assert np.all(st.status == ParticleStatus.ALIVE)
    u, v = sample_velocity(cfg, lon, lat, release_sec=FILE_DT / 2.0)
    np.testing.assert_array_equal(u, out.u)
    np.testing.assert_array_equal(v, out.v)
    assert np.all(np.abs(u) < 1e-3)                       # the near-cancelling blend


def test_discrete_mode_takes_the_record_of_the_release_step(tmp_path, monkeypatch):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, temporal_interp=False)
    calls = _spy_reads(monkeypatch, cfg)
    u, v = sample_velocity(cfg, LON, LAT, release_sec=3 * FILE_DT + 100.0)
    assert calls == [3, 4]                     # and the next record, as the run's step
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 3 * FILE_DT), rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, _lin("v", LON, LAT, 3 * FILE_DT), rtol=0, atol=1e-11)


def test_instant_outside_the_records_is_refused(tmp_path):
    sample_velocity, _ = _api()
    stop = _cfg2d(tmp_path / "s")
    with pytest.raises(ValueError, match=r"outside the records"):
        sample_velocity(stop, LON, LAT, release_sec=20 * FILE_DT)
    disc = _cfg2d(tmp_path / "d", temporal_interp=False)
    with pytest.raises(ValueError, match=r"outside the records"):
        sample_velocity(disc, LON, LAT, release_sec=20 * FILE_DT)
    cyc = _cfg2d(tmp_path / "c", on_exhausted="cycle")
    u, _ = sample_velocity(cyc, LON, LAT, release_sec=20 * FILE_DT)        # 20 h mod 8 h
    np.testing.assert_allclose(u, _lin("u", LON, LAT, 4 * FILE_DT), rtol=0, atol=1e-11)


# ---------------------------------------------------------------------------
# The points, the frames, the meshes
# ---------------------------------------------------------------------------

def test_rotated_mesh_gives_geographic_components(tmp_path):
    sample_velocity, _ = _api()
    flat = _cfg2d(tmp_path / "flat")
    rot = _cfg2d(tmp_path / "rot", rotation=[30.0, 40.0, 20.0])
    u0, v0 = sample_velocity(flat, LON, LAT, release_sec=FILE_DT)
    u1, v1 = sample_velocity(rot, LON, LAT, release_sec=FILE_DT)
    # the run on the rotated mesh samples the same values (seeds rotated into
    # the mesh frame, vectors turned back to geographic at the point)
    u_run, v_run = _run_start_samples(rot, tmp_path / "run", FILE_DT, n_steps=2)[1]
    np.testing.assert_array_equal(u1, u_run)
    np.testing.assert_array_equal(v1, v_run)
    # not bit for bit with the twin: interpolation in the rotated frame on a 0.5-degree mesh
    # the unrotated twin: equal to the interpolation's frame dependence (the
    # mesh-frame components of the node vectors vary across an element; about
    # 1e-6 m/s on this 0.5-degree mesh), far below the turn between the frames
    np.testing.assert_allclose(u1, u0, rtol=0, atol=5e-6)
    np.testing.assert_allclose(v1, v0, rtol=0, atol=5e-6)


def test_point_in_the_ghost_band_is_folded_into_the_periodic_window(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, periodic_lon=[3.5, 6.5])
    ghost_lon = np.array([6.8, 3.2, 5.1])
    folded_lon = np.array([3.8, 6.2, 5.1])                 # lo + mod(lon - lo, 3)
    lat = np.array([5.0, 4.9, 5.2])
    ug, vg = sample_velocity(cfg, ghost_lon, lat, release_sec=FILE_DT)
    uf, vf = sample_velocity(cfg, folded_lon, lat, release_sec=FILE_DT)
    np.testing.assert_array_equal(ug, uf)
    np.testing.assert_array_equal(vg, vf)
    # the value at the folded point, a_lon * 3 away from the field at the ghost point
    np.testing.assert_allclose(ug, _lin("u", folded_lon, lat, FILE_DT), rtol=0, atol=1e-11)
    np.testing.assert_allclose(np.abs(ug - _lin("u", ghost_lon, lat, FILE_DT))[:2],
                               COEF["u"][1] * 3.0, rtol=0, atol=1e-11)


def test_3d_run_needs_z_and_samples_the_layer(tmp_path):
    sample_velocity, FlowSampler = _api()
    cfg, sig = _cfg3d(tmp_path)
    lon, lat = np.array([4.9, 5.1]), np.array([5.05, 4.95])
    z = np.array([12.0, 60.0])
    with FlowSampler(cfg) as fs:
        assert fs.three_d
        with pytest.raises(ValueError, match=r"^z: missing"):
            fs.velocity(lon, lat, release_sec=FILE_DT)
        u, v = fs.velocity(lon, lat, z, release_sec=FILE_DT)
    layer = np.searchsorted(sig, z, side="right") - 1
    mid = 0.5 * (sig[layer] + sig[layer + 1])
    np.testing.assert_allclose(u, synth.linear_value("unod", lon, lat, mid, FILE_DT),
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(v, synth.linear_value("vnod", lon, lat, mid, FILE_DT),
                               rtol=0, atol=1e-11)
    with pytest.raises(ValueError, match=r"^z: the run is 2-D"):
        sample_velocity(_cfg2d(tmp_path / "flat"), LON, LAT, np.zeros(3))


def test_nemo_cgrid_case_samples_the_level(tmp_path):
    sample_velocity, _ = _api()
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests.test_nemo_cgrid import D
    from tests.test_nemo_cgrid3d import DZ, K, NX, NY, _write_case
    nl = np.full((NY, NX), K)
    e3b = np.full((NY, NX), DZ)
    speed = 0.1 * (1.0 + np.arange(K, dtype=np.float64))         # 0.1 .. 0.5 by level
    u = np.broadcast_to(speed[:, None, None], (K, NY, NX)).copy()
    v = np.zeros_like(u)
    gt, mm = _write_case(tmp_path, nl, e3b, u, v, n_time=3)
    (tmp_path / "seeds.dat").write_text(f"{3.5 * D} {2.5 * D} 5.0\n")
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="euler", temporal_interp=True),
        mesh=MeshConfig(type="nemo", meshpath=mm, options={"nemo_grid": "cgrid"}),
        data=DataConfig(ncinput=gt, inicloud=str(tmp_path / "seeds.dat"),
                        output_path=str(tmp_path / "out.nc"), time_averaging="instant"),
        time=TimeConfig(start_date="2020-01-01T00:00", n_steps=2))
    z = np.array([5.0, 15.0, 25.0, 45.0])
    lon = np.full(z.size, 3.5 * D)
    lat = np.full(z.size, 2.5 * D)
    uu, vv = sample_velocity(cfg, lon, lat, z, release_sec=600.0)
    np.testing.assert_allclose(uu, speed[(z // DZ).astype(int)], rtol=1e-6)
    np.testing.assert_allclose(vv, 0.0, atol=1e-12)


def test_point_outside_the_mesh_is_nan(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path)
    u, v = sample_velocity(cfg, [5.0, 10.0, 1.0], [5.0, 10.0, 5.0], release_sec=FILE_DT)
    assert np.isfinite(u[0]) and np.isfinite(v[0])
    assert np.all(np.isnan(u[1:])) and np.all(np.isnan(v[1:]))


def test_scalar_and_empty_input(tmp_path, monkeypatch):
    sample_velocity, FlowSampler = _api()
    cfg = _cfg2d(tmp_path)
    u, v = sample_velocity(cfg, 5.1, 5.2, release_sec=FILE_DT)
    assert u.shape == v.shape == (1,)
    np.testing.assert_allclose(u, _lin("u", 5.1, 5.2, FILE_DT), rtol=0, atol=1e-11)
    u, v = sample_velocity(cfg, [4.7, 5.1], 5.2, release_sec=FILE_DT)       # broadcast
    assert u.shape == (2,)
    calls = _spy_reads(monkeypatch, cfg)
    u, v = sample_velocity(cfg, [], [], release_sec=FILE_DT)
    assert u.shape == v.shape == (0,) and u.dtype == np.float64
    assert calls == []
    with pytest.raises(ValueError, match=r"one 1-D shape"):
        sample_velocity(cfg, np.full((2, 2), 5.0), np.full((2, 2), 5.0))


def test_bad_release_offset_is_refused(tmp_path):
    _, FlowSampler = _api()
    cfg = _cfg2d(tmp_path)
    with FlowSampler(cfg) as fs:
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=r"^release_sec"):
                fs.release_instant(bad)
            with pytest.raises(ValueError, match=r"^release_sec"):
                fs.velocity(LON, LAT, release_sec=bad)


def test_dataset_is_closed_when_the_open_sequence_fails(tmp_path, monkeypatch):
    _, FlowSampler = _api()
    import kelp.statistics.velocity as vel
    cfg = _cfg2d(tmp_path)
    closed = []
    orig_open = vel._open_run_dataset

    def opening(*a, **k):
        ds = orig_open(*a, **k)
        inner = ds._close

        def close():
            closed.append(1)
            if inner is not None:
                inner()

        ds.set_close(close)
        return ds

    def fail(*a, **k):
        raise RuntimeError("start refused")

    monkeypatch.setattr(vel, "_open_run_dataset", opening)
    monkeypatch.setattr(vel, "_resolve_start_date", fail)
    with pytest.raises(RuntimeError, match="start refused"):
        FlowSampler(cfg)
    assert closed == [1]


def test_record_the_run_reads_ahead_is_refused_where_the_run_refuses_it(tmp_path):
    """3-D HEALPix with w in its own store, w missing at the second record: a
    temporally interpolated step that starts on the first record reads the
    second too, so the run refuses it, and so does the sampler."""
    from kelp import tracking
    from tests.test_healpix_separate_stores import _split
    from tests.test_healpix_vertical_axes import _cfg as heal_cfg
    from tests.test_healpix_vertical_axes import _vstore
    sample_velocity, _ = _api()
    store = _vstore(tmp_path / "vel.nc")

    def empty_w(ds):
        w = ds["avg_wo"].values.copy()
        w[1] = np.nan
        ds["avg_wo"] = (ds["avg_wo"].dims, w)

    parts = _split(tmp_path, store, edits={"wst": empty_w})
    lon, lat, dep = np.array([-5.1, 0.1, 10.1]), np.array([0.02, 4.85, 5.19]), \
        np.array([6.5, 65.0, 40.2])
    seeds = [(a, b, c, 0.0) for a, b, c in zip(lon, lat, dep)]
    cfg = heal_cfg(tmp_path, parts["main"], "gap", sample=(), seeds=seeds,
                   start_date="2020-01-02", ncinput_v=parts["vst"], ncinput_w=parts["wst"],
                   dt=3600.0, n_steps=1, temporal_interp=True, w_interp="barycentric")
    with pytest.raises(ValueError) as run_err:
        _integrator_steps(cfg)
    with pytest.raises(ValueError) as smp_err:
        sample_velocity(cfg, lon, lat, dep)
    assert "avg_wo" in str(run_err.value)
    assert str(smp_err.value) == str(run_err.value)


def test_node_velocities_with_leastsq_are_refused_as_the_run_refuses_them(tmp_path):
    from kelp import tracking
    sample_velocity, FlowSampler = _api()
    bad = _cfg2d(tmp_path, integrator="euler", uv_interp="leastsq")
    with pytest.raises(ValueError, match=r"require numerics\.uv_interp: 'barycentric'") as run_err:
        _integrator_steps(bad)
    with pytest.raises(ValueError) as smp_err:
        FlowSampler(bad)
    assert str(smp_err.value) == str(run_err.value)


def test_cgrid_options_the_run_refuses_are_refused(tmp_path):
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests.test_nemo_cgrid import D
    from tests.test_nemo_cgrid3d import DZ, K, NX, NY, _write_case
    _, FlowSampler = _api()
    u = np.broadcast_to(np.linspace(0.1, 0.5, K)[:, None, None], (K, NY, NX)).copy()
    gt, mm = _write_case(tmp_path, np.full((NY, NX), K), np.full((NY, NX), DZ), u,
                         np.zeros_like(u), n_time=5)
    (tmp_path / "seeds.dat").write_text(f"{3.5 * D} {2.5 * D} 5.0\n")
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="rk2", temporal_interp=True,
                                temporal_reconstruction="pchip"),
        mesh=MeshConfig(type="nemo", meshpath=mm, options={"nemo_grid": "cgrid"}),
        data=DataConfig(ncinput=gt, inicloud=str(tmp_path / "seeds.dat"),
                        output_path=str(tmp_path / "out.nc"), time_averaging="instant"),
        time=TimeConfig(start_date="2020-01-01T00:00", n_steps=1))
    with pytest.raises(NotImplementedError, match="temporal_reconstruction") as run_err:
        _integrator_steps(cfg)
    with pytest.raises(NotImplementedError) as smp_err:
        FlowSampler(cfg)
    assert str(smp_err.value) == str(run_err.value)


def test_nemo_3d_on_the_tpoint_path_is_refused_as_the_run_refuses_it(tmp_path):
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests.test_nemo_cgrid import D
    from tests.test_nemo_cgrid3d import DZ, K, NX, NY, _write_case
    _, FlowSampler = _api()
    u = np.broadcast_to(np.linspace(0.1, 0.5, K)[:, None, None], (K, NY, NX)).copy()
    gt, mm = _write_case(tmp_path, np.full((NY, NX), K), np.full((NY, NX), DZ), u,
                         np.zeros_like(u), n_time=3)
    (tmp_path / "seeds.dat").write_text(f"{3.5 * D} {2.5 * D} 5.0\n")
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="euler", temporal_interp=True,
                                uv_interp="barycentric"),
        mesh=MeshConfig(type="nemo", meshpath=mm, options={"nemo_grid": "tpoint"}),
        data=DataConfig(ncinput=gt, inicloud=str(tmp_path / "seeds.dat"),
                        output_path=str(tmp_path / "out.nc"), time_averaging="instant"),
        time=TimeConfig(start_date="2020-01-01T00:00", n_steps=1))
    with pytest.raises(NotImplementedError, match="nemo_grid: cgrid") as run_err:
        _integrator_steps(cfg)
    with pytest.raises(NotImplementedError) as smp_err:
        FlowSampler(cfg)
    assert str(smp_err.value) == str(run_err.value)


def _refused_rk45_3d(tmp_path):
    cfg, _ = _cfg3d(tmp_path)
    return dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics,
                                                                 integrator="rk45"))


def _refused_composition(tmp_path):
    from kelp.core.config import DiffusionConfig
    return _cfg2d(tmp_path, diffusion=DiffusionConfig(
        enabled=True, scheme="uniform", kh_zonal=1.0, kh_meridional=1.0,
        composition="combined"))


def _refused_release_date(tmp_path):
    cfg = _cfg2d(tmp_path)
    return dataclasses.replace(cfg, time=dataclasses.replace(
        cfg.time, n_pulses=1, release_dates=["2001-01-31T00:20:00"]))  # 1200 s: off dt


def _refused_dry_mask(tmp_path):
    from kelp.core.config import BeachingConfig
    cfg = _cfg2d(tmp_path)
    return dataclasses.replace(cfg, numerics=dataclasses.replace(
        cfg.numerics, beaching=BeachingConfig(enabled=True, dry_mask_var="no_such_mask")))


#: configurations the run refuses before its first step, one per kind of check
_RUN_REFUSALS = {
    "rk45_3d": _refused_rk45_3d,
    "rk45_node_velocities": lambda p: _cfg2d(p, integrator="rk45"),
    "diffusion_composition": _refused_composition,
    "periodic_with_rotation": lambda p: _cfg2d(p, rotation=[30.0, 40.0, 20.0],
                                               periodic_lon=[3.5, 6.5]),
    "step_off_the_record_grid": lambda p: _cfg2d(p, dt=2400.0),
    "discrete_dt_off_the_spacing": lambda p: _cfg2d(p, temporal_interp=False, dt=1800.0),
    "later_realization_outside": lambda p: _cfg2d(p, num_runs=9, run_interval=1),
    "max_age_off_the_step_grid": lambda p: _cfg2d(p, max_age_days=0.03),
    "sampled_variable_missing": lambda p: _cfg2d(p, sample_vars=["no_such_variable"]),
    "release_date_off_the_step_grid": _refused_release_date,
    "beaching_dry_mask_missing": _refused_dry_mask,
}


@pytest.mark.parametrize("case", list(_RUN_REFUSALS))
def test_configurations_the_run_refuses_are_refused_with_its_message(tmp_path, case):
    _, FlowSampler = _api()
    cfg = _RUN_REFUSALS[case](tmp_path)
    with pytest.raises((ValueError, NotImplementedError)) as run_err:
        _integrator_steps(cfg)
    with pytest.raises((ValueError, NotImplementedError)) as smp_err:
        with FlowSampler(cfg) as fs:
            fs.velocity(LON[:1], LAT[:1], *([np.array([10.0])] if fs.three_d else []))
    assert type(smp_err.value) is type(run_err.value)
    assert str(smp_err.value) == str(run_err.value)


def test_pchip_stencil_records_are_read_in_the_runs_order(tmp_path):
    """Both flanks of a PCHIP stencil missing (w in its own store): the run
    names the earlier record, and so does the sampler."""
    from tests.test_healpix_separate_stores import _split
    from tests.test_healpix_vertical_axes import SEEDS
    from tests.test_healpix_vertical_axes import _cfg as heal_cfg
    from tests.test_healpix_vertical_axes import _vstore
    sample_velocity, _ = _api()

    def ten_days(ds):
        return ds.isel(time=[0] * 10).assign_coords(
            time=np.datetime64("2020-01-02") + np.arange(10).astype("timedelta64[D]"))

    store = _vstore(tmp_path / "forcing.nc", edit=ten_days)

    def gap(ds):
        w = ds["avg_wo"].values.copy()
        w[[5, 8]] = np.nan
        ds["avg_wo"] = (ds["avg_wo"].dims, w)

    parts = _split(tmp_path, store, edits={"wst": gap})
    cfg = heal_cfg(tmp_path, parts["main"], "stencil", sample=(), seeds=[SEEDS[0]],
                   start_date="2020-01-08", ncinput_v=parts["vst"], ncinput_w=parts["wst"],
                   dt=3600.0, n_steps=1, temporal_interp=True, w_interp="barycentric",
                   temporal_reconstruction="pchip")
    with pytest.raises(ValueError) as run_err:
        _integrator_steps(cfg)
    with pytest.raises(ValueError) as smp_err:
        sample_velocity(cfg, *SEEDS[0][:3])
    assert "time index 5" in str(run_err.value)
    assert str(smp_err.value) == str(run_err.value)


def test_missing_dt_is_refused_before_the_mesh_is_loaded(tmp_path, monkeypatch):
    _, FlowSampler = _api()
    from kelp.readers import get_reader
    cfg = _cfg2d(tmp_path)
    no_dt = dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics, dt=None))

    def no_mesh(*a, **k):
        raise AssertionError("the mesh was loaded before the refusal")

    monkeypatch.setattr(get_reader("fesom2"), "load_mesh", staticmethod(no_mesh))
    with pytest.raises(ValueError, match=r"^numerics\.dt: missing"):
        FlowSampler(no_dt)
    assert no_dt.numerics.dt is None


def test_flow_sampler_reads_each_record_once(tmp_path, monkeypatch):
    _, FlowSampler = _api()
    cfg = _cfg2d(tmp_path, dt=FILE_DT / 2.0)
    calls = _spy_reads(monkeypatch, cfg)
    with FlowSampler(cfg) as fs:
        a = fs.velocity(LON, LAT, release_sec=2.5 * FILE_DT)
        b = fs.velocity(LON[:2], LAT[:2], release_sec=2.5 * FILE_DT)
    assert sorted(calls) == [2, 3]
    np.testing.assert_array_equal(a[0][:2], b[0])


def test_kelp_info_and_the_package_import_do_not_load_it(tmp_path):
    yml = synth.case_2d_yaml(tmp_path, node_velocity=True, n_time=8, n_steps=4)
    code = (
        "import sys\n"
        "import kelp.statistics\n"
        "assert 'sample_velocity' in kelp.statistics._LAZY\n"
        "bad = [m for m in ('kelp.statistics.velocity', 'kelp.tracking') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "from kelp.cli.main import main\n"
        f"rc = main(['info', {str(yml)!r}])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "bad = [m for m in ('kelp.statistics.velocity', 'kelp.tracking') if m in sys.modules]\n"
        "print(bad)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip().endswith("[]"), proc.stdout


def test_nothing_is_written_into_the_configuration(tmp_path):
    sample_velocity, _ = _api()
    cfg = _cfg2d(tmp_path, rotation="fesom2")
    before = copy.deepcopy(cfg)
    sample_velocity(cfg, LON, LAT, release_sec=FILE_DT)
    assert cfg == before


def test_read_sharing_and_read_ahead_options_change_nothing(tmp_path, monkeypatch):
    """``shared_fields_dir``, ``prefetch_size`` and ``prefetch_background`` decide
    where and when a run reads its records, never their values: the sampler reads
    the records of the instant itself and nothing more."""
    sample_velocity, _ = _api()
    plain = _cfg2d(tmp_path / "plain", dt=FILE_DT / 2.0)
    shm = tmp_path / "shm"
    opts = _cfg2d(tmp_path / "opts", dt=FILE_DT / 2.0, shared_fields_dir=str(shm),
                  prefetch_size=3, prefetch_background=2)
    u0, v0 = sample_velocity(plain, LON, LAT, release_sec=2.5 * FILE_DT)
    calls = _spy_reads(monkeypatch, opts)
    u1, v1 = sample_velocity(opts, LON, LAT, release_sec=2.5 * FILE_DT)
    assert sorted(calls) == [2, 3]
    np.testing.assert_array_equal(u1, u0)
    np.testing.assert_array_equal(v1, v0)
    assert not shm.exists() or not any(shm.iterdir())
