"""The vertical diffusivity of a FESOM 1.4 run as ``numerics.diffusion.var_az``.

The model writes ``Kv`` to ``<runid>.<year>.oce.diag.nc``: one vector over the 3-D nodes per output
interval, a snapshot at its stamp, in a file that also holds the step counter ``iter``.  Entry ``k``
of a column is the value of the segment between the levels ``k`` and ``k + 1`` (``oce_rhs_tra.F90``),
and the entry of the bottom node is used nowhere.  The reader gives ``VelocityField.az`` on the
levels, ``(K, N)``, on the records of u.  All data is synthetic; expected numbers are worked out by
hand from the segments, the thicknesses 10, 15, 25 m and the days of the stamps.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import pytest
import yaml

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("cftime")

from kelp.core.config import DiffusionConfig, ModeConfig  # noqa: E402
from kelp.readers.fesom14 import Fesom14Reader  # noqa: E402

from tests import test_fesom14_tracking as ft  # noqa: E402
from tests._shelf_case import kelp  # noqa: E402
from tests.test_fesom14_open import (LEVELS, NCOL, NOLEAP_MONTH_ENDS, _levelwise,  # noqa: E402
                                     _raw_months, _write_nc)
from tests.test_fesom14_read import _cut, _hand_mesh  # noqa: E402

KICK = DiffusionConfig(enabled=True, az_enabled=True, var_az="Kv")
OFF = DiffusionConfig(enabled=True, az_enabled=False, var_az="Kv")
MODE = ModeConfig(Fdrift3D=True)
WET = np.arange(4)[:, None] < NCOL[None, :]
JUNK = 77.0         # at the bottom nodes, whose value the model does not use

#: 1e3 times the value of each segment (rows: segments, columns: nodes)
SEGMENTS = np.array([[1.0, 4.0, 5.0, 7.0, JUNK],
                     [2.0, 6.0, JUNK, 7.0, JUNK],
                     [3.0, JUNK, JUNK, JUNK, JUNK],
                     [JUNK, JUNK, JUNK, JUNK, JUNK]])
#: 1e3 times the value on the levels: (1*15 + 2*10)/25, (2*25 + 3*15)/40, (4*15 + 6*10)/25
ON_LEVELS = np.array([[1.0, 4.0, 5.0, 7.0, 0.0],
                      [1.4, 4.8, 5.0, 7.0, 0.0],
                      [2.375, 6.0, 0.0, 7.0, 0.0],
                      [3.0, 0.0, 0.0, 0.0, 0.0]])


def _diag(path: Path, records, days, *, epoch="1948-01-01", calendar="noleap", wet=WET,
          stamps=None) -> Path:
    """A ``<runid>.<year>.oce.diag.nc``: ``records`` = one (level, node) table for each stamp."""
    kv = np.stack([np.asarray(r, dtype=np.float32)[wet] for r in records])
    stamps = np.asarray(days, dtype=np.float64) * 86400.0 if stamps is None else stamps
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_nc(path, {"nodes_2d": wet.shape[1], "nodes_3d": kv.shape[1], "time": None}, [
        ("time", ("time",), stamps, {"units": f"seconds since {epoch} 0:0:0", "calendar": calendar}),
        ("iter", ("time",), np.arange(1, len(kv) + 1, dtype=np.int32), {}),
        ("sgs_u", ("time", "nodes_3d"), np.zeros_like(kv), {}),
        ("Kv", ("time", "nodes_3d"), kv, {"description": "Instantaneous vertical diffusivity",
                                          "units": "m^2/s"})])


def _means(d: Path, n_months=3) -> Path:
    """Monthly means of u, v, w over the 3-D nodes, 1948, centred on days 15.5, 45, 74.5."""
    d.mkdir(parents=True, exist_ok=True)
    for var in ("uo", "vo", "wo"):
        _raw_months(d, var, n_months)
    return d


def _open(d, diffusion=KICK, mode=MODE, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        ds = Fesom14Reader.open_dataset(str(d), mode_cfg=mode, diffusion=diffusion, **kw)
    ds.attrs["printed"] = out.getvalue()
    return ds


def _az(ds, t, mesh, diffusion=KICK):
    return Fesom14Reader.read_velocities(ds, t, mesh, MODE, diffusion=diffusion).az


def _refused(d, *frags, **kw):
    with pytest.raises(ValueError) as info:
        _open(d, **kw)
    for frag in frags:
        assert frag in str(info.value), str(info.value)
    return str(info.value)


# -- the values ---------------------------------------------------------------------------------

def test_the_segments_of_the_model_on_the_levels(tmp_path):
    """The mean of two segments at a level between them, weighted so that a diffusivity linear in
    depth stays linear; the nearest segment at the two ends; the bottom node's entry is not read."""
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [1e-3 * SEGMENTS] * 3, NOLEAP_MONTH_ENDS[:3])
    mesh = _hand_mesh(tmp_path)
    ds = _open(d)
    Fesom14Reader.prepare(mesh, ds)
    az = _az(ds, 1, mesh)
    assert az.shape == (4, 5) and az.dtype == np.float64 and az.flags.c_contiguous
    np.testing.assert_allclose(az, 1e-3 * ON_LEVELS, rtol=1e-6)


def test_a_level_wise_field_is_taken_on_its_levels(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    bounds = np.array([[0.0, 1.0], [1.0, 2.0]])
    for var in ("uo", "vo", "wo"):
        _levelwise(d / f"{var}.nc", var, stamps=[0.5, 1.5], bounds=bounds, units="days since 1950-01-01")
    _levelwise(d / "Kv.nc", "uo", stamps=[0.5, 1.5], bounds=bounds, units="days since 1950-01-01")
    with netCDF4.Dataset(str(d / "Kv.nc"), "a") as nc:
        nc.renameVariable("uo", "Kv")
        want = np.where(WET, np.ma.filled(nc["Kv"][1].astype(np.float64), 0.0), 0.0)
    mesh = _hand_mesh(tmp_path)
    az = _az(_open(d), 1, mesh)
    np.testing.assert_array_equal(az, want)
    assert (az[WET] > 0.0).all() and (az[~WET] == 0.0).all() and az.flags.c_contiguous


def test_level_wise_velocities_beside_the_vector_of_the_model(tmp_path):
    """What the model writes with ``levelwise_output``: u over (time, depth, nodes_3d) with as many
    entries as 2-D nodes, Kv still over the true 3-D nodes."""
    d = tmp_path / "d"
    d.mkdir()
    for var in ("uo", "vo", "wo"):
        _levelwise(d / f"{var}.nc", var, stamps=np.array([31.0, 59.0]) * 86400, hdim="nodes_3d",
                   units="seconds since 1948-01-01 0:0:0", calendar="noleap", lon=None,
                   schedule="unit: m first: 1 rate: 1")
    _diag(d / "run.1948.oce.diag.nc", [1e-3 * SEGMENTS] * 2, [31, 59])
    mesh = _hand_mesh(tmp_path)
    ds = _open(d)
    Fesom14Reader.prepare(mesh, ds)
    np.testing.assert_allclose(_az(ds, 0, mesh), 1e-3 * ON_LEVELS, rtol=1e-6)


def test_the_kept_levels_only(tmp_path):
    """``mode.max_levels`` cuts the field after the segments are put on the levels: the last kept
    level still knows the segment below it."""
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [1e-3 * SEGMENTS] * 3, NOLEAP_MONTH_ENDS[:3])
    mesh = _hand_mesh(tmp_path)
    _cut(mesh, 2)
    np.testing.assert_allclose(_az(_open(d), 0, mesh), 1e-3 * ON_LEVELS[:2], rtol=1e-6)


# -- the time -----------------------------------------------------------------------------------

def _flat(value):
    return np.full((4, 5), value)


def test_the_snapshots_blended_to_the_records_of_u(tmp_path):
    """Snapshots 1, 3, 7 of days 10, 20, 60 at the centres 15.5, 45, 74.5 of the monthly means:
    1 + 2 * 5.5/10, 3 + 4 * 25/40, and after the last snapshot that one."""
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0), _flat(3.0), _flat(7.0)], [10, 20, 60])
    mesh = _hand_mesh(tmp_path)
    ds = _open(d)
    assert ds["Kv"].sizes["time"] == ds["uo"].sizes["time"] == 3
    got = [_az(ds, t, mesh)[0, 0] for t in range(3)]
    np.testing.assert_allclose(got, [2.1, 5.5, 7.0], rtol=1e-6)


def test_before_the_first_snapshot_the_nearest(tmp_path):
    """The snapshot at the end of the first month is the first value there is for its mean."""
    d = _means(tmp_path / "d", 1)
    _diag(d / "run.1948.oce.diag.nc", [_flat(4.0)], [31])
    assert _az(_open(d), 0, _hand_mesh(tmp_path))[0, 0] == 4.0


def test_the_files_of_two_jobs_are_one_series(tmp_path):
    """Each file has the epoch of its own job; the blend crosses from one to the other."""
    d = _means(tmp_path / "d", 2)
    _diag(d / "b.1948.oce.diag.nc", [_flat(3.0)], [28], epoch="1948-02-01")
    _diag(d / "a.1948.oce.diag.nc", [_flat(1.0)], [31])
    assert _az(_open(d), 1, _hand_mesh(tmp_path))[0, 0] == pytest.approx(2.0, rel=1e-6)


def test_the_blend_is_lazy_and_a_window_gives_the_same(tmp_path):
    """One chunk for each record of u, so that a prefetch window reads its own snapshots only."""
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0), _flat(3.0), _flat(7.0)], [10, 20, 60])
    mesh = _hand_mesh(tmp_path)
    ds = _open(d)
    assert ds["Kv"].chunks[0] == (1, 1, 1)
    window = ds.isel(time=slice(1, 3)).load()
    np.testing.assert_array_equal(_az(window, 0, mesh), _az(ds, 1, mesh))


def test_one_line_says_where_the_field_stands(tmp_path):
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0), _flat(3.0), _flat(7.0)], [10, 20, 60])
    lines = [ln for ln in _open(d).attrs["printed"].splitlines() if "'Kv'" in ln]
    assert len(lines) == 1
    for frag in ("3 records", "at most 40 days apart", "in time", "1 of 3", "between two levels"):
        assert frag in lines[0], lines[0]


def test_snapshots_of_another_time_are_refused(tmp_path):
    d = _means(tmp_path / "d")
    _diag(d / "run.1950.oce.diag.nc", [_flat(1.0), _flat(3.0)], [31, 59], epoch="1950-01-01")
    _refused(d, "'Kv'", "1950-02-01", "1948-01-01", "numerics.diffusion.var_az")


@pytest.mark.parametrize("steps", [[1], [2678400, 5097600, 7776000]], ids=["one", "three"])
def test_the_broken_time_of_the_writer_is_refused(tmp_path, steps):
    """The writer hands the integer number of seconds to a routine that reads eight bytes as a
    float: the file holds numbers like 1e-317.  ``iter`` is right."""
    d = _means(tmp_path / "d")
    bits = np.array(steps, dtype=np.int64).view(np.float64)
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0)] * len(steps), None, stamps=bits)
    _refused(d, "run.1948.oce.diag.nc", "'time'", "'iter'", "length of the model's time step")


def test_another_calendar_is_refused(tmp_path):
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0)] * 3, [31, 60, 91], calendar="standard")
    _refused(d, "'Kv'", "calendar", "noleap", "standard")


# -- what is read and when ----------------------------------------------------------------------

@pytest.mark.parametrize("diffusion", [OFF, None], ids=["kick off", "no diffusion"])
def test_without_the_kick_nothing_is_opened(tmp_path, diffusion):
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0)] * 3, NOLEAP_MONTH_ENDS[:3])
    ds = _open(d, diffusion)
    assert set(ds.data_vars) == {"uo", "vo", "wo"} and "Kv" not in ds.attrs["printed"]
    assert _az(ds, 0, _hand_mesh(tmp_path), diffusion) is None


def test_a_2d_run_opens_no_diffusivity(tmp_path):
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0)] * 3, NOLEAP_MONTH_ENDS[:3])
    assert "Kv" not in _open(d, mode=ModeConfig()).data_vars


def test_the_diagnostic_file_serves_the_kick_only(tmp_path):
    """Sampled along the tracks a variable needs the records of u, which this file does not have."""
    d = _means(tmp_path / "d")
    _diag(d / "run.1948.oce.diag.nc", [_flat(1.0)] * 3, NOLEAP_MONTH_ENDS[:3])
    msg = _refused(d, "run.1948.oce.diag.nc", "mode.sample_vars", "numerics.diffusion.var_az",
                   diffusion=None, mode=ModeConfig(Fdrift3D=True, sample_vars=["Kv"]))
    assert "restart" not in msg


# -- a run --------------------------------------------------------------------------------------

#: m2/s on the levels 0, 10, 25, 50 m
PROFILE = np.array([1e-4, 2e-2, 1e-2, 1e-3])


def _az_run(tmp_path, n=4000, days=2.0, dt=1200.0):
    """Particles evenly over 50 m of still water in one column; their depths at the end."""
    data = ft._data(tmp_path / "data", {v: ft._zero for v in ("uo", "vo", "wo")})
    ft._write_var(data / "Kv.nc", "Kv",
                  lambda t, z, lon, lat: np.interp(z, LEVELS, PROFILE) + 0.0 * (t + lon),
                  n_time=6, bounds=True, polygons=False)
    z = (np.arange(n) + 0.5) * 50.0 / n
    cfg = ft._cfg(tmp_path, data=data, seeds=[(12.05, 41.05, v) for v in z],
                  n_steps=int(days * 86400 / dt),
                  numerics=dict(dt=dt, output_freq=int(days * 86400 / dt),
                                diffusion=dict(enabled=True, az_enabled=True, var_az="Kv", seed=5)))
    ft._run(cfg)
    with netCDF4.Dataset(cfg.data.output_path) as nc:
        end = np.asarray(nc["z"][:])[:, -1]
    assert np.isfinite(end).all() and not np.allclose(end, z, atol=1.0)
    return z, end


def _chi2(z):
    """Of the counts in ten layers of 5 m against an even column (nine degrees of freedom)."""
    counts = np.histogram(z, np.linspace(0.0, 50.0, 11))[0]
    even = z.size / 10
    return ((counts - even) ** 2 / even).sum()


def test_an_even_column_stays_even(tmp_path):
    """The diffusivity changes 200-fold over the column.  A walk with the local diffusivity alone,
    without its gradient, gathers the particles where it is small: the same measure sees it."""
    z, end = _az_run(tmp_path)
    assert _chi2(end) < 27.9                    # 0.1 % of even columns exceed it
    rng = np.random.default_rng(1)
    for _ in range(144):
        z = z + np.sqrt(2.0 * np.interp(z, LEVELS, PROFILE) * 1200.0) * rng.standard_normal(z.size)
        z = np.abs(z)
        z = np.where(z > 50.0, 100.0 - z, z)
    assert _chi2(z) > 1000.0


# -- kelp info and the run refuse alike ---------------------------------------------------------

def _yaml(tmp_path, **diffusion):
    data = ft._data(tmp_path / "data", {v: ft._zero for v in ("uo", "vo", "wo")})
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True,
                        "uv_interp": "barycentric", "w_interp": "barycentric",
                        "diffusion": {"enabled": True, "az_enabled": True, "var_az": "Kv", **diffusion}},
           "mesh": {"type": "fesom14", "meshpath": str(ft._ascii_mesh(tmp_path / "mesh"))},
           "data": {"ncinput": str(data), "inicloud": str(ft._seeds(tmp_path / "seeds.dat")),
                    "output_path": str(tmp_path / "tracks.nc")},
           "time": {"start_time_idx": 0, "n_steps": 2}}
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(doc))
    return cfg, data


def _alike(cfg, *frags):
    said = []
    for command in ("info", "run"):
        done = kelp(command, cfg)
        assert done.code == 1, (command, done.out[-500:], done.err)
        said.append(done.err.splitlines()[-1])
        for frag in frags:
            assert frag in done.err, (command, done.err)
    assert said[1].removeprefix("error: ") in said[0]    # kelp info says before it which dataset
    assert not (cfg.parent / "tracks.nc").exists()


def test_a_run_with_the_file_of_the_model(tmp_path):
    cfg, data = _yaml(tmp_path)
    _diag(data / "run.2000.oce.diag.nc", [np.full((4, 25), 1e-3)] * 6, np.arange(1, 7),
          epoch="2000-01-01", calendar="proleptic_gregorian", wet=ft.WET)
    for command in ("info", "run"):
        done = kelp(command, cfg)
        assert done.code == 0, done.err
        assert "'Kv'" in done.out
    with netCDF4.Dataset(str(tmp_path / "tracks.nc")) as nc:
        z = np.asarray(nc["z"][:])
    assert (z[:, -1] != z[:, 0]).all()


def test_records_read_ahead_and_shared_between_processes(tmp_path):
    """The same bits with windows of three records, a helper thread and the cache of read records;
    a second process takes the diffusivity from that cache."""
    cfg, data = _yaml(tmp_path)
    _diag(data / "run.2000.oce.diag.nc", [np.full((4, 25), 1e-3 * (t + 1)) for t in range(3)],
          [1.3, 2.6, 5.2], epoch="2000-01-01", calendar="proleptic_gregorian", wet=ft.WET)
    doc = yaml.safe_load(cfg.read_text())
    doc["time"]["n_steps"], doc["numerics"]["dt"] = 12, 21600.0
    tracks = []
    for more in ({}, {"prefetch_size": 3, "prefetch_background": True},
                 {"shared_fields_dir": str(tmp_path / "shared")},
                 {"shared_fields_dir": str(tmp_path / "shared")}):
        doc["data"]["output_path"] = str(tmp_path / f"t{len(tracks)}.nc")
        cfg.write_text(yaml.safe_dump({**doc, "numerics": {**doc["numerics"], **more}}))
        done = kelp("run", cfg)
        assert done.code == 0, done.err
        with netCDF4.Dataset(doc["data"]["output_path"]) as nc:
            tracks.append(np.ma.filled(nc["z"][:], np.nan))
    assert np.ptp(tracks[0], axis=1).min() > 0.1
    for other in tracks[1:]:
        np.testing.assert_array_equal(other, tracks[0])


def test_a_field_in_no_file(tmp_path):
    cfg, _ = _yaml(tmp_path)
    _alike(cfg, "'Kv'", "numerics.diffusion.var_az", "oce.diag.nc")


def test_a_surface_field(tmp_path):
    cfg, data = _yaml(tmp_path)
    tvars, tdims = ft._time_vars(6, True)
    _write_nc(data / "Kv.nc", {"time": None, **tdims, "ncells": 25},
              tvars + [("Kv", ("time", "ncells"), np.ones((6, 25)), {})])
    _alike(cfg, "'Kv'", "numerics.diffusion.var_az", "('time', 'ncells')")


def test_a_negative_diffusivity(tmp_path):
    cfg, data = _yaml(tmp_path)
    ft._write_var(data / "Kv.nc", "Kv", lambda t, z, lon, lat: 1e-3 - 1e-4 * z + 0.0 * (t + lon),
                  n_time=6, bounds=True, polygons=False)
    _alike(cfg, "'Kv'", "negative", "level 2", "node 0")


def test_the_vector_on_a_mesh_without_a_node_table(tmp_path):
    cfg, data = _yaml(tmp_path)
    doc = yaml.safe_load(cfg.read_text())
    doc["mesh"]["meshpath"] = str(data)
    cfg.write_text(yaml.safe_dump(doc))
    _diag(data / "run.2000.oce.diag.nc", [np.full((4, 25), 1e-3)] * 6, np.arange(1, 7),
          epoch="2000-01-01", calendar="proleptic_gregorian", wet=ft.WET)
    _alike(cfg, "'Kv'", "3-D node table", "nod3d.out")




def test_the_clock_of_a_long_run_fits_in_memory():
    """40 years of daily records: the search for the nearest snapshot holds no table of all pairs."""
    import tracemalloc
    from datetime import timedelta
    from cftime import DatetimeNoLeap
    from kelp.readers.fesom14._diffusivity import place_records
    n, day = 14600, timedelta(days=1)
    start = DatetimeNoLeap(1901, 1, 1)
    means, ends = ([start + (k + part) * day for k in range(n)] for part in (0.5, 1.0))
    tracemalloc.start()
    try:
        i0, i1, w, outside = place_records(means, None, ends, "u", "Kv")
        assert tracemalloc.get_traced_memory()[1] < 200e6
    finally:
        tracemalloc.stop()
    assert (i0[0], i1[0], outside) == (0, 0, 1)
    np.testing.assert_array_equal(i0[1:], np.arange(n - 1))
    np.testing.assert_array_equal(i1[1:], np.arange(1, n))
    np.testing.assert_array_equal(w[1:], 0.5)
