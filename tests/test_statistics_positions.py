"""Tests for per-particle positions at ages (``snapshots`` with
``per_particle: true``), the release columns of ``tables/_set``, and
``statistics.seed_grid``.

With ``per_particle: true`` on a ``snapshots`` item:

- the item writes an end-of-store table with dims ``("particle", "snapshot_age")``:
  ``lon``, ``lat`` (float64, geographic, NaN until reached), ``z`` (float64,
  3-D runs only), ``state`` (int8: 0 not reached, 1 alive, 2 beached,
  3 outside) and ``ages_days`` (dim ``"snapshot_age"``);
- the item's group carries ``position_states = ["not_reached", "alive",
  "beached", "outside"]``;
- the restart state holds ``pos_lon``, ``pos_lat``, ``pos_z`` (3-D only) and
  ``pos_state`` (never ``ages_days``);
- ``tables/_set`` carries ``release_lon``, ``release_lat``, ``release_z``
  (float64, geographic, also in 2-D) and ``release_n`` (int64), formed on
  every leg from ``RunContext.release_lon/lat/z`` and ``release_step`` and
  never stored in the statistics restart;
- ``statistics.seed_grid`` is recorded as a root attribute (list of ints) and
  validated against the expected particle range and ``time.n_pulses``.
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from kelp.core.config import AppConfig, MeshConfig, ModeConfig, NumericsConfig, TimeConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.readers import get_reader
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import parse_statistics
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import read_generation
from kelp.tracking import _maybe_rotate_seeds
from kelp.writers import load_restart
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks
from tests.test_statistics_counts import _beaching_case

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

_GRIDS = {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}}
_SRC = {"src": {"grid": "g", "boxes": {"south": [3.0, 7.0, 3.0, 5.0],
                                      "north": [3.0, 7.0, 5.0, 6.0]}}}
_DT = 3600.0


def _snap_section(ages, *, by=("cell",), per_particle=True, name="ages", **extra):
    item = {"name": name, "type": "snapshots", "by": list(by), "ages_days": list(ages)}
    if "cell" in by:
        item["grid"] = "g"
    if per_particle is not None:
        item["per_particle"] = per_particle
    sec = {"grids": _GRIDS, "items": [item]}
    sec.update(extra)
    return sec


def _assert_tables_bitwise(got, want, cols):
    """Compare selected dataset columns bit for bit (including NaN positions)."""
    for col in cols:
        a = np.asarray(got[col].values)
        b = np.asarray(want[col].values)
        assert a.dtype == b.dtype and a.shape == b.shape, col
        np.testing.assert_array_equal(a, b, err_msg=col)


def _numerics_3d(*, integrator="rk2", output_freq=1):
    return NumericsConfig(dt=_DT, integrator=integrator, temporal_interp=True,
                          uv_interp="barycentric", output_freq=output_freq)


# ---------------------------------------------------------------------------
# Core positions table behaviour
# ---------------------------------------------------------------------------

def test_positions_equal_the_records_at_the_age_step(tmp_path):
    ages = [1.0 / 24.0, 6.0 / 24.0, 1.0]
    age_steps = [1, 6, 24]
    n_steps = 28
    case = synth.case_3d(n_time=n_steps + 2)
    numerics = _numerics_3d(integrator="rk2", output_freq=1)
    # 4 particles, two release steps (0 and 3), inside the 3-D mesh domain
    lon = np.array([4.60, 4.70, 4.65, 4.75])
    lat = np.array([4.65, 4.80, 4.70, 4.85])
    z = np.array([10.0, 20.0, 15.0, 25.0])
    rs = np.array([0, 0, 3, 3], dtype=np.int32)
    init = make_state(lon, lat, z=z).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )

    store = tmp_path / "pos3d.zarr"
    stats = synth.stats_for(_snap_section(ages), case, tmp_path,
                            n_particles=4, planned_steps=n_steps,
                            numerics=numerics, output_path=str(store))
    rec = synth.run(case, init, numerics, n_steps=n_steps, stats=stats)["record"].to_arrays()

    res = open_statistics(str(store))
    assert res.items["ages"].attrs["position_states"] == [
        "not_reached", "alive", "beached", "outside"
    ]
    tbl = res.table("ages")
    assert tbl["lon"].dims == ("particle", "snapshot_age")
    assert tbl["lat"].dims == ("particle", "snapshot_age")
    assert tbl["z"].dims == ("particle", "snapshot_age")
    assert tbl["state"].dims == ("particle", "snapshot_age")
    assert tbl["ages_days"].dims == ("snapshot_age",)
    assert tbl["lon"].dtype == np.float64
    assert tbl["lat"].dtype == np.float64
    assert tbl["z"].dtype == np.float64
    assert tbl["state"].dtype == np.int8
    np.testing.assert_array_equal(tbl["ages_days"].values, np.array(ages, dtype=np.float64))

    for p in range(4):
        for k, nk in enumerate(age_steps):
            obs = int(rs[p]) + nk - 1  # step end r_p + n_k is record index r_p + n_k - 1
            assert int(tbl["state"].values[p, k]) == 1
            assert float(tbl["lon"].values[p, k]) == float(rec["lon"][obs, p])
            assert float(tbl["lat"].values[p, k]) == float(rec["lat"][obs, p])
            assert float(tbl["z"].values[p, k]) == float(rec["z"][obs, p])


def test_ended_particle_keeps_its_retained_position_and_state(tmp_path):
    case = synth.case_3d(n_time=10)
    numerics = NumericsConfig(dt=_DT, integrator="euler", temporal_interp=True)
    # 3 particles: p0 stays alive, p1 beaches at step 1, p2 goes outside at step 2
    init = make_state(
        np.array([4.5, 4.6, 4.7]),
        np.array([4.5, 4.6, 4.7]),
        z=np.array([10.0, 12.0, 14.0]),
    )
    store = tmp_path / "ended.zarr"
    section = _snap_section([2.0 / 24.0, 5.0 / 24.0])
    stats = synth.stats_for(section, case, tmp_path, n_particles=3, planned_steps=6,
                            numerics=numerics, output_path=str(store))
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=_DT, direction=1, start_step_i=0, n_steps=6,
                particle_offset=0, realization_id=0)
    track = [
        ([4.55, 4.65, 4.75], [4.50, 4.60, 4.70], [_ALIVE, _ALIVE, _ALIVE]),
        ([4.60, 4.68, 4.80], [4.51, 4.62, 4.71], [_ALIVE, _BEACHED, _ALIVE]),
        ([4.65, 4.68, 4.85], [4.52, 4.62, 4.72], [_ALIVE, _BEACHED, _OUTSIDE]),
        ([4.70, 4.68, 4.85], [4.53, 4.62, 4.72], [_ALIVE, _BEACHED, _OUTSIDE]),
        ([4.75, 4.68, 4.85], [4.54, 4.62, 4.72], [_ALIVE, _BEACHED, _OUTSIDE]),
        ([4.80, 4.68, 4.85], [4.55, 4.62, 4.72], [_ALIVE, _BEACHED, _OUTSIDE]),
    ]
    zs = [
        [10.5, 12.5, 14.5],
        [11.0, 12.8, 15.0],
        [11.5, 12.8, 15.5],
        [12.0, 12.8, 15.5],
        [12.5, 12.8, 15.5],
        [13.0, 12.8, 15.5],
    ]
    tracks.drive(stats, init, track, z=zs)
    stats.commit(5)

    tbl = open_statistics(str(store)).table("ages")
    # Age 0 = 2 steps (step g=1): p0 alive, p1 beached at (4.68, 4.62, 12.8), p2 alive
    assert tbl["state"].values[:, 0].tolist() == [1, 2, 1]
    assert (float(tbl["lon"][1, 0]), float(tbl["lat"][1, 0]), float(tbl["z"][1, 0])) == (
        4.68, 4.62, 12.8
    )
    # Age 1 = 5 steps (step g=4): p0 alive, p1 still beached at beach pos, p2 outside at retained pos
    assert tbl["state"].values[:, 1].tolist() == [1, 2, 3]
    assert (float(tbl["lon"][1, 1]), float(tbl["lat"][1, 1]), float(tbl["z"][1, 1])) == (
        4.68, 4.62, 12.8
    )
    assert (float(tbl["lon"][2, 1]), float(tbl["lat"][2, 1]), float(tbl["z"][2, 1])) == (
        4.85, 4.72, 15.5
    )


def test_particle_without_a_cohort_is_in_the_table(tmp_path):
    section = _snap_section(
        [2.0 / 24.0],
        by=("cell", "cohort"),
        labels=_SRC,
        cohorts={"by": ["release_label"], "release_label": {"labels": "src"}},
    )
    store = tmp_path / "nocoh.zarr"
    # p0 released inside 'south' (lat 4.1); p1 released north of 6 N -> cohort -1
    stats, init = synth.hand_set(
        tmp_path, section, [4.1, 4.2], [4.1, 6.5], [0, 0], n_steps=4, output_path=str(store),
    )
    track = [
        ([4.15, 4.25], [4.12, 6.52], [_ALIVE, _ALIVE]),
        ([4.20, 4.30], [4.14, 6.54], [_ALIVE, _ALIVE]),
        ([4.25, 4.35], [4.16, 6.56], [_ALIVE, _ALIVE]),
        ([4.30, 4.40], [4.18, 6.58], [_ALIVE, _ALIVE]),
    ]
    tracks.drive(stats, init, track)
    stats.commit(3)

    res = open_statistics(str(store))
    # p1 went to no_cohort in the dense arrays
    assert int(res.items["ages"]["no_cohort"].values[0]) == 1
    assert int(res.items["ages"]["count"].sum()) == 1
    # Both p0 and p1 are recorded in the positions table at age 2 steps (g = 1)
    tbl = res.table("ages")
    assert tbl["state"].values[:, 0].tolist() == [1, 1]
    assert (float(tbl["lon"][0, 0]), float(tbl["lat"][0, 0])) == (4.20, 4.14)
    assert (float(tbl["lon"][1, 0]), float(tbl["lat"][1, 0])) == (4.30, 6.54)


def test_never_released_particle_keeps_none_values(tmp_path):
    case = synth.case_3d(n_time=8)
    numerics = _numerics_3d(integrator="euler")
    init = make_state(
        np.array([4.7, 5.0]),
        np.array([4.7, 5.0]),
        z=np.array([10.0, 20.0]),
    ).replace(
        release_step=np.array([0, 20], dtype=np.int32),
        status=np.array([_ALIVE, _NOT_RELEASED], dtype=np.int32),
    )
    store = tmp_path / "never.zarr"
    stats = synth.stats_for(_snap_section([1.0 / 24.0, 3.0 / 24.0]), case, tmp_path,
                            n_particles=2, planned_steps=5, numerics=numerics,
                            output_path=str(store))
    synth.run(case, init, numerics, n_steps=5, stats=stats)

    tbl = open_statistics(str(store)).table("ages")
    assert tbl["state"].values[0].tolist() == [1, 1]
    assert tbl["state"].values[1].tolist() == [0, 0]
    assert np.all(np.isnan(tbl["lon"].values[1]))
    assert np.all(np.isnan(tbl["lat"].values[1]))
    assert np.all(np.isnan(tbl["z"].values[1]))


# ---------------------------------------------------------------------------
# Release columns in tables/_set
# ---------------------------------------------------------------------------

def test_release_columns_in_the_set_table(tmp_path):
    import xarray as xr

    case = synth.case_3d(n_time=10)
    numerics = _numerics_3d(integrator="rk2", output_freq=1)
    rs = np.array([0, 2, 0, 4], dtype=np.int32)
    init = make_state(
        np.array([4.6, 4.8, 4.9, 5.1]),
        np.array([4.6, 4.8, 4.9, 5.1]),
        z=np.array([5.0, 15.0, 25.0, 35.0]),
    ).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )
    store = tmp_path / "rel_stats.zarr"
    traj = tmp_path / "rel_traj.nc"
    stats = synth.stats_for(_snap_section([2.0 / 24.0]), case, tmp_path,
                            n_particles=4, planned_steps=8, numerics=numerics,
                            output_path=str(store))
    synth.run(case, init, numerics, n_steps=8, stats=stats, path=traj)

    tset = open_statistics(str(store)).table("_set")
    with xr.open_dataset(traj) as ds:
        np.testing.assert_array_equal(tset["release_lon"].values, ds["release_lon"].values)
        np.testing.assert_array_equal(tset["release_lat"].values, ds["release_lat"].values)
        np.testing.assert_array_equal(tset["release_z"].values, ds["release_z"].values)
    np.testing.assert_array_equal(tset["release_n"].values, rs.astype(np.int64))
    assert tset["release_lon"].dtype == np.float64
    assert tset["release_lat"].dtype == np.float64
    assert tset["release_z"].dtype == np.float64
    assert tset["release_n"].dtype == np.int64


def test_release_columns_only_with_per_particle(tmp_path):
    case = synth.case_3d(n_time=8)
    numerics = _numerics_3d(integrator="rk2")
    init = make_state(np.array([4.7, 5.0]), np.array([4.7, 5.0]), z=np.array([10.0, 20.0]))

    stores = {}
    for tag, pp in (("omitted", None), ("false", False), ("true", True)):
        st = tmp_path / f"s_{tag}.zarr"
        stats = synth.stats_for(_snap_section([2.0 / 24.0], per_particle=pp), case, tmp_path,
                                n_particles=2, planned_steps=6, numerics=numerics,
                                output_path=str(st))
        synth.run(case, init, numerics, n_steps=6, stats=stats)
        stores[tag] = open_statistics(str(st))

    for tag in ("omitted", "false"):
        res = stores[tag]
        tset = res.table("_set")
        for col in ("release_lon", "release_lat", "release_z", "release_n"):
            assert col not in tset.variables
        with pytest.raises(KeyError):
            res.table("ages")
        assert "position_states" not in res.items["ages"].attrs

    tset_true = stores["true"].table("_set")
    for col in ("release_lon", "release_lat", "release_z", "release_n"):
        assert col in tset_true.variables
    assert "lon" in stores["true"].table("ages").variables

    # Dense arrays of the item are identical with and without per_particle
    ref = stores["omitted"].items["ages"]
    got = stores["true"].items["ages"]
    assert sorted(got.data_vars) == sorted(ref.data_vars)
    for var in ref.data_vars:
        np.testing.assert_array_equal(got[var].values, ref[var].values, err_msg=var)


@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_resumed_leg_writes_the_release_columns_of_the_uncut_run(rotation, tmp_path):
    from tests.test_rotated_frame import _midlat_fesom2_files

    n_steps = 8
    cut = 4
    mp, dp, _lon, _lat = _midlat_fesom2_files(
        tmp_path, tag="legrel", lat_centre=5.0, lon_centre=0.0, n_time=n_steps + 2
    )
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation=rotation))
    ds = reader.open_dataset(str(dp))
    case = synth.Case(mesh=mesh, ds=ds, reader=reader,
                      mode=ModeConfig(Fdrift2D=True, Fdrift3D=False),
                      file_times=np.arange(n_steps + 2, dtype=np.float64) * _DT, file_dt=_DT)
    # Pulse 0 at step 0 (moves during leg 1), pulse 1 at step 5 (released in leg 2)
    rs = np.array([0, 0, 5, 5], dtype=np.int32)
    raw_init = make_state(
        np.array([-0.1, 0.05, -0.05, 0.1]),
        np.array([4.95, 5.05, 5.0, 4.9]),
        z=np.array([0.0, 0.0, 0.0, 0.0]),
    ).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )
    init = _maybe_rotate_seeds(raw_init, mesh)
    numerics = NumericsConfig(dt=_DT, integrator="rk2", temporal_interp=True)
    section = {
        "grids": {"g": {"lonlat": {"lon": [-2.0, 2.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "ages", "type": "snapshots", "grid": "g", "by": ["cell"],
                   "ages_days": [2.0 / 24.0], "per_particle": True}],
    }

    uncut_store = tmp_path / "uncut.zarr"
    stats_u = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=n_steps,
                              numerics=numerics, output_path=str(uncut_store))
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_u)

    leg1_store = tmp_path / "leg1.zarr"
    rst_path = tmp_path / "leg1_restart.nc"
    stats1 = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=n_steps,
                             numerics=numerics, output_path=str(leg1_store))
    synth.run(case, init, numerics, n_steps=cut, stats=stats1,
              checkpoint_freq=cut, restart_path=str(rst_path))
    rst = load_restart(str(rst_path))
    # Confirm pulse-0 particles actually moved in leg 1 so state.lon != release_lon
    assert not np.allclose(rst["state"].lon[:2], rst["state"].release_lon[:2])

    leg2_store = tmp_path / "leg2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=n_steps,
                             start_step_i=cut, numerics=numerics, output_path=str(leg2_store),
                             restart=rst["statistics"])
    synth.run(case, rst["state"], numerics, n_steps=n_steps - cut, stats=stats2,
              start_step_i=cut, sim_time_start=float(cut) * _DT)

    merged = concat_statistics([str(leg1_store), str(leg2_store)],
                               str(tmp_path / "merged.zarr"), kind="legs")
    ds.close()

    cols = ("release_lon", "release_lat", "release_z", "release_n")
    t_uncut = open_statistics(str(uncut_store)).table("_set")
    t_leg2 = open_statistics(str(leg2_store)).table("_set")
    t_merged = open_statistics(str(merged)).table("_set")
    _assert_tables_bitwise(t_leg2, t_uncut, cols)
    _assert_tables_bitwise(t_merged, t_uncut, cols)


def test_release_columns_are_not_in_the_restart(tmp_path):
    import netCDF4

    case = synth.case_3d(n_time=8)
    numerics = _numerics_3d(integrator="rk2")
    init = make_state(np.array([4.6, 4.8, 5.0]), np.array([4.6, 4.8, 5.0]),
                      z=np.array([10.0, 15.0, 20.0]))
    ages = [1.0 / 24.0, 3.0 / 24.0]

    store_pp = tmp_path / "pp.zarr"
    rst_path = tmp_path / "pp_restart.nc"
    stats_pp = synth.stats_for(_snap_section(ages, per_particle=True), case, tmp_path,
                               n_particles=3, planned_steps=4, numerics=numerics,
                               output_path=str(store_pp))
    synth.run(case, init, numerics, n_steps=4, stats=stats_pp,
              checkpoint_freq=4, restart_path=str(rst_path))

    # Inspect the NetCDF restart file directly: no restart_stats___set__* release variable
    with netCDF4.Dataset(str(rst_path)) as nc:
        var_names = list(nc.variables.keys())
    assert not any("release_lon" in v and "restart_stats___set__" in v for v in var_names)
    assert not any(v.startswith("restart_stats___set__") for v in var_names)

    rst = load_restart(str(rst_path))
    rst_arrays = rst["statistics"]["arrays"]
    assert "_set" not in rst_arrays
    # Restart state of snapshots holds pos_* only (never ages_days)
    assert set(rst_arrays["ages"]) == {"pos_lon", "pos_lat", "pos_z", "pos_state"}

    # Memory estimate has no term for the release columns (only 25 B * P * ages for the table)
    stats_plain = synth.stats_for(_snap_section(ages, per_particle=None), case, tmp_path,
                                  n_particles=3, planned_steps=4, numerics=numerics)
    synth.run(case, init, numerics, n_steps=4, stats=stats_plain)
    mem_pp = dict(stats_pp.memory)
    mem_plain = dict(stats_plain.memory)
    want_delta = 3 * len(ages) * 25
    assert mem_pp["particle state"] - mem_plain["particle state"] == want_delta
    assert mem_pp["checkpoint copies"] - mem_plain["checkpoint copies"] == want_delta


def test_context_release_arrays_without_an_item_that_needs_them(tmp_path):
    section_pp = _snap_section([2.0 / 24.0], per_particle=True)
    stats_pp, init = synth.hand_set(tmp_path, section_pp, [4.2, 5.1], [4.3, 5.2], [0, 1])
    assert not getattr(stats_pp.item("ages"), "needs_release_positions", False)
    assert stats_pp.ctx.release_lon is not None
    assert stats_pp.ctx.release_lat is not None
    assert stats_pp.ctx.release_z is not None
    assert not stats_pp.ctx.release_lon.flags.writeable
    np.testing.assert_array_equal(stats_pp.ctx.release_lon, [4.2, 5.1])
    np.testing.assert_array_equal(stats_pp.ctx.release_lat, [4.3, 5.2])

    section_plain = _snap_section([2.0 / 24.0], per_particle=None)
    stats_plain, _ = synth.hand_set(tmp_path, section_plain, [4.2, 5.1], [4.3, 5.2], [0, 1])
    assert stats_plain.ctx.release_lon is None
    assert stats_plain.ctx.release_lat is None
    assert stats_plain.ctx.release_z is None


# ---------------------------------------------------------------------------
# 2-D layout, rotated frame, restart/legs, shards, seed_grid, jobs merge
# ---------------------------------------------------------------------------

def test_2d_run_has_no_z_column_and_17_bytes(tmp_path):
    ages = [1.0 / 24.0, 3.0 / 24.0]
    store = tmp_path / "pos2d.zarr"
    stats, init = synth.hand_set(
        tmp_path, _snap_section(ages, per_particle=True),
        [4.2, 4.6, 5.0], [4.3, 4.7, 5.1], [0, 0, 0],
        n_steps=4, output_path=str(store),
    )
    item = stats.item("ages")
    assert item.state_bytes_for(100, three_d=False) == 100 * len(ages) * 17
    assert item.state_bytes_for(100, three_d=True) == 100 * len(ages) * 25
    for g in range(4):
        synth.hand_step(stats, init, g, [_ALIVE] * 3)
    stats.commit(3)

    assert set(item.state_out()) == {"pos_lon", "pos_lat", "pos_state"}
    res = open_statistics(str(store))
    tbl = res.table("ages")
    assert set(tbl.variables) == {"lon", "lat", "state", "ages_days", "last_covered_step"}
    assert "z" not in tbl.variables
    # _set still carries release_z (the seed's value) even in a 2-D run
    tset = res.table("_set")
    assert "release_z" in tset.variables
    np.testing.assert_array_equal(tset["release_z"].values, np.zeros(3, dtype=np.float64))


def test_rotated_run_gives_geographic_positions(tmp_path):
    from tests.test_rotated_frame import _midlat_fesom2_files

    age_steps = [1, 4]

    def _run_one(sub, rotation):
        sub.mkdir()
        mp, dp, _lon, _lat = _midlat_fesom2_files(
            sub, tag="rotpos", lat_centre=5.0, lon_centre=0.0, n_time=8
        )
        reader = get_reader("fesom2")
        mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation=rotation))
        ds = reader.open_dataset(str(dp))
        case = synth.Case(mesh=mesh, ds=ds, reader=reader,
                          mode=ModeConfig(Fdrift2D=True, Fdrift3D=False),
                          file_times=np.arange(8, dtype=np.float64) * _DT, file_dt=_DT)
        raw = make_state(np.array([-0.1, 0.0, 0.1]), np.array([4.9, 5.0, 5.1]))
        init = _maybe_rotate_seeds(raw, mesh)
        numerics = NumericsConfig(dt=_DT, integrator="rk2", temporal_interp=True, output_freq=1)
        section = {
            "grids": {"g": {"lonlat": {"lon": [-2.0, 2.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
            "items": [{"name": "ages", "type": "snapshots", "grid": "g", "by": ["cell"],
                       "ages_days": [s / 24.0 for s in age_steps], "per_particle": True}],
        }
        store = sub / "s.zarr"
        stats = synth.stats_for(section, case, sub, n_particles=3, planned_steps=5,
                                numerics=numerics, output_path=str(store))
        rec = synth.run(case, init, numerics, n_steps=5, stats=stats)["record"].to_arrays()
        ds.close()
        return open_statistics(str(store)), rec

    plain, _rec_p = _run_one(tmp_path / "plain", None)
    rot, rec_r = _run_one(tmp_path / "rot", "fesom2")
    tp, tr = plain.table("ages"), rot.table("ages")
    np.testing.assert_array_equal(tr["state"].values, tp["state"].values)
    # Rotated table matches the rotated run's own geographic trajectory records to rounding
    for k, nk in enumerate(age_steps):
        np.testing.assert_allclose(tr["lon"].values[:, k], rec_r["lon"][nk - 1, :],
                                   atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(tr["lat"].values[:, k], rec_r["lat"][nk - 1, :],
                                   atol=1e-11, rtol=0.0)
    # Rotated vs unrotated trajectories differ by ~2e-7 deg from chart curvature (vs ~42 deg unrotated)
    np.testing.assert_allclose(tr["lon"].values, tp["lon"].values, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(tr["lat"].values, tp["lat"].values, atol=1e-6, rtol=0.0)
    sp, sr = plain.table("_set"), rot.table("_set")
    np.testing.assert_allclose(sr["release_lon"].values, sp["release_lon"].values,
                               atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(sr["release_lat"].values, sp["release_lat"].values,
                               atol=1e-11, rtol=0.0)


def test_restart_round_trip_and_two_legs(tmp_path):
    n_steps = 10
    cut = 5
    ages = [2.0 / 24.0, 8.0 / 24.0]  # age 0 reached in leg 1, age 1 reached in leg 2
    case = synth.case_3d(n_time=n_steps + 2)
    numerics = _numerics_3d(integrator="rk2")
    rs = np.array([0, 0, 1, 1], dtype=np.int32)
    init = make_state(
        np.array([4.6, 4.8, 4.7, 4.9]),
        np.array([4.6, 4.8, 4.7, 4.9]),
        z=np.array([10.0, 20.0, 15.0, 25.0]),
    ).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )
    section = _snap_section(ages, per_particle=True)

    uncut = tmp_path / "uncut.zarr"
    stats_u = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=n_steps,
                              numerics=numerics, output_path=str(uncut))
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_u)

    leg1 = tmp_path / "leg1.zarr"
    rst_path = tmp_path / "leg1_restart.nc"
    stats1 = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=n_steps,
                             numerics=numerics, output_path=str(leg1))
    synth.run(case, init, numerics, n_steps=cut, stats=stats1,
              checkpoint_freq=cut, restart_path=str(rst_path))
    rst = load_restart(str(rst_path))
    assert rst["step_i"] == cut - 1

    # After leg 1: age 0 reached, age 1 still not reached
    t1 = open_statistics(str(leg1)).table("ages")
    assert t1["state"].values[:, 0].tolist() == [1, 1, 1, 1]
    assert t1["state"].values[:, 1].tolist() == [0, 0, 0, 0]

    leg2 = tmp_path / "leg2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=4, planned_steps=n_steps,
                             start_step_i=cut, numerics=numerics, output_path=str(leg2),
                             restart=rst["statistics"])
    synth.run(case, rst["state"], numerics, n_steps=n_steps - cut, stats=stats2,
              start_step_i=cut, sim_time_start=float(cut) * _DT)

    merged = concat_statistics([str(leg1), str(leg2)], str(tmp_path / "merged.zarr"), kind="legs")
    res_u = open_statistics(str(uncut))
    res_m = open_statistics(str(merged))
    _assert_tables_bitwise(res_m.table("ages"), res_u.table("ages"),
                           ("lon", "lat", "z", "state", "ages_days"))
    _assert_tables_bitwise(res_m.table("_set"), res_u.table("_set"),
                           ("particle", "release_lon", "release_lat", "release_z", "release_n"))
    for var in res_u.items["ages"].data_vars:
        np.testing.assert_array_equal(
            res_m.items["ages"][var].values, res_u.items["ages"][var].values, err_msg=var
        )


def test_resume_without_a_positions_array_is_refused(tmp_path):
    n_steps = 8
    cut = 4
    case = synth.case_3d(n_time=n_steps + 2)
    numerics = _numerics_3d(integrator="rk2")
    init = make_state(np.array([4.7, 4.9]), np.array([4.7, 4.9]), z=np.array([10.0, 20.0]))
    section = _snap_section([2.0 / 24.0, 6.0 / 24.0], per_particle=True)

    leg1 = tmp_path / "leg1.zarr"
    rst_path = tmp_path / "leg1_restart.nc"
    stats1 = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=n_steps,
                             numerics=numerics, output_path=str(leg1))
    synth.run(case, init, numerics, n_steps=cut, stats=stats1,
              checkpoint_freq=cut, restart_path=str(rst_path))
    rst = load_restart(str(rst_path))

    broken = copy.deepcopy(rst["statistics"])
    broken["arrays"]["ages"].pop("pos_state")

    leg2 = tmp_path / "leg2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=n_steps,
                             start_step_i=cut, numerics=numerics, output_path=str(leg2),
                             restart=broken)
    with pytest.raises(ValueError, match=r"ages/pos_state"):
        synth.run(case, rst["state"], numerics, n_steps=n_steps - cut, stats=stats2,
                  start_step_i=cut, sim_time_start=float(cut) * _DT)
    assert not leg2.exists()


def test_three_shards_concatenate_to_the_single_run(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    n_total = init.n_particles
    section = _snap_section([2.0 / 24.0, 8.0 / 24.0], per_particle=True)

    full = tmp_path / "full.zarr"
    stats_full = synth.stats_for(section, case, tmp_path, n_particles=n_total,
                                 planned_steps=n_steps, numerics=numerics,
                                 output_path=str(full))
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_full)

    cuts = [0, 7, 15, n_total]
    shard_stores = []
    for k, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        s_store = tmp_path / f"shard_{k}.zarr"
        sub = init.subset(slice(lo, hi))
        stats_s = synth.stats_for(section, case, tmp_path, n_particles=hi - lo,
                                  particle_offset=lo, planned_steps=n_steps,
                                  numerics=numerics, output_path=str(s_store))
        stats_s.expected_particles = (0, n_total)
        synth.run(case, sub, numerics, n_steps=n_steps, stats=stats_s, particle_offset=lo)
        shard_stores.append(str(s_store))

    merged = concat_statistics(shard_stores, str(tmp_path / "merged_shards.zarr"),
                               kind="shards", expected_particles=n_total)
    res_f = open_statistics(str(full))
    res_m = open_statistics(str(merged))
    _assert_tables_bitwise(res_m.table("ages"), res_f.table("ages"),
                           ("lon", "lat", "state", "ages_days"))
    _assert_tables_bitwise(res_m.table("_set"), res_f.table("_set"),
                           ("particle", "release_lon", "release_lat", "release_z", "release_n"))
    for var in res_f.items["ages"].data_vars:
        np.testing.assert_array_equal(
            res_m.items["ages"][var].values, res_f.items["ages"][var].values, err_msg=var
        )


def test_seed_grid_attribute_and_its_check(tmp_path):
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=_DT, integrator="euler", temporal_interp=True)
    section_grid = _snap_section([1.0 / 24.0], per_particle=True, seed_grid={"shape": [3, 4]})
    section_plain = _snap_section([1.0 / 24.0], per_particle=True)

    # 12 particles (3 x 4, 1 pulse): accepted, root attribute is [3, 4]
    store = tmp_path / "grid12.zarr"
    init12 = make_state(np.linspace(4.0, 5.5, 12), np.linspace(4.0, 5.5, 12))
    stats12 = synth.stats_for(section_grid, case, tmp_path, n_particles=12, planned_steps=4,
                              numerics=numerics, output_path=str(store))
    synth.run(case, init12, numerics, n_steps=4, stats=stats12)
    assert open_statistics(str(store)).attrs["seed_grid"] == [3, 4]

    # Without seed_grid: root attribute absent
    store_plain = tmp_path / "plain12.zarr"
    stats_plain = synth.stats_for(section_plain, case, tmp_path, n_particles=12, planned_steps=4,
                                  numerics=numerics, output_path=str(store_plain))
    synth.run(case, init12, numerics, n_steps=4, stats=stats_plain)
    assert "seed_grid" not in open_statistics(str(store_plain)).attrs

    # 13 particles with [3, 4]: refused
    with pytest.raises(ValueError, match=r"statistics\.seed_grid:.*12.*13"):
        synth.stats_for(section_grid, case, tmp_path, n_particles=13, planned_steps=4,
                        numerics=numerics)

    # n_pulses = 2 with 24 particles (3 x 4 x 2): accepted, root attribute is [3, 4]
    parsed = parse_statistics(section_grid, tmp_path)
    cfg24 = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                      time=TimeConfig(n_steps=4, n_pulses=2, pulse_interval=1),
                      statistics=parsed)
    store24 = tmp_path / "grid24.zarr"
    stats24 = build_statistics_set(cfg24, case.mesh, case.ds, n_particles=24, particle_offset=0,
                                   planned_steps=4, output_path=str(store24))
    init24 = make_state(np.linspace(4.0, 5.5, 24), np.linspace(4.0, 5.5, 24))
    synth.run(case, init24, numerics, n_steps=4, stats=stats24)
    assert open_statistics(str(store24)).attrs["seed_grid"] == [3, 4]


def test_jobs_merge_rebases_release_n(tmp_path):
    n_steps = 8
    rebase = 4
    case = synth.case_3d(n_time=n_steps + rebase + 2, calendar="proleptic_gregorian")
    numerics = _numerics_3d(integrator="rk2")
    rs = np.array([0, 2, 1], dtype=np.int32)
    init = make_state(
        np.array([4.6, 4.8, 5.0]),
        np.array([4.6, 4.8, 5.0]),
        z=np.array([10.0, 20.0, 30.0]),
    ).replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(np.int32),
    )

    stores = []
    for job_id, start_rec in ((0, 0), (1, rebase)):
        sec = _snap_section([2.0 / 24.0, 5.0 / 24.0], per_particle=True,
                            job=job_id, headroom={"particles": 20, "steps": 30})
        st = tmp_path / f"job_{job_id}.zarr"
        stats = synth.stats_for(sec, case, tmp_path, n_particles=3, planned_steps=n_steps,
                                numerics=numerics, output_path=str(st))
        synth.run(case, init, numerics, n_steps=n_steps, stats=stats,
                  sim_time_start=float(start_rec) * _DT)
        stores.append(str(st))

    merged = concat_statistics(stores, str(tmp_path / "merged_jobs.zarr"), kind="jobs")
    res_m = open_statistics(str(merged))
    res_0 = open_statistics(stores[0])
    res_1 = open_statistics(stores[1])

    tset = res_m.table("_set")
    np.testing.assert_array_equal(tset["release_n"].values,
                                  np.concatenate([rs, rs + rebase]).astype(np.int64))
    np.testing.assert_array_equal(tset["job"].values, np.array([0, 0, 0, 1, 1, 1], dtype=np.int64))
    np.testing.assert_array_equal(
        tset["release_lon"].values,
        np.concatenate([res_0.table("_set")["release_lon"].values,
                        res_1.table("_set")["release_lon"].values]),
    )
    np.testing.assert_array_equal(
        tset["release_lat"].values,
        np.concatenate([res_0.table("_set")["release_lat"].values,
                        res_1.table("_set")["release_lat"].values]),
    )
    np.testing.assert_array_equal(
        tset["release_z"].values,
        np.concatenate([res_0.table("_set")["release_z"].values,
                        res_1.table("_set")["release_z"].values]),
    )

    # Positions table concatenated along particle with job and last_covered_step; ages_days kept
    tpos = res_m.table("ages")
    assert tpos["lon"].shape == (6, 2)
    assert tpos["ages_days"].shape == (2,)
    np.testing.assert_array_equal(tpos["job"].values, np.array([0, 0, 0, 1, 1, 1], dtype=np.int64))
    np.testing.assert_array_equal(
        tpos["last_covered_step"].values,
        np.array([7, 7, 7, 7 + rebase, 7 + rebase, 7 + rebase], dtype=np.int64),
    )
    for col in ("lon", "lat", "z", "state"):
        np.testing.assert_array_equal(
            tpos[col].values,
            np.concatenate([res_0.table("ages")[col].values,
                            res_1.table("ages")[col].values], axis=0),
            err_msg=col,
        )
    # Check raw generation dtypes too
    raw_pos = read_generation(str(merged))["tables"]["ages"]
    assert raw_pos["state"][0].dtype == np.int8
    assert raw_pos["lon"][0].dtype == np.float64
