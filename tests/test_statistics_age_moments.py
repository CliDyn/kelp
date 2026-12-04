"""In-run statistics: the ``age_moments`` item (ages, eligibility, displacement
with turns, and the cross-/along-field blocks).

Each particle contributes once per listed age, at the end of the global step
``g`` whose age in steps ``(g + 1) - max(release_step, 0)`` equals ``n_k``.
Eligibility is resolved in order: missing cohort (``no_cohort``), missing
release field index ``k0`` with ``by: field_index`` (``no_field``), non-ALIVE
post-hook status (``ended``), and then block by block (matched validity across
each block's values).  Synthetic data in ``tmp_path`` only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import check_headroom
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import info_lines, parse_statistics
from kelp.statistics.grids import GridSpec, build_grid
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import read_generation
from kelp.statistics.weights import resolve_weights
from kelp.writers import load_restart, write_restart_file
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise
from tests._stats_tracks import antimeridian_case, drive

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
DT = 3600.0


def _fold_lon(lon: np.ndarray) -> np.ndarray:
    """Fold longitudes into ``[-180, 180)``."""
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


def _write_field(path: Path, grid_spec: dict, data: np.ndarray, *,
                 var: str = "f", dims: tuple[str, ...] = ("lat", "lon")) -> str:
    """Write a synthetic lon-lat field file whose coordinates equal the grid's centres."""
    gs = GridSpec("g", "lonlat", lon=tuple(grid_spec["lon"]), lat=tuple(grid_spec["lat"]))
    grid = build_grid(gs)
    ds = xr.Dataset(
        {var: (dims, np.asarray(data, dtype=np.float64))},
        coords={"lon": ("lon", grid.lon_centres()), "lat": ("lat", grid.lat_centres())},
    )
    ds.to_netcdf(path)
    return str(path)


def _hand_run(tmp_path, section, lon0, lat0, release, track, *,
              n_steps: int | None = None, dt: float = DT, direction: int = 1,
              output_path: str | None = None, particle_weights=None,
              particle_offset: int = 0, commit: bool = True):
    """Build and hand-drive a statistics set along ``track``; commit when asked."""
    n_steps = len(track) if n_steps is None else n_steps
    stats, init = synth.hand_set(
        tmp_path, section, lon0, lat0, release, n_steps=n_steps, dt=dt,
        direction=direction, output_path=output_path,
        particle_weights=particle_weights, particle_offset=particle_offset)
    drive(stats, init, track)
    if commit and output_path is not None:
        stats.commit(n_steps - 1 if n_steps > 0 else None)
    return stats, init


def _uniform_track(lon0, lat0, dlon_step, dlat_step, n_steps, *, fold: bool = False):
    """Constant-velocity track of ``n_steps`` post-hook states (all ALIVE)."""
    lon = np.asarray(lon0, dtype=np.float64)
    lat = np.asarray(lat0, dtype=np.float64)
    dlon = np.asarray(dlon_step, dtype=np.float64)
    dlat = np.asarray(dlat_step, dtype=np.float64)
    st = np.full(lon.shape, ALIVE, dtype=np.int32)
    out = []
    for k in range(1, n_steps + 1):
        lo = lon + k * dlon
        if fold:
            lo = _fold_lon(lo)
        la = lat + k * dlat
        out.append((lo, la, st.copy()))
    return out


# ---------------------------------------------------------------------------
# Displacement block and turns
# ---------------------------------------------------------------------------

def test_uniform_flow_gives_exact_sums(tmp_path):
    """Uniform eastward flow from the equator: exact integer sums and means at 4 and 8 steps."""
    store = tmp_path / "u.zarr"
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [4.0 / 24.0, 8.0 / 24.0],
                   "displacement": True}],
    }
    track = _uniform_track([0.0], [0.0], [0.125], [0.0], 8)
    _hand_run(tmp_path, section, [0.0], [0.0], [0], track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    # dx = 0.5 * 111120 = 55560 m -> I = 556; dx = 1.0 * 111120 = 111120 m -> I = 1111
    assert ds["sum_dx"].values.tolist() == [556, 1111]
    assert ds["sum_dx__dx"].values.tolist() == [556 ** 2, 1111 ** 2]
    assert ds["n_disp"].values.tolist() == [1, 1]
    assert ds["sum_dy"].values.tolist() == [0, 0]
    np.testing.assert_allclose(ds["mean_dx"].values, [55600.0, 111100.0])


def test_release_latitude_scales_dx(tmp_path):
    """Zonal displacement scales with ``cos(lat_release)``."""
    store = tmp_path / "lat60.zarr"
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [4.0 / 24.0, 8.0 / 24.0],
                   "displacement": True}],
    }
    track = _uniform_track([0.0], [60.0], [0.125], [0.0], 8)
    _hand_run(tmp_path, section, [0.0], [60.0], [0], track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    cos60 = np.cos(60.0 * DEG2RAD)
    want = [int(np.rint(dlon * cos60 * METERS_PER_DEG_LAT / 100.0)) for dlon in (0.5, 1.0)]
    assert ds["sum_dx"].values.tolist() == want
    assert ds["sum_dx__dx"].values.tolist() == [w * w for w in want]
    assert ds["sum_dy"].values.tolist() == [0, 0]


def test_steps_across_180_in_both_senses(tmp_path):
    """Crossings of the antimeridian eastward and westward update ``turns`` to +1 and -1."""
    store = tmp_path / "am.zarr"
    section = {
        "grids": {"g": {"lonlat": {"lon": [-180.0, 180.0, 10.0], "lat": [-10.0, 10.0, 10.0]}}},
        "labels": {"hemis": {"grid": "g", "boxes": {
            "east_side": [170.0, 180.0, -10.0, 10.0],
            "west_side": [-180.0, -170.0, -10.0, 10.0],
        }}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "hemis"}},
        "items": [{"name": "m", "type": "age_moments", "by": ["cohort"],
                   "ages_days": [8.0 / 24.0], "displacement": True}],
    }
    track = _uniform_track([179.9, -179.9], [0.0, 0.0], [0.125, -0.125], [0.0, 0.0], 8, fold=True)
    stats, _ = _hand_run(tmp_path, section, [179.9, -179.9], [0.0, 0.0], [0, 0], track,
                         output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    assert ds["sum_dx"].values[0].tolist() == [1111, -1111]
    assert ds["n_disp"].values[0].tolist() == [1, 1]
    turns = stats.item("m").state_out()["turns"]
    assert turns.dims == ("particle",)
    assert turns.data.dtype == np.int16
    assert turns.data.tolist() == [1, -1]


def test_a_circuit_of_the_globe_is_within_the_default_bound(tmp_path):
    """360 degrees at the equator fits the default 5e7 m bound; 480 degrees is beyond it."""
    # +120 degrees per step folded to [-180, 180): 120, -120, 0, 120
    track = _uniform_track([0.0], [0.0], [120.0], [0.0], 4, fold=True)
    # Under beyond_max: count — step 3 (360 deg) valid, step 4 (480 deg) beyond
    store = tmp_path / "circ.zarr"
    section_count = {
        "beyond_max": "count",
        "items": [{"name": "m", "type": "age_moments", "ages_days": [3.0 / 24.0, 4.0 / 24.0],
                   "displacement": True}],
    }
    _hand_run(tmp_path, section_count, [0.0], [0.0], [0], track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    assert ds["n_disp"].values.tolist() == [1, 0]
    assert ds["sum_dx"].values.tolist() == [400032, 0]
    assert ds["beyond_disp"].values.tolist() == [0, 1]
    assert ds["invalid_disp"].values.tolist() == [0, 0]

    # Under beyond_max: refuse — stops at step 3 (the 4th step) naming 'dx', step 3 and particle
    section_refuse = {
        "beyond_max": "refuse",
        "items": [{"name": "m", "type": "age_moments", "ages_days": [3.0 / 24.0, 4.0 / 24.0],
                   "displacement": True}],
    }
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    init = make_state(np.array([0.0]), np.array([0.0]))
    init = init.replace(release_step=np.array([0], dtype=np.int32))
    stats = synth.stats_for(section_refuse, case, tmp_path, n_particles=1, planned_steps=4,
                            numerics=numerics, particle_offset=17)
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=4,
                particle_offset=17, realization_id=0)
    with pytest.raises(ValueError, match=r"'dx'.*step 3.*particle 17"):
        drive(stats, init, track)


def test_turns_change_only_on_the_stated_steps(tmp_path):
    """Turns ignore BEACHED pre-step jumps, OUTSIDE exits and NaN longitudes,
    and count ALIVE -> BEACHED steps with finite longitudes."""
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "displacement": True}],
    }
    # particle 0: BEACHED->BEACHED jumping 179.9 -> -179.9 (unchanged)
    # particle 1: ALIVE->OUTSIDE jumping 179.9 -> -179.9 (unchanged)
    # particle 2: ALIVE->ALIVE with NaN lon1 (unchanged)
    # particle 3: ALIVE->BEACHED jumping 179.9 -> -179.9 (counts +1)
    # particle 4: ALIVE->ALIVE with NaN lon0 (unchanged)
    lon0 = [179.9, 179.9, 179.9, 179.9, np.nan]
    lat0 = [0.0] * 5
    stats, init = synth.hand_set(tmp_path, section, lon0, lat0, [0] * 5, n_steps=2)
    init = init.replace(status=np.array([BEACHED, ALIVE, ALIVE, ALIVE, ALIVE], dtype=np.int32))
    step0_post = init.replace(
        lon=np.array([-179.9, -179.9, np.nan, -179.9, -179.9], dtype=np.float64),
        lat=np.zeros(5, dtype=np.float64),
        status=np.array([BEACHED, OUTSIDE, ALIVE, BEACHED, ALIVE], dtype=np.int32),
    )
    stats.update(init, step0_post, 0)
    assert stats.item("m").state_out()["turns"].data.tolist() == [0, 0, 0, 1, 0]


def test_resuspension_step_does_not_move_the_particle(tmp_path):
    """Run-level invariant: every step with status0 BEACHED and status1 ALIVE has ``view.moved`` False."""
    from tests.test_statistics_counts import _beaching_case

    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [0.25], "displacement": True}],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics)
    item = stats.item("m")
    orig_update = item.update
    resuspended_count = 0
    moved_on_resuspend = 0

    def spy_update(view):
        nonlocal resuspended_count, moved_on_resuspend
        resusp = (view.status0 == BEACHED) & (view.status1 == ALIVE)
        if resusp.any():
            resuspended_count += int(resusp.sum())
            moved_on_resuspend += int((resusp & view.moved).sum())
        orig_update(view)

    item.update = spy_update
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats)
    assert resuspended_count > 0
    assert moved_on_resuspend == 0


def test_integrator_longitudes_are_folded(tmp_path):
    """Run-level on ``antimeridian_case``: post-hook longitudes stay in ``[-180, 180)``,
    ``turns`` becomes 1 after crossing 180 E, and ``sum_dx`` matches the continuous track."""
    case = antimeridian_case(tmp_path, n_time=6)
    init = make_state(np.array([179.95]), np.array([5.0]))
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    store = tmp_path / "am_run.zarr"
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [3.0 / 24.0],
                   "displacement": True}],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=3,
                            numerics=numerics, output_path=str(store))
    item = stats.item("m")
    orig_update = item.update
    turns_after_step = []
    lons_seen = []

    def spy_update(view):
        lons_seen.append(float(view.lon1[0]))
        orig_update(view)
        turns_after_step.append(int(item.state_out()["turns"].data[0]))

    item.update = spy_update
    out = synth.run(case, init, numerics, n_steps=3, stats=stats)
    rec = out["record"].to_arrays()
    assert all(-180.0 <= lo < 180.0 for lo in lons_seen)
    assert any(lo < 0.0 for lo in lons_seen)
    cross_idx = next(i for i, lo in enumerate(lons_seen) if lo < 0.0)
    assert turns_after_step[cross_idx:] == [1] * (len(turns_after_step) - cross_idx)
    lon1_final = float(rec["lon"][-1, 0])
    assert -180.0 <= lon1_final < 180.0
    want = int(np.rint(((lon1_final + 360.0) - 179.95) * np.cos(5.0 * DEG2RAD)
                       * METERS_PER_DEG_LAT / 100.0))
    ds = open_statistics(str(store)).items["m"]
    assert ds["sum_dx"].values.tolist() == [want]
    assert ds["n_disp"].values.tolist() == [1]


# ---------------------------------------------------------------------------
# Eligibility, denominator identity, ended / resumed
# ---------------------------------------------------------------------------

def test_eligibility_order_and_the_denominator_identity(tmp_path):
    """Eligibility order (``no_cohort`` -> ``no_field`` -> ``ended`` -> block validity),
    matched validity across a block, and the exact denominator identity per age and block."""
    # Grid covers lon [3, 7], lat [3, 7] -> centres 3.25 .. 6.75.
    grid_def = {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    LON, LAT = np.meshgrid(lon_c, lat_c)
    # 2-entry across field: F_0 = lat - 4.0, F_1 = lat - 6.0
    f_data = np.stack([LAT - 4.0, LAT - 6.0], axis=0)
    # 2-entry along field: A = lon, with a NaN patch around (6.25, 4.25) so across is finite
    # while along is NaN for particles landing there (tests matched validity within the block)
    a_data = np.stack([LON.copy(), LON.copy()], axis=0)
    nan_mask = (LON >= 6.0) & (LAT <= 4.5)
    a_data[:, nan_mask] = np.nan
    f_path = _write_field(tmp_path / "f.nc", grid_def, f_data, var="f",
                          dims=("field", "lat", "lon"))
    a_path = _write_field(tmp_path / "a.nc", grid_def, a_data, var="a",
                          dims=("field", "lat", "lon"))

    store = tmp_path / "elig.zarr"
    section = {
        "beyond_max": "count",
        "grids": {"g": {"lonlat": grid_def}},
        "labels": {"src": {"grid": "g", "boxes": {
            "south": [3.0, 7.0, 3.0, 5.0],
            "north": [3.0, 7.0, 5.0, 6.5],
        }}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
        "fields": {
            "cross": {"grid": "g", "file": f_path, "var": "f"},
            "along": {"grid": "g", "file": a_path, "var": "a"},
        },
        "quantities": {
            "cross": {"quantum": 0.01, "max": 10.0},
            "along": {"quantum": 0.01, "max": 10.0},
        },
        "items": [{
            "name": "m",
            "type": "age_moments",
            "by": ["cohort", "field_index"],
            "ages_days": [2.0 / 24.0, 4.0 / 24.0],
            "displacement": True,
            "across": "cross",
            "along": "along",
        }],
    }

    P = 60
    rng = np.random.default_rng(7)
    lon0 = np.full(P, 4.0, dtype=np.float64)
    lat0 = np.full(P, 4.0, dtype=np.float64)
    release = np.zeros(P, dtype=np.int32)

    # p 0..19: cohort 0 (south), k0=0 (lat 4.0)
    lat0[0:20] = 3.8 + 0.05 * np.arange(20)
    # p 20..35: cohort 1 (north), k0=1 (lat 5.6..6.2)
    lat0[20:36] = 5.6 + 0.03 * np.arange(16)
    # p 36..41: cohort 0 (south, lat 3.1 inside label box [3,5]), OUTSIDE field hull (lat < 3.25) -> no_field
    lat0[36:42] = 3.1
    # p 42..47: NO cohort (lat 6.6 inside field hull [3.25, 6.75], north of north box [5, 6.5]) -> no_cohort
    lat0[42:48] = 6.6
    # p 48..51: NO cohort AND NO k0 (lat 7.5 outside both) -> MUST go to no_cohort, NOT no_field
    lat0[48:52] = 7.5
    # p 52..55: delayed releases at step 3 (reach age 2 at g=4, never reach age 4 in 6 steps)
    lat0[52:56] = 4.1
    release[52:56] = 3
    # p 56..59: delayed releases at step 5 (reach neither age 2 nor age 4 in 6 steps)
    lat0[56:60] = 4.2
    release[56:60] = 5

    n_steps = 6
    track = []
    # Keep track of positions/statuses to compute exact valid-sample expectations
    for step in range(1, n_steps + 1):
        lo = lon0 + 0.1 * step
        la = lat0 + 0.05 * step
        st = np.where(release <= step - 1, ALIVE, NOT_RELEASED).astype(np.int32)
        # p 0..2 beached from step 2 onward
        if step >= 2:
            st[0:3] = BEACHED
        # p 3..5 outside from step 2 onward
        if step >= 2:
            st[3:6] = OUTSIDE
        # p 6..8 leave the field hull at step 2+ (invalid_field while displacement stays valid)
        if step >= 2:
            la[6:9] = 8.0
        # p 9..12 move into the along-NaN patch (lon=6.3, lat=4.2) at step 2+:
        # across is finite and non-zero, along is NaN -> invalid_field, NOT added to sum_c!
        if step >= 2:
            lo[9:13] = 6.3
            la[9:13] = 4.2
        track.append((lo, la, st))
    del rng

    _hand_run(tmp_path, section, lon0, lat0, release, track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]

    # Check exact no_cohort and no_field counts at each age
    # Released at step 0 (p 0..51) reach both ages 2 and 4; step 3 (p 52..55) reach age 2 only;
    # step 5 (p 56..59) reach neither.
    reached = [int(np.sum((release + age) <= n_steps)) for age in (2, 4)]
    assert reached == [56, 52]
    # p 42..51 have no cohort (10 particles, including p 48..51 which also have no k0)
    assert ds["no_cohort"].values.tolist() == [10, 10]
    # p 36..41 have cohort 0 and no k0 (6 particles); p 48..51 went to no_cohort instead
    assert ds["no_field"].values.tolist() == [6, 6]

    # Denominator identity for every age and every block
    for b_idx in range(2):
        ended_tot = int(ds["ended"].values[b_idx].sum())
        nc = int(ds["no_cohort"].values[b_idx])
        nf = int(ds["no_field"].values[b_idx])
        for blk in ("disp", "field"):
            got = (int(ds[f"n_{blk}"].values[b_idx].sum())
                   + int(ds[f"invalid_{blk}"].values[b_idx].sum())
                   + int(ds[f"beyond_{blk}"].values[b_idx].sum())
                   + ended_tot + nc + nf)
            assert got == reached[b_idx], (b_idx, blk, got, reached[b_idx])

    # Matched validity in the field block: p 9..12 have finite non-zero c but NaN along ->
    # they must be in invalid_field and MUST NOT contribute to sum_c!
    # At age 0 (2 steps), cohort 0, field_index 0:
    # eligible alive particles in cohort 0 with k0==0 are p 6..19 (p 0..5 ended) and p 52..55 (step 3 -> age 2 at g=4).
    # p 6..8 left the field hull (invalid), p 9..12 hit the along-NaN patch (invalid).
    # Valid field samples in (age=0, cohort=0, fi=0):
    # - p 13..19 (7 particles, release=0 -> age 2 at step 2: dc = +0.10 -> I(c) = 10)
    # - p 52..55 (4 particles, release=3 -> age 2 at step 5: dc = +0.25 -> I(c) = 25)
    # Total sum_c must be 7 * 10 + 4 * 25 = 170 (p 9..12 had NaN along and MUST NOT be added).
    assert int(ds["n_field"].values[0, 0, 0]) == 11
    assert int(ds["invalid_field"].values[0, 0, 0]) == 7  # p 6..8 (3) + p 9..12 (4)
    assert int(ds["sum_c"].values[0, 0, 0]) == 7 * 10 + 4 * 25


def test_ended_at_one_age_and_counted_at_a_later_one(tmp_path):
    """A particle BEACHED at age 2 and resuspended before age 5 is in ``ended`` at age 2
    and counted in the displacement block at age 5; an unreached age row stays zero."""
    store = tmp_path / "resusp.zarr"
    section = {
        "items": [{"name": "m", "type": "age_moments",
                   "ages_days": [2.0 / 24.0, 5.0 / 24.0, 9.0 / 24.0],
                   "displacement": True}],
    }
    # 8 steps: beach at step 1..2 (post-hook BEACHED at age 2), resuspend at step 3, ALIVE through step 8
    track = []
    lon = 0.0
    for step in range(1, 9):
        if step in (1, 2):
            st = BEACHED
        elif step == 3:
            st = ALIVE  # resuspension step: does not move
        else:
            lon += 0.125
            st = ALIVE
        track.append(([lon], [0.0], [st]))
    _hand_run(tmp_path, section, [0.0], [0.0], [0], track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    # Age 0 (2 steps): BEACHED -> ended[0, beached] == 1, n_disp[0] == 0
    assert ds["ended"].values[0].tolist() == [1, 0]
    assert int(ds["n_disp"].values[0]) == 0
    assert int(ds["sum_dx"].values[0]) == 0
    # Age 1 (5 steps): ALIVE after steps 4 and 5 (lon = 0.25 deg -> dx = 27780 m -> I = 278)
    assert ds["ended"].values[1].tolist() == [0, 0]
    assert int(ds["n_disp"].values[1]) == 1
    assert int(ds["sum_dx"].values[1]) == int(np.rint(0.25 * METERS_PER_DEG_LAT / 100.0))
    # Age 2 (9 steps): never reached in 8 steps -> zero everywhere, mean_dx is NaN
    for name in ("n_disp", "invalid_disp", "beyond_disp", "sum_dx", "sum_dy",
                 "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"):
        assert int(ds[name].values[2]) == 0
    assert ds["ended"].values[2].tolist() == [0, 0]
    assert np.isnan(ds["mean_dx"].values[2])
    assert np.isnan(ds["mean_dy"].values[2])


# ---------------------------------------------------------------------------
# Cross-field and along-field blocks, k0
# ---------------------------------------------------------------------------

def test_cross_field_displacement(tmp_path):
    """Cross-field and along-field sums reproduce exact integer displacements."""
    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 10.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    _lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    data = np.broadcast_to(lat_c[:, None], (lat_c.size, grid.lon_centres().size)).copy()
    f_path = _write_field(tmp_path / "lat_field.nc", grid_def, data, var="latf")
    store = tmp_path / "cross.zarr"
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"latf": {"grid": "g", "file": f_path, "var": "latf"}},
        "quantities": {"latf": {"quantum": 0.01, "max": 20.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [4.0 / 24.0, 8.0 / 24.0],
                   "across": "latf", "along": "latf"}],
    }
    track = _uniform_track([5.0], [4.0], [0.0], [0.25], 8)
    _hand_run(tmp_path, section, [5.0], [4.0], [0], track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    assert ds["n_field"].values.tolist() == [1, 1]
    assert ds["sum_c"].values.tolist() == [100, 200]
    assert ds["sum_c__c"].values.tolist() == [10000, 40000]
    assert ds["sum_a"].values.tolist() == [100, 200]
    assert ds["sum_a__a"].values.tolist() == [10000, 40000]
    assert ds["sum_a__c"].values.tolist() == [10000, 40000]
    np.testing.assert_allclose(ds["mean_c"].values, [1.0, 2.0])
    np.testing.assert_allclose(ds["mean_a"].values, [1.0, 2.0])


def test_k0_is_the_nearest_entry_at_release():
    """``release_field_index`` picks the finite entry with smallest ``|F_k|``,
    breaking ties by smallest ``k`` and returning ``-1`` when none is finite."""
    from kelp.statistics.age_moments import release_field_index

    assert release_field_index(np.array([[0.25], [-0.25], [0.75]])).tolist() == [0]
    assert release_field_index(
        np.array([[np.nan, np.nan], [0.5, np.nan], [-0.1, np.nan]])).tolist() == [2, -1]
    assert release_field_index(np.array([[np.inf, 0.0], [-np.inf, -0.0]])).tolist() == [-1, 0]


def test_field_index_bins_and_k0_is_fixed_at_release(tmp_path):
    """``k0`` is fixed at release even when the particle crosses nearer to later entries."""
    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [3.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    _LON, LAT = np.meshgrid(lon_c, lat_c)
    data = np.stack([LAT - 5.0, LAT - 5.5, LAT - 6.0], axis=0)
    f_path = _write_field(tmp_path / "multi.nc", grid_def, data, var="f",
                          dims=("field", "lat", "lon"))
    store = tmp_path / "k0.zarr"
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"f": {"grid": "g", "file": f_path, "var": "f"}},
        "quantities": {"f": {"quantum": 0.01, "max": 10.0}},
        "items": [{"name": "m", "type": "age_moments", "by": ["field_index"],
                   "ages_days": [1.0 / 24.0, 4.0 / 24.0, 7.0 / 24.0], "across": "f"}],
    }
    # Release at 5.2 (|F| = 0.2, 0.3, 0.8 -> k0 = 0), move +0.1/step to 5.9 (nearest to 5.5 and 6.0 later)
    track = _uniform_track([5.0], [5.2], [0.0], [0.1], 7)
    _hand_run(tmp_path, section, [5.0], [5.2], [0], track, output_path=str(store))
    ds = open_statistics(str(store)).items["m"]
    assert ds["field_index"].values.tolist() == [0, 1, 2]
    assert ds["n_field"].values[:, 0].tolist() == [1, 1, 1]
    assert ds["n_field"].values[:, 1].tolist() == [0, 0, 0]
    assert ds["n_field"].values[:, 2].tolist() == [0, 0, 0]
    assert ds["sum_c"].values[:, 0].tolist() == [10, 40, 70]


def test_no_finite_entry_at_release(tmp_path):
    """A particle released outside the field hull goes to ``no_field`` with ``by: field_index``
    and to ``invalid_field`` without it while its displacement block is still counted."""
    grid_def = {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    data = np.ones((2, grid.lat_centres().size, grid.lon_centres().size), dtype=np.float64)
    f_path = _write_field(tmp_path / "hull.nc", grid_def, data, var="f",
                          dims=("field", "lat", "lon"))
    store = tmp_path / "nofield.zarr"
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"f": {"grid": "g", "file": f_path, "var": "f"}},
        "quantities": {"f": {"quantum": 0.01, "max": 10.0}},
        "items": [
            {"name": "with_fi", "type": "age_moments", "by": ["field_index"],
             "ages_days": [1.0 / 24.0, 2.0 / 24.0], "displacement": True, "across": "f"},
            {"name": "no_fi", "type": "age_moments",
             "ages_days": [1.0 / 24.0, 2.0 / 24.0], "displacement": True, "across": "f"},
        ],
    }
    # Released at (1.0, 1.0) outside the hull [3.5, 6.5] x [3.5, 6.5], moving east
    track = _uniform_track([1.0], [1.0], [0.1], [0.0], 2)
    _hand_run(tmp_path, section, [1.0], [1.0], [0], track, output_path=str(store))
    res = open_statistics(str(store))
    d1, d2 = res.items["with_fi"], res.items["no_fi"]
    assert d1["no_field"].values.tolist() == [1, 1]
    assert int(d1["n_disp"].values.sum()) == 0
    assert int(d1["n_field"].values.sum()) == 0
    assert "no_field" not in d2
    assert d2["invalid_field"].values.tolist() == [1, 1]
    assert d2["n_field"].values.tolist() == [0, 0]
    assert d2["n_disp"].values.tolist() == [1, 1]


# ---------------------------------------------------------------------------
# Headroom, preflight, restart, legs, attributes, weights, info
# ---------------------------------------------------------------------------

def test_headroom_is_one_sample_per_age(tmp_path):
    """``step_bound = 1`` allows 2e7 particles x 9000 steps for ``sum_dx__dx``;
    removing ``step_bound`` fails headroom and advises ``statistics.quantities.dx.quantum``."""
    import dataclasses

    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0], "displacement": True}],
    }
    stats, _ = synth.hand_set(tmp_path, section, [4.0], [4.0], [0], n_steps=24)
    item = stats.item("m")
    Q = stats.ctx.quantities
    accs = item.accumulators_for(1, stats.ctx.clock, 9000, Q)
    assert all(a.step_bound == 1 and a.multiplicity == 1 for a in accs)
    check_headroom([(item.name, a) for a in accs], run_particles=10, run_steps=24,
                   scope_particles=20_000_000, scope_steps=9000, quantities=Q)
    dx2 = next(a for a in accs if a.name == "sum_dx__dx")
    unbounded = dataclasses.replace(dx2, step_bound=None)
    with pytest.raises(ValueError, match=r"statistics\.quantities\.dx\.quantum"):
        check_headroom([(item.name, unbounded)], run_particles=10, run_steps=24,
                       scope_particles=20_000_000, scope_steps=9000, quantities=Q)


def test_ages_must_be_whole_steps(tmp_path):
    """An age that is not a whole multiple of ``dt`` is refused in preflight before any store exists."""
    store = tmp_path / "bad_age.zarr"
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.5 / 24.0],
                   "displacement": True}],
    }
    with pytest.raises(ValueError, match=r"ages_days\[0\]"):
        synth.hand_set(tmp_path, section, [4.0], [4.0], [0], n_steps=4, dt=DT,
                       output_path=str(store))
    assert not store.exists()

    # Non-whole-step age_bins upper edges are also refused in preflight before any store exists
    store_ab = tmp_path / "bad_age_bins.zarr"
    sec_ab = {
        "age_bins": {"bad": {"every_days": 1.5 / 24.0, "max_days": 6.0 / 24.0}},
        "items": [{"name": "m", "type": "age_moments", "age_bins": "bad",
                   "displacement": True}],
    }
    with pytest.raises(ValueError, match=r"ages_days\[0\]"):
        synth.hand_set(tmp_path, sec_ab, [4.0], [4.0], [0], n_steps=4, dt=DT,
                       output_path=str(store_ab))
    assert not store_ab.exists()


def test_restart_round_trip_of_turns(tmp_path):
    """``turns`` (int16) round-trips through ``write_restart_file`` / ``load_restart``,
    and a restart missing ``turns`` is refused by name."""
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [4.0 / 24.0],
                   "displacement": True}],
    }
    track = _uniform_track([179.9, -179.9], [0.0, 0.0], [0.125, -0.125], [0.0, 0.0], 2, fold=True)
    store1 = tmp_path / "l1.zarr"
    stats1, init = _hand_run(tmp_path, section, [179.9, -179.9], [0.0, 0.0], [0, 0], track,
                             n_steps=4, output_path=str(store1), commit=False)
    payload = stats1.commit(1)
    assert payload["arrays"]["m"]["turns"].data.dtype == np.int16
    assert payload["arrays"]["m"]["turns"].data.tolist() == [1, -1]
    rpath = tmp_path / "restart.nc"
    post = init.replace(
        lon=track[-1][0], lat=track[-1][1], status=track[-1][2],
        release_lon=init.lon.copy(), release_lat=init.lat.copy(), release_z=init.z.copy(),
    )
    write_restart_file(str(rpath), post, step_i=1, file_idx=0, statistics=payload)
    loaded = load_restart(str(rpath))
    r_stats = loaded["statistics"]
    assert r_stats["arrays"]["m"]["turns"].dtype == np.int16
    assert r_stats["arrays"]["m"]["turns"].tolist() == [1, -1]

    # Missing 'turns' in restart must be refused by name
    del r_stats["arrays"]["m"]["turns"]
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    store2 = tmp_path / "l2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                             numerics=numerics, start_step_i=2, restart=r_stats,
                             output_path=str(store2))
    stats2.preflight(state=loaded["state"], mesh=case.mesh, mode=case.mode, numerics=numerics,
                     ds=case.ds, sim_time_start=2 * DT, start_time_idx=0,
                     file_times=case.file_times, n_time_total=6, on_exhausted="stop",
                     temporal_interp=True, dt=DT, direction=1, start_step_i=2, n_steps=2,
                     particle_offset=0, realization_id=0)
    with pytest.raises(ValueError, match=r"restart state has no 'turns'"):
        stats2.begin(mesh=case.mesh, state=loaded["state"], mode=case.mode, numerics=numerics,
                     t_g0=0.0, on_axis=True, epoch=None, dt=DT, direction=1,
                     start_step_i=2, n_steps=2, particle_offset=0, realization_id=0)
    assert not store2.exists()


def test_leg_cut_after_an_antimeridian_passage(tmp_path):
    """A track crossing 180 E cut after the crossing step merges to the uncut store bitwise."""
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [4.0 / 24.0, 8.0 / 24.0],
                   "displacement": True}],
    }
    track = _uniform_track([179.9], [0.0], [0.125], [0.0], 8, fold=True)
    case = synth.case_2d(n_time=10)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    init = make_state(np.array([179.9]), np.array([0.0]))
    init = init.replace(
        release_step=np.array([0], dtype=np.int32),
        release_lon=np.array([179.9]), release_lat=np.array([0.0]), release_z=np.array([0.0]),
    )

    # Uncut
    uncut = tmp_path / "uncut.zarr"
    s_all = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=8,
                            numerics=numerics, output_path=str(uncut))
    s_all.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=8,
                particle_offset=0, realization_id=0)
    drive(s_all, init, track)
    s_all.commit(7)

    # Leg 1: steps 0..2 (antimeridian crossed at step 0)
    cut = 3
    leg1 = tmp_path / "leg1.zarr"
    s1 = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=8,
                         numerics=numerics, output_path=str(leg1))
    s1.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
             on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=cut,
             particle_offset=0, realization_id=0)
    drive(s1, init, track[:cut])
    payload = s1.commit(cut - 1)
    rpath = tmp_path / "cut_restart.nc"
    mid_state = init.replace(lon=track[cut - 1][0], lat=track[cut - 1][1],
                             status=track[cut - 1][2])
    write_restart_file(str(rpath), mid_state, step_i=cut - 1, file_idx=0, statistics=payload)
    loaded = load_restart(str(rpath))

    # Leg 2: steps 3..7
    leg2 = tmp_path / "leg2.zarr"
    s2 = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=8,
                         numerics=numerics, start_step_i=cut, restart=loaded["statistics"],
                         output_path=str(leg2))
    s2.preflight(state=loaded["state"], mesh=case.mesh, mode=case.mode, numerics=numerics,
                 ds=case.ds, sim_time_start=cut * DT, start_time_idx=0,
                 file_times=case.file_times, n_time_total=10, on_exhausted="stop",
                 temporal_interp=True, dt=DT, direction=1, start_step_i=cut,
                 n_steps=8 - cut, particle_offset=0, realization_id=0)
    s2.begin(mesh=case.mesh, state=loaded["state"], mode=case.mode, numerics=numerics,
             t_g0=0.0, on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=cut,
             n_steps=8 - cut, particle_offset=0, realization_id=0)
    drive(s2, loaded["state"], track[cut:], start_step=cut)
    s2.commit(7)

    merged = tmp_path / "merged.zarr"
    concat_statistics([str(leg1), str(leg2)], str(merged), kind="legs")
    du = open_statistics(str(uncut)).items["m"]
    dm = open_statistics(str(merged)).items["m"]
    assert dm["sum_dx"].values.tolist() == [556, 1111]
    for name in du.data_vars:
        assert_bitwise(dm[name].values, du[name].values, name)


def test_attributes(tmp_path):
    """Group attributes carry ``measure``, ``moment_steps``, ``blocks``, ``symbols``,
    ``quantities``, ``rounding_term``, ``beyond_max`` and ``displacement_convention``."""
    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    data = np.zeros((grid.lat_centres().size, grid.lon_centres().size), dtype=np.float64)
    f_path = _write_field(tmp_path / "f.nc", grid_def, data, var="f")
    store = tmp_path / "attrs.zarr"
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"cross": {"grid": "g", "file": f_path, "var": "f"}},
        "quantities": {"cross": {"quantum": 0.5, "max": 10.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0, 5.0 / 24.0],
                   "displacement": True, "across": "cross"}],
    }
    track = _uniform_track([4.0], [4.0], [0.0], [0.0], 5)
    _hand_run(tmp_path, section, [4.0], [4.0], [0], track, output_path=str(store))
    attrs = open_statistics(str(store)).items["m"].attrs
    assert attrs["measure"] == "particles at age"
    assert list(attrs["moment_steps"]) == [2, 5]
    assert attrs["blocks"] == {
        "displacement": {
            "count": "n_disp",
            "sums": ["sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"],
        },
        "field": {
            "count": "n_field",
            "sums": ["sum_c", "sum_c__c"],
        },
    }
    assert attrs["symbols"] == {"dx": "dx", "dy": "dy", "c": "cross"}
    assert set(attrs["quantities"]) == {"dx", "dy", "cross"}
    assert attrs["quantities"]["dx"] == {"quantum": 100.0, "max": 5.0e7, "units": "m"}
    assert attrs["quantities"]["cross"] == {"quantum": 0.5, "max": 10.0, "units": None}
    assert attrs["rounding_term"]["dx"] == pytest.approx(100.0 ** 2 / 12.0)
    assert attrs["rounding_term"]["cross"] == pytest.approx(0.5 ** 2 / 12.0)
    assert attrs["beyond_max"] == "refuse"
    assert "metres from the release position" in attrs["displacement_convention"]


def test_weighted_moments_keep_integers_and_decode(tmp_path):
    """Raw weighted sums and twins stay int64; ``open_statistics`` decodes count twins and
    cancels the weight quantum in ``wmean_*``."""
    store = tmp_path / "w.zarr"
    section = {
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "displacement": True, "weighted": True}],
    }
    parsed = parse_statistics(section, tmp_path)
    pw = resolve_weights(parsed.weights, np.array([0.25, 1.5]), n_particles=2)
    dlon = np.array([1000.0 / METERS_PER_DEG_LAT, 3000.0 / METERS_PER_DEG_LAT])
    track = [(dlon, np.zeros(2), np.array([ALIVE, ALIVE], dtype=np.int32))]
    _hand_run(tmp_path, parsed, [0.0, 0.0], [0.0, 0.0], [0, 0], track,
              output_path=str(store), particle_weights=pw)
    raw = read_generation(str(store))["dense"]["m"]
    assert raw["n_disp_weight"][0].dtype == np.int64
    assert raw["n_disp_weight"][0].tolist() == [1750]
    assert raw["wsum_dx"][0].dtype == np.int64
    assert raw["wsum_dx"][0].tolist() == [250 * 10 + 1500 * 30]

    ds = open_statistics(str(store)).items["m"]
    assert ds["n_disp_weight"].dtype == np.float64
    np.testing.assert_allclose(ds["n_disp_weight"].values, [1.75])
    assert ds["wsum_dx"].dtype == np.int64
    assert ds["wsum_dx"].values.tolist() == [250 * 10 + 1500 * 30]
    expected_wmean = (0.25 * 1000.0 + 1.5 * 3000.0) / 1.75
    np.testing.assert_allclose(ds["wmean_dx"].values, [expected_wmean], rtol=1e-9, atol=1e-9)


def test_primary_array_is_the_first_block_count(tmp_path):
    """An ``across``-only item sets ``primary_array == 'n_field'`` and reports its bin count
    in both ``summary_lines()`` and ``info_lines(config, ds)``."""
    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    data = np.zeros((grid.lat_centres().size, grid.lon_centres().size), dtype=np.float64)
    f_path = _write_field(tmp_path / "f.nc", grid_def, data, var="f")
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"cross": {"grid": "g", "file": f_path, "var": "f"}},
        "quantities": {"cross": {"quantum": 0.1, "max": 10.0}},
        "items": [{"name": "mf", "type": "age_moments",
                   "ages_days": [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0], "across": "cross"}],
    }
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    parsed = parse_statistics(section, tmp_path)
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=6),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parsed)
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, planned_steps=6,
                                 particle_offset=0)
    assert stats.item("mf").primary_array == "n_field"
    init = make_state(np.array([4.0, 4.5]), np.array([4.0, 4.5]))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=DT,
                    direction=1, start_step_i=0, n_steps=6, particle_offset=0, realization_id=0)
    slines = [ln for ln in stats.summary_lines() if "mf (age_moments" in ln]
    assert len(slines) == 1
    assert "3 bins" in slines[0] and "0 bins" not in slines[0]

    ilines = [ln for ln in info_lines(cfg, case.ds) if "mf (age_moments" in ln]
    assert len(ilines) == 1
    assert "3 bins" in ilines[0] and "0 bins" not in ilines[0]


@pytest.mark.parametrize("n_along", [2, 4])
def test_along_field_must_have_the_entries_of_across(tmp_path, n_along):
    """An ``along`` field whose field dim differs from ``across`` is refused by both
    ``build_statistics_set`` (before any output) and ``info_lines``."""
    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    ny, nx = grid.lat_centres().size, grid.lon_centres().size
    f_across = _write_field(tmp_path / "across.nc", grid_def, np.zeros((3, ny, nx)),
                            var="f", dims=("field", "lat", "lon"))
    f_along = _write_field(tmp_path / f"along_{n_along}.nc", grid_def,
                           np.zeros((n_along, ny, nx)), var="g", dims=("field", "lat", "lon"))
    store = tmp_path / f"bad_{n_along}.zarr"
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {
            "cross": {"grid": "g", "file": f_across, "var": "f"},
            "along": {"grid": "g", "file": f_along, "var": "g"},
        },
        "quantities": {
            "cross": {"quantum": 0.1, "max": 10.0},
            "along": {"quantum": 0.1, "max": 10.0},
        },
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "across": "cross", "along": "along"}],
    }
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=4),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    pattern = rf"along.*{n_along} entries.*3 entries"
    with pytest.raises(ValueError, match=pattern):
        build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, planned_steps=4,
                             particle_offset=0, output_path=str(store))
    assert not store.exists()
    with pytest.raises(ValueError, match=pattern):
        info_lines(cfg, case.ds)


def test_kelp_info_runs_with_an_age_moments_item(tmp_path):
    """``info_lines`` returns a summary line for an ``age_moments`` item."""
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    section = {
        "items": [{"name": "disp", "type": "age_moments",
                   "ages_days": [1.0 / 24.0, 2.0 / 24.0], "displacement": True}],
    }
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=6),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    lines = info_lines(cfg, case.ds)
    assert any("disp (age_moments" in ln for ln in lines)


# ---------------------------------------------------------------------------
# Release velocity, velocity block and Davis block
# ---------------------------------------------------------------------------

def _vel_numerics(dt: float = DT, integrator: str = "euler", temporal: bool = True, **kw):
    kw.setdefault("uv_interp", "barycentric")
    kw.setdefault("w_interp", "barycentric")
    kw.setdefault("sample_interp", "barycentric")
    return NumericsConfig(dt=float(dt), integrator=integrator, temporal_interp=temporal, **kw)


def _case_2d_const(*, n_time: int = 10, u=0.25, v=-0.1):
    """2-D FESOM2 node-velocity case with specified ``unod`` / ``vnod``."""
    import dataclasses

    case = synth.case_2d(n_time=n_time, node_velocity=True)
    nn = case.mesh.n_nodes
    shape = (n_time, nn)
    ds = xr.Dataset(
        {
            "unod": (("time", "nod2"), np.broadcast_to(np.asarray(u, dtype=np.float64), shape).copy()),
            "vnod": (("time", "nod2"), np.broadcast_to(np.asarray(v, dtype=np.float64), shape).copy()),
            "ssh": (("time", "nod2"), np.zeros(shape, dtype=np.float64)),
        },
        coords={"time": case.ds.coords["time"]},
    )
    return dataclasses.replace(case, ds=ds)


def _write_reference(path: Path, lon_spec, lat_spec, u_val, v_val, *,
                     layers: int | None = None) -> str:
    """Write a lon-lat reference NetCDF whose coordinates match cell centres."""
    g = build_grid(GridSpec("r", "lonlat", lon=tuple(lon_spec), lat=tuple(lat_spec)))
    lon_c, lat_c = g.lon_centres(), g.lat_centres()
    if layers is None:
        dims = ("lat", "lon")
        shape = (g.nlat, g.nlon)
        coords = {"lat": lat_c, "lon": lon_c}
    else:
        dims = ("layer", "lat", "lon")
        shape = (int(layers), g.nlat, g.nlon)
        coords = {"layer": np.arange(int(layers), dtype=np.int32), "lat": lat_c, "lon": lon_c}
    ds = xr.Dataset(
        {
            "u_ref": (dims, np.broadcast_to(np.asarray(u_val, dtype=np.float64), shape).copy()),
            "v_ref": (dims, np.broadcast_to(np.asarray(v_val, dtype=np.float64), shape).copy()),
        },
        coords=coords,
    )
    ds.to_netcdf(path)
    return str(path)


def _run_vel(case, init, numerics, section, tmp_path, *, n_steps: int,
             direction: int = 1, sample_dump=None, particle_offset: int = 0,
             particle_weights=None, start_step_i: int = 0, planned_steps: int | None = None,
             sim_time_start: float | None = None, restart=None, checkpoint_freq: int = 0,
             restart_path=None, store_name: str = "vel.zarr"):
    """Build a statistics set and run ``run_single_realization`` with preflight."""
    store = tmp_path / store_name
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=init.n_particles,
        planned_steps=n_steps if planned_steps is None else planned_steps,
        numerics=numerics, output_path=str(store), sample_dump=sample_dump,
        particle_offset=particle_offset, particle_weights=particle_weights,
        start_step_i=start_step_i, restart=restart,
    )
    out = synth.run(
        case, init, numerics, n_steps=n_steps, direction=direction, stats=stats,
        start_step_i=start_step_i, checkpoint_freq=checkpoint_freq,
        restart_path=restart_path, particle_offset=particle_offset,
        sim_time_start=sim_time_start,
    )
    return store, stats, out


def _dump_map(dump: list, where: str, quantity: str) -> dict[tuple[int, int], float]:
    """Map ``(g, local_particle) -> value`` from a sampler dump, refusing duplicates."""
    out: dict[tuple[int, int], float] = {}
    for rec in dump:
        if rec["where"] != where or rec["quantity"] != quantity:
            continue
        g = int(rec["g"])
        for idx, val in zip(rec["index"].tolist(), rec["value"].tolist()):
            key = (g, int(idx))
            assert key not in out, f"duplicate dump record {key} for {where}/{quantity}"
            out[key] = float(val)
    return out


def test_release_velocity_is_the_start_sample_of_the_release_step(tmp_path):
    """Release velocities equal the rounded start sample at each particle's own release step,
    and start samples are taken only for particles with ``g == release_step``."""
    case = synth.case_2d(n_time=10, node_velocity=True)
    lon = np.array([4.2, 4.5, 4.8, 5.1, 4.4, 5.2])
    lat = np.array([4.3, 4.7, 5.0, 4.6, 5.2, 4.9])
    rel = np.array([0, 0, 0, 0, 3, 3], dtype=np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
    )
    section = {
        "items": [{"name": "m", "type": "age_moments",
                   "ages_days": [2.0 / 24.0, 4.0 / 24.0], "velocity": True}],
    }
    dump: list = []
    _store, stats, _out = _run_vel(case, init, _vel_numerics(), section, tmp_path,
                                   n_steps=8, sample_dump=dump)
    u_start = _dump_map(dump, "start", "u")
    v_start = _dump_map(dump, "start", "v")
    expected_keys = {(int(r), p) for p, r in enumerate(rel.tolist())}
    assert set(u_start) == expected_keys
    assert set(v_start) == expected_keys

    st_out = stats.item("m").state_out()
    assert st_out["u_release"].dims == ("particle",)
    assert st_out["u_release"].data.dtype == np.int32
    assert st_out["v_release"].data.dtype == np.int32
    want_u = [int(np.rint(u_start[(int(rel[p]), p)] / 1e-3)) for p in range(6)]
    want_v = [int(np.rint(v_start[(int(rel[p]), p)] / 1e-3)) for p in range(6)]
    assert st_out["u_release"].data.tolist() == want_u
    assert st_out["v_release"].data.tolist() == want_v
    assert stats.item("m").sample_needs() == (frozenset({"u", "v"}), True)
    assert stats.item("m").state_bytes(6) == 48


def test_lagged_products_equal_the_dump(tmp_path):
    """All 12 velocity sums per age match the sums of products of the integer dump samples
    in both 2-D and 3-D runs."""
    for dim in (2, 3):
        sub = tmp_path / f"d{dim}"
        sub.mkdir()
        if dim == 2:
            case = synth.case_2d(n_time=10, node_velocity=True)
            init = make_state(np.array([4.3, 4.7, 5.1, 4.5]), np.array([4.4, 4.8, 4.9, 5.2]))
        else:
            case = synth.case_3d(n_time=10, node_velocity=True)
            init = make_state(np.array([4.5, 4.9, 5.2, 4.7]), np.array([4.6, 5.0, 4.8, 5.3]),
                              np.array([15.0, 30.0, 45.0, 20.0]))
        rel = np.array([0, 0, 2, 2], dtype=np.int32)
        init = init.replace(
            release_step=rel,
            status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
        )
        ages_steps = [2, 4]
        section = {
            "items": [{"name": "m", "type": "age_moments",
                       "ages_days": [s / 24.0 for s in ages_steps], "velocity": True}],
        }
        dump: list = []
        store, _stats, _out = _run_vel(case, init, _vel_numerics(), section, sub,
                                       n_steps=8, sample_dump=dump)
        u_s = _dump_map(dump, "start", "u")
        v_s = _dump_map(dump, "start", "v")
        u_e = _dump_map(dump, "end", "u")
        v_e = _dump_map(dump, "end", "v")
        ds = open_statistics(str(store)).items["m"]
        assert ds.attrs["velocity"] == "plain"
        assert ds.attrs["reference"] is None
        for k, age_s in enumerate(ages_steps):
            ur = np.array([int(np.rint(u_s[(int(rel[p]), p)] / 1e-3)) for p in range(4)],
                          dtype=np.int64)
            vr = np.array([int(np.rint(v_s[(int(rel[p]), p)] / 1e-3)) for p in range(4)],
                          dtype=np.int64)
            ut = np.array([int(np.rint(u_e[(int(rel[p]) + age_s - 1, p)] / 1e-3))
                           for p in range(4)], dtype=np.int64)
            vt = np.array([int(np.rint(v_e[(int(rel[p]) + age_s - 1, p)] / 1e-3))
                           for p in range(4)], dtype=np.int64)
            assert int(ds["n_vel"].values[k]) == 4
            assert int(ds["invalid_vel"].values[k]) == 0
            assert int(ds["beyond_vel"].values[k]) == 0
            assert int(ds["sum_ur"].values[k]) == int(ur.sum())
            assert int(ds["sum_ut"].values[k]) == int(ut.sum())
            assert int(ds["sum_ur__ur"].values[k]) == int((ur * ur).sum())
            assert int(ds["sum_ut__ut"].values[k]) == int((ut * ut).sum())
            assert int(ds["sum_ur__ut"].values[k]) == int((ur * ut).sum())
            assert int(ds["sum_vr"].values[k]) == int(vr.sum())
            assert int(ds["sum_vt"].values[k]) == int(vt.sum())
            assert int(ds["sum_vr__vr"].values[k]) == int((vr * vr).sum())
            assert int(ds["sum_vt__vt"].values[k]) == int((vt * vt).sum())
            assert int(ds["sum_vr__vt"].values[k]) == int((vr * vt).sum())
            assert int(ds["sum_ur__vt"].values[k]) == int((ur * vt).sum())
            assert int(ds["sum_vr__ut"].values[k]) == int((vr * ut).sum())
            np.testing.assert_allclose(ds["mean_ur"].values[k], ur.sum() * 1e-3 / 4.0)
            np.testing.assert_allclose(ds["mean_ut"].values[k], ut.sum() * 1e-3 / 4.0)


def test_davis_sums_run_over_the_davis_samples(tmp_path):
    """Davis sums and marginals include only particles valid in both displacement and velocity:
    an invalid field block keeps the particle in Davis, while a NaN end velocity excludes it
    from ``n_davis`` and from ``sum_davis_dx`` while leaving it in ``n_disp`` and ``sum_dx``."""
    case = _case_2d_const(n_time=6, u=0.3, v=0.1)
    lon_n = np.asarray(case.mesh.nodes_lon)
    u_arr = case.ds["unod"].values.copy()
    # At record 2 (end of step 1, age 2 steps), make u NaN for lon >= 6.0 so particle 2 (at lon 6.2)
    # has valid release velocity at step 0, moves east on steps 0-1 (non-zero dx), and hits NaN at age 2,
    # while particle 1 (at lon 5.0, moving to ~5.02) stays inside triangles with nodes <= 5.5 (all finite).
    u_arr[2, lon_n >= 6.0] = np.nan
    case.ds["unod"] = (("time", "nod2"), u_arr)

    # Field covers only [3.0, 5.0] x [3.0, 7.0] (centres 3.5, 4.5): particle 1 at lon=5.0 is outside
    # the field hull (invalid_field) while completely valid for displacement and velocity.
    grid_def = {"lon": [3.0, 5.0, 1.0], "lat": [3.0, 7.0, 1.0]}
    gs = GridSpec("fg", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    g = build_grid(gs)
    f_path = _write_field(tmp_path / "f.nc", grid_def,
                          np.ones((g.lat_centres().size, g.lon_centres().size)), var="f")

    # particle 0 at (4.0, 4.5): valid in all 4 blocks
    # particle 1 at (5.0, 4.5): invalid_field ONLY; valid in disp, vel, davis
    # particle 2 at (6.2, 4.5): valid in disp, invalid_field, invalid_vel (NaN u_t at rec 2), invalid_davis
    init = make_state(np.array([4.0, 5.0, 6.2]), np.array([4.5, 4.5, 4.5]))
    section = {
        "beyond_max": "count",
        "grids": {"fg": {"lonlat": grid_def}},
        "fields": {"cross": {"grid": "fg", "file": f_path, "var": "f"}},
        "quantities": {"cross": {"quantum": 0.1, "max": 10.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "displacement": True, "across": "cross", "velocity": True, "davis": True}],
    }
    dump: list = []
    store, _stats, out = _run_vel(case, init, _vel_numerics(), section, tmp_path,
                                  n_steps=2, sample_dump=dump)
    rec = out["record"].to_arrays()
    ds = open_statistics(str(store)).items["m"]

    assert int(ds["n_disp"].values[0]) == 3
    assert int(ds["n_field"].values[0]) == 1
    assert int(ds["invalid_field"].values[0]) == 2
    assert int(ds["n_vel"].values[0]) == 2
    assert int(ds["invalid_vel"].values[0]) == 1
    assert int(ds["n_davis"].values[0]) == 2
    assert int(ds["invalid_davis"].values[0]) == 1

    # Exact hand check over the 2 Davis-valid particles (p0 and p1) vs all 3 disp-valid particles
    cos45 = np.cos(4.5 * DEG2RAD)
    lon_end = rec["lon"][-1]
    lat_end = rec["lat"][-1]
    idx_all = np.array([
        int(np.rint((lon_end[p] - init.lon[p]) * cos45 * METERS_PER_DEG_LAT / 100.0))
        for p in range(3)
    ], dtype=np.int64)
    idy_all = np.array([
        int(np.rint((lat_end[p] - init.lat[p]) * METERS_PER_DEG_LAT / 100.0))
        for p in range(3)
    ], dtype=np.int64)
    assert idx_all[2] != 0
    assert int(ds["sum_dx"].values[0]) == int(idx_all.sum())
    assert int(ds["sum_davis_dx"].values[0]) == int(idx_all[:2].sum())
    assert int(ds["sum_davis_dx"].values[0]) != int(ds["sum_dx"].values[0])
    assert int(ds["sum_davis_dy"].values[0]) == int(idy_all[:2].sum())

    # u = 0.3 -> I = 300, v = 0.1 -> I = 100 for both p0 and p1 at start and end
    ur = ut = np.array([300, 300], dtype=np.int64)
    vr = vt = np.array([100, 100], dtype=np.int64)
    dx, dy = idx_all[:2], idy_all[:2]
    assert int(ds["sum_davis_ur"].values[0]) == int(ur.sum())
    assert int(ds["sum_davis_ut"].values[0]) == int(ut.sum())
    assert int(ds["sum_davis_vr"].values[0]) == int(vr.sum())
    assert int(ds["sum_davis_vt"].values[0]) == int(vt.sum())
    assert int(ds["sum_ut__dx"].values[0]) == int((ut * dx).sum())
    assert int(ds["sum_ut__dy"].values[0]) == int((ut * dy).sum())
    assert int(ds["sum_vt__dx"].values[0]) == int((vt * dx).sum())
    assert int(ds["sum_vt__dy"].values[0]) == int((vt * dy).sum())
    assert int(ds["sum_ur__dx"].values[0]) == int((ur * dx).sum())
    assert int(ds["sum_ur__dy"].values[0]) == int((ur * dy).sum())
    assert int(ds["sum_vr__dx"].values[0]) == int((vr * dx).sum())
    assert int(ds["sum_vr__dy"].values[0]) == int((vr * dy).sum())
    np.testing.assert_allclose(ds["mean_davis_dx"].values[0], dx.sum() * 100.0 / 2.0)


def test_eddy_release_velocity(tmp_path):
    """Eddy release velocity is the integer difference ``I(u) - I(u_ref)``; a particle released
    outside the reference grid gets ``RELEASE_INVALID`` and is counted in ``invalid_vel``."""
    from kelp.statistics.age_moments import RELEASE_INVALID

    # u = 0.2504 (I=250), u_ref = 0.2495 (I=250 half-to-even) -> eddy = 0 (I(u-u_ref) would be 1)
    # v = -0.1004 (I=-100), v_ref = -0.0995 (I=-100) -> eddy = 0
    case = _case_2d_const(n_time=6, u=0.2504, v=-0.1004)
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 5.0, 1.0], [3.0, 7.0, 2.0],
                                0.2495, -0.0995)
    # p0 at (4.0, 4.5): inside ref grid; p1 at (5.5, 4.5): outside ref grid
    init = make_state(np.array([4.0, 5.5]), np.array([4.5, 4.5]))
    section = {
        "grids": {"rg": {"lonlat": {"lon": [3.0, 5.0, 1.0], "lat": [3.0, 7.0, 2.0]}}},
        "references": {"r": {"grid": "rg", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [{"name": "m", "type": "age_moments",
                   "ages_days": [1.0 / 24.0, 2.0 / 24.0], "velocity": True, "reference": "r"}],
    }
    store, stats, _out = _run_vel(case, init, _vel_numerics(), section, tmp_path, n_steps=2)
    st_out = stats.item("m").state_out()
    assert st_out["u_release"].data.tolist() == [0, RELEASE_INVALID]
    assert st_out["v_release"].data.tolist() == [0, RELEASE_INVALID]

    ds = open_statistics(str(store)).items["m"]
    assert ds.attrs["velocity"] == "eddy"
    assert ds.attrs["reference"] == "r"
    assert ds.attrs["symbols"]["ur"] == "u_eddy"
    assert "u_eddy" in ds.attrs["quantities"]
    assert ds["n_vel"].values.tolist() == [1, 1]
    assert ds["invalid_vel"].values.tolist() == [1, 1]
    assert ds["sum_ur"].values.tolist() == [0, 0]
    assert ds["sum_ut"].values.tolist() == [0, 0]
    assert ds["sum_vr"].values.tolist() == [0, 0]
    assert ds["sum_vt"].values.tolist() == [0, 0]

    # 3-D reference with depth_bins: layer 0 ([0, 25)) has u_ref=0.2, layer 1 ([25, 100)) has 0.5
    case3 = synth.case_3d(n_time=4, node_velocity=True)
    case3.ds["unod"] = (("time", "nz1", "nod2"),
                        np.full(case3.ds["unod"].shape, 0.4, dtype=np.float64))
    case3.ds["vnod"] = (("time", "nz1", "nod2"),
                        np.zeros(case3.ds["vnod"].shape, dtype=np.float64))
    u3 = np.empty((2, 2, 2), dtype=np.float64)
    u3[0] = 0.2
    u3[1] = 0.5
    ref3 = _write_reference(tmp_path / "ref3.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0],
                            u3, np.zeros_like(u3), layers=2)
    # particle 0 at z=10 (layer 0 -> eddy +200), particle 1 at z=40 (layer 1 -> eddy -100), particle 2 at z=120 (outside -> INVALID)
    init3 = make_state(np.array([4.5, 4.5, 4.5]), np.array([4.5, 4.5, 4.5]),
                       np.array([10.0, 40.0, 120.0]))
    sec3 = {
        "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "depth_bins": {"db": [0.0, 25.0, 100.0]},
        "references": {"r3": {"grid": "rg", "depth_bins": "db", "file": ref3,
                              "u": "u_ref", "v": "v_ref"}},
        "items": [{"name": "m3", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "velocity": True, "reference": "r3"}],
    }
    sub3 = tmp_path / "d3"
    sub3.mkdir()
    store3, stats3, _ = _run_vel(case3, init3, _vel_numerics(), sec3, sub3, n_steps=1)
    assert stats3.item("m3").state_out()["u_release"].data.tolist() == [200, -100, RELEASE_INVALID]
    ds3 = open_statistics(str(store3)).items["m3"]
    assert ds3["n_vel"].values.tolist() == [2]
    assert ds3["invalid_vel"].values.tolist() == [1]
    assert ds3["sum_ur"].values.tolist() == [100]


def test_pulse_released_in_a_later_leg_has_its_release_velocity(tmp_path):
    """A delayed pulse released in leg 2 captures its start velocity in leg 2,
    and merging legs matches the uncut run bitwise."""
    from kelp.statistics.age_moments import RELEASE_INVALID

    case = synth.case_2d(n_time=12, node_velocity=True)
    lon = np.array([4.2, 4.6, 4.4, 4.9])
    lat = np.array([4.4, 4.8, 5.1, 4.6])
    rel = np.array([0, 0, 5, 5], dtype=np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
    )
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "displacement": True, "velocity": True, "davis": True}],
    }
    num = _vel_numerics()

    # Uncut 8-step run
    uncut_dir = tmp_path / "uncut"
    uncut_dir.mkdir()
    uncut_store, uncut_stats, _ = _run_vel(case, init, num, section, uncut_dir, n_steps=8)

    # Leg 1: steps 0..3 (checkpoint at step 3)
    cut = 4
    leg1_dir = tmp_path / "leg1"
    leg1_dir.mkdir()
    rpath = tmp_path / "leg1_restart.nc"
    leg1_store, _s1, _ = _run_vel(case, init, num, section, leg1_dir,
                                  n_steps=cut, planned_steps=8,
                                  checkpoint_freq=cut, restart_path=str(rpath))
    loaded = load_restart(str(rpath))

    # Leg 2: steps 4..7 (pulse released at step 5 inside leg 2)
    leg2_dir = tmp_path / "leg2"
    leg2_dir.mkdir()
    leg2_store, s2, _ = _run_vel(case, loaded["state"], num, section, leg2_dir,
                                 n_steps=8 - cut, planned_steps=8, start_step_i=cut,
                                 sim_time_start=float(cut * DT),
                                 restart=loaded["statistics"])
    ur2 = s2.item("m").state_out()["u_release"].data
    assert all(int(v) != RELEASE_INVALID for v in ur2.tolist())
    np.testing.assert_array_equal(ur2, uncut_stats.item("m").state_out()["u_release"].data)

    merged = tmp_path / "merged.zarr"
    concat_statistics([str(leg1_store), str(leg2_store)], str(merged), kind="legs")
    du = open_statistics(str(uncut_store)).items["m"]
    dm = open_statistics(str(merged)).items["m"]
    assert int(dm["n_vel"].values[0]) == 4
    for name in du.data_vars:
        assert_bitwise(dm[name].values, du[name].values, name)


def test_release_velocity_beyond_its_bound(tmp_path):
    """A release velocity beyond ``max`` stops at the release step under ``refuse``,
    and stores ``RELEASE_BEYOND`` (counted in ``beyond_vel`` / ``beyond_davis`` at every age)
    under ``count``."""
    from kelp.statistics.age_moments import RELEASE_BEYOND

    case = _case_2d_const(n_time=6, u=0.1, v=0.0)
    init = make_state(np.array([4.5]), np.array([4.5]))
    base_item = {"name": "m", "type": "age_moments",
                 "ages_days": [1.0 / 24.0, 2.0 / 24.0],
                 "displacement": True, "velocity": True, "davis": True}

    sec_refuse = {
        "beyond_max": "refuse",
        "quantities": {"u": {"max": 0.05}},
        "items": [base_item],
    }
    sub_r = tmp_path / "refuse"
    sub_r.mkdir()
    with pytest.raises(ValueError, match=r"statistics item 'm'.*'u'.*step 0.*particle 11"):
        _run_vel(case, init, _vel_numerics(), sec_refuse, sub_r, n_steps=2, particle_offset=11)

    sec_count = {
        "beyond_max": "count",
        "quantities": {"u": {"max": 0.05}},
        "items": [base_item],
    }
    sub_c = tmp_path / "count"
    sub_c.mkdir()
    store, stats, _ = _run_vel(case, init, _vel_numerics(), sec_count, sub_c, n_steps=2)
    assert stats.item("m").state_out()["u_release"].data.tolist() == [RELEASE_BEYOND]
    assert stats.item("m").state_out()["v_release"].data.tolist() == [0]
    ds = open_statistics(str(store)).items["m"]
    assert ds["beyond_vel"].values.tolist() == [1, 1]
    assert ds["beyond_davis"].values.tolist() == [1, 1]
    assert ds["n_vel"].values.tolist() == [0, 0]
    assert ds["n_davis"].values.tolist() == [0, 0]
    assert ds["invalid_vel"].values.tolist() == [0, 0]
    assert ds["invalid_davis"].values.tolist() == [0, 0]
    assert ds["n_disp"].values.tolist() == [1, 1]


def test_unreleased_particles_hold_the_invalid_value(tmp_path):
    """A restart written before a pulse holds ``RELEASE_INVALID`` for the unreleased particles;
    after the pulse's release step they hold their sampled integer velocity."""
    from kelp.statistics.age_moments import RELEASE_INVALID

    case = synth.case_2d(n_time=10, node_velocity=True)
    rel = np.array([0, 4], dtype=np.int32)
    init = make_state(np.array([4.3, 4.7]), np.array([4.5, 4.9])).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
    )
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "velocity": True}],
    }
    num = _vel_numerics()
    rpath = tmp_path / "mid_restart.nc"
    l1 = tmp_path / "l1"
    l1.mkdir()
    _run_vel(case, init, num, section, l1, n_steps=3, planned_steps=7,
             checkpoint_freq=3, restart_path=str(rpath))
    loaded = load_restart(str(rpath))
    ur_mid = loaded["statistics"]["arrays"]["m"]["u_release"]
    vr_mid = loaded["statistics"]["arrays"]["m"]["v_release"]
    assert int(ur_mid[0]) != RELEASE_INVALID
    assert int(vr_mid[0]) != RELEASE_INVALID
    assert int(ur_mid[1]) == RELEASE_INVALID
    assert int(vr_mid[1]) == RELEASE_INVALID

    l2 = tmp_path / "l2"
    l2.mkdir()
    dump: list = []
    _store2, s2, _ = _run_vel(case, loaded["state"], num, section, l2, n_steps=4,
                              planned_steps=7, start_step_i=3,
                              sim_time_start=float(3 * DT),
                              restart=loaded["statistics"], sample_dump=dump)
    u_start = _dump_map(dump, "start", "u")
    v_start = _dump_map(dump, "start", "v")
    assert set(u_start) == {(4, 1)}
    assert int(s2.item("m").state_out()["u_release"].data[1]) == int(np.rint(u_start[(4, 1)] / 1e-3))
    assert int(s2.item("m").state_out()["v_release"].data[1]) == int(np.rint(v_start[(4, 1)] / 1e-3))


def test_restart_round_trip_of_the_release_velocity(tmp_path):
    """Normal values and the two reserved sentinels survive ``write_restart_file`` /
    ``load_restart`` as int32, and missing ``u_release`` or ``v_release`` is refused by name."""
    from kelp.statistics.age_moments import RELEASE_BEYOND, RELEASE_INVALID

    # Build a 3-particle state with: particle 0 normal (u=0.02 -> 20), particle 1 RELEASE_BEYOND (u=0.1 > 0.05),
    # particle 2 unreleased at step 0 (RELEASE_INVALID).
    case = _case_2d_const(n_time=6, u=0.02, v=-0.01)
    lon_n = np.asarray(case.mesh.nodes_lon)
    u_arr = case.ds["unod"].values.copy()
    u_arr[:, lon_n >= 5.5] = 0.1
    case.ds["unod"] = (("time", "nod2"), u_arr)

    rel = np.array([0, 0, 3], dtype=np.int32)
    init = make_state(np.array([4.0, 6.0, 4.5]), np.array([4.5, 4.5, 4.5])).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
    )
    section = {
        "beyond_max": "count",
        "quantities": {"u": {"max": 0.05}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "displacement": True, "velocity": True}],
    }
    num = _vel_numerics()
    rpath = tmp_path / "vel_restart.nc"
    l1 = tmp_path / "l1"
    l1.mkdir()
    _store1, s1, _ = _run_vel(case, init, num, section, l1, n_steps=1, planned_steps=4,
                              checkpoint_freq=1, restart_path=str(rpath))
    assert s1.item("m").state_bytes(3) == 30
    loaded = load_restart(str(rpath))
    r_stats = loaded["statistics"]
    ur = r_stats["arrays"]["m"]["u_release"]
    vr = r_stats["arrays"]["m"]["v_release"]
    assert ur.dtype == np.int32 and vr.dtype == np.int32
    assert ur.tolist() == [20, RELEASE_BEYOND, RELEASE_INVALID]
    assert vr.tolist() == [-10, -10, RELEASE_INVALID]

    for missing_key in ("u_release", "v_release"):
        bad = {"meta": r_stats["meta"],
               "arrays": {k: dict(v) for k, v in r_stats["arrays"].items()}}
        del bad["arrays"]["m"][missing_key]
        bad_store = tmp_path / f"bad_{missing_key}.zarr"
        s2 = synth.stats_for(section, case, tmp_path, n_particles=3, planned_steps=4,
                             numerics=num, start_step_i=1, restart=bad,
                             output_path=str(bad_store))
        s2.preflight(state=loaded["state"], mesh=case.mesh, mode=case.mode, numerics=num,
                     ds=case.ds, sim_time_start=float(DT), start_time_idx=0,
                     file_times=case.file_times, n_time_total=6, on_exhausted="stop",
                     temporal_interp=True, dt=DT, direction=1, start_step_i=1, n_steps=3,
                     particle_offset=0, realization_id=0)
        with pytest.raises(ValueError, match=rf"restart state has no '{missing_key}'"):
            s2.begin(mesh=case.mesh, state=loaded["state"], mode=case.mode, numerics=num,
                     t_g0=0.0, on_axis=True, epoch=None, dt=DT, direction=1,
                     start_step_i=1, n_steps=3, particle_offset=0, realization_id=0)
        assert not bad_store.exists()


def test_int32_limit_of_the_release_velocity(tmp_path):
    """A velocity bound ``>= 2**31 - 1`` is refused in preflight before any trajectory file
    or statistics store is created."""
    from kelp.tracking import run_tracking

    # Single-particle case with i_max = 2.2e9 >= 2**31 - 1 whose i_max**2 = 4.84e18 < 2**63:
    # headroom passes, so only the int32 refusal in accumulators_for prevents creating the output file.
    sub_sm = tmp_path / "int32_no_headroom_hit"
    sub_sm.mkdir()
    store_sm = sub_sm / "never_sm.zarr"
    sec_sm = {
        "output_path": str(store_sm),
        "quantities": {"u": {"quantum": 1e-9, "max": 2.2}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "velocity": True}],
    }
    cfg_sm = synth.case_2d_config(sub_sm, n_particles=1, n_steps=2,
                                  node_velocity=True, statistics=sec_sm)
    with pytest.raises(ValueError, match=r"statistics\.quantities\.u:.*int32.*two reserved values"):
        run_tracking(cfg_sm, verbose=False)
    assert not Path(cfg_sm.data.output_path).exists()
    assert not store_sm.exists()

    # Standard max = 6.0, quantum = 1e-9 case
    store = tmp_path / "never_created.zarr"
    section = {
        "output_path": str(store),
        "quantities": {"u": {"quantum": 1e-9, "max": 6.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "velocity": True}],
    }
    cfg = synth.case_2d_config(tmp_path, n_particles=2, n_steps=2,
                               node_velocity=True, statistics=section)
    with pytest.raises(ValueError, match=r"statistics\.quantities\.u:.*int32.*two reserved values"):
        run_tracking(cfg, verbose=False)
    assert not Path(cfg.data.output_path).exists()
    assert not store.exists()

    # Eddy variant where u fits int32 (i_max = 1.5e9) but u_eddy exceeds 2**31 - 1 (i_max = 3e9)
    sub = tmp_path / "eddy_int32"
    sub.mkdir()
    ref_file = _write_reference(sub / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 0.1, 0.0)
    store_e = sub / "never_eddy.zarr"
    sec_e = {
        "output_path": str(store_e),
        "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "references": {"r": {"grid": "rg", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "quantities": {"u": {"quantum": 2e-9, "max": 3.0}, "u_eddy": {"max": 6.0}},
        "items": [{"name": "me", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "velocity": True, "reference": "r"}],
    }
    cfg_e = synth.case_2d_config(sub, n_particles=2, n_steps=2,
                                 node_velocity=True, statistics=sec_e)
    with pytest.raises(ValueError, match=r"statistics\.quantities\.u_eddy:.*int32.*two reserved values"):
        run_tracking(cfg_e, verbose=False)
    assert not Path(cfg_e.data.output_path).exists()
    assert not store_e.exists()


def test_headroom_of_the_velocity_and_davis_blocks(tmp_path):
    """``accumulators_for`` sets exact ``max_term`` and ``step_bound = 1`` for velocity and Davis
    blocks (with and without reference), and weighted headroom refusal advises
    ``statistics.quantities.u.quantum``."""
    case = synth.case_2d(n_time=6, node_velocity=True)
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 0.1, 0.0)
    num = _vel_numerics()
    init = make_state(np.array([4.5, 4.8]), np.array([4.5, 4.8]))

    section = {
        "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "references": {"r": {"grid": "rg", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [
            {"name": "eddy", "type": "age_moments", "ages_days": [1.0 / 24.0],
             "displacement": True, "velocity": True, "reference": "r", "davis": True},
            {"name": "plain", "type": "age_moments", "ages_days": [1.0 / 24.0],
             "displacement": True, "velocity": True, "davis": True},
        ],
    }
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4, numerics=num)
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=DT,
                    direction=1, start_step_i=0, n_steps=4, particle_offset=0, realization_id=0)
    Q = stats.plan.quantities
    accs_e = {a.name: a for a in stats.item("eddy").accumulators_for(1, stats.plan.clock, 9000, Q)}
    accs_p = {a.name: a for a in stats.item("plain").accumulators_for(1, stats.plan.clock, 9000, Q)}
    assert all(a.step_bound == 1 and a.multiplicity == 1 for a in accs_e.values())
    assert all(a.step_bound == 1 and a.multiplicity == 1 for a in accs_p.values())
    assert accs_e["sum_ur__ut"].max_term == 12000 ** 2
    assert accs_p["sum_ur__ut"].max_term == 6000 ** 2
    assert accs_e["sum_ut__dx"].max_term == 12000 * 500000
    assert accs_p["sum_ut__dx"].max_term == 6000 * 500000
    assert accs_e["sum_ut__dx"].quantities == ("u_eddy", "dx")

    # Weighted item where wsum_ut__dx reaches 2**63 while displacement sums stay below 2**63:
    # dx/dy quantum = 1e4 (i_max = 5000 -> dx^2 * wt * P = 2.5e7 * 1e4 * 2e6 = 5e17 < 2**63),
    # u quantum = 1e-4 (u_eddy i_max = 120000 -> wsum_ut__dx = 120000 * 5000 * 1e4 * 2e6 = 1.2e19 >= 2**63).
    bad_store = tmp_path / "headroom_bad.zarr"
    sec_w = {
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "headroom": {"particles": 2_000_000, "steps": 100},
        "quantities": {
            "dx": {"quantum": 10000.0},
            "dy": {"quantum": 10000.0},
            "u": {"quantum": 1e-4},
        },
        "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "references": {"r": {"grid": "rg", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [{"name": "wd", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "displacement": True, "velocity": True, "reference": "r",
                   "davis": True, "weighted": True}],
    }
    parsed_w = parse_statistics(sec_w, tmp_path)
    pw = resolve_weights(parsed_w.weights, np.array([10.0, 1.0]), n_particles=2)  # max |q_p| = 10000
    stats_w = synth.stats_for(parsed_w, case, tmp_path, n_particles=2, planned_steps=4,
                              numerics=num, particle_weights=pw, output_path=str(bad_store))
    with pytest.raises(ValueError, match=r"statistics\.quantities\.u\.quantum"):
        stats_w.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                          sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                          n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=DT,
                          direction=1, start_step_i=0, n_steps=4, particle_offset=0,
                          realization_id=0)
    assert not bad_store.exists()
    # Also verify wsum_ut__dx specifically overflows at this scope and advises u.quantum
    from kelp.statistics.quantities import resolve_quantities
    Q_w = resolve_quantities(parsed_w, scope_steps=100, three_d=False)
    accs_w = {a.name: a for a in stats_w.item("wd").accumulators_for(pw.max_term, stats.plan.clock, 100, Q_w)}
    with pytest.raises(ValueError, match=r"wsum_ut__dx.*statistics\.quantities\.u\.quantum"):
        check_headroom([("wd", accs_w["wsum_ut__dx"])], run_particles=2, run_steps=4,
                       scope_particles=2_000_000, scope_steps=100, quantities=Q_w)


def test_u_and_v_use_their_own_quanta(tmp_path):
    """Unequal quanta for ``u`` and ``v`` scale ``u_release``, ``v_release`` and mixed products
    separately."""
    case = synth.case_2d(n_time=6, node_velocity=True)
    init = make_state(np.array([4.3, 4.9]), np.array([4.5, 5.1]))
    section = {
        "quantities": {"u": {"quantum": 2e-3}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "velocity": True}],
    }
    dump: list = []
    store, stats, _ = _run_vel(case, init, _vel_numerics(), section, tmp_path,
                               n_steps=2, sample_dump=dump)
    u_s = _dump_map(dump, "start", "u")
    v_s = _dump_map(dump, "start", "v")
    u_e = _dump_map(dump, "end", "u")
    v_e = _dump_map(dump, "end", "v")

    ur = np.array([int(np.rint(u_s[(0, p)] / 2e-3)) for p in range(2)], dtype=np.int64)
    vr = np.array([int(np.rint(v_s[(0, p)] / 1e-3)) for p in range(2)], dtype=np.int64)
    ut = np.array([int(np.rint(u_e[(1, p)] / 2e-3)) for p in range(2)], dtype=np.int64)
    vt = np.array([int(np.rint(v_e[(1, p)] / 1e-3)) for p in range(2)], dtype=np.int64)

    st_out = stats.item("m").state_out()
    assert st_out["u_release"].data.tolist() == ur.tolist()
    assert st_out["v_release"].data.tolist() == vr.tolist()

    ds = open_statistics(str(store)).items["m"]
    assert ds.attrs["quantities"]["u"]["quantum"] == pytest.approx(2e-3)
    assert ds.attrs["quantities"]["v"]["quantum"] == pytest.approx(1e-3)
    assert int(ds["sum_ur__vt"].values[0]) == int((ur * vt).sum())
    assert int(ds["sum_vr__ut"].values[0]) == int((vr * ut).sum())
    np.testing.assert_allclose(ds["mean_ur"].values[0], ur.sum() * 2e-3 / 2.0)
    np.testing.assert_allclose(ds["mean_vr"].values[0], vr.sum() * 1e-3 / 2.0)


def test_eddy_velocity_uses_the_bound_of_the_eddy(tmp_path):
    """An eddy velocity item checks ``u_eddy.max`` (12), not ``u.max`` (6): ``u = 7.5`` with
    ``u_ref = 5.0`` succeeds under ``refuse`` with ``u_release == 2500``, while ``u = 18.0``
    (``u_eddy = 13.0 > 12.0``) stops at step 0."""
    # Record 0 has u = 7.5 (at release), record 1 has u = 5.5 so particle stays inside mesh.
    # Use a small dt (10 s) so 7.5 m/s moves only 75 m (~0.0007 deg) inside the [3, 7] mesh.
    case = _case_2d_const(n_time=4, u=0.0, v=0.0)
    u_arr = np.zeros_like(case.ds["unod"].values)
    u_arr[0, :] = 7.5
    u_arr[1, :] = 5.5
    case.ds["unod"] = (("time", "nod2"), u_arr)
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 5.0, 0.0)
    init = make_state(np.array([5.0]), np.array([5.0]))
    section = {
        "beyond_max": "refuse",
        "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
        "references": {"r": {"grid": "rg", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [10.0 / 86400.0],
                   "velocity": True, "reference": "r"}],
    }
    num = _vel_numerics(dt=10.0)
    sub_ok = tmp_path / "ok"
    sub_ok.mkdir()
    store, stats, _ = _run_vel(case, init, num, section, sub_ok, n_steps=1)
    assert stats.item("m").state_out()["u_release"].data.tolist() == [2500]
    ds = open_statistics(str(store)).items["m"]
    assert ds["n_vel"].values.tolist() == [1]
    assert ds["sum_ur"].values.tolist() == [2500]

    # Now u = 18.0 at release -> u_eddy = 13.0 > 12.0 -> refuse stops at step 0 naming u_eddy
    u_arr[0, :] = 18.0
    case.ds["unod"] = (("time", "nod2"), u_arr)
    sub_bad = tmp_path / "bad"
    sub_bad.mkdir()
    with pytest.raises(ValueError, match=r"statistics item 'm'.*'u_eddy'.*step 0"):
        _run_vel(case, init, num, section, sub_bad, n_steps=1)


def test_release_sample_that_does_not_fit_an_integer_is_beyond(tmp_path):
    """A release velocity of ``1e20`` is classified as beyond in float64 before any int cast
    (``RELEASE_BEYOND`` under ``count`` with no ``RuntimeWarning``, ``ValueError`` under ``refuse``)."""
    import warnings
    from kelp.statistics.age_moments import RELEASE_BEYOND
    from kelp.statistics.base import StepView

    class _StubSampler:
        def __init__(self, u_start_val: float) -> None:
            self._u0 = float(u_start_val)

        def sample_uv(self, where: str, mask: np.ndarray):
            n = mask.shape[0]
            if where == "start":
                return np.where(mask, self._u0, np.nan), np.where(mask, 0.0, np.nan)
            return np.where(mask, 0.1, np.nan), np.where(mask, 0.0, np.nan)

    for mode in ("plain", "eddy"):
        sub = tmp_path / mode
        sub.mkdir()
        extra = {}
        item_extra = {}
        if mode == "eddy":
            rf = _write_reference(sub / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 0.0, 0.0)
            extra = {
                "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
                "references": {"r": {"grid": "rg", "file": rf, "u": "u_ref", "v": "v_ref"}},
            }
            item_extra = {"reference": "r"}

        # beyond_max: count -> RELEASE_BEYOND, no RuntimeWarning
        store = sub / "count.zarr"
        sec_c = {
            **extra,
            "beyond_max": "count",
            "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                       "velocity": True, **item_extra}],
        }
        stats, init = synth.hand_set(sub, sec_c, [4.5], [4.5], [0], n_steps=1,
                                     output_path=str(store))
        view = StepView(0, stats.ctx, init, init, init.lon, init.lat, init.lon, init.lat,
                        sampler=_StubSampler(1e20))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            stats.item("m").update(view)
        stats.commit(0)
        assert stats.item("m").state_out()["u_release"].data.tolist() == [RELEASE_BEYOND]
        ds = open_statistics(str(store)).items["m"]
        assert ds["beyond_vel"].values.tolist() == [1]
        assert ds["n_vel"].values.tolist() == [0]
        assert ds["sum_ur"].values.tolist() == [0]

        # beyond_max: refuse -> ValueError at step 0
        sec_r = {
            **extra,
            "beyond_max": "refuse",
            "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                       "velocity": True, **item_extra}],
        }
        stats_r, init_r = synth.hand_set(sub, sec_r, [4.5], [4.5], [0], n_steps=1)
        view_r = StepView(0, stats_r.ctx, init_r, init_r, init_r.lon, init_r.lat,
                          init_r.lon, init_r.lat, sampler=_StubSampler(1e20))
        qname = "u_eddy" if mode == "eddy" else "u"
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match=rf"statistics item 'm'.*'{qname}'.*step 0"):
                stats_r.item("m").update(view_r)


def test_weighted_velocity_sums(tmp_path):
    """Weighted velocity and Davis sums store exact ``q_p * product`` int64 values and
    decode ``wmean_*`` with the weight quantum cancelled."""
    case = synth.case_2d(n_time=6, node_velocity=True)
    init = make_state(np.array([4.3, 4.8, 5.2]), np.array([4.4, 4.9, 4.7]))
    section = {
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "displacement": True, "velocity": True, "davis": True, "weighted": True}],
    }
    parsed = parse_statistics(section, tmp_path)
    weights = np.array([0.25, 1.5, 0.75])
    pw = resolve_weights(parsed.weights, weights, n_particles=3)
    dump: list = []
    store, _stats, out = _run_vel(case, init, _vel_numerics(), parsed, tmp_path,
                                  n_steps=2, sample_dump=dump, particle_weights=pw)
    u_s = _dump_map(dump, "start", "u")
    u_e = _dump_map(dump, "end", "u")
    ur = np.array([int(np.rint(u_s[(0, p)] / 1e-3)) for p in range(3)], dtype=np.int64)
    ut = np.array([int(np.rint(u_e[(1, p)] / 1e-3)) for p in range(3)], dtype=np.int64)
    rec = out["record"].to_arrays()
    dx = np.array([
        int(np.rint((rec["lon"][-1, p] - init.lon[p]) * np.cos(init.lat[p] * DEG2RAD)
                    * METERS_PER_DEG_LAT / 100.0))
        for p in range(3)
    ], dtype=np.int64)
    qp = pw.q.astype(np.int64)

    raw = read_generation(str(store))["dense"]["m"]
    assert raw["wsum_ur__ut"][0].dtype == np.int64
    assert int(raw["wsum_ur__ut"][0][0]) == int((qp * ur * ut).sum())
    assert int(raw["wsum_ut__dx"][0][0]) == int((qp * ut * dx).sum())
    assert int(raw["n_vel_weight"][0][0]) == int(qp.sum())
    assert int(raw["n_davis_weight"][0][0]) == int(qp.sum())

    ds = open_statistics(str(store)).items["m"]
    assert ds["wsum_ur__ut"].dtype == np.int64
    assert ds["n_vel_weight"].dtype == np.float64
    np.testing.assert_allclose(ds["n_vel_weight"].values[0], float(weights.sum()))
    np.testing.assert_allclose(ds["wmean_ur"].values[0],
                               (qp * ur).sum() * 1e-3 / float(qp.sum()), rtol=1e-12)
    np.testing.assert_allclose(ds["wmean_davis_dx"].values[0],
                               (qp * dx).sum() * 100.0 / float(qp.sum()), rtol=1e-12)


def test_velocity_block_in_a_backward_run(tmp_path):
    """In a backward run, velocity sums use positive flow-sense velocities (matching the dump),
    never their negatives."""
    case = synth.case_2d(n_time=10, node_velocity=True)
    init = make_state(np.array([5.2, 5.5, 5.8]), np.array([5.1, 5.4, 5.0]))
    section = {
        "items": [{"name": "m", "type": "age_moments",
                   "ages_days": [2.0 / 24.0, 4.0 / 24.0],
                   "displacement": True, "velocity": True, "davis": True}],
    }
    dump: list = []
    store, stats, out = _run_vel(case, init, _vel_numerics(), section, tmp_path,
                                 n_steps=4, direction=-1, sample_dump=dump)
    u_s = _dump_map(dump, "start", "u")
    v_s = _dump_map(dump, "start", "v")
    u_e = _dump_map(dump, "end", "u")
    v_e = _dump_map(dump, "end", "v")
    ur = np.array([int(np.rint(u_s[(0, p)] / 1e-3)) for p in range(3)], dtype=np.int64)
    vr = np.array([int(np.rint(v_s[(0, p)] / 1e-3)) for p in range(3)], dtype=np.int64)
    assert all(x > 0 for x in ur.tolist())
    assert stats.item("m").state_out()["u_release"].data.tolist() == ur.tolist()
    assert stats.item("m").state_out()["v_release"].data.tolist() == vr.tolist()

    ds = open_statistics(str(store)).items["m"]
    rec = out["record"].to_arrays()
    for k, age_s in enumerate((2, 4)):
        ut = np.array([int(np.rint(u_e[(age_s - 1, p)] / 1e-3)) for p in range(3)], dtype=np.int64)
        vt = np.array([int(np.rint(v_e[(age_s - 1, p)] / 1e-3)) for p in range(3)], dtype=np.int64)
        dx = np.array([
            int(np.rint((rec["lon"][age_s - 1, p] - init.lon[p]) * np.cos(init.lat[p] * DEG2RAD)
                        * METERS_PER_DEG_LAT / 100.0))
            for p in range(3)
        ], dtype=np.int64)
        assert int(ds["sum_ur"].values[k]) == int(ur.sum())
        assert int(ds["sum_ut"].values[k]) == int(ut.sum())
        assert int(ds["sum_ur__ut"].values[k]) == int((ur * ut).sum())
        assert int(ds["sum_vr"].values[k]) == int(vr.sum())
        assert int(ds["sum_vt"].values[k]) == int(vt.sum())
        assert int(ds["sum_vr__vt"].values[k]) == int((vr * vt).sum())
        assert int(ds["sum_ur__vt"].values[k]) == int((ur * vt).sum())
        assert int(ds["sum_vr__ut"].values[k]) == int((vr * ut).sum())
        assert int(ds["sum_ut__dx"].values[k]) == int((ut * dx).sum())
        assert all(d < 0 for d in dx.tolist())  # backward advection moves west in eastward flow


# ---------------------------------------------------------------------------
# Streaming k0 / c_r (O(P)), age_bins backward antimeridian, NaN means,
# weighted field and side-array twins
# ---------------------------------------------------------------------------

def test_streaming_release_field_index_matches_helper(tmp_path):
    """``AgeMoments.start`` computes ``k0`` and ``c_r`` bit for bit identically to
    ``release_field_index`` (including ties, NaNs and out-of-hull particles) in O(P)
    transient memory without materializing an ``(n_entries, n_particles)`` array."""
    import tracemalloc
    from kelp.statistics.age_moments import release_field_index

    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    _LON, LAT = np.meshgrid(lon_c, lat_c)
    # 4 entries with exact ties (e0 = LAT - 5.0, e1 = -(LAT - 5.0) tie everywhere;
    # e0 has a NaN strip for lat <= 3.5 so e1 wins there; e2 = LAT - 6.0; e3 = LAT - 4.0).
    e0 = (LAT - 5.0).copy()
    e0[lat_c <= 3.5, :] = np.nan
    data = np.stack([e0, -(LAT - 5.0), LAT - 6.0, LAT - 4.0], axis=0)
    f_path = _write_field(tmp_path / "ties.nc", grid_def, data, var="f",
                          dims=("field", "lat", "lon"))
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"f": {"grid": "g", "file": f_path, "var": "f"}},
        "quantities": {"f": {"quantum": 0.01, "max": 10.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "across": "f"}],
    }
    # Particles: particle 0 tie e0 vs e1 at lat 5.0 (e0 must win); particle 1 e0 NaN at lat 3.0 -> e3 (|3-4|=1 < |3-5|=2);
    # particle 2 exact tie e0 vs e1 at lat 5.2 (|0.2| == |-0.2|, e0 must win); particle 3 outside hull (all NaN -> -1)
    lon0 = np.array([5.0, 5.0, 5.0, 0.5])
    lat0 = np.array([5.0, 3.0, 5.2, 5.0])
    stats, _init = synth.hand_set(tmp_path, section, lon0, lat0, [0] * 4, n_steps=1)
    item = stats.item("m")
    fld = stats.inputs.fields["f"]
    F_rel = np.stack([fld.at(e, lon0, lat0) for e in range(4)], axis=0)
    want_k0 = release_field_index(F_rel)
    want_cr = np.array([F_rel[want_k0[p], p] if want_k0[p] >= 0 else np.nan for p in range(4)],
                       dtype=np.float64)
    assert item._k0.tolist() == want_k0.tolist()
    assert item._k0.tolist() == [0, 3, 0, -1]
    assert_bitwise(item._c_r, want_cr, "c_r")

    # O(P) transient memory check: 40 entries x 20_000 particles -> full (K, P) float64 alone
    # would exceed 6.4 MB (plus abs_v = 12.8 MB); streaming loop stays well below 3 MB.
    big_n = 20_000
    k_entries = 40
    big_data = np.stack([LAT - (2.0 + 0.1 * k) for k in range(k_entries)], axis=0)
    big_path = _write_field(tmp_path / "big.nc", grid_def, big_data, var="f",
                            dims=("field", "lat", "lon"))
    sec_big = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"f": {"grid": "g", "file": big_path, "var": "f"}},
        "quantities": {"f": {"quantum": 0.01, "max": 20.0}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "across": "f"}],
    }
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    rng = np.random.default_rng(123)
    blon = rng.uniform(3.0, 7.0, size=big_n)
    blat = rng.uniform(3.0, 7.0, size=big_n)
    binit = make_state(blon, blat)
    bstats = synth.stats_for(sec_big, case, tmp_path, n_particles=big_n, planned_steps=1,
                             numerics=num)
    bstats.preflight(state=binit, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                     sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                     n_time_total=4, on_exhausted="stop", temporal_interp=True, dt=DT,
                     direction=1, start_step_i=0, n_steps=1, particle_offset=0, realization_id=0)
    bstats.begin(mesh=case.mesh, state=binit, mode=case.mode, numerics=num, t_g0=0.0,
                 on_axis=True, epoch=None, dt=DT, direction=1, start_step_i=0, n_steps=1,
                 particle_offset=0, realization_id=0)
    bitem = bstats.item("m")
    tracemalloc.start()
    tracemalloc.reset_peak()
    bitem.start(bstats.ctx, None)
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 3 * 1024 * 1024, f"AgeMoments.start transient peak {peak} B is not O(P)"


def test_age_bins_backward_run_crossing_180_westward(tmp_path):
    """``age_bins`` in a backward run crossing 180 degrees westward decrements ``turns`` to -1,
    produces exact negative ``sum_dx``, and leaves ``mean_dx`` / ``wmean_dx`` as NaN at an
    unreached age."""
    d = tmp_path / "am_bwd"
    d.mkdir()
    case = antimeridian_case(d, n_time=10)
    # Eastward +1 m/s flow run backward -> particles advect WESTWARD across -180 to +179.x.
    lon0 = np.array([-179.95, 179.95])
    lat0 = np.array([5.0, 5.0])
    init = make_state(lon0, lat0)
    num = NumericsConfig(dt=DT, integrator="rk2", temporal_interp=True)
    section = {
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "age_bins": {"ab2": {"every_days": 2.0 / 24.0, "max_days": 8.0 / 24.0}},
        "items": [{"name": "m", "type": "age_moments", "age_bins": "ab2",
                   "displacement": True, "weighted": True}],
    }
    parsed = parse_statistics(section, tmp_path)
    weights = np.array([1.25, 2.75])
    pw = resolve_weights(parsed.weights, weights, n_particles=2)
    store = tmp_path / "bwd_ab.zarr"
    stats = synth.stats_for(parsed, case, tmp_path, n_particles=2, planned_steps=6,
                            numerics=num, output_path=str(store), particle_weights=pw)
    out = synth.run(case, init, num, n_steps=6, direction=-1, stats=stats)
    rec = out["record"].to_arrays()

    turns = stats.item("m").state_out()["turns"].data
    assert turns.tolist() == [-1, 0]

    ds = open_statistics(str(store)).items["m"]
    assert list(ds.attrs["moment_steps"]) == [2, 4, 6, 8]
    np.testing.assert_allclose(ds["ages_days"].values, [2.0 / 24.0, 4.0 / 24.0, 6.0 / 24.0, 8.0 / 24.0])
    cos5 = np.cos(5.0 * DEG2RAD)
    # At age 6 steps (index 2, record index 5): p0 crossed -180 westward (turns=-1)
    lon_end = rec["lon"][5]
    assert lon_end[0] > 0.0
    dx_want = np.array([
        int(np.rint(((lon_end[0] - 360.0) - lon0[0]) * cos5 * METERS_PER_DEG_LAT / 100.0)),
        int(np.rint((lon_end[1] - lon0[1]) * cos5 * METERS_PER_DEG_LAT / 100.0)),
    ], dtype=np.int64)
    assert all(x < 0 for x in dx_want.tolist())
    assert int(ds["n_disp"].values[2]) == 2
    assert int(ds["sum_dx"].values[2]) == int(dx_want.sum())
    np.testing.assert_allclose(ds["mean_dx"].values[2], dx_want.sum() * 100.0 / 2.0)
    qp = pw.q.astype(np.int64)
    np.testing.assert_allclose(ds["wmean_dx"].values[2],
                               (qp * dx_want).sum() * 100.0 / float(qp.sum()), rtol=1e-12)

    # Age 8 steps (index 3) is unreached in a 6-step run -> zero counts and NaN means
    assert int(ds["n_disp"].values[3]) == 0
    assert np.isnan(ds["mean_dx"].values[3])
    assert np.isnan(ds["wmean_dx"].values[3])
    assert np.isnan(ds["mean_dy"].values[3])
    assert np.isnan(ds["wmean_dy"].values[3])


def test_weighted_across_and_side_array_twins(tmp_path):
    """Weighted ``across`` / ``along`` sums (``wsum_c``, ``wmean_c``) and every weighted
    side-array twin (``ended_weight``, ``no_cohort_weight``, ``no_field_weight``,
    ``invalid_*_weight``, ``beyond_*_weight``) satisfy the exact weighted denominator identity."""
    grid_def = {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    LON, LAT = np.meshgrid(lon_c, lat_c)
    f_data = np.stack([LAT - 4.0, LAT - 6.0], axis=0)
    a_data = np.stack([LON.copy(), LON.copy()], axis=0)
    a_data[:, (LON >= 6.0) & (LAT <= 4.5)] = np.nan
    f_path = _write_field(tmp_path / "wf.nc", grid_def, f_data, var="f",
                          dims=("field", "lat", "lon"))
    a_path = _write_field(tmp_path / "wa.nc", grid_def, a_data, var="a",
                          dims=("field", "lat", "lon"))

    store = tmp_path / "wside.zarr"
    section = {
        "beyond_max": "count",
        "weights": {"quantum": 1e-3, "units": "Sv"},
        "grids": {"g": {"lonlat": grid_def}},
        "labels": {"src": {"grid": "g", "boxes": {
            "south": [3.0, 7.0, 3.0, 5.0],
            "north": [3.0, 7.0, 5.0, 6.5],
        }}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
        "fields": {
            "cross": {"grid": "g", "file": f_path, "var": "f"},
            "along": {"grid": "g", "file": a_path, "var": "a"},
        },
        "quantities": {
            "cross": {"quantum": 0.01, "max": 1.0},
            "along": {"quantum": 0.01, "max": 5.0},
            "dy": {"quantum": 100.0, "max": 50000.0},
        },
        "items": [{
            "name": "m", "type": "age_moments",
            "by": ["cohort", "field_index"],
            "ages_days": [1.0 / 24.0, 3.0 / 24.0],
            "displacement": True, "across": "cross", "along": "along",
            "weighted": True,
        }],
    }
    # 10 particles with distinct weights covering every category at age 1 (step 0 end):
    # particle 0: cohort 0, k0=0, ALIVE, valid disp & field (dlat=+0.1 -> dc=+0.1 -> I(c)=10, dlon=+0.2 -> I(a)=20)
    # particle 1: cohort 0, k0=0, ALIVE, valid disp & field (dlat=+0.2 -> dc=+0.2 -> I(c)=20, dlon=+0.3 -> I(a)=30)
    # particle 2: NO cohort (lat 6.6) -> no_cohort_weight
    # particle 3: cohort 0, NO k0 (lat 3.1 outside field hull [3.25, 6.75]) -> no_field_weight
    # particle 4: cohort 0, k0=0, BEACHED -> ended_weight[:, 0]
    # particle 5: cohort 0, k0=0, OUTSIDE -> ended_weight[:, 1]
    # particle 6: cohort 0, k0=0, ALIVE, valid disp, NaN along (6.3, 4.2) -> invalid_field_weight (NOT in wsum_c)
    # particle 7: cohort 0, k0=0, ALIVE, dlat=+1.5 (dy ~ 1.67e5 > 5e4, dc=+1.5 > 1.0) -> beyond_disp_weight & beyond_field_weight
    # particle 8: cohort 0, k0=0, ALIVE, NaN lat1 -> invalid_disp_weight & invalid_field_weight
    # particle 9: cohort 1, k0=1, ALIVE, valid disp & field (dlat=+0.15 -> dc=+0.15 -> I(c)=15, dlon=+0.1 -> I(a)=10)
    lon0 = np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    lat0 = np.array([4.0, 4.0, 6.6, 3.1, 4.0, 4.0, 4.0, 4.0, 4.0, 5.8])
    weights = np.array([0.5, 1.5, 0.25, 0.75, 1.1, 1.2, 0.9, 1.3, 0.6, 2.0])
    lon1 = np.array([4.2, 4.3, 4.1, 4.1, 4.0, 4.0, 6.3, 4.1, 4.1, 4.1])
    lat1 = np.array([4.1, 4.2, 6.6, 3.1, 4.0, 4.0, 4.2, 5.5, np.nan, 5.95])
    st1 = np.array([ALIVE, ALIVE, ALIVE, ALIVE, BEACHED, OUTSIDE, ALIVE, ALIVE, ALIVE, ALIVE],
                   dtype=np.int32)

    parsed = parse_statistics(section, tmp_path)
    pw = resolve_weights(parsed.weights, weights, n_particles=10)
    qp = pw.q.astype(np.int64)
    # Run 2 steps so age 1 step is reached and age 3 steps is unreached
    track = [(lon1, lat1, st1), (lon1, lat1, st1)]
    _hand_run(tmp_path, parsed, lon0, lat0, [0] * 10, track, output_path=str(store),
              particle_weights=pw)

    raw = read_generation(str(store))["dense"]["m"]
    assert int(raw["no_cohort_weight"][0][0]) == int(qp[2])
    assert int(raw["no_field_weight"][0][0]) == int(qp[3])
    assert int(raw["ended_weight"][0][0, 0, 0, 0]) == int(qp[4])
    assert int(raw["ended_weight"][0][0, 1, 0, 0]) == int(qp[5])
    assert int(raw["invalid_disp_weight"][0][0, 0, 0]) == int(qp[8])
    assert int(raw["beyond_disp_weight"][0][0, 0, 0]) == int(qp[7])
    assert int(raw["invalid_field_weight"][0][0, 0, 0]) == int(qp[6] + qp[8])
    assert int(raw["beyond_field_weight"][0][0, 0, 0]) == int(qp[7])
    # Exact raw weighted sums in cohort 0, field_index 0 (p0 and p1 only; p6 excluded by NaN along)
    assert int(raw["n_field_weight"][0][0, 0, 0]) == int(qp[0] + qp[1])
    assert int(raw["wsum_c"][0][0, 0, 0]) == int(qp[0] * 10 + qp[1] * 20)
    assert int(raw["wsum_a"][0][0, 0, 0]) == int(qp[0] * 20 + qp[1] * 30)

    # Weighted denominator identity (raw int64 exact AND decoded float64) for every block at age 0
    for blk in ("disp", "field"):
        raw_tot = (int(raw[f"n_{blk}_weight"][0][0].sum())
                   + int(raw[f"invalid_{blk}_weight"][0][0].sum())
                   + int(raw[f"beyond_{blk}_weight"][0][0].sum())
                   + int(raw["ended_weight"][0][0].sum())
                   + int(raw["no_cohort_weight"][0][0])
                   + int(raw["no_field_weight"][0][0]))
        assert raw_tot == int(qp.sum())

    ds = open_statistics(str(store)).items["m"]
    for blk in ("disp", "field"):
        dec_tot = (float(ds[f"n_{blk}_weight"].values[0].sum())
                   + float(ds[f"invalid_{blk}_weight"].values[0].sum())
                   + float(ds[f"beyond_{blk}_weight"].values[0].sum())
                   + float(ds["ended_weight"].values[0].sum())
                   + float(ds["no_cohort_weight"].values[0])
                   + float(ds["no_field_weight"].values[0]))
        np.testing.assert_allclose(dec_tot, float(weights.sum()), rtol=1e-12, atol=1e-12)

    # Decoded wmean_c and wmean_a cancel the weight quantum; unreached age 1 is NaN
    want_wmean_c = (weights[0] * 0.1 + weights[1] * 0.2) / (weights[0] + weights[1])
    want_wmean_a = (weights[0] * 0.2 + weights[1] * 0.3) / (weights[0] + weights[1])
    np.testing.assert_allclose(ds["wmean_c"].values[0, 0, 0], want_wmean_c, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ds["wmean_a"].values[0, 0, 0], want_wmean_a, rtol=1e-9, atol=1e-9)
    assert np.all(np.isnan(ds["mean_c"].values[1]))
    assert np.all(np.isnan(ds["wmean_c"].values[1]))
    assert np.all(np.isnan(ds["mean_a"].values[1]))
    assert np.all(np.isnan(ds["wmean_a"].values[1]))


# ---------------------------------------------------------------------------
# Memory estimate, summary lines and kelp info
# ---------------------------------------------------------------------------

def test_age_moments_memory_parts(tmp_path):
    """Per-particle state (10 B with displacement and velocity), scratch (20 B with a field),
    array count and byte estimate for ``age_moments``."""
    from kelp.statistics.config import format_bytes

    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    ny, nx = grid.lat_centres().size, grid.lon_centres().size
    f_across = _write_field(tmp_path / "across.nc", grid_def, np.zeros((2, ny, nx)),
                            var="f", dims=("field", "lat", "lon"))
    f_along = _write_field(tmp_path / "along.nc", grid_def, np.zeros((2, ny, nx)),
                           var="g", dims=("field", "lat", "lon"))

    p = 1000
    ages = [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0]
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {
            "cross": {"grid": "g", "file": f_across, "var": "f"},
            "along_f": {"grid": "g", "file": f_along, "var": "g"},
        },
        "quantities": {
            "cross": {"quantum": 50.0, "max": 5.0e6},
            "along_f": {"quantum": 50.0, "max": 5.0e6},
        },
        "cohorts": {"by": ["release_time"]},
        "items": [{
            "name": "disp", "type": "age_moments", "by": ["cohort"],
            "ages_days": ages, "displacement": True,
            "across": "cross", "along": "along_f", "velocity": True, "davis": True,
        }],
    }
    case = _case_2d_const(n_time=6)
    num = _vel_numerics(dt=DT)
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=4),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=p, planned_steps=4,
                                 particle_offset=0)
    item = stats.item("disp")
    assert item.state_bytes(p) == 10 * p
    assert item.scratch_bytes(p) == (20 + 67) * p

    init = make_state(np.full(p, 4.5), np.full(p, 4.5))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=DT,
                    direction=1, start_step_i=0, n_steps=4, particle_offset=0, realization_id=0)

    shapes = stats.plan.shapes["disp"]
    # 8 disp + 8 field (across+along) + 15 velocity + 17 davis + 1 ended + 1 no_cohort = 50 arrays
    assert len(shapes) == 50
    want_dense = sum(int(np.prod(sh)) * 8 for _d, sh in shapes.values())
    # 48 arrays of (4, 1), ended of (4, 2, 1), no_cohort of (4,) -> (48*4 + 8 + 4) * 8 = 1632 B
    assert want_dense == (48 * 4 + 4 * 2 + 4) * 8

    mem = dict(stats.memory)
    # particle state: 10*P (item) + 8*P (release_step) + 4*P (cohort)
    assert mem["particle state"] == 10 * p + 8 * p + 4 * p
    # checkpoint copies: particle state (no uncheckpointed part) + dense snapshot
    assert mem["checkpoint copies"] == 10 * p + 8 * p + 4 * p + want_dense
    # scratch: item generic p*(8 + 4*1) + item.scratch_bytes(p) (20*P across + 67*P striped)
    assert mem["scratch"] == p * (8 + 4 * 1) + (20 + 67) * p
    # sampler scratch: u, v start+end -> 8 * 2 * P * 2
    assert mem["sampler scratch"] == 8 * 2 * p * 2

    slines = [ln for ln in stats.summary_lines() if "disp (age_moments," in ln]
    assert len(slines) == 1
    assert f"4 bins, {format_bytes(want_dense)}" in slines[0], slines[0]


def test_kelp_info_age_moments_line(tmp_path):
    """Exact ``kelp info`` line form for ``age_moments`` (ages, blocks, arrays, bytes, state, quanta)."""
    from kelp.statistics.config import format_bytes

    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    f_across = _write_field(tmp_path / "across.nc", grid_def,
                            np.zeros((grid.lat_centres().size, grid.lon_centres().size)), var="f")
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("4.5 4.5 0.0 0.0\n4.6 4.6 0.0 0.0\n")

    ages = [float(k) for k in (1, 2, 5, 10, 25, 40, 60, 90, 120)]
    section = {
        "grids": {"g": {"lonlat": grid_def}},
        "fields": {"cross": {"grid": "g", "file": f_across, "var": "f"}},
        "quantities": {"cross": {"quantum": 50.0, "max": 5.0e6}},
        "cohorts": {"by": ["release_time"]},
        "items": [{
            "name": "disp", "type": "age_moments", "by": ["cohort"],
            "ages_days": ages, "displacement": True,
            "across": "cross", "velocity": True, "davis": True,
        }],
    }
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    cfg = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=6),
                    data=DataConfig(inicloud=str(seeds), output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    lines = info_lines(cfg, case.ds)
    (aline,) = [ln for ln in lines if "item disp (age_moments," in ln]
    # 8 disp + 5 across + 15 vel + 17 davis + 1 ended + 1 no_cohort = 47 arrays
    # 45*(9*1) + 9*2*1 + 9 = 432 elements -> 3456 B
    want_bytes = (45 * 9 + 9 * 2 + 9) * 8
    assert aline == (
        "    item disp (age_moments, by [cohort]): 9 ages, "
        "blocks displacement, across, velocity, davis, "
        f"9 bins, 47 arrays, {format_bytes(want_bytes)} ({want_bytes} B), "
        "state 10 B per particle; quanta dx 100, cross 50, u 0.001"
    ), aline

    # When numerics.dt is None: whole-step check deferred to run start
    num_nodt = NumericsConfig(dt=None, integrator="euler", temporal_interp=True)
    cfg_nodt = AppConfig(mode=case.mode, numerics=num_nodt, mesh=MeshConfig(type="fesom2"),
                         time=TimeConfig(start_time_idx=0, n_steps=6),
                         data=DataConfig(inicloud=str(seeds),
                                         output_path=str(tmp_path / "traj.nc")),
                         statistics=parse_statistics(section, tmp_path))
    (aline_nodt,) = [ln for ln in info_lines(cfg_nodt, None) if "item disp (age_moments," in ln]
    assert aline_nodt.endswith(
        "; quanta dx 100, cross 50, u 0.001; ages: whole-step check known at run start"
    ), aline_nodt


def test_kelp_info_refuses_along_across_mismatch_with_unknown_axis(tmp_path):
    """``kelp info`` refuses an ``along``/``across`` entry-count mismatch even when
    a bin axis is unknown (e.g. ``release_label`` cohorts or groups without ``group_values``)."""
    grid_def = {"lon": [2.0, 8.0, 1.0], "lat": [2.0, 8.0, 1.0]}
    gs = GridSpec("g", "lonlat", lon=tuple(grid_def["lon"]), lat=tuple(grid_def["lat"]))
    grid = build_grid(gs)
    ny, nx = grid.lat_centres().size, grid.lon_centres().size
    f_across = _write_field(tmp_path / "across.nc", grid_def, np.zeros((3, ny, nx)),
                            var="f", dims=("field", "lat", "lon"))
    f_along = _write_field(tmp_path / "along.nc", grid_def, np.zeros((2, ny, nx)),
                           var="g", dims=("field", "lat", "lon"))
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)

    # 1. Unknown cohort axis (release_label cohorts)
    sec_rl = {
        "grids": {"g": {"lonlat": grid_def}},
        "labels": {"reg": {"grid": "g", "boxes": {"a": [2.0, 5.0, 2.0, 8.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "fields": {
            "cross": {"grid": "g", "file": f_across, "var": "f"},
            "along": {"grid": "g", "file": f_along, "var": "g"},
        },
        "quantities": {
            "cross": {"quantum": 0.1, "max": 10.0},
            "along": {"quantum": 0.1, "max": 10.0},
        },
        "items": [{"name": "m", "type": "age_moments", "by": ["cohort"],
                   "ages_days": [1.0 / 24.0], "across": "cross", "along": "along"}],
    }
    cfg_rl = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                       time=TimeConfig(start_time_idx=0, n_steps=4),
                       data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                       statistics=parse_statistics(sec_rl, tmp_path))
    with pytest.raises(ValueError, match=r"along.*2 entries.*3 entries"):
        info_lines(cfg_rl, case.ds)

    # 2. Unknown group axis (groups file without group_values attribute)
    gpath = tmp_path / "groups_no_attr.nc"
    xr.Dataset({
        "particle": ("row", np.array([0, 1], dtype=np.int64)),
        "grp": ("row", np.array([0, 1], dtype=np.int32)),
    }).to_netcdf(gpath)
    sec_grp = {
        "grids": {"g": {"lonlat": grid_def}},
        "groups": {"file": str(gpath), "var": "grp"},
        "fields": {
            "cross": {"grid": "g", "file": f_across, "var": "f"},
            "along": {"grid": "g", "file": f_along, "var": "g"},
        },
        "quantities": {
            "cross": {"quantum": 0.1, "max": 10.0},
            "along": {"quantum": 0.1, "max": 10.0},
        },
        "items": [{"name": "m", "type": "age_moments", "by": ["group"],
                   "ages_days": [1.0 / 24.0], "across": "cross", "along": "along"}],
    }
    cfg_grp = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                        time=TimeConfig(start_time_idx=0, n_steps=4),
                        data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                        statistics=parse_statistics(sec_grp, tmp_path))
    with pytest.raises(ValueError, match=r"along.*2 entries.*3 entries"):
        info_lines(cfg_grp, case.ds)


def test_kelp_info_refuses_non_whole_step_ages(tmp_path):
    """``kelp info`` checks ``age_moments`` ``ages_days`` and ``age_bins`` upper edges
    for whole steps of ``numerics.dt`` when ``dt`` is set, like ``snapshots``."""
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)

    # 1. Explicit ages_days not a whole step of dt = 3600 s (1.5 hours)
    sec_ages = {
        "items": [{"name": "m", "type": "age_moments",
                   "ages_days": [1.5 / 24.0], "displacement": True}],
    }
    cfg_ages = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                         time=TimeConfig(start_time_idx=0, n_steps=6),
                         data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                         statistics=parse_statistics(sec_ages, tmp_path))
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.ages_days\[0\]:"):
        info_lines(cfg_ages, case.ds)

    # 2. age_bins upper edges not whole steps of dt = 3600 s (every 1.5 h -> 1.5 h, 3 h, 4.5 h, 6 h)
    sec_bins = {
        "age_bins": {"ab": {"every_days": 1.5 / 24.0, "max_days": 6.0 / 24.0}},
        "items": [{"name": "m", "type": "age_moments",
                   "age_bins": "ab", "displacement": True}],
    }
    cfg_bins = AppConfig(mode=case.mode, numerics=num, mesh=MeshConfig(type="fesom2"),
                         time=TimeConfig(start_time_idx=0, n_steps=6),
                         data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                         statistics=parse_statistics(sec_bins, tmp_path))
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.ages_days\[0\]:"):
        info_lines(cfg_bins, case.ds)

    # 3. With numerics.dt = None: not refused; whole-step check deferred
    cfg_nodt = AppConfig(mode=case.mode,
                         numerics=NumericsConfig(dt=None, integrator="euler",
                                                 temporal_interp=True),
                         mesh=MeshConfig(type="fesom2"),
                         time=TimeConfig(start_time_idx=0, n_steps=6),
                         data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                         statistics=parse_statistics(sec_bins, tmp_path))
    lines = info_lines(cfg_nodt, None)
    (mline,) = [ln for ln in lines if "item m (age_moments," in ln]
    assert "ages: whole-step check known at run start" in mline, mline


def test_int32_exact_boundary_and_kelp_info_refusal(tmp_path):
    """Exact int32 release-velocity boundary: ``i_max == 2**31 - 1`` is refused by
    both ``kelp info`` and ``run_tracking`` (for ``u``, ``v``, ``u_eddy``, ``v_eddy``),
    while ``i_max == 2**31 - 2`` is accepted and stores ``-(2**31 - 2)`` distinct from
    ``RELEASE_BEYOND``."""
    from kelp.statistics.age_moments import RELEASE_BEYOND
    from kelp.statistics.base import StepView
    from kelp.tracking import run_tracking

    # 1. Exact boundary i_max == 2**31 - 1 refused for u and v in both info_lines and run_tracking
    for comp in ("u", "v"):
        sub = tmp_path / f"exact_refuse_{comp}"
        sub.mkdir()
        store = sub / f"never_{comp}.zarr"
        sec = {
            "output_path": str(store),
            "quantities": {comp: {"quantum": 1.0, "max": float(2 ** 31 - 1)}},
            "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                       "velocity": True}],
        }
        cfg = synth.case_2d_config(sub, n_particles=1, n_steps=1, node_velocity=True,
                                   statistics=sec)
        pat = rf"statistics\.quantities\.{comp}:.*int32.*two reserved values"
        with pytest.raises(ValueError, match=pat):
            info_lines(cfg, None)
        with pytest.raises(ValueError, match=pat):
            run_tracking(cfg, verbose=False)
        assert not Path(cfg.data.output_path).exists()
        assert not store.exists()

    # 2. Eddy components u_eddy and v_eddy refused in both info_lines and run_tracking
    for comp, eddy in (("u", "u_eddy"), ("v", "v_eddy")):
        sub = tmp_path / f"eddy_refuse_{eddy}"
        sub.mkdir()
        rf = _write_reference(sub / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 0.1, 0.1)
        store = sub / f"never_{eddy}.zarr"
        sec = {
            "output_path": str(store),
            "grids": {"rg": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}},
            "references": {"r": {"grid": "rg", "file": rf, "u": "u_ref", "v": "v_ref"}},
            "quantities": {comp: {"quantum": 2e-9, "max": 3.0}, eddy: {"max": 6.0}},
            "items": [{"name": "me", "type": "age_moments", "ages_days": [1.0 / 24.0],
                       "velocity": True, "reference": "r"}],
        }
        cfg = synth.case_2d_config(sub, n_particles=1, n_steps=1, node_velocity=True,
                                   statistics=sec)
        pat = rf"statistics\.quantities\.{eddy}:.*int32.*two reserved values"
        with pytest.raises(ValueError, match=pat):
            info_lines(cfg, None)
        with pytest.raises(ValueError, match=pat):
            run_tracking(cfg, verbose=False)
        assert not Path(cfg.data.output_path).exists()
        assert not store.exists()

    # 3. Exact boundary i_max == 2**31 - 2 accepted; stored -(2**31 - 2) != RELEASE_BEYOND
    sub_ok = tmp_path / "exact_accept"
    sub_ok.mkdir()
    store_ok = sub_ok / "ok.zarr"
    lim_ok = 2 ** 31 - 2
    sec_ok = {
        "output_path": str(store_ok),
        "quantities": {"u": {"quantum": 1.0, "max": float(lim_ok)}},
        "items": [{"name": "m", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "velocity": True}],
    }
    cfg_ok = synth.case_2d_config(sub_ok / "info", n_particles=1, n_steps=1, node_velocity=True,
                                  statistics=sec_ok)
    assert any("item m (age_moments," in ln for ln in info_lines(cfg_ok, None))

    stats_ok, init_ok = synth.hand_set(sub_ok, sec_ok, [4.5], [4.5], [0], n_steps=1,
                                       output_path=str(store_ok))

    class _MinVelStub:
        def sample_uv(self, where, mask):
            return np.where(mask, float(-lim_ok), np.nan), np.where(mask, 0.0, np.nan)

    view = StepView(0, stats_ok.ctx, init_ok, init_ok, init_ok.lon, init_ok.lat,
                    init_ok.lon, init_ok.lat, sampler=_MinVelStub())
    stats_ok.item("m").update(view)
    stats_ok.commit(0)
    ur_stored = int(stats_ok.item("m").state_out()["u_release"].data[0])
    assert ur_stored == -lim_ok
    assert ur_stored != RELEASE_BEYOND
    ds_ok = open_statistics(str(store_ok)).items["m"]
    assert int(ds_ok["n_vel"].values[0]) == 1
    assert int(ds_ok["beyond_vel"].values[0]) == 0
    assert int(ds_ok["sum_ur"].values[0]) == -lim_ok
    assert int(ds_ok["sum_ur__ur"].values[0]) == lim_ok * lim_ok


def test_mixed_invalid_beyond_and_step0_beaching_resuspension(tmp_path):
    """Mixed ``RELEASE_BEYOND`` with NaN ``u_t`` or NaN ``dx`` counts as
    ``invalid_vel`` / ``invalid_davis`` (never ``beyond_*``), and a particle beached
    at step 0 and resuspended later keeps its step-0 release velocity."""
    from kelp.statistics.age_moments import RELEASE_BEYOND, RELEASE_INVALID
    from kelp.statistics.base import StepView

    # 8 particles, ages [1, 2] steps:
    # particle 0: valid everywhere
    # particle 1: u_r = NaN, v_r = 0.1 -> invalid_vel, invalid_davis
    # particle 2: u_r = NaN, v_r = 10.0 (beyond) -> invalid_vel (not beyond), invalid_davis
    # particle 3: u_r = 10.0 (RELEASE_BEYOND), v_r = 0.1, u_t = NaN -> invalid_vel, invalid_davis
    # particle 4: u_r = 10.0 (RELEASE_BEYOND), v_r = 0.1, u_t = 0.2, dx = NaN at step 0
    #     -> beyond_vel, invalid_disp, invalid_davis (not beyond_davis)
    # particle 5: u_r = 0.2, v_r = 0.1, u_t = 0.2, dx beyond -> beyond_disp, n_vel, beyond_davis
    # particle 6: status0 == OUTSIDE at step 0 -> RELEASE_INVALID, ended[outside] at both ages
    # particle 7: ALIVE at step 0 start (u_r=0.3, v_r=-0.2), BEACHED at step 0 end (ended[beached] at age 1),
    #     resuspended ALIVE at step 1 end -> valid at age 2 with step-0 release velocity
    class _MixedStub:
        def sample_uv(self, where, mask):
            if where == "start":
                u = np.array([0.2, np.nan, np.nan, 10.0, 10.0, 0.2, 0.2, 0.3])
                v = np.array([0.1, 0.1, 10.0, 0.1, 0.1, 0.1, 0.1, -0.2])
            else:
                u = np.array([0.4, 0.4, 0.4, np.nan, 0.2, 0.2, 0.2, 0.5])
                v = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, -0.1])
            return np.where(mask, u, np.nan), np.where(mask, v, np.nan)

    store = tmp_path / "mixed.zarr"
    section = {
        "beyond_max": "count",
        "quantities": {"u": {"max": 1.0}, "v": {"max": 1.0}, "dx": {"max": 10000.0}},
        "items": [{
            "name": "m", "type": "age_moments",
            "ages_days": [1.0 / 24.0, 2.0 / 24.0],
            "displacement": True, "velocity": True, "davis": True,
        }],
    }
    lon0 = np.full(8, 5.0)
    lat0 = np.full(8, 0.0)
    stats, init = synth.hand_set(tmp_path, section, lon0, lat0, [0] * 8, n_steps=2,
                                 output_path=str(store))
    st0 = init.replace(status=np.array(
        [ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, OUTSIDE, ALIVE], dtype=np.int32))
    st1_s0 = init.replace(
        lon=np.array([5.01, 5.01, 5.01, 5.01, np.nan, 5.5, 5.0, 5.01]),
        lat=np.zeros(8),
        status=np.array([ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, OUTSIDE, BEACHED],
                        dtype=np.int32),
    )
    st1_s1 = init.replace(
        lon=np.array([5.02, 5.02, 5.02, 5.02, 5.02, 5.5, 5.0, 5.02]),
        lat=np.zeros(8),
        status=np.array([ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, OUTSIDE, ALIVE],
                        dtype=np.int32),
    )

    stub = _MixedStub()
    stats.item("m").update(StepView(0, stats.ctx, st0, st1_s0, st0.lon, st0.lat,
                                    st1_s0.lon, st1_s0.lat, sampler=stub))
    stats.item("m").update(StepView(1, stats.ctx, st1_s0, st1_s1, st1_s0.lon, st1_s0.lat,
                                    st1_s1.lon, st1_s1.lat, sampler=stub))
    stats.commit(1)

    st_out = stats.item("m").state_out()
    assert st_out["u_release"].data.tolist() == [
        200, RELEASE_INVALID, RELEASE_INVALID, RELEASE_BEYOND, RELEASE_BEYOND,
        200, RELEASE_INVALID, 300,
    ]
    assert st_out["v_release"].data.tolist() == [
        100, 100, RELEASE_BEYOND, 100, 100, 100, RELEASE_INVALID, -200,
    ]

    ds = open_statistics(str(store)).items["m"]
    # Age 0 (step 0): ended [beached=1 (p7), outside=1 (p6)]
    assert ds["ended"].values[0].tolist() == [1, 1]
    assert (int(ds["n_disp"].values[0]), int(ds["invalid_disp"].values[0]),
            int(ds["beyond_disp"].values[0])) == (4, 1, 1)
    assert (int(ds["n_vel"].values[0]), int(ds["invalid_vel"].values[0]),
            int(ds["beyond_vel"].values[0])) == (2, 3, 1)
    assert (int(ds["n_davis"].values[0]), int(ds["invalid_davis"].values[0]),
            int(ds["beyond_davis"].values[0])) == (1, 4, 1)

    # Age 1 (step 1): p7 resuspended ALIVE -> valid with its step-0 release velocity (300, -200)
    assert ds["ended"].values[1].tolist() == [0, 1]
    assert (int(ds["n_disp"].values[1]), int(ds["invalid_disp"].values[1]),
            int(ds["beyond_disp"].values[1])) == (6, 0, 1)
    assert (int(ds["n_vel"].values[1]), int(ds["invalid_vel"].values[1]),
            int(ds["beyond_vel"].values[1])) == (3, 3, 1)
    assert (int(ds["n_davis"].values[1]), int(ds["invalid_davis"].values[1]),
            int(ds["beyond_davis"].values[1])) == (2, 3, 2)
    assert int(ds["sum_ur"].values[1]) == 200 + 200 + 300
    assert int(ds["sum_vr"].values[1]) == 100 + 100 - 200
    assert int(ds["sum_ut"].values[1]) == 400 + 200 + 500
    for k in (0, 1):
        for blk in ("disp", "vel", "davis"):
            tot = (int(ds[f"n_{blk}"].values[k]) + int(ds[f"invalid_{blk}"].values[k])
                   + int(ds[f"beyond_{blk}"].values[k]) + int(ds["ended"].values[k].sum()))
            assert tot == 8


def test_missing_turns_restart_refusal_lists_velocity_arrays(tmp_path):
    """When ``velocity`` is enabled alongside ``displacement``, a restart state
    missing ``turns`` lists ``turns, u_release, v_release`` in its ``valid:`` hint."""
    case = _case_2d_const(n_time=6, u=0.02, v=-0.01)
    init = make_state(np.array([4.5, 4.7]), np.array([4.5, 4.7]))
    section = {
        "items": [{"name": "m", "type": "age_moments", "ages_days": [2.0 / 24.0],
                   "displacement": True, "velocity": True}],
    }
    num = _vel_numerics()
    rpath = tmp_path / "vel_restart.nc"
    l1 = tmp_path / "l1"
    l1.mkdir()
    _run_vel(case, init, num, section, l1, n_steps=1, planned_steps=4,
             checkpoint_freq=1, restart_path=str(rpath))
    loaded = load_restart(str(rpath))
    r_stats = loaded["statistics"]
    bad = {"meta": r_stats["meta"],
           "arrays": {k: dict(v) for k, v in r_stats["arrays"].items()}}
    del bad["arrays"]["m"]["turns"]
    s2 = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                         numerics=num, start_step_i=1, restart=bad,
                         output_path=str(tmp_path / "bad_turns.zarr"))
    s2.preflight(state=loaded["state"], mesh=case.mesh, mode=case.mode, numerics=num,
                 ds=case.ds, sim_time_start=float(DT), start_time_idx=0,
                 file_times=case.file_times, n_time_total=6, on_exhausted="stop",
                 temporal_interp=True, dt=DT, direction=1, start_step_i=1, n_steps=3,
                 particle_offset=0, realization_id=0)
    with pytest.raises(ValueError,
                       match=r"restart state has no 'turns'; valid: turns, u_release, v_release"):
        s2.begin(mesh=case.mesh, state=loaded["state"], mode=case.mode, numerics=num,
                 t_g0=0.0, on_axis=True, epoch=None, dt=DT, direction=1,
                 start_step_i=1, n_steps=3, particle_offset=0, realization_id=0)




