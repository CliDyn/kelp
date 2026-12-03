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
    # Age 2 (9 steps): never reached in 8 steps -> zero everywhere
    for name in ("n_disp", "invalid_disp", "beyond_disp", "sum_dx", "sum_dy",
                 "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"):
        assert int(ds[name].values[2]) == 0
    assert ds["ended"].values[2].tolist() == [0, 0]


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


def test_velocity_block_not_implemented_yet(tmp_path):
    """The velocity block raises ``NotImplementedError`` in ``start`` until implemented."""
    section = {
        "items": [{"name": "v", "type": "age_moments", "ages_days": [1.0 / 24.0],
                   "velocity": True}],
    }
    with pytest.raises(NotImplementedError):
        synth.hand_set(tmp_path, section, [4.0], [4.0], [0], n_steps=2)
