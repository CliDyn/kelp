"""Tests for ``regions`` statistics items: step events, entries/exits and rows."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import check_headroom
from kelp.statistics.clock import StatsClock
from kelp.statistics.config import info_lines
from kelp.statistics.read import open_statistics
from kelp.statistics.store import complete_generations, read_generation, read_record
from kelp.statistics.weights import resolve_weights
from kelp.tracking import run_single_realization, run_tracking
from tests import _stats_synth as synth
from tests._stats_tracks import REGIONS_SECTION, drive

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

ENTRY = 0
EXIT = 1
LEFT = 0
BEACHED_CAUSE = 1
OUTSIDE_CAUSE = 2

# Regions of REGIONS_SECTION: A = 0, B = 1
A, B = 0, 1
# Sources of REGIONS_SECTION (gates has west = 0):
WEST, NONE_SRC, RELEASED_INSIDE, RESUSPENDED = 0, 1, 2, 3

# Longitudes at lat 5.25 on grid g (0.5 deg cells, 3..7 E):
LAT = 5.25
X, A1, A2, B1, O = 3.75, 4.25, 4.75, 5.25, 6.25


def _all_rows(res, item: str = "meander") -> Dict[str, np.ndarray]:
    blocks = list(res.rows(item))
    if not blocks:
        return {}
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def _row_tuples(rows: Dict[str, np.ndarray], *, step: Optional[int] = None
                ) -> List[Tuple[int, float, int, int, int, int]]:
    if not rows:
        return []
    n = rows["g"].size
    order = np.lexsort((rows["ordinal"], rows["g"], rows["particle"]))
    out = []
    for i in order.tolist():
        g = int(rows["g"][i])
        if step is not None and g != step:
            continue
        out.append((g, float(rows["frac"][i]), int(rows["ordinal"][i]),
                    int(rows["kind"][i]), int(rows["region"][i]), int(rows["code"][i])))
    return out


def _run_one(tmp_path: Path, lon0: float, steps: Sequence[Tuple[float, int]], *,
             release: int = 0, direction: int = 1, section: Optional[Dict[str, Any]] = None,
             **item_keys: Any):
    if section is None:
        item_keys.setdefault("log", True)
        item_keys.setdefault("first_entries", False)
        section = REGIONS_SECTION(**item_keys)
    store = tmp_path / "stats.zarr"
    n_steps = len(steps)
    stats, init = synth.hand_set(
        tmp_path, section, [lon0], [LAT], [release], n_steps=n_steps,
        direction=direction, output_path=str(store))
    track = [([lon], [LAT], [st]) for lon, st in steps]
    drive(stats, init, track)
    stats.commit(n_steps - 1 if n_steps > 0 else None)
    res = open_statistics(str(store))
    return res, res.items["meander"], _all_rows(res, "meander")


# ---------------------------------------------------------------------------
# The eight step-event cases
# ---------------------------------------------------------------------------

def test_entry_and_exit_at_step_ends(tmp_path):
    res, ds, rows = _run_one(
        tmp_path, X, [(A1, ALIVE), (A2, ALIVE), (B1, ALIVE), (O, ALIVE)])
    assert int(ds["entries"][A, WEST]) == 1
    assert int(ds["exits"][A, LEFT]) == 1
    assert int(ds["entries"][B, NONE_SRC]) == 1
    assert int(ds["exits"][B, LEFT]) == 1
    assert int(ds["entries"].sum()) == 2
    assert int(ds["exits"].sum()) == 2
    assert int(ds["entries_outside"].sum()) == 0
    assert int(ds["exits_outside"].sum()) == 0

    assert _row_tuples(rows) == [
        (0, 1.0, 0, ENTRY, A, WEST),
        (2, 1.0, 0, EXIT, A, LEFT),
        (2, 1.0, 1, ENTRY, B, NONE_SRC),
        (3, 1.0, 0, EXIT, B, LEFT),
    ]
    # Row positions are the post-hook positions of each step
    order = np.lexsort((rows["ordinal"], rows["g"], rows["particle"]))
    assert rows["lon"][order].tolist() == [A1, B1, B1, O]
    assert rows["lat"][order].tolist() == [LAT, LAT, LAT, LAT]
    # Coordinates and attributes
    assert ds["region_layer"].values.tolist() == [0, 0]
    assert ds["region_label"].values.tolist() == [0, 1]
    assert ds["region_name"].values.tolist() == ["A", "B"]
    assert ds["source_label"].values.tolist() == [0, -1, -2, -3]
    assert ds["source_name"].values.tolist() == ["west", "none", "released_inside", "resuspended"]
    assert ds["cause"].values.tolist() == ["left", "beached", "outside"]
    assert ds.attrs["measure"] == "region events at step ends"
    assert ds.attrs["first_last_order"] == "the run's order of steps"
    assert ds.attrs["source_labels"] == {"labels": "gates", "layer": 0}
    rec = read_record(str(tmp_path / "stats.zarr"), 1)
    assert rec["streams"]["meander"]["subkey"] == ["layer", "region"]
    assert rec["streams"]["meander"]["step_columns"] == ["g"]
    assert rec["streams"]["meander"]["stream"] is None
    assert sum(np.dtype(dt).itemsize for _c, dt in rec["streams"]["meander"]["columns"]) == 63


def test_a_step_through_a_region_is_no_visit(tmp_path):
    _res, ds, rows = _run_one(tmp_path, X, [(O, ALIVE)])
    assert int(ds["entries"].sum()) == 0
    assert int(ds["exits"].sum()) == 0
    assert int(ds["entries_outside"].sum()) == 0
    assert int(ds["exits_outside"].sum()) == 0
    assert rows == {}


def test_released_inside(tmp_path):
    _res, ds, rows = _run_one(tmp_path, A1, [(A2, ALIVE), (B1, ALIVE)])
    assert int(ds["entries"][A, RELEASED_INSIDE]) == 1
    assert int(ds["exits"][A, LEFT]) == 1
    assert int(ds["entries"][B, NONE_SRC]) == 1
    assert _row_tuples(rows) == [
        (0, 0.0, 0, ENTRY, A, RELEASED_INSIDE),
        (1, 1.0, 0, EXIT, A, LEFT),
        (1, 1.0, 1, ENTRY, B, NONE_SRC),
    ]
    order = np.lexsort((rows["ordinal"], rows["g"], rows["particle"]))
    assert rows["lon"][order].tolist() == [A1, B1, B1]


def test_release_entry_and_exit_in_the_release_step(tmp_path):
    _res, ds, rows = _run_one(tmp_path, A1, [(B1, ALIVE)])
    assert int(ds["entries"][A, RELEASED_INSIDE]) == 1
    assert int(ds["exits"][A, LEFT]) == 1
    assert int(ds["entries"][B, NONE_SRC]) == 1
    assert _row_tuples(rows) == [
        (0, 0.0, 0, ENTRY, A, RELEASED_INSIDE),
        (0, 1.0, 1, EXIT, A, LEFT),
        (0, 1.0, 2, ENTRY, B, NONE_SRC),
    ]
    order = np.lexsort((rows["ordinal"], rows["g"], rows["particle"]))
    assert rows["lon"][order].tolist() == [A1, B1, B1]


def test_beaching_is_an_exit_and_resuspension_a_new_entry(tmp_path):
    _res, ds, rows = _run_one(
        tmp_path, A1, [(A2, BEACHED), (A2, BEACHED), (A2, ALIVE), (A2, ALIVE)])
    assert int(ds["exits"][A, BEACHED_CAUSE]) == 1
    assert int(ds["entries"][A, RESUSPENDED]) == 1
    assert int(ds["entries"][A].sum()) == 2
    assert _row_tuples(rows, step=0) == [
        (0, 0.0, 0, ENTRY, A, RELEASED_INSIDE),
        (0, 1.0, 1, EXIT, A, BEACHED_CAUSE),
    ]
    assert _row_tuples(rows, step=1) == []
    assert _row_tuples(rows, step=2) == [(2, 1.0, 0, ENTRY, A, RESUSPENDED)]
    assert _row_tuples(rows, step=3) == []


def test_outside_is_an_exit(tmp_path):
    _res, ds, rows = _run_one(tmp_path, A1, [(A1, OUTSIDE), (A1, OUTSIDE)])
    assert int(ds["exits"][A, OUTSIDE_CAUSE]) == 1
    assert int(ds["exits"].sum()) == 1
    assert _row_tuples(rows) == [
        (0, 0.0, 0, ENTRY, A, RELEASED_INSIDE),
        (0, 1.0, 1, EXIT, A, OUTSIDE_CAUSE),
    ]


def test_delayed_release_inside(tmp_path):
    _res, ds, rows = _run_one(
        tmp_path, A1, [(A1, NOT_RELEASED), (A1, NOT_RELEASED), (A2, ALIVE)], release=2)
    assert int(ds["entries"][A, RELEASED_INSIDE]) == 1
    assert int(ds["entries"].sum()) == 1
    assert int(ds["exits"].sum()) == 0
    assert _row_tuples(rows) == [(2, 0.0, 0, ENTRY, A, RELEASED_INSIDE)]


def test_default_source_is_the_region_layer(tmp_path):
    _res, ds, rows = _run_one(tmp_path, A1, [(B1, ALIVE)], source_labels=None)
    # Without source_labels, source_labels defaults to sectors layer 0: A=0, B=1, none=2,
    # released_inside=3, resuspended=4
    assert int(ds["entries"][B, 0]) == 1
    assert int(ds["source_label"].values[0]) == 0
    assert str(ds["source_name"].values[0]) == "A"
    assert ds.attrs["source_labels"] == {"labels": "sectors", "layer": 0}
    assert _row_tuples(rows) == [
        (0, 0.0, 0, ENTRY, A, 3),
        (0, 1.0, 1, EXIT, A, LEFT),
        (0, 1.0, 2, ENTRY, B, 0),
    ]


# ---------------------------------------------------------------------------
# Multi-layer labels, alternate source grid, binning, properties, weights
# ---------------------------------------------------------------------------

def _write_two_layer_labels(path: Path) -> str:
    lon_c = np.arange(3.25, 7.0, 0.5, dtype=np.float64)
    lat_c = np.arange(3.25, 7.0, 0.5, dtype=np.float64)
    arr = np.full((2, lat_c.size, lon_c.size), -1, dtype=np.int32)
    # Layer 0: label 1 for lon in [4, 5)
    arr[0, :, (lon_c >= 4.0) & (lon_c < 5.0)] = 1
    # Layer 1: label 1 for lon in [4.5, 6)
    arr[1, :, (lon_c >= 4.5) & (lon_c < 6.0)] = 1
    ds = xr.Dataset(
        {"reg": (("layer", "lat", "lon"), arr)},
        coords={"lon": lon_c, "lat": lat_c},
    )
    ds.to_netcdf(path)
    return str(path)


def test_two_layers_with_equal_label_values(tmp_path):
    lfile = _write_two_layer_labels(tmp_path / "layers.nc")
    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {
            "two": {"grid": "g", "file": lfile, "var": "reg"},
            "gates": {"grid": "g", "boxes": {"west": [3.5, 4.0, 3.0, 7.0]}},
        },
        "items": [{
            "name": "meander", "type": "regions", "labels": "two",
            "source_labels": "gates", "log": True, "first_entries": False,
        }],
    }
    _res, ds, rows = _run_one(tmp_path, X, [(A2, ALIVE), (B1, ALIVE)], section=section)
    # Regions: 0*2+1 = 1 (layer 0, label 1) and 1*2+1 = 3 (layer 1, label 1)
    assert _row_tuples(rows, step=0) == [
        (0, 1.0, 0, ENTRY, 1, WEST),
        (0, 1.0, 1, ENTRY, 3, WEST),
    ]
    assert _row_tuples(rows, step=1) == [
        (1, 1.0, 0, EXIT, 1, LEFT),
    ]
    assert ds["region_layer"].values.tolist() == [0, 0, 1, 1]
    assert ds["region_label"].values.tolist() == [0, 1, 0, 1]
    assert ds["region_name"].values.tolist() == ["0", "1", "0", "1"]
    assert int(ds["entries"][1, WEST]) == 1
    assert int(ds["entries"][3, WEST]) == 1
    assert int(ds["exits"][1, LEFT]) == 1
    assert int(ds["exits"][3, LEFT]) == 0


def test_source_labels_on_another_grid(tmp_path):
    section = REGIONS_SECTION(source_labels="gates1", log=True, first_entries=False)
    section["grids"]["g1"] = {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}
    section["labels"]["gates1"] = {
        "grid": "g1",
        "boxes": {"west": [3.0, 4.0, 3.0, 7.0]},
    }
    _res, ds, rows = _run_one(tmp_path, X, [(A1, ALIVE)], section=section)
    assert int(ds["entries"][A, 0]) == 1
    assert _row_tuples(rows) == [(0, 1.0, 0, ENTRY, A, 0)]


def test_by_window_age_cohort_and_outside(tmp_path):
    section = REGIONS_SECTION(
        by=["window", "age", "cohort"], window="w2h", age_bins="a1h",
        log=True, first_entries=False,
    )
    section["windows"] = {"w2h": {"every_days": 2.0 / 24.0}}
    section["age_bins"] = {"a1h": {"every_days": 1.0 / 24.0, "max_days": 2.0 / 24.0}}
    section["cohorts"] = {"by": ["release_time"]}
    store = tmp_path / "stats.zarr"
    # Particle 0 released at step 0: X | A1, A2, A2, B1
    # Particle 1 released at step 1: A1 | A1(NR), B1, B1, O
    stats, init = synth.hand_set(
        tmp_path, section, [X, A1], [LAT, LAT], [0, 1], n_steps=4, output_path=str(store))
    track = [
        ([A1, A1], [LAT, LAT], [ALIVE, NOT_RELEASED]),
        ([A2, B1], [LAT, LAT], [ALIVE, ALIVE]),
        ([A2, B1], [LAT, LAT], [ALIVE, ALIVE]),
        ([B1, O], [LAT, LAT], [ALIVE, ALIVE]),
    ]
    drive(stats, init, track)
    stats.commit(3)
    res = open_statistics(str(store))
    ds = res.items["meander"]
    rows = _all_rows(res, "meander")

    assert ds["entries"].dims == ("region", "source", "window", "age", "cohort")
    assert ds["exits"].dims == ("region", "cause", "window", "age", "cohort")
    # P0 (cohort 0): step 0 entry A (west, win 0 [0..2h), age 1h -> bin 1)
    assert int(ds["entries"][A, WEST, 0, 1, 0]) == 1
    # P0 step 3 exit A and entry B at age 4h -> outside
    assert int(ds["exits_outside"][A]) == 1
    assert int(ds["entries_outside"][B]) == 1
    # P1 (cohort 1): step 1 release entry A at (1, 0.0): t=1h (win 0), age=0h (bin 0)
    assert int(ds["entries"][A, RELEASED_INSIDE, 0, 0, 1]) == 1
    # P1 step 1 exit A and entry B at (1, 1.0): t=2h (win 1), age=1h (bin 1)
    assert int(ds["exits"][A, LEFT, 1, 1, 1]) == 1
    assert int(ds["entries"][B, NONE_SRC, 1, 1, 1]) == 1
    # P1 step 3 exit B at (3, 1.0): age 3h -> outside
    assert int(ds["exits_outside"][B]) == 1

    n_entry_rows = int((rows["kind"] == ENTRY).sum())
    n_exit_rows = int((rows["kind"] == EXIT).sum())
    assert int(ds["entries"].sum()) + int(ds["entries_outside"].sum()) == n_entry_rows
    assert int(ds["exits"].sum()) + int(ds["exits_outside"].sum()) == n_exit_rows


def test_rows_carry_properties_at_the_step_end_and_at_the_release(tmp_path):
    case = synth.case_2d(n_time=6, u=0.3, v=0.0, scalars=True)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # In one step at u = 0.3 m/s, dt = 3600 s, lat = 5.25: dlon ~ 0.00976 deg.
    # P0 at 4.995 (inside A) leaves A and enters B in step 0 -> 3 rows (start + 2 end).
    # P1 at 3.995 (in gate west) enters A in step 0 -> 1 row (end only).
    # P2 at 6.25 (outside all) has no row in any step -> never sampled.
    init = make_state(np.array([4.995, 3.995, 6.25]), np.array([LAT, LAT, LAT]))
    section = REGIONS_SECTION(log=True, log_properties=["thetao"], first_entries=False)
    section["variables"] = ["thetao"]
    store = tmp_path / "prop_stats.zarr"
    dump: List[dict] = []
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=3, planned_steps=3,
        numerics=num, output_path=str(store), sample_dump=dump)
    assert stats.item("meander").sample_needs() == (frozenset({"thetao"}), True)
    assert stats.read_vars() == ["thetao"]
    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(num.dt), direction=1, start_step_i=0, n_steps=3,
        particle_offset=0, realization_id=0)
    run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, num,
        start_time_idx=0, n_steps=3, n_time_total=n_time, verbose=False,
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        sample_vars=list(stats.read_vars()), stats=stats)

    # Only step 0 has rows; start sampled [0] only, end sampled [0, 1] only; P2 never sampled
    by_where = {(rec["g"], rec["where"]): rec for rec in dump}
    assert set(by_where) == {(0, "start"), (0, "end")}
    assert by_where[(0, "start")]["index"].tolist() == [0]
    assert by_where[(0, "end")]["index"].tolist() == [0, 1]
    start_val_p0 = float(by_where[(0, "start")]["value"][0])
    end_val_p0 = float(by_where[(0, "end")]["value"][0])
    end_val_p1 = float(by_where[(0, "end")]["value"][1])

    res = open_statistics(str(store))
    assert res.items["meander"].attrs["log_properties"] == [["thetao", "degC"]]
    rows = _all_rows(res, "meander")
    order = np.lexsort((rows["ordinal"], rows["g"], rows["particle"]))
    assert rows["particle"][order].tolist() == [0, 0, 0, 1]
    assert rows["frac"][order].tolist() == [0.0, 1.0, 1.0, 1.0]
    assert rows["kind"][order].tolist() == [ENTRY, EXIT, ENTRY, ENTRY]
    # Exact match with the sampler's dump (no interpolation)
    assert rows["prop_thetao"][order].tolist() == [
        start_val_p0, end_val_p0, end_val_p0, end_val_p1,
    ]
    assert start_val_p0 != end_val_p0


def test_weighted_twins(tmp_path):
    section = REGIONS_SECTION(
        by=["age"], age_bins="a1h", weighted=True, log=False, first_entries=False,
    )
    section["age_bins"] = {"a1h": {"every_days": 1.0 / 24.0, "max_days": 2.0 / 24.0}}
    section["weights"] = {"quantum": 1e-3, "units": "m3"}
    store = tmp_path / "w_stats.zarr"
    from kelp.statistics.config import parse_statistics
    cfg = parse_statistics(section, tmp_path)
    pw = resolve_weights(cfg.weights, np.array([0.25, 1.5]), n_particles=2)
    stats, init = synth.hand_set(
        tmp_path, section, [X, A1], [LAT, LAT], [0, 0], n_steps=3,
        output_path=str(store), particle_weights=pw)
    # P0 (w=0.25, q=250): X | A1 (age 1h -> bin 1), A2, B1 (age 3h -> exit A outside, entry B outside)
    # P1 (w=1.5, q=1500): A1 | B1 (release entry A age 0 bin 0, exit A age 1h bin 1, entry B age 1h bin 1), B1, O (exit B age 3h outside)
    track = [
        ([A1, B1], [LAT, LAT], [ALIVE, ALIVE]),
        ([A2, B1], [LAT, LAT], [ALIVE, ALIVE]),
        ([B1, O], [LAT, LAT], [ALIVE, ALIVE]),
    ]
    drive(stats, init, track)
    stats.commit(2)

    gen = read_generation(str(store), complete_generations(str(store))[-1])["dense"]["meander"]
    assert int(gen["entries_weight"][0][A, WEST, 1]) == 250
    assert int(gen["entries_weight"][0][A, RELEASED_INSIDE, 0]) == 1500
    assert int(gen["exits_weight"][0][A, LEFT, 1]) == 1500
    assert int(gen["entries_weight"][0][B, NONE_SRC, 1]) == 1500
    assert int(gen["exits_outside_weight"][0][A]) == 250
    assert int(gen["entries_outside_weight"][0][B]) == 250
    assert int(gen["exits_outside_weight"][0][B]) == 1500

    ds = open_statistics(str(store)).items["meander"]
    assert float(ds["entries_weight"][A, WEST, 1]) == pytest.approx(0.25)
    assert float(ds["entries_weight"][A, RELEASED_INSIDE, 0]) == pytest.approx(1.5)
    assert float(ds["exits_weight"][A, LEFT, 1]) == pytest.approx(1.5)
    assert float(ds["exits_outside_weight"][A]) == pytest.approx(0.25)
    assert float(ds["entries_outside_weight"][B]) == pytest.approx(0.25)
    assert float(ds["exits_outside_weight"][B]) == pytest.approx(1.5)
    for wname in ("entries_weight", "exits_weight",
                  "entries_outside_weight", "exits_outside_weight"):
        assert ds[wname].attrs["units"] == "m3"


# ---------------------------------------------------------------------------
# Preflight checks, headroom, backward run, caching, pure function, kelp info
# ---------------------------------------------------------------------------

def test_source_layer_is_checked_before_any_output(tmp_path):
    lfile = _write_two_layer_labels(tmp_path / "two_gates.nc")
    section = REGIONS_SECTION(source_labels="gates2", first_entries=False)
    section["labels"]["gates2"] = {"grid": "g", "file": lfile, "var": "reg"}
    cfg = synth.case_2d_config(tmp_path, n_particles=2, n_steps=2, statistics=section)
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.source_labels\.layer:"):
        run_tracking(cfg, verbose=False)
    assert not Path(cfg.data.output_path).exists()
    assert not (tmp_path / "out_stats.zarr").exists()


def test_headroom_uses_the_window_bound(tmp_path):
    case = synth.case_2d(n_time=4, calendar="proleptic_gregorian")
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1,
                       units="seconds since 2001-01-31 00:00:00",
                       calendar="proleptic_gregorian")
    # by: [] has no step bound -> entries fails at scope 2**40 x 2**23 (= 2**63)
    sec_plain = REGIONS_SECTION(first_entries=False)
    item_plain = synth.stats_for(sec_plain, case, tmp_path, n_particles=1,
                                 planned_steps=4, numerics=num).item("meander")
    accs_plain = item_plain.accumulators_for(1, clock, 2 ** 23, {})
    assert {a.name: a.step_bound for a in accs_plain} == {
        "entries": None, "exits": None, "entries_outside": None, "exits_outside": None,
    }
    with pytest.raises(ValueError, match=r"statistics item 'meander'.*'entries'"):
        check_headroom([("meander", a) for a in accs_plain], run_particles=1, run_steps=4,
                       scope_particles=2 ** 40, scope_steps=2 ** 23)

    # by: [window] (daily -> step_bound 25): entries and exits pass at 2**40 x 2**23;
    # the _outside arrays keep no bound
    sec_win = REGIONS_SECTION(by=["window"], window="d", first_entries=False)
    sec_win["windows"] = {"d": {"every": "1D"}}
    item_win = synth.stats_for(sec_win, case, tmp_path, n_particles=1,
                               planned_steps=4, numerics=num).item("meander")
    accs_win = item_win.accumulators_for(1, clock, 2 ** 23, {})
    assert {a.name: a.step_bound for a in accs_win} == {
        "entries": 25, "exits": 25, "entries_outside": None, "exits_outside": None,
    }
    bounded = [("meander", a) for a in accs_win if not a.name.endswith("_outside")]
    check_headroom(bounded, run_particles=1, run_steps=4,
                   scope_particles=2 ** 40, scope_steps=2 ** 23)

    # by: [window, age] takes the smaller of window_step_bound (25) and age_step_bound (3)
    sec_both = REGIONS_SECTION(by=["window", "age"], window="d", age_bins="a2h",
                               first_entries=False)
    sec_both["windows"] = {"d": {"every": "1D"}}
    sec_both["age_bins"] = {"a2h": {"every_days": 2.0 / 24.0, "max_days": 1.0}}
    item_both = synth.stats_for(sec_both, case, tmp_path, n_particles=1,
                                planned_steps=4, numerics=num).item("meander")
    accs_both = item_both.accumulators_for(1, clock, 2 ** 23, {})
    assert {a.name: a.step_bound for a in accs_both} == {
        "entries": 3, "exits": 3, "entries_outside": None, "exits_outside": None,
    }


def test_backward_run_follows_the_order_of_steps(tmp_path):
    _res, ds, rows = _run_one(
        tmp_path, X, [(A1, ALIVE), (A2, ALIVE), (B1, ALIVE), (O, ALIVE)], direction=-1)
    assert _row_tuples(rows) == [
        (0, 1.0, 0, ENTRY, A, WEST),
        (2, 1.0, 0, EXIT, A, LEFT),
        (2, 1.0, 1, ENTRY, B, NONE_SRC),
        (3, 1.0, 0, EXIT, B, LEFT),
    ]
    sense = ds.attrs["entry_sense"].lower()
    assert "order of steps" in sense
    assert "backward" in sense and "leaving" in sense and "physical time" in sense


def test_pre_step_lookups_are_cached_and_lazy(tmp_path):
    # 1. Counts-only set: cell_of is never called on lon0 (only lon1)
    counts_sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g"}],
    }
    stats_c, init_c = synth.hand_set(tmp_path / "c", counts_sec, [X], [LAT], [0], n_steps=2)
    grid_c = stats_c.inputs.grids["g"]
    orig_c = grid_c.cell_of
    seen_c: List[float] = []

    def spy_c(lon, lat):
        seen_c.append(float(lon[0]))
        return orig_c(lon, lat)

    grid_c.cell_of = spy_c
    drive(stats_c, init_c, [([A1], [LAT], [ALIVE]), ([B1], [LAT], [ALIVE])])
    # Only the post-hook longitudes A1, B1 were looked up (never X)
    assert seen_c == [A1, B1]

    # 2. Regions set (labels and source_labels on the same grid g): cell_of called
    # once for lon0 and once for lon1 per step (never twice for lon0)
    reg_sec = REGIONS_SECTION(log=False, first_entries=False)
    stats_r, init_r = synth.hand_set(tmp_path / "r", reg_sec, [X], [LAT], [0], n_steps=2)
    grid_r = stats_r.inputs.grids["g"]
    orig_r = grid_r.cell_of
    seen_r: List[float] = []

    def spy_r(lon, lat):
        seen_r.append(float(lon[0]))
        return orig_r(lon, lat)

    grid_r.cell_of = spy_r
    drive(stats_r, init_r, [([A1], [LAT], [ALIVE]), ([B1], [LAT], [ALIVE])])
    # Step 0: lon0=X once, lon1=A1 once; step 1: lon0=A1 once, lon1=B1 once
    assert len(seen_r) == 4
    assert sorted(seen_r[:2]) == sorted([X, A1])
    assert sorted(seen_r[2:]) == sorted([A1, B1])


def test_step_events_is_a_function_of_the_step_pair():
    from kelp.statistics.regions import step_events

    sig = inspect.signature(step_events)
    assert list(sig.parameters) == [
        "status0", "status1", "lab0", "lab1", "src0", "is_release", "n_labels", "n_src",
    ]
    # Pack eight particles covering the eight cases in one call:
    # 0: X -> A1 (entry A, west)
    # 1: X -> O  (no event)
    # 2: A1 -> A2 on release step (release entry A)
    # 3: A1 -> B1 on release step (release entry A, exit A, entry B)
    # 4: A1 -> A2 BEACHED (not release; exit A beached)
    # 5: A2 BEACHED -> A2 ALIVE (resuspended entry A)
    # 6: A1 -> A1 OUTSIDE (not release; exit A outside)
    # 7: NOT_RELEASED -> NOT_RELEASED (no event)
    status0 = np.array([ALIVE, ALIVE, ALIVE, ALIVE, ALIVE, BEACHED, ALIVE, NOT_RELEASED],
                       dtype=np.int8)
    status1 = np.array([ALIVE, ALIVE, ALIVE, ALIVE, BEACHED, ALIVE, OUTSIDE, NOT_RELEASED],
                       dtype=np.int8)
    lab0 = np.array([[-1, -1, A, A, A, A, A, A]], dtype=np.int32)
    lab1 = np.array([[A, -1, A, B, A, A, A, A]], dtype=np.int32)
    src0 = np.array([WEST, WEST, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    is_rel = np.array([False, False, True, True, False, False, False, False], dtype=bool)
    ev = step_events(status0, status1, lab0, lab1, src0, is_rel, n_labels=2, n_src=1)

    got = [
        (int(ev["particle"][i]), int(ev["layer"][i]), int(ev["region"][i]),
         float(ev["frac"][i]), int(ev["kind"][i]), int(ev["code"][i]), int(ev["ordinal"][i]))
        for i in range(ev["particle"].size)
    ]
    assert got == [
        (0, 0, A, 1.0, ENTRY, WEST, 0),
        (2, 0, A, 0.0, ENTRY, RELEASED_INSIDE, 0),
        (3, 0, A, 0.0, ENTRY, RELEASED_INSIDE, 0),
        (3, 0, A, 1.0, EXIT, LEFT, 1),
        (3, 0, B, 1.0, ENTRY, NONE_SRC, 2),
        (4, 0, A, 1.0, EXIT, BEACHED_CAUSE, 0),
        (5, 0, A, 1.0, ENTRY, RESUSPENDED, 0),
        (6, 0, A, 1.0, EXIT, OUTSIDE_CAUSE, 0),
    ]
    assert ev["particle"].dtype == np.int64
    assert ev["layer"].dtype == np.int16
    assert ev["region"].dtype == np.int32
    assert ev["frac"].dtype == np.float64
    assert ev["kind"].dtype == np.int8
    assert ev["code"].dtype == np.int32
    assert ev["ordinal"].dtype == np.int32


def test_kelp_info_runs_with_a_regions_item(tmp_path):
    cfg = synth.case_2d_config(
        tmp_path, n_particles=2, n_steps=4, statistics=REGIONS_SECTION(first_entries=False))
    lines = info_lines(cfg, None)
    assert any("item meander (regions," in line for line in lines)
    cfg_default = synth.case_2d_config(
        tmp_path / "def", n_particles=2, n_steps=4, statistics=REGIONS_SECTION())
    lines_default = info_lines(cfg_default, None)
    assert any("item meander (regions," in line for line in lines_default)
