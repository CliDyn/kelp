"""Tests for ``regions`` statistics items: step events, entries/exits and rows."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import DiffusionConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import check_headroom
from kelp.statistics.clock import StatsClock
from kelp.statistics.config import info_lines
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import complete_generations, read_generation, read_record
from kelp.statistics.weights import resolve_weights
from kelp.tracking import run_single_realization, run_tracking
from kelp.writers import load_restart, write_restart_file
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
    rows = _all_rows(res, "meander") if "meander" in res.record.get("rows", {}) else {}
    return res, res.items["meander"], rows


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
    src0 = np.array([WEST, WEST, -1, -1, -1, WEST, -1, -1], dtype=np.int32)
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


def test_kelp_info_refuses_invalid_source_layer(tmp_path):
    lfile = _write_two_layer_labels(tmp_path / "two_gates.nc")

    # Missing layer on a 2-layer source_labels file (also checked before unknown-axis skips)
    sec_missing = REGIONS_SECTION(
        source_labels="gates2", by=["cohort"], first_entries=False,
    )
    sec_missing["labels"]["gates2"] = {"grid": "g", "file": lfile, "var": "reg"}
    sec_missing["cohorts"] = {"by": ["release_label"], "release_label": {"labels": "gates"}}
    cfg_missing = synth.case_2d_config(
        tmp_path / "missing", n_particles=2, n_steps=2, statistics=sec_missing)
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.source_labels\.layer:"):
        info_lines(cfg_missing, None)

    # Out-of-range layer on a 2-layer source_labels file
    sec_oob = REGIONS_SECTION(
        source_labels={"labels": "gates2", "layer": 5}, first_entries=False,
    )
    sec_oob["labels"]["gates2"] = {"grid": "g", "file": lfile, "var": "reg"}
    cfg_oob = synth.case_2d_config(
        tmp_path / "oob", n_particles=2, n_steps=2, statistics=sec_oob)
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.source_labels\.layer:"):
        info_lines(cfg_oob, None)


# ---------------------------------------------------------------------------
# Stays, first entries, per-particle table, open stays, restart and leg cuts
# ---------------------------------------------------------------------------

def _stays_section(**item_keys: Any) -> Dict[str, Any]:
    item_keys.setdefault("per_particle", True)
    item_keys.setdefault("duration_bins", "hours")
    item_keys.setdefault("log", True)
    sec = REGIONS_SECTION(**item_keys)
    sec.setdefault("age_bins", {})["hours"] = {
        "every_days": 1.0 / 24.0,
        "max_days": 4.0 / 24.0,
    }
    return sec


def _table_row(tbl, particle: int, region: int) -> Dict[str, int]:
    cols = (
        "first_entry_n", "first_source", "first_exit_n", "first_cause",
        "last_entry_n", "last_exit_n", "steps_inside", "entries", "inside",
    )
    return {c: int(tbl[c][particle, region]) for c in cols}


def _open_stay_row(tbl, particle: int, layer: int = 0) -> Dict[str, int]:
    return {
        c: int(tbl[c][particle, layer])
        for c in ("open_region", "open_entry_n", "open_source")
    }


def _drive_leg(tmp_path: Path, name: str, section: Dict[str, Any], init_state,
               track: Sequence[Tuple[Sequence[float], Sequence[float], Sequence[int]]], *,
               planned_steps: int, start_step: int = 0, restart: Optional[dict] = None):
    """Run one hand-driven leg through preflight + begin + drive + commit."""
    case = synth.case_2d(n_time=planned_steps + 2)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / f"{name}.zarr"
    stats = synth.stats_for(
        section, case, tmp_path, n_particles=init_state.n_particles,
        planned_steps=planned_steps, numerics=num, output_path=str(store),
        start_step_i=start_step, restart=restart)
    n_steps = len(track)
    stats.preflight(
        state=init_state, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
        sim_time_start=None, start_time_idx=start_step, file_times=case.file_times,
        n_time_total=int(case.ds.sizes["time"]), on_exhausted="stop",
        temporal_interp=True, dt=3600.0, direction=1, start_step_i=start_step,
        n_steps=n_steps, particle_offset=0, realization_id=0)
    stats.begin(
        mesh=case.mesh, state=init_state, mode=case.mode, numerics=num, t_g0=0.0,
        on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=start_step,
        n_steps=n_steps, particle_offset=0, realization_id=0)
    cur = init_state
    for k, (lon, lat, status) in enumerate(track):
        g = start_step + k
        prev = cur
        not_rel = prev.status == NOT_RELEASED
        if not_rel.any():
            r = (prev.release_step if prev.release_step is not None
                 else np.zeros(prev.n_particles, dtype=np.int32))
            act = not_rel & (g >= r)
            if act.any():
                prev = prev.replace(
                    status=np.where(act, ALIVE, prev.status).astype(prev.status.dtype))
        state = prev.replace(
            lon=np.asarray(lon, dtype=np.float64),
            lat=np.asarray(lat, dtype=np.float64),
            status=np.asarray(status, dtype=prev.status.dtype),
        )
        stats.update(prev, state, g)
        cur = state
    g_last = start_step + n_steps - 1 if n_steps > 0 else None
    payload = stats.commit(g_last)
    return store, stats, cur, payload


def test_table_of_two_stays(tmp_path):
    res, ds, _rows = _run_one(
        tmp_path, X, [(A1, ALIVE), (A2, ALIVE), (B1, ALIVE), (O, ALIVE)],
        section=_stays_section(),
    )
    tbl = res.table("meander")
    assert _table_row(tbl, 0, A) == {
        "first_entry_n": 1, "first_source": WEST,
        "first_exit_n": 3, "first_cause": LEFT,
        "last_entry_n": 1, "last_exit_n": 3,
        "steps_inside": 2, "entries": 1, "inside": 0,
    }
    assert _table_row(tbl, 0, B) == {
        "first_entry_n": 3, "first_source": NONE_SRC,
        "first_exit_n": 4, "first_cause": LEFT,
        "last_entry_n": 3, "last_exit_n": 4,
        "steps_inside": 1, "entries": 1, "inside": 0,
    }
    assert _open_stay_row(tbl, 0, 0) == {
        "open_region": -1, "open_entry_n": -1, "open_source": -1,
    }
    assert int(ds["stays"][A, LEFT, 2]) == 1
    assert int(ds["stays"][B, LEFT, 1]) == 1
    assert int(ds["stays"].sum()) == 2
    assert int(ds["stays_outside"].sum()) == 0
    np.testing.assert_allclose(ds["duration_lo_days"].values, np.arange(4) / 24.0)
    np.testing.assert_allclose(ds["duration_hi_days"].values, np.arange(1, 5) / 24.0)


def test_stay_from_release_is_one_step_longer_than_its_count(tmp_path):
    res, ds, _rows = _run_one(
        tmp_path, A1, [(A2, ALIVE), (B1, ALIVE)], section=_stays_section(),
    )
    tbl = res.table("meander")
    assert _table_row(tbl, 0, A) == {
        "first_entry_n": 0, "first_source": RELEASED_INSIDE,
        "first_exit_n": 2, "first_cause": LEFT,
        "last_entry_n": 0, "last_exit_n": 2,
        "steps_inside": 1, "entries": 1, "inside": 0,
    }
    assert int(ds["stays"][A, LEFT, 2]) == 1
    assert int(ds["stays"].sum()) == 1


def test_release_entry_and_exit_in_one_step_update_the_table_in_order(tmp_path):
    res, ds, _rows = _run_one(
        tmp_path, A1, [(B1, ALIVE)], section=_stays_section(),
    )
    tbl = res.table("meander")
    assert _table_row(tbl, 0, A) == {
        "first_entry_n": 0, "first_source": RELEASED_INSIDE,
        "first_exit_n": 1, "first_cause": LEFT,
        "last_entry_n": 0, "last_exit_n": 1,
        "steps_inside": 0, "entries": 1, "inside": 0,
    }
    assert _table_row(tbl, 0, B) == {
        "first_entry_n": 1, "first_source": NONE_SRC,
        "first_exit_n": -1, "first_cause": -1,
        "last_entry_n": 1, "last_exit_n": -1,
        "steps_inside": 1, "entries": 1, "inside": 1,
    }
    assert _open_stay_row(tbl, 0, 0) == {
        "open_region": B, "open_entry_n": 1, "open_source": NONE_SRC,
    }
    assert int(ds["stays"][A, LEFT, 1]) == 1
    assert int(ds["stays"].sum()) == 1


def test_table_after_beaching_and_resuspension(tmp_path):
    res, ds, _rows = _run_one(
        tmp_path, A1, [(A2, BEACHED), (A2, BEACHED), (A2, ALIVE), (A2, ALIVE)],
        section=_stays_section(),
    )
    tbl = res.table("meander")
    assert _table_row(tbl, 0, A) == {
        "first_entry_n": 0, "first_source": RELEASED_INSIDE,
        "first_exit_n": 1, "first_cause": BEACHED_CAUSE,
        "last_entry_n": 3, "last_exit_n": 1,
        "steps_inside": 2, "entries": 2, "inside": 1,
    }
    assert _open_stay_row(tbl, 0, 0) == {
        "open_region": A, "open_entry_n": 3, "open_source": RESUSPENDED,
    }
    assert int(ds["stays"][A, BEACHED_CAUSE, 1]) == 1
    assert int(ds["stays"].sum()) == 1


def test_reentries_are_not_first_entries(tmp_path):
    _res, ds, _rows = _run_one(
        tmp_path, X, [(A1, ALIVE), (X, ALIVE), (A1, ALIVE)],
        section=REGIONS_SECTION(log=False, first_entries=True),
    )
    assert int(ds["entries"][A].sum()) == 2
    assert int(ds["first_entries"][A].sum()) == 1
    assert int(ds["first_entries"][A, WEST]) == 1
    assert int(ds["first_entries_outside"].sum()) == 0


def test_first_entry_ages_days_counts_the_reentry_in_the_interval(tmp_path):
    sec = REGIONS_SECTION(
        by=["age"], age_bins="a1h", per_particle=True, log=False,
        first_entries=True, first_entry_ages_days=[4.0 / 24.0, 8.0 / 24.0],
    )
    sec["age_bins"] = {"a1h": {"every_days": 1.0 / 24.0, "max_days": 8.0 / 24.0}}
    res, ds, _rows = _run_one(
        tmp_path, X, [(A1, ALIVE), (X, ALIVE), (X, ALIVE), (X, ALIVE), (A1, ALIVE)],
        section=sec,
    )
    assert int(ds["entries"][A, WEST, 1]) == 1
    assert int(ds["entries"][A, WEST, 5]) == 1
    assert int(ds["first_entries"][A, WEST, 5]) == 1
    assert int(ds["first_entries"].sum()) == 1
    assert int(ds["first_entries_outside"].sum()) == 0
    tbl = res.table("meander")
    assert int(tbl["first_entry_n"][0, A]) == 1
    assert int(tbl["last_entry_n"][0, A]) == 5
    assert int(tbl["entries"][0, A]) == 2


def test_stays_are_binned_at_the_exit(tmp_path):
    sec = _stays_section(by=["window"], window="w2h", per_particle=False, log=False)
    sec["windows"] = {"w2h": {"every_days": 2.0 / 24.0}}
    _res, ds, _rows = _run_one(
        tmp_path, X, [(A1, ALIVE), (A2, ALIVE), (A2, ALIVE), (O, ALIVE)],
        section=sec,
    )
    # Entry at n=1 (01:00 -> window 0: 00:00..02:00); exit at n=4 (04:00 -> window 2: 04:00..06:00).
    win_00 = int(np.flatnonzero(ds["window_start"].values == 0.0)[0])
    win_04 = int(np.flatnonzero(ds["window_start"].values == 4.0 * 3600.0)[0])
    assert int(ds["entries"][A, WEST, win_00]) == 1
    assert int(ds["stays"][A, LEFT, 3, win_04]) == 1
    assert int(ds["stays"].sum()) == 1
    assert int(ds["stays_outside"].sum()) == 0


def test_long_stay_goes_to_stays_outside(tmp_path):
    _res, ds, _rows = _run_one(
        tmp_path, X, [(A1, ALIVE)] * 6 + [(O, ALIVE)],
        section=_stays_section(per_particle=False, log=False),
    )
    assert int(ds["stays_outside"][A]) == 1
    assert int(ds["stays"].sum()) == 0
    assert int(ds["exits"][A, LEFT]) == 1
    assert int(ds["exits_outside"].sum()) == 0


def test_steps_inside_equals_the_counts_item(tmp_path):
    sec = REGIONS_SECTION(per_particle=True, log=False)
    sec["items"].append({
        "name": "lab_counts", "type": "counts", "by": ["label"], "labels": "sectors",
    })
    cfg = synth.case_2d_config(
        tmp_path, n_particles=12, n_steps=12, statistics=sec,
        diffusion=DiffusionConfig(
            enabled=True, scheme="uniform", kh_zonal=5000.0, kh_meridional=5000.0, seed=7,
        ),
    )
    run_tracking(cfg, verbose=False)
    res = open_statistics(str(tmp_path / "out_stats.zarr"))
    steps_sum = res.table("meander")["steps_inside"].sum("particle").values
    counts_sum = res.items["lab_counts"]["count"].values[0]
    assert int(steps_sum.sum()) > 0
    np.testing.assert_array_equal(steps_sum, counts_sum)


def test_open_region_equals_the_pre_step_region(tmp_path):
    rng = np.random.default_rng(42)
    n_particles, n_steps = 200, 40
    lfile = _write_two_layer_labels(tmp_path / "two_layers.nc")
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {
            "two": {"grid": "g", "file": lfile, "var": "reg"},
            "gates": {"grid": "g", "boxes": {"west": [3.5, 4.0, 3.0, 7.0]}},
        },
        "items": [{
            "name": "meander", "type": "regions", "labels": "two",
            "source_labels": "gates", "per_particle": True, "first_entries": True,
        }],
    }
    lon0 = rng.uniform(3.2, 6.8, size=n_particles)
    lat0 = rng.uniform(3.2, 6.8, size=n_particles)
    rel = rng.integers(0, 5, size=n_particles, dtype=np.int32)
    store = tmp_path / "rw.zarr"
    stats, cur = synth.hand_set(
        tmp_path, sec, lon0, lat0, rel, n_steps=n_steps, output_path=str(store))
    item = stats.item("meander")
    grid = stats.inputs.grids["g"]
    labels = stats.inputs.labels["two"]

    for g in range(n_steps):
        prev = cur
        not_rel = prev.status == NOT_RELEASED
        if not_rel.any():
            act = not_rel & (g >= rel)
            if act.any():
                prev = prev.replace(
                    status=np.where(act, ALIVE, prev.status).astype(prev.status.dtype))
        # Invariant before update: open_region matches label0 for already-released ALIVE
        # particles (and -1 for not-yet-released or releasing-now particles).
        open_reg = item.state_out()["open_region"].data
        lab0 = labels.at(grid.cell_of(prev.lon, prev.lat))  # (L, P)
        expected = np.where(((prev.status == ALIVE) & (g > rel))[:, None], lab0.T, -1)
        np.testing.assert_array_equal(open_reg, expected)

        # Random walk with beaching, resuspension and outside exits
        lon1 = prev.lon.copy()
        lat1 = prev.lat.copy()
        st1 = prev.status.copy()
        alive = prev.status == ALIVE
        beached = prev.status == BEACHED
        lon1[alive] = np.clip(lon1[alive] + rng.normal(0.0, 0.35, size=int(alive.sum())), 2.5, 7.5)
        lat1[alive] = np.clip(lat1[alive] + rng.normal(0.0, 0.35, size=int(alive.sum())), 2.5, 7.5)
        u_a = rng.random(n_particles)
        st1[alive & (u_a < 0.06)] = BEACHED
        st1[alive & (u_a >= 0.06) & (u_a < 0.08)] = OUTSIDE
        st1[beached & (rng.random(n_particles) < 0.25)] = ALIVE
        state = prev.replace(lon=lon1, lat=lat1, status=st1)
        stats.update(prev, state, g)
        cur = state

    stats.commit(n_steps - 1)
    res = open_statistics(str(store))
    ds = res.items["meander"]
    tbl = res.table("meander")
    vis = item.state_out()["visited"].data
    ent_per_reg = ds["entries"].sum("source").values
    ext_per_reg = ds["exits"].sum("cause").values
    fe_per_reg = ds["first_entries"].sum("source").values
    open_per_reg = ds["open_stays"].values
    np.testing.assert_array_equal(ent_per_reg, tbl["entries"].sum("particle").values)
    np.testing.assert_array_equal(ent_per_reg, ext_per_reg + open_per_reg)
    np.testing.assert_array_equal(open_per_reg, tbl["inside"].sum("particle").values)
    np.testing.assert_array_equal(fe_per_reg, (tbl["entries"].values > 0).sum(axis=0))
    for r in range(ds.sizes["region"]):
        bits = ((vis[:, r >> 3] >> (r & 7)) & 1).sum()
        assert int(bits) == int(fe_per_reg[r])


def _whole_mesh_window_section(extra_items: Optional[List[dict]] = None) -> Dict[str, Any]:
    items = [{
        "name": "meander", "type": "regions", "labels": "whole",
        "by": ["window"], "window": "daily",
    }]
    if extra_items:
        items.extend(extra_items)
    return {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"whole": {"grid": "g", "boxes": {"all": [3.0, 7.0, 3.0, 7.0]}}},
        "windows": {"daily": {"every": "1D"}},
        "items": items,
    }


def test_released_inside_at_2300_keeps_the_window_of_the_release(tmp_path):
    cfg = synth.case_2d_config(
        tmp_path, n_particles=4, start_time_idx=23, n_steps=2, n_time=27,
        statistics=_whole_mesh_window_section(),
    )
    run_tracking(cfg, verbose=False)
    ds = open_statistics(str(tmp_path / "out_stats.zarr")).items["meander"]
    assert ds["window"].values.tolist() == [20010131, 20010201]
    assert int(ds["entries"].sel(window=20010131).sum()) == 4
    assert int(ds["first_entries"].sel(window=20010131).sum()) == 4
    assert int(ds["entries_outside"].sum()) == 0


def test_backward_run_from_midnight_keeps_the_window_of_the_release(tmp_path):
    cfg = synth.case_2d_config(
        tmp_path, n_particles=4, time_dir=-1.0, start_time_idx=24, n_steps=2, n_time=27,
        statistics=_whole_mesh_window_section(),
    )
    run_tracking(cfg, verbose=False)
    ds = open_statistics(str(tmp_path / "out_stats.zarr")).items["meander"]
    assert 20010201 in ds["window"].values.tolist()
    assert int(ds["entries"].sel(window=20010201).sum()) == 4
    assert int(ds["first_entries"].sel(window=20010201).sum()) == 4


def test_event_window_rule_does_not_change_a_counts_item_that_shares_the_window(tmp_path):
    counts_item = {"name": "c", "type": "counts", "by": ["window"], "window": "daily"}
    sec_alone = {
        "windows": {"daily": {"every": "1D"}},
        "items": [counts_item],
    }
    sec_both = _whole_mesh_window_section(extra_items=[counts_item])

    cfg_a = synth.case_2d_config(
        tmp_path / "alone", n_particles=4, start_time_idx=23, n_steps=2, n_time=27,
        statistics=sec_alone,
    )
    cfg_b = synth.case_2d_config(
        tmp_path / "both", n_particles=4, start_time_idx=23, n_steps=2, n_time=27,
        statistics=sec_both,
    )
    run_tracking(cfg_a, verbose=False)
    run_tracking(cfg_b, verbose=False)
    ds_a = open_statistics(str(tmp_path / "alone" / "out_stats.zarr")).items["c"]
    ds_b = open_statistics(str(tmp_path / "both" / "out_stats.zarr")).items["c"]
    assert ds_a["window"].values.tolist() == [20010201]
    assert ds_b["window"].values.tolist() == ds_a["window"].values.tolist()
    np.testing.assert_array_equal(ds_b["count"].values, ds_a["count"].values)
    np.testing.assert_array_equal(ds_b["steps_in_window"].values, ds_a["steps_in_window"].values)


def test_restart_round_trip(tmp_path):
    sec = _stays_section(first_entries=True, per_particle=True, log=False)
    init = make_state(np.array([X, A1]), np.array([LAT, LAT]))
    init = init.replace(release_step=np.array([0, 0], dtype=np.int32))
    track = [
        ([A1, B1], [LAT, LAT], [ALIVE, ALIVE]),
        ([A2, O], [LAT, LAT], [ALIVE, ALIVE]),
    ]
    _store, stats1, cur1, payload = _drive_leg(
        tmp_path, "leg1", sec, init, track, planned_steps=4, start_step=0)
    expected = stats1.item("meander").state_out()
    rpath = tmp_path / "restart.nc"
    write_restart_file(str(rpath), cur1, step_i=1, file_idx=0,
                       release_step=cur1.release_step, statistics=payload)
    loaded = load_restart(str(rpath))
    assert loaded["statistics"] is not None

    _store2, stats2, _cur2, _p2 = _drive_leg(
        tmp_path, "leg2", sec, loaded["state"], [], planned_steps=4, start_step=2,
        restart=loaded["statistics"])
    got = stats2.item("meander").state_out()
    assert set(got) == set(expected)
    for name, sa in expected.items():
        assert got[name].dims == sa.dims
        assert got[name].data.dtype == sa.data.dtype
        np.testing.assert_array_equal(got[name].data, sa.data)


def test_resume_without_a_state_array_is_refused(tmp_path):
    sec = _stays_section(first_entries=True, per_particle=True, log=False)
    init = make_state(np.array([X, A1]), np.array([LAT, LAT]))
    init = init.replace(release_step=np.array([0, 0], dtype=np.int32))
    _store, _stats, cur, payload = _drive_leg(
        tmp_path, "leg1", sec, init, [([A1, B1], [LAT, LAT], [ALIVE, ALIVE])],
        planned_steps=3, start_step=0)
    rpath = tmp_path / "restart.nc"
    write_restart_file(str(rpath), cur, step_i=0, file_idx=0,
                       release_step=cur.release_step, statistics=payload)

    for missing in ("visited", "open_entry_n", "first_entry_n"):
        loaded = load_restart(str(rpath))
        del loaded["statistics"]["arrays"]["meander"][missing]
        with pytest.raises(ValueError, match=missing):
            _drive_leg(tmp_path / f"miss_{missing}", "leg2", sec, loaded["state"], [],
                       planned_steps=3, start_step=1, restart=loaded["statistics"])

    # Wrong shape names both the received shape and the expected shape
    loaded_bad = load_restart(str(rpath))
    loaded_bad["statistics"]["arrays"]["meander"]["open_region"] = np.zeros((2, 3), dtype=np.int32)
    with pytest.raises(ValueError, match=r"\(2, 3\).*\(2, 1\)"):
        _drive_leg(tmp_path / "bad_shape", "leg2", sec, loaded_bad["state"], [],
                   planned_steps=3, start_step=1, restart=loaded_bad["statistics"])


def test_kill_between_two_entries_into_one_region(tmp_path):
    sec = _stays_section(first_entries=True, per_particle=True, log=True)
    init = make_state(np.array([X]), np.array([LAT]))
    init = init.replace(release_step=np.array([0], dtype=np.int32))
    full_track = [
        ([A1], [LAT], [ALIVE]),
        ([X], [LAT], [ALIVE]),
        ([A1], [LAT], [ALIVE]),
        ([X], [LAT], [ALIVE]),
    ]
    uncut_store, _, _, _ = _drive_leg(
        tmp_path, "uncut", sec, init, full_track, planned_steps=4, start_step=0)
    leg1_store, _, cur1, p1 = _drive_leg(
        tmp_path, "leg1", sec, init, full_track[:2], planned_steps=4, start_step=0)
    rpath = tmp_path / "r1.nc"
    write_restart_file(str(rpath), cur1, step_i=1, file_idx=0,
                       release_step=cur1.release_step, statistics=p1)
    loaded = load_restart(str(rpath))
    leg2_store, _, _, _ = _drive_leg(
        tmp_path, "leg2", sec, loaded["state"], full_track[2:], planned_steps=4,
        start_step=2, restart=loaded["statistics"])
    merged_store = tmp_path / "merged.zarr"
    concat_statistics([str(leg1_store), str(leg2_store)], str(merged_store), kind="legs")

    res_u = open_statistics(str(uncut_store))
    res_m = open_statistics(str(merged_store))
    ds_u, ds_m = res_u.items["meander"], res_m.items["meander"]
    assert int(ds_m["entries"][A].sum()) == 2
    assert int(ds_m["first_entries"][A].sum()) == 1
    assert int(ds_m["stays"][A, LEFT, 1]) == 2
    for v in ds_u.data_vars:
        np.testing.assert_array_equal(ds_m[v].values, ds_u[v].values)
    tbl_u, tbl_m = res_u.table("meander"), res_m.table("meander")
    assert _table_row(tbl_m, 0, A) == {
        "first_entry_n": 1, "first_source": WEST,
        "first_exit_n": 2, "first_cause": LEFT,
        "last_entry_n": 3, "last_exit_n": 4,
        "steps_inside": 2, "entries": 2, "inside": 0,
    }
    for v in tbl_u.data_vars:
        np.testing.assert_array_equal(tbl_m[v].values, tbl_u[v].values)
    assert _row_tuples(_all_rows(res_m)) == _row_tuples(_all_rows(res_u))


def test_release_entry_is_counted_once_across_a_leg_cut(tmp_path):
    sec = _stays_section(first_entries=True, per_particle=True, log=True)

    # (a) Pulse released inside A at step 4, cut before step 4 (leg 1: 0..3, leg 2: 4..6)
    init_a = make_state(np.array([A1]), np.array([LAT]))
    init_a = init_a.replace(
        release_step=np.array([4], dtype=np.int32),
        status=np.array([NOT_RELEASED], dtype=init_a.status.dtype),
    )
    track_a = (
        [([A1], [LAT], [NOT_RELEASED])] * 4
        + [([A2], [LAT], [ALIVE]), ([B1], [LAT], [ALIVE]), ([O], [LAT], [ALIVE])]
    )
    sub_a = tmp_path / "case_a"
    sub_a.mkdir()
    uncut_a, _, _, _ = _drive_leg(sub_a, "uncut", sec, init_a, track_a, planned_steps=7)
    leg1_a, _, cur1_a, p1_a = _drive_leg(sub_a, "leg1", sec, init_a, track_a[:4], planned_steps=7)
    rp_a = sub_a / "r1.nc"
    write_restart_file(str(rp_a), cur1_a, step_i=3, file_idx=0,
                       release_step=cur1_a.release_step, statistics=p1_a)
    ld_a = load_restart(str(rp_a))
    leg2_a, _, _, _ = _drive_leg(sub_a, "leg2", sec, ld_a["state"], track_a[4:],
                                 planned_steps=7, start_step=4, restart=ld_a["statistics"])
    merged_a = sub_a / "merged.zarr"
    concat_statistics([str(leg1_a), str(leg2_a)], str(merged_a), kind="legs")

    assert _all_rows(open_statistics(str(leg1_a))) == {}
    assert _row_tuples(_all_rows(open_statistics(str(leg2_a))), step=4) == [
        (4, 0.0, 0, ENTRY, A, RELEASED_INSIDE),
    ]
    res_ua, res_ma = open_statistics(str(uncut_a)), open_statistics(str(merged_a))
    assert int(res_ma.items["meander"]["entries"][A, RELEASED_INSIDE]) == 1
    assert int(res_ma.items["meander"]["stays"][A, LEFT, 2]) == 1
    for v in res_ua.items["meander"].data_vars:
        np.testing.assert_array_equal(
            res_ma.items["meander"][v].values, res_ua.items["meander"][v].values)
    for v in res_ua.table("meander").data_vars:
        np.testing.assert_array_equal(
            res_ma.table("meander")[v].values, res_ua.table("meander")[v].values)

    # (b) Released inside A at step 3 = last step of leg 1; stay ends at step 5 in leg 2 (n=6, dur=3)
    init_b = make_state(np.array([A1]), np.array([LAT]))
    init_b = init_b.replace(
        release_step=np.array([3], dtype=np.int32),
        status=np.array([NOT_RELEASED], dtype=init_b.status.dtype),
    )
    track_b = (
        [([A1], [LAT], [NOT_RELEASED])] * 3
        + [([A2], [LAT], [ALIVE]), ([A2], [LAT], [ALIVE]), ([B1], [LAT], [ALIVE])]
    )
    sub_b = tmp_path / "case_b"
    sub_b.mkdir()
    uncut_b, _, _, _ = _drive_leg(sub_b, "uncut", sec, init_b, track_b, planned_steps=6)
    leg1_b, _, cur1_b, p1_b = _drive_leg(sub_b, "leg1", sec, init_b, track_b[:4], planned_steps=6)
    rp_b = sub_b / "r1.nc"
    write_restart_file(str(rp_b), cur1_b, step_i=3, file_idx=0,
                       release_step=cur1_b.release_step, statistics=p1_b)
    ld_b = load_restart(str(rp_b))
    leg2_b, _, _, _ = _drive_leg(sub_b, "leg2", sec, ld_b["state"], track_b[4:],
                                 planned_steps=6, start_step=4, restart=ld_b["statistics"])
    merged_b = sub_b / "merged.zarr"
    concat_statistics([str(leg1_b), str(leg2_b)], str(merged_b), kind="legs")

    assert _row_tuples(_all_rows(open_statistics(str(leg1_b)))) == [
        (3, 0.0, 0, ENTRY, A, RELEASED_INSIDE),
    ]
    assert _row_tuples(_all_rows(open_statistics(str(leg2_b)))) == [
        (5, 1.0, 0, EXIT, A, LEFT),
        (5, 1.0, 1, ENTRY, B, NONE_SRC),
    ]
    res_ub, res_mb = open_statistics(str(uncut_b)), open_statistics(str(merged_b))
    assert int(res_mb.items["meander"]["entries"][A, RELEASED_INSIDE]) == 1
    assert int(res_mb.items["meander"]["stays"][A, LEFT, 3]) == 1
    for v in res_ub.items["meander"].data_vars:
        np.testing.assert_array_equal(
            res_mb.items["meander"][v].values, res_ub.items["meander"][v].values)
    for v in res_ub.table("meander").data_vars:
        np.testing.assert_array_equal(
            res_mb.table("meander")[v].values, res_ub.table("meander")[v].values)


def test_open_stay_table_after_a_resume_and_after_an_empty_leg(tmp_path):
    sec = _stays_section(first_entries=True, per_particle=True, log=False)
    init = make_state(np.array([X, A1]), np.array([LAT, LAT]))
    init = init.replace(release_step=np.array([0, 0], dtype=np.int32))
    leg1_store, _, cur1, p1 = _drive_leg(
        tmp_path, "leg1", sec, init,
        [([A1, B1], [LAT, LAT], [ALIVE, ALIVE]), ([A2, B1], [LAT, LAT], [ALIVE, ALIVE])],
        planned_steps=4, start_step=0)
    rpath = tmp_path / "r1.nc"
    write_restart_file(str(rpath), cur1, step_i=1, file_idx=0,
                       release_step=cur1.release_step, statistics=p1)
    loaded = load_restart(str(rpath))
    leg2_store, _, _, _ = _drive_leg(
        tmp_path, "leg2", sec, loaded["state"], [], planned_steps=4, start_step=2,
        restart=loaded["statistics"])

    tbl1 = open_statistics(str(leg1_store)).table("meander")
    tbl2 = open_statistics(str(leg2_store)).table("meander")
    for col in ("open_region", "open_entry_n", "open_source",
                "first_entry_n", "first_source", "first_exit_n", "first_cause",
                "last_entry_n", "last_exit_n", "steps_inside", "entries", "inside"):
        np.testing.assert_array_equal(tbl2[col].values, tbl1[col].values)
    assert _open_stay_row(tbl2, 0, 0) == {"open_region": A, "open_entry_n": 1, "open_source": WEST}
    assert _open_stay_row(tbl2, 1, 0) == {
        "open_region": B, "open_entry_n": 1, "open_source": NONE_SRC,
    }


def test_open_stays_in_the_dataset(tmp_path):
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {
            "sectors": {"grid": "g", "boxes": {"A": [4.0, 5.0, 3.0, 7.0],
                                               "B": [5.0, 6.0, 3.0, 7.0]}},
            "gates": {"grid": "g", "boxes": {"west": [3.5, 4.0, 3.0, 7.0],
                                             "east": [6.0, 6.5, 3.0, 7.0]}},
        },
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "gates"}},
        "items": [
            {"name": "plain", "type": "regions", "labels": "sectors", "source_labels": "gates"},
            {"name": "by_coh", "type": "regions", "labels": "sectors", "source_labels": "gates",
             "by": ["cohort"]},
        ],
    }
    # P0 (west -> cohort 0) ends in A; P1 (east -> cohort 1, last cohort) ends in A;
    # P2 (outside gates -> cohort -1) ends in A; P3 (west -> cohort 0) ends in B;
    # P4 (west -> cohort 0) ends outside O.
    lons0 = [3.75, 6.25, 4.25, 3.75, 3.75]
    lats0 = [LAT] * 5
    store = tmp_path / "open_stays.zarr"
    stats, init = synth.hand_set(
        tmp_path, sec, lons0, lats0, [0] * 5, n_steps=1, output_path=str(store))
    drive(stats, init, [([A1, A2, A2, B1, O], lats0, [ALIVE] * 5)])
    stats.commit(0)

    res = open_statistics(str(store))
    ds_plain = res.items["plain"]
    ds_coh = res.items["by_coh"]
    assert ds_plain["open_stays"].dims == ("region",)
    assert ds_plain["open_stays"].dtype == np.int64
    assert ds_plain["open_stays"].values.tolist() == [3, 1]

    assert ds_coh["open_stays"].dims == ("region", "cohort")
    assert ds_coh["open_stays"].dtype == np.int64
    # Cohort 0 has P0 (A) and P3 (B); cohort 1 (the last cohort) has ONLY P1 (A), not P2 (-1).
    assert ds_coh["open_stays"].values.tolist() == [[1, 1], [1, 0]]


def test_many_regions_without_the_table(tmp_path):
    # 64 regions (1 layer x 64 labels) on an 8 x 8 grid over [3, 7) x [3, 7)
    lon_c = np.arange(3.25, 7.0, 0.5, dtype=np.float64)
    lat_c = np.arange(3.25, 7.0, 0.5, dtype=np.float64)
    arr = np.arange(64, dtype=np.int32).reshape(8, 8)
    lpath = tmp_path / "grid64.nc"
    xr.Dataset(
        {"reg": (("lat", "lon"), arr)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(lpath)
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"r64": {"grid": "g", "file": str(lpath), "var": "reg"}},
        "items": [{
            "name": "meander", "type": "regions", "labels": "r64",
            "per_particle": False, "first_entries": True,
        }],
    }
    store = tmp_path / "r64.zarr"
    # P0 visits regions 0 (byte 0 bit 0), 7 (byte 0 bit 7), 8 (byte 1 bit 0), 63 (byte 7 bit 7),
    # then re-enters 0 and 63.
    # Cell (row j, col i) has region = j * 8 + i -> lon_c[i], lat_c[j].
    pts = [(lon_c[0], lat_c[0]), (lon_c[7], lat_c[0]), (lon_c[0], lat_c[1]),
           (lon_c[7], lat_c[7]), (lon_c[0], lat_c[0]), (lon_c[7], lat_c[7])]
    n_p = 5
    stats, init = synth.hand_set(
        tmp_path, sec, [2.5] * n_p, [2.5] * n_p, [0] * n_p, n_steps=len(pts),
        output_path=str(store))
    item = stats.item("meander")
    assert item.state_bytes(n_p) == 16 * n_p + 8 * n_p

    track = [
        ([x] + [2.5] * (n_p - 1), [y] + [2.5] * (n_p - 1), [ALIVE] * n_p)
        for x, y in pts
    ]
    drive(stats, init, track)
    stats.commit(len(pts) - 1)

    state = item.state_out()
    assert set(state) == {"open_region", "open_entry_n", "open_source", "visited"}
    assert state["visited"].dims == ("particle", "region_byte")
    assert state["visited"].data.shape == (n_p, 8)
    assert state["visited"].data.dtype == np.uint8
    assert int(state["visited"].data[0, 0]) == (1 << 0) | (1 << 7)
    assert int(state["visited"].data[0, 1]) == (1 << 0)
    assert int(state["visited"].data[0, 7]) == (1 << 7)
    assert set(item.write_open_state()) == {"open_region", "open_entry_n", "open_source"}

    ds = open_statistics(str(store)).items["meander"]
    visited_regs = {0, 7, 8, 63}
    for reg in range(64):
        assert int(ds["first_entries"][reg].sum()) == (1 if reg in visited_regs else 0)
    assert int(ds["entries"][0].sum()) == 2
    assert int(ds["entries"][63].sum()) == 2
    assert int(ds["entries"].sum()) == 6


def test_weighted_first_entries_and_stays(tmp_path):
    sec = _stays_section(
        by=["age"], age_bins="a1h", weighted=True, first_entries=True,
        per_particle=False, log=False,
    )
    sec["age_bins"]["a1h"] = {"every_days": 1.0 / 24.0, "max_days": 3.0 / 24.0}
    sec["weights"] = {"quantum": 1e-3, "units": "m3"}
    store = tmp_path / "w_stays.zarr"
    from kelp.statistics.config import parse_statistics
    cfg = parse_statistics(sec, tmp_path)
    pw = resolve_weights(cfg.weights, np.array([0.25, 1.5, 0.5]), n_particles=3)
    # P0 (q=250): X | A1, X, A1 (first entry at age 1h -> bin 1; exit at age 2h -> stays[A, left, 1, age=2])
    # P1 (q=1500): X | A1, A2, O (first entry at age 1h -> bin 1; exit at age 3h -> stays_outside)
    # P2 (q=500): X | X, X, A1 (first entry at age 3h -> first_entries_outside)
    stats, init = synth.hand_set(
        tmp_path, sec, [X, X, X], [LAT, LAT, LAT], [0, 0, 0], n_steps=3,
        output_path=str(store), particle_weights=pw)
    drive(stats, init, [
        ([A1, A1, X], [LAT, LAT, LAT], [ALIVE, ALIVE, ALIVE]),
        ([X, A2, X], [LAT, LAT, LAT], [ALIVE, ALIVE, ALIVE]),
        ([A1, O, A1], [LAT, LAT, LAT], [ALIVE, ALIVE, ALIVE]),
    ])
    stats.commit(2)
    gen = read_generation(str(store), complete_generations(str(store))[-1])["dense"]["meander"]
    assert int(gen["first_entries_weight"][0][A, WEST, 1]) == 1750
    assert int(gen["first_entries_outside_weight"][0][A]) == 500
    assert int(gen["stays_weight"][0][A, LEFT, 1, 2]) == 250
    assert int(gen["stays_outside_weight"][0][A]) == 1500
    ds = open_statistics(str(store)).items["meander"]
    assert float(ds["first_entries_weight"][A, WEST, 1]) == pytest.approx(1.75)
    assert float(ds["first_entries_outside_weight"][A]) == pytest.approx(0.5)
    assert float(ds["stays_weight"][A, LEFT, 1, 2]) == pytest.approx(0.25)
    assert float(ds["stays_outside_weight"][A]) == pytest.approx(1.5)
    for wname in ("first_entries_weight", "first_entries_outside_weight",
                  "stays_weight", "stays_outside_weight"):
        assert ds[wname].attrs["units"] == "m3"


def test_headroom_first_entries_and_stays(tmp_path):
    case = synth.case_2d(n_time=4, calendar="proleptic_gregorian")
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1,
                       units="seconds since 2001-01-31 00:00:00",
                       calendar="proleptic_gregorian")
    sec = _stays_section(by=["window"], window="d", first_entries=True, log=False)
    sec["windows"] = {"d": {"every": "1D"}}
    item = synth.stats_for(sec, case, tmp_path, n_particles=1,
                           planned_steps=4, numerics=num).item("meander")
    accs = item.accumulators_for(1, clock, 2 ** 23, {})
    assert {a.name: a.step_bound for a in accs} == {
        "entries": 25, "exits": 25, "entries_outside": None, "exits_outside": None,
        "first_entries": 1, "first_entries_outside": 1,
        "stays": 25, "stays_outside": None,
    }


# ---------------------------------------------------------------------------
# Memory estimate, cap refusal, summary lines and kelp info
# ---------------------------------------------------------------------------

def test_regions_memory_parts(tmp_path):
    """Per-particle state, checkpoint copy, pre-step scratch and row buffer for ``regions``."""
    from kelp.statistics.config import format_bytes
    from kelp.statistics.store import EVENT_FLUSH_ROWS

    p = 1000
    sec = REGIONS_SECTION(first_entries=True, per_particle=True, log=True)
    case = synth.case_2d(n_time=6)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(sec, case, tmp_path, n_particles=p, planned_steps=4, numerics=num)
    item = stats.item("meander")

    # 1 layer, 2 regions (A, B), 1 source layer: state 16*P*1 + P*ceil(2/8) + 50*P*2
    want_state = 16 * p + p * 1 + 50 * p * 2
    assert want_state == 16000 + 1000 + 100000
    assert item.state_bytes(p) == want_state
    # Pre-step scratch: 4 * P * (L + L_source + 2) = 4 * 1000 * 4 = 16000
    want_scratch_item = 4 * p * (1 + 1 + 2)
    assert item.scratch_bytes(p) == want_scratch_item

    init = make_state(np.full(p, 4.25), np.full(p, LAT))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=6, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                    direction=1, start_step_i=0, n_steps=4, particle_offset=0, realization_id=0)
    mem = dict(stats.memory)
    dense_bytes = sum(v for k, v in stats.memory if k.startswith("meander."))
    assert mem["particle state"] == want_state + 8 * p
    assert mem["checkpoint copies"] == want_state + 8 * p + dense_bytes
    assert mem["scratch"] == p * (8 + 4 * 0) + want_scratch_item
    assert mem["event buffers"] == EVENT_FLUSH_ROWS * 63

    slines = [ln for ln in stats.summary_lines() if "meander (regions," in ln]
    assert len(slines) == 1
    assert f"8 bins, {format_bytes(dense_bytes)}" in slines[0], slines[0]

    # Multi-layer regions (L = 2, L_source = 1): scratch = 4 * P * (2 + 1 + 2)
    lfile = _write_two_layer_labels(tmp_path / "two_layers.nc")
    sec2 = REGIONS_SECTION(first_entries=False, per_particle=False, log=False)
    sec2["labels"]["sectors"] = {"grid": "g", "file": lfile, "var": "reg"}
    stats2 = synth.stats_for(sec2, case, tmp_path / "l2", n_particles=p, planned_steps=4,
                             numerics=num)
    assert stats2.item("meander").scratch_bytes(p) == 4 * p * (2 + 1 + 2)


def test_many_regions_are_refused_by_the_cap(tmp_path):
    """1000 regions x 5e6 particles with ``per_particle: true`` is refused by
    ``statistics.max_memory_gb`` before any output and the message names the item."""
    lon = np.linspace(3.0, 7.0, 41)
    lat = np.linspace(3.0, 7.0, 26)
    nlon, nlat = lon.size - 1, lat.size - 1
    assert nlon * nlat == 1000
    lab_data = np.arange(1000, dtype=np.int32).reshape(nlat, nlon)
    lpath = tmp_path / "many_regions.nc"
    xr.Dataset(
        {"reg": (("lat", "lon"), lab_data)},
        coords={"lon": 0.5 * (lon[:-1] + lon[1:]), "lat": 0.5 * (lat[:-1] + lat[1:])},
    ).to_netcdf(lpath)

    sec = {
        "max_memory_gb": 8.0,
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.1], "lat": [3.0, 7.0, 0.16]}}},
        "labels": {
            "many": {"grid": "g", "file": str(lpath), "var": "reg"},
            "gates": {"grid": "g", "boxes": {"west": [3.0, 4.0, 3.0, 7.0]}},
        },
        "items": [{
            "name": "meander", "type": "regions",
            "labels": "many", "source_labels": "gates",
            "per_particle": True, "first_entries": True,
        }],
    }
    p = 5_000_000
    case = synth.case_2d(n_time=4)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "cap_refused.zarr"
    stats = synth.stats_for(sec, case, tmp_path, n_particles=p, planned_steps=2,
                            numerics=num, output_path=str(store), particle_offset=1)
    assert stats.item("meander").state_bytes(p) == 16 * p + 125 * p + 50 * 1000 * p
    init = make_state(np.full(p, 4.5, dtype=np.float64), np.full(p, 4.5, dtype=np.float64))
    with pytest.raises(ValueError) as exc_info:
        stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                        n_time_total=4, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                        direction=1, start_step_i=0, n_steps=2, particle_offset=1,
                        realization_id=0)
    msg = str(exc_info.value)
    assert msg.startswith("statistics.max_memory_gb:"), msg
    assert "meander" in msg, msg
    assert f"meander {stats.item('meander').state_bytes(p)} B" in msg, msg
    assert not store.exists()


def test_kelp_info_with_source_labels_from_a_file(tmp_path):
    """Box regions with file-backed ``source_labels`` print ``bins: known at run start``."""
    lon = np.arange(3.25, 7.0, 0.5)
    lat = np.arange(3.25, 7.0, 0.5)
    gpath = tmp_path / "gates_file.nc"
    xr.Dataset(
        {"gate": (("lat", "lon"), np.zeros((lat.size, lon.size), dtype=np.int32))},
        coords={"lon": lon, "lat": lat},
    ).to_netcdf(gpath)

    sec = REGIONS_SECTION(source_labels="gates_file", first_entries=True, per_particle=False)
    sec["labels"]["gates_file"] = {"grid": "g", "file": str(gpath), "var": "gate"}
    cfg = synth.case_2d_config(tmp_path / "src_file", n_particles=2, n_steps=4, statistics=sec)
    lines = info_lines(cfg, None)
    (rline,) = [ln for ln in lines if "item meander (regions," in ln]
    assert "bins: known at run start (the label values are not read by kelp info)" in rline, rline
    assert "sources" not in rline, rline
    assert "state 16 B per particle and layer + 1 B per 8 regions (needs the particle count)" in rline

    # File-backed region labels with box source_labels -> same refusal of fabricated counts
    sec_reg = REGIONS_SECTION(first_entries=True, per_particle=True, log=True)
    sec_reg["labels"]["sectors"] = {"grid": "g", "file": str(gpath), "var": "gate"}
    cfg_reg = synth.case_2d_config(tmp_path / "reg_file", n_particles=2, n_steps=4,
                                   statistics=sec_reg)
    lines_reg = info_lines(cfg_reg, None)
    (rline_reg,) = [ln for ln in lines_reg if "item meander (regions," in ln]
    assert "bins: known at run start (the label values are not read by kelp info)" in rline_reg
    assert "regions x " not in rline_reg, rline_reg
    assert "rows 63 B + 8 per property" in rline_reg, rline_reg


def test_kelp_info_regions_line(tmp_path):
    """Exact ``kelp info`` line form for a ``regions`` item."""
    from kelp.statistics.config import format_bytes

    sec = REGIONS_SECTION(by=["cohort", "age"], age_bins="a1", first_entries=True,
                          per_particle=True, log=True)
    sec["age_bins"] = {"a1": {"every_days": 1.0 / 24.0, "max_days": 2.0 / 24.0}}
    sec["cohorts"] = {"by": ["release_time"]}
    cfg = synth.case_2d_config(tmp_path / "full", n_particles=2, n_steps=4, statistics=sec)
    lines = info_lines(cfg, None)
    (rline,) = [ln for ln in lines if "item meander (regions," in ln]
    # 2 regions x 4 sources x 1 cohort x 2 ages = 16 bins
    # entries (16), exits (2*3*1*2=12), first_entries (16), 3 outsides (2 each = 6) -> 50 * 8 = 400 B
    want_bytes = (16 + 12 + 16 + 6) * 8
    assert rline == (
        f"    item meander (regions, by [cohort, age]): 2 regions x 4 sources, "
        f"16 bins ({format_bytes(want_bytes)}), "
        "state 16 B per particle and layer + 1 B per 8 regions "
        "+ 50 B per particle and region (needs the particle count), "
        "rows 63 B + 8 per property"
    ), rline

    # Minimal options: no first_entries, no per_particle, no log
    sec_min = REGIONS_SECTION(first_entries=False, per_particle=False, log=False)
    cfg_min = synth.case_2d_config(tmp_path / "min", n_particles=2, n_steps=4, statistics=sec_min)
    (rline_min,) = [ln for ln in info_lines(cfg_min, None) if "item meander (regions," in ln]
    assert "1 B per 8 regions" not in rline_min
    assert "50 B per particle and region" not in rline_min
    assert "rows 63 B" not in rline_min
    assert "state 16 B per particle and layer (needs the particle count)" in rline_min

