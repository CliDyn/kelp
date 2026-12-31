"""What ``kelp run`` and ``kelp info`` say about the seeds before a run and about the
particles at its end, and about keys of the configuration nothing reads.

All runs are small synthetic FESOM2 runs (``tests/_shelf_case``).
"""
from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import seedcheck
from kelp.core.config import AppConfig, load_config, unknown_keys
from kelp.core.geometry import METERS_PER_DEG_LAT as MPD
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S, StatusReason as R, describe_statuses
from kelp.statistics import FlowSampler
from tests._info_refusal import refusal
from tests import _shelf_case as shelf
from tests._bed_case import stair
from tests._shelf_case import kelp, line

SINK = {"buoyancy": {"w_sink": {"source": "constant", "value": 0.005},
                     "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}}
IN = (0.5, 60.2)


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return shelf.build(tmp_path_factory.mktemp("flat"))


@pytest.fixture(scope="module")
def sloping(tmp_path_factory):
    return shelf.build(tmp_path_factory.mktemp("slope"), depth=shelf.shelf_depth)


def _about(warned, word):
    return [w for w in warned if word in w]


# ---------------------------------------------------------------------------
# negative depths
# ---------------------------------------------------------------------------

def test_negative_depths_are_refused_before_any_output(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 5.0], [*IN, -20.0], [*IN, -30.0]])
    with refusal(ValueError) as exc:
        kelp("run", cfg)
    text = str(exc.value)
    assert "2 of 3 release depths are negative, the first in row 2 (-20 m)" in text
    assert "without the minus sign" in text and "positive downward" in text
    assert not (tmp_path / "tracks.nc").exists()
    info = kelp("info", cfg)
    assert info.code == 1
    assert info.err.strip() == f"error: {text}"


@pytest.mark.parametrize("three_d, depth", [(True, -1.0e-7), (False, -20.0)])
def test_rounding_and_two_d_runs_pass(flat, tmp_path, three_d, depth):
    cfg = shelf.config(flat, tmp_path, [[*IN, depth]], three_d=three_d, n_steps=2)
    ran = kelp("run", cfg)
    assert ran.code == 0 and not _about(ran.warned, "seeds")
    assert ("the depth column does not choose the layer" in line(ran.out, "Seeds:")) is not three_d
    assert kelp("info", cfg).code == 0


def test_python_entry_refuses_negative_depths(flat, tmp_path):
    from kelp.core.config import ModeConfig
    from kelp.tracking import track_particles
    with pytest.raises(ValueError, match="^z0: 1 of 2 release depths are negative"):
        track_particles(None, None, None, [0.5, 0.6], [60.2, 60.2], [3.0, -3.0],
                        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True))


def test_a_run_begun_with_negative_depths_goes_on(flat, tmp_path, monkeypatch):
    """The first leg of such a run is older than the refusal: here it runs without it."""
    cfg = shelf.config(flat, tmp_path, [[*IN, -20.0]], n_steps=4)
    with monkeypatch.context() as m:
        m.setattr(seedcheck, "negative_depth_text", lambda z: None)
        assert kelp("run", cfg, "--resume", "--stop-every", "1").code == 75
    info = kelp("info", cfg, "--resume")
    assert info.code == 0 and "goes on from its checkpoint" in line(info.out, "Seeds:")
    ran = kelp("run", cfg, "--resume")
    assert ran.code == 0
    assert len(_about(ran.warned, "goes on from its checkpoint")) == 1
    assert kelp("info", cfg).code == 1          # without --resume it would start again


# ---------------------------------------------------------------------------
# the Seeds: line
# ---------------------------------------------------------------------------

def test_seeds_are_counted_against_the_mesh(sloping, tmp_path):
    seeds = [[*IN, 0.0], [*IN, 20.0], [*IN, 900.0], [50.0, 60.2, 5.0], [360.5, 60.2, 60.0]]
    cfg = shelf.config(sloping, tmp_path, seeds, n_steps=2)
    want = ("Seeds: 5, of them 1 outside the mesh, 1 below the bed, 1 at the surface, "
            "4 under it (5 to 900 m)")
    ran, info = kelp("run", cfg), kelp("info", cfg)
    assert line(ran.out, "Seeds:") == want == line(info.out, "Seeds:")
    out, = _about(ran.warned, "outside the mesh")
    assert "1 of 5 seeds" in out and "row 4 (lon 50, lat 60.2)" in out
    bed, = _about(ran.warned, "below the bed")
    assert "1 of 5 seeds" in bed and "by up to 840 m, the first in row 3 (900 m)" in bed
    assert info.err.splitlines() == [f"warning: {out}", f"warning: {bed}"]
    with xr.open_dataset(tmp_path / "tracks.nc") as ds:       # what the line says is what happens
        assert ds["status"].values[3, 0] == S.OUTSIDE
        assert ds["z"].values[2, 0] == np.nextafter(60.0, 0.0)


def test_clean_seeds_give_no_warning(sloping, tmp_path):
    cfg = shelf.config(sloping, tmp_path, [[*IN, 0.0], [*IN, 60.0]], n_steps=2)
    ran = kelp("run", cfg)
    assert not _about(ran.warned, "seeds") and "0 outside the mesh, 0 below the bed" in ran.out
    assert kelp("info", cfg).err == ""


def test_pulses_multiply_the_seeds(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0], [*IN, 10.0]], n_steps=4,
                       time={"n_pulses": 3, "pulse_interval": 3600.0})
    assert line(kelp("run", cfg).out, "Seeds:").startswith("Seeds: 2 x 3 pulses = 6 particles, of")


def test_info_does_not_search_for_very_many_seeds(flat, tmp_path, monkeypatch):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0], [50.0, 60.2, 10.0]])
    monkeypatch.setattr(seedcheck, "INFO_MAX_SEEDS", 1)
    info = kelp("info", cfg)
    assert info.code == 0 and info.err == ""
    assert "Seeds: 2 (not compared with the mesh: more than 1 seeds" in line(info.out, "Seeds:")


def test_the_run_searches_the_nearest_nodes_of_the_seeds_once(flat, tmp_path, monkeypatch):
    """The anchors of the check are the start anchors of the run."""
    from kelp import tracking
    calls = []
    real = tracking.find_nearest_nodes
    monkeypatch.setattr(tracking, "find_nearest_nodes",
                        lambda *a: calls.append(1) or real(*a))
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=2)
    kelp("run", cfg)
    assert calls == []


def test_a_seed_below_the_bed_of_its_element_is_counted():
    """The point lies in a 20 m element; its nearest node, on the edge to the next, is 40 m deep."""
    mesh = stair([40.0, 20.0], layout="node").mesh
    lon, lat, z = np.array([0.11]), np.array([0.03]), np.array([30.0])
    check = seedcheck.check_seeds(mesh, lon, lat, z, three_d=True)
    assert mesh.depth[check.nearest[0]] == 40.0
    assert (check.below, check.first_below) == (1, 0), "not below the bed of its element"
    assert check.excess_m == pytest.approx(10.0, abs=1e-9)


def test_a_seed_on_an_edge_at_the_deeper_bed_is_not():
    """The element found at the edge is the shallow one; the deeper bed of the two counts."""
    mesh = stair([20.0, 40.0], layout="node").mesh
    lon, lat = np.array([0.1]), np.array([0.05])
    elem, _ = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))
    assert mesh.metadata["elem_bed"][elem[0]] == 20.0
    check = seedcheck.check_seeds(mesh, lon, lat, np.array([40.0]), three_d=True)
    assert check.below == 0, "the bed of the element found, not the deeper one at the edge"
    check = seedcheck.check_seeds(mesh, lon, lat, np.array([41.0]), three_d=True)
    assert check.below == 1 and check.excess_m == pytest.approx(1.0, abs=1e-9)


def test_a_seed_written_at_bed_depth_is_not_moved(tmp_path):
    """``FlowSampler.bed_depth`` in a 20 m element beside a 40 m node: the run takes the seed at
    that depth, and it moves with the current of the water."""
    case = shelf.build(tmp_path, depth=lambda lon, lat: np.where(lon < 1.0, 40.0, 20.0),
                       at_centres=True)
    lon, lat = 1.02, 60.23
    cfg = shelf.config(case, tmp_path, [[lon, lat, 0.0]], dt=1800.0,
                       time={"start_date": "2010-01-02T00:00:00", "start_time_idx": None, "n_steps": 1})
    with FlowSampler(cfg) as sampler:
        bed = float(sampler.bed_depth(lon, lat)[0])
    np.savetxt(tmp_path / "seeds.dat", [[lon, lat, bed]], fmt="%.17g")
    ran = kelp("run", cfg)
    assert ran.code == 0, ran.err
    assert "0 below the bed" in line(ran.out, "Seeds:")
    with xr.open_dataset(tmp_path / "tracks.nc") as ds:
        z, x = ds["z"].values[0], ds["lon"].values[0]
        start = ds["release_lon"].values[0]
    np.testing.assert_array_equal(z, z.dtype.type(bed))          # after the one step
    moved = 0.1 * 1800.0 / (MPD * np.cos(np.radians(lat)))
    assert x[0] - start == pytest.approx(moved, rel=1e-3), "not the current of the water"
    assert bed == np.nextafter(20.0, 0.0), "not the bed of the element"


def test_sigma_bed_is_the_still_water_depth(sloping):
    """On a sigma mesh the sea surface may stand higher than the still water: no warning."""
    from kelp.readers import get_reader
    mesh = get_reader("fesom2").load_mesh(load_config(str(
        shelf.config(sloping, sloping.mesh.parent / "cfg", [[*IN, 0.0]]))).mesh)
    mesh = dataclasses.replace(mesh, vertical_coord="sigma", sigma=np.linspace(1.0, 0.0, 5))
    lon, lat, z = np.array([0.5, 0.5]), np.array([60.2, 60.2]), np.array([59.0, 61.0])
    check = seedcheck.check_seeds(mesh, lon, lat, z, three_d=True)
    assert (check.below, check.first_below) == (1, 1)
    assert "1 deeper than the still-water depth" in seedcheck.seeds_line(check)
    assert seedcheck.seed_warnings(check, lon, lat, z) == []


def test_nemo_cells_without_water():
    """NEMO C-grid: a seed on land ends as outside, one below the floor of its cell never moves."""
    from tests.test_nemo_cgrid3d import DZ, NX, NY, _box, _elem
    nlev = np.full((NY, NX), 2)
    nlev[3, 3] = 0
    mesh = _box(nlev)[0]
    at = [_elem(mesh, 2, 5), _elem(mesh, 2, 5), _elem(mesh, 3, 3)]        # water, water, land
    lon, lat = mesh.elem_center_lon[at], mesh.elem_center_lat[at]
    z = np.array([1.5 * DZ, 2.5 * DZ, 0.0])
    check = seedcheck.check_seeds(mesh, lon, lat, z, three_d=True)
    assert (check.outside, check.below, check.first_below) == (0, 2, 1)
    text, = seedcheck.seed_warnings(check, lon, lat, z)
    assert "2 of 3 seeds lie on land or below the floor" in text
    assert "Those on land end as outside in their first step" in text and "never move" in text
    flat2d = seedcheck.check_seeds(mesh, lon, lat, 0.0 * z, three_d=False)
    assert (flat2d.below, flat2d.first_below) == (1, 2)
    assert seedcheck.seeds_line(flat2d).endswith("3, of them 0 outside the mesh, 1 on land")
    text, = seedcheck.seed_warnings(flat2d, lon, lat, 0.0 * z)
    assert "1 of 3 seeds lie on land, the first in row 3 (lon " in text
    assert "end as outside in their first step" in text
    assert "floor" not in text and "depth" not in text and " m)" not in text


# ---------------------------------------------------------------------------
# the particles at the end
# ---------------------------------------------------------------------------

def test_describe_statuses_names_the_reasons():
    st = np.array([S.ALIVE] * 3 + [S.SETTLED] * 2 + [S.RETIRED] * 2 + [S.OUTSIDE] + [S.SURFACED] * 3)
    why = np.array([0, 0, 0, R.BOTTOM_HIT, R.BOTTOM_HIT, R.ICE_ABSENT, R.ICE_ABSENT, 0,
                    R.SURFACE_HIT, 0, R.FROZEN_IN], dtype=np.int8)
    assert describe_statuses(st) == "alive 3, outside 1, surfaced 3, settled 2, retired 2"
    assert describe_statuses(st, why) == (
        "alive 3, outside 1, surfaced 2, surfaced (frozen_in) 1, settled 2, retired (ice_absent) 2")
    assert describe_statuses(np.array([S.OUTSIDE])) == "alive 0, outside 1"


def test_end_line_and_what_outside_holds(sloping, tmp_path):
    """Two grains settle on the shelf, a drifter leaves through the eastern edge, one floats."""
    seeds = [[0.5, 60.2, 50.0], [0.6, 60.2, 50.0], [1.98, 60.17, 0.0], [0.5, 60.2, 0.0]]
    law = {"buoyancy": {**SINK["buoyancy"], "w_sink": {"source": "seed_column", "column": 7}}}
    rows = [[*s, 0, 1, 0, w] for s, w in zip(seeds, (0.005, 0.005, 0.0, 0.0))]
    cfg = shelf.config(sloping, tmp_path, rows, n_steps=6, modules=law)
    out = kelp("run", cfg).out
    assert line(out, "Particles at end:") == (
        "Particles at end: alive 1, outside (beyond the grid or no data there) 1, settled 2")
    assert "outside also holds the particles that reached the coast" in out
    assert "a speed interpolated between cells is not parallel to the shore" in out
    beach = shelf.config(sloping, tmp_path / "b", rows, n_steps=6, modules=law,
                         numerics={"beaching": {"enabled": True, "criteria": ["coastal_element",
                                                                "on_failure"]}})
    out = kelp("run", beach).out
    assert "reached the coast" not in out
    assert line(out, "Particles at end:") == "Particles at end: alive 1, beached 1, settled 2"
    deep = shelf.config(sloping, tmp_path / "d", rows, n_steps=6, modules=law,
                        numerics={"beaching": {"enabled": True, "criteria": ["depth"]}})
    out = kelp("run", deep).out                     # left through deep water: outside is the word
    assert "outside" in line(out, "Particles at end:") and "reached the coast" not in out


def test_seeds_outside_the_mesh_did_not_reach_the_coast(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0], [50.0, 60.2, 0.0]], n_steps=2)
    out = kelp("run", cfg).out
    assert line(out, "Particles at end:") == "Particles at end: alive 1, outside 1"
    assert "reached the coast" not in out


def test_end_line_of_legs_and_without_trajectories(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0], [*IN, 390.0]], n_steps=4, modules=SINK,
                       statistics={"output_path": "s.zarr", "trajectories": "none",
                                   "windows": {"d": {"every": "1D"}},
                                   "items": [{"name": "b", "type": "budget", "by": ["window"],
                                              "window": "d"}]})
    first = kelp("run", cfg, "--resume", "--stop-every", "1")
    assert first.code == 75
    assert line(first.out, "Particles at end:").endswith("settled 1 (after step 2 of 4)")
    last = kelp("run", cfg, "--resume")
    assert last.code == 0
    assert line(last.out, "Particles at end:") == "Particles at end: alive 1, settled 1"


def test_realizations_have_their_own_line(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=2,
                       time={"num_runs": 2, "run_interval": 1})
    text = [ln.strip() for ln in kelp("run", cfg).out.splitlines()]
    kept = [ln for ln in text if ln.startswith(("Realization", "Particles at end"))]
    assert [k.split(":")[0] for k in kept] == [
        "Realization 1/2", "Particles at end", "Realization 2/2", "Particles at end"]


@pytest.mark.parametrize("seeds, warns", [
    ([[50.0, 60.2, 0.0], [*IN, 399.0]], True),                 # outside, and on the bed at once
    ([[50.0, 60.2, 0.0], [*IN, 10.0]], False),                 # one goes on
    ([[50.0, 60.2, 0.0, 0.0], [*IN, 10.0, 7200.0]], False),    # one waits for its release
])
def test_nothing_moves_after_the_first_step(flat, tmp_path, seeds, warns):
    cfg = shelf.config(flat, tmp_path, seeds, n_steps=3, modules=SINK)
    found = _about(kelp("run", cfg).warned, "no particle is left moving after the first step")
    assert len(found) == int(warns)
    if warns:
        assert "settled 1" in found[0] and "outside" in found[0]


@pytest.mark.parametrize("resuspension, warns", [("never", True), ("auto", False),
                                                 ("stochastic", False)])
def test_a_stranded_particle_that_can_float_again_is_not_the_end(flat, tmp_path, resuspension,
                                                                 warns):
    """All seeds on the beach in the first step: worth a warning only where stranding is final.
    Mutant: ``resuspension`` not read -> red."""
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=2, numerics={"beaching": {
        "enabled": True, "criteria": ["depth"], "depth_min": 1000.0,
        "resuspension": resuspension,
        **({"t_resuspend": 86400.0} if resuspension == "stochastic" else {})}})
    result = kelp("run", cfg)
    found = _about(result.warned, "no particle is left moving after the first step")
    assert len(found) == int(warns), result.warned
    assert "beached 1" in line(result.out, "Particles at end:")


@pytest.mark.parametrize("landfast", [True, False])
def test_particles_held_by_landfast_ice_are_not_the_end(tmp_path, landfast):
    """All floes stop in landfast ice in the first step and drift on when the ice does: no warning;
    a run on ice that is not there loses all of them for good: a warning.  Mutant: the statuses
    a module returns from not counted -> red."""
    from tests import _ice_strip as strip
    days = [0.0, 0.0, 0.0, 0.2, 0.2, 0.2]
    cfg = strip.pure_case(
        tmp_path, x0=100.0, n_steps=5, dt=strip.DAY, times=strip.daily(6),
        mesh={"x_km": (0.0, 300.0)}, u=strip.by_day(days), conc=0.95 if landfast else 0.05,
        module={"landfast": True, "n_fast": 1, "release_steps": 1, "landfast_gate": "none"}
        if landfast else {"min_ice_free_steps": 1})
    result = kelp("run", cfg)
    found = _about(result.warned, "no particle is left moving after the first step")
    status = strip.Run(tmp_path).status[0]
    if landfast:
        assert status[0] == S.BEACHED and status[-1] == S.ALIVE and found == []
    else:
        assert status[0] == S.RETIRED and len(found) == 1


@pytest.mark.parametrize("output", ["tracks.nc", "tracks.zarr"])
def test_a_settled_particle_has_a_reason_and_no_failure(flat, tmp_path, output):
    """The long name of ``failure_reason``: new in runs with module statuses, else as it was."""
    for name, modules, want in (("sink", SINK, "reason of the particle's status"),
                                ("none", {}, "particle failure reason")):
        cfg = shelf.config(flat, tmp_path / name, [[*IN, 390.0]], n_steps=2, modules=modules,
                           mode={"track_failure_reason": True}, data={"output_path": output})
        assert kelp("run", cfg).code == 0
        opened = xr.open_dataset if output.endswith(".nc") else xr.open_zarr
        with opened(tmp_path / name / output) as ds:
            assert ds["failure_reason"].attrs["long_name"] == want


# ---------------------------------------------------------------------------
# the instants of the run
# ---------------------------------------------------------------------------

BACK = {"mode": {"time_dir": -1.0}}
DAILY = {"dt": 86400.0, "integrator": "euler", "temporal_interp": False}
STOP = "(time.on_exhausted: stop; cycle repeats the records)"
MEAN = "; records at the centres of their windows, half an interval before the stamps (mean)"
#: sections, steps asked for, the ``Run:`` line (8 daily means, stamped at the end of the day),
#: the end of the forcing and the steps made where they do not all fit
SPANS = {
    "all fit": ({}, 6, "2010-01-01 12:00:00 -> 2010-01-01 18:00:00, 6 steps" + MEAN, None),
    "too many": ({}, 200, "2010-01-01 12:00:00 -> 2010-01-08 13:00:00, only 169 of 200 steps: the "
                 f"forcing ends at 2010-01-08 12:00:00 {STOP}{MEAN}",
                 ("ends at 2010-01-08 12:00:00", 169)),
    "backward": ({**BACK, "time": {"start_time_idx": 1}}, 30,
                 "2010-01-02 12:00:00 -> 2010-01-01 11:00:00, only 25 of 30 steps: the forcing "
                 f"begins at 2010-01-01 12:00:00 {STOP}{MEAN}",
                 ("begins at 2010-01-01 12:00:00", 25)),
    "cycle": ({"time": {"on_exhausted": "cycle"}}, 200,
              "2010-01-01 12:00:00 -> 2010-01-09 20:00:00, 200 steps" + MEAN, None),
    "discrete": ({"numerics": DAILY, "data": {"time_averaging": "instant"}}, 10,
                 "2010-01-02 00:00:00 -> 2010-01-10 00:00:00, only 8 of 10 steps: the forcing ends "
                 f"at 2010-01-09 00:00:00 {STOP}; records at their stamps (instant)",
                 ("ends at 2010-01-09 00:00:00", 8)),
    "stamps": ({"data": {"time_averaging": None, "time_stamp": "end", "time_window": "1 d"}}, 6,
               "2010-01-01 12:00:00 -> 2010-01-01 18:00:00, 6 steps; "
               "records at the instants of data.time_stamp and data.time_window", None),
}


@pytest.mark.parametrize("case", SPANS)
def test_the_instants_of_a_run(flat, tmp_path, case):
    """``kelp info`` and ``kelp run`` say what the run can reach; the end says what it did."""
    more, n, want, early = SPANS[case]
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=n, three_d=False, **more)
    info, ran = kelp("info", cfg), kelp("run", cfg)
    assert info.code == ran.code == 0
    assert line(info.out, "Run:") == f"Run: {want}" == line(ran.out, "Run:")
    if early is None:
        assert "Ended early" not in ran.out
        return
    end, done = early
    assert line(ran.out, "Ended early:") == (
        f"Ended early: the forcing {end}; {done} of {n} steps made {STOP}")
    with xr.open_dataset(tmp_path / "tracks.nc") as ds:          # what the line says is what is there
        assert ds.sizes["time"] == done
        assert str(ds.time.values[-1])[:19].replace("T", " ") == want.split(" -> ")[1][:19]


def test_one_record_is_one_step(tmp_path):
    """And, with a record due after the fourth step, no output: a warning and exit code 0."""
    one = shelf.build(tmp_path / "one", n_records=1)
    cfg = shelf.config(one, tmp_path, [[*IN, 0.0]], n_steps=9, numerics={"output_freq": 4})
    info, ran = kelp("info", cfg), kelp("run", cfg)
    want = ("Run: 2010-01-02 00:00:00 -> 2010-01-02 01:00:00, only 1 of 9 steps: the forcing ends at "
            f"2010-01-02 00:00:00 {STOP}; one record, at its stamp (mean)")
    assert line(info.out, "Run:") == want == line(ran.out, "Run:")
    assert ran.code == 0
    text, = _about(ran.warned, "the run wrote no record")
    assert text == (
        "the run wrote no record: the forcing ends at 2010-01-02 00:00:00, after 1 of 9 steps, and "
        "the first record is due after step 4 (numerics.output_freq); start where more of the forcing "
        "lies ahead, or set time.on_exhausted: cycle, which repeats the records (a single one is a "
        "steady flow)")
    cycle = shelf.config(one, tmp_path / "c", [[*IN, 0.0]], n_steps=9, numerics={"output_freq": 4},
                         time={"on_exhausted": "cycle"})
    ran = kelp("run", cycle)
    held = "; the only record is held for the whole run"
    assert line(ran.out, "Run:").endswith(f"9 steps; one record, at its stamp (mean){held}")
    keys = shelf.config(one, tmp_path / "k", [[*IN, 0.0]], n_steps=9, time={"on_exhausted": "cycle"},
                        data={"time_averaging": None, "time_stamp": "centre", "time_window": "1 d"})
    assert line(kelp("info", keys).out, "Run:").endswith(f"data.time_stamp and data.time_window{held}")
    assert "Ended early" not in ran.out
    assert not _about(ran.warned, "wrote no record")


@pytest.mark.parametrize("steps", [2, 3])
def test_fewer_steps_than_the_first_record_needs(flat, tmp_path, steps):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=steps, numerics={"output_freq": 3})
    ran = kelp("run", cfg)
    assert ran.code == 0
    assert _about(ran.warned, "wrote no record") == ([] if steps == 3 else [
        "the run wrote no record: it has 2 steps, and the first record is due after step 3 "
        "(numerics.output_freq)"])


def test_the_steps_may_be_many_and_short(flat, tmp_path):
    many = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=10**19)
    assert "only 169 of 10000000000000000000 steps" in line(kelp("info", many).out, "Run:")
    short = shelf.config(flat, tmp_path / "s", [[*IN, 0.0]], n_steps=1, numerics={"dt": 0.25})
    assert "2010-01-01 12:00:00 -> 2010-01-01 12:00:00.25, 1 steps" in line(kelp("info", short).out, "Run:")


def test_info_takes_the_interpolation_of_the_command_line(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=2,
                       numerics={"temporal_interp": False, "integrator": "euler"})
    assert kelp("info", cfg).code == 1
    info, ran = (kelp(c, cfg, "--temporal-interp") for c in ("info", "run"))
    assert info.code == ran.code == 0 and line(info.out, "Run:") == line(ran.out, "Run:")


def test_realizations_have_their_own_instants(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=60,
                       time={"num_runs": 3, "run_interval": 3})
    out = kelp("info", cfg).out
    assert line(out, "Run 1 of 3:").startswith(
        "Run 1 of 3: 2010-01-01 12:00:00 -> 2010-01-04 00:00:00, 60 steps; ")
    assert line(out, "Run 3 of 3:").startswith(
        "Run 3 of 3: 2010-01-07 12:00:00 -> 2010-01-08 13:00:00, only 25 of 60 steps: ")


def test_a_stop_that_was_asked_for_is_no_early_end(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=200, numerics={"output_freq": 500})
    ran = kelp("run", cfg, "--resume", "--stop-every", "1")
    assert ran.code == 75 and "Ended early" not in ran.out
    assert not _about(ran.warned, "wrote no record")
    last = kelp("run", cfg, "--resume")                          # and the last leg is one
    assert last.code == 0 and "; 169 of 200 steps made" in line(last.out, "Ended early:")


#: sections, the start of the message; what the run refuses about its clock and its seeds
CLOCKS = {
    "start_date": ({"time": {"start_date": "2010-02-01T00:00", "start_time_idx": None}},
                   "start_date '2010-02-01T00:00' is outside the file time range"),
    "start_date of snapshots": (
        {"time": {"start_date": "2010-02-01T00:00", "start_time_idx": None}, "data": {"time_averaging": "instant"}},
        "2010-01-09T00:00:00.000000000); with temporal interpolation a start must lie between the first and the "
        "last record."),
    "discrete dt": ({"numerics": {"temporal_interp": False, "integrator": "euler"}},
                    "numerics.dt = 3600 s differs from the file step 86400 s in discrete mode"),
    "step grid": ({"numerics": {"dt": 5000.0}, "time": {"n_steps": 60}}, "numerics.dt"),
    "seeds": ({"data": {"inicloud": "none.dat"}}, "none.dat not found."),
}


@pytest.mark.parametrize("case", CLOCKS)
def test_info_refuses_the_clock_and_the_seeds_of_the_run(flat, tmp_path, case):
    more, want = CLOCKS[case]
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], **more)
    if "start_date" in more.get("time", {}):
        doc = yaml.safe_load(cfg.read_text())
        del doc["time"]["start_time_idx"]
        cfg.write_text(yaml.safe_dump(doc))
    with refusal((ValueError, OSError)) as exc:
        kelp("run", cfg)
    assert want in str(exc.value)
    info = kelp("info", cfg)
    head = "data.inicloud: " if case == "seeds" else ""
    assert info.code == 1 and f"error: {head}{exc.value}" in info.err.splitlines()


@pytest.mark.parametrize("on_exhausted", ["stop", "cycle"])
def test_a_start_in_the_first_half_window(flat, tmp_path, on_exhausted):
    """The records are daily means at noon; the message says what the first half day lacks."""
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]],
                       time={"start_date": "2010-01-01T00:00", "on_exhausted": on_exhausted},
                       data={"time_averaging": None, "time_stamp": "end", "time_window": "calendar_day"})
    doc = yaml.safe_load(cfg.read_text())
    del doc["time"]["start_time_idx"]
    cfg.write_text(yaml.safe_dump(doc))
    with refusal(ValueError) as exc:
        kelp("run", cfg)
    text = str(exc.value)
    assert "time_averaging" not in text
    for part in ("start_date '2010-01-01T00:00' is outside the file time range (2010-01-01T12:00",
                 "at the centre of their averaging windows", "the first half of the first window (from 2010-01-01T00:00",
                 "(to 2010-01-09T00:00", "on_exhausted: cycle does not change that", "one more file before or after"):
        assert part in text, (part, text)
    assert f"error: {text}" in kelp("info", cfg).err.splitlines()


# ---------------------------------------------------------------------------
# means and snapshots
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key, method, says", [
    ("instant", "time: mean (interval: 1 day)", "the records are means, taken here as snapshots"),
    ("mean", "area: mean time: point", "the records are snapshots, taken here as means"),
    ("mean", "time: mean", None), ("instant", "time: point", None), ("instant", "area: mean", None),
    ("stamp", "time: mean", None)])
def test_an_averaging_against_the_attribute_of_the_file(tmp_path, key, method, says):
    """One warning, in the run and in ``kelp info``; the stamps stay where the key puts them."""
    case = shelf.build(tmp_path / "in")
    with xr.open_dataset(case.data / "unod.fesom.2010.nc", decode_times=False) as ds:
        ds = ds.load()
    ds["unod"].attrs["cell_methods"] = method
    ds.to_netcdf(case.data / "unod.fesom.2010.nc")
    data = ({"time_averaging": None, "time_stamp": "end", "time_window": "1 d"} if key == "stamp"
            else {"time_averaging": key})
    cfg = shelf.config(case, tmp_path, [[*IN, 0.0]], n_steps=2, data=data)
    info, ran = kelp("info", cfg), kelp("run", cfg)
    assert info.code == ran.code == 0
    if says is None:
        assert info.err == "" and not _about(ran.warned, "cell_methods")
        return
    text, = _about(ran.warned, "cell_methods")
    assert text.startswith(f"data.time_averaging is '{key}', but the cell_methods of U (unod) are "
                           f"'{method}': {says}")
    assert info.err.splitlines() == [f"warning: {text}"]


def test_one_snapshot_is_not_moved_and_gives_no_warning(tmp_path):
    case = shelf.build(tmp_path / "in", n_records=1)
    with xr.open_dataset(case.data / "unod.fesom.2010.nc", decode_times=False) as ds:
        ds = ds.load()
    ds["unod"].attrs["cell_methods"] = "time: point"
    ds.to_netcdf(case.data / "unod.fesom.2010.nc")
    assert kelp("info", shelf.config(case, tmp_path, [[*IN, 0.0]], n_steps=1)).err == ""


def test_info_repeats_the_warning_of_an_unset_averaging(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=2, data={"time_averaging": None})
    text, = _about(kelp("run", cfg).warned, "data.time_averaging is not set")
    assert kelp("info", cfg).err.splitlines() == [f"warning: {text}"]


@pytest.mark.parametrize("kind", ["fesom2", "fesomc", "healpix", "nemo", "mitgcm"])
def test_a_list_of_mesh_files_is_refused(flat, tmp_path, kind):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], three_d=False,
                       mesh={"type": kind, "meshpath": ["a.nc", "b.nc"]},
                       mode={"var_u": None, "var_v": None},
                       numerics={"uv_interp": "side"} if kind == "mitgcm" else {})
    info = kelp("info", cfg)
    needs = (", which must hold XG, YG, hFacC, hFacW, hFacS, dxG, dyG, drF, rA"
             if kind == "mitgcm" else "")
    assert info.code == 1
    assert (f"mesh.meshpath is a list of 2 files, and the mesh is read from one file{needs}: put "
            "the variables of the list into one file") in info.err


@pytest.mark.parametrize("kind", ["fesom2", "fesomc", "healpix", "nemo", "mitgcm"])
def test_an_empty_mesh_path_names_its_key(flat, tmp_path, kind):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], three_d=False,
                       mesh={"type": kind, "meshpath": ""}, mode={"var_u": None, "var_v": None},
                       numerics={"uv_interp": "side"} if kind == "mitgcm" else {})
    info = kelp("info", cfg)
    assert info.code == 1
    assert "mesh.meshpath is not set: give the mesh or grid file of the model run" in info.err


# ---------------------------------------------------------------------------
# unknown keys
# ---------------------------------------------------------------------------

def test_unknown_keys_name_the_likely_key():
    data = {"module": {}, "x-notes": 1, "beaching": {},
            "mode": {"Fdrift3d": True}, "mesh": {"path": "m"},
            "numerics": {"dt": 1.0, "diffusion": {"az_enable": True, "x-why": "test"},
                         "beaching": {"criterion": "depth"}},
            "data": {"zzz": 1}, "time": {"dt": 3.0}, "statistics": {"anything": 1}}
    assert dict(unknown_keys(data)) == {
        "module": "did you mean modules?", "beaching": "it belongs at numerics.beaching",
        "mode.Fdrift3d": "did you mean Fdrift3D?",
        "mesh.path": "did you mean meshpath?",
        "numerics.diffusion.az_enable": "did you mean az_enabled?",
        "numerics.beaching.criterion": "did you mean criteria?",
        "data.zzz": "", "time.dt": "it belongs at numerics.dt"}
    assert unknown_keys(None) == [] == unknown_keys(["a"])


@pytest.mark.parametrize("command", ["run", "info"])
def test_unknown_keys_are_one_warning(flat, tmp_path, command):
    cfg = shelf.config(flat, tmp_path, [[*IN, 20.0]], n_steps=1, top={"module": SINK},
                       numerics={"diffusion": {"enabled": True, "az_enable": True}})
    done = kelp(command, cfg)
    assert done.code == 0
    text, = _about(done.warned, "unknown key")
    assert text.startswith("run.yaml: 2 unknown keys have no effect: module (did you mean modules?); "
                           "numerics.diffusion.az_enable (did you mean az_enabled?)")


def test_keys_of_the_user_are_silent(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 20.0]])
    text = cfg.read_text()
    cfg.write_text("x-common: &common {az_const: 0.01}\n"
                   + text.replace("  dt: 3600.0", "  dt: 3600.0\n  diffusion: {<<: *common}"))
    ran = kelp("info", cfg)
    assert ran.code == 0 and not _about(ran.warned, "unknown key")
    assert load_config(str(cfg)).numerics.diffusion.az_const == 0.01


def test_a_misspelt_section_is_named_before_it_is_missed(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 20.0]])
    doc = yaml.safe_load(cfg.read_text())
    doc["numeric"] = doc.pop("numerics")
    cfg.write_text(yaml.safe_dump(doc))
    done = kelp("info", cfg)
    assert done.code == 1 and "missing" in done.err
    assert len(_about(done.warned, "did you mean numerics?")) == 1


def test_the_shipped_configurations_have_no_unknown_key():
    root = Path(__file__).resolve().parents[1]
    files = [root / "config.yaml", *sorted((root / "examples").glob("*.yaml"))]
    assert len(files) > 5
    for path in files:
        assert unknown_keys(yaml.safe_load(path.read_text())) == [], path.name
    assert unknown_keys({k: {} for k in AppConfig.__dataclass_fields__}) == []


# ---------------------------------------------------------------------------
# what the run replaces, the step a guard asks for, one longitude convention
# ---------------------------------------------------------------------------

STATS = {"windows": {"d": {"every": "1D"}},
         "items": [{"name": "b", "type": "budget", "by": ["window"], "window": "d"}]}


def _replaced(text):
    head = "Output: replaces the existing "
    return [ln.strip().removeprefix(head) for ln in text.splitlines() if ln.strip().startswith(head)]


@pytest.mark.parametrize("case", ["nc", "zarr", "statistics", "realizations"])
def test_the_stores_a_run_replaces_are_named(flat, tmp_path, case):
    more, names = {
        "nc": ({}, ["tracks.nc"]),
        "zarr": ({"data": {"output_path": "tracks.zarr"}}, ["tracks.zarr"]),
        "statistics": ({"statistics": {**STATS, "trajectories": "none"}}, ["tracks_stats.zarr"]),
        "realizations": ({"time": {"num_runs": 2, "run_interval": 1}, "statistics": STATS},
                         ["tracks_r0.nc", "tracks_r0_stats.zarr", "tracks_r1.nc",
                          "tracks_r1_stats.zarr"])}[case]
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=2, **more)
    first = kelp("info", cfg), kelp("run", cfg)
    assert [_replaced(x.out) for x in first] == [[], []]
    again = kelp("info", cfg), kelp("run", cfg)
    assert [_replaced(x.out) for x in again] == [[str(tmp_path / n) for n in names]] * 2
    assert [x.code for x in first + again] == [0] * 4


def test_the_variables_taken_as_velocities_are_named(flat, tmp_path):
    """In the run and in ``kelp info``, with their files.  Mutant: the sign of w not turned."""
    cfg = shelf.config(flat, tmp_path, [[*IN, 5.0]], n_steps=2)
    text = ("Velocity: u = unod (unod.fesom.2010.nc in ocean/), v = vnod (vnod.fesom.2010.nc in ocean/), "
            "w = w (w.fesom.2010.nc in ocean/, positive up)")
    assert [line(kelp(command, cfg).out, "Velocity:") for command in ("info", "run")] == [text] * 2
    cfg = shelf.config(flat, tmp_path, [[*IN, 5.0]], n_steps=2, mode={"w_source": "zero", "var_w": None})
    assert line(kelp("info", cfg).out, "Velocity:") == text[:text.index(", w = ")]


def test_the_first_of_the_yearly_files_of_a_folder_is_called_so(flat, tmp_path):
    folder = Path(shutil.copytree(flat.data, tmp_path / "ocean"))
    for old in sorted(folder.glob("*.fesom.2010.nc")):
        with xr.open_dataset(old, decode_times=False) as ds:
            whole = ds.load()
        half = whole.sizes["time"] // 2
        whole.isel(time=slice(half)).to_netcdf(old)
        whole.isel(time=slice(half, None)).to_netcdf(old.with_name(old.name.replace("2010", "2011")))
    cfg = shelf.config(flat._replace(data=folder), tmp_path, [[*IN, 5.0]], n_steps=2)
    assert line(kelp("info", cfg).out, "Velocity:").startswith(
        "Velocity: u = unod (unod.fesom.2010.nc, the first of its files in ocean/), v = vnod (")


def test_a_run_that_goes_on_replaces_nothing(flat, tmp_path):
    cfg = shelf.config(flat, tmp_path, [[*IN, 0.0]], n_steps=4, statistics=STATS)
    assert kelp("run", cfg, "--resume", "--stop-every", "2").code == 75
    assert _replaced(kelp("info", cfg, "--resume").out) == []
    assert len(_replaced(kelp("info", cfg).out)) == 2      # without --resume it starts again
    ran = kelp("run", cfg, "--resume")
    assert ran.code == 0 and _replaced(ran.out) == []


def test_the_step_a_guard_asks_for_is_one_the_run_takes(flat, tmp_path):
    """Layers of 5 m at 5 mm/s: at most 500 s, and 480 s between records one day apart."""
    def run(command, dt):
        cfg = shelf.config(flat, tmp_path, [[*IN, 5.0]], dt=dt, n_steps=int(86400 // dt),
                           modules=SINK)
        return kelp(command, cfg)
    text, = _about(run("run", 3600.0).warned, "outer-step guard")
    assert "needs |dt| <= 500 s; the run's dt is 3600 s; dt = 480 s satisfies it and fits the " \
           "records (more sub-steps do not help)" in text
    assert "the depth stays right in a longer step" in text
    assert "a second run with half the present step shows whether the result needs it" in text
    assert f"  warning: {text}" in run("info", 3600.0).out.splitlines()
    ran = run("run", 480.0)
    assert ran.code == 0 and not _about(ran.warned, "outer-step guard")


@pytest.mark.parametrize("name", ["tracks.nc", "tracks.zarr"])
def test_every_longitude_is_written_between_180_west_and_east(tmp_path, name):
    """A seed of 0..360 E outside the mesh never moves; its row had kept the seed's number."""
    from kelp.writers import load_trajectories
    case = shelf.build(tmp_path / "in")
    cfg = shelf.config(case, tmp_path, [[360.5, 60.2, 5.0], [284.39, 60.2, 5.0], [0.7, 60.2, 5.0]],
                       n_steps=2, data={"output_path": name})
    assert kelp("run", cfg).code == 0
    got = load_trajectories(str(tmp_path / name))
    lon = got["lon"]
    assert lon[1, 0] == pytest.approx(284.39 - 360.0, abs=1e-12)
    assert np.nanmin(lon) >= -180.0 and np.nanmax(lon) <= 180.0
    assert list(got["release_lon"]) == [360.5, 284.39, 0.7]


# ---------------------------------------------------------------------------
# means stamped at the centre of their windows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stamp, width, warns", [(0.5, 1.0, True), (0.45, 1.0, True),
                                                 (1.0, 1.0, False), (0.0, 1.0, False),
                                                 (0.5, 0.0, False), (None, None, False)])
def test_a_mean_stamped_at_the_centre_of_its_bounds(tmp_path, stamp, width, warns):
    case = shelf.build(tmp_path / "in")
    if stamp is not None:
        for path in case.data.glob("*.nc"):
            with xr.open_dataset(path, decode_times=False) as ds:
                ds = ds.load()
            day = np.arange(ds.sizes["time"]) * 86400.0
            ds["time"].attrs["bounds"] = "time_bnds"
            ds = ds.assign_coords(time=ds["time"].copy(data=day + stamp * 86400.0))
            low = day if width else day + stamp * 86400.0
            ds["time_bnds"] = (("time", "bnds"), np.stack([low, low + width * 86400.0], axis=1))
            ds.to_netcdf(path)
    cfg = shelf.config(case, tmp_path, [[*IN, 0.0]], n_steps=2)
    info, ran = kelp("info", cfg), kelp("run", cfg)
    assert info.code == ran.code == 0
    if not warns:
        assert info.err == "" and not _about(ran.warned, "half a window early")
        return
    text, = _about(ran.warned, "half a window early")
    assert text == (
        "data.time_averaging is 'mean', which takes each stamp as the END of its averaging "
        "window, but the time bounds of the files put it at the CENTRE. The records are placed "
        "half a window early. Set data.time_stamp: centre and data.time_window (calendar_year, calendar_month, "
        "calendar_day or a length such as '5 d') in place of data.time_averaging")
    assert info.err.splitlines() == [f"warning: {text}"]


@pytest.mark.parametrize("days, warns", [((0, 1, 3), True), ((0, 31, 59), False)])
def test_a_gap_between_three_records(days, warns):
    """Two intervals only: the shorter one is the usual one.  Mutant: the median of the two -> red."""
    from kelp.readers import missing_record_text
    ds = xr.Dataset(coords={"time": np.datetime64("2001-01-01", "s") + 86400 * np.array(days)})
    text = missing_record_text(ds, "instant")
    assert ("2 days lie between" in text and "usually 1." in text) if warns else text is None, text


@pytest.mark.parametrize("missing, warns", [((3,), True), ((), False), ((0,), False)])
def test_a_mean_after_a_missing_one(tmp_path, missing, warns):
    """The window of a mean is taken from the stamp before; after a gap that is too long."""
    case = shelf.build(tmp_path / "in")
    for path in case.data.glob("*.nc"):
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ds.isel(time=[k for k in range(ds.sizes["time"]) if k not in missing]).to_netcdf(path)
    cfg = shelf.config(case, tmp_path, [[*IN, 0.0]], n_steps=2)
    info, ran = kelp("info", cfg), kelp("run", cfg)
    assert info.code == ran.code == 0
    if not warns:
        assert info.err == "" and not _about(ran.warned, "placed too early")
        return
    text, = _about(ran.warned, "placed too early")
    assert "but 2 days lie between the stamps 2010-01-04" in text and "usually 1. Where" in text
    assert info.err.splitlines() == [f"warning: {text}"]


@pytest.mark.parametrize("coords, told", [([[179.0, 60.2], [-179.0, 60.2]], True),
                                          ([[0.55, 60.0], [0.55, 60.4]], False)])
def test_section_lines_taken_the_short_way(flat, tmp_path, coords, told):
    items = [{"name": name, "type": "crossings", "by": ["line"],
              "lines": {"inline": [{"name": "gate", "coords": coords}]}} for name in ("one", "two")]
    cfg = shelf.config(flat, tmp_path, [[*IN, 5.0]], top={"statistics": {"items": items}})
    ran, info = kelp("run", cfg), kelp("info", cfg)
    assert ran.code == info.code == 0, info.err
    texts = _about(ran.warned, "short way")
    lines = [ln.strip() for ln in info.out.splitlines() if "short way" in ln]
    assert len(texts) == len(lines) == told
    if told:
        assert "2 of 2 section lines" in texts[0] and "line 'gate' of item 'one'" in texts[0]
        assert [f"statistics: {ln.removeprefix('warning: ')}" for ln in lines] == texts


def test_a_section_line_round_the_earth_in_one_edge(flat, tmp_path):
    items = [{"name": "s60", "type": "crossings", "by": ["line"],
              "lines": {"inline": [{"name": "ring", "coords": [[-180, -60], [180, -60]]}]}}]
    cfg = shelf.config(flat, tmp_path, [[*IN, 5.0]], top={"statistics": {"items": items}})
    with refusal(ValueError) as exc:
        kelp("run", cfg)
    info = kelp("info", cfg)
    assert info.code == 1 and info.err.strip() == f"error: statistics: {exc.value}"
    assert "line 'ring'" in info.err and "[[-180, -60], [-60, -60], [60, -60], [180, -60]]" in info.err


@pytest.mark.parametrize("three_d, diffusion, want", [
    (False, {"scheme": "em", "composition": "split_rk", "var_kh_zonal": "viscofh", "var_kh_meridional": "viscofh",
             "var_kh_factor": 0.1},
     "scheme=em, composition=split_rk, seed=0, Kh=var ('viscofh', 'viscofh'), dres_m=auto (mesh-derived), "
     "kh_eval_position=end, field of Kh times 0.1"),
    (True, {"scheme": "hastings1970", "var_kh": "k"},
     "scheme=hastings1970, composition=split, seed=0, Kh=var 'k', no vertical mixing"),
    (True, {"scheme": "uniform", "kh_zonal": 1.0, "kh_meridional": 2.0, "az_enabled": True, "var_az": "kh"},
     "scheme=uniform, composition=split, seed=0, Kh=(1.0, 2.0) m^2/s, Az=var 'kh'")])
def test_the_line_of_the_mixing(three_d, diffusion, want):
    """What mixes the particles, the same words in ``kelp info`` and in a run."""
    from kelp.core.config import AppConfig, DiffusionConfig, ModeConfig, NumericsConfig
    from kelp.tracking import diffusion_line
    config = AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d),
                       numerics=NumericsConfig(integrator="rk2", diffusion=DiffusionConfig(enabled=True, **diffusion)))
    assert diffusion_line(config).split(None, 1) == ["Diffusion:", want]
