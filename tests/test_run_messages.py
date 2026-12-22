"""What ``kelp run`` and ``kelp info`` say about the seeds before a run and about the
particles at its end, and about keys of the configuration nothing reads.

All runs are small synthetic FESOM2 runs (``tests/_shelf_case``).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import seedcheck
from kelp.core.config import AppConfig, load_config, unknown_keys
from kelp.core.particles import ParticleStatus as S, StatusReason as R, describe_statuses
from tests import _shelf_case as shelf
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
    with pytest.raises(ValueError) as exc:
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
        assert ds["z"].values[2, 0] == 60.0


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
    """NEMO C-grid: a seed on land or below the floor of its cell never moves."""
    from tests.test_nemo_cgrid3d import DZ, NX, NY, _box
    nlev = np.full((NY, NX), 2)
    nlev[3, 3] = 0
    mesh = _box(nlev)[0]
    ji = mesh._nemo_cgrid_elem_ji.tolist()
    at = [ji.index([2, 5]), ji.index([2, 5]), ji.index([3, 3])]        # water, water, land
    lon, lat = mesh.elem_center_lon[at], mesh.elem_center_lat[at]
    z = np.array([1.5 * DZ, 2.5 * DZ, 0.0])
    check = seedcheck.check_seeds(mesh, lon, lat, z, three_d=True)
    assert (check.outside, check.below, check.first_below) == (0, 2, 1)
    text, = seedcheck.seed_warnings(check, lon, lat, z)
    assert "2 of 3 seeds lie on land or below the floor" in text and "never move" in text
    flat2d = seedcheck.check_seeds(mesh, lon, lat, 0.0 * z, three_d=False)
    assert (flat2d.below, flat2d.first_below) == (1, 2)
    assert seedcheck.seeds_line(flat2d).endswith("3, of them 0 outside the mesh, 1 on land")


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
        "Particles at end: alive 1, outside (interpolation_failed) 1, settled 2")
    assert "outside also holds the particles that reached the coast" in out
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
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    files = [root / "config.yaml", *sorted((root / "examples").glob("*.yaml"))]
    assert len(files) > 5
    for path in files:
        assert unknown_keys(yaml.safe_load(path.read_text())) == [], path.name
    assert unknown_keys({k: {} for k in AppConfig.__dataclass_fields__}) == []
