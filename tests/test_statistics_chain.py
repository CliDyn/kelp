"""In-run statistics through the leg driver of the campaign templates.

The fenced ``leg_driver.py`` block of
``.claude/skills/kelp-experiment/references/campaign-templates.md`` is run as
it is (``tests/_stats_chain.exec_driver``): with a ``statistics:`` section
every chunk builds and preflights its own statistics set before its segment
exists, writes one store named by its first global step and its checkpoint as
a standalone restart beside the segment, and the numbered restart carries the
statistics state to the next chunk and the next job.  ``run_legs`` re-writes
the driver's loop with the same library calls for the cases the template
cannot produce (cuts, kills at a commit point).  The set's trajectory
selection helpers are pure functions of the configuration.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
#: A cap crossed twice by the particle released at (3.5 E, 5 N), which moves
#: east at about 0.00976 degrees per hour: in step 3 (lon 3.53) and in step 6
#: (lon 3.56) — one crossing in each chunk of four steps.
CAP = [[3.53, 4.9], [3.53, 5.1], [3.56, 5.1], [3.56, 4.9]]
SECTION = {
    "grids": GRID,
    "items": [
        {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"},
        {"name": "x", "type": "crossings", "by": ["line"], "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "cap", "coords": CAP}]}},
    ],
}
VARS = ("time", "lon", "lat", "z", "status")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open(path):
    import xarray as xr
    path = str(path)
    if path.endswith(".zarr"):
        return xr.open_zarr(path, consolidated=False, decode_times=False)
    return xr.open_dataset(path, decode_times=False)


def _records(paths):
    """``{var: array}`` of the trajectory files, concatenated along the record dim."""
    parts = {v: [] for v in VARS}
    units = set()
    for p in paths:
        with _open(p) as ds:
            assert ds["lon"].dims[-1] == ds["time"].dims[-1]     # records along the last dim
            units.add(ds["time"].attrs.get("units"))
            for v in VARS:
                parts[v].append(np.asarray(ds[v].values))
    assert len(units) == 1, units
    return {v: np.concatenate(parts[v], axis=parts[v][0].ndim - 1) for v in VARS}


def _reference(config_yaml):
    """The trajectory of ``run_tracking`` on the same configuration."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = load_config(str(config_yaml))
    run_tracking(cfg)
    return _records([cfg.data.output_path])


def _assert_same_records(segments, ref):
    got = _records(segments)
    for v in VARS:
        assert_bitwise(got[v], ref[v], v)


def _root(store):
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _covered(store):
    """``covered_steps`` of the store's latest complete generation."""
    from kelp.statistics.store import complete_generations, read_record
    gens = complete_generations(str(store))
    return read_record(str(store), gens[-1])["covered_steps"], gens[-1]


def _named(restart):
    from kelp.writers import load_restart
    return load_restart(str(restart))["statistics"]


def _loads(monkeypatch):
    """Record every path ``load_restart`` returns a state for (the driver
    imports the function when it runs, so it picks up the wrapper)."""
    import kelp.writers as writers
    seen = []
    orig = writers.load_restart

    def load(path):
        r = orig(path)
        seen.append(os.path.basename(str(path)))
        return r
    monkeypatch.setattr(writers, "load_restart", load)
    return seen


def _ls(d, prefix="", suffix=""):
    return sorted(p for p in os.listdir(d) if p.startswith(prefix) and p.endswith(suffix))


class _Killed(Exception):
    """A simulated kill of the driver's process."""


# ---------------------------------------------------------------------------
# The numbered restart: a copy of the chunk's standalone restart
# ---------------------------------------------------------------------------

def test_loaded_statistics_are_written_again(tmp_path):
    """``write_restart_file(..., statistics=load_restart(p)["statistics"])``
    (the driver's numbered restart) stores the same statistics state."""
    from kelp.writers import load_restart, write_restart_file
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=SECTION)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    with pytest.MonkeyPatch.context() as m:
        chain.exec_driver(cfg_yaml, seg, rdir, every=4, budget_s=chain.budget_stop(m, 1))
    r = load_restart(str(seg / "part_00000000.restart.nc"))
    copy = tmp_path / "copy.nc"
    write_restart_file(str(copy), r["state"], r["step_i"], r["file_idx"],
                       statistics=r["statistics"])
    a, b = r["statistics"], load_restart(str(copy))["statistics"]
    assert b["meta"] == a["meta"]
    assert {k: sorted(v) for k, v in b["arrays"].items()} == \
        {k: sorted(v) for k, v in a["arrays"].items()}
    assert a["arrays"]["x"]                                 # the crossing state is there
    for item, arrays in a["arrays"].items():
        for name, arr in arrays.items():
            assert_bitwise(b["arrays"][item][name], arr, f"{item}.{name}")


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------

def test_template_names_the_statistics_calls():
    code = chain.driver_code()
    compile(code, chain.DRIVER_FILE, "exec")
    for name in ("build_statistics_set(", "stats.preflight(", "stats=stats",
                 "restart_path=rpath", 'statistics=rr["statistics"]',
                 "stats.trajectory_attrs(", "read_seed_weights(", "particle_weights=weights"):
        assert name in code, name


#: A weighted counts item and a weighted snapshots item, weights in Sv at quantum 0.5.
WSECTION = {
    "grids": GRID, "weights": {"quantum": 0.5, "units": "Sv"},
    "items": [
        {"name": "n", "type": "counts", "by": ["cell"], "grid": "g", "weighted": True},
        {"name": "s", "type": "snapshots", "by": ["cell"], "grid": "g", "ages_days": [0.125],
         "weighted": True},
    ],
}


def _weighted_yaml(tmp_path):
    """The 8-step case of :func:`synth.case_2d_yaml` with two pulses two hours
    apart and :data:`WSECTION`, its seed rows ``lon lat 0.0 0 w`` with
    ``w = 0.5 * (i + 1)`` (``q_p = i + 1``)."""
    y = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=WSECTION, n_pulses=2,
                           pulse_interval=7200.0)
    seeds = Path(yaml.safe_load(y.read_text())["data"]["inicloud"])
    pos = [ln.split()[:2] for ln in seeds.read_text().splitlines() if ln.strip()]
    seeds.write_text("".join(f"{lon} {lat} 0.0 0 {0.5 * (i + 1)!r}\n"
                             for i, (lon, lat) in enumerate(pos)))
    return y, seeds


def test_driver_block_with_weights(tmp_path, monkeypatch):
    """The driver reads the weight column on the fresh and on the resumed leg
    and tiles it by the pulses: the merged legs equal run_tracking."""
    import json

    from kelp.core.config import load_config
    from kelp.statistics.merge import concat_statistics
    from kelp.statistics.store import read_generation
    from kelp.tracking import run_tracking
    from tests.test_statistics_merge import assert_stores_equal

    y, _seeds = _weighted_yaml(tmp_path)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    with monkeypatch.context() as m:          # the first job's budget ends after one chunk
        chain.exec_driver(y, seg, rdir, every=4, budget_s=chain.budget_stop(m, 1))
    assert _ls(seg, "stats_") == ["stats_00000000.zarr"]
    chain.exec_driver(y, seg, rdir, every=4)
    stores = [seg / "stats_00000000.zarr", seg / "stats_00000004.zarr"]
    assert _ls(seg, "stats_") == [p.name for p in stores]
    merged = concat_statistics([str(p) for p in stores], str(tmp_path / "m.zarr"), kind="legs")
    cfg = load_config(str(y))
    run_tracking(cfg)
    out = Path(cfg.data.output_path)
    assert_stores_equal(merged, out.with_name(f"{out.stem}_stats.zarr"))
    g = read_generation(str(merged))
    d = g["dense"]["n"]
    # the pulse at step 0 is counted at 8 step ends, the pulse at step 2 at 6; sum q = 21 each
    assert int(d["weight"][0].sum() + d["outside_weight"][0].sum()) == 21 * 8 + 21 * 6
    rec = json.loads(g["root_attrs"]["compat"]["weights"]["text"])
    assert (rec["particles"], rec["sum_q"]) == (12, 42)


def test_driver_block_refuses_an_edited_weight_column(tmp_path, monkeypatch):
    """Two weights of the seed file swapped between the jobs of a chain: the
    resumed job is refused before its segment exists."""
    y, seeds = _weighted_yaml(tmp_path)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    with monkeypatch.context() as m:
        chain.exec_driver(y, seg, rdir, every=4, budget_s=chain.budget_stop(m, 1))
    assert _ls(rdir) == ["restart_step00000003.nc"]
    rows = [ln.split() for ln in seeds.read_text().splitlines() if ln.strip()]
    rows[0][4], rows[1][4] = rows[1][4], rows[0][4]            # the same sum, another order
    seeds.write_text("".join(" ".join(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match=r"weights\.sha256 differs"):
        chain.exec_driver(y, seg, rdir, every=4)
    assert not (seg / "part_00000004.zarr").exists()
    assert not (seg / "stats_00000004.zarr").exists()


def test_driver_block_runs_a_chain(tmp_path):
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=SECTION)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    assert _ls(seg, "part_", ".zarr") == ["part_00000000.zarr", "part_00000004.zarr"]
    assert _ls(seg, "stats_") == ["stats_00000000.zarr", "stats_00000004.zarr"]
    first, second = seg / "stats_00000000.zarr", seg / "stats_00000004.zarr"
    (c1, g1), (c2, _g2) = _covered(first), _covered(second)
    assert (c1, c2) == ([0, 3], [4, 7])
    assert _ls(rdir) == ["restart_step00000003.nc", "restart_step00000007.nc"]
    for name, step in (("restart_step00000003.nc", 3), ("restart_step00000007.nc", 7)):
        st = _named(rdir / name)
        assert st is not None and st["meta"]["step"] == step
    assert _root(second)["resumed_from"] == {
        "store_uuid": _root(first)["store_uuid"], "generation": g1, "step": 3}
    # the crossing of the second chunk adds to the per-particle count of the first
    from kelp.statistics.store import read_generation
    count = read_generation(str(second))["tables"]["x"]["count"][0]
    assert count[0, 0] == 2
    _assert_same_records([seg / "part_00000000.zarr", seg / "part_00000004.zarr"],
                         _reference(cfg_yaml))


def test_driver_block_resumes_after_a_kill(tmp_path, monkeypatch):
    from kelp.statistics import store as sstore
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=SECTION)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"

    def fault(point):                         # the restart of the second chunk
        if point == "restart" and (seg / "stats_00000004.zarr").exists():
            raise _Killed(point)
    monkeypatch.setattr(sstore, "_fault", fault)
    with pytest.raises(_Killed):
        chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    monkeypatch.setattr(sstore, "_fault", lambda p: None)
    assert _ls(rdir) == ["restart_step00000003.nc"]
    assert not (seg / "part_00000004.restart.nc").exists()
    killed = _root(seg / "stats_00000004.zarr")["store_uuid"]
    kept = _root(seg / "stats_00000000.zarr")["store_uuid"]
    seen = _loads(monkeypatch)
    chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    assert seen[0] == "restart_step00000003.nc"              # the resume branch
    again = _root(seg / "stats_00000004.zarr")
    assert again["store_uuid"] != killed
    assert _root(seg / "stats_00000000.zarr")["store_uuid"] == kept
    assert again["resumed_from"]["store_uuid"] == kept
    assert _covered(seg / "stats_00000000.zarr")[0] == [0, 3]
    assert _covered(seg / "stats_00000004.zarr")[0] == [4, 7]
    assert _ls(rdir) == ["restart_step00000003.nc", "restart_step00000007.nc"]


def test_driver_block_without_statistics(tmp_path):
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    assert _ls(seg) == ["part_00000000.zarr", "part_00000004.zarr"]
    assert not _ls(seg, "stats_") and not _ls(seg, suffix=".restart.nc")
    for name in _ls(rdir):
        assert _named(rdir / name) is None
    _assert_same_records([seg / "part_00000000.zarr", seg / "part_00000004.zarr"],
                         _reference(cfg_yaml))


@pytest.mark.parametrize("stale", [False, True], ids=["fresh", "stale_sidecar"])
def test_driver_block_when_no_step_executes(stale, tmp_path, monkeypatch, capsys):
    from kelp.core.particles import make_state
    from kelp.writers import write_restart_file
    # records 0..7 h: the run steps from each record, exactly 8 steps of one hour
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=16, n_time=8, statistics=SECTION)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    sidecar = seg / "part_00000008.restart.nc"
    if stale:                                 # an earlier attempt of the second chunk
        seg.mkdir()
        write_restart_file(str(sidecar), make_state(np.full(6, 4.0), np.full(6, 5.0)), 15, 8)
    seen = _loads(monkeypatch)
    chain.exec_driver(cfg_yaml, seg, rdir, every=8)
    out = capsys.readouterr().out
    assert "FORCING EXHAUSTED before step 8" in out
    assert _ls(rdir) == ["restart_step00000007.nc"]
    assert not sidecar.exists()
    assert "part_00000008.restart.nc" not in seen
    assert _covered(seg / "stats_00000000.zarr")[0] == [0, 7]


def test_driver_refusal_before_the_segment(tmp_path, monkeypatch):
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8, statistics=SECTION)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    with monkeypatch.context() as m:          # the first job's budget ends after one chunk
        chain.exec_driver(cfg_yaml, seg, rdir, every=4, budget_s=chain.budget_stop(m, 1))
    assert _ls(rdir) == ["restart_step00000003.nc"]
    assert _ls(seg) == ["part_00000000.restart.nc", "part_00000000.zarr",
                        "stats_00000000.zarr"]
    doc = yaml.safe_load(cfg_yaml.read_text())
    doc["numerics"]["integrator"] = "euler"
    cfg_yaml.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError, match=r"run\.numerics\.integrator"):
        chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    assert not (seg / "part_00000004.zarr").exists()
    assert not (seg / "stats_00000004.zarr").exists()


# ---------------------------------------------------------------------------
# The trajectory selection helpers
# ---------------------------------------------------------------------------

def test_selection_helpers(tmp_path):
    from kelp.core.config import NumericsConfig
    case = synth.case_2d()
    num = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)

    def helpers(trajectories):
        s = synth.stats_for({"trajectories": trajectories, "grids": GRID,
                             "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                        "grid": "g"}]},
                            case, tmp_path, n_particles=6, planned_steps=4, numerics=num,
                            particle_offset=4)
        return (s.selection(4, 6), s.n_trajectories(4, 6), s.trajectory_attrs(4, 6))

    sel, n, attrs = helpers({"every_nth": 3})
    assert sel.tolist() == [2, 5] and n == 2
    assert attrs == {"statistics_trajectories": "every_nth:3", "n_particles_run": 6}
    sel, n, attrs = helpers("all")
    assert sel is None and n == 6 and attrs == {}
    sel, n, attrs = helpers("none")
    assert isinstance(sel, np.ndarray) and sel.size == 0 and n is None and attrs == {}


# ---------------------------------------------------------------------------
# The loop in process: cuts and kills
# ---------------------------------------------------------------------------

def _cfg16(tmp_path):
    from kelp.core.config import load_config
    return load_config(str(synth.case_2d_yaml(tmp_path, n_steps=16, statistics=SECTION)))


def test_chain_stores_are_adjacent(tmp_path):
    out = chain.run_legs(_cfg16(tmp_path), tmp_path / "w", every=4, cuts=(8,))
    stores = out["stores"]
    assert [Path(s).name for s in stores] == [f"stats_{g:08d}.zarr" for g in (0, 4, 8, 12)]
    assert [_covered(s)[0] for s in stores] == [[0, 3], [4, 7], [8, 11], [12, 15]]
    assert [j["first_step"] for j in out["jobs"]] == [0, 8]
    assert Path(out["jobs"][1]["restart"]).name == "restart_step00000007.nc"
    for before, after in zip(stores, stores[1:]):
        _c, gen = _covered(before)
        assert _root(after)["resumed_from"] == {
            "store_uuid": _root(before)["store_uuid"], "generation": gen,
            "step": _covered(before)[0][1]}


def test_rerun_chunk_replaces_its_store(tmp_path):
    out = chain.run_legs(_cfg16(tmp_path), tmp_path / "w", every=4, kill=(2, 1, "restart"))
    stores = out["stores"]
    assert [Path(s).name for s in stores] == [f"stats_{g:08d}.zarr" for g in (0, 4, 8, 12)]
    killed = out["killed"]
    assert killed["first_step"] == 8 and killed["store"] == stores[2]
    assert killed["store_uuid"] is not None
    assert _root(stores[2])["store_uuid"] != killed["store_uuid"]
    assert Path(out["jobs"][1]["restart"]).name == "restart_step00000007.nc"
    assert [_covered(s)[0] for s in stores] == [[0, 3], [4, 7], [8, 11], [12, 15]]
    assert _root(stores[3])["resumed_from"]["store_uuid"] == _root(stores[2])["store_uuid"]


@pytest.mark.parametrize("point", ["rows", "snapshot", "record", "restart", "retire"])
def test_run_legs_resumes_from_the_killed_chunks_restart(point, tmp_path):
    from kelp.statistics.store import complete_generations
    out = chain.run_legs(_cfg16(tmp_path), tmp_path / "w", every=8, checkpoint_freq=2,
                         kill=(0, 3, point), resume="checkpoint")
    S = 6 if point == "retire" else 4         # the step after the restart that survived
    job = out["jobs"][1]
    assert job["restart"] is not None, "the job after the kill started afresh"
    assert Path(job["restart"]).name == "part_00000000.restart.nc" and job["first_step"] == S
    killed, resumed = out["stores"][0], out["stores"][1]
    assert Path(resumed).name == f"stats_{S:08d}.zarr"
    assert _root(killed)["store_uuid"] == out["killed"]["store_uuid"]       # kept
    rf = _root(resumed)["resumed_from"]
    assert rf["store_uuid"] == out["killed"]["store_uuid"] and rf["step"] == S - 1
    assert rf["generation"] in complete_generations(str(killed))
    assert _covered(out["stores"][-1])[0][1] == 15
