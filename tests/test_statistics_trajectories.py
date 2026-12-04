"""Trajectory selection of a statistics run: ``statistics.trajectories``.

``all`` (the default) writes every particle, exactly as the run without
statistics; ``every_nth: N`` writes the particles whose GLOBAL index is a
multiple of N, with their global ids, and stamps the file with
``statistics_trajectories`` and ``n_particles_run`` (its file holds no
embedded restart block); ``none`` writes no trajectory file and keeps no
records.  The statistics and the checkpoints — the standalone restart, which
holds every particle — are the same in the three modes.
``utils/concat_trajectories.py`` merges thinned shards on their full particle
ranges, copies their ids and accepts a shard without a selected particle.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests import _gen_statistics_dormant_baseline as gen
from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
#: A cap crossed twice by the particle released at (3.5 E, 5 N): in its steps
#: 3 and 6 after release.
CAP = [[3.53, 4.9], [3.53, 5.1], [3.56, 5.1], [3.56, 4.9]]
#: The two attributes a thinned trajectory file carries.
THIN_ATTRS = ("statistics_trajectories", "n_particles_run")
#: Record variables compared between runs (the dims of the format-2 file).
VARS = ("time", "lon", "lat", "z", "status")


def _section(trajectories="all", *, job=None):
    """Counts, failures and logged crossings with a per-particle summary."""
    out = {
        "trajectories": trajectories,
        "grids": GRID,
        "items": [
            {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"},
            {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"},
            {"name": "x", "type": "crossings", "by": ["line"], "per_particle": True,
             "log": True, "lines": {"inline": [{"name": "cap", "coords": CAP}]}},
        ],
    }
    if job is not None:
        out["job"] = job
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cfg):
    """``run_tracking(cfg)`` (warnings silenced); the records."""
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_tracking(cfg)


def _out(cfg) -> Path:
    return Path(cfg.data.output_path)


def _store(cfg) -> Path:
    p = _out(cfg)
    return p.with_name(f"{p.stem}_stats.zarr")


def _restart(cfg) -> Path:
    p = _out(cfg)
    return p.with_name(f"{p.stem}_stats_restart.nc")


def _cfg(tmp, trajectories=None, *, job=None, **kw):
    """The 2-D case in its own directory; ``trajectories`` None: no
    ``statistics:`` section."""
    section = None if trajectories is None else _section(trajectories, job=job)
    return synth.case_2d_config(tmp, statistics=section, **kw)


def _covered(store):
    from kelp.statistics.store import complete_generations, read_record
    gens = complete_generations(str(store))
    assert gens, f"{store}: no complete generation"
    return read_record(str(store), gens[-1])["covered_steps"], gens[-1]


def _zattrs(path):
    import zarr
    return dict(zarr.open_group(str(path), mode="r").attrs)


def _assert_rows_equal(thin, full, rows, *, skip=()):
    """Every variable of the file ``full`` except ``restart_*`` is in
    ``thin``; per-particle variables equal ``full``'s rows ``rows`` bit for
    bit, the others (``time``) equal."""
    a, b = gen.read_file(str(thin)), gen.read_file(str(full))
    names = sorted(n for n in b["vars"] if not n.startswith("restart_") and n not in skip)
    assert sorted(n for n in a["vars"] if n not in skip) == names
    for name in names:
        va, vb = a["vars"][name], b["vars"][name]
        assert va["dims"] == vb["dims"], name
        data = vb["data"][rows] if vb["dims"][:1] == ["trajectory"] else vb["data"]
        assert_bitwise(va["data"], data, name)
    return a, b


def _split(seeds, k, outdir):
    from split_seeds import split_seeds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return split_seeds(seeds, k, outdir=outdir)


def _concat(shards, out, **kw):
    from concat_trajectories import concat_trajectories
    return concat_trajectories([str(s) for s in shards], str(out), **kw)


def _shards(tmp, n_particles, k, trajectories, **kw):
    """The unsharded run and its ``k`` shards (``utils/split_seeds.py``), all
    with Zarr output; ``(whole output, [shard outputs])``."""
    base = _cfg(tmp / "base", trajectories, n_particles=n_particles, ext=".zarr", **kw)
    whole = dataclasses.replace(base, data=dataclasses.replace(
        base.data, output_path=str(tmp / "whole.zarr")))
    _run(whole)
    outs = []
    for i, f in enumerate(_split(base.data.inicloud, k, tmp / "sh")):
        c = dataclasses.replace(base, data=dataclasses.replace(
            base.data, inicloud=str(f), output_path=str(tmp / f"s{i}.zarr")))
        _run(c)
        outs.append(_out(c))
    return _out(whole), outs


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Ten particles, six steps, checkpoints every four steps, ``ssh``
    sampled and failure reasons on: the run without statistics and the runs
    with ``all``, ``none`` and ``every_nth: 3`` (Zarr output)."""
    tmp = tmp_path_factory.mktemp("runs")
    kw = dict(n_particles=10, n_steps=6, ext=".zarr", checkpoint_freq=4,
              sample_vars=["ssh"], track_failure_reason=True)
    out = {}
    for name, traj in (("plain", None), ("all", "all"), ("none", "none"),
                       ("thin", {"every_nth": 3})):
        cfg = _cfg(tmp / name, traj, **kw)
        out[name] = {"cfg": cfg, "records": _run(cfg)}
    return out


# ---------------------------------------------------------------------------
# every_nth
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".zarr", ".nc"])
def test_every_nth_tracks_equal_the_full_run(ext, runs, tmp_path):
    if ext == ".zarr":
        thin, full = _out(runs["thin"]["cfg"]), _out(runs["plain"]["cfg"])
    else:
        kw = dict(n_particles=10, n_steps=6, ext=ext, checkpoint_freq=4,
                  sample_vars=["ssh"], track_failure_reason=True)
        full_cfg = _cfg(tmp_path / "plain", None, **kw)
        _run(full_cfg)
        full = _out(full_cfg)
        thin_cfg = _cfg(tmp_path / "thin", {"every_nth": 3}, **kw)
        _run(thin_cfg)
        thin = _out(thin_cfg)
    a, b = _assert_rows_equal(thin, full, [0, 3, 6, 9])
    assert a["vars"]["trajectory"]["data"].tolist() == [0, 3, 6, 9]
    for name in ("release_lon", "release_lat", "release_z", "release_time",
                 "ssh", "failure_reason", "vel_u", "vel_v"):
        assert name in a["vars"], name
    assert not [n for n in a["vars"] if n.startswith("restart_")]
    assert any(n.startswith("restart_") for n in b["vars"])        # the full run has its block
    # the attributes: the full run's (without its restart block) plus the two
    attrs = {k: v for k, v in a["attrs"].items() if k not in THIN_ATTRS}
    assert json.dumps(attrs, sort_keys=True) == json.dumps(
        {k: v for k, v in b["attrs"].items() if not k.startswith("restart_")}, sort_keys=True)
    assert a["attrs"]["statistics_trajectories"] == "every_nth:3"
    assert int(a["attrs"]["n_particles_run"]) == 10


def test_every_nth_uses_the_global_index(tmp_path):
    kw = dict(n_particles=6, n_steps=4, ext=".zarr", particle_offset=4)
    cfg = _cfg(tmp_path / "thin", {"every_nth": 3}, **kw)
    _run(cfg)
    full = _cfg(tmp_path / "full", None, **kw)
    _run(full)
    a, _b = _assert_rows_equal(_out(cfg), _out(full), [2, 5])
    assert a["vars"]["trajectory"]["data"].tolist() == [6, 9]
    attrs = _zattrs(_out(cfg))
    assert attrs["particle_offset"] == 4 and attrs["n_particles_run"] == 6
    assert attrs["statistics_trajectories"] == "every_nth:3"


# ---------------------------------------------------------------------------
# none
# ---------------------------------------------------------------------------

def test_none_writes_no_records(tmp_path, monkeypatch):
    import kelp.tracking as tracking
    calls = {"n": 0}
    orig = tracking._sample_record_fields

    def counting(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)
    monkeypatch.setattr(tracking, "_sample_record_fields", counting)
    kw = dict(n_particles=6, n_steps=8, sample_vars=["ssh"])
    _run(_cfg(tmp_path / "all", "all", **kw))
    assert calls["n"] == 8                    # the probe sees the sampling of a full run
    calls["n"] = 0
    cfg = _cfg(tmp_path / "none", "none", **kw)
    records = _run(cfg)
    assert calls["n"] == 0                    # no sampling at the record points
    assert not _out(cfg).exists()
    assert len(records) == 1
    rec = records[0]
    assert rec.n_steps == 0 and rec.lons == [] and rec.sampled == {}
    assert rec.release_lon is None
    covered, _g = _covered(_store(cfg))
    assert covered == [0, 7]


# ---------------------------------------------------------------------------
# The statistics and the checkpoints do not depend on the selection
# ---------------------------------------------------------------------------

def test_statistics_equal_under_every_selection(runs):
    from tests.test_statistics_merge import assert_stores_equal
    ref = _store(runs["all"]["cfg"])
    for name in ("none", "thin"):
        assert_stores_equal(_store(runs[name]["cfg"]), ref)


def test_checkpoint_holds_every_particle(runs):
    from kelp.writers import load_restart
    loaded = {}
    for name in ("all", "none", "thin"):
        r = load_restart(str(_restart(runs[name]["cfg"])))
        assert r["state"].n_particles == 10, name
        assert r["step_i"] == 5, name
        assert r["statistics"] is not None and r["statistics"]["meta"]["step"] == 5, name
        loaded[name] = r
    ref = loaded["all"]
    for name in ("none", "thin"):
        r = loaded[name]
        for field in ("lon", "lat", "z", "status", "nearest_node", "release_step",
                      "failure_reason", "release_lon", "release_lat", "release_z"):
            assert_bitwise(getattr(r["state"], field), getattr(ref["state"], field),
                           f"{name}.{field}")
        assert sorted(r["statistics"]["arrays"]) == sorted(ref["statistics"]["arrays"])
        for item, arrays in ref["statistics"]["arrays"].items():
            for arr, value in arrays.items():
                assert_bitwise(r["statistics"]["arrays"][item][arr], value,
                               f"{name}.{item}.{arr}")
    # under all the trajectory file's embedded block is the run's without statistics
    a = gen.read_file(str(_out(runs["all"]["cfg"])))
    b = gen.read_file(str(_out(runs["plain"]["cfg"])))
    block = sorted(n for n in b["vars"] if n.startswith("restart_"))
    assert block and sorted(n for n in a["vars"] if n.startswith("restart_")) == block
    for name in block:
        assert_bitwise(a["vars"][name]["data"], b["vars"][name]["data"], name)
    assert {k: v for k, v in a["attrs"].items() if k.startswith("restart_")} == \
        {k: v for k, v in b["attrs"].items() if k.startswith("restart_")}
    assert load_restart(str(_out(runs["all"]["cfg"])))["statistics"] is None
    assert not _out(runs["none"]["cfg"]).exists()


# ---------------------------------------------------------------------------
# utils/concat_trajectories.py
# ---------------------------------------------------------------------------

def test_concat_keeps_thinned_ids(tmp_path):
    whole, shards = _shards(tmp_path, 10, 2, {"every_nth": 3}, n_steps=6)
    assert [_zattrs(s)["n_particles_run"] for s in shards] == [5, 5]
    merged = _concat(shards, tmp_path / "m.zarr")
    a, _b = _assert_rows_equal(merged, whole, slice(None))
    assert a["vars"]["trajectory"]["data"].tolist() == [0, 3, 6, 9]
    attrs = _zattrs(merged)
    assert attrs["n_particles_run"] == 10
    assert attrs["statistics_trajectories"] == "every_nth:3"


def test_concat_row_offsets_are_not_particle_offsets(tmp_path):
    whole, shards = _shards(tmp_path, 6, 3, {"every_nth": 4}, n_steps=4)
    rows = [gen.read_file(str(s))["vars"] for s in shards]
    assert [r["trajectory"]["data"].tolist() for r in rows] == [[0], [], [4]]
    # the shard without a selected particle: a Zarr store of zero trajectories
    assert rows[1]["lon"]["data"].shape == (0, 4)
    assert rows[1]["time"]["data"].tolist() == rows[0]["time"]["data"].tolist()
    merged = _concat(shards, tmp_path / "m.zarr")
    a, b = _assert_rows_equal(merged, whole, slice(None))
    assert a["vars"]["trajectory"]["data"].tolist() == [0, 4]
    assert_bitwise(a["vars"]["lon"]["data"][1], rows[2]["lon"]["data"][0], "row of particle 4")
    assert_bitwise(a["vars"]["lon"]["data"][1], b["vars"]["lon"]["data"][1], "unsharded row 1")
    assert _zattrs(merged)["n_particles_run"] == 6


def test_concat_checks_use_the_full_ranges(tmp_path):
    from kelp.core.config import DiffusionConfig
    diff = DiffusionConfig(enabled=True, scheme="uniform", kh_zonal=50.0, kh_meridional=20.0,
                           seed=7)
    # stochastic thinned shards: merged in order, refused out of order
    whole, shards = _shards(tmp_path / "stoch", 10, 2, {"every_nth": 3}, n_steps=4,
                            diffusion=diff)
    with warnings.catch_warnings():
        warnings.simplefilter("error")         # no offset-order warning in order
        merged = _concat(shards, tmp_path / "m.zarr")
    _assert_rows_equal(merged, whole, slice(None))
    with pytest.raises(ValueError, match=r"\[5, 0\].*expected \[5, 10\]"):
        _concat(shards[::-1], tmp_path / "m2.zarr", check_order=False)
    assert not (tmp_path / "m2.zarr").exists()
    # independent thinned shards with one seed: full ranges [0, 6) and [4, 10)
    # overlap, the selected particles (0, 3 and 6, 9) do not
    outs = []
    for k, off in enumerate((0, 4)):
        c = _cfg(tmp_path / f"ind{k}", {"every_nth": 3}, n_particles=6, n_steps=4,
                 ext=".zarr", particle_offset=off, diffusion=diff)
        _run(c)
        outs.append(_out(c))
    ids = [gen.read_file(str(o))["vars"]["trajectory"]["data"].tolist() for o in outs]
    assert ids == [[0, 3], [6, 9]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # the offsets do not follow: independent
        with pytest.raises(ValueError, match="same diffusion_seed"):
            _concat(outs, tmp_path / "m3.zarr", independent_shards=True, check_order=False)


# ---------------------------------------------------------------------------
# Refusals and the dormant path
# ---------------------------------------------------------------------------

def test_zero_selected_netcdf_refused(tmp_path):
    # global indices 1, 2, 3: no multiple of 5
    cfg = _cfg(tmp_path, {"every_nth": 5}, n_particles=3, n_steps=4, particle_offset=1,
               checkpoint_freq=2)
    with pytest.raises(ValueError, match=r"every_nth.*\.zarr.*trajectories: none"):
        _run(cfg)
    assert not _out(cfg).exists()
    assert not _store(cfg).exists()
    assert not _restart(cfg).exists()


def test_dormant_attributes(tmp_path):
    for name, traj, ext in (("plain", None, ".nc"), ("all", "all", ".zarr")):
        cfg = _cfg(tmp_path / name, traj, n_particles=4, n_steps=2, ext=ext)
        _run(cfg)
        attrs = gen.read_file(str(_out(cfg)))["attrs"]
        assert not set(THIN_ATTRS) & set(attrs), name


# ---------------------------------------------------------------------------
# The leg driver of the campaign templates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("trajectories", [{"every_nth": 3}, "none"], ids=["every_nth", "none"])
def test_driver_block_with_thinned_segments(trajectories, tmp_path):
    from kelp.writers import load_restart
    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8, n_particles=10,
                                  statistics=_section(trajectories))
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    parts = [seg / "part_00000000.zarr", seg / "part_00000004.zarr"]
    if trajectories == "none":
        assert not [p for p in seg.iterdir() if p.name.endswith(".zarr")
                    and p.name.startswith("part_")]
    else:
        for p in parts:
            attrs = _zattrs(p)
            assert attrs["statistics_trajectories"] == "every_nth:3", p.name
            assert attrs["n_particles_run"] == 10, p.name
            assert gen.read_file(str(p))["vars"]["trajectory"]["data"].tolist() == [0, 3, 6, 9]
        # the segments together are the thinned run_tracking file
        from kelp.core.config import load_config
        ref = load_config(str(cfg_yaml))
        _run(ref)
        a = [gen.read_file(str(p))["vars"] for p in parts]
        b = gen.read_file(str(_out(ref)))["vars"]
        for v in VARS:
            got = np.concatenate([x[v]["data"] for x in a], axis=a[0][v]["data"].ndim - 1)
            assert_bitwise(got, b[v]["data"], v)
    restarts = sorted(rdir.iterdir())
    assert [p.name for p in restarts] == ["restart_step00000003.nc", "restart_step00000007.nc"]
    for p in restarts:
        r = load_restart(str(p))
        assert r["state"].n_particles == 10 and r["statistics"] is not None, p.name
    stores = [seg / "stats_00000000.zarr", seg / "stats_00000004.zarr"]
    (c1, g1), (c2, _g2) = _covered(stores[0]), _covered(stores[1])
    assert (c1, c2) == ([0, 3], [4, 7])
    assert _zattrs(stores[1])["resumed_from"] == {
        "store_uuid": _zattrs(stores[0])["store_uuid"], "generation": g1, "step": 3}


# ---------------------------------------------------------------------------
# Hash-based trajectory subsample (statistics.trajectories: {sample, seed})
# ---------------------------------------------------------------------------

def test_sample_selection_is_the_hash_below_the_threshold():
    from kelp.statistics.collection import select_trajectories
    from kelp.statistics.config import TrajectorySelection

    sel = select_trajectories(TrajectorySelection("sample", p=0.02, seed=7), 0, 200000, job=0)
    assert sel.dtype == np.int64
    assert sel.size == 3993 and sel[:8].tolist() == [44, 46, 56, 122, 124, 207, 296, 320]
    assert np.all(np.diff(sel) > 0)
    full = select_trajectories(TrajectorySelection("sample", p=1.0), 5, 10)
    assert full.dtype == np.int64 and full.tolist() == list(range(10))


def test_sample_uses_the_global_index_and_the_job():
    from kelp.statistics.collection import select_trajectories
    from kelp.statistics.config import TrajectorySelection

    spec = TrajectorySelection("sample", p=0.1, seed=7)
    whole = select_trajectories(spec, 0, 1000, job=0)
    parts = np.concatenate([
        0 + select_trajectories(spec, 0, 400, job=0),
        400 + select_trajectories(spec, 400, 600, job=0),
    ])
    assert whole.tolist() == parts.tolist()
    assert select_trajectories(spec, 0, 1000, job=3).tolist() != whole.tolist()


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_sampled_tracks_equal_the_full_run(ext, tmp_path):
    kw = dict(n_particles=20, n_steps=6, ext=ext, checkpoint_freq=4,
              sample_vars=["ssh"], track_failure_reason=True)
    full_cfg = _cfg(tmp_path / "plain", None, **kw)
    _run(full_cfg)
    thin_cfg = _cfg(tmp_path / "sample", {"sample": 0.3, "seed": 7}, **kw)
    _run(thin_cfg)
    want = [5, 9, 10, 12, 13, 19]
    a, b = _assert_rows_equal(_out(thin_cfg), _out(full_cfg), want)
    assert a["vars"]["trajectory"]["data"].tolist() == want
    for name in ("release_lon", "release_lat", "release_z", "release_time",
                 "ssh", "failure_reason", "vel_u", "vel_v"):
        assert name in a["vars"], name
    assert not [n for n in a["vars"] if n.startswith("restart_")]
    attrs = {k: v for k, v in a["attrs"].items() if k not in THIN_ATTRS}
    assert json.dumps(attrs, sort_keys=True) == json.dumps(
        {k: v for k, v in b["attrs"].items() if not k.startswith("restart_")}, sort_keys=True)
    assert a["attrs"]["statistics_trajectories"] == "sample:0.3:7"
    assert int(a["attrs"]["n_particles_run"]) == 20


def test_sample_file_has_no_embedded_restart_block(tmp_path):
    from kelp.writers import load_restart

    kw = dict(n_particles=20, n_steps=6, ext=".zarr", checkpoint_freq=4,
              track_failure_reason=True)
    all_cfg = _cfg(tmp_path / "all", "all", **kw)
    _run(all_cfg)
    smp_cfg = _cfg(tmp_path / "sample", {"sample": 0.3, "seed": 7}, **kw)
    _run(smp_cfg)
    a = gen.read_file(str(_out(smp_cfg)))
    b = gen.read_file(str(_out(all_cfg)))
    assert any(n.startswith("restart_") for n in b["vars"])
    assert not [n for n in a["vars"] if n.startswith("restart_")]
    assert not [k for k in a["attrs"] if k.startswith("restart_")]
    # the standalone restart holds every particle, identical to trajectories: all
    r_smp = load_restart(str(_restart(smp_cfg)))
    r_all = load_restart(str(_restart(all_cfg)))
    assert r_smp["state"].n_particles == 20 and r_smp["step_i"] == 5
    assert r_smp["statistics"] is not None and r_smp["statistics"]["meta"]["step"] == 5
    for field in ("lon", "lat", "z", "status", "nearest_node", "release_step",
                  "failure_reason", "release_lon", "release_lat", "release_z"):
        assert_bitwise(getattr(r_smp["state"], field), getattr(r_all["state"], field), field)


def test_sample_of_one_writes_every_particle_through_the_thinned_path(tmp_path):
    kw = dict(n_particles=10, n_steps=4, ext=".zarr", checkpoint_freq=2)
    full_cfg = _cfg(tmp_path / "plain", None, **kw)
    _run(full_cfg)
    thin_cfg = _cfg(tmp_path / "sample1", {"sample": 1}, **kw)
    _run(thin_cfg)
    a, _b = _assert_rows_equal(_out(thin_cfg), _out(full_cfg), slice(None))
    assert a["vars"]["trajectory"]["data"].tolist() == list(range(10))
    assert not [n for n in a["vars"] if n.startswith("restart_")]
    assert a["attrs"]["statistics_trajectories"] == "sample:1.0"
    assert int(a["attrs"]["n_particles_run"]) == 10


def test_empty_sample_writes_a_zarr_store_of_zero_trajectories(tmp_path):
    kw = dict(n_particles=20, n_steps=4, ext=".zarr")
    full_cfg = _cfg(tmp_path / "plain", None, **kw)
    _run(full_cfg)
    empty_cfg = _cfg(tmp_path / "empty", {"sample": 0.05, "seed": 7}, **kw)
    _run(empty_cfg)
    a = gen.read_file(str(_out(empty_cfg)))
    b = gen.read_file(str(_out(full_cfg)))
    assert a["vars"]["trajectory"]["data"].tolist() == []
    assert a["vars"]["lon"]["data"].shape == (0, 4)
    assert a["vars"]["time"]["data"].tolist() == b["vars"]["time"]["data"].tolist()
    assert a["attrs"]["statistics_trajectories"] == "sample:0.05:7"
    assert int(a["attrs"]["n_particles_run"]) == 20
    covered, _g = _covered(_store(empty_cfg))
    assert covered == [0, 3]


def test_empty_sample_is_refused_for_netcdf(tmp_path):
    cfg = _cfg(tmp_path, {"sample": 0.05, "seed": 7}, n_particles=20, n_steps=4,
               ext=".nc", checkpoint_freq=2)
    with pytest.raises(ValueError, match=r"sample: .* selects no particle.*trajectories: none"):
        _run(cfg)
    assert not _out(cfg).exists()
    assert not _store(cfg).exists()
    assert not _restart(cfg).exists()


def test_empty_selection_check_uses_the_job_key(tmp_path):
    kw = dict(n_particles=20, n_steps=4, ext=".nc")
    full_cfg = _cfg(tmp_path / "plain", None, **kw)
    _run(full_cfg)
    # seed 7: job 0 selects nothing, job 3 selects particle 17
    ok_cfg = _cfg(tmp_path / "ok", {"sample": 0.05, "seed": 7}, job=3, **kw)
    _run(ok_cfg)
    a, _b = _assert_rows_equal(_out(ok_cfg), _out(full_cfg), [17])
    assert a["vars"]["trajectory"]["data"].tolist() == [17]
    assert a["attrs"]["statistics_trajectories"] == "sample:0.05:7"
    assert int(a["attrs"]["n_particles_run"]) == 20
    # seed 3: job 0 selects particle 8, job 3 selects nothing -> refused before any output
    bad_cfg = _cfg(tmp_path / "bad", {"sample": 0.05, "seed": 3}, job=3,
                   checkpoint_freq=2, **kw)
    with pytest.raises(ValueError, match=r"sample: .* selects no particle.*trajectories: none"):
        _run(bad_cfg)
    assert not _out(bad_cfg).exists()
    assert not _store(bad_cfg).exists()
    assert not _restart(bad_cfg).exists()


def test_thinned_shards_with_a_sample_merge(tmp_path):
    whole, shards = _shards(tmp_path, 18, 3, {"sample": 0.2, "seed": 14}, n_steps=4)
    rows = [gen.read_file(str(s))["vars"] for s in shards]
    assert [r["trajectory"]["data"].tolist() for r in rows] == [[4, 5], [], [12, 14, 16, 17]]
    assert rows[1]["lon"]["data"].shape == (0, 4)
    merged = _concat(shards, tmp_path / "m.zarr")
    a, _b = _assert_rows_equal(merged, whole, slice(None))
    assert a["vars"]["trajectory"]["data"].tolist() == [4, 5, 12, 14, 16, 17]
    attrs = _zattrs(merged)
    assert attrs["n_particles_run"] == 18
    assert attrs["statistics_trajectories"] == "sample:0.2:14"
    # shards with differing sample definitions are refused
    other = _cfg(tmp_path / "other", {"sample": 0.2, "seed": 15}, n_particles=6,
                 n_steps=4, ext=".zarr", particle_offset=6)
    _run(other)
    with pytest.raises(ValueError, match="statistics_trajectories"):
        _concat([shards[0], _out(other)], tmp_path / "bad.zarr", check_order=False)


def test_two_realizations_select_the_same_particles(tmp_path):
    cfg = _cfg(tmp_path, {"sample": 0.3, "seed": 7}, n_particles=20, n_steps=4,
               ext=".zarr", num_runs=2, run_interval=2)
    _run(cfg)
    out = _out(cfg)
    want = [5, 9, 10, 12, 13, 19]
    for ire in range(2):
        rpath = out.with_name(f"{out.stem}_r{ire}{out.suffix}")
        data = gen.read_file(str(rpath))
        assert data["vars"]["trajectory"]["data"].tolist() == want
        assert data["attrs"]["statistics_trajectories"] == "sample:0.3:7"
        assert int(data["attrs"]["n_particles_run"]) == 20


def test_statistics_store_does_not_depend_on_the_sample(tmp_path):
    from kelp.statistics.config import parse_statistics
    from tests.test_statistics_merge import assert_stores_equal

    base = _cfg(tmp_path, "all", n_particles=20, n_steps=6, ext=".zarr")
    all_cfg = dataclasses.replace(base, data=dataclasses.replace(
        base.data, output_path=str(tmp_path / "all.zarr")))
    smp_cfg = dataclasses.replace(
        base,
        data=dataclasses.replace(base.data, output_path=str(tmp_path / "sample.zarr")),
        statistics=parse_statistics(_section({"sample": 0.3, "seed": 7}), tmp_path),
    )
    _run(all_cfg)
    _run(smp_cfg)
    assert_stores_equal(_store(smp_cfg), _store(all_cfg))
    a_attrs = _zattrs(_store(smp_cfg))
    b_attrs = _zattrs(_store(all_cfg))
    assert a_attrs["kelp_statistics_format"] == 2
    assert b_attrs["kelp_statistics_format"] == 1
    assert a_attrs["statistics_config"] != b_attrs["statistics_config"]
    assert "release_fingerprint" in a_attrs and "release_fingerprint" not in b_attrs
    skip = {"store_uuid", "kelp_statistics_format", "statistics_config", "release_fingerprint"}
    assert {k: v for k, v in a_attrs.items() if k not in skip} == {
        k: v for k, v in b_attrs.items() if k not in skip}


def test_leg_driver_writes_sampled_segments(tmp_path):
    from kelp.core.config import load_config
    from kelp.writers import load_restart

    cfg_yaml = synth.case_2d_yaml(tmp_path, n_steps=8, n_particles=20,
                                  statistics=_section({"sample": 0.3, "seed": 7}))
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    chain.exec_driver(cfg_yaml, seg, rdir, every=4)
    parts = [seg / "part_00000000.zarr", seg / "part_00000004.zarr"]
    want = [5, 9, 10, 12, 13, 19]
    for p in parts:
        attrs = _zattrs(p)
        assert attrs["statistics_trajectories"] == "sample:0.3:7", p.name
        assert attrs["n_particles_run"] == 20, p.name
        assert gen.read_file(str(p))["vars"]["trajectory"]["data"].tolist() == want
    ref = load_config(str(cfg_yaml))
    _run(ref)
    a = [gen.read_file(str(p))["vars"] for p in parts]
    b = gen.read_file(str(_out(ref)))["vars"]
    for v in VARS:
        got = np.concatenate([x[v]["data"] for x in a], axis=a[0][v]["data"].ndim - 1)
        assert_bitwise(got, b[v]["data"], v)
    restarts = sorted(rdir.iterdir())
    assert [p.name for p in restarts] == ["restart_step00000003.nc", "restart_step00000007.nc"]
    for p in restarts:
        r = load_restart(str(p))
        assert r["state"].n_particles == 20 and r["statistics"] is not None, p.name
    stores = [seg / "stats_00000000.zarr", seg / "stats_00000004.zarr"]
    (c1, g1), (c2, _g2) = _covered(stores[0]), _covered(stores[1])
    assert (c1, c2) == ([0, 3], [4, 7])
    assert _zattrs(stores[1])["resumed_from"] == {
        "store_uuid": _zattrs(stores[0])["store_uuid"], "generation": g1, "step": 3}
