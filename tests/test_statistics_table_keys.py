"""Configuration keys for per-particle tables, hash classes, trajectory
subsampling, the end record, ``seed_grid``, ``budget`` and ``along_path``;
their canonical text, store format and run-level refusals.

Synthetic configurations and synthetic meshes only.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig,
                              TimeConfig)
from kelp.statistics.collection import _config_refusals
from kelp.statistics.config import (info_lines, parse_statistics, store_format)
from tests.test_statistics_config import FULL_SECTION
from tests.test_statistics_config_keys import FORMAT1_TEXT


GRIDS = {"ll": {"lonlat": {"lon": [0.0, 10.0, 0.5], "lat": [0.0, 10.0, 0.5]}},
         "hp": {"healpix": 8}}
LABELS = {"boxes": {"grid": "ll", "boxes": {"west": [0, 5, 0, 10], "east": [5, 10, 0, 10]}},
          "file_lab": {"grid": "ll", "file": "lab.nc", "var": "lab"}}
FIELDS = {"ssh_mean": {"grid": "ll", "file": "ssh_mean.nc", "var": "zos"},
          "hp_field": {"grid": "hp", "file": "hp_field.nc", "var": "zos"}}


def _parse(section, tmp_path):
    return parse_statistics(copy.deepcopy(section), tmp_path)


def _refused(section, tmp_path, path, text):
    """Parse ``section``: a ValueError that starts with ``path``, contains
    ``text`` and names the valid choices."""
    with pytest.raises(ValueError) as exc:
        parse_statistics(copy.deepcopy(section), tmp_path)
    msg = str(exc.value)
    assert msg.startswith(path), msg
    assert text in msg, msg
    assert "valid:" in msg, msg
    return msg


def _base(**top):
    """A minimal valid section of format 1; ``top`` adds or replaces keys."""
    raw = {
        "grids": copy.deepcopy(GRIDS),
        "labels": copy.deepcopy(LABELS),
        "depth_bins": {"layers": [0, 100, 500]},
        "windows": {"day": {"every": "1D"}},
        "age_bins": {"days": {"every_days": 1, "max_days": 10}},
        "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}],
    }
    raw.update(copy.deepcopy(top))
    return raw


def _item(raw_item, **top):
    return _base(items=[raw_item], **top)


def _with_classes(**kw):
    return _base(classes=kw)


def _by(key, **top):
    return _item({"name": "n", "type": "counts", "grid": "ll", "by": ["cell", key]}, **top)


def _traj(value):
    return _base(trajectories=value)


def _grid(shape):
    return _base(seed_grid={"shape": shape})


def _budget(*, classes=False, groups=False, **kw):
    item = {"name": "b", "type": "budget"}
    item.update(kw)
    top = {"cohorts": {"by": ["release_time"]}}
    if classes:
        top["classes"] = {"count": 4, "seed": 1}
    if groups:
        top["groups"] = {"file": "fates.nc", "var": "group"}
    return _item(item, **top)


def _regions(*, classes=False, **kw):
    item = {"name": "r", "type": "regions", "labels": "boxes"}
    item.update(kw)
    top = {"cohorts": {"by": ["release_time"]}}
    if classes:
        top["classes"] = {"count": 4, "seed": 1}
    return _item(item, **top)


def _age_moments(*, classes=False, **kw):
    item = {"name": "m", "type": "age_moments", "ages_days": [1], "displacement": True}
    item.update(kw)
    top = {}
    if classes:
        top["classes"] = {"count": 4, "seed": 1}
    return _item(item, **top)


def _path(*, variables=None, fields=None, **kw):
    item = {"name": "p", "type": "along_path"}
    item.update(kw)
    v = ["thetao"] if variables is None else list(variables)
    f = copy.deepcopy(FIELDS) if fields is None else copy.deepcopy(fields)
    if "both" in (kw.get("extrema") or ()):
        if "both" not in v:
            v.append("both")
        f["both"] = {"grid": "ll", "file": "both.nc", "var": "both"}
    return _item(item, variables=v, fields=f)


def _snap(**kw):
    item = {"name": "s", "type": "snapshots", "by": ["cell"], "grid": "ll", "ages_days": [1]}
    item.update(kw)
    return _item(item)


def _type(typ):
    return _item({"name": "x", "type": typ, "by": ["cell"], "grid": "ll"})


def _with(change):
    if change == "classes":
        return _with_classes(count=8, seed=1)
    if change == "end_record_false":
        return _base(end_record=False)
    if change == "seed_grid":
        return _grid([4, 5])
    if change == "trajectory_sample":
        return _traj({"sample": 0.1, "seed": 7})
    if change == "budget_item":
        return _budget(by=["window"], window="day")
    if change == "along_path_item":
        return _path(path_length=True)
    if change == "snapshots_per_particle_false":
        return _snap(per_particle=False)
    if change == "by_class":
        return _by("class", classes={"count": 4, "seed": 1})
    raise AssertionError(change)


# ---------------------------------------------------------------------------
# Format-1 invariance and format-2 predicate
# ---------------------------------------------------------------------------

def test_format1_text_and_format_unchanged(tmp_path):
    cfg = _parse(yaml.safe_load(FULL_SECTION)["statistics"], tmp_path)
    text = cfg.text.replace(json.dumps(str(tmp_path.resolve()))[1:-1], "<dir>")
    assert text == FORMAT1_TEXT and store_format(cfg) == 1
    for key in ("classes", "end_record", "seed_grid"):
        assert f'"{key}"' not in cfg.text
    snap_cfg = _parse(_snap(), tmp_path)
    assert store_format(snap_cfg) == 1
    assert '"per_particle"' not in snap_cfg.text
    assert "per_particle" not in snap_cfg.items[0].options


@pytest.mark.parametrize("change", [
    "classes", "end_record_false", "seed_grid", "trajectory_sample",
    "budget_item", "along_path_item", "snapshots_per_particle_false", "by_class",
])
def test_a_key_of_this_version_makes_format_2(change, tmp_path):
    assert store_format(_parse(_with(change), tmp_path)) == 2


# ---------------------------------------------------------------------------
# Top-level keys: classes, trajectories sample, end_record, seed_grid
# ---------------------------------------------------------------------------

def test_classes_rules(tmp_path):
    from kelp.statistics.config import ClassesSpec
    cfg = _parse(_with_classes(count=8, seed=20261203), tmp_path)
    assert cfg.classes == ClassesSpec(8, 20261203)
    assert json.loads(cfg.text)["classes"] == {"count": 8, "seed": 20261203}
    assert cfg.compat_dict()["classes"] == {"count": 8, "seed": 20261203}
    assert _parse(_with_classes(count=2, seed=0), tmp_path).classes == ClassesSpec(2, 0)
    assert _parse(_with_classes(count=64, seed=1), tmp_path).classes == ClassesSpec(64, 1)
    _refused(_with_classes(count=1, seed=1), tmp_path, "statistics.classes.count", "2 to 64")
    _refused(_with_classes(count=65, seed=1), tmp_path, "statistics.classes.count", "2 to 64")
    _refused(_with_classes(count=True, seed=1), tmp_path, "statistics.classes.count", "2 to 64")
    _refused(_with_classes(seed=1), tmp_path, "statistics.classes.count", "missing")
    _refused(_with_classes(count=8), tmp_path, "statistics.classes.seed", "missing")
    _refused(_with_classes(count=8, seed=-1), tmp_path, "statistics.classes.seed", ">= 0")
    _refused(_with_classes(count=8, seed=1, extra=1), tmp_path, "statistics.classes.extra",
             "unknown key")
    _refused(_by("class"), tmp_path, "statistics.items[0].by", "by: class needs statistics.classes")
    # classes without an item by class: accepted (bin_table uses them)
    _parse(_with_classes(count=8, seed=1), tmp_path)


def test_trajectory_sample_rules(tmp_path):
    cfg = _parse(_traj({"sample": 0.02, "seed": 7}), tmp_path)
    t = cfg.trajectories
    assert (t.kind, t.p, t.seed, t.thinned) == ("sample", 0.02, 7, True)
    assert json.loads(cfg.text)["trajectories"] == {"sample": 0.02, "seed": 7}
    assert "trajectories" not in cfg.compat_dict()
    assert _parse(_traj({"sample": 1.0}), tmp_path).trajectories.seed is None
    # the YAML integer 1 becomes a float
    t1 = _parse(_traj({"sample": 1}), tmp_path).trajectories
    assert type(t1.p) is float and t1.p == 1.0 and t1.thinned
    _refused(_traj({"sample": 0.0, "seed": 7}), tmp_path, "statistics.trajectories.sample",
             "0 < sample <= 1")
    _refused(_traj({"sample": -0.1, "seed": 7}), tmp_path, "statistics.trajectories.sample",
             "0 < sample <= 1")
    _refused(_traj({"sample": 1.5, "seed": 7}), tmp_path, "statistics.trajectories.sample",
             "0 < sample <= 1")
    _refused(_traj({"sample": float("nan"), "seed": 7}), tmp_path,
             "statistics.trajectories.sample", "0 < sample <= 1")
    _refused(_traj({"sample": 0.02}), tmp_path, "statistics.trajectories.seed",
             "sample below 1 needs seed")
    _refused(_traj({"sample": 0.02, "seed": -1}), tmp_path, "statistics.trajectories.seed", ">= 0")
    _refused(_traj({"seed": 7}), tmp_path, "statistics.trajectories.sample", "missing")
    _refused(_traj({"sample": 0.02, "seed": 7, "every_nth": 3}), tmp_path,
             "statistics.trajectories", "one of")
    assert json.loads(_parse(_traj({"every_nth": 3}), tmp_path).text)["trajectories"] == {
        "every_nth": 3}
    assert _parse(_traj({"every_nth": 3}), tmp_path).trajectories.thinned
    assert not _parse(_traj("all"), tmp_path).trajectories.thinned
    assert not _parse(_traj("none"), tmp_path).trajectories.thinned


def test_seed_grid_rules(tmp_path):
    cfg = _parse(_grid([6, 400, 900]), tmp_path)
    assert cfg.seed_grid == (6, 400, 900)
    assert json.loads(cfg.text)["seed_grid"] == {"shape": [6, 400, 900]}
    assert cfg.compat_dict()["seed_grid"] == {"shape": [6, 400, 900]}
    assert _parse(_grid([2, 2]), tmp_path).seed_grid == (2, 2)
    assert _parse(_grid([1, 2, 2]), tmp_path).seed_grid == (1, 2, 2)
    _refused(_grid([900]), tmp_path, "statistics.seed_grid.shape", "two or three integers")
    _refused(_grid([1, 2, 3, 4]), tmp_path, "statistics.seed_grid.shape", "two or three integers")
    _refused(_grid([400, 1]), tmp_path, "statistics.seed_grid.shape", ">= 2")
    _refused(_grid([1, 400]), tmp_path, "statistics.seed_grid.shape", ">= 2")
    _refused(_grid([0, 4, 5]), tmp_path, "statistics.seed_grid.shape", "levels >= 1")
    _refused(_grid([True, 4]), tmp_path, "statistics.seed_grid.shape", "two or three integers")
    _refused(_base(seed_grid={}), tmp_path, "statistics.seed_grid.shape", "missing")
    _refused(_base(seed_grid={"shape": [4, 5], "order": "F"}), tmp_path,
             "statistics.seed_grid", "unknown key")
    # end_record must be boolean when set
    assert _parse(_base(end_record=True), tmp_path).end_record is True
    assert json.loads(_parse(_base(end_record=False), tmp_path).text)["end_record"] is False
    _refused(_base(end_record="yes"), tmp_path, "statistics.end_record", "true, false")


# ---------------------------------------------------------------------------
# Items: budget, along_path, snapshots.per_particle, by: class
# ---------------------------------------------------------------------------

def test_budget_rules(tmp_path):
    it = _parse(_budget(by=["window", "cohort"], window="day"), tmp_path).items[0]
    assert it.by == ("window", "cohort") and it.window == "day"
    assert it.options == {"every_steps": 1, "every_steps_origin": None, "weighted": False}
    it2 = _parse(_budget(by=["window", "cohort", "class", "group"], window="day",
                         every_steps=6, every_steps_origin="2001-01-01",
                         classes=True, groups=True), tmp_path).items[0]
    assert it2.options["every_steps"] == 6
    assert it2.options["every_steps_origin"] == "2001-01-01T00:00:00"
    _refused(_budget(by=["cohort"]), tmp_path, "statistics.items[0].by",
             "a budget item is by window")
    _refused(_budget(window="day"), tmp_path, "statistics.items[0].by", "missing")
    _refused(_budget(by=["window"]), tmp_path, "statistics.items[0].window",
             "by: window needs window")
    _refused(_budget(by=["window", "cell"], window="day"), tmp_path,
             "statistics.items[0].by", "valid:")
    _refused(_budget(by=["window", "group"], window="day"), tmp_path,
             "statistics.items[0].by", "by: group needs statistics.groups")
    _refused(_budget(by=["window", "class"], window="day"), tmp_path,
             "statistics.items[0].by", "by: class needs statistics.classes")
    # class joins every dense item type
    assert _parse(_regions(by=["cohort", "class"], classes=True), tmp_path).items[0].by == (
        "cohort", "class")
    assert _parse(_age_moments(by=["class"], classes=True), tmp_path).items[0].by == ("class",)
    _refused(_budget(by=["window"], window="day", min_follow_up_days=3), tmp_path,
             "statistics.items[0]", "unknown key")


def test_along_path_rules(tmp_path):
    it = _parse(_path(path_length=True, extrema=["z", "thetao", "ssh_mean"],
                      exposure={"labels": "boxes", "decay_per_day": [0.0, 0.1]},
                      surface_contact={"depth": 50.0}), tmp_path).items[0]
    assert it.by == ()
    o = it.options
    assert o["path_length"] is True
    assert o["extrema"] == ("z", "thetao", "ssh_mean")
    assert o["exposure"] == {"labels": "boxes", "layer": None, "decay_per_day": (0.0, 0.1)}
    assert o["surface_contact"] == {"depth": 50.0}
    assert o["weighted"] is False
    # mld form with variable in statistics.variables
    o_mld = _parse(_path(variables=["mld"], surface_contact={"mld": "mld"}),
                   tmp_path).items[0].options
    assert o_mld["surface_contact"] == {"mld": "mld"}
    # exposure with explicit layer on file labels; box label layer > 0 refused
    o_lay = _parse(_path(exposure={"labels": "file_lab", "layer": 2, "decay_per_day": [0]}),
                   tmp_path).items[0].options
    assert o_lay["exposure"]["layer"] == 2 and o_lay["exposure"]["decay_per_day"] == (0.0,)
    _refused(_path(exposure={"labels": "boxes", "layer": 1, "decay_per_day": [0.0]}),
             tmp_path, "statistics.items[0].exposure.layer", "one layer")
    _refused(_path(), tmp_path, "statistics.items[0]",
             "at least one of path_length, extrema, exposure, surface_contact")
    _refused(_path(path_length=False), tmp_path, "statistics.items[0]",
             "at least one of path_length, extrema, exposure, surface_contact")
    _refused(_path(by=["cohort"], path_length=True), tmp_path,
             "statistics.items[0]", "unknown key")
    _refused(_path(weighted=True, path_length=True), tmp_path,
             "statistics.items[0]", "unknown key")
    _refused(_path(extrema=["age"]), tmp_path, "statistics.items[0].extrema[0]", "valid:")
    _refused(_path(extrema=["z", "z"]), tmp_path, "statistics.items[0].extrema[1]", "listed twice")
    _refused(_path(extrema=[]), tmp_path, "statistics.items[0].extrema", "1 to 16")
    _refused(_path(extrema=["z", "u", "v"] + [f"v{k}" for k in range(14)],
                   variables=[f"v{k}" for k in range(14)]),
             tmp_path, "statistics.items[0].extrema", "1 to 16")
    _refused(_path(extrema=["both"]), tmp_path, "statistics.items[0].extrema[0]",
             "both a variable and a field")
    _refused(_path(surface_contact={"depth": 50.0, "mld": "mld"}), tmp_path,
             "statistics.items[0].surface_contact", "exactly one of")
    _refused(_path(surface_contact={}), tmp_path,
             "statistics.items[0].surface_contact", "exactly one of")
    _refused(_path(surface_contact={"depth": -1.0}), tmp_path,
             "statistics.items[0].surface_contact.depth", ">= 0")
    _refused(_path(surface_contact={"mld": "mld"}), tmp_path,
             "statistics.items[0].surface_contact.mld", "statistics.variables")
    _refused(_path(exposure={"labels": "boxes", "decay_per_day": [0.1, 0.1]}), tmp_path,
             "statistics.items[0].exposure.decay_per_day", "strictly increasing")
    _refused(_path(exposure={"labels": "boxes", "decay_per_day": [-1.0]}), tmp_path,
             "statistics.items[0].exposure.decay_per_day", ">= 0")
    _refused(_path(exposure={"labels": "boxes", "decay_per_day": []}), tmp_path,
             "statistics.items[0].exposure.decay_per_day", "1 to 16")
    _refused(_path(exposure={"labels": "boxes", "decay_per_day": list(range(17))}), tmp_path,
             "statistics.items[0].exposure.decay_per_day", "1 to 16")


def test_snapshots_per_particle_key(tmp_path):
    assert "per_particle" not in _parse(_snap(), tmp_path).items[0].options
    assert _parse(_snap(per_particle=True), tmp_path).items[0].options["per_particle"] is True
    assert _parse(_snap(per_particle=False), tmp_path).items[0].options["per_particle"] is False
    _refused(_snap(per_particle="yes"), tmp_path, "statistics.items[0].per_particle", "true, false")


# ---------------------------------------------------------------------------
# Run-level refusals (build_statistics_set and kelp info give the same message)
# ---------------------------------------------------------------------------

def _sigma_mesh(mesh):
    out = copy.copy(mesh)
    out.vertical_coord = "sigma"
    return out


def test_run_level_refusals(tmp_path, monkeypatch):
    from tests import _stats_synth as synth

    c2, c3 = synth.case_2d(), synth.case_3d()

    def check_both(section, case, path, text, *, numerics=None, mesh=None, mesh_type="fesom2"):
        num = numerics or NumericsConfig(dt=1800.0)
        sec = copy.deepcopy(section)
        sec.pop("windows", None)            # the synthetic case has no calendar epoch
        c = copy.copy(case)
        if mesh is not None:
            c.mesh = mesh
        with pytest.raises(ValueError) as exc_run:
            synth.stats_for(sec, c, tmp_path, n_particles=2, planned_steps=4, numerics=num)
        run_msg = str(exc_run.value)
        assert run_msg.startswith(path), run_msg
        assert text in run_msg and "valid:" in run_msg, run_msg

        cfg = AppConfig(mode=c.mode, numerics=num, mesh=MeshConfig(type=mesh_type),
                        data=DataConfig(), time=TimeConfig(n_steps=4),
                        statistics=_parse(sec, tmp_path))
        with pytest.raises(ValueError) as exc_info:
            info_lines(cfg, c.ds)
        assert str(exc_info.value) == run_msg

    # 2-D run: surface_contact; extrema z or w
    check_both(_path(surface_contact={"depth": 50.0}), c2,
               "statistics.items[0].surface_contact", "3-D run")
    for q in ("z", "w"):
        check_both(_path(extrema=["u", q]), c2,
                   "statistics.items[0].extrema", f"{q} needs a 3-D run")
    # sigma mesh: extrema w
    check_both(_path(extrema=["u", "w"]), c3,
               "statistics.items[0].extrema", "sigma mesh",
               mesh=_sigma_mesh(c3.mesh), mesh_type="fesomc")
    # any reader that declares sigma layers; mutant: the name of one model asked for
    from kelp import readers
    from kelp.readers._declare import ReaderDeclaration
    monkeypatch.setitem(readers._DECLARATIONS, "probe_sigma",
                        ReaderDeclaration(vertical=lambda options: "sigma"))
    monkeypatch.setitem(readers._READERS, "probe_sigma", object)
    check_both(_path(extrema=["u", "w"]), c3,
               "statistics.items[0].extrema", "sigma mesh",
               mesh=_sigma_mesh(c3.mesh), mesh_type="probe_sigma")
    # a z-level 3-D mesh accepts w
    sec_w = _path(extrema=["u", "w"])
    sec_w.pop("windows", None)
    _config_refusals(_parse(sec_w, tmp_path),
                     c3.mode, NumericsConfig(dt=1800.0), c3.ds,
                     mesh=SimpleNamespace(vertical_coord="zlevel"))
    # periodic_lon / periodic_lat: any along_path item
    check_both(_path(path_length=True), c2,
               "statistics.items[0]", "periodic_lon",
               numerics=NumericsConfig(dt=1800.0, periodic_lon=(0.0, 10.0)))
    check_both(_path(path_length=True), c2,
               "statistics.items[0]", "periodic_lat",
               numerics=NumericsConfig(dt=1800.0, periodic_lat=(0.0, 10.0)))


def test_seed_grid_is_checked_before_any_output(tmp_path):
    from kelp.tracking import run_tracking
    from tests import _stats_synth as synth

    section = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "seed_grid": {"shape": [3, 4]},
        "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}],
    }

    # 1. Wrong particle count (13 != 3 * 4): refused before any output on disk;
    #    kelp info with the seed file present gives the same message
    d_bad = tmp_path / "bad_count"
    cfg_bad = synth.case_2d_config(d_bad, n_particles=13, n_steps=2, statistics=section)
    with pytest.raises(ValueError) as exc_run:
        run_tracking(cfg_bad)
    msg_bad = str(exc_run.value)
    assert msg_bad.startswith("statistics.seed_grid:") and "valid:" in msg_bad, msg_bad
    assert not Path(cfg_bad.data.output_path).exists()
    assert not (d_bad / "out_stats.zarr").exists()

    with pytest.raises(ValueError) as exc_info:
        info_lines(cfg_bad, None)
    assert str(exc_info.value) == msg_bad

    # 2. 12 seed rows x time.n_pulses 2 = 24 particles: accepted
    d_ok = tmp_path / "pulsed_ok"
    cfg_ok = synth.case_2d_config(d_ok, n_particles=12, n_steps=4, statistics=section,
                                  n_pulses=2, pulse_interval=3600.0)
    run_tracking(cfg_ok)
    assert (d_ok / "out_stats.zarr").is_dir()
    assert any("seed lattice" in ln for ln in info_lines(cfg_ok, None))

    # 3. Shard without shards_meta.npz beside its seed file: refused with the same
    #    message in run_tracking and in kelp info
    d_shard = tmp_path / "shard_no_meta"
    cfg_shard = synth.case_2d_config(d_shard, n_particles=6, n_steps=2, statistics=section)
    seeds = Path(cfg_shard.data.inicloud)
    seeds.write_text("# kelp particle_offset 0\n" + seeds.read_text())
    with pytest.raises(ValueError) as exc_shard:
        run_tracking(cfg_shard)
    msg_shard = str(exc_shard.value)
    assert msg_shard.startswith("statistics.seed_grid:"), msg_shard
    assert "the full particle range of the run is not known" in msg_shard, msg_shard
    assert "valid:" in msg_shard, msg_shard
    assert not Path(cfg_shard.data.output_path).exists()
    assert not (d_shard / "out_stats.zarr").exists()

    with pytest.raises(ValueError) as exc_shard_info:
        info_lines(cfg_shard, None)
    assert str(exc_shard_info.value) == msg_shard

    # 4. Shard WITH shards_meta.npz matching the full 12-particle lattice: accepted
    np.savez(d_shard / "shards_meta.npz",
             offsets=np.array([0, 6], dtype=np.int64),
             counts=np.array([6, 6], dtype=np.int64),
             first_offset=np.int64(0),
             n_total=np.int64(12))
    run_tracking(cfg_shard)
    assert (d_shard / "out_stats.zarr").is_dir()
    assert any("seed lattice" in ln for ln in info_lines(cfg_shard, None))

    # 5. kelp info without a seed file on disk says the lattice is checked at run start
    cfg_missing = copy.deepcopy(cfg_bad)
    cfg_missing.data.inicloud = str(tmp_path / "does_not_exist.dat")
    lines_missing = info_lines(cfg_missing, None)
    assert any("checked at run start" in ln for ln in lines_missing)

