"""The declared status codes of a module run, end to end.

The status flags of a trajectory store (``flag_values`` / ``flag_meanings`` of
``status``) follow from the configuration alone: a run whose modules declare a
status 6-8 lists exactly the declared codes, whether or not a particle ever
holds one.  So every leg of a resumed run, every shard and every realization
writes the same flags, and a merged or resumed store equals the uncut,
unsharded run bit for bit.  A module run whose modules declare no status 6-8
writes what the same run without ``modules`` writes, except the named module
entries (and, when the modules need reasons, the failure reasons).  ``kelp
info`` prints the outcome, proposal, status and reason lines only when they
are stated.

The statuses are put in place by the test injector
(``tests._module_probe.inject_statuses``), with rules of the positions alone.

Each test names in its docstring the faulty implementation (mutant) that
turns it red.
"""
from __future__ import annotations

import dataclasses
import io
import json
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus as S
from kelp.engine import registry
from tests import _resume_helpers as rh
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise
from tests._module_probe import Outcomes, Probe, inject_statuses, with_modules
from tests.test_modules_run import PROBE_BLOCK

REPO = Path(__file__).resolve().parents[1]
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS_END = {"grids": GRID, "end_record": True,
              "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
SURFACED = {"outcomes": {"surface": "to_surfaced"}}
PROPOSALS = {"outcomes": {"proposals": [["alive", "none"]]}}
SILENT = {"outcomes": {}}
PROBE = {"probe": {}}
NAMES = {1: "alive", 2: "beached", 3: "outside", 4: "not_released", 5: "expired",
         6: "surfaced", 7: "settled", 8: "retired"}


def _never(lon, lat, z):
    return np.zeros(np.shape(lon), dtype=bool)


def _south_east(lon, lat, z):
    """Only the seed at (4.208, 3.529) (the third seed) meets it, first in
    record 4, the end of global step 4 (it starts west of 4.25)."""
    return (np.asarray(lon) >= 4.25) & (np.asarray(lat) < 3.6)


def _south(lon, lat, z):
    """Only the third seed (the first of two shards) meets it, from step 1."""
    return np.asarray(lat) < 3.6


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes` and :class:`Probe` and no other
    runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    registry.register_module(Probe)
    return monkeypatch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _case(tmp_path, ext=".nc", *, statistics=None, modules=None, **kw):
    """The 2-D configured case as YAML, with a ``modules:`` section when
    ``modules`` is given."""
    cfg = synth.case_2d_yaml(tmp_path, ext=ext, statistics=statistics, **kw)
    if modules is not None:
        with_modules(cfg, modules)
    return cfg


def _store_ext(ext):
    if ext == ".zarr":
        pytest.importorskip("zarr")
    return ext


def _status_attrs(path) -> dict:
    """The attributes of the ``status`` variable (NetCDF or Zarr)."""
    path = str(path)
    if path.endswith(".zarr"):
        import zarr
        return dict(zarr.open_group(path, mode="r")["status"].attrs)
    import netCDF4
    with netCDF4.Dataset(path, "r") as ds:
        sv = ds.variables["status"]
        return {k: sv.getncattr(k) for k in sv.ncattrs()}


def _flags(path):
    """``(flag_values, flag_meanings)`` of a store's ``status``, the values as a list."""
    attrs = _status_attrs(path)
    return [int(c) for c in np.asarray(attrs["flag_values"]).ravel()], attrs["flag_meanings"]


def _want(codes):
    return list(codes), " ".join(NAMES[c] for c in codes)


def _status(path) -> np.ndarray:
    """The ``status`` records ``(trajectory, time)`` of a store."""
    return rh.read_store(path)[1]["status"][1]


def _cut(cfg, step):
    """One CLI job in resume mode, cut after global step ``step`` (rc 75)."""
    import kelp.resume
    from kelp.cli.main import main
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == int(step)
    try:
        rc = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    finally:
        kelp.resume.WallBudget.should_stop = orig
    assert rc == kelp.resume.EXIT_BUDGET


def _info(cfg):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg)])
    assert rc == 0
    return buf.getvalue()


def _block(lines):
    """The ``Modules:`` block of ``kelp info``: its first line and every
    following line indented by four spaces or more."""
    i = next(k for k, ln in enumerate(lines) if ln.startswith("  Modules:"))
    j = i + 1
    while j < len(lines) and lines[j].startswith("    "):
        j += 1
    return lines[i:j]


def _utils():
    sys.path.insert(0, str(REPO / "utils"))
    try:
        from concat_trajectories import concat_trajectories
        from split_seeds import split_seeds
    finally:
        sys.path.remove(str(REPO / "utils"))
    return split_seeds, concat_trajectories


# ---------------------------------------------------------------------------
# 1-2: the layout from the configuration; resume
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_declared_layout_from_config_alone(tmp_path, sandbox, ext):
    """``surface: to_surfaced`` with ``time.max_age_days`` and an injector
    rule that no particle meets: no record holds a status 6, yet the flags
    are 1 2 3 4 5 6 (the declared codes).

    Mutant: the flags from the statuses present in the state (the call made
    only when a status 6-8 is held, with those codes): 1 2 3 4 5, red."""
    _store_ext(ext)
    inject_statuses(sandbox, ("surfaced", _never))
    cfg = _case(tmp_path, ext, modules=SURFACED, max_age_days=1.0)
    rh.uncut(cfg)
    out = tmp_path / f"out{ext}"
    status = _status(out)
    assert not np.any(status == int(S.SURFACED))
    assert np.all(status == int(S.ALIVE))
    assert _flags(out) == _want([1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_resume_agrees(tmp_path, sandbox, ext):
    """The ``to_surfaced`` run with the injector (one particle SURFACED from
    record 4 on) cut after global step 3 (before the first injection) and
    after global step 6 (after it) equals the uncut run bit for bit: the
    trajectory store with its flags, ``failure_reason`` and the restart.  The
    leg cut after step 3 (records 0-3) holds no status 6 yet and already
    carries the flags 1 2 3 4 6.

    Mutants: the flags from the statuses present in the state (the uncut run
    and the first leg get the four-code flags): red; the restart's
    ``failure_reason`` not carried into the resumed leg (read back as zeros:
    the SURFACED particle's reason in the last leg differs): red."""
    _store_ext(ext)
    inject_statuses(sandbox, ("surfaced", _south_east))
    cfg = _case(tmp_path, ext, modules=SURFACED)
    out = tmp_path / f"out{ext}"
    rh.uncut(cfg)
    status = _status(out)
    surfaced = status == int(S.SURFACED)
    # the record of the first injection: one particle, after the cut at 3, before the cut at 6
    first = int(np.argmax(surfaced.any(axis=0)))
    assert surfaced.any() and surfaced.sum(axis=0).max() == 1
    assert first == 4, first
    assert _flags(out) == _want([1, 2, 3, 4, 6])
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref)

    _cut(cfg, 3)
    leg = _status(out)
    assert leg.shape[1] == 4, leg.shape
    assert not np.any(leg == int(S.SURFACED))
    assert _flags(out) == _want([1, 2, 3, 4, 6])
    assert rh.jobs(cfg, (6,)) == [75, 0]
    rh.assert_runs_equal(tmp_path, ref, label=ext)
    _, var = rh.read_store(out)
    assert "failure_reason" in var
    np.testing.assert_array_equal(var["status"][1], status)


# ---------------------------------------------------------------------------
# 3-4: shards and realizations
# ---------------------------------------------------------------------------

def test_shards_agree(tmp_path, sandbox):
    """``split_seeds`` into two shards with a rule met only in shard 0: both
    shards carry the flags 1 2 3 4 6 (shard 1 holds no status 6), and the
    store ``concat_trajectories`` merges from them equals the unsharded run
    bit for bit (every record and coordinate array with its attributes; the
    per-shard checkpoint arrays are not merged).

    Mutant: the flags from the statuses present in the state (shard 1 and
    the unsharded run, whose particles are all ALIVE at the start, get the
    four-code flags, so shard 1's flags are red)."""
    pytest.importorskip("zarr")
    from kelp.tracking import run_tracking
    split_seeds, concat_trajectories = _utils()
    inject_statuses(sandbox, ("surfaced", _south))
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_particles=6, n_steps=6)
    cfg = dataclasses.replace(cfg, modules=SURFACED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
        files = split_seeds(cfg.data.inicloud, 2, outdir=tmp_path / "sh")
    whole = tmp_path / "out.zarr"
    shards = []
    for k, seeds in enumerate(files):
        out = tmp_path / f"shard{k}.zarr"
        data = dataclasses.replace(cfg.data, inicloud=str(seeds), output_path=str(out))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_tracking(dataclasses.replace(cfg, data=data))
        shards.append(out)
    held = [bool(np.any(_status(p) == int(S.SURFACED))) for p in shards]
    assert held == [True, False]
    for k, p in enumerate(shards):
        assert _flags(p) == _want([1, 2, 3, 4, 6]), k
    assert _flags(whole) == _want([1, 2, 3, 4, 6])

    merged = tmp_path / "merged.zarr"
    concat_trajectories(shards, merged)
    gw, vw = rh.read_store(whole)
    gm, vm = rh.read_store(merged)
    assert gm["modules"] == gw["modules"] == "outcomes:1.0"
    names = sorted(n for n in vw if not n.startswith("restart_"))
    assert names == sorted(n for n in vm if not n.startswith("restart_"))
    assert "failure_reason" in names
    for name in names:
        assert vm[name][0] == vw[name][0], name
        assert vm[name][2] == vw[name][2], name
        assert_bitwise(vm[name][1], vw[name][1], name)
    assert np.any(vm["status"][1] == int(S.SURFACED))


def test_realizations_agree(tmp_path, sandbox):
    """``num_runs: 2``, ``run_interval: 2``: both ``_rN`` files carry the
    flags 1 2 3 4 6 and the injected statuses (the same, as the flow is
    steady and the rule one of the positions).

    Mutant: ``modules=`` passed to the first realization only (``_r1``
    holds status 6 under the four-code flags): red."""
    from kelp.tracking import run_tracking
    inject_statuses(sandbox, ("surfaced", _south))
    cfg = synth.case_2d_config(tmp_path, ext=".nc", n_steps=6, num_runs=2, run_interval=2)
    run_tracking(dataclasses.replace(cfg, modules=SURFACED))
    stores = [tmp_path / f"out_r{k}.nc" for k in (0, 1)]
    statuses = [_status(p) for p in stores]
    for k, p in enumerate(stores):
        assert _flags(p) == _want([1, 2, 3, 4, 6]), k
        assert np.any(statuses[k] == int(S.SURFACED)), k
    np.testing.assert_array_equal(statuses[0], statuses[1])


# ---------------------------------------------------------------------------
# 5: no module status, the same bytes
# ---------------------------------------------------------------------------

def _deep_diff(a, b, path, out):
    """The paths below ``path`` where ``a`` and ``b`` differ (JSON strings
    compared as their decoded values), into ``out`` as ``path: (a, b)``."""
    if isinstance(a, str) and isinstance(b, str) and a != b:
        try:
            a, b = json.loads(a), json.loads(b)
        except ValueError:
            pass
        else:
            return _deep_diff(a, b, path + "<json>", out)
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            _deep_diff(a.get(k), b.get(k), f"{path}.{k}", out)
    elif a != b:
        out[path] = (a, b)


def _store_diff(ref, got, label, out):
    """Every difference of two trajectory stores or restart files: attributes
    (decoded), variables present in one only, and variable attributes, dims
    and bytes."""
    ga, va = rh.read_store(ref)
    gb, vb = rh.read_store(got)
    _deep_diff(ga, gb, f"{label}:attrs", out)
    for name in sorted(set(va) | set(vb)):
        if name not in va or name not in vb:
            out[f"{label}:var:{name}"] = (name in va, name in vb)
            continue
        (aa, xa, da), (ab, xb, db) = va[name], vb[name]
        _deep_diff(aa, ab, f"{label}:var:{name}:attrs", out)
        if da != db or xa.dtype != xb.dtype or xa.shape != xb.shape or xa.tobytes() != xb.tobytes():
            out[f"{label}:var:{name}:data"] = (xa, xb)


def _stats_diff(ref, got, out):
    """Every difference of two statistics stores (group attributes decoded,
    array dtype, shape, dims, attributes and bytes)."""
    from tests import _gen_statistics_golden as golden
    ma, mb = golden.manifest_of(ref), golden.manifest_of(got)
    for key in sorted(set(ma) | set(mb)):
        _deep_diff(ma.get(key), mb.get(key), f"stats:{key}", out)


def _record_of(name):
    """The ``modules`` record section of one of the module runs below."""
    if name == "probe":
        return {"probe": {"config": {"backward": "allow", "flag": 255, "level": 0.25},
                          "id": 43, "version": "1.0"}}
    proposals = [["alive", "none"]] if name == "proposals" else []
    return {"outcomes": {"config": {"bottom": "clamp_alive", "proposals": proposals,
                                    "surface": "clamp_alive", "writes": None},
                         "id": 142, "version": "1.0"}}


def test_no_module_status_byte_identical_without_modules(tmp_path, sandbox):
    """``Probe``, ``Outcomes`` with no outcome and no proposal, and a
    proposals-only module (``[[alive, none]]``), each in resume mode with a
    ``statistics:`` section (``counts``, ``end_record``) in the directory of
    the same run without ``modules``: the trajectory store, the restart and
    the statistics store equal that run bit for bit, except these named
    entries, each compared on its own:

    * every module run: the ``modules`` and ``modules_record`` attributes and the ``modules`` section
      of the run record (store and restart) and of the statistics
      compatibility record (store root and restart statistics), and the
      ``store_uuid`` of the restart statistics (new in every store);
    * ``Probe``: its properties in the restart (``restart_extra_probe_*`` and
      their names in ``restart_optional``);
    * the proposals: ``failure_reason`` (all NONE) in the store and the
      restart, ``resolved.track_failure_reason`` true in both records and in
      the compatibility record, and the end record's ``end_reason`` (all
      NONE) in the statistics store (with its tables digest) and the
      restart statistics.

    Invariants it pins, each broken by a mutant that turns it red: the
    reasons allocated for every module run (``failure_reason`` in the Probe
    store); the flags declared for every module run with a status 6 added
    (``status`` attributes differ); the four-code flags rewritten with
    ``SURFACED`` for any module run."""
    import zarr
    cfg = _case(tmp_path, ".zarr", statistics=COUNTS_END)
    rh.uncut(cfg)
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref)
    restart = "out_stats_restart.nc"
    for name, modules in (("probe", PROBE), ("silent", SILENT), ("proposals", PROPOSALS)):
        with_modules(cfg, modules)
        rh.uncut(cfg)
        got = tmp_path / name
        rh.move_outputs(tmp_path, got)
        diff: dict = {}
        _store_diff(ref / "out.zarr", got / "out.zarr", "traj", diff)
        _store_diff(ref / restart, got / restart, "restart", diff)
        _stats_diff(ref / "out_stats.zarr", got / "out_stats.zarr", diff)
        module = "probe" if name == "probe" else "outcomes"
        record = _record_of(name)
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))

        # every module run
        assert diff.pop("traj:attrs.modules") == (None, f"{module}:1.0")
        # the module settings the sharding concat compares (no random draw:
        # no modules_seeds, no modules_realization_id)
        assert diff.pop("traj:attrs.modules_record") == (None, text), name
        for key in ("traj:attrs.kelp_run_record<json>.modules",
                    "restart:attrs.restart_run_record<json>.modules"):
            assert diff.pop(key) == (None, record), (name, key)
        for key in ("stats:/.attrs.compat.modules",
                    "restart:attrs.restart_statistics<json>.compat.modules"):
            want, value = diff.pop(key)
            assert want is None and value["text"] == text, (name, key, value)
        uuid_a, uuid_b = diff.pop("restart:attrs.restart_statistics<json>.store_uuid")
        assert uuid_a != uuid_b
        if name == "probe":
            for prop in ("probe_count", "probe_flag", "probe_level"):
                assert diff.pop(f"restart:var:restart_extra_{prop}") == (False, True)
            a, b = diff.pop("restart:attrs.restart_optional")
            extra = " restart_extra_probe_count restart_extra_probe_flag restart_extra_probe_level"
            assert b == a + extra, (a, b)
        if name == "proposals":
            assert diff.pop("traj:var:failure_reason") == (False, True)
            assert diff.pop("restart:var:restart_failure_reason") == (False, True)
            assert diff.pop("restart:var:restart_stats___set__end_reason") == (False, True)
            for key in ("traj:attrs.kelp_run_record<json>.resolved.track_failure_reason",
                        "restart:attrs.restart_run_record<json>.resolved.track_failure_reason",
                        "stats:/.attrs.compat.resolved.text<json>.track_failure_reason",
                        "restart:attrs.restart_statistics<json>.compat.resolved.text<json>"
                        ".track_failure_reason"):
                assert diff.pop(key) == (False, True), (name, key)
            for key in ("stats:/.attrs.compat.resolved.sha256",
                        "restart:attrs.restart_statistics<json>.compat.resolved.sha256",
                        "stats:gen_000001/record.attrs.tables_sha256"):
                a, b = diff.pop(key)
                assert a != b, key
            a, b = diff.pop("restart:attrs.restart_optional")
            assert b.split() == ["restart_failure_reason"] + a.split(), (a, b)
            want, entry = diff.pop("restart:attrs.restart_statistics<json>.arrays._set.end_reason")
            assert want is None and entry == {"dims": ["particle"], "dtype": "|i1"}
            want, entry = diff.pop("stats:gen_000001/tables/_set/end_reason")
            assert want is None and entry["dtype"] == "|i1" and entry["shape"] == [6]
            _, var = rh.read_store(got / "out.zarr")
            reason = var["failure_reason"][1]
            assert reason.dtype == np.int8 and np.all(reason == 0)
            end = np.asarray(zarr.open_group(str(got / "out_stats.zarr"), mode="r")
                             ["gen_000001/tables/_set/end_reason"])
            assert end.dtype == np.int8 and np.all(end == 0)
        assert diff == {}, (name, sorted(diff))


# ---------------------------------------------------------------------------
# 6: kelp info
# ---------------------------------------------------------------------------

def test_kelp_info_lines_both_ways(tmp_path, sandbox):
    """``kelp info`` of the ``to_surfaced`` configuration prints, after the
    module's capability line, its outcomes, then the declared statuses and the
    failure-reason line at the end of the block; with the proposals
    ``[[alive, none]]`` added, also the proposals line (the four lines in
    all).  Of the ``Probe`` configuration it prints the block of the previous
    version exactly, none of the four lines.

    Mutants: the statuses line printed for every module run (the Probe block
    gains it): red; the outcomes line dropped: red."""
    head = ["  Modules:           outcomes",
            "    outcomes 1.0 (id 142)",
            "      properties:    none"]
    tail = ["      reads:         none",
            "      backward:      allow",
            "      capability:    allowed (row default)",
            "      outcomes:      surface to_surfaced, bottom clamp_alive"]
    statuses = "    statuses:        alive beached outside not_released surfaced"
    reasons = "    failure reasons: tracked (the modules need them)"
    cfg = _case(tmp_path / "surf", ".zarr", modules=SURFACED)
    assert _block(_info(cfg).splitlines()) == (
        head + ["      writes:        boundary.surface"] + tail + [statuses, reasons])
    both = {"outcomes": {"surface": "to_surfaced", "proposals": [["alive", "none"]]}}
    cfg = _case(tmp_path / "both", ".zarr", modules=both)
    assert _block(_info(cfg).splitlines()) == (
        head + ["      writes:        boundary.surface, status.proposal"] + tail
        + ["      proposals:     alive/none", statuses, reasons])
    cfg = _case(tmp_path / "probe", ".zarr", modules=PROBE)
    lines = _info(cfg).splitlines()
    assert _block(lines) == PROBE_BLOCK
    for word in ("outcomes:", "proposals:", "statuses:", "failure reasons:"):
        assert not any(ln.strip().startswith(word) for ln in lines), word
