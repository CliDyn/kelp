"""The in-run statistics next to the statuses a run can hold.

``kelp.statistics.config.check_statuses`` refuses, on every route to a
statistics store, the item types that read the statuses 1-5 only next to
modules that declare SURFACED, SETTLED or RETIRED, and a ``counts`` or
``snapshots`` status set that names a status the run cannot hold (``expired``
without ``time.max_age_days``, a module status the modules do not declare):
``load_config``, ``run_tracking`` before any input is read (also for a config
built in Python, with or without modules), and through
``collection._config_refusals`` in ``kelp.statistics.config.info_lines``,
``build_statistics_set`` and the run's statistics builder.  A direct
``run_single_realization`` call refuses a set built for other module
statuses than its ``modules`` declare, and checks the set's section against
the call.  The set and each of its items carry the declared module statuses
(``declared``) as they carry ``expiry``.  The trajectory key of a two-pass
groups run covers the ``modules`` section when the run has one.

Each test names in its docstring the faulty implementation (mutant) that turns
it red.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.config import NumericsConfig, TimeConfig, load_config
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import make_state
from kelp.engine import registry
from kelp.statistics.config import module_statuses, parse_statistics
from tests import _stats_synth as synth
from tests._module_probe import (Outcomes, Probe, inject_statuses, outcomes_resolved,
                                 with_modules)
from tests._status_stats import GRID, SURFACED_ONLY

REPO = Path(__file__).resolve().parents[1]
COUNTS = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
ALONG = {"grids": GRID, "items": [
    {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"},
    {"name": "p", "type": "along_path", "path_length": True}]}
SURFACED_LIST = {"grids": GRID, "items": [
    {"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
     "status": ["alive", "surfaced"]}]}
SURFACED = SURFACED_ONLY
ITEM_LINE = "    item n (counts, by [cell]): 64 bins, 520 B"
#: The refusal of the ``along_path`` item of :data:`ALONG` next to SURFACED.
REFUSAL = (r"statistics\.items\[1\]: item type along_path does not handle the statuses "
           r"surfaced of this run's modules in this version; valid: a run whose modules "
           r"declare none of these statuses, or the section without this item")
#: The refusal of the status list of :data:`SURFACED_LIST` without modules.
LIST_REFUSAL = (r"statistics\.items\[0\]\.status: 'surfaced' is not a status of this run; "
                r"valid: alive, beached \(surfaced, settled and retired need modules that "
                r"declare them\)")
#: Two hours: a maximum age of two steps of the 2-D case.
TWO_STEPS_DAYS = 2.0 / 24.0


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes` and :class:`Probe` and no other runtime
    module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    registry.register_module(Probe)
    return monkeypatch


def _yaml(tmp_path, *, statistics=COUNTS, modules=None, **kw):
    """The 2-D case as a YAML file (rk2, temporal interpolation), with the
    ``statistics`` section and the ``modules`` section when given."""
    path = synth.case_2d_yaml(tmp_path, statistics=statistics, n_steps=6, integrator="rk2",
                              temporal_interp=True, **kw)
    if modules is not None:
        with_modules(path, modules)
    return path


def _built(tmp_path, modules, *, statistics=COUNTS, **kw):
    """A config built in Python: ``load_config`` of a YAML file without the
    ``statistics:`` section (so ``load_config`` checks nothing), then the
    section put in with ``dataclasses.replace``."""
    cfg = load_config(str(_yaml(tmp_path, statistics=None, modules=modules, **kw)))
    assert cfg.statistics is None
    return dataclasses.replace(cfg, statistics=parse_statistics(statistics, tmp_path))


def _info(path):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(path)])
    assert rc == 0
    return buf.getvalue()


def _spy_refusals(monkeypatch):
    """Wrap ``kelp.statistics.collection._config_refusals``; returns the list
    of the ``(declared, expiry)`` keywords of every call."""
    import kelp.statistics.collection as collection
    real = collection._config_refusals
    calls = []

    def spy(*args, **kwargs):
        calls.append((kwargs.get("declared"), kwargs.get("expiry")))
        return real(*args, **kwargs)

    monkeypatch.setattr(collection, "_config_refusals", spy)
    return calls


def test_load_config_refuses_unhandled_item(tmp_path, sandbox):
    """A YAML file with modules that declare SURFACED and an ``along_path``
    item is refused by ``load_config``, naming the item and the status; the
    same file with ``counts`` only loads (the section of earlier versions
    was refused as a whole next to a module status: red there).

    Mutant: the ``check_statuses`` call of ``load_config`` removed: red."""
    with pytest.raises(ValueError, match=REFUSAL):
        load_config(str(_yaml(tmp_path / "a", statistics=ALONG, modules=SURFACED)))
    cfg = load_config(str(_yaml(tmp_path / "b", modules=SURFACED)))
    assert cfg.statistics is not None and cfg.modules == SURFACED
    with pytest.raises(ValueError, match=r"does not handle the statuses surfaced, settled of"):
        load_config(str(_yaml(tmp_path / "c", statistics=ALONG, modules={
            "outcomes": {"surface": "to_surfaced", "bottom": "to_settled"}})))


def test_load_config_refuses_status_list(tmp_path):
    """A YAML file without ``modules:`` whose ``counts`` item names
    ``[alive, surfaced]`` is refused by ``load_config``.

    Mutant: the check of ``load_config`` skipped without modules: red."""
    with pytest.raises(ValueError, match=LIST_REFUSAL):
        load_config(str(_yaml(tmp_path, statistics=SURFACED_LIST)))


def test_info_lines_refuses_unhandled_item(tmp_path, sandbox):
    """``kelp.statistics.config.info_lines`` of a config built in Python (it
    never passed ``load_config``'s check) with modules that declare SURFACED
    and an ``along_path`` item is refused.

    Mutant: ``_config_refusals`` without its ``check_statuses`` call: red."""
    from kelp.statistics.config import info_lines
    cfg = _built(tmp_path, SURFACED, statistics=ALONG, track_failure_reason=True)
    with pytest.raises(ValueError, match=REFUSAL):
        info_lines(cfg, None)


@pytest.mark.parametrize("modules, section, refusal", [
    (SURFACED, ALONG, REFUSAL),
    (None, SURFACED_LIST, LIST_REFUSAL),
], ids=["modules_along_path", "no_modules_status_list"])
def test_run_refuses_before_inputs(tmp_path, sandbox, modules, section, refusal):
    """``run_tracking`` of a config built in Python is refused before any
    statistics input is estimated or read and before the mesh is loaded
    (``inputs_estimate``, ``resolve_inputs`` and the reader's ``load_mesh``
    replaced by spies that fail); neither the trajectory file nor the
    statistics store exists.  Both with modules (an item they do not handle)
    and without (a status list naming SURFACED).

    Mutant: the early check of ``_run_tracking`` left under ``if
    config.modules`` (the second parameter loads the mesh first): red."""
    import kelp.statistics.collection as collection
    import kelp.statistics.config as stats_config
    from kelp.readers import get_reader
    from kelp.tracking import run_tracking

    def spy(*args, **kwargs):
        raise AssertionError("an input was read")

    cfg = _built(tmp_path, modules, statistics=section, track_failure_reason=True)
    sandbox.setattr(stats_config, "inputs_estimate", spy)
    sandbox.setattr(collection, "resolve_inputs", spy)
    sandbox.setattr(get_reader("fesom2"), "load_mesh", staticmethod(spy))
    with pytest.raises(ValueError, match=refusal):
        run_tracking(cfg)
    assert not (tmp_path / "out.nc").exists()
    assert not (tmp_path / "out_stats.zarr").exists()


@pytest.mark.parametrize("modules, section, refusal", [
    (SURFACED, ALONG, REFUSAL),
    (None, SURFACED_LIST, LIST_REFUSAL),
], ids=["modules_along_path", "no_modules_status_list"])
def test_run_refuses_before_variables_are_read(tmp_path, sandbox, modules, section, refusal):
    """``run_tracking`` of a config built in Python whose statistics section
    names a variable the dataset does not hold: the status refusal comes
    first, before the variable is looked up in the forcing (and before the
    mesh, the dataset or the seeds are read).

    Mutant: the check only in the run's statistics builder (the message
    names the missing variable): red."""
    from kelp.tracking import run_tracking
    cfg = _built(tmp_path, modules, statistics=dict(section, variables=["not_in_the_dataset"]),
                 track_failure_reason=True)
    with pytest.raises(ValueError, match=refusal):
        run_tracking(cfg)
    assert not (tmp_path / "out.nc").exists()


def test_build_refuses_unhandled_item(tmp_path, sandbox):
    """``build_statistics_set`` of a config whose modules declare SURFACED
    and whose section holds an ``along_path`` item is refused, and the store
    path does not exist; the ``counts`` section alone is built.

    Mutant: ``_config_refusals`` without its ``check_statuses`` call: red."""
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    store = tmp_path / "s.zarr"
    with pytest.raises(ValueError, match=REFUSAL):
        synth.stats_for(ALONG, case, tmp_path, n_particles=2, planned_steps=4,
                        numerics=numerics, output_path=str(store), modules=SURFACED)
    assert not store.exists()
    s = synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=4,
                        numerics=numerics, modules=SURFACED)
    assert s.declared == (int(S.SURFACED),)


def test_config_refusals_receive_declared(tmp_path, sandbox):
    """During an accepted ``run_tracking`` with modules that declare SURFACED
    and ``time.max_age_days``, every call of ``collection._config_refusals``
    carries the run's declared codes and ``expiry=True``: one from the run's
    statistics builder, one from ``build_statistics_set``.

    Mutant: the run's statistics builder calling ``_config_refusals``
    without ``declared=`` (or ``expiry=``): red."""
    from kelp.tracking import run_tracking
    cfg = load_config(str(_yaml(tmp_path, modules=SURFACED, track_failure_reason=True,
                                max_age_days=TWO_STEPS_DAYS)))
    calls = _spy_refusals(sandbox)
    run_tracking(cfg)
    assert (tmp_path / "out_stats.zarr").exists()
    assert len(calls) == 2, calls
    for declared, expiry in calls:
        assert module_statuses(declared) == (int(S.SURFACED),)
        assert expiry is True


def test_info_lines_passes_declared_and_expiry(tmp_path, sandbox):
    """``kelp info`` (the CLI, through ``info_lines``) of a config with
    modules that declare SURFACED, ``time.max_age_days`` and a ``counts``
    item ``[alive, expired]`` prints its lines, and the ``_config_refusals``
    call carries the declared codes and ``expiry=True``; the same config
    built in Python without ``max_age_days`` is refused by ``info_lines``
    for ``'expired'``.

    Mutants: ``expiry=`` dropped at the ``info_lines`` caller (``'expired'``
    refused in the first half): red; ``declared=`` dropped there (the
    recorded call): red."""
    from kelp.statistics.config import info_lines
    section = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                         "grid": "g", "status": ["alive", "expired"]}]}
    path = _yaml(tmp_path / "a", statistics=section, modules=SURFACED,
                 track_failure_reason=True, max_age_days=TWO_STEPS_DAYS)
    calls = _spy_refusals(sandbox)
    out = _info(path)
    assert ITEM_LINE in out.splitlines()
    assert calls
    for declared, expiry in calls:
        assert module_statuses(declared) == (int(S.SURFACED),)
        assert expiry is True

    cfg = _built(tmp_path / "b", SURFACED, statistics=section, track_failure_reason=True)
    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.status: 'expired' is not a "
                       r"status of this run; valid: alive, beached, surfaced \(expired needs "
                       r"time\.max_age_days\)"):
        info_lines(cfg, None)


def test_config_refusals_defaults(tmp_path):
    """``_config_refusals(stats, mode, numerics, ds)`` without the new
    keywords accepts a section of earlier versions, and refuses a status list
    the defaults (no modules, no maximum age) cannot hold."""
    from kelp.statistics.collection import _config_refusals
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    for status in ("alive", "alive_and_beached", ["alive", "beached"]):
        sec = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                         "grid": "g", "status": status}]}
        _config_refusals(parse_statistics(sec, tmp_path), case.mode, numerics, case.ds)
    with pytest.raises(ValueError, match=LIST_REFUSAL):
        _config_refusals(parse_statistics(SURFACED_LIST, tmp_path), case.mode, numerics,
                         case.ds)


def _direct(case, numerics, init, stats, modules, **kw):
    """A direct call whose set must not begin (``stats.update`` and
    ``stats.begin`` replaced by spies that fail)."""
    def spy(*args, **kwargs):
        raise AssertionError("statistics set used")

    stats.update = spy
    stats.begin = spy
    return synth.run(case, init, numerics, n_steps=3, stats=stats, preflight=False,
                     modules=modules, **kw)


def test_direct_call_checks_the_set(tmp_path, sandbox):
    """A direct ``run_single_realization`` call with a statistics set:

    * a set built without modules, a call with modules that declare SURFACED:
      refused before the set is used;
    * a set built with that modules section, a call with ``modules=None``:
      refused;
    * the same section on both sides: the run writes its store;
    * a set constructed by hand (``StatisticsSet(..., declared=())``) whose
      ``counts`` item names ``[alive, expired]``, a call without modules and
      without ``max_age_steps``: refused by the section check.

    Mutants: the body of earlier versions (the section checked only next to
    module statuses; the first case accepted): red; the section check gated
    on the module statuses (the hand-built case accepted): red."""
    from kelp.statistics.collection import StatisticsSet, resolve_inputs
    from kelp.statistics.base import ITEM_TYPES

    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    init = make_state(np.array([4.2, 4.6]), np.array([4.4, 4.4]))
    init = init.replace(status=np.full(2, int(S.ALIVE), dtype=np.int32),
                        failure_reason=np.zeros(2, dtype=np.int8))
    surfaced = outcomes_resolved(surface="to_surfaced")

    plain = synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=3,
                            numerics=numerics, output_path=str(tmp_path / "a.zarr"))
    assert plain.declared == ()
    with pytest.raises(ValueError, match=(
            r"^run_single_realization: the statistics set was built for the module statuses "
            r"none, but the modules of this run declare surfaced; valid: a set built by "
            r"build_statistics_set from the configuration whose modules section this run "
            r"uses \(modules=kelp\.engine\.registry\.resolve_config\(config\)\)$")):
        _direct(case, numerics, init, plain, surfaced)
    assert not (tmp_path / "a.zarr").exists()

    built = synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=3,
                            numerics=numerics, output_path=str(tmp_path / "b.zarr"),
                            modules=SURFACED)
    assert built.declared == (int(S.SURFACED),)
    with pytest.raises(ValueError, match=r"built for the module statuses surfaced, but the "
                       r"modules of this run declare none"):
        _direct(case, numerics, init, built, None)
    assert not (tmp_path / "b.zarr").exists()

    same = synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=3,
                           numerics=numerics, output_path=str(tmp_path / "c.zarr"),
                           modules=SURFACED)
    synth.run(case, init, numerics, n_steps=3, stats=same, modules=surfaced)
    assert (tmp_path / "c.zarr").exists()

    cfg = parse_statistics({"grids": GRID, "items": [
        {"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
         "status": ["alive", "expired"]}]}, tmp_path)
    inputs = resolve_inputs(cfg)
    items = {it.name: ITEM_TYPES[it.type](it, inputs) for it in cfg.items}
    by_hand = StatisticsSet(cfg, inputs, items, store_path=str(tmp_path / "d.zarr"),
                            n_particles=2, particle_offset=0, planned_steps=3,
                            start_step_i=0, realization_id=0, temporal_interp=True,
                            restart=None, declared=())
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.status: 'expired' is not "
                       r"a status of this run; valid: alive, beached \(expired needs "
                       r"time\.max_age_days\)$"):
        _direct(case, numerics, init, by_hand, None)
    assert not (tmp_path / "d.zarr").exists()


def test_flag_set_like_expiry(tmp_path, sandbox):
    """``build_statistics_set`` with modules that declare SURFACED and a
    maximum age: the set, every item and the end record carry ``declared ==
    (6,)`` (next to ``expiry``); without modules, and with modules that
    declare no module status, all ``()``.

    Mutants: each of the three assignments removed (the item flag, the set's
    keyword, the end record's keyword): red."""
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    section = {"grids": GRID, "end_record": True, "windows": {"day": {"every_days": 1}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
                          "status": ["alive", "surfaced"]},
                         {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"},
                         {"name": "b", "type": "budget", "by": ["window"], "window": "day"}]}
    s = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=3,
                        numerics=numerics, modules=SURFACED,
                        time=TimeConfig(max_age_days=TWO_STEPS_DAYS))
    assert s.declared == (int(S.SURFACED),) and s.expiry is True
    assert [s.item(n).declared for n in ("n", "f", "b")] == [(6,)] * 3
    assert all(s.item(n).expiry is True for n in ("n", "f", "b"))
    assert s._records._declared == (6,) and s._records.expiry is True

    plain = dict(section, items=[dict(section["items"][0], status="alive"),
                                 *section["items"][1:]])
    for modules in (None, {"outcomes": {"proposals": [["alive", "none"]]}}, {"probe": {}}):
        s = synth.stats_for(plain, case, tmp_path, n_particles=2, planned_steps=3,
                            numerics=numerics, modules=modules)
        assert s.declared == () and s._records._declared == ()
        assert [s.item(n).declared for n in ("n", "f", "b")] == [()] * 3


def test_hand_helper_sets_declared(tmp_path, sandbox):
    """The shared helper ``tests._status_stats.hand`` builds sets whose
    ``declared`` codes are those of its modules section, in 2-D and 3-D,
    and ``drive_steps`` carries depths and reasons to the post-hook state.

    Mutant: ``hand`` dropping its ``modules`` keyword: red."""
    from tests import _status_stats as ss
    section = {"grids": GRID, "end_record": True,
               "items": [{"name": "f", "type": "failures", "by": ["cell"], "grid": "g"}]}
    want = {"SURFACED_ONLY": (6,), "RETIRED_ONLY": (8,), "ALL_THREE": (6, 7, 8)}
    for three_d in (False, True):
        for name, codes in want.items():
            d = tmp_path / f"{name}_{three_d}"
            stats, init = ss.hand(d, section, [4.2, 4.6], [4.4, 4.4], [0, 1],
                                  modules=getattr(ss, name), three_d=three_d,
                                  track_reason=True, max_age_steps=3,
                                  z=[5.0, 12.0] if three_d else None)
            assert stats.declared == codes and stats.item("f").declared == codes
            assert stats._records._declared == codes and stats.expiry is True
            assert init.failure_reason is not None and init.failure_reason.dtype == np.int8
            assert list(init.status) == [int(S.ALIVE), int(S.NOT_RELEASED)]
            assert list(init.z) == ([5.0, 12.0] if three_d else [0.0, 0.0])
            seen = []
            stats.update = lambda prev, state, g: seen.append((prev, state, g))
            ss.drive_steps(stats, init, [
                {"lon": [4.2, 4.6], "lat": [4.4, 4.4], "status": [1, 4]},
                {"lon": [4.3, 4.6], "lat": [4.4, 4.4], "status": [6, 1],
                 "z": [0.0, 11.0], "reason": [3, 0]}])
            (p0, s0, g0), (p1, s1, g1) = seen
            assert (g0, g1) == (0, 1)
            assert list(p1.status) == [int(S.ALIVE), int(S.ALIVE)]  # released at step 1
            assert list(s1.status) == [int(S.SURFACED), int(S.ALIVE)]
            assert list(s1.z) == [0.0, 11.0] and list(s1.failure_reason) == [3, 0]
    stats, init = ss.hand(tmp_path / "none", section, [4.2], [4.4], [0])
    assert stats.declared == () and init.failure_reason is None
    with pytest.raises(ValueError, match="drive_steps: a step gives 'reason'"):
        ss.drive_steps(stats, init, [{"lon": [4.2], "lat": [4.4], "status": [1],
                                      "reason": [0]}])


def _set_mode(yaml_path, out_name, *, statistics=None, modules="keep"):
    """A second configuration beside ``yaml_path`` (same files): its output
    ``out_name``, its statistics section and modules section as given
    (``"keep"`` keeps the first's; None removes the key)."""
    path = Path(yaml_path)
    doc = yaml.safe_load(path.read_text())
    doc["data"]["output_path"] = str(path.parent / out_name)
    if statistics is not None:
        doc["statistics"] = statistics
    if modules != "keep":
        if modules is None:
            doc.pop("modules", None)
        else:
            doc["modules"] = modules
    new = path.parent / f"{Path(out_name).stem}.yaml"
    new.write_text(yaml.safe_dump(doc, sort_keys=False))
    return new


def test_groups_key_covers_modules(tmp_path, sandbox):
    """A two-pass groups run: the first pass with a module that declares no
    module status and the end record, ``write_groups`` of its ``end_status``;
    the second pass with ``statistics.groups``:

    * the same ``modules`` section: accepted;
    * another ``modules`` section: refused before any output, the message
      naming the modules section;
    * no ``modules:``: refused too;

    and the key of a compatibility record without ``modules`` is the hash of
    its ``run``, ``resolved`` and ``data_stat`` sections alone (the key of
    earlier versions), so groups files of runs without modules stay valid.

    Mutants: ``modules`` left out of the key (the second and third cases
    accepted): red; the section always added (an empty one without
    modules; the key of earlier versions changes): red."""
    from kelp.statistics.analysis import write_groups
    from kelp.statistics.groups import trajectory_key
    from kelp.statistics.read import open_statistics
    from kelp.tracking import run_tracking

    mods = {"outcomes": {"proposals": [["alive", "none"]]}}
    first = {"grids": GRID, "end_record": True, "items": [
        {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    path1 = _yaml(tmp_path, statistics=first, modules=mods, track_failure_reason=True)
    run_tracking(load_config(str(path1)))
    res = open_statistics(str(tmp_path / "out_stats.zarr"))
    groups = tmp_path / "groups.nc"
    write_groups(str(groups), res, res.table("_set")["end_status"].values)

    second = {"grids": GRID, "groups": {"file": str(groups), "var": "group"}, "items": [
        {"name": "n", "type": "counts", "by": ["cell", "group"], "grid": "g"}]}
    ok = _set_mode(path1, "same.nc", statistics=second)
    run_tracking(load_config(str(ok)))
    assert (tmp_path / "same_stats.zarr").exists()

    other = {"outcomes": {"proposals": [["alive", "none"], ["beached", "none"]]}}
    for name, modules in (("other.nc", other), ("none.nc", None)):
        cfg = _set_mode(path1, name, statistics=second, modules=modules)
        with pytest.raises(ValueError, match=(
                r"^statistics\.groups: the file was written for another flow setup \(the mesh, "
                r"the velocity stores, the step, the integrator, diffusion, beaching, the "
                r"rotation or the modules section differ\); valid: the groups file of a first "
                r"pass with this flow setup$")):
            run_tracking(load_config(str(cfg)))
        stem = Path(name).stem
        assert not (tmp_path / f"{stem}_stats.zarr").exists()
        assert not (tmp_path / name).exists()

    compat = res.attrs["compat"]
    assert "modules" in compat
    bare = {k: v for k, v in compat.items() if k != "modules"}
    key_bare = trajectory_key(bare)
    assert key_bare != trajectory_key(compat)
    # the key of earlier versions: the three sections alone, as they hash them
    from kelp.statistics.merge import JOB_TIME_KEYS
    run = json.loads(bare["run"]["text"])
    assert run["time"].get("max_age_days") is None
    assert not run["numerics"].get("beaching", {}).get("enabled")
    for k in JOB_TIME_KEYS:
        run["time"].pop(k, None)
    run.get("mode", {}).pop("sample_vars", None)
    run.get("numerics", {}).pop("sample_interp", None)
    run.get("data", {}).pop("ncinput_scalars", None)
    resolved = json.loads(bare["resolved"]["text"])
    resolved.pop("sample_interp", None)
    resolved.pop("kelp_version", None)
    data_stat = json.loads(bare["data_stat"]["text"])
    data_stat.pop("data.ncinput_scalars", None)
    text = json.dumps({"run": run, "resolved": resolved, "data_stat": data_stat},
                      sort_keys=True, separators=(",", ":"), default=str)
    assert key_bare == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_accepted_with_module_statuses(tmp_path, sandbox):
    """A configured 3-D run with modules that declare SURFACED and particles
    made SURFACED after the steps (the test injector) next to ``budget``,
    ``counts`` (``[alive, surfaced]`` and ``alive_and_beached``),
    ``failures``, ``snapshots``, ``crossings``, ``horizon_crossings``,
    ``face_transports``, ``sums`` and the end record completes and writes its
    statistics store.

    Mutant: the body that refused every section next to a module status: red."""
    import copy

    import xarray as xr

    from tests import _gen_golden_stores as gen

    stats = copy.deepcopy(gen._STATS_STATUS)
    for item in stats["items"]:
        if item["name"] == "cells":
            item["status"] = ["alive", "surfaced"]
    assert {it["type"] for it in stats["items"]} >= {
        "budget", "counts", "failures", "snapshots", "crossings", "horizon_crossings",
        "face_transports", "sums"} and stats["end_record"] is True
    inject_statuses(sandbox, ("surfaced", lambda lon, lat, z: lat < 4.3))
    paths = gen._status_items_zlevel_run(tmp_path, stats=stats, modules=SURFACED)
    with xr.open_dataset(paths["traj"]) as ds:
        assert (ds["status"].values == int(S.SURFACED)).any()
    store = paths["stats"]
    assert Path(store).exists()
    from kelp.statistics.read import open_statistics
    res = open_statistics(str(store))
    assert set(res.items) >= {"bgt", "wet", "cells", "lost", "at_age", "sec", "h", "faces"}


@pytest.mark.parametrize("modules", [
    {"probe": {}},
    {"outcomes": {"proposals": [["alive", "none"]]}},
], ids=["probe", "proposes_alive"])
@pytest.mark.parametrize("route", ["yaml", "python"])
def test_accepted_without_module_statuses(tmp_path, sandbox, modules, route):
    """Modules that declare no module status (the Probe module; a module that
    only proposes ``(alive, none)``) next to a ``statistics:`` section: the
    config loads, ``kelp info`` prints the statistics lines (the CLI for a
    YAML file, ``info_lines`` for a config built in Python) and the run writes
    its trajectory file and its statistics store.

    Mutant: ``check_statuses`` refusing every run with modules: red."""
    from kelp.statistics.config import info_lines
    from kelp.tracking import run_tracking

    if route == "yaml":
        path = _yaml(tmp_path, modules=modules, track_failure_reason=True)
        cfg = load_config(str(path))
        assert ITEM_LINE in _info(path).splitlines()
    else:
        cfg = _built(tmp_path, modules, track_failure_reason=True)
        assert ITEM_LINE in info_lines(cfg, None)
    assert cfg.statistics is not None and cfg.modules == modules
    run_tracking(cfg)
    assert (tmp_path / "out.nc").exists()
    assert (tmp_path / "out_stats.zarr").exists()


def test_no_registry_without_modules(tmp_path):
    """Without a ``modules`` section, ``load_config``, then
    ``kelp.statistics.config.info_lines`` and ``build_statistics_set`` of a
    config with a ``statistics:`` section whose ``counts`` item names
    ``[alive, beached]`` leave the module registry and ``kelp.api``
    unimported, in a fresh interpreter (of ``kelp.engine`` only the status
    codes, which the statistics items import).

    Mutant: ``declared_of`` importing the registry before it tests
    ``config.modules``: red."""
    section = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                         "grid": "g", "status": ["alive", "beached"]}]}
    path = _yaml(tmp_path, statistics=section)
    code = ("import sys\n"
            "from kelp.core.config import load_config\n"
            "from kelp.statistics.collection import build_statistics_set\n"
            "from kelp.statistics.config import info_lines\n"
            "from tests import _stats_synth as synth\n"
            f"cfg = load_config({str(path)!r})\n"
            "assert cfg.statistics is not None and not cfg.modules\n"
            "assert cfg.statistics.items[0].options['status'] == 'alive_and_beached'\n"
            "lines = info_lines(cfg, None)\n"
            "case = synth.case_2d(n_time=8)\n"
            "s = build_statistics_set(cfg, case.mesh, case.ds, n_particles=6,\n"
            "                         particle_offset=0, planned_steps=6)\n"
            "assert s.declared == ()\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[:2] == ['kelp', 'api']\n"
            "                or (m.startswith('kelp.engine.') and m != 'kelp.engine.status'))\n"
            "print('LINES', bool(lines), 'SET', type(s).__name__, 'LOADED', loaded)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "LINES True SET StatisticsSet LOADED []" in out.stdout, (out.stdout, out.stderr)
