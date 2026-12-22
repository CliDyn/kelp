"""The in-run statistics next to modules that declare a module status.

The statistics items of this version of KELP know the statuses 1-5 only, so a
``statistics:`` section next to modules that declare SURFACED, SETTLED or
RETIRED (a boundary outcome other than ``clamp_alive``, or a proposal of such
a status) is refused on every route to a statistics store: ``load_config``,
``kelp.statistics.config.info_lines`` (a config built in Python),
``run_tracking`` before any statistics input is read, ``build_statistics_set``
and a direct ``run_single_realization`` call with ``stats`` and ``modules``.
Modules that declare no such status (the Probe module, a module that only
proposes ``(alive, none)``) are accepted, and a run without a ``modules``
section never imports the module registry.

Each test names in its docstring the faulty implementation (mutant) that turns
it red.
"""
from __future__ import annotations

import dataclasses
import io
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import NumericsConfig, load_config
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import make_state
from kelp.engine import registry
from kelp.statistics.config import parse_statistics
from tests import _stats_synth as synth
from tests._module_probe import Outcomes, Probe, outcomes_resolved, with_modules

REPO = Path(__file__).resolve().parents[1]
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
SURFACED = {"outcomes": {"surface": "to_surfaced"}}
ITEM_LINE = "    item n (counts, by [cell]): 64 bins, 520 B"
REFUSAL = (r"statistics: this run's modules declare the statuses surfaced, which the in-run "
           r"statistics of this version of KELP do not handle; valid: a run without the "
           r"statistics: section, or modules that state no boundary outcome and propose no "
           r"such status")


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


def test_load_config_refuses_module_statuses(tmp_path, sandbox):
    """A YAML file with ``modules: {outcomes: {surface: to_surfaced}}`` and a
    ``statistics:`` section is refused by ``load_config``, naming the declared
    status; without the ``statistics:`` section it loads; with ``bottom:
    to_settled`` as well both statuses are named.

    Mutant: the ``check_statuses`` call of ``load_config`` removed (the config
    loads): red."""
    with pytest.raises(ValueError, match=REFUSAL):
        load_config(str(_yaml(tmp_path / "a", modules=SURFACED)))
    cfg = load_config(str(_yaml(tmp_path / "b", statistics=None, modules=SURFACED)))
    assert cfg.statistics is None and cfg.modules == SURFACED
    with pytest.raises(ValueError, match=r"declare the statuses surfaced, settled, which"):
        load_config(str(_yaml(tmp_path / "c", modules={
            "outcomes": {"surface": "to_surfaced", "bottom": "to_settled"}})))


def test_info_lines_refuses_module_statuses(tmp_path, sandbox):
    """``kelp.statistics.config.info_lines`` of a config built in Python (it
    never passed ``load_config``'s check) is refused, naming ``surfaced``.

    Mutant: the ``check_statuses`` call of ``info_lines`` removed (the lines
    are printed): red."""
    from kelp.statistics.config import info_lines
    cfg = _built(tmp_path, SURFACED, track_failure_reason=True)
    with pytest.raises(ValueError, match=REFUSAL):
        info_lines(cfg, None)


def test_run_refuses_before_inputs(tmp_path, sandbox):
    """``run_tracking`` of a config built in Python is refused with the
    statistics message before any statistics input is estimated or read
    (``inputs_estimate`` and ``resolve_inputs`` replaced by spies that fail),
    and neither the trajectory file nor the statistics store exists.

    Mutant: the early ``check_statuses`` call of ``_run_tracking`` and the
    one of ``_build_run_statistics`` removed (the spy's AssertionError comes
    first): red."""
    import kelp.statistics.collection as collection
    import kelp.statistics.config as stats_config
    from kelp.tracking import run_tracking

    def spy(*args, **kwargs):
        raise AssertionError("statistics inputs read")

    sandbox.setattr(stats_config, "inputs_estimate", spy)
    sandbox.setattr(collection, "resolve_inputs", spy)
    cfg = _built(tmp_path, SURFACED, track_failure_reason=True)
    with pytest.raises(ValueError, match=REFUSAL):
        run_tracking(cfg)
    assert not (tmp_path / "out.nc").exists()
    assert not (tmp_path / "out_stats.zarr").exists()


def test_run_refuses_before_variables_are_read(tmp_path, sandbox):
    """``run_tracking`` of a config built in Python whose statistics section
    names a variable the dataset does not hold: the statistics refusal of the
    module statuses comes first, before the variable is looked up in the
    forcing (and before the mesh, the dataset or the seeds are read).

    Mutant: the check only in ``_build_run_statistics`` (the message names
    the missing variable): red."""
    from kelp.tracking import run_tracking
    section = dict(COUNTS, variables=["not_in_the_dataset"])
    cfg = _built(tmp_path, SURFACED, statistics=section, track_failure_reason=True)
    with pytest.raises(ValueError, match=REFUSAL):
        run_tracking(cfg)
    assert not (tmp_path / "out.nc").exists()


def test_build_refuses_module_statuses(tmp_path, sandbox):
    """``build_statistics_set`` of a config whose modules declare SURFACED is
    refused naming ``surfaced``, and the store path does not exist.

    Mutant: the ``check_statuses`` call of ``build_statistics_set`` removed
    (the set is built): red."""
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    store = tmp_path / "s.zarr"
    with pytest.raises(ValueError, match=REFUSAL):
        synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=4,
                        numerics=numerics, output_path=str(store), modules=SURFACED)
    assert not store.exists()


def test_direct_call_refuses_statistics(tmp_path, sandbox):
    """A direct ``run_single_realization`` call with a statistics set (built
    without modules) and modules that declare SURFACED is refused before the
    set begins (``stats.begin`` replaced by a spy that fails) and before any
    record; the statistics store does not exist.  The same call with modules
    that declare no module status (proposals ``(alive, none)``) runs.

    Mutant: the statistics check of ``run_single_realization`` removed (the
    spy's AssertionError): red."""
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    init = make_state(np.array([4.2, 4.6]), np.array([4.4, 4.4]))
    init = init.replace(status=np.array([int(S.SURFACED), int(S.ALIVE)], dtype=np.int32),
                        failure_reason=np.zeros(2, dtype=np.int8))
    store = tmp_path / "s.zarr"
    stats = synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=3,
                            numerics=numerics, output_path=str(store))

    def spy(*args, **kwargs):
        raise AssertionError("statistics set begun")

    stats.begin = spy
    with pytest.raises(ValueError, match=REFUSAL):
        synth.run(case, init, numerics, n_steps=3, stats=stats, preflight=False,
                  modules=outcomes_resolved(surface="to_surfaced"))
    assert not store.exists()

    alive = init.replace(status=np.full(2, int(S.ALIVE), dtype=np.int32))
    store2 = tmp_path / "s2.zarr"
    stats2 = synth.stats_for(COUNTS, case, tmp_path, n_particles=2, planned_steps=3,
                             numerics=numerics, output_path=str(store2))
    out = synth.run(case, alive, numerics, n_steps=3, stats=stats2,
                    modules=outcomes_resolved(proposals=[("alive", "none")]))
    assert out["record"].to_arrays()["status"].shape[1] == 2
    assert store2.exists()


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
    config with a ``statistics:`` section leave the module registry and
    ``kelp.api`` unimported, in a fresh interpreter (of ``kelp.engine`` only
    the status codes, which the statistics items import).

    Mutant: ``declared_of`` importing the registry before it tests
    ``config.modules``: red."""
    path = _yaml(tmp_path)
    code = ("import sys\n"
            "from kelp.core.config import load_config\n"
            "from kelp.statistics.collection import build_statistics_set\n"
            "from kelp.statistics.config import info_lines\n"
            "from tests import _stats_synth as synth\n"
            f"cfg = load_config({str(path)!r})\n"
            "assert cfg.statistics is not None and not cfg.modules\n"
            "lines = info_lines(cfg, None)\n"
            "case = synth.case_2d(n_time=8)\n"
            "s = build_statistics_set(cfg, case.mesh, case.ds, n_particles=6,\n"
            "                         particle_offset=0, planned_steps=6)\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[:2] == ['kelp', 'api']\n"
            "                or (m.startswith('kelp.engine.') and m != 'kelp.engine.status'))\n"
            "print('LINES', bool(lines), 'SET', type(s).__name__, 'LOADED', loaded)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "LINES True SET StatisticsSet LOADED []" in out.stdout, (out.stdout, out.stderr)
