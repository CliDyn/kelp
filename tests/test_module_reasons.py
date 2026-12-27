"""Failure reasons tracked when the modules need them.

A run tracks failure reasons (``state.failure_reason``, the trajectory
variable ``failure_reason``, the restart's ``restart_failure_reason``) under
``mode.track_failure_reason``, or when its modules need them
(``ResolvedModules.needs_reasons``: a boundary outcome, a non-empty list of
proposals, or a kernel that reads a reason).  One rule,
``kelp.resume.effective_track_failure_reason``, gives that value to the
allocation in ``run_tracking``, to the run record's
``resolved.track_failure_reason`` (and so to the statistics compatibility
record) and to the ``kelp info`` estimate of the end record; the user's value
stays under ``run.mode.track_failure_reason``.  A direct call whose modules
need reasons with an initial state without ``failure_reason`` is refused.

Each test names in its docstring the faulty implementation (mutant) that
turns it red.
"""
from __future__ import annotations

import dataclasses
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

from kelp.core.mesh import find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason, make_state
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.resume import effective_track_failure_reason
from tests._info_refusal import refusal
from tests import _resume_helpers as rh
from tests import _stats_synth as synth
from tests._module_probe import (Outcomes, Probe, inject_statuses, outcomes_resolved,
                                 with_modules)

REPO = Path(__file__).resolve().parents[1]
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS_END = {"grids": GRID, "end_record": True,
              "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
SURFACED = {"outcomes": {"surface": "to_surfaced"}}
PROPOSALS = {"outcomes": {"proposals": [["alive", "none"]]}}
PROBE = {"probe": {}}
#: The injector rule of the resumed runs: two particles start east of it,
#: one crosses it after the cut at step 3.
EAST = 4.95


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
    """The 2-D configured case (default mode) as YAML, with a ``modules:``
    section when ``modules`` is given."""
    cfg = synth.case_2d_yaml(tmp_path, ext=ext, statistics=statistics, **kw)
    if modules is not None:
        with_modules(cfg, modules)
    return cfg


def _attrs(path):
    path = Path(path)
    if path.suffix == ".zarr":
        import zarr
        return dict(zarr.open_group(str(path), mode="r").attrs)
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return {k: ds.getncattr(k) for k in ds.ncattrs()}


def _variables(path):
    path = Path(path)
    if path.suffix == ".zarr":
        import zarr
        return set(zarr.open_group(str(path), mode="r").array_keys())
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return set(ds.variables)


def _info(cfg):
    from kelp.cli.main import main
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg)])
    assert rc == 0
    return buf.getvalue()


def _state(mesh, lon, lat, status, *, reasons):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    st = st.replace(status=np.asarray([int(s) for s in status], dtype=np.int32),
                    nearest_node=find_nearest_nodes(mesh, st.lon, st.lat))
    if reasons:
        st = st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8))
    return st


class _NoWriter:
    """A writer that fails on any use: a refusal must come before any output."""
    n_particles = 0

    def __getattr__(self, name):
        raise AssertionError(f"writer.{name} used before the refusal")


def _direct(case, init, *, n_steps, writer=None, **kw):
    from kelp.core.config import NumericsConfig
    from kelp.tracking import run_single_realization
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    return run_single_realization(
        case.mesh, case.ds, case.reader, init, case.mode, numerics,
        start_time_idx=0, n_steps=n_steps, n_time_total=int(case.ds.sizes["time"]),
        temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
        writer=writer, **kw)


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

def test_effective_value_both_ways(tmp_path, sandbox):
    """False without modules, also with ``modules: {}``, and then no part of
    ``kelp.engine`` is imported by the rule, by the run record's ``resolved``
    section or by ``kelp info`` (a fresh interpreter); True under
    ``mode.track_failure_reason``, for ``surface: to_surfaced`` and for the
    proposals ``[[alive, none]]``; False for the Probe module.  A passed
    ``run_modules`` wins over the configuration (``None`` gives the mode's
    value).

    Mutants: the rule reads only the mode (the module cases are False): red;
    the registry imported before the emptiness check (the fresh interpreter
    loads ``kelp.engine.registry``): red."""
    base = synth.case_2d_config(tmp_path / "a")
    assert effective_track_failure_reason(base) is False
    assert effective_track_failure_reason(dataclasses.replace(base, modules={})) is False
    # a config object without the attribute, or with None (AppConfig itself turns None into {})
    from types import SimpleNamespace
    assert effective_track_failure_reason(SimpleNamespace(mode=base.mode, modules=None)) is False
    assert effective_track_failure_reason(SimpleNamespace(mode=base.mode)) is False
    moded = synth.case_2d_config(tmp_path / "b", track_failure_reason=True)
    assert effective_track_failure_reason(moded) is True
    surf = dataclasses.replace(base, modules=SURFACED)
    props = dataclasses.replace(base, modules=PROPOSALS)
    probe = dataclasses.replace(base, modules=PROBE)
    assert effective_track_failure_reason(surf) is True
    assert effective_track_failure_reason(props) is True
    assert effective_track_failure_reason(probe) is False
    # the passed run_modules wins over the configuration
    assert effective_track_failure_reason(surf, None) is False
    assert effective_track_failure_reason(dataclasses.replace(moded, modules=PROBE), None) is True
    assert effective_track_failure_reason(probe, outcomes_resolved(surface="to_surfaced")) is True
    assert effective_track_failure_reason(surf, registry.resolve_config(probe)) is False

    cfg = _case(tmp_path / "c", ".zarr", statistics=COUNTS_END)
    assert "modules" not in yaml.safe_load(cfg.read_text())
    code = ("import sys\n"
            "from kelp import resume\n"
            "from kelp.cli.main import main\n"
            "from kelp.core.config import load_config\n"
            f"cfg = load_config({str(cfg)!r})\n"
            "eff = resume.effective_track_failure_reason(cfg)\n"
            "res = resume.run_sections(cfg, object(), skip={})['resolved']\n"
            f"rc = main(['info', {str(cfg)!r}])\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[:2] == ['kelp', 'api']\n"
            "                or (m.startswith('kelp.engine.') and m != 'kelp.engine.status'))\n"
            "print('RC', rc, 'EFF', eff, res['track_failure_reason'], 'LOADED', loaded)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "    end record: 37 B per particle" in out.stdout.splitlines(), out.stdout
    assert "RC 0 EFF False False LOADED []" in out.stdout, (out.stdout, out.stderr)


# ---------------------------------------------------------------------------
# the allocation
# ---------------------------------------------------------------------------

def test_allocation_with_needs_reasons(tmp_path, sandbox):
    """``surface: to_surfaced`` with the default mode: the trajectory store has
    ``failure_reason``, the restart ``restart_failure_reason``, and
    ``load_restart(...)["state"].failure_reason`` is an int8 array.

    Mutant: the allocation keyed on ``mode.track_failure_reason`` alone (the
    run is refused by the direct-call check, so no store): red."""
    import netCDF4
    from kelp.writers import load_restart
    cfg = _case(tmp_path, modules=SURFACED)
    assert yaml.safe_load(cfg.read_text())["mode"].get("track_failure_reason", False) is False
    rh.uncut(cfg)
    assert "failure_reason" in _variables(tmp_path / "out.nc")
    restart = tmp_path / "out_restart.nc"
    with netCDF4.Dataset(str(restart)) as ds:
        assert "restart_failure_reason" in ds.variables
    fr = load_restart(str(restart))["state"].failure_reason
    assert isinstance(fr, np.ndarray) and fr.dtype == np.int8 and fr.shape == (6,)


def test_no_allocation_for_probe(tmp_path, sandbox):
    """The Probe module (no outcome, no proposal) with the default mode: no
    ``failure_reason`` variable, and the trajectory store equals the store of
    the same configuration without ``modules`` bit for bit, except the
    ``modules`` and ``modules_record`` attributes.

    Mutant: the allocation for every run with modules (``failure_reason``
    present): red."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = _case(tmp_path)
    plain = load_config(str(cfg))
    run_tracking(plain)
    ref = tmp_path / "ref.nc"
    (tmp_path / "out.nc").rename(ref)
    with_modules(cfg, PROBE)
    run_tracking(load_config(str(cfg)))
    got = tmp_path / "out.nc"
    assert "failure_reason" not in _variables(got)
    ga, va = rh.read_store(got)
    gb, vb = rh.read_store(ref)
    assert ga.pop("modules") == "probe:1.0" and "modules" not in gb
    assert json.loads(ga.pop("modules_record"))["probe"]["id"] == 43
    assert ga == gb
    assert sorted(va) == sorted(vb)
    for name in va:
        assert va[name][0] == vb[name][0], name
        assert va[name][2] == vb[name][2], name
        np.testing.assert_array_equal(va[name][1], vb[name][1], err_msg=name)


# ---------------------------------------------------------------------------
# the records and the estimate
# ---------------------------------------------------------------------------

def _resolved_and_mode(record):
    return (record["resolved"]["track_failure_reason"],
            record["run"]["mode"]["track_failure_reason"])


def test_run_record_values(tmp_path, sandbox):
    """``kelp_run_record`` of the trajectory store and of the restart: with
    ``surface: to_surfaced`` ``resolved.track_failure_reason`` is true and
    ``run.mode.track_failure_reason`` false; with Probe both are false.

    Mutant: ``run_sections`` keeps the mode value (``resolved`` false with
    ``to_surfaced``): red."""
    from kelp.writers import load_restart
    for name, modules, want in (("surf", SURFACED, (True, False)),
                                ("probe", PROBE, (False, False))):
        d = tmp_path / name
        cfg = _case(d, modules=modules)
        rh.uncut(cfg)
        store = json.loads(_attrs(d / "out.nc")["kelp_run_record"])
        restart = json.loads(load_restart(str(d / "out_restart.nc"))["run_record"])
        assert _resolved_and_mode(store) == want, name
        assert _resolved_and_mode(restart) == want, name


def test_compat_record_values(tmp_path, sandbox):
    """A proposals-only module (``[[alive, none]]``, no module status) with a
    ``statistics:`` section (``counts`` and ``end_record: true``): the
    statistics root ``compat`` holds ``resolved.track_failure_reason: true``
    and ``run.mode.track_failure_reason: false``, and the end record carries
    ``end_reason``.

    Mutant: ``run_sections`` keeps the mode value (``resolved`` false): red."""
    import zarr
    from kelp.statistics.read import open_statistics
    cfg = _case(tmp_path, ".zarr", statistics=COUNTS_END, modules=PROPOSALS)
    rh.uncut(cfg)
    compat = dict(zarr.open_group(str(tmp_path / "out_stats.zarr"), mode="r").attrs)["compat"]
    assert json.loads(compat["resolved"]["text"])["track_failure_reason"] is True
    assert json.loads(compat["run"]["text"])["mode"]["track_failure_reason"] is False
    table = open_statistics(str(tmp_path / "out_stats.zarr")).table("_set")
    assert "end_reason" in table
    assert table["end_reason"].values.tolist() == [0] * 6


def test_kelp_info_estimate(tmp_path, sandbox):
    """``kelp info`` of the proposals-only configuration prints the end record
    at 38 B per particle (the reason column); with Probe at 37 B.

    Mutant: the estimate keeps the mode value (37 B for the proposals): red."""
    for name, modules, size in (("props", PROPOSALS, 38), ("probe", PROBE, 37)):
        cfg = _case(tmp_path / name, ".zarr", statistics=COUNTS_END, modules=modules)
        lines = _info(cfg).splitlines()
        assert f"    end record: {size} B per particle" in lines, (name, lines)


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_resume_keeps_reasons(tmp_path, sandbox, ext):
    """The ``to_surfaced`` run with the test injector (SURFACED east of
    ``EAST``, reason SURFACE_HIT) cut once after step 3 equals the uncut run
    bit for bit, ``failure_reason`` included, and the reasons are not all
    zero, before and after the cut.

    Mutant: the allocation keyed on ``mode.track_failure_reason`` alone (the
    first job is refused by the direct-call check; without that check it
    writes no ``failure_reason``): red."""
    inject_statuses(sandbox, ("surfaced", lambda lon, lat, z: lon >= EAST))
    cfg = _case(tmp_path, ext, modules=SURFACED)
    rh.uncut(cfg)
    ref = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref)
    assert rh.jobs(cfg, (3,)) == [75, 0]
    rh.assert_runs_equal(tmp_path, ref, label=ext)
    _, var = rh.read_store(tmp_path / f"out{ext}")
    reason, status = var["failure_reason"][1], var["status"][1]
    assert reason.dtype == np.int8
    surfaced = status == int(S.SURFACED)
    assert surfaced[:, 0].sum() == 2 and surfaced[:, -1].sum() == 3   # one switches after the cut
    np.testing.assert_array_equal(reason[surfaced], int(StatusReason.SURFACE_HIT))
    np.testing.assert_array_equal(reason[~surfaced], int(StatusReason.NONE))


def test_resume_names_the_changed_module_setting(tmp_path, sandbox):
    """A run with ``surface: to_surfaced`` cut after step 2, resumed with
    ``surface: clamp_alive`` (which needs no reasons): refused before any
    output, and the refusal names the changed module setting, not the
    resolved value that follows from it.

    Mutant: ``modules`` compared after ``resolved`` (the refusal names
    ``resolved.track_failure_reason``): red."""
    import kelp.resume
    from kelp.cli.main import main
    cfg = _case(tmp_path, modules=SURFACED)
    sandbox.setattr(kelp.resume.WallBudget, "should_stop", lambda self, g: int(g) == 2)
    assert main(["run", str(cfg), "--resume", "--max-wall", "600m"]) == kelp.resume.EXIT_BUDGET
    before = sorted(p.name for p in tmp_path.iterdir())
    with_modules(cfg, {"outcomes": {"surface": "clamp_alive"}})
    with refusal(ValueError, match=r"at modules\.outcomes\."):
        main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# ---------------------------------------------------------------------------
# the direct call
# ---------------------------------------------------------------------------

def test_direct_call_refused_without_reasons(sandbox):
    """``run_single_realization(modules=...)`` whose modules need reasons with
    an initial state without ``failure_reason`` is refused before any output
    (the writer untouched), the message naming ``mode.track_failure_reason``;
    with an int8 array it runs; the Probe module with no array runs.  An
    undeclared module status in the state is refused first.

    Mutant: the refusal removed (the first call starts and uses the writer):
    red; the refusal before the check of the undeclared statuses (the last
    call names the reasons): red."""
    case = synth.case_2d(n_time=6)
    lon, lat = [4.2, 4.6], [4.4, 4.4]
    bare = _state(case.mesh, lon, lat, [S.ALIVE, S.ALIVE], reasons=False)
    mods = outcomes_resolved(surface="to_surfaced")
    assert mods.needs_reasons
    with pytest.raises(ValueError, match=r"mode\.track_failure_reason"):
        _direct(case, bare, n_steps=2, writer=_NoWriter(), modules=mods)
    for proposals in ([("alive", "none")],):
        pmods = outcomes_resolved(proposals=proposals)
        assert pmods.needs_reasons
        with pytest.raises(ValueError, match=r"need failure reasons"):
            _direct(case, bare, n_steps=2, writer=_NoWriter(), modules=pmods)
    rec = _direct(case, _state(case.mesh, lon, lat, [S.ALIVE, S.ALIVE], reasons=True),
                  n_steps=2, modules=mods)
    assert rec.to_arrays()["status"].shape[0] == 2
    facts = RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                     diffusion="off", composition=None, time_dir=1.0)
    probe = registry.resolve_modules(PROBE, facts)
    assert not probe.needs_reasons
    rec = _direct(case, bare, n_steps=2, modules=probe)
    assert rec.to_arrays()["status"].shape[0] == 2
    held = _state(case.mesh, lon, lat, [S.SURFACED, S.ALIVE], reasons=False)
    with pytest.raises(ValueError, match=r"surfaced \(6\).*declared: settled"):
        _direct(case, held, n_steps=2, writer=_NoWriter(),
                modules=outcomes_resolved(bottom="to_settled"))
