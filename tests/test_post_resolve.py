"""Stage 7b, the ``post_resolve`` hook: the booking of a step from the resolved pair.

A run whose module has a ``post_resolve`` kernel calls it in every step right
after the status resolution, before the clock advance, the in-run statistics
and the record.  It runs for every particle whose baseline (the resolved
status of the previous step, taken at the top of the step body, before the
release and the expiry) is not ``OUTSIDE``, ``EXPIRED`` or ``RETIRED`` and
whose resolved status of this step is not ``NOT_RELEASED``, and reads the
baseline, the step-start pair and the resolved pair; its property writes go
into the state.

The runs use the flat 2-D FESOM2 case of ``tests/_stats_synth.py`` (a 9 x 9
node grid from 3 to 7 degrees, ``u = 0.3`` m/s east, hourly records,
``dt = 3600`` s, RK2 in time-interpolated mode) with four seeds: one at the
centre released at step 0, one at the centre released at step 5, one at
6.97 E that leaves the mesh in step 3, and one at 6.995 E released at step 5
that leaves the mesh in the same step.  The pure-ice case is a 5 x 5 node
patch at 70-72 N with daily ice records.  The probe modules are in
``tests/_resolve_probe.py``.  Only synthetic data written into ``tmp_path``.

Each test names in its docstring the mechanism that makes it red on a source
without the hook's execution, or the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import io
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.engine import registry
from tests import _resume_helpers as rh
from tests._resolve_probe import make_ice_probe, make_probe, make_reason_probe

#: the four seeds: (lon, lat, depth, release seconds)
SEEDS = ((5.0, 5.0, 0.0, 0.0), (5.0, 5.0, 0.0, 18000.0), (6.97, 5.0, 0.0, 0.0),
         (6.995, 5.0, 0.0, 18000.0))
N_STEPS = 8
ALIVE, OUTSIDE, NOT_RELEASED, EXPIRED = 1, 3, 4, 5
SURFACED, RETIRED, ICE_ABSENT, FROZEN_IN = 6, 8, 5, 11


@pytest.fixture
def sandbox(monkeypatch):
    """A registry without runtime modules, restored after the test; no
    ``KELP_GENERATED_DIR`` (the drivers go beside each run)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


def _case(tmp_path: Path, modules: dict, *, seeds=SEEDS, rotation=None, **kw) -> Path:
    """The 2-D case on disk with ``modules`` and ``seeds``; the configuration path."""
    from tests._stats_synth import case_2d_yaml
    tmp = Path(tmp_path)
    kw.setdefault("n_steps", N_STEPS)
    path = case_2d_yaml(tmp, n_particles=len(seeds), **kw)
    doc = yaml.safe_load(path.read_text())
    doc["modules"] = modules
    if rotation is not None:
        doc["mesh"]["rotation"] = rotation
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    Path(doc["data"]["inicloud"]).write_text(
        "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in seeds))
    return path


def _run(cfg: Path) -> str:
    """Run ``cfg`` through ``run_tracking``; its standard output."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    out = io.StringIO()
    with warnings.catch_warnings(), redirect_stdout(out):
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))
    return out.getvalue()


def _main(*args) -> tuple:
    """``kelp <args>``: the exit code and the standard output."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(), redirect_stdout(out), redirect_stderr(err):
        warnings.simplefilter("ignore")
        rc = main([str(a) for a in args])
    return rc, out.getvalue()


def _legs(cfg: Path, stop_every: int) -> list:
    """``kelp run --resume --stop-every N`` until the run completes; the output of each leg."""
    from kelp.resume import EXIT_BUDGET
    outs = []
    for _ in range(N_STEPS + 2):
        rc, text = _main("run", cfg, "--resume", "--stop-every", stop_every)
        outs.append(text)
        if rc != EXIT_BUDGET:
            assert rc == 0, text
            return outs
    raise AssertionError("the legs did not complete")


def _store(path: Path) -> dict:
    with xr.open_dataset(str(path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ds.variables}
        out["attrs"] = dict(ds.attrs)
    return out


# ---------------------------------------------------------------------------
# 1. the baseline is taken before the release, in both activation branches
# ---------------------------------------------------------------------------

def test_baseline_before_activation(sandbox, tmp_path):
    """The particle released at step 5 is booked at step 5 with the baseline
    ``NOT_RELEASED`` (``rp_init`` 1, ``rp_init_g`` 6, ``rp_base`` 4 in the record
    of step 5), and so is the particle released and lost in that step; the
    particles released at step 0 start ``ALIVE`` and are never booked as released.
    The same in the plain loop (``run_tracking``) and in resume mode (``kelp run
    --resume``, one leg, and legs cut by ``--stop-every 4``, whose second leg
    starts at step 5 with the release, from the checkpointed pair), all three stores equal
    bit for bit (but the run record).

    Red on a source that does not run the hook: ``rp_init`` stays 0.  Mutant:
    the baseline taken after the activation (in either branch) -> red
    (``rp_init`` 0 in that branch)."""
    registry.register_module(make_probe())
    plain = _case(tmp_path / "plain", {"resolve_probe": {}})
    _run(plain)
    once = _case(tmp_path / "once", {"resolve_probe": {}})
    assert _main("run", once, "--resume")[0] == 0
    legs = _case(tmp_path / "legs", {"resolve_probe": {}})
    assert len(_legs(legs, 4)) == 2
    for label, folder in (("plain", "plain"), ("resume", "once"), ("legs", "legs")):
        out = _store(rh._discover_outputs(tmp_path / folder)[0])
        assert out["rp_init"].tolist() == [0, 1, 0, 1], (label, out["rp_init"])
        assert out["rp_init_g"].tolist() == [-1.0, 6.0, -1.0, 6.0], label
        assert out["rp_base"][1, 5] == NOT_RELEASED and out["rp_base"][1, 6] == ALIVE, label
        assert out["rp_base"][3, 5] == NOT_RELEASED, label
    for folder in ("once", "legs"):
        rh.assert_stores_bitwise(rh._discover_outputs(tmp_path / folder)[0],
                                 tmp_path / "plain" / "out.nc",
                                 skip_attrs=("kelp_run_record",), label=folder)


# ---------------------------------------------------------------------------
# 2. the slots
# ---------------------------------------------------------------------------

def test_slots(sandbox, tmp_path):
    """With ``time.max_age_days`` 6 steps: the particle at the centre released at
    step 0 is booked in steps 0-6 (7 calls; in step 6 it expires: baseline
    ``ALIVE``, step-start and resolved status ``EXPIRED``) and not in step 7
    (baseline ``EXPIRED``); the particle leaving the mesh in step 3 is booked in
    steps 0-3 (4 calls; the last one with the resolved status ``OUTSIDE``) and
    never after (baseline ``OUTSIDE``); the particle released and lost in step 5 is
    booked once (baseline ``NOT_RELEASED``, resolved ``OUTSIDE``); the particle
    released at step 5 is not booked while it is ``NOT_RELEASED`` (3 calls).

    Red on a source that does not run the hook: every count 0.  Mutants: the
    slots of the post_step hook (post-hook status not ignored) -> red (the lost
    particles lose their last booking); the baseline's terminal statuses not
    excluded -> red (calls after the exit and the expiry); ``NOT_RELEASED`` after
    the resolver not excluded -> red (8 calls)."""
    registry.register_module(make_probe())
    cfg = _case(tmp_path, {"resolve_probe": {}}, max_age_days=0.25)
    _run(cfg)
    out = _store(tmp_path / "out.nc")
    assert out["rp_calls"].tolist() == [7, 3, 4, 1], out["rp_calls"]
    assert out["status"][0, 6] == EXPIRED and out["status"][2, 3] == OUTSIDE, out["status"]
    # the last booking of each particle: its baseline, step-start and resolved status
    last = [(out["rp_base"][i, k], out["rp_status0"][i, k], out["rp_status"][i, k])
            for i, k in ((0, 6), (2, 3), (3, 5))]
    assert last == [(ALIVE, EXPIRED, EXPIRED), (ALIVE, ALIVE, OUTSIDE),
                    (NOT_RELEASED, ALIVE, OUTSIDE)], last
    assert out["rp_last_g"][0, 6] == 7.0 and out["rp_last_g"][2, 3] == 4.0


# ---------------------------------------------------------------------------
# 3. the order: before the statistics and the record
# ---------------------------------------------------------------------------

def test_order_before_statistics(sandbox, tmp_path):
    """``rp_last_g`` (``g + 1``, written by the hook in step ``g``) is ``g + 1`` in the
    state the in-run statistics get for step ``g`` (a spy on ``StatisticsSet.update``,
    which an end record reads) and in the record of step ``g``; the hook's ``t`` is
    the step's end on the run clock, ``(g + 1)·3600`` s, and its ``dt`` 3600 s.

    Red on a source that does not run the hook: 0 everywhere.  Mutants: the hook
    after ``stats.update`` -> red (the statistics see ``g``); the hook after the
    record -> red (the record holds ``g``); ``t`` the step's start -> red."""
    from kelp.statistics.collection import StatisticsSet
    registry.register_module(make_probe())
    seen = []
    update = StatisticsSet.update

    def spy(self, prev_state, state, g, fields=None):
        seen.append((int(g), float(state.extras["rp_last_g"][0])))
        return update(self, prev_state, state, g, fields=fields)

    sandbox.setattr(StatisticsSet, "update", spy)
    section = {"end_record": True,
               "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "items": [{"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]}]}
    cfg = _case(tmp_path, {"resolve_probe": {}}, statistics=section)
    _run(cfg)
    assert seen == [(g, g + 1.0) for g in range(N_STEPS)], seen
    out = _store(tmp_path / "out.nc")
    assert out["rp_last_g"][0].tolist() == [g + 1.0 for g in range(N_STEPS)]
    assert out["rp_t"][0].tolist() == [(g + 1) * 3600.0 for g in range(N_STEPS)]
    assert (out["rp_dt"][0] == 3600.0).all()


# ---------------------------------------------------------------------------
# 4. a restart-free property written by post_step and cleared by post_resolve
# ---------------------------------------------------------------------------

def test_restart_false_cleared(sandbox, tmp_path):
    """The probe's ``rp_flag`` (``restart=False``, not written): ``post_step`` sets it
    to 1 on every particle it runs on, ``post_resolve`` adds it to ``rp_flag_sum``
    and clears it.  The particle leaving the mesh in step 3 adds 1 in steps 0-2 and
    0 in step 3 (``post_step`` skips it there): sum 3 with 4 calls; the particle
    released and lost in step 5: sum 0 with 1 call.  The runs cut by ``kelp run
    --resume --stop-every 1`` (after steps 1, 3, 5) and ``--stop-every 2`` (after
    steps 2, 4, 6), together a cut after every step, equal the uncut run bit for bit
    (but the run record), and their restarts hold ``rp_flag_sum`` and no variable
    of ``rp_flag``.

    Red on a source that does not run the hook: ``rp_flag_sum`` 0.  Mutants: the
    hook's writes not put into the state -> red (``rp_flag`` stays 1, so the exit
    step adds 1); ``rp_flag`` checkpointed -> red (a restart variable of it)."""
    registry.register_module(make_probe(flag=True))
    whole = _case(tmp_path / "whole", {"resolve_probe": {}})
    _run(whole)
    for every, n_legs in ((1, 4), (2, 4)):
        folder = tmp_path / f"cut{every}"
        assert len(_legs(_case(folder, {"resolve_probe": {}}), every)) == n_legs
        traj, _stats, restart = rh._discover_outputs(folder)
        out = _store(traj)
        assert out["rp_calls"].tolist() == [8, 3, 4, 1], out["rp_calls"]
        assert out["rp_flag_sum"].tolist() == [8, 3, 3, 0], out["rp_flag_sum"]
        assert "rp_flag" not in out
        rh.assert_stores_bitwise(traj, tmp_path / "whole" / "out.nc",
                                 skip_attrs=("kelp_run_record",), label=f"cut{every}")
        names = list(rh.read_store(restart)[1])
        assert any(n.endswith("rp_flag_sum") for n in names), names
        assert not any(n.endswith("rp_flag") for n in names), names


# ---------------------------------------------------------------------------
# 5. geographic positions in a rotated frame
# ---------------------------------------------------------------------------

def test_geo_positions(sandbox, tmp_path):
    """``mesh.rotation: fesom2``: the booked ``lon_geo``, ``lat_geo`` equal the
    geographic position of the record (1e-12 degrees), far from the
    tracking-frame position.

    Red on a source that does not run the hook: the booked position stays 0.
    Mutant: the position of the tracking frame (``lon`` for ``lon_geo``) -> red."""
    registry.register_module(make_probe(geo=True))
    seeds = SEEDS[:3]
    cfg = _case(tmp_path, {"resolve_probe": {}}, seeds=seeds, rotation="fesom2", n_steps=4)
    _run(cfg)
    out = _store(tmp_path / "out.nc")
    assert list(out["attrs"]["rotation_angles"]) == [50.0, 15.0, -90.0]
    fin = np.isfinite(out["lon"]) & (out["status"] == ALIVE)
    assert fin.sum() == 7, out["status"]
    np.testing.assert_allclose(out["rp_lon_geo"][fin], out["lon"][fin], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["rp_lat_geo"][fin], out["lat"][fin], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# 6. the driver: named in kelp info, required, written
# ---------------------------------------------------------------------------

def test_resolve_driver_named(sandbox, tmp_path):
    """A module whose only kernel is ``post_resolve``: ``kelp info`` prints the
    driver folder line; ``check_preflighted`` refuses its resolved modules without
    a plan, and a plan without ``resolve``; the preflight's ``plan.resolve``
    holds the driver, and ``build_drivers`` writes its file (the folder is
    returned).

    Red on the old source: no driver folder line, no refusal, ``plan.resolve``
    missing and ``build_drivers`` returning None."""
    from kelp.core.config import load_config
    from kelp.engine import column, preflight as pre
    from kelp.readers import get_reader
    registry.register_module(make_probe())
    cfg_path = _case(tmp_path, {"resolve_probe": {}})
    rc, text = _main("info", cfg_path)
    assert rc == 0, text
    assert any(line.startswith("  Driver folder:") for line in text.splitlines()), text
    cfg = load_config(str(cfg_path))
    resolved = registry.resolve_config(cfg)
    with pytest.raises(ValueError) as err:
        pre.check_preflighted(resolved, kick_runs=False)
    assert str(err.value) == pre._UNPREFLIGHTED
    mesh = get_reader("fesom2").load_mesh(cfg.mesh)
    ctx = pre.build_context(cfg, mesh, dt=3600.0, time_dir=1.0, integrator="rk2",
                            time_units="seconds since 2001-01-31 00:00:00",
                            calendar="proleptic_gregorian", t_first=0.0, t_last=36000.0,
                            n_particles=4, particle_offset=0, release_step=None,
                            seed_path=None, first_record=None)
    done = pre.preflight_modules(resolved, ctx, diffusion=cfg.numerics.diffusion)
    assert done.plan.resolve is not None and done.plan.post is None
    assert pre.check_preflighted(done, kick_runs=False) is None
    stripped = dataclasses.replace(done, plan=dataclasses.replace(done.plan, resolve=None))
    with pytest.raises(ValueError) as err:
        pre.check_preflighted(stripped, kick_runs=False)
    assert str(err.value) == pre._UNPREFLIGHTED
    folder = column.build_drivers(done, tmp_path / "run")
    assert folder is not None
    path = Path(folder) / f"kelp_gen_drv_{done.plan.resolve[1]}.py"
    assert path.is_file() and "resolve_book" in path.read_text()


# ---------------------------------------------------------------------------
# 7. the leg summary of a module
# ---------------------------------------------------------------------------

def test_leg_summary_printed(sandbox, tmp_path):
    """The probe's ``leg_summary`` gives ``probe: n <sum of rp_calls>``: the run log
    holds the line once, ``probe: n 16`` (8 + 3 + 4 + 1 calls); legs cut by
    ``--stop-every 4`` print it once per leg with the sums of the live arrays at the
    leg's end, ``probe: n 9`` (steps 0-4: 5 + 0 + 4 + 0 calls) then ``probe: n 16``;
    the same probe without the method prints no such line.

    Red on the old source: the line missing."""
    registry.register_module(make_probe(summary=True))
    registry.register_module(make_probe(name="quiet_probe", module_id=136))
    text = _run(_case(tmp_path / "plain", {"resolve_probe": {}}))
    lines = [ln for ln in text.splitlines() if ln.startswith("probe:")]
    assert lines == ["probe: n 16"], text
    outs = _legs(_case(tmp_path / "legs", {"resolve_probe": {}}), 4)
    got = [[ln for ln in o.splitlines() if ln.startswith("probe:")] for o in outs]
    assert got == [["probe: n 9"], ["probe: n 16"]], got
    text = _run(_case(tmp_path / "quiet", {"quiet_probe": {}}))
    assert not any(ln.startswith("probe:") for ln in text.splitlines()), text


# ---------------------------------------------------------------------------
# 8. the ice inputs of a run without a post_step kernel
# ---------------------------------------------------------------------------

def _ice_case(tmp_path, modules):
    """A pure-ice FESOM2 case on a 5 x 5 node patch (0-2 E, 70-72 N): daily records,
    the ice drifting east and north, the concentration linear in position and time, the
    thickness ``h_ice`` 1.5 m everywhere."""
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import sea_ice_yaml, write_fesom2_mesh, write_seeds
    tmp = Path(tmp_path)
    tmp.mkdir(parents=True, exist_ok=True)
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)
    lon = np.asarray(mesh.nodes_lon)
    lat = np.asarray(mesh.nodes_lat)
    n = 5
    stamps = (np.arange(n, dtype=np.float64)) * 86400.0 + 83700.0
    conc = np.stack([0.3 + 0.02 * lon + 0.03 * (lat - 70.0) + 0.04 * k for k in range(n)])
    data = xr.Dataset(
        {"uice": (("time", "nod2"), np.full((n, mesh.n_nodes), 0.05)),
         "vice": (("time", "nod2"), np.full((n, mesh.n_nodes), 0.02)),
         "a_ice": (("time", "nod2"), conc),
         "h_ice": (("time", "nod2"), np.full((n, mesh.n_nodes), 1.5))},
        coords={"time": ("time", stamps, {"units": "seconds since 2005-01-01 00:00:00",
                                          "calendar": "standard"})})
    data.to_netcdf(tmp / "data.nc")
    mesh_path = write_fesom2_mesh(tmp / "mesh", mesh)
    seeds = write_seeds(tmp / "seeds.dat", [(0.8, 70.9), (1.2, 71.3)])
    return sea_ice_yaml(tmp, mesh={"type": "fesom2", "meshpath": str(mesh_path)},
                        data={"ncinput": str(tmp / "data.nc"), "inicloud": str(seeds)},
                        numerics={"dt": 5000.0}, time={"start_time_idx": 0, "n_steps": 4},
                        modules=modules)


def test_resolve_reads_ice_without_post_step(sandbox, tmp_path):
    """A pure-ice run whose module reads ``ice_conc`` and ``ice_conc_ok`` in its
    ``post_resolve`` kernel and has no ``post_step`` kernel: the values booked at
    every record equal those of the same module with a ``post_step`` kernel reading
    them (both hooks of that run see the same values), bit for bit, and are valid
    concentrations (``ice_conc_ok`` 1, between 0.3 and 0.6).

    Red on the old source: the booked values stay 0.  Mutant: the ice inputs
    evaluated only in a run with a ``post_step`` kernel -> red (the resolve-only run
    is refused: the kernels read ``ice_conc`` and no ice mapping is given)."""
    registry.register_module(make_ice_probe(post=True, name="ice_both", module_id=137))
    registry.register_module(make_ice_probe())
    _run(_ice_case(tmp_path / "both", {"ice_both": {}}))
    _run(_ice_case(tmp_path / "alone", {"resolve_ice": {}}))
    both = _store(tmp_path / "both" / "out.nc")
    alone = _store(tmp_path / "alone" / "out.nc")
    np.testing.assert_array_equal(both["ri_conc"], both["rs_conc"])
    np.testing.assert_array_equal(both["ri_ok"], both["rs_ok"])
    np.testing.assert_array_equal(alone["ri_conc"], both["ri_conc"])
    np.testing.assert_array_equal(alone["lon"], both["lon"])
    assert (alone["ri_ok"] == 1.0).all(), alone["ri_ok"]
    assert ((alone["ri_conc"] > 0.3) & (alone["ri_conc"] < 0.6)).all(), alone["ri_conc"]


def test_resolve_reads_thickness_without_post_step(sandbox, tmp_path):
    """A pure-ice run whose only kernel, ``post_resolve``, reads the thickness of a
    ``conc_at`` requirement and the end-of-step all-masked flag (inputs outside the
    eight pure-ice ones): it gets them at every record, ``ice_thick`` 1.5 (a constant
    field), ``ice_thick_ok`` 1, ``ice_end_all_masked`` 0.

    Red on the old source: the booked values stay 0.  Mutant: the ice names read by the
    post_resolve kernels left out of the inputs kept for the step (only those of
    post_step) -> red (the run fails: the kernel's ``ice_thick`` is missing)."""
    registry.register_module(make_ice_probe(thick=True, name="resolve_thick", module_id=139))
    _run(_ice_case(tmp_path, {"resolve_thick": {}}))
    out = _store(tmp_path / "out.nc")
    np.testing.assert_allclose(out["ri_thick"], 1.5, rtol=0, atol=1e-12)
    assert (out["ri_thick_ok"] == 1.0).all(), out["ri_thick_ok"]
    assert (out["ri_endm"] == 0.0).all(), out["ri_endm"]
    assert (out["ri_ok"] == 1.0).all(), out["ri_ok"]


# ---------------------------------------------------------------------------
# 9. the reasons of the baseline and of the step start; a retired particle
# ---------------------------------------------------------------------------

def test_reasons_and_retired(sandbox, tmp_path):
    """Three particles at the centre start ``(SURFACED, FROZEN_IN)`` (an initial state);
    with ``time.max_age_days`` 6 steps particle 0 expires at the start of step 6: that
    step's call reads ``reason_base`` 11 (the baseline's, before the expiry),
    ``reason0`` 0 and ``reason`` 0 (the expiry clears the reason), with
    ``status_base`` ``SURFACED``; it is booked in steps 0-6.  Particle 1 is retired by
    the module's ``post_step`` proposal in step 2 (resolved ``(RETIRED, ICE_ABSENT)``):
    booked in steps 0-2 and never after.

    Red on the old source: no ``post_resolve`` hook (every count 0).  Mutants:
    ``reason_base`` given the step-start reason -> red (0 at step 6); ``RETIRED`` not
    among the baseline statuses that end the booking -> red (8 calls)."""
    registry.register_module(make_reason_probe())
    seeds = ((5.0, 5.0, 0.0, 0.0),) * 3
    cfg = _case(tmp_path, {"reason_probe": {}}, seeds=seeds, max_age_days=0.25)
    _run(cfg)
    out = _store(tmp_path / "out.nc")
    assert out["rq_calls"].tolist() == [7, 3, 7], out["rq_calls"]
    assert out["status"][0, 6] == EXPIRED and out["status"][1, 2] == RETIRED, out["status"]
    assert out["rq_rbase"][0, 1:7].tolist() == [FROZEN_IN] * 6, out["rq_rbase"][0]
    assert (out["rq_base"][0, 6], out["rq_r0"][0, 6], out["rq_r"][0, 6]) == (SURFACED, 0, 0)
    assert out["rq_r0"][0, 1:6].tolist() == [FROZEN_IN] * 5, out["rq_r0"][0]
    assert (out["rq_base"][1, 2], out["rq_r"][1, 2]) == (SURFACED, ICE_ABSENT)


# ---------------------------------------------------------------------------
# 10. backward: the step end and the direction
# ---------------------------------------------------------------------------

def test_backward_clock(sandbox, tmp_path):
    """A backward run (``mode.time_dir: -1``) from 9 h for 8 hourly steps: the
    ``post_resolve`` kernel of step ``g`` reads ``t`` the step's end on the run clock,
    ``(9 - g - 1)`` h, ``dt`` +3600 s (the step length) and ``time_dir`` -1 (the probe
    without its retiring ``post_step`` kernel: a proposal cannot run backward).

    Mutants: the step end taken forward (``start + step_len``) -> red (``t`` grows);
    ``time_dir`` given as +1 -> red."""
    registry.register_module(make_reason_probe(retire=False))
    seeds = ((5.0, 5.0, 0.0, 0.0), (5.5, 5.0, 0.0, 0.0))
    cfg = _case(tmp_path, {"reason_probe": {}}, seeds=seeds)
    doc = yaml.safe_load(cfg.read_text())
    doc["mode"]["time_dir"] = -1.0
    doc["time"]["start_date"] = "2001-01-31T09:00"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _run(cfg)
    out = _store(tmp_path / "out.nc")
    assert out["rq_calls"][0] == N_STEPS, out["rq_calls"]
    assert out["rq_t"][0].tolist() == [(9 - g - 1) * 3600.0 for g in range(N_STEPS)], \
        out["rq_t"][0]
    assert (out["rq_dt"][0] == 3600.0).all(), out["rq_dt"][0]
    assert (out["rq_dir"][0] == -1.0).all(), out["rq_dir"][0]


# ---------------------------------------------------------------------------
# 11. a module drawing in post_resolve: the draw metadata
# ---------------------------------------------------------------------------

def test_resolve_draws_recorded(sandbox, tmp_path):
    """A module with a random stream whose only kernel is ``post_resolve`` draws random
    numbers: the trajectory store has ``random_draws`` 1, ``modules_seeds`` naming the
    module and ``modules_realization_id`` 0; the same module without the stream has
    ``random_draws`` 0 and neither attribute.

    Red on the old source: ``random_draws`` 0 and no ``modules_seeds`` (the
    ``post_resolve`` hook not among the drawing hooks)."""
    registry.register_module(make_probe(streams=True))
    registry.register_module(make_probe(name="calm_probe", module_id=140))
    _run(_case(tmp_path / "draw", {"resolve_probe": {}}, n_steps=2))
    attrs = _store(tmp_path / "draw" / "out.nc")["attrs"]
    assert int(attrs["random_draws"]) == 1, attrs
    assert str(attrs["modules_seeds"]).startswith("resolve_probe:"), attrs
    assert int(attrs["modules_realization_id"]) == 0
    _run(_case(tmp_path / "calm", {"calm_probe": {}}, n_steps=2))
    attrs = _store(tmp_path / "calm" / "out.nc")["attrs"]
    assert int(attrs["random_draws"]) == 0
    assert "modules_seeds" not in attrs and "modules_realization_id" not in attrs
