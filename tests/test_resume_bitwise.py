"""End-to-end resume and wall-budget equivalence tests.

Drives full runs through the CLI (``kelp.cli.main.main`` with ``--resume``
and ``--max-wall``) and through ``run_tracking(..., budget=...)``, comparing
cut runs, killed-and-resumed runs, and sharded cut runs bit for bit against
the uncut reference.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest
import yaml

from tests._info_refusal import refusal
from tests import _resume_helpers as rh
from tests import _stats_chain as chain
from tests import _stats_synth as synth

#: Global cut steps of the 16-step equivalence matrix: 4 budget stops + final job.
CUTS_16 = (0, 3, 4, 10)
N_STEPS_16 = 16


# ---------------------------------------------------------------------------
# Case builders (YAML on disk in tmp_path)
# ---------------------------------------------------------------------------

def _stats_2d(*, every_nth: Optional[int] = None, with_crossings: bool = False) -> dict:
    """A 2-D statistics section with counts (cell, month, cohort), failures,
    optional crossings with a row log, and optional trajectory thinning."""
    items: List[dict] = [
        {"name": "presence", "type": "counts", "grid": "g", "window": "month",
         "by": ["cell", "window", "cohort"]},
        {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
    ]
    if with_crossings:
        items.append({
            "name": "sec", "type": "crossings", "by": ["line", "direction"],
            "per_particle": True, "log": True,
            "lines": {"inline": [
                {"name": "m3515", "coords": [[3.515, 3.2], [3.515, 6.8]]},
                {"name": "m3545", "coords": [[3.545, 6.8], [3.545, 3.2]]},
            ]},
        })
    out: Dict[str, object] = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "windows": {"month": {"every": "1M"}},
        "cohorts": {"by": ["release_time"]},
        "end_record": True,
        "items": items,
    }
    if every_nth is not None:
        out["trajectories"] = {"every_nth": int(every_nth)}
    return out


def _build_healpix_3d_yaml(tmp_path: Path) -> Path:
    """Synthetic 3-D HEALPix run with cohorts by release depth and counts/failures."""
    pytest.importorskip("healpy")
    from tests.test_healpix_3d import _store_3d
    from tests.test_healpix_reader import LEVELS_M

    tmp_path.mkdir(parents=True, exist_ok=True)
    store = _store_3d(tmp_path, name="hp3d.nc", u_value=0.35, w_value=2e-4)
    seeds = tmp_path / "seeds.dat"
    rows = [
        "10.0 10.0 5.0\n",
        "20.0 -15.0 5.0\n",
        "45.0 20.0 5.0\n",
        "10.0 10.0 20.0\n",
        "20.0 -15.0 20.0\n",
        "45.0 20.0 20.0\n",
    ]
    seeds.write_text("".join(rows), encoding="utf-8")
    doc = {
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True,
                     "uv_interp": "barycentric"},
        "mesh": {"type": "healpix", "meshpath": str(store), "levels": list(LEVELS_M)},
        "data": {"ncinput": str(store), "inicloud": str(seeds),
                 "output_path": str(tmp_path / "out.zarr"),
                 "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": N_STEPS_16, "on_exhausted": "stop"},
        "statistics": {
            "grids": {"g": {"lonlat": {"lon": [0.0, 60.0, 10.0],
                                       "lat": [-30.0, 40.0, 10.0]}}},
            "depth_bins": {"layers": [0.0, 15.0, 70.0]},
            "windows": {"month": {"every": "1M"}},
            "cohorts": {"by": ["release_depth"]},
            "items": [
                {"name": "presence", "type": "counts", "grid": "g",
                 "depth_bins": "layers", "window": "month",
                 "by": ["cell", "depth", "window", "cohort"]},
                {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
            ],
        },
    }
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _build_healpix_rotated_yaml(tmp_path: Path) -> Path:
    """Synthetic rotated-frame HEALPix run (``mesh.rotation: fesom2``)."""
    pytest.importorskip("healpy")
    from tests.test_healpix_rotation import _make_rotated_safe_store

    tmp_path.mkdir(parents=True, exist_ok=True)
    store = _make_rotated_safe_store(tmp_path / "hp_rot.nc", u_r=0.15, v_r=0.25)
    seeds = tmp_path / "seeds.dat"
    rows = [
        "0.0 20.0\n",
        "30.0 40.0\n",
        "120.0 10.0\n",
        "200.0 -20.0\n",
        "15.0 82.0\n",
        "195.0 82.0\n",
    ]
    seeds.write_text("".join(rows), encoding="utf-8")
    doc = {
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "time_dir": 1.0},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True,
                     "uv_interp": "barycentric"},
        "mesh": {"type": "healpix", "meshpath": str(store), "rotation": "fesom2"},
        "data": {"ncinput": str(store), "inicloud": str(seeds),
                 "output_path": str(tmp_path / "out.zarr"),
                 "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": N_STEPS_16, "on_exhausted": "stop"},
    }
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


#: The ssh series of ``rk2-beaching-auto`` (one record per step, 17 records):
#: dry (stranded) at steps 0-2 and 6-9, wet otherwise.  With
#: ``min_wet_steps: 2`` a stranded particle has ``wet_streak == 1`` after the
#: wet steps 3 and 10 (both cuts of :data:`CUTS_16`) and is released one step
#: later.
BEACHING_AUTO_ETA = ([-0.9] * 3 + [0.0] * 3 + [-0.9] * 4 + [0.0] * 7)


def _build_beaching_auto_yaml(tmp_path: Path) -> Path:
    """A shallow FESOM2 mesh (``tests/test_beaching.py``, depth 1 m), the ssh
    series :data:`BEACHING_AUTO_ETA`, depth beaching with ``use_eta``,
    ``resuspension: auto`` and ``min_wet_steps: 2``, RK2, NetCDF."""
    from tests.test_beaching import _write_fesom2_mesh_dir, _write_fesom2_vel_nc

    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh_dir = tmp_path / "mesh"
    n_elem = _write_fesom2_mesh_dir(mesh_dir, depth=1.0)
    vel = tmp_path / "vel.nc"
    _write_fesom2_vel_nc(vel, 25, n_elem, n_time=len(BEACHING_AUTO_ETA), u=0.05,
                         eta_series=BEACHING_AUTO_ETA)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("1.45 1.55\n2.55 2.45\n3.05 1.2\n", encoding="utf-8")
    doc = {
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "time_dir": 1.0},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "output_freq": 1,
                     "beaching": {"enabled": True, "criteria": ["depth"],
                                  "depth_min": 0.3, "use_eta": True,
                                  "resuspension": "auto", "min_wet_steps": 2}},
        "mesh": {"type": "fesom2", "meshpath": str(mesh_dir)},
        "data": {"ncinput": str(vel), "inicloud": str(seeds),
                 "output_path": str(tmp_path / "out.nc"),
                 "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": N_STEPS_16},
    }
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _build_case_yaml(tmp_path: Path, case: str) -> Path:
    """Build the YAML config in ``tmp_path`` for one parametrization case."""
    from kelp.core.config import BeachingConfig, DiffusionConfig

    if case == "euler-2d-nc-discrete":
        return synth.case_2d_yaml(
            tmp_path, ext=".nc", n_steps=N_STEPS_16, integrator="euler",
            temporal_interp=False, output_freq=1,
        )
    if case == "rk2-2d-zarr-interp-freq3":
        return synth.case_2d_yaml(
            tmp_path, ext=".zarr", n_steps=N_STEPS_16,
            integrator="rk2", temporal_interp=True, dt=1800.0,
            output_freq=3, node_velocity=True,
        )
    if case == "euler-2d-zarr-nonint-dt":
        # Non-integer dt with Euler + temporal_interp so ignoring record_t_g0
        # shifts post-cut labels and positions in the last bits.
        cfg = synth.case_2d_yaml(
            tmp_path, ext=".zarr", n_steps=N_STEPS_16, n_time=10,
            integrator="euler", temporal_interp=True, dt=1000.1,
            node_velocity=True,
        )
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        doc["time"].pop("start_date", None)
        doc["time"]["start_time_idx"] = 1
        cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        return cfg
    if case == "rk2-diffusion-beaching":
        diff = DiffusionConfig(enabled=True, kh_zonal=50.0, kh_meridional=50.0, seed=42)
        beach = BeachingConfig(
            enabled=True, criteria=["stochastic"], zone_depth=1000.0,
            t_beach=14400.0, resuspension="stochastic", t_resuspend=10800.0,
            seed=17,
        )
        return synth.case_2d_yaml(
            tmp_path, ext=".zarr", n_steps=N_STEPS_16, integrator="rk2",
            temporal_interp=True, diffusion=diff, beaching=beach,
        )
    if case == "rk2-stats-thinned":
        return synth.case_2d_yaml(
            tmp_path, ext=".zarr", n_steps=N_STEPS_16, n_particles=8,
            integrator="rk2", temporal_interp=True,
            statistics=_stats_2d(every_nth=2, with_crossings=True),
        )
    if case == "rk2-beaching-auto":
        return _build_beaching_auto_yaml(tmp_path)
    if case == "healpix-3d-stats":
        return _build_healpix_3d_yaml(tmp_path)
    if case == "healpix-rotated":
        return _build_healpix_rotated_yaml(tmp_path)
    if case == "pulsed-max-age":
        # dt=3600 s, max_age_days=0.25 -> N=6 steps; pulse 0 at 0 retires at 6,
        # pulse 1 at 4 (pulse_interval=14400 s) retires at 10 (in CUTS_16).
        return synth.case_2d_yaml(
            tmp_path, ext=".zarr", n_steps=N_STEPS_16, integrator="rk2",
            temporal_interp=True, n_pulses=2, pulse_interval=14400.0,
            max_age_days=0.25,
        )
    raise AssertionError(f"unknown case {case!r}")


# ---------------------------------------------------------------------------
# 1. Cut N times equals uncut across integrators, formats, physics, stats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case",
    [
        "euler-2d-nc-discrete",
        "rk2-2d-zarr-interp-freq3",
        "euler-2d-zarr-nonint-dt",
        "rk2-diffusion-beaching",
        "rk2-beaching-auto",
        "rk2-stats-thinned",
        "healpix-3d-stats",
        "healpix-rotated",
        "pulsed-max-age",
    ],
)
def test_cut_resume_equals_uncut(tmp_path, case):
    """Four cuts ``{0, 3, 4, 10}`` of 16 steps through the CLI (plus step 2 for
    ``rk2-2d-zarr-interp-freq3`` so ``c // 3 != (c + 1) // 3``) give budget
    exit codes followed by 0 and match the uncut run bit for bit on trajectory
    stores, statistics stores and final restarts.

    Kills mutants:
    - ``record_t_g0`` ignored (fails ``euler-2d-zarr-nonint-dt``);
    - ``n_records = c // output_freq`` (fails ``euler-2d-nc-discrete`` and
      ``rk2-2d-zarr-interp-freq3``);
    - ``fold_legs`` skipped in continued statistics (fails
      ``rk2-stats-thinned`` and ``healpix-3d-stats``);
    - counter RNG or rotation/max-age state dropped across checkpoints;
    - the stranding streak dropped at a resume (``start_wet_streak=None`` in
      ``tracking._run_tracking``'s resume branch: fails ``rk2-beaching-auto``,
      the release moves one step later after the cut).
    """
    cfg = _build_case_yaml(tmp_path, case)
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)

    cuts = (0, 2, 3, 4, 10) if case == "rk2-2d-zarr-interp-freq3" else CUTS_16
    rcs = rh.jobs(cfg, cuts)
    assert rcs == [75] * len(cuts) + [0]
    rh.assert_runs_equal(tmp_path, ref_dir, label=case)


def test_beaching_auto_cut_state(tmp_path):
    """The design of ``rk2-beaching-auto``: cut after global step 3, the
    standalone restart holds a stranded particle with ``wet_streak == 1``,
    so the resumed job must carry the streak to release it on time."""
    import kelp.resume
    from kelp.cli.main import main
    from kelp.core.particles import ParticleStatus
    from kelp.writers import load_restart

    cfg = _build_beaching_auto_yaml(tmp_path)
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 3
    try:
        rc = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    finally:
        kelp.resume.WallBudget.should_stop = orig
    assert rc == kelp.resume.EXIT_BUDGET
    _, _, restart = rh._discover_outputs(tmp_path)
    r = load_restart(str(restart))
    assert r["step_i"] == 3
    beached = r["state"].status == ParticleStatus.BEACHED
    assert beached.any()
    assert np.asarray(r["wet_streak"])[beached].tolist() == [1] * int(beached.sum())


# ---------------------------------------------------------------------------
# 2. Kill matrix: simulated process kill at every commit / I/O point
# ---------------------------------------------------------------------------

def _run_until_killed(cfg_yaml, *, extra=()) -> None:
    """Invoke the CLI expecting ``chain.Killed`` to abort the job."""
    from kelp.cli.main import main
    with pytest.raises(chain.Killed):
        main(["run", str(cfg_yaml), "--resume", "--max-wall", "600m", *extra])


@pytest.mark.parametrize(
    "point",
    [
        "append-nc",
        "append-zarr",
        "restart-replace",
        "stats-rows",
        "stats-snapshot",
        "stats-tables",
        "stats-record",
        "stats-retire",
        "mark-complete",
        "before-first-ckpt",
    ],
)
def test_kill_matrix(tmp_path, monkeypatch, point):
    """A job killed with ``Killed`` at any I/O or commit point resumes cleanly
    on the next CLI call and matches the uncut reference bit for bit.

    Kills mutants:
    - truncation skipped in ``TrajectoryWriter.reopen`` (fails ``append-nc``
      and ``append-zarr``);
    - in-loop ``writer.flush()`` dropped before writing the restart (fails
      ``append-zarr``: simulating SIGKILL without ``writer.close()`` leaves
      the Zarr store with fewer records than the checkpoint).
    """
    import kelp.statistics.store as sstore
    import kelp.writers as kwriters

    ext = ".nc" if point == "append-nc" else ".zarr"
    use_stats = point.startswith("stats-")
    extra_kw: Dict[str, object] = {
        "ext": ext,
        "n_steps": 12,
        "checkpoint_freq": 3,
        "integrator": "rk2",
        "temporal_interp": True,
    }
    if point == "append-nc":
        extra_kw["output_flush_every"] = 1
    if use_stats:
        extra_kw["statistics"] = _stats_2d(with_crossings=True)

    cfg = synth.case_2d_yaml(tmp_path, **extra_kw)
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)
    if use_stats:
        ref_gen = sstore.complete_generations(str(ref_dir / "out_stats.zarr"))[-1]
        ref_rec = sstore.read_record(str(ref_dir / "out_stats.zarr"), ref_gen)
        ref_rows = sum(int(entry[1]) for entry in ref_rec["rows"].get("sec", ()))
        assert ref_rows > 0, "precondition: crossing log must contain rows"

    fired = {"yes": False}
    row_writes: List[int] = []

    if point in ("append-nc", "append-zarr"):
        real_append = kwriters.TrajectoryWriter.append
        real_close = kwriters.TrajectoryWriter.close
        calls = {"n": 0}
        on_disk_at_ckpt = {"n": None}

        def _append_kill(self, *a, **kw):
            if calls["n"] == 3:
                # Checkpoint 1 just finished at step 2 (n_records == 3): the
                # store on disk must already hold all 3 records before step 3.
                _, tv = rh.read_store(tmp_path / f"out{ext}")
                on_disk_at_ckpt["n"] = int(tv["time"][1].shape[0])
            real_append(self, *a, **kw)
            calls["n"] += 1
            # Flush 2 extra records (records 4 and 5) past checkpoint 1 (n=3)
            # so M=5 > 3 on disk, then simulate SIGKILL on record 6.
            if calls["n"] in (4, 5):
                self.flush()
            elif calls["n"] == 6 and not fired["yes"]:
                fired["yes"] = True
                raise chain.Killed(point)

        def _close_maybe_skip(self):
            if fired["yes"]:
                # On SIGKILL, Python's finally: writer.close() never runs.
                # Close NetCDF file handle only if needed without flushing new records.
                if getattr(self, "_backend", None) is not None and hasattr(self._backend, "_ds"):
                    ds = self._backend._ds
                    if ds is not None:
                        try:
                            ds.close()
                        except Exception:
                            pass
                        self._backend._ds = None
                return
            real_close(self)

        monkeypatch.setattr(kwriters.TrajectoryWriter, "append", _append_kill)
        monkeypatch.setattr(kwriters.TrajectoryWriter, "close", _close_maybe_skip)

    elif point == "before-first-ckpt":
        real_append = kwriters.TrajectoryWriter.append
        calls = {"n": 0}

        def _append_early(self, *a, **kw):
            real_append(self, *a, **kw)
            calls["n"] += 1
            if calls["n"] == 2 and not fired["yes"]:
                fired["yes"] = True
                raise chain.Killed(point)

        monkeypatch.setattr(kwriters.TrajectoryWriter, "append", _append_early)

    elif point == "restart-replace":
        real_replace = os.replace
        replaces = {"n": 0}

        def _replace_kill(src, dst):
            if str(dst).endswith("_restart.nc"):
                replaces["n"] += 1
                if replaces["n"] == 2 and not fired["yes"]:
                    fired["yes"] = True
                    raise chain.Killed(point)
            return real_replace(src, dst)

        monkeypatch.setattr(os, "replace", _replace_kill)

    elif use_stats:
        fault_name = point.split("-", 1)[1]
        seen = {"n": 0}
        # Generation 1 commits at step 2 (succeeds); kill during generation 2 at step 5.
        target = 1 if fault_name == "retire" else 2

        if point == "stats-rows":
            real_write_part = sstore.EventStream._write_part

            def _track_write_part(self, cols, on_first_array=None):
                row_writes.append(int(cols["particle"].size))
                return real_write_part(self, cols, on_first_array)

            monkeypatch.setattr(sstore.EventStream, "_write_part", _track_write_part)

        def _fault_kill(pt: str) -> None:
            if pt == fault_name:
                seen["n"] += 1
                if seen["n"] == target and not fired["yes"]:
                    fired["yes"] = True
                    raise chain.Killed(point)

        monkeypatch.setattr(sstore, "_fault", _fault_kill)

    elif point == "mark-complete":
        real_mark = kwriters.mark_restart_complete

        def _mark_kill(path):
            if not fired["yes"]:
                fired["yes"] = True
                raise chain.Killed(point)
            return real_mark(path)

        monkeypatch.setattr(kwriters, "mark_restart_complete", _mark_kill)

    else:
        raise AssertionError(point)

    _run_until_killed(cfg)
    assert fired["yes"], f"kill hook for {point!r} did not fire"
    monkeypatch.undo()

    if point == "stats-rows":
        assert len(row_writes) == 2 and all(n > 0 for n in row_writes), (
            f"stats-rows: expected non-empty row writes in gen 1 and gen 2, got {row_writes}"
        )
        gens_mid = sstore.complete_generations(str(tmp_path / "out_stats.zarr"))
        assert gens_mid == [1]
        committed = sstore.read_record(str(tmp_path / "out_stats.zarr"), 1)["rows"].get("sec", [])
        assert sum(int(e[1]) for e in committed) > 0
        part_dirs = sorted(p.name for p in (tmp_path / "out_stats.zarr" / "rows" / "sec").iterdir()
                           if p.is_dir())
        assert len(part_dirs) > len(committed), (
            f"stats-rows: expected partial uncommitted part on disk, got {part_dirs}"
        )

    # For append kills, verify:
    # (1) the checkpoint flushed all 3 records to disk before step 3;
    # (2) the killed run left M=5 > 3 records on disk;
    # (3) a resumed job cut at step 3 (n=4 < M=5) leaves exactly 4 records on
    #     disk (proving reopen truncated the stale 5th record).
    if point in ("append-nc", "append-zarr"):
        assert on_disk_at_ckpt["n"] == 3, (
            f"{point}: expected 3 flushed records on disk right after checkpoint, "
            f"got {on_disk_at_ckpt['n']}"
        )
        restart = tmp_path / "out_restart.nc"
        r = kwriters.load_restart(str(restart))
        assert r["n_records"] == 3
        _, traj_vars = rh.read_store(tmp_path / f"out{ext}")
        assert traj_vars["time"][1].shape[0] >= 5

        import kelp.resume
        from kelp.cli.main import main
        orig = kelp.resume.WallBudget.should_stop
        kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 3
        try:
            assert main(["run", str(cfg), "--resume", "--max-wall", "600m"]) == 75
        finally:
            kelp.resume.WallBudget.should_stop = orig
        _, after_cut = rh.read_store(tmp_path / f"out{ext}")
        assert after_cut["time"][1].shape[0] == 4, (
            f"{point}: expected 4 records after reopen truncation + step 3, "
            f"got {after_cut['time'][1].shape[0]}"
        )

    rcs = rh.jobs(cfg, ())
    assert rcs == [0]
    rh.assert_runs_equal(tmp_path, ref_dir, label=f"kill-{point}")


# ---------------------------------------------------------------------------
# 3. Sharded cut runs merged equal unsharded uncut run
# ---------------------------------------------------------------------------

def test_sharded_cut_equals_unsharded(tmp_path):
    """Two particle shards created by ``utils/split_seeds.py``, each cut at
    different global steps with diffusion and statistics, merge via
    ``utils/concat_trajectories.py`` and ``utils/concat_statistics.py --kind
    shards`` to match the unsharded uncut run bit for bit.

    Kills mutants:
    - ``kelp_run_record`` not ignored by ``concat_trajectories`` (refusal on
      differing shard attributes);
    - ``particle_offset`` lost on resume (diffusion RNG keys shift);
    - ``fold_legs`` skipped in shard statistics continuation.
    """
    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import concat_statistics
    import concat_trajectories
    import split_seeds
    from kelp.core.config import DiffusionConfig

    n_particles = 12
    n_steps = 12
    diff = DiffusionConfig(enabled=True, kh_zonal=25.0, kh_meridional=25.0, seed=123)
    stats_sec = _stats_2d(with_crossings=False)

    ref_dir = tmp_path / "unsharded"
    ref_cfg = synth.case_2d_yaml(
        ref_dir, ext=".zarr", n_particles=n_particles, n_steps=n_steps,
        integrator="rk2", temporal_interp=True, diffusion=diff,
        statistics=stats_sec,
    )
    rh.uncut(ref_cfg)

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(ref_dir / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    shard_files = sorted(shards_dir.glob("seeds_shard*.dat"))
    assert len(shard_files) == 2

    base_doc = yaml.safe_load(ref_cfg.read_text(encoding="utf-8"))
    shard_cuts = [(1, 4, 8), (2, 6, 9)]
    shard_trajs: List[Path] = []
    shard_stats: List[Path] = []

    for idx, (sfile, cuts) in enumerate(zip(shard_files, shard_cuts)):
        sdir = tmp_path / f"shard_{idx}"
        sdir.mkdir()
        doc = copy.deepcopy(base_doc)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / f"out_s{idx}.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        rcs = rh.jobs(scfg, cuts)
        assert rcs == [75] * len(cuts) + [0]
        shard_trajs.append(sdir / f"out_s{idx}.zarr")
        shard_stats.append(sdir / f"out_s{idx}_stats.zarr")

    merged_traj = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged_traj), *(str(p) for p in shard_trajs)])
    ga_merged, _ = rh.read_store(merged_traj)
    assert "kelp_run_record" not in ga_merged
    rh.assert_stores_bitwise(
        merged_traj, ref_dir / "out.zarr",
        skip_attrs=("kelp_run_record", "sharded_from"),
        label="sharded-traj",
    )

    merged_stats = tmp_path / "merged_stats.zarr"
    rc = concat_statistics.main([
        "--kind", "shards", "--expected-particles", str(n_particles),
        str(merged_stats), *(str(p) for p in shard_stats),
    ])
    assert rc == 0
    rh.assert_content_equal(merged_stats, ref_dir / "out_stats.zarr",
                            label="sharded-stats")


# ---------------------------------------------------------------------------
# 4. Complete run resubmitted: exit 0, no work, no mesh load, mtimes unchanged
# ---------------------------------------------------------------------------

def _all_mtimes(paths) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            out[str(f)] = os.stat(f).st_mtime_ns
    return out


def test_complete_run_resubmitted(tmp_path, monkeypatch, capsys):
    """Resubmitting a completed run through the CLI returns 0, prints
    ``nothing to do``, does not load the mesh, and leaves every store and
    restart file's mtime unchanged.

    Kills mutant: skipping the ``run_complete`` fast path in ``run_tracking``.
    """
    import kelp.tracking
    from kelp.cli.main import main

    cfg = synth.case_2d_yaml(
        tmp_path, ext=".zarr", n_steps=8, integrator="rk2",
        temporal_interp=True, statistics=_stats_2d(),
    )
    rcs = rh.jobs(cfg, (2, 5))
    assert rcs == [75, 75, 0]
    capsys.readouterr()

    outputs = [tmp_path / "out.zarr", tmp_path / "out_stats.zarr",
               tmp_path / "out_stats_restart.nc"]
    before = _all_mtimes(outputs)

    def _no_mesh(*a, **kw):
        raise AssertionError("mesh loader must not be called for a complete run")

    monkeypatch.setattr(kelp.tracking, "get_reader", _no_mesh)
    rc = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "nothing to do" in out
    assert _all_mtimes(outputs) == before


# ---------------------------------------------------------------------------
# 5. Changed config refused; -o starts fresh at step 0
# ---------------------------------------------------------------------------

def test_changed_config_refused(tmp_path, capsys):
    """After a cut job, ``--seed 7`` is refused naming
    ``numerics.diffusion.seed`` without modifying the stores; ``-o other.zarr``
    starts fresh at step 0 and equals the uncut run.

    Kills mutant: omitting ``diffusion.seed`` from the run record comparison.
    """
    from kelp.cli.main import main
    from kelp.core.config import DiffusionConfig

    diff = DiffusionConfig(enabled=True, kh_zonal=30.0, kh_meridional=30.0, seed=1)
    cfg = synth.case_2d_yaml(
        tmp_path, ext=".zarr", n_steps=8, integrator="rk2",
        temporal_interp=True, diffusion=diff,
    )
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)

    # Cut once at step 2 so a checkpoint exists.
    import kelp.resume
    orig = kelp.resume.WallBudget.should_stop
    kelp.resume.WallBudget.should_stop = lambda self, g: int(g) == 2
    try:
        assert main(["run", str(cfg), "--resume", "--max-wall", "600m"]) == 75
    finally:
        kelp.resume.WallBudget.should_stop = orig
    capsys.readouterr()

    before = _all_mtimes([tmp_path / "out.zarr", tmp_path / "out_restart.nc"])
    with refusal(ValueError, match=r"numerics\.diffusion\.seed"):
        main(["run", str(cfg), "--resume", "--seed", "7"])
    assert _all_mtimes([tmp_path / "out.zarr", tmp_path / "out_restart.nc"]) == before

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_out = other_dir / "other.zarr"
    rc = main(["run", str(cfg), "--resume", "-o", str(other_out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "continuing from" not in stdout
    rh.assert_stores_bitwise(other_out, ref_dir / "out.zarr", label="fresh-o")


# ---------------------------------------------------------------------------
# 6. WallBudget with a fake monotonic clock through run_tracking(..., budget=)
# ---------------------------------------------------------------------------

def test_wall_budget_fake_clock_via_run_tracking(tmp_path):
    """Driving ``run_tracking(..., budget=WallBudget(..., clock=...))`` with a
    fake monotonic clock triggers genuine budget stops via ``elapsed + margin >
    budget_s`` and matches the uncut run bit for bit.

    Kills mutant: ``run_tracking`` ignoring the passed ``budget`` argument.
    """
    from kelp.resume import WallBudget
    from kelp.tracking import run_tracking

    cfg = synth.case_2d_config(
        tmp_path, ext=".zarr", n_steps=10, integrator="rk2",
        temporal_interp=True, resume="auto", max_wall_minutes=3.0,
    )
    recs = run_tracking(copy.deepcopy(cfg))
    assert len(recs) == 1 and recs[0].stopped_by_budget is False
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)

    # Budget = 180 s (3 min).  Initial margin = 0 + 1.5*60 + 10 = 100 s.
    # Each call to clock() advances by 30 s, so after ~3 steps elapsed + margin > 180 s.
    now = {"t": 0.0}

    def fake_clock() -> float:
        now["t"] += 30.0
        return now["t"]

    stops: List[bool] = []
    for _ in range(10):
        now["t"] = 0.0
        budget = WallBudget(3.0, start=0.0, clock=fake_clock)
        recs = run_tracking(copy.deepcopy(cfg), budget=budget)
        assert len(recs) == 1
        stops.append(bool(recs[0].stopped_by_budget))
        if not recs[0].stopped_by_budget:
            break
    assert len(stops) >= 2 and all(stops[:-1]) and stops[-1] is False
    rh.assert_runs_equal(tmp_path, ref_dir, label="fake-clock")


# ---------------------------------------------------------------------------
# 7. No-step fresh run (step_i = -1 checkpoint) and following resume
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("with_stats", [False, True], ids=["traj-only", "with-stats"])
def test_no_step_run_checkpoint_and_following_resume(tmp_path, monkeypatch, capsys,
                                                     with_stats):
    """A fresh resume-mode call in which zero steps execute (forcing already
    exhausted at step 0 under ``on_exhausted: stop``) writes a checkpoint with
    ``step_i == -1``, ``n_records == 0`` and marks it complete.  A following
    resume returns 0 without loading the mesh or touching any store.

    Also covers a kill right before ``mark_restart_complete`` on that fresh
    zero-step call: the next resume completes and marks the checkpoint.

    Kills mutant: refusing ``step_i == -1`` on reload or failing to mark a
    zero-step run complete.
    """
    import kelp.tracking
    import kelp.writers as kwriters
    from kelp.cli.main import main

    kw: Dict[str, object] = {
        "ext": ".zarr",
        "n_steps": 4,
        "n_time": 6,
        "integrator": "rk2",
        "temporal_interp": True,
    }
    if with_stats:
        kw["statistics"] = _stats_2d()
    cfg = synth.case_2d_yaml(tmp_path, **kw)

    # Part A: fresh call in which zero steps execute (forcing bracket absent at
    # step 0) -> checkpoint step_i == -1, n_records == 0, run_complete is True.
    monkeypatch.setattr(kelp.tracking, "_resolve_time_bracket", lambda *a, **k: None)
    rc = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    assert rc == 0
    monkeypatch.undo()
    restart = tmp_path / ("out_stats_restart.nc" if with_stats else "out_restart.nc")
    r = kwriters.load_restart(str(restart))
    assert r["step_i"] == -1
    assert r["n_records"] == 0
    assert r["run_complete"] is True
    capsys.readouterr()

    # Following resume: no mesh load, no mtime change, exit 0.
    outputs = [tmp_path / "out.zarr", restart]
    if with_stats:
        outputs.append(tmp_path / "out_stats.zarr")
    before = _all_mtimes(outputs)

    def _no_mesh(*a, **k):
        raise AssertionError("mesh loader must not be called")

    monkeypatch.setattr(kelp.tracking, "get_reader", _no_mesh)
    rc2 = main(["run", str(cfg), "--resume", "--max-wall", "600m"])
    assert rc2 == 0
    assert "nothing to do" in capsys.readouterr().out
    assert _all_mtimes(outputs) == before

    # Part B: kill right before mark_restart_complete on a fresh zero-step run
    # (step_i == -1, run_complete is False); following resume runs from step 0
    # and equals the uncut run.
    monkeypatch.undo()
    sub = tmp_path / "killed_zero"
    cfg_b = synth.case_2d_yaml(sub, **kw)
    rh.uncut(cfg_b)
    ref_b = sub / "ref"
    rh.move_outputs(sub, ref_b)

    real_mark = kwriters.mark_restart_complete
    killed_once = {"yes": False}

    def _mark_kill(path):
        if not killed_once["yes"]:
            killed_once["yes"] = True
            raise chain.Killed("mark-complete-zero")
        return real_mark(path)

    monkeypatch.setattr(kelp.tracking, "_resolve_time_bracket", lambda *a, **k: None)
    monkeypatch.setattr(kwriters, "mark_restart_complete", _mark_kill)
    with pytest.raises(chain.Killed):
        main(["run", str(cfg_b), "--resume", "--max-wall", "600m"])
    monkeypatch.undo()
    restart_b = sub / ("out_stats_restart.nc" if with_stats else "out_restart.nc")
    rb = kwriters.load_restart(str(restart_b))
    assert rb["step_i"] == -1 and rb["n_records"] == 0 and rb["run_complete"] is False

    rc3 = main(["run", str(cfg_b), "--resume", "--max-wall", "600m"])
    assert rc3 == 0
    rb2 = kwriters.load_restart(str(restart_b))
    assert rb2["step_i"] == 3 and rb2["n_records"] == 4 and rb2["run_complete"] is True
    rh.assert_runs_equal(sub, ref_b, label=f"zero-step-resume-{with_stats}")


# ---------------------------------------------------------------------------
# 8. A release on the first step without forcing; backward runs whose
#    particles all expire; a kill inside the final completion mark
# ---------------------------------------------------------------------------

def _edit_yaml(cfg: Path, **sections) -> Path:
    """Update keys of sections of a YAML configuration in place."""
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    for section, keys in sections.items():
        for k, v in keys.items():
            if v is None:
                doc.setdefault(section, {}).pop(k, None)
            else:
                doc.setdefault(section, {})[k] = v
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
@pytest.mark.parametrize("integ", ["euler-discrete", "rk2-interp"])
def test_release_on_first_step_without_forcing(tmp_path, ext, integ):
    """Five hourly records, eight requested steps and a second pulse due at
    step 5, the first step whose forcing is exhausted (``on_exhausted: stop``):
    a job cut after step 4 and its continuation equal the uncut run bit for bit
    (restart, trajectories, statistics).  The second pulse is never released:
    the step it is due on does not run.

    Kills mutant: activating the release before the forcing check (the uncut
    restart then holds the pulse as ALIVE, the continued one NOT_RELEASED).
    """
    from kelp.core.particles import ParticleStatus
    from kelp.writers import load_restart

    discrete = integ == "euler-discrete"
    cfg = synth.case_2d_yaml(
        tmp_path, ext=ext, n_steps=8, n_time=5, n_particles=4,
        integrator="euler" if discrete else "rk2",
        temporal_interp=not discrete, n_pulses=2, pulse_interval=5 * 3600.0,
        statistics=_stats_2d(),
    )
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)
    r_ref = load_restart(str(ref_dir / "out_stats_restart.nc"))
    assert r_ref["run_complete"] is True and int(r_ref["step_i"]) == 4

    rcs = rh.jobs(cfg, (4,))
    assert rcs == [75, 0]
    rh.assert_runs_equal(tmp_path, ref_dir, label=f"exhausted-release-{integ}{ext}")
    late = np.asarray(r_ref["state"].release_step) == 5
    assert late.any()
    assert (np.asarray(r_ref["state"].status)[late]
            == ParticleStatus.NOT_RELEASED).all()


def _backward_expiry_yaml(tmp_path: Path, writer: str) -> Path:
    """A backward RK2 run (interpolated) from the last of six hourly records,
    maximum age one step, five steps: every particle expires at step 1 and the
    later records hold no living particle."""
    if writer == "healpix-3d":
        # three records: two backward steps from the last, w recorded
        cfg = _build_healpix_3d_yaml(tmp_path)
        return _edit_yaml(cfg, mode={"time_dir": -1.0},
                          time={"start_time_idx": 2, "n_steps": 2,
                                "max_age_days": 1.0 / 24.0})
    ext = ".zarr" if writer == "zarr" else ".nc"
    kw: Dict[str, object] = {}
    if writer == "nc-stream":
        kw["output_flush_every"] = 1
    cfg = synth.case_2d_yaml(
        tmp_path, ext=ext, n_steps=5, n_time=6, n_particles=4,
        integrator="rk2", temporal_interp=True, max_age_days=1.0 / 24.0, **kw)
    return _edit_yaml(cfg, mode={"time_dir": -1.0},
                      time={"start_date": "2001-01-31T05:00"})


@pytest.mark.parametrize("writer", ["nc", "nc-stream", "zarr", "healpix-3d"])
def test_backward_all_expired_velocity_bits(tmp_path, writer):
    """A backward run whose particles all expire after one step, cut after
    step 0: the records after the expiry hold the same NaN bits (sign
    included) as the uncut run's, w too on a 3-D field.

    Kills mutant: a resumed state without velocity diagnostics on a step
    without living particles (the writer's positive NaN where the uncut run
    negates its masked velocities).
    """
    cfg = _backward_expiry_yaml(tmp_path, writer)
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)
    _, tv = rh.read_store(ref_dir / ("out.nc" if writer.startswith("nc") else "out.zarr"))
    assert np.signbit(tv["vel_u"][1][:, -1]).all()      # the uncut run's -NaN
    if writer == "healpix-3d":
        assert np.signbit(tv["vel_w"][1][:, -1]).all()

    rcs = rh.jobs(cfg, (0,))
    assert rcs == [75, 0]
    rh.assert_runs_equal(tmp_path, ref_dir, label=f"backward-expired-{writer}")


@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_kill_inside_final_mark_leaves_no_partial_restart(tmp_path, monkeypatch, ext):
    """A job killed inside the final completion mark (the copy of the restart
    written, not yet renamed) leaves ``<restart>.tmp<pid>`` behind; the next
    job marks the run complete and removes it, and a resubmission of the
    complete run removes such a file too.  The stores equal the uncut run.

    Kills mutants: no partial-file cleanup before the recovery mark; none on
    the complete-run return.
    """
    import shutil

    import kelp.writers as kwriters

    cfg = synth.case_2d_yaml(
        tmp_path, ext=ext, n_steps=6, checkpoint_freq=3, integrator="rk2",
        temporal_interp=True, statistics=_stats_2d())
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)

    restart = tmp_path / "out_stats_restart.nc"
    stale = Path(f"{restart}.tmp99999999")      # the copy of a killed job
    fired = {"yes": False}

    def _mark_killed_mid_copy(path):
        fired["yes"] = True
        shutil.copyfile(path, stale)
        raise chain.Killed("mark-copy")

    monkeypatch.setattr(kwriters, "mark_restart_complete", _mark_killed_mid_copy)
    _run_until_killed(cfg)
    assert fired["yes"] and stale.exists()
    monkeypatch.undo()

    rcs = rh.jobs(cfg, ())
    assert rcs == [0]
    assert kwriters.load_restart(str(restart))["run_complete"] is True
    assert not list(tmp_path.glob("out_stats_restart.nc.tmp*"))
    rh.assert_runs_equal(tmp_path, ref_dir, label=f"mark-kill{ext}")

    # the complete run resubmitted: the leftover of another killed mark goes
    shutil.copyfile(restart, stale)
    assert rh.jobs(cfg, ()) == [0]
    assert not list(tmp_path.glob("out_stats_restart.nc.tmp*"))
    rh.assert_runs_equal(tmp_path, ref_dir, label=f"mark-kill-resubmit{ext}")


# ---------------------------------------------------------------------------
# 9. Comparison helpers reject trajectory dimension and statistics group attrs
# ---------------------------------------------------------------------------

def test_comparison_helpers_reject_metadata_tampering(tmp_path):
    """``assert_stores_bitwise`` and ``assert_runs_equal`` reject a changed
    trajectory dimension name, a changed statistics item group attribute, and
    a changed stable statistics root attribute on a copied store."""
    import json
    import shutil

    from kelp.statistics.store import complete_generations

    cfg = synth.case_2d_yaml(
        tmp_path, ext=".zarr", n_steps=4, n_particles=6,
        integrator="rk2", temporal_interp=True,
        statistics=_stats_2d(every_nth=2, with_crossings=True),
    )
    rh.uncut(cfg)
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)

    base_copy = tmp_path / "copy_ok"
    shutil.copytree(ref_dir, base_copy)
    rh.assert_runs_equal(base_copy, ref_dir, label="baseline")

    # 1. Altered trajectory dimension name.
    dim_copy = tmp_path / "copy_dim"
    shutil.copytree(ref_dir, dim_copy)
    lon_meta = dim_copy / "out.zarr" / "lon" / "zarr.json"
    doc = json.loads(lon_meta.read_text(encoding="utf-8"))
    doc["dimension_names"][0] = "particle"
    lon_meta.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(AssertionError, match=r"dims of lon differ"):
        rh.assert_stores_bitwise(dim_copy / "out.zarr", ref_dir / "out.zarr", label="dim")
    with pytest.raises(AssertionError, match=r"dims of lon differ"):
        rh.assert_runs_equal(dim_copy, ref_dir, label="dim")

    # 2. Altered statistics item group attribute.
    gen = complete_generations(str(ref_dir / "out_stats.zarr"))[-1]
    item_copy = tmp_path / "copy_item_attr"
    shutil.copytree(ref_dir, item_copy)
    item_meta = item_copy / "out_stats.zarr" / f"gen_{gen:06d}" / "dense" / "presence" / "zarr.json"
    doc = json.loads(item_meta.read_text(encoding="utf-8"))
    doc.setdefault("attributes", {})["tampered_item_attr"] = 1
    item_meta.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(AssertionError, match=r"statistics item_attrs of 'presence' differ"):
        rh.assert_runs_equal(item_copy, ref_dir, label="item-attr")

    # 3. Altered stable statistics root attribute.
    root_copy = tmp_path / "copy_root_attr"
    shutil.copytree(ref_dir, root_copy)
    root_meta = root_copy / "out_stats.zarr" / "zarr.json"
    doc = json.loads(root_meta.read_text(encoding="utf-8"))
    doc["attributes"]["planned_steps"] = int(doc["attributes"]["planned_steps"]) + 1
    root_meta.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(AssertionError, match=r"statistics root_attrs differ"):
        rh.assert_runs_equal(root_copy, ref_dir, label="root-attr")
