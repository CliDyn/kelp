"""Particle pairs from the sixth seed column (``statistics.pairs``):
cluster-to-pair resolution, member checks, shard manifest validation,
compatibility record, resume, merges, leg driver and ``kelp info``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import DataConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import Statistic
from kelp.statistics.config import PairsSpec, info_lines, parse_statistics
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)

GRIDS = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
BOXES = {"src": {"grid": "g", "boxes": {"south": [3, 7, 3, 5], "north": [3, 7, 5, 7]}}}


def _counts(name: str = "n", by=("cell",), **kw) -> dict:
    return dict({"name": name, "type": "counts", "by": list(by), "grid": "g"}, **kw)


def _write_seeds(path: Path, rows, header: Optional[str] = None) -> None:
    lines: List[str] = []
    if header is not None:
        lines.append(header + "\n")
    for row in rows:
        lines.append(" ".join(str(x) for x in row) + "\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


def _seed_positions(path: Path):
    return [tuple(ln.split()[:2]) for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def _pair_seeds(path: Path, ids, *, release=None, weights=None) -> None:
    pos = _seed_positions(path)
    rel = [0] * len(pos) if release is None else list(release)
    wts = [1.0] * len(pos) if weights is None else list(weights)
    _write_seeds(path, [(lon, lat, "0.0", r, repr(float(w)), int(cid))
                        for (lon, lat), r, w, cid in zip(pos, rel, wts, ids)])


def _root_attrs(store: Path) -> dict:
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _hand_store(tmp_path: Path, name: str, section: dict, *, n_particles: int = 4,
                n_steps: int = 2, planned_steps: Optional[int] = None,
                particle_offset: int = 0, start_step_i: int = 0,
                t_g0: float = 0.0, particle_pairs=None, restart=None,
                data: Optional[DataConfig] = None) -> tuple:
    """Build and drive a hand-stepped statistics store, returning ``(store, restart_payload)``."""
    case = synth.case_2d(n_time=8, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    path = tmp_path / name
    kw: Dict[str, Any] = dict(
        n_particles=n_particles,
        planned_steps=start_step_i + n_steps if planned_steps is None else int(planned_steps),
        numerics=numerics, output_path=str(path), particle_offset=particle_offset,
        start_step_i=start_step_i, restart=restart, particle_pairs=particle_pairs,
    )
    if data is not None:
        kw["data"] = data
    stats = synth.stats_for(section, case, tmp_path, **kw)
    init = make_state(np.full(n_particles, 4.25), np.full(n_particles, 4.25))
    epoch = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    if restart is not None:
        stats.preflight(
            state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
            sim_time_start=t_g0 + start_step_i * 3600.0, start_time_idx=start_step_i,
            file_times=case.file_times, n_time_total=int(case.ds.sizes["time"]),
            on_exhausted="stop", temporal_interp=True, dt=3600.0, direction=1,
            start_step_i=start_step_i, n_steps=n_steps, particle_offset=particle_offset,
            realization_id=0,
        )
        stats.begin(
            mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=t_g0,
            on_axis=True, epoch=epoch, dt=3600.0, direction=1,
            start_step_i=start_step_i, n_steps=n_steps,
            particle_offset=particle_offset, realization_id=0,
        )
    else:
        stats.begin(
            mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=t_g0,
            on_axis=True, epoch=epoch, dt=3600.0, direction=1,
            start_step_i=start_step_i, n_steps=n_steps,
            particle_offset=particle_offset, realization_id=0,
        )
    for g in range(start_step_i, start_step_i + n_steps):
        synth.hand_step(stats, init, g, [ALIVE] * n_particles)
    payload = stats.commit(start_step_i + n_steps - 1)
    return path, payload


def _groups_file(tmp_path: Path, particle, job, group, *, name: str = "groups.nc",
                 var: str = "group") -> Path:
    import xarray as xr

    data_vars: Dict[str, Any] = {
        "particle": ("row", np.asarray(particle, dtype=np.int64)),
        var: ("row", np.asarray(group, dtype=np.int32)),
    }
    if job is not None:
        data_vars["job"] = ("row", np.asarray(job, dtype=np.int64))
    ds = xr.Dataset(data_vars)
    path = tmp_path / name
    ds.to_netcdf(path)
    return path


# ---------------------------------------------------------------------------
# Cluster resolution and member checks
# ---------------------------------------------------------------------------

def test_clusters_give_all_pairs_in_order():
    from kelp.statistics.pairs import resolve_pairs

    p = resolve_pairs(PairsSpec(3), [0, 7, 7, 5, 0, 5, 5], n_particles=7)
    assert list(zip(p.a.tolist(), p.b.tolist())) == [(1, 2), (3, 5), (3, 6), (5, 6)]
    assert (p.n, p.n_clusters, p.max_cluster) == (4, 2, 3)
    assert not p.a.flags.writeable and not p.b.flags.writeable
    assert p.sha256 == hashlib.sha256(np.array([0, 7, 7, 5, 0, 5, 5], "<i8").tobytes()).hexdigest()
    assert p.record() == {"max_cluster": 3, "pairs": 4, "sha256": p.sha256}


def test_pulses_repeat_the_clusters():
    from kelp.statistics.pairs import resolve_pairs

    p = resolve_pairs(PairsSpec(2), np.tile([1, 1, 0, 2, 2], 3), n_particles=15, n_pulses=3)
    assert list(zip(p.a.tolist(), p.b.tolist())) == [
        (0, 1), (3, 4), (5, 6), (8, 9), (10, 11), (13, 14),
    ]
    assert p.n_clusters == 6


def test_resolve_equals_a_brute_force_pairing():
    from kelp.statistics.pairs import resolve_pairs

    rng = np.random.default_rng(20261204)
    for trial in range(50):
        n_pulses = int(rng.integers(1, 4))
        max_c = int(rng.integers(2, 9))
        n_clusters_per_pulse = int(rng.integers(0, 8))
        n_zeros = int(rng.integers(0, 6))
        rows = [0] * n_zeros
        used_ids = rng.choice(np.arange(1, 500), size=n_clusters_per_pulse, replace=False)
        for cid in used_ids:
            sz = int(rng.integers(2, max_c + 1))
            rows.extend([int(cid)] * sz)
        if not rows:
            rows = [0, 0]
        arr = np.asarray(rows, dtype=np.int64)
        rng.shuffle(arr)
        tiled = np.tile(arr, n_pulses)
        S = arr.size

        got = resolve_pairs(PairsSpec(max_c), tiled, n_particles=tiled.size, n_pulses=n_pulses)

        # Brute-force reference: per pulse block, every pair (i, j) with i < j and equal positive id
        want_pairs: List[tuple] = []
        want_clusters = 0
        for pulse in range(n_pulses):
            base = pulse * S
            blk = tiled[base:base + S]
            by_id: Dict[int, List[int]] = {}
            for loc, cid in enumerate(blk.tolist()):
                if cid > 0:
                    by_id.setdefault(cid, []).append(base + loc)
            want_clusters += len(by_id)
            for members in by_id.values():
                for ii in range(len(members)):
                    for jj in range(ii + 1, len(members)):
                        want_pairs.append((members[ii], members[jj]))
        want_pairs.sort()

        assert list(zip(got.a.tolist(), got.b.tolist())) == want_pairs, trial
        assert got.n == len(want_pairs) and got.n_clusters == want_clusters, trial
        assert got.a.dtype == np.int64 and got.b.dtype == np.int64
        assert not got.a.flags.writeable and not got.b.flags.writeable


def test_a_column_without_clusters_gives_no_pair():
    from kelp.statistics.pairs import empty_pairs, resolve_pairs

    p = resolve_pairs(PairsSpec(2), np.zeros(4, np.int64), n_particles=4)
    assert (p.n, p.n_clusters, p.known) == (0, 0, True)
    assert p.a.dtype == np.int64 and p.a.shape == (0,)
    assert p.b.dtype == np.int64 and p.b.shape == (0,)
    assert p.summary_line() == "pairs: 0 pairs in 0 clusters (max_cluster 2)"

    p_two = resolve_pairs(PairsSpec(2), [0, 0, 0, 1, 1, 0], n_particles=6, n_pulses=2)
    assert list(zip(p_two.a.tolist(), p_two.b.tolist())) == [(3, 4)] and p_two.n_clusters == 1

    ep = empty_pairs(PairsSpec(3))
    assert ep.known is False and ep.max_cluster == 3 and ep.n == 0 and ep.n_clusters == 0


def test_large_ids_in_many_pulses():
    from kelp.statistics.pairs import resolve_pairs

    p = resolve_pairs(
        PairsSpec(2),
        np.tile(np.array([2 ** 52, 2 ** 52], np.int64), 2048),
        n_particles=4096, n_pulses=2048,
    )
    assert p.n == 2048 and p.n_clusters == 2048
    np.testing.assert_array_equal(p.a, np.arange(0, 4096, 2))
    np.testing.assert_array_equal(p.b, p.a + 1)


def test_single_member_and_oversized_cluster_are_refused():
    from kelp.statistics.pairs import resolve_pairs

    with pytest.raises(ValueError, match=r"cluster 9 has one member.*particle 2, seed row 3.*--keep-pairs"):
        resolve_pairs(PairsSpec(2), [1, 1, 9], n_particles=3)
    with pytest.raises(ValueError, match=r"cluster 9 has one member.*particle 102, seed row 3"):
        resolve_pairs(PairsSpec(2), [1, 1, 9, 2, 2, 0], n_particles=6, n_pulses=2, particle_offset=100)
    with pytest.raises(ValueError, match=r"cluster 1 has 3 members, more than max_cluster 2"):
        resolve_pairs(PairsSpec(2), [1, 1, 1], n_particles=3)
    with pytest.raises(ValueError, match=r"cluster id of particle 2 is -3.*whole number >= 0"):
        resolve_pairs(PairsSpec(2), [1, 1, -3], n_particles=3)
    with pytest.raises(ValueError, match=r"whole number >= 0"):
        resolve_pairs(PairsSpec(2), np.array([1.0, 1.0, 2.5]), n_particles=3)
    with pytest.raises(ValueError, match=r"3 ids for 4 particles"):
        resolve_pairs(PairsSpec(2), [1, 1, 0], n_particles=4)
    with pytest.raises(ValueError, match=r"5 particles are not 2 equal pulses"):
        resolve_pairs(PairsSpec(2), [1, 1, 2, 2, 0], n_particles=5, n_pulses=2)


def test_members_must_share_release_step_cohort_and_group():
    from kelp.statistics.pairs import check_members, resolve_pairs

    p = resolve_pairs(PairsSpec(2), [1, 1, 2, 2], n_particles=4)
    check_members(p, release_step=np.array([0, 0, 3, 3]), cohort=np.array([0, 0, 1, 1]),
                  group=np.array([2, 2, 0, 0]))
    with pytest.raises(ValueError, match=r"particles 102 and 103 of one cluster have the release steps 3 and 4"):
        check_members(p, release_step=np.array([0, 0, 3, 4]), particle_offset=100)
    with pytest.raises(ValueError, match=r"particles 2 and 3 of one cluster have the cohorts 1 and 2"):
        check_members(p, release_step=np.array([0, 0, 3, 3]), cohort=np.array([0, 0, 1, 2]))
    with pytest.raises(ValueError, match=r"particles 2 and 3 of one cluster have the groups 0 and 1"):
        check_members(p, release_step=np.array([0, 0, 3, 3]), cohort=np.array([0, 0, 1, 1]),
                      group=np.array([2, 2, 0, 1]))


# ---------------------------------------------------------------------------
# Run-level member checks and sixth-column dormancy
# ---------------------------------------------------------------------------

def test_set_refuses_a_cluster_of_mixed_release_steps_before_any_output(tmp_path):
    from kelp.tracking import run_tracking

    section = {"grids": GRIDS, "pairs": {"max_cluster": 2}, "items": [_counts()]}
    cfg = synth.case_2d_config(tmp_path, statistics=section, n_particles=4, n_steps=4,
                               checkpoint_freq=2)
    _pair_seeds(Path(cfg.data.inicloud), [1, 1, 2, 2], release=[0, 0, 0, 3600])
    before = set(os.listdir(tmp_path))
    with pytest.raises(ValueError, match=r"particles 2 and 3 of one cluster have the release steps 0 and 1"):
        run_tracking(cfg)
    assert set(os.listdir(tmp_path)) - before == set()


def test_set_refuses_a_cluster_of_mixed_cohorts_before_any_output(tmp_path):
    from kelp.tracking import run_tracking

    section = {
        "grids": GRIDS, "labels": BOXES, "pairs": {"max_cluster": 2},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
        "items": [_counts(by=("cell", "cohort"))],
    }
    cfg = synth.case_2d_config(tmp_path, statistics=section, n_particles=4, n_steps=4,
                               checkpoint_freq=2)
    # Cluster 1: both release at t=0, one in south box (lat 4.0), one in north box (lat 6.0)
    _write_seeds(Path(cfg.data.inicloud), [
        (4.5, 4.0, 0.0, 0, 1.0, 1),
        (4.5, 6.0, 0.0, 0, 1.0, 1),
        (4.5, 4.0, 0.0, 0, 1.0, 2),
        (4.8, 4.2, 0.0, 0, 1.0, 2),
    ])
    before = set(os.listdir(tmp_path))
    with pytest.raises(ValueError, match=r"particles 0 and 1 of one cluster have the cohorts \d+ and \d+"):
        run_tracking(cfg)
    assert set(os.listdir(tmp_path)) - before == set()


def test_set_refuses_a_cluster_of_mixed_groups_before_any_output(tmp_path):
    from kelp.tracking import run_tracking

    gbad = _groups_file(tmp_path, [0, 1, 2, 3], None, [0, 1, 2, 2], name="bad_groups.nc")
    section = {
        "grids": GRIDS, "pairs": {"max_cluster": 2},
        "groups": {"file": str(gbad), "var": "group"},
        "items": [_counts(by=("cell", "group"))],
    }
    cfg = synth.case_2d_config(tmp_path, statistics=section, n_particles=4, n_steps=4,
                               checkpoint_freq=2)
    _pair_seeds(Path(cfg.data.inicloud), [1, 1, 2, 2])
    before = set(os.listdir(tmp_path))
    with pytest.raises(ValueError, match=r"particles 0 and 1 of one cluster have the groups 0 and 1"):
        run_tracking(cfg)
    assert set(os.listdir(tmp_path)) - before == set()

    # Equal groups per cluster: builds, preflights and runs cleanly
    ggood = _groups_file(tmp_path, [0, 1, 2, 3], None, [0, 0, 1, 1], name="good_groups.nc")
    sec_ok = dict(section, groups={"file": str(ggood), "var": "group"})
    cfg_ok = dataclasses.replace(cfg, statistics=parse_statistics(sec_ok, tmp_path))
    run_tracking(cfg_ok)
    assert (tmp_path / "out_stats.zarr").is_dir()


def test_sixth_column_is_ignored_without_the_key(tmp_path):
    import netCDF4
    from kelp.tracking import run_tracking
    from tests._gen_statistics_golden import manifest_of

    section = {"grids": GRIDS, "items": [_counts()]}
    base = synth.case_2d_config(tmp_path / "base", statistics=section, n_particles=4, n_steps=4)
    pos = _seed_positions(Path(base.data.inicloud))
    seeds5 = tmp_path / "seeds5.dat"
    seeds6 = tmp_path / "seeds6.dat"
    _write_seeds(seeds5, [(lon, lat, "0.0", 0, "1.0") for lon, lat in pos])
    # Sixth column holds ids including a singleton (cluster 9): ignored without statistics.pairs
    _write_seeds(seeds6, [(lon, lat, "0.0", 0, "1.0", cid)
                          for (lon, lat), cid in zip(pos, [1, 1, 9, 0])])

    def _run_pair(with_stats: bool):
        trajs, manifests = {}, {}
        for tag, spath in (("five", seeds5), ("six", seeds6)):
            out_nc = tmp_path / f"{'s' if with_stats else 'n'}_{tag}.nc"
            cfg = dataclasses.replace(
                base,
                data=dataclasses.replace(base.data, inicloud=str(spath), output_path=str(out_nc)),
                statistics=base.statistics if with_stats else None,
            )
            run_tracking(cfg)
            with netCDF4.Dataset(str(out_nc)) as ds:
                ds.set_auto_mask(False)
                trajs[tag] = {k: np.array(v[...]) for k, v in ds.variables.items()}
            if with_stats:
                manifests[tag] = manifest_of(tmp_path / f"s_{tag}_stats.zarr")
        assert sorted(trajs["five"]) == sorted(trajs["six"])
        for k in trajs["five"]:
            a, b = trajs["five"][k], trajs["six"][k]
            assert a.dtype == b.dtype and a.shape == b.shape, k
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), k
        if with_stats:
            assert manifests["five"] == manifests["six"]
            assert "pairs" not in _root_attrs(tmp_path / "s_six_stats.zarr")["compat"]

    _run_pair(with_stats=True)
    _run_pair(with_stats=False)


# ---------------------------------------------------------------------------
# Argument rules, item binding and shard manifest rule
# ---------------------------------------------------------------------------

def test_particle_pairs_argument_rules(tmp_path):
    from kelp.statistics.pairs import resolve_pairs

    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    sec_with = {"grids": GRIDS, "pairs": {"max_cluster": 3}, "items": [_counts()]}
    sec_without = {"grids": GRIDS, "items": [_counts()]}

    # Missing with the key
    with pytest.raises(ValueError, match=r"statistics\.pairs:.*no particle_pairs"):
        synth.stats_for(sec_with, case, tmp_path, n_particles=4, planned_steps=2,
                        numerics=numerics)
    # Given without the key
    with pytest.raises(ValueError, match=r"build_statistics_set: particle_pairs given.*no statistics\.pairs"):
        synth.stats_for(sec_without, case, tmp_path, n_particles=4, planned_steps=2,
                        numerics=numerics, particle_pairs=[1, 1, 2, 2])
    # Pre-resolved ParticlePairs with wrong particle count
    pp_other_n = resolve_pairs(PairsSpec(3), [1, 1, 2, 2, 0, 0], n_particles=6)
    with pytest.raises(ValueError, match=r"statistics\.pairs:.*6 particles.*4 particles"):
        synth.stats_for(sec_with, case, tmp_path, n_particles=4, planned_steps=2,
                        numerics=numerics, particle_pairs=pp_other_n)
    # Pre-resolved ParticlePairs with wrong max_cluster
    pp_other_m = resolve_pairs(PairsSpec(2), [1, 1, 2, 2], n_particles=4)
    with pytest.raises(ValueError, match=r"statistics\.pairs:.*max_cluster 2.*max_cluster 3"):
        synth.stats_for(sec_with, case, tmp_path, n_particles=4, planned_steps=2,
                        numerics=numerics, particle_pairs=pp_other_m)
    # Default class attribute on Statistic and bind_pairs wiring
    assert Statistic.needs_pairs is False
    from kelp.statistics.items import Counts

    bound = []

    class _NeedsPairsCounts(Counts):
        needs_pairs = True

        def bind_pairs(self, pp):
            bound.append(pp)

    from kelp.statistics import base as stats_base
    orig_cls = stats_base.ITEM_TYPES["counts"]
    try:
        stats_base.ITEM_TYPES["counts"] = _NeedsPairsCounts
        st_bound = synth.stats_for(sec_with, case, tmp_path, n_particles=4, planned_steps=2,
                                   numerics=numerics, particle_pairs=[1, 1, 2, 2])
        assert len(bound) == 1 and bound[0] is st_bound.pairs
    finally:
        stats_base.ITEM_TYPES["counts"] = orig_cls


def test_shard_split_without_keep_pairs_is_refused(tmp_path):
    from utils.split_seeds import split_seeds

    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    section = {"grids": GRIDS, "pairs": {"max_cluster": 4}, "items": [_counts()]}

    # 8 rows: cluster 2 has 4 members -> nominal split into 2 shards cuts it 2 | 2 (no singletons!)
    full = tmp_path / "full.dat"
    ids = [1, 1, 2, 2, 2, 2, 3, 3]
    _write_seeds(full, [(4.0 + 0.1 * i, 4.5, 0.0, 0, 1.0, cid) for i, cid in enumerate(ids)])

    # Split WITHOUT --keep-pairs: refused naming --keep-pairs
    no_flag_dir = tmp_path / "no_flag"
    shards_bad = split_seeds(full, 2, outdir=no_flag_dir, keep_pairs=False)
    with pytest.raises(ValueError, match=r"written without --keep-pairs"):
        synth.stats_for(
            section, case, tmp_path, n_particles=4, planned_steps=2, numerics=numerics,
            particle_offset=0, particle_pairs=[1, 1, 2, 2],
            data=DataConfig(inicloud=str(shards_bad[0])),
        )

    # Split WITH --keep-pairs: builds cleanly
    ok_dir = tmp_path / "with_flag"
    shards_ok = split_seeds(full, 2, outdir=ok_dir, keep_pairs=True)
    meta = np.load(ok_dir / "shards_meta.npz")
    for k, sf in enumerate(shards_ok):
        off = int(meta["offsets"][k])
        cnt = int(meta["counts"][k])
        st = synth.stats_for(
            section, case, tmp_path, n_particles=cnt, planned_steps=2, numerics=numerics,
            particle_offset=off, particle_pairs=ids[off:off + cnt],
            data=DataConfig(inicloud=str(sf)),
        )
        assert st.pairs is not None

    # Manifest does not list this shard
    with pytest.raises(ValueError, match=r"does not list this shard"):
        synth.stats_for(
            section, case, tmp_path, n_particles=4, planned_steps=2, numerics=numerics,
            particle_offset=99, particle_pairs=[1, 1, 2, 2],
            data=DataConfig(inicloud=str(shards_ok[0])),
        )

    # Hand-made shard (data.particle_offset, no manifest beside seed file)
    with pytest.raises(ValueError, match=r"was not found"):
        synth.stats_for(
            section, case, tmp_path, n_particles=4, planned_steps=2, numerics=numerics,
            particle_offset=4, particle_pairs=[1, 1, 2, 2],
            data=DataConfig(inicloud=str(full), particle_offset=4),
        )

    # Unsharded run needs no manifest
    st_full = synth.stats_for(
        section, case, tmp_path, n_particles=8, planned_steps=2, numerics=numerics,
        particle_offset=0, particle_pairs=ids, data=DataConfig(inicloud=str(full)),
    )
    assert st_full.pairs.n == 8 and st_full.pairs.n_clusters == 3


# ---------------------------------------------------------------------------
# Resume and merges
# ---------------------------------------------------------------------------

def test_resume_with_another_cluster_column_is_refused(tmp_path):
    section = {"grids": GRIDS, "pairs": {"max_cluster": 2}, "items": [_counts()]}
    _store1, restart = _hand_store(
        tmp_path, "leg0.zarr", section, n_particles=4, n_steps=2, planned_steps=4,
        particle_pairs=[1, 1, 2, 2],
    )
    # Resuming with a different pairing must be refused naming pairs and sha256
    with pytest.raises(ValueError, match=r"pairs\.sha256"):
        _hand_store(
            tmp_path, "leg1_bad.zarr", section, n_particles=4, n_steps=2, planned_steps=4,
            start_step_i=2, particle_pairs=[1, 2, 1, 2], restart=restart,
        )
    # Resuming with the same pairing succeeds
    store2, _ = _hand_store(
        tmp_path, "leg1_ok.zarr", section, n_particles=4, n_steps=2, planned_steps=4,
        start_step_i=2, particle_pairs=[1, 1, 2, 2], restart=restart,
    )
    assert _root_attrs(store2)["compat"]["pairs"] == restart["meta"]["compat"]["pairs"]


def test_merged_pairs_record():
    from kelp.statistics.pairs import merged_record

    recs = [
        (0, 4, {"max_cluster": 2, "pairs": 2, "sha256": "aa"}),
        (4, 2, {"max_cluster": 2, "pairs": 1, "sha256": "bb"}),
    ]
    m = merged_record("shards", recs)
    assert m == {
        "max_cluster": 2,
        "pairs": 3,
        "sha256": hashlib.sha256(b'[[0,4,"aa"],[4,2,"bb"]]').hexdigest(),
    }
    mj = merged_record("jobs", recs)
    assert mj["sha256"] is None and mj["pairs"] == 3 and mj["max_cluster"] == 2
    with pytest.raises(ValueError, match=r"legs"):
        merged_record("legs", recs)
    with pytest.raises(ValueError, match=r"no part"):
        merged_record("shards", [])


def test_merges_of_stores_with_pairs(tmp_path):
    from kelp.statistics.merge import concat_statistics
    from kelp.statistics.pairs import merged_record
    from utils.split_seeds import split_seeds

    hr = {"particles": 100, "steps": 100}
    sec2 = {"grids": GRIDS, "headroom": hr, "beyond_max": "count",
            "pairs": {"max_cluster": 2}, "items": [_counts()]}
    sec3 = {"grids": GRIDS, "headroom": hr, "beyond_max": "count",
            "pairs": {"max_cluster": 3}, "items": [_counts()]}
    sec_none = {"grids": GRIDS, "headroom": hr, "beyond_max": "count",
                "items": [_counts()]}

    # Two shards with --keep-pairs manifest
    full = tmp_path / "full.dat"
    ids = [1, 1, 2, 2, 3, 3, 0, 0]
    _write_seeds(full, [(4.25, 4.25, 0.0, 0, 1.0, cid) for cid in ids])
    sh_dir = tmp_path / "shards"
    shards = split_seeds(full, 2, outdir=sh_dir, keep_pairs=True)
    meta = np.load(sh_dir / "shards_meta.npz")

    s0, _ = _hand_store(
        tmp_path, "s0.zarr", sec2, n_particles=int(meta["counts"][0]), n_steps=2,
        particle_offset=int(meta["offsets"][0]),
        particle_pairs=ids[int(meta["offsets"][0]):int(meta["offsets"][0]) + int(meta["counts"][0])],
        data=DataConfig(inicloud=str(shards[0])),
    )
    s1, _ = _hand_store(
        tmp_path, "s1.zarr", sec2, n_particles=int(meta["counts"][1]), n_steps=2,
        particle_offset=int(meta["offsets"][1]),
        particle_pairs=ids[int(meta["offsets"][1]):int(meta["offsets"][1]) + int(meta["counts"][1])],
        data=DataConfig(inicloud=str(shards[1])),
    )
    ms = tmp_path / "merged_shards.zarr"
    concat_statistics([str(s0), str(s1)], str(ms), kind="shards",
                      manifest=str(sh_dir / "shards_meta.npz"))
    r0 = json.loads(_root_attrs(s0)["compat"]["pairs"]["text"])
    r1 = json.loads(_root_attrs(s1)["compat"]["pairs"]["text"])
    want_s = merged_record("shards", [
        (int(meta["offsets"][0]), int(meta["counts"][0]), r0),
        (int(meta["offsets"][1]), int(meta["counts"][1]), r1),
    ])
    got_s = _root_attrs(ms)["compat"]["pairs"]
    assert json.loads(got_s["text"]) == want_s
    assert got_s["sha256"] == hashlib.sha256(got_s["text"].encode("utf-8")).hexdigest()

    # Two legs keep the inputs' record; legs with different cluster columns are refused on pairs.sha256
    l0, rest0 = _hand_store(tmp_path, "l0.zarr", sec2, n_particles=4, n_steps=2, planned_steps=4,
                            particle_pairs=[1, 1, 2, 2])
    l1, _ = _hand_store(tmp_path, "l1.zarr", sec2, n_particles=4, n_steps=2, planned_steps=4,
                        start_step_i=2, particle_pairs=[1, 1, 2, 2], restart=rest0)
    ml = tmp_path / "merged_legs.zarr"
    concat_statistics([str(l0), str(l1)], str(ml), kind="legs")
    assert _root_attrs(ml)["compat"]["pairs"] == _root_attrs(l0)["compat"]["pairs"]
    l_other, _ = _hand_store(tmp_path, "l_other.zarr", sec2, n_particles=4, n_steps=2,
                             planned_steps=4, particle_pairs=[1, 2, 1, 2])
    with pytest.raises(ValueError, match=r"differ in pairs\.sha256"):
        concat_statistics([str(l0), str(l_other)], str(tmp_path / "bad_legs.zarr"), kind="legs")

    # Two jobs carry merged record with sha256 None and summed pairs
    sec_j0 = dict(sec2, job=0)
    sec_j1 = dict(sec2, job=1)
    j0, _ = _hand_store(tmp_path, "j0.zarr", sec_j0, n_particles=4, n_steps=2,
                        t_g0=0.0, particle_pairs=[1, 1, 2, 2])
    j1, _ = _hand_store(tmp_path, "j1.zarr", sec_j1, n_particles=4, n_steps=2,
                        t_g0=7200.0, particle_pairs=[5, 5, 0, 0])
    mj = tmp_path / "merged_jobs.zarr"
    concat_statistics([str(j0), str(j1)], str(mj), kind="jobs")
    got_j = json.loads(_root_attrs(mj)["compat"]["pairs"]["text"])
    assert got_j == {"max_cluster": 2, "pairs": 3, "sha256": None}

    # Shards with max_cluster 2 vs 3 refused naming pairs.max_cluster
    s1_m3, _ = _hand_store(
        tmp_path, "s1_m3.zarr", sec3, n_particles=int(meta["counts"][1]), n_steps=2,
        particle_offset=int(meta["offsets"][1]),
        particle_pairs=ids[int(meta["offsets"][1]):int(meta["offsets"][1]) + int(meta["counts"][1])],
        data=DataConfig(inicloud=str(shards[1])),
    )
    with pytest.raises(ValueError, match=r"pairs\.max_cluster"):
        concat_statistics([str(s0), str(s1_m3)], str(tmp_path / "bad_m.zarr"), kind="shards",
                          manifest=str(sh_dir / "shards_meta.npz"))

    # One input without pairs section merged with one that has it -> refused naming pairs
    j1_no, _ = _hand_store(tmp_path, "j1_no.zarr", dict(sec_none, job=1),
                           n_particles=4, n_steps=2, t_g0=7200.0)
    with pytest.raises(ValueError, match=r"pairs"):
        concat_statistics([str(j0), str(j1_no)], str(tmp_path / "bad_miss.zarr"), kind="jobs")
    # Same statistics text, but compat["pairs"] missing in one input -> refused naming pairs
    import zarr
    g = zarr.open_group(str(j1), mode="r+")
    compat_no_pairs = dict(g.attrs["compat"])
    compat_no_pairs.pop("pairs", None)
    g.attrs["compat"] = compat_no_pairs
    with pytest.raises(ValueError, match=r"differ in pairs"):
        concat_statistics([str(j0), str(j1)], str(tmp_path / "bad_compat_pairs.zarr"), kind="jobs")


# ---------------------------------------------------------------------------
# Multi-realization, leg driver and kelp info
# ---------------------------------------------------------------------------

def test_realizations_share_one_pairs_object(tmp_path, monkeypatch):
    from kelp.statistics import collection
    from kelp.statistics import pairs as pairs_module
    from kelp.tracking import run_tracking

    section = {"grids": GRIDS, "pairs": {"max_cluster": 2}, "items": [_counts()]}
    cfg = synth.case_2d_config(tmp_path / "m", statistics=section, n_particles=4,
                               n_steps=2, num_runs=2, run_interval=1)
    _pair_seeds(Path(cfg.data.inicloud), [1, 1, 2, 2])
    calls = []
    for mod in (pairs_module, collection):
        def counting(*a, _real=mod.resolve_pairs, **kw):
            calls.append(1)
            return _real(*a, **kw)
        monkeypatch.setattr(mod, "resolve_pairs", counting)
    built = []
    real_build = collection.build_statistics_set

    def spy(*a, **kw):
        s = real_build(*a, **kw)
        built.append(s)
        return s

    monkeypatch.setattr(collection, "build_statistics_set", spy)
    run_tracking(cfg)
    monkeypatch.undo()
    assert len(calls) == 1 and len(built) == 2
    assert built[0].pairs is built[1].pairs
    assert any("pairs: 2 pairs in 2 clusters (max_cluster 2)" in ln
               for ln in built[0].summary_lines())


def test_leg_driver_runs_a_config_with_pairs(tmp_path):
    from kelp.statistics.merge import concat_statistics
    from kelp.statistics.pairs import resolve_pairs
    from tests._stats_chain import exec_driver, run_legs

    section = {"grids": GRIDS, "pairs": {"max_cluster": 3}, "items": [_counts()]}
    yml = synth.case_2d_yaml(tmp_path / "drv", statistics=section, n_particles=5, n_steps=4)
    ids = [1, 1, 1, 2, 2]
    _pair_seeds(tmp_path / "drv" / "seeds.dat", ids)
    seg_dir = tmp_path / "drv" / "segments"
    rst_dir = tmp_path / "drv" / "restarts"
    exec_driver(yml, seg_dir, rst_dir, every=2)

    stores = sorted(seg_dir.glob("stats_*.zarr"))
    assert len(stores) == 2
    want = resolve_pairs(PairsSpec(3), ids, n_particles=5).record()
    for st in stores:
        assert json.loads(_root_attrs(st)["compat"]["pairs"]["text"]) == want
    merged = tmp_path / "drv" / "merged.zarr"
    concat_statistics([str(s) for s in stores], str(merged), kind="legs")
    assert json.loads(_root_attrs(merged)["compat"]["pairs"]["text"]) == want

    # Also exercise tests/_stats_chain.run_legs (_job)
    from kelp.core.config import load_config
    cfg = load_config(str(yml))
    res = run_legs(cfg, tmp_path / "legs_work", every=2)
    assert len(res["stores"]) == 2
    assert json.loads(_root_attrs(Path(res["stores"][0]))["compat"]["pairs"]["text"]) == want


def test_kelp_info_pairs_line(tmp_path, capsys):
    from kelp.cli.main import main as cli_main

    section = {"grids": GRIDS, "pairs": {"max_cluster": 3}, "items": [_counts()]}
    yml = synth.case_2d_yaml(tmp_path / "with_seeds", statistics=section, n_particles=5, n_steps=4)
    _pair_seeds(tmp_path / "with_seeds" / "seeds.dat", [1, 1, 1, 2, 2])
    rc = cli_main(["info", str(yml)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "    pairs: 4 pairs in 2 clusters (max_cluster 3)" in out

    # Without the seed file on disk
    cfg = synth.case_2d_config(tmp_path / "no_seeds", statistics=section, n_particles=4, n_steps=4)
    os.remove(cfg.data.inicloud)
    lines = info_lines(cfg, None)
    assert any("pairs: max_cluster 3; the cluster column is known at run start" in ln
               for ln in lines), lines


def test_kelp_info_refuses_what_the_run_refuses(tmp_path):
    from utils.split_seeds import split_seeds

    section = {"grids": GRIDS, "pairs": {"max_cluster": 4}, "items": [_counts()]}
    cfg = synth.case_2d_config(tmp_path / "base", statistics=section, n_particles=8, n_steps=4)
    full = Path(cfg.data.inicloud)
    ids = [1, 1, 2, 2, 2, 2, 3, 3]
    _write_seeds(full, [(4.0 + 0.1 * i, 4.5, 0.0, 0, 1.0, cid) for i, cid in enumerate(ids)])

    # Shard cut without --keep-pairs: info_lines refuses with the run's message
    bad_shards = split_seeds(full, 2, outdir=tmp_path / "bad_shards", keep_pairs=False)
    cfg_bad = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, inicloud=str(bad_shards[0])))
    with pytest.raises(ValueError, match=r"written without --keep-pairs"):
        info_lines(cfg_bad, None)

    # Seed file with a cluster of one: resolve_pairs' message
    one_file = tmp_path / "singleton.dat"
    _write_seeds(one_file, [
        (4.0, 4.5, 0.0, 0, 1.0, 1),
        (4.1, 4.5, 0.0, 0, 1.0, 1),
        (4.2, 4.5, 0.0, 0, 1.0, 9),
    ])
    cfg_one = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, inicloud=str(one_file)))
    with pytest.raises(ValueError, match=r"cluster 9 has one member.*particle 2, seed row 3"):
        info_lines(cfg_one, None)

    # Same file split with --keep-pairs: returns the pairs line
    ok_shards = split_seeds(full, 2, outdir=tmp_path / "ok_shards", keep_pairs=True)
    cfg_ok = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, inicloud=str(ok_shards[0])))
    lines = info_lines(cfg_ok, None)
    assert any("pairs: 7 pairs in 2 clusters (max_cluster 4)" in ln for ln in lines), lines
