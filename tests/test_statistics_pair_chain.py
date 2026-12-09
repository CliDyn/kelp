"""Integration tests for shards, legs, jobs, kills and multi-realization runs
with ``statistics.pairs`` and ``pair_separation``.

One configured 2-D case (``tests._stats_synth.case_2d_yaml``, RK2,
uniform-Kh diffusion, stochastic beaching with resuspension, daily cohorts by
``release_time``) uses a six-column seed file containing five clusters of two,
one cluster of three, two unpaired rows and one delayed cluster of two, all on
consecutive rows.  The statistics section configures ``pairs: {max_cluster: 3}``,
a ``pair_separation`` item with ages, separation bins, moments, six separation
scales, exit-time bins, event logging and ``by: [cohort]``, alongside a
``counts`` item.

Store comparisons use :func:`tests._gen_statistics_golden.manifest_of`,
restricted to the latest complete generation's dense groups and arrays,
end-of-store tables and canonical event rows.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import yaml

import kelp
from tests import _gen_statistics_golden as golden
from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

#: Lon-lat grid for the companion ``counts`` item.
GRID_LON = [3.0, 7.0, 0.5]
GRID_LAT = [3.0, 7.0, 0.5]

#: Seventeen six-column seed rows: (lon, lat, release_sec, weight, cluster_id).
#: - Clusters 1..5: five pairs released at t=0 with coincident members (diffusion separates them).
#: - Cluster 6: one cluster of three released at t=0 (3 pairs).
#: - Two unpaired rows (cluster_id = 0) released at t=0.
#: - Cluster 7: one delayed pair released at t=24h (second daily cohort).
#: All clusters occupy consecutive rows.
SEEDS: List[Tuple[float, float, int, float, int]] = [
    (4.00, 4.40, 0, 1.0, 1),
    (4.00, 4.40, 0, 1.0, 1),
    (4.25, 4.80, 0, 1.0, 2),
    (4.25, 4.80, 0, 1.0, 2),
    (4.50, 5.20, 0, 1.0, 3),
    (4.50, 5.20, 0, 1.0, 3),
    (4.75, 4.60, 0, 1.0, 4),
    (4.75, 4.60, 0, 1.0, 4),
    (5.00, 5.40, 0, 1.0, 5),
    (5.00, 5.40, 0, 1.0, 5),
    (4.40, 5.00, 0, 1.0, 6),
    (4.40, 5.00, 0, 1.0, 6),
    (4.40, 5.00, 0, 1.0, 6),
    (4.10, 5.60, 0, 1.0, 0),
    (5.20, 4.30, 0, 1.0, 0),
    (4.30, 4.70, 86400, 1.0, 7),
    (4.30, 4.70, 86400, 1.0, 7),
]

#: Six separation scales (km) from roughly one diffusive step upwards.
SCALES_KM = [1.5, 3.0, 5.0, 8.0, 12.0, 18.0]

#: Run length in hourly steps (36 h covers day 1 and 12 h of day 2).
N_STEPS = 36
#: Leg cut inside active open intervals (before cluster 7 releases at step 24).
LEG_CUT = 18


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _write_seeds(path: Path, rows: Sequence[Tuple[float, float, int, float, int]] = SEEDS) -> Path:
    path.write_text(
        "".join(
            f"{lon:.6f} {lat:.6f} 0.0 {int(rel)} {w!r} {int(cid)}\n"
            for lon, lat, rel, w, cid in rows
        ),
        encoding="utf-8",
    )
    return path


def _section(*, job: Optional[int] = None,
             headroom: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The configured statistics section shared by the integration tests."""
    sec: Dict[str, Any] = {
        "headroom": headroom or {"particles": 200, "steps": 200},
        "grids": {"g": {"lonlat": {"lon": GRID_LON, "lat": GRID_LAT}}},
        "cohorts": {
            "by": ["release_time"],
            "release_time": {"bins_days": 1.0, "origin": synth.T0},
        },
        "pairs": {"max_cluster": 3},
        "items": [
            {
                "name": "sep",
                "type": "pair_separation",
                "by": ["cohort"],
                "ages_days": [0.125, 0.25, 0.5, 1.0],
                "separation_bins_km": [0.0, 2.0, 5.0, 10.0, 20.0, 40.0],
                "moments": True,
                "scales_km": list(SCALES_KM),
                "tau_bins_days": [0.0, 0.125, 0.25, 0.5, 1.0],
                "log": True,
            },
            {
                "name": "cnt",
                "type": "counts",
                "by": ["cell", "cohort"],
                "grid": "g",
            },
        ],
    }
    if job is not None:
        sec["job"] = int(job)
    return sec


def _make_case(tmp: Path, *, n_steps: int = N_STEPS, n_time: Optional[int] = None,
               diffusion: bool = True, beaching: str = "stochastic",
               job: Optional[int] = None,
               seeds: Sequence[Tuple[float, float, int, float, int]] = SEEDS,
               node_velocity: bool = False, shear_u: bool = False,
               **extra: Any) -> Path:
    """Write the configured YAML case (mesh, forcing, seeds, config) under ``tmp``."""
    from kelp.core.config import BeachingConfig, DiffusionConfig

    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    seed_file = _write_seeds(tmp / "seeds_6col.dat", seeds)
    diff_cfg = (
        DiffusionConfig(enabled=True, scheme="uniform",
                        kh_zonal=1200.0, kh_meridional=1200.0, seed=7)
        if diffusion else DiffusionConfig(enabled=False)
    )
    if beaching == "stochastic":
        beach_cfg = BeachingConfig(
            enabled=True, criteria=["stochastic"], depth_min=0.3,
            zone_depth=200.0, t_beach=2.0 * 86400.0,
            resuspension="stochastic", t_resuspend=6.0 * 3600.0, seed=13,
        )
    elif beaching == "on_failure":
        beach_cfg = BeachingConfig(enabled=True, criteria=["on_failure"], depth_min=0.3)
    else:
        beach_cfg = BeachingConfig(enabled=False)

    sec = _section(job=job)
    cfg_yaml = synth.case_2d_yaml(
        tmp, n_steps=n_steps, n_time=n_time, node_velocity=node_velocity or shear_u,
        statistics=sec, inicloud=str(seed_file),
        diffusion=diff_cfg, beaching=beach_cfg, **extra,
    )
    if shear_u:
        import xarray as xr
        nc = tmp / "vel.nc"
        gx, gy = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)
        lon_n = gx.ravel()
        lat_n = gy.ravel()
        with xr.open_dataset(nc, decode_times=False) as ds:
            data = ds.load()
        nt = int(data.sizes["time"])
        # Deterministic meridional shear separates pairs offset in latitude smoothly.
        u_nod = 0.25 + 1.2 * (lat_n - 3.5)
        v_nod = 0.15 * (lon_n - 4.0)
        data["unod"] = (("time", "nod2"), np.broadcast_to(u_nod[None, :], (nt, lon_n.size)).copy())
        data["vnod"] = (("time", "nod2"), np.broadcast_to(v_nod[None, :], (nt, lon_n.size)).copy())
        data.to_netcdf(nc)
    return cfg_yaml


# ---------------------------------------------------------------------------
# Run, merge and manifest helpers
# ---------------------------------------------------------------------------

def _load(yaml_path: Path):
    from kelp.core.config import load_config
    return load_config(str(yaml_path))


def _store_of(cfg) -> Path:
    p = Path(cfg.data.output_path)
    return p.with_name(f"{p.stem}_stats.zarr")


def _run_cfg(cfg) -> Path:
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    return _store_of(cfg)


def _variant(cfg, out: Path, *, job: Optional[int] = None, inicloud: Optional[Path] = None,
             output_freq: Optional[int] = None, **time_kw: Any):
    data = dataclasses.replace(
        cfg.data, output_path=str(out),
        **({} if inicloud is None else {"inicloud": str(inicloud)}),
    )
    kw: Dict[str, Any] = {"data": data}
    if time_kw:
        kw["time"] = dataclasses.replace(cfg.time, **time_kw)
    if output_freq is not None:
        kw["numerics"] = dataclasses.replace(cfg.numerics, output_freq=int(output_freq))
    if job is not None:
        kw["statistics"] = dataclasses.replace(cfg.statistics, job=int(job))
    return dataclasses.replace(cfg, **kw)


def _yaml_variant(base: Path, name: str, *, statistics: Optional[dict] = None,
                  **sections: Dict[str, Any]) -> Path:
    doc = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    for sec, kv in sections.items():
        doc.setdefault(sec, {}).update(kv)
    if statistics is not None:
        doc["statistics"] = statistics
    p = Path(base).with_name(name)
    p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return p


def _split_keep_pairs(seeds: Path, k: int, outdir: Path) -> Tuple[List[Path], Path]:
    from split_seeds import split_seeds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = split_seeds(seeds, k, outdir=outdir, keep_pairs=True)
    return [Path(f) for f in files], Path(outdir) / "shards_meta.npz"


def _merge(inputs: Sequence[Path], out: Path, kind: str, **kw: Any) -> Path:
    from kelp.statistics.merge import concat_statistics
    return concat_statistics([str(p) for p in inputs], str(out), kind=kind, **kw)


def _subkey_cols(subkey) -> tuple:
    if isinstance(subkey, str):
        return (subkey,)
    return tuple(subkey)


def _canonical_rows(store: Path, gen_n: int, sid: str, info: dict) -> Dict[str, np.ndarray]:
    from kelp.statistics.store import iter_canonical_rows
    item = info.get("item", sid)
    stream = info.get("stream")
    blocks = list(iter_canonical_rows(str(store), item, gen_n, stream=stream))
    if not blocks:
        return {c: np.zeros(0, dtype=np.dtype(dt)) for c, dt in info["columns"]}
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def content_manifest(
    store_path: Path,
    *,
    particle_map: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    particle_columns: Sequence[str] = ("particle", "partner", "a", "b"),
) -> Dict[str, Any]:
    """Content manifest built from :func:`tests._gen_statistics_golden.manifest_of`,
    restricted to the latest complete generation's dense groups and arrays,
    end-of-store tables and canonical event rows.

    When ``particle_map(job, idx)`` is given (comparing a jobs-merged store
    against one combined run), per-row ``job`` and ``last_covered_step``
    columns are verified and stripped after remapping every column listed in
    ``particle_columns`` and sorting tables/rows into canonical order.
    """
    from kelp.statistics.store import complete_generations, read_generation, read_record

    store = Path(store_path)
    full = golden.manifest_of(store)
    gen_n = complete_generations(str(store))[-1]
    rec = read_record(str(store), gen_n)
    prefix = f"gen_{gen_n:06d}/"
    pcols = frozenset(particle_columns)

    out: Dict[str, Any] = {}
    # 1. Dense groups (item attributes) and dense arrays (and coordinates)
    dense_prefix = prefix + "dense/"
    for key, val in full.items():
        if key.startswith(dense_prefix):
            out[key[len(prefix):]] = val

    # 2. End-of-store tables
    tables_prefix = prefix + "tables/"
    if particle_map is None:
        for key, val in full.items():
            if key.startswith(tables_prefix) and "sha256" in val:
                out[key[len(prefix):]] = val
    else:
        gen = read_generation(str(store), gen_n)
        set_job = gen["tables"]["_set"]["job"][0]
        set_part = particle_map(set_job, gen["tables"]["_set"]["particle"][0]).astype(np.int64)
        set_order = np.argsort(set_part, kind="mergesort")
        for group, arrays in sorted(gen["tables"].items()):
            assert "job" in arrays and "last_covered_step" in arrays, (group, sorted(arrays))
            grp_job = arrays["job"][0]
            row_dim = arrays["job"][1][0]
            remapped: Dict[str, tuple] = {}
            for name, (arr, dims) in arrays.items():
                if name in ("job", "last_covered_step"):
                    continue
                if name in pcols:
                    arr = particle_map(grp_job, arr).astype(np.int64)
                remapped[name] = (arr, tuple(dims))
            if row_dim == "particle":
                order = set_order
            elif row_dim == "pair":
                if remapped["a"][0].size > 0:
                    order = np.lexsort((remapped["b"][0], remapped["a"][0]))
                else:
                    order = np.arange(0, dtype=np.int64)
            else:
                order = None
            for name, (arr, dims) in sorted(remapped.items()):
                if order is not None and row_dim in dims:
                    ax = dims.index(row_dim)
                    arr = np.take(arr, order, axis=ax)
                out[f"tables/{group}/{name}"] = {
                    "dtype": arr.dtype.str if arr.dtype.kind not in "OUST" else "str",
                    "shape": list(arr.shape),
                    "dims": [str(d) for d in dims],
                    "attrs": {},
                    "sha256": golden._array_sha256(arr),
                }

    # 3. Rows in canonical order
    for sid, info in sorted(rec.get("streams", {}).items()):
        rows = _canonical_rows(store, gen_n, sid, info)
        if particle_map is not None:
            if rows and "job" in rows:
                job_col = rows.pop("job")
                for col in pcols:
                    if col in rows:
                        rows[col] = particle_map(job_col, rows[col]).astype(np.int64)
                sub = _subkey_cols(info["subkey"])
                if rows["particle"].size > 0:
                    keys = (
                        [rows["ordinal"], rows["g"]]
                        + [rows[k] for k in reversed(sub)]
                        + [rows["particle"]]
                    )
                    order = np.lexsort(tuple(keys))
                    rows = {c: v[order] for c, v in rows.items()}
        for col, arr in sorted(rows.items()):
            out[f"rows/{sid}/{col}"] = {
                "dtype": arr.dtype.str if arr.dtype.kind not in "OUST" else "str",
                "shape": list(arr.shape),
                "sha256": golden._array_sha256(arr),
            }
    return {k: out[k] for k in sorted(out)}


def assert_content_equal(
    got_store: Path,
    want_store: Path,
    *,
    particle_map: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    particle_columns: Sequence[str] = ("particle", "partner", "a", "b"),
    label: str = "",
) -> None:
    """Assert two stores have identical content manifests, naming the first differing entry."""
    got = content_manifest(got_store, particle_map=particle_map, particle_columns=particle_columns)
    want = content_manifest(want_store)
    assert sorted(got) == sorted(want), f"{label}: keys differ: {set(got) ^ set(want)}"
    for key in want:
        assert got[key] == want[key], f"{label}: differs at {key}: {got[key]} != {want[key]}"


def _assert_active_case(store: Path) -> None:
    """Verify the configured case exercises ages, moments, scales, exits, rows and tables."""
    from kelp.statistics.store import complete_generations, read_generation, read_record

    gen_n = complete_generations(str(store))[-1]
    gen = read_generation(str(store), gen_n)
    rec = read_record(str(store), gen_n)
    assert gen["root_attrs"]["kelp_statistics_format"] == 2

    sd = gen["dense"]["sep"]
    assert sd["hist"][0].sum() > 0
    assert sd["n"][0].sum() > 0
    assert sd["sum_d"][0].sum() > 0
    assert sd["sum_dx__dx"][0].sum() > 0
    assert sd["reached"][0].sum() > 0
    assert sd["completed"][0].sum() > 0
    assert sd["sum_tau"][0].sum() > 0
    assert sd["hist_tau"][0].sum() > 0
    assert gen["dense"]["cnt"]["count"][0].sum() > 0

    rows = _canonical_rows(store, gen_n, "sep", rec["streams"]["sep"])
    assert rows["g"].size > 0
    tab = gen["tables"]["sep"]
    assert tab["a"][0].size > 0
    assert (tab["started"][0] == 1).any()
    assert (tab["last_g"][0] >= 0).any()


def _fresh_env() -> Dict[str, str]:
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    return env


def _item_attrs(store: Path, item: str = "sep") -> Dict[str, Any]:
    from kelp.statistics.store import complete_generations, read_generation
    gen_n = complete_generations(str(store))[-1]
    return dict(read_generation(str(store), gen_n)["item_attrs"][item])


# ---------------------------------------------------------------------------
# 1. Shards
# ---------------------------------------------------------------------------

def test_two_and_three_shards_equal_the_single_run(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.nc"))
    _assert_active_case(whole)

    seeds = Path(cfg.data.inicloud)
    for k, order in ((2, [1, 0]), (3, [2, 0, 1])):
        files, manifest = _split_keep_pairs(seeds, k, tmp_path / f"sh{k}")
        stores = [_run_cfg(_variant(cfg, tmp_path / f"s{k}_{i}.nc", inicloud=f))
                  for i, f in enumerate(files)]
        merged = _merge(
            [stores[i] for i in order],
            tmp_path / f"m{k}.zarr",
            "shards",
            manifest=str(manifest),
        )
        assert_content_equal(merged, whole, label=f"{k} shards")


# ---------------------------------------------------------------------------
# 2. Legs (cut inside an open pair interval)
# ---------------------------------------------------------------------------

def test_two_legs_equal_the_single_run(tmp_path):
    from kelp.statistics.store import read_generation

    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.nc"))
    _assert_active_case(whole)

    out = chain.run_legs(cfg, tmp_path / "legs", every=LEG_CUT)
    stores = [Path(s) for s in out["stores"]]
    assert len(stores) == 2

    # Confirm the cut falls inside an open pair interval (last_g >= 0, k < K, open)
    # and the pair table advances in leg 2.
    tab1 = read_generation(str(stores[0]))["tables"]["sep"]
    tab2 = read_generation(str(stores[1]))["tables"]["sep"]
    open_interval = (
        (tab1["last_g"][0] >= 0)
        & (tab1["k"][0] < len(SCALES_KM))
        & (tab1["closed_n"][0] < 0)
    )
    assert open_interval.any(), (tab1["k"][0], tab1["last_g"][0], tab1["closed_n"][0])
    assert not (
        np.array_equal(tab1["k"][0], tab2["k"][0])
        and np.array_equal(tab1["last_g"][0], tab2["last_g"][0])
        and np.array_equal(tab1["started"][0], tab2["started"][0])
    )

    merged = _merge([stores[1], stores[0]], tmp_path / "merged_legs.zarr", "legs")
    assert_content_equal(merged, whole, label="two legs")


# ---------------------------------------------------------------------------
# 3. Kill points with an open interval and buffered rows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("point", ["rows", "snapshot", "tables", "record", "restart"])
def test_kill_points_with_an_open_interval_and_buffered_rows(point, tmp_path):
    from kelp.statistics.store import complete_generations, read_generation, read_record

    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.nc"))

    # checkpoint_freq=6: gen 1 at step 5, gen 2 at step 11, gen 3 killed at step 17.
    out = chain.run_legs(cfg, tmp_path / "work", every=N_STEPS, checkpoint_freq=6,
                         kill=(0, 3, point), resume="checkpoint")
    job = out["jobs"][1]
    assert job["restart"] is not None
    assert Path(job["restart"]).name == "part_00000000.restart.nc"
    assert job["first_step"] == 12

    killed = Path(out["stores"][0])
    gens = complete_generations(str(killed))
    used = [n for n in gens if read_record(str(killed), n)["covered_steps"][1] == 11]
    assert used
    if point in ("rows", "snapshot", "tables"):
        assert gens[-1] == used[-1]
    else:
        assert gens[-1] > used[-1]

    # The generation resumed from holds both an open pair interval and flushed rows.
    before = read_generation(str(killed), used[-1])
    btab = before["tables"]["sep"]
    open_iv = (
        (btab["last_g"][0] >= 0)
        & (btab["k"][0] < len(SCALES_KM))
        & (btab["closed_n"][0] < 0)
    )
    assert open_iv.any(), (btab["k"][0], btab["last_g"][0], btab["closed_n"][0])
    assert sum(e[1] for e in before["record"]["rows"]["sep"]) > 0

    # At snapshot / tables kills, the aborted generation flushed extra row parts
    # beyond what the resumed generation lists; they must be ignored by the merge.
    if point in ("snapshot", "tables"):
        listed = {e[0] for e in before["record"]["rows"]["sep"]}
        on_disk = {p.name for p in (killed / "rows" / "sep").iterdir() if p.is_dir()}
        assert on_disk > listed

    merged = _merge([Path(s) for s in out["stores"]], tmp_path / "merged.zarr", "legs")
    assert_content_equal(merged, whole, label=f"kill {point}")


# ---------------------------------------------------------------------------
# 4. Closure persists across a leg cut when a member is resuspended
# ---------------------------------------------------------------------------

def test_pair_closed_in_one_leg_stays_closed_when_its_member_is_resuspended_in_the_next(tmp_path):
    import xarray as xr
    from kelp.core.particles import ParticleStatus
    from kelp.statistics.store import read_generation

    ALIVE = int(ParticleStatus.ALIVE)
    BEACHED = int(ParticleStatus.BEACHED)

    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
    whole_traj = tmp_path / "whole.nc"
    whole = _run_cfg(_variant(cfg, whole_traj))

    tab_whole = read_generation(str(whole))["tables"]["sep"]
    a_arr = tab_whole["a"][0]
    b_arr = tab_whole["b"][0]
    closed_arr = tab_whole["closed_n"][0]
    cause_arr = tab_whole["cause"][0]

    # Find a pair whose member beaches, stays beached across at least one full step,
    # and is later resuspended (ALIVE again) in the uncut run's trajectory.
    with xr.open_dataset(whole_traj, decode_times=False) as ds:
        status = np.asarray(ds["status"].values)          # (n_particles, n_steps + 1)

    chosen: Optional[Tuple[int, int, int]] = None
    for p_idx in range(a_arr.size):
        cn = int(closed_arr[p_idx])
        if cn < 0 or int(cause_arr[p_idx]) != 0:
            continue
        ia, ib = int(a_arr[p_idx]), int(b_arr[p_idx])
        for m in (ia, ib):
            st_m = status[m]
            # Record index r corresponds to step end g + 1 = r; closed_n is the step end.
            if cn >= st_m.size - 2 or st_m[cn] != BEACHED:
                continue
            after = np.flatnonzero(st_m[cn + 1:] == ALIVE)
            if after.size == 0:
                continue
            resusp_rec = cn + 1 + int(after[0])
            if resusp_rec >= cn + 2:
                # Place the leg cut strictly between closed_n and resusp_rec.
                cut = cn + 1
                chosen = (p_idx, cut, resusp_rec)
                break
        if chosen is not None:
            break

    assert chosen is not None, "no paired member beached and later resuspended with a >=2 step gap"
    p_idx, cut, resusp_rec = chosen

    out = chain.run_legs(cfg, tmp_path / "legs", every=N_STEPS, cuts=[cut])
    stores = [Path(s) for s in out["stores"]]
    assert len(stores) == 2

    merged = _merge([stores[1], stores[0]], tmp_path / "merged_legs.zarr", "legs")
    assert_content_equal(merged, whole, label="resuspended member across leg cut")

    tab_merged = read_generation(str(merged))["tables"]["sep"]
    assert 0 <= int(tab_merged["closed_n"][0][p_idx]) < cut
    assert int(tab_merged["cause"][0][p_idx]) == 0
    assert status[int(a_arr[p_idx]), resusp_rec] == ALIVE or status[int(b_arr[p_idx]), resusp_rec] == ALIVE


# ---------------------------------------------------------------------------
# 5. Two pulsed jobs merged to the combined run
# ---------------------------------------------------------------------------

def test_two_pulsed_jobs_merge_to_the_combined_run(tmp_path):
    from kelp.statistics.store import complete_generations, read_generation, read_record

    # Deterministic trajectories (diffusion=False, meridional shear velocity,
    # on_failure beaching) so pulses 2..3 of the combined run match job 1 bit for bit:
    # - Clusters 1..2: offset in latitude -> separate smoothly and pass scales (last_g >= 0).
    # - Cluster 3: coincident members -> d == 0 forever (last_g == -1, closed_n == -1).
    # - Cluster 4: near eastern boundary -> leaves mesh and closes (closed_n >= 0).
    # - Cluster 5: three members offset in latitude (3 pairs).
    # - One unpaired row.
    job_seeds: List[Tuple[float, float, int, float, int]] = [
        (3.80, 4.30, 0, 1.0, 1),
        (3.80, 4.33, 0, 1.0, 1),
        (4.10, 4.70, 0, 1.0, 2),
        (4.10, 4.74, 0, 1.0, 2),
        (4.20, 5.10, 0, 1.0, 3),
        (4.20, 5.10, 0, 1.0, 3),
        (6.88, 4.50, 0, 1.0, 4),
        (6.88, 4.52, 0, 1.0, 4),
        (3.90, 4.90, 0, 1.0, 5),
        (3.90, 4.92, 0, 1.0, 5),
        (3.90, 4.95, 0, 1.0, 5),
        (4.50, 5.50, 0, 1.0, 0),
    ]
    P = len(job_seeds)
    rebase = 24
    n_total = 48
    cfg_yaml = _make_case(
        tmp_path / "base", n_steps=n_total, n_time=n_total + 4,
        diffusion=False, beaching="on_failure", seeds=job_seeds,
        shear_u=True, n_pulses=2, pulse_interval=12 * 3600.0,
    )
    base = _load(cfg_yaml)
    base = dataclasses.replace(
        base, time=dataclasses.replace(base.time, start_date=None, start_time_idx=0),
    )
    j0 = _run_cfg(_variant(base, tmp_path / "j0.nc", job=0))
    j1 = _run_cfg(_variant(base, tmp_path / "j1.nc", job=1, start_time_idx=rebase,
                           n_steps=n_total - rebase))
    combined = _run_cfg(_variant(base, tmp_path / "comb.nc", n_pulses=4))
    _assert_active_case(combined)

    merged = _merge([j1, j0], tmp_path / "merged_jobs.zarr", "jobs")

    gen_n = complete_generations(str(merged))[-1]
    rec = read_record(str(merged), gen_n)
    gen = read_generation(str(merged), gen_n)

    # Rows: job 1's g is rebased by +rebase.
    rows = _canonical_rows(merged, gen_n, "sep", rec["streams"]["sep"])
    assert sorted(set(rows["job"].tolist())) == [0, 1]
    j1_rows = rows["job"] == 1
    assert rows["g"][j1_rows].min() >= rebase

    # Pair table: job and last_covered_step on ("pair",); last_g and closed_n
    # rebased where >= 0 and -1 preserved as -1 for job 1.
    ptab = gen["tables"]["sep"]
    assert ptab["job"][1] == ("pair",)
    assert ptab["last_covered_step"][1] == ("pair",)
    assert sorted(set(ptab["job"][0].tolist())) == [0, 1]
    assert np.all(ptab["last_covered_step"][0] == n_total - 1)
    j1_mask = ptab["job"][0] == 1
    for col in ("last_g", "closed_n"):
        vals = ptab[col][0][j1_mask]
        assert np.any(vals == -1), f"{col}: expected -1 sentinel in job 1"
        assert np.any(vals >= rebase), f"{col}: expected rebased step >= {rebase} in job 1"
        assert not np.any((vals >= 0) & (vals < rebase)), f"{col}: unrebased step in job 1"

    # Merged pairs compatibility section: pairs summed, sha256 None, max_cluster kept.
    p0 = json.loads(read_generation(str(j0))["root_attrs"]["compat"]["pairs"]["text"])
    p1 = json.loads(read_generation(str(j1))["root_attrs"]["compat"]["pairs"]["text"])
    pm = json.loads(gen["root_attrs"]["compat"]["pairs"]["text"])
    assert pm["pairs"] == p0["pairs"] + p1["pairs"]
    assert pm["sha256"] is None
    assert pm["max_cluster"] == p0["max_cluster"] == 3

    assert_content_equal(
        merged, combined,
        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p),
        particle_columns=("particle", "partner", "a", "b"),
        label="two pulsed jobs",
    )


# ---------------------------------------------------------------------------
# 6. legs -> shards -> jobs composition
# ---------------------------------------------------------------------------

def test_legs_then_shards_then_jobs_compose(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=50)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    files, manifest = _split_keep_pairs(Path(base_doc["data"]["inicloud"]), 2, tmp_path / "sh")

    uncut_jobs, composed_jobs = [], []
    for job, start in ((0, "2001-01-31T00:00"), (1, "2001-01-31T09:00")):
        st = dict(base_doc["statistics"], job=job)
        yj = _yaml_variant(cfg_yaml, f"j{job}.yaml", statistics=st,
                           time={"start_date": start},
                           data={"output_path": str(tmp_path / f"j{job}.nc")})
        uncut_jobs.append(_run_cfg(_load(yj)))
        shard_merged = []
        for s_idx, sf in enumerate(files):
            ys = _yaml_variant(cfg_yaml, f"j{job}_s{s_idx}.yaml", statistics=st,
                               time={"start_date": start}, data={"inicloud": str(sf)})
            out = chain.run_legs(_load(ys), tmp_path / f"w_{job}_{s_idx}", every=LEG_CUT)
            assert len(out["stores"]) == 2
            shard_merged.append(_merge([Path(p) for p in out["stores"]],
                                       tmp_path / f"leg_{job}_{s_idx}.zarr", "legs"))
        composed_jobs.append(_merge(shard_merged, tmp_path / f"sh_{job}.zarr",
                                    "shards", manifest=str(manifest)))

    final = _merge(composed_jobs, tmp_path / "composed.zarr", "jobs")
    ref = _merge(uncut_jobs, tmp_path / "ref_jobs.zarr", "jobs")
    assert_content_equal(final, ref, label="legs -> shards -> jobs")


# ---------------------------------------------------------------------------
# 7. Multi-realization: independent stores per realization
# ---------------------------------------------------------------------------

def test_two_realizations_keep_their_stores(tmp_path, monkeypatch):
    from kelp.core.release import build_release_state, read_seed_pairs, read_seeds_with_release
    from kelp.readers import _open_run_dataset, extract_time_info, get_reader
    from kelp.statistics import pairs as stats_pairs
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.store import read_generation
    from kelp.tracking import run_single_realization, run_tracking

    cfg_yaml = _make_case(tmp_path / "base", n_steps=30, n_time=38, num_runs=2, run_interval=4)
    cfg = _load(cfg_yaml)

    calls = {"n": 0}
    real_resolve = stats_pairs.resolve_pairs

    def spy_resolve(*args, **kwargs):
        calls["n"] += 1
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(stats_pairs, "resolve_pairs", spy_resolve)
    multi_cfg = _variant(cfg, tmp_path / "multi.nc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(multi_cfg)
    assert calls["n"] == 1

    r0_store = tmp_path / "multi_r0_stats.zarr"
    r1_store = tmp_path / "multi_r1_stats.zarr"
    assert r0_store.is_dir() and r1_store.is_dir()

    monkeypatch.setattr(stats_pairs, "resolve_pairs", real_resolve)
    alone0_store = _run_cfg(_variant(cfg, tmp_path / "alone0.nc", num_runs=1))
    assert_content_equal(r0_store, alone0_store, label="realization 0")

    g1 = read_generation(str(r1_store))
    assert g1["root_attrs"]["realization"] == 1
    assert g1["dense"]["sep"]["hist"][0].sum() > 0
    assert g1["dense"]["sep"]["reached"][0].sum() > 0

    alone1_store = tmp_path / "alone1_stats.zarr"
    reader = get_reader(cfg.mesh.type)
    mesh = reader.load_mesh(cfg.mesh)
    ds = _open_run_dataset(reader, mesh, cfg)
    try:
        ft, fdt = extract_time_info(ds)
        lon, lat, z, rel = read_seeds_with_release(cfg.data.inicloud)
        init = build_release_state(lon, lat, z, rel, n_pulses=cfg.time.n_pulses,
                                   pulse_interval=cfg.time.pulse_interval,
                                   dt=float(cfg.numerics.dt), start_step_i=0)
        p_ids = np.tile(read_seed_pairs(cfg.data.inicloud), int(cfg.time.n_pulses))
        s1 = build_statistics_set(cfg, mesh, ds, n_particles=init.n_particles,
                                  particle_offset=0, planned_steps=int(cfg.time.n_steps),
                                  output_path=str(alone1_store), realization_id=1, num_runs=2,
                                  particle_pairs=p_ids)
        s1.preflight(state=init, mesh=mesh, mode=cfg.mode, numerics=cfg.numerics, ds=ds,
                     sim_time_start=float(ft[4]), start_time_idx=4, file_times=ft,
                     n_time_total=int(ds.sizes["time"]), on_exhausted=cfg.time.on_exhausted,
                     temporal_interp=cfg.numerics.temporal_interp, dt=float(cfg.numerics.dt),
                     direction=1, start_step_i=0, n_steps=int(cfg.time.n_steps),
                     particle_offset=0, realization_id=1)
        run_single_realization(mesh, ds, reader, init, cfg.mode, cfg.numerics,
                               start_time_idx=4, n_steps=int(cfg.time.n_steps),
                               n_time_total=int(ds.sizes["time"]),
                               on_exhausted=cfg.time.on_exhausted, verbose=False,
                               temporal_interp=cfg.numerics.temporal_interp,
                               file_times=ft, file_dt=fdt, sim_time_start=float(ft[4]),
                               sample_vars=s1.read_vars(), output_sample_vars=[],
                               realization_id=1, stats=s1)
    finally:
        ds.close()
    assert_content_equal(r1_store, alone1_store, label="realization 1")


# ---------------------------------------------------------------------------
# 8. Thread independence (1 vs 8) and output_freq=24
# ---------------------------------------------------------------------------

def test_same_store_at_1_and_8_threads_and_at_output_freq_24(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)

    freq24 = _run_cfg(_variant(cfg, tmp_path / "f24.nc", output_freq=24))
    try:
        import numba
    except ImportError:
        freq1 = _run_cfg(_variant(cfg, tmp_path / "f1.nc", output_freq=1))
        assert_content_equal(freq24, freq1, label="output_freq 24 vs 1")
        return

    before = numba.get_num_threads()
    many = min(8, numba.config.NUMBA_NUM_THREADS)
    try:
        numba.set_num_threads(1)
        t1 = _run_cfg(_variant(cfg, tmp_path / "t1.nc", output_freq=1))
        numba.set_num_threads(many)
        t8 = _run_cfg(_variant(cfg, tmp_path / "t8.nc", output_freq=1))
    finally:
        numba.set_num_threads(before)

    assert_content_equal(t8, t1, label=f"{many} threads vs 1")
    assert_content_equal(freq24, t1, label="output_freq 24 vs 1")


# ---------------------------------------------------------------------------
# 9. Trajectory file untouched by statistics
# ---------------------------------------------------------------------------

def test_trajectory_file_equals_the_run_without_statistics(tmp_path):
    import xarray as xr
    from kelp.tracking import run_tracking

    cfg_yaml = _make_case(tmp_path / "base", n_steps=24, n_time=28)
    with_cfg = _load(cfg_yaml)
    with_out = tmp_path / "with_stats.nc"
    without_out = tmp_path / "without_stats.nc"
    with_cfg = _variant(with_cfg, with_out)
    without_cfg = dataclasses.replace(_variant(with_cfg, without_out), statistics=None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(with_cfg)
        run_tracking(without_cfg)

    with xr.open_dataset(with_out, decode_times=False) as ds_a, \
            xr.open_dataset(without_out, decode_times=False) as ds_b:
        assert sorted(ds_a.data_vars) == sorted(ds_b.data_vars)
        assert sorted(ds_a.coords) == sorted(ds_b.coords)
        for name in ds_b.variables:
            assert_bitwise(np.asarray(ds_a[name].values), np.asarray(ds_b[name].values),
                           f"traj.{name}")


# ---------------------------------------------------------------------------
# 10 & 11. Fresh-process merge tool and pair table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["shards", "legs", "jobs"])
def test_merge_tool_in_a_fresh_process(kind, tmp_path):
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=50)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    cfg = _load(cfg_yaml)

    extra_cli: List[str] = []
    extra_kw: Dict[str, Any] = {}
    if kind == "shards":
        files, manifest = _split_keep_pairs(Path(cfg.data.inicloud), 2, tmp_path / "sh")
        inputs = [_run_cfg(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
                  for i, f in enumerate(files)]
        extra_cli = ["--manifest", str(manifest)]
        extra_kw = {"manifest": str(manifest)}
    elif kind == "legs":
        out = chain.run_legs(cfg, tmp_path / "legs", every=LEG_CUT)
        inputs = [Path(p) for p in out["stores"]]
    else:
        y0 = _yaml_variant(cfg_yaml, "j0.yaml",
                           statistics=dict(base_doc["statistics"], job=0),
                           time={"start_date": "2001-01-31T00:00"},
                           data={"output_path": str(tmp_path / "j0.nc")})
        y1 = _yaml_variant(cfg_yaml, "j1.yaml",
                           statistics=dict(base_doc["statistics"], job=1),
                           time={"start_date": "2001-01-31T09:00"},
                           data={"output_path": str(tmp_path / "j1.nc")})
        inputs = [_run_cfg(_load(y0)), _run_cfg(_load(y1))]

    inproc = _merge(inputs, tmp_path / "inproc.zarr", kind, **extra_kw)
    cli_out = tmp_path / "cli.zarr"
    tool = str(REPO / "utils" / "concat_statistics.py")
    cmd = [sys.executable, tool, "--kind", kind, *extra_cli, str(cli_out),
           *(str(p) for p in inputs)]
    res = subprocess.run(cmd, env=_fresh_env(), capture_output=True, text=True)
    assert res.returncode == 0, f"concat_statistics failed ({res.returncode}):\n{res.stderr}"

    assert golden.manifest_of(cli_out) == golden.manifest_of(inproc)


def test_pair_table_in_a_fresh_process(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    store = _run_cfg(_load(cfg_yaml))

    code = (
        "import sys\n"
        "from kelp.statistics import open_statistics\n"
        f"res = open_statistics({str(store)!r})\n"
        "tab = res.table('sep')\n"
        "assert 'kelp.statistics.sampler' not in sys.modules\n"
        "assert 'kelp.tracking' not in sys.modules\n"
        "assert tab['last_covered_step'].dims == ('pair',), tab['last_covered_step'].dims\n"
        "assert tab.sizes['pair'] == 9, tab.sizes\n"
        "for col in ('a', 'b', 'k', 'last_g', 'last_frac', 'started', 'closed_n', 'cause'):\n"
        "    assert col in tab, (col, list(tab.data_vars))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_fresh_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, f"fresh process open_statistics failed:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 12. A shard without any cluster merges cleanly
# ---------------------------------------------------------------------------

def test_shard_without_any_cluster_merges(tmp_path):
    from kelp.statistics.read import open_statistics
    from kelp.statistics.store import read_generation

    # Fifteen rows: first ten hold four pairs (clusters 1..4) and two unpaired rows,
    # last five (the third shard) are all unpaired rows (cluster id 0).
    seeds_tail_unpaired: List[Tuple[float, float, int, float, int]] = [
        (4.00, 4.40, 0, 1.0, 1),
        (4.00, 4.40, 0, 1.0, 1),
        (4.30, 4.80, 0, 1.0, 2),
        (4.30, 4.80, 0, 1.0, 2),
        (4.60, 5.20, 0, 1.0, 3),
        (4.60, 5.20, 0, 1.0, 3),
        (4.90, 4.60, 0, 1.0, 4),
        (4.90, 4.60, 0, 1.0, 4),
        (4.15, 5.30, 0, 1.0, 0),
        (4.45, 5.50, 0, 1.0, 0),
        (4.20, 4.50, 0, 1.0, 0),
        (4.50, 4.90, 0, 1.0, 0),
        (4.80, 5.10, 0, 1.0, 0),
        (5.10, 4.70, 0, 1.0, 0),
        (5.30, 5.30, 0, 1.0, 0),
    ]
    cfg_yaml = _make_case(tmp_path / "base", seeds=seeds_tail_unpaired)
    cfg = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.nc"))

    files, manifest = _split_keep_pairs(Path(cfg.data.inicloud), 3, tmp_path / "sh3")
    stores = [_run_cfg(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]

    # Verify the third shard holds 0 pairs, an empty pair table and all-zero dense arrays.
    g2 = read_generation(str(stores[2]))
    pairs_rec = json.loads(g2["root_attrs"]["compat"]["pairs"]["text"])
    assert pairs_rec["pairs"] == 0
    res2 = open_statistics(str(stores[2]))
    assert res2.table("sep").sizes["pair"] == 0
    for arr_name, (arr, _dims) in g2["dense"]["sep"].items():
        assert int(np.sum(np.abs(arr))) == 0, f"third shard {arr_name} is not zero"

    merged = _merge([stores[2], stores[0], stores[1]], tmp_path / "merged3.zarr",
                    "shards", manifest=str(manifest))
    assert_content_equal(merged, whole, label="three shards with unpaired tail shard")


# ---------------------------------------------------------------------------
# 13. Item attributes are identical across shards, merged store and single run
# ---------------------------------------------------------------------------

def test_item_attributes_are_equal_in_shards_and_in_the_single_run(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.nc"))

    files, manifest = _split_keep_pairs(Path(cfg.data.inicloud), 2, tmp_path / "sh2")
    shards = [_run_cfg(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    merged = _merge(shards, tmp_path / "merged.zarr", "shards", manifest=str(manifest))

    ref = _item_attrs(whole, "sep")
    for label, store in [("shard 0", shards[0]), ("shard 1", shards[1]), ("merged", merged)]:
        got = _item_attrs(store, "sep")
        diff_keys = sorted(
            {k for k in set(ref) | set(got) if ref.get(k) != got.get(k)}
        )
        assert not diff_keys, (
            f"{label}: dense group attributes of 'sep' differ from the single run at "
            f"{diff_keys}: got={ {k: got.get(k) for k in diff_keys} }, "
            f"want={ {k: ref.get(k) for k in diff_keys} }"
        )
