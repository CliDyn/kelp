"""Integration tests for shards, legs, jobs, kills, realizations and two-pass
groups runs with ``regions``, ``age_moments`` and ``counts``.

One configured 2-D case (``tests._stats_synth.case_2d_yaml`` with
``scalars=True``, ``node_velocity=True``, RK2, uniform-Kh diffusion, stochastic
beaching with resuspension, delayed release, particle weights and daily calendar
windows) combines:

- ``meander`` (``regions``): the ``sectors`` / ``gates`` labels of
  :data:`tests._stats_tracks.REGIONS_SECTION`, ``per_particle: true``,
  ``log: true``, ``log_properties: [thetao]``, ``duration_bins``,
  ``first_entry_ages_days``, ``weighted: true``, ``by: [cohort, window]``;
- ``disp`` (``age_moments``): four ages, ``displacement``, ``across`` on a
  static field ``F = latitude``, ``velocity``, ``davis``, ``by: [cohort]``;
- ``cnt`` (``counts``): ``by: [label]`` on ``sectors``.

A second case built on :func:`tests._stats_tracks.antimeridian_case` tests
checkpoint recovery across an antimeridian crossing where ``turns != 0``.

Store comparisons use :func:`tests._gen_statistics_golden.manifest_of`,
restricted to the latest complete generation's dense arrays (and coordinates),
end-of-store tables and canonical event rows.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import pytest
import yaml

import kelp
from tests import _gen_statistics_golden as golden
from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise
from tests._stats_tracks import REGIONS_SECTION, antimeridian_case

pytestmark = pytest.mark.chain

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

#: Lon-lat grid of REGIONS_SECTION (8 x 8 cells on [3, 7] x [3, 7]).
GRID_LON = [3.0, 7.0, 0.5]
GRID_LAT = [3.0, 7.0, 0.5]

#: Eighteen seeds (divisible by 2 and 3): lon, lat, release_sec, weight.
#: Spread across west of gates, gates (west), region A, region B and east of B
#: with delayed releases at steps 0, 2 and 4 and weights in multiples of 0.25
#: (including 0.0 and a half-to-even rounding tie 1.125).
SEEDS = [
    (3.25, 4.40, 0, 1.0),
    (3.35, 5.20, 7200, 1.125),
    (3.70, 4.60, 0, 0.5),
    (3.85, 5.10, 14400, 2.0),
    (3.92, 5.45, 0, 0.0),
    (3.96, 4.80, 7200, 1.5),
    (4.15, 4.45, 0, 0.75),
    (4.40, 4.95, 0, 1.25),
    (4.65, 5.40, 14400, 0.25),
    (4.85, 4.70, 0, 2.5),
    (5.15, 5.15, 7200, 1.0),
    (5.45, 5.55, 0, 0.5),
    (5.75, 4.50, 0, 1.75),
    (5.92, 5.05, 7200, 0.75),
    (6.20, 4.65, 0, 1.5),
    (6.40, 5.25, 14400, 0.5),
    (6.60, 4.85, 0, 1.25),
    (6.75, 5.35, 0, 2.0),
]

#: Run length: 30 hours crosses midnight into day 2 (20010201).
N_STEPS = 30
#: Leg cut at step 18 (inside open stays, after passed first entries and early ages).
LEG_CUT = 18


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _write_lat_field_file(path: Path) -> Path:
    """Write static field ``F(lat, lon) = latitude`` on cell centres of ``GRID``."""
    import xarray as xr

    lon_c = np.arange(GRID_LON[0], GRID_LON[1], GRID_LON[2], dtype=np.float64) + 0.5 * GRID_LON[2]
    lat_c = np.arange(GRID_LAT[0], GRID_LAT[1], GRID_LAT[2], dtype=np.float64) + 0.5 * GRID_LAT[2]
    _lon2d, lat2d = np.meshgrid(lon_c, lat_c)
    ds = xr.Dataset(
        {"F": (("lat", "lon"), lat2d.astype(np.float64), {"units": "degrees_north"})},
        coords={"lat": ("lat", lat_c), "lon": ("lon", lon_c)},
    )
    ds.to_netcdf(path)
    return path


def _write_seeds(path: Path, rows: Sequence[tuple] = SEEDS) -> Path:
    path.write_text(
        "".join(f"{lon:.6f} {lat:.6f} 0.0 {int(rel)} {w!r}\n" for lon, lat, rel, w in rows),
        encoding="utf-8",
    )
    return path


def _section(field_file: Path, *, job: Optional[int] = None,
             headroom: Optional[Dict[str, int]] = None,
             groups: Optional[Dict[str, str]] = None,
             by_group: bool = False) -> Dict[str, Any]:
    """The configured statistics section shared by the integration tests."""
    reg_base = REGIONS_SECTION()
    meander_by = ["cohort", "window"] + (["group"] if by_group else [])
    disp_by = ["cohort"] + (["group"] if by_group else [])
    cnt_by = ["label"] + (["group"] if by_group else [])

    sec: Dict[str, Any] = {
        "variables": ["thetao"],
        "quantities": {"lat_f": {"quantum": 1e-4, "max": 10.0}},
        "headroom": headroom or {"particles": 200, "steps": 200},
        "grids": copy.deepcopy(reg_base["grids"]),
        "labels": copy.deepcopy(reg_base["labels"]),
        "fields": {"lat_f": {"grid": "g", "file": str(field_file), "var": "F"}},
        "cohorts": {"by": ["release_time"]},
        "windows": {"d": {"every": "1D"}},
        "age_bins": {"dur": {"every_days": 0.125, "max_days": 1.0}},
        "weights": {"quantum": 0.25, "units": "kg"},
        "items": [
            {
                "name": "meander",
                "type": "regions",
                "labels": "sectors",
                "source_labels": "gates",
                "by": meander_by,
                "window": "d",
                "duration_bins": "dur",
                "first_entries": True,
                "first_entry_ages_days": [0.0, 0.75],
                "per_particle": True,
                "log": True,
                "log_properties": ["thetao"],
                "weighted": True,
            },
            {
                "name": "disp",
                "type": "age_moments",
                "ages_days": [0.125, 0.25, 0.5, 1.0],
                "displacement": True,
                "across": "lat_f",
                "velocity": True,
                "davis": True,
                "by": disp_by,
            },
            {
                "name": "cnt",
                "type": "counts",
                "by": cnt_by,
                "labels": "sectors",
            },
        ],
    }
    if job is not None:
        sec["job"] = int(job)
    if groups is not None:
        sec["groups"] = dict(groups)
    return sec


def _make_case(tmp: Path, *, n_steps: int = N_STEPS, n_time: Optional[int] = None,
               diffusion: bool = True, beaching: str = "stochastic",
               job: Optional[int] = None, seeds: Sequence[tuple] = SEEDS,
               oscillating_u: bool = False, **extra: Any) -> Path:
    """Write the configured YAML case (mesh, forcing, field, seeds, config) under ``tmp``."""
    from kelp.core.config import BeachingConfig, DiffusionConfig

    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    field_file = _write_lat_field_file(tmp / "field.nc")
    seed_file = _write_seeds(tmp / "seeds_5col.dat", seeds)
    diff_cfg = (
        DiffusionConfig(enabled=True, scheme="uniform",
                        kh_zonal=40000.0, kh_meridional=40000.0, seed=7)
        if diffusion else DiffusionConfig(enabled=False)
    )
    if beaching == "stochastic":
        beach_cfg = BeachingConfig(
            enabled=True, criteria=["stochastic"], depth_min=0.3,
            zone_depth=200.0, t_beach=4.0 * 86400.0,
            resuspension="stochastic", t_resuspend=12.0 * 3600.0, seed=13,
        )
    elif beaching == "on_failure":
        beach_cfg = BeachingConfig(enabled=True, criteria=["on_failure"], depth_min=0.3)
    else:
        beach_cfg = BeachingConfig(enabled=False)

    sec = _section(field_file, job=job)
    cfg_yaml = synth.case_2d_yaml(
        tmp, n_steps=n_steps, n_time=n_time, scalars=True, node_velocity=True,
        statistics=sec, inicloud=str(seed_file),
        diffusion=diff_cfg, beaching=beach_cfg, **extra,
    )
    if oscillating_u:
        import xarray as xr
        nc = tmp / "vel.nc"
        with xr.open_dataset(nc, decode_times=False) as ds:
            data = ds.load()
        nt = int(data.sizes["time"])
        nn = int(data.sizes["nod2"])
        t_hr = np.arange(nt, dtype=np.float64)
        # Deterministic eastward drift with an oscillating zonal/meridional component
        # moves particles across west -> A -> B -> east and lets some stay outside.
        u_prof = 1.2 + 1.4 * np.cos(2.0 * np.pi * t_hr / 16.0)
        v_prof = 0.6 * np.sin(2.0 * np.pi * t_hr / 16.0)
        data["unod"] = (("time", "nod2"), np.broadcast_to(u_prof[:, None], (nt, nn)).copy())
        data["vnod"] = (("time", "nod2"), np.broadcast_to(v_prof[:, None], (nt, nn)).copy())
        data.to_netcdf(nc)
    return cfg_yaml


# ---------------------------------------------------------------------------
# Run, merge, groups and manifest helpers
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


def _split(seeds: Path, k: int, outdir: Path):
    from split_seeds import split_seeds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return split_seeds(seeds, k, outdir=outdir)


def _merge(inputs: Sequence[Path], out: Path, kind: str, **kw: Any) -> Path:
    from kelp.statistics.merge import concat_statistics
    return concat_statistics([str(p) for p in inputs], str(out), kind=kind, **kw)


def _write_groups_file(path: Path, result, values: np.ndarray, *, var: str = "group") -> Path:
    """Write a groups file from a first-pass store using ``analysis.write_groups``
    when present, else with the same schema and provenance attributes."""
    from kelp.statistics import analysis
    if hasattr(analysis, "write_groups"):
        analysis.write_groups(path, result, values, var=var)
        return Path(path)

    import xarray as xr
    from kelp.statistics import groups as _groups

    set_tab = result.table("_set")
    particle = np.asarray(set_tab["particle"].values, dtype=np.int64)
    vals = np.asarray(values, dtype=np.int32)
    assert vals.shape == (particle.size,) and int(vals.min()) >= 0
    if "job" in set_tab:
        job_arr = np.asarray(set_tab["job"].values, dtype=np.int64)
    else:
        job_arr = np.full(particle.size, int(result.attrs["job"]), dtype=np.int64)

    resolved_sec = json.loads(result.attrs["compat"]["resolved"]["text"])
    if result.attrs.get("merged_kind") == "jobs":
        jobs_list = []
        for entry in result.attrs["jobs"]:
            jid = int(entry["job"])
            jrec: Dict[str, Any] = {
                "job": jid,
                "n_particles": int(np.sum(job_arr == jid)),
                "t_g0_hex": str(entry["t_g0_hex"]),
            }
            if entry.get("release_fingerprint") is not None:
                jrec["release_fingerprint"] = str(entry["release_fingerprint"])
            jobs_list.append(jrec)
    else:
        jrec = {
            "job": int(result.attrs["job"]),
            "n_particles": int(particle.size),
            "t_g0_hex": str(result.attrs["t_g0_hex"]),
        }
        if result.attrs.get("release_fingerprint") is not None:
            jrec["release_fingerprint"] = str(result.attrs["release_fingerprint"])
        jobs_list = [jrec]

    ds = xr.Dataset(
        {
            "particle": ("row", particle),
            "job": ("row", job_arr),
            var: ("row", vals),
        },
        attrs={
            "group_values": np.unique(vals).astype(np.int32),
            "trajectory_key": _groups.trajectory_key(result.attrs["compat"]),
            "kelp_version": str(resolved_sec["kelp_version"]),
            "jobs": json.dumps(jobs_list, sort_keys=True, separators=(",", ":")),
        },
    )
    ds.to_netcdf(path)
    return Path(path)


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


def content_manifest(store_path: Path, *,
                     particle_map: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                     ) -> Dict[str, Any]:
    """Content manifest built from :func:`tests._gen_statistics_golden.manifest_of`,
    restricted to the latest complete generation's dense arrays, end-of-store
    tables and canonical event rows.

    When ``particle_map(job, particle)`` is given (comparing a jobs-merged
    store against one combined run), per-row ``job`` and ``last_covered_step``
    columns are verified and stripped after remapping ``particle`` and sorting
    rows/tables into canonical order.
    """
    from kelp.statistics.store import complete_generations, read_generation, read_record

    store = Path(store_path)
    full = golden.manifest_of(store)
    gen_n = complete_generations(str(store))[-1]
    rec = read_record(str(store), gen_n)
    prefix = f"gen_{gen_n:06d}/"

    out: Dict[str, Any] = {}
    # 1. Dense arrays (and their coordinates) from manifest_of
    dense_prefix = prefix + "dense/"
    for key, val in full.items():
        if key.startswith(dense_prefix) and "sha256" in val:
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
                if name == "particle":
                    arr = particle_map(grp_job, arr).astype(np.int64)
                remapped[name] = (arr, tuple(dims))
            order = set_order if row_dim == "particle" else None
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
                rows["particle"] = particle_map(job_col, rows["particle"]).astype(np.int64)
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


def assert_content_equal(got_store: Path, want_store: Path, *,
                         particle_map: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                         label: str = "") -> None:
    """Assert two stores have identical content manifests, naming the first differing entry."""
    got = content_manifest(got_store, particle_map=particle_map)
    want = content_manifest(want_store)
    assert sorted(got) == sorted(want), f"{label}: keys differ: {set(got) ^ set(want)}"
    for key in want:
        assert got[key] == want[key], f"{label}: differs at {key}: {got[key]} != {want[key]}"


def _assert_active_case(store: Path) -> None:
    """Verify the configured case produces non-empty data across every item, table and stream."""
    from kelp.statistics.store import complete_generations, read_generation, read_record

    gen_n = complete_generations(str(store))[-1]
    gen = read_generation(str(store), gen_n)
    rec = read_record(str(store), gen_n)
    assert gen["root_attrs"]["kelp_statistics_format"] == 2

    # regions dense arrays, rows and tables
    rd = gen["dense"]["meander"]
    assert rd["entries"][0].sum() > 0
    assert rd["exits"][0].sum() > 0
    assert rd["first_entries"][0].sum() > 0
    assert rd["stays"][0].sum() > 0
    assert rd["entries_weight"][0].sum() > 0
    assert rd["stays_weight"][0].sum() > 0
    m_rows = _canonical_rows(store, gen_n, "meander", rec["streams"]["meander"])
    assert m_rows["g"].size > 0 and np.isfinite(m_rows["prop_thetao"]).all()
    mtab = gen["tables"]["meander"]
    assert (mtab["open_region"][0] >= 0).any()
    assert (mtab["open_region"][0] == -1).any()
    assert (mtab["first_entry_n"][0] >= 0).any()
    assert (mtab["first_entry_n"][0] == -1).any()
    assert (mtab["first_exit_n"][0] >= 0).any()
    assert (mtab["first_exit_n"][0] == -1).any()

    # age_moments dense arrays across all four blocks
    ad = gen["dense"]["disp"]
    assert ad["n_disp"][0].sum() > 0
    assert ad["n_field"][0].sum() > 0
    assert ad["n_vel"][0].sum() > 0
    assert ad["n_davis"][0].sum() > 0
    assert ad["sum_dx__dx"][0].sum() > 0
    assert ad["sum_ut__ut"][0].sum() > 0
    assert ad["sum_davis_dx"][0].sum() != 0

    # counts dense array
    assert gen["dense"]["cnt"]["count"][0].sum() > 0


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
        files = _split(seeds, k, tmp_path / f"sh{k}")
        stores = [_run_cfg(_variant(cfg, tmp_path / f"s{k}_{i}.nc", inicloud=f))
                  for i, f in enumerate(files)]
        merged = _merge([stores[i] for i in order], tmp_path / f"m{k}.zarr", "shards")
        assert_content_equal(merged, whole, label=f"{k} shards")


# ---------------------------------------------------------------------------
# 2. Legs (cut inside a stay and after a first entry)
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

    # Confirm the cut falls inside open stays and after passed first entries,
    # and that leg 2's end-of-store table advances beyond leg 1's.
    leg1 = read_generation(str(stores[0]))
    leg2 = read_generation(str(stores[1]))
    assert (leg1["tables"]["meander"]["open_region"][0] >= 0).any()
    assert leg1["dense"]["meander"]["first_entries"][0].sum() > 0
    assert (leg1["tables"]["meander"]["first_entry_n"][0] >= 0).any()
    assert not np.array_equal(
        leg1["tables"]["meander"]["steps_inside"][0],
        leg2["tables"]["meander"]["steps_inside"][0],
    )

    merged = _merge([stores[1], stores[0]], tmp_path / "merged_legs.zarr", "legs")
    assert_content_equal(merged, whole, label="two legs")


# ---------------------------------------------------------------------------
# 3. Kill points with open stays and a passed first entry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("point", ["rows", "snapshot", "tables", "record", "restart"])
def test_kill_points_with_open_stays_and_a_passed_first_entry(point, tmp_path):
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

    # The generation resumed from holds open stays, passed first entries and flushed rows.
    before = read_generation(str(killed), used[-1])
    assert (before["tables"]["meander"]["open_region"][0] >= 0).any()
    assert before["dense"]["meander"]["first_entries"][0].sum() > 0
    assert (before["tables"]["meander"]["first_entry_n"][0] >= 0).any()
    assert sum(e[1] for e in before["record"]["rows"]["meander"]) > 0

    if point in ("snapshot", "tables"):
        listed = {e[0] for e in before["record"]["rows"]["meander"]}
        on_disk = {p.name for p in (killed / "rows" / "meander").iterdir() if p.is_dir()}
        assert on_disk > listed

    merged = _merge([Path(s) for s in out["stores"]], tmp_path / "merged.zarr", "legs")
    assert_content_equal(merged, whole, label=f"kill {point}")


# ---------------------------------------------------------------------------
# 4. Kill after an antimeridian turn
# ---------------------------------------------------------------------------

def test_kill_after_an_antimeridian_turn(tmp_path):
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from kelp.statistics.config import parse_statistics
    from kelp.statistics.read import open_statistics
    from kelp.writers import load_restart

    am_dir = tmp_path / "am"
    am_dir.mkdir()
    case = antimeridian_case(am_dir, n_time=12)
    case.ds.close()

    seed_file = tmp_path / "am_seeds.dat"
    # particle 0 crosses 180 E eastward during step 1 (turns -> +1 before gen 1 at step 2);
    # particle 1 crosses 180 E during step 3 (after the checkpoint); particle 2 stays west of 180 E.
    seed_file.write_text(
        "179.95 5.0 0.0 0\n"
        "179.88 5.0 0.0 0\n"
        "179.60 5.0 0.0 0\n",
        encoding="utf-8",
    )
    sec = {
        "items": [
            {
                "name": "disp",
                "type": "age_moments",
                "ages_days": [2.0 / 24.0, 5.0 / 24.0, 7.0 / 24.0],
                "displacement": True,
                "velocity": True,
                "davis": True,
            },
        ],
    }
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=1.0),
        numerics=NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True),
        mesh=MeshConfig(type="fesom2", meshpath=str(am_dir / "fesom2_diag_am.nc")),
        data=DataConfig(
            ncinput=str(am_dir / "fesom2_am.nc"),
            inicloud=str(seed_file),
            output_path=str(tmp_path / "whole.nc"),
            time_averaging="instant",
        ),
        time=TimeConfig(start_date="2020-01-01T00:00", n_steps=8, on_exhausted="stop"),
        statistics=parse_statistics(sec, tmp_path),
    )

    whole = _run_cfg(cfg)

    # checkpoint_freq=3: gen 1 commits at step 2 (after p0's antimeridian crossing);
    # gen 2 is killed at step 5 ("snapshot"); resume continues from gen 1 at step 3.
    out = chain.run_legs(cfg, tmp_path / "am_legs", every=8, checkpoint_freq=3,
                         kill=(0, 2, "snapshot"), resume="checkpoint")
    assert out["jobs"][1]["first_step"] == 3
    rfile = Path(out["jobs"][1]["restart"])
    assert rfile.name == "part_00000000.restart.nc"
    r_turns = load_restart(str(rfile))["statistics"]["arrays"]["disp"]["turns"]
    assert int(r_turns[0]) == 1 and int(r_turns[2]) == 0

    merged = _merge([Path(s) for s in out["stores"]], tmp_path / "am_merged.zarr", "legs")
    assert_content_equal(merged, whole, label="kill after antimeridian turn")

    ds = open_statistics(str(merged)).items["disp"]
    assert ds["n_disp"].values.tolist() == [3, 3, 3]
    assert np.all(ds["sum_dx"].values > 0)


# ---------------------------------------------------------------------------
# 5. Two pulsed jobs merged to the combined run
# ---------------------------------------------------------------------------

def test_two_pulsed_jobs_merge_to_the_combined_run(tmp_path):
    from kelp.statistics.store import complete_generations, read_generation, read_record

    # Deterministic trajectories (no RNG drift between job 1 and pulses 2..3 of
    # the combined run) with oscillating node velocities so both jobs actively
    # exercise region entries/exits/stays, open stays, -1 sentinels, and all four
    # age_moments blocks.
    job_seeds = [
        (3.15, 4.30, 0, 1.0),       # stays west of A and B -> all *_n == -1
        (3.25, 5.20, 7200, 1.25),   # enters west/A late or stays outside B
        (3.85, 4.50, 0, 0.5),       # west -> enters A -> exits A -> enters B
        (3.92, 5.10, 3600, 2.0),    # west -> enters A
        (4.20, 4.70, 0, 0.75),      # released inside A, exits A into B
        (4.55, 5.40, 7200, 1.5),    # released inside A, stays or exits
        (4.85, 4.40, 0, 0.0),       # released inside A -> B
        (5.15, 4.95, 0, 1.0),       # released inside B -> east of B (open_entry_n == -1)
        (5.55, 5.30, 3600, 0.5),    # released inside B -> exits B
        (5.85, 4.65, 0, 1.75),      # released inside B -> exits B quickly
        (6.20, 5.15, 0, 1.0),       # east of B -> never enters A or B (all *_n == -1)
        (6.85, 4.85, 0, 0.75),      # exits mesh -> on_failure beaching
    ]
    P = len(job_seeds)
    rebase = 24
    n_total = 54
    cfg_yaml = _make_case(
        tmp_path / "base", n_steps=n_total, n_time=n_total + 4,
        diffusion=False, beaching="on_failure", seeds=job_seeds,
        oscillating_u=True, n_pulses=2, pulse_interval=12 * 3600.0,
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
    m_rows = _canonical_rows(merged, gen_n, "meander", rec["streams"]["meander"])
    assert sorted(set(m_rows["job"].tolist())) == [0, 1]
    j1_rows = m_rows["job"] == 1
    assert m_rows["g"][j1_rows].min() >= rebase

    # Table: job and last_covered_step per particle; all five *_n columns
    # rebased where >= 0 and -1 preserved as -1 for job 1.
    mtab = gen["tables"]["meander"]
    assert mtab["job"][1] == ("particle",)
    assert mtab["last_covered_step"][1] == ("particle",)
    assert sorted(set(mtab["job"][0].tolist())) == [0, 1]
    assert np.all(mtab["last_covered_step"][0] == n_total - 1)
    j1_mask = mtab["job"][0] == 1
    for col in ("open_entry_n", "first_entry_n", "first_exit_n", "last_entry_n", "last_exit_n"):
        vals = mtab[col][0][j1_mask]
        assert np.any(vals == -1), f"{col}: expected -1 sentinel in job 1"
        assert np.any(vals >= rebase), f"{col}: expected rebased step >= {rebase} in job 1"
        assert not np.any((vals >= 0) & (vals < rebase)), f"{col}: unrebased step in job 1"

    # Age-moments sums add across jobs.
    g0 = read_generation(str(j0))["dense"]["disp"]
    g1 = read_generation(str(j1))["dense"]["disp"]
    gm = gen["dense"]["disp"]
    for arr_name in ("n_disp", "sum_dx", "sum_dy", "sum_dx__dx", "n_field", "sum_c",
                     "n_vel", "sum_ut__ut", "n_davis", "sum_ut__dx"):
        assert int(gm[arr_name][0].sum()) == int(g0[arr_name][0].sum() + g1[arr_name][0].sum()), arr_name

    assert_content_equal(
        merged, combined,
        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p),
        label="two pulsed jobs",
    )


# ---------------------------------------------------------------------------
# 6. legs -> shards -> jobs composition
# ---------------------------------------------------------------------------

def test_legs_then_shards_then_jobs_compose(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=44)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    files = _split(Path(base_doc["data"]["inicloud"]), 2, tmp_path / "sh")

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
        composed_jobs.append(_merge(shard_merged, tmp_path / f"sh_{job}.zarr", "shards"))

    final = _merge(composed_jobs, tmp_path / "composed.zarr", "jobs")
    ref = _merge(uncut_jobs, tmp_path / "ref_jobs.zarr", "jobs")
    assert_content_equal(final, ref, label="legs -> shards -> jobs")


# ---------------------------------------------------------------------------
# 7. Multi-realization: independent stores per realization
# ---------------------------------------------------------------------------

def test_two_realizations_keep_their_stores(tmp_path, monkeypatch):
    from kelp.core.release import build_release_state, read_seed_weights, read_seeds_with_release
    from kelp.readers import _open_run_dataset, extract_time_info, get_reader
    from kelp.statistics import collection as stats_collection
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.store import read_generation
    from kelp.tracking import run_single_realization, run_tracking

    cfg_yaml = _make_case(tmp_path / "base", n_steps=26, n_time=34, num_runs=2, run_interval=4)
    cfg = _load(cfg_yaml)

    calls = {"n": 0}
    real_resolve = stats_collection.resolve_inputs

    def spy_resolve(stats):
        calls["n"] += 1
        return real_resolve(stats)

    monkeypatch.setattr(stats_collection, "resolve_inputs", spy_resolve)
    multi_cfg = _variant(cfg, tmp_path / "multi.nc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(multi_cfg)
    assert calls["n"] == 1

    r0_store = tmp_path / "multi_r0_stats.zarr"
    r1_store = tmp_path / "multi_r1_stats.zarr"
    assert r0_store.is_dir() and r1_store.is_dir()

    monkeypatch.setattr(stats_collection, "resolve_inputs", real_resolve)
    alone0_store = _run_cfg(_variant(cfg, tmp_path / "alone0.nc", num_runs=1))
    assert_content_equal(r0_store, alone0_store, label="realization 0")

    g1 = read_generation(str(r1_store))
    assert g1["root_attrs"]["realization"] == 1
    assert g1["dense"]["meander"]["entries"][0].sum() > 0
    assert g1["dense"]["disp"]["n_disp"][0].sum() > 0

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
        w = np.tile(read_seed_weights(cfg.data.inicloud), int(cfg.time.n_pulses))
        s1 = build_statistics_set(cfg, mesh, ds, n_particles=init.n_particles,
                                  particle_offset=0, planned_steps=int(cfg.time.n_steps),
                                  output_path=str(alone1_store), realization_id=1, num_runs=2,
                                  particle_weights=w)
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
# 9 & 10. Trajectory identity without statistics and across a two-pass groups run
# ---------------------------------------------------------------------------

def _assert_trajectories_bitwise_equal(path_a: Path, path_b: Path, label: str) -> None:
    import xarray as xr

    with xr.open_dataset(path_a, decode_times=False) as ds_a, \
            xr.open_dataset(path_b, decode_times=False) as ds_b:
        assert "thetao" not in ds_a.data_vars
        assert sorted(ds_a.data_vars) == sorted(ds_b.data_vars)
        assert sorted(ds_a.coords) == sorted(ds_b.coords)
        for name in ds_b.variables:
            assert_bitwise(np.asarray(ds_a[name].values), np.asarray(ds_b[name].values),
                           f"{label}.{name}")


def test_trajectory_file_equals_the_run_without_statistics(tmp_path):
    from kelp.tracking import run_tracking

    cfg_yaml = _make_case(tmp_path / "base", n_steps=20, n_time=24)
    with_cfg = _load(cfg_yaml)
    assert "thetao" not in (with_cfg.mode.sample_vars or [])
    with_out = tmp_path / "with_stats.nc"
    without_out = tmp_path / "without_stats.nc"
    with_cfg = _variant(with_cfg, with_out)
    without_cfg = dataclasses.replace(_variant(with_cfg, without_out), statistics=None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(with_cfg)
        run_tracking(without_cfg)

    _assert_trajectories_bitwise_equal(with_out, without_out, "with_vs_without")


def test_second_pass_trajectories_equal_the_first(tmp_path):
    from kelp.statistics.read import open_statistics
    from kelp.tracking import run_tracking

    cfg_yaml = _make_case(tmp_path / "base")
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))

    # Pass 1: regions (per_particle), age_moments, counts.
    pass1_out = tmp_path / "pass1.nc"
    y1 = _yaml_variant(cfg_yaml, "pass1.yaml", data={"output_path": str(pass1_out)})
    pass1_store = _run_cfg(_load(y1))
    res1 = open_statistics(str(pass1_store))

    # Build groups from pass 1's per-particle table: 1 where particle entered A (region 0), else 0.
    tab1 = res1.table("meander")
    entered_a = (np.asarray(tab1["entries"].values[:, 0]) > 0).astype(np.int32)
    assert np.any(entered_a == 0) and np.any(entered_a == 1)
    groups_path = _write_groups_file(tmp_path / "groups.nc", res1, entered_a)

    # Pass 2: same trajectories with statistics.groups and by: group on counts, regions and age_moments.
    field_file = Path(base_doc["statistics"]["fields"]["lat_f"]["file"])
    sec2 = _section(
        field_file,
        groups={"file": str(groups_path), "var": "group"},
        by_group=True,
    )
    pass2_out = tmp_path / "pass2.nc"
    y2 = _yaml_variant(cfg_yaml, "pass2.yaml", statistics=sec2,
                       data={"output_path": str(pass2_out)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(_load(y2))
    group_warns = [w for w in caught
                   if issubclass(w.category, RuntimeWarning) and "group" in str(w.message).lower()]
    assert not group_warns, [str(w.message) for w in group_warns]

    _assert_trajectories_bitwise_equal(pass2_out, pass1_out, "pass2_vs_pass1")

    pass2_store = pass2_out.with_name(f"{pass2_out.stem}_stats.zarr")
    res2 = open_statistics(str(pass2_store))

    # Sum over the group dimension equals pass 1 for counts, regions and age_moments.
    cnt1 = res1.items["cnt"]["count"]
    cnt2 = res2.items["cnt"]["count"]
    assert list(cnt2["group"].values) == [0, 1]
    assert int(cnt2.sel(group=0).sum()) > 0 and int(cnt2.sel(group=1).sum()) > 0
    np.testing.assert_array_equal(cnt2.sum("group").values, cnt1.values)

    for arr in ("entries", "exits", "first_entries", "stays"):
        np.testing.assert_array_equal(
            res2.items["meander"][arr].sum("group").values,
            res1.items["meander"][arr].values,
        )
    for arr in ("n_disp", "sum_dx", "n_field", "n_vel", "n_davis"):
        np.testing.assert_array_equal(
            res2.items["disp"][arr].sum("group").values,
            res1.items["disp"][arr].values,
        )


# ---------------------------------------------------------------------------
# 11 & 12. Fresh-process merge tool and tables
# ---------------------------------------------------------------------------

def _fresh_env() -> Dict[str, str]:
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    return env


@pytest.mark.parametrize("kind", ["shards", "legs", "jobs"])
def test_merge_tool_in_a_fresh_process(kind, tmp_path):
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=44)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    cfg = _load(cfg_yaml)

    if kind == "shards":
        files = _split(Path(cfg.data.inicloud), 2, tmp_path / "sh")
        inputs = [_run_cfg(_variant(cfg, tmp_path / f"s{i}.nc", inicloud=f))
                  for i, f in enumerate(files)]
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

    inproc = _merge(inputs, tmp_path / "inproc.zarr", kind)
    cli_out = tmp_path / "cli.zarr"
    tool = str(REPO / "utils" / "concat_statistics.py")
    cmd = [sys.executable, tool, "--kind", kind, str(cli_out), *(str(p) for p in inputs)]
    res = subprocess.run(cmd, env=_fresh_env(), capture_output=True, text=True)
    assert res.returncode == 0, f"concat_statistics failed ({res.returncode}):\n{res.stderr}"

    assert golden.manifest_of(cli_out) == golden.manifest_of(inproc)


def test_tables_in_a_fresh_process(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    store = _run_cfg(_load(cfg_yaml))

    code = (
        "import sys\n"
        "from kelp.statistics import open_statistics\n"
        f"res = open_statistics({str(store)!r})\n"
        "tab = res.table('meander')\n"
        "assert 'kelp.statistics.sampler' not in sys.modules\n"
        "assert 'kelp.tracking' not in sys.modules\n"
        "assert tab['last_covered_step'].dims == ('particle',), tab['last_covered_step'].dims\n"
        f"assert tab.sizes['particle'] == {len(SEEDS)}, tab.sizes\n"
        "assert 'open_region' in tab and 'first_entry_n' in tab and 'steps_inside' in tab\n"
        "os_arr = res.items['meander']['open_stays']\n"
        "assert os_arr.dims == ('region', 'cohort'), os_arr.dims\n"
        "assert int(os_arr.sum()) > 0, os_arr.values\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_fresh_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, f"fresh process open_statistics failed:\n{res.stderr}"
