"""Integration tests for shards, legs, jobs, kills and multi-realization runs
with row properties, ``sums`` and ``field_events``.

One configured 2-D case (``tests._stats_synth.case_2d_yaml`` with
``scalars=True``, a static field ``F = lat + 0.2 * sin(lon)``, RK2,
uniform-Kh diffusion, stochastic beaching, delayed release, particle weights
and daily calendar windows) exercises ``crossings`` with ``log_properties``,
weighted ``sums`` sampled every second step, and ``field_events`` with three
levels, three holds (3 h side, 0 h unlogged, 3 h offset/any), the ``holds``
stream, the exploratory ``values``/``status`` streams, and the end-of-store
``pending`` table.

Store comparisons use :func:`tests._gen_statistics_golden.manifest_of`,
restricted to the latest complete generation's dense arrays, canonical event
rows and end-of-store tables.
"""
from __future__ import annotations

import copy
import dataclasses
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

pytestmark = pytest.mark.chain

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

#: Lon-lat grid edges for the static field and the ``sums`` item (16 x 16 cells).
GRID_LON = [3.0, 7.0, 0.25]
GRID_LAT = [3.0, 7.0, 0.25]

#: Eighteen seeds (divisible by 2 and 3): lon, lat, release_sec, weight.
#: Spread around the three field levels [4.5, 5.0, 5.5] with delayed releases
#: at steps 0, 2 and 4 and weights in multiples of 0.25 (including 0.0 and a tie).
SEEDS = [
    (3.75, 4.45, 0, 1.0),
    (3.95, 4.95, 7200, 1.125),
    (4.15, 5.45, 0, 0.5),
    (4.35, 4.60, 14400, 2.0),
    (4.55, 5.10, 0, 0.0),
    (4.75, 5.55, 7200, 1.5),
    (4.05, 4.35, 0, 0.75),
    (4.25, 4.85, 0, 1.25),
    (4.45, 5.35, 14400, 0.25),
    (4.65, 4.55, 0, 2.5),
    (4.85, 5.05, 7200, 1.0),
    (5.05, 5.45, 0, 0.5),
    (3.85, 4.70, 0, 1.75),
    (4.10, 5.20, 7200, 0.75),
    (4.30, 4.40, 0, 1.5),
    (4.60, 4.90, 14400, 0.5),
    (4.90, 5.30, 0, 1.25),
    (5.15, 4.75, 0, 2.0),
]

#: Meridian lines crossed repeatedly by the drifting and diffusing seeds.
LINES = [
    {"name": "m42", "coords": [[4.2, 3.2], [4.2, 6.8]]},
    {"name": "m47", "coords": [[4.7, 3.2], [4.7, 6.8]]},
    {"name": "m52", "coords": [[5.2, 3.2], [5.2, 6.8]]},
]

#: Horizon / run length: 30 hours crosses midnight into day 2 (20010201).
N_STEPS = 30
#: Leg cut right at the day-1 / day-2 boundary (inside pending 3-h holds).
LEG_CUT = 24


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _write_field_file(path: Path) -> Path:
    """Write ``F(lat, lon) = lat + 0.2 * sin(lon)`` on the cell centres of ``GRID``."""
    import xarray as xr

    lon_c = np.arange(GRID_LON[0], GRID_LON[1], GRID_LON[2], dtype=np.float64) + 0.5 * GRID_LON[2]
    lat_c = np.arange(GRID_LAT[0], GRID_LAT[1], GRID_LAT[2], dtype=np.float64) + 0.5 * GRID_LAT[2]
    lon2d, lat2d = np.meshgrid(lon_c, lat_c)
    fvals = (lat2d + 0.2 * np.sin(lon2d)).astype(np.float64)
    ds = xr.Dataset(
        {"F": (("lat", "lon"), fvals, {"units": "m"})},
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
             headroom: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The configured statistics section shared by the integration tests."""
    sec: Dict[str, Any] = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 1e-3, "max": 50.0}},
        "headroom": headroom or {"particles": 200, "steps": 200},
        "grids": {"g": {"lonlat": {"lon": GRID_LON, "lat": GRID_LAT}}},
        "fields": {"f": {"grid": "g", "file": str(field_file), "var": "F"}},
        "windows": {"d": {"every": "1D"}},
        "weights": {"quantum": 0.25, "units": "kg"},
        "items": [
            {
                "name": "x",
                "type": "crossings",
                "by": ["line", "window"],
                "window": "d",
                "per_particle": True,
                "log": True,
                "log_properties": ["thetao"],
                "lines": {"inline": copy.deepcopy(LINES)},
            },
            {
                "name": "m",
                "type": "sums",
                "by": ["cell", "window"],
                "grid": "g",
                "window": "d",
                "quantities": ["u", "v", "thetao", "age"],
                "products": [["u", "u"], ["u", "v"]],
                "weighted": True,
                "every_steps": 2,
                "every_steps_origin": synth.T0,
            },
            {
                "name": "fronts",
                "type": "field_events",
                "field": "f",
                "levels": [4.5, 5.0, 5.5],
                "holds": [
                    {"offset": 0.25, "days": 0.125},
                    {"offset": 0.25, "days": 0.0, "log": False},
                    {"offset": 0.25, "days": 0.125, "hold": "offset", "candidate": "any"},
                ],
                "stream": True,
                "log": True,
                "log_properties": ["thetao"],
                "by": ["hold", "level", "direction", "window"],
                "window": "d",
                "pending_capacity": 4.0,
            },
        ],
    }
    if job is not None:
        sec["job"] = int(job)
    return sec


def _make_case(tmp: Path, *, n_steps: int = N_STEPS, n_time: Optional[int] = None,
               diffusion: bool = True, beaching: str = "stochastic",
               job: Optional[int] = None, seeds: Sequence[tuple] = SEEDS,
               oscillating_v: bool = False, **extra: Any) -> Path:
    """Write the configured YAML case (mesh, forcing, field, seeds, config) under ``tmp``."""
    from kelp.core.config import BeachingConfig, DiffusionConfig

    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    field_file = _write_field_file(tmp / "field.nc")
    seed_file = _write_seeds(tmp / "seeds_5col.dat", seeds)
    diff_cfg = (
        DiffusionConfig(enabled=True, scheme="uniform",
                        kh_zonal=20000.0, kh_meridional=60000.0, seed=7)
        if diffusion else DiffusionConfig(enabled=False)
    )
    if beaching == "stochastic":
        beach_cfg = BeachingConfig(enabled=True, criteria=["stochastic"], depth_min=0.3,
                                   zone_depth=200.0, t_beach=3.0 * 86400.0, seed=13)
    elif beaching == "on_failure":
        beach_cfg = BeachingConfig(enabled=True, criteria=["on_failure"], depth_min=0.3)
    else:
        beach_cfg = BeachingConfig(enabled=False)

    sec = _section(field_file, job=job)
    cfg_yaml = synth.case_2d_yaml(
        tmp, n_steps=n_steps, n_time=n_time, scalars=True,
        statistics=sec, inicloud=str(seed_file),
        diffusion=diff_cfg, beaching=beach_cfg, **extra,
    )
    if oscillating_v:
        import xarray as xr
        nc = tmp / "vel.nc"
        with xr.open_dataset(nc, decode_times=False) as ds:
            data = ds.load()
        nt = int(data.sizes["time"])
        ne = int(data.sizes["elem"])
        t_hr = np.arange(nt, dtype=np.float64)
        # Oscillating meridional velocity moves particles across all three levels
        # and their +-0.25 offsets in both directions deterministically.
        v_prof = 3.2 * np.cos(2.0 * np.pi * t_hr / 16.0)
        data["u"] = (("time", "elem"), np.full((nt, ne), 0.5, dtype=np.float64))
        data["v"] = (("time", "elem"), np.broadcast_to(v_prof[:, None], (nt, ne)).copy())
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


def _split(seeds: Path, k: int, outdir: Path):
    from split_seeds import split_seeds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return split_seeds(seeds, k, outdir=outdir)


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

    # 2. Tables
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
            if row_dim == "particle":
                order = set_order
            elif row_dim == "pending":
                if remapped["particle"][0].size > 0:
                    order = np.lexsort((
                        remapped["hold"][0], remapped["level"][0],
                        remapped["field"][0], remapped["particle"][0],
                    ))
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
                rows["particle"] = particle_map(job_col, rows["particle"]).astype(np.int64)
                sub = _subkey_cols(info["subkey"])
                if rows["particle"].size > 0:
                    keys = [rows["ordinal"], rows["g"]] + [rows[k] for k in reversed(sub)] + [rows["particle"]]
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
    """Verify the configured case produces non-empty data across every item and stream."""
    from kelp.statistics.store import complete_generations, read_generation, read_record

    gen_n = complete_generations(str(store))[-1]
    gen = read_generation(str(store), gen_n)
    rec = read_record(str(store), gen_n)
    assert gen["root_attrs"]["kelp_statistics_format"] == 2
    # crossings
    assert gen["dense"]["x"]["count"][0].sum() > 0
    x_rows = _canonical_rows(store, gen_n, "x", rec["streams"]["x"])
    assert x_rows["g"].size > 0 and np.isfinite(x_rows["prop_thetao"]).all()
    # sums
    sd = gen["dense"]["m"]
    assert sd["n"][0].sum() > 0 and sd["n_weight"][0].sum() > 0
    assert sd["sum_thetao"][0].sum() != 0 and sd["sum_age"][0].sum() > 0
    assert sd["sum_u__u"][0].sum() > 0
    # field_events dense arrays
    fd = gen["dense"]["fronts"]
    assert fd["count"][0].sum() > 0
    assert fd["count"][0][0].sum() > 0       # 3-h side hold confirmed
    assert fd["count"][0][1].sum() > 0       # 0-h hold confirmed
    assert fd["count"][0][2].sum() > 0       # 3-h offset/any hold confirmed
    assert fd["failed"][0].sum() > 0
    assert fd["unresolved"][0].sum() > 0
    # field_events streams
    holds_rows = _canonical_rows(store, gen_n, "fronts__holds", rec["streams"]["fronts__holds"])
    vals_rows = _canonical_rows(store, gen_n, "fronts__values", rec["streams"]["fronts__values"])
    stat_rows = _canonical_rows(store, gen_n, "fronts__status", rec["streams"]["fronts__status"])
    assert holds_rows["g"].size > 0 and np.isfinite(holds_rows["prop_thetao"]).all()
    assert not np.any(holds_rows["hold"] == 1)     # hold 1 has log: false
    assert vals_rows["g"].size > 0 and stat_rows["g"].size > 0
    # field_events pending table
    assert gen["tables"]["fronts"]["particle"][0].size > 0


def _item_attrs(store: Path, item: str = "fronts") -> Dict[str, Any]:
    from kelp.statistics.store import complete_generations, read_generation
    gen_n = complete_generations(str(store))[-1]
    return dict(read_generation(str(store), gen_n)["item_attrs"][item])


def _assert_pending_attrs(merged: Path, *, kind: str, parts: Sequence[Path],
                          want_store: Optional[Path] = None,
                          check_capacity_vs_want: bool = True) -> None:
    """Verify ``pending_now``, ``pending_capacity_records`` and
    ``pending_high_water`` on a merged ``field_events`` item."""
    from kelp.statistics import open_statistics

    res = open_statistics(str(merged))
    attrs = dict(res.items["fronts"].attrs)
    table_len = int(res.table("fronts").sizes["pending"])
    part_attrs = [_item_attrs(p, "fronts") for p in parts]

    assert attrs["pending_now"] == table_len
    if kind == "legs":
        last = part_attrs[-1]
        assert attrs["pending_now"] == int(last["pending_now"])
        assert attrs["pending_capacity_records"] == int(last["pending_capacity_records"])
        assert attrs["pending_high_water"] == max(int(a["pending_high_water"]) for a in part_attrs)
        if want_store is not None:
            wa = _item_attrs(want_store, "fronts")
            assert attrs["pending_now"] == int(wa["pending_now"])
            assert attrs["pending_high_water"] == int(wa["pending_high_water"])
            if check_capacity_vs_want:
                assert attrs["pending_capacity_records"] == int(wa["pending_capacity_records"])
    else:
        assert attrs["pending_now"] == sum(int(a["pending_now"]) for a in part_attrs)
        assert attrs["pending_capacity_records"] == sum(
            int(a["pending_capacity_records"]) for a in part_attrs
        )
        assert "pending_high_water" not in attrs
        if want_store is not None:
            wa = _item_attrs(want_store, "fronts")
            assert attrs["pending_now"] == int(wa["pending_now"])
            if check_capacity_vs_want:
                assert attrs["pending_capacity_records"] == int(wa["pending_capacity_records"])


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
        _assert_pending_attrs(merged, kind="shards", parts=stores, want_store=whole)


# ---------------------------------------------------------------------------
# 2. Legs (cut inside a pending hold)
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

    # Confirm the cut falls inside active pending holds and the two legs' pending tables differ.
    leg1_pending = read_generation(str(stores[0]))["tables"]["fronts"]
    leg2_pending = read_generation(str(stores[1]))["tables"]["fronts"]
    assert leg1_pending["particle"][0].size > 0
    assert leg2_pending["particle"][0].size > 0
    assert not (
        np.array_equal(leg1_pending["particle"][0], leg2_pending["particle"][0])
        and np.array_equal(leg1_pending["g"][0], leg2_pending["g"][0])
    )

    merged = _merge([stores[1], stores[0]], tmp_path / "merged_legs.zarr", "legs")
    assert_content_equal(merged, whole, label="two legs")
    _assert_pending_attrs(merged, kind="legs", parts=stores, want_store=whole)


# ---------------------------------------------------------------------------
# 3. Kill points with pending holds and buffered rows
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("point", ["rows", "snapshot", "tables", "record", "restart"])
def test_kill_points_with_pending_holds_and_buffered_rows(point, tmp_path):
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
        assert gens[-1] > used[-1]       # record / restart left gen 3 complete, gen 2 kept

    # The generation resumed from holds pending passes and flushed event rows.
    before = read_generation(str(killed), used[-1])
    assert before["tables"]["fronts"]["particle"][0].size > 0
    for sid in ("x", "fronts__holds", "fronts__values", "fronts__status"):
        assert sum(e[1] for e in before["record"]["rows"][sid]) > 0, sid

    # At snapshot / tables kills, the aborted generation flushed extra row parts that
    # the resumed generation's record does not list; they must be ignored by the merge.
    if point in ("snapshot", "tables"):
        listed = {e[0] for e in before["record"]["rows"]["fronts__values"]}
        on_disk = {p.name for p in (killed / "rows" / "fronts__values").iterdir() if p.is_dir()}
        assert on_disk > listed

    merged = _merge([Path(s) for s in out["stores"]], tmp_path / "merged.zarr", "legs")
    assert_content_equal(merged, whole, label=f"kill {point}")


# ---------------------------------------------------------------------------
# 4. Two pulsed jobs merged to the combined run
# ---------------------------------------------------------------------------

def test_two_pulsed_jobs_merge_to_the_combined_run(tmp_path):
    from kelp.statistics.store import complete_generations, read_generation, read_record

    # Deterministic trajectories (no RNG drift between job 1 and pulse 2/3 of the combined run),
    # oscillating meridional velocity + coastal beaching so every item, hold, stream and pending
    # table has active entries in both jobs.
    job_seeds = [
        (3.60, 4.45, 0, 1.0),
        (3.80, 4.95, 7200, 1.25),
        (4.00, 5.45, 0, 0.5),
        (4.20, 4.65, 3600, 2.0),
        (4.40, 5.15, 0, 0.75),
        (4.60, 5.55, 7200, 1.5),
        (4.10, 4.35, 0, 0.0),
        (4.50, 4.85, 0, 1.0),
        (4.80, 5.30, 3600, 0.5),
        (5.00, 4.75, 0, 1.75),
        (6.79, 4.39, 0, 1.0),      # crosses 4.5 then 4.75, then exits field hull while pending
        (6.81, 4.89, 0, 0.75),     # crosses 5.0 then 5.25, then exits field hull while pending
        (6.77, 5.39, 0, 0.5),      # crosses 5.5 then 5.75, then exits field hull while pending
    ]
    P = len(job_seeds)
    rebase = 24
    n_total = 44
    cfg_yaml = _make_case(
        tmp_path / "base", n_steps=n_total, n_time=n_total + 4,
        diffusion=False, beaching="on_failure", seeds=job_seeds,
        oscillating_v=True, n_pulses=2, pulse_interval=12 * 3600.0,
    )
    base = _load(cfg_yaml)
    # Remove start_date from TimeConfig so start_time_idx controls the job start.
    base = dataclasses.replace(base, time=dataclasses.replace(base.time, start_date=None,
                                                              start_time_idx=0))
    j0 = _run_cfg(_variant(base, tmp_path / "j0.nc", job=0))
    j1 = _run_cfg(_variant(base, tmp_path / "j1.nc", job=1, start_time_idx=rebase,
                           n_steps=n_total - rebase))
    combined = _run_cfg(_variant(base, tmp_path / "comb.nc", n_pulses=4))
    _assert_active_case(combined)

    merged = _merge([j1, j0], tmp_path / "merged_jobs.zarr", "jobs")

    # Verify g and at_g rebasing in fronts__holds and job / last_covered_step in pending table.
    gen_n = complete_generations(str(merged))[-1]
    rec = read_record(str(merged), gen_n)
    gen = read_generation(str(merged), gen_n)
    holds = _canonical_rows(merged, gen_n, "fronts__holds", rec["streams"]["fronts__holds"])
    assert sorted(set(holds["job"].tolist())) == [0, 1]
    j1_holds = holds["job"] == 1
    assert holds["g"][j1_holds].min() >= rebase
    assert holds["at_g"][j1_holds].min() >= rebase

    pending = gen["tables"]["fronts"]
    assert pending["job"][1] == ("pending",)
    assert pending["last_covered_step"][1] == ("pending",)
    assert sorted(set(pending["job"][0].tolist())) == [0, 1]
    j1_pend = pending["job"][0] == 1
    assert pending["g"][0][j1_pend].min() >= rebase
    assert np.all(pending["last_covered_step"][0] == n_total - 1)

    assert_content_equal(
        merged, combined,
        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p),
        label="two pulsed jobs",
    )
    _assert_pending_attrs(merged, kind="jobs", parts=[j0, j1], want_store=combined)


# ---------------------------------------------------------------------------
# 5. legs -> shards -> jobs composition
# ---------------------------------------------------------------------------

def test_legs_then_shards_then_jobs_compose(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base", n_steps=30, n_time=44)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    files = _split(Path(base_doc["data"]["inicloud"]), 2, tmp_path / "sh")

    # Job 1 starts 9 hours after Job 0 (odd rebase = 9 exercises every_steps: 2 phase alignment).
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
    _assert_pending_attrs(final, kind="jobs", parts=composed_jobs, want_store=ref)
    assert _item_attrs(final, "fronts") == _item_attrs(ref, "fronts")


# ---------------------------------------------------------------------------
# 6. Multi-realization: shared inputs and per-realization stores
# ---------------------------------------------------------------------------

def test_two_realizations_share_inputs_and_keep_their_stores(tmp_path, monkeypatch):
    from kelp.statistics import collection as stats_collection
    from kelp.tracking import run_tracking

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
    alone0_cfg = _variant(cfg, tmp_path / "alone0.nc", num_runs=1)
    alone0_store = _run_cfg(alone0_cfg)
    assert_content_equal(r0_store, alone0_store, label="realization 0")

    # Verify realization 1 has its own independent store matching realization 1 run alone.
    from kelp.statistics.store import read_generation
    g1 = read_generation(str(r1_store))
    assert g1["root_attrs"]["realization"] == 1
    assert g1["dense"]["fronts"]["count"][0].sum() > 0
    assert g1["dense"]["m"]["n"][0].sum() > 0

    from kelp.core.release import build_release_state, read_seed_weights, read_seeds_with_release
    from kelp.readers import _open_run_dataset, extract_time_info, get_reader
    from kelp.statistics.collection import build_statistics_set
    from kelp.tracking import run_single_realization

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
# 7. Trajectory file untouched by statistics
# ---------------------------------------------------------------------------

def test_trajectory_file_equals_the_run_without_statistics(tmp_path):
    import xarray as xr
    from kelp.tracking import run_tracking

    # 2-D case: crossings (log_properties), sums, field_events; thetao not in mode.sample_vars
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

    with xr.open_dataset(with_out, decode_times=False) as ds_a, \
            xr.open_dataset(without_out, decode_times=False) as ds_b:
        assert "thetao" not in ds_a.data_vars
        assert sorted(ds_a.data_vars) == sorted(ds_b.data_vars)
        assert sorted(ds_a.coords) == sorted(ds_b.coords)
        for name in ds_b.variables:
            assert_bitwise(np.asarray(ds_a[name].values), np.asarray(ds_b[name].values),
                           f"2d.{name}")

    # 3-D check including horizon_crossings with log + log_properties alongside crossings, sums, field_events.
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state

    case3d = synth.case_3d(n_time=12, calendar="proleptic_gregorian", scalars=True)
    ds3 = case3d.ds.copy(deep=True)
    ds3["unod"][:] = 0.25
    ds3["vnod"][:] = 0.15
    ds3["w"][:] = 3e-3
    case3d = dataclasses.replace(case3d, ds=ds3)
    num3 = NumericsConfig(dt=1800.0, integrator="rk2", uv_interp="barycentric",
                          w_interp="barycentric", temporal_interp=True)
    field3 = _write_field_file(tmp_path / "field3.nc")
    sec3 = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 1e-3, "max": 50.0}},
        "grids": {"g": {"lonlat": {"lon": GRID_LON, "lat": GRID_LAT}}},
        "fields": {"f": {"grid": "g", "file": str(field3), "var": "F"}},
        "items": [
            {"name": "x", "type": "crossings", "by": ["line"], "log": True,
             "log_properties": ["thetao"],
             "lines": {"inline": [{"name": "m49", "coords": [[4.9, 4.5], [4.9, 5.5]]}]}},
            {"name": "h", "type": "horizon_crossings", "depth": 35.0, "by": ["direction"],
             "log": True, "log_properties": ["thetao"]},
            {"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
             "quantities": ["u", "v", "w", "thetao", "z", "age"],
             "products": [["u", "v"]]},
            {"name": "fronts", "type": "field_events", "field": "f", "levels": [5.0],
             "holds": [{"offset": 0.1, "days": 0.05}], "stream": True, "log": True,
             "log_properties": ["thetao"], "by": ["hold", "level"]},
        ],
    }
    init3 = make_state(np.array([4.85, 4.92, 5.05]), np.array([4.95, 5.05, 5.15]),
                       np.array([32.0, 36.0, 38.0]))
    st3 = synth.stats_for(sec3, case3d, tmp_path, n_particles=3, planned_steps=10,
                          numerics=num3, output_path=str(tmp_path / "s3_stats.zarr"))
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter

    p_with = tmp_path / "traj3_with.nc"
    p_without = tmp_path / "traj3_without.nc"
    n_time3 = int(case3d.ds.sizes["time"])
    st3.preflight(state=init3, mesh=case3d.mesh, mode=case3d.mode, numerics=num3, ds=case3d.ds,
                  sim_time_start=None, start_time_idx=0, file_times=case3d.file_times,
                  n_time_total=n_time3, on_exhausted="stop", temporal_interp=True,
                  dt=float(num3.dt), direction=1, start_step_i=0, n_steps=10,
                  particle_offset=0, realization_id=0)
    for out_p, stats_obj, read_v in (
        (p_with, st3, st3.read_vars()),
        (p_without, None, []),
    ):
        w3 = TrajectoryWriter(str(out_p), init3.n_particles)
        w3.open()
        try:
            run_single_realization(
                case3d.mesh, case3d.ds, case3d.reader, init3, case3d.mode, num3,
                start_time_idx=0, n_steps=10, n_time_total=n_time3, verbose=False,
                writer=w3, temporal_interp=True, file_times=case3d.file_times,
                file_dt=case3d.file_dt, sample_vars=read_v, output_sample_vars=[],
                stats=stats_obj,
            )
        finally:
            w3.close()
    with xr.open_dataset(p_with, decode_times=False) as ds_a, \
            xr.open_dataset(p_without, decode_times=False) as ds_b:
        assert "thetao" not in ds_a.data_vars
        assert sorted(ds_a.data_vars) == sorted(ds_b.data_vars)
        for name in ds_b.variables:
            assert_bitwise(np.asarray(ds_a[name].values), np.asarray(ds_b[name].values),
                           f"3d.{name}")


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
# 9 & 10. Fresh-process merge tool and pending table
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
    cfg_yaml = _make_case(tmp_path / "base", n_steps=30, n_time=44)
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


def test_pending_table_in_a_fresh_process(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    store = _run_cfg(_load(cfg_yaml))

    code = (
        "import sys\n"
        "from kelp.statistics import open_statistics\n"
        f"res = open_statistics({str(store)!r})\n"
        "tab = res.table('fronts')\n"
        "assert 'kelp.statistics.sampler' not in sys.modules\n"
        "assert tab['last_covered_step'].dims == ('pending',), tab['last_covered_step'].dims\n"
        "assert tab.sizes['pending'] > 0, tab.sizes\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_fresh_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, f"fresh process open_statistics failed:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 11. Pending-buffer item attributes across legs, shards and jobs merges
# ---------------------------------------------------------------------------

def test_merged_pending_attrs_by_kind(tmp_path):
    """``pending_now``, ``pending_capacity_records`` and ``pending_high_water``
    combine by merge kind:

    - ``legs``: ``pending_now`` and ``pending_capacity_records`` from the last
      leg (including a capacity raised on resume), ``pending_high_water`` =
      ``max`` across legs (also when the second leg has the higher peak);
    - ``shards`` / ``jobs``: ``pending_now`` (matching the merged table length)
      and ``pending_capacity_records`` summed across parts;
      ``pending_high_water`` dropped.
    """
    from kelp.core.release import build_release_state, read_seed_weights, read_seeds_with_release
    from kelp.readers import _open_run_dataset, extract_time_info, get_reader
    from kelp.statistics.collection import build_statistics_set
    from kelp.tracking import run_single_realization
    from kelp.writers import load_restart

    # Cut at step 2 (before the delayed releases) so leg 1 and leg 2 have distinct
    # pending_now and leg 2 reaches a strictly higher pending_high_water than leg 1;
    # leg 2 also raises pending_capacity from 4.0 to 6.0.
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=44)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    cfg1 = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg1, tmp_path / "whole.nc"))

    doc2 = copy.deepcopy(base_doc)
    doc2["statistics"]["items"][2]["pending_capacity"] = 6.0
    cfg2 = _load(_yaml_variant(cfg_yaml, "leg2.yaml", statistics=doc2["statistics"]))

    cut = 2
    reader = get_reader(cfg1.mesh.type)
    mesh = reader.load_mesh(cfg1.mesh)
    ds = _open_run_dataset(reader, mesh, cfg1)
    try:
        ft, fdt = extract_time_info(ds)
        lon, lat, z, rel = read_seeds_with_release(cfg1.data.inicloud)
        init = build_release_state(lon, lat, z, rel, n_pulses=cfg1.time.n_pulses,
                                   pulse_interval=cfg1.time.pulse_interval,
                                   dt=float(cfg1.numerics.dt), start_step_i=0)
        weights = np.tile(read_seed_weights(cfg1.data.inicloud), int(cfg1.time.n_pulses))
        leg1_store = tmp_path / "leg1_stats.zarr"
        leg2_store = tmp_path / "leg2_stats.zarr"
        rpath = tmp_path / "leg1.restart.nc"

        s1 = build_statistics_set(cfg1, mesh, ds, n_particles=init.n_particles,
                                  particle_offset=0, planned_steps=N_STEPS,
                                  start_step_i=0, output_path=str(leg1_store),
                                  particle_weights=weights)
        s1.preflight(state=init, mesh=mesh, mode=cfg1.mode, numerics=cfg1.numerics, ds=ds,
                     sim_time_start=float(ft[0]), start_time_idx=0, file_times=ft,
                     n_time_total=int(ds.sizes["time"]), on_exhausted=cfg1.time.on_exhausted,
                     temporal_interp=cfg1.numerics.temporal_interp, dt=float(cfg1.numerics.dt),
                     direction=1, start_step_i=0, n_steps=cut, particle_offset=0,
                     realization_id=0)
        run_single_realization(mesh, ds, reader, init, cfg1.mode, cfg1.numerics,
                               start_time_idx=0, n_steps=cut,
                               n_time_total=int(ds.sizes["time"]),
                               on_exhausted=cfg1.time.on_exhausted, verbose=False,
                               checkpoint_freq=cut, temporal_interp=cfg1.numerics.temporal_interp,
                               file_times=ft, file_dt=fdt, sim_time_start=float(ft[0]),
                               start_step_i=0, sample_vars=s1.read_vars(),
                               output_sample_vars=[], stats=s1, restart_path=str(rpath))

        r = load_restart(str(rpath))
        s2 = build_statistics_set(cfg2, mesh, ds, n_particles=r["state"].n_particles,
                                  particle_offset=0, planned_steps=N_STEPS,
                                  start_step_i=cut, output_path=str(leg2_store),
                                  restart=r["statistics"], particle_weights=weights)
        s2.preflight(state=r["state"], mesh=mesh, mode=cfg2.mode, numerics=cfg2.numerics, ds=ds,
                     sim_time_start=float(ft[cut]), start_time_idx=cut, file_times=ft,
                     n_time_total=int(ds.sizes["time"]), on_exhausted=cfg2.time.on_exhausted,
                     temporal_interp=cfg2.numerics.temporal_interp, dt=float(cfg2.numerics.dt),
                     direction=1, start_step_i=cut, n_steps=N_STEPS - cut, particle_offset=0,
                     realization_id=0)
        run_single_realization(mesh, ds, reader, r["state"], cfg2.mode, cfg2.numerics,
                               start_time_idx=cut, n_steps=N_STEPS - cut,
                               n_time_total=int(ds.sizes["time"]),
                               on_exhausted=cfg2.time.on_exhausted, verbose=False,
                               checkpoint_freq=N_STEPS - cut,
                               temporal_interp=cfg2.numerics.temporal_interp,
                               file_times=ft, file_dt=fdt, sim_time_start=float(ft[cut]),
                               start_step_i=cut, start_wet_streak=r["wet_streak"],
                               sample_vars=s2.read_vars(), output_sample_vars=[], stats=s2,
                               restart_path=str(tmp_path / "leg2.restart.nc"))
    finally:
        ds.close()

    a1, a2 = _item_attrs(leg1_store, "fronts"), _item_attrs(leg2_store, "fronts")
    assert a1["pending_now"] != a2["pending_now"]
    assert a2["pending_high_water"] > a1["pending_high_water"]
    assert a2["pending_capacity_records"] > a1["pending_capacity_records"]

    merged_legs = _merge([leg2_store, leg1_store], tmp_path / "m_legs.zarr", "legs")
    _assert_pending_attrs(merged_legs, kind="legs", parts=[leg1_store, leg2_store],
                          want_store=whole, check_capacity_vs_want=False)

    # Shards: pending_now and pending_capacity_records summed, pending_high_water dropped.
    files = _split(Path(cfg1.data.inicloud), 2, tmp_path / "sh2")
    shards = [_run_cfg(_variant(cfg1, tmp_path / f"sh_{i}.nc", inicloud=f))
              for i, f in enumerate(files)]
    merged_shards = _merge(shards[::-1], tmp_path / "m_shards.zarr", "shards")
    _assert_pending_attrs(merged_shards, kind="shards", parts=shards, want_store=whole)

    # Jobs: pending_now and pending_capacity_records summed, pending_high_water dropped.
    y0 = _yaml_variant(cfg_yaml, "pj0.yaml",
                       statistics=dict(base_doc["statistics"], job=0),
                       time={"start_date": "2001-01-31T00:00"},
                       data={"output_path": str(tmp_path / "pj0.nc")})
    y1 = _yaml_variant(cfg_yaml, "pj1.yaml",
                       statistics=dict(base_doc["statistics"], job=1),
                       time={"start_date": "2001-01-31T09:00"},
                       data={"output_path": str(tmp_path / "pj1.nc")})
    jobs = [_run_cfg(_load(y0)), _run_cfg(_load(y1))]
    merged_jobs = _merge(jobs[::-1], tmp_path / "m_jobs.zarr", "jobs")
    _assert_pending_attrs(merged_jobs, kind="jobs", parts=jobs)
