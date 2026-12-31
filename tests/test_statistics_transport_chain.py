"""Integration tests for shards, legs, jobs, kills, realizations, the two-pass
run and a run seeded by transport, with ``face_transports`` and the first line
reached of ``crossings`` (``first_of_set``).

One configured 3-D case (a FESOM2 node-velocity dataset on disk built from
:func:`tests._stats_synth.case_3d` with ``scalars=True``, RK2, uniform-Kh
diffusion, depth beaching on a shallow strip with auto resuspension, delayed
and never-reached releases, particle weights, daily calendar windows, cohorts
by ``release_time``, hash classes and the end record) combines:

- ``a`` (``face_transports``): ``vertical: {depth_bins}``, ``faces: [east,
  north, down]``, ``by: [window, cohort]``, weighted;
- ``b`` (``face_transports``): ``vertical: {variable: thetao, edges}``,
  ``by: [class]``;
- ``c`` (``face_transports``): ``faces: [north]`` without a vertical axis (its
  coordinates hold ``lon_edge``, a dim no array of the item has);
- ``x`` (``crossings``): two inline meridians, ``first_of_set: true``,
  ``per_particle: true``, ``by: [line, direction]``, weighted;
- ``y`` (``crossings``): a meridian and a parallel, ``by: [line]``, with
  ``first_of_set: true`` alone (no per-particle summary).

The seeded run is a 2-D case (:func:`tests._stats_synth.case_2d_yaml`) with a
uniform eastward flow, seeded along a meridional section by
``utils/seed_by_transport.py``.

Store comparisons use :func:`tests._gen_statistics_golden.manifest_of`,
restricted to the latest complete generation's dense arrays (and
coordinates), end-of-store tables and any canonical event rows.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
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

#: The face grids: a fine regional grid for ``a`` and ``b``, a coarse one for ``c``.
FINE = {"lonlat": {"lon": [4.0, 6.0, 0.125], "lat": [4.0, 6.0, 0.125]}}
COARSE = {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [4.0, 6.0, 0.25]}}
#: Depth bins of the vertical axis of ``a`` (the walk's bins with ``down``).
DEPTH_BINS = [0.0, 5.0, 10.0, 20.0, 40.0, 100.0]
#: Bins of ``thetao`` at the crossing for ``b`` (values outside go to ``outside``).
THETAO_EDGES = [9.0, 9.75, 10.5, 11.25, 12.0]
#: The two meridians of ``x``.
X_LINES = [
    {"name": "w", "coords": [[4.9, 4.0], [4.9, 6.0]]},
    {"name": "e", "coords": [[5.2, 4.0], [5.2, 6.0]]},
]
#: A meridian and a parallel of ``y``.
Y_LINES = [
    {"name": "m", "coords": [[5.0, 4.0], [5.0, 6.0]]},
    {"name": "p", "coords": [[4.0, 5.1], [6.0, 5.1]]},
]

#: Eighteen 3-D seeds (divisible by 2 and 3): ``(lon, lat, z_m, release_sec, weight)``.
#:
#: - Rows 0..5: shallow interior particles drifting east across the meridians
#:   4.9 and 5.2 at different steps (hits before and after the leg cut) and
#:   oscillating across the depth edges 5 and 10 m.
#: - Rows 6..8: deep interior particles (42..58 m).
#: - Rows 9..12: particles on the 1 m strip at ``lon == 5.5`` that beach and
#:   resuspend.
#: - Rows 13..15: particles near the eastern edge that leave the mesh (OUTSIDE).
#: - Row 16: released on day 2 (a second cohort).
#: - Row 17: released after the run (never released).
SEEDS: List[Tuple[float, float, float, int, float]] = [
    (4.80, 4.45, 5.0, 0, 1.0),
    (4.86, 4.85, 6.5, 0, 0.5),
    (4.75, 5.25, 8.0, 7200, 2.0),
    (4.88, 4.65, 9.0, 0, 1.25),
    (5.12, 5.10, 10.5, 14400, 0.75),
    (5.05, 5.45, 7.0, 0, 1.5),
    (4.45, 5.35, 42.0, 0, 0.25),
    (4.70, 4.55, 50.0, 7200, 1.0),
    (5.10, 5.55, 58.0, 0, 2.5),
    (5.40, 4.75, 0.4, 0, 1.0),
    (5.43, 5.00, 0.5, 0, 0.5),
    (5.46, 5.25, 0.3, 0, 1.75),
    (5.48, 4.90, 0.6, 7200, 0.25),
    (5.96, 4.35, 14.0, 0, 1.0),
    (5.97, 5.15, 18.0, 0, 2.0),
    (5.98, 5.65, 22.0, 7200, 0.5),
    (4.85, 4.95, 7.5, 86400, 1.25),
    (4.50, 5.00, 12.0, 100 * 3600, 1.0),
]

#: Run length: 30 hours crosses midnight from 2001-01-31 into 2001-02-01.
N_STEPS = 30
#: The leg cut: some particles have their first hit before it, others after.
LEG_CUT = 12


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _eta_series(n_time: int) -> np.ndarray:
    """Periodic 16-hour sea-surface height (m): dry on the 1 m strip at
    ``t % 16`` in 9..14, wet otherwise (beaching and auto resuspension)."""
    t = np.arange(int(n_time), dtype=np.int64) % 16
    return np.where((t >= 9) & (t <= 14), -0.85, 0.20).astype(np.float64)


def _strip_depth(lon, lat) -> np.ndarray:
    """90 m everywhere except a 1 m shallow strip along ``lon == 5.5``."""
    lon_a, lat_a = np.asarray(lon), np.asarray(lat)
    d = np.full(lon_a.shape, 90.0, dtype=np.float64)
    d[(lon_a == 5.5) & (lat_a >= 4.5) & (lat_a <= 5.5)] = 1.0
    return d


def _write_seeds(path: Path, rows: Sequence[tuple] = SEEDS) -> Path:
    path.write_text(
        "".join(f"{lon:.6f} {lat:.6f} {z:.6f} {int(rel)} {w!r}\n"
                for lon, lat, z, rel, w in rows),
        encoding="utf-8",
    )
    return path


def _section(*, job: Optional[int] = None, by_group: bool = False,
             groups: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The configured statistics section shared by the integration tests."""
    a_by = ["window", "cohort"] + (["group"] if by_group else [])
    sec: Dict[str, Any] = {
        "variables": ["thetao"],
        "headroom": {"particles": 200, "steps": 200},
        "grids": {"fg": copy.deepcopy(FINE), "cg": copy.deepcopy(COARSE)},
        "depth_bins": {"zb": list(DEPTH_BINS)},
        "windows": {"d": {"every": "1D"}},
        "cohorts": {"by": ["release_time"]},
        "weights": {"quantum": 0.25, "units": "kg"},
        "classes": {"count": 4, "seed": 11},
        "end_record": True,
        "items": [
            {"name": "a", "type": "face_transports", "grid": "fg",
             "vertical": {"depth_bins": "zb"}, "faces": ["east", "north", "down"],
             "by": a_by, "window": "d", "weighted": True},
            {"name": "b", "type": "face_transports", "grid": "fg",
             "vertical": {"variable": "thetao", "edges": list(THETAO_EDGES)},
             "by": ["class"]},
            {"name": "c", "type": "face_transports", "grid": "cg", "faces": ["north"]},
            {"name": "x", "type": "crossings", "by": ["line", "direction"],
             "lines": {"inline": copy.deepcopy(X_LINES)}, "first_of_set": True,
             "per_particle": True, "weighted": True},
            {"name": "y", "type": "crossings", "by": ["line"],
             "lines": {"inline": copy.deepcopy(Y_LINES)}, "first_of_set": True},
        ],
    }
    if groups is not None:
        sec["groups"] = dict(groups)
    if job is not None:
        sec["job"] = int(job)
    return sec


def _make_case(tmp: Path, *, n_steps: int = N_STEPS, n_time: Optional[int] = None,
               diffusion: bool = True, beaching: bool = True,
               job: Optional[int] = None, seeds: Sequence[tuple] = SEEDS,
               n_pulses: int = 1, pulse_interval: float = 0.0,
               num_runs: int = 1, run_interval: int = 0) -> Path:
    """Write the configured 3-D FESOM2 case (mesh, forcing, seeds, YAML) under ``tmp``."""
    from kelp.core.config import (AppConfig, BeachingConfig, DataConfig, DiffusionConfig,
                                  MeshConfig, ModeConfig, NumericsConfig, TimeConfig)
    from kelp.statistics.config import parse_statistics
    from tests._fesom2_synth import write_meshdiag

    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    if n_time is None:
        n_time = int(n_steps) + 4 + max(int(num_runs) - 1, 0) * int(run_interval)
    n_time = int(n_time)

    case = synth.case_3d(n_time=n_time, eta=_eta_series(n_time), depth=_strip_depth,
                         scalars=True)
    mesh = case.mesh
    mesh_path = write_meshdiag(
        tmp / "fesom.mesh.diag.nc", "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes, dtype=np.int32) + 1),
        zbar=-np.asarray(mesh.sigma, dtype=np.float64),
        zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64),
        # 90 m deep up to the strip: particles below 1 m pass over it
        zbar_e_bottom=np.asarray(mesh.depth, dtype=np.float64)[mesh.elem_nodes].max(axis=1),
    )
    times = np.arange(n_time, dtype=np.float64) * synth.FILE_DT
    t_hr = np.arange(n_time, dtype=np.float64)
    # Eastward mean drift ~0.12 m/s with a 16-hour oscillation in all three
    # components (w > 0 is upward: particles sink in the first half period).
    u_t = (0.12 + 0.04 * np.cos(2.0 * np.pi * t_hr / 16.0))[:, None, None]
    v_t = (0.04 * np.sin(2.0 * np.pi * t_hr / 16.0))[:, None, None]
    w_t = (-1.8e-3 * np.sin(2.0 * np.pi * t_hr / 16.0))[:, None, None]
    ds = case.ds.copy(deep=True)
    ds["unod"][:] = np.broadcast_to(u_t, ds["unod"].shape)
    ds["vnod"][:] = np.broadcast_to(v_t, ds["vnod"].shape)
    ds["w"][:] = np.broadcast_to(w_t, ds["w"].shape)
    ds = ds.assign_coords(
        time=("time", times, {"units": "seconds since 2001-01-31 00:00:00",
                              "calendar": "proleptic_gregorian"}))
    nc = tmp / "vel.nc"
    ds.to_netcdf(nc)
    case.ds.close()
    seed_file = _write_seeds(tmp / "seeds_5col.dat", seeds)

    diff_cfg = (DiffusionConfig(enabled=True, scheme="uniform", kh_zonal=500.0,
                                kh_meridional=500.0, seed=7)
                if diffusion else DiffusionConfig(enabled=False))
    beach_cfg = (BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
                                resuspension="auto", min_wet_steps=1)
                 if beaching else BeachingConfig(enabled=False))
    sec = _section(job=job)
    parsed = parse_statistics(sec, tmp)
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, time_dir=1.0,
                        var_u="unod", var_v="vnod", var_w="w", var_eta="ssh",
                        track_failure_reason=True),
        numerics=NumericsConfig(dt=3600.0, integrator="rk2", uv_interp="barycentric",
                                w_interp="barycentric", temporal_interp=True,
                                diffusion=diff_cfg, beaching=beach_cfg),
        mesh=MeshConfig(type="fesom2", meshpath=str(mesh_path)),
        data=DataConfig(ncinput=str(nc), inicloud=str(seed_file),
                        output_path=str(tmp / "out.zarr"), time_averaging="instant"),
        time=TimeConfig(start_date=synth.T0, n_steps=int(n_steps), on_exhausted="stop",
                        n_pulses=int(n_pulses), pulse_interval=float(pulse_interval),
                        num_runs=int(num_runs), run_interval=int(run_interval)),
        statistics=parsed,
    )
    doc: Dict[str, Any] = {}
    for name in ("mode", "numerics", "mesh", "data", "time"):
        obj = getattr(cfg, name)
        default = type(obj)()
        doc[name] = {f.name: synth._yaml_value(getattr(obj, f.name))
                     for f in dataclasses.fields(obj)
                     if getattr(obj, f.name) != getattr(default, f.name)}
    doc["time"].pop("start_time_idx", None)
    doc["time"]["start_date"] = synth.T0
    doc["time"]["on_exhausted"] = "stop"
    doc["mode"]["time_dir"] = 1.0
    doc["numerics"]["dt"] = 3600.0
    doc["statistics"] = sec
    yaml_path = tmp / "config.yaml"
    yaml_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return yaml_path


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
        **({} if inicloud is None else {"inicloud": str(inicloud)}))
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
                     include_dense: bool = True) -> Dict[str, Any]:
    """Content manifest built from :func:`tests._gen_statistics_golden.manifest_of`,
    restricted to the latest complete generation's dense arrays (and
    coordinates), end-of-store tables and any canonical event rows.

    When ``particle_map(job, particle)`` is given (comparing a jobs-merged
    store against one combined run), per-row ``job`` and ``last_covered_step``
    columns are verified and stripped after remapping ``particle`` and sorting
    tables into canonical particle order.
    """
    from kelp.statistics.store import complete_generations, read_generation, read_record

    store = Path(store_path)
    full = golden.manifest_of(store)
    gen_n = complete_generations(str(store))[-1]
    rec = read_record(str(store), gen_n)
    prefix = f"gen_{gen_n:06d}/"

    out: Dict[str, Any] = {}
    if include_dense:
        dense_prefix = prefix + "dense/"
        for key, val in full.items():
            if key.startswith(dense_prefix) and "sha256" in val:
                out[key[len(prefix):]] = val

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
                    arr = np.take(arr, order, axis=dims.index(row_dim))
                out[f"tables/{group}/{name}"] = {
                    "dtype": arr.dtype.str if arr.dtype.kind not in "OUST" else "str",
                    "shape": list(arr.shape),
                    "dims": [str(d) for d in dims],
                    "attrs": {},
                    "sha256": golden._array_sha256(arr),
                }

    for sid, info in sorted(rec.get("streams", {}).items()):
        rows = _canonical_rows(store, gen_n, sid, info)
        for col, arr in sorted(rows.items()):
            out[f"rows/{sid}/{col}"] = {
                "dtype": arr.dtype.str if arr.dtype.kind not in "OUST" else "str",
                "shape": list(arr.shape),
                "sha256": golden._array_sha256(arr),
            }
    return {k: out[k] for k in sorted(out)}


def assert_content_equal(got_store: Path, want_store: Path, *,
                         particle_map: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
                         include_dense: bool = True, label: str = "") -> None:
    """Assert two stores have identical content manifests, naming the first differing entry."""
    got = content_manifest(got_store, particle_map=particle_map, include_dense=include_dense)
    want = content_manifest(want_store, include_dense=include_dense)
    assert sorted(got) == sorted(want), f"{label}: keys differ: {set(got) ^ set(want)}"
    for key in want:
        assert got[key] == want[key], f"{label}: differs at {key}: {got[key]} != {want[key]}"


def _assert_active_case(store: Path) -> None:
    """The configured case exercises every item: faces of each family, a
    crossing outside the scalar bins, first hits and particles without one,
    and every fate of the end record."""
    from kelp.statistics.store import complete_generations, read_generation

    gen = read_generation(str(store), complete_generations(str(store))[-1])
    assert gen["root_attrs"]["kelp_statistics_format"] == 2
    d = gen["dense"]
    for fam in ("east", "north", "down"):
        assert np.abs(d["a"][fam][0]).sum() > 0, f"a.{fam} empty"
        assert np.abs(d["a"][f"{fam}_weight"][0]).sum() > 0, f"a.{fam}_weight empty"
    assert np.abs(d["b"]["east"][0]).sum() > 0 and int(d["b"]["outside"][0].sum()) > 0
    assert np.abs(d["c"]["north"][0]).sum() > 0 and "east" not in d["c"]
    for name in ("x", "y"):
        hit = gen["tables"][name]["first_hit_g"][0]
        assert (hit >= 0).any() and (hit == -1).any(), name
        assert int(d[name]["first_hit"][0].sum()) == int((hit >= 0).sum()), name
    assert set(gen["tables"]["_set"]["end_status"][0].tolist()) == {0, 1, 2}


def _first_hit_g(store: Path, item: str) -> np.ndarray:
    from kelp.statistics.store import read_generation
    return np.asarray(read_generation(str(store))["tables"][item]["first_hit_g"][0])


# ---------------------------------------------------------------------------
# 1. Shards (2 and 3)
# ---------------------------------------------------------------------------

def test_two_and_three_shards_equal_the_single_run(tmp_path):
    cfg = _load(_make_case(tmp_path / "base"))
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.zarr"))
    _assert_active_case(whole)

    seeds = Path(cfg.data.inicloud)
    for k, order in ((2, [1, 0]), (3, [2, 0, 1])):
        files = _split(seeds, k, tmp_path / f"sh{k}")
        stores = [_run_cfg(_variant(cfg, tmp_path / f"s{k}_{i}.zarr", inicloud=f))
                  for i, f in enumerate(files)]
        merged = _merge([stores[i] for i in order], tmp_path / f"m{k}.zarr", "shards")
        assert_content_equal(merged, whole, label=f"{k} shards")


# ---------------------------------------------------------------------------
# 2. Legs: the cut after some particles had their first hit and before others
# ---------------------------------------------------------------------------

def test_two_legs_equal_the_single_run(tmp_path):
    cfg = _load(_make_case(tmp_path / "base"))
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.zarr"))
    _assert_active_case(whole)

    out = chain.run_legs(cfg, tmp_path / "two_legs", every=N_STEPS, cuts=[LEG_CUT])
    stores = [Path(s) for s in out["stores"]]
    assert len(stores) == 2
    for item in ("x", "y"):
        leg1, leg2, uncut = (_first_hit_g(s, item) for s in (stores[0], stores[1], whole))
        assert ((leg1 >= 0) & (leg1 < LEG_CUT)).any(), f"{item}: no first hit before the cut"
        later = (leg1 == -1) & (uncut >= LEG_CUT)
        assert later.any(), f"{item}: no first hit after the cut"
        np.testing.assert_array_equal(leg2, uncut, err_msg=item)

    merged = _merge([stores[1], stores[0]], tmp_path / "merged_legs.zarr", "legs")
    assert_content_equal(merged, whole, label="two legs")


# ---------------------------------------------------------------------------
# 3. Kill points: the killed generation holds first hits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("point", ["rows", "snapshot", "tables", "record", "restart"])
def test_kill_points(point, tmp_path):
    from kelp.statistics.store import complete_generations, read_generation, read_record

    cfg = _load(_make_case(tmp_path / "base"))
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.zarr"))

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

    # The generation resumed from holds first hits, and particles whose hit
    # comes after the resume.
    before = read_generation(str(killed), used[-1])
    uncut = {item: _first_hit_g(whole, item) for item in ("x", "y")}
    for item in ("x", "y"):
        hit = np.asarray(before["tables"][item]["first_hit_g"][0])
        assert ((hit >= 0) & (hit <= 11)).any(), f"{item}: no first hit in the resumed generation"
        assert ((hit == -1) & (uncut[item] > 11)).any(), f"{item}: no first hit after the resume"

    merged = _merge([Path(s) for s in out["stores"]], tmp_path / "merged.zarr", "legs")
    assert_content_equal(merged, whole, label=f"kill {point}")


# ---------------------------------------------------------------------------
# 4. Two pulsed jobs merged to the combined run
# ---------------------------------------------------------------------------

#: Twelve seeds of the jobs test (rows of :data:`SEEDS`; the last one is never released).
JOB_SEEDS = [SEEDS[i] for i in (0, 1, 2, 3, 4, 5, 6, 9, 10, 13, 16, 17)]


def test_two_pulsed_jobs_merge_to_the_combined_run(tmp_path):
    import xarray as xr
    from kelp.statistics.read import open_statistics
    from kelp.statistics.store import complete_generations, read_generation

    # Deterministic trajectories (no diffusion) so that job 1 is pulses 2..3
    # of the 4-pulse combined run bit for bit.
    P = len(JOB_SEEDS)
    rebase = 24
    n_total = 60                         # three daily windows; job 1 covers the last two
    cfg_yaml = _make_case(tmp_path / "base", n_steps=n_total, n_time=n_total + 4,
                          diffusion=False, beaching=True, seeds=JOB_SEEDS,
                          n_pulses=2, pulse_interval=12 * 3600.0)
    base = _load(cfg_yaml)
    base = dataclasses.replace(
        base, time=dataclasses.replace(base.time, start_date=None, start_time_idx=0))
    j0 = _run_cfg(_variant(base, tmp_path / "j0.zarr", job=0))
    j1 = _run_cfg(_variant(base, tmp_path / "j1.zarr", job=1, start_time_idx=rebase,
                           n_steps=n_total - rebase))
    combined = _run_cfg(_variant(base, tmp_path / "comb.zarr", n_pulses=4))
    merged = _merge([j1, j0], tmp_path / "merged_jobs.zarr", "jobs")

    gen = read_generation(str(merged), complete_generations(str(merged))[-1])
    # first_hit_g rebased where it holds a step, -1 kept: with the summary (x,
    # whose first_g / last_g keep the count > 0 rule) and without it (y).
    for item in ("x", "y"):
        tab = gen["tables"][item]
        assert tab["first_hit_g"][1] == ("particle",)
        j1_rows = tab["job"][0] == 1
        vals = tab["first_hit_g"][0][j1_rows]
        assert np.any(vals == -1), f"{item}: expected -1 in job 1"
        assert np.any(vals >= rebase), f"{item}: expected a rebased step in job 1"
        assert not np.any((vals >= 0) & (vals < rebase)), f"{item}: first_hit_g not rebased"
        assert np.all(tab["last_covered_step"][0] == n_total - 1), item
    x = gen["tables"]["x"]
    j1_rows = x["job"][0] == 1
    cnt = x["count"][0][j1_rows]
    for col in ("first_g", "last_g"):
        v = x[col][0][j1_rows]
        assert np.all(v[cnt > 0] >= rebase), col
        assert np.any(cnt == 0), "expected particle-line pairs without a crossing in job 1"

    # Every table equals the combined run's after remapping (job, particle).
    assert_content_equal(merged, combined,
                         particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p),
                         include_dense=False, label="two pulsed jobs tables")

    # Dense arrays: faces added on the union of windows.
    r_m, r_0, r_1, r_c = (open_statistics(str(s)) for s in (merged, j0, j1, combined))
    assert r_0.items["a"].sizes["window"] == 3 and r_1.items["a"].sizes["window"] == 2
    for arr in ("east", "north", "down", "east_weight", "north_weight", "down_weight"):
        m = r_m.items["a"][arr].sum("cohort")
        p0, p1 = xr.align(r_0.items["a"][arr].sum("cohort"), r_1.items["a"][arr].sum("cohort"),
                          join="outer", fill_value=0)
        np.testing.assert_array_equal(m.values, (p0 + p1).values, err_msg=f"a.{arr} union")
        np.testing.assert_array_equal(m["window"].values, p0["window"].values)
        np.testing.assert_array_equal(m.values, r_c.items["a"][arr].sum("cohort").values,
                                      err_msg=f"a.{arr} vs combined")
    assert int(np.abs(r_1.items["a"]["east"]).sum()) > 0
    for arr in ("east", "north"):
        np.testing.assert_array_equal(r_m.items["b"][arr].sum("class").values,
                                      r_c.items["b"][arr].sum("class").values,
                                      err_msg=f"b.{arr}")
    for item in ("a", "b", "c"):
        np.testing.assert_array_equal(r_m.items[item]["outside"].values,
                                      r_c.items[item]["outside"].values, err_msg=item)
    np.testing.assert_array_equal(r_m.items["c"]["north"].values, r_c.items["c"]["north"].values)
    for item, arrs in (("x", ("count", "first_hit", "first_hit_outside", "first_hit_weight")),
                       ("y", ("count", "first_hit", "first_hit_outside"))):
        for arr in arrs:
            np.testing.assert_array_equal(r_m.items[item][arr].values,
                                          r_c.items[item][arr].values, err_msg=f"{item}.{arr}")
    assert int(r_1.items["x"]["first_hit"].sum()) > 0


# ---------------------------------------------------------------------------
# 5. legs -> shards -> jobs composition
# ---------------------------------------------------------------------------

def test_legs_then_shards_then_jobs_compose(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=46)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    files = _split(Path(base_doc["data"]["inicloud"]), 2, tmp_path / "sh")

    uncut_jobs, composed_jobs = [], []
    for job, start in ((0, "2001-01-31T00:00"), (1, "2001-01-31T09:00")):
        st = dict(base_doc["statistics"], job=job)
        yj = _yaml_variant(cfg_yaml, f"j{job}.yaml", statistics=st,
                           time={"start_date": start},
                           data={"output_path": str(tmp_path / f"j{job}.zarr")})
        uncut_jobs.append(_run_cfg(_load(yj)))
        shard_merged = []
        for s_idx, sf in enumerate(files):
            ys = _yaml_variant(cfg_yaml, f"j{job}_s{s_idx}.yaml", statistics=st,
                               time={"start_date": start}, data={"inicloud": str(sf)})
            out = chain.run_legs(_load(ys), tmp_path / f"w_{job}_{s_idx}",
                                 every=N_STEPS, cuts=[LEG_CUT])
            assert len(out["stores"]) == 2
            shard_merged.append(_merge([Path(p) for p in out["stores"]],
                                       tmp_path / f"leg_{job}_{s_idx}.zarr", "legs"))
        composed_jobs.append(_merge(shard_merged, tmp_path / f"sh_{job}.zarr", "shards"))

    final = _merge(composed_jobs, tmp_path / "composed.zarr", "jobs")
    ref = _merge(uncut_jobs, tmp_path / "ref_jobs.zarr", "jobs")
    assert_content_equal(final, ref, label="legs -> shards -> jobs")


# ---------------------------------------------------------------------------
# 6. Multi-realization: one store per realization
# ---------------------------------------------------------------------------

def test_two_realizations_keep_their_stores(tmp_path):
    from kelp.core.release import build_release_state, read_seed_weights, read_seeds_with_release
    from kelp.readers import _open_run_dataset, extract_time_info, get_reader
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.store import read_generation
    from kelp.tracking import run_single_realization

    cfg = _load(_make_case(tmp_path / "base", n_steps=26, n_time=34, num_runs=2,
                           run_interval=4))
    _run_cfg(_variant(cfg, tmp_path / "multi.zarr"))
    r0_store = tmp_path / "multi_r0_stats.zarr"
    r1_store = tmp_path / "multi_r1_stats.zarr"
    assert r0_store.is_dir() and r1_store.is_dir()

    alone0_store = _run_cfg(_variant(cfg, tmp_path / "alone0.zarr", num_runs=1))
    assert_content_equal(r0_store, alone0_store, label="realization 0")

    g1 = read_generation(str(r1_store))
    assert g1["root_attrs"]["realization"] == 1
    assert np.abs(g1["dense"]["a"]["east"][0]).sum() > 0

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
        if cfg.mode.track_failure_reason:
            init = init.replace(failure_reason=np.zeros(init.n_particles, dtype=np.int8))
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
# 7. The trajectory file equals the run without statistics
# ---------------------------------------------------------------------------

def _assert_trajectories_bitwise_equal(path_a: Path, path_b: Path, label: str) -> None:
    import xarray as xr

    kw_a = {"engine": "zarr", "consolidated": False} if path_a.suffix == ".zarr" else {}
    kw_b = {"engine": "zarr", "consolidated": False} if path_b.suffix == ".zarr" else {}
    with xr.open_dataset(path_a, decode_times=False, **kw_a) as ds_a, \
            xr.open_dataset(path_b, decode_times=False, **kw_b) as ds_b:
        assert "thetao" not in ds_a.data_vars
        assert sorted(ds_a.data_vars) == sorted(ds_b.data_vars)
        assert sorted(ds_a.coords) == sorted(ds_b.coords)
        for name in ds_b.variables:
            assert_bitwise(np.asarray(ds_a[name].values), np.asarray(ds_b[name].values),
                           f"{label}.{name}")


def test_trajectory_file_equals_the_run_without_statistics(tmp_path):
    with_cfg = _load(_make_case(tmp_path / "base", n_steps=20, n_time=24))
    assert "thetao" not in (with_cfg.mode.sample_vars or [])
    with_out = tmp_path / "with_stats.zarr"
    without_out = tmp_path / "without_stats.zarr"
    with_cfg = _variant(with_cfg, with_out)
    without_cfg = dataclasses.replace(_variant(with_cfg, without_out), statistics=None)
    _run_cfg(with_cfg)
    _run_cfg(without_cfg)
    _assert_trajectories_bitwise_equal(with_out, without_out, "with_vs_without")


# ---------------------------------------------------------------------------
# 8. Thread independence (1 vs 8) and output_freq=24
# ---------------------------------------------------------------------------

def test_same_store_at_1_and_8_threads_and_at_output_freq_24(tmp_path):
    cfg = _load(_make_case(tmp_path / "base"))
    freq24 = _run_cfg(_variant(cfg, tmp_path / "f24.zarr", output_freq=24))
    try:
        import numba
    except ImportError:
        freq1 = _run_cfg(_variant(cfg, tmp_path / "f1.zarr", output_freq=1))
        assert_content_equal(freq24, freq1, label="output_freq 24 vs 1")
        return

    before = numba.get_num_threads()
    many = min(8, numba.config.NUMBA_NUM_THREADS)
    try:
        numba.set_num_threads(1)
        t1 = _run_cfg(_variant(cfg, tmp_path / "t1.zarr", output_freq=1))
        numba.set_num_threads(many)
        t8 = _run_cfg(_variant(cfg, tmp_path / "t8.zarr", output_freq=1))
    finally:
        numba.set_num_threads(before)
    assert_content_equal(t8, t1, label=f"{many} threads vs 1")
    assert_content_equal(freq24, t1, label="output_freq 24 vs 1")


# ---------------------------------------------------------------------------
# 9. The merge tool in a fresh process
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
    cfg_yaml = _make_case(tmp_path / "base", n_steps=N_STEPS, n_time=46)
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))
    cfg = _load(cfg_yaml)

    if kind == "shards":
        files = _split(Path(cfg.data.inicloud), 2, tmp_path / "sh")
        inputs = [_run_cfg(_variant(cfg, tmp_path / f"s{i}.zarr", inicloud=f))
                  for i, f in enumerate(files)]
    elif kind == "legs":
        out = chain.run_legs(cfg, tmp_path / "legs", every=N_STEPS, cuts=[LEG_CUT])
        inputs = [Path(p) for p in out["stores"]]
    else:
        y0 = _yaml_variant(cfg_yaml, "j0.yaml", statistics=dict(base_doc["statistics"], job=0),
                           time={"start_date": "2001-01-31T00:00"},
                           data={"output_path": str(tmp_path / "j0.zarr")})
        y1 = _yaml_variant(cfg_yaml, "j1.yaml", statistics=dict(base_doc["statistics"], job=1),
                           time={"start_date": "2001-01-31T09:00"},
                           data={"output_path": str(tmp_path / "j1.zarr")})
        inputs = [_run_cfg(_load(y0)), _run_cfg(_load(y1))]

    inproc = _merge(inputs, tmp_path / "inproc.zarr", kind)
    cli_out = tmp_path / "cli.zarr"
    tool = str(REPO / "utils" / "concat_statistics.py")
    cmd = [sys.executable, tool, "--kind", kind, str(cli_out), *(str(p) for p in inputs)]
    res = subprocess.run(cmd, env=_fresh_env(), capture_output=True, text=True)
    assert res.returncode == 0, f"concat_statistics failed ({res.returncode}):\n{res.stderr}"
    assert golden.manifest_of(cli_out) == golden.manifest_of(inproc)

    # A fresh process that merges or reads knows the item types without a
    # run: the merger's own imports register them, and the reader decodes
    # the weight twins of the merged store.
    code = (
        "import sys\n"
        "import kelp.statistics.merge\n"
        "from kelp.statistics.base import ITEM_TYPES\n"
        "assert 'kelp.tracking' not in sys.modules\n"
        "assert {'face_transports', 'crossings'} <= set(ITEM_TYPES), sorted(ITEM_TYPES)\n"
        "from kelp.statistics import open_statistics\n"
        f"res = open_statistics({str(cli_out)!r})\n"
        "a = res.items['a']\n"
        "assert a['east_weight'].dtype.kind == 'f' and a['east'].dtype.kind == 'i'\n"
        "assert res.items['c']['north'].dims == ('lat_edge', 'lon')\n"
        "assert 'lon_edge' in res.items['c'].coords\n"
        "assert res.table('y')['first_hit_g'].dims == ('particle',)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_fresh_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, f"fresh process merge registry / read failed:\n{res.stderr}"


# ---------------------------------------------------------------------------
# 10. The second pass by group sums to the first pass
# ---------------------------------------------------------------------------

def test_second_pass_by_group_sums_to_the_first_pass(tmp_path):
    from kelp.statistics.analysis import write_groups
    from kelp.statistics.read import open_statistics
    from kelp.tracking import run_tracking

    cfg_yaml = _make_case(tmp_path / "base")
    pass1_out = tmp_path / "pass1.zarr"
    pass1_store = _run_cfg(_load(_yaml_variant(cfg_yaml, "pass1.yaml",
                                               data={"output_path": str(pass1_out)})))
    res1 = open_statistics(str(pass1_store))
    end_status = np.asarray(res1.table("_set")["end_status"].values, dtype=np.int32)
    assert sorted(set(end_status.tolist())) == [0, 1, 2]
    groups_path = tmp_path / "fate_groups.nc"
    write_groups(groups_path, res1, end_status)

    # Pass 2 keeps the seed file, the pulses and the weights of pass 1 (the
    # groups file carries the release fingerprint of pass 1).
    sec2 = _section(by_group=True, groups={"file": str(groups_path), "var": "group"})
    pass2_out = tmp_path / "pass2.zarr"
    y2 = _yaml_variant(cfg_yaml, "pass2.yaml", statistics=sec2,
                       data={"output_path": str(pass2_out)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(_load(y2))
    group_warns = [w for w in caught
                   if issubclass(w.category, RuntimeWarning) and "group" in str(w.message).lower()]
    assert not group_warns, [str(w.message) for w in group_warns]
    _assert_trajectories_bitwise_equal(pass2_out, pass1_out, "pass2_vs_pass1")

    res2 = open_statistics(str(pass2_out.with_name(f"{pass2_out.stem}_stats.zarr")))
    a1, a2 = res1.items["a"], res2.items["a"]
    assert a2["east"].dims[:3] == ("window", "cohort", "group")
    assert a2["group"].values.tolist() == [0, 1, 2]
    for arr in ("east", "north", "down"):
        assert a2[arr].dtype == np.int64
        np.testing.assert_array_equal(a2[arr].sum("group").values, a1[arr].values, err_msg=arr)
        assert (np.abs(a2[arr]).sum(dim=[d for d in a2[arr].dims if d != "group"]) > 0).sum() >= 2
    for arr in ("east_weight", "north_weight", "down_weight"):
        np.testing.assert_array_equal(a2[arr].sum("group").values, a1[arr].values, err_msg=arr)
    np.testing.assert_array_equal(a2["outside"].values, a1["outside"].values)
    for item in ("b", "c", "x", "y"):
        assert_bitwise(np.asarray(res2.items[item]["outside"].values),
                       np.asarray(res1.items[item]["outside"].values), f"{item}.outside")


# ---------------------------------------------------------------------------
# 11. A run seeded by transport carries the section transport
# ---------------------------------------------------------------------------

#: The eastward velocity of the 2-D case (m/s), the layer thickness of the
#: seeding job (m) and the section: a meridian at 4.45 E from 4.2 N to 5.8 N,
#: drawn northward so that its + side (the left of the vertex order) is the
#: west: the eastward flow has a negative transport toward the + side, so a
#: seed weight that carried that sign would turn every face sum negative.
U_EAST = 0.3
THICKNESS = 10.0
SECTION = [{"name": "gate", "coords": [[4.45, 4.2], [4.45, 5.8]]}]


def _seed_tool():
    spec = importlib.util.spec_from_file_location("seed_by_transport_tool",
                                                  REPO / "utils" / "seed_by_transport.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod              # the module's dataclass looks itself up there
    spec.loader.exec_module(mod)
    return mod


def test_seeded_by_transport_run_carries_the_section_transport(tmp_path, capsys):
    from kelp.core.geometry import METERS_PER_DEG_LAT
    from kelp.core.release import read_seed_weights
    from kelp.statistics.analysis import face_divergence
    from kelp.statistics.read import open_statistics

    quantum = 0.5
    stats = {
        "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [4.0, 6.0, 0.25]}}},
        "weights": {"quantum": quantum, "units": "m3 s-1"},
        "items": [
            {"name": "f", "type": "face_transports", "grid": "g", "weighted": True},
            {"name": "x", "type": "crossings", "by": ["line", "direction"],
             "lines": {"inline": [{"name": "far", "coords": [[4.6, 4.0], [4.6, 6.0]]}]},
             "first_of_set": True, "weighted": True},
        ],
    }
    run_yaml = synth.case_2d_yaml(tmp_path, statistics=stats, n_steps=20, n_particles=4)
    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump({
        "config": str(run_yaml), "section": {"inline": SECTION}, "max_piece_km": 50.0,
        "thickness": THICKNESS, "release_sec": [0.0], "max_transport": 1.0e4,
        "output": "transport_seeds.dat"}, sort_keys=False))
    assert _seed_tool().main([str(job)]) == 0
    printed = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("release_sec ")]
    assert len(printed) == 1
    weight_sum = float(printed[0].split("sum of weights ")[1].split()[0])
    net = float(printed[0].split("+ side ")[1].split()[0])

    seeds = tmp_path / "transport_seeds.dat"
    w = read_seed_weights(str(seeds))
    n_rows = w.size
    assert n_rows > 4 and (w > 0).all()
    # The Eulerian transport of the section toward the east: u times the
    # section's length times the layer thickness; toward its + side (the
    # west) the tool prints its negative, and the weights are magnitudes.
    eulerian = U_EAST * (5.8 - 4.2) * METERS_PER_DEG_LAT * THICKNESS
    assert net == pytest.approx(-eulerian, rel=1e-12)
    assert weight_sum == pytest.approx(eulerian, rel=1e-12)

    from kelp.core.config import load_config
    cfg = load_config(str(run_yaml))
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(
        cfg.data, inicloud=str(seeds), output_path=str(tmp_path / "run.zarr")))
    res = open_statistics(str(_run_cfg(cfg)))
    tol = quantum * n_rows

    east = res.items["f"]["east_weight"]
    at_edge = float(east.sel(lon_edge=4.5).sum())
    assert at_edge == pytest.approx(eulerian, abs=tol)
    assert float(np.abs(east).sum()) == pytest.approx(at_edge, abs=1e-9)   # one edge crossed
    assert int(res.items["f"]["east"].sel(lon_edge=4.5).sum()) == n_rows
    assert float(np.abs(res.items["f"]["north_weight"]).sum()) == 0.0

    hit = res.items["x"]["first_hit_weight"].sel(line="far")
    assert float(hit.isel(direction=1)) == pytest.approx(eulerian, abs=tol)  # from + to -
    assert float(hit.isel(direction=0)) == 0.0
    assert int(res.items["x"]["first_hit"].sum()) == n_rows
    assert float(res.items["x"]["first_hit_outside_weight"]) == 0.0

    div = face_divergence(res, "f")
    assert div.attrs.get("units") == "m3 s-1" and float(np.abs(div["outside"]).sum()) == 0.0
