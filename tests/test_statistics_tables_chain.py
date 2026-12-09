"""Integration tests for shards, legs, jobs, kills, multi-realization runs and
two-pass fate splitting with hash classes, trajectory subsampling, the end
record, ``budget``, ``along_path``, ``snapshots`` with ``per_particle`` and
``seed_grid``.

One configured 3-D case (a FESOM2 node-velocity dataset on disk built from
:func:`tests._stats_synth.case_3d` with ``scalars=True``, RK2, uniform-Kh
diffusion, depth beaching on a shallow strip with auto resuspension, delayed
and never-reached releases, daily calendar windows, cohorts by
``release_time``, named label boxes and a static scalar field) combines:

- ``classes: {count: 4, seed: 11}``;
- ``end_record: true``;
- ``seed_grid: {shape: [3, 6]}`` (18 seeds);
- ``trajectories: {sample: 0.5, seed: 3}``;
- ``cnt`` (``counts``) by ``[label, class]``;
- ``bgt`` (``budget``) by ``[window, cohort, class]``;
- ``path`` (``along_path``) with ``path_length: true``,
  ``extrema: [z, thetao, f]``, ``exposure`` on ``sectors`` with decays
  ``[0.0, 0.5]`` and ``surface_contact: {mld: thetao}``;
- ``at_age`` (``snapshots``) with ``per_particle: true``.

Store comparisons use :func:`tests._gen_statistics_golden.manifest_of`,
restricted to the latest complete generation's dense arrays (and coordinates),
end-of-store tables (float columns bit for bit) and any canonical event rows.
"""
from __future__ import annotations

import copy
import dataclasses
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

#: Lon-lat grid for the static scalar field ``f`` (8 x 8 cells on [4, 6] x [4, 6]).
FIELD_LON = [4.0, 6.0, 0.25]
FIELD_LAT = [4.0, 6.0, 0.25]

#: Eighteen 3-D seeds (divisible by 2 and 3; lattice 3 x 6):
#: ``(lon, lat, z_m, release_sec)``.
#:
#: - Rows 0..5: shallow/mid interior particles (z = 4..12 m) crossing west -> east
#:   and oscillating vertically across ``z = thetao`` (~10 m), holding an open
#:   contact episode across ``LEG_CUT`` and checkpoint step 11.
#: - Rows 6..8: deep interior particles (z = 42..58 m) staying ALIVE and never
#:   contacting the mixed layer (``first_contact_n == -1``, ``last_contact_n == -1``).
#: - Rows 9..12: shallow particles approaching the ``lon == 5.5`` shallow strip
#:   (depth 1 m) where oscillating ``ssh`` causes beaching before ``LEG_CUT``,
#:   resuspension after ``LEG_CUT``, and a second beaching before ``N_STEPS``.
#: - Rows 13..15: particles near the eastern edge that leave the mesh (OUTSIDE).
#: - Row 16: delayed release on day 2 (step 24 -> second daily cohort, ``not_released``
#:   on day 1).
#: - Row 17: release step 100 (beyond the run -> never released, keeps all sentinel
#:   values ``-1`` / ``NaN`` / ``0``).
SEEDS: List[Tuple[float, float, float, int]] = [
    (4.35, 4.45, 5.0, 0),
    (4.55, 4.85, 6.5, 0),
    (4.75, 5.25, 8.0, 7200),
    (4.85, 4.65, 9.0, 0),
    (4.92, 5.10, 10.5, 14400),
    (5.05, 5.45, 7.0, 0),
    (4.45, 5.35, 42.0, 0),
    (4.70, 4.55, 50.0, 7200),
    (5.10, 5.55, 58.0, 0),
    (5.40, 4.75, 0.4, 0),
    (5.43, 5.00, 0.5, 0),
    (5.46, 5.25, 0.3, 0),
    (5.48, 4.90, 0.6, 7200),
    (5.96, 4.35, 14.0, 0),
    (5.97, 5.15, 18.0, 0),
    (5.98, 5.65, 22.0, 7200),
    (4.60, 4.95, 7.5, 86400),
    (4.50, 5.00, 12.0, 100 * 3600),
]

#: Run length: 30 hours crosses midnight from 2001-01-31 into 2001-02-01.
#: ``30 % 16 == 14`` lies inside the dry interval of ``eta`` so shallow-strip
#: particles stand BEACHED at the final step end.
N_STEPS = 30
#: Leg cut at step 12 (``12 % 16 == 12``: inside the dry interval so strip
#: particles are beached before resuspending at steps 15..17, and inside an
#: open contact episode for the oscillating shallow interior particles).
LEG_CUT = 12


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _eta_series(n_time: int) -> np.ndarray:
    """Periodic 16-hour sea-surface height (m) driving beaching and resuspension
    on the 1 m shallow strip (``depth_min = 0.3`` m).

    Dry interval (``eta = -0.85`` m -> ``depth + eta = 0.15 < 0.3``) at
    ``t % 16 in {9, 10, 11, 12, 13, 14}`` covers checkpoint step 11,
    ``LEG_CUT = 12``, ``N_STEPS = 30`` and ``60`` (jobs merge end); wet interval
    (``eta = +0.20`` m) in between drives auto resuspension.
    """
    t = np.arange(int(n_time), dtype=np.int64) % 16
    return np.where((t >= 9) & (t <= 14), -0.85, 0.20).astype(np.float64)


def _strip_depth(lon, lat) -> np.ndarray:
    """90 m everywhere except a 1 m shallow strip along ``lon == 5.5``."""
    lon_a, lat_a = np.asarray(lon), np.asarray(lat)
    d = np.full(lon_a.shape, 90.0, dtype=np.float64)
    d[(lon_a == 5.5) & (lat_a >= 4.5) & (lat_a <= 5.5)] = 1.0
    return d


def _write_field_file(path: Path) -> Path:
    """Write static single-entry scalar field ``F(lat, lon) = lat + 0.3 * sin(2 * lon)``."""
    import xarray as xr

    lon_c = np.arange(FIELD_LON[0], FIELD_LON[1], FIELD_LON[2], dtype=np.float64) + 0.5 * FIELD_LON[2]
    lat_c = np.arange(FIELD_LAT[0], FIELD_LAT[1], FIELD_LAT[2], dtype=np.float64) + 0.5 * FIELD_LAT[2]
    lon2d, lat2d = np.meshgrid(lon_c, lat_c)
    fvals = (lat2d + 0.3 * np.sin(2.0 * lon2d)).astype(np.float64)
    ds = xr.Dataset(
        {"F": (("lat", "lon"), fvals, {"units": "m"})},
        coords={"lat": ("lat", lat_c), "lon": ("lon", lon_c)},
    )
    ds.to_netcdf(path)
    return path


def _write_seeds(path: Path, rows: Sequence[Tuple[float, float, float, int]] = SEEDS) -> Path:
    path.write_text(
        "".join(f"{lon:.6f} {lat:.6f} {z:.6f} {int(rel)}\n" for lon, lat, z, rel in rows),
        encoding="utf-8",
    )
    return path


def _section(field_file: Path, *, job: Optional[int] = None,
             trajectories: Any = None,
             seed_grid: Optional[Sequence[int]] = (3, 6),
             classes: Any = "default",
             end_record: Optional[bool] = True,
             include_regions: bool = False,
             headroom: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """The configured statistics section shared by the integration tests."""
    items: List[Dict[str, Any]] = [
        {
            "name": "cnt",
            "type": "counts",
            "labels": "sectors",
            "by": ["label", "class"] if classes is not None else ["label"],
        },
        {
            "name": "bgt",
            "type": "budget",
            "window": "d",
            "by": ["window", "cohort", "class"] if classes is not None else ["window", "cohort"],
        },
        {
            "name": "path",
            "type": "along_path",
            "path_length": True,
            "extrema": ["z", "thetao", "f"],
            "exposure": {"labels": "sectors", "decay_per_day": [0.0, 0.5]},
            "surface_contact": {"mld": "thetao"},
        },
        {
            "name": "at_age",
            "type": "snapshots",
            "labels": "sectors",
            "by": ["cohort", "class", "label"] if classes is not None else ["cohort", "label"],
            "ages_days": [0.25, 0.5, 1.0],
            "per_particle": True,
        },
    ]
    if include_regions:
        items.append({
            "name": "reg",
            "type": "regions",
            "labels": "sectors",
            "window": "d",
            "duration_bins": "dur",
            "by": ["cohort", "window"],
            "first_entries": True,
            "per_particle": True,
        })

    sec: Dict[str, Any] = {
        "variables": ["thetao"],
        "headroom": headroom or {"particles": 200, "steps": 200},
        "grids": {
            "lab": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
            "fgrid": {"lonlat": {"lon": FIELD_LON, "lat": FIELD_LAT}},
        },
        "labels": {
            "sectors": {
                "grid": "lab",
                "boxes": {
                    "west": [4.0, 5.0, 4.0, 6.0],
                    "east": [5.0, 6.0, 4.0, 6.0],
                },
            },
        },
        "fields": {"f": {"grid": "fgrid", "file": str(field_file), "var": "F"}},
        "windows": {"d": {"every": "1D"}},
        "cohorts": {"by": ["release_time"]},
        "trajectories": ({"sample": 0.5, "seed": 3} if trajectories is None else trajectories),
        "items": items,
    }
    if include_regions:
        sec["age_bins"] = {"dur": {"every_days": 0.125, "max_days": 1.0}}
    if classes == "default":
        sec["classes"] = {"count": 4, "seed": 11}
    elif classes is not None:
        sec["classes"] = dict(classes)
    if end_record is not None:
        sec["end_record"] = bool(end_record)
    if seed_grid is not None:
        sec["seed_grid"] = {"shape": [int(x) for x in seed_grid]}
    if job is not None:
        sec["job"] = int(job)
    return sec


def _make_case(tmp: Path, *, n_steps: int = N_STEPS, n_time: Optional[int] = None,
               diffusion: bool = True, beaching: bool = True,
               job: Optional[int] = None,
               seeds: Sequence[Tuple[float, float, float, int]] = SEEDS,
               trajectories: Any = None,
               seed_grid: Optional[Sequence[int]] = (3, 6),
               include_regions: bool = False,
               ext: str = ".zarr",
               n_pulses: int = 1, pulse_interval: float = 0.0,
               num_runs: int = 1, run_interval: int = 0) -> Path:
    """Write the configured 3-D FESOM2 case (mesh, forcing, field, seeds, YAML)
    under ``tmp``."""
    import xarray as xr
    from kelp.core.config import (AppConfig, BeachingConfig, DataConfig, DiffusionConfig,
                                  MeshConfig, ModeConfig, NumericsConfig, TimeConfig)
    from kelp.statistics.config import parse_statistics
    from tests._fesom2_synth import write_meshdiag

    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    if n_time is None:
        n_time = int(n_steps) + 4 + max(int(num_runs) - 1, 0) * int(run_interval)
    n_time = int(n_time)

    eta = _eta_series(n_time)
    case = synth.case_3d(n_time=n_time, eta=eta, depth=_strip_depth, scalars=True)
    mesh = case.mesh
    mesh_path = write_meshdiag(
        tmp / "fesom.mesh.diag.nc",
        "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes, dtype=np.int32) + 1),
        zbar=-np.asarray(mesh.sigma, dtype=np.float64),
        zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64),
    )

    times = np.arange(n_time, dtype=np.float64) * synth.FILE_DT
    t_hr = np.arange(n_time, dtype=np.float64)
    # Gentle oscillating horizontal drift (eastward mean ~0.12 m/s, ~0.14 deg over 30 h)
    # and 16-hour oscillating vertical velocity (w > 0 is upward, so w < 0 sinks particles
    # at t = 0..8 and w > 0 lifts them back into contact around t = 10..14 across LEG_CUT).
    u_t = (0.12 + 0.04 * np.cos(2.0 * np.pi * t_hr / 16.0))[:, None, None]
    v_t = (0.04 * np.sin(2.0 * np.pi * t_hr / 16.0))[:, None, None]
    w_t = (-1.8e-3 * np.sin(2.0 * np.pi * t_hr / 16.0))[:, None, None]

    ds = case.ds.copy(deep=True)
    ds["unod"][:] = np.broadcast_to(u_t, ds["unod"].shape)
    ds["vnod"][:] = np.broadcast_to(v_t, ds["vnod"].shape)
    ds["w"][:] = np.broadcast_to(w_t, ds["w"].shape)
    ds = ds.assign_coords(
        time=("time", times, {"units": "seconds since 2001-01-31 00:00:00",
                              "calendar": "proleptic_gregorian"})
    )
    nc = tmp / "vel.nc"
    ds.to_netcdf(nc)
    case.ds.close()

    field_file = _write_field_file(tmp / "field.nc")
    seed_file = _write_seeds(tmp / "seeds_4col.dat", seeds)

    diff_cfg = (
        DiffusionConfig(enabled=True, scheme="uniform",
                        kh_zonal=500.0, kh_meridional=500.0, seed=7)
        if diffusion else DiffusionConfig(enabled=False)
    )
    beach_cfg = (
        BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
                       resuspension="auto", min_wet_steps=1)
        if beaching else BeachingConfig(enabled=False)
    )

    sec = _section(field_file, job=job, trajectories=trajectories, seed_grid=seed_grid,
                   include_regions=include_regions)
    # Validate via parse_statistics before writing YAML.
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
                        output_path=str(tmp / f"out{ext}"), time_averaging="instant"),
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
                    ax = dims.index(row_dim)
                    arr = np.take(arr, order, axis=ax)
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
                         include_dense: bool = True,
                         label: str = "") -> None:
    """Assert two stores have identical content manifests, naming the first differing entry."""
    got = content_manifest(got_store, particle_map=particle_map, include_dense=include_dense)
    want = content_manifest(want_store, include_dense=include_dense)
    assert sorted(got) == sorted(want), f"{label}: keys differ: {set(got) ^ set(want)}"
    for key in want:
        assert got[key] == want[key], f"{label}: differs at {key}: {got[key]} != {want[key]}"


def _assert_active_case(store: Path) -> None:
    """Verify the configured 3-D case exercises every item, fate, contact episode,
    extremum, exposure, snapshot position and sentinel."""
    from kelp.statistics.store import complete_generations, read_generation

    gen_n = complete_generations(str(store))[-1]
    gen = read_generation(str(store), gen_n)
    assert gen["root_attrs"]["kelp_statistics_format"] == 2
    assert gen["root_attrs"]["seed_grid"] == [3, 6]

    # Dense items with class dim
    cnt = gen["dense"]["cnt"]["count"][0]
    assert cnt.sum() > 0
    assert (cnt.sum(axis=0) > 0).all()              # every hash class populated

    bgt = gen["dense"]["bgt"]["count"][0]
    assert bgt.sum() > 0
    # All four statuses (not_released, alive, beached, outside) appear in budget.
    for s_idx in range(4):
        assert bgt[..., s_idx].sum() > 0, f"status index {s_idx} empty in budget"

    # End record + release columns in _set
    stab = gen["tables"]["_set"]
    end_status = stab["end_status"][0]
    assert set(end_status.tolist()) == {0, 1, 2}, f"missing fate in end_status: {set(end_status.tolist())}"
    assert (stab["resuspensions"][0] >= 1).any(), "expected at least one resuspension"
    assert (stab["end_n"][0] >= 0).any() and (stab["end_n"][0] == -1).any()
    assert "end_reason" in stab and "release_n" in stab and "release_lon" in stab

    # along_path table: path length, all 3 extrema, exposure, surface contact
    ptab = gen["tables"]["path"]
    assert (ptab["path_m"][0] > 0.0).any()
    assert (ptab["path_vertical_m"][0] > 0.0).any()
    for q in ("z", "thetao", "f"):
        assert np.isfinite(ptab[f"min_{q}"][0]).any()
        assert np.isnan(ptab[f"min_{q}"][0]).any()            # never-released sentinel
        assert (ptab[f"min_n_{q}"][0] >= 0).any() and (ptab[f"min_n_{q}"][0] == -1).any()
        assert (ptab[f"max_n_{q}"][0] >= 0).any() and (ptab[f"max_n_{q}"][0] == -1).any()
    assert (ptab["exposure_s"][0] > 0.0).any()
    assert (ptab["first_contact_n"][0] >= 0).any() and (ptab["first_contact_n"][0] == -1).any()
    assert (ptab["contact_entries"][0] >= 2).any(), "expected multiple contact episodes"
    assert (ptab["steps_in_layer"][0] > 0).any()

    # snapshots positions table
    snap_tab = gen["tables"]["at_age"]
    assert (snap_tab["state"][0] == 1).any()                  # ALIVE at age
    assert (snap_tab["state"][0] == 0).any()                  # not reached (never-released / late)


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


# ---------------------------------------------------------------------------
# 1. Shards (2 and 3)
# ---------------------------------------------------------------------------

def test_two_and_three_shards_equal_the_single_run(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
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
# 2. Legs (cut inside a contact episode and between beaching and resuspension)
# ---------------------------------------------------------------------------

def test_two_legs_equal_the_single_run(tmp_path):
    from kelp.statistics.store import read_generation

    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
    whole = _run_cfg(_variant(cfg, tmp_path / "whole.zarr"))
    _assert_active_case(whole)

    # Strict two-leg chain: leg 1 covers [0, LEG_CUT - 1], leg 2 covers [LEG_CUT, N_STEPS - 1].
    out = chain.run_legs(cfg, tmp_path / "two_legs", every=N_STEPS, cuts=[LEG_CUT])
    stores = [Path(s) for s in out["stores"]]
    assert len(stores) == 2

    leg1 = read_generation(str(stores[0]))
    leg2 = read_generation(str(stores[1]))

    # Cut lies inside an open contact episode (last_contact_n == LEG_CUT in leg 1 and advances in leg 2)
    # and between a beaching (end_status == 1 in leg 1) and its resuspension (resuspensions grows in leg 2).
    path1, path2 = leg1["tables"]["path"], leg2["tables"]["path"]
    set1, set2 = leg1["tables"]["_set"], leg2["tables"]["_set"]
    in_contact_at_cut = path1["last_contact_n"][0] == LEG_CUT
    assert in_contact_at_cut.any(), "expected an open contact episode at the leg cut"
    assert (path2["steps_in_layer"][0][in_contact_at_cut] > path1["steps_in_layer"][0][in_contact_at_cut]).any()
    assert not np.array_equal(path1["path_m"][0], path2["path_m"][0])

    beached_at_cut = set1["end_status"][0] == 1
    assert beached_at_cut.any(), "expected a beached particle at the leg cut"
    assert (set2["resuspensions"][0][beached_at_cut] > set1["resuspensions"][0][beached_at_cut]).any(), (
        "expected resuspension after the leg cut"
    )

    merged = _merge([stores[1], stores[0]], tmp_path / "merged_legs.zarr", "legs")
    assert_content_equal(merged, whole, label="two legs")


# ---------------------------------------------------------------------------
# 3. Kill points with open tables
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("point", ["rows", "snapshot", "tables", "record", "restart"])
def test_kill_points_with_open_tables(point, tmp_path):
    from kelp.statistics.store import complete_generations, read_generation, read_record

    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)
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

    # The generation resumed from (step 11 -> step end 12) holds a running extremum,
    # an open contact episode and a currently beached particle.
    before = read_generation(str(killed), used[-1])
    ptab = before["tables"]["path"]
    stab = before["tables"]["_set"]
    assert np.isfinite(ptab["min_thetao"][0]).any() and (ptab["max_n_z"][0] >= 0).any()
    assert (ptab["last_contact_n"][0] == 12).any(), "expected an open contact episode in resumed gen"
    assert (stab["end_status"][0] == 1).any(), "expected a beached particle in resumed gen"

    merged = _merge([Path(s) for s in out["stores"]], tmp_path / "merged.zarr", "legs")
    assert_content_equal(merged, whole, label=f"kill {point}")


# ---------------------------------------------------------------------------
# 4. Two pulsed jobs merged to the combined run
# ---------------------------------------------------------------------------

def test_two_pulsed_jobs_merge_to_the_combined_run(tmp_path):
    from kelp.statistics.read import open_statistics
    from kelp.statistics.store import complete_generations, read_generation

    # Deterministic trajectories (diffusion=False) with auto depth beaching/resuspension
    # so job 1 matches pulses 2..3 of the 4-pulse combined run bit for bit.
    # 12 seeds -> seed_grid [3, 4], product 12; n_pulses=2 per job (24 particles),
    # n_pulses=4 combined (48 particles).
    job_seeds: List[Tuple[float, float, float, int]] = [
        (4.35, 4.50, 5.0, 0),            # west -> east, oscillates across mld
        (4.85, 4.90, 8.0, 0),            # crosses west -> east (regions entry/exit)
        (4.92, 5.25, 9.5, 7200),         # delayed, crosses west -> east
        (5.05, 5.45, 6.5, 0),            # inside east, oscillates across mld
        (4.45, 5.35, 45.0, 0),           # deep interior: never contacts mld (-1)
        (4.70, 4.55, 52.0, 7200),        # deep interior: never contacts mld (-1)
        (5.40, 4.75, 0.4, 0),            # shallow strip: beaches, resuspends, beaches again
        (5.45, 5.10, 0.5, 0),            # shallow strip: beaches, resuspends, beaches again
        (5.96, 4.40, 14.0, 0),           # exits mesh east (OUTSIDE)
        (5.97, 5.30, 18.0, 0),           # exits mesh east (OUTSIDE)
        (4.60, 5.05, 7.0, 3600),         # delayed by 1 step
        (4.50, 5.00, 12.0, 100 * 3600),  # never released -> keeps -1 in all *_n columns
    ]
    P = len(job_seeds)
    rebase = 24
    n_total = 60                         # 60 % 16 == 12 (dry interval); crosses Day 3 (step end 48)
    cfg_yaml = _make_case(
        tmp_path / "base", n_steps=n_total, n_time=n_total + 4,
        diffusion=False, beaching=True, seeds=job_seeds,
        seed_grid=(3, 4), include_regions=True,
        n_pulses=2, pulse_interval=12 * 3600.0,
    )
    base = _load(cfg_yaml)
    base = dataclasses.replace(
        base, time=dataclasses.replace(base.time, start_date=None, start_time_idx=0),
    )
    j0 = _run_cfg(_variant(base, tmp_path / "j0.zarr", job=0))
    j1 = _run_cfg(_variant(base, tmp_path / "j1.zarr", job=1, start_time_idx=rebase,
                           n_steps=n_total - rebase))
    combined = _run_cfg(_variant(base, tmp_path / "comb.zarr", n_pulses=4))

    merged = _merge([j1, j0], tmp_path / "merged_jobs.zarr", "jobs")

    gen_n = complete_generations(str(merged))[-1]
    gen = read_generation(str(merged), gen_n)

    # Every table carries per-row job and last_covered_step == n_total - 1.
    for grp_name in ("_set", "path", "at_age", "reg"):
        tab = gen["tables"][grp_name]
        assert tab["job"][1] == ("particle",), grp_name
        assert tab["last_covered_step"][1] == ("particle",), grp_name
        assert sorted(set(tab["job"][0].tolist())) == [0, 1], grp_name
        assert np.all(tab["last_covered_step"][0] == n_total - 1), grp_name

    # Job 1 step columns rebased where >= 0, -1 preserved as -1.
    stab = gen["tables"]["_set"]
    j1_set = stab["job"][0] == 1
    # release_n is non-negative for all particles -> all rebased >= rebase.
    assert np.all(stab["release_n"][0][j1_set] >= rebase)
    # end_n has both rebased (>= rebase) and -1 (ALIVE / never-released).
    assert np.any(stab["end_n"][0][j1_set] == -1)
    assert np.any(stab["end_n"][0][j1_set] >= rebase)
    assert not np.any((stab["end_n"][0][j1_set] >= 0) & (stab["end_n"][0][j1_set] < rebase))

    ptab = gen["tables"]["path"]
    j1_path = ptab["job"][0] == 1
    step_cols_path = (
        "first_contact_n", "last_contact_n",
        "min_n_z", "max_n_z", "min_n_thetao", "max_n_thetao", "min_n_f", "max_n_f",
    )
    for col in step_cols_path:
        vals = ptab[col][0][j1_path]
        assert np.any(vals == -1), f"path.{col}: expected -1 sentinel in job 1"
        assert np.any(vals >= rebase), f"path.{col}: expected rebased step >= {rebase} in job 1"
        assert not np.any((vals >= 0) & (vals < rebase)), f"path.{col}: unrebased step in job 1"

    # Never-released particles in job 1 (local indices P - 1 and 2*P - 1) keep -1 everywhere.
    j1_part = stab["particle"][0][j1_set]
    nr_mask = np.isin(j1_part, [P - 1, 2 * P - 1])
    assert int(nr_mask.sum()) == 2
    assert np.all(stab["end_n"][0][j1_set][nr_mask] == -1)
    for col in step_cols_path:
        assert np.all(ptab[col][0][j1_path][nr_mask] == -1), f"never-released {col} changed"

    # The regions table beside along_path still has its five *_n columns rebased where >= 0.
    rtab = gen["tables"]["reg"]
    j1_reg = rtab["job"][0] == 1
    for col in ("open_entry_n", "first_entry_n", "first_exit_n", "last_entry_n", "last_exit_n"):
        vals = rtab[col][0][j1_reg]
        assert np.any(vals == -1), f"reg.{col}: expected -1 sentinel in job 1"
        assert np.any(vals >= rebase), f"reg.{col}: expected rebased step >= {rebase} in job 1"
        assert not np.any((vals >= 0) & (vals < rebase)), f"reg.{col}: unrebased step in job 1"
        assert np.all(vals[nr_mask] == -1), f"never-released reg.{col} changed"

    # All tables match the 4-pulse combined run bit for bit after remapping (job, particle).
    assert_content_equal(
        merged, combined,
        particle_map=lambda job, p: np.where(job == 0, p, 2 * P + p),
        include_dense=False,
        label="two pulsed jobs tables",
    )

    # Dense arrays: merged equals j0 + j1 per class, and summing over class matches combined
    # (job 1 hashes with job=1 and local ids so its per-class split differs from combined's job=0;
    # budget on windows >= rebase matches combined summed over class, while before rebase combined
    # also counts pulses 2..3 as not_released).
    r_m = open_statistics(str(merged))
    r_0 = open_statistics(str(j0))
    r_1 = open_statistics(str(j1))
    r_c = open_statistics(str(combined))

    np.testing.assert_array_equal(
        r_m.items["cnt"]["count"].values,
        r_0.items["cnt"]["count"].values + r_1.items["cnt"]["count"].values,
    )
    np.testing.assert_array_equal(
        r_m.items["cnt"]["count"].sum("class").values,
        r_c.items["cnt"]["count"].sum("class").values,
    )
    for arr in ("entries", "first_entries", "exits", "stays"):
        np.testing.assert_array_equal(
            r_m.items["reg"][arr].values,
            r_c.items["reg"][arr].values,
        )
    # Snapshots summed over class match combined on count, outside and ended.
    for arr in ("count", "outside", "ended"):
        np.testing.assert_array_equal(
            r_m.items["at_age"][arr].sum("class").values,
            r_c.items["at_age"][arr].sum("class").values,
        )
    # Budget: merged summed over cohort equals the window-aligned sum of j0 + j1 on every
    # (window, class, status) bin; summed over class, active/ended statuses (alive, beached,
    # outside) match combined on every (window, cohort, status), and on Day 3 (window=-1,
    # strictly after job 1 starts) all four statuses including not_released match.
    import xarray as xr
    b0, b1 = xr.align(
        r_0.items["bgt"]["count"].sum("cohort"),
        r_1.items["bgt"]["count"].sum("cohort"),
        join="outer", fill_value=0,
    )
    np.testing.assert_array_equal(
        r_m.items["bgt"]["count"].sum("cohort").values,
        (b0 + b1).values,
    )

    bgt_m = r_m.items["bgt"]["count"].sum("class")
    bgt_c = r_c.items["bgt"]["count"].sum("class")
    np.testing.assert_array_equal(
        bgt_m.sel(status=["alive", "beached", "outside"]).values,
        bgt_c.sel(status=["alive", "beached", "outside"]).values,
    )
    np.testing.assert_array_equal(
        bgt_m.isel(window=-1).values,
        bgt_c.isel(window=-1).values,
    )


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
# 6. Two-pass fate split from the end record
# ---------------------------------------------------------------------------

def test_two_pass_fate_split_from_the_end_record(tmp_path):
    from kelp.statistics.analysis import write_groups
    from kelp.statistics.read import open_statistics
    from kelp.tracking import run_tracking

    cfg_yaml = _make_case(tmp_path / "base", trajectories="all")
    base_doc = yaml.safe_load(cfg_yaml.read_text(encoding="utf-8"))

    # Pass 1: full section with end_record: true.
    pass1_out = tmp_path / "pass1.zarr"
    y1 = _yaml_variant(cfg_yaml, "pass1.yaml", data={"output_path": str(pass1_out)})
    pass1_store = _run_cfg(_load(y1))
    res1 = open_statistics(str(pass1_store))

    end_status = np.asarray(res1.table("_set")["end_status"].values, dtype=np.int32)
    assert sorted(set(end_status.tolist())) == [0, 1, 2]
    groups_path = tmp_path / "fate_groups.nc"
    write_groups(groups_path, res1, end_status)

    # Pass 2: groups from end_status, one-step windows on budget by [window, group] and
    # counts by [label, group], without end_record / classes / along_path (statistics
    # section is not part of the trajectory key).
    dt_days = 3600.0 / 86400.0
    sec2: Dict[str, Any] = {
        "headroom": {"particles": 200, "steps": 200},
        "grids": copy.deepcopy(base_doc["statistics"]["grids"]),
        "labels": copy.deepcopy(base_doc["statistics"]["labels"]),
        "windows": {"step": {"every_days": dt_days, "origin": synth.T0}},
        "groups": {"file": str(groups_path), "var": "group"},
        "trajectories": "all",
        "items": [
            {"name": "bgt", "type": "budget", "window": "step", "by": ["window", "group"]},
            {"name": "cnt", "type": "counts", "labels": "sectors", "by": ["label", "group"]},
        ],
    }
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

    pass2_store = pass2_out.with_name(f"{pass2_out.stem}_stats.zarr")
    res2 = open_statistics(str(pass2_store))

    cnt2 = res2.items["cnt"]["count"]
    assert cnt2["group"].values.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(
        cnt2.sum("group").values,
        res1.items["cnt"]["count"].sum("class").values,
    )

    # In the LAST window (the final step end, where the end record stands):
    # group 1 -> only beached, group 2 -> only outside, group 0 -> only alive and not_released.
    last_bgt = res2.items["bgt"]["count"].isel(window=-1)
    assert last_bgt["group"].values.tolist() == [0, 1, 2]
    n_g0 = int(np.sum(end_status == 0))
    n_g1 = int(np.sum(end_status == 1))
    n_g2 = int(np.sum(end_status == 2))

    # Group 0: only alive and not_released (both populated).
    g0 = last_bgt.sel(group=0)
    assert int(g0.sel(status="beached")) == 0
    assert int(g0.sel(status="outside")) == 0
    assert int(g0.sel(status="alive")) > 0
    assert int(g0.sel(status="not_released")) > 0
    assert int(g0.sel(status="alive")) + int(g0.sel(status="not_released")) == n_g0

    # Group 1: every particle is in status beached.
    g1 = last_bgt.sel(group=1)
    assert int(g1.sel(status="beached")) == n_g1 and n_g1 > 0
    for st in ("not_released", "alive", "outside"):
        assert int(g1.sel(status=st)) == 0

    # Group 2: every particle is in status outside.
    g2 = last_bgt.sel(group=2)
    assert int(g2.sel(status="outside")) == n_g2 and n_g2 > 0
    for st in ("not_released", "alive", "beached"):
        assert int(g2.sel(status=st)) == 0


# ---------------------------------------------------------------------------
# 7. Multi-realization: independent stores and one trajectory selection
# ---------------------------------------------------------------------------

def test_two_realizations_keep_their_stores_and_one_selection(tmp_path, monkeypatch):
    import xarray as xr
    from kelp.core.release import build_release_state, read_seeds_with_release
    from kelp.readers import _open_run_dataset, extract_time_info, get_reader
    from kelp.statistics import collection as stats_collection
    from kelp.statistics.collection import build_statistics_set, select_trajectories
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
    multi_cfg = _variant(cfg, tmp_path / "multi.zarr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(multi_cfg)
    assert calls["n"] == 1

    r0_store = tmp_path / "multi_r0_stats.zarr"
    r1_store = tmp_path / "multi_r1_stats.zarr"
    r0_traj = tmp_path / "multi_r0.zarr"
    r1_traj = tmp_path / "multi_r1.zarr"
    assert r0_store.is_dir() and r1_store.is_dir()
    assert r0_traj.is_dir() and r1_traj.is_dir()

    # Same sampled trajectory ids in both realizations.
    want_ids = select_trajectories(cfg.statistics.trajectories, 0, len(SEEDS), job=0)
    assert want_ids is not None and want_ids.size > 0
    with xr.open_dataset(r0_traj, engine="zarr", consolidated=False, decode_times=False) as d0, \
            xr.open_dataset(r1_traj, engine="zarr", consolidated=False, decode_times=False) as d1:
        ids0 = np.asarray(d0["trajectory"].values)
        ids1 = np.asarray(d1["trajectory"].values)
        np.testing.assert_array_equal(ids0, want_ids)
        np.testing.assert_array_equal(ids1, want_ids)
        assert d0.attrs["statistics_trajectories"] == "sample:0.5:3"
        assert d1.attrs["statistics_trajectories"] == "sample:0.5:3"

    # Realization 0 matches running realization 0 alone.
    monkeypatch.setattr(stats_collection, "resolve_inputs", real_resolve)
    alone0_store = _run_cfg(_variant(cfg, tmp_path / "alone0.zarr", num_runs=1))
    assert_content_equal(r0_store, alone0_store, label="realization 0")

    # Realization 1 matches running realization 1 alone.
    g1 = read_generation(str(r1_store))
    assert g1["root_attrs"]["realization"] == 1
    assert (g1["tables"]["path"]["path_m"][0] > 0.0).any()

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
        s1 = build_statistics_set(cfg, mesh, ds, n_particles=init.n_particles,
                                  particle_offset=0, planned_steps=int(cfg.time.n_steps),
                                  output_path=str(alone1_store), realization_id=1, num_runs=2)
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
# 8. Trajectory file equals the run without statistics
# ---------------------------------------------------------------------------

def test_trajectory_file_equals_the_run_without_statistics(tmp_path):
    from kelp.tracking import run_tracking

    cfg_yaml = _make_case(tmp_path / "base", n_steps=20, n_time=24, trajectories="all")
    with_cfg = _load(cfg_yaml)
    assert "thetao" not in (with_cfg.mode.sample_vars or [])
    with_out = tmp_path / "with_stats.zarr"
    without_out = tmp_path / "without_stats.zarr"
    with_cfg = _variant(with_cfg, with_out)
    without_cfg = dataclasses.replace(_variant(with_cfg, without_out), statistics=None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(with_cfg)
        run_tracking(without_cfg)

    _assert_trajectories_bitwise_equal(with_out, without_out, "with_vs_without")


# ---------------------------------------------------------------------------
# 9. Thread independence (1 vs 8) and output_freq=24
# ---------------------------------------------------------------------------

def test_same_store_at_1_and_8_threads_and_at_output_freq_24(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    cfg = _load(cfg_yaml)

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
# 10 & 11. Fresh-process merge tool and tables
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
        y0 = _yaml_variant(cfg_yaml, "j0.yaml",
                           statistics=dict(base_doc["statistics"], job=0),
                           time={"start_date": "2001-01-31T00:00"},
                           data={"output_path": str(tmp_path / "j0.zarr")})
        y1 = _yaml_variant(cfg_yaml, "j1.yaml",
                           statistics=dict(base_doc["statistics"], job=1),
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


def test_tables_in_a_fresh_process(tmp_path):
    cfg_yaml = _make_case(tmp_path / "base")
    store = _run_cfg(_load(cfg_yaml))

    code = (
        "import sys\n"
        "from kelp.statistics import open_statistics\n"
        f"res = open_statistics({str(store)!r})\n"
        "ptab = res.table('path')\n"
        "stab = res.table('_set')\n"
        "atab = res.table('at_age')\n"
        "assert 'kelp.statistics.sampler' not in sys.modules\n"
        "assert 'kelp.tracking' not in sys.modules\n"
        "assert ptab['last_covered_step'].dims == ('particle',), ptab['last_covered_step'].dims\n"
        f"assert ptab.sizes['particle'] == {len(SEEDS)}, ptab.sizes\n"
        "for col in ('path_m', 'path_vertical_m', 'min_z', 'max_z', 'min_n_z', 'max_n_z',\n"
        "            'min_thetao', 'max_thetao', 'min_f', 'max_f', 'exposure_s',\n"
        "            'first_contact_n', 'last_contact_n', 'contact_entries', 'steps_in_layer',\n"
        "            'region', 'region_name', 'decay_per_day'):\n"
        "    assert col in ptab, col\n"
        "assert stab['last_covered_step'].dims == ('particle',), stab['last_covered_step'].dims\n"
        "for col in ('end_n', 'end_status', 'end_reason', 'end_lon', 'end_lat', 'end_z',\n"
        "            'resuspensions', 'release_lon', 'release_lat', 'release_z', 'release_n'):\n"
        "    assert col in stab, col\n"
        "for col in ('lon', 'lat', 'z', 'state', 'ages_days'):\n"
        "    assert col in atab, col\n"
        "assert res.items['bgt']['count'].dims == ('window', 'cohort', 'class', 'status')\n"
        "assert int(res.items['bgt']['count'].sum()) > 0\n"
    )
    res = subprocess.run([sys.executable, "-c", code], env=_fresh_env(),
                         capture_output=True, text=True)
    assert res.returncode == 0, f"fresh process open_statistics failed:\n{res.stderr}"
