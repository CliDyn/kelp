#!/usr/bin/env python3
"""Step cost of the in-run statistics (the ``statistics:`` section).

Runs the configuration of the single-node benchmark (``run_bench.py``: the
synthetic 3-D HEALPix store, particles at every wet pixel on two depth
horizons, fused RK2 + temporal interpolation + barycentric u/v and W,
rotated frame, z-levels, trajectory output as the benchmark writes it)
without statistics and with them, and reports what the statistics add to
the step time.  Twenty-three runs:

- (a) no ``statistics:`` section (the benchmark configuration itself);
- (b) the five item instances below together;
- (c)-(g) each of the five alone:
  1. ``map``: a ``counts`` map on a HEALPix grid of nside 128, by cell,
     depth and window (daily windows);
  2. ``strip``: ``counts`` by label, cohort and age (labels rasterised from
     seven ocean boxes on that grid, cohorts by release time and release
     depth, daily age bins up to 365 days);
  3. ``failures``: by cell and window on the same grid;
  4. ``section``: one ``crossings`` item with a 20 000-km polyline (a
     zigzag from 80 S to 80 N, cut into 5-km pieces), ``per_particle`` and
     ``log``, by line, direction and window;
  5. ``horizon``: one ``horizon_crossings`` item at 100 m, restricted to
     the ocean boxes (``area``), by label, direction and window;
- (h) a ``snapshots`` item alone, by cohort and label (the labels and
  cohorts of ``strip``), at eight ages (``SNAPSHOT_AGES``; every particle
  is released at the start, so all of them reach an age at the same step
  end: a step at an age bins every particle, the other steps only test
  each particle's age);
- (i) the five items of (b) with ``weighted: true``: the particle weights
  are the fifth column of a copy of the benchmark's seed file
  (``seed_weights``: a smooth function of the row index from 1 to 100),
  summed in units of ``WEIGHT_QUANTUM``;
- (j) the five items of (b) and the ``snapshots`` item of (h), unweighted;
- (k) one ``sums`` item of ``u``, ``v``, ``thetao``, ``so``, ``u_eddy``
  and ``v_eddy`` with the three eddy products (``u_eddy^2``, ``v_eddy^2``,
  ``u_eddy * v_eddy``) against a mean-velocity reference on ``hp128`` and
  the six depth bins, by cell, depth and daily window;
- (k6) the same ``sums`` item with ``every_steps: 6``;
- (l) one ``field_events`` item on a synthetic 0.25-degree global lon-lat
  field, 17 evenly spaced levels and 6 holds (39 distinct level-set values),
  by hold, level, direction and daily window, logging confirmed and
  unresolved hold rows with ``log_properties: [thetao, so]``;
- (ls) the ``field_events`` item of (l) with ``stream: {sample: 0.02,
  seed: 1}``;
- (m) the five items of (b) with ``log_properties: [thetao, so]`` on the
  crossings item (``section``);
- (n) one ``regions`` item on the seven ocean boxes (``BOXES``), by daily
  window, with ``per_particle: true`` and ``log: true``;
- (o) one ``age_moments`` item at the eight ages of ``snapshots``
  (``SNAPSHOT_AGES``), by cohort, with all blocks (``displacement``,
  ``across`` on the synthetic 0.25-degree field, ``velocity`` against the
  mean-velocity reference, and ``davis``);
- (rg) the ``counts`` map of (c) with ``by: [cell, depth, window, group]``
  and eight groups from a NetCDF groups file (``particle index % 8``);
- (u) the items of (k6), (l), (m), (n) and (o) together in one section;
- (p) one ``along_path`` item with ``path_length``, ``extrema: [z, thetao]``,
  ``exposure`` on the seven ocean boxes with decays ``[0, 0.1]`` per day and
  ``surface_contact: {depth: 50}``, and ``statistics.end_record: true``;
- (q) the ``snapshots`` item of (h) with ``per_particle: true`` (the
  positions table at the eight ages and the release columns);
- (r) the ``counts`` map of (c) with ``by: [cell, depth, window, class]``
  and ``statistics.classes: {count: 8, seed: 1}``;
- (v) one ``budget`` item by ``[window, cohort]`` with daily windows (the
  cohorts of ``strip``).

A last run repeats (a): the difference between the two (a) runs is the
noise of the measurement.

Method: the store and the seeds are those of ``run_bench.py`` (imported,
same files in the same work directory, reused when present; for more steps
than its three daily records cover, the store is built with more records
under its own name, and gains synthetic 3-D ``thetao`` and ``so`` arrays
for runs that sample scalars).  Every run is a fresh process with the same
environment (``NUMBA_NUM_THREADS`` from ``--threads``, ``OMP_NUM_THREADS``
/ ``OPENBLAS_NUM_THREADS`` / ``MKL_NUM_THREADS`` = 1 for the numpy side),
so no run inherits the heap, the caches or the thread pool of another;
warm-up processes compile the requested items' kernels into Numba's on-disk
cache before the timed runs and are discarded (set ``NUMBA_CACHE_DIR`` to a
private directory when another process compiles the same kernels).  Each
process prints its Numba thread count, its CPU affinity and the particle
count of its run.

Metric, per run, from the verbose step lines of the run: the total steady
step time = the mean over the last five steps of the whole per-step time
the line prints (the comparable number: every phase of the step); the
slowdown ``(T - T_a) / T_a`` against run (a); the ``stat=`` phase (the
statistics hook) and the ``step=`` phase (the integrator: the benchmark's
own steady step) over the same steps; the statistics cost per
particle-step, from the total ``(T - T_a) / particles`` and from the
``stat=`` phase ``stat / particles``; the peak RSS of the process.  For a
run with the ``snapshots`` / ``age_moments`` item or ``every_steps: 6`` a
line under the table splits its steady ``stat=`` into the active steps and
the others.

Usage::

    python benchmarks/single_node/statistics_cost.py [--zoom 8] [--steps 12]
        [--threads N] [--workdir DIR] [--runs a,b,...,u,p,q,r,v,a2]

The Markdown table goes to stdout and to ``<workdir>/statistics_cost_z<zoom>
_<threads>t.md`` (a subset of runs: their letters appended); each run's full
output to ``<workdir>/statcost_z<zoom>_<run>.log``.  The method and the
measured rows: ``benchmarks/single_node/statistics_cost.md``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

DT = 21600.0                 # s, the benchmark's step
RECORD_DT = 86400.0          # s between the store's records
#: Thread pools of the numpy side: one thread, so only Numba's count varies
#: (set before numpy loads, here and in every run's process).
NUMPY_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
             "MKL_NUM_THREADS": "1"}
os.environ.update(NUMPY_ENV)

import run_bench  # noqa: E402  (the benchmark's store and seeds)
from run_bench import K_INTERFACES, build_store, write_seeds  # noqa: E402

SECTION_KM = 20000.0         # length of the crossings polyline
RESULT_TAG = "STATCOST_RESULT "

# ---------------------------------------------------------------------------
# The statistics section
# ---------------------------------------------------------------------------

GRID = "hp128"
#: Ocean boxes (lon0, lon1, lat0, lat1); the first listed box wins.
BOXES = {
    "arctic": [-180.0, 180.0, 66.0, 90.0],
    "southern": [-180.0, 180.0, -90.0, -50.0],
    "north_atlantic": [-80.0, 0.0, 0.0, 66.0],
    "south_atlantic": [-70.0, 20.0, -50.0, 0.0],
    "indian": [20.0, 120.0, -50.0, 30.0],
    "north_pacific": [120.0, 260.0, 0.0, 66.0],
    "south_pacific": [120.0, 290.0, -50.0, 0.0],
}


def _zigzag(total_km: float) -> list:
    """A zigzag polyline from 80 S to 80 N (eight edges of 20 degrees of
    latitude, alternating longitudes around 140 E) whose length, measured
    as the line pieces are cut, is ``total_km``."""
    lats = [-80.0 + 20.0 * i for i in range(9)]

    def coords(a):
        return [[140.0 + (a / 2 if i % 2 else -a / 2), lat]
                for i, lat in enumerate(lats)]

    def length(a):
        c = coords(a)
        return sum(111.12 * math.hypot(
            (c[i + 1][0] - c[i][0]) * math.cos(math.radians(
                0.5 * (c[i][1] + c[i + 1][1]))), c[i + 1][1] - c[i][1])
            for i in range(len(c) - 1))

    lo, hi = 0.0, 90.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if length(mid) < total_km else (lo, mid)
    return [[round(x, 6), y] for x, y in coords(0.5 * (lo + hi))]


#: Ages of the ``snapshots`` item in days: whole steps of ``DT`` (6 h), at
#: the step ends n = 2, 4, ..., 12, 40, 120.  Every particle is released at
#: the start, so it reaches age k at the end of step n_k: six ages within the
#: default 12 steps, three of them (n = 8, 10, 12) among its five steady
#: steps, and three (n = 2, 4, 6) among the five steady steps of a 6-step run.
SNAPSHOT_AGES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 10.0, 30.0]

#: Synthetic scalar variables added to the store for runs (k), (k6), (l), (ls)
#: and (m), and their fixed-point quanta/bounds for ``sums``.
SCALAR_VARS = ["thetao", "so"]
SCALAR_QUANTITIES = {
    "thetao": {"quantum": 1.0e-3, "max": 45.0},
    "so": {"quantum": 1.0e-3, "max": 50.0},
}
#: Static 0.25-degree lon-lat field for ``field_events`` runs (l) and (ls),
#: with 17 evenly spaced levels and 6 holds (39 distinct level-set values).
FIELD_GRID = "ll025"
FIELD_GRID_SPEC = {"lonlat": {"lon": [-180.0, 180.0, 0.25],
                              "lat": [-90.0, 90.0, 0.25]}}
FIELD_NAME = "contour"
FIELD_VAR = "eta"
FIELD_LEVELS = [round(-0.8 + 0.1 * i, 1) for i in range(17)]
FIELD_HOLDS = [
    {"offset": 0.05, "days": 0.0, "log": False},
    {"offset": 0.10, "days": 0.0, "log": False},
    {"offset": 0.15, "days": 0.0, "log": False},
    {"offset": 0.05, "days": 1.0, "log": True},
    {"offset": 0.10, "days": 1.0, "log": True},
    {"offset": 0.15, "days": 1.0, "log": True},
]
#: Pending buffer of the three holds with ``days > 0``: a particle may wait on
#: several levels at once (17 levels, 3 offsets), so the default of one record
#: per particle overflows on this field (1.17 records per particle at step 7 of
#: zoom 8); 4 records per particle leave room.
FIELD_PENDING_CAPACITY = 4.0
STREAM_SAMPLE = {"sample": 0.02, "seed": 1}
#: Mean-velocity reference for ``sums`` and ``age_moments`` eddy velocities.
REF_NAME = "mean_uv"
REF_U = "u_mean"
REF_V = "v_mean"
SUMS_QUANTITIES = ["u", "v", "thetao", "so", "u_eddy", "v_eddy"]
SUMS_PRODUCTS = [["u_eddy", "u_eddy"], ["v_eddy", "v_eddy"], ["u_eddy", "v_eddy"]]
SUMS_EVERY_STEPS = 6
#: Fixed-point quantum and bound for ``across: contour`` in ``age_moments``
#: (runs (o) and (u)).  The synthetic field lies in [-1, 1], so
#: ``F(x) - F(x_r)`` lies in [-2, 2]; ``max: 2.5`` leaves margin against
#: float rounding, and ``quantum: 1e-4`` (``i_max = 25,000``) keeps the
#: zoom-8 ``sum_c__c`` headroom at 1.55e6 * 25,000**2 = 9.7e14 << 2**63.
FIELD_QUANTITY = {FIELD_NAME: {"quantum": 1.0e-4, "max": 2.5}}
#: Per-particle groups for run (rg): ``particle index % 8`` in a NetCDF file.
GROUPS_COUNT = 8
GROUPS_VAR = "group"
#: Hash classes of run (r): ``statistics.classes``.
CLASSES = {"count": 8, "seed": 1}
#: The ``along_path`` item of run (p): decay rates of the exposure (per day)
#: and the depth of the surface contact (m).
EXPOSURE_DECAYS = [0.0, 0.1]
CONTACT_DEPTH = 50.0
ALONG_PATH_EXTREMA = ["z", "thetao"]

#: The item instances of runs (c)-(h), then the sampled items of (k), (k6),
#: (l), (ls), the crossings-with-properties item of (m), and the items of
#: (n), (o), (rg), (p), (q), (r) and (v): (key, item, the definitions it
#: needs; ``end_record`` and ``classes`` are keys of the section).
ITEMS = [
    ("c", {"name": "map", "type": "counts", "by": ["cell", "depth", "window"],
           "grid": GRID, "depth_bins": "z", "window": "day"},
     ("grids", "depth_bins", "windows")),
    ("d", {"name": "strip", "type": "counts", "by": ["label", "cohort", "age"],
           "labels": "ocean", "age_bins": "daily"},
     ("grids", "labels", "cohorts", "age_bins")),
    ("e", {"name": "failures", "type": "failures", "by": ["cell", "window"],
           "grid": GRID, "window": "day"},
     ("grids", "windows")),
    ("f", {"name": "section", "type": "crossings",
           "by": ["line", "direction", "window"], "window": "day",
           "lines": {"inline": [{"name": "zigzag",
                                 "coords": _zigzag(SECTION_KM)}]},
           "per_particle": True, "log": True},
     ("windows",)),
    ("g", {"name": "horizon", "type": "horizon_crossings", "depth": 100.0,
           "area": {"labels": "ocean"}, "by": ["label", "direction", "window"],
           "window": "day"},
     ("grids", "labels", "windows")),
    ("h", {"name": "snapshots", "type": "snapshots", "by": ["cohort", "label"],
           "labels": "ocean", "ages_days": SNAPSHOT_AGES},
     ("grids", "labels", "cohorts")),
    ("k", {"name": "sums", "type": "sums", "by": ["cell", "depth", "window"],
           "grid": GRID, "depth_bins": "z", "window": "day",
           "quantities": SUMS_QUANTITIES, "products": SUMS_PRODUCTS,
           "reference": REF_NAME},
     ("variables", "quantities", "grids", "depth_bins", "windows", "references")),
    ("k6", {"name": "sums", "type": "sums", "by": ["cell", "depth", "window"],
            "grid": GRID, "depth_bins": "z", "window": "day",
            "every_steps": SUMS_EVERY_STEPS,
            "quantities": SUMS_QUANTITIES, "products": SUMS_PRODUCTS,
            "reference": REF_NAME},
     ("variables", "quantities", "grids", "depth_bins", "windows", "references")),
    ("l", {"name": "fronts", "type": "field_events", "field": FIELD_NAME,
           "levels": FIELD_LEVELS, "holds": FIELD_HOLDS,
           "by": ["hold", "level", "direction", "window"], "window": "day",
           "log": True, "log_properties": SCALAR_VARS,
           "pending_capacity": FIELD_PENDING_CAPACITY},
     ("variables", "field_grid", "fields", "windows")),
    ("ls", {"name": "fronts", "type": "field_events", "field": FIELD_NAME,
            "levels": FIELD_LEVELS, "holds": FIELD_HOLDS,
            "by": ["hold", "level", "direction", "window"], "window": "day",
            "log": True, "log_properties": SCALAR_VARS,
            "stream": STREAM_SAMPLE, "pending_capacity": FIELD_PENDING_CAPACITY},
     ("variables", "field_grid", "fields", "windows")),
    ("fp", {"name": "section", "type": "crossings",
            "by": ["line", "direction", "window"], "window": "day",
            "lines": {"inline": [{"name": "zigzag",
                                  "coords": _zigzag(SECTION_KM)}]},
            "per_particle": True, "log": True,
            "log_properties": SCALAR_VARS},
     ("variables", "windows")),
    ("n", {"name": "regions", "type": "regions", "labels": "ocean",
           "by": ["window"], "window": "day",
           "per_particle": True, "log": True},
     ("grids", "labels", "windows")),
    ("o", {"name": "age_moments", "type": "age_moments", "by": ["cohort"],
           "ages_days": SNAPSHOT_AGES, "displacement": True,
           "across": FIELD_NAME, "velocity": True, "reference": REF_NAME,
           "davis": True},
     ("grids", "depth_bins", "cohorts", "field_grid", "fields",
      "field_quantity", "references")),
    ("rg", {"name": "map", "type": "counts",
            "by": ["cell", "depth", "window", "group"],
            "grid": GRID, "depth_bins": "z", "window": "day"},
     ("grids", "depth_bins", "windows", "groups")),
    ("p", {"name": "along_path", "type": "along_path", "path_length": True,
           "extrema": ALONG_PATH_EXTREMA,
           "exposure": {"labels": "ocean", "decay_per_day": EXPOSURE_DECAYS},
           "surface_contact": {"depth": CONTACT_DEPTH}},
     ("variables", "grids", "labels", "end_record")),
    ("q", {"name": "snapshots", "type": "snapshots", "by": ["cohort", "label"],
           "labels": "ocean", "ages_days": SNAPSHOT_AGES, "per_particle": True},
     ("grids", "labels", "cohorts")),
    ("r", {"name": "map", "type": "counts",
           "by": ["cell", "depth", "window", "class"],
           "grid": GRID, "depth_bins": "z", "window": "day"},
     ("grids", "depth_bins", "windows", "classes")),
    ("v", {"name": "budget", "type": "budget", "by": ["window", "cohort"],
           "window": "day"},
     ("windows", "cohorts")),
]

DEFINITIONS = {
    "grids": {GRID: {"healpix": 128}},
    "labels": {"ocean": {"grid": GRID, "boxes": BOXES}},
    "depth_bins": {"z": [0.0, 50.0, 200.0, 400.0, 800.0, 1500.0, 4000.0]},
    "windows": {"day": {"every": "1D"}},
    "age_bins": {"daily": {"every_days": 1.0, "max_days": 365.0}},
    "cohorts": {"by": ["release_time", "release_depth"]},
}

#: Particle weights of the weighted runs: ``statistics.weights``.  The
#: weights run from 1 to 100 (``seed_weights``), so the integer weights
#: ``rint(w / quantum)`` run from 1e4 to 1e6.  Headroom: the largest bound
#: the run checks is the section's weight twin, particles x steps x line
#: pieces (4,004) x the largest integer weight; at zoom 8 (1.55 M particles)
#: and 12 steps 1.55e6 * 12 * 4004 * 1e6 = 7.4e16, far below 2**63 = 9.2e18.
WEIGHT_QUANTUM = 1.0e-4
WEIGHT_UNITS = "kg"

FIVE = ["c", "d", "e", "f", "g"]
FIVE_PROPS = ["c", "d", "e", "fp", "g"]
COMBINED = FIVE_PROPS + ["k6", "l", "n", "o"]
RUNS = {"a": [], "b": FIVE}
RUNS.update({k: [k] for k, _, _ in ITEMS if k != "fp"})
RUNS.update({"i": FIVE, "j": FIVE + ["h"], "m": FIVE_PROPS, "u": COMBINED})
WEIGHTED = {"i"}             # runs with weighted: true and the weighted seeds
BASE_STATS = {"b", "c", "d", "e", "f", "g", "h", "j"}
SAMPLED_STATS = {"k", "k6", "l", "ls", "m", "u"}
EXTENDED_STATS = {"k", "k6", "l", "ls", "m", "n", "o", "u"}
#: Runs of the per-particle tables, the end record, hash classes and budget.
TABLE_STATS = {"p", "q", "r", "v"}
#: Item keys with ages (``snapshots``, ``age_moments``): the age split line.
AGE_KEYS = {"h", "q", "o"}
RUN_ORDER = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
             "k", "k6", "l", "ls", "m", "n", "o", "rg", "u",
             "p", "q", "r", "v"]
REPEAT = "a2"                # run (a) again, last: the noise of the measurement


def seed_weights(n: int):
    """The weights of ``n`` seed rows: ``10 ** (1 + sin(2 pi i / 1000))`` for
    row ``i``, deterministic, positive, from 1 to 100."""
    import numpy as np
    return 10.0 ** (1.0 + np.sin(2.0 * np.pi * np.arange(n) / 1000.0))


def write_weighted_seeds(seeds: Path, out: Path) -> int:
    """Copy the benchmark's seed file ``seeds`` (``lon lat depth`` rows) to
    ``out`` as ``lon lat depth release_sec weight`` rows: the first three
    fields as they are, a release offset of 0 and the weight of
    :func:`seed_weights`.  Returns the number of rows."""
    with open(seeds) as f:
        rows = [line.split() for line in f if line.strip()]
    bad = next((i for i, r in enumerate(rows) if len(r) != 3), None)
    if bad is not None:
        sys.exit(f"{seeds}: row {bad + 1} has {len(rows[bad])} fields, expected "
                 "3 (lon lat depth)")
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "w") as f:
        for r, w in zip(rows, seed_weights(len(rows))):
            f.write(f"{r[0]} {r[1]} {r[2]} 0 {w:.9g}\n")
    os.replace(tmp, out)
    return len(rows)


def ensure_store_scalars(store: Path, zoom: int, n_rec: int) -> None:
    """Add synthetic 3-D ``thetao`` and ``so`` arrays to ``store`` when absent.

    Same shape ``(n_rec, K, npix)``, chunking, wet mask and ``K - 1`` mid-layer
    layout (last level NaN) as ``uo`` / ``vo`` in :func:`run_bench.build_store`.
    """
    import healpy as hp
    import numpy as np
    import zarr
    from kelp.core.rotation import FESOM2_ANGLES, euler_matrix, rotate_lonlat

    root = zarr.open_group(str(store), mode="r+")
    if ("thetao" in root and "so" in root
            and root["thetao"].shape[0] == n_rec
            and root["so"].shape[0] == n_rec):
        return
    nside = 1 << zoom
    npix = hp.nside2npix(nside)
    lon, lat = hp.pix2ang(nside, np.arange(npix), nest=True, lonlat=True)
    R = euler_matrix(*FESOM2_ANGLES)
    _, rlat = rotate_lonlat(lon, lat, R)
    wet = np.abs(rlat) <= run_bench.WET_CAP_DEG
    k = len(K_INTERFACES)
    z_mid = 0.5 * (np.asarray(K_INTERFACES[:-1]) + np.asarray(K_INTERFACES[1:]))
    cos2 = (np.cos(np.deg2rad(lat[wet])) ** 2).astype(np.float32)
    specs = (
        ("thetao", "degC",
         (2.0 + 20.0 * np.exp(-z_mid / 600.0).astype(np.float32)[:, None] * cos2[None, :]),
         np.float32(0.1)),
        ("so", "psu",
         (34.5 + 1.0 * np.exp(-z_mid / 1000.0).astype(np.float32)[:, None] * cos2[None, :]),
         np.float32(0.01)),
    )
    for name, unit, base, drift in specs:
        arr = root.create_array(
            name, shape=(n_rec, k, npix), dtype="float32",
            chunks=(1, k, min(npix, 1 << 20)),
            dimension_names=("time", "level", "value"),
            overwrite=True)
        arr.attrs["_ARRAY_DIMENSIONS"] = ["time", "level", "value"]
        arr.attrs["units"] = unit
        for ti in range(n_rec):
            plane = np.full((k, npix), np.nan, dtype=np.float32)
            plane[: k - 1, wet] = base + drift * np.float32(ti)
            arr[ti] = plane


def write_field_file(out: Path) -> None:
    """Write the synthetic 0.25-degree global lon-lat field for ``field_events``."""
    import numpy as np
    import xarray as xr

    lon_spec = FIELD_GRID_SPEC["lonlat"]["lon"]
    lat_spec = FIELD_GRID_SPEC["lonlat"]["lat"]
    lon_c = np.arange(lon_spec[0], lon_spec[1], lon_spec[2], dtype=np.float64) + 0.5 * lon_spec[2]
    lat_c = np.arange(lat_spec[0], lat_spec[1], lat_spec[2], dtype=np.float64) + 0.5 * lat_spec[2]
    lon_r = np.deg2rad(lon_c)[None, :]
    lat_r = np.deg2rad(lat_c)[:, None]
    vals = (0.55 * np.sin(24.0 * lat_r) + 0.45 * np.sin(36.0 * lon_r)).astype(np.float32)
    ds = xr.Dataset(
        {FIELD_VAR: (("lat", "lon"), vals)},
        coords={"lat": ("lat", lat_c), "lon": ("lon", lon_c)},
    )
    tmp = out.with_name(out.stem + ".part.nc")
    ds.to_netcdf(tmp)
    os.replace(tmp, out)


def write_reference_file(out: Path) -> None:
    """Write the synthetic mean-velocity reference on ``hp128`` and depth bins ``z``."""
    import healpy as hp
    import numpy as np
    import xarray as xr
    from kelp.core.rotation import FESOM2_ANGLES, euler_matrix, unrotate_vectors

    nside = int(DEFINITIONS["grids"][GRID]["healpix"])
    npix = hp.nside2npix(nside)
    n_layers = len(DEFINITIONS["depth_bins"]["z"]) - 1
    lon, lat = hp.pix2ang(nside, np.arange(npix), nest=True, lonlat=True)
    R = euler_matrix(*FESOM2_ANGLES)
    u0, v0 = unrotate_vectors(np.full(npix, 0.25), np.zeros(npix), lon, lat, R)
    scale = np.linspace(1.0, 0.7, n_layers, dtype=np.float32)[:, None]
    u_mean = scale * u0.astype(np.float32)[None, :]
    v_mean = scale * v0.astype(np.float32)[None, :]
    ds = xr.Dataset(
        {REF_U: (("layer", "cell"), u_mean), REF_V: (("layer", "cell"), v_mean)},
    )
    tmp = out.with_name(out.stem + ".part.nc")
    ds.to_netcdf(tmp)
    os.replace(tmp, out)


def write_groups_file(out: Path, n_particles: int) -> None:
    """Write the synthetic per-particle groups file (``particle index % 8``)."""
    import numpy as np
    import xarray as xr

    particles = np.arange(int(n_particles), dtype=np.int64)
    groups = (particles % GROUPS_COUNT).astype(np.int32)
    ds = xr.Dataset(
        {"particle": ("row", particles), GROUPS_VAR: ("row", groups)},
        attrs={"group_values": np.unique(groups).astype(np.int32)},
    )
    tmp = out.with_name(out.stem + ".part.nc")
    ds.to_netcdf(tmp)
    os.replace(tmp, out)


def _needs(keys: list) -> set[str]:
    """The union of definition needs for the item keys ``keys``."""
    return {n for k, _, needs in ITEMS if k in keys for n in needs}


def _section(keys: list, weighted: bool = False,
             field_file: Path | None = None,
             ref_file: Path | None = None,
             groups_file: Path | None = None) -> dict:
    """The ``statistics:`` section of the items ``keys`` (only the definitions
    they reference); with ``weighted``, every item gets ``weighted: true`` and
    the section ``statistics.weights``."""
    chosen = [(item, needs) for k, item, needs in ITEMS if k in keys]
    all_needs = {n for _, needs in chosen for n in needs}
    sec: dict = {}
    if "variables" in all_needs:
        sec["variables"] = list(SCALAR_VARS)
    quants: dict = {}
    if "quantities" in all_needs:
        quants.update({k: dict(v) for k, v in SCALAR_QUANTITIES.items()})
    if "field_quantity" in all_needs:
        quants.update({k: dict(v) for k, v in FIELD_QUANTITY.items()})
    if quants:
        sec["quantities"] = quants
    grids: dict = {}
    if "grids" in all_needs:
        grids[GRID] = DEFINITIONS["grids"][GRID]
    if "field_grid" in all_needs:
        grids[FIELD_GRID] = FIELD_GRID_SPEC
    if grids:
        sec["grids"] = grids
    for name in ("labels", "depth_bins", "windows", "age_bins", "cohorts"):
        if name in all_needs:
            sec[name] = DEFINITIONS[name]
    if "groups" in all_needs:
        if groups_file is None:
            raise ValueError("groups_file is required for grouped runs")
        sec["groups"] = {"file": str(groups_file), "var": GROUPS_VAR}
    if "classes" in all_needs:
        sec["classes"] = dict(CLASSES)
    if "end_record" in all_needs:
        sec["end_record"] = True
    if "fields" in all_needs:
        if field_file is None:
            raise ValueError("field_file is required for runs with a field")
        sec["fields"] = {FIELD_NAME: {"grid": FIELD_GRID,
                                      "file": str(field_file),
                                      "var": FIELD_VAR}}
    if "references" in all_needs:
        if ref_file is None:
            raise ValueError("ref_file is required for runs with a reference")
        sec["references"] = {REF_NAME: {"grid": GRID, "depth_bins": "z",
                                        "file": str(ref_file),
                                        "u": REF_U, "v": REF_V}}
    if weighted:
        sec["weights"] = {"quantum": WEIGHT_QUANTUM, "units": WEIGHT_UNITS}
        chosen = [(dict(item, weighted=True), needs) for item, needs in chosen]
    sec["items"] = [item for item, _ in chosen]
    return sec


def _describe(run: str) -> str:
    base = "a" if run == REPEAT else run
    keys = RUNS[base]
    if not keys:
        return "none (the benchmark)" + (", repeated" if run == REPEAT else "")
    if base == "k6":
        return f"sums (every {SUMS_EVERY_STEPS} steps)"
    if base == "l":
        return "fronts (field_events)"
    if base == "ls":
        return "fronts (field_events + 2% stream)"
    if base == "m":
        return "all five (section with log_properties)"
    if base == "rg":
        return f"map (by group, {GROUPS_COUNT} groups)"
    if base == "u":
        return "k6 + l + m + n + o"
    if base == "p":
        return "along_path + end record"
    if base == "q":
        return "snapshots (per_particle)"
    if base == "r":
        return f"map (by class, {CLASSES['count']} classes)"
    if base == "v":
        return "budget (daily windows, by cohort)"
    names = [item["name"] for k, item, _ in ITEMS if k in keys]
    if set(FIVE) <= set(keys):
        names = ["all five"] + [item["name"] for k, item, _ in ITEMS
                                if k in keys and k not in FIVE]
    return " + ".join(names) + (", weighted" if base in WEIGHTED else "")


def _snapshot_steps() -> list:
    """The step ends ``n_k`` of :data:`SNAPSHOT_AGES` (the engine's rule:
    whole, distinct steps of ``DT``; a ``ValueError`` otherwise)."""
    from kelp.statistics.config import snapshot_steps
    return list(snapshot_steps(SNAPSHOT_AGES, DT, "SNAPSHOT_AGES"))


# ---------------------------------------------------------------------------
# Machine and configuration
# ---------------------------------------------------------------------------

def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, timeout=5)
        if out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _machine() -> str:
    """OS, architecture, CPU model, logical CPUs and memory (no host name)."""
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        mem_s = f", {mem:.0f} GB"
    except (ValueError, OSError, AttributeError):
        mem_s = ""
    return (f"{platform.system()} {platform.machine()}; cpu {_cpu_model()} "
            f"({os.cpu_count()} logical CPUs{mem_s})")


def _commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short",
                              "HEAD"], capture_output=True, text=True,
                             timeout=10)
        sha = out.stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "-C", str(REPO), "status",
                                "--porcelain", "--", "src"],
                               capture_output=True, text=True, timeout=10)
        return sha + ("+dirty-src" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def _affinity() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:          # not on Linux
        return os.cpu_count() or 0


def _config_text(store: Path, seeds: Path, out: Path, steps: int,
                 keys: list, rotated: bool = True,
                 weighted: bool = False,
                 field_file: Path | None = None,
                 ref_file: Path | None = None,
                 groups_file: Path | None = None) -> str:
    """The benchmark's configuration (``run_bench.py``, key for key) plus the
    ``statistics:`` section of ``keys`` (none for an empty list; weighted
    items with ``weighted``, whose ``seeds`` then carry the weight column).
    With ``rotated=False`` the ``mesh.rotation`` line is left out: the same
    flow, tracked in the geographic frame."""
    text = f"""\
mode:
  Fdrift2D: false
  Fdrift3D: true
  time_dir: 1.0
numerics:
  dt: {DT}
  integrator: rk2
  temporal_interp: true
  uv_interp: barycentric
  w_interp: barycentric
  output_freq: {steps}
mesh:
  type: healpix
  meshpath: {store}
{"  rotation: fesom2" + chr(10) if rotated else ""}  levels: {K_INTERFACES}
data:
  ncinput: {store}
  inicloud: {seeds}
  output_path: {out}
time:
  start_time_idx: 0
  n_steps: {steps}
"""
    if keys:
        import yaml
        text += yaml.safe_dump(
            {"statistics": _section(keys, weighted, field_file=field_file,
                                    ref_file=ref_file,
                                    groups_file=groups_file)},
            sort_keys=False, default_flow_style=None, width=100)
    return text


# ---------------------------------------------------------------------------
# One run (the child process)
# ---------------------------------------------------------------------------

#: The verbose step line: alive=A/T ... <total>ms  (io= step= [beach=] [stat=] rec=)
STEP_RE = re.compile(
    r"^\s*step\s+\d+/\d+\s.*?alive=(\d+)/(\d+).*?\s([\d.]+)ms\s+"
    r"\(io=([\d.]+) step=([\d.]+)(?: beach=[\d.]+)?(?: stat=([\d.]+))?"
    r" rec=([\d.]+)\)", re.M)


def _tail(values: list) -> list:
    """The steps of the benchmark's steady rule: the last five (with fewer
    than five, every step but the first)."""
    return values[-5:] if len(values) >= 5 else values[1:]


def _steady(values: list) -> float:
    """The benchmark's steady rule: the mean over :func:`_tail`."""
    tail = _tail(values)
    return sum(tail) / len(tail)


def child(run: str, config: Path, steps: int) -> int:
    import io
    import resource
    from contextlib import redirect_stdout

    import numba
    import numpy as np
    import kelp
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking

    print(f"[statcost] run {run}: numba.get_num_threads() = "
          f"{numba.get_num_threads()}, len(os.sched_getaffinity(0)) = "
          f"{_affinity()}, os.cpu_count() = {os.cpu_count()}", flush=True)
    print(f"[statcost] numpy threads: "
          + ", ".join(f"{k}={os.environ.get(k)}" for k in NUMPY_ENV)
          + f"; kelp from {Path(kelp.__file__).parent}", flush=True)
    print(f"[statcost] machine: {_machine()}; python "
          f"{platform.python_version()}, numpy {np.__version__}, "
          f"numba {numba.__version__}", flush=True)

    cfg = load_config(config)
    out = Path(cfg.data.output_path)
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(out.with_name(f"{out.stem}_stats.zarr"), ignore_errors=True)
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            buf.write(s)
            sys.__stdout__.write(s)
            return len(s)

    t0 = time.perf_counter()
    with redirect_stdout(Tee()):
        run_tracking(cfg, output_path=str(out), verbose=True)
    wall = time.perf_counter() - t0
    rows = STEP_RE.findall(buf.getvalue())
    if len(rows) != steps:
        sys.exit(f"[statcost] run {run}: {len(rows)} step lines, expected "
                 f"{steps} (did the store's records run out?)")
    particles = {int(r[1]) for r in rows}
    if len(particles) != 1:
        sys.exit(f"[statcost] run {run}: particle totals differ: {particles}")
    col = list(zip(*rows))
    total = [float(v) for v in col[2]]
    has_stat = all(v != "" for v in col[5])
    res = {
        "run": run, "particles": particles.pop(),
        "alive_last": int(rows[-1][0]),
        "numba_threads": numba.get_num_threads(), "affinity": _affinity(),
        "steps": len(rows), "total_ms": total,
        "total": _steady(total),
        "io": _steady([float(v) for v in col[3]]),
        "step": _steady([float(v) for v in col[4]]),
        "stat": _steady([float(v) for v in col[5]]) if has_stat else None,
        "stat_ms": [float(v) for v in col[5]] if has_stat else None,
        "rec": _steady([float(v) for v in col[6]]),
        "wall_s": wall,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        // (1024 if sys.platform == "darwin" else 1),
    }
    if "k6" in RUNS.get(run, ()):
        from kelp.statistics.read import open_statistics
        st = open_statistics(out.with_name(f"{out.stem}_stats.zarr"))
        res["sample_phase"] = int(st.items["sums"].attrs.get("sample_phase", 0))
    print(f"[statcost] run {run}: {res['particles']:,} particles, "
          f"total steady step {res['total']:.1f} ms", flush=True)
    print(RESULT_TAG + json.dumps(res), flush=True)
    return 0


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------

def _run_child(run: str, cfg: Path, log: Path, steps: int, env: dict) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", run,
           "--config", str(cfg), "--steps", str(steps)]
    with open(log, "w") as f:
        rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL).returncode
    text = log.read_text()
    if rc != 0:
        sys.exit(f"run {run} failed (exit {rc}); see {log}:\n"
                 + "\n".join(text.splitlines()[-15:]))
    for line in text.splitlines():
        if line.startswith(RESULT_TAG):
            return json.loads(line[len(RESULT_TAG):])
    sys.exit(f"run {run}: no result line in {log}")


def _table(results: dict) -> str:
    base = results.get("a")
    head = ("| run | statistics | total steady step [ms] | slowdown vs (a) "
            "| step= [ms] | stat= [ms] | (T - T_a) / particle-step [ns] "
            "| stat= / particle-step [ns] | peak RSS [GB] | run wall [s] |")
    lines = [head, "|" + "---|" * 10]
    for run, r in results.items():
        p = r["particles"]
        if base is not None:
            d = r["total"] - base["total"]
            slow = f"{100.0 * d / base['total']:+.1f} %"
            per = f"{d * 1e6 / p:.1f}"
        else:
            slow = per = "–"
        stat = "–" if r["stat"] is None else f"{r['stat']:.1f}"
        stat_p = "–" if r["stat"] is None else f"{r['stat'] * 1e6 / p:.1f}"
        label = "(a) again" if run == REPEAT else f"({run})"
        lines.append(
            f"| {label} | {_describe(run)} | {r['total']:.1f} | {slow} "
            f"| {r['step']:.1f} | {stat} | {per} | {stat_p} "
            f"| {r['peak_rss_kb'] / 1024 ** 2:.2f} | {r['wall_s']:.0f} |")
    return "\n".join(lines)


def _snapshot_split(results: dict, steps: int) -> list:
    """One line per run with a ``snapshots`` or ``age_moments`` item: its
    ``stat=`` over the steady steps that end at an age (every particle binned
    or sampled) and over the other steady steps (only the age test)."""
    ages = set(_snapshot_steps())
    tail = _tail(list(range(1, steps + 1)))      # step n ends at age n * DT
    at = [n for n in tail if n in ages]
    other = [n for n in tail if n not in ages]
    lines = []
    for run, r in results.items():
        rkeys = RUNS["a" if run == REPEAT else run]
        if not AGE_KEYS & set(rkeys) or not r["stat_ms"]:
            continue

        def part(ns):
            if not ns:
                return "none"
            mean = sum(r["stat_ms"][n - 1] for n in ns) / len(ns)
            return (f"n = {', '.join(map(str, ns))}: stat= {mean:.1f} ms "
                    f"({mean * 1e6 / r['particles']:.1f} ns per particle)")
        lines.append(f"- ({run}) {_describe(run)}, steady steps ending at an "
                     f"age, {part(at)}; the other steady steps, {part(other)}")
    return lines


def _every_steps_split(results: dict, steps: int) -> list:
    """One line per run containing ``k6`` (``every_steps: 6``): its ``stat=``
    over the steady steps that are sampled and over the other steady steps."""
    tail = _tail(list(range(1, steps + 1)))
    lines = []
    for run, r in results.items():
        rkeys = RUNS["a" if run == REPEAT else run]
        if "k6" not in rkeys or not r["stat_ms"]:
            continue
        phase = int(r.get("sample_phase", 0))
        sampled = [n for n in tail if (phase + n) % SUMS_EVERY_STEPS == 0]
        other = [n for n in tail if (phase + n) % SUMS_EVERY_STEPS != 0]

        def part(ns):
            if not ns:
                return "none"
            mean = sum(r["stat_ms"][n - 1] for n in ns) / len(ns)
            return (f"n = {', '.join(map(str, ns))}: stat= {mean:.1f} ms "
                    f"({mean * 1e6 / r['particles']:.1f} ns per particle)")
        lines.append(f"- ({run}) {_describe(run)}, sampled steady steps, "
                     f"{part(sampled)}; skipped steady steps, {part(other)}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zoom", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--threads", type=int, default=None,
                    help="numba threads (default: NUMBA_NUM_THREADS or the "
                         "CPU count)")
    ap.add_argument("--workdir", default=None,
                    help="where store, seeds, outputs and logs live "
                         "(default: a new directory under .tmp/; pass the "
                         "benchmark's directory to reuse its store)")
    ap.add_argument("--runs", default=",".join(RUN_ORDER + [REPEAT]),
                    help="comma-separated runs among a-j, k, k6, l, ls, m, "
                         "n, o, rg, u, p, q, r, v and a2 (default: all, a2 = "
                         "run (a) again at the end)")
    ap.add_argument("--no-rotation", action="store_true",
                    help="track in the geographic frame (no mesh.rotation): "
                         "the statistics then need no conversion of the "
                         "positions to geographic coordinates")
    ap.add_argument("--no-warmup", action="store_true",
                    help="skip the warm-up process (only when the Numba "
                         "cache is known to be warm)")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--config", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child is not None:
        return child(args.child, Path(args.config), args.steps)

    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    bad = [r for r in runs if r not in RUNS and r != REPEAT]
    if bad:
        ap.error(f"unknown runs {bad}; valid: {', '.join(RUN_ORDER)}, {REPEAT}")
    if args.steps < 2:
        ap.error("--steps must be at least 2 (the steady rule needs a tail)")
    try:                         # the ages of the snapshots item: whole steps
        snap_steps = _snapshot_steps()
    except ValueError as e:
        ap.error(f"the snapshots item of this script: {e}")
    reached = [n for n in snap_steps if n <= args.steps]
    if not reached and any(AGE_KEYS & set(RUNS[r])
                           for r in runs if r != REPEAT):
        ap.error(f"no age of the snapshots / age_moments item is reached "
                 f"within --steps {args.steps}: the first is reached at "
                 f"step {snap_steps[0]}")
    weighted_runs = any(r in WEIGHTED for r in runs)
    active_keys = [k for r in runs if r != REPEAT for k in RUNS[r]]
    active_needs = _needs(active_keys)
    needs_scalars = "variables" in active_needs
    needs_field = "fields" in active_needs
    needs_ref = "references" in active_needs
    needs_groups = "groups" in active_needs
    threads = args.threads or int(os.environ.get(
        "NUMBA_NUM_THREADS", 0)) or (os.cpu_count() or 4)
    env = dict(os.environ, NUMBA_NUM_THREADS=str(threads), **NUMPY_ENV)

    if not args.workdir:
        (REPO / ".tmp").mkdir(exist_ok=True)
    work = Path(args.workdir).resolve() if args.workdir else Path(
        tempfile.mkdtemp(prefix="kelp_statcost_", dir=str(REPO / ".tmp")))
    work.mkdir(parents=True, exist_ok=True)
    # the benchmark's three daily records cover 8 steps of 6 h; more steps
    # need more records (a store of its own name, built by the same code)
    n_rec = max(run_bench.N_SNAPSHOTS,
                math.ceil(args.steps * DT / RECORD_DT) + 1)
    suffix = "" if n_rec == run_bench.N_SNAPSHOTS else f"_t{n_rec}"
    store = work / f"bench_z{args.zoom}{suffix}.zarr"
    seeds = work / f"bench_seeds_z{args.zoom}.dat"

    t0 = time.time()
    built_store = False
    if not (store / "zarr.json").exists() and \
            not (store / ".zgroup").exists():
        print(f"building synthetic store (zoom {args.zoom}, {n_rec} records)"
              " ...", flush=True)
        run_bench.N_SNAPSHOTS, keep = n_rec, run_bench.N_SNAPSHOTS
        try:
            build_store(store, args.zoom)
        finally:
            run_bench.N_SNAPSHOTS = keep
        built_store = True
    if built_store or needs_scalars:
        ensure_store_scalars(store, args.zoom, n_rec)
    if not seeds.exists():
        print("seeding ...", flush=True)
        n = write_seeds(store, seeds, args.zoom)
    else:
        n = sum(1 for _ in open(seeds))
    # the weighted runs: a copy of the seeds with a weight column (rebuilt
    # every time, so it always follows seed_weights and the current seeds)
    wseeds = work / f"statcost_seeds_z{args.zoom}_weighted.dat"
    if weighted_runs:
        print("writing the weighted seed file ...", flush=True)
        if write_weighted_seeds(seeds, wseeds) != n:
            sys.exit(f"{wseeds}: row count differs from {seeds}")
    field_file = work / f"statcost_field_{FIELD_GRID}.nc"
    if needs_field:
        print("writing the synthetic field file ...", flush=True)
        write_field_file(field_file)
    ref_file = work / f"statcost_ref_{GRID}.nc"
    if needs_ref:
        print("writing the synthetic reference file ...", flush=True)
        write_reference_file(ref_file)
    groups_file = work / f"statcost_groups_z{args.zoom}.nc"
    if needs_groups:
        print("writing the synthetic groups file ...", flush=True)
        write_groups_file(groups_file, n)
    print(f"store: {store.name}  seeds: {n:,}  threads: {threads}  "
          f"steps: {args.steps}", flush=True)

    frame = "_norot" if args.no_rotation else ""

    def prepare(run: str, keys: list, weighted: bool = False) -> tuple:
        """Configuration and log of ``run`` with item keys ``keys``."""
        out = work / f"statcost_out_z{args.zoom}{frame}_{run}.zarr"
        cfg = work / f"statcost_z{args.zoom}{frame}_{run}.yaml"
        cfg.write_text(_config_text(store, wseeds if weighted else seeds, out,
                                    args.steps, keys,
                                    rotated=not args.no_rotation,
                                    weighted=weighted,
                                    field_file=field_file,
                                    ref_file=ref_file,
                                    groups_file=groups_file))
        return cfg, work / f"statcost_z{args.zoom}{frame}_{run}.log"

    if not args.no_warmup:
        warmups: list[tuple[str, str, list, bool]] = []
        has_extended = any(r in EXTENDED_STATS for r in runs)
        table_runs = [r for r in runs if r in TABLE_STATS]
        if any(r in BASE_STATS for r in runs) or not (
                weighted_runs or has_extended or needs_groups or table_runs):
            warmups.append(("warmup", _describe("j"), RUNS["j"], False))
        if weighted_runs:
            warmups.append(("warmup_weighted", _describe("i"), RUNS["i"], True))
        if has_extended:
            wkeys: list[str] = []
            if any("k" in RUNS[r] or "k6" in RUNS[r]
                   for r in runs if r != REPEAT):
                wkeys.append("k")
            if any("ls" in RUNS[r] for r in runs if r != REPEAT):
                wkeys.append("ls")
            elif any("l" in RUNS[r] for r in runs if r != REPEAT):
                wkeys.append("l")
            if any("fp" in RUNS[r] for r in runs if r != REPEAT):
                wkeys.extend(FIVE_PROPS)
            if any("n" in RUNS[r] for r in runs if r != REPEAT):
                wkeys.append("n")
            if any("o" in RUNS[r] for r in runs if r != REPEAT):
                wkeys.append("o")
            warmups.append(("warmup_sampled", "extended items", wkeys, False))
        if needs_groups:
            warmups.append(("warmup_groups", _describe("rg"),
                            RUNS["rg"], False))
        if table_runs:
            # the requested items among (p), (q), (r) and (v) in one section
            # (distinct names), so no measured process holds their
            # compilation in its time or peak memory
            tkeys = [k for k in RUN_ORDER if k in table_runs]
            warmups.append(("warmup_tables",
                            "items of " + ", ".join(f"({k})" for k in tkeys),
                            tkeys, False))
        for name, label, wkeys, wflag in warmups:
            print(f"warm-up process ({label}; compiles into the "
                  "Numba cache, timings discarded) ...", flush=True)
            _run_child(name, *prepare(name, wkeys, weighted=wflag),
                       args.steps, env)

    results = {}
    for run in runs:
        base = "a" if run == REPEAT else run
        cfg, log = prepare(run, RUNS[base], weighted=base in WEIGHTED)
        print(f"run ({run}) {_describe(run)} ...", flush=True)
        r = _run_child(run, cfg, log, args.steps, env)
        results[run] = r
        stat = "" if r["stat"] is None else f", stat= {r['stat']:.1f} ms"
        print(f"  {r['particles']:,} particles, numba threads "
              f"{r['numba_threads']}, affinity {r['affinity']}: total steady "
              f"step {r['total']:.1f} ms{stat}  ({r['wall_s']:.0f} s)",
              flush=True)

    first = next(iter(results.values()))
    machine = f"{_machine()}; python {platform.python_version()}"
    lines = [
        f"## statistics cost: zoom {args.zoom}, {first['particles']:,} "
        f"particles, {args.steps} steps, {threads} threads",
        "",
        f"- machine: {machine}",
        f"- commit: {_commit()}",
        f"- inside each run: numba threads "
        f"{sorted({r['numba_threads'] for r in results.values()})}, "
        f"affinity {sorted({r['affinity'] for r in results.values()})}, "
        + ", ".join(f"{k}={v}" for k, v in NUMPY_ENV.items()),
        f"- workload: run_bench.py configuration (rk2 + temporal "
        f"interpolation + barycentric, "
        f"{'geographic frame' if args.no_rotation else 'rotated frame'}), "
        f"store {store.name}; "
        f"steady = mean of the last five steps; every run a fresh process "
        f"after a warm-up process",
    ]
    if any(AGE_KEYS & set(RUNS["a" if r == REPEAT else r]) for r in results):
        lines.append(
            f"- ages (snapshots / age_moments): {SNAPSHOT_AGES} days end at "
            f"steps {snap_steps} (dt {DT:.0f} s, every particle released at "
            f"the start); {len(reached)} of them within {args.steps} steps, "
            f"{sum(n in snap_steps for n in _tail(list(range(1, args.steps + 1))))}"
            f" in the steady window")
    if weighted_runs:
        lines.append(
            f"- weights: {wseeds.name}, the seeds with a fifth column "
            f"10 ** (1 + sin(2 pi i / 1000)) for row i (1 to 100), quantum "
            f"{WEIGHT_QUANTUM:g} {WEIGHT_UNITS}")
    if any("k" in RUNS["a" if r == REPEAT else r]
           or "k6" in RUNS["a" if r == REPEAT else r] for r in results):
        lines.append(
            f"- sums: quantities {', '.join(SUMS_QUANTITIES)}, eddy products "
            f"u_eddy^2, v_eddy^2, u_eddy*v_eddy against {ref_file.name}")
    if any("l" in RUNS["a" if r == REPEAT else r]
           or "ls" in RUNS["a" if r == REPEAT else r] for r in results):
        lines.append(
            f"- field_events: {field_file.name} ({FIELD_GRID}, 0.25 deg), "
            f"{len(FIELD_LEVELS)} levels, {len(FIELD_HOLDS)} holds, "
            f"log_properties {', '.join(SCALAR_VARS)}")
    if any("n" in RUNS["a" if r == REPEAT else r] for r in results):
        lines.append(
            f"- regions: {len(BOXES)} ocean boxes on {GRID}, by daily "
            f"window, per_particle=true, log=true")
    if any("o" in RUNS["a" if r == REPEAT else r] for r in results):
        lines.append(
            f"- age_moments: all blocks (displacement, across {FIELD_NAME} "
            f"from {field_file.name}, velocity against {ref_file.name}, "
            f"davis), by cohort")
    if needs_groups:
        lines.append(
            f"- groups: {groups_file.name}, {GROUPS_COUNT} groups "
            f"(particle index % {GROUPS_COUNT})")
    if "p" in results:
        lines.append(
            f"- along_path: path_length, extrema {ALONG_PATH_EXTREMA}, exposure "
            f"on {len(BOXES)} ocean boxes with decays {EXPOSURE_DECAYS} per day, "
            f"surface_contact depth {CONTACT_DEPTH:g} m; end_record: true")
    if "r" in results:
        lines.append(
            f"- classes: count {CLASSES['count']}, seed {CLASSES['seed']}")
    if "v" in results:
        lines.append("- budget: by window (daily) and cohort")
    lines += ["", _table(results), ""]
    split = _snapshot_split(results, args.steps) + _every_steps_split(results, args.steps)
    if split:
        lines += split + [""]
    report = "\n".join(lines)
    print("\n" + report)
    subset = "" if runs == RUN_ORDER + [REPEAT] else "_" + "".join(runs)
    path = work / f"statistics_cost_z{args.zoom}{frame}_{threads}t{subset}.md"
    path.write_text(report)
    print(f"table written to {path}")
    print(f"total wall (incl. build and warm-up): {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
