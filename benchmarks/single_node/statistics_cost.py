#!/usr/bin/env python3
"""Step cost of the in-run statistics (the ``statistics:`` section).

Runs the configuration of the single-node benchmark (``run_bench.py``: the
synthetic 3-D HEALPix store, particles at every wet pixel on two depth
horizons, fused RK2 + temporal interpolation + barycentric u/v and W,
rotated frame, z-levels, trajectory output as the benchmark writes it)
without statistics and with them, and reports what the statistics add to
the step time.  Seven runs:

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
     the ocean boxes (``area``), by label, direction and window.

A last run repeats (a): the difference between the two (a) runs is the
noise of the measurement.

Method: the store and the seeds are those of ``run_bench.py`` (imported,
same files in the same work directory, reused when present; for more steps
than its three daily records cover, the store is built with more records
under its own name).  Every run is a fresh process with the same
environment (``NUMBA_NUM_THREADS`` from ``--threads``, ``OMP_NUM_THREADS``
/ ``OPENBLAS_NUM_THREADS`` / ``MKL_NUM_THREADS`` = 1 for the numpy side),
so no run inherits the heap, the caches or the thread pool of another; a
warm-up process with the full set runs first and is discarded, so every
compiled kernel is in Numba's on-disk cache before the timed runs (set
``NUMBA_CACHE_DIR`` to a private directory when another process compiles
the same kernels).  Each process prints its Numba thread count, its CPU
affinity and the particle count of its run.

Metric, per run, from the verbose step lines of the run: the total steady
step time = the mean over the last five steps of the whole per-step time
the line prints (the comparable number: every phase of the step); the
slowdown ``(T - T_a) / T_a`` against run (a); the ``stat=`` phase (the
statistics hook) and the ``step=`` phase (the integrator: the benchmark's
own steady step) over the same steps; the statistics cost per
particle-step, from the total ``(T - T_a) / particles`` and from the
``stat=`` phase ``stat / particles``; the peak RSS of the process.

Usage::

    python benchmarks/single_node/statistics_cost.py [--zoom 8] [--steps 12]
        [--threads N] [--workdir DIR] [--runs a,b,c,d,e,f,g]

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


#: The five item instances: (run key, item, the definitions it needs).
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
]

DEFINITIONS = {
    "grids": {GRID: {"healpix": 128}},
    "labels": {"ocean": {"grid": GRID, "boxes": BOXES}},
    "depth_bins": {"z": [0.0, 50.0, 200.0, 400.0, 800.0, 1500.0, 4000.0]},
    "windows": {"day": {"every": "1D"}},
    "age_bins": {"daily": {"every_days": 1.0, "max_days": 365.0}},
    "cohorts": {"by": ["release_time", "release_depth"]},
}

RUNS = {"a": [], "b": [k for k, _, _ in ITEMS]}
RUNS.update({k: [k] for k, _, _ in ITEMS})
RUN_ORDER = ["a", "b", "c", "d", "e", "f", "g"]
REPEAT = "a2"                # run (a) again, last: the noise of the measurement


def _section(keys: list) -> dict:
    """The ``statistics:`` section of the items ``keys`` (only the definitions
    they reference)."""
    chosen = [(item, needs) for k, item, needs in ITEMS if k in keys]
    sec: dict = {}
    for name in DEFINITIONS:
        if any(name in needs for _, needs in chosen):
            sec[name] = DEFINITIONS[name]
    sec["items"] = [item for item, _ in chosen]
    return sec


def _describe(run: str) -> str:
    keys = RUNS["a" if run == REPEAT else run]
    if not keys:
        return "none (the benchmark)" + (", repeated" if run == REPEAT else "")
    names = [item["name"] for k, item, _ in ITEMS if k in keys]
    return "all five" if len(names) == len(ITEMS) else " + ".join(names)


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
                 keys: list, rotated: bool = True) -> str:
    """The benchmark's configuration (``run_bench.py``, key for key) plus the
    ``statistics:`` section of ``keys`` (none for an empty list).  With
    ``rotated=False`` the ``mesh.rotation`` line is left out: the same flow,
    tracked in the geographic frame."""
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
        text += yaml.safe_dump({"statistics": _section(keys)},
                               sort_keys=False, default_flow_style=None,
                               width=100)
    return text


# ---------------------------------------------------------------------------
# One run (the child process)
# ---------------------------------------------------------------------------

#: The verbose step line: alive=A/T ... <total>ms  (io= step= [beach=] [stat=] rec=)
STEP_RE = re.compile(
    r"^\s*step\s+\d+/\d+\s.*?alive=(\d+)/(\d+).*?\s([\d.]+)ms\s+"
    r"\(io=([\d.]+) step=([\d.]+)(?: beach=[\d.]+)?(?: stat=([\d.]+))?"
    r" rec=([\d.]+)\)", re.M)


def _steady(values: list) -> float:
    """The benchmark's steady rule: the mean of the last five steps (with
    fewer than five, every step but the first)."""
    tail = values[-5:] if len(values) >= 5 else values[1:]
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
        "rec": _steady([float(v) for v in col[6]]),
        "wall_s": wall,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        // (1024 if sys.platform == "darwin" else 1),
    }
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
                    help="comma-separated runs among a-g and a2 (default: "
                         "all, a2 = run (a) again at the end)")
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
    if not (store / "zarr.json").exists() and \
            not (store / ".zgroup").exists():
        print(f"building synthetic store (zoom {args.zoom}, {n_rec} records)"
              " ...", flush=True)
        run_bench.N_SNAPSHOTS, keep = n_rec, run_bench.N_SNAPSHOTS
        try:
            build_store(store, args.zoom)
        finally:
            run_bench.N_SNAPSHOTS = keep
    if not seeds.exists():
        print("seeding ...", flush=True)
        n = write_seeds(store, seeds, args.zoom)
    else:
        n = sum(1 for _ in open(seeds))
    print(f"store: {store.name}  seeds: {n:,}  threads: {threads}  "
          f"steps: {args.steps}", flush=True)

    frame = "_norot" if args.no_rotation else ""

    def prepare(run: str, keys: list) -> tuple:
        out = work / f"statcost_out_z{args.zoom}{frame}_{run}.zarr"
        cfg = work / f"statcost_z{args.zoom}{frame}_{run}.yaml"
        cfg.write_text(_config_text(store, seeds, out, args.steps, keys,
                                    rotated=not args.no_rotation))
        return cfg, work / f"statcost_z{args.zoom}{frame}_{run}.log"

    if not args.no_warmup:
        print("warm-up process (the full set; compiles into the Numba "
              "cache, timings discarded) ...", flush=True)
        _run_child("warmup", *prepare("warmup", RUNS["b"]), args.steps, env)

    results = {}
    for run in runs:
        cfg, log = prepare(run, RUNS["a" if run == REPEAT else run])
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
        "",
        _table(results),
        "",
    ]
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
