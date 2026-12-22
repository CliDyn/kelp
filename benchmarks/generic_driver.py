#!/usr/bin/env python3
"""Step timings of the generic RK driver (velocity terms) against today's step.

One integrator step on one particle state, timed for four variants:

- ``today``: the step function without velocity terms (the row's reference
  family, chosen by the step function's own dispatch);
- ``unfused``: today's unfused function of the integrator
  (``_rk2_step_unfused`` / ``_rk4_step_unfused``) forced on the same state;
- ``generic_zero``: the step function with ``terms=`` holding the
  conformance ``velocity_add`` module of the tests (``tests/_stage_probe.py``)
  with a zero term (``const_u = const_v = 0``): the generic driver, every
  stage's add driver run, the bytes of ``today``;
- ``generic_term``: the same module with a windage-like term
  ``du = alpha·(u10 − u_base)`` (``alpha = 0.03``, ``relative``) read from an
  active latitude-longitude (``cf_latlon``) stream at every stage: a global
  0.25-degree grid with two records of a smooth synthetic wind, sampled at
  each stage position and time (un-rotated and rotated back in a rotated
  frame).

The rows (``--row``):

- ``3d_rk2_fused``: the synthetic 3-D HEALPix store of the single-node
  benchmark (``single_node/run_bench.py:build_store``, built once per zoom in
  ``--workdir``), RK2, barycentric u/v and w on node velocities; reference
  family ``rk2_3d_bary_tinterp`` (fused);
- ``3d_rk4_unfused``: the same store, RK4 (3-D RK4 has no fused kernel; the
  reference is the unfused function);
- ``fesom2_rk4_fused``: the mesh of a FESOM2 ``fesom.mesh.diag.nc``
  (``--fesom2-mesh``, default ``$KELP_TEST_NATIVE_DATA/fesom.mesh.diag.nc``;
  the mesh only) with synthetic element-layout u, v (the layout the leastsq
  families read), RK4, leastsq; reference family ``rk4_2d_ls_tinterp``.

Every step starts a quarter into a daily record interval (``dt`` = 6 h,
``alpha0 = 0.25``) with a fresh ``LazyLerpField`` per call, so the unfused
paths pay their whole-field stage blends as in a run.  The mesh is set up as
a run sets it (exact nearest-node anchors, the occupancy grid-hash cell rule,
``--rotation``).  Particles: ``--particles`` positions near wet nodes, inside
the mesh, at 10-1000 m in 3-D; ``random`` keeps the generation order,
``sorted`` orders them by the HEALPix NEST cell at nside 64 with depth second
(the key of ``utils/sort_seeds.py``).

Per cell (seed order x thread count): one call of each variant (the first
cell's calls are the compile time, recorded once), byte checks on those
outputs (``generic_zero`` = ``today``; ``generic_term`` moves the particles;
``unfused`` = ``today`` reported), ``--warmup`` further calls, then
``--repeats`` timed calls round-robin over the variants; medians, quartiles,
min, max, the ratios to ``today`` and to ``unfused``, thread-microseconds
per particle, and for each generic variant whether its median exceeds the
unfused one.  The result JSON is rewritten after every cell.

Usage::

    python benchmarks/generic_driver.py --row 3d_rk2_fused --zoom 9 \\
        --particles 1000000 --seeds sorted random --threads 8 32 128 \\
        --repeats 20 --out result.json [--workdir DIR] [--rotation fesom2]

``NUMBA_NUM_THREADS`` must be at least the largest ``--threads`` value (the
script sets it when it is unset).  Synthetic data only, except the FESOM2
row's mesh file.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO) not in sys.path:          # the conformance module (tests/_stage_probe.py)
    sys.path.insert(0, str(REPO))

#: row -> (mesh kind, integrator, reference family, uv_interp, w_interp)
ROWS = {
    "3d_rk2_fused": ("healpix3d", "rk2", "rk2_3d_bary_tinterp", "barycentric", "barycentric"),
    "3d_rk4_unfused": ("healpix3d", "rk4", "unfused", "barycentric", "barycentric"),
    "fesom2_rk4_fused": ("fesom2", "rk4", "rk4_2d_ls_tinterp", "leastsq", None),
}
VARIANTS = ("today", "unfused", "generic_zero", "generic_term")
FIELDS = ("lon", "lat", "z", "u", "v", "w", "status", "failure_reason", "nearest_node", "elem")

RECORD_DT = 86400.0         # the synthetic records are daily
DT = 21600.0                # the step
ALPHA0 = 0.25               # the step starts a quarter into the record interval
TERM_ALPHA = 0.03           # the term's coefficient
WIND_RES = 0.25             # the stream's grid, degrees
SORT_NSIDE = 64             # utils/sort_seeds.py default
FESOM2_U = 0.3              # m/s, the synthetic FESOM2 flow


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def stats(xs):
    """``n``, ``median``, ``q1``, ``q3``, ``min``, ``max`` of the samples ``xs``."""
    a = np.asarray(xs, dtype=np.float64)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"n": int(a.size), "median": float(med), "q1": float(q1), "q3": float(q3),
            "min": float(a.min()), "max": float(a.max())}


def seed_order(lon, lat, z, how):
    """The permutation of the seeds for the order ``how``: ``random`` keeps the
    generation order (random in space), ``sorted`` sorts by the NEST cell at
    nside 64 with the depth second (stable), as ``utils/sort_seeds.py``."""
    n = np.asarray(lon).size
    if how == "random":
        return np.arange(n)
    if how != "sorted":
        raise ValueError(f"seed order {how!r}; valid: sorted, random")
    import healpy as hp
    pix = hp.ang2pix(SORT_NSIDE, np.asarray(lon), np.asarray(lat), nest=True, lonlat=True)
    return np.lexsort((np.asarray(z), pix))


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _commit():
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True, timeout=20).stdout.strip()
        return (sha + ("+dirty" if dirty else "")) or None
    except (OSError, subprocess.SubprocessError):
        return None


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.dtype.str, a.view(np.uint8).tobytes()


def _differs(a, b, names=FIELDS):
    """The fields of ``names`` whose bytes differ between two states."""
    out = []
    for name in names:
        va, vb = getattr(a, name, None), getattr(b, name, None)
        if (va is None) != (vb is None):
            out.append(name)
        elif va is not None and _bits(va) != _bits(vb):
            out.append(name)
    return out


# ---------------------------------------------------------------------------
# meshes, fields, seeds
# ---------------------------------------------------------------------------

def _run_bench_module():
    path = REPO / "benchmarks" / "single_node" / "run_bench.py"
    spec = importlib.util.spec_from_file_location("kelp_single_node_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup_mesh(mesh):
    """Exact nearest-node anchors and the occupancy cell rule, as a run sets them."""
    from kelp.core.mesh import apply_grid_hash_cell_rule, set_exact_nearest
    set_exact_nearest(mesh, True)
    apply_grid_hash_cell_rule(mesh, "occupancy")
    return mesh


def _rotation(args):
    return None if args.rotation == "none" else args.rotation


def _healpix_store(args):
    rb = _run_bench_module()
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    store = work / f"generic_driver_z{args.zoom}.zarr"
    if not (store / "zarr.json").exists():
        t = time.time()
        rb.build_store(store, args.zoom)
        print(f"store built (zoom {args.zoom}) in {time.time() - t:.0f} s", flush=True)
    return store, rb.K_INTERFACES


def load_mesh(args):
    """The row's mesh, set up as a run sets it."""
    kind = ROWS[args.row][0]
    if kind == "healpix3d":
        from kelp.core.config import MeshConfig, ModeConfig
        from kelp.readers.healpix import HealpixReader
        store, levels = _healpix_store(args)
        mesh = HealpixReader.load_mesh(
            MeshConfig(type="healpix", meshpath=str(store), levels=list(levels),
                       rotation=_rotation(args)),
            mode_cfg=ModeConfig(Fdrift2D=False, Fdrift3D=True))
        return _setup_mesh(mesh)
    path = args.fesom2_mesh
    if not path:
        native = os.environ.get("KELP_TEST_NATIVE_DATA", "")
        path = str(Path(native) / "fesom.mesh.diag.nc") if native else ""
    if not path or not Path(path).exists():
        raise SystemExit("the fesom2_rk4_fused row needs a FESOM2 mesh file: --fesom2-mesh, "
                         "or KELP_TEST_NATIVE_DATA naming the folder of fesom.mesh.diag.nc")
    from kelp.core.config import MeshConfig
    from kelp.readers import get_reader
    mesh = get_reader("fesom2").load_mesh(
        MeshConfig(type="fesom2", meshpath=str(path), rotation=_rotation(args)))
    return _setup_mesh(mesh)


def _healpix_fields(args, mesh):
    """Records 0 and 1 of the store through the reader (node layout, 3-D)."""
    from kelp.core.config import ModeConfig
    from kelp.readers.healpix import HealpixReader
    store, _levels = _healpix_store(args)
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True)
    ds = HealpixReader.open_dataset(str(store), mode_cfg=mode)
    try:
        return tuple(HealpixReader.read_velocities(ds, ti, mesh, mode_cfg=mode)
                     for ti in (0, 1))
    finally:
        close = getattr(ds, "close", None)
        if close is not None:
            close()


def _element_fields(mesh):
    """Two daily records of a smooth synthetic flow on the elements (2-D, element
    layout, in the mesh's frame): a zonal flow of 0.3 m/s with a +-5 % change
    between the records and meanders of 0.1 m/s."""
    from kelp.core.io import VelocityField
    lon = np.deg2rad(np.asarray(mesh.elem_center_lon, dtype=np.float64))
    lat = np.deg2rad(np.asarray(mesh.elem_center_lat, dtype=np.float64))
    out = []
    for ti in (0, 1):
        u = FESOM2_U * (1.0 + 0.05 * ti) + 0.1 * np.sin(3.0 * lat) * np.cos(2.0 * lon + ti)
        v = 0.1 * np.cos(3.0 * lon - 0.5 * ti) * np.cos(lat)
        out.append(VelocityField(u=u, v=v, eta=np.zeros(mesh.n_nodes), uv_layout="element"))
    return tuple(out)


def load_fields(args, mesh):
    return (_healpix_fields(args, mesh) if ROWS[args.row][0] == "healpix3d"
            else _element_fields(mesh))


def make_seeds(mesh, n, three_d, seed=11):
    """``n`` positions near wet nodes (jitter up to 0.3 of the mean node spacing),
    each inside a mesh element; depths 10-1000 m (above 0.9 of the column) in 3-D."""
    from kelp.core.mesh import find_containing_elements, find_nearest_nodes
    rng = np.random.default_rng(seed)
    nn_all = mesh.nodes_lon.shape[0]
    spacing = np.degrees(np.sqrt(4.0 * np.pi / (1.2 * nn_all)))
    lons, lats = [], []
    have = 0
    for _ in range(50):
        m = int(1.3 * (n - have)) + 16
        idx = rng.integers(0, nn_all, m)
        lat = np.clip(mesh.nodes_lat[idx] + 0.3 * spacing * rng.uniform(-1, 1, m), -89.9, 89.9)
        coslat = np.maximum(np.cos(np.radians(lat)), 0.05)
        lon = mesh.nodes_lon[idx] + 0.3 * spacing * rng.uniform(-1, 1, m) / coslat
        lon = (lon + 180.0) % 360.0 - 180.0
        nn = find_nearest_nodes(mesh, lon, lat)
        _e, ok = find_containing_elements(mesh, lon, lat, nn)
        lons.append(lon[ok])
        lats.append(lat[ok])
        have += int(ok.sum())
        if have >= n:
            break
    if have < n:
        raise SystemExit(f"only {have} of {n} seeds fell inside the mesh")
    lon = np.concatenate(lons)[:n]
    lat = np.concatenate(lats)[:n]
    z = None
    if three_d:
        z = rng.uniform(10.0, 1000.0, n)
        depth = np.asarray(mesh.depth if mesh.depth is not None else [], dtype=np.float64)
        if depth.size == mesh.n_nodes:
            col = np.abs(depth[find_nearest_nodes(mesh, lon, lat)])
            z = np.where(col > 0, np.minimum(z, 0.9 * col), z)
    return lon, lat, z


def make_state(mesh, lon, lat, z):
    from kelp.core.mesh import find_nearest_nodes
    from kelp.core.particles import make_state as _make
    st = _make(lon, lat, z)
    return st.replace(nearest_node=find_nearest_nodes(mesh, lon, lat),
                      failure_reason=np.zeros(lon.size, dtype=np.int8))


# ---------------------------------------------------------------------------
# the velocity terms
# ---------------------------------------------------------------------------

def wind_stream():
    """The ``cf_latlon`` grid and two records of a smooth global wind (u10, v10)."""
    from kelp.readers.streams import LatLonGrid
    lon = np.arange(0.0, 360.0, WIND_RES)
    lat = np.linspace(-90.0, 90.0, int(round(180.0 / WIND_RES)) + 1)
    grid = LatLonGrid(lon=lon, lat=lat, periodic=True, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)
    LON, LAT = np.meshgrid(np.radians(lon), np.radians(lat))
    recs = []
    for k in range(2):
        recs.append({"u10": 8.0 * np.cos(LAT) + 3.0 * np.sin(3.0 * LON + k)
                     - 2.0 * np.sin(4.0 * LAT),
                     "v10": 4.0 * np.sin(2.0 * LAT) * np.cos(LON - 0.5 * k)
                     + 1.5 * np.cos(5.0 * LON)})
    return grid, tuple(recs)


def add_driver(folder, **settings):
    """``(AddDriver, constants)`` of the conformance module with ``settings``."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import AddDriver, layout_of
    from tests._stage_probe import StageProbe
    module = StageProbe.parse_config(settings)
    (spec,) = module.kernels()
    kernel = bind_kernel(spec, module.module_id)
    layout = layout_of((kernel,), "velocity_add")
    consts = module.preflight(None).constants
    values = np.array([float(consts[k.split(":", 1)[1]]) for k in layout.constants])
    return AddDriver((kernel,), layout, folder=folder), values


class TermSet:
    """What every generic call shares; :meth:`terms` forms the ``VelocityTerms``
    of one call as a run forms them for a step (fresh per call)."""

    def __init__(self, folder, integrator, mesh, t_start, dt, n_particles):
        from kelp.engine.streams import STAGE_C, stream_band
        t0 = time.perf_counter()
        self.zero = add_driver(folder)
        self.term = add_driver(folder, stream="atmos", alpha=TERM_ALPHA, relative=True)
        self.build_s = time.perf_counter() - t0
        self.grid, self.records = wind_stream()
        self.times = np.array([0.0, 2.0 * RECORD_DT])
        self.band = stream_band(dt)
        self.c = STAGE_C[integrator]
        self.angles = getattr(mesh, "rotation_angles", None)
        self.t_start = float(t_start)
        self.age0 = np.full(n_particles, 4.0 * dt)
        self.families = set()

    def terms(self, which, state):
        from kelp.engine.velocity_terms import ActiveSource, VelocityTerms
        drv, consts = self.zero if which == "generic_zero" else self.term
        active = ()
        if which == "generic_term":
            active = (ActiveSource(stream="atmos", grid=self.grid, times=self.times,
                                   records=self.records, band=self.band,
                                   fields=((90, "u10", "v10"),)),)
        return VelocityTerms(adds=(drv,), active=active, constants=(consts,),
                             t_start=self.t_start, age0=self.age0, c=self.c,
                             status=np.asarray(state.status).astype(np.float64),
                             needs_geo_pos=False, angles=self.angles,
                             on_family=self.families.add)


# ---------------------------------------------------------------------------
# the measurement
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--row", required=True, choices=sorted(ROWS))
    ap.add_argument("--zoom", type=int, default=9,
                    help="HEALPix zoom of the synthetic store (3-D rows)")
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--seeds", nargs="+", default=["sorted", "random"],
                    choices=["sorted", "random"])
    ap.add_argument("--threads", type=int, nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed calls per variant and cell after the first")
    ap.add_argument("--rotation", default="fesom2", choices=["fesom2", "none"])
    ap.add_argument("--fesom2-mesh", default=None,
                    help="the FESOM2 mesh file (default: $KELP_TEST_NATIVE_DATA/"
                         "fesom.mesh.diag.nc)")
    ap.add_argument("--workdir", default=str(REPO / ".tmp" / "generic_driver_bench"),
                    help="the store and the generated drivers (kept for reuse)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.particles < 1 or args.repeats < 1 or args.warmup < 0:
        ap.error("--particles and --repeats must be >= 1, --warmup >= 0")
    if min(args.threads) < 1:
        ap.error("--threads must be >= 1")
    return args


def _ensure_threads(threads):
    if "NUMBA_NUM_THREADS" not in os.environ and "numba" not in sys.modules:
        os.environ["NUMBA_NUM_THREADS"] = str(max(threads))
    import numba
    if max(threads) > numba.config.NUMBA_NUM_THREADS:
        raise SystemExit(f"--threads {max(threads)} exceeds NUMBA_NUM_THREADS = "
                         f"{numba.config.NUMBA_NUM_THREADS}; set it to at least "
                         f"{max(threads)}")


def main(argv=None):
    args = parse_args(argv)
    _ensure_threads(args.threads)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.time()
        mesh = load_mesh(args)
        mesh_s = time.time() - t
        return run(args, mesh, mesh_load_s=mesh_s)


def run(args, mesh, *, mesh_load_s=None):
    """Measure the row ``args.row`` on ``mesh`` (set up as a run sets it); write
    ``args.out``; return 0."""
    _ensure_threads(args.threads)
    import numba
    import kelp.numerics.integrators as ig
    from kelp.core.io import LazyLerpField

    t_all = time.time()
    kind, integrator, family, uv_interp, w_interp = ROWS[args.row]
    three_d = kind == "healpix3d"
    t = time.time()
    snap0, snap1 = load_fields(args, mesh)
    fields_s = time.time() - t
    lon, lat, z = make_seeds(mesh, args.particles, three_d)
    P = lon.size
    step = {"rk2": ig.rk2_step, "rk4": ig.rk4_step}[integrator]
    unfused_fn = {"rk2": ig._rk2_step_unfused, "rk4": ig._rk4_step_unfused}[integrator]
    t_start = ALPHA0 * RECORD_DT
    dt_to_next = RECORD_DT - t_start
    kw = {"vel_next": snap1, "dt_to_next": dt_to_next, "uv_interp": uv_interp}
    if w_interp is not None:
        kw["w_interp"] = w_interp
    folder = Path(args.workdir) / "kelp_generated"
    folder.mkdir(parents=True, exist_ok=True)
    terms = TermSet(folder, integrator, mesh, t_start, DT, P)

    def vel():
        return LazyLerpField(snap0, snap1, ALPHA0)

    def call(name, state):
        if name == "today":
            return step(state, vel(), mesh, DT, 1.0, 0, **kw)
        if name == "unfused":
            return unfused_fn(state, vel(), mesh, DT, 1.0, 0, three_d, **kw)
        return step(state, vel(), mesh, DT, 1.0, 0, terms=terms.terms(name, state), **kw)

    result = {
        "row": args.row, "family": None, "integrator": integrator, "uv_interp": uv_interp,
        "w_interp": w_interp, "rotation": args.rotation,
        "zoom": args.zoom if three_d else None,
        "mesh_file": (Path(args.fesom2_mesh).name if (not three_d and args.fesom2_mesh)
                      else ("fesom.mesh.diag.nc" if not three_d else None)),
        "mesh": {"n_nodes": int(mesh.n_nodes), "n_elements": int(mesh.n_elements),
                 "n_levels": int(np.asarray(getattr(mesh, "sigma", [])).size)},
        "particles_requested": int(args.particles), "particles": int(P),
        "dt": DT, "record_interval": RECORD_DT, "alpha0": ALPHA0, "dt_to_next": dt_to_next,
        "repeats": int(args.repeats), "warmup": int(args.warmup),
        "term": {"module": "stage_probe (tests/_stage_probe.py)", "alpha": TERM_ALPHA,
                 "relative": True, "stream": "cf_latlon", "resolution_deg": WIND_RES,
                 "nlat": int(terms.grid.nlat), "nlon": int(terms.grid.nlon), "records": 2},
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": _commit(), "host": socket.gethostname(), "cpu": _cpu_model(),
        "os_cpu_count": os.cpu_count(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "python": platform.python_version(), "numba": numba.__version__,
        "numpy": np.__version__, "numba_num_threads": int(numba.config.NUMBA_NUM_THREADS),
        "kelp_from_this_tree": Path(ig.__file__).resolve().is_relative_to(REPO / "src"),
        "mesh_load_s": mesh_load_s, "fields_load_s": fields_s,
        "add_drivers_build_s": terms.build_s, "first_call_s": {},
        "unfused_function": unfused_fn.__name__, "checks": {}, "cells": [],
    }
    print(f"{args.row}: mesh {mesh.n_nodes:,} nodes / {mesh.n_elements:,} elements, "
          f"{P:,} particles, rss {_rss_gb():.1f} GB", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def write():
        out_path.write_text(json.dumps(result, indent=1))

    zero_equal, term_moves, unfused_equal = [], [], []
    for order in args.seeds:
        perm = seed_order(lon, lat, z if z is not None else np.zeros(P), order)
        state = make_state(mesh, lon[perm], lat[perm], None if z is None else z[perm])
        fam = ig._fused_choice(state, vel(), snap1, mesh, integrator, uv_interp=uv_interp,
                               w_interp=w_interp or "leastsq")
        if fam != family:
            raise SystemExit(f"{args.row}: the step takes the family {fam!r}, not "
                             f"{family!r}: the row would measure another path")
        result["family"] = fam
        for nth in args.threads:
            numba.set_num_threads(int(nth))
            outs = {}
            for name in VARIANTS:
                t0 = time.perf_counter()
                outs[name] = call(name, state)
                if name not in result["first_call_s"]:
                    result["first_call_s"][name] = time.perf_counter() - t0
            diff_zero = _differs(outs["today"], outs["generic_zero"])
            diff_term = _differs(outs["today"], outs["generic_term"], ("lon", "lat"))
            diff_unf = _differs(outs["today"], outs["unfused"])
            zero_equal.append(not diff_zero)
            term_moves.append(bool(diff_term))
            unfused_equal.append(not diff_unf)
            alive = {k: int(np.sum(o.status == 1)) for k, o in outs.items()}
            del outs
            for _ in range(args.warmup):
                for name in VARIANTS:
                    call(name, state)
            times = {name: [] for name in VARIANTS}
            for _ in range(args.repeats):
                for name in VARIANTS:
                    t0 = time.perf_counter()
                    call(name, state)
                    times[name].append(time.perf_counter() - t0)
            st = {name: stats(x) for name, x in times.items()}
            med = {name: s["median"] for name, s in st.items()}
            cell = {
                "seeds": order, "threads": int(nth), "step_s": st,
                "ratio_to_today": {k: med[k] / med["today"] for k in VARIANTS},
                "ratio_to_unfused": {k: med[k] / med["unfused"] for k in VARIANTS},
                "thread_us_per_particle": {k: med[k] * nth / P * 1e6 for k in VARIANTS},
                "slower_than_unfused": {k: bool(med[k] > med["unfused"])
                                        for k in ("generic_zero", "generic_term")},
                "generic_zero_equals_today": not diff_zero, "generic_zero_differs": diff_zero,
                "unfused_equals_today": not diff_unf, "unfused_differs": diff_unf,
                "alive_after": alive, "rss_gb": _rss_gb(),
            }
            result["cells"].append(cell)
            result["checks"] = {
                "generic_zero_equals_today": all(zero_equal),
                "generic_term_moves": all(term_moves),
                "unfused_equals_today": all(unfused_equal),
                "generic_families": sorted(set(terms.families)),
            }
            _ratios(result)
            write()
            print(f"{order} threads={nth}: " + "  ".join(
                f"{k}={med[k] * 1e3:.2f}ms" for k in VARIANTS)
                + f"  zero==today {not diff_zero}  rss {_rss_gb():.1f} GB", flush=True)
    result["total_s"] = time.time() - t_all
    write()
    return 0


def _ratios(result):
    """``random_over_sorted``: per thread count, each variant's random-seed median over
    its sorted-seed median (when both orders were measured)."""
    by = {(c["seeds"], c["threads"]): c for c in result["cells"]}
    out = {}
    for (order, nth), cell in by.items():
        if order != "random" or ("sorted", nth) not in by:
            continue
        srt = by[("sorted", nth)]["step_s"]
        out[str(nth)] = {k: cell["step_s"][k]["median"] / srt[k]["median"] for k in VARIANTS}
    result["random_over_sorted"] = out


if __name__ == "__main__":
    sys.exit(main())
