#!/usr/bin/env python3
"""Step cost of the bed as a wall (3-D runs on z-levels).

One step timed twice on the same particles, without the rule (``bed=None``)
and with it (``bed=<BedRule>``): euler, rk2 (the fused node-barycentric
kernel) and rk4, each alone, with a uniform ``Kh``, with a constant ``A_z``
and with both, and rk2 followed by the column step of a settling module.

The mesh is synthetic: a regular grid of triangles (FESOM2-like element
bottoms, u and v on the nodes, 47 levels) whose bed rises eastwards in steps,
and an eastward current.  ``--share`` of the particles lie below the shallower
bed less than one step west of a step of the bed, so they meet its wall; the
others never come to a bed or a wall.

Every case is warmed up once and then timed ``--repeat`` times, the two
variants in turn (A B A B ...), so that a drift of the machine hits both; the
best time is reported.  With no particle at a wall the script checks that both
variants give the same bits of ``lon`` and ``lat``.

With ``PYTHONPATH`` set to the source of a version without the rule only the
case without it is timed, for a comparison of the step functions themselves.
Give each source its own ``NUMBA_CACHE_DIR``.

Run from the repository root:
    python benchmarks/single_node/bed_wall_cost.py --threads 32
    python benchmarks/single_node/bed_wall_cost.py --only rk2 --share 0.01
"""
import argparse
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
N_LEVELS = 47               # interfaces
BOTTOM = 5000.0             # m
SPACING = 0.1               # degrees
DT = 3600.0                 # s
U, V = 0.5, 0.05            # m/s
KH = 10.0                   # m2/s
AZ = 0.01                   # m2/s
W_SINK = 1e-4               # m/s
M_PER_DEG = 111_120.0
SEED = 5

TERMS = (("", 0.0, 0.0), ("+Kh", KH, 0.0), ("+Az", 0.0, AZ), ("+Kh+Az", KH, AZ))


def _mesh(nodes):
    """The grid with its stair of beds: ``(mesh, bed of each band, cells per band)``."""
    import numpy as np
    from kelp.core.mesh import Mesh, build_node_to_elems, build_search
    from kelp.readers.fesom2 import _elem_level_metadata
    side = max(int(round(nodes ** 0.5)), 9)
    levels = BOTTOM * np.linspace(0.0, 1.0, N_LEVELS) ** 1.6
    n_bands = min(N_LEVELS - 12, (side - 1) // 4)
    width = (side - 1) // n_bands
    axis = SPACING * np.arange(side)
    gx, gy = np.meshgrid(axis, axis - 0.5 * axis[-1])
    lon, lat = gx.ravel(), gy.ravel()
    n0 = (np.arange(side - 1)[:, None] * side + np.arange(side - 1)).ravel()
    tri = np.stack((np.stack((n0, n0 + 1, n0 + side), axis=1),
                    np.stack((n0 + 1, n0 + side + 1, n0 + side), axis=1)), axis=1)
    tri = np.ascontiguousarray(tri.reshape(-1, 3), dtype=np.int32)
    column = np.repeat(np.tile(np.arange(side - 1), side - 1), 2)
    band_level = N_LEVELS - 1 - np.arange(n_bands)
    level = band_level[np.minimum(column // width, n_bands - 1)]
    bed = levels[level]
    diagnostic = {"zbar_e_bottom": -bed, "nlevels": level + 1}
    meta = _elem_level_metadata(diagnostic.get, levels, bed.size)
    depth = np.zeros(lon.size)
    np.maximum.at(depth, tri.ravel(), np.repeat(bed, 3))
    n2e, count = build_node_to_elems(lon.size, tri)
    mesh = Mesh(name="stair", nodes_lon=lon, nodes_lat=lat, depth=depth, elem_nodes=tri,
                elem_center_lon=lon[tri].mean(axis=1), elem_center_lat=lat[tri].mean(axis=1),
                node_to_elems=n2e, node_to_elems_count=count, sigma=levels,
                vertical_coord="zlevel", metadata=dict(meta))
    build_search(mesh)
    return mesh, levels[band_level], width


def _records(mesh):
    """Two records of the current, zero in the layers below the bed of a node."""
    import numpy as np
    from kelp.core.io import VelocityField
    levels = mesh.sigma
    wet = levels[:-1, None] < mesh.depth
    return [VelocityField(u=np.where(wet, speed * U, 0.0), v=np.where(wet, speed * V, 0.0),
                          eta=np.zeros(mesh.n_nodes), w=np.zeros((levels.size, mesh.n_nodes)),
                          uv_layout="node")
            for speed in (1.0, 1.0)]


def _state(mesh, beds, width, n, share):
    """``n`` particles, ``share`` of them less than one step west of a wall and below its top."""
    import numpy as np
    from kelp.core.mesh import find_nearest_nodes
    from kelp.core.particles import make_state
    rng = np.random.default_rng(SEED)
    edge = SPACING * (int(round(mesh.n_nodes ** 0.5)) - 1)
    lat = rng.uniform(-0.5 * edge + SPACING, 0.5 * edge - SPACING, n)
    lon = rng.uniform(SPACING, edge - 2 * SPACING, n)
    dlon = U * DT / (M_PER_DEG * np.cos(np.deg2rad(lat)))

    def band(x):
        return np.minimum((x / (width * SPACING)).astype(int), beds.size - 1)

    z = rng.uniform(0.0, 0.95, n) * beds[band(lon + 2 * dlon)]
    at = rng.choice(n, int(round(share * n)), replace=False)
    wall = rng.integers(1, beds.size, at.size)
    lon[at] = wall * width * SPACING - rng.uniform(0.05, 0.9, at.size) * dlon[at]
    z[at] = rng.uniform(beds[wall] + 1.0, beds[wall - 1] - 1.0)
    state = make_state(lon, lat, z)
    return state.replace(failure_reason=np.zeros(n, dtype=np.int8),
                         nearest_node=find_nearest_nodes(mesh, lon, lat))


def _column_step(mesh, folder):
    """The column step of a run with one module, particles that sink at a constant speed."""
    import yaml
    from kelp.core.config import load_config
    from kelp.engine import column, preflight, registry
    raw = {"mesh": {"type": "fesom2", "meshpath": "none"},
           "data": {"ncinput": "none"},
           "mode": {"Fdrift3D": True},
           "time": {},
           "numerics": {"integrator": "rk2", "dt": DT, "uv_interp": "barycentric",
                        "w_interp": "barycentric"},
           "modules": {"buoyancy": {"w_sink": {"source": "constant", "value": W_SINK},
                                    "surface_outcome": "clamp_alive",
                                    "bed_outcome": "clamp_alive"}}}
    path = Path(folder) / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_config(str(path))
    context = preflight.build_context(
        config, mesh, dt=DT, time_dir=1.0, integrator="rk2", time_units="seconds",
        calendar=None, t_first=0.0, t_last=DT, n_particles=0, particle_offset=0,
        release_step=None, seed_path=None, first_record=None)
    resolved = preflight.preflight_modules(registry.resolve_config(config), context,
                                           diffusion=config.numerics.diffusion)
    return column.make_steps(resolved, mesh, config.numerics, Path(folder), seed_columns=None)[1]


def _commit(package):
    try:
        sha = subprocess.run(["git", "-C", str(package), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return sha.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nodes", type=int, default=130_000)
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--threads", type=int, default=None,
                    help="numba threads (default: NUMBA_NUM_THREADS, else the CPU count)")
    ap.add_argument("--share", type=float, nargs="+", default=[0.0, 0.01, 0.1],
                    help="shares of the particles within a step of a wall of the bed")
    ap.add_argument("--repeat", type=int, default=7, help="timed steps per case (best reported)")
    ap.add_argument("--only", nargs="+", default=None,
                    help="only the cases whose name contains one of these (euler, rk2+Kh, "
                         "column, ...)")
    args = ap.parse_args(argv)

    threads = args.threads or int(os.environ.get("NUMBA_NUM_THREADS", 0)) \
        or (os.cpu_count() or 4)
    os.environ["NUMBA_NUM_THREADS"] = str(threads)   # before numba loads
    paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if not any(p and (Path(p) / "kelp").is_dir() for p in paths):
        sys.path.insert(0, str(REPO / "src"))
    import numba
    import numpy as np
    import kelp
    import kelp.numerics.integrators as I
    from kelp.core.io import LazyLerpField
    from kelp.numerics.diffusion import DiffusionStepArgs
    try:
        from kelp.engine.bed import bed_rule_of
    except ImportError:
        bed_rule_of = None
    numba.set_num_threads(threads)

    names = [f"{kind}{term}" for kind in ("euler", "rk2", "rk4") for term, _, _ in TERMS]
    names.append("column")
    if args.only:
        names = [n for n in names if any(part in n for part in args.only)]
    if not names:
        ap.error("--only names no case")

    t_build = time.perf_counter()
    mesh, beds, width = _mesh(args.nodes)
    records = _records(mesh)
    scratch = tempfile.TemporaryDirectory(prefix="bed_wall_")
    column = _column_step(mesh, scratch.name) if "column" in names else None
    build_s = time.perf_counter() - t_build

    def runner(name, state, rule):
        """One step of the case ``name``, as the tracking layer makes it."""
        kind, _, _ = name.partition("+")
        if kind == "column":            # the sinking speed is a property of the particle
            state = state.replace(extras={"w_sink": np.full(state.n_particles, W_SINK)})
        step_fn = getattr(I, ("rk2" if kind == "column" else kind) + "_step")
        kh, az = next(((h, a) for t, h, a in TERMS if t == name[len(kind):]))
        kw = dict(uv_interp="barycentric", w_interp="barycentric",
                  dt_to_next=DT)
        if kh or az:
            kw["diffusion"] = DiffusionStepArgs("uniform", kh, kh, SEED, 0, 0,
                                                az_enabled=bool(az), az_const=az)
        if rule is not None:
            kw["bed"] = rule

        def run():
            vel = LazyLerpField(records[0], records[1], 0.25)
            out = step_fn(state, vel, mesh, DT, 1.0, vel_next=records[1], **kw)
            if kind != "column":
                return out
            extra = {} if rule is None else {"elem": rule.end_elem}
            return column.step(
                state, out, vel=vel, vel_next=records[1], dt_to_next=DT, recon=None,
                step_len=DT, sigma_eta_start=None, sigma_eta_end=None, diff_args=None,
                t_n=0.0, g=0, time_dir=1.0, real_id=0, particle_offset=0, **extra)[0]
        return run

    def timed(run):
        t0 = time.perf_counter()
        run()
        return 1e3 * (time.perf_counter() - t0)

    rows, differ = [], []
    for share in args.share:
        state = _state(mesh, beds, width, args.particles, share)
        for name in names:
            plain = runner(name, state, None)
            rule = None
            if bed_rule_of is not None:
                from types import SimpleNamespace
                rule = bed_rule_of(mesh, SimpleNamespace(Fdrift3D=True), args.particles)
                walled = runner(name, state, rule)
            out = plain()                               # warm-up: compilation
            if rule is not None:
                rule.steps[:] = 0
                held = walled()
                met = tuple(int(x) for x in rule.steps)
                if share == 0.0 and not (np.array_equal(out.lon, held.lon)
                                         and np.array_equal(out.lat, held.lat)):
                    differ.append(name)
            best = [np.inf, np.inf]
            for _ in range(args.repeat):
                best[0] = min(best[0], timed(plain))
                if rule is not None:
                    best[1] = min(best[1], timed(walled))
            row = f"{share:6.2f}  {name:14s}{best[0]:11.2f}"
            if rule is not None:
                row += (f"{best[1]:11.2f}{100.0 * (best[1] / best[0] - 1.0):+9.2f}"
                        f"{met[0]:10d}{met[1]:9d}{met[2]:9d}")
            rows.append(row)
            print(row, file=sys.stderr, flush=True)

    package = Path(kelp.__file__).resolve().parent
    print("================ the bed as a wall: cost of one step ================")
    print(f"machine  : {platform.platform()} (os.cpu_count {os.cpu_count()})")
    print(f"python   : {platform.python_version()}  numpy {np.__version__}  "
          f"numba {numba.__version__}")
    print(f"kelp     : commit {_commit(package)}, "
          f"{'with' if bed_rule_of else 'WITHOUT'} the rule")
    print(f"threads  : {numba.get_num_threads()}")
    print(f"workload : {mesh.n_nodes:,} nodes, {mesh.n_elements:,} elements, "
          f"{mesh.sigma.size} levels, {beds.size} steps of the bed, "
          f"{args.particles:,} particles, dt {DT:g} s")
    print(f"timing   : best of {args.repeat}, ms per step; along, back, on bed: steps of "
          "particles that ran into a wall or were put on the bed")
    head = f"{'share':>6s}  {'case':14s}{'no rule':>11s}"
    if bed_rule_of is not None:
        head += f"{'rule':>11s}{'%':>9s}{'along':>10s}{'back':>9s}{'on bed':>9s}"
    print(head)
    print("\n".join(rows))
    print(f"setup    : {build_s:.1f} s; peak memory "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    scratch.cleanup()
    if bed_rule_of is None or 0.0 not in args.share:
        print("bits     : not checked")
    elif differ:
        print(f"bits     : lon or lat DIFFER with no particle at a wall: {', '.join(differ)}")
        return 1
    else:
        print("bits     : lon and lat the same with and without the rule (share 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
