"""Golden stores: what a run without particle properties writes, frozen on 1.3.0.

Each case runs a small synthetic 2-D experiment with beaching (or without it,
case ``no_beach_ckpt``) and returns the files it wrote under a role name:
``traj`` (the trajectory store, with its embedded restart block), ``restart``
(a standalone restart) and ``stats`` (the statistics store).
``tests/test_golden_stores.py`` re-runs every case and compares the
description of its files with the stored ``.npz``, so a change that moves any
of these files fails there.

What is compared (:func:`describe`), per file:

* NetCDF: the variables in creation order; per variable its dims, dtype,
  shape, ``_FillValue`` and every attribute (value and type), and its raw
  bytes read with ``set_auto_maskandscale(False)``; every dimension and every
  global attribute;
* Zarr: the arrays (sorted names); per array shape, chunk shape, dtype, fill
  value, dimension names, every attribute and the raw bytes; every group
  attribute;
* the statistics store: ``tests/_gen_statistics_golden.manifest_of`` (hashes,
  not arrays).

One member ``<role>/meta`` holds the structure and attributes of a file as one
JSON string, one member ``<role>/data__<var>`` per variable its raw bytes as
``uint8``; ``stats/manifest`` holds the manifest as one JSON string.

Before any normaliser touches them, :func:`check_raw` checks the files as
written: the trajectory store's ``kelp_version`` is the running engine's, the
``kelp_version`` of every run record and of the statistics store is
``kelp.__version__``, and the SHA-256 of every section of a compatibility
record is the hash of its text.  Then the description normalises what
differs from commit to commit or from directory to directory: the global
``kelp_version`` (``<version>``), the work directory in every string
(``<work>``), the run records ``kelp_run_record`` and ``restart_run_record``
and the compatibility records (the statistics root ``compat`` and the one in
``restart_statistics``) by :func:`normalise_record` (``data_stat`` reduced to
its keys: it holds file sizes and modification times).

Bits hold only in the generating environment: each directory carries its
``ENV.json`` fingerprint (``tests/_bitwise.py``); elsewhere the test compares
float arrays to ``rtol = atol = 1e-9`` (integers, strings, attributes and the
variable order stay exact).

Two sets: ``tests/data/golden_stores`` (Numba JIT, every case) and
``tests/data/golden_stores_nojit`` (``NUMBA_DISABLE_JIT=1``, the beaching
cases of :data:`NOJIT_CASES`).  ``--write-restarts`` writes two restart files
of this source and their expected values (``tests/data/restart_1_3_0``): a
later source must still load them.  Regenerate only for a change that is
MEANT to move these files, from the repository root, each set in its own
process (own ``NUMBA_CACHE_DIR``)::

    python tests/_gen_golden_stores.py --write tests/data/golden_stores --set jit
    NUMBA_DISABLE_JIT=1 python tests/_gen_golden_stores.py --write tests/data/golden_stores_nojit --set nojit
    python tests/_gen_golden_stores.py --write-restarts tests/data/restart_1_3_0

``--check <dir> --set <set>`` builds every case of the set again in a fresh
directory and compares it with ``<dir>``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple

if __name__ == "__main__":
    # CLI only (a spawned interpreter): import THIS checkout's kelp, find the
    # ``tests.*`` helpers and cap numba's threads like tests/conftest.py,
    # before numba loads.  Imported by pytest, this module changes neither
    # sys.path nor the environment.
    _ROOT = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_ROOT / "src"), str(_ROOT)]
    os.environ.setdefault("NUMBA_NUM_THREADS",
                          str(min(8, os.cpu_count() or 8)))

import numpy as np  # noqa: E402

from tests._bitwise import (  # noqa: E402
    _numba_disable_jit, assert_bitwise, write_env_fingerprint)

#: Record spacing and step of every case (seconds).
DT = 3600.0
#: Placeholders of the normalised description.
WORK = "<work>"
VERSION = "<version>"
#: Tolerance of the float comparison outside the generating environment.
RTOL = ATOL = 1e-9

CASES: Dict[str, Callable[[Path], Dict[str, Path]]] = {}
#: The beaching cases also stored for ``NUMBA_DISABLE_JIT=1``.
NOJIT_CASES: Tuple[str, ...] = (
    "beach_auto_nc", "beach_aos_zarr_bwd", "beach_stochastic_shard",
    "beach_on_failure_flicker", "pulsed_maxage_beach")


def _case(name: str):
    def deco(fn):
        CASES[name] = fn
        return fn
    return deco


# ---------------------------------------------------------------------------
# helpers: the 5x5-node beaching mesh (tests/test_beaching.py)
# ---------------------------------------------------------------------------

_AXIS = np.linspace(0.0, 4.0, 5)


def _mesh(depth=1.0):
    """The 5x5-node grid of ``tests/test_beaching.py:_grid_mesh`` (0..4
    degrees, 32 triangles); ``depth`` a number or ``depth(lon, lat)``."""
    from tests.test_beaching import _grid_mesh
    mesh = _grid_mesh(_AXIS, _AXIS, depth=1.0)
    if callable(depth):
        mesh.depth[:] = depth(mesh.nodes_lon, mesh.nodes_lat)
    else:
        mesh.depth[:] = float(depth)
    return mesh


def _ds(mesh, eta, u=0.0):
    """Element u (east), v = 0, a uniform ssh series ``eta``; one record per
    step on an index axis (the discrete path)."""
    from tests.test_beaching import _fesom2_flat_ds
    ds = _fesom2_flat_ds(mesh.n_nodes, n_time=len(eta), eta_series=eta,
                         n_elem=mesh.n_elements)
    ds["u"][:] = float(u)
    return ds


def _init(lon, lat, *, reasons=False):
    from kelp.core.particles import make_state
    st = make_state(np.asarray(lon, dtype=np.float64),
                    np.asarray(lat, dtype=np.float64))
    if reasons:
        st = st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8))
    return st


def _run_direct(path, mesh, ds, init, beaching, *, n_steps, direction=1.0,
                checkpoint_freq=1, particle_offset=0):
    """``run_single_realization`` (Euler, discrete) with a trajectory writer
    at ``path`` (NetCDF or Zarr by the suffix)."""
    from kelp.core.config import ModeConfig, NumericsConfig
    from kelp.readers import get_reader
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=float(direction))
    numerics = NumericsConfig(dt=DT, integrator="euler", beaching=beaching)
    n_time = int(ds.sizes["time"])
    writer = TrajectoryWriter(str(path), init.n_particles)
    writer.open()
    try:
        run_single_realization(
            mesh, ds, get_reader("fesom2"), init, mode, numerics,
            start_time_idx=0 if direction > 0 else n_time - 1,
            n_steps=n_steps, n_time_total=n_time, writer=writer,
            checkpoint_freq=checkpoint_freq, particle_offset=particle_offset)
    finally:
        writer.close()
    return Path(path)


def _traj(path):
    from kelp.writers import load_trajectories
    return load_trajectories(str(path))


def _yaml_case(workdir: Path, *, eta, u, seeds, depth=1.0, mode=None,
               numerics=None, time_=None, statistics=None,
               output="out.nc") -> Path:
    """The beaching mesh on disk (``tests/test_beaching.py``: an ASCII FESOM2
    mesh directory, a velocity file with the ssh series ``eta`` and a
    uniform ``u``), a seed file and a YAML configuration; returns the YAML."""
    import yaml
    from tests.test_beaching import _write_fesom2_mesh_dir, _write_fesom2_vel_nc
    workdir.mkdir(parents=True, exist_ok=True)
    mesh_dir = workdir / "mesh"
    n_elem = _write_fesom2_mesh_dir(mesh_dir, depth=depth)
    vel = workdir / "vel.nc"
    _write_fesom2_vel_nc(vel, 25, n_elem, n_time=len(eta), u=u,
                         eta_series=eta)
    seed_file = workdir / "seeds.dat"
    seed_file.write_text("".join(" ".join(repr(float(x)) for x in row) + "\n"
                                 for row in seeds))
    doc: Dict[str, Any] = {
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "time_dir": 1.0,
                 **(mode or {})},
        "numerics": {"dt": DT, "integrator": "euler", "output_freq": 1,
                     **(numerics or {})},
        "mesh": {"type": "fesom2", "meshpath": str(mesh_dir)},
        "data": {"ncinput": str(vel), "inicloud": str(seed_file),
                 "output_path": str(workdir / output),
                 "time_averaging": "instant"},
        "time": {"start_time_idx": 0, **(time_ or {})},
    }
    if statistics is not None:
        doc["statistics"] = statistics
    cfg = workdir / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _beach(**kw):
    from kelp.core.config import BeachingConfig
    return BeachingConfig(enabled=True, depth_min=0.3, **kw)


def _statuses(traj) -> np.ndarray:
    return np.asarray(traj["status"])


# ---------------------------------------------------------------------------
# the cases
# ---------------------------------------------------------------------------

@_case("beach_auto_nc")
def _beach_auto_nc(workdir: Path) -> Dict[str, Path]:
    """Depth criterion with the ssh (``use_eta``), ``resuspension: auto``,
    ``min_wet_steps: 2``: a shallow particle strands, rewets for one step,
    dries (the streak resets), rewets for two steps and is released.  One
    particle in deep water (the column at lon 0) never strands.  NetCDF,
    a checkpoint every step, reasons tracked."""
    from kelp.core.particles import ParticleStatus as S
    mesh = _mesh(lambda lon, lat: np.where(lon == 0.0, 50.0, 1.0))
    eta = [0.0, -0.9, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ds = _ds(mesh, eta, u=0.05)
    init = _init([0.1, 1.45, 2.55, 3.05], [2.05, 1.55, 2.45, 1.2],
                 reasons=True)
    path = _run_direct(workdir / "traj.nc", mesh, ds, init,
                       _beach(criteria=["depth"], use_eta=True,
                              resuspension="auto", min_wet_steps=2),
                       n_steps=8)
    st = _statuses(_traj(path))
    A, B = int(S.ALIVE), int(S.BEACHED)
    assert list(st[0]) == [A] * 8, st[0]
    for p in (1, 2, 3):
        # stranded at step 1; wet 2, dry 3 (reset), wet 4, 5 -> released at 5
        assert list(st[p]) == [A, B, B, B, B, A, A, A], (p, st[p])
    return {"traj": path}


@_case("beach_aos_zarr_bwd")
def _beach_aos_zarr_bwd(workdir: Path) -> Dict[str, Path]:
    """Depth and stochastic criteria, ``resuspension: auto_or_stochastic``,
    backward in time, Zarr with a checkpoint every step; then the
    standalone restart a chain driver writes from the last checkpoint
    (``write_restart_file(..., wet_streak=)``)."""
    from kelp.core.particles import ParticleStatus as S
    from kelp.writers import load_restart, write_restart_file
    mesh = _mesh(1.0)
    eta = [0.0, -0.9, -0.5, 0.0, -0.5, -0.9, -0.5]
    ds = _ds(mesh, eta, u=0.05)
    init = _init([0.6, 1.45, 2.55, 3.4], [2.05, 1.55, 2.45, 3.3],
                 reasons=True)
    path = _run_direct(workdir / "traj.zarr", mesh, ds, init,
                       _beach(criteria=["depth", "stochastic"], use_eta=True,
                              t_beach=7200.0,
                              resuspension="auto_or_stochastic",
                              t_resuspend=7200.0, min_wet_steps=2, seed=31),
                       n_steps=6, direction=-1.0)
    st = _statuses(_traj(path))
    assert (st == int(S.BEACHED)).any() and (st == int(S.ALIVE)).any(), st
    rs = load_restart(str(path))
    assert rs["wet_streak"] is not None
    restart = workdir / "restart.nc"
    write_restart_file(str(restart), rs["state"], rs["step_i"], rs["file_idx"],
                       wet_streak=rs["wet_streak"])
    return {"traj": path, "restart": restart}


@_case("beach_stochastic_shard")
def _beach_stochastic_shard(workdir: Path) -> Dict[str, Path]:
    """The second shard of a run (``particle_offset = 3``): stochastic
    stranding in the shallow zone everywhere, ``resuspension: stochastic``;
    every draw is keyed by the particle's global index."""
    from kelp.core.particles import ParticleStatus as S
    mesh = _mesh(0.5)
    eta = [-0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ds = _ds(mesh, eta, u=0.05)
    init = _init([1.45, 2.55, 3.05], [1.55, 2.45, 1.2], reasons=True)
    path = _run_direct(workdir / "traj.nc", mesh, ds, init,
                       _beach(criteria=["depth", "stochastic"], use_eta=True,
                              t_beach=3600.0, resuspension="stochastic",
                              t_resuspend=3600.0, seed=5),
                       n_steps=6, particle_offset=3)
    st = _statuses(_traj(path))
    assert (st == int(S.BEACHED)).any() and (st[:, 1:] == int(S.ALIVE)).any(), st
    return {"traj": path}


def _flicker_run(path, on_failure: bool):
    """Three particles driven east at 50 m/s over a 0.5 m shelf (a deep band
    at lat <= 1): P0 leaves the mesh at step 1 from a wet shallow anchor,
    P1 strands in a coastal element (one with a boundary edge) at step 0,
    P2 leaves from a deep anchor."""
    mesh = _mesh(lambda lon, lat: np.where(lat <= 1.0, 50.0, 0.5))
    ds = _ds(mesh, [0.0] * 6, u=50.0)
    init = _init([1.2, 1.9, 1.2], [2.1, 2.6, 1.4], reasons=True)
    crit = ["depth", "coastal_element"] + (["on_failure"] if on_failure else [])
    return _run_direct(path, mesh, ds, init,
                       _beach(criteria=crit, resuspension="auto",
                              min_wet_steps=1),
                       n_steps=4)


@_case("beach_on_failure_flicker")
def _beach_on_failure_flicker(workdir: Path) -> Dict[str, Path]:
    """Depth and coastal-element criteria with the ``on_failure`` remap,
    ``resuspension: auto``, ``min_wet_steps: 1``: a particle that leaves the
    mesh over a shallow coast is remapped to BEACHED and, its anchor wet,
    released in the same step (the accepted same-step flicker).  Checked
    against a control run without ``on_failure``, where it stays OUTSIDE."""
    from kelp.core.particles import ParticleStatus as S
    control = _traj(_flicker_run(workdir / "control.nc", on_failure=False))
    path = _flicker_run(workdir / "traj.nc", on_failure=True)
    case = _traj(path)
    A, O = int(S.ALIVE), int(S.OUTSIDE)
    cs, ks = _statuses(control), _statuses(case)
    k = int(np.flatnonzero(cs[0] == O)[0])          # P0's exit record
    assert k >= 1 and (cs[0, k:] == O).all(), cs[0]
    assert ks[0, k] == A, ks[0]
    assert case["lon"][0, k] == case["lon"][0, k - 1], case["lon"][0]
    assert case["lat"][0, k] == case["lat"][0, k - 1], case["lat"][0]
    assert (ks[1] == int(S.BEACHED)).any(), ks[1]     # coastal contact
    assert ks[2, -1] == O, ks[2]                       # deep exit stays out
    return {"traj": path}


@_case("beach_never")
def _beach_never(workdir: Path) -> Dict[str, Path]:
    """``resuspension: never``: a stranded particle stays stranded; NetCDF,
    a checkpoint every step."""
    from kelp.core.particles import ParticleStatus as S
    mesh = _mesh(lambda lon, lat: np.where(lon == 0.0, 50.0, 1.0))
    ds = _ds(mesh, [0.0, -0.9, 0.0, 0.0, 0.0, 0.0], u=0.05)
    init = _init([0.1, 2.55], [2.05, 2.45])
    path = _run_direct(workdir / "traj.nc", mesh, ds, init,
                       _beach(criteria=["depth"], use_eta=True,
                              resuspension="never"),
                       n_steps=4)
    st = _statuses(_traj(path))
    B = int(S.BEACHED)
    assert (st[0] != B).all() and list(st[1, 1:]) == [B] * 3, st
    return {"traj": path}


@_case("pulsed_maxage_beach")
def _pulsed_maxage_beach(workdir: Path) -> Dict[str, Path]:
    """``run_tracking`` with two pulses two steps apart, ``max_age_days`` of
    three steps and depth beaching with ``resuspension: auto``: particles
    expire while stranded (``expire_aged(include_beached=True)``) and after
    a release; NetCDF, a checkpoint every step."""
    from kelp.core.config import load_config
    from kelp.core.particles import ParticleStatus as S
    from kelp.tracking import run_tracking
    beach = {"enabled": True, "criteria": ["depth"], "depth_min": 0.3,
             "use_eta": True, "resuspension": "auto", "min_wet_steps": 1}
    cfg = _yaml_case(
        workdir, eta=[0.0, -0.9, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        u=0.05, seeds=[(1.45, 1.55), (2.55, 2.45)],
        numerics={"checkpoint_freq": 1, "beaching": beach},
        time_={"n_steps": 8, "n_pulses": 2, "pulse_interval": 2 * DT,
               "max_age_days": 3 * DT / 86400.0})
    out = workdir / "out.nc"
    run_tracking(load_config(str(cfg)), output_path=str(out))
    st = _statuses(_traj(out))
    E, B = int(S.EXPIRED), int(S.BEACHED)
    assert st.shape[0] == 4, st.shape
    assert (st == E).any(axis=1).all(), st
    # pulse 0 expires stranded: BEACHED in the record before its expiry
    k = int(np.flatnonzero(st[0] == E)[0])
    assert st[0, k - 1] == B, st[0]
    return {"traj": out}


#: the statistics section of ``resume_stats_auto``
_STATS_7 = {
    "grids": {"g": {"lonlat": {"lon": [0.0, 4.0, 2.0],
                               "lat": [0.0, 4.0, 2.0]}}},
    "items": [
        {"name": "presence", "type": "counts", "grid": "g", "by": ["cell"]},
        {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
    ],
}


@_case("resume_stats_auto")
def _resume_stats_auto(workdir: Path) -> Dict[str, Path]:
    """A resume-mode run through the CLI (``numerics.resume: auto``,
    ``stop_every: 4``: two jobs) with reasons tracked, beaching (``auto``,
    ``min_wet_steps: 2``) and a statistics section of ``counts`` and
    ``failures`` by cell; one particle leaves the mesh."""
    from tests import _resume_helpers as rh
    from kelp.core.particles import ParticleStatus as S
    cfg = _yaml_case(
        workdir, eta=[0.0, -0.9, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        u=3.0, seeds=[(0.3, 1.55), (1.05, 2.45), (3.95, 2.05), (2.05, 3.3)],
        mode={"track_failure_reason": True},
        numerics={"resume": "auto", "stop_every": 4,
                  "beaching": {"enabled": True, "criteria": ["depth"],
                               "depth_min": 0.3, "use_eta": True,
                               "resuspension": "auto", "min_wet_steps": 2}},
        time_={"n_steps": 8}, statistics=_STATS_7)
    rcs = rh.jobs(cfg, ())
    assert rcs == [75, 0], rcs
    traj, stats, restart = rh._discover_outputs(workdir)
    assert traj is not None and stats is not None and restart is not None
    st = _statuses(_traj(traj))
    assert (st == int(S.OUTSIDE)).any(), st
    from kelp.statistics.read import open_statistics
    lost = open_statistics(str(stats)).items["lost"]
    # the reason dim of a failures item: every 1.3.0 reason code
    assert lost["reason"].values.tolist() == [0, 1, 2, 3, 4], lost["reason"]
    assert int(lost["count"].values.sum()) >= 1, lost["count"]
    return {"traj": traj, "restart": restart, "stats": stats}


@_case("no_beach_ckpt")
def _no_beach_ckpt(workdir: Path) -> Dict[str, Path]:
    """No beaching, a checkpoint every step, NetCDF and Zarr: the restart
    block carries no ``restart_wet_streak``."""
    from kelp.core.config import BeachingConfig
    mesh = _mesh(50.0)
    ds = _ds(mesh, [0.0] * 6, u=0.1)
    init = _init([1.45, 2.55], [1.55, 2.45])
    out = {}
    for role, name in (("traj", "traj.nc"), ("traj_zarr", "traj.zarr")):
        out[role] = _run_direct(workdir / name, mesh, ds, init,
                                BeachingConfig(), n_steps=4)
    import netCDF4
    import zarr
    with netCDF4.Dataset(str(out["traj"])) as nc:
        assert "restart_valid" in nc.variables
        assert "restart_wet_streak" not in nc.variables
    assert "restart_wet_streak" not in zarr.open_group(str(out["traj_zarr"]),
                                                       mode="r")
    return out


# ---------------------------------------------------------------------------
# raw checks and the record normaliser
# ---------------------------------------------------------------------------

def _global_attrs(path: Path) -> Dict[str, Any]:
    if str(path).endswith(".zarr"):
        import zarr
        return dict(zarr.open_group(str(path), mode="r").attrs)
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return {k: ds.getncattr(k) for k in ds.ncattrs()}


def _check_sections(compat, where: str) -> None:
    if not isinstance(compat, dict) or not compat:
        raise AssertionError(f"{where}: no compatibility record")
    for name, sec in compat.items():
        if isinstance(sec, dict) and set(sec) == {"text", "sha256"}:
            want = hashlib.sha256(sec["text"].encode("utf-8")).hexdigest()
            if sec["sha256"] != want:
                raise AssertionError(
                    f"{where}: compat.{name}.sha256 {sec['sha256']} is not the "
                    f"SHA-256 of its text ({want})")


def check_raw(paths: Dict[str, Path]) -> None:
    """The checks on the files AS WRITTEN (before :func:`describe`
    normalises anything); AssertionError naming the file, the record and the
    field otherwise.

    - every trajectory store: global ``kelp_version`` ==
      ``tracking._kelp_version()``;
    - every run record (``kelp_run_record``, ``restart_run_record``):
      ``resolved.kelp_version`` == ``kelp.__version__``;
    - the statistics store's root attributes: ``kelp_version`` ==
      ``kelp.__version__`` and the ``kelp_version`` in the text of
      ``compat.resolved`` too;
    - every ``{"text", "sha256"}`` section of the store's ``compat`` and of
      the ``compat`` in a restart's ``restart_statistics``: ``sha256`` is the
      SHA-256 of ``text``.
    """
    import kelp
    from kelp import tracking
    engine = tracking._kelp_version()
    for role, path in paths.items():
        path = Path(path)
        if role == "stats":
            import zarr
            attrs = dict(zarr.open_group(str(path), mode="r").attrs)
            got = attrs.get("kelp_version")
            if got != kelp.__version__:
                raise AssertionError(f"{path.name}: statistics root attribute "
                                     f"kelp_version {got!r} != {kelp.__version__!r}")
            compat = attrs.get("compat")
            _check_sections(compat, f"{path.name}: statistics root attribute compat")
            res = json.loads(compat["resolved"]["text"])
            if res.get("kelp_version") != kelp.__version__:
                raise AssertionError(
                    f"{path.name}: statistics root attribute compat.resolved."
                    f"kelp_version {res.get('kelp_version')!r} != "
                    f"{kelp.__version__!r}")
            continue
        attrs = _global_attrs(path)
        if role.startswith("traj"):
            got = attrs.get("kelp_version")
            if got != engine:
                raise AssertionError(f"{path.name}: global attribute kelp_version "
                                     f"{got!r} != {engine!r}")
        for key in ("kelp_run_record", "restart_run_record"):
            if key in attrs:
                rec = json.loads(str(attrs[key]))
                got = (rec.get("resolved") or {}).get("kelp_version")
                if got != kelp.__version__:
                    raise AssertionError(f"{path.name}: {key} resolved.kelp_version "
                                         f"{got!r} != {kelp.__version__!r}")
        if "restart_statistics" in attrs:
            meta = json.loads(str(attrs["restart_statistics"]))
            _check_sections(meta.get("compat"),
                            f"{path.name}: restart_statistics compat")


def _canonical(obj) -> str:
    """The canonical JSON of the records (``statistics/collection.py:
    _canonical_json``, ``resume.py:_canonical_json``)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _prefixes(workdir: Path):
    return sorted({str(Path(workdir)), str(Path(workdir).resolve())},
                  key=len, reverse=True)


def _sub_work(obj, prefixes):
    """``<work>`` for the work directory in every string of ``obj``."""
    if isinstance(obj, str):
        for p in prefixes:
            obj = obj.replace(p, WORK)
        return obj
    if isinstance(obj, list):
        return [_sub_work(x, prefixes) for x in obj]
    if isinstance(obj, dict):
        return {k: _sub_work(v, prefixes) for k, v in obj.items()}
    return obj


def normalise_record(obj, workdir: Path, *,
                     form: Literal["run_record", "compat"]) -> object:
    """A run record or a compatibility record without what differs from
    directory to directory or from commit to commit.

    ``form="run_record"``: ``obj`` is the canonical JSON text of
    ``resume.run_record``; ``data_stat`` becomes its sorted key list, the
    work directory ``<work>`` in every string, ``resolved.kelp_version``
    ``<version>``; returned as canonical JSON text.

    ``form="compat"``: ``obj`` is ``{section: {"text", "sha256"}}``; per
    section the text is parsed, ``data_stat`` (a section too) becomes the
    sorted key list of its object, ``<work>`` in every string, in
    ``resolved`` the ``kelp_version`` (``kelp.__version__`` or the
    ``"<normalised>"`` of ``manifest_of``; anything else raises) becomes
    ``<version>``; the text is written again canonically and its SHA-256
    recomputed.
    """
    import kelp
    pre = _prefixes(workdir)
    if form == "run_record":
        rec = json.loads(str(obj))
        if isinstance(rec.get("data_stat"), dict):
            rec["data_stat"] = sorted(rec["data_stat"])
        rec = _sub_work(rec, pre)
        if isinstance(rec.get("resolved"), dict) and "kelp_version" in rec["resolved"]:
            rec["resolved"]["kelp_version"] = VERSION
        return _canonical(rec)
    if form != "compat":
        raise ValueError(f"normalise_record: form {form!r}; valid: run_record, compat")
    out = {}
    for name in sorted(obj):
        sec = obj[name]
        if not (isinstance(sec, dict) and set(sec) == {"text", "sha256"}):
            out[name] = _sub_work(copy.deepcopy(sec), pre)
            continue
        val = json.loads(sec["text"])
        if name == "data_stat" and isinstance(val, dict):
            val = sorted(val)
        val = _sub_work(val, pre)
        if name == "resolved" and isinstance(val, dict) and "kelp_version" in val:
            if val["kelp_version"] not in (kelp.__version__, "<normalised>"):
                raise AssertionError(f"compat.resolved.kelp_version "
                                     f"{val['kelp_version']!r} is neither "
                                     f"{kelp.__version__!r} nor '<normalised>'")
            val["kelp_version"] = VERSION
        text = _canonical(val)
        out[name] = {"text": text,
                     "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return out


# ---------------------------------------------------------------------------
# the description
# ---------------------------------------------------------------------------

def _value(v) -> Tuple[Any, str]:
    """An attribute value as plain JSON, with its type name."""
    if isinstance(v, np.ndarray):
        return [_value(x)[0] for x in v.tolist()], f"ndarray:{v.dtype.str}"
    if isinstance(v, np.generic):
        return v.item(), f"numpy:{v.dtype.str}"
    if isinstance(v, (list, tuple)):
        return [_value(x)[0] for x in v], type(v).__name__
    if isinstance(v, dict):
        return {str(k): _value(x)[0] for k, x in v.items()}, "dict"
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace"), "bytes"
    return v, type(v).__name__


def _attr_map(attrs: Dict[str, Any], workdir: Path) -> Dict[str, Any]:
    """Every attribute as ``[value, type]``, normalised (see the module
    docstring)."""
    out = {}
    for k in sorted(attrs):
        v = attrs[k]
        if k == "kelp_version":
            out[k] = [VERSION, _value(v)[1]]
            continue
        if k in ("kelp_run_record", "restart_run_record"):
            out[k] = [normalise_record(str(v), workdir, form="run_record"),
                      _value(v)[1]]
            continue
        if k == "restart_statistics":
            meta = json.loads(str(v))
            meta.pop("generation", None)
            meta.pop("store_uuid", None)
            if "compat" in meta:
                meta["compat"] = normalise_record(meta["compat"], workdir,
                                                  form="compat")
            out[k] = [_canonical(_sub_work(meta, _prefixes(workdir))),
                      _value(v)[1]]
            continue
        val, typ = _value(v)
        out[k] = [_sub_work(val, _prefixes(workdir)), typ]
    return out


def _raw(a: np.ndarray) -> np.ndarray:
    if a.dtype.kind in "OUS":
        blob = json.dumps([str(x) for x in a.reshape(-1).tolist()],
                          ensure_ascii=False).encode("utf-8")
        return np.frombuffer(blob, dtype=np.uint8).copy()
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype=np.uint8).copy()


def _dtype_name(a: np.ndarray) -> str:
    return "str" if a.dtype.kind in "OUS" else a.dtype.str


def _dumps(obj) -> np.ndarray:
    return np.array(json.dumps(obj, sort_keys=True, ensure_ascii=True))


def describe_netcdf(path: Path, workdir: Path) -> Dict[str, np.ndarray]:
    """``meta`` (variables in creation order, dims, globals) and one
    ``data__<var>`` per variable (raw bytes, mask and scale off)."""
    import netCDF4
    out: Dict[str, np.ndarray] = {}
    variables = []
    with netCDF4.Dataset(str(path)) as ds:
        dims = {name: [len(d), bool(d.isunlimited())]
                for name, d in ds.dimensions.items()}
        gattrs = _attr_map({k: ds.getncattr(k) for k in ds.ncattrs()}, workdir)
        for name, var in ds.variables.items():
            var.set_auto_maskandscale(False)
            a = np.asarray(var[...])
            attrs = {k: var.getncattr(k) for k in var.ncattrs()}
            fill = attrs.get("_FillValue")
            variables.append({
                "name": name, "dims": list(var.dimensions),
                "dtype": _dtype_name(a), "shape": list(a.shape),
                "fill_value": None if fill is None else _value(fill)[0],
                "attrs": _attr_map(attrs, workdir)})
            out[f"data__{name}"] = _raw(a)
    out["meta"] = _dumps({"format": "netcdf", "dimensions": dims,
                          "variables": variables, "attrs": gattrs})
    return out


def describe_zarr(path: Path, workdir: Path) -> Dict[str, np.ndarray]:
    """``meta`` (arrays in sorted order with chunks, fill value and dimension
    names; group attributes) and one ``data__<array>`` per array."""
    import zarr
    out: Dict[str, np.ndarray] = {}
    arrays = []
    groups = {}

    def walk(group, prefix: str) -> None:
        groups[prefix or "/"] = _attr_map(dict(group.attrs), workdir)
        for name, arr in sorted(group.arrays()):
            key = f"{prefix}/{name}" if prefix else name
            a = np.asarray(arr[...])
            dn = arr.metadata.dimension_names
            fill = getattr(arr.metadata, "fill_value", None)
            arrays.append({
                "name": key, "dtype": _dtype_name(a), "shape": list(a.shape),
                "chunks": list(arr.chunks),
                "fill_value": _value(fill)[0] if fill is not None else None,
                "dims": [str(d) for d in dn] if dn is not None else None,
                "attrs": _attr_map(dict(arr.attrs), workdir)})
            out[f"data__{key}"] = _raw(a)
        for name, sub in sorted(group.groups()):
            walk(sub, f"{prefix}/{name}" if prefix else name)

    walk(zarr.open_group(str(path), mode="r"), "")
    out["meta"] = _dumps({"format": "zarr", "arrays": arrays, "groups": groups})
    return out


def describe(paths: Dict[str, Path], workdir: Path) -> Dict[str, np.ndarray]:
    """The npz-ready description of a case's files: :func:`check_raw`
    first, on the files as written; then ``<role>/meta`` and
    ``<role>/data__<var>`` per trajectory store or restart and
    ``stats/manifest`` for the statistics store."""
    from tests._gen_statistics_golden import manifest_of
    check_raw(paths)
    out: Dict[str, np.ndarray] = {}
    for role in sorted(paths):
        path = Path(paths[role])
        if role == "stats":
            man = manifest_of(path)
            root = man["/"]["attrs"]
            if "compat" in root:
                root["compat"] = normalise_record(root["compat"], workdir,
                                                  form="compat")
            man = _sub_work(man, _prefixes(workdir))
            out["stats/manifest"] = _dumps(man)
            continue
        desc = (describe_zarr(path, workdir) if str(path).endswith(".zarr")
                else describe_netcdf(path, workdir))
        for k, v in desc.items():
            out[f"{role}/{k}"] = v
    return out


def run_case(name: str, workdir: Path) -> Dict[str, np.ndarray]:
    """Build case ``name`` in ``workdir`` (created) and describe it."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    paths = CASES[name](workdir)
    return describe(paths, workdir)


# ---------------------------------------------------------------------------
# comparison (used by the test and by --check)
# ---------------------------------------------------------------------------

def _first_json_diff(a, b, path="") -> Optional[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: {'missing' if k not in a else 'extra'}"
            d = _first_json_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}: {a!r} != {b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_json_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if a != b and not (a != a and b != b):          # NaN == NaN here
        return f"{path}: {a!r} != {b!r}"
    return None


def _var_specs(meta: dict) -> Dict[str, dict]:
    items = meta.get("variables") or meta.get("arrays") or []
    return {v["name"]: v for v in items}


def compare(got: Dict[str, np.ndarray], exp: Dict[str, np.ndarray],
            bitwise: bool) -> None:
    """Assert that two descriptions agree: the JSON members exactly, the raw
    bytes exactly when ``bitwise`` or not float, else floats to
    ``rtol = atol = 1e-9``."""
    assert sorted(got) == sorted(exp), (
        f"members differ: missing {sorted(set(exp) - set(got))}, "
        f"extra {sorted(set(got) - set(exp))}")
    metas = {}
    for k in sorted(exp):
        if k.endswith(("/meta", "/manifest")):
            a, b = json.loads(str(got[k])), json.loads(str(exp[k]))
            d = _first_json_diff(a, b)
            assert d is None, f"{k}: {d}"
            if k.endswith("/meta"):
                metas[k[:-len("/meta")]] = _var_specs(b)
    for k in sorted(exp):
        if k.endswith(("/meta", "/manifest")):
            continue
        role, var = k.split("/", 1)
        var = var[len("data__"):]
        spec = metas[role][var]
        a, b = np.asarray(got[k]), np.asarray(exp[k])
        if spec["dtype"] == "str" or bitwise:
            assert_bitwise(a, b, k)
            continue
        dt = np.dtype(spec["dtype"])
        av = a.view(dt).reshape(spec["shape"])
        bv = b.view(dt).reshape(spec["shape"])
        if dt.kind in "fc":
            np.testing.assert_allclose(av, bv, rtol=RTOL, atol=ATOL,
                                       equal_nan=True, err_msg=k)
        else:
            assert_bitwise(av, bv, k)


def load_golden(path: Path) -> Dict[str, np.ndarray]:
    with np.load(str(path)) as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------------------
# 1.3.0 restart fixtures
# ---------------------------------------------------------------------------

def _restart_fixtures(outdir: Path, scratch: Path) -> dict:
    """``standalone_beach.nc`` (``write_restart_file`` of a 3-particle
    beaching run after 3 steps, with ``wet_streak``, ``release_step`` and
    ``failure_reason``) and ``embedded_beach.nc`` (a 2-particle, 2-record
    NetCDF trajectory with its embedded checkpoint); returns the expected
    values."""
    import netCDF4
    from kelp.core.release import build_release_state
    from kelp.writers import load_restart, write_restart_file
    expected = {}

    # standalone: three steps, one particle released at step 1
    mesh = _mesh(1.0)
    ds = _ds(mesh, [-0.9, 0.0, 0.0, 0.0, 0.0, 0.0], u=0.05)
    init = build_release_state([1.45, 2.55, 3.05], [1.55, 2.45, 1.2],
                               release_sec=[0.0, 0.0, DT], dt=DT)
    init = init.replace(failure_reason=np.zeros(3, dtype=np.int8))
    run = _run_direct(scratch / "standalone_run.nc", mesh, ds, init,
                      _beach(criteria=["depth"], use_eta=True,
                             resuspension="auto", min_wet_steps=3),
                      n_steps=3)
    rs = load_restart(str(run))
    assert rs["release_step"] is not None and rs["wet_streak"] is not None
    assert int(np.max(rs["wet_streak"])) >= 1, rs["wet_streak"]
    standalone = outdir / "standalone_beach.nc"
    write_restart_file(str(standalone), rs["state"], rs["step_i"],
                       rs["file_idx"], wet_streak=rs["wet_streak"],
                       release_step=rs["release_step"])

    # embedded: two steps, stranded at step 0, wet at step 1
    ds2 = _ds(mesh, [-0.9, 0.0, 0.0, 0.0], u=0.05)
    init2 = _init([1.45, 2.55], [1.55, 2.45], reasons=True)
    embedded = _run_direct(outdir / "embedded_beach.nc", mesh, ds2, init2,
                           _beach(criteria=["depth"], use_eta=True,
                                  resuspension="auto", min_wet_steps=2),
                           n_steps=2)
    for name, path in (("standalone_beach.nc", standalone),
                       ("embedded_beach.nc", embedded)):
        r = load_restart(str(path))
        st = r["state"]
        with netCDF4.Dataset(str(path)) as nc:
            words = str(nc.getncattr("restart_optional")).split()
        assert "restart_wet_streak" in words, words
        expected[name] = {
            "lon": st.lon.tolist(), "lat": st.lat.tolist(),
            "z": st.z.tolist(), "status": st.status.tolist(),
            "failure_reason": (None if st.failure_reason is None
                               else st.failure_reason.tolist()),
            "release_step": (None if r["release_step"] is None
                             else np.asarray(r["release_step"]).tolist()),
            "wet_streak": np.asarray(r["wet_streak"]).tolist(),
            "restart_optional": words,
            "step_i": int(r["step_i"]), "file_idx": int(r["file_idx"]),
        }
    return expected


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def _case_names(which: str):
    if which == "jit":
        if _numba_disable_jit():
            raise SystemExit("--set jit: NUMBA_DISABLE_JIT is set; the JIT set "
                             "is generated with the JIT on")
        return sorted(CASES)
    if not _numba_disable_jit():
        raise SystemExit("--set nojit: run with NUMBA_DISABLE_JIT=1")
    return list(NOJIT_CASES)


def main(argv=None) -> int:
    from tests._bitwise import golden_env_matches
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", metavar="DIR", help="write <case>.npz, ENV.json, SOURCE.txt")
    g.add_argument("--check", metavar="DIR", help="compare every case with DIR")
    g.add_argument("--write-restarts", metavar="DIR",
                   help="write the restart fixtures and expected.json")
    ap.add_argument("--set", choices=("jit", "nojit"))
    ap.add_argument("--workdir", metavar="DIR", default=None,
                    help="parent of the scratch directories (default: $TMPDIR)")
    args = ap.parse_args(argv)
    scratch_parent = args.workdir
    if args.write_restarts:
        outdir = Path(args.write_restarts)
        outdir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="kelp_golden_",
                                         dir=scratch_parent) as d:
            expected = _restart_fixtures(outdir, Path(d))
        (outdir / "expected.json").write_text(
            json.dumps(expected, indent=1, sort_keys=True) + "\n")
        for p in sorted(outdir.iterdir()):
            print(f"{p.name:30s} {p.stat().st_size:8d} B")
        return 0
    if args.set is None:
        ap.error("--write and --check need --set")
    names = _case_names(args.set)
    target = Path(args.write or args.check)
    failed = []
    if args.write:
        target.mkdir(parents=True, exist_ok=True)
    bitwise = bool(args.check) and golden_env_matches(target)
    for name in names:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="kelp_golden_",
                                         dir=scratch_parent) as d:
            try:
                res = run_case(name, Path(d) / name)
            except AssertionError as exc:
                if args.write:
                    raise
                failed.append(name)
                print(f"{name:28s} BUILDER CHECK FAILED: {exc!r}")
                continue
        path = target / f"{name}.npz"
        if args.write:
            np.savez_compressed(path, **res)
            print(f"{name:28s} {time.perf_counter() - t0:7.2f} s "
                  f"{path.stat().st_size:8d} B")
        else:
            try:
                compare(res, load_golden(path), bitwise)
                print(f"{name:28s} ok ({'bitwise' if bitwise else 'tolerance'})")
            except AssertionError as exc:
                failed.append(name)
                print(f"{name:28s} DIFFERS: " + " | ".join(str(exc).split("\n")))
    if args.write:
        write_env_fingerprint(target)
        from kelp import tracking
        (target / "SOURCE.txt").write_text(tracking._kelp_version() + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
