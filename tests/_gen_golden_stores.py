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

The 3-D cases (:data:`CASES_3D`, frozen on 1.3.1 in their own directories
``tests/data/golden_stores_3d`` and ``tests/data/golden_stores_3d_nojit``)
pin configured 3-D runs with the vertical Az kick: a z-level run with
beaching, two pulses, a maximum age and statistics; the Az field (frozen again
with its Metropolis kick), RK4 backward; FESOM-C sigma with Euler and RK2; a cut and resumed
HEALPix run; two particle shards merged; and the first of them with a
module that declares only properties.  Every case but the last runs twice,
without a ``modules`` key and with ``modules: {}``, and its builder asserts
that the two runs write the same files bit for bit (:func:`_twin`)::

    python tests/_gen_golden_stores.py --write tests/data/golden_stores_3d --set jit3d
    NUMBA_DISABLE_JIT=1 python tests/_gen_golden_stores.py --write tests/data/golden_stores_3d_nojit --set nojit3d

The status cases (:data:`CASES_STATUS`, frozen before the module statuses
reach the statistics, in ``tests/data/golden_stores_status`` and
``tests/data/golden_stores_status_nojit``) pin every statistics item that
reads the particle status, through a 3-D z-level run with beaching, two
pulses, a maximum age and reasons tracked: the run (also with
``modules: {}``) with the ``kelp info`` lines of its section (a text role,
``info_txt``), and the same configuration as two resumed jobs and as two
merged particle shards (the statistics roles ``stats_jobs`` and
``stats_shards``)::

    python tests/_gen_golden_stores.py --write tests/data/golden_stores_status --set jitstatus
    NUMBA_DISABLE_JIT=1 python tests/_gen_golden_stores.py --write tests/data/golden_stores_status_nojit --set nojitstatus

The z-level cases ``az_zlevel_beach_maxage``, ``probe_module_zlevel``, ``az_shard_concat`` and
``status_items_*`` were frozen again when a step of the bed became a wall: their particles
differ where they met the bed of their element.

``--check <dir> --set <set>`` builds every case of the set again in a fresh
directory and compares it with ``<dir>``.
"""
from __future__ import annotations

import argparse
import contextlib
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
#: The 3-D cases, generated on the source before the live module statuses
#: (their own directories, ``tests/data/golden_stores_3d`` and
#: ``tests/data/golden_stores_3d_nojit``).
CASES_3D: Dict[str, Callable[[Path], Dict[str, Path]]] = {}
#: The 3-D cases also stored for ``NUMBA_DISABLE_JIT=1`` (all of them).
NOJIT_CASES_3D: Tuple[str, ...] = (
    "az_healpix_resume", "az_shard_concat", "az_sigma_fesomc",
    "az_var_field_rk4_bwd", "az_zlevel_beach_maxage", "probe_module_zlevel")
#: The status-reading statistics cases, generated on the source before the
#: module statuses reach the statistics (their own directories,
#: ``tests/data/golden_stores_status`` and
#: ``tests/data/golden_stores_status_nojit``).
CASES_STATUS: Dict[str, Callable[..., Dict[str, Path]]] = {}
#: The status cases also stored for ``NUMBA_DISABLE_JIT=1`` (all of them).
NOJIT_CASES_STATUS: Tuple[str, ...] = (
    "status_items_zlevel", "status_items_zlevel_split")


def _case(name: str):
    def deco(fn):
        CASES[name] = fn
        return fn
    return deco


def _is_stats_role(role: str) -> bool:
    """A statistics store: ``stats`` or a ``stats_*`` role (``stats_jobs``,
    ``stats_shards``)."""
    return role == "stats" or role.startswith("stats_")


def _is_text_role(role: str) -> bool:
    """A text file, one line per row: a ``*_txt`` role (``info_txt``)."""
    return role.endswith("_txt")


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
    field otherwise.  A statistics role is ``stats`` or ``stats_*``; a text
    role (``*_txt``) has nothing to check.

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
        if _is_text_role(role):
            continue                    # a text file has no attributes to check
        if _is_stats_role(role):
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
    ``<role>/data__<var>`` per trajectory store or restart,
    ``<role>/manifest`` for a statistics store (role ``stats`` or
    ``stats_*``) and ``<role>/lines`` for a text file (role ``*_txt``: its
    lines, the work directory ``<work>``)."""
    from tests._gen_statistics_golden import manifest_of
    check_raw(paths)
    out: Dict[str, np.ndarray] = {}
    for role in sorted(paths):
        path = Path(paths[role])
        if _is_stats_role(role):
            man = manifest_of(path)
            root = man["/"]["attrs"]
            if "compat" in root:
                root["compat"] = normalise_record(root["compat"], workdir,
                                                  form="compat")
            man = _sub_work(man, _prefixes(workdir))
            out[f"{role}/manifest"] = _dumps(man)
            continue
        if _is_text_role(role):
            lines = Path(path).read_text(encoding="utf-8").splitlines()
            out[f"{role}/lines"] = _dumps(_sub_work(lines, _prefixes(workdir)))
            continue
        desc = (describe_zarr(path, workdir) if str(path).endswith(".zarr")
                else describe_netcdf(path, workdir))
        for k, v in desc.items():
            out[f"{role}/{k}"] = v
    return out


def run_case(name: str, workdir: Path, *,
             stats: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
    """Build case ``name`` in ``workdir`` (created) and describe it.

    The case is looked up in :data:`CASES`, :data:`CASES_3D`, else
    :data:`CASES_STATUS`.  ``stats`` (status cases only; None =
    :data:`_STATS_STATUS`) is the statistics section passed to the status
    builder, so a test may run a case with another spelling of the same
    section without editing the generator; ``stats`` for a case of the
    other two tables raises TypeError."""
    workdir = Path(workdir)
    if name in CASES or name in CASES_3D:
        if stats is not None:
            raise TypeError(f"run_case: stats= is for the status cases only, "
                            f"not {name!r}")
        workdir.mkdir(parents=True, exist_ok=True)
        build = CASES[name] if name in CASES else CASES_3D[name]
        return describe(build(workdir), workdir)
    build = CASES_STATUS[name]
    workdir.mkdir(parents=True, exist_ok=True)
    paths = build(workdir, stats=_STATS_STATUS if stats is None else stats)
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
    json_keys = ("/meta", "/manifest", "/lines")
    for k in sorted(exp):
        if k.endswith(json_keys):
            a, b = json.loads(str(got[k])), json.loads(str(exp[k]))
            d = _first_json_diff(a, b)
            assert d is None, f"{k}: {d}"
            if k.endswith("/meta"):
                metas[k[:-len("/meta")]] = _var_specs(b)
    for k in sorted(exp):
        if k.endswith(json_keys):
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
# the 3-D cases: vertical diffusion through configured runs
# ---------------------------------------------------------------------------

def _case3d(name: str):
    """Register a builder ``fn(workdir) -> {role: path}`` into
    :data:`CASES_3D`; the names are unique across both case tables."""
    def deco(fn):
        if name in CASES or name in CASES_3D:
            raise ValueError(f"golden case {name!r} is registered twice")
        CASES_3D[name] = fn
        return fn
    return deco


def _twin(build, workdir: Path) -> Dict[str, Path]:
    """``build(subdir, modules)`` twice, in ``workdir/"none"`` and
    ``workdir/"empty"``: ``modules`` None (no key) and ``{}`` (an empty
    section).  Each run is described against its own subdirectory (so the
    normaliser removes the two prefixes) and the two descriptions must agree
    bit for bit; returns the paths of the run without the key."""
    workdir = Path(workdir)
    none_dir, empty_dir = workdir / "none", workdir / "empty"
    none_dir.mkdir(parents=True, exist_ok=True)
    empty_dir.mkdir(parents=True, exist_ok=True)
    paths = build(none_dir, None)
    twin = build(empty_dir, {})
    try:
        compare(describe(twin, empty_dir), describe(paths, none_dir), bitwise=True)
    except AssertionError as exc:
        raise AssertionError(f"modules: {{}} writes what no modules key writes: "
                             f"the two runs differ: {exc}") from None
    return paths


@contextlib.contextmanager
def _registered(cls, *, check: bool = True):
    """``register_module(cls)`` for the duration of a case (``check=False``: without the
    check of its id against the built-in modules); the module is
    removed from the registry's runtime table afterwards."""
    from kelp.engine import registry
    if check:
        registry.register_module(cls)
    else:
        registry._RUNTIME_MODULES[cls.name] = cls
    try:
        yield cls
    finally:
        registry._RUNTIME_MODULES.pop(cls.name, None)


def _cf_time(n_time: int) -> Tuple[str, np.ndarray, Dict[str, str]]:
    """The hourly CF time coordinate of the z-level cases, from
    ``tests/_stats_synth.T0``."""
    from tests._stats_synth import FILE_DT, T0
    times = np.arange(int(n_time), dtype=np.float64) * FILE_DT
    units = "seconds since " + T0.replace("T", " ") + ":00"
    return ("time", times, {"units": units, "calendar": "proleptic_gregorian"})


def _zlevel_files(workdir: Path, *, depth, eta, n_time: int,
                  with_av: bool = False) -> Tuple[Path, Path]:
    """The 3-D z-level node case on disk: a UGRID FESOM2 mesh diagnostic with
    the geometry of ``tests/_gen_golden_3d._run_mesh`` and a data file with
    the fields of ``tests/_gen_golden_3d._fesom2_node_ds`` (``unod``,
    ``vnod``, ``w``, ``ssh``; with ``with_av`` also ``Av`` on ``(time, nz,
    nod2)``, growing with depth) on a CF time axis.  Asserts that the loaded
    mesh has the nodes, depth and levels of ``_run_mesh(depth)``.  Returns
    ``(mesh path, data path)``."""
    from types import SimpleNamespace
    from kelp.readers import get_reader
    from tests._fesom2_synth import write_meshdiag
    from tests._gen_golden_3d import RUN_LEVELS, _fesom2_node_ds, _run_mesh
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    mesh = _run_mesh(depth)
    levels = np.asarray(RUN_LEVELS, dtype=np.float64)
    mesh_path = write_meshdiag(
        workdir / "fesom.mesh.diag.nc", "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes) + 1),
        zbar=-levels, zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64))
    ds = _fesom2_node_ds(mesh, int(n_time), np.asarray(eta, dtype=np.float64))
    if with_av:
        av = 1.0e-4 + 4.0e-5 * levels[None, :, None] + np.zeros(
            (int(n_time), levels.size, mesh.n_nodes))
        ds["Av"] = (("time", "nz", "nod2"), np.ascontiguousarray(av))
    ds = ds.assign_coords(time=_cf_time(n_time))
    data_path = workdir / "data.nc"
    ds.to_netcdf(data_path)
    loaded = get_reader("fesom2").load_mesh(
        SimpleNamespace(type="fesom2", meshpath=str(mesh_path)))
    np.testing.assert_array_equal(loaded.nodes_lon, mesh.nodes_lon)
    np.testing.assert_array_equal(loaded.nodes_lat, mesh.nodes_lat)
    np.testing.assert_array_equal(loaded.depth, mesh.depth)
    np.testing.assert_array_equal(loaded.sigma, mesh.sigma)
    return mesh_path, data_path


def _seed_text(seeds) -> str:
    return "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in seeds)


def _yaml3d(workdir: Path, *, mesh: Dict[str, Any], data: Path, seeds,
            mode: Dict[str, Any], numerics: Dict[str, Any],
            time_: Dict[str, Any], statistics=None, modules=None,
            output: str = "out.zarr") -> Path:
    """The YAML of a 3-D run in ``workdir``: ``mesh`` the mesh section,
    ``data`` the data file, ``seeds`` rows ``(lon, lat, z)`` (written to
    ``seeds.dat``) or the path of a seed file; ``modules`` None writes no
    key, ``{}`` an empty section."""
    import yaml
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if isinstance(seeds, (str, Path)):
        seed_file = Path(seeds)
    else:
        seed_file = workdir / "seeds.dat"
        seed_file.write_text(_seed_text(seeds))
    doc: Dict[str, Any] = {
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0, **mode},
        "numerics": {"output_freq": 1, **numerics},
        "mesh": dict(mesh),
        "data": {"ncinput": str(data), "inicloud": str(seed_file),
                 "output_path": str(workdir / output),
                 "time_averaging": "instant"},
        "time": dict(time_),
    }
    if statistics is not None:
        doc["statistics"] = statistics
    if modules is not None:
        doc["modules"] = modules
    cfg = workdir / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg


def _outputs(workdir: Path) -> Dict[str, Path]:
    """``traj``, ``restart`` and ``stats`` of a resume-mode run in
    ``workdir`` (``tests/_resume_helpers._discover_outputs``), the ones
    present."""
    from tests import _resume_helpers as rh
    traj, stats, restart = rh._discover_outputs(Path(workdir))
    out = {"traj": traj, "restart": restart, "stats": stats}
    return {k: v for k, v in out.items() if v is not None}


def _assert_kicked(traj, label: str) -> None:
    """The vertical kick moved the particles: across the particles with a
    finite first and last depth, the spread of the last minus the first
    depth exceeds 0.5 m."""
    z = np.asarray(traj["z"], dtype=np.float64)
    first = z[:, 0]
    last = np.array([row[np.isfinite(row)][-1] if np.isfinite(row).any()
                     else np.nan for row in z])
    d = (last - first)[np.isfinite(last - first)]
    assert d.size >= 2 and float(np.std(d)) > 0.5, (label, d)


#: The z-level node layout of the 3-D cases (``tests/_gen_golden_3d``).
_ZMODE = {"var_u": "unod", "var_v": "vnod", "var_w": "w", "var_eta": "ssh"}
_ZNUM = {"dt": DT, "uv_interp": "barycentric", "w_interp": "barycentric",
         "temporal_interp": True}


def _strip_depth(lon, lat):
    """The strip of ``tests/_gen_golden_3d._beaching_resuspension_rk2``:
    1 m at lon 5.5 between lat 4.5 and 5.5, 90 m elsewhere."""
    d = np.full(np.shape(lon), 90.0)
    d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
    return d


def _deep(lon, lat):
    return np.full(np.shape(lon), 90.0)


#: The ssh series of ``az_zlevel_beach_maxage`` (one record per step): the
#: strip dries on the falling tide (records 2-4 and 8-10) and rewets.
_BEACH_ETA = [0.0, -0.45, -0.85, -0.85, -0.85, 0.0, 0.3, 0.0, -0.85, -0.85,
              -0.85, 0.0, 0.0, 0.0]
#: Eight seed rows, released in two pulses (16 particles): six around the
#: strip, one in a coastal element, one deep.
_BEACH_SEEDS = [(5.3, 4.6, 0.3), (5.45, 5.0, 0.5), (5.6, 5.4, 0.8),
                (5.3, 5.3, 0.4), (5.45, 4.7, 0.6), (5.6, 4.9, 0.2),
                (4.1, 4.2, 20.0), (4.6, 4.8, 40.0)]
#: The statistics section of ``az_zlevel_beach_maxage``.
_STATS_3D = {
    "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
    "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
    "end_record": True,
    "items": [
        {"name": "bgt", "type": "budget", "window": "q", "by": ["window"]},
        {"name": "presence", "type": "counts", "grid": "g", "by": ["cell"]},
        {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
        {"name": "at_age", "type": "snapshots", "grid": "g", "by": ["cell"],
         "ages_days": [0.125, 0.25]},
        {"name": "sec", "type": "crossings", "by": ["line", "direction"],
         "lines": {"inline": [{"name": "m538",
                               "coords": [[5.38, 4.4], [5.38, 5.6]]}]}},
    ],
}
#: Steps of ``az_zlevel_beach_maxage``.
_BEACH_STEPS = 12


def _beach_maxage_run(subdir: Path, modules) -> Dict[str, Path]:
    """The run of ``az_zlevel_beach_maxage`` in ``subdir`` (resume mode, a
    standalone restart beside the statistics store)."""
    from tests import _resume_helpers as rh
    mesh, data = _zlevel_files(subdir, depth=_strip_depth, eta=_BEACH_ETA,
                               n_time=len(_BEACH_ETA))
    cfg = _yaml3d(
        subdir, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
        seeds=_BEACH_SEEDS, mode=_ZMODE,
        numerics={**_ZNUM, "integrator": "rk2",
                  "diffusion": {"enabled": True, "az_enabled": True,
                                "az_const": 5.0e-3, "seed": 7},
                  "beaching": {"enabled": True,
                               "criteria": ["depth", "coastal_element"],
                               "depth_min": 0.3, "use_eta": True,
                               "resuspension": "auto", "min_wet_steps": 1}},
        time_={"start_time_idx": 0, "n_steps": _BEACH_STEPS, "n_pulses": 2,
               "pulse_interval": 4 * DT, "max_age_days": 6 * DT / 86400.0},
        statistics=_STATS_3D, modules=modules, output="out.nc")
    rh.uncut(cfg)
    return _outputs(subdir)


def _check_beach_maxage(paths: Dict[str, Path]) -> None:
    """The run exercises what the case pins: the kick, a stranding, a
    release, an expiry from BEACHED and one from ALIVE, the budget's row
    sum."""
    from kelp.core.particles import ParticleStatus as S
    from kelp.statistics.read import open_statistics
    traj = _traj(paths["traj"])
    _assert_kicked(traj, "az_zlevel_beach_maxage")
    st = _statuses(traj)
    A, B, E = int(S.ALIVE), int(S.BEACHED), int(S.EXPIRED)
    assert (st == B).any(), st
    released = [(row[:-1] == B) & (row[1:] == A) for row in st]
    assert any(r.any() for r in released), st
    before = []
    for row in st:
        k = np.flatnonzero(row == E)
        if k.size:
            assert k[0] >= 1, row
            before.append(int(row[k[0] - 1]))
    assert B in before and A in before, (before, st)
    bgt = open_statistics(str(paths["stats"])).items["bgt"]
    n_p = st.shape[0]
    total = int(bgt["count"].values.sum())
    assert total == n_p * _BEACH_STEPS, (total, n_p, _BEACH_STEPS)


@_case3d("az_zlevel_beach_maxage")
def _az_zlevel_beach_maxage(workdir: Path) -> Dict[str, Path]:
    """A 3-D z-level run with the constant vertical Az kick, RK2, depth and
    coastal-element beaching on a falling and rising tide with
    ``resuspension: auto``, two pulses and ``time.max_age_days`` of six
    steps (stranded particles expire too), and a statistics section of
    ``budget``, ``counts``, ``failures``, ``snapshots``, ``crossings`` and
    the end record; resume mode through the CLI, NetCDF."""
    paths = _twin(_beach_maxage_run, workdir)
    _check_beach_maxage(paths)
    return paths


@_case3d("az_var_field_rk4_bwd")
def _az_var_field_rk4_bwd(workdir: Path) -> Dict[str, Path]:
    """The vertical Az kick from the field ``Av``, 12 sub-steps of 300 s (frozen with
    the Metropolis kick, after 1.4.0), RK4, backward from the last record, a checkpoint every four steps; resume
    mode through the CLI, Zarr."""
    from tests import _resume_helpers as rh
    n_time = 12

    def build(subdir: Path, modules) -> Dict[str, Path]:
        mesh, data = _zlevel_files(subdir, depth=_deep, eta=np.zeros(n_time),
                                   n_time=n_time, with_av=True)
        seeds = [(4.3 + 0.2 * i, 4.3 + 0.13 * i, 5.0 + 9.0 * i) for i in range(8)]
        cfg = _yaml3d(
            subdir, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
            seeds=seeds, mode={**_ZMODE, "time_dir": -1.0},
            numerics={**_ZNUM, "integrator": "rk4", "checkpoint_freq": 4,
                      "diffusion": {"enabled": True, "az_enabled": True,
                                    "var_az": "Av", "seed": 11}},
            time_={"start_time_idx": n_time - 1, "n_steps": 10},
            modules=modules, output="out.zarr")
        rh.uncut(cfg)
        out = _outputs(subdir)
        return {"traj": out["traj"], "restart": out["restart"]}

    paths = _twin(build, workdir)
    assert _global_attrs(paths["traj"]).get("diffusion_var_az") == "Av"
    _assert_kicked(_traj(paths["traj"]), "az_var_field_rk4_bwd")
    return paths


def _fesomc_file(path: Path) -> Path:
    """The FESOM-C sigma file of ``tests/_gen_golden_3d._fesomc_sigma_rk2``
    (stretched sigma, a sloping bed, a tide, a dia-sigma flux, layered
    element u/v)."""
    from tests._gen_golden_3d import _c
    from tests.test_fesomc_w_contract import SIG_S, _grid, _write
    lon_n, lat_n, tris, _nv = _grid()
    sig = SIG_S
    K, E = sig.size, tris.shape[0]
    n_time = 7
    times = np.arange(n_time) * 900.0
    tide = 0.8 * np.sin(2.0 * np.pi * times / 5400.0)
    eta = tide[:, None] * (1.0 + 0.1 * (lon_n - 5.0))[None, :]
    depth = 12.0 + 6.0 * (lat_n + 1.0) + 2.0 * (lon_n - 4.0)
    H = depth[None, :] + eta
    wvel = 2e-5 * H[:, None, :] * np.sin(np.pi * (1.0 - sig))[None, :, None]
    wvel[:, 0, :] = 0.0
    wvel[:, -1, :] = 0.0
    kk = ((np.arange(K - 1) + 0.5) / (K - 1))[None, None, :]
    lonc = lon_n[tris].mean(1)[None, :, None]
    latc = lat_n[tris].mean(1)[None, :, None]
    ph = 2.0 * np.pi * times[:, None, None] / 5400.0
    u_e = 0.25 * (1.0 - 0.5 * kk) * (1.0 + 0.3 * (lonc - 5.0)) + 0.05 * np.cos(ph)
    v_e = 0.15 * (1.0 + 0.4 * kk) * (1.0 + 0.2 * latc) - 0.04 * np.sin(ph)
    shp = (n_time, E, K - 1)
    return _write(path, times, eta, _c(wvel), sig=sig,
                  u_elem=_c(np.broadcast_to(u_e, shp)),
                  v_elem=_c(np.broadcast_to(v_e, shp)), depth=depth)


@_case3d("az_sigma_fesomc")
def _az_sigma_fesomc(workdir: Path) -> Dict[str, Path]:
    """FESOM-C sigma coordinates with the constant vertical Az kick: an
    Euler and an RK2 run (linear time blend) on the file of
    ``_fesomc_sigma_rk2``; resume mode through the CLI."""
    from tests import _resume_helpers as rh
    lon = np.concatenate([np.repeat([4.6, 5.0, 5.4], 3), [5.996, 5.998]])
    lat = np.concatenate([np.tile([-0.4, 0.0, 0.4], 3), [0.3, -0.4]])
    frac = np.concatenate([np.tile([0.1, 0.4, 0.8], 3), [0.5, 0.95]])
    h0 = 12.0 + 6.0 * (lat + 1.0) + 2.0 * (lon - 4.0)
    seeds = list(zip(lon, lat, frac * h0))

    def build(subdir: Path, modules) -> Dict[str, Path]:
        out = {}
        for integ in ("euler", "rk2"):
            d = Path(subdir) / integ
            d.mkdir(parents=True, exist_ok=True)
            data = _fesomc_file(d / "fesomc.nc")
            cfg = _yaml3d(
                d, mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                seeds=seeds, mode={},
                numerics={"dt": 450.0, "integrator": integ,
                          "temporal_interp": True,
                          "temporal_reconstruction": "linear",
                          "w_interp": "leastsq",
                          "diffusion": {"enabled": True, "az_enabled": True,
                                        "az_const": 1.0e-3, "seed": 3}},
                time_={"start_time_idx": 0, "n_steps": 12},
                modules=modules, output="out.nc")
            rh.uncut(cfg)
            out[f"traj_{integ}"] = _outputs(d)["traj"]
        return out

    paths = _twin(build, workdir)
    te, tr = _traj(paths["traj_euler"]), _traj(paths["traj_rk2"])
    assert not np.array_equal(np.asarray(te["z"]), np.asarray(tr["z"]),
                              equal_nan=True)
    _assert_kicked(te, "az_sigma_fesomc euler")
    _assert_kicked(tr, "az_sigma_fesomc rk2")
    return paths


@_case3d("az_healpix_resume")
def _az_healpix_resume(workdir: Path) -> Dict[str, Path]:
    """The synthetic 3-D HEALPix run of ``tests/test_resume_bitwise.py``
    with the constant vertical Az kick, cut after global step 4 and
    resumed (Zarr, statistics); the run without the modules key is also
    checked bit for bit against the uncut run."""
    import pytest
    import yaml
    pytest.importorskip("healpy")
    from tests import _resume_helpers as rh
    from tests.test_resume_bitwise import _build_healpix_3d_yaml

    def build(subdir: Path, modules) -> Dict[str, Path]:
        cfg = _build_healpix_3d_yaml(Path(subdir))
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        doc["numerics"]["diffusion"] = {"enabled": True, "az_enabled": True,
                                        "az_const": 2.0e-3, "seed": 5}
        if modules is not None:
            doc["modules"] = modules
        cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        if modules is None:
            rh.uncut(cfg)
            rh.move_outputs(Path(subdir), Path(subdir) / "ref")
        rcs = rh.jobs(cfg, (4,))
        assert rcs == [75, 0], rcs
        if modules is None:
            rh.assert_runs_equal(Path(subdir), Path(subdir) / "ref",
                                 label="az_healpix_resume")
        return _outputs(Path(subdir))

    paths = _twin(build, workdir)
    _assert_kicked(_traj(paths["traj"]), "az_healpix_resume")
    return paths


@_case3d("az_shard_concat")
def _az_shard_concat(workdir: Path) -> Dict[str, Path]:
    """Two particle shards (``utils/split_seeds.py``) of a z-level run with
    the vertical Az kick and horizontal diffusion, each through the CLI,
    merged by ``utils/concat_trajectories.py``; the run without the modules
    key is also checked bit for bit against the unsharded run."""
    import copy as _copy
    import yaml
    from tests import _resume_helpers as rh
    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import concat_trajectories
    import split_seeds
    n_time = 10
    seeds = [(4.25 + 0.12 * i, 4.3 + 0.11 * ((7 * i) % 12), 6.0 + 6.5 * i)
             for i in range(12)]

    def config(d: Path, modules) -> Path:
        mesh, data = _zlevel_files(d, depth=_deep, eta=np.zeros(n_time),
                                   n_time=n_time)
        return _yaml3d(
            d, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
            seeds=seeds, mode=_ZMODE,
            numerics={**_ZNUM, "integrator": "rk2",
                      "diffusion": {"enabled": True, "kh_zonal": 25.0,
                                    "kh_meridional": 25.0, "az_enabled": True,
                                    "az_const": 5.0e-3, "seed": 23}},
            time_={"start_time_idx": 0, "n_steps": 8},
            modules=modules, output="out.zarr")

    def build(subdir: Path, modules) -> Dict[str, Path]:
        subdir = Path(subdir)
        base = config(subdir / "base", modules)
        shards_dir = subdir / "shards"
        shards_dir.mkdir()
        split_seeds.main([str(subdir / "base" / "seeds.dat"), "--shards", "2",
                          "--outdir", str(shards_dir)])
        files = sorted(shards_dir.glob("seeds_shard*.dat"))
        assert len(files) == 2, files
        offsets = [f.read_text().splitlines()[0] for f in files]
        assert offsets == ["# kelp particle_offset 0",
                           "# kelp particle_offset 6"], offsets
        doc = yaml.safe_load(base.read_text(encoding="utf-8"))
        trajs = []
        for k, sfile in enumerate(files):
            sdir = subdir / f"shard_{k}"
            sdir.mkdir()
            sdoc = _copy.deepcopy(doc)
            sdoc["data"]["inicloud"] = str(sfile)
            sdoc["data"]["output_path"] = str(sdir / f"out_s{k}.zarr")
            scfg = sdir / "config.yaml"
            scfg.write_text(yaml.safe_dump(sdoc, sort_keys=False), encoding="utf-8")
            rh.uncut(scfg)
            trajs.append(sdir / f"out_s{k}.zarr")
        merged = subdir / "merged.zarr"
        concat_trajectories.main([str(merged), *(str(p) for p in trajs)])
        if modules is None:
            rh.uncut(base)
            rh.assert_stores_bitwise(merged, subdir / "base" / "out.zarr",
                                     skip_attrs=("kelp_run_record", "sharded_from"),
                                     label="az_shard_concat")
        return {"traj_merged": merged}

    paths = _twin(build, workdir)
    _assert_kicked(_traj(paths["traj_merged"]), "az_shard_concat")
    return paths


@_case3d("probe_module_zlevel")
def _probe_module_zlevel(workdir: Path) -> Dict[str, Path]:
    """``az_zlevel_beach_maxage`` with a module that declares properties
    only (``tests/_module_probe.Probe``, ``modules: {probe: {level: 0.5}}``):
    the trajectories equal those of the run without modules bit for bit,
    and the run record holds the ``modules`` section.  The committed stores
    name the module id 40, which a built-in module has now: the case puts the
    module with that id into the registry's table itself."""
    from tests._module_probe import Probe
    workdir = Path(workdir)
    base = _beach_maxage_run(workdir / "base", None)
    stored = type("StoredProbe", (Probe,), {"module_id": 40})
    with _registered(stored, check=False):
        paths = _beach_maxage_run(workdir / "probe", {"probe": {"level": 0.5}})
    a, b = _traj(paths["traj"]), _traj(base["traj"])
    for name in ("lon", "lat", "z", "status", "vel_u", "vel_v", "vel_w"):
        assert_bitwise(np.asarray(a[name]), np.asarray(b[name]), name)
    rec = json.loads(str(_global_attrs(paths["traj"])["kelp_run_record"]))
    assert rec.get("modules", {}).get("probe", {}).get("id") == stored.module_id, rec
    return paths


# ---------------------------------------------------------------------------
# the status cases: the statistics items that read the particle status
# ---------------------------------------------------------------------------

def _case_status(name: str):
    """Register a builder ``fn(workdir, *, stats) -> {role: path}`` into
    :data:`CASES_STATUS`; the names are unique across the three case
    tables."""
    def deco(fn):
        if name in CASES or name in CASES_3D or name in CASES_STATUS:
            raise ValueError(f"golden case {name!r} is registered twice")
        CASES_STATUS[name] = fn
        return fn
    return deco


def _days(steps: int) -> float:
    return steps * DT / 86400.0


#: Steps of the status cases.
_STATUS_STEPS = 11
#: The release offset of the second pulse and the maximum age (steps).
_STATUS_PULSE = 4
_STATUS_MAX_AGE = 6
#: The snapshot ages of the status cases (steps).
_STATUS_AGES = (2, 4, 8)
#: Seven seed rows (lon, lat, depth), released in two pulses (14 particles):
#: two in the drying strip, one that crosses the section line ``m538`` into
#: the strip, one in a coastal element that crosses the horizon, one in deep
#: water that crosses the cell face at lon 5.5, and two at the east edge
#: that leave the mesh.
_STATUS_SEEDS = [(5.3, 4.6, 0.3), (5.45, 5.0, 0.5), (5.372, 5.1, 0.5),
                 (4.1, 4.2, 20.0), (5.49, 4.15, 40.0), (5.99, 4.6, 10.0),
                 (5.995, 5.2, 30.0)]
#: The statistics section of the status cases: every item that reads the
#: particle status, with both values of ``status`` on ``counts`` and
#: ``snapshots``, the per-particle snapshot codes, the end record (with the
#: reasons and the maximum age), the first line reached, the face transports
#: and a ``delta_`` quantity.
_STATS_STATUS: Dict[str, Any] = {
    "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
    "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
    "depth_bins": {"layers": [0.0, 0.5, 1.0, 50.0]},
    "cohorts": {"by": ["release_time"]},
    "end_record": True,
    "items": [
        {"name": "bgt", "type": "budget", "window": "q", "by": ["window", "cohort"]},
        {"name": "wet", "type": "counts", "grid": "g", "by": ["cell"],
         "status": "alive_and_beached"},
        {"name": "cells", "type": "counts", "grid": "g", "by": ["cell"]},
        {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
        {"name": "at_age", "type": "snapshots", "grid": "g", "by": ["cell", "cohort"],
         "ages_days": [_days(a) for a in _STATUS_AGES], "per_particle": True},
        {"name": "at_age_ab", "type": "snapshots", "grid": "g", "by": ["cell"],
         "ages_days": [_days(a) for a in _STATUS_AGES],
         "status": "alive_and_beached"},
        {"name": "sec", "type": "crossings", "by": ["line", "direction"],
         "per_particle": True, "first_of_set": True,
         "lines": {"inline": [{"name": "m538",
                               "coords": [[5.38, 4.4], [5.38, 5.6]]}]}},
        {"name": "h", "type": "horizon_crossings", "depth": 18.5,
         "by": ["direction"]},
        {"name": "faces", "type": "face_transports", "grid": "g",
         "faces": ["east", "north", "down"], "vertical": {"depth_bins": "layers"}},
        {"name": "zs", "type": "sums", "grid": "g", "by": ["cell"], "quantities": ["z"]},
        {"name": "dz", "type": "sums", "grid": "g", "by": ["cell"],
         "quantities": ["delta_z"]},
    ],
}
#: The beaching of the status cases.
_STATUS_BEACH = {"enabled": True, "criteria": ["depth", "coastal_element"],
                 "depth_min": 0.3, "use_eta": True, "resuspension": "auto",
                 "min_wet_steps": 1}


def _status_yaml(subdir: Path, *, stats: Dict[str, Any], modules=None,
                 seeds=None, pulsed: bool = True,
                 numerics: Optional[Dict[str, Any]] = None) -> Path:
    """The configuration of the status cases in ``subdir``: the z-level
    geometry and tide of ``az_zlevel_beach_maxage`` without diffusion, RK2,
    reasons tracked, depth and coastal-element beaching, the maximum age,
    ``stats`` (deep-copied) as the statistics section.  ``pulsed``: two
    pulses by ``time.n_pulses``; otherwise ``seeds`` carries the release
    offsets in its fourth column (rows or a seed file)."""
    mesh, data = _zlevel_files(subdir, depth=_strip_depth, eta=_BEACH_ETA,
                               n_time=len(_BEACH_ETA))
    time_: Dict[str, Any] = {"start_time_idx": 0, "n_steps": _STATUS_STEPS,
                             "max_age_days": _days(_STATUS_MAX_AGE)}
    if pulsed:
        time_.update(n_pulses=2, pulse_interval=_STATUS_PULSE * DT)
    return _yaml3d(
        subdir, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
        seeds=_STATUS_SEEDS if seeds is None else seeds,
        mode={**_ZMODE, "track_failure_reason": True},
        numerics={**_ZNUM, "integrator": "rk2",
                  "beaching": copy.deepcopy(_STATUS_BEACH), **(numerics or {})},
        time_=time_, statistics=copy.deepcopy(stats), modules=modules,
        output="out.nc")


def _info_txt(cfg: Path, out: Path) -> Path:
    """``kelp.statistics.config.info_lines`` of the loaded configuration and
    the dataset a run opens, one line per row, written to ``out``."""
    import inspect
    from kelp.core.config import load_config
    from kelp.readers import get_reader
    from kelp.statistics.config import info_lines
    from kelp.tracking import _open_run_dataset
    config = load_config(str(cfg))
    reader = get_reader(config.mesh.type)
    if "mode_cfg" in inspect.signature(reader.load_mesh).parameters:
        mesh = reader.load_mesh(config.mesh, mode_cfg=config.mode)
    else:
        mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    try:
        lines = info_lines(config, ds)
    finally:
        ds.close()
    out.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return out


def _status_items_zlevel_run(workdir: Path, *,
                             stats: Dict[str, Any] = _STATS_STATUS,
                             modules: Optional[Dict[str, Any]] = None
                             ) -> Dict[str, Path]:
    """The run of ``status_items_zlevel`` in ``workdir`` (resume mode through
    the CLI, NetCDF, a standalone restart beside the statistics store) and
    the ``kelp info`` statistics lines of its configuration (role
    ``info_txt``).  ``stats`` is the statistics section (deep-copied before
    use), ``modules`` the run's modules section (None = no key)."""
    from tests import _resume_helpers as rh
    workdir = Path(workdir)
    cfg = _status_yaml(workdir, stats=stats, modules=modules)
    rh.uncut(cfg)
    out = _outputs(workdir)
    out["info_txt"] = _info_txt(cfg, workdir / "info.txt")
    return out


def _budget_row_sums(stats_path: Path, n_particles: int) -> None:
    """The ``budget`` item ``bgt``: per window, the count over every status
    and cohort plus ``no_cohort`` is ``P`` times the sampled step ends of
    the window (``steps_in_window``); the store total, with ``outside``, is
    ``P`` times the steps of the run."""
    from kelp.statistics.read import open_statistics
    bgt = open_statistics(str(stats_path)).items["bgt"]
    count, nc = bgt["count"], bgt["no_cohort"]
    per_window = (count.sum(dim=[d for d in count.dims if d != "window"]).values
                  + nc.sum(dim=[d for d in nc.dims if d != "window"]).values)
    want = n_particles * bgt["steps_in_window"].values
    assert (per_window == want).all(), (per_window, want)
    total = int(per_window.sum()) + int(bgt["outside"].values)
    assert total == n_particles * _STATUS_STEPS, (total, n_particles)


def _check_status_items(paths: Dict[str, Path]) -> None:
    """The run exercises what the case pins: a stranding, a release, an
    exit, an expiry from ALIVE and one from BEACHED, a stranded particle at
    a snapshot age, a crossing of the line, of the horizon and of a face, a
    summed depth change, and the ``budget`` row sums."""
    from kelp.core.particles import ParticleStatus as S
    from kelp.statistics.read import open_statistics
    st = _statuses(_traj(paths["traj"]))
    A, B, O, E = int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE), int(S.EXPIRED)
    assert (st == B).any(), st
    assert any(((row[:-1] == B) & (row[1:] == A)).any() for row in st), st
    assert (st == O).any(), st
    before = []
    for row in st:
        k = np.flatnonzero(row == E)
        if k.size:
            assert k[0] >= 1, row
            before.append(int(row[k[0] - 1]))
    assert B in before and A in before, (before, st)
    res = open_statistics(str(paths["stats"]))
    items = res.items
    n_ab = int(items["at_age_ab"]["count"].values.sum())
    n_a = int(items["at_age"]["count"].values.sum())
    assert n_ab > n_a, ("no stranded particle at a snapshot age", n_ab, n_a)
    assert int(items["wet"]["count"].values.sum()) > int(
        items["cells"]["count"].values.sum())
    assert int(items["sec"]["count"].values.sum()) >= 1, items["sec"]
    assert int(items["h"]["count"].values.sum()) >= 1, items["h"]
    faces = items["faces"]
    moved = sum(int(np.abs(faces[f].values).sum()) for f in ("east", "north", "down"))
    assert moved >= 1, faces
    assert int(items["dz"]["n"].values.sum()) >= 1, items["dz"]
    _budget_row_sums(paths["stats"], st.shape[0])


@_case_status("status_items_zlevel")
def _status_items_zlevel(workdir: Path, *,
                         stats: Dict[str, Any] = _STATS_STATUS) -> Dict[str, Path]:
    """A 3-D z-level run with RK2, reasons tracked, depth and
    coastal-element beaching on a falling and rising tide with
    ``resuspension: auto``, two pulses, ``time.max_age_days`` of six steps
    and every statistics item that reads the particle status
    (:data:`_STATS_STATUS`); twice, without a ``modules`` key and with
    ``modules: {}`` (:func:`_twin`); and the ``kelp info`` statistics lines
    of its configuration."""
    paths = _twin(lambda d, m: _status_items_zlevel_run(d, stats=stats, modules=m),
                  workdir)
    _check_status_items(paths)
    return paths


def _split_seed_rows():
    """The seed rows of ``status_items_zlevel_split``: the two pulses of
    :data:`_STATUS_SEEDS` as rows with the release offset in the fourth
    column (the first pulse, then the second)."""
    return [(*row, float(k * _STATUS_PULSE * DT))
            for k in range(2) for row in _STATUS_SEEDS]


#: The root attributes a shards merge writes in place of the uncut run's
#: (the merge's provenance; the uncut run's ``release_fingerprint`` is not
#: carried).
_SHARDS_ROOT_ATTRS = ("covered_span", "jobs", "legs", "merged_from",
                      "merged_kind", "n_particles_total", "particle_ranges",
                      "release_fingerprint")


def _shards_record_diffs(diff: Dict[str, Any]) -> Dict[str, Any]:
    """``diff`` (``tests/test_modules_statuses_run._stats_diff`` of the
    uncut store against the merged shards) without the named record fields:
    the root attributes of :data:`_SHARDS_ROOT_ATTRS`, and each item's
    coverage in a generation record, which the merge writes as the list of
    the one coverage of the uncut run (checked to be exactly that)."""
    rest = dict(diff)
    for name in _SHARDS_ROOT_ATTRS:
        rest.pop(f"stats:/.attrs.{name}", None)
    for key in list(rest):
        if "/record.attrs.coverage." in key:
            want, got = rest[key]
            if got == [want]:
                rest.pop(key)
    return rest


@_case_status("status_items_zlevel_split")
def _status_items_zlevel_split(workdir: Path, *,
                               stats: Dict[str, Any] = _STATS_STATUS
                               ) -> Dict[str, Path]:
    """The configuration of ``status_items_zlevel`` with the release offsets
    in the seed file's fourth column (a pulsed release is refused with a
    shard header): (1) as two jobs (``numerics.resume: auto``,
    ``stop_every: 6``) through the CLI; (2) as two particle shards
    (``utils/split_seeds.py``), each through the CLI, merged by
    ``concat_statistics(kind="shards")``; the merged store's content equals
    the uncut run's, built in a sibling directory."""
    import yaml
    from kelp.core.particles import ParticleStatus as S
    from kelp.statistics.merge import concat_statistics
    from tests import _resume_helpers as rh
    from tests.test_modules_statuses_run import _stats_diff
    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import split_seeds
    workdir = Path(workdir)
    rows = _split_seed_rows()
    n = len(rows)

    jobs_dir = workdir / "jobs"
    cfg = _status_yaml(jobs_dir, stats=stats, seeds=rows, pulsed=False,
                       numerics={"resume": "auto", "stop_every": 6})
    rcs = rh.jobs(cfg, ())
    assert rcs == [75, 0], rcs
    jobs_out = _outputs(jobs_dir)

    uncut_dir = workdir / "uncut"
    rh.uncut(_status_yaml(uncut_dir, stats=stats, seeds=rows, pulsed=False))
    uncut_stats = _outputs(uncut_dir)["stats"]

    shards_dir = workdir / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(uncut_dir / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    files = sorted(shards_dir.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    base = yaml.safe_load((uncut_dir / "config.yaml").read_text(encoding="utf-8"))
    shard_stats = []
    for k, sfile in enumerate(files):
        sdir = workdir / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.nc")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        rh.uncut(scfg)
        out = _outputs(sdir)
        st = _statuses(_traj(out["traj"]))
        assert (st == int(S.BEACHED)).any(), (k, st)
        shard_stats.append(str(out["stats"]))
    merged = workdir / "merged_stats.zarr"
    concat_statistics(shard_stats[::-1], str(merged), kind="shards",
                      expected_particles=n)
    diff: Dict[str, Any] = {}
    _stats_diff(uncut_stats, merged, diff)
    diff = _shards_record_diffs(diff)
    assert not diff, ("the merged shards differ from the uncut run", diff)
    return {"stats_jobs": jobs_out["stats"], "stats_shards": merged}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def _case_names(which: str):
    if which in ("jit", "jit3d", "jitstatus"):
        if _numba_disable_jit():
            raise SystemExit(f"--set {which}: NUMBA_DISABLE_JIT is set; the JIT "
                             "set is generated with the JIT on")
        return sorted({"jit": CASES, "jit3d": CASES_3D,
                       "jitstatus": CASES_STATUS}[which])
    if not _numba_disable_jit():
        raise SystemExit(f"--set {which}: run with NUMBA_DISABLE_JIT=1")
    return list({"nojit": NOJIT_CASES, "nojit3d": NOJIT_CASES_3D,
                 "nojitstatus": NOJIT_CASES_STATUS}[which])


def main(argv=None) -> int:
    from tests._bitwise import golden_env_matches
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", metavar="DIR", help="write <case>.npz, ENV.json, SOURCE.txt")
    g.add_argument("--check", metavar="DIR", help="compare every case with DIR")
    g.add_argument("--write-restarts", metavar="DIR",
                   help="write the restart fixtures and expected.json")
    ap.add_argument("--set", choices=("jit", "nojit", "jit3d", "nojit3d",
                                      "jitstatus", "nojitstatus"))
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
