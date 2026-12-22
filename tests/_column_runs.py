"""Configured 3-D runs for the tests of the vertical column step and the init pass.

The runs use the synthetic z-level case of ``tests/_gen_golden_stores``: a
UGRID FESOM2 mesh diagnostic (nodes on a 5 x 5 grid around (5, 5), levels
0, 10, 25, 50, 100 m) and an hourly data file of node velocities, ``w`` and
``ssh`` (with ``Av`` for a field of ``A_z``), written into ``tmp_path``.
Each run goes through ``kelp run --resume`` (``tests/_resume_helpers``), so
it writes a standalone restart beside its trajectory store.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

#: seeds (lon, lat, depth m) inside the mesh, at several depths
SEEDS = [(4.6, 4.8, 20.0), (5.2, 5.1, 30.0), (4.9, 5.3, 45.0), (5.4, 4.7, 10.0),
         (4.4, 5.5, 60.0), (5.6, 5.4, 35.0), (5.0, 4.5, 5.0), (4.7, 5.0, 80.0)]
#: the arrays of a store compared between runs
TRAJ_NAMES = ("lon", "lat", "z", "status", "failure_reason")
#: the arrays of a restart compared between runs
RESTART_NAMES = ("lon", "lat", "z", "status", "failure_reason", "nearest_node")


def zlevel_case(workdir: Path, *, n_time: int = 8, with_av: bool = False, depth=None,
                eta=None):
    """``(mesh path, data path)`` of the z-level case in ``workdir`` (90 m deep
    unless ``depth(lon, lat)`` is given; ``eta`` zero unless given)."""
    from tests._gen_golden_stores import _deep, _zlevel_files
    return _zlevel_files(Path(workdir), depth=_deep if depth is None else depth,
                         eta=np.zeros(n_time) if eta is None else eta, n_time=n_time,
                         with_av=with_av)


def config(workdir: Path, mesh: Path, data: Path, *, seeds=SEEDS, integrator: str = "rk2",
           temporal_interp: bool = True, diffusion: Optional[dict] = None,
           modules: Optional[dict] = None, n_steps: int = 6, start: int = 0,
           mode: Optional[dict] = None, numerics: Optional[dict] = None,
           output: str = "out.nc", statistics=None, time_: Optional[dict] = None) -> Path:
    """The YAML of a 3-D z-level run in ``workdir`` (``config.yaml``)."""
    from tests._gen_golden_stores import _ZMODE, _ZNUM, _yaml3d
    num = {**_ZNUM, "integrator": integrator, "temporal_interp": bool(temporal_interp)}
    if diffusion is not None:
        num["diffusion"] = diffusion
    num.update(numerics or {})
    return _yaml3d(Path(workdir), mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
                   seeds=seeds, mode={**_ZMODE, **(mode or {})}, numerics=num,
                   time_={"start_time_idx": start, "n_steps": n_steps, **(time_ or {})},
                   statistics=statistics, modules=modules, output=output)


def run(cfg: Path, *, extra=()) -> Dict[str, Path]:
    """Run ``cfg`` uncut in resume mode; ``traj`` and ``restart`` of its folder."""
    from tests import _resume_helpers as rh
    rh.uncut(cfg, extra=extra)
    traj, _stats, restart = rh._discover_outputs(Path(cfg).parent)
    return {"traj": traj, "restart": restart}


def traj_arrays(path: Path) -> Dict[str, np.ndarray]:
    """The arrays of :data:`TRAJ_NAMES` in a trajectory store (the ones present)."""
    from kelp.writers import load_trajectories
    t = load_trajectories(str(path))
    return {k: np.asarray(t[k]) for k in TRAJ_NAMES if k in t and t[k] is not None}


def restart_arrays(path: Path) -> Dict[str, np.ndarray]:
    """The arrays of :data:`RESTART_NAMES` and every property of a restart."""
    from kelp.writers import load_restart
    st = load_restart(str(path))["state"]
    out = {k: np.asarray(getattr(st, k)) for k in RESTART_NAMES
           if getattr(st, k, None) is not None}
    for name, arr in (st.extras or {}).items():
        out[f"extra_{name}"] = np.asarray(arr)
    return out


def assert_same(got: Dict[str, np.ndarray], want: Dict[str, np.ndarray], label: str,
                names=None) -> None:
    """Every array of ``names`` (default: those of ``want``) equal bit for bit."""
    from tests._bitwise import assert_bitwise
    for name in (names if names is not None else sorted(want)):
        assert name in got, f"{label}: {name} missing"
        assert_bitwise(got[name], want[name], f"{label}.{name}")
