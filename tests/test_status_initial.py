"""The initial status of a particle (``status.initial``) in configured runs.

A module that writes the resource ``status.initial`` has an ``init_particles``
kernel with the outputs ``(status, reason)`` or ``(status, reason,
<float64 property>)``; every pair it gives must be among the module's
``initial_pairs()``.  ``InitStep.run`` applies the pairs right after the
kernels to the ``ALIVE`` particles of its mask, so both of its callers set
them: the start pass of a fresh call (every particle released at step 0) and
the activation of a later release.  A particle given ``SURFACED`` is put on
the sea surface (``z_top``: ``mesh.z_levels[0]`` on z-levels); the release
variables keep the seed's values.  A resumed call runs no start pass: its
restart holds the statuses.

The 3-D runs use the z-level case of ``tests/_column_runs.py`` (levels 0, 10,
25, 50, 100 m), the 2-D runs the flat FESOM2 case of ``tests/_stats_synth.py``.
The test module ``ice_start`` (id 163) gives the initial state
``(SURFACED, FROZEN_IN)``; its ``update_state`` probe copies the status and
the depth a particle has at the start of its first step into ``seen_status``
and ``seen_z`` (and the step into ``seen_g``), for ``ALIVE`` and ``SURFACED``
particles.  The kernels are in ``tests/_physics_initial.py``.  Only synthetic
data written into ``tmp_path``; the generated drivers go beside each run.
"""
from __future__ import annotations

import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.api import (BackwardPolicy, KernelSpec, ParticleStatus, PropertySpec, Resources,
                      StatusReason)
from kelp.engine import registry
from tests import _column_runs as cr
from tests import _physics_initial as phys

SURFACED = int(ParticleStatus.SURFACED)
ALIVE = int(ParticleStatus.ALIVE)
FROZEN_IN = int(StatusReason.FROZEN_IN)
FROZEN = ((SURFACED, FROZEN_IN),)
MODULE_ID = 163


@pytest.fixture
def sandbox(monkeypatch):
    """An empty runtime registry and no ``KELP_GENERATED_DIR`` (each driver
    folder is the run's ``kelp_generated`` in ``tmp_path``)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


class IceStart:
    """Gives every activated particle an initial state (see the module docstring).

    Settings: ``kernel`` (``frozen``, the default; ``mark``: the kernel also writes
    the float64 property ``n_init`` = 1.0; ``column``: ``(SURFACED, FROZEN_IN)``
    where seed column 7 is above 0.5, else ``(ALIVE, NONE)``; ``landfast``: the
    kernel gives ``(SURFACED, LANDFAST)``, which ``initial_pairs()`` leaves out;
    ``none``: no initial state at all, only the probe), ``release`` (bool: a
    ``post_step`` kernel releases the particles that start step 2 SURFACED).
    """
    name = "ice_start"
    version = "1.0"
    module_id = MODULE_ID
    _KEYS = ("kernel", "release")

    def __init__(self, kernel, release):
        self.kernel, self.release = kernel, release

    @classmethod
    def parse_config(cls, raw):
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown keys {unknown}; valid: {', '.join(cls._KEYS)}")
        kernel = raw.get("kernel", "frozen")
        if kernel not in ("frozen", "mark", "column", "landfast", "none"):
            raise ValueError(f"kernel {kernel!r}")
        return cls(kernel, bool(raw.get("release", False)))

    def canonical_config(self):
        return {"kernel": self.kernel, "release": self.release}

    def properties(self):
        out = [PropertySpec(n, "float64", initial=-1.0)
               for n in ("seen_status", "seen_z", "seen_g")]
        if self.kernel == "mark":
            out.append(PropertySpec("n_init", "float64", initial=0.0))
        return tuple(out)

    def required_fields(self):
        return ()

    def resources(self):
        writes = () if self.kernel == "none" else ("status.initial",)
        return Resources(writes=writes + (("status.proposal",) if self.release else ()))

    def backward_policy(self):
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def initial_pairs(self):
        if self.kernel == "none":
            return ()
        if self.kernel == "column":
            return ((ALIVE, 0),) + FROZEN
        return FROZEN

    def proposals(self):
        return ((ALIVE, 0),) if self.release else ()

    def kernels(self):
        out = []
        if self.kernel == "frozen":
            out.append(KernelSpec("init_particles", phys.init_frozen, ("g",),
                                  ("status", "reason")))
        elif self.kernel == "mark":
            out.append(KernelSpec("init_particles", phys.init_frozen_mark, ("g",),
                                  ("status", "reason", "n_init")))
        elif self.kernel == "column":
            out.append(KernelSpec("init_particles", phys.init_by_column, ("seed_column_7",),
                                  ("status", "reason")))
        elif self.kernel == "landfast":
            out.append(KernelSpec("init_particles", phys.init_landfast, ("g",),
                                  ("status", "reason")))
        out.append(KernelSpec("update_state", phys.probe_start,
                              ("g", "release_g", "status", "z"),
                              ("seen_status", "seen_z", "seen_g", "mask.first"),
                              statuses=("ALIVE", "SURFACED"),
                              write_when=(("seen_status", "mask.first"),
                                          ("seen_z", "mask.first"),
                                          ("seen_g", "mask.first"))))
        if self.release:
            out.append(KernelSpec("post_step", phys.release_after, ("g", "status0"),
                                  ("status", "reason")))
        return tuple(out)


def _register():
    registry.register_module(IceStart)


# ---------------------------------------------------------------------------
# run helpers
# ---------------------------------------------------------------------------

def _config3d(workdir, mesh, data, *, seeds, module=None, n_steps=6, time_=None):
    return cr.config(workdir, mesh, data, seeds=seeds, integrator="euler",
                     diffusion={"enabled": False, "seed": 5},
                     modules={"ice_start": dict(module or {})}, n_steps=n_steps, time_=time_)


def _yaml2d(tmp_path: Path, modules, **kw) -> Path:
    from tests._stats_synth import case_2d_yaml
    path = case_2d_yaml(Path(tmp_path), **kw)
    doc = yaml.safe_load(path.read_text())
    if modules is not None:
        doc["modules"] = modules
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _run2d(cfg: Path) -> dict:
    import xarray as xr
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    config = load_config(str(cfg))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(config)
    with xr.open_dataset(str(config.data.output_path), decode_times=False) as ds:
        out = {k: np.asarray(ds[k].values) for k in ds.variables}
        out["attrs"] = {k: dict(ds[k].attrs) for k in ds.variables}
    return out


def _last(arr: np.ndarray) -> np.ndarray:
    """The last finite value of each trajectory row of a ``(trajectory, obs)`` array."""
    arr = np.asarray(arr, dtype=np.float64)
    out = np.full(arr.shape[0], np.nan)
    for i, row in enumerate(arr):
        good = np.flatnonzero(np.isfinite(row))
        if good.size:
            out[i] = row[good[-1]]
    return out


def _traj_release_z(path: Path) -> np.ndarray:
    import xarray as xr
    import zarr  # noqa: F401  (the zarr engine)
    engine = "zarr" if str(path).endswith(".zarr") else None
    with xr.open_dataset(str(path), engine=engine, decode_times=False) as ds:
        return np.asarray(ds["release_z"].values)


# ---------------------------------------------------------------------------
# 1. step 0 and a later release, 3-D and 2-D
# ---------------------------------------------------------------------------

def test_initial_state_step0_and_later(sandbox, tmp_path):
    """3-D, seed depth 30 m.  Run A: two particles released at step 0 by a seed
    file without a release column; run B: one released at step 0 and one at step
    5 (release column).  Each starts its first step ``SURFACED``/``FROZEN_IN``
    with ``z = 0`` (``seen_status`` 6, ``seen_z`` 0.0, ``seen_g`` its release
    step), ends with reason ``FROZEN_IN``, and keeps ``release_z = 30``.

    Mutants: the initial state applied only by the activation of a later
    release (not by the start pass) -> red (the step-0 particles start
    ``ALIVE``, ``seen_status`` 1); no ``z <- z_top`` -> red (``seen_z`` 30)."""
    _register()
    mesh, data = cr.zlevel_case(tmp_path / "data")
    seeds_a = [(5.2, 5.1, 30.0), (4.8, 4.9, 30.0)]
    paths = cr.run(_config3d(tmp_path / "a", mesh, data, seeds=seeds_a))
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_seen_status"], [SURFACED, SURFACED])
    np.testing.assert_array_equal(r["extra_seen_z"], [0.0, 0.0])
    np.testing.assert_array_equal(r["extra_seen_g"], [0.0, 0.0])
    np.testing.assert_array_equal(r["status"], [SURFACED, SURFACED])
    np.testing.assert_array_equal(r["failure_reason"], [FROZEN_IN, FROZEN_IN])
    np.testing.assert_array_equal(_traj_release_z(paths["traj"]), [30.0, 30.0])

    seeds_b = [(5.2, 5.1, 30.0, 0.0), (4.8, 4.9, 30.0, 5 * 3600.0)]
    paths = cr.run(_config3d(tmp_path / "b", mesh, data, seeds=seeds_b))
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_seen_status"], [SURFACED, SURFACED])
    np.testing.assert_array_equal(r["extra_seen_z"], [0.0, 0.0])
    np.testing.assert_array_equal(r["extra_seen_g"], [0.0, 5.0])
    np.testing.assert_array_equal(r["failure_reason"], [FROZEN_IN, FROZEN_IN])
    np.testing.assert_array_equal(_traj_release_z(paths["traj"]), [30.0, 30.0])


def test_initial_state_2d(sandbox, tmp_path):
    """2-D, the flat case with six particles released at step 0 and a second pulse
    two steps later: every particle starts its first step ``SURFACED``
    (``seen_status`` 6 at ``seen_g`` 0 or 2), ends ``SURFACED``/``FROZEN_IN`` and
    moves east with the flow (a SURFACED particle drifts), and the ``vel_u``
    comment names SURFACED (a SURFACED particle's velocity is kept).

    Mutants: the start pass skipped -> red (the first pulse starts ``ALIVE``);
    ``surfaced_moves`` not told about the initial status -> red (the comment)."""
    _register()
    cfg = _yaml2d(tmp_path, {"ice_start": {}}, n_particles=6, n_steps=5,
                  n_pulses=2, pulse_interval=7200.0)
    out = _run2d(cfg)
    np.testing.assert_array_equal(_last(out["seen_status"]), [SURFACED] * 12)
    np.testing.assert_array_equal(_last(out["seen_g"]), [0.0] * 6 + [2.0] * 6)
    np.testing.assert_array_equal(_last(out["status"]), [SURFACED] * 12)
    np.testing.assert_array_equal(_last(out["failure_reason"]), [FROZEN_IN] * 12)
    lon = np.asarray(out["lon"], dtype=np.float64)
    assert np.all(_last(lon)[:6] > lon[:6, 0])
    assert "ALIVE or SURFACED" in out["attrs"]["vel_u"]["comment"]
    assert np.all(np.isfinite(out["vel_u"][:6, 0]))


# ---------------------------------------------------------------------------
# 2. pulses
# ---------------------------------------------------------------------------

def test_status_initial_pulses(sandbox, tmp_path):
    """Three pulses of two particles (3-D, ``pulse_interval`` two steps), the kernel
    with a property output: every particle is ``SURFACED``/``FROZEN_IN`` with
    ``z = 0`` at its own activation (``seen_g`` 0, 2, 4), and ``n_init`` sums to 6
    (each particle counted once, in its release step).

    Mutant: the property output of a ``(status, reason, <property>)`` kernel not
    written -> red (``n_init`` 0)."""
    _register()
    mesh, data = cr.zlevel_case(tmp_path / "data")
    seeds = [(5.2, 5.1, 30.0), (4.8, 4.9, 45.0)]
    paths = cr.run(_config3d(tmp_path / "run", mesh, data, seeds=seeds,
                             module={"kernel": "mark"},
                             time_={"n_pulses": 3, "pulse_interval": 7200.0}))
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_seen_status"], [SURFACED] * 6)
    np.testing.assert_array_equal(r["extra_seen_z"], [0.0] * 6)
    np.testing.assert_array_equal(r["extra_seen_g"], [0.0, 0.0, 2.0, 2.0, 4.0, 4.0])
    np.testing.assert_array_equal(r["failure_reason"], [FROZEN_IN] * 6)
    assert float(np.sum(r["extra_n_init"])) == 6.0
    np.testing.assert_array_equal(_traj_release_z(paths["traj"]), [30.0, 45.0] * 3)


def test_mixed_initial_states(sandbox, tmp_path):
    """A kernel that gives ``(SURFACED, FROZEN_IN)`` or ``(ALIVE, NONE)`` by the seed
    file's column 7: the first particle starts frozen in at the surface, the second
    ``ALIVE`` at its seed depth 30 m (``seen_z`` 30)."""
    _register()
    mesh, data = cr.zlevel_case(tmp_path / "data")
    seeds = [(5.2, 5.1, 30.0, 0.0, 1.0, 0.0, 0.9), (4.8, 4.9, 30.0, 0.0, 1.0, 0.0, 0.1)]
    paths = cr.run(_config3d(tmp_path / "run", mesh, data, seeds=seeds,
                             module={"kernel": "column"}))
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_seen_status"], [SURFACED, ALIVE])
    np.testing.assert_array_equal(r["extra_seen_z"], [0.0, 30.0])
    assert int(r["failure_reason"][0]) == FROZEN_IN and int(r["failure_reason"][1]) == 0


def test_pair_outside_initial_pairs_refused(sandbox, tmp_path):
    """A kernel that gives ``(SURFACED, LANDFAST)`` while ``initial_pairs()`` lists only
    ``(SURFACED, FROZEN_IN)``: the run is refused at the start pass, naming the
    module, the kernel and the pair."""
    _register()
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = _config3d(tmp_path / "run", mesh, data, seeds=[(5.2, 5.1, 30.0)],
                    module={"kernel": "landfast"})
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with pytest.raises(ValueError) as exc:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_tracking(load_config(str(cfg)))
    assert ("modules.ice_start: kernel init_landfast gave the initial state (6, 9), which is "
            "not among the module's initial_pairs(); valid: (6, 11)") in str(exc.value)


# ---------------------------------------------------------------------------
# 3. resume
# ---------------------------------------------------------------------------

def test_resume_runs_no_start_pass(sandbox, tmp_path):
    """Released in ice at step 0, released to water by the ``post_step`` kernel in step
    2, the run cut after step 3 and resumed: the resumed call keeps the checkpointed
    statuses (both particles ``ALIVE``/``NONE`` at the end) and equals the uncut run
    byte for byte (restart and trajectory).

    Mutant: the start pass also in a resumed call -> red (the particles become
    ``SURFACED`` again at the resumed start)."""
    from tests import _resume_helpers as rh
    _register()
    mesh, data = cr.zlevel_case(tmp_path / "data")
    seeds = [(5.2, 5.1, 30.0), (4.8, 4.9, 30.0)]
    module = {"release": True}
    whole = cr.run(_config3d(tmp_path / "whole", mesh, data, seeds=seeds, module=module))
    r = cr.restart_arrays(whole["restart"])
    np.testing.assert_array_equal(r["status"], [ALIVE, ALIVE])
    np.testing.assert_array_equal(r["failure_reason"], [0, 0])
    cfg = _config3d(tmp_path / "cut", mesh, data, seeds=seeds, module=module)
    assert rh.jobs(cfg, [3]) == [75, 0]
    traj, _stats, restart = rh._discover_outputs(tmp_path / "cut")
    cr.assert_same(cr.restart_arrays(restart), r, "restart")
    cr.assert_same(cr.traj_arrays(traj), cr.traj_arrays(whole["traj"]), "trajectory")


# ---------------------------------------------------------------------------
# 4. declared codes and flags
# ---------------------------------------------------------------------------

def test_declared_and_flags(sandbox, tmp_path):
    """``frozen_in`` (11) is among the ``failure_reason`` flags of a run whose module
    gives it as an initial state, with ``SURFACED`` among the ``status`` flags; the
    same case with the probe alone (no ``status.initial`` writer) declares neither."""
    _register()
    out = _run2d(_yaml2d(tmp_path / "with", {"ice_start": {}}, n_particles=2, n_steps=2))
    assert FROZEN_IN in list(out["attrs"]["failure_reason"]["flag_values"])
    assert "frozen_in" in out["attrs"]["failure_reason"]["flag_meanings"].split()
    assert SURFACED in list(out["attrs"]["status"]["flag_values"])
    plain = _run2d(_yaml2d(tmp_path / "without", {"ice_start": {"kernel": "none"}},
                           n_particles=2, n_steps=2))
    flags = plain["attrs"].get("failure_reason", {}).get("flag_values", [])
    assert FROZEN_IN not in list(flags)
    assert SURFACED not in list(plain["attrs"]["status"]["flag_values"])
    assert "ALIVE or SURFACED" not in plain["attrs"]["vel_u"]["comment"]


# ---------------------------------------------------------------------------
# 5. the init driver and InitStep.run
# ---------------------------------------------------------------------------

#: the init driver of a buoyancy run with the seed_column source (column 7), as it is
#: rendered by the version before the initial status existed
BUOYANCY_SEED_COLUMN_SOURCE = (
    "# Generated by kelp.backends.numba.hook_drivers; do not edit.\n"
    "import numpy as np\n"
    "from numba import njit, prange\n"
    "from kelp.backends.numba import ops_numba as _ops_numba\n"
    "import kelp.modules.buoyancy as _m0\n"
    "_ops_numba.register_physics_modules((\"kelp.modules.buoyancy\",))\n"
    "_k0 = _m0.init_w_column\n"
    "\n"
    "@njit(parallel=True, cache=True)\n"
    "def drive(mask, pid_offset, kernel_seed, release_g, g, real_id, t, dt, time_dir, consts, "
    "p_0, o_0):\n"
    "    for i in prange(mask.shape[0]):\n"
    "        if mask[i]:\n"
    "            pid = np.uint64(pid_offset) + np.uint64(i)\n"
    "            o_0[i] = _k0(p_0[i])\n"
    "    return 0\n")
BUOYANCY_SEED_COLUMN_FINGERPRINT = "b7471612b9b2ca368d224bef4a0bec2c"
#: where that fingerprint was formed: it covers the versions by design
FINGERPRINT_ENV = ("3.13.13", "0.65.1", "0.47.0", "2.4.6")


def _render(kernels):
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.fingerprint import fingerprint_from_walk, walk_for_driver
    source = hd.render_init_driver(kernels, hd.layout_of(kernels, "init_particles"))
    walked = walk_for_driver([k.spec.function for k in kernels], hd.TEMPLATE_ROOTS["init"])
    return source, fingerprint_from_walk(source, walked)


def test_init_driver_bytes_without_writer(monkeypatch):
    """The init driver of a buoyancy run with a ``seed_column`` source keeps its text and
    fingerprint (without the root ``rint``, which came later and which every fingerprint
    walks); the driver of a kernel that gives the initial status gains the two
    code arrays ``out_status``, ``out_reason`` and writes both codes as int8.

    Mutant: the code arrays always rendered -> red (the first assertion)."""
    from kelp.backends.numba import ops_numba
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.modules.buoyancy import MODULE_ID as BUOYANCY_ID
    from kelp.modules.buoyancy import Buoyancy
    module = Buoyancy.parse_config({"w_sink": {"source": "seed_column", "column": 7},
                                    "surface_outcome": "clamp_alive",
                                    "bed_outcome": "clamp_alive"})
    kernels = [bind_kernel(k, BUOYANCY_ID) for k in module.kernels()
               if k.hook == "init_particles"]
    roots = tuple(fn for fn in ops_numba.fingerprint_roots()
                  if fn is not ops_numba._OVERLOADS["rint"])
    monkeypatch.setattr(ops_numba, "fingerprint_roots", lambda: roots)
    source, fp = _render(kernels)
    assert source == BUOYANCY_SEED_COLUMN_SOURCE
    import llvmlite
    import numba
    env = (platform.python_version(), numba.__version__, llvmlite.__version__, np.__version__)
    if env == FINGERPRINT_ENV and "conda-forge" in sys.version:
        assert fp == BUOYANCY_SEED_COLUMN_FINGERPRINT
    probe = [bind_kernel(KernelSpec("init_particles", phys.init_frozen_mark, ("g",),
                                    ("status", "reason", "n_init")), MODULE_ID)]
    source, _fp = _render(probe)
    assert "o_0, out_status, out_reason):" in source
    assert "            s_0, r_0, x_0 = _k0(g)\n" in source
    assert "            out_status[i] = np.int8(s_0)\n" in source
    assert "            out_reason[i] = np.int8(r_0)\n" in source
    assert "            o_0[i] = x_0\n" in source


def test_init_driver_refuses_two_status_kernels():
    """Two init kernels that each give the initial status are refused by the driver."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.backends.numba.hook_drivers import render_init_driver, layout_of
    kernels = [bind_kernel(KernelSpec("init_particles", phys.init_frozen, ("g",),
                                      ("status", "reason")), MODULE_ID),
               bind_kernel(KernelSpec("init_particles", phys.init_landfast, ("g",),
                                      ("status", "reason")), MODULE_ID)]
    with pytest.raises(ValueError, match="each give the initial status"):
        render_init_driver(kernels, layout_of(kernels, "init_particles"))


def _plan(kernels):
    from types import SimpleNamespace
    from kelp.backends.numba.hook_drivers import layout_of
    return SimpleNamespace(init=(None, None, layout_of(kernels, "init_particles"),
                                 tuple(kernels)))


def test_init_step_copies_and_masks(tmp_path):
    """``InitStep.run`` writes new arrays (the input state's ``status``, ``z`` and
    ``failure_reason`` keep their values), sets the codes and ``z = z_top`` only for
    the ``ALIVE`` particles of its mask (an ``OUTSIDE`` particle of the mask and the
    particles outside the mask keep theirs), allocates the reasons when the state has
    none, and leaves ``release_z`` alone.

    Mutants: ``status`` written in place -> red (the input array changes); the codes
    applied to every particle of the mask -> red (the ``OUTSIDE`` particle)."""
    from kelp.backends.numba.driver_gen import bind_kernel
    from kelp.core.particles import ParticleState
    from kelp.engine.column import InitStep
    kernels = [bind_kernel(KernelSpec("init_particles", phys.init_frozen, ("g",),
                                      ("status", "reason")), MODULE_ID)]
    step = InitStep(_plan(kernels), tmp_path, seed_columns={}, constants=np.zeros(0),
                    seeds=(), z_top=0.0, initial=FROZEN, writer="ice_start")
    n = 4
    status = np.array([ALIVE, ALIVE, int(ParticleStatus.OUTSIDE), ALIVE], dtype=np.int8)
    z = np.array([30.0, 40.0, 50.0, 60.0])
    state = ParticleState(lon=np.full(n, 5.0), lat=np.full(n, 5.0), z=z.copy(),
                          status=status.copy(), nearest_node=np.zeros(n, dtype=np.int64))
    state = state.replace(release_z=z.copy())
    mask = np.array([True, True, True, False])
    got = step.run(state, mask, g=0, t=0.0, dt=3600.0, time_dir=1.0, real_id=0,
                   particle_offset=0)
    np.testing.assert_array_equal(state.status, status)
    np.testing.assert_array_equal(state.z, z)
    assert state.failure_reason is None
    np.testing.assert_array_equal(got.status, [SURFACED, SURFACED,
                                               int(ParticleStatus.OUTSIDE), ALIVE])
    np.testing.assert_array_equal(got.failure_reason, [FROZEN_IN, FROZEN_IN, 0, 0])
    assert got.failure_reason.dtype == np.int8 and got.status.dtype == status.dtype
    np.testing.assert_array_equal(got.z, [0.0, 0.0, 50.0, 60.0])
    np.testing.assert_array_equal(got.release_z, z)
