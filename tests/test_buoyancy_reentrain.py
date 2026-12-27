"""Re-entrainment of the buoyancy module's surface slick on configured runs.

With ``reentrain: {tau, depth: [d1, d2]}`` a particle that was ``SURFACED``
with the reason ``SURFACE_HIT`` at the start of a step returns ``ALIVE``
(reason cleared) with probability ``p = 1 - exp(-|dt|/tau)`` (Nordam et al.
2023, Eq. 22), at a depth drawn uniformly in ``[d1, d2]`` clipped to the
end-of-step column.  The proposal comes from the ``post_step`` hook, after
the beaching hook and before the status resolver, so a particle stays
SURFACED for at least the rest of the step it surfaced in.

Every run here goes through the configured entry (``run_tracking`` on a YAML
config, or ``kelp run``) on a flat column with no flow (the FESOM2 z-level
case of ``tests/_column_mesh.py``, or a FESOM-C sigma column), so a
particle's depth changes only in the vertical column step and at
re-entrainment:

* the residence in step ends per surfacing, ``1/p`` (``tau/dt + 1/2`` to
  first order), and an exact replay of the draws from ``kelp.api.ops``,
  also in the second shard of a split and in each of two realizations of a
  pulsed release;
* the reasons with the default ``mode.track_failure_reason``;
* a reduced oil-droplet case (Nordam et al. 2019, 2023: buoyant droplets
  under the ``A_z`` profile of their Eq. 17);
* two shards merged, a run cut by ``--stop-every``, one thread and several
  all equal the uncut run byte for byte;
* the statistics items that read a status (``failures``, ``budget``,
  ``counts``, ``snapshots``, ``sums``, the end record) and the velocity
  masks of a re-entrainment record;
* a resumed job with another ``tau`` is refused;
* on a sigma column the re-entry depth follows the bed of the step's end
  surface.

Only synthetic data written into ``tmp_path``; ``KELP_GENERATED_DIR`` is
unset, so the drivers go beside each run.  Each test names in its
docstring the mutant of the source that turns it red.  The statistical test
needs the compiled kernels and is skipped under ``NUMBA_DISABLE_JIT=1``; the
other tests run in both modes.
"""
from __future__ import annotations

import copy
import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp.core.config import load_config
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.modules import buoyancy as bu
from tests._info_refusal import refusal
from tests import _column_mesh as cm

REPO = Path(__file__).resolve().parents[1]
ALIVE, SURFACED = int(S.ALIVE), int(S.SURFACED)
SURFACE_HIT = int(R.SURFACE_HIT)


def _jit_disabled() -> bool:
    from numba.core import config
    return bool(config.DISABLE_JIT)


#: statistical tests need the compiled kernels (minutes without them)
needs_jit = pytest.mark.skipif(_jit_disabled(),
                               reason="statistical test: needs the compiled kernels")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


def _modules(w_sink: dict, *, tau: float, depth, surface: str = "to_surfaced",
             bed: str = "clamp_alive", **settings) -> dict:
    return {"buoyancy": {"w_sink": dict(w_sink), "surface_outcome": surface,
                         "bed_outcome": bed,
                         "reentrain": {"tau": float(tau), "depth": [float(d) for d in depth]},
                         **settings}}


def _run(cfg: Path) -> None:
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _records(path: Path) -> dict:
    """The records ``(particle, record)`` of a trajectory store (record ``n`` is the state
    at the end of step ``n``; no record of the release state) and its global attributes."""
    from kelp.writers import load_trajectories
    t = load_trajectories(str(path))
    out = {k: (np.asarray(t[k]) if t.get(k) is not None else None)
           for k in ("lon", "lat", "z", "status", "failure_reason", "vel_u", "vel_v", "vel_w",
                     "release_z")}
    if str(path).endswith(".zarr"):
        import zarr
        out["attrs"] = dict(zarr.open_group(str(path), mode="r").attrs)
    else:
        import xarray as xr
        with xr.open_dataset(str(path), decode_times=False) as ds:
            out["attrs"] = dict(ds.attrs)
    return out


def _reentries(status: np.ndarray) -> np.ndarray:
    """``(particle, record)`` mask of the re-entrainment records: ALIVE after a SURFACED
    record."""
    out = np.zeros(status.shape, dtype=bool)
    out[:, 1:] = (status[:, :-1] == SURFACED) & (status[:, 1:] == ALIVE)
    return out


# ---------------------------------------------------------------------------
# 1. the residence in step ends per surfacing
# ---------------------------------------------------------------------------

DT_RES = 600.0
TAU_RES = 3600.0
DEPTH_RES = (2.0, 3.2)
#: the rise speed of the residence case: 6 m per step, so a particle re-entered
#: at 2-3.2 m surfaces again in the next step
W_RES = -0.01
LEVELS_RES = np.array([0.0, 10.0, 25.0, 50.0])
#: p = 1 - exp(-dt/tau) and the mean number of step ends SURFACED per surfacing, 1/p
P_RES = 1.0 - math.exp(-DT_RES / TAU_RES)
MEAN_RES = 6.5139
#: 4 standard errors of the mean at 200 000 surfacings, 4·sqrt(1 - p)/p/sqrt(200 000)
TOL_RES = 0.0536
N_RES, STEPS_RES, OPEN_RES = 1000, 1700, 1600


def _residence_case(workdir: Path, n: int, steps: int, *, numerics=None, seeds=None,
                    output: str = "out.nc", **module_settings) -> Path:
    """The residence case: the 50 m column without flow or ``A_z``, ``n`` particles at 1 m
    rising at 1 cm/s, ``to_surfaced`` / ``clamp_alive``, re-entrainment with ``tau =
    3600 s`` into 2-3.2 m, ``dt = 600 s``, records every step; the data file holds two
    records and the run cycles over them."""
    mesh, data = cm.column_files(workdir / "data", LEVELS_RES, n_time=2)
    return cm.column_config(workdir / "run", mesh, data,
                            cm.seed_rows([1.0] * n) if seeds is None else seeds,
                            dt=DT_RES, n_steps=steps,
                            modules=_modules({"source": "constant", "value": W_RES},
                                             tau=TAU_RES, depth=DEPTH_RES, **module_settings),
                            numerics=numerics, time_={"on_exhausted": "cycle"},
                            output=output)


def _gaps(status: np.ndarray, open_before: int) -> np.ndarray:
    """The number of step ends SURFACED per surfacing: per particle the gaps between its
    ALIVE records (the release, ALIVE, counted as record -1), for every surfacing that
    starts before step ``open_before``."""
    out = []
    for row in status:
        idx = np.concatenate(([-1], np.flatnonzero(row == ALIVE)))
        j = np.diff(idx) - 1
        out.append(j[idx[:-1] + 1 < open_before])
    return np.concatenate(out)


@needs_jit
def test_residence_per_surfacing(tmp_path):
    """The residence of re-entrainment: 1000 particles at 1 m rise 6 m per
    step of 600 s, surface, stay SURFACED, and re-enter at 2-3.2 m with
    probability ``p = 1 - exp(-600/3600)`` per step, so each surfacing lasts
    ``1/p = 6.5139`` step ends on average (``tau/dt + 1/2`` to first order;
    Nordam et al. 2023, Eq. 22).  Measured on 1700 steps as the gaps between
    ALIVE records over the surfacings that start before step 1600 (one left
    open at the end has probability ``(1 - p)**100 < 5e-8``): at least
    200 000 of them, none shorter than one step end (the particle surfaced in
    the step and has no trial in it), mean within 0.0536 (4 standard errors)
    of 6.5139.  Every SURFACED record lies at z 0 with ``SURFACE_HIT``; every
    re-entered one is ALIVE with reason 0 at 2-3.2 m.

    Mutants: ``p = dt/tau`` in the kernel -> red (mean 6.0); the hook after
    the resolver with the resolved status as its step-start status (a trial
    in the surfacing step itself) -> red (gaps of 0 and a mean near
    5.5139)."""
    cfg = _residence_case(tmp_path, N_RES, STEPS_RES, numerics={"output_float32": True})
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    st, z, reason = t["status"], t["z"], t["failure_reason"]
    assert st.shape == (N_RES, STEPS_RES) and z.dtype == np.float32
    assert reason is not None
    surfaced = st == SURFACED
    assert (z[surfaced] == 0.0).all() and (reason[surfaced] == SURFACE_HIT).all()
    back = _reentries(st)
    assert back.any()
    assert (reason[back] == 0).all()
    assert (z[back] >= np.float32(DEPTH_RES[0])).all()
    assert (z[back] <= np.float32(DEPTH_RES[1])).all()
    assert np.isin(st, (ALIVE, SURFACED)).all()

    j = _gaps(st, OPEN_RES)
    assert j.size >= 200_000, j.size
    assert int(j.min()) >= 1, int(np.count_nonzero(j == 0))
    assert abs(float(j.mean()) - MEAN_RES) <= TOL_RES, float(j.mean())


# ---------------------------------------------------------------------------
# 2. the draws replayed; 3. the reasons with the default mode
# ---------------------------------------------------------------------------

N_REPLAY, STEPS_REPLAY = 50, 200


def _module_seed(cfg: Path) -> int:
    """The seed the run gives the buoyancy kernels (``kelp.engine.column.kernel_seeds``)."""
    from kelp.engine import registry
    from kelp.engine.column import kernel_seeds
    app = load_config(str(cfg))
    resolved = registry.resolve_config(app)
    return int(kernel_seeds(resolved, (SimpleNamespace(module_id=bu.MODULE_ID),),
                            int(app.numerics.diffusion.seed))[0])


def _replay(t: dict, *, seed: int, pid_offset: int, real_id: int = 0) -> int:
    """Check every owned particle-step of ``t`` against the draws of ``kelp.api.ops`` of the
    realization ``real_id``: the record ``n`` after a SURFACED record ``n - 1`` (global step
    ``g = n``) is ALIVE exactly when ``u1 < 1 - exp(-600/3600)``, then at ``2.0 + 1.2·u2``
    bit for bit, else SURFACED at 0.  Returns the number of re-entrainments."""
    from kelp.api import ops
    code = ops.comp_code(0, 1, bu.MODULE_ID)
    assert code == (1 << 16) | 32
    st, z, reason = t["status"], t["z"], t["failure_reason"]
    assert z.dtype == np.float64
    p = 1.0 - math.exp(-DT_RES / TAU_RES)
    fired = 0
    owned = np.argwhere(st[:, :-1] == SURFACED)
    assert owned.shape[0] > 0
    for i, m in owned:
        n = int(m) + 1
        assert reason[i, m] == SURFACE_HIT
        u1, u2 = ops.rng_uniform_pair(seed, real_id, pid_offset + int(i), n, code)
        if u1 < p:
            fired += 1
            assert st[i, n] == ALIVE and reason[i, n] == 0, (i, n)
            want = DEPTH_RES[0] + (DEPTH_RES[1] - DEPTH_RES[0]) * u2
            assert z[i, n].tobytes() == np.float64(want).tobytes(), (i, n, z[i, n], want)
        else:
            assert st[i, n] == SURFACED and z[i, n] == 0.0, (i, n)
    return fired


def test_draws_replay(tmp_path):
    """The draws are exactly those of ``kelp.api.ops``: 50 particles of the
    residence case, 200 steps, float64 records.  For every particle that is
    SURFACED at the start of a step ``g`` (record ``g - 1``), record ``g`` is
    ALIVE exactly when ``u1 < 1 - exp(-600/3600)``, with ``(u1, u2) =
    rng_uniform_pair(seed, 0, pid, g, comp_code(0, 1, 32))`` and the module
    seed as the run computes it, and then lies at ``2.0 + 1.2·u2`` bit for
    bit.  The second shard of the run split in two (``utils/split_seeds.py``,
    particle offset 25) replays with ``pid = 25 + i`` and equals the whole
    run's particles 25-49.

    Mutants: the stream 0 in place of 1 -> red; the driver keyed without the
    particle offset -> red (the second shard); the draw keyed by ``g + 1``
    -> red."""
    cfg = _residence_case(tmp_path, N_REPLAY, STEPS_REPLAY,
                          numerics={"output_float32": False})
    _run(cfg)
    seed = _module_seed(cfg)
    whole = _records(tmp_path / "run" / "out.nc")
    assert _replay(whole, seed=seed, pid_offset=0) > 0

    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import split_seeds
    shards = tmp_path / "shards"
    shards.mkdir()
    split_seeds.main([str(tmp_path / "run" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards)])
    second = sorted(shards.glob("seeds_shard*.dat"))[1]
    assert "particle_offset 25" in second.read_text().splitlines()[0]
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    sdir = tmp_path / "shard_1"
    sdir.mkdir()
    doc["data"]["inicloud"] = str(second)
    doc["data"]["output_path"] = str(sdir / "out.nc")
    scfg = sdir / "config.yaml"
    scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    _run(scfg)
    part = _records(sdir / "out.nc")
    assert part["z"].shape == (N_REPLAY - 25, STEPS_REPLAY)
    assert _replay(part, seed=seed, pid_offset=25) > 0
    for k in ("status", "z", "failure_reason"):
        assert part[k].tobytes() == whole[k][25:].tobytes(), k


#: the pulsed two-realization replay: 12 seeds, 3 pulses 3 steps apart, 32 steps
N_PULSE_SEEDS, N_PULSES, PULSE_STEPS, STEPS_PULSED = 12, 3, 3, 32


def test_draws_replay_per_realization(tmp_path):
    """Each realization draws with its own id: two realizations
    (``time.num_runs: 2``) of the residence case with 12 seeds released in 3
    pulses 3 steps apart, 32 steps.  Particle ``i`` of a pulse ``k`` is
    NOT_RELEASED in the records before its release step ``3k`` and SURFACED
    at the end of that step; every later trial replays from
    ``rng_uniform_pair(seed, r, i, g, comp_code(0, 1, 32))`` with the
    realization id ``r`` of its store (``out_r0.nc``, ``out_r1.nc``), the
    re-entry decision and depth bit for bit; the two realizations differ.

    Mutant: ``post_step.step`` given the realization id 0 -> red (the second
    realization replays wrongly), with and without the JIT."""
    from kelp.core.particles import ParticleStatus
    n = N_PULSE_SEEDS * N_PULSES
    cfg = _residence_case(tmp_path, N_PULSE_SEEDS, STEPS_PULSED,
                          numerics={"output_float32": False})
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    doc["time"].update({"num_runs": 2, "run_interval": 1, "n_pulses": N_PULSES,
                        "pulse_interval": PULSE_STEPS * DT_RES})
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    _run(cfg)
    seed = _module_seed(cfg)
    status = []
    for r in range(2):
        t = _records(tmp_path / "run" / f"out_r{r}.nc")
        st = t["status"]
        assert st.shape == (n, STEPS_PULSED)
        for i in range(n):
            g0 = (i // N_PULSE_SEEDS) * PULSE_STEPS
            assert (st[i, :g0] == int(ParticleStatus.NOT_RELEASED)).all(), (r, i)
            assert st[i, g0] == SURFACED, (r, i)
        assert _replay(t, seed=seed, pid_offset=0, real_id=r) > 0
        status.append(st)
    assert not np.array_equal(*status)


def test_reasons_with_the_default_mode(tmp_path):
    """``mode.track_failure_reason`` absent from the YAML: a run with
    re-entrainment (``to_surfaced`` makes the run track reasons) writes the
    reason variable, ``SURFACE_HIT`` on every SURFACED record and 0 on every
    ALIVE one, the re-entered records included.

    Mutant: ``needs_reasons`` false for buoyancy -> red (no reason
    variable)."""
    cfg = _residence_case(tmp_path, 10, 30)
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert "track_failure_reason" not in doc["mode"]
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert t["failure_reason"] is not None
    st, reason = t["status"], t["failure_reason"]
    assert _reentries(st).any() and (st == SURFACED).any()
    np.testing.assert_array_equal(reason, np.where(st == SURFACED, SURFACE_HIT, 0))


# ---------------------------------------------------------------------------
# 4. oil droplets surfacing (reduced)
# ---------------------------------------------------------------------------

#: Nordam et al. (2023) Eq. 17, A_z(d) = beta·(z0 + d)·exp(-(gamma·(z0 + d))**delta)
NORDAM = (0.00636, 0.088, 1.54, 1.3)
NORDAM_LEVELS = np.arange(0.0, 50.0 + 1e-9, 1.0)
DT_OIL = 10.0
W_OIL = -3.0e-3
#: the re-entry interval [1.15·Hs, 1.85·Hs] for Hs = 1.74 m (Nordam et al. 2023, Eq. 19)
DEPTH_OIL = (2.001, 3.219)
TAU_OIL = 3600.0
SEED_OIL = 21


def _nordam(d):
    beta, gamma, delta, z0 = NORDAM
    x = z0 + np.asarray(d, dtype=np.float64)
    return beta * x * np.exp(-(gamma * x) ** delta)


def _gaussian_start(n: int, seed: int) -> np.ndarray:
    """Depths of ``N(20 m, 4 m)`` folded into ``[0, 50] m`` (Nordam et al. 2023, p. 5346)."""
    z = np.random.default_rng(seed).normal(20.0, 4.0, n)
    y = np.mod(z, 100.0)
    return np.where(y > 50.0, 100.0 - y, y)


def _oil_config(workdir: Path, case, seeds, *, steps: int, tau: float = TAU_OIL,
                numerics=None, statistics=None, output: str = "out.zarr") -> Path:
    """Oil droplets rising at 3 mm/s under Nordam's ``A_z`` (field kick), ``to_surfaced`` /
    ``clamp_alive``, re-entrainment into 2.001-3.219 m, ``dt = 10 s``, records every
    step."""
    mesh, data = case
    return cm.column_config(workdir, mesh, data, seeds, dt=DT_OIL, n_steps=steps,
                            diffusion={"enabled": True, "az_enabled": True, "var_az": "Av",
                                       "seed": SEED_OIL},
                            modules=_modules({"source": "constant", "value": W_OIL}, tau=tau,
                                             depth=DEPTH_OIL),
                            numerics=numerics, statistics=statistics, output=output)


def _oil_case(tmp_path: Path, n_time: int = 2):
    """``(mesh, data)`` of the 50 m column with Nordam's ``A_z`` on 1 m interfaces."""
    return cm.column_files(tmp_path / "data", NORDAM_LEVELS, n_time=n_time, av=_nordam)


def _assert_slick(t: dict, depth=DEPTH_OIL) -> None:
    """SURFACED records at z 0 with ``SURFACE_HIT``; re-entered ones ALIVE with reason 0
    inside the re-entry interval; ALIVE ones with reason 0; no other status."""
    st, z, reason = t["status"], t["z"], t["failure_reason"]
    assert reason is not None
    assert np.isin(st, (ALIVE, SURFACED)).all()
    surfaced = st == SURFACED
    assert (z[surfaced] == 0.0).all() and (reason[surfaced] == SURFACE_HIT).all()
    assert (reason[st == ALIVE] == 0).all()
    back = _reentries(st)
    lo, hi = (np.asarray(d, dtype=z.dtype) for d in depth)
    assert ((z[back] >= lo) & (z[back] <= hi)).all(), z[back]


def test_oil_surfacing_smoke(tmp_path):
    """Oil droplets surfacing (Nordam et al. 2019, 2023, Table 1 case 3,
    reduced): 150 droplets from ``N(20 m, 4 m)`` in a 50 m column under the
    ``A_z`` of Nordam's Eq. 17 on 1 m interfaces, rising at 3 mm/s,
    ``to_surfaced`` / ``clamp_alive``, re-entrainment with ``tau = 1 h`` into
    ``[1.15, 1.85]·1.74 m``, ``dt = 10 s``, 1 h, the default
    ``mode.track_failure_reason``: the run completes; droplets surface and
    re-enter (both counts > 0); every SURFACED record lies at z 0 with
    ``SURFACE_HIT``; every re-entered droplet is ALIVE with reason 0 inside
    the interval at the record of its re-entrainment; the submerged fraction
    at 1 h lies strictly between 0 and 1.  (The statistical comparison with
    the Eulerian reference is the slow validation test.)

    Mutant: the re-entry depth ignored (``z`` output of the kernel 0) -> red
    (re-entered droplets at 0 m)."""
    case = _oil_case(tmp_path)
    seeds = cm.seed_rows(_gaussian_start(150, SEED_OIL + 1000))
    cfg = _oil_config(tmp_path / "run", case, seeds, steps=360,
                      numerics={"output_float32": False}, output="out.nc")
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    st = t["status"]
    assert st.shape == (150, 360)
    surfacings = int(np.count_nonzero((st[:, 1:] == SURFACED) & (st[:, :-1] == ALIVE))
                     + np.count_nonzero(st[:, 0] == SURFACED))
    reentries = int(_reentries(st).sum())
    assert surfacings > 0 and reentries > 0, (surfacings, reentries)
    _assert_slick(t)
    submerged = float(np.mean(st[:, -1] == ALIVE))
    assert 0.0 < submerged < 1.0, submerged


# ---------------------------------------------------------------------------
# 5-8. shards, a cut run, threads, statistics: the oil case from shallow seeds
# ---------------------------------------------------------------------------

P_TIER = 400
STEPS_TIER = 60
CUT_TIER = 30
#: a short tau, so re-entrainment happens often in 60 steps of 10 s (p = 0.154)
TAU_TIER = 60.0
#: global attributes that differ between a merged store and the uncut run by design
SKIP_ATTRS = ("kelp_run_record", "sharded_from")


def _shallow_seeds() -> list:
    """400 seeds, each half uniform in 0.2-4.0 m, so particles surface and re-enter in both
    shards and on both sides of a cut."""
    k = np.arange(P_TIER) % (P_TIER // 2)
    return cm.seed_rows(0.2 + 3.8 * (k + 0.5) / (P_TIER // 2))


def _tier_config(workdir: Path, case, *, seeds=None, **kw) -> Path:
    return _oil_config(workdir, case, _shallow_seeds() if seeds is None else seeds,
                       steps=STEPS_TIER, tau=TAU_TIER, **kw)


def _status_of(path: Path) -> np.ndarray:
    from tests import _column_runs as cr
    return np.asarray(cr.traj_arrays(path)["status"])


def _store_attrs(path: Path) -> dict:
    import zarr
    return dict(zarr.open_group(str(path), mode="r").attrs)


def test_shards_equal_the_whole_run(tmp_path):
    """The oil case from shallow seeds (400 droplets in 0.2-4 m, 60 steps of
    10 s, ``tau = 60 s``) split into two particle shards
    (``utils/split_seeds.py``), each run on its own and merged by
    ``utils/concat_trajectories.py``, equals the uncut run byte for byte
    (every array and attribute but the run record and the merge note);
    droplets re-enter in both shards, and the ``buoyancy_reentrain_*``
    attributes of the shards equal the uncut run's.

    Mutant: the ``post_step`` driver keyed without the particle offset
    (``PostStep.step`` passes ``pid_offset=0``) -> red (the second shard
    draws the first shard's re-entrainments)."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    from tests import _column_runs as cr
    from tests import _resume_helpers as rh
    case = _oil_case(tmp_path)
    whole = cr.run(_tier_config(tmp_path / "whole", case))
    st = _status_of(whole["traj"])
    assert _reentries(st).sum() > 0
    attrs = {k: v for k, v in _store_attrs(whole["traj"]).items()
             if k.startswith("buoyancy_reentrain")}
    assert attrs == {"buoyancy_reentrain_tau_s": TAU_TIER,
                     "buoyancy_reentrain_depth_m": list(DEPTH_OIL)}, attrs

    shards = tmp_path / "shards"
    shards.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards)])
    files = sorted(shards.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    base = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text(encoding="utf-8"))
    parts = []
    for k, sfile in enumerate(files):
        sdir = tmp_path / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        paths = cr.run(scfg)
        assert _reentries(_status_of(paths["traj"])).sum() > 0, k
        got = {a: v for a, v in _store_attrs(paths["traj"]).items()
               if a.startswith("buoyancy_reentrain")}
        assert got == attrs, k
        parts.append(paths["traj"])
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=SKIP_ATTRS, label="shards")


def test_stop_every_equals_the_uncut_run(tmp_path):
    """The oil case from shallow seeds cut by ``kelp run --resume
    --stop-every 30`` (two legs, droplets re-enter in both, and at least one
    is SURFACED at the cut and re-entered after it) equals the uncut run
    byte for byte: the trajectory store and the final restart.

    Mutant: the ``post_step`` draw keyed by the leg's step ``step_i`` in
    place of the global step -> red (the second leg repeats the first leg's
    draws)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _column_runs as cr
    from tests import _resume_helpers as rh
    case = _oil_case(tmp_path)
    whole = cr.run(_tier_config(tmp_path / "whole", case))
    st = _status_of(whole["traj"])
    back = _reentries(st)
    assert back[:, :CUT_TIER].sum() > 0 and back[:, CUT_TIER:].sum() > 0
    across = (st[:, CUT_TIER - 1] == SURFACED) & back[:, CUT_TIER:].any(axis=1)
    assert across.any()
    cfg = _tier_config(tmp_path / "legs", case)
    rcs = []
    for _ in range(4):
        rcs.append(main(["run", str(cfg), "--resume", "--stop-every", str(CUT_TIER)]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, 0], rcs
    legs = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(legs[0], whole["traj"], skip_attrs=("kelp_run_record",),
                             label="stop-every.trajectory")
    cr.assert_same(cr.restart_arrays(legs[2]), cr.restart_arrays(whole["restart"]),
                   "stop-every.restart")


def test_threads_give_the_same_bytes(tmp_path):
    """The oil case from shallow seeds run on one Numba thread and on
    ``min(4, NUMBA_NUM_THREADS)`` gives identical trajectory stores and
    restarts (droplets re-enter): the drivers keep no state across particles
    and the draws are counter based.

    An invariance pin: no mutant of a configured run's code makes the
    drivers depend on the thread count without editing generated source."""
    import numba
    from tests import _column_runs as cr
    from tests import _resume_helpers as rh
    case = _oil_case(tmp_path)
    before = numba.get_num_threads()
    out = {}
    try:
        for name, threads in (("tn", 4), ("t1", 1)):
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
            out[name] = cr.run(_tier_config(tmp_path / name, case))
    finally:
        numba.set_num_threads(before)
    assert _reentries(_status_of(out["t1"]["traj"])).sum() > 0
    rh.assert_stores_bitwise(out["tn"]["traj"], out["t1"]["traj"],
                             skip_attrs=("kelp_run_record",), label="threads.trajectory")
    cr.assert_same(cr.restart_arrays(out["tn"]["restart"]),
                   cr.restart_arrays(out["t1"]["restart"]), "threads.restart")


#: the quantum of the depth sums, m: fine enough that the sums see every record's depth
Z_QUANTUM = 1.0e-6


def test_statistics_and_velocities(tmp_path):
    """The oil case from shallow seeds with the statistics items that read a
    status: ``failures`` counts ``surfaced_to_alive`` once per re-entrainment
    record; the ``budget`` row sum is ``P`` times the step ends and its
    ``alive`` and ``surfaced`` columns the numbers of ALIVE and SURFACED
    records; ``counts`` (``status: alive`` and ``status: [surfaced]``) count
    the ALIVE and SURFACED records of every step end; ``snapshots`` at three
    ages count the re-entered droplets as ALIVE (``status: alive``, the
    SURFACED ones in ``ended`` under ``surfaced``) and every droplet with
    ``status: [alive, surfaced]``; plain ``sums`` of ``z`` count every step
    that ends ALIVE, re-entrainment steps included, and sum their rounded
    depths; ``delta_z`` counts only ALIVE -> ALIVE steps and sums their
    rounded changes; the end record has no end and no resuspension though
    droplets re-enter; each re-entrainment record keeps finite ``vel_u``,
    ``vel_v`` and a NaN ``vel_w``.

    Mutants (in the statistics code, which re-entrainment does not change):
    the end record counting a change between two mobile statuses as a
    resuspension -> red (``resuspensions`` > 0); ``sums`` applying the
    ``status0 == ALIVE`` condition to plain quantities -> red (``n`` of ``z``
    falls by the number of re-entrainment steps)."""
    from kelp.statistics.read import open_statistics
    ages = (10, 30, 45)
    ages_days = [a * DT_OIL / 86400.0 for a in ages]
    section = {
        "grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
        "windows": {"q": {"every_days": STEPS_TIER * DT_OIL / 86400.0 / 4.0,
                          "origin": "2001-01-31T00:00"}},
        "quantities": {"z": {"quantum": Z_QUANTUM, "max": 100.0}},
        "end_record": True,
        "items": [
            {"name": "lost", "type": "failures", "grid": "g", "by": ["cell"]},
            {"name": "bgt", "type": "budget", "window": "q", "by": ["window"]},
            {"name": "alive", "type": "counts", "grid": "g", "by": ["cell"]},
            {"name": "slick", "type": "counts", "grid": "g", "by": ["cell"],
             "status": ["surfaced"]},
            {"name": "at_age", "type": "snapshots", "grid": "g", "by": ["cell"],
             "ages_days": ages_days},
            {"name": "at_age_both", "type": "snapshots", "grid": "g", "by": ["cell"],
             "ages_days": ages_days, "status": ["alive", "surfaced"]},
            {"name": "zs", "type": "sums", "grid": "g", "by": ["cell"], "quantities": ["z"]},
            {"name": "dz", "type": "sums", "grid": "g", "by": ["cell"],
             "quantities": ["delta_z"]},
        ],
    }
    case = _oil_case(tmp_path)
    cfg = _tier_config(tmp_path / "run", case, numerics={"output_float32": False},
                       statistics=section)
    _run(cfg)
    t = _records(tmp_path / "run" / "out.zarr")
    st, z = t["status"], t["z"]
    assert z.dtype == np.float64 and st.shape == (P_TIER, STEPS_TIER)
    back = _reentries(st)
    n_back = int(back.sum())
    assert n_back > 0
    surfaced, alive = st == SURFACED, st == ALIVE
    assert np.isin(st, (ALIVE, SURFACED)).all()
    res = open_statistics(str(tmp_path / "run" / "out_stats.zarr"))

    # failures: one surfaced_to_alive per re-entrainment record
    f = res.items["lost"]
    names = [str(s) for s in f["transition"].values]
    count = f["count"]                                         # (cell, transition, reason)
    k = names.index("surfaced_to_alive")
    assert int(count.isel(transition=k).sum()) == n_back
    assert int(count.isel(transition=names.index("alive_to_surfaced")).sum()) == int(
        ((st[:, 1:] == SURFACED) & (st[:, :-1] == ALIVE)).sum() + surfaced[:, 0].sum())

    # budget: every particle at every step end, by status
    b = res.items["bgt"]
    labels = [str(s) for s in b["status"].values]
    bc = np.asarray(b["count"].values)                         # (window, status)
    np.testing.assert_array_equal(bc.sum(axis=1),
                                  P_TIER * np.asarray(b["steps_in_window"].values))
    assert int(bc.sum()) == P_TIER * STEPS_TIER
    assert int(bc[:, labels.index("surfaced")].sum()) == int(surfaced.sum())
    assert int(bc[:, labels.index("alive")].sum()) == int(alive.sum())

    # counts at every step end
    assert int(res.items["alive"]["count"].sum()) == int(alive.sum())
    assert int(res.items["slick"]["count"].sum()) == int(surfaced.sum())

    # snapshots at three ages (an age of a steps is the record a - 1)
    one, both = res.items["at_age"], res.items["at_age_both"]
    assert [str(s) for s in one["end_state"].values][-1] == "surfaced"
    for a_i, age in enumerate(ages):
        rec = age - 1
        assert int(one["count"].isel(snapshot_age=a_i).sum()) == int(alive[:, rec].sum())
        assert int(one["ended"].isel(snapshot_age=a_i, end_state=-1)) == int(
            surfaced[:, rec].sum())
        assert int(both["count"].isel(snapshot_age=a_i).sum()) == P_TIER
    assert surfaced[:, [a - 1 for a in ages]].any() and back[:, [a - 1 for a in ages]].any()

    # plain sums of z: every step that ends ALIVE, re-entrainment steps included
    zs, dz = res.items["zs"], res.items["dz"]
    n_z = int(zs["n"].sum())
    assert n_z == int(alive.sum())
    assert int(zs["sum_z"].sum()) == int(np.rint(z[alive] / Z_QUANTUM).astype(np.int64).sum())
    # delta_z: only the steps from ALIVE to ALIVE (the release is ALIVE)
    start = np.concatenate([np.ones((P_TIER, 1), dtype=bool), alive[:, :-1]], axis=1)
    z0 = np.concatenate([np.asarray(t["release_z"])[:, None], z[:, :-1]], axis=1)
    steady = alive & start
    assert int(dz["n"].sum()) == int(steady.sum()) == n_z - n_back
    want_dz = (np.rint(z[steady] / Z_QUANTUM).astype(np.int64)
               - np.rint(z0[steady] / Z_QUANTUM).astype(np.int64)).sum()
    assert int(dz["sum_delta_z"].sum()) == int(want_dz)

    # the end record: no end, no resuspension
    s = res.table("_set")
    assert (np.asarray(s["end_n"].values) == -1).all()
    assert (np.asarray(s["end_status"].values) == 0).all()
    assert (np.asarray(s["resuspensions"].values) == 0).all()

    # velocities of the re-entrainment records
    assert np.isfinite(t["vel_u"][back]).all() and np.isfinite(t["vel_v"][back]).all()
    assert np.isnan(t["vel_w"][back]).all()


# ---------------------------------------------------------------------------
# 9. a resumed job with another tau
# ---------------------------------------------------------------------------

def test_resumed_job_with_another_tau_refused(tmp_path):
    """A run cut by ``--stop-every`` and resumed with another
    ``reentrain.tau`` is refused before any output, naming
    ``modules.buoyancy.config.reentrain``: the key is part of the run record.

    Mutant: ``reentrain`` left out of ``canonical_config`` -> red (the job
    resumes)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    case = _oil_case(tmp_path)
    cfg = _tier_config(tmp_path / "run", case)
    assert main(["run", str(cfg), "--resume", "--stop-every", str(CUT_TIER)]) == EXIT_BUDGET
    outs = [p for p in rh._discover_outputs(tmp_path / "run") if p is not None]
    before = {str(p): p.stat().st_mtime_ns for p in outs}
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    doc["modules"]["buoyancy"]["reentrain"]["tau"] = 2.0 * TAU_TIER
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    with refusal(ValueError, match=r"at modules\.buoyancy\.config\.reentrain"):
        main(["run", str(cfg), "--resume", "--stop-every", str(CUT_TIER)])
    assert {str(p): p.stat().st_mtime_ns for p in outs} == before


# ---------------------------------------------------------------------------
# 10. a sigma column: re-entry at the bed of the step's end surface
# ---------------------------------------------------------------------------

#: the surface elevation of each record over a 20 m bed
ETA_SIGMA = [1.5, 1.5, 0.0, -1.0, -19.8, 2.0]


def _sigma_file(path: Path, eta_series, *, record_dt: float = 600.0, depth: float = 20.0):
    """A FESOM-C file of a flat sigma column (uniform sigma, no flow) with the surface
    elevation ``eta_series`` at every node."""
    from tests.test_fesomc_w_contract import SIG_U, _grid, _write
    lon_n = _grid()[0]
    n_time = len(eta_series)
    eta = np.repeat(np.asarray(eta_series, dtype=np.float64)[:, None], lon_n.size, axis=1)
    _write(path, np.arange(n_time) * record_dt, eta,
           np.zeros((n_time, SIG_U.size, lon_n.size)), sig=SIG_U, depth=depth)
    return path


def _sigma_config(workdir: Path, data: Path, seeds, *, dt: float, n_steps: int,
                  modules) -> Path:
    from tests._gen_golden_stores import _yaml3d
    numerics = {"dt": float(dt), "integrator": "euler", "w_interp": "leastsq",
                "temporal_interp": True, "output_float32": False}
    return _yaml3d(Path(workdir), mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                   seeds=seeds, mode={}, numerics=numerics,
                   time_={"start_time_idx": 0, "n_steps": int(n_steps)}, modules=modules,
                   output="out.nc")


def test_sigma_reentry_at_the_end_of_step_bed(tmp_path):
    """A 20 m FESOM-C sigma column without flow whose surface elevation is
    1.5, 0, -1, -19.8 and 2 m at the ends of five steps of 600 s; one riser
    at 0.3 m (5 cm/s: it surfaces in every step it starts ALIVE),
    ``to_surfaced`` / ``clamp_alive``, ``reentrain: {tau: 1, depth: [25,
    30]}`` (``p = 1`` in double precision; the interval lies below every bed,
    so the particle re-enters at the bed).  The records are SURFACED, ALIVE,
    SURFACED, ALIVE, SURFACED at 0, 19.9, 0, 0.4, 0 m: the re-entry depths are
    the beds ``max(max(H, Dmin) - z0b_min, 0)`` of the end surfaces of steps 1
    and 3, with the reasons of the default mode.

    Mutant: the start surface of the step in place of its end surface for
    the bounds -> red (21.4 and 18.9 m)."""
    data = _sigma_file(tmp_path / "fesomc.nc", ETA_SIGMA)
    modules = _modules({"source": "constant", "value": -0.05}, tau=1.0, depth=(25.0, 30.0))
    cfg = _sigma_config(tmp_path / "run", data, [(5.0, 0.0, 0.3)], dt=600.0,
                        n_steps=len(ETA_SIGMA) - 1, modules=modules)
    _run(cfg)
    t = _records(tmp_path / "run" / "out.nc")
    assert t["status"].tolist() == [[SURFACED, ALIVE, SURFACED, ALIVE, SURFACED]]
    np.testing.assert_allclose(t["z"][0], [0.0, 19.9, 0.0, 0.4, 0.0], rtol=0, atol=1e-12)
    assert t["failure_reason"].tolist() == [[SURFACE_HIT, 0, SURFACE_HIT, 0, SURFACE_HIT]]
