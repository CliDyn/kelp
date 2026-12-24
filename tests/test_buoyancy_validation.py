"""Buoyancy against reference solutions: one-dimensional columns, many particles (slow tier).

Every case is a configured 3-D run (``run_tracking`` on a YAML config written
into ``tmp_path``) on a flat one-column synthetic case with no ocean flow
(``tests/_column_mesh.py`` for the z-level cases, a FESOM-C sigma file for
the sigma case), so the depth distribution is the result of the vertical
column step alone: the settling or rising speed ``w_sink`` of the buoyancy
module, the vertical diffusion kick (a Metropolis step in a field) and its
reflection at the column ends, and the boundary outcomes.  Each statistic is
compared with an analytic or finite-volume reference solution of the
advection-diffusion equation of the same column; the tolerances are four
Monte Carlo standard errors at the particle count of the case (plus the
discretisation error of the finite-volume reference where there is one),
written here as numbers.

The cases:

* the well-mixed condition (Visser 1997, MEPS 158, 275-281, Eq. 6 and
  Fig. 5; the profile is also Nordam et al. 2019, Sect. 4.1): a uniform
  start stays uniform with ``w_sink = 0`` on a strongly curved ``A_z``
  profile, at ``dt = 5 s``, at ``dt = 30 s`` with six sub-steps of the
  column step, and in single kicks of 1800 s;
* a closed column with constant ``A_z`` and ``w_sink``: the zero-flux
  equilibrium ``C ~ exp(w z / A_z)`` (Sundby 1983, Eq. 4), forward and, as
  its mirror image, backward;
* rising fish eggs and sinking or rising microplastics in a 50 m column
  with the ``A_z`` profile of Nordam et al. (2023, GMD 16, 5339-5363,
  Eq. 17), after their Table 1 cases 1 and 2: no flux at both ends, and
  deposition at the bed (``to_settled``), against a velocity-class
  finite-volume solution at 3, 6 and 12 h; and, after their case 3, rising
  oil droplets that leave the water into a surface slick (``to_surfaced``)
  and are re-entrained (``reentrain``), against a finite-volume solution
  with a slick compartment;
* the residence of sinking particles in a wind-mixed surface layer
  (Visser 1997, Figs. 5-6): the fraction in the upper 5 m every 12 min for
  6 h, for the decaying profile and for uniform ``A_z``, against a
  finite-volume solution;
* a sigma (FESOM-C) column with a steady surface elevation: the
  equilibrium of the closed column on the particle column ``[0, H_p -
  z0b_min]``; the test also shows that a bed at ``H_p`` would fail.

Only synthetic data in ``tmp_path``; the generated drivers go beside each
run.  Every test is ``slow``: each runs more than 10^8 particle sub-steps.
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist
from typing import Dict, Optional, Sequence

import numpy as np
import pytest

from tests import _column_mesh as cm

#: KELP status and reason codes (``kelp.api``)
ALIVE, SETTLED = 1, 7
NO_REASON, BOTTOM_HIT = 0, 4
CLAMP = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}


@pytest.fixture(autouse=True)
def _no_generated_dir(monkeypatch):
    """The drivers of a configured run go beside the run (``tmp_path``)."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


#: the longest sub-step (s) of the kick where a case follows particles through a field ``A_z``:
#: the kick keeps an even column even at any step, but it mixes too slowly by a share that falls
#: only as the root of its step (at 10 s a tenth fewer particles than due are mixed up into the
#: upper 5 m of the mixed layer, and the eggs lie 0.26 m too shallow; at 1 s 0.14 m, inside the
#: tolerance of 0.152 m)
FIELD_DT_SUB = 1.0


def _diffusion(seed: int, *, az_const: Optional[float] = None, field: bool = False,
               **keys) -> dict:
    out = {"enabled": True, "az_enabled": True, "seed": int(seed)}
    if field:
        out["var_az"] = "Av"
    else:
        out["az_const"] = float(az_const)
    out.update(keys)
    return out


def _buoyancy(w_sink: dict, **settings) -> dict:
    return {"buoyancy": {"w_sink": dict(w_sink), **CLAMP, **settings}}


def _run(cfg: Path) -> Dict[str, np.ndarray]:
    """Run ``cfg`` (``run_tracking``); the arrays of its trajectory store with
    ``elapsed`` (s since the release, the same for every particle) and the
    global attributes."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from kelp.writers import load_trajectories
    from tests.test_modules_run import _global_attrs
    config = load_config(str(cfg))
    run_tracking(config)
    out = load_trajectories(config.data.output_path)
    t = np.asarray(out["time"], dtype=np.float64)
    release = np.asarray(out["release_time"], dtype=np.float64)
    assert np.all(release == release[0])
    out["elapsed"] = np.abs(t - release[0])
    out["attrs"] = _global_attrs(config.data.output_path)
    return out


def _at(traj: Dict[str, np.ndarray], seconds: float) -> int:
    """The record index at ``seconds`` after the release."""
    hit = np.flatnonzero(np.isclose(traj["elapsed"], seconds, rtol=0.0, atol=1e-6))
    assert hit.size == 1, (seconds, traj["elapsed"])
    return int(hit[0])


def _column_run(tmp_path: Path, name: str, z_levels, depths, *, dt: float, hours: float,
                output_every_s: float, modules: dict, diffusion: dict, av=None,
                columns: Optional[Sequence[Sequence[float]]] = None, time_dir: float = 1.0,
                mode: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """A configured run on the flat z-level column: records every
    ``output_every_s`` seconds from the release to ``hours``; a backward run
    starts at the last record of the data file."""
    n_steps = int(round(hours * 3600.0 / dt))
    n_time = int(math.ceil(hours)) + 2
    mesh, data = cm.column_files(tmp_path / name / "data", z_levels, n_time=n_time, av=av)
    start = 0 if time_dir > 0 else int(math.ceil(hours))
    cfg = cm.column_config(tmp_path / name, mesh, data, cm.seed_rows(depths, columns=columns),
                           dt=dt, n_steps=n_steps, modules=modules, diffusion=diffusion,
                           mode={"time_dir": float(time_dir), **(mode or {})},
                           numerics={"output_freq": int(round(output_every_s / dt))},
                           time_={"start_time_idx": start})
    traj = _run(cfg)
    assert traj["z"].shape[0] == len(depths)
    return traj


def _report(label: str, got: float, expected: float, tol: float) -> None:
    print(f"{label}: {got:.6g} expected {expected:.6g} distance {abs(got - expected):.3g} "
          f"tolerance {tol:.3g}")


def _check(label: str, got: float, expected: float, tol: float) -> None:
    _report(label, got, expected, tol)
    assert abs(got - expected) <= tol, (label, got, expected, tol)


# ---------------------------------------------------------------------------
# (a) the well-mixed condition
# ---------------------------------------------------------------------------

#: Visser's decaying profile A_z(d) = K0 + K1 d exp(-alpha d) on 0.5 m interfaces of a 10 m column
WELL_MIXED_LEVELS = np.arange(0.0, 10.0 + 1e-9, 0.5)
#: one 1 m bin holds 0.1 of the particles, 4 standard errors at 50 000 particles
WELL_MIXED_BIN_TOL = 0.00537
#: the mean depth is 5 m, 4 standard errors of a uniform sample at 50 000 particles
WELL_MIXED_MEAN_TOL = 0.0516
#: a bin at 200 000 particles, 4 standard errors
WELL_MIXED_TOL_200K = 0.00268


def _visser_profile(d):
    d = np.asarray(d, dtype=np.float64)
    return 1.0e-3 + 6.0e-3 * d * np.exp(-0.5 * d)


def _well_mixed(tmp_path, name, n, *, dt, seed, sub=None):
    depths = (np.arange(n) + 0.5) / n * 10.0
    keys = {} if sub is None else {"az_dt_sub_max": float(sub)}
    traj = _column_run(tmp_path, name, WELL_MIXED_LEVELS, depths, dt=dt, hours=6.0,
                       output_every_s=6 * 3600.0, av=_visser_profile,
                       modules=_buoyancy({"source": "constant", "value": 0.0}),
                       diffusion=_diffusion(seed, field=True, **keys))
    k = _at(traj, 6 * 3600.0)
    z = traj["z"][:, k]
    assert np.all(traj["status"][:, k] == ALIVE)
    assert np.all((z >= 0.0) & (z <= 10.0))
    frac = np.histogram(z, bins=10, range=(0.0, 10.0))[0] / n
    return traj, frac, float(z.mean())


@pytest.mark.slow
def test_well_mixed_stays_uniform(tmp_path):
    """Visser (1997, Eq. 6): with ``w_sink = 0`` on the decaying profile
    ``A_z = 1e-3 + 6e-3 d e^{-0.5 d}`` (0.5 m interfaces, a field read by
    the run), a uniform start of 50 000 particles in ``[0, 10] m`` stays
    uniform for 6 h at ``dt = 5 s``: each 1 m bin holds 0.1 (tolerance
    0.00537) and the mean depth is 5 m (0.0516); all ``ALIVE``.  With
    every kick done the particles would collect where ``A_z`` is small."""
    traj, frac, mean = _well_mixed(tmp_path, "dt5", 50_000, dt=5.0, seed=101)
    assert int(traj["attrs"]["column_n_sub"]) == 1
    for b, f in enumerate(frac):
        _check(f"bin {b}-{b + 1} m", float(f), 0.1, WELL_MIXED_BIN_TOL)
    _check("mean depth (m)", mean, 5.0, WELL_MIXED_MEAN_TOL)


@pytest.mark.slow
def test_well_mixed_with_sub_steps(tmp_path):
    """The same check at ``dt = 30 s`` with ``numerics.diffusion.az_dt_sub_max:
    5``: the column step runs six sub-steps of 5 s (``column_n_sub = 6``)
    and the column stays uniform (50 000 particles, the same tolerances)."""
    traj, frac, mean = _well_mixed(tmp_path, "dt30_sub", 50_000, dt=30.0, seed=102, sub=5.0)
    assert int(traj["attrs"]["column_n_sub"]) == 6
    assert float(traj["attrs"]["column_dt_sub_s"]) == 5.0
    for b, f in enumerate(frac):
        _check(f"bin {b}-{b + 1} m", float(f), 0.1, WELL_MIXED_BIN_TOL)
    _check("mean depth (m)", mean, 5.0, WELL_MIXED_MEAN_TOL)


@pytest.mark.slow
def test_well_mixed_at_a_long_step(tmp_path):
    """The same at ``dt = 1800 s`` in one kick, over seven times the scale ``1/|A_z''|`` =
    242 s of the profile: 200 000 particles, each bin within four standard
    errors (0.00268).  Red with such a kick already at ``dt = 30 s`` (0.095 in the top bin)."""
    traj, frac, _mean = _well_mixed(tmp_path, "dt1800", 200_000, dt=1800.0, seed=103, sub=1800.0)
    assert int(traj["attrs"]["column_n_sub"]) == 1
    for b, f in enumerate(frac):
        _check(f"bin {b}-{b + 1} m", float(f), 0.1, WELL_MIXED_TOL_200K)


# ---------------------------------------------------------------------------
# (b) the closed column, forward and backward
# ---------------------------------------------------------------------------

#: forward: mean depth (m) and fraction in the lowest 10 % of [0, 10] m, with tolerances
CLOSED_FORWARD = ((6.56518, 0.0332), (0.20964, 0.00515))
#: backward (the mirror image): mean depth (m) and fraction in the top 10 %, with tolerances
CLOSED_BACKWARD = ((3.43482, 0.0333), (0.20964, 0.00515))


@pytest.mark.slow
@pytest.mark.parametrize("time_dir", [1.0, -1.0], ids=["forward", "backward"])
def test_closed_column_equilibrium(time_dir, tmp_path):
    """A closed column ``[0, 10] m`` with constant ``A_z = 1e-3`` and ``w_sink =
    +2e-4 m/s``, ``clamp_alive`` at both ends, 100 000 particles from a
    uniform start, ``dt = 60 s``, one day: the zero-flux equilibrium
    ``C ~ exp(w z / A_z)`` (Sundby 1983, Eq. 4) has the mean depth
    ``H / (1 - e^{-λH}) - 1/λ`` = 6.56518 m and 0.20964 of the particles in
    the lowest metre.  Backward, the term is ``w_sink · time_dir``: the
    profile is the mirror image, mean 3.43482 m, 0.20964 in the top metre."""
    n = 100_000
    depths = (np.arange(n) + 0.5) / n * 10.0
    traj = _column_run(tmp_path, "closed", np.arange(0.0, 10.0 + 1e-9, 1.0), depths, dt=60.0,
                       hours=24.0, output_every_s=24 * 3600.0, time_dir=time_dir,
                       modules=_buoyancy({"source": "constant", "value": 2.0e-4}),
                       diffusion=_diffusion(7 if time_dir > 0 else 8, az_const=1.0e-3))
    k = _at(traj, 24 * 3600.0)
    z = traj["z"][:, k]
    assert np.all(traj["status"][:, k] == ALIVE)
    (mean_ex, mean_tol), (frac_ex, frac_tol) = (CLOSED_FORWARD if time_dir > 0
                                                else CLOSED_BACKWARD)
    if time_dir > 0:
        frac = float(np.mean(z >= 9.0))
        label = "fraction in the lowest metre"
    else:
        frac = float(np.mean(z <= 1.0))
        label = "fraction in the top metre"
    _check("mean depth (m)", float(z.mean()), mean_ex, mean_tol)
    _check(label, frac, frac_ex, frac_tol)


# ---------------------------------------------------------------------------
# (c) fish eggs and microplastics in the Nordam et al. (2023) column
# ---------------------------------------------------------------------------

#: Nordam et al. (2023), Eq. 17: A_z(d) = beta (z0 + d) exp(-(gamma (z0 + d))^delta),
#: on 1 m interfaces
NORDAM_LEVELS = np.arange(0.0, 50.0 + 1e-9, 1.0)
HOURS_C = (3, 6, 12)
#: fish eggs at 3, 6, 12 h: mean depth (m) and the fraction in the upper 5 m,
#: each (expected, tolerance)
EGGS_MEAN = ((11.3467, 0.157), (10.7363, 0.1517), (10.6474, 0.1503))
EGGS_UPPER5 = ((0.2686, 0.00887), (0.28622, 0.00905), (0.28846, 0.00907))
#: microplastics at 3, 6, 12 h: the suspended fraction, the mean depth of the suspended
#: particles (m) and the suspended fraction in the upper 5 m, each (expected, tolerance)
PLASTIC_SUSPENDED = ((0.9809, 0.00291), (0.83898, 0.00739), (0.64163, 0.0096))
PLASTIC_MEAN = ((21.2311, 0.2618), (21.7026, 0.3077), (20.1719, 0.3468))
PLASTIC_UPPER5 = ((0.12073, 0.00652), (0.11332, 0.00634), (0.10034, 0.00601))


def _nordam_profile(d):
    x = 1.3 + np.asarray(d, dtype=np.float64)
    return 0.00636 * x * np.exp(-(0.088 * x) ** 1.54)


def _gaussian_start(n, seed):
    """Depths of ``N(20 m, 4 m)`` folded into ``[0, 50] m`` (Nordam et al. 2023, p. 5346)."""
    z = np.random.default_rng(seed).normal(20.0, 4.0, n)
    y = np.mod(z, 100.0)
    return np.where(y > 50.0, 100.0 - y, y)


def _nordam_run(tmp_path, name, n, *, modules, columns=None, seed):
    return _column_run(tmp_path, name, NORDAM_LEVELS, _gaussian_start(n, seed + 1000),
                       dt=10.0, hours=12.0, output_every_s=3 * 3600.0, av=_nordam_profile,
                       modules=modules, columns=columns, mode={"track_failure_reason": True},
                       diffusion=_diffusion(seed, field=True, az_dt_sub_max=FIELD_DT_SUB))


@pytest.mark.slow
def test_fish_eggs(tmp_path):
    """Rising cod eggs (Nordam et al. 2023, Table 1 case 1; Sundby 1983): a
    50 m column, ``A_z`` of Nordam's Eq. 17 on 1 m interfaces, 40 000
    particles from a Gaussian at 20 m (sd 4 m), ``dt = 10 s`` with kicks of 1 s,
    ``clamp_alive`` at both ends; ``w_sink`` a truncated normal, mean
    -0.96 mm/s, sd 0.38 mm/s, within two sd, drawn here by the inverse CDF
    of uniform draws and given in seed column 7.  At 3, 6 and 12 h the mean
    depth and the fraction in the upper 5 m match the velocity-class
    finite-volume solution; every particle stays ``ALIVE`` with no reason
    (the suspended fraction is 1 exactly)."""
    n = 40_000
    mean, sd = -0.96e-3, 0.38e-3
    dist = NormalDist(mean, sd)
    lo, hi = dist.cdf(mean - 2.0 * sd), dist.cdf(mean + 2.0 * sd)
    u = np.random.default_rng(201).random(n)
    w = np.array([dist.inv_cdf(lo + x * (hi - lo)) for x in u])
    assert np.all(np.abs(w - mean) <= 2.0 * sd + 1e-15)
    traj = _nordam_run(tmp_path, "eggs", n, columns=[w], seed=21,
                       modules=_buoyancy({"source": "seed_column", "column": 7}))
    for h, (m_ex, m_tol), (u_ex, u_tol) in zip(HOURS_C, EGGS_MEAN, EGGS_UPPER5):
        k = _at(traj, h * 3600.0)
        z, status = traj["z"][:, k], traj["status"][:, k]
        assert np.all(status == ALIVE), np.unique(status)
        assert np.all(traj["failure_reason"][:, k] == NO_REASON)
        _check(f"{h} h mean depth (m)", float(z.mean()), m_ex, m_tol)
        _check(f"{h} h upper 5 m", float(np.mean(z < 5.0)), u_ex, u_tol)


@pytest.mark.slow
def test_microplastics_settle_at_the_bed(tmp_path):
    """Sinking and rising particles with deposition (Nordam et al. 2023,
    Table 1 case 2, with a normal ``w_sink`` of mean +0.5 mm/s and sd
    1.0 mm/s drawn by the module, ``source: normal``): the column of the
    fish eggs with ``clamp_alive`` at the surface and ``to_settled`` at the
    bed.  At 3, 6 and 12 h the suspended (``ALIVE``) fraction, the mean depth
    of the suspended particles and the suspended fraction in the upper 5 m
    match the finite-volume solution with a bed compartment; every particle
    is ``ALIVE`` with no reason or ``SETTLED`` at ``z = 50 m`` with
    ``BOTTOM_HIT``, and every settled particle sinks (``w_sink > 0``, from
    the kernel's Python reference for its particle id)."""
    from kelp.modules import buoyancy as bu
    n, module_seed = 40_000, 12
    traj = _nordam_run(tmp_path, "plastics", n, seed=22,
                       modules=_buoyancy({"source": "normal", "mean": 5.0e-4, "sd": 1.0e-3},
                                         bed_outcome="to_settled", seed=module_seed))
    for h, (s_ex, s_tol), (m_ex, m_tol), (u_ex, u_tol) in zip(
            HOURS_C, PLASTIC_SUSPENDED, PLASTIC_MEAN, PLASTIC_UPPER5):
        k = _at(traj, h * 3600.0)
        z, status = traj["z"][:, k], traj["status"][:, k]
        alive = status == ALIVE
        _check(f"{h} h suspended", float(alive.mean()), s_ex, s_tol)
        _check(f"{h} h mean depth of the suspended (m)", float(z[alive].mean()), m_ex, m_tol)
        _check(f"{h} h upper 5 m", float(np.mean(alive & (z < 5.0))), u_ex, u_tol)
    status, reason, z = traj["status"][:, -1], traj["failure_reason"][:, -1], traj["z"][:, -1]
    settled = status == SETTLED
    assert np.all(np.isin(status, (ALIVE, SETTLED))), np.unique(status)
    assert settled.any()
    assert np.all(reason[settled] == BOTTOM_HIT)
    assert np.all(reason[~settled] == NO_REASON)
    assert np.all(z[settled] == 50.0), np.unique(z[settled])
    pids = np.flatnonzero(settled)
    w = np.array([bu.init_w_normal(5.0e-4, 1.0e-3, module_seed, 0, int(p), 0, bu.MODULE_ID)
                  for p in pids])
    assert np.all(w > 0.0), w[w <= 0.0]


#: SURFACED and its reason SURFACE_HIT (``kelp.api``)
SURFACED, SURFACE_HIT = 6, 3
#: oil droplets: the number of particles (the tolerances below assume it), the rise speed (m/s)
#: and the re-entrainment (tau in s; the depth interval [1.15 Hs, 1.85 Hs] in m, Hs = 1.74 m)
OIL_PARTICLES = 40_000
OIL_W_SINK = -3.0e-3
OIL_REENTRAIN = {"tau": 3600.0, "depth": [2.001, 3.219]}
#: oil droplets at 3, 6, 12 h: the submerged fraction, the mean depth of the submerged
#: particles (m) and the submerged fraction in the upper 5 m, each (expected, tolerance)
OIL_SUBMERGED = ((0.51749, 0.01002), (0.48141, 0.01002), (0.48052, 0.01002))
OIL_MEAN = ((7.0969, 0.1506), (6.7347, 0.1493), (6.7255, 0.1511))
OIL_UPPER5 = ((0.22846, 0.0084), (0.22384, 0.00834), (0.22372, 0.00834))


@pytest.mark.slow
def test_oil_droplets_surface_and_reenter(tmp_path):
    """Oil droplets that rise to the surface and are mixed down again
    (Nordam et al. 2023, Sect. 4.3, Table 1 case 3): the column of the fish
    eggs (``A_z`` of Eq. 17 on 1 m interfaces, 40 000 particles from the
    Gaussian at 20 m, ``dt = 10 s`` with kicks of 1 s, 12 h), one rise speed of 3 mm/s
    (``w_sink = -3e-3`` m/s), ``to_surfaced`` at the surface (the rise flux
    leaves the water into a surface slick) and ``clamp_alive`` at the bed,
    and ``reentrain``: a SURFACED particle re-enters the water with the
    probability ``1 - exp(-dt/tau)`` per step (Eq. 22), ``tau = 3600 s``, at
    a depth uniform in ``[1.15 Hs, 1.85 Hs]`` with ``Hs = 1.74 m`` (Eq. 19),
    i.e. ``[2.001, 3.219] m``.  Two simplifications of the published case:
    one rise speed (Nordam et al. draw log-normal droplet sizes again at each
    entrainment) and a fixed ``tau`` (theirs follows from the wave state).
    The reference is a finite-volume solution with a slick compartment that
    loses its mass at the rate ``1/tau`` into the depth interval.  A particle
    re-enters at the earliest in the step after the one it surfaced in, so
    the mean residence in the slick is about ``tau + dt/2``: a bias of
    ``dt/(2 tau)``, 0.14 % here, far inside the tolerances.

    At 3, 6 and 12 h the submerged (``ALIVE``) fraction, the mean depth of
    the submerged particles and the submerged fraction in the upper 5 m
    match the finite-volume solution (the steady submerged fraction is
    0.48052); every SURFACED particle sits at ``z = 0`` with
    ``SURFACE_HIT``, and every submerged particle, the re-entered ones
    included, has no reason.  The reason is written without
    ``mode.track_failure_reason``."""
    n = OIL_PARTICLES
    modules = _buoyancy({"source": "constant", "value": OIL_W_SINK},
                        surface_outcome="to_surfaced", reentrain=dict(OIL_REENTRAIN))
    traj = _column_run(tmp_path, "oil", NORDAM_LEVELS, _gaussian_start(n, 1023), dt=10.0,
                       hours=12.0, output_every_s=3 * 3600.0, av=_nordam_profile,
                       modules=modules,
                       diffusion=_diffusion(23, field=True, az_dt_sub_max=FIELD_DT_SUB))
    status, reason, z = traj["status"], traj["failure_reason"], traj["z"]
    assert np.all(np.isin(status, (ALIVE, SURFACED))), np.unique(status)
    surfaced = status == SURFACED
    assert surfaced.any()
    assert np.all(z[surfaced] == 0.0), np.unique(z[surfaced])
    assert np.all(reason[surfaced] == SURFACE_HIT), np.unique(reason[surfaced])
    assert np.all(reason[~surfaced] == NO_REASON), np.unique(reason[~surfaced])
    reentered = surfaced[:, :-1] & (status[:, 1:] == ALIVE)
    assert reentered.any()
    assert np.all(reason[:, 1:][reentered] == NO_REASON)
    for h, (s_ex, s_tol), (m_ex, m_tol), (u_ex, u_tol) in zip(
            HOURS_C, OIL_SUBMERGED, OIL_MEAN, OIL_UPPER5):
        k = _at(traj, h * 3600.0)
        a = status[:, k] == ALIVE
        _check(f"{h} h submerged", float(a.mean()), s_ex, s_tol)
        _check(f"{h} h mean depth of the submerged (m)", float(z[a, k].mean()), m_ex, m_tol)
        _check(f"{h} h submerged in the upper 5 m", float(np.mean(a & (z[:, k] < 5.0))),
               u_ex, u_tol)


# ---------------------------------------------------------------------------
# (d) the residence in a wind-mixed layer (Visser 1997, Figs. 5-6)
# ---------------------------------------------------------------------------

#: the fraction of the particles in the upper 5 m at t = 12, 24, ..., 360 min (finite-volume
#: solution of Visser's case on a 60 m column) and its tolerance (4 standard errors at 40 000
#: particles plus the discretisation error of the finite-volume solution)
MIXED_LAYER = {
    "decaying": (
        (0.00900, 0.02631, 0.03747, 0.04329, 0.04554, 0.04554, 0.04415, 0.04197, 0.03935, 0.03654,
         0.03369, 0.03091, 0.02824, 0.02573, 0.02338, 0.02121, 0.01921, 0.01738, 0.01570, 0.01418,
         0.01279, 0.01154, 0.01040, 0.00937, 0.00844, 0.00760, 0.00684, 0.00616, 0.00554, 0.00499),
        (0.00190, 0.00323, 0.00382, 0.00409, 0.00419, 0.00418, 0.00412, 0.00402, 0.00389, 0.00375,
         0.00361, 0.00346, 0.00331, 0.00317, 0.00302, 0.00288, 0.00275, 0.00262, 0.00249, 0.00237,
         0.00225, 0.00214, 0.00203, 0.00193, 0.00183, 0.00174, 0.00165, 0.00157, 0.00149, 0.00141),
    ),
    "uniform": (
        (0.00415, 0.01372, 0.01984, 0.02281, 0.02381, 0.02362, 0.02275, 0.02148, 0.02001, 0.01847,
         0.01692, 0.01541, 0.01398, 0.01264, 0.01140, 0.01027, 0.00923, 0.00828, 0.00743, 0.00666,
         0.00596, 0.00534, 0.00477, 0.00427, 0.00382, 0.00342, 0.00306, 0.00273, 0.00244, 0.00219),
        (0.00129, 0.00234, 0.00281, 0.00300, 0.00306, 0.00305, 0.00299, 0.00290, 0.00280, 0.00270,
         0.00258, 0.00247, 0.00235, 0.00224, 0.00212, 0.00202, 0.00191, 0.00181, 0.00172, 0.00163,
         0.00154, 0.00146, 0.00138, 0.00130, 0.00123, 0.00117, 0.00110, 0.00104, 0.00099, 0.00093),
    ),
}


@pytest.mark.slow
@pytest.mark.parametrize("profile", ["decaying", "uniform"])
def test_mixed_layer_residence(profile, tmp_path):
    """Visser (1997, Fig. 5): particles sinking at 1 mm/s from a uniform
    start between 8 and 10 m, a 60 m column (``clamp_alive`` at both ends;
    the bed is never reached in 6 h), ``dt = 10 s`` with kicks of 1 s, 40 000 particles; the
    profile ``A_z = 1e-3 + 6e-3 d e^{-0.5 d}`` on 0.5 m interfaces or a
    uniform ``2e-3``, a field read by the run.  The fraction in the upper
    5 m at each of the 30 times every 12 min matches the finite-volume
    solution within its tolerance (at 1 h 0.04554 +- 0.00419 and
    0.02381 +- 0.00306); all ``ALIVE``."""
    n = 40_000
    levels = np.arange(0.0, 60.0 + 1e-9, 0.5)
    av = _visser_profile if profile == "decaying" else 2.0e-3
    depths = 8.0 + 2.0 * (np.arange(n) + 0.5) / n
    traj = _column_run(tmp_path, profile, levels, depths, dt=10.0, hours=6.0,
                       output_every_s=720.0, av=av,
                       modules=_buoyancy({"source": "constant", "value": 1.0e-3}),
                       diffusion=_diffusion(31 if profile == "decaying" else 32, field=True,
                                            az_dt_sub_max=FIELD_DT_SUB))
    expected, tolerance = MIXED_LAYER[profile]
    failures = []
    for i, (p_ex, tol) in enumerate(zip(expected, tolerance)):
        k = _at(traj, 720.0 * (i + 1))
        assert np.all(traj["status"][:, k] == ALIVE)
        got = float(np.mean(traj["z"][:, k] < 5.0))
        _report(f"{12 * (i + 1)} min upper 5 m", got, p_ex, tol)
        if abs(got - p_ex) > tol:
            failures.append((12 * (i + 1), got, p_ex, tol))
    assert not failures, failures


# ---------------------------------------------------------------------------
# (f) the sigma column with a steady surface elevation
# ---------------------------------------------------------------------------

#: the closed-column equilibrium on L = 21.4 m (lambda = w / A_z = 0.2 1/m): mean depth (m) and
#: the fraction in the lowest 10 % of the column, each (expected, tolerance)
SIGMA_MEAN = (16.7004, 0.0543)
SIGMA_LOWEST = (0.35308, 0.00605)


def _equilibrium_mean(lam: float, length: float) -> float:
    return length / (1.0 - math.exp(-lam * length)) - 1.0 / lam


@pytest.mark.slow
def test_sigma_column_equilibrium(tmp_path):
    """A FESOM-C sigma column, bed 20 m, steady surface elevation 1.5 m, no
    flow: the particle column is ``H_p = 21.5 m`` and the column step keeps
    the particles in ``[0, H_p - z0b_min] = [0, 21.4] m`` (the defaults
    ``Dmin = 0.5 m``, ``z0b_min = 0.1 m``).  With ``A_z = 5e-3`` constant,
    ``w_sink = +1e-3 m/s``, ``clamp_alive`` at both ends, 100 000 particles
    from a uniform start, ``dt = 60 s``, one day: the closed-column
    equilibrium on ``L = 21.4 m`` (Sundby 1983, Eq. 4), mean depth 16.7004 m
    and 0.35308 of the particles in the lowest 10 %.  The bed lies at
    21.4 m: no particle deeper, about 1 % held on it (the settling stops
    there); a bed at ``H_p`` (21.5 m) holds none at 21.4 m.  The equilibrium
    means of the two beds (16.7004 and 16.7958 m) lie closer than twice the
    tolerance, so the bed check, not the mean, tells the two apart."""
    from tests._gen_golden_stores import _yaml3d
    from tests.test_fesomc_w_contract import SIG_U, _write
    n, bed = 100_000, 21.4
    times = np.arange(26) * 3600.0
    eta = np.full((times.size, 9), 1.5)
    data = _write(tmp_path / "fesomc.nc", times, eta, np.zeros((times.size, SIG_U.size, 9)),
                  sig=SIG_U, depth=20.0)
    depths = (np.arange(n) + 0.5) / n * bed
    cfg = _yaml3d(tmp_path / "run", mesh={"type": "fesomc", "meshpath": str(data)}, data=data,
                  seeds=[(5.05, -0.05, float(z)) for z in depths], mode={},
                  numerics={"dt": 60.0, "integrator": "euler", "w_interp": "leastsq",
                            "temporal_interp": True, "output_freq": 1440,
                            "diffusion": _diffusion(41, az_const=5.0e-3)},
                  time_={"start_time_idx": 0, "n_steps": 1440},
                  modules=_buoyancy({"source": "constant", "value": 1.0e-3}), output="out.nc")
    traj = _run(cfg)
    k = _at(traj, 86400.0)
    z = traj["z"][:, k]
    assert np.all(traj["status"][:, k] == ALIVE)
    assert np.all((z >= 0.0) & (z <= bed + 1e-9)), (z.min(), z.max())
    on_bed = float(np.mean(np.abs(z - bed) <= 1e-9))
    print(f"fraction held on the bed at {bed} m: {on_bed:.5g}")
    assert 0.005 < on_bed < 0.02, on_bed
    mean = float(z.mean())
    _check("mean depth (m)", mean, *SIGMA_MEAN)
    _check("fraction in the lowest 10 %", float(np.mean(z >= 0.9 * bed)), *SIGMA_LOWEST)
    assert abs(_equilibrium_mean(0.2, bed) - SIGMA_MEAN[0]) < 1e-4
