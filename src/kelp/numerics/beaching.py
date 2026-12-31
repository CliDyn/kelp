"""Beaching model (TODO 2.2): criteria + resuspension evaluation.

Post-step hook logic, run once per tracking step over all particles.  The
decisions are NumPy masks; the two stochastic draws (stranding and
resuspension) are one compiled kernel, ``_bernoulli_draws``, whose result is
ORed into the decisions of the other criteria.

Status transitions are applied by the TRACKING layer; this module only
computes boolean decisions:
  to_beach   — particles of the coastal set (``COASTAL_STATUSES``: ALIVE
               and SURFACED) that strand this step
  to_release — BEACHED particles that resuspend this step

Counter-RNG: same counter hash as diffusion (a keyed SplitMix64,
``_philox_uint64``), distinct component ids, keyed
by (seed, real_id, ORIGINAL particle index, global step_i, component) —
parallel- and restart-safe.  Stochastic probabilities use abs(dt)
(sign-symmetric for backward runs).  The kernel passes the five keys as
uint64 (seeds up to 2**64 - 1) and forms the uniform as ``_u01`` does:
``(h >> 11) * 2**-53``, drawn as ``u < p``.

Numba cache: ``_bernoulli_draws`` compiles ``diffusion._philox_uint64`` into
its own cache entry, and Numba's on-disk cache does not see a change of an
inlined callee.  A change of the hash therefore needs a cache-bust line in
this module too (as ``diffusion.py`` carries one for the callees its own
kernels inline).

A ``SURFACED`` particle whose reason is ``StatusReason.FROZEN_IN`` (frozen
into the sea ice) is left out of the coastal set of the criteria
(:func:`coastal_set`): the depth, coastal-element and stochastic criteria
never beach it; a failed step can still strand it (the tracking layer's
``on_failure`` remap).  Without that reason in a run the set is
``COASTAL_STATUSES`` itself.  A ``SURFACED`` particle whose reason is
``StatusReason.ICEBERG`` is left out in the same way, and the ``on_failure``
remap leaves it alone too: an iceberg never beaches.

A ``BEACHED`` particle whose reason is ``StatusReason.LANDFAST`` (tracked
reasons only) is left out of the whole resuspension block: it never
resuspends and its wet-step counter is 0.  No part of this version sets
that reason, so every run without it is unchanged.

``H_raw = mesh.depth[nn] + vel.eta[nn]`` (when use_eta) is the UNCLAMPED
column height: the sigma machinery clamps columns to Dmin for geometry,
but drying detection must see raw near-zero/negative columns (tidal
flats).  A missing elevation counts as 0: a model writes none under an ice
shelf.  With velocities on the cell sides (``mesh.sides``) nothing falls
dry: ``H_raw`` is infinite there.

Same-step flicker (accepted v1 behaviour): a particle remapped
OUTSIDE->BEACHED by the tracking hook enters this evaluation as BEACHED in
the same step and — when its anchor is already wet with min_wet_steps=1 —
may release immediately (a grazing contact).
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numpy as np

from ..core.particles import COASTAL_STATUSES, ParticleStatus, StatusReason, in_set
from .diffusion import _philox_uint64, njit, prange

COMP_BEACH = 10
COMP_RESUSP = 11

RESUSP_NEVER, RESUSP_AUTO, RESUSP_STOCH, RESUSP_BOTH = 0, 1, 2, 3
_RESUSP_CODES = {"never": RESUSP_NEVER, "auto": RESUSP_AUTO,
                 "stochastic": RESUSP_STOCH,
                 "auto_or_stochastic": RESUSP_BOTH}


def _u01(seed, real_id, particle_i, step_i, component) -> float:
    """Uniform [0,1) from the counter hash (``_philox_uint64``).

    53-bit construction (h >> 11) / 2**53: float(h)/2**64 can round UP to
    exactly 1.0 for the top ~2048 uint64 values, breaking the half-open
    contract.
    """
    h = _philox_uint64(np.uint64(seed), np.uint64(real_id),
                       np.uint64(particle_i), np.uint64(step_i),
                       np.uint64(component))
    return float(np.uint64(h) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(parallel=True, cache=True)
def _bernoulli_draws(mask, p, seed, real_id, pid_offset, step_i, comp):
    """A fresh bool array: ``out[i] = mask[i] and u(i) < p``.

    ``u(i) = float(uint64(_philox_uint64(seed, real_id, pid_offset + i,
    step_i, comp)) >> 11) * 2**-53`` is the uniform of ``_u01``.  Every key
    is a uint64; the result depends only on each particle's own key, so
    neither the thread count nor the evaluation order changes it.
    """
    n = mask.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        if mask[i]:
            h = _philox_uint64(seed, real_id, pid_offset + np.uint64(i),
                               step_i, comp)
            # np.uint64(h) as in _u01: a no-op when compiled; in the Python
            # body the hash may come back as a Python int >= 2**63.
            out[i] = (float(np.uint64(h) >> np.uint64(11))
                      * (1.0 / 9007199254740992.0)) < p
    return out


def _draws(mask, p, args, comp):
    """The draw kernel with the step's keys as uint64 (one compiled
    signature; seeds up to ``2**64 - 1``).

    A probability of a NumPy float type other than float64 (a timescale
    given as such in a config built in Python; a YAML config gives float64)
    is compared as KELP 1.3.0 compares it, ``_u01(...) < p`` per particle
    under NumPy's promotion rules (in float32 for a float32 ``p``), so the
    decisions stay those of 1.3.0."""
    if isinstance(p, np.floating) and p.dtype != np.float64:
        out = np.zeros(mask.shape[0], dtype=np.bool_)
        for i in np.nonzero(mask)[0]:
            out[i] = _u01(args.seed, args.real_id, int(i) + int(args.pid_offset),
                          args.step_i, comp) < p
        return out
    return _bernoulli_draws(mask, float(p), np.uint64(args.seed),
                            np.uint64(args.real_id),
                            np.uint64(args.pid_offset),
                            np.uint64(args.step_i), np.uint64(comp))


class BeachingStepArgs(NamedTuple):
    use_depth: bool
    use_coastal: bool
    use_stochastic: bool
    depth_min: float
    use_eta: bool
    zone_depth: float       # resolved (config None -> 2*depth_min)
    t_beach: float          # > 0 whenever use_stochastic (config-validated)
    resuspension: int       # RESUSP_* code
    rewet_hysteresis: float
    min_wet_steps: int
    t_resuspend: float      # > 0 whenever stochastic release (config-validated)
    seed: int
    real_id: int
    step_i: int
    dt: float               # signed ok; probabilities use abs()
    pid_offset: int = 0     # global index of particle 0 (sharded runs)


class BeachRunConfig(NamedTuple):
    """Per-run resolved beaching constants (config + derived).

    Built ONCE in ``run_single_realization``'s startup gate and threaded
    into ``_apply_beaching_hook`` — the house pattern (cf.
    ``DiffusionStepArgs``) of bundling per-run constants so the hook
    signature carries only per-step variability.
    """
    cfg: Any                            # the validated BeachingConfig object
    crit: frozenset                     # frozenset(cfg.criteria)
    need_topo: bool
    elem_coastal: Optional[np.ndarray]  # mesh._elem_is_coastal or None
    seed: int                           # resolved (fallback to diffusion.seed)
    zone: float                         # resolved (None -> 2*depth_min)
    pid_offset: int = 0                 # global index of particle 0 (shards)
    # mesh._elem_touches_coast with the on_failure criterion: the elements a
    # failed step ends in at a coast (None: the elem_coastal flags, if any)
    elem_touches: Optional[np.ndarray] = None
    # with the on_failure criterion on a mesh with open edges: ``neighbors`` and ``closed`` of
    # engine.coast.left_the_mesh (None: every edge of the mesh counts as coast)
    open_edges: Optional[dict] = None


def coastal_set(status: np.ndarray, reason: Optional[np.ndarray]) -> np.ndarray:
    """The particles the beaching criteria apply to: ``COASTAL_STATUSES`` (ALIVE and
    SURFACED) without a ``SURFACED`` particle whose reason is ``FROZEN_IN`` (ice holds it
    off the coast) or ``ICEBERG`` (an iceberg runs aground on the bed, it does not beach).
    ``reason`` None (reasons not tracked): ``COASTAL_STATUSES`` alone."""
    out = in_set(status, COASTAL_STATUSES)
    if reason is None:
        return out
    ice = (status == ParticleStatus.SURFACED) & ((reason == StatusReason.FROZEN_IN)
                                                 | (reason == StatusReason.ICEBERG))
    if ice.any():
        out = out & ~ice
    return out


def evaluate_beaching(state, mesh, vel, args: BeachingStepArgs, *,
                      dry_mask: Optional[np.ndarray] = None,
                      elem_is_coastal: Optional[np.ndarray] = None,
                      containing_elems: Optional[np.ndarray] = None,
                      wet_streak: Optional[np.ndarray] = None):
    """Evaluate beaching + resuspension decisions for one step.

    Returns ``(to_beach, to_release, wet_streak_updated)``; the caller
    applies status transitions.  The criteria (depth, coastal element,
    stochastic) apply to the coastal set (:func:`coastal_set`: ALIVE and
    SURFACED but not frozen in, the stochastic draw of each keyed by its own index), so
    ``to_beach`` holds only particles of that set; SETTLED and RETIRED
    particles never beach.  ``wet_streak`` counts consecutive wet steps for
    BEACHED particles (int32, carried by the tracking loop; zeros when
    None).
    """
    P = state.lon.shape[0]
    under_dry = np.zeros(P, dtype=np.bool_)
    if dry_mask is not None:
        # one value per cell with velocities on the cell sides, else one per node
        at = state.nearest_node if mesh.sides is None else containing_elems
        # clip(-1 -> 0) is harmless: ``at >= 0`` masks the bogus row out
        under_dry = (at >= 0) & (dry_mask[np.clip(at, 0, None)] > 0.5)
    alive = coastal_set(state.status, state.failure_reason)   # ALIVE, SURFACED not frozen in
    beached = state.status == ParticleStatus.BEACHED
    nn = state.nearest_node
    valid_nn = nn >= 0

    h_raw = np.full(P, np.inf)
    # velocities on the cell sides: every wet cell is under water, whatever the sea level
    sel = valid_nn & (mesh.sides is None)
    h_raw[sel] = mesh.depth[nn[sel]]
    if args.use_eta:
        h_raw[sel] = h_raw[sel] + np.nan_to_num(vel.eta[nn[sel]])

    coastal_contact = np.zeros(P, dtype=np.bool_)
    if elem_is_coastal is not None and containing_elems is not None:
        inside = containing_elems >= 0
        coastal_contact[inside] = elem_is_coastal[containing_elems[inside]]

    to_beach = np.zeros(P, dtype=np.bool_)
    if args.use_depth:
        to_beach |= (h_raw < args.depth_min) | under_dry
    if args.use_coastal:
        to_beach |= coastal_contact
    if args.use_stochastic and args.t_beach > 0:
        in_zone = h_raw < args.zone_depth
        # zone includes coastal contact whenever topology data is supplied
        # (works with use_coastal=False: probabilistic-only coastal beaching)
        if elem_is_coastal is not None and containing_elems is not None:
            in_zone |= coastal_contact
        p = 1.0 - np.exp(-abs(args.dt) / args.t_beach)
        draw_mask = alive & in_zone
        if draw_mask.any():
            to_beach |= _draws(draw_mask, p, args, COMP_BEACH)
    to_beach &= alive

    # --- resuspension of BEACHED ---
    # A landfast particle takes no part in it (never released, counter 0);
    # with none, ``resusp`` is ``beached`` itself.
    resusp = beached
    reasons = state.failure_reason
    if reasons is not None:
        landfast = beached & (reasons == StatusReason.LANDFAST)
        if landfast.any():
            resusp = beached & ~landfast
    if wet_streak is None:
        wet_streak = np.zeros(P, dtype=np.int32)
    wet_streak = wet_streak.copy()
    to_release = np.zeros(P, dtype=np.bool_)
    if args.resuspension != RESUSP_NEVER and resusp.any():
        rewet = h_raw > (args.depth_min + args.rewet_hysteresis)
        # The same wetness the beaching test uses: a node the dry mask
        # marks dry is never wet, and an unknown nearest node (h_raw = inf)
        # proves nothing (review 2026-09-22, F06: a permanently masked node
        # with a large nominal depth released its particle every step).
        rewet &= valid_nn & ~under_dry
        wet_streak[resusp & rewet] += 1
        wet_streak[resusp & ~rewet] = 0
        if args.resuspension in (RESUSP_AUTO, RESUSP_BOTH):
            to_release |= resusp & (wet_streak >= args.min_wet_steps)
        if args.resuspension in (RESUSP_STOCH, RESUSP_BOTH) \
                and args.t_resuspend > 0:
            p_r = 1.0 - np.exp(-abs(args.dt) / args.t_resuspend)
            # stochastic release ALWAYS water-gated (spec): a particle
            # cannot refloat without water.
            draw_mask = resusp & rewet
            if draw_mask.any():
                to_release |= _draws(draw_mask, p_r, args, COMP_RESUSP)
    wet_streak[to_release] = 0
    wet_streak[~resusp] = 0
    return to_beach, to_release, wet_streak


__all__ = ["BeachingStepArgs", "BeachRunConfig", "coastal_set", "evaluate_beaching",
           "COMP_BEACH", "COMP_RESUSP", "_u01", "_bernoulli_draws",
           "RESUSP_NEVER", "RESUSP_AUTO", "RESUSP_STOCH", "RESUSP_BOTH",
           "_RESUSP_CODES"]
