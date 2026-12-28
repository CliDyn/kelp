"""Buoyancy: particles that settle or rise with their own vertical speed.

Each particle gets a settling velocity ``w_sink`` (m/s, positive down; a
negative value rises) once, when it is released, and moves with it in the
vertical column step, on top of the ocean's ``w`` and the vertical
diffusion kick.  In a backward run the term is ``w_sink * time_dir``: a
sinking particle rises.

Configuration (``modules.buoyancy``)::

    w_sink:
      source: constant            # constant | seed_column | uniform | normal | lognormal
      value: 1.0e-3               # constant
      # column: 7                 # seed_column: 1-based column of the seed file, >= 7
      # low: 0.0, high: 2.0e-3    # uniform
      # mean: 5.0e-4, sd: 1.0e-3  # normal
      # median: 1.0e-3, sigma_ln: 0.5   # lognormal (the sign of the median)
    surface_outcome: clamp_alive  # required: clamp_alive | to_surfaced
    bed_outcome: to_settled       # required: clamp_alive | to_settled | to_retired
    # reentrain:                  # optional; needs surface_outcome: to_surfaced
    #   tau: 3600.0               # s, > 0
    #   depth: [2.0, 3.2]         # m below the surface, 0 <= d1 < d2
    # resuspend:                  # optional; needs bed_outcome: to_settled
    #   critical_stress: 0.12     # N m-2, > 0, or {source: seed_column, column: 8}
    #   rate: 1.0e-3              # s-1, > 0: at twice the critical stress
    #   height: 1.0               # m, > 0
    #   drag_coefficient: 0.0025  # > 0
    #   # roughness: 4.0e-4       # m, > 0; layers that follow the bottom, in place of
    #   #                         # drag_coefficient
    #   waves:                    # optional; the stress of waves and current together
    #     stream: waves           # a data.aux_streams entry with the roles hs and the period
    #     period_kind: tm02       # tm02 | tp
    #     grain_diameter: 2.0e-4  # m, > 0, or {source: seed_column, column: 9}
    guard:
      layer_fraction: 0.5         # c_w in (0, 1]
    seed: 7                       # optional; default numerics.diffusion.seed

or, with a settling law in place of ``w_sink`` (below)::

    law: waldschlager2019_symmetric
    temp_var: temp                # the run's own temperature and salinity ...
    salt_var: salt
    # fixed_water: {temp: 10.0, salt: 35.0}   # ... or one water for every particle
    particle:
      a: {source: constant, value: 2.0e-3}    # m; constant | seed_column
      b: {source: constant, value: 1.0e-4}
      c: {source: seed_column, column: 7}
      rho_p: {source: constant, value: 1380.0}
      is_fibre: {source: constant, value: 1}

The draws of the ``uniform``, ``normal`` and ``lognormal`` sources are
keyed by ``(seed, realization, particle id, max(release step, 0))`` and the
component code of the stream ``init_draw`` (0) of this module (id 32), so a
shard, a restart or the pass that computes it draws the same value.  At the
sea surface a particle is held there (``clamp_alive``) or becomes
``SURFACED``; at the bed it is held, becomes ``SETTLED`` or ``RETIRED``.
An absorbing outcome is not time-reversible, so a backward run is accepted
only with ``clamp_alive`` at both boundaries.

With ``reentrain``, a particle that was ``SURFACED`` with the reason
``SURFACE_HIT`` at the start of a step (the pair ``to_surfaced`` writes;
``SURFACED`` with another reason is not this module's) returns ``ALIVE``
with the reason ``NONE`` in the ``post_step`` hook with the probability
``1 - exp(-|dt|/tau)``, at a depth drawn uniformly in ``[d1, d2]`` after the
interval is clipped to the end-of-step column (``d1' = clip(d1, z_top,
z_bot)``, ``d2' = clip(d2, d1', z_bot)``; a column shallower than ``d1``
gives the bed).  Both uniforms come from one draw keyed by ``(seed,
realization, particle id, global step)`` and the stream ``entrain`` (1), so
restarts, shards and threads draw the same values.  A particle stays
``SURFACED`` for at least one step end, so the mean residence is about
``tau/|dt| + 1/2`` step ends: keep ``|dt|`` much shorter than ``tau``.  A
proposed status change is not time-reversible: a backward run is refused.

With ``resuspend``, a grain that was ``SETTLED`` with the reason
``BOTTOM_HIT`` at the start of a step (the pair ``to_settled`` writes)
returns ``ALIVE`` with the reason ``NONE`` in the ``post_step`` hook with
the probability ``1 - exp(-|dt|·r)``, ``r = rate·max(tau/critical_stress -
1, 0)``: the excess stress of Partheniades (1965, J. Hydraul. Div. ASCE 91,
105-139), read as the chance that one grain leaves the bed.  The stress of
the current on the bed is ``tau = rho·drag_coefficient·(u² + v²)`` with
``rho`` = :data:`RHO_WATER` and the velocity of the lowest wet layer at the
start of the step.  The grain starts at a height drawn uniformly in ``[0,
height]`` above the bed, never above the top of the column, at the time that
the same draw gives (``-ln(1 - u1)/r`` before the end of the step: the last
of the lifts in the step), and falls with ``w_sink`` until that end; one that
is back on the bed by then stays ``SETTLED``.  The way of a grain counts in whole steps, and this makes
the mean time in the water right also where a flight is shorter than a step,
as long as a grain rests for many steps.  A grain is never lifted in the step
in which it settles, so where rests are short the time in the water comes out
too short; the end of a run says by how much (:class:`_RestWatch`).
Both uniforms come from one draw keyed as that of ``reentrain``, in the stream
``resuspend`` (2).  How often a grain was lifted and still in the water at the
end of the step is written as ``buoyancy_n_lifts``.  In such a run a grain at rest
reaches ``time.max_age_days`` as one in the water does.
:func:`critical_stress_soulsby_whitehouse1997` gives the critical stress of
clean silt and sand.

On a sigma mesh the lowest layer is thick where the water is deep and thin
where it is shallow, so one drag coefficient does not fit both.  There
``resuspend.roughness``, the roughness length ``z0`` of the bed (m), can take
its place: ``tau = rho·(kappa·U/ln(1 + z_b/z0))²`` with ``kappa`` =
:data:`KAPPA`, the logarithmic profile of the current above the bed (Soulsby
1997), ``z_b`` half the thickness of the lowest layer in the column of the grain
at the end of the step.  One of the two keys has to be given there.  In a dry
column, one no deeper than ``numerics.Dmin``, no grain is lifted.  The depth of
the water that the waves see is the whole column, not the bed at
``numerics.z0b_min`` above its floor.

The same two keys, and the same formula, serve cells with velocities on their sides whose
layers follow the bottom.  There ``z_b`` is half the thickness of the lowest layer of the cell that
contains the grain, at the end of the step: every cell has a thickness of its own, which moves
with the sea surface.

With ``resuspend.waves`` the stress is that of waves and current together.
The significant height ``hs`` (at most 0.6 of the depth ``h`` of the water,
where waves break) and the zero-crossing period ``T_z`` (role ``tm02``, or
``tp`` divided by 1.28) at the start of the step give the speed of the water
at the bed, ``U_rms = hs/4·sqrt(g/h)·exp(-((3.65/T_z)·sqrt(h/g))^2.1)``
(Soulsby 2006), as one regular wave of the speed ``U_w = sqrt(2)·U_rms``, the
period ``1.28·T_z`` and the reach ``A = U_w·1.28·T_z/(2π)``.  Its stress is
``tau_w = rho·f_w·U_w²/2`` with the largest of three friction factors: of a
rough bed, ``1.39·(A/z0)^-0.52``, ``z0 = grain_diameter/12``, of a smooth bed,
``0.0521·Re^-0.187``, ``Re = U_w·A/nu``, and of laminar flow, ``2·Re^-0.5``;
at most 0.3 (Soulsby 1997; Soulsby and Clarke 2005).  The current
``tau_c`` alone (above) becomes ``tau_m = tau_c·(1 + 1.2·(tau_w/(tau_c +
tau_w))^3.2)`` (Soulsby 1995), and ``tau = tau_m + tau_w``.  That sum holds for
waves along the current: the angle between them is not read, and for waves
across the current it is too large by a factor of at most ``sqrt(2)``.
Without a valid height and period at the grain the current acts alone, and
the steps a grain began at rest like that are counted in
``buoyancy_n_no_waves``.

Soulsby, R. L. (1995). Bed shear-stresses due to combined waves and currents.
In: Advances in Coastal Morphodynamics, Delft Hydraulics, 4-20 to 4-23.

Soulsby, R. L. (1997). Dynamics of Marine Sands. Thomas Telford, London.

Soulsby, R. L. (2006). Simplified calculation of wave orbital velocities.
Report TR 155, HR Wallingford.

Soulsby, R. L. and Clarke, S. (2005). Bed shear-stresses under combined waves
and currents on smooth and rough beds. Report TR 137, HR Wallingford.

Before any output the module checks the run (its ``preflight``): an
absorbing surface needs the top interface at 0 m; a warning names the
particles faster than 0.1 m/s; the layer-crossing guards
``max|w_sink|·dt_sub <= c_w·Δz_min`` (with the vertical diffusion kick) and
``max|w_sink|·|dt| <= c_w·Δz_min`` warn when the step is too long, naming,
for a source whose values differ per particle, how many particles are too
fast.  The kernels are pure scalar functions of :mod:`kelp.api.ops`
(:data:`KERNEL_FUNCTIONS`).

**A settling law.** With ``law``, ``w_sink`` is not drawn at release: it is
computed at the start of every step, for each ``ALIVE`` particle, from its
size, shape and density and from the water around it, with one of the nine
published laws of :mod:`kelp.api.seawater` (:data:`LAWS`).  The density and
the viscosity of the water come from the run's temperature and salinity at
the particle (``temp_var``, ``salt_var``; ``data.ts_convention`` says what they
hold; kelvin or degrees Celsius by the ``units`` attribute, any other unit
refused) and from its depth, ``p [dbar] = z [m]``; with ``fixed_water`` (degC,
salinity) from that one water and the depth.  ``w_sink`` stays constant within
the step.  Each law reads the parameters of :data:`LAW_PARAMETERS`: the axes
``a >= b >= c`` (m; a sphere is ``a = b = c``), the density ``rho_p`` (kg m-3),
the roundness ``powers``, the flag ``is_fibre``, and for an aggregate the size
``l_p`` (m) of its primary particles with ``delta_f`` and ``gamma_f`` of its
fractal dimension.  Each is a constant or a column of the seed file, checked
before any output; ``powers`` may be left out when ``is_fibre`` is the constant
1 (no law uses it for a fibre).  Two counters per particle are written with
the trajectories, unless ``fixed_water`` is set: the steps without a usable
temperature or salinity (``w_sink`` is 0 there) and the steps with
``|w_sink|·|dt| > c_w·Δz`` of the layer the particle was in, where the sample
of the step start is too coarse for the step (they replace the guards above).
A law needs a 3-D run; ``w_sink`` and ``reentrain`` are refused with it,
``resuspend`` is not.  With ``resuspend`` the speed of a grain at rest follows
the water at the bed in the same way, because a lifted grain falls with it for
the rest of its step; a step at rest is in neither counter, and without a
usable sample the grain keeps the speed it had.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import copy
import math
import numbers
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops, seawater
from kelp.api import (BackwardPolicy, Boundaries, FieldRequirement, KernelSpec, OuterGuard,
                      Outcome, Preflight, PropertySpec, Resources, RunShape, SubstepGuard)
from kelp.api.preflight import START_DEPTH_TEXT

__all__ = ["Buoyancy", "KERNEL_FUNCTIONS", "LAWS", "LAW_PARAMETERS", "MODULE_ID", "RHO_WATER",
           "critical_stress_soulsby_whitehouse1997", "init_w_column", "init_w_constant",
           "init_w_lognormal", "init_w_normal", "init_w_uniform", "reentrain", "resuspend",
           "resuspend_sigma", "resuspend_terrain", "resuspend_waves", "resuspend_waves_sigma",
           "resuspend_waves_terrain", "settle_cheng1997",
           "settle_cheng1997_bed", "settle_cheng1997_fixed", "settle_cheng2009",
           "settle_cheng2009_bed", "settle_cheng2009_fixed", "settle_dietrich1982",
           "settle_dietrich1982_bed", "settle_dietrich1982_fixed", "settle_francalanci2021",
           "settle_francalanci2021_bed", "settle_francalanci2021_fixed", "settle_maggi2013",
           "settle_maggi2013_bed", "settle_maggi2013_fixed", "settle_stokes", "settle_stokes_bed",
           "settle_stokes_fixed", "settle_waldschlager2019_original",
           "settle_waldschlager2019_original_bed", "settle_waldschlager2019_original_fixed",
           "settle_waldschlager2019_symmetric", "settle_waldschlager2019_symmetric_bed",
           "settle_waldschlager2019_symmetric_fixed", "settle_zhiyao2008", "settle_zhiyao2008_bed",
           "settle_zhiyao2008_fixed", "w_term"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["buoyancy"]): the low 16 bits of its draws' codes
MODULE_ID = 32
#: the density of the water in the stress on the bed, kg m-3 (the reference density of the package)
RHO_WATER = 1025.0
#: the kinematic viscosity of the water at the bed, m2 s-1 (sea water at 10 degC)
NU_WATER = 1.36e-6
#: the peak period of a sea over its zero-crossing period (Soulsby 2006)
PEAK_TO_ZERO_CROSSING = 1.28
#: the constant of von Karman
KAPPA = 0.4
PI = 3.141592653589793
#: the share of lifts in the first step at rest above which the end of a run warns
EARLY_LIFTS_MAX = 0.3


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def init_w_constant(value):
    """``w_sink`` of the ``constant`` source: the run constant ``value`` (m/s, positive down)."""
    return value


def init_w_column(column_value):
    """``w_sink`` of the ``seed_column`` source: the particle's value in the seed file's column."""
    return column_value


def init_w_uniform(low, high, seed, real_id, pid, release_g, module_id):
    """``w_sink`` of the ``uniform`` source: ``low + (high - low)·u``, ``u`` in ``[0, 1)`` of the
    stream ``init_draw`` (0), keyed by the release step."""
    u = ops.rng_uniform01(seed, real_id, pid, release_g, ops.comp_code(0, 0, module_id))
    return low + (high - low) * u


def init_w_normal(mean, sd, seed, real_id, pid, release_g, module_id):
    """``w_sink`` of the ``normal`` source: ``mean + sd·ξ``, ``ξ`` a standard normal of the stream
    ``init_draw`` (0), keyed by the release step."""
    return mean + sd * ops.rng_normal(seed, real_id, pid, release_g, ops.comp_code(0, 0, module_id))


def init_w_lognormal(median, sigma_ln, seed, real_id, pid, release_g, module_id):
    """``w_sink`` of the ``lognormal`` source: ``median·exp(sigma_ln·ξ)``, ``ξ`` a standard normal
    of the stream ``init_draw`` (0), keyed by the release step; the sign of ``median``."""
    return median * ops.exp(sigma_ln * ops.rng_normal(seed, real_id, pid, release_g,
                                                      ops.comp_code(0, 0, module_id)))


def w_term(w_sink, time_dir):
    """The particle's term of the vertical velocity, m/s, positive down; reversed backward."""
    return w_sink * time_dir


def reentrain(status0, reason0, z_top, z_bot, dt, tau, d1, d2, seed, real_id, pid, g, module_id):
    """The ``post_step`` proposal ``(status, reason, z)`` of re-entrainment.

    A particle ``SURFACED`` (6) with ``SURFACE_HIT`` (3) at the step start
    proposes ``ALIVE`` (1) with the reason ``NONE`` (0) where ``u1 < 1 -
    exp(-dt/tau)``, else ``NO_CHANGE`` (0); the depth is ``a + (b - a)·u2``
    on the interval clipped to the end-of-step column.  ``u1``, ``u2`` are
    the two uniforms of one draw of the stream ``entrain`` (1), keyed by the
    global step ``g``.
    """
    u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, ops.comp_code(0, 1, module_id))
    owned = (status0 == 6) & (reason0 == 3)          # SURFACED with SURFACE_HIT at the step start
    fire = owned & (u1 < 1.0 - ops.exp(-dt / tau))
    a = ops.clip(d1, z_top, z_bot)
    b = ops.clip(d2, a, z_bot)
    return (ops.select(fire, 1, 0), 0, a + (b - a) * u2)


def _lift_off(at_rest, tau, tau_c, lift_rate, lift_height, w_sink, z_top, z_bot, dt, u1, u2):
    """``(lifted, z)`` of a grain under the stress ``tau``, from two uniforms.

    A grain can leave the bed and fall back several times in one step; what counts is the last
    time before the end of the step, ``-ln(1 - u1) / rate`` before it (none when this is longer
    than the step).  From the height ``lift_height * u2`` the grain falls since then with
    ``w_sink``; one that is back on the bed stays at rest and is not lifted.  So the time in the
    water, which counts in whole steps, is right on average, also where a flight is shorter than
    a step, when the rests are many steps long.
    """
    rate = lift_rate * ops.maximum(tau / tau_c - 1.0, 0.0)
    leaves = at_rest & (u1 < 1.0 - ops.exp(-dt * rate))
    since = ops.minimum(-ops.log(1.0 - u1) / ops.select(rate > 0.0, rate, 1.0), dt)
    z = (ops.maximum(z_bot - lift_height * u2, z_top)
         + ops.maximum(w_sink, 0.0) * since)
    return leaves & (z < z_bot), ops.minimum(z, z_bot)


def resuspend(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok, tau_c,
              lift_rate, lift_height, cd_rho, w_sink, n_lifts, seed, real_id, pid, g, module_id):
    """The ``post_step`` proposal ``(status, reason, z)`` of a lift off the bed, and the count.

    A grain ``SETTLED`` (7) with ``BOTTOM_HIT`` (4) at the step start proposes
    ``ALIVE`` (1) with the reason ``NONE`` (0) where ``u1 < 1 - exp(-dt *
    lift_rate * max(tau/tau_c - 1, 0))`` and it has not fallen back by the end
    of the step, else ``NO_CHANGE`` (0);  ``tau = cd_rho * (u_bed^2 +
    v_bed^2)`` is the stress on the bed.  It starts at ``z_bot - lift_height *
    u2``, not above ``z_top``, and falls for the rest of the step
    (:func:`_lift_off`).  ``u1``, ``u2`` are the
    two uniforms of one draw of the stream ``resuspend`` (2), keyed by the
    global step ``g``.
    """
    u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, ops.comp_code(0, 2, module_id))
    tau = cd_rho * (u_bed * u_bed + v_bed * v_bed)
    owned = (status0 == 7) & (reason0 == 4) & (u_bed_ok != 0) & (v_bed_ok != 0)
    lifted, z = _lift_off(owned, tau, tau_c, lift_rate, lift_height, w_sink, z_top, z_bot, dt,
                          u1, u2)
    return ops.select(lifted, 1, 0), 0, z, n_lifts + ops.select(lifted, 1, 0)


def _wave_stress(hs, t_z, depth, grain):
    """The stress of waves alone on the bed, N m-2: the height ``hs`` (m, > 0), the zero-crossing
    period ``t_z`` (s, > 0), the ``depth`` of the water (m, > 0) and the diameter ``grain`` (m) of
    the bed (Soulsby 2006 for the speed, Soulsby 1997 for the friction)."""
    height = ops.minimum(hs, 0.6 * depth)
    decay = ops.exp(-ops.pow(3.65 / t_z * ops.sqrt(depth / seawater.G), 2.1))
    speed = ops.sqrt(2.0) * 0.25 * height * ops.sqrt(seawater.G / depth) * decay
    some = ops.maximum(speed, 1.0e-9)            # in deep water the speed underflows to 0
    reach = some * PEAK_TO_ZERO_CROSSING * t_z / (2.0 * PI)
    rough = 1.39 * ops.pow(reach / (grain / 12.0), -0.52)
    reynolds = some * reach / NU_WATER
    smooth = ops.maximum(2.0 / ops.sqrt(reynolds), 0.0521 * ops.pow(reynolds, -0.187))
    friction = ops.minimum(ops.maximum(rough, smooth), 0.3)
    return 0.5 * RHO_WATER * friction * speed * speed


def _lift_in_waves(status0, reason0, z_top, z_bot, depth, dt, u_bed, v_bed, u_bed_ok, v_bed_ok,
                   tau_c, lift_rate, lift_height, cd_rho, w_sink, n_lifts, hs, hs_ok, period,
                   period_ok, period_ratio, grain, n_no_waves, seed, real_id, pid, g, module_id):
    """What :func:`resuspend_waves` returns, with the ``depth`` of the water (m) beside the bed
    ``z_bot`` at which a grain rests."""
    u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, ops.comp_code(0, 2, module_id))
    at_rest = (status0 == 7) & (reason0 == 4)
    known = (hs_ok != 0) & (period_ok != 0) & (period > 0.0)
    waves = known & (hs > 0.0) & (depth > 0.0)
    tau_w = ops.select(waves, _wave_stress(ops.select(waves, hs, 1.0),
                                           ops.select(waves, period, 1.0) / period_ratio,
                                           ops.select(waves, depth, 1.0), grain), 0.0)
    current = cd_rho * (u_bed * u_bed + v_bed * v_bed)
    both = current + tau_w
    share = ops.select(both > 0.0, tau_w / ops.select(both > 0.0, both, 1.0), 0.0)
    tau = current * (1.0 + 1.2 * ops.pow(share, 3.2)) + tau_w
    lifted, z = _lift_off(at_rest & (u_bed_ok != 0) & (v_bed_ok != 0), tau, tau_c, lift_rate,
                          lift_height, w_sink, z_top, z_bot, dt, u1, u2)
    return (ops.select(lifted, 1, 0), 0, z, n_lifts + ops.select(lifted, 1, 0),
            n_no_waves + ops.select(at_rest & (known == 0), 1, 0))


def resuspend_waves(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok, tau_c,
                    lift_rate, lift_height, cd_rho, w_sink, n_lifts, hs, hs_ok, period,
                    period_ok, period_ratio, grain, n_no_waves, seed, real_id, pid, g, module_id):
    """:func:`resuspend` with the stress of waves and current together, and the count of the steps
    that began at rest without a valid wave.

    ``period / period_ratio`` is the zero-crossing period, ``z_bot`` the depth of the water at the
    end of the step (of the moment, where the layers move).  ``tau_m = tau (1 + 1.2 (tau_w / (tau +
    tau_w))^3.2)`` with the stress ``tau`` of the current and ``tau_w`` of the waves
    (:func:`_wave_stress`), and the grain feels ``tau_m + tau_w`` (Soulsby 1995, waves along the
    current).  The draws are those of :func:`resuspend`.
    """
    return _lift_in_waves(status0, reason0, z_top, z_bot, z_bot, dt, u_bed, v_bed, u_bed_ok,
                          v_bed_ok, tau_c, lift_rate, lift_height, cd_rho, w_sink, n_lifts, hs,
                          hs_ok, period, period_ok, period_ratio, grain, n_no_waves, seed, real_id,
                          pid, g, module_id)


def _sigma_drag(z_bot, cd_rho, roughness, bed_layer_share, z0b_min, z_dry):
    """``(wet, cd_rho, depth)`` of a column of a sigma mesh whose grains rest at ``z_bot``.

    The ``depth`` of the water is ``z_bot + z0b_min``; the column is wet where ``z_bot`` lies
    below ``z_dry``, the bed of one that is ``Dmin`` deep.  With a ``roughness`` above 0 (m) the
    stress per squared speed is ``rho (kappa / ln(1 + z_b/roughness))^2`` at the height ``z_b`` of
    the middle of the lowest layer, which has the share ``bed_layer_share`` of the water (Soulsby
    1997), else the given one.
    """
    depth = z_bot + z0b_min
    wet = (z_bot > z_dry) & (depth > 0.0)
    rough = roughness > 0.0
    log = ops.log(1.0 + ops.select(wet, 0.5 * bed_layer_share * depth, 1.0)
                  / ops.select(rough, roughness, 1.0))
    return wet, ops.select(rough, RHO_WATER * (KAPPA / log) * (KAPPA / log), cd_rho), depth


def resuspend_sigma(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok, tau_c,
                    lift_rate, lift_height, cd_rho, roughness, bed_layer_share, z0b_min, z_dry,
                    w_sink, n_lifts, seed, real_id, pid, g, module_id):
    """:func:`resuspend` in a column of a sigma mesh: the drag is that of :func:`_sigma_drag`, and
    in a dry column no grain is lifted."""
    wet, drag, _depth = _sigma_drag(z_bot, cd_rho, roughness, bed_layer_share, z0b_min, z_dry)
    return resuspend(status0, reason0, z_top, z_bot, dt, u_bed, v_bed,
                     ops.select(wet, u_bed_ok, 0.0), v_bed_ok, tau_c, lift_rate, lift_height, drag,
                     w_sink, n_lifts, seed, real_id, pid, g, module_id)


def resuspend_waves_sigma(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok,
                          tau_c, lift_rate, lift_height, cd_rho, roughness, bed_layer_share,
                          z0b_min, z_dry, w_sink, n_lifts, hs, hs_ok, period, period_ok,
                          period_ratio, grain, n_no_waves, seed, real_id, pid, g, module_id):
    """:func:`resuspend_waves` in a column of a sigma mesh: the drag of the current is that of
    :func:`_sigma_drag`, the waves see the whole depth of the water, and in a dry column no grain
    is lifted."""
    wet, drag, depth = _sigma_drag(z_bot, cd_rho, roughness, bed_layer_share, z0b_min, z_dry)
    return _lift_in_waves(status0, reason0, z_top, z_bot, depth, dt, u_bed, v_bed,
                          ops.select(wet, u_bed_ok, 0.0), v_bed_ok, tau_c, lift_rate, lift_height,
                          drag, w_sink, n_lifts, hs, hs_ok, period, period_ok, period_ratio, grain,
                          n_no_waves, seed, real_id, pid, g, module_id)


def _layer_drag(bed_layer_dz, roughness):
    """The stress per squared speed of the lowest layer, ``rho (kappa / ln(1 + z_b/roughness))^2``
    at the height ``z_b`` of the middle of this layer, which is ``bed_layer_dz`` (m) thick (Soulsby
    1997)."""
    # outside every cell the thickness is 0, and so is the velocity
    log = ops.log(1.0 + 0.5 * ops.select(bed_layer_dz > 0.0, bed_layer_dz, 1.0) / roughness)
    return RHO_WATER * (KAPPA / log) * (KAPPA / log)


def resuspend_terrain(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok, tau_c,
                      lift_rate, lift_height, bed_layer_dz, roughness, w_sink, n_lifts, seed,
                      real_id, pid, g, module_id):
    """:func:`resuspend` in a cell whose lowest layer is ``bed_layer_dz`` thick over a bed of the
    ``roughness``: the drag is that of :func:`_layer_drag`."""
    return resuspend(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok, tau_c,
                     lift_rate, lift_height, _layer_drag(bed_layer_dz, roughness), w_sink, n_lifts,
                     seed, real_id, pid, g, module_id)


def resuspend_waves_terrain(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok,
                            tau_c, lift_rate, lift_height, bed_layer_dz, roughness, w_sink,
                            n_lifts, hs, hs_ok, period, period_ok, period_ratio, grain, n_no_waves,
                            seed, real_id, pid, g, module_id):
    """:func:`resuspend_waves` in a cell whose lowest layer is ``bed_layer_dz`` thick: the drag of
    the current is that of :func:`_layer_drag`, the depth of the water is ``z_bot``."""
    return _lift_in_waves(status0, reason0, z_top, z_bot, z_bot, dt, u_bed, v_bed, u_bed_ok,
                          v_bed_ok, tau_c, lift_rate, lift_height,
                          _layer_drag(bed_layer_dz, roughness), w_sink, n_lifts, hs, hs_ok, period,
                          period_ok, period_ratio, grain, n_no_waves, seed, real_id, pid, g,
                          module_id)


def _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset):
    """``(ok, delta, nu)`` at a particle: whether its sample is usable, its relative excess
    density and the viscosity of the water; an unusable sample is replaced by a finite water
    before the state is computed."""
    ok = seawater.ts_valid(temp, temp_ok, salt, salt_ok)
    t = ops.select(ok, temp - temp_offset, seawater.T_SAFE)
    s = ops.select(ok, salt, seawater.S_SAFE)
    rho_w, nu = seawater.state(t, s, z, teos10)
    return ok, seawater.excess_density(rho_p, rho_w), nu


def _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross):
    """``(w_sink, n_invalid, n_cross)``: ``w`` (0 without a usable sample) and the two counters,
    one more without a usable sample, one more where ``|w_sink|·dt`` exceeds ``layer_fraction``
    of the particle's layer."""
    w_sink = ops.select(ok, w, 0.0)
    crosses = ok & (ops.abs(w_sink) * dt > layer_fraction * layer_dz)
    return w_sink, n_invalid + ops.select(ok, 0, 1), n_cross + ops.select(crosses, 1, 0)


def settle_stokes(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, teos10,
                  temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Stokes' law."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    w = seawater.w_stokes(seawater.d_equi(a, b, c), delta, nu)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_stokes_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, teos10):
    """``w_sink`` in the run's one water: Stokes' law."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    return seawater.w_stokes(seawater.d_equi(a, b, c), delta, nu)


def settle_cheng1997(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, teos10,
                     temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Cheng (1997), natural sand."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    w = seawater.w_cheng1997(seawater.d_equi(a, b, c), delta, nu)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_cheng1997_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, teos10):
    """``w_sink`` in the run's one water: Cheng (1997), natural sand."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    return seawater.w_cheng1997(seawater.d_equi(a, b, c), delta, nu)


def settle_cheng2009(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, teos10,
                     temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Cheng (2009), smooth spheres."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    w = seawater.w_cheng2009(seawater.d_equi(a, b, c), delta, nu)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_cheng2009_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, teos10):
    """``w_sink`` in the run's one water: Cheng (2009), smooth spheres."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    return seawater.w_cheng2009(seawater.d_equi(a, b, c), delta, nu)


def settle_zhiyao2008(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, teos10,
                      temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Zhiyao et al. (2008), natural sediment."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    w = seawater.w_zhiyao2008(seawater.d_equi(a, b, c), delta, nu)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_zhiyao2008_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, teos10):
    """``w_sink`` in the run's one water: Zhiyao et al. (2008), natural sediment."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    return seawater.w_zhiyao2008(seawater.d_equi(a, b, c), delta, nu)


def settle_dietrich1982(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, powers,
                        teos10, temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Dietrich (1982), shape and roundness."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    d = seawater.d_equi(a, b, c)
    shape = seawater.csf(a, b, c)
    w = seawater.w_dietrich1982(d, delta, nu, shape, powers)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_dietrich1982_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, powers, teos10):
    """``w_sink`` in the run's one water: Dietrich (1982), shape and roundness."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    d = seawater.d_equi(a, b, c)
    shape = seawater.csf(a, b, c)
    return seawater.w_dietrich1982(d, delta, nu, shape, powers)


def settle_francalanci2021(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, teos10,
                           temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Francalanci et al. (2021), microplastic of any shape."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    w = seawater.w_francalanci2021(a, b, c, delta, nu)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_francalanci2021_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, teos10):
    """``w_sink`` in the run's one water: Francalanci et al. (2021), microplastic of any shape."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    return seawater.w_francalanci2021(a, b, c, delta, nu)


def settle_maggi2013(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p, l_p, delta_f,
                     gamma_f, teos10, temp_offset, layer_fraction, n_invalid, n_cross):
    """``w_sink`` and the two counters: Maggi (2013), fractal aggregates."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    w = seawater.w_maggi2013(seawater.d_equi(a, b, c), l_p, delta_f, gamma_f, delta, nu)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_maggi2013_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, l_p, delta_f, gamma_f,
                           teos10):
    """``w_sink`` in the run's one water: Maggi (2013), fractal aggregates."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    return seawater.w_maggi2013(seawater.d_equi(a, b, c), l_p, delta_f, gamma_f, delta, nu)


def settle_waldschlager2019_symmetric(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                                      rho_p, is_fibre, powers, teos10, temp_offset, layer_fraction,
                                      n_invalid, n_cross):
    """``w_sink`` and the two counters: Waldschlaeger and Schuettrumpf (2019), symmetric."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    d = seawater.d_equi(a, b, c)
    shape = seawater.csf(a, b, c)
    w = seawater.w_waldschlager2019_symmetric(d, c, delta, nu, shape, powers, is_fibre)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_waldschlager2019_symmetric_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, is_fibre,
                                            powers, teos10):
    """``w_sink`` in the run's one water: Waldschlaeger and Schuettrumpf (2019), symmetric."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    d = seawater.d_equi(a, b, c)
    shape = seawater.csf(a, b, c)
    return seawater.w_waldschlager2019_symmetric(d, c, delta, nu, shape, powers, is_fibre)


def settle_waldschlager2019_original(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c, rho_p,
                                     is_fibre, powers, teos10, temp_offset, layer_fraction,
                                     n_invalid, n_cross):
    """``w_sink`` and the two counters: Waldschlaeger and Schuettrumpf (2019), as published."""
    ok, delta, nu = _water(temp, temp_ok, salt, salt_ok, z, rho_p, teos10, temp_offset)
    d = seawater.d_equi(a, b, c)
    shape = seawater.csf(a, b, c)
    w = seawater.w_waldschlager2019_original(d, c, delta, nu, shape, powers, is_fibre)
    return _counted(ok, w, dt, layer_dz, layer_fraction, n_invalid, n_cross)


def settle_waldschlager2019_original_fixed(fixed_temp, fixed_salt, z, a, b, c, rho_p, is_fibre,
                                           powers, teos10):
    """``w_sink`` in the run's one water: Waldschlaeger and Schuettrumpf (2019), as published."""
    _ok, delta, nu = _water(fixed_temp, 1.0, fixed_salt, 1.0, z, rho_p, teos10, 0.0)
    d = seawater.d_equi(a, b, c)
    shape = seawater.csf(a, b, c)
    return seawater.w_waldschlager2019_original(d, c, delta, nu, shape, powers, is_fibre)


def _held_at_rest(status, w_before, before_invalid, before_cross, w_sink, n_invalid, n_cross):
    """The result of a sampled ``settle_<law>`` for a grain that may rest on the bed.

    At rest (``SETTLED``, 7) the two counters of a step in the water stay as they were, and
    without a usable sample the grain keeps the speed it had; in the water nothing changes.
    """
    at_rest = status == 7
    no_water = at_rest & (n_invalid > before_invalid)
    return (ops.select(no_water, w_before, w_sink), ops.select(at_rest, before_invalid, n_invalid),
            ops.select(at_rest, before_cross, n_cross))


def settle_stokes_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                      rho_p, teos10, temp_offset, layer_fraction, n_invalid, n_cross):
    """As :func:`settle_stokes`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_stokes(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                                           rho_p, teos10, temp_offset, layer_fraction, n_invalid,
                                           n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_cheng1997_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                         rho_p, teos10, temp_offset, layer_fraction, n_invalid, n_cross):
    """As :func:`settle_cheng1997`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_cheng1997(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b,
                                              c, rho_p, teos10, temp_offset, layer_fraction,
                                              n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_cheng2009_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                         rho_p, teos10, temp_offset, layer_fraction, n_invalid, n_cross):
    """As :func:`settle_cheng2009`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_cheng2009(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b,
                                              c, rho_p, teos10, temp_offset, layer_fraction,
                                              n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_zhiyao2008_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                          rho_p, teos10, temp_offset, layer_fraction, n_invalid, n_cross):
    """As :func:`settle_zhiyao2008`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_zhiyao2008(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b,
                                               c, rho_p, teos10, temp_offset, layer_fraction,
                                               n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_dietrich1982_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b,
                            c, rho_p, powers, teos10, temp_offset, layer_fraction, n_invalid,
                            n_cross):
    """As :func:`settle_dietrich1982`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_dietrich1982(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a,
                                                 b, c, rho_p, powers, teos10, temp_offset,
                                                 layer_fraction, n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_francalanci2021_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a,
                               b, c, rho_p, teos10, temp_offset, layer_fraction, n_invalid,
                               n_cross):
    """As :func:`settle_francalanci2021`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_francalanci2021(temp, temp_ok, salt, salt_ok, z, dt, layer_dz,
                                                    a, b, c, rho_p, teos10, temp_offset,
                                                    layer_fraction, n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_maggi2013_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b, c,
                         rho_p, l_p, delta_f, gamma_f, teos10, temp_offset, layer_fraction,
                         n_invalid, n_cross):
    """As :func:`settle_maggi2013`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_maggi2013(temp, temp_ok, salt, salt_ok, z, dt, layer_dz, a, b,
                                              c, rho_p, l_p, delta_f, gamma_f, teos10, temp_offset,
                                              layer_fraction, n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_waldschlager2019_symmetric_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt,
                                          layer_dz, a, b, c, rho_p, is_fibre, powers, teos10,
                                          temp_offset, layer_fraction, n_invalid, n_cross):
    """As :func:`settle_waldschlager2019_symmetric`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_waldschlager2019_symmetric(temp, temp_ok, salt, salt_ok, z, dt,
                                                               layer_dz, a, b, c, rho_p, is_fibre,
                                                               powers, teos10, temp_offset,
                                                               layer_fraction, n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


def settle_waldschlager2019_original_bed(status, w_before, temp, temp_ok, salt, salt_ok, z, dt,
                                         layer_dz, a, b, c, rho_p, is_fibre, powers, teos10,
                                         temp_offset, layer_fraction, n_invalid, n_cross):
    """As :func:`settle_waldschlager2019_original`; at rest as :func:`_held_at_rest`."""
    w_sink, invalid, cross = settle_waldschlager2019_original(temp, temp_ok, salt, salt_ok, z, dt,
                                                              layer_dz, a, b, c, rho_p, is_fibre,
                                                              powers, teos10, temp_offset,
                                                              layer_fraction, n_invalid, n_cross)
    return _held_at_rest(status, w_before, n_invalid, n_cross, w_sink, invalid, cross)


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (init_w_constant, init_w_column, init_w_uniform, init_w_normal,
                    init_w_lognormal, w_term, reentrain, resuspend, resuspend_waves,
                    resuspend_sigma, resuspend_waves_sigma,
                    resuspend_terrain, resuspend_waves_terrain,
                    settle_stokes, settle_stokes_fixed,
                    settle_cheng1997, settle_cheng1997_fixed,
                    settle_cheng2009, settle_cheng2009_fixed,
                    settle_zhiyao2008, settle_zhiyao2008_fixed,
                    settle_dietrich1982, settle_dietrich1982_fixed,
                    settle_francalanci2021, settle_francalanci2021_fixed,
                    settle_maggi2013, settle_maggi2013_fixed,
                    settle_waldschlager2019_symmetric, settle_waldschlager2019_symmetric_fixed,
                    settle_waldschlager2019_original, settle_waldschlager2019_original_fixed,
                    settle_stokes_bed, settle_cheng1997_bed, settle_cheng2009_bed,
                    settle_zhiyao2008_bed, settle_dietrich1982_bed, settle_francalanci2021_bed,
                    settle_maggi2013_bed, settle_waldschlager2019_symmetric_bed,
                    settle_waldschlager2019_original_bed)


# ---------------------------------------------------------------------------
# The critical stress of clean sediment
# ---------------------------------------------------------------------------

def critical_stress_soulsby_whitehouse1997(diameter, density, rho_water=RHO_WATER, nu=NU_WATER):
    """The bed stress (N m-2) at which grains of clean silt or sand begin to move.

    ``tau = theta (density - rho_water) g d`` with the threshold curve of
    Soulsby and Whitehouse (1997), ``theta = 0.30/(1 + 1.2 D) + 0.055 (1 -
    exp(-0.020 D))``, ``D = d (g (density/rho_water - 1)/nu^2)^(1/3)``.  Mud
    that sticks together resists more.

    Parameters
    ----------
    diameter : float or ndarray
        The diameter ``d`` of the grain, m.
    density : float or ndarray
        The density of the grain, kg m-3.
    rho_water : float
        The density of the water, kg m-3.
    nu : float
        The kinematic viscosity of the water, m2 s-1 (default: sea water at 10 degC).

    Returns
    -------
    float or ndarray
        A value for ``resuspend.critical_stress`` or for its seed column.

    References
    ----------
    Soulsby, R. L. and Whitehouse, R. J. S. (1997). Threshold of sediment motion in coastal
    environments. Proc. Pacific Coasts and Ports '97, Christchurch, 149-154.
    """
    d, rho_s = np.asarray(diameter, dtype=np.float64), np.asarray(density, dtype=np.float64)
    if not np.all(d > 0.0):
        raise ValueError("diameter: every value must be above 0; valid: diameters in m > 0")
    if not np.all(rho_s > rho_water):
        raise ValueError(f"density: every value must be above that of the water ({rho_water:g}); "
                         "valid: densities in kg m-3 above rho_water")
    size = d * np.cbrt(seawater.G * (rho_s / rho_water - 1.0) / nu ** 2)
    theta = 0.30 / (1.0 + 1.2 * size) + 0.055 * (1.0 - np.exp(-0.020 * size))
    return theta * (rho_s - rho_water) * seawater.G * d


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

#: each source and its parameters, in the order of the attribute buoyancy_w_sink_params
SOURCES: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "constant": ("value",),
    "seed_column": ("column",),
    "uniform": ("low", "high"),
    "normal": ("mean", "sd"),
    "lognormal": ("median", "sigma_ln"),
})
#: the sources that draw (stream init_draw = 0)
DRAWING_SOURCES = ("uniform", "normal", "lognormal")
SURFACE_OUTCOMES = ("clamp_alive", "to_surfaced")
BED_OUTCOMES = ("clamp_alive", "to_settled", "to_retired")
#: the top-level keys of the section
KEYS = ("w_sink", "surface_outcome", "bed_outcome", "guard", "seed", "reentrain", "law",
        "temp_var", "salt_var", "fixed_water", "particle", "resuspend")
#: c_w when guard.layer_fraction is not set
DEFAULT_LAYER_FRACTION = 0.5
#: the speed above which preflight warns, m/s
FAST_W_SINK = 0.1
_SEED_COLUMN_MIN = 7
_SEED_LIMIT = 2 ** 64
_INIT = {"constant": init_w_constant, "seed_column": init_w_column,
         "uniform": init_w_uniform, "normal": init_w_normal, "lognormal": init_w_lognormal}
_DRAW_INPUTS = ("seed", "real_id", "pid", "release_g", "module_id")
#: the inputs and the outputs of the re-entrainment kernel
_REENTRAIN_INPUTS = ("status0", "reason0", "z_top", "z_bot", "dt", "const.tau", "const.d1",
                     "const.d2", "seed", "real_id", "pid", "g", "module_id")
_REENTRAIN_OUTPUTS = ("status", "reason", "z")
#: the one status proposal of re-entrainment and of a lift off the bed: (ALIVE, NONE)
_RETURN_PROPOSALS = ((1, 0),)
_TAU_VALID = "valid: a finite number of seconds > 0"
_DEPTH_VALID = "valid: [d1, d2] in m with 0 <= d1 < d2"
_POSITIVE = "a finite number > 0"
_STRESS_VALID = ("a finite number > 0 (N m-2), or a mapping with source: seed_column and its "
                 "column")
#: C_d when resuspend.drag_coefficient is not set
DEFAULT_DRAG_COEFFICIENT = 0.0025
#: the height above the bed, m, up to which a logarithmic profile of the current is trusted
_LOG_LAYER = 5.0
#: a roughness length above this, m, is taken for one in mm: five times that of rippled sand
#: (6 mm; Whitehouse and Chesher 1994, table 1)
_ROUGH_MAX = 0.03
#: vertical mixing that carries a grain less than this height, m, against its settling speed is as
#: good as none
_MIXED_HEIGHT = 0.1
#: the properties of ``resuspend``: a depth below every bed, at which the velocity is that of the
#: lowest wet layer; the critical stress of a seed column; the number of lifts
_BED_PROBE, _CRITICAL_STRESS, _N_LIFTS = ("buoyancy_bed_probe", "buoyancy_critical_stress",
                                          "buoyancy_n_lifts")
#: those of ``resuspend.waves``: the grain diameter of a seed column; the steps without a wave
_GRAIN_DIAMETER, _N_NO_WAVES = "buoyancy_grain_diameter", "buoyancy_n_no_waves"
#: the period roles of ``resuspend.waves`` and the ratio of each period to the zero-crossing one
PERIOD_RATIOS: Mapping[str, float] = MappingProxyType({"tm02": 1.0, "tp": PEAK_TO_ZERO_CROSSING})
_WAVE_KEYS = ("stream", "period_kind", "grain_diameter")
_DIAMETER_VALID = "a finite number > 0 (m), or a mapping with source: seed_column and its column"
_BELOW_EVERY_BED = 1.0e5
#: the records of the velocity or the waves further apart than this hardly hold the peaks of the
#: stress, s
_STRESS_WARN_INTERVAL_S = 10800.0

_AXES = ("a", "b", "c")
#: the parameters each settling law reads, in the order of its kernels' arguments
LAW_PARAMETERS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "stokes": _AXES + ("rho_p",),
    "cheng1997": _AXES + ("rho_p",),
    "cheng2009": _AXES + ("rho_p",),
    "zhiyao2008": _AXES + ("rho_p",),
    "dietrich1982": _AXES + ("rho_p", "powers"),
    "francalanci2021": _AXES + ("rho_p",),
    "maggi2013": _AXES + ("rho_p", "l_p", "delta_f", "gamma_f"),
    "waldschlager2019_symmetric": _AXES + ("rho_p", "is_fibre", "powers"),
    "waldschlager2019_original": _AXES + ("rho_p", "is_fibre", "powers"),
})
#: the settling laws of the key ``law``
LAWS = tuple(LAW_PARAMETERS)
#: the kernel of each law with sampled water, with ``fixed_water``, and with sampled water where
#: the grains at rest may be lifted (``resuspend``)
_SETTLE: Mapping[str, Tuple[Callable, Callable, Callable]] = MappingProxyType({
    "stokes": (settle_stokes, settle_stokes_fixed, settle_stokes_bed),
    "cheng1997": (settle_cheng1997, settle_cheng1997_fixed, settle_cheng1997_bed),
    "cheng2009": (settle_cheng2009, settle_cheng2009_fixed, settle_cheng2009_bed),
    "zhiyao2008": (settle_zhiyao2008, settle_zhiyao2008_fixed, settle_zhiyao2008_bed),
    "dietrich1982": (settle_dietrich1982, settle_dietrich1982_fixed, settle_dietrich1982_bed),
    "francalanci2021": (settle_francalanci2021, settle_francalanci2021_fixed,
                        settle_francalanci2021_bed),
    "maggi2013": (settle_maggi2013, settle_maggi2013_fixed, settle_maggi2013_bed),
    "waldschlager2019_symmetric": (settle_waldschlager2019_symmetric,
                                   settle_waldschlager2019_symmetric_fixed,
                                   settle_waldschlager2019_symmetric_bed),
    "waldschlager2019_original": (settle_waldschlager2019_original,
                                  settle_waldschlager2019_original_fixed,
                                  settle_waldschlager2019_original_bed),
})
_WALDSCHLAGER = "waldschlager2019_"
#: the sources of a particle parameter
PARTICLE_SOURCES = ("constant", "seed_column")
_PARAMETER_UNITS = {"a": "m", "b": "m", "c": "m", "l_p": "m", "rho_p": "kg m-3"}
_N_INVALID, _N_CROSS = "buoyancy_invalid_ts_steps", "buoyancy_layer_cross_steps"
#: the inputs of the settling kernels before and after the parameters of the law
_WATER_INPUTS = ("field.temp", "field_ok.temp", "field.salt", "field_ok.salt", "z", "dt",
                 "layer_dz")
_COUNT_INPUTS = ("const.teos10", "const.temp_offset", "const.layer_fraction", _N_INVALID, _N_CROSS)
_FIXED_WATER_INPUTS = ("const.fixed_temp", "const.fixed_salt", "z")
#: the roundness of a fibre without ``powers``: a finite number no law uses
_FIBRE_POWERS = 6.0
#: the shape factor below which Francalanci et al. (2021, p. 6) overpredict
_FRANCALANCI_CSF = 0.068
#: the round-off allowed to the equivalent diameter in a release check: ``cbrt(d*d*d)`` is below
#: ``d`` by one unit in the last place for about half of all ``d``
_ROUND_OFF = 1e-12


def _csf(a, b, c):
    return c / np.sqrt(a * b)


def _fractal_ok(a, b, c, l_p, delta_f, gamma_f):
    dimension = delta_f * (np.cbrt(a * b * c) / l_p) ** gamma_f
    return (dimension >= 1.0 - _ROUND_OFF) & (dimension <= 3.0 * (1.0 + _ROUND_OFF))


@dataclass(frozen=True)
class _Rule:
    """One release check: its text, the parameters it reads and the test on their values."""
    text: str
    params: Tuple[str, ...]
    holds: Callable[..., np.ndarray]


_FIBRE_RULES = (
    _Rule("is_fibre = 0 or 1", ("is_fibre",), lambda f: (f == 0.0) | (f == 1.0)),
    _Rule("0 < powers <= 6 where is_fibre = 0", ("is_fibre", "powers"),
          lambda f, p: (f == 1.0) | ((p > 0.0) & (p <= 6.0))),
)
_RULES = (
    _Rule("a >= b >= c > 0", _AXES, lambda a, b, c: (a >= b) & (b >= c) & (c > 0.0)),
    _Rule("rho_p > 0", ("rho_p",), lambda r: r > 0.0),
)
#: the release checks a law adds to those of every law, in their order
_LAW_RULES: Mapping[str, Tuple[_Rule, ...]] = MappingProxyType({
    "dietrich1982": (
        _Rule("c/sqrt(a*b) > 0.2", _AXES, lambda a, b, c: _csf(a, b, c) > 0.2),
        _Rule("0 <= powers <= 6", ("powers",), lambda p: (p >= 0.0) & (p <= 6.0))),
    "maggi2013": (
        _Rule("0 < l_p <= (a*b*c)^(1/3)", _AXES + ("l_p",),
              lambda a, b, c, l_p: (l_p > 0.0) & (l_p <= np.cbrt(a * b * c) * (1.0 + _ROUND_OFF))),
        _Rule("1 <= delta_f <= 3", ("delta_f",), lambda d: (d >= 1.0) & (d <= 3.0)),
        _Rule("-0.2 <= gamma_f <= 0", ("gamma_f",), lambda g: (g >= -0.2) & (g <= 0.0)),
        _Rule("1 <= delta_f*((a*b*c)^(1/3)/l_p)^gamma_f <= 3",
              _AXES + ("l_p", "delta_f", "gamma_f"), _fractal_ok)),
    "waldschlager2019_symmetric": _FIBRE_RULES,
    "waldschlager2019_original": _FIBRE_RULES,
})


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value) -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) as a float."""
    if _is_bool(value):
        raise ValueError(f"{key}: {bool(value)!r}; valid: a finite number")
    if not isinstance(value, numbers.Real):
        raise ValueError(f"{key}: {value!r}; valid: a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key}: {value!r}; valid: a finite number")
    return value


def _integer(key: str, value, valid: str) -> int:
    if _is_bool(value):
        raise ValueError(f"{key}: {bool(value)!r}; valid: {valid}")
    if not isinstance(value, numbers.Integral):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return int(value)


def _mapping(key: str, value, valid: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _unknown(where: str, raw: Mapping, valid) -> None:
    unknown = sorted(str(k) for k in raw if k not in valid)
    if unknown:
        raise ValueError(f"{where}unknown key{'s' if len(unknown) > 1 else ''} "
                         f"{', '.join(unknown)}; valid: {', '.join(valid)}")


def _parse_source(key: str, raw, sources) -> Tuple[str, Dict[str, Any]]:
    """The source of the setting ``key`` (one of ``sources``) and its parameters."""
    valid_sources = ", ".join(sources)
    raw = _mapping(key, raw, f"a mapping with source ({valid_sources}) and its parameters")
    if "source" not in raw:
        raise ValueError(f"{key}.source is required; valid: {valid_sources}")
    source = raw["source"]
    if source == "per_group":
        raise ValueError(f"{key}.source: per_group: KELP has no release groups; valid: "
                         "seed_column (one value per seed row), or " + valid_sources)
    if not isinstance(source, str) or source not in sources:
        raise ValueError(f"{key}.source: {source!r}; valid: {valid_sources}")
    names = SOURCES[source]
    _unknown(f"{key} ({source}): ", raw, ("source",) + names)
    params: Dict[str, Any] = {}
    for name in names:
        where = f"{key}.{name}"
        if name not in raw:
            raise ValueError(f"{where} is required with source {source}; valid: "
                             f"{', '.join(names)}")
        if name == "column":
            column = _integer(where, raw[name], f"an integer >= {_SEED_COLUMN_MIN} (columns 1-6 "
                              "are the seed file's own)")
            if column < _SEED_COLUMN_MIN:
                raise ValueError(f"{where}: {column}; valid: an integer >= {_SEED_COLUMN_MIN} "
                                 "(columns 1-6 are the seed file's own)")
            params[name] = column
        else:
            params[name] = _real(where, raw[name])
    return source, params


def _parse_w_sink(raw) -> Tuple[str, Dict[str, Any]]:
    source, params = _parse_source("w_sink", raw, SOURCES)
    if source == "uniform" and params["high"] < params["low"]:
        raise ValueError(f"w_sink.high: {params['high']!r} is below w_sink.low "
                         f"{params['low']!r}; valid: high >= low")
    for name in ("sd", "sigma_ln"):
        if name in params and params[name] < 0.0:
            raise ValueError(f"w_sink.{name}: {params[name]!r}; valid: a finite number >= 0")
    return source, params


def _outcome(raw, key: str, valid) -> str:
    if key not in raw:
        raise ValueError(f"{key} is required; valid: {', '.join(valid)}")
    value = raw[key]
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"{key}: {value!r}; valid: {', '.join(valid)}")
    return value


def _parse_guard(raw) -> float:
    if raw is None:
        return DEFAULT_LAYER_FRACTION
    raw = _mapping("guard", raw, "a mapping with layer_fraction")
    _unknown("guard: ", raw, ("layer_fraction",))
    if "layer_fraction" not in raw:
        return DEFAULT_LAYER_FRACTION
    value = _real("guard.layer_fraction", raw["layer_fraction"])
    if not 0.0 < value <= 1.0:
        raise ValueError(f"guard.layer_fraction: {value!r}; valid: a number in (0, 1]")
    return value


def _parse_reentrain(raw) -> Optional[Tuple[float, float, float]]:
    """``(tau, d1, d2)``, or None when the key is null (off)."""
    if raw is None:
        return None
    raw = _mapping("reentrain", raw, "a mapping with tau and depth")
    _unknown("reentrain: ", raw, ("tau", "depth"))
    if "tau" not in raw:
        raise ValueError(f"reentrain.tau is required; {_TAU_VALID}")
    if "depth" not in raw:
        raise ValueError(f"reentrain.depth is required; {_DEPTH_VALID}")
    tau = raw["tau"]
    if _is_bool(tau) or not isinstance(tau, numbers.Real):
        raise ValueError(f"reentrain.tau: {tau!r}; {_TAU_VALID}")
    tau = float(tau)
    if not (math.isfinite(tau) and tau > 0.0):
        raise ValueError(f"reentrain.tau: {tau!r}; {_TAU_VALID}")
    depth = raw["depth"]
    if not isinstance(depth, (list, tuple)) or len(depth) != 2:
        raise ValueError(f"reentrain.depth: {depth!r}; {_DEPTH_VALID}")
    d1, d2 = (_real(f"reentrain.depth[{i}]", v) for i, v in enumerate(depth))
    if not 0.0 <= d1 < d2:
        raise ValueError(f"reentrain.depth: [{d1!r}, {d2!r}]; {_DEPTH_VALID}")
    return tau, d1, d2


@dataclass(frozen=True)
class BedWaves:
    """The settings of ``resuspend.waves``: the stream, the role of its period and the diameter of
    the grains of the bed (m) or the seed column that holds it."""
    stream: str
    period_kind: str
    grain_diameter: Optional[float]
    column: Optional[int]


@dataclass(frozen=True)
class Resuspension:
    """The settings of ``resuspend``: the critical stress (N m-2) or the seed column that holds
    it, the rate (s-1) at twice that stress, the height (m), the drag coefficient (None: not
    given), the waves (None: the current alone) and the roughness length of the bed (m, where the
    layers follow the bottom, None: a drag coefficient)."""
    critical_stress: Optional[float]
    column: Optional[int]
    rate: float
    height: float
    drag_coefficient: Optional[float]
    waves: Optional[BedWaves] = None
    roughness: Optional[float] = None

    @property
    def drag(self) -> float:
        """The drag coefficient, the default where none is given."""
        return (DEFAULT_DRAG_COEFFICIENT if self.drag_coefficient is None
                else self.drag_coefficient)

    @property
    def cd_rho(self) -> float:
        """The stress on the bed per squared speed, kg m-3."""
        return RHO_WATER * self.drag


def _positive(key: str, value, valid: str = _POSITIVE) -> float:
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _positive_or_column(key: str, raw, valid: str) -> Tuple[Optional[float], Optional[int]]:
    """``(value, None)`` of a number > 0, ``(None, column)`` of a seed column."""
    if isinstance(raw, Mapping):
        return None, _parse_source(key, raw, ("seed_column",))[1]["column"]
    return _positive(key, raw, valid), None


def _parse_waves(raw) -> Optional[BedWaves]:
    """The settings of ``resuspend.waves``, or None when the key is null (off)."""
    if raw is None:
        return None
    raw = _mapping("resuspend.waves", raw, "a mapping with stream, grain_diameter and, if wanted, "
                   "period_kind")
    _unknown("resuspend.waves: ", raw, _WAVE_KEYS)
    kind = raw.get("period_kind", "tm02")
    if not isinstance(kind, str) or kind not in PERIOD_RATIOS:
        raise ValueError(f"resuspend.waves.period_kind: {kind!r}; valid: "
                         f"{', '.join(PERIOD_RATIOS)}")
    valid = f"the name of a data.aux_streams entry with the roles hs and {kind}"
    if "stream" not in raw:
        raise ValueError(f"resuspend.waves.stream is required; valid: {valid}")
    if not isinstance(raw["stream"], str) or not raw["stream"]:
        raise ValueError(f"resuspend.waves.stream: {raw['stream']!r}; valid: {valid}")
    if "grain_diameter" not in raw:
        raise ValueError(f"resuspend.waves.grain_diameter is required; valid: {_DIAMETER_VALID}")
    return BedWaves(raw["stream"], kind, *_positive_or_column(
        "resuspend.waves.grain_diameter", raw["grain_diameter"], _DIAMETER_VALID))


def _parse_resuspend(raw) -> Optional[Resuspension]:
    """The settings of ``resuspend``, or None when the key is null (off)."""
    if raw is None:
        return None
    raw = _mapping("resuspend", raw, "a mapping with critical_stress, rate, height and, if "
                   "wanted, drag_coefficient (or roughness) and waves")
    _unknown("resuspend: ", raw, ("critical_stress", "rate", "height", "drag_coefficient",
                                  "roughness", "waves"))
    for key, valid in (("critical_stress", _STRESS_VALID), ("rate", _POSITIVE),
                       ("height", _POSITIVE)):
        if key not in raw:
            raise ValueError(f"resuspend.{key} is required; valid: {valid}")
    stress, column = _positive_or_column("resuspend.critical_stress", raw["critical_stress"],
                                         _STRESS_VALID)
    drag, roughness = (None if key not in raw else _positive(f"resuspend.{key}", raw[key])
                       for key in ("drag_coefficient", "roughness"))
    if drag is not None and roughness is not None:
        raise ValueError("resuspend: drag_coefficient and roughness are two ways to get the stress "
                         "of the current on the bed; valid: one of the two")
    return Resuspension(stress, column, _positive("resuspend.rate", raw["rate"]),
                        _positive("resuspend.height", raw["height"]),
                        drag, _parse_waves(raw.get("waves")), roughness)


def _parse_seed(value) -> Optional[int]:
    if value is None:
        return None
    seed = _integer("seed", value, "an integer in [0, 2**64)")
    if not 0 <= seed < _SEED_LIMIT:
        raise ValueError(f"seed: {seed}; valid: an integer in [0, 2**64)")
    return seed


@dataclass(frozen=True)
class SettlingLaw:
    """The settings of a settling law: the law, the source and the values of each parameter of
    the particle, and its water, the run's own fields or one ``(temp degC, salt)``."""
    law: str
    particle: Mapping[str, Tuple[str, Mapping[str, Any]]]
    temp_var: Optional[str] = None
    salt_var: Optional[str] = None
    fixed_water: Optional[Tuple[float, float]] = None

    def columns(self) -> Tuple[Tuple[str, int], ...]:
        """``(parameter, seed column)`` of each parameter read from the seed file."""
        return tuple((p, int(params["column"])) for p, (source, params) in self.particle.items()
                     if source == "seed_column")

    def constants(self) -> Dict[str, float]:
        """The constant parameters, with the unused roundness of a fibre without ``powers``."""
        out = {p: float(params["value"]) for p, (source, params) in self.particle.items()
               if source == "constant"}
        if "powers" in LAW_PARAMETERS[self.law] and "powers" not in self.particle:
            out["powers"] = _FIBRE_POWERS
        return out

    def described(self, separator: str, units: bool) -> str:
        """The source of every parameter in the law's order, e.g. ``a constant 0.002 m, c seed
        column 7 m``."""
        out = []
        for p, (source, params) in self.particle.items():
            text = (f"constant {params['value']!r}" if source == "constant"
                    else f"seed column {params['column']}")
            unit = _PARAMETER_UNITS.get(p) if units else None
            out.append(f"{p}{separator}{text}" + (f" {unit}" if unit else ""))
        return ", ".join(out)


def _parse_particle(law: str, raw) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    params = LAW_PARAMETERS[law]
    raw = _mapping("particle", raw, f"a mapping with {', '.join(params)}")
    _unknown(f"particle ({law}): ", raw, params)
    out: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for p in params:
        if p in raw:
            out[p] = _parse_source(f"particle.{p}", raw[p], PARTICLE_SOURCES)
        elif not (p == "powers" and out.get("is_fibre") == ("constant", {"value": 1.0})):
            raise ValueError(f"particle.{p} is required with law {law}; valid: "
                             f"{', '.join(params)}")
    return out


def _parse_fixed_water(raw) -> Tuple[float, float]:
    raw = _mapping("fixed_water", raw, "a mapping with temp and salt")
    _unknown("fixed_water: ", raw, ("temp", "salt"))
    for key in ("temp", "salt"):
        if key not in raw:
            raise ValueError(f"fixed_water.{key} is required; valid: temp, salt")
    temp, salt = _real("fixed_water.temp", raw["temp"]), raw["salt"]
    if (_is_bool(salt) or not isinstance(salt, numbers.Real)
            or not (math.isfinite(salt) and salt >= 0.0)):
        raise ValueError(f"fixed_water.salt: {salt!r}; valid: a finite number >= 0")
    return temp, float(salt)


def _parse_law(raw: Mapping[str, Any]) -> Optional[SettlingLaw]:
    """The settling law of the section, or None without ``law``."""
    law = raw.get("law")
    given = [k for k in ("temp_var", "salt_var", "fixed_water", "particle")
             if raw.get(k) is not None]
    if law is None:
        if given:
            raise ValueError(f"{given[0]}: needs a settling law; valid: law with one of "
                             f"{', '.join(LAWS)}, or leave {given[0]} out")
        return None
    if raw.get("w_sink") is not None:
        raise ValueError("w_sink and law are two ways to set the settling velocity; valid: w_sink "
                         "(a value per particle) or law (from the particle and the water)")
    if raw.get("reentrain") is not None:
        raise ValueError("reentrain: not available with law (no re-entry from the surface for a "
                         "settling law); valid: leave reentrain out, or w_sink")
    if not isinstance(law, str) or law not in LAW_PARAMETERS:
        raise ValueError(f"law: {law!r}; valid: {', '.join(LAWS)}")
    fields = [k for k in ("temp_var", "salt_var") if k in given]
    if len(fields) != (0 if "fixed_water" in given else 2):
        raise ValueError("give temp_var and salt_var (the run's temperature and salinity), or "
                         "fixed_water; valid: one of the two")
    for key in fields:
        if not isinstance(raw[key], str) or not raw[key]:
            raise ValueError(f"{key}: {raw[key]!r}; valid: the name of a variable of the run's "
                             "output")
    fixed = None if fields else _parse_fixed_water(raw["fixed_water"])
    return SettlingLaw(law, _parse_particle(law, raw.get("particle")),
                       temp_var=raw["temp_var"] if fields else None,
                       salt_var=raw["salt_var"] if fields else None, fixed_water=fixed)


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class _RestWatch:
    """How many of the lifts of one leg took a grain that had settled in the step before.

    A grain is not lifted in the step in which it settles.  With a chance ``q`` to be lifted in a
    step at rest, that step at rest too many takes the share ``q / 2`` of its time in the water
    when a flight is shorter than a step, and less when it is longer.  The first step at rest is
    where the share ``q`` of the lifts happens, so this share is counted.  In memory only.
    """

    def __init__(self, dt: float) -> None:
        self.dt = abs(float(dt))
        self.lifts = self.early = 0
        self._status = self._count = None

    def update(self, arrays: Mapping[str, np.ndarray]) -> None:
        status, count = np.array(arrays["status0"]), np.array(arrays[_N_LIFTS])
        if self._status is not None:             # a grain at rest at the first step came earlier
            lifted = count != self._count
            self.lifts += int(np.count_nonzero(lifted))
            self.early += int(np.count_nonzero(lifted & (self._status != 7)))
        self._status, self._count = status, count

    def summary(self) -> Optional[str]:
        """The line with the share; warns above :data:`EARLY_LIFTS_MAX`.  None without lifts."""
        if not self.lifts:
            return None
        share = self.early / self.lifts
        if share > EARLY_LIFTS_MAX:
            warnings.warn(
                f"modules.buoyancy: grains rest on the bed for only a few steps before they are "
                f"lifted again ({share:.0%} of the lifts came in the first step at rest): their time "
                f"in the water comes out too short, by up to about {0.5 * share:.0%}; valid: a "
                f"smaller numerics.dt (now {self.dt:g} s), and compare with half the step",
                UserWarning, stacklevel=2)
        return (f"buoyancy: {share:.0%} of the lifts took a grain in its first step at rest "
                "(this job)")


class Buoyancy:
    """Settling or rising particles: a per-particle ``w_sink`` (m/s, positive down), set at release
    or computed every step by a settling law, and the outcomes at the sea surface and the bed (the
    module docstring has the settings)."""
    name = "buoyancy"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, source: Optional[str], params: Mapping[str, Any], surface_outcome: str,
                 bed_outcome: str, layer_fraction: float, seed: Optional[int],
                 reentrain: Optional[Tuple[float, float, float]] = None,
                 settling: Optional[SettlingLaw] = None,
                 resuspend: Optional[Resuspension] = None) -> None:
        self.source = source
        self.params = dict(params)
        self.surface_outcome = surface_outcome
        self.bed_outcome = bed_outcome
        self.layer_fraction = float(layer_fraction)
        self.seed = seed
        #: ``(tau, d1, d2)`` of re-entrainment, or None (off)
        self.reentrain = reentrain
        #: the settling law, or None: ``w_sink`` from ``source`` at release
        self.settling = settling
        #: the settings of the lift off the bed, or None (off)
        self.resuspend = resuspend
        self._dz_min = math.nan
        #: the run is on a sigma mesh (:meth:`for_run`)
        self._sigma = False
        #: the layers of its cells follow the bottom (:meth:`for_run`)
        self._terrain = False

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Buoyancy":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        if "dt_vert" in raw:
            raise ValueError("dt_vert: the sub-step of the vertical diffusion kick is a core "
                             "setting; valid: the core key numerics.diffusion.az_dt_sub_max")
        _unknown("", raw, KEYS)
        settling = _parse_law(raw)
        source, params = (None, {}) if settling else _parse_w_sink(raw.get("w_sink"))
        surface = _outcome(raw, "surface_outcome", SURFACE_OUTCOMES)
        bed = _outcome(raw, "bed_outcome", BED_OUTCOMES)
        entrain = _parse_reentrain(raw.get("reentrain"))
        if entrain is not None and surface != "to_surfaced":
            raise ValueError("reentrain: needs surface_outcome: to_surfaced; valid: "
                             "surface_outcome: to_surfaced, or leave reentrain out")
        lift = _parse_resuspend(raw.get("resuspend"))
        if lift is not None and bed != "to_settled":
            raise ValueError("resuspend: needs bed_outcome: to_settled; valid: bed_outcome: "
                             "to_settled, or leave resuspend out")
        return cls(source, params, surface, bed, _parse_guard(raw.get("guard")),
                   _parse_seed(raw.get("seed")), entrain, settling, lift)

    def for_run(self, shape: RunShape) -> "Buoyancy":
        """The module of a run of this shape; refuses the way to the stress of ``resuspend`` that
        the mesh does not have."""
        lift, sigma = self.resuspend, shape.vertical == "sigma"
        terrain = shape.vertical == "terrain"
        if lift is not None and shape.vertical == "z_level" and lift.roughness is not None:
            raise ValueError("resuspend.roughness: the stress from the roughness of the bed runs "
                             "only on sigma meshes and on layers that follow the bottom in this "
                             "version; valid: resuspend.drag_coefficient")
        if (lift is not None and (sigma or terrain) and lift.roughness is None
                and lift.drag_coefficient is None):
            where = "a sigma mesh" if sigma else "layers that follow the bottom"
            raise ValueError(f"resuspend: on {where} the lowest layer is thick or thin with "
                             "the depth of the water, so no drag coefficient is assumed; valid: "
                             "resuspend.roughness (m), or resuspend.drag_coefficient")
        if not (sigma or terrain):
            return self
        out = copy.copy(self)
        out._sigma, out._terrain = sigma, terrain
        return out

    def canonical_config(self) -> Dict[str, Any]:
        law = self.settling
        if law is None:
            out: Dict[str, Any] = {"w_sink": {"source": self.source, **self.params}}
        else:
            out = {"law": law.law, "particle": {p: {"source": source, **params}
                                                for p, (source, params) in law.particle.items()}}
            if law.fixed_water is None:
                out.update(temp_var=law.temp_var, salt_var=law.salt_var)
            else:
                out["fixed_water"] = dict(zip(("temp", "salt"), law.fixed_water))
        out.update({
            "surface_outcome": self.surface_outcome,
            "bed_outcome": self.bed_outcome,
            "guard": {"layer_fraction": self.layer_fraction},
        })
        if self.seed is not None:
            out["seed"] = self.seed
        if self.reentrain is not None:
            tau, d1, d2 = self.reentrain
            out["reentrain"] = {"tau": tau, "depth": [d1, d2]}
        lift = self.resuspend
        if lift is not None:
            out["resuspend"] = {
                "critical_stress": (lift.critical_stress if lift.column is None
                                    else {"source": "seed_column", "column": lift.column}),
                "rate": lift.rate, "height": lift.height,
                **({"drag_coefficient": lift.drag} if lift.roughness is None
                   else {"roughness": lift.roughness})}
            if lift.waves is not None:
                waves = lift.waves
                out["resuspend"]["waves"] = {
                    "stream": waves.stream, "period_kind": waves.period_kind,
                    "grain_diameter": (waves.grain_diameter if waves.column is None else
                                       {"source": "seed_column", "column": waves.column})}
        return out

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        """``w_sink``; with a settling law also one property per parameter of a seed column and,
        with sampled water, the two counters; with ``resuspend`` those of
        :meth:`_lift_properties`."""
        out = (PropertySpec("w_sink", "float64", initial=0.0, units="m s-1",
                            long_name="settling velocity, positive down"),)
        if self.settling is None:
            return out + self._lift_properties()
        out += tuple(PropertySpec(f"buoyancy_{p}", "float64", initial=0.0, to_write=False,
                                  units=_PARAMETER_UNITS.get(p, "1"))
                     for p, _k in self.settling.columns())
        if self._samples_water():
            out += (PropertySpec(_N_INVALID, "int32", initial=0, scope="trajectory", units="1",
                                 long_name="steps with an invalid temperature or salinity sample "
                                           "(w_sink set to 0)"),
                    PropertySpec(_N_CROSS, "int32", initial=0, scope="trajectory", units="1",
                                 long_name="steps with |w_sink|·dt above layer_fraction times the "
                                           "layer thickness"))
        return out + self._lift_properties()

    def _lift_properties(self) -> Tuple[PropertySpec, ...]:
        """With ``resuspend``: the depth at which the velocity at the bed is sampled (below every
        bed: the lowest wet layer; none where the layers follow the bottom), the critical stress of
        a seed column, the number of lifts; with ``waves`` the grain diameter of a seed column and
        the steps without a wave."""
        if self.resuspend is None:
            return ()
        out: Tuple[PropertySpec, ...] = ()
        if not (self._sigma or self._terrain):
            out = (PropertySpec(_BED_PROBE, "float64", initial=_BELOW_EVERY_BED, to_write=False,
                                units="m"),)
        if self.resuspend.column is not None:
            out += (PropertySpec(_CRITICAL_STRESS, "float64", initial=0.0, to_write=False,
                                 units="N m-2"),)
        out += (PropertySpec(_N_LIFTS, "int32", initial=0, scope="trajectory", units="1",
                             long_name="times the particle was lifted off the bed"),)
        waves = self.resuspend.waves
        if waves is None:
            return out
        if waves.column is not None:
            out += (PropertySpec(_GRAIN_DIAMETER, "float64", initial=0.0, to_write=False,
                                 units="m"),)
        return out + (PropertySpec(_N_NO_WAVES, "int32", initial=0, scope="trajectory", units="1",
                                   long_name="steps begun at rest on the bed without a valid wave "
                                             "height and period (the current alone)"),)

    def _samples_water(self) -> bool:
        return self.settling is not None and self.settling.fixed_water is None

    def required_fields(self):
        """The run's temperature and salinity at the step start, for a settling law without
        ``fixed_water``; the velocity of the lowest wet layer, for ``resuspend``; the height and
        the period of the waves, for ``resuspend.waves``."""
        out: Tuple[FieldRequirement, ...] = ()
        if self._samples_water():
            out = tuple(FieldRequirement("primary", role, "passive_step", source_var=name)
                        for role, name in (("temp", self.settling.temp_var),
                                           ("salt", self.settling.salt_var)))
        if self.resuspend is not None:
            lowest = ({"evaluator": "column_bottom"} if self._sigma or self._terrain
                      else {"evaluator": "column_at", "depth_from": _BED_PROBE})
            out += (FieldRequirement("primary", "u_bed", "passive_step", north="v_bed",
                                     warn_interval_s=_STRESS_WARN_INTERVAL_S, **lowest),)
            waves = self.resuspend.waves
            if waves is not None:
                out += tuple(FieldRequirement(waves.stream, role, "passive_step", units=units,
                                              warn_interval_s=_STRESS_WARN_INTERVAL_S)
                             for role, units in (("hs", "m"), (waves.period_kind, "s")))
        return out

    def capability_name(self) -> str:
        """The name the capability matrix matches: ``buoyancy/resuspend`` with ``resuspend``,
        else ``buoyancy/v3`` with a settling law."""
        if self.resuspend is not None:
            return "buoyancy/resuspend"
        return "buoyancy" if self.settling is None else "buoyancy/v3"

    def reads_ts_convention(self) -> bool:
        """A settling law computes the water's density by ``data.ts_convention``."""
        return self.settling is not None

    def releases_settled(self) -> bool:
        """With ``resuspend`` a ``SETTLED`` particle can move again."""
        return self.resuspend is not None

    def resources(self) -> Resources:
        writes = ["velocity.vertical"]
        if self.surface_outcome != "clamp_alive":
            writes.append("boundary.surface")
        if self.bed_outcome != "clamp_alive":
            writes.append("boundary.bottom")
        if self.reentrain is not None or self.resuspend is not None:
            writes.append("status.proposal")
        return Resources(writes=writes)

    def backward_policy(self) -> BackwardPolicy:
        """ALLOW with ``clamp_alive`` at both boundaries and no ``reentrain``, else REFUSE (an
        absorbing outcome and a proposed status change are not time-reversible)."""
        if (self.surface_outcome == "clamp_alive" and self.bed_outcome == "clamp_alive"
                and self.reentrain is None):
            return BackwardPolicy.ALLOW
        return BackwardPolicy.REFUSE

    def rng_streams(self) -> Dict[str, int]:
        """``init_draw`` (0) for a drawing source, ``entrain`` (1) with ``reentrain``,
        ``resuspend`` (2) with ``resuspend``."""
        streams = {"init_draw": 0} if self.source in DRAWING_SOURCES else {}
        if self.reentrain is not None:
            streams["entrain"] = 1
        if self.resuspend is not None:
            streams["resuspend"] = 2
        return streams

    def kernels(self):
        """The init kernel of the source, the term ``w_sink * time_dir`` and, with
        ``reentrain``, the ``post_step`` kernel :func:`reentrain`; with a settling law
        :meth:`_settling_kernels`; with ``resuspend`` those of :meth:`_lift_kernels`."""
        if self.settling is not None:
            return self._settling_kernels() + self._lift_kernels()
        fn = _INIT[self.source]
        if self.source == "seed_column":
            inputs: Tuple[str, ...] = (f"seed_column_{self.params['column']}",)
        else:
            inputs = tuple(f"const.{p}" for p in SOURCES[self.source])
            if self.source in DRAWING_SOURCES:
                inputs += _DRAW_INPUTS
        out = (KernelSpec("init_particles", fn, inputs, ("w_sink",)),
               KernelSpec("vertical_velocity", w_term, ("w_sink", "time_dir"), ("dw",)))
        if self.reentrain is not None:
            out += (KernelSpec("post_step", reentrain, _REENTRAIN_INPUTS, _REENTRAIN_OUTPUTS),)
        return out + self._lift_kernels()

    def _rough_layers(self) -> bool:
        """The drag follows from ``roughness`` and the thickness of the lowest layer of the cell."""
        return self._terrain and self.resuspend.roughness is not None

    def _lift_kernels(self) -> Tuple[KernelSpec, ...]:
        """With ``resuspend``: the ``post_step`` kernel :func:`resuspend`, or
        :func:`resuspend_waves` with ``waves`` (on a sigma mesh :func:`resuspend_sigma` and
        :func:`resuspend_waves_sigma`, with ``roughness`` in cells whose layers follow the bottom
        :func:`resuspend_terrain` and :func:`resuspend_waves_terrain`), after the init kernels of
        the critical stress and the grain diameter where a seed column gives them."""
        if self.resuspend is None:
            return ()
        out, tau_c = (), "const.tau_c"
        if self.resuspend.column is not None:
            tau_c = _CRITICAL_STRESS
            out = (KernelSpec("init_particles", init_w_column,
                              (f"seed_column_{self.resuspend.column}",), (tau_c,)),)
        inputs = ("status0", "reason0", "z_top", "z_bot", "dt", "field.u_bed", "field.v_bed",
                  "field_ok.u_bed", "field_ok.v_bed", tau_c, "const.lift_rate",
                  "const.lift_height")
        lift, in_waves = resuspend, resuspend_waves
        if self._rough_layers():
            lift, in_waves = resuspend_terrain, resuspend_waves_terrain
            inputs += ("bed_layer_dz", "const.roughness")
        else:
            inputs += ("const.cd_rho",)
        if self._sigma:
            lift, in_waves = resuspend_sigma, resuspend_waves_sigma
            inputs += ("const.roughness", "bed_layer_share", "const.z0b_min", "const.z_dry")
        inputs += ("w_sink", _N_LIFTS)
        keys = ("seed", "real_id", "pid", "g", "module_id")
        outputs = ("status", "reason", "z", _N_LIFTS)
        waves = self.resuspend.waves
        if waves is None:
            return out + (KernelSpec("post_step", lift, inputs + keys, outputs),)
        grain, period = "const.grain_diameter", waves.period_kind
        if waves.column is not None:
            grain = _GRAIN_DIAMETER
            out += (KernelSpec("init_particles", init_w_column, (f"seed_column_{waves.column}",),
                               (grain,)),)
        inputs += ("field.hs", "field_ok.hs", f"field.{period}", f"field_ok.{period}",
                   "const.period_ratio", grain, _N_NO_WAVES)
        return out + (KernelSpec("post_step", in_waves, inputs + keys,
                                 outputs + (_N_NO_WAVES,)),)

    def _settling_kernels(self) -> Tuple[KernelSpec, ...]:
        """An init kernel per parameter of a seed column, the kernel of the law, which sets
        ``w_sink`` at the start of every step (with ``resuspend`` also for the grains at rest,
        which fall with it when they are lifted), and the term ``w_sink * time_dir``."""
        law = self.settling
        columns = dict(law.columns())
        out = tuple(KernelSpec("init_particles", init_w_column, (f"seed_column_{k}",),
                               (f"buoyancy_{p}",)) for p, k in columns.items())
        params = tuple(f"buoyancy_{p}" if p in columns else f"const.{p}"
                       for p in LAW_PARAMETERS[law.law])
        sampled, fixed, bed = _SETTLE[law.law]
        lifts = self.resuspend is not None
        statuses = ("ALIVE", "SETTLED") if lifts else ("ALIVE",)
        if self._samples_water():
            inputs = _WATER_INPUTS + params + _COUNT_INPUTS
            settle = KernelSpec("update_state", bed if lifts else sampled,
                                (("status", "w_sink") if lifts else ()) + inputs,
                                ("w_sink", _N_INVALID, _N_CROSS), statuses=statuses)
        else:
            settle = KernelSpec("update_state", fixed,
                                _FIXED_WATER_INPUTS + params + ("const.teos10",), ("w_sink",),
                                statuses=statuses)
        return out + (settle, KernelSpec("vertical_velocity", w_term, ("w_sink", "time_dir"),
                                         ("dw",)))

    def boundaries(self) -> Boundaries:
        return Boundaries(surface=Outcome[self.surface_outcome.upper()],
                          bottom=Outcome[self.bed_outcome.upper()])

    def proposals(self):
        """``((ALIVE, NONE),)`` with ``reentrain`` or ``resuspend``, else none."""
        returns = self.reentrain is not None or self.resuspend is not None
        return _RETURN_PROPOSALS if returns else ()

    # --- before the run --------------------------------------------------------------------------

    def _constants(self, context=None) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.source != "seed_column":
            out.update((p, float(self.params[p])) for p in SOURCES[self.source])
        if self.reentrain is not None:
            out.update(zip(("tau", "d1", "d2"), self.reentrain))
        out.update(self._lift_constants(context))
        return out

    @staticmethod
    def _bed_share(context) -> float:
        """The height of the middle of the lowest layer above the bed, as a share of the depth of
        the water, on a sigma mesh; refuses a run that does not read this layer."""
        sigma = np.asarray(context.sigma, dtype=np.float64)
        if abs(float(sigma[-1])) > 1.0e-6:
            raise ValueError("resuspend: needs the velocity of the lowest layer, which "
                             "mode.max_levels cuts off; valid: mode.max_levels: null")
        return 0.5 * abs(float(sigma[-2] - sigma[-1]))

    def _lift_constants(self, context) -> Dict[str, float]:
        lift = self.resuspend
        if lift is None:
            return {}
        out = {"lift_rate": lift.rate, "lift_height": lift.height}
        out.update({"roughness": lift.roughness} if self._rough_layers()
                   else {"cd_rho": lift.cd_rho})
        if lift.column is None:
            out["tau_c"] = lift.critical_stress
        if lift.waves is not None:
            out["period_ratio"] = PERIOD_RATIOS[lift.waves.period_kind]
            if lift.waves.column is None:
                out["grain_diameter"] = lift.waves.grain_diameter
        if self._sigma:
            # the depth of a column of Dmin comes out of an interpolation with round-off
            dry = max(float(context.Dmin) - float(context.z0b_min), 0.0) * (1.0 + 1.0e-9)
            self._bed_share(context)
            out.update(roughness=lift.roughness or 0.0, z0b_min=float(context.z0b_min), z_dry=dry)
        return out

    def w_sink_values(self, context) -> np.ndarray:
        """``w_sink`` of every particle of the run, from the init kernel's Python reference.

        The draws are keyed by the module seed (``seed``, else
        ``context.diffusion_seed``), realization 0, ``pid = particle_offset
        + i`` and ``release_g = max(release_step[i], 0)``; the ``constant``
        source gives one value per particle, ``seed_column`` the column.
        """
        n = int(context.n_particles)
        if self.source == "constant":
            return np.full(n, float(self.params["value"]))
        if self.source == "seed_column":
            return np.asarray(context.seed_column(int(self.params["column"])), dtype=np.float64)
        fn = _INIT[self.source]
        a, b = (float(self.params[p]) for p in SOURCES[self.source])
        seed = int(context.diffusion_seed) if self.seed is None else int(self.seed)
        offset = int(context.particle_offset)
        release = np.maximum(np.asarray(context.release_step, dtype=np.int64), 0)
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            try:
                out[i] = fn(a, b, seed, 0, offset + i, int(release[i]), MODULE_ID)
            except OverflowError:
                out[i] = math.inf
        bad = np.flatnonzero(~np.isfinite(out))
        if bad.size:
            raise ValueError(f"w_sink: the {self.source} source gives a value that is not finite "
                             f"for {bad.size} of {n} particles (the first: particle id "
                             f"{offset + int(bad[0])}); valid: parameters whose draws stay "
                             "finite")
        return out

    def _check_surface(self, context) -> None:
        z_levels = context.z_levels
        if (self.surface_outcome == "to_surfaced" and z_levels is not None
                and np.asarray(z_levels).size and float(z_levels[0]) != 0.0):
            raise ValueError(f"surface_outcome: to_surfaced needs the sea surface at the top "
                             f"interface (z_levels[0] = 0); the mesh's z_levels[0] is "
                             f"{float(z_levels[0]):g} m; valid: clamp_alive, or a mesh whose "
                             "first interface is 0")

    def _check_bed_read(self, context) -> None:
        """``resuspend`` needs the velocity of the lowest wet layer: refuses a z-level mesh whose
        wet columns go on below the layers the run reads (on a sigma mesh :meth:`_bed_share`)."""
        if self.resuspend is None or context.z_levels is None:
            return
        read = np.asarray(context.z_levels, dtype=np.float64)
        depth = np.asarray(context.depth, dtype=np.float64)
        wet, end = int(np.count_nonzero(depth > 0.0)), float(read[-1])
        full = context.z_levels_full
        if full is not None and len(full) > read.size:
            below = int(np.count_nonzero(depth > end * (1.0 + 1.0e-6)))
            why = "which mode.max_levels cuts off"
            valid = "mode.max_levels: null"
        elif context.mesh_cut is not None and read.size > 1:
            # a lowest cell may be thicker than its layer
            below = int(np.count_nonzero(depth > end + 0.5 * (end - float(read[-2]))))
            why = f"which this mesh does not hold ({context.mesh_cut})"
            valid = "an extract with all layers of the model"
        else:
            return
        if below:
            raise ValueError(f"resuspend: needs the velocity of the lowest layer, {why}: {below} of "
                             f"{wet} wet columns go on below {end:g} m; valid: {valid}")

    def _check_wave_depth(self, context) -> None:
        """``resuspend.waves`` needs the depth of the water: refuses a mesh whose depths are not
        metres of water in a partial bottom cell."""
        if (self.resuspend is not None and self.resuspend.waves is not None
                and not context.depth_is_water):
            raise ValueError("resuspend.waves: needs the depth of the water, but this mesh counts "
                             "the depth in a partial bottom cell on the full thickness of its layer "
                             "(cell_metres 'porous'), deeper than the water is; valid: partial cells "
                             "with their own thickness ('shrunk'), or resuspend without waves")

    def _absorbed_note(self, context) -> Tuple[str, ...]:
        """The log line of a run whose vertical diffusion never brings a surfaced particle
        back."""
        if (self.surface_outcome != "to_surfaced" or self.reentrain is not None
                or not context.az_enabled):
            return ()
        back = ("surface_outcome: clamp_alive" if self.settling is not None
                else "surface_outcome: clamp_alive, or reentrain")
        return ("a particle that reaches the surface stays there for good: the vertical diffusion "
                f"does not act on it any more; for an exchange with the water below: {back}",)

    @staticmethod
    def _lift_values(context, key: str, value, column, units: str) -> np.ndarray:
        """The one ``value`` of a setting of ``resuspend``, or those of its seed ``column``,
        checked; empty with a column and no particles."""
        if column is None:
            return np.array([value])
        n = int(context.n_particles)
        values = (np.asarray(context.seed_column(column), dtype=np.float64) if n
                  else np.empty(0))
        bad = np.flatnonzero(~(np.isfinite(values) & (values > 0.0)))
        if bad.size:
            raise ValueError(f"resuspend.{key}: the seed column {column} gives "
                             f"a value that is not finite and positive for {bad.size} of {n} "
                             f"particles (the first: particle id "
                             f"{int(context.particle_offset) + int(bad[0])}, "
                             f"{float(values[bad[0]])!r}); valid: finite numbers > 0 ({units})")
        return values

    def _lift_notes(self, context) -> Tuple[str, ...]:
        """Checks the seed columns of ``resuspend``; the line with the threshold as a speed of the
        current in the lowest layer, ``sqrt(critical_stress / (rho C_d))``, with ``roughness``
        that of :meth:`_rough_drag`, on a sigma mesh with the depth up to which the bed counts as
        dry, and with ``waves`` that of :meth:`_wave_note`."""
        lift = self.resuspend
        if lift is None:
            return ()
        stress = self._lift_values(context, "critical_stress", lift.critical_stress, lift.column,
                                   "N m-2")
        cd_rho, drag = lift.cd_rho, f"drag coefficient {lift.drag:g}"
        if lift.roughness is not None:
            cd_rho, drag = self._rough_drag(context)
        if stress.size:
            slow, fast = (f"{100.0 * math.sqrt(s / cd_rho):.3g}"
                          for s in (float(stress.min()), float(stress.max())))
            above = f"{slow} cm/s" if slow == fast else f"{slow} to {fast} cm/s"
        else:
            above = f"the speed that seed column {lift.column} gives"
        note = (f"resuspend: grains leave the bed where the current of the lowest layer exceeds "
                f"{above} ({drag})"
                + (f"; water no deeper than numerics.Dmin = {float(context.Dmin):g} m counts as dry"
                   if self._sigma else ""),)
        return note if lift.waves is None else note + (self._wave_note(context, stress),)

    def _rough_drag(self, context) -> Tuple[float, str]:
        """The stress per squared speed that ``roughness`` gives in a column of the median depth
        of the wet nodes (where the lowest layer of every cell, or node, has a thickness of its own,
        in that with the median one, with the range over them), and its text; warns where the middle of the lowest
        layer there is higher above the bed than the logarithmic profile reaches."""
        rough = self.resuspend.roughness
        if rough > _ROUGH_MAX:
            warnings.warn(f"modules.buoyancy: resuspend.roughness {rough:g} m is more than that of "
                          "any sand or mud (rippled sand 6e-3 m, flat sand 4e-4 m); it is in "
                          "metres, not millimetres", UserWarning, stacklevel=4)
        each = "cell" if self._terrain else None if context.bed_layer is None else "node"
        if each:
            half = 0.5 * np.asarray(context.bed_layer, dtype=np.float64)
            z_b, low, high = (float(f(half)) for f in (np.median, np.min, np.max))
            place = f"in the median {each}"
        else:
            depth = np.asarray(context.depth, dtype=np.float64)
            wet = depth[depth > 0.0]
            depth = max(float(np.median(wet)) if wet.size else 0.0, float(context.Dmin))
            z_b = self._bed_share(context) * depth
            place = f"at the median depth ({depth:.3g} m)"
        if z_b > _LOG_LAYER:
            warnings.warn(f"modules.buoyancy: the middle of the lowest layer is {z_b:.3g} m above "
                          f"the bed {place}; the logarithmic profile "
                          "behind resuspend.roughness holds for a few metres above the bed, so the "
                          "stress there is uncertain", UserWarning, stacklevel=4)

        def drag(height: float) -> float:
            return (KAPPA / math.log(1.0 + height / rough)) ** 2

        cd = drag(z_b)
        if each:
            spread = "" if f"{low:.3g}" == f"{high:.3g}" else (
                f"; {drag(high):.3g} to {drag(low):.3g} over the {each}s of the mesh, "
                f"{high:.3g} to {low:.3g} m above it")
            return RHO_WATER * cd, (
                f"roughness {rough:g} m: drag coefficient {cd:.3g} in the median {each}, where the "
                f"middle of that layer is {z_b:.3g} m above the bed{spread}")
        return RHO_WATER * cd, (f"roughness {rough:g} m: drag coefficient {cd:.3g} at the median "
                                f"depth {depth:.3g} m, where the middle of that layer is {z_b:.3g} "
                                "m above the bed")

    def _wave_note(self, context, stress: np.ndarray) -> str:
        """The line with the stream, the period and the depth below which a wave of 1 m and 5 s
        alone lifts nothing; with seed columns the range over all grains."""
        waves = self.resuspend.waves
        grain = self._lift_values(context, "waves.grain_diameter", waves.grain_diameter,
                                  waves.column, "m")
        note = f"resuspend.waves: stream {waves.stream}, period {waves.period_kind}; "
        if not (stress.size and grain.size):
            return note + "no particles, so no depth down to which waves lift them"
        stress, grain = np.broadcast_arrays(stress, grain)
        # every grain up to 100 of them, else in 100 groups of like diameter those at the ends
        picked = set()
        for group in np.array_split(np.argsort(grain, kind="stable"), min(grain.size, 100)):
            picked |= {int(group[k]) for k in (0, -1, np.argmin(stress[group]),
                                               np.argmax(stress[group]))}
        t_z = 5.0 / PERIOD_RATIOS[waves.period_kind]
        depths = []
        for i in picked:
            # the stress falls with the depth from 1 m / 0.6 on, where the wave does not break
            low, high = 1.0 / 0.6, 1.0e3
            while high - low > 0.01:
                mid = 0.5 * (low + high)
                lifts = _wave_stress(1.0, t_z, mid, float(grain[i])) >= stress[i]
                low, high = (mid, high) if lifts else (low, mid)
            depths.append(low)
        shallow, deep = f"{min(depths):.0f}", f"{max(depths):.0f}"
        below = f"{deep} m" if shallow == deep else f"{shallow} to {deep} m"
        return note + f"a wave of 1 m and 5 s alone lifts no grain below {below}"

    def _warn_low_height(self, w: np.ndarray, dt: float) -> None:
        """Warns where a grain falls further in one step than half of ``height``."""
        height = self.resuspend.height
        low = int(np.count_nonzero(w * abs(dt) > 0.5 * height))
        if low:
            warnings.warn(f"modules.buoyancy: {low} of {w.size} particles fall further in one step "
                          f"(w_sink*dt) than half of resuspend.height ({height:g} m): their time in "
                          "the water comes out too short where they are lifted often (the end of the "
                          f"run says by how much); valid: dt of {0.3 * height / float(w.max()):.2g} s "
                          "or less", UserWarning, stacklevel=3)

    def _warn_no_mixing(self, context) -> None:
        """Warns when grains are lifted into water without vertical mixing."""
        if self.resuspend is not None and not context.az_enabled:
            warnings.warn("modules.buoyancy: resuspend without vertical mixing: a lifted grain sinks "
                          "straight back; set numerics.diffusion.az_enabled: true with az_const or "
                          "var_az, unless this is meant", UserWarning, stacklevel=3)

    def _warn_bed_plane(self, context) -> None:
        """Warns where grains do not rest on the bed of the mesh, linear between its nodes."""
        if self.resuspend is not None and self._sigma and context.w_interp != "barycentric":
            warnings.warn(f"modules.buoyancy: with numerics.w_interp: {context.w_interp} the depth of "
                          "the water at a grain is not that of the mesh at its place, so grains rest "
                          "above or below the bed of the mesh; valid: numerics.w_interp: barycentric",
                          UserWarning, stacklevel=3)

    def _mixing_note(self, context, w: Optional[np.ndarray] = None) -> Tuple[str, ...]:
        """With ``resuspend`` the line with the size of ``var_az`` in the first record; warns where
        it cannot hold a grain in the water: ``largest A_z / settling speed`` is the height (m) up
        to which it carries one."""
        if self.resuspend is None or not context.az_enabled or not context.var_az:
            return ()
        az = getattr(context.first_record(), "az", None)
        if az is None or not np.size(az):
            return ()
        az = np.asarray(az)
        az = az[np.isfinite(az)]
        top = float(az.max()) if az.size else 0.0
        middle = float(np.median(az[az > 0.0])) if top > 0.0 else 0.0
        falls = int(np.count_nonzero(top < _MIXED_HEIGHT * w)) if w is not None else 0
        if falls:
            warnings.warn(f"modules.buoyancy: {context.var_az} is at most {top:.2g} m2/s in the first "
                          f"record, as good as no vertical mixing for {falls} of {w.size} particles: "
                          "when lifted they sink straight back; "
                          "check the variable (the viscosity of the ocean model times a small factor?) "
                          "and the record", UserWarning, stacklevel=3)
        return (f"vertical mixing: {context.var_az} in the first record: median {middle:.2g}, largest "
                f"{top:.2g} m2/s",)

    @staticmethod
    def _mesh_dz_min(context) -> float:
        """The smallest layer thickness of the mesh, m."""
        z_levels = context.z_levels
        z_top = float(z_levels[0]) if z_levels is not None and np.asarray(z_levels).size else 0.0
        depth = np.asarray(context.depth, dtype=np.float64)
        return float(context.dz_min(z_top, float(depth.max()) if depth.size else z_top))

    def _check_particles(self, context) -> None:
        """The release checks of a settling law: every seed-column value finite, then each rule on
        the parameters it reads, once on the constants or particle by particle with a column."""
        law = self.settling
        n, offset = int(context.n_particles), int(context.particle_offset)
        columns: Dict[str, np.ndarray] = {}
        for p, k in law.columns() if n else ():
            values = columns[p] = np.asarray(context.seed_column(k), dtype=np.float64)
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                raise ValueError(f"particle.{p}: the seed column {k} gives a value that is not "
                                 f"finite for {bad.size} of {n} particles (the first: particle "
                                 f"id {offset + int(bad[0])}); valid: finite numbers")
        keyed = {p for p, _k in law.columns()}

        def failing(rule: _Rule):
            """``(indices that fail, the values by parameter)`` or None (nothing to check)."""
            per_particle = bool(keyed & set(rule.params))
            if not set(rule.params) <= set(law.particle) or (per_particle and n == 0):
                return None
            values = {p: columns[p] if p in keyed
                      else np.full(n if per_particle else 1, law.particle[p][1]["value"])
                      for p in rule.params}
            return np.flatnonzero(~rule.holds(*values.values())), values, per_particle

        for rule in _RULES + _LAW_RULES.get(law.law, ()):
            found = failing(rule)
            if found is None or not found[0].size:
                continue
            bad, values, per_particle = found
            i = int(bad[0])
            shown = ", ".join(f"{p}={float(v[i])!r}" for p, v in values.items())
            if per_particle:
                raise ValueError(f"particle: {rule.text} fails for {bad.size} of {n} particles "
                                 f"(the first: particle id {offset + i}, {shown}); valid: "
                                 f"{rule.text}")
            raise ValueError(f"particle: {rule.text} fails for the constant values ({shown}); "
                             f"valid: {rule.text}")
        if law.law == "francalanci2021":
            flat = failing(_Rule("", _AXES, lambda a, b, c: _csf(a, b, c) >= _FRANCALANCI_CSF))
            if flat is not None and flat[0].size:
                bad, values, per_particle = flat
                who = (f"for {bad.size} of {n} particles" if per_particle else "for the constant "
                       f"axes ({float(_csf(*values.values())[0]):g})")
                warnings.warn(f"modules.buoyancy: c/sqrt(a*b) < {_FRANCALANCI_CSF:g} {who}; the "
                              "law francalanci2021 can overpredict the speed of such particles by "
                              "a factor of two", UserWarning, stacklevel=4)

    def _settling_preflight(self, context) -> Preflight:
        """The release checks, the units of the temperature, the run constants and the ``kelp
        info`` line of a settling law.  No guard: the counters of the kernel tell the steps that
        cross too much of a layer."""
        law = self.settling
        self._check_particles(context)
        self._dz_min = self._mesh_dz_min(context)
        constants = law.constants()
        constants.update(self._lift_constants(context))
        constants["teos10"] = 1.0 if context.ts_convention == "teos10" else 0.0
        if law.fixed_water is None:
            seawater.check_salinity(context.field_units("primary", "salt"), law.salt_var)
            units = context.field_units("primary", "temp")
            try:
                constants["temp_offset"] = seawater.temp_offset(units)
            except ValueError:
                has = "no units attribute" if units is None else f"units {units!r}"
                raise ValueError(
                    f"the temperature variable {law.temp_var} has {has}; valid: "
                    f"{', '.join(seawater.TEMP_KELVIN + seawater.TEMP_CELSIUS)}") from None
            constants["layer_fraction"] = self.layer_fraction
            water = f"water from {law.temp_var} [{units}], {law.salt_var}"
        else:
            constants["fixed_temp"], constants["fixed_salt"] = law.fixed_water
            temp, salt = law.fixed_water
            water = f"water fixed at temp {temp:g} C, salt {salt:g}"
        newton = (f" ({seawater.WALD_NEWTON_ITERS} Newton steps)"
                  if law.law.startswith(_WALDSCHLAGER) else "")
        note = (f"law: {law.law}{newton}; {water} ({context.ts_convention}); particle: "
                f"{law.described(' ', units=True)}")
        return Preflight(constants=constants, notes=(note,) + self._absorbed_note(context)
                         + self._lift_notes(context) + self._mixing_note(context))

    def leg_monitor(self, dt: float) -> Optional[_RestWatch]:
        """With ``resuspend`` the watch on rests shorter than a few steps (:class:`_RestWatch`)."""
        return None if self.resuspend is None else _RestWatch(dt)

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> Optional[str]:
        """The totals of the counters for the run log; None without them."""
        lines = []
        if self.resuspend is not None:
            lifts = np.asarray(arrays[_N_LIFTS])
            lines.append(f"{int(lifts.sum(dtype=np.int64))} lifts off the bed so far, "
                         f"{int(np.count_nonzero(lifts == 0))} of {lifts.size} particles never lifted")
        if self.resuspend is not None and self.resuspend.waves is not None:
            n_no = int(np.sum(arrays[_N_NO_WAVES], dtype=np.int64))
            lines.append(f"{n_no} particle-steps at rest on the bed without a valid wave so far "
                         "(the current alone)")
        if self._samples_water():
            n_invalid, n_cross = (int(np.sum(arrays[name], dtype=np.int64))
                                  for name in (_N_INVALID, _N_CROSS))
            lines.append(f"{n_invalid} particle-steps with an invalid temperature or salinity "
                         f"sample so far (w_sink 0), {n_cross} particle-steps with |w_sink|*dt "
                         f"above {self.layer_fraction:g} of the layer so far")
        return "buoyancy: " + "; ".join(lines) if lines else None

    def preflight(self, context) -> Preflight:
        """The checks before any output, the guards and the run constants of the source; with a
        settling law :meth:`_settling_preflight`."""
        self._check_surface(context)
        self._check_bed_read(context)
        self._check_wave_depth(context)
        self._warn_no_mixing(context)
        self._warn_bed_plane(context)
        if self.settling is not None:
            return self._settling_preflight(context)
        w = self.w_sink_values(context)
        speed = np.abs(w)
        if self.source == "constant":
            w_max = abs(float(self.params["value"]))
        else:
            w_max = float(speed.max()) if speed.size else 0.0
        fast = int(np.count_nonzero(speed > FAST_W_SINK))
        if fast:
            warnings.warn(f"modules.buoyancy: |w_sink| > {FAST_W_SINK:g} m/s for {fast} of "
                          f"{speed.size} particles (the largest {w_max:g} m/s); w_sink is in "
                          "m/s, positive down", UserWarning, stacklevel=2)
        elif self.source == "constant" and w_max > FAST_W_SINK:
            # no particles to count (no seed file): the configured value alone
            warnings.warn(f"modules.buoyancy: |w_sink| > {FAST_W_SINK:g} m/s (the constant "
                          f"value {float(self.params['value']):g} m/s); w_sink is in m/s, "
                          "positive down", UserWarning, stacklevel=2)
        lift_notes = self._lift_notes(context)
        if self.resuspend is not None:
            self._warn_low_height(w, float(context.dt))
        dz = self._dz_min = self._mesh_dz_min(context)
        substep, outer = (), ()
        if w_max > 0.0 and math.isfinite(dz):
            reach = self.layer_fraction * dz
            bound = reach / w_max
            per_particle = None
            if self.source != "constant":
                with np.errstate(divide="ignore"):
                    per_particle = reach / speed
            detail = (f"c_w·Δz_min / max|w_sink| = {self.layer_fraction:g}·{dz:g} m / "
                      f"{w_max:g} m/s")
            if context.az_enabled:
                substep = (SubstepGuard("layer crossing", bound, "warn", detail,
                                        particle_bounds=per_particle),)
            outer = (OuterGuard("layer crossing", bound, f"{detail}; {START_DEPTH_TEXT}",
                                particle_bounds=per_particle),)
        return Preflight(n_sub=1, substep_guards=substep, outer_guards=outer,
                         constants=self._constants(context),
                         notes=self._absorbed_note(context) + lift_notes
                         + self._mixing_note(context, w))

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the outcomes, the source and its parameters, with
        ``reentrain`` its ``tau`` and depth interval, with ``resuspend`` its settings, the run's
        sub-steps, ``c_w`` and the
        mesh-wide ``Δz_min`` (none depends on the particles); with a settling law
        :meth:`_settling_attributes` in place of the source."""
        if self.settling is not None:
            return {**self._settling_attributes(preflight), **self._lift_attributes(),
                    **self._run_attributes(run)}
        if self.source == "seed_column":
            params: Tuple[float, ...] = (float(self.params["column"]),)
        else:
            params = tuple(float(self.params[p]) for p in SOURCES[self.source])
        out: Dict[str, Any] = {
            "buoyancy_surface_outcome": self.surface_outcome,
            "buoyancy_bed_outcome": self.bed_outcome,
            "buoyancy_w_sink_source": self.source,
            "buoyancy_w_sink_params": params,
        }
        if self.reentrain is not None:
            tau, d1, d2 = self.reentrain
            out["buoyancy_reentrain_tau_s"] = tau
            out["buoyancy_reentrain_depth_m"] = (d1, d2)
        out.update(self._lift_attributes())
        out.update(self._run_attributes(run))
        return out

    def _lift_attributes(self) -> Dict[str, Any]:
        """The settings of ``resuspend`` and the density of its stress; nothing without it."""
        lift = self.resuspend
        if lift is None:
            return {}
        stress = ({"critical_stress_n_m2": lift.critical_stress} if lift.column is None
                  else {"critical_stress_column": lift.column})
        settings = {**stress, "rate_s1": lift.rate, "height_m": lift.height,
                    **({"drag_coefficient": lift.drag} if lift.roughness is None
                       else {"roughness_m": lift.roughness}), "rho_water_kgm3": RHO_WATER}
        waves = lift.waves
        if waves is not None:
            settings.update({"waves_stream": waves.stream, "waves_period_kind": waves.period_kind})
            settings.update({"waves_grain_diameter_m": waves.grain_diameter}
                            if waves.column is None
                            else {"waves_grain_diameter_column": waves.column})
        return {f"buoyancy_resuspend_{k}": v for k, v in settings.items()}

    def _run_attributes(self, run) -> Dict[str, Any]:
        return {
            "buoyancy_n_sub": int(run.n_sub),
            "buoyancy_dt_sub_s": float(run.dt_sub),
            "buoyancy_guard_layer_fraction": self.layer_fraction,
            "buoyancy_dz_min_m": float(self._dz_min),
        }

    def _settling_attributes(self, preflight) -> Dict[str, Any]:
        """The outcomes, the law, the source of every parameter and the water of the law."""
        law = self.settling
        out: Dict[str, Any] = {
            "buoyancy_surface_outcome": self.surface_outcome,
            "buoyancy_bed_outcome": self.bed_outcome,
            "buoyancy_law": law.law,
        }
        if law.law.startswith(_WALDSCHLAGER):
            out["buoyancy_variant"] = law.law[len(_WALDSCHLAGER):]
        out["buoyancy_particle_sources"] = law.described("=", units=False)
        out["buoyancy_temp_offset"] = float(preflight.constants.get("temp_offset", 0.0))
        out["buoyancy_pressure"] = "p[dbar] = z[m]"
        if law.fixed_water is not None:
            out["buoyancy_fixed_water"] = law.fixed_water
        if preflight.constants["teos10"]:
            out["buoyancy_ts_convention"] = "teos10"
        return out
