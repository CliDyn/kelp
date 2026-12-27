"""Biofouling: plastic spheres that grow a biofilm, become heavier and sink.

A sphere of radius ``r_pl`` and density ``rho_pl`` carries ``bf_a`` algal
cells per square metre of its surface.  The cells attach when the particle
meets ambient algae, grow, are grazed and respire (Kooi et al. 2017); the
film adds volume and mass, so a particle lighter than the water rises more
slowly, and in the end sinks, until in the dark and cold the film decays
and it rises again.

Each step, for every ``ALIVE`` particle and with the water and the ambient
fields sampled at its position at the start of the step, ``A = bf_a`` obeys

    dA/dt = C(A) + lam A,    lam = mu_A - (m_a + r20 q10^((T - 20)/10))

with the collision rate ``C = eps beta A_A / theta``, ``theta`` the surface
of the clean sphere, ``A_A`` the ambient cells per cubic metre and ``mu_A``
the growth rate, the primary production per algae of the host model
(Lobelle et al. 2021; Fischer et al. 2022).  The encounter kernel ``beta``
is the sum of Brownian motion, differential settling and shear (Kooi
Eq. 14).  A particle held at the top of the column that would rise does not
move relative to the water, so it meets no algae by settling.  A particle that
starts the step on the bed (``bed_outcome: clamp_alive``) collects nothing and
grows nothing in the whole step: there ``C = 0`` and ``lam`` is the loss alone.
Lighter than the water at the end of it, the particle rises in the same step.
The step is cut into ``n_ode`` equal sub-steps; in each one the linear part is
integrated exactly and ``C`` is taken at the sub-step's start:

    A <- A e^(lam h) + C h phi1(lam h),    phi1(x) = (e^x - 1) / x

``A`` is never negative, for any ``h``.  The settling velocity ``bf_w`` of
the fouled sphere (m/s, positive down) comes from ``A`` at the end of the
step and one of three laws: ``dietrich1982``, ``stokes`` or ``cheng2009``
(:mod:`kelp.api.seawater`).

An invalid temperature or salinity leaves the film as it is and gives
``bf_w = 0`` for the step; an invalid algae, production or denominator
sample leaves only the decay.  Both are counted per particle, as are the
steps in which the particle crosses more than ``layer_fraction`` of its
model layer.

Units are SI, rates in s-1, temperatures in degrees Celsius inside the
kernels.  One kernel per settling law and form of the growth
(:data:`KERNEL_FUNCTIONS`): ``none`` has no production, ``npp`` divides the
production by the algae, ``npp_denom`` by a field of its own.

References
----------
- Kooi, van Nes, Scheffer and Koelmans (2017), Environ. Sci. Technol. 51,
  7963-7971, doi 10.1021/acs.est.6b04702.
- Lobelle et al. (2021), J. Geophys. Res. Oceans 126, e2020JC017098.
- Fischer et al. (2022), Biogeosciences 19, 2211-2234,
  doi 10.5194/bg-19-2211-2022.

**Settings** (:class:`Biofouling`, section ``modules.biofouling``).  Required:
``r_pl`` (m), ``rho_pl`` (kg m-3), ``surface_outcome: clamp_alive`` and
``bed_outcome`` (``clamp_alive``, ``to_settled``, ``to_retired``).  The algae
and, with ``growth: npp``, the production are read from the run's own output
(``algae_vars``, ``npp_vars``, ``npp_denom_vars``: one name each) or from one
auxiliary stream (``bgc_stream``, with the roles ``algae``, ``npp`` and, with
``npp_denom: true``, ``npp_denom``); temperature and salinity always come from
the run's own output (``temp_var``, ``salt_var``).  The rates ``m_a``, ``r20``
and ``mu_max`` are given in d-1.  The units of the algae and the production
come from their ``units`` attributes or from ``algae_units`` and ``npp_units``.
Every field must have a vertical dimension.  The module needs a 3-D z-level
run and refuses backward runs.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops, seawater
from kelp.api import (BackwardPolicy, Boundaries, FieldRequirement, KernelSpec, OuterGuard,
                      Outcome, Preflight, PropertySpec, Resources, SubstepGuard)
from kelp.api.preflight import START_SAMPLE_TEXT

__all__ = ["Biofouling", "KERNEL_FUNCTIONS", "LAWS", "MODULE_ID", "OUTER_STEP_LIMITS", "DAY",
           "K_BOLTZMANN", "PHI1_MID", "PHI1_SMALL", "PI",
           "T_OFFSET_KOOI", "X_MAX",
           "bf_cheng2009_none", "bf_cheng2009_npp", "bf_cheng2009_npp_denom",
           "bf_dietrich1982_none", "bf_dietrich1982_npp", "bf_dietrich1982_npp_denom",
           "bf_stokes_none", "bf_stokes_npp", "bf_stokes_npp_denom", "bf_w_term",
           "biofilm_geometry", "biofilm_substep", "encounter_kernel", "loss_rate", "phi1",
           "settle_cheng2009", "settle_dietrich1982", "settle_stokes"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["biofouling"]); the module draws nothing
MODULE_ID = 39

#: the Boltzmann constant, J K-1
K_BOLTZMANN = 1.380649e-23
#: degrees Celsius to kelvin in the Brownian term, as Lobelle et al. (2021) and Fischer et al.
#: (2022) code Kooi's Eq. 15 (0.01 K above the conversion of a kelvin field)
T_OFFSET_KOOI = 273.16
PI = 3.141592653589793
#: the branches of phi1: a series below PHI1_SMALL, the tanh form up to PHI1_MID, then directly
PHI1_SMALL = 1e-8
PHI1_MID = 0.5
#: the largest exponent of a sub-step
X_MAX = 30.0
#: seconds per day
DAY = 86400.0


# ---------------------------------------------------------------------------
# The fouled sphere
# ---------------------------------------------------------------------------


def biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a):
    """The radius (m) and density (kg m-3) ``(r_tot, rho_tot)`` of a sphere with ``a`` cells of
    volume ``v_a`` per square metre: Kooi et al. (2017) Eqs. 5-10 with the volume ratio
    ``phi = 3 v_a a / r_pl`` of film and plastic."""
    phi = 3.0 * v_a * a / r_pl
    return r_pl * ops.cbrt(1.0 + phi), (rho_pl + phi * rho_bf) / (1.0 + phi)


def settle_dietrich1982(r_tot, rho_tot, rho_w, nu, csf, powers):
    """The velocity (m/s, positive down) of the fouled sphere by the law of Dietrich (1982);
    a sphere has the shape factor ``csf = 1`` and the roundness ``powers = 6``."""
    return seawater.w_dietrich1982(2.0 * r_tot, (rho_tot - rho_w) / rho_w, nu, csf, powers)


def settle_stokes(r_tot, rho_tot, rho_w, nu):
    """The velocity (m/s, positive down) of the fouled sphere by Stokes' law."""
    return seawater.w_stokes(2.0 * r_tot, (rho_tot - rho_w) / rho_w, nu)


def settle_cheng2009(r_tot, rho_tot, rho_w, nu):
    """The velocity (m/s, positive down) of the fouled sphere by the law of Cheng (2009)."""
    return seawater.w_cheng2009(2.0 * r_tot, (rho_tot - rho_w) / rho_w, nu)


# ---------------------------------------------------------------------------
# The rates
# ---------------------------------------------------------------------------


def encounter_kernel(r_tot, r_a, t_c, mu, u_set, gamma):
    """The water volume (m3 s-1) in which a particle meets every cell: Brownian motion,
    differential settling at the speed ``u_set`` and shear, Kooi et al. (2017) Eqs. 14-15.

    ``r_a`` is the radius of a cell, ``t_c`` the temperature (degC), ``mu`` the dynamic viscosity
    (kg m-1 s-1) and ``gamma`` the shear rate (s-1)."""
    kt = K_BOLTZMANN * (t_c + T_OFFSET_KOOI)
    d_pl = kt / (6.0 * PI * mu * r_tot)
    d_a = kt / (6.0 * PI * mu * r_a)
    rs = r_tot + r_a
    return (4.0 * PI * (d_pl + d_a) * rs + 0.5 * PI * r_tot * r_tot * u_set
            + 1.3 * gamma * rs * rs * rs)


def loss_rate(t_c, m_a, r20, q10):
    """Grazing ``m_a`` plus respiration ``r20 q10^((T - 20)/10)`` (s-1), Kooi et al. (2017)
    Eq. 11, ``t_c`` in degC."""
    return m_a + r20 * ops.pow(q10, (t_c - 20.0) / 10.0)


def _rates_none(algae, algae_ok, algae_f, cells):
    """``(a_amb, mu_a, bgc_ok)`` without growth: the ambient cells (m-3) of the algae sample
    ``algae * algae_f`` (mmol m-3), 0 where it is negative or not valid; ``mu_a = 0``."""
    bgc_ok = algae_ok != 0.0
    c = ops.select(bgc_ok, ops.maximum(algae * algae_f, 0.0), 0.0)
    return c * cells, 0.0, bgc_ok


def _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f, denom, denom_ok, denom_f, mu_max,
               cells):
    """``(a_amb, mu_a, bgc_ok)`` with the growth rate ``mu_a`` = production over the denominator
    ``D``, clipped to ``[0, mu_max]`` and 0 where ``D`` is not positive.  A sample that is not
    valid gives no cells and no growth."""
    bgc_ok = (algae_ok != 0.0) & (npp_ok != 0.0) & (denom_ok != 0.0)
    c = ops.select(bgc_ok, ops.maximum(algae * algae_f, 0.0), 0.0)
    d = ops.select(bgc_ok, ops.maximum(denom * denom_f, 0.0), 0.0)
    pos = d > 0.0
    mu_a = ops.select(bgc_ok & pos,
                      ops.clip(npp * npp_f / ops.select(pos, d, 1.0), 0.0, mu_max), 0.0)
    return c * cells, mu_a, bgc_ok


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------


def phi1(x):
    """``(e^x - 1) / x`` without cancellation, ``x`` clipped at ``X_MAX``.

    For ``|x| <= 0.5`` through ``e^x - 1 = 2t / (1 - t)`` with ``t = tanh(x/2)``; ``1 + x/2``
    below 1e-8."""
    xc = ops.minimum(x, X_MAX)
    small = ops.abs(xc) < PHI1_SMALL
    mid = ops.abs(xc) <= PHI1_MID
    xs = ops.select(small, 1.0, xc)
    xm = ops.select(mid, xs, 0.5)
    t = ops.tanh(0.5 * xm)
    f_mid = 2.0 * t / ((1.0 - t) * xm)
    f_big = (ops.exp(xs) - 1.0) / xs
    return ops.select(small, 1.0 + 0.5 * xc, ops.select(mid, f_mid, f_big))


def biofilm_substep(a, h, lam, coll):
    """``a`` after ``h`` seconds of ``dA/dt = coll + lam A`` with both rates constant: exact, and
    not negative for ``a, coll >= 0``."""
    x = lam * h
    return a * ops.exp(ops.minimum(x, X_MAX)) + coll * h * phi1(x)


def _water(temp, temp_ok, salt, salt_ok, z, temp_offset, teos10):
    """``(ts_ok, t_c, rho_w, nu)``: whether the samples are usable, the temperature in degC, and
    the density and kinematic viscosity of the water.  Unusable samples are replaced by a
    harmless water whose results the caller drops."""
    ts_ok = seawater.ts_valid(temp, temp_ok, salt, salt_ok)
    t_c = ops.select(ts_ok, temp - temp_offset, seawater.T_SAFE)
    s = ops.select(ts_ok, salt, seawater.S_SAFE)
    rho_w, nu = seawater.state(t_c, s, z, teos10)
    return ts_ok, t_c, rho_w, nu


def _grow(a, held, r_tot, w, r_a, theta, mu, t_c, gamma, eps, a_amb, lam, h):
    """``a`` after one sub-step of ``h`` seconds, for a particle with the radius ``r_tot`` and
    the velocity ``w`` at its start.  ``held`` = 1 at the top of the column: a particle that
    would rise there has no settling encounter."""
    u_set = ops.select((held > 0.0) & (w < 0.0), 0.0, ops.abs(w))
    coll = eps * encounter_kernel(r_tot, r_a, t_c, mu, u_set, gamma) * a_amb / theta
    return biofilm_substep(a, h, lam, coll)


def _finish(ts_ok, bgc_ok, a, r_tot, rho_tot, w, bf_a, bf_r_tot, bf_rho_tot, bf_invalid_ts_steps,
            bf_invalid_bgc_steps, bf_layer_cross_steps, dt, layer_dz, layer_fraction):
    """The outputs of a kernel: the new state where the water is usable, else the old one with
    ``w = 0``, and the three counters (a biogeochemical sample counts only with usable water)."""
    bf_w = ops.select(ts_ok, w, 0.0)
    cross = ts_ok & (ops.abs(bf_w) * dt > layer_fraction * layer_dz)
    return (ops.select(ts_ok, a, bf_a), ops.select(ts_ok, r_tot, bf_r_tot),
            ops.select(ts_ok, rho_tot, bf_rho_tot), bf_w,
            bf_invalid_ts_steps + ops.select(ts_ok, 0.0, 1.0),
            bf_invalid_bgc_steps + ops.select(ts_ok, ops.select(bgc_ok, 0.0, 1.0), 0.0),
            bf_layer_cross_steps + ops.select(cross, 1.0, 0.0))


# ---------------------------------------------------------------------------
# The kernels of the law of Dietrich (1982)
# ---------------------------------------------------------------------------


def _body_dietrich1982(i, carry):
    """One sub-step: the carry with the new ``a``."""
    (a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps,
     a_amb, lam, h, csf, powers) = carry
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a)
    w = settle_dietrich1982(r_tot, rho_tot, rho_w, nu, csf, powers)
    a = _grow(a, held, r_tot, w, r_a, theta, mu, t_c, gamma, eps, a_amb, lam, h)
    return (a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps, a_amb,
            lam, h, csf, powers)


def _step_dietrich1982(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                       bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                       temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a, r_a,
                       theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10, layer_fraction,
                       csf, powers):
    """The step of a particle in the ambient cells ``a_amb`` (m-3) with the growth ``mu_a``."""
    ts_ok, t_c, rho_w, nu = _water(temp, temp_ok, salt, salt_ok, z, temp_offset, teos10)
    mu = nu * rho_w
    # on the bed no algae are met and none grow, whatever the velocity: C = 0, lam = -loss
    a_amb = ops.select(on_bed > 0.0, 0.0, a_amb)
    lam = ops.select(on_bed > 0.0, 0.0, mu_a) - loss_rate(t_c, m_a, r20, q10)
    held = ops.select(z <= z_top, 1.0, 0.0)
    h = dt / n_ode
    carry = (bf_a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps,
             a_amb, lam, h, csf, powers)
    a = ops.fori_loop(0, n_ode, _body_dietrich1982, carry)[0]
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a)
    w = settle_dietrich1982(r_tot, rho_tot, rho_w, nu, csf, powers)
    return _finish(ts_ok, bgc_ok, a, r_tot, rho_tot, w, bf_a, bf_r_tot, bf_rho_tot,
                   bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, dt, layer_dz,
                   layer_fraction)


def bf_dietrich1982_none(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                         bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                         temp_ok, salt, salt_ok, algae, algae_ok, r_pl, rho_pl, rho_bf, v_a, r_a,
                         theta, m_a, r20, q10, gamma, mu_max, eps, cells, z_top, temp_offset,
                         teos10, algae_f, layer_fraction, csf, powers):
    """``update_state`` without growth.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_none(algae, algae_ok, algae_f, cells)
    return _step_dietrich1982(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                              bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                              temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf,
                              v_a, r_a, theta, m_a, r20, q10, gamma, eps, z_top, temp_offset,
                              teos10, layer_fraction, csf, powers)


def bf_dietrich1982_npp(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                        bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                        temp_ok, salt, salt_ok, algae, algae_ok, npp, npp_ok, npp_f, r_pl, rho_pl,
                        rho_bf, v_a, r_a, theta, m_a, r20, q10, gamma, mu_max, eps, cells, z_top,
                        temp_offset, teos10, algae_f, layer_fraction, csf, powers):
    """``update_state`` with the growth ``npp / algae``.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f,
                                     algae, algae_ok, algae_f, mu_max, cells)
    return _step_dietrich1982(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                              bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                              temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf,
                              v_a, r_a, theta, m_a, r20, q10, gamma, eps, z_top, temp_offset,
                              teos10, layer_fraction, csf, powers)


def bf_dietrich1982_npp_denom(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                              bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                              temp_ok, salt, salt_ok, algae, algae_ok, npp, npp_ok, npp_f,
                              npp_denom, npp_denom_ok, denom_f, r_pl, rho_pl, rho_bf, v_a, r_a,
                              theta, m_a, r20, q10, gamma, mu_max, eps, cells, z_top, temp_offset,
                              teos10, algae_f, layer_fraction, csf, powers):
    """``update_state`` with the growth ``npp / npp_denom``.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f,
                                     npp_denom, npp_denom_ok, denom_f, mu_max, cells)
    return _step_dietrich1982(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                              bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                              temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf,
                              v_a, r_a, theta, m_a, r20, q10, gamma, eps, z_top, temp_offset,
                              teos10, layer_fraction, csf, powers)


# ---------------------------------------------------------------------------
# The kernels of the law of Stokes
# ---------------------------------------------------------------------------


def _body_stokes(i, carry):
    """One sub-step: the carry with the new ``a``."""
    (a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps,
     a_amb, lam, h) = carry
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a)
    w = settle_stokes(r_tot, rho_tot, rho_w, nu)
    a = _grow(a, held, r_tot, w, r_a, theta, mu, t_c, gamma, eps, a_amb, lam, h)
    return (a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps, a_amb,
            lam, h)


def _step_stokes(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot, bf_invalid_ts_steps,
                 bf_invalid_bgc_steps, bf_layer_cross_steps, temp, temp_ok, salt, salt_ok, a_amb,
                 mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a, r_a, theta, m_a, r20, q10, gamma, eps,
                 z_top, temp_offset, teos10, layer_fraction):
    """The step of a particle in the ambient cells ``a_amb`` (m-3) with the growth ``mu_a``."""
    ts_ok, t_c, rho_w, nu = _water(temp, temp_ok, salt, salt_ok, z, temp_offset, teos10)
    mu = nu * rho_w
    # on the bed no algae are met and none grow, whatever the velocity: C = 0, lam = -loss
    a_amb = ops.select(on_bed > 0.0, 0.0, a_amb)
    lam = ops.select(on_bed > 0.0, 0.0, mu_a) - loss_rate(t_c, m_a, r20, q10)
    held = ops.select(z <= z_top, 1.0, 0.0)
    h = dt / n_ode
    carry = (bf_a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps,
             a_amb, lam, h)
    a = ops.fori_loop(0, n_ode, _body_stokes, carry)[0]
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a)
    w = settle_stokes(r_tot, rho_tot, rho_w, nu)
    return _finish(ts_ok, bgc_ok, a, r_tot, rho_tot, w, bf_a, bf_r_tot, bf_rho_tot,
                   bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, dt, layer_dz,
                   layer_fraction)


def bf_stokes_none(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot, bf_invalid_ts_steps,
                   bf_invalid_bgc_steps, bf_layer_cross_steps, temp, temp_ok, salt, salt_ok, algae,
                   algae_ok, r_pl, rho_pl, rho_bf, v_a, r_a, theta, m_a, r20, q10, gamma, mu_max,
                   eps, cells, z_top, temp_offset, teos10, algae_f, layer_fraction):
    """``update_state`` without growth.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_none(algae, algae_ok, algae_f, cells)
    return _step_stokes(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                        bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                        temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a, r_a,
                        theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10,
                        layer_fraction)


def bf_stokes_npp(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot, bf_invalid_ts_steps,
                  bf_invalid_bgc_steps, bf_layer_cross_steps, temp, temp_ok, salt, salt_ok, algae,
                  algae_ok, npp, npp_ok, npp_f, r_pl, rho_pl, rho_bf, v_a, r_a, theta, m_a, r20,
                  q10, gamma, mu_max, eps, cells, z_top, temp_offset, teos10, algae_f,
                  layer_fraction):
    """``update_state`` with the growth ``npp / algae``.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f,
                                     algae, algae_ok, algae_f, mu_max, cells)
    return _step_stokes(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                        bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                        temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a, r_a,
                        theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10,
                        layer_fraction)


def bf_stokes_npp_denom(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                        bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                        temp_ok, salt, salt_ok, algae, algae_ok, npp, npp_ok, npp_f, npp_denom,
                        npp_denom_ok, denom_f, r_pl, rho_pl, rho_bf, v_a, r_a, theta, m_a, r20, q10,
                        gamma, mu_max, eps, cells, z_top, temp_offset, teos10, algae_f,
                        layer_fraction):
    """``update_state`` with the growth ``npp / npp_denom``.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f,
                                     npp_denom, npp_denom_ok, denom_f, mu_max, cells)
    return _step_stokes(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                        bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                        temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a, r_a,
                        theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10,
                        layer_fraction)


# ---------------------------------------------------------------------------
# The kernels of the law of Cheng (2009)
# ---------------------------------------------------------------------------


def _body_cheng2009(i, carry):
    """One sub-step: the carry with the new ``a``."""
    (a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps,
     a_amb, lam, h) = carry
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a)
    w = settle_cheng2009(r_tot, rho_tot, rho_w, nu)
    a = _grow(a, held, r_tot, w, r_a, theta, mu, t_c, gamma, eps, a_amb, lam, h)
    return (a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps, a_amb,
            lam, h)


def _step_cheng2009(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot, bf_invalid_ts_steps,
                    bf_invalid_bgc_steps, bf_layer_cross_steps, temp, temp_ok, salt, salt_ok, a_amb,
                    mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a, r_a, theta, m_a, r20, q10, gamma, eps,
                    z_top, temp_offset, teos10, layer_fraction):
    """The step of a particle in the ambient cells ``a_amb`` (m-3) with the growth ``mu_a``."""
    ts_ok, t_c, rho_w, nu = _water(temp, temp_ok, salt, salt_ok, z, temp_offset, teos10)
    mu = nu * rho_w
    # on the bed no algae are met and none grow, whatever the velocity: C = 0, lam = -loss
    a_amb = ops.select(on_bed > 0.0, 0.0, a_amb)
    lam = ops.select(on_bed > 0.0, 0.0, mu_a) - loss_rate(t_c, m_a, r20, q10)
    held = ops.select(z <= z_top, 1.0, 0.0)
    h = dt / n_ode
    carry = (bf_a, held, r_pl, rho_pl, rho_bf, v_a, r_a, theta, rho_w, nu, mu, t_c, gamma, eps,
             a_amb, lam, h)
    a = ops.fori_loop(0, n_ode, _body_cheng2009, carry)[0]
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a)
    w = settle_cheng2009(r_tot, rho_tot, rho_w, nu)
    return _finish(ts_ok, bgc_ok, a, r_tot, rho_tot, w, bf_a, bf_r_tot, bf_rho_tot,
                   bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, dt, layer_dz,
                   layer_fraction)


def bf_cheng2009_none(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                      bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                      temp_ok, salt, salt_ok, algae, algae_ok, r_pl, rho_pl, rho_bf, v_a, r_a,
                      theta, m_a, r20, q10, gamma, mu_max, eps, cells, z_top, temp_offset, teos10,
                      algae_f, layer_fraction):
    """``update_state`` without growth.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_none(algae, algae_ok, algae_f, cells)
    return _step_cheng2009(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                           bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                           temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a,
                           r_a, theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10,
                           layer_fraction)


def bf_cheng2009_npp(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                     bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp, temp_ok,
                     salt, salt_ok, algae, algae_ok, npp, npp_ok, npp_f, r_pl, rho_pl, rho_bf, v_a,
                     r_a, theta, m_a, r20, q10, gamma, mu_max, eps, cells, z_top, temp_offset,
                     teos10, algae_f, layer_fraction):
    """``update_state`` with the growth ``npp / algae``.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f,
                                     algae, algae_ok, algae_f, mu_max, cells)
    return _step_cheng2009(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                           bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                           temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a,
                           r_a, theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10,
                           layer_fraction)


def bf_cheng2009_npp_denom(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                           bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                           temp_ok, salt, salt_ok, algae, algae_ok, npp, npp_ok, npp_f, npp_denom,
                           npp_denom_ok, denom_f, r_pl, rho_pl, rho_bf, v_a, r_a, theta, m_a, r20,
                           q10, gamma, mu_max, eps, cells, z_top, temp_offset, teos10, algae_f,
                           layer_fraction):
    """``update_state`` with the growth ``npp / npp_denom``.

    Returns ``(bf_a, bf_r_tot, bf_rho_tot, bf_w, bf_invalid_ts_steps, bf_invalid_bgc_steps,
    bf_layer_cross_steps)``, the counters as whole numbers."""
    a_amb, mu_a, bgc_ok = _rates_npp(algae, algae_ok, algae_f, npp, npp_ok, npp_f,
                                     npp_denom, npp_denom_ok, denom_f, mu_max, cells)
    return _step_cheng2009(n_ode, dt, z, layer_dz, on_bed, bf_a, bf_r_tot, bf_rho_tot,
                           bf_invalid_ts_steps, bf_invalid_bgc_steps, bf_layer_cross_steps, temp,
                           temp_ok, salt, salt_ok, a_amb, mu_a, bgc_ok, r_pl, rho_pl, rho_bf, v_a,
                           r_a, theta, m_a, r20, q10, gamma, eps, z_top, temp_offset, teos10,
                           layer_fraction)


# ---------------------------------------------------------------------------
# The vertical velocity
# ---------------------------------------------------------------------------


def bf_w_term(bf_w, time_dir):
    """The particle's term of the vertical velocity, m/s, positive down."""
    return bf_w * time_dir


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (bf_dietrich1982_none, bf_dietrich1982_npp, bf_dietrich1982_npp_denom,
                    bf_stokes_none, bf_stokes_npp, bf_stokes_npp_denom, bf_cheng2009_none,
                    bf_cheng2009_npp, bf_cheng2009_npp_denom, bf_w_term)


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

#: the keys of the section, in the order of canonical_config
KEYS = ("r_pl", "rho_pl", "law", "rho_bf", "v_a", "a0", "m_a", "r20", "q10", "gamma", "mu_max",
        "collision_eff", "dt_ode", "basis", "growth", "algae_vars", "npp_vars", "npp_denom_vars",
        "bgc_stream", "npp_denom", "algae_units", "npp_units", "temp_var", "salt_var", "guard",
        "surface_outcome", "bed_outcome", "max_bgc_interval_s")
#: the settling laws
LAWS = ("dietrich1982", "stokes", "cheng2009")
GROWTHS = ("npp", "none")
#: basis -> algal cells per mmol: 12.011 mg C per mmol over 2726e-9 mg C per cell (Kooi et al.
#: 2017), 14.007 mg N per mmol over 356.04e-9 mg N per cell (Lobelle et al. 2021)
CELLS_PER_MMOL = MappingProxyType({"carbon": 12.011 / 2726e-9, "nitrogen": 14.007 / 356.04e-9})
#: the largest number of sub-steps of the biofilm in one step
N_ODE_MAX = 2 ** 31
#: the default largest record interval of the algae and production fields, s (five days)
MAX_BGC_INTERVAL_S = 432000.0
DEFAULT_LAYER_FRACTION = 0.5
#: (radius, limit): the longest outer step (s) without a warning for a sphere larger than radius (m)
OUTER_STEP_LIMITS = ((1e-4, 120.0), (1e-5, 600.0), (0.0, 3600.0))
#: the ``units`` attributes known without a key -> the factor to mmol m-3
CONC_UNITS = MappingProxyType({"mmol/m3": 1.0, "mmol m-3": 1.0, "mmol m**-3": 1.0,
                               "mmol m^-3": 1.0, "mol/m3": 1e3, "mol m-3": 1e3, "mol m**-3": 1e3,
                               "mol m^-3": 1e3})
#: the ``units`` attributes known without a key -> the factor to mmol m-3 s-1
RATE_UNITS = MappingProxyType({"molC/m3/s": 1e3, "mol/m3/s": 1e3, "mol m-3 s-1": 1e3,
                               "mol m**-3 s**-1": 1e3, "mmol/m3/s": 1.0, "mmol m-3 s-1": 1.0,
                               "mmol m**-3 s**-1": 1.0})
#: algae_units -> the factor to mmol m-3
EXPLICIT_CONC = MappingProxyType({"mmol_m3": 1.0, "mol_m3": 1e3})
#: npp_units -> the factor to mmol m-3 s-1
EXPLICIT_RATE = MappingProxyType({"mmol_m3_d": 1.0 / DAY, "mmol_m3_s": 1.0, "mol_m3_s": 1e3,
                                  "mol_m3_d": 1e3 / DAY, "mgC_m3_d": 1.0 / (12.011 * DAY)})
#: the stream name of the run's own output
PRIMARY = "primary"
SURFACE_OUTCOMES = ("clamp_alive",)
BED_OUTCOMES = ("clamp_alive", "to_settled", "to_retired")
#: the shape factor and the roundness of a sphere in the law of Dietrich (1982)
_SPHERE = MappingProxyType({"csf": 1.0, "powers": 6.0})
#: the numeric keys with their defaults (None: required), read in this order
_NUMBERS = MappingProxyType({
    "r_pl": None, "rho_pl": None, "rho_bf": 1388.0, "v_a": 2e-16, "a0": 0.0, "m_a": 0.39,
    "r20": 0.1, "q10": 2.0, "gamma": 2.0, "mu_max": 1.85, "collision_eff": 1.0, "dt_ode": 3600.0,
    "max_bgc_interval_s": MAX_BGC_INTERVAL_S})
#: the valid range of each numeric key
_RANGES = (
    ("r_pl", lambda x: 1e-7 <= x <= 1e-3, "in [1e-7, 1e-3] (m)"),
    ("rho_pl", lambda x: 0.0 < x <= 2000.0, "in (0, 2000] (kg m-3)"),
    ("rho_bf", lambda x: 1000.0 < x <= 2000.0, "in (1000, 2000] (kg m-3)"),
    ("v_a", lambda x: 0.0 < x <= 1e-12, "in (0, 1e-12] (m3)"),
    ("a0", lambda x: x >= 0.0, ">= 0 (m-2)"),
    ("m_a", lambda x: x >= 0.0, ">= 0 (d-1)"),
    ("r20", lambda x: x >= 0.0, ">= 0 (d-1)"),
    ("q10", lambda x: x > 0.0, "> 0"),
    ("gamma", lambda x: x >= 0.0, ">= 0 (s-1)"),
    ("mu_max", lambda x: x >= 0.0, ">= 0 (d-1)"),
    ("collision_eff", lambda x: 0.0 <= x <= 1.0, "in [0, 1]"),
    ("dt_ode", lambda x: 0.0 < x <= DAY, "in (0, 86400] (s)"),
    ("max_bgc_interval_s", lambda x: x > 0.0, "> 0 (s)"),
)

_N_TS, _N_BGC, _N_CROSS = "bf_invalid_ts_steps", "bf_invalid_bgc_steps", "bf_layer_cross_steps"
_STATE = ("bf_a", "bf_r_tot", "bf_rho_tot")
_COUNTERS = (_N_TS, _N_BGC, _N_CROSS)
#: the inputs of an update_state kernel, in the order of its arguments: _HEAD, the fields of the
#: growth, _TAIL and, for dietrich1982, the constants of _SPHERE
_HEAD = (("const_int.n_ode", "dt", "z", "layer_dz", "on_bed") + _STATE + _COUNTERS
         + tuple(f"{kind}.{role}" for role in ("temp", "salt", "algae")
                 for kind in ("field", "field_ok")))
_NPP = ("field.npp", "field_ok.npp", "const.npp_f")
_DENOM = ("field.npp_denom", "field_ok.npp_denom", "const.denom_f")
_TAIL = tuple(f"const.{name}" for name in (
    "r_pl", "rho_pl", "rho_bf", "v_a", "r_a", "theta", "m_a", "r20", "q10", "gamma", "mu_max",
    "eps", "cells", "z_top", "temp_offset", "teos10", "algae_f", "layer_fraction"))
#: law -> growth form -> the update_state kernel
_UPDATE = MappingProxyType({
    "dietrich1982": {"none": bf_dietrich1982_none, "npp": bf_dietrich1982_npp,
                     "npp_denom": bf_dietrich1982_npp_denom},
    "stokes": {"none": bf_stokes_none, "npp": bf_stokes_npp, "npp_denom": bf_stokes_npp_denom},
    "cheng2009": {"none": bf_cheng2009_none, "npp": bf_cheng2009_npp,
                  "npp_denom": bf_cheng2009_npp_denom}})


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value) -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) as a float."""
    if not _is_bool(value) and isinstance(value, numbers.Real) and math.isfinite(value):
        return float(value)
    raise ValueError(f"{key}: {value!r}; valid: a finite number")


def _unknown(where: str, raw: Mapping, valid) -> None:
    unknown = sorted(str(k) for k in raw if k not in valid)
    if unknown:
        raise ValueError(f"{where}unknown key{'s' if len(unknown) > 1 else ''} "
                         f"{', '.join(unknown)}; valid: {', '.join(valid)}")


def _choice(key: str, value, valid) -> str:
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"{key}: {value!r}; valid: {', '.join(valid)}")
    return value


def _name(key: str, value, valid: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _parse_numbers(raw: Mapping[str, Any]) -> Dict[str, float]:
    """The numeric keys as floats, every one finite before any range is read."""
    out = {}
    for key, default in _NUMBERS.items():
        if default is None and key not in raw:
            raise ValueError(f"{key} is required; valid: a finite number")
        out[key] = _real(key, raw.get(key, default))
    for key, ok, valid in _RANGES:
        if not ok(out[key]):
            raise ValueError(f"{key}: {out[key]!r}; valid: a finite number {valid}")
    return out


def _parse_outcomes(raw: Mapping[str, Any]) -> Tuple[str, str]:
    for key, valid in (("surface_outcome", SURFACE_OUTCOMES), ("bed_outcome", BED_OUTCOMES)):
        if key not in raw:
            raise ValueError(f"{key} is required; valid: {', '.join(valid)}")
    if raw["surface_outcome"] == "to_surfaced":
        raise ValueError("surface_outcome: to_surfaced; a surfaced particle stops fouling, and "
                         "fouling is what ends its floating; valid: clamp_alive")
    return (_choice("surface_outcome", raw["surface_outcome"], SURFACE_OUTCOMES),
            _choice("bed_outcome", raw["bed_outcome"], BED_OUTCOMES))


def _parse_guard(raw) -> Dict[str, Optional[float]]:
    """``{"w_max": m/s or None, "layer_fraction": c_w}``."""
    raw = {} if raw is None else raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"guard: {raw!r}; valid: a mapping with w_max and layer_fraction")
    _unknown("guard: ", raw, ("w_max", "layer_fraction"))
    w_max = raw.get("w_max")
    if w_max is not None:
        w_max = _real("guard.w_max", w_max)
        if not w_max > 0.0:
            raise ValueError(f"guard.w_max: {w_max!r}; valid: a finite number > 0 (m/s)")
    fraction = _real("guard.layer_fraction", raw.get("layer_fraction", DEFAULT_LAYER_FRACTION))
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"guard.layer_fraction: {fraction!r}; valid: a number in (0, 1]")
    return {"w_max": w_max, "layer_fraction": fraction}


def _one_variable(key: str, raw: Mapping[str, Any]) -> list:
    """The one variable name of ``key`` as a list; refuses anything else."""
    value = raw.get(key)
    if value is None:
        raise ValueError(f"{key} is required without bgc_stream; valid: a list of one variable "
                         "name, or bgc_stream")
    if isinstance(value, (list, tuple)) and len(value) > 1:
        raise ValueError(f"{key}: a list of variables needs an aux stream; valid: one name, or "
                         "bgc_stream")
    if not (isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], str)
            and value[0]):
        raise ValueError(f"{key}: {value!r}; valid: a list of one variable name, or bgc_stream")
    return [value[0]]


def _rate_keys(basis: str) -> Tuple[str, ...]:
    """The npp_units a basis takes: a mass of carbon says nothing about nitrogen."""
    return tuple(key for key in EXPLICIT_RATE if basis == "carbon" or key != "mgC_m3_d")


def _parse_fields(raw: Mapping[str, Any], growth: str, basis: str) -> Dict[str, Any]:
    """Where the algae, the production and its denominator come from, and their units keys (None:
    from the units attribute).  With ``growth: none`` the keys of the production are not read."""
    stream = raw.get("bgc_stream")
    npp = growth == "npp"
    out: Dict[str, Any] = {"bgc_stream": stream, "algae_vars": None, "npp_vars": None,
                           "npp_denom_vars": None, "npp_denom": False, "npp_units": None}
    if stream is not None:
        valid = "the name of a stream of data.aux_streams"
        if _name("bgc_stream", stream, valid) == PRIMARY:
            raise ValueError(f"bgc_stream: {stream!r}; valid: {valid}")
        for key in ("algae_vars", "npp_vars", "npp_denom_vars"):
            if key in raw:
                raise ValueError(f"{key}: the stream '{stream}' names the variables in "
                                 f"data.aux_streams.{stream}.variables; remove {key}")
    else:
        out["algae_vars"] = _one_variable("algae_vars", raw)
    out["algae_units"] = raw.get("algae_units")
    if out["algae_units"] is not None:
        _choice("algae_units", out["algae_units"], EXPLICIT_CONC)
    if not npp:
        return out
    if stream is None:
        out["npp_vars"] = _one_variable("npp_vars", raw)
        if raw.get("npp_denom_vars") is not None:
            out["npp_denom_vars"] = _one_variable("npp_denom_vars", raw)
    denom = raw.get("npp_denom", False)
    if not _is_bool(denom):
        raise ValueError(f"npp_denom: {denom!r}; valid: true, false")
    if denom and stream is None:
        raise ValueError("npp_denom: true reads the role npp_denom of the stream named by "
                         "bgc_stream; valid: npp_denom_vars on the run's own output")
    out["npp_denom"] = bool(denom)
    units = raw.get("npp_units")
    if units is not None:
        valid = _rate_keys(basis)
        if units == "mgC_m3_d" and basis != "carbon":
            raise ValueError(f"npp_units: mgC_m3_d needs basis: carbon; valid with basis: {basis}: "
                             f"{', '.join(valid)}")
        out["npp_units"] = _choice("npp_units", units, valid)
    return out


def _outer_step_limit(r_pl: float) -> float:
    """The longest outer step (s) without a warning for a sphere of radius ``r_pl`` (m)."""
    return next(limit for radius, limit in OUTER_STEP_LIMITS if r_pl > radius)


def _n_ode(dt: float, dt_ode: float) -> int:
    """The number of equal sub-steps, each at most ``dt_ode``, of a step ``dt`` (s, >= 0)."""
    ratio = dt / dt_ode
    n = max(1, math.ceil(ratio)) if math.isfinite(ratio) else math.inf
    if n > N_ODE_MAX:
        raise ValueError(f"dt_ode: {dt_ode:g} s gives {n} sub-steps per step of numerics.dt {dt:g} "
                         "s, above 2**31; valid: a dt_ode of at least |numerics.dt| / 2**31")
    return n


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class Biofouling:
    """Plastic spheres that grow a biofilm (``bf_a`` cells per square metre), with the radius,
    the density and the settling velocity that follow from it (the module docstring has the
    settings and the equations)."""
    name = "biofouling"
    version = "2"
    module_id = MODULE_ID

    def __init__(self, settings: Mapping[str, Any]) -> None:
        #: every key of the section with its value or default
        self.settings = dict(settings)

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Biofouling":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        _unknown("", raw, KEYS)
        settings: Dict[str, Any] = _parse_numbers(raw)
        settings["law"] = _choice("law", raw.get("law", LAWS[0]), LAWS)
        settings["basis"] = _choice("basis", raw.get("basis", "carbon"), CELLS_PER_MMOL)
        settings["growth"] = _choice("growth", raw.get("growth", "npp"), GROWTHS)
        settings.update(_parse_fields(raw, settings["growth"], settings["basis"]))
        for role in ("temp", "salt"):
            key = f"{role}_var"
            settings[key] = _name(key, raw.get(key, role), "a variable name of the run's dataset")
        settings["guard"] = _parse_guard(raw.get("guard"))
        settings["surface_outcome"], settings["bed_outcome"] = _parse_outcomes(raw)
        return cls({key: settings[key] for key in KEYS})

    def canonical_config(self) -> Dict[str, Any]:
        """Every key with its value or default (null: not set), without the keys of the form not
        in use: the variables with ``bgc_stream``, ``bgc_stream`` and ``npp_denom`` without it, the
        keys of the production with ``growth: none``."""
        if self.settings["bgc_stream"] is not None:
            omitted = {"algae_vars", "npp_vars", "npp_denom_vars"}
        else:
            omitted = {"bgc_stream", "npp_denom"}
        if self.settings["growth"] == "none":
            omitted |= {"npp_vars", "npp_denom_vars", "npp_denom", "npp_units"}
        return {key: list(value) if isinstance(value, list)
                else dict(value) if isinstance(value, dict) else value
                for key, value in self.settings.items() if key not in omitted}

    # --- the declaration -----------------------------------------------------------------------

    @property
    def _growth_form(self) -> str:
        """``"none"``, ``"npp"`` (the production over the algae) or ``"npp_denom"`` (over a field of
        its own)."""
        s = self.settings
        if s["growth"] == "none":
            return "none"
        return "npp_denom" if s["npp_denom"] or s["npp_denom_vars"] is not None else "npp"

    def _bgc_roles(self) -> Tuple[str, ...]:
        return {"none": ("algae",), "npp": ("algae", "npp"),
                "npp_denom": ("algae", "npp", "npp_denom")}[self._growth_form]

    def _source(self, role: str) -> Tuple[str, Optional[str]]:
        """``(stream, variable of the run's output or None)`` of a field role."""
        if role in ("temp", "salt"):
            return PRIMARY, self.settings[f"{role}_var"]
        stream = self.settings["bgc_stream"]
        return (PRIMARY, self.settings[f"{role}_vars"][0]) if stream is None else (stream, None)

    def _described(self, role: str) -> str:
        """``<role> (<variable>)`` or ``<role> (stream <name>)`` for a message."""
        stream, var = self._source(role)
        return f"{role} ({f'stream {stream}' if var is None else var})"

    def properties(self):
        """The biofilm and what follows from it at the end of each step, and the three counters.
        The release values follow from ``a0`` by the kernels' own geometry."""
        s = self.settings
        r_tot, rho_tot = biofilm_geometry(s["a0"], s["r_pl"], s["rho_pl"], s["rho_bf"], s["v_a"])
        count = dict(initial=0, units="1", scope="trajectory")
        return (
            PropertySpec("bf_a", "float64", initial=s["a0"], units="m-2",
                         long_name="algal cells attached per unit area of plastic surface"),
            PropertySpec("bf_r_tot", "float64", initial=float(r_tot), units="m",
                         long_name="radius of the fouled particle"),
            PropertySpec("bf_rho_tot", "float64", initial=float(rho_tot), units="kg m-3",
                         long_name="density of the fouled particle"),
            PropertySpec("bf_w", "float64", initial=0.0, units="m s-1",
                         long_name="settling velocity, positive down"),
            PropertySpec(_N_TS, "int32", long_name="steps with an invalid temperature or salinity "
                         "sample (no fouling, no settling)", **count),
            PropertySpec(_N_BGC, "int32", long_name="steps with an invalid algae or production "
                         "sample (decay only)", **count),
            PropertySpec(_N_CROSS, "int32", long_name="steps with |bf_w|·dt above layer_fraction "
                         "times the layer thickness", **count))

    def required_fields(self):
        """Temperature and salinity of the run's own output, and the algae, the production and its
        denominator from there or from ``bgc_stream``, each at the step start."""
        limit = self.settings["max_bgc_interval_s"]
        out = []
        for role in ("temp", "salt") + self._bgc_roles():
            stream, var = self._source(role)
            cadence = {} if role in ("temp", "salt") else {"warn_interval_s": limit}
            out.append(FieldRequirement(stream, role, "passive_step", source_var=var, **cadence))
        return tuple(out)

    def reads_ts_convention(self) -> bool:
        """The water's density and viscosity follow ``data.ts_convention``."""
        return True

    def resources(self) -> Resources:
        writes = ["velocity.vertical"]
        if self.settings["bed_outcome"] != "clamp_alive":
            writes.append("boundary.bottom")
        return Resources(writes=writes)

    def boundaries(self) -> Boundaries:
        return Boundaries(surface=Outcome[self.settings["surface_outcome"].upper()],
                          bottom=Outcome[self.settings["bed_outcome"].upper()])

    def backward_policy(self) -> BackwardPolicy:
        """REFUSE: a biofilm does not grow backward."""
        return BackwardPolicy.REFUSE

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        """The ``update_state`` kernel of the law and the growth form, and the vertical term."""
        form, law = self._growth_form, self.settings["law"]
        fields = {"none": (), "npp": _NPP, "npp_denom": _NPP + _DENOM}[form]
        sphere = tuple(f"const.{name}" for name in _SPHERE) if law == "dietrich1982" else ()
        return (KernelSpec("update_state", _UPDATE[law][form], _HEAD + fields + _TAIL + sphere,
                           _STATE + ("bf_w",) + _COUNTERS, statuses=("ALIVE",)),
                KernelSpec("vertical_velocity", bf_w_term, ("bf_w", "time_dir"), ("dw",)))

    # --- before the run --------------------------------------------------------------------------

    def _factor(self, context, role: str) -> float:
        """The factor of a field to mmol m-3 (``npp``: mmol m-3 s-1): from the units key when it
        is set, else from the units in effect.  The units are looked up in both cases."""
        if role == "npp":
            key, known, explicit = "npp_units", RATE_UNITS, EXPLICIT_RATE
            valid = _rate_keys(self.settings["basis"])
        else:
            key, known, explicit = "algae_units", CONC_UNITS, EXPLICIT_CONC
            valid = tuple(explicit)
        units = context.field_units(self._source(role)[0], role)
        if self.settings[key] is not None:
            return explicit[self.settings[key]]
        if units not in known:
            raise ValueError(f"the units {units!r} of {self._described(role)} are not known; "
                             f"valid: set {key} to {', '.join(valid[:-1])} or {valid[-1]}")
        return known[units]

    def _temp_offset(self, units: Optional[str]) -> float:
        try:
            return seawater.temp_offset(units)
        except ValueError:
            has = "no units attribute" if units is None else f"units {units!r}"
            raise ValueError(
                f"the temperature variable {self.settings['temp_var']} has {has}; valid: "
                f"{', '.join(seawater.TEMP_KELVIN + seawater.TEMP_CELSIUS)}") from None

    def preflight(self, context) -> Preflight:
        """The number of sub-steps, the units and the vertical dimension of every field, the
        guards, the run constants and the ``kelp info`` line."""
        s = self.settings
        z_top = context.z_top
        dz = float(context.dz_min(z_top, float(np.max(context.depth))))
        n_ode = _n_ode(abs(float(context.dt)), s["dt_ode"])
        factors = {role: self._factor(context, role) for role in self._bgc_roles()}
        temp_units = context.field_units(PRIMARY, "temp")
        temp_offset = self._temp_offset(temp_units)
        seawater.check_salinity(context.field_units(PRIMARY, "salt"), s["salt_var"])
        for role in ("temp", "salt") + self._bgc_roles():
            if not context.field_has_depth(self._source(role)[0], role):
                raise ValueError(
                    f"{self._described(role)} has no vertical dimension; the module samples it at "
                    "the particle's depth and does not spread a surface or column field over the "
                    "water column; valid: a 3-D variable")
        constants = {
            "r_pl": s["r_pl"], "rho_pl": s["rho_pl"], "rho_bf": s["rho_bf"], "v_a": s["v_a"],
            "r_a": ops.cbrt(0.75 * s["v_a"] / PI), "theta": 4.0 * PI * s["r_pl"] * s["r_pl"],
            "m_a": s["m_a"] / DAY, "r20": s["r20"] / DAY, "q10": s["q10"], "gamma": s["gamma"],
            "mu_max": s["mu_max"] / DAY, "eps": s["collision_eff"],
            "cells": CELLS_PER_MMOL[s["basis"]], "n_ode": float(n_ode), "z_top": z_top,
            "temp_offset": temp_offset,
            "teos10": 1.0 if context.ts_convention == "teos10" else 0.0,
            "algae_f": factors["algae"], "layer_fraction": s["guard"]["layer_fraction"]}
        if s["growth"] == "npp":
            constants["npp_f"] = factors["npp"]
            # without a denominator of its own the production is divided by the algae
            constants["denom_f"] = factors.get("npp_denom", factors["algae"])
        if s["law"] == "dietrich1982":
            constants.update(_SPHERE)
        limit = _outer_step_limit(s["r_pl"])
        substep, outer = self._layer_guards(context, dz)
        outer = (OuterGuard(
            "biofilm-depth coupling", limit,
            "the biofilm is updated once per step at the step-start depth; for spheres of radius "
            f"{s['r_pl']:g} m a step longer than {limit:g} s misplaces the first dive by more "
            "than about 1 %"),) + outer
        return Preflight(substep_guards=substep, outer_guards=outer, constants=constants,
                         notes=(self._note(n_ode, limit, temp_units, context.ts_convention,
                                           factors),),
                         metadata={"dz_min_m": dz, "outer_step_limit_s": limit})

    def _layer_guards(self, context, dz: float):
        """The layer-crossing guards ``(sub-step, outer)`` at the speed ``guard.w_max``; none
        without it."""
        w_max, fraction = self.settings["guard"]["w_max"], self.settings["guard"]["layer_fraction"]
        if w_max is None or not math.isfinite(dz):
            return (), ()
        bound = fraction * dz / w_max
        detail = f"c_w·Δz_min / guard.w_max = {fraction:g}·{dz:g} m / {w_max:g} m/s"
        substep = ((SubstepGuard("layer crossing", bound, "warn", detail),)
                   if context.az_enabled else ())
        return substep, (OuterGuard("layer crossing", bound, f"{detail}; {START_SAMPLE_TEXT}"),)

    def _note(self, n_ode: int, limit: float, temp_units: Optional[str], convention: str,
              factors: Mapping[str, float]) -> str:
        """The ``kelp info`` line."""
        s = self.settings
        w_max = s["guard"]["w_max"]
        fields = []
        for role, factor in factors.items():
            stream, var = self._source(role)
            source = f"stream {stream} role {role}" if var is None else var
            fields.append(f"{role} {source} (factor {float(factor)!r})")
        return (f"law {s['law']}, growth {s['growth']}, n_ode {n_ode} (dt_ode {s['dt_ode']:g} s); "
                f"outer step limit {limit:g} s; guard w_max "
                f"{'none' if w_max is None else f'{w_max:g} m/s'}, layer_fraction "
                f"{s['guard']['layer_fraction']:g}; temp {s['temp_var']} [{temp_units}], salt "
                f"{s['salt_var']} ({convention}); {', '.join(fields)}")

    # --- the run ---------------------------------------------------------------------------------

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> Optional[str]:
        """The run-log line with the totals of the three counters so far."""
        n_ts, n_bgc, n_cross = (int(np.sum(arrays[name], dtype=np.int64)) for name in _COUNTERS)
        return (f"biofouling: {n_ts} particle-steps with invalid temperature or salinity so far "
                f"(no fouling, no settling), {n_bgc} with an invalid BGC sample so far (decay "
                f"only), {n_cross} with a layer crossing so far")

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the settings in their own units, the sources and factors of the
        fields, the limits and the outcomes.  The fields name the variables of the run's output or
        the stream, never both; the production only with ``growth: npp``."""
        s, constants = self.settings, preflight.constants
        npp = s["growth"] == "npp"
        out: Dict[str, Any] = {"law": s["law"], "growth": s["growth"],
                               "n_ode": int(constants["n_ode"])}
        out.update((key, s[key]) for key in ("r_pl", "rho_pl", "rho_bf", "v_a", "a0", "m_a", "r20",
                                             "q10", "gamma", "mu_max", "collision_eff", "dt_ode",
                                             "basis"))
        if s["bgc_stream"] is None:
            out["algae_var"] = s["algae_vars"][0]
            if npp:
                out["npp_var"] = s["npp_vars"][0]
                out["npp_denom_var"] = (s["npp_denom_vars"] or s["algae_vars"])[0]
        else:
            out["bgc_stream"] = s["bgc_stream"]
            if npp:
                out["npp_denom"] = "on" if s["npp_denom"] else "off"
        out["algae_factor"] = float(constants["algae_f"])
        if npp:
            out["npp_factor"] = float(constants["npp_f"])
            out["npp_denom_factor"] = float(constants["denom_f"])
        out.update(temp_var=s["temp_var"], salt_var=s["salt_var"],
                   temp_offset=float(constants["temp_offset"]))
        if constants["teos10"]:
            out["ts_convention"] = "teos10"
        w_max = s["guard"]["w_max"]
        out.update(outer_step_limit_s=float(preflight.metadata["outer_step_limit_s"]),
                   guard_w_max="none" if w_max is None else w_max,
                   guard_layer_fraction=s["guard"]["layer_fraction"],
                   surface_outcome=s["surface_outcome"], bed_outcome=s["bed_outcome"],
                   n_sub=int(run.n_sub), dt_sub_s=float(run.dt_sub),
                   dz_min_m=float(preflight.metadata["dz_min_m"]))
        if s["max_bgc_interval_s"] != MAX_BGC_INTERVAL_S:
            out["max_bgc_interval_s"] = s["max_bgc_interval_s"]
        return {f"biofouling_{key}": value for key, value in out.items()}
