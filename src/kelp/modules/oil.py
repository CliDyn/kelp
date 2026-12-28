"""Oil: a slick that drifts at the sea surface, evaporates, and is mixed into the water by waves.

A particle is a parcel of oil with a mass.  It is released at the sea surface as part of the slick
(status ``SURFACED`` with the reason ``SURFACE_HIT``, depth 0); in a 3-D run breaking waves can
turn it into a droplet in the water (``ALIVE``), which rises and may join the slick again.

Processes and their sources
===========================

- **Evaporation** of the slick, up to the evaporable fraction ``f_max``:
  ``fingas_log``, the logarithmic law of Fingas (2004) with the mass percentage
  ``pct_d`` distilled at 180 degC; or ``medslik``, the law of MEDSLIK-II (De Dominicis et al.
  2013, after Mackay and Matsugu 1973 and Reed 1989) with the vapour pressure ``p0_bar``, the
  slick thickness ``film_m`` and the 10-m wind.
- **Evaporation by boiling fractions** (``fractions``, with an oil record that has distillation
  cuts): seven volatile fractions leave the slick each at its own rate, the residue stays, and no
  ``f_max`` is needed.  The mass transfer is that of Mackay and Matsugu (1973) with the slick
  thickness ``film_m``, its length along the wind ``slick_diam_m`` and a wind of at least 1 m/s;
  the fractions evaporate from their mixture by Raoult's law (Jones 1997, Lehr et al. 2002); the
  vapour pressures are those of Lyman, Reehl and Rosenblatt (1982) with the shift of Thomson
  (1946), the molar masses and densities those of Riazi (2005).  These formulas were taken from
  the public source code of PyGNOME and adios_db, not from the articles.  The density of the oil
  follows its composition.  Water in the slick does not slow the evaporation, and ``film_m`` stays
  as it is set: the thickness is the largest uncertainty of this law.
- **Entrainment** by breaking waves (3-D): the rate of Li et al. (2017) as given by Roehrs et al.
  (2018, Eqs. 1-6), from the significant wave height, the wave period and the 10-m wind; the
  intrusion depth of Delvigne and Sweeney (1988), 1.15 to 1.85 wave heights.  Without a wave
  stream, ``sea_state: jonswap_from_wind`` takes the fetch-limited sea of Carter (1982).
- **Rise** of a droplet: Tkalich and Chan (2002), or the harmonic form of Johansen (2000) as given
  by Nordam et al. (2019).
- **Wind drag** on the slick: the fraction ``windage`` of the 10-m wind.  Where the ``stokes``
  module adds the Stokes drift the default is 0.02, without it 0.03 (Roehrs et al. 2018, pp.
  1585-1586).
- **Ice** (``ice_ramp: true``): the slick moves with the ice by the factor ``alpha = clip((A -
  0.3)/0.5, 0, 1)`` of the ice concentration ``A`` (Nordam et al. 2019).  The wind drag belongs
  to the drift in the water: at every integrator stage the velocity is ``(1 - alpha)·(current +
  wind drag + Stokes drift) + alpha·(ice velocity)``.  A droplet in the water feels neither the
  wind drag nor the ice.
- **A real oil** (``record``): the density and the viscosity follow the water temperature by the
  fits of an oil record (:mod:`kelp.modules.oil_record`).  The viscosity grows with the evaporated
  fraction ``F`` by ``exp(4 F)`` (De Dominicis et al. 2013, Eq. B7).  They act on the entrainment
  and on the rise in the same step.  The density changes with ``F`` only by the law ``fractions``,
  and a slick below its pour point is counted, not stopped.
- **Emulsification**, with an oil record only: from the evaporated fraction ``f_bull`` on, the slick
  takes up water, at a rate that grows with the wind, up to the content ``y_max`` (Mackay 1980 as
  in De Dominicis et al. 2013, Eq. B15); the emulsion has the density of the mixture and the
  viscosity of Mooney (1951, their Eq. B14).

Masses are kept as whole multiples of a quantum (``mass_quantum_kg``), so that the mass of the
particles and the evaporated mass always add up exactly: ``oil_q0`` holds the released mass in
quanta and ``oil_mass`` is ``oil_q0`` times the quantum at the release.

Configuration (``modules.oil``)::

    rho_kgm3: 880.0             # density, (600, 1100) kg m-3
    mu_pas: 0.05                # dynamic viscosity, > 0 Pa s
    sigma_ow: 0.022             # oil-water interfacial tension, (0.001, 0.1) N m-1
    # record: medium.json       # an oil record (adios_db JSON) in place of the three numbers above;
    #                           # relative to the folder of the configuration file
    temp_var: temp              # required: variables of the run's own output
    salt_var: salt
    evaporation: fingas_log     # fingas_log | medslik | fractions (with a record) | none
    pct_d: 18.0                 # %, required for fingas_log without a record; replaces a record's
    f_max: 0.6                  # (0, 1], required with fingas_log and medslik
    # p0_bar: 0.05              # bar, required with medslik
    # film_m: 1.0e-3            # m, required with medslik and fractions
    # slick_diam_m: 100.0       # m, with fractions: length of the slick along the wind
    # write_fractions: false    # with fractions: oil_c1 ... oil_c7 in the trajectory output
    # vertical: true            # droplets in the water; default: true in 3-D, false in 2-D
    # entrainment: true         # default: as vertical
    sea_state: waves            # waves | jonswap_from_wind
    fetch_m: 170000.0           # m (jonswap_from_wind)
    period_kind: tp             # tp | tm02 | tm01: the period role of the wave stream
    sigma_log10: 0.4            # width of the droplet sizes, [0.1, 1]
    rise_law: tkalich           # tkalich | johansen2000
    # windage: 0.02             # [0, 0.1]; default 0.02 with the stokes module, 0.03 without
    # stokes_attribution: fitted_with_stokes   # required with stokes and an explicit windage
    ice_ramp: false             # needs ice_stream
    # emulsification: true      # with a record only, and the default there
    # y_max, f_bull             # overrides of a record's values
    particle_mass_kg: 1.0       # kg per particle, where the seed file has no weight column
    # mass_max_kg: 2.0          # the largest release mass; required with a weight column
    # mass_quantum_kg: 1.2e-7   # default mass_max_kg * 2**-24
    # atmos_stream, waves_stream, ice_stream: names of data.aux_streams entries
    dt_vert_s: 60.0             # s, the sub-step of the droplet rise
    max_forcing_interval_h: 6.0 # wind or wave records further apart than this give a warning
    ice_max_interval_d: 1.0     # the same for the ice records
    # seed: 7                   # default: numerics.diffusion.seed

The oil starts at the sea surface: a release depth other than 0 is refused.  Beached oil stays
beached: a run with ``numerics.beaching.resuspension`` other than ``never`` is refused.  A backward
run is defined for the surface slick only (``vertical: false``); its weathering is frozen.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
import sys
import warnings
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops, seawater
from kelp.api import (BackwardPolicy, Boundaries, FieldRequirement, KernelSpec, Outcome,
                      Preflight, PropertySpec, Resources, RunShape)
from kelp.modules.oil_record import N_FRACTIONS, OilRecord, read_record

__all__ = ["KERNEL_FUNCTIONS", "KEYS", "MODULE_ID", "Oil", "oil_book_column",
           "oil_book_column_ice", "oil_book_surface", "oil_book_surface_ice", "oil_entrain",
           "oil_entrain_ice", "oil_ice_lock", "oil_init_mass", "oil_init_mu", "oil_init_q0",
           "oil_init_rho", "oil_init_status", "oil_stage2_v1_column", "oil_stage2_v1_surface",
           "oil_stage2_v2_column", "oil_stage2_v2_surface", "oil_stage2_v3_column",
           "oil_stage2_v3_surface", "oil_w_term", "oil_wind_drag"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["oil"]): the low 16 bits of its draws' codes
MODULE_ID = 37


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def oil_init_status():
    """The initial state of the slick: ``SURFACED`` (6) with the reason ``SURFACE_HIT`` (3)."""
    return (6, 3)


def oil_init_q0(oil_mass, q):
    """The release mass in quanta: ``oil_mass / q`` rounded to a whole number (half to even)."""
    return ops.rint(oil_mass / q)


def oil_init_mass(oil_mass, q):
    """The release mass rounded to a whole number of quanta, kg: ``oil_q0 * q`` bit for bit."""
    return ops.rint(oil_mass / q) * q


def oil_init_rho(rho15):
    """The density of a record's oil at the release: its value at 15 degC, kg m-3."""
    return rho15


def oil_init_mu(mu15):
    """The viscosity of a record's oil at the release: its value at 15 degC, Pa s."""
    return mu15


# --- the drift of the slick: wind drag and ice ---

#: the ice concentration where the slick starts to follow the ice, and the width of the ramp to
#: the concentration where it follows it fully (Nordam et al. 2019)
ICE_LO = 0.3
ICE_SPAN = 0.5


def oil_wind_drag(status, time_dir, u10, v10, u10_ok, v10_ok, alpha_w):
    """``(du, dv, fail)``: the slick (``SURFACED``) moves with ``alpha_w`` times the 10-m wind
    beside the current (Roehrs et al. 2018, p. 1587).  Everywhere else, and where the wind is
    missing, the term is exactly +0.0; ``fail = 1`` where the wind is missing over the slick (a
    droplet in the water does not need it)."""
    ok = (u10_ok != 0) & (v10_ok != 0)
    on = status == 6   # 6 = SURFACED
    f = time_dir * alpha_w
    return (ops.select(on & ok, f * u10, 0.0), ops.select(on & ok, f * v10, 0.0),
            ops.select(on & (ok == 0), 1, 0))


def oil_ice_lock(lock_conc, lock_conc_ok, lock_uv_ok):
    """The share ``alpha = clip((A - 0.3)/0.5, 0, 1)`` of the ice velocity in the velocity of the
    slick at a stage, from the ice concentration ``A`` there (Nordam et al. 2019).  A sample is
    valid with a concentration, and above 0.3 also with an ice velocity (an ice model masks its
    velocity in open water); without a valid sample or an ice velocity ``alpha`` is +0.0: the
    slick drifts as in open water."""
    k = ops.clip((lock_conc - ICE_LO) / ICE_SPAN, 0.0, 1.0)
    valid = (lock_conc_ok != 0) & ((lock_conc <= ICE_LO) | (lock_uv_ok != 0))
    return ops.select(valid & (lock_uv_ok != 0), k, 0.0)


# --- the weathering and the entrainment rate at the start of a step ---------------------------
#
# Statuses in the kernels: 1 ALIVE (a droplet in the water), 6 SURFACED (the slick).

FINGAS_D = 0.165            # Fingas (2004): % per ln(minute) and % distilled at 180 degC ...
FINGAS_T = 0.045            # ... and per degC ...
FINGAS_T0 = 15.0            # ... from 15 degC
MED_C = 12.0                # De Dominicis et al. (2013) Table 2: decay with the evaporated fraction
MED_R = 8.2e-5              # gas constant, bar m3 mol-1 K-1
MED_VMOL = 2.0e-4           # molar volume, m3 mol-1
MED_C1 = 8.0e-4             # evaporation rate, m s-1
MED_GAMMA = 0.78            # exponent of the wind in km h-1 (Mackay and Matsugu 1973)
MEDSLIK_N_SUB = 4           # Runge-Kutta sub-steps per step
ZERO_CELSIUS = 273.15       # K
JONSWAP_HS = 0.0016         # Carter (1982): the wave height, growing with the fetch ...
JONSWAP_HS_CAP = 0.243      # ... and of the fully developed sea
JONSWAP_TP = 0.286          # the same for the period
JONSWAP_TP_CAP = 8.134
HS_MAX = 100.0              # m: a larger wave height is no usable sample
TP_MIN = 0.1                # s: a shorter period is no usable sample
BREAK_C = 0.032             # Roehrs et al. (2018) Eq. 2: the breaking fraction ...
BREAK_U0 = 5.0              # ... above this wind, m s-1
LI_A = 4.604e-10            # Li et al. (2017), Roehrs et al. (2018) Eq. 1: the rate, s-1 ...
LI_WE = 1.805               # ... with the Weber number ...
LI_OH = -1.023              # ... and the Ohnesorge number
D50_R = 1.791               # Li et al. (2017), Roehrs et al. (2018) Eq. 12: the median diameter
D50_OH = 0.460
D50_WE = -0.518
RE_SWITCH = 50.0            # Tkalich and Chan (2002) Eq. 13
JOHANSEN_C = 1.054          # Johansen (2000), Nordam et al. (2019) Eq. 8b


def _water(temp, temp_ok, salt, salt_ok, z, teos10, temp_offset):
    """``(ts_ok, rho_w, nu, t)`` at a particle: whether its sample is usable, the density and the
    viscosity of the water, its temperature in degC.  An unusable sample is replaced by a finite
    water; what depends on it is discarded by the caller."""
    ts_ok = seawater.ts_valid(temp, temp_ok, salt, salt_ok)
    t = ops.select(ts_ok, temp - temp_offset, seawater.T_SAFE)
    s = ops.select(ts_ok, salt, seawater.S_SAFE)
    rho_w, nu = seawater.state(t, s, z, teos10)
    return ts_ok, rho_w, nu, t


def _wind(u10, v10, u10_ok, v10_ok):
    """``(wind_ok, speed)`` of the 10-m wind at a particle; the speed is 0 without a usable wind."""
    wind_ok = (u10_ok != 0.0) & (v10_ok != 0.0)
    return wind_ok, ops.select(wind_ok, ops.sqrt(u10 * u10 + v10 * v10), 0.0)


def _fingas(f, t, pct_d, dt, f_max):
    """The evaporated fraction after ``dt`` seconds at ``t`` degC: ``F = B ln(1 + minutes)`` of
    Fingas (2004), continued from the present ``f`` (no exposure clock), at most ``f_max``;
    ``f`` where ``B <= 0`` (cold water and few light components)."""
    b = (FINGAS_D * pct_d + FINGAS_T * (t - FINGAS_T0)) / 100.0
    pos = b > 0.0
    bs = ops.select(pos, b, 1.0)
    f_new = ops.minimum(f + bs * ops.log(1.0 + (dt / 60.0) * ops.exp(-f / bs)), f_max)
    return ops.select(pos, f_new, f)


def _medslik_rate(u10, t, p0_bar, film_m):
    """``k`` (s-1) of ``dF/dt = k (1 - F) exp(-12 F)``: De Dominicis et al. (2013) Eqs. B2-B4 for
    a slick ``film_m`` thick; 0 in a calm."""
    h = ops.select(film_m > 0.0, film_m, 1.0)
    km = MED_C1 * ops.pow(3.6 * u10, MED_GAMMA)
    return km / h * p0_bar * MED_VMOL / (MED_R * (t + ZERO_CELSIUS))


def _medslik(f, k, dt, f_max):
    """The evaporated fraction after ``dt`` seconds at the rate ``k``, at most ``f_max``: four
    Runge-Kutta sub-steps in ``y = exp(12 F)``, for which ``dy/dt = k (12 - ln y)``.  No slope is
    below 0, so a thin slick with a huge ``k`` ends at ``f_max``."""
    h = dt / MEDSLIK_N_SUB
    y0 = ops.exp(MED_C * f)
    y = y0
    for _ in range(MEDSLIK_N_SUB):
        k1 = k * ops.maximum(MED_C - ops.log(y), 0.0)
        k2 = k * ops.maximum(MED_C - ops.log(y + 0.5 * h * k1), 0.0)
        k3 = k * ops.maximum(MED_C - ops.log(y + 0.5 * h * k2), 0.0)
        k4 = k * ops.maximum(MED_C - ops.log(y + h * k3), 0.0)
        y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return ops.minimum(f + (ops.log(y) - ops.log(y0)) / MED_C, f_max)


def _evaporation(f, surf, ts_ok, wind_ok, t, u10, dt, evap_scheme, pct_d, f_max, p0_bar, film_m):
    """The evaporated fraction at the step end.  ``f`` keeps its bits in a droplet, without a
    usable temperature and salinity and, for MEDSLIK, without a usable wind."""
    fingas = _fingas(f, t, pct_d, dt, f_max)
    medslik = _medslik(f, _medslik_rate(u10, t, p0_bar, film_m), dt, f_max)
    f_new = ops.select(evap_scheme == 1.0, fingas,
                       ops.select((evap_scheme == 2.0) & wind_ok, medslik, f))
    return ops.select(surf & ts_ok, f_new, f)


def _masses(surf, f, oil_q0, q, oil_mass, oil_mass_evap):
    """``(oil_mass, oil_mass_evap)`` of the slick, both whole quanta that add up to ``oil_q0``;
    a droplet keeps its bits.  The evaporated quanta follow from the fraction itself, never from
    a sum of increments, and ``minimum`` keeps them at or below ``oil_q0`` where the ``+ 0.5``
    is rounded up."""
    e = ops.minimum(ops.floor(oil_q0 * f + 0.5), oil_q0)
    return (ops.select(surf, (oil_q0 - e) * q, oil_mass),
            ops.select(surf, e * q, oil_mass_evap))


def _sea_state(u10, hs, hs_ok, per, per_ok, jonswap, fetch):
    """``(hs, tp, sea_ok)``: the sample of the waves, or with ``jonswap`` the fetch-limited sea of
    Carter (1982) from the 10-m wind (a calm sea of 0 m and 1 s without wind and in a wind too
    weak for a period of 0.1 s, below 0.12 m/s); an unusable sea state is replaced by that calm
    sea."""
    pos = u10 > 0.0
    u = ops.select(pos, ops.maximum(u10, 1e-3), 1.0)
    x = seawater.G * fetch / (u * u)
    hs_j = ops.minimum(JONSWAP_HS_CAP, JONSWAP_HS * ops.sqrt(x)) * u * u / seawater.G
    tp_j = ops.minimum(JONSWAP_TP_CAP, JONSWAP_TP * ops.cbrt(x)) * u / seawater.G
    own = jonswap != 0.0
    waves = pos & (tp_j >= TP_MIN)
    h = ops.select(own, ops.select(waves, hs_j, 0.0), hs)
    p = ops.select(own, ops.select(waves, tp_j, 1.0), per)
    ok = ((hs_ok != 0.0) & (per_ok != 0.0) & ops.isfinite(h) & ops.isfinite(p)
          & (h >= 0.0) & (h <= HS_MAX) & (p >= TP_MIN))
    return ops.select(ok, h, 0.0), ops.select(ok, p, 1.0), ok


def _li_rate(rho_w, rho_o, mu_o, sigma_ow, hs, tp, u10):
    """``(rate, d50, d_o)``: the entrainment rate (s-1) of Li et al. (2017) with the breaking
    fraction ``0.032 (U10 - 5)/Tp``, the volume median droplet diameter and the largest stable one
    (m); Roehrs et al. (2018) Eqs. 1-5 and 12.  The rate is 0 at winds up to 5 m/s and for oil
    that is not lighter than the water, where the diameters are finite stand-ins."""
    lighter = rho_w > rho_o
    d_o = 4.0 * ops.sqrt(sigma_ow / (ops.select(lighter, rho_w - rho_o, 1.0) * seawater.G))
    we = rho_w * seawater.G * hs * d_o / sigma_ow
    oh = mu_o / ops.sqrt(rho_o * sigma_ow * d_o)
    f_bw = ops.select(u10 > BREAK_U0, BREAK_C * (u10 - BREAK_U0) / tp, 0.0)
    rate = ops.select(lighter, LI_A * ops.pow(we, LI_WE) * ops.pow(oh, LI_OH) * f_bw, 0.0)
    rough = we > 0.0
    d50 = (d_o * D50_R * ops.pow(1.0 + 10.0 * oh, D50_OH)
           * ops.pow(ops.select(rough, we, 1.0), D50_WE))
    return rate, ops.select(rough, d50, d_o), d_o


def _signed(w_abs, delta):
    """``w_abs`` with the sign of ``delta``."""
    return ops.select(delta < 0.0, -w_abs, w_abs)


def _rise(d, rho_o, rho_w, nu, johansen):
    """The vertical velocity (m s-1, positive down) of a droplet of diameter ``d``: Stokes' law up
    to a Reynolds number of 50 and a constant drag coefficient above (Tkalich and Chan 2002), or
    with ``johansen`` the harmonic form of Johansen (2000)."""
    delta = seawater.excess_density(rho_o, rho_w)
    w_s = seawater.w_stokes(d, delta, nu)
    w_n = _signed(ops.sqrt(8.0 / 3.0 * seawater.G * ops.abs(delta) * d), delta)
    tkalich = ops.select(d * ops.abs(w_s) / nu <= RE_SWITCH, w_s, w_n)
    w_1 = ops.abs(w_s)
    w_2 = JOHANSEN_C * ops.sqrt(d * seawater.G * ops.abs(delta))
    s = w_1 + w_2
    moves = s > 0.0
    harmonic = ops.select(moves, w_1 * w_2 / ops.select(moves, s, 1.0), 0.0)
    return ops.select(johansen != 0.0, _signed(harmonic, delta), tkalich)


def _stage2_v1(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok,
               per, per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, n_ts, n_wind,
               n_light, n_pour, teos10, temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m,
               entrain, jonswap, fetch, johansen, wind_used, q, rho_o, mu_o, sigma_ow):
    """One step of oil with fixed properties: :func:`_step` in the water of the particle
    (:func:`_water`)."""
    ts_ok, rho_w, nu, t = _water(temp, temp_ok, salt, salt_ok, z, teos10, temp_offset)
    wind_ok, speed = _wind(u10, v10, u10_ok, v10_ok)
    f = _evaporation(oil_f_evap, status == 6, ts_ok, wind_ok, t, speed, dt, evap_scheme, pct_d,
                     f_max, p0_bar, film_m)
    return _step(
        dt, status, ts_ok, rho_w, nu, wind_ok, speed, hs, hs_ok, per, per_ok, oil_d, oil_mass,
        oil_q0, oil_mass_evap, f, n_ts, n_wind, n_light, n_pour, entrain, jonswap, fetch, johansen,
        wind_used, q, rho_o, mu_o, sigma_ow)


def _step(dt, status, ts_ok, rho_w, nu, wind_ok, speed, hs, hs_ok, per, per_ok, oil_d, oil_mass,
          oil_q0, oil_mass_evap, f, n_ts, n_wind, n_light, n_pour, entrain, jonswap, fetch,
          johansen, wind_used, q, rho_o, mu_o, sigma_ow):
    """One step of oil from the samples, the water, the wind (:func:`_wind`) and the state at the
    step start: the entrainment rate and the rise velocity, then the masses from the evaporated
    fraction ``f`` at the step end, then the counters.

    Returns the seven outputs of the surface kernel and the six more of the column kernel.  The
    rate is 0 in a droplet and the rise velocity 0 in the slick; the sea state and the two
    diameters are those at the particle, read only for the slick."""
    surf = status == 6
    alive = status == 1

    h, p, sea_ok = _sea_state(speed, hs, hs_ok, per, per_ok, jonswap, fetch)
    rate, d50, d_o = _li_rate(rho_w, rho_o, mu_o, sigma_ow, h, p, speed)
    rate = ops.select(surf & ts_ok & wind_ok & sea_ok, rate, 0.0)
    w = ops.select(alive & ts_ok, _rise(oil_d, rho_o, rho_w, nu, johansen), 0.0)

    mass, evap = _masses(surf, f, oil_q0, q, oil_mass, oil_mass_evap)

    n_ts = n_ts + ops.select(ts_ok, 0.0, ops.select(surf | alive, 1.0, 0.0))
    n_wind = n_wind + ops.select(wind_ok, 0.0, ops.select(surf & (wind_used != 0.0), 1.0, 0.0))
    n_light = n_light + ops.select(surf & (entrain != 0.0) & ts_ok & (rho_o >= rho_w), 1.0, 0.0)
    return (mass, evap, f, n_ts, n_wind, n_light, n_pour,
            w, rate, h, d50, d_o, ops.select(sea_ok, 1.0, 0.0))


def oil_stage2_v1_surface(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok,
                          hs, hs_ok, per, per_ok, oil_mass, oil_q0, oil_mass_evap, oil_f_evap,
                          n_ts, n_wind, n_light, n_pour, teos10, temp_offset, evap_scheme, pct_d,
                          f_max, p0_bar, film_m, entrain, jonswap, fetch, johansen, wind_used, q,
                          rho_o, mu_o, sigma_ow):
    """The step of a run without entrainment: ``(oil_mass, oil_mass_evap, oil_f_evap)`` and the
    four counters (:func:`_stage2_v1`)."""
    (mass, evap, f, c_ts, c_wind, c_light, c_pour, _w, _rate, _h, _d50, _d_o,
     _sea_ok) = _stage2_v1(
        dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok, per,
        per_ok, 0.0, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, n_ts, n_wind, n_light, n_pour,
        teos10, temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m, entrain, jonswap, fetch,
        johansen, wind_used, q, rho_o, mu_o, sigma_ow)
    return (mass, evap, f, c_ts, c_wind, c_light, c_pour)


def oil_stage2_v1_column(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok,
                         hs, hs_ok, per, per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap,
                         oil_f_evap, n_ts, n_wind, n_light, n_pour, teos10, temp_offset,
                         evap_scheme, pct_d, f_max, p0_bar, film_m, entrain, jonswap, fetch,
                         johansen, wind_used, q, rho_o, mu_o, sigma_ow):
    """The step of a run with entrainment: the outputs of the surface kernel, then ``(oil_w,
    oil_q_ent, oil_hs, oil_d50, oil_d_o, oil_sea_ok)`` (:func:`_stage2_v1`)."""
    return _stage2_v1(
        dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok, per,
        per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, n_ts, n_wind, n_light, n_pour,
        teos10, temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m, entrain, jonswap, fetch,
        johansen, wind_used, q, rho_o, mu_o, sigma_ow)


# --- entrainment by breaking waves, the droplet, and the counts of the resolved step ---

#: the intrusion depth of the droplets in wave heights: 1.5 -/+ 0.35 (Delvigne and Sweeney 1988)
BAND_LO = 1.15
BAND_HI = 1.85
#: m, the smallest droplet of a draw
D_MIN = 1.0e-6


def oil_w_term(oil_w, time_dir):
    """The droplet's term of the vertical velocity, m s-1, positive down."""
    return oil_w * time_dir


def _entrain(status0, reason0, g, release_g, oil_q_ent, open_water, oil_hs, dt, seed, real_id, pid,
             module_id, z_top, z_bot):
    """The proposal ``(status, reason, z)`` of entrainment (Roehrs et al. 2018 Eq. 6).

    A particle that was in the slick at the step start, ``SURFACED`` (6) with ``SURFACE_HIT`` (3),
    and was released before this step proposes ``ALIVE`` (1) with the reason ``NONE`` (0) where
    ``u1 < 1 - exp(-oil_q_ent * open_water * dt)``, else ``NO_CHANGE`` (0).  Its depth is uniform
    in 1.15 to 1.85 wave heights, the interval clipped to the column at the end of the step.
    ``u1`` and ``u2`` (the depth) are the two uniforms of one draw of the stream ``entrain`` (1),
    keyed by the global step ``g``."""
    u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, ops.comp_code(0, 1, module_id))
    owned = (status0 == 6) & (reason0 == 3) & (g > release_g)
    fire = owned & (u1 < 1.0 - ops.exp(-oil_q_ent * open_water * dt))
    a = ops.clip(BAND_LO * oil_hs, z_top, z_bot)
    b = ops.clip(BAND_HI * oil_hs, a, z_bot)
    return (ops.select(fire, 1, 0), 0, a + (b - a) * u2)


def oil_entrain(status0, reason0, g, release_g, oil_q_ent, oil_hs, dt, seed, real_id, pid,
                module_id, z_top, z_bot):
    """Entrainment of a run without ice (:func:`_entrain`)."""
    return _entrain(status0, reason0, g, release_g, oil_q_ent, 1.0, oil_hs, dt, seed, real_id, pid,
                    module_id, z_top, z_bot)


def oil_entrain_ice(status0, reason0, g, release_g, oil_q_ent, oil_hs, dt, seed, real_id, pid,
                    module_id, z_top, z_bot, ice_conc, ice_conc_ok):
    """Entrainment where the ice damps the waves (:func:`_entrain`): the rate is multiplied by the
    open-water fraction ``1 - ice_conc`` at the end of the step, by 1 without a usable sample."""
    open_water = ops.select(ice_conc_ok != 0.0, ops.clip(1.0 - ice_conc, 0.0, 1.0), 1.0)
    return _entrain(status0, reason0, g, release_g, oil_q_ent, open_water, oil_hs, dt, seed,
                    real_id, pid, module_id, z_top, z_bot)


def _joined_water(status0, reason0, status):
    """The slick particle of the step start was entrained in this step: its proposal won."""
    return (status0 == 6) & (reason0 == 3) & (status == 1)


def _droplet(entered, status, oil_d, oil_d50, oil_d_o, sigma_ln, seed, real_id, pid, g, module_id):
    """The droplet diameter after the step, m: a fresh log-normal draw around the volume median
    ``oil_d50``, between 1 um and the largest stable diameter ``oil_d_o``, for a particle that
    ``entered`` the water in this step; the old one in the water; 0 in every other status.  The
    normal number comes from the stream ``droplet_d`` (2), keyed by the global step ``g``."""
    normal = ops.rng_normal(seed, real_id, pid, g, ops.comp_code(0, 2, module_id))
    # both diameters are 0 in a particle that was never in the slick at a step start
    median = ops.select(oil_d50 > 0.0, oil_d50, 1e-3)
    largest = ops.select(oil_d_o >= D_MIN, oil_d_o, 1.0)
    fresh = ops.clip(ops.exp(ops.log(median) + sigma_ln * normal), D_MIN, largest)
    return ops.select(entered, fresh, ops.select(status == 1, oil_d, 0.0))


def _plus(n, on):
    """``n + 1`` where ``on``."""
    return n + ops.select(on, 1.0, 0.0)


def _book(status0, reason0, status, reason, sea_invalid, ice_invalid, n_ent, n_surf, n_beach,
          n_sea, n_ice):
    """The five counters after the resolution of a step, from the pair ``(status0, reason0)`` at
    the step start and the resolved pair: entrained, surfaced, stranded (``BEACHED``, 2), and the
    unusable sea states and ice samples of the slick."""
    slick = status0 == 6
    return (_plus(n_ent, _joined_water(status0, reason0, status)),
            _plus(n_surf, (status0 == 1) & (status == 6) & (reason == 3)),
            _plus(n_beach, ((status0 == 1) | slick) & (status == 2)),
            _plus(n_sea, slick & sea_invalid),
            _plus(n_ice, slick & ice_invalid))


def _ice_missing(status, ice_conc_ok, ice_conc, ice_end_all_masked):
    """No usable ice sample at the end of the step: none at all, or a concentration on the ramp
    without any ice velocity around the particle.  A particle that left the domain (``OUTSIDE``,
    3) has no position to sample at and is not one of them."""
    return (status != 3) & ((ice_conc_ok == 0.0)
                            | ((ice_conc > ICE_LO) & (ice_end_all_masked != 0.0)))


def _sea_missing(status, oil_sea_ok, ice_conc_ok, ice_conc):
    """No usable sea state where the end of the step has no ice: waves missing under ice are
    expected and not counted, nor is a particle that left the domain."""
    return (status != 3) & (oil_sea_ok == 0.0) & ((ice_conc_ok == 0.0) | (ice_conc <= 0.0))


def oil_book_surface(status0, status, n_ent, n_surf, n_beach, n_sea, n_ice):
    """The counters of a run without entrainment and without ice: only strandings (:func:`_book`;
    the reasons 0 stand for "neither entrained nor surfaced")."""
    return _book(status0, 0, status, 0, False, False, n_ent, n_surf, n_beach, n_sea, n_ice)


def oil_book_surface_ice(status0, status, ice_conc, ice_conc_ok, ice_end_all_masked, n_ent, n_surf,
                         n_beach, n_sea, n_ice):
    """The counters of a run with ice and without entrainment (:func:`_book`)."""
    return _book(status0, 0, status, 0, False,
                 _ice_missing(status, ice_conc_ok, ice_conc, ice_end_all_masked),
                 n_ent, n_surf, n_beach, n_sea, n_ice)


def oil_book_column(status0, reason0, status, reason, oil_sea_ok, oil_d, oil_d50, oil_d_o, seed,
                    real_id, pid, g, module_id, sigma_ln, n_ent, n_surf, n_beach, n_sea, n_ice):
    """``oil_d`` and the counters of a run with entrainment and without ice (:func:`_droplet`,
    :func:`_book`)."""
    d = _droplet(_joined_water(status0, reason0, status), status, oil_d, oil_d50, oil_d_o,
                 sigma_ln, seed, real_id, pid, g, module_id)
    return (d,) + _book(status0, reason0, status, reason, oil_sea_ok == 0.0, False, n_ent, n_surf,
                        n_beach, n_sea, n_ice)


def oil_book_column_ice(status0, reason0, status, reason, oil_sea_ok, oil_d, oil_d50, oil_d_o,
                        seed, real_id, pid, g, module_id, sigma_ln, ice_conc, ice_conc_ok,
                        ice_end_all_masked, n_ent, n_surf, n_beach, n_sea, n_ice):
    """``oil_d`` and the counters of a run with entrainment and ice (:func:`_droplet`,
    :func:`_book`)."""
    d = _droplet(_joined_water(status0, reason0, status), status, oil_d, oil_d50, oil_d_o,
                 sigma_ln, seed, real_id, pid, g, module_id)
    return (d,) + _book(status0, reason0, status, reason,
                        _sea_missing(status, oil_sea_ok, ice_conc_ok, ice_conc),
                        _ice_missing(status, ice_conc_ok, ice_conc, ice_end_all_masked),
                        n_ent, n_surf, n_beach, n_sea, n_ice)


# --- the oil of a record: its state in the water and the emulsion -------------------------------

EVAP_VISCOSITY = 4.0        # De Dominicis et al. (2013) Eq. B7: growth with the evaporated fraction
MOONEY_A = 2.5              # Mooney (1951), De Dominicis et al. (2013) Eq. B14: the viscosity ...
MOONEY = 0.65               # ... of an emulsion
EMUL_K = 1.6e-6             # De Dominicis et al. (2013) Eq. B15: the uptake of water, s-1


def _oil_state(t, f, y, rho_w, rho_oil, nu_a, nu_k):
    """``(rho, mu)`` at ``t`` degC of oil of the density ``rho_oil`` of which the fraction ``f`` has
    evaporated and that holds the water content ``y``: the viscosity by the fit of the record times
    ``exp(4 f)`` and Mooney's factor, the density of the mixture with the water."""
    t_k = t + ZERO_CELSIUS
    mu_oil = rho_oil * nu_a * ops.exp(nu_k / t_k)
    mu = mu_oil * ops.exp(EVAP_VISCOSITY * f) * ops.exp(MOONEY_A * y / (1.0 - MOONEY * y))
    return (1.0 - y) * rho_oil + y * rho_w, mu


def _emulsify(y, f, u10, dt, y_max, f_bull, takes_up):
    """The water content after ``dt`` seconds of ``dY/dt = K (U10 + 1)**2 (1 - Y/y_max)``, exact for
    a constant wind; ``y`` keeps its bits without ``takes_up``, below the onset ``f_bull`` and for
    an oil that forms no emulsion (``y_max = 0``)."""
    forms = y_max > 0.0
    top = ops.select(forms, y_max, 1.0)
    rate = EMUL_K * (u10 + 1.0) * (u10 + 1.0)
    y_new = top - (top - y) * ops.exp(-rate * dt / top)
    return ops.select(takes_up & forms & (f >= f_bull), y_new, y)


def _stage2_v2(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok,
               per, per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, oil_y, oil_rho,
               oil_mu, n_ts, n_wind, n_light, n_pour, teos10, temp_offset, evap_scheme, pct_d,
               f_max, p0_bar, film_m, entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b,
               nu_a, nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify):
    """One step of a record's oil that evaporates as a whole: :func:`_record_step` with the density
    of the record's line and the fraction of :func:`_evaporation`."""
    ts_ok, rho_w, nu, t = _water(temp, temp_ok, salt, salt_ok, z, teos10, temp_offset)
    wind_ok, speed = _wind(u10, v10, u10_ok, v10_ok)
    f = _evaporation(oil_f_evap, status == 6, ts_ok, wind_ok, t, speed, dt, evap_scheme, pct_d,
                     f_max, p0_bar, film_m)
    return _record_step(
        dt, status, ts_ok, rho_w, nu, t, wind_ok, speed, hs, hs_ok, per, per_ok, oil_d, oil_mass,
        oil_q0, oil_mass_evap, oil_f_evap, f, oil_y, oil_rho, oil_mu, n_ts, n_wind, n_light, n_pour,
        entrain, jonswap, fetch, johansen, wind_used, q, rho_a + rho_b * (t + ZERO_CELSIUS), nu_a,
        nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify)


def _record_step(dt, status, ts_ok, rho_w, nu, t, wind_ok, speed, hs, hs_ok, per, per_ok, oil_d,
                 oil_mass, oil_q0, oil_mass_evap, oil_f_evap, f, oil_y, oil_rho, oil_mu, n_ts,
                 n_wind, n_light, n_pour, entrain, jonswap, fetch, johansen, wind_used, q, rho_oil,
                 nu_a, nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify):
    """One step of a record's oil.  Its density and viscosity come first, from the present water,
    the density ``rho_oil`` of the oil without water and the evaporated fraction ``oil_f_evap`` and
    the water content of the step start, and :func:`_step` runs with them in the same water and with
    the fraction ``f`` of the step end.  The water content grows from the fraction of the step
    start too, so weathering acts on the entrainment one step later.  Without a usable temperature
    and salinity the oil keeps its density and viscosity bit for bit.

    Returns the outputs of :func:`_step`, then ``(oil_y, oil_rho, oil_mu)``."""
    surf = status == 6
    rho, mu = _oil_state(t, oil_f_evap, oil_y, rho_w, rho_oil, nu_a, nu_k)
    use = (surf | (status == 1)) & ts_ok
    rho = ops.select(use, rho, oil_rho)
    mu = ops.select(use, mu, oil_mu)

    y = _emulsify(oil_y, oil_f_evap, speed, dt, y_max, f_bull,
                  (emulsify != 0.0) & surf & wind_ok)
    n_pour = n_pour + ops.select(surf & ts_ok & (t < pour_c), 1.0, 0.0)
    return _step(
        dt, status, ts_ok, rho_w, nu, wind_ok, speed, hs, hs_ok, per, per_ok, oil_d, oil_mass,
        oil_q0, oil_mass_evap, f, n_ts, n_wind, n_light, n_pour, entrain, jonswap, fetch, johansen,
        wind_used, q, rho, mu, sigma_ow) + (y, rho, mu)


def oil_stage2_v2_surface(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok,
                          hs, hs_ok, per, per_ok, oil_mass, oil_q0, oil_mass_evap, oil_f_evap,
                          oil_y, oil_rho, oil_mu, n_ts, n_wind, n_light, n_pour, teos10,
                          temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m, entrain, jonswap,
                          fetch, johansen, wind_used, q, rho_a, rho_b, nu_a, nu_k, sigma_ow, y_max,
                          f_bull, pour_c, emulsify):
    """The step of a record's oil without entrainment: the outputs of
    :func:`oil_stage2_v1_surface`, then ``(oil_y, oil_rho, oil_mu)`` (:func:`_stage2_v2`)."""
    (mass, evap, f, c_ts, c_wind, c_light, c_pour, _w, _rate, _h, _d50, _d_o, _sea_ok, y, rho,
     mu) = _stage2_v2(
        dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok, per,
        per_ok, 0.0, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, oil_y, oil_rho, oil_mu, n_ts,
        n_wind, n_light, n_pour, teos10, temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m,
        entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b, nu_a, nu_k, sigma_ow, y_max,
        f_bull, pour_c, emulsify)
    return (mass, evap, f, c_ts, c_wind, c_light, c_pour, y, rho, mu)


def oil_stage2_v2_column(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok,
                         hs, hs_ok, per, per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap,
                         oil_f_evap, oil_y, oil_rho, oil_mu, n_ts, n_wind, n_light, n_pour, teos10,
                         temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m, entrain, jonswap,
                         fetch, johansen, wind_used, q, rho_a, rho_b, nu_a, nu_k, sigma_ow, y_max,
                         f_bull, pour_c, emulsify):
    """The step of a record's oil with entrainment: the outputs of :func:`oil_stage2_v1_column`,
    then ``(oil_y, oil_rho, oil_mu)`` (:func:`_stage2_v2`)."""
    return _stage2_v2(
        dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok, per,
        per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, oil_y, oil_rho, oil_mu, n_ts,
        n_wind, n_light, n_pour, teos10, temp_offset, evap_scheme, pct_d, f_max, p0_bar, film_m,
        entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b, nu_a, nu_k, sigma_ow, y_max,
        f_bull, pour_c, emulsify)


# --- the oil of a record by boiling fractions ----------------------------------------------------
#
# Seven volatile fractions, numbered from the lightest, with the boiling points tb_0 + i tb_step
# (K), and a residue that does not evaporate.  c1 ... c7 and w_res are masses over the released
# mass.  The formulas were taken from the public source code of PyGNOME and adios_db, not from the
# articles named beside them.

GAS_R = 8.314462618         # gas constant, J mol-1 K-1
ATMOSPHERE = 101325.0       # Pa
RESIDUE_DENSITY = 1050.0    # kg m-3
RESIDUE_MOLAR_MASS = 0.8    # kg mol-1
MASS_K = 0.0048 * 1.380277  # Mackay and Matsugu (1973): the mass transfer, m s-1 ...
MASS_K_U = 0.78             # ... with the wind ...
MASS_K_X = -1.0 / 9.0       # ... and the length of the slick along it
WATER_MOLAR_MASS = 0.018    # kg mol-1
WIND_MIN = 1.0              # m s-1: the oil evaporates in a calm as at this wind
TRACE = 1e-200              # a mass, over the released one, that counts as nothing left


def fraction_density(tb):
    """The density (kg m-3) of a fraction that boils at ``tb`` K, by the characterization factor of
    Watson with the value 11.8 (Riazi 2005)."""
    return 1000.0 * ops.cbrt(1.8 * tb) / 11.8


def fraction_molar_mass(tb):
    """The molar mass (kg mol-1) of a fraction that boils at ``tb`` K, below 1070 K (Riazi 2005)."""
    x = 49.677 * (6.98291 - ops.log(1070.0 - tb))
    return 1e-3 * x * ops.sqrt(x)


def fraction_vapour_pressure(tb, t_k):
    """The vapour pressure (Pa) at ``t_k`` K of a fraction that boils at ``tb`` K: Antoine's
    equation with the constants of Lyman et al. (1982) and the shift ``0.19 tb - 18`` of Thomson
    (1946)."""
    shift = 0.19 * tb - 18.0
    d = tb - shift
    return ATMOSPHERE * ops.exp((4.4036 + ops.log(tb)) * d * d / (0.97 * tb)
                                * (1.0 / d - 1.0 / (t_k - shift)))


def _fraction_rate(tb, t_k, u10, film_m, slick_diam_m):
    """``a`` (mol m-3 s-1) of ``dc/dt = -a v c`` of a fraction, ``v`` the molar volume of the whole
    oil: the mass transfer of Mackay and Matsugu (1973) in a wind of at least 1 m/s, over a slick
    ``film_m`` thick and ``slick_diam_m`` long, driven by the vapour pressure of the fraction."""
    k = (MASS_K * ops.pow(ops.maximum(u10, WIND_MIN), MASS_K_U) * ops.pow(slick_diam_m, MASS_K_X)
         * ops.cbrt(WATER_MOLAR_MASS / fraction_molar_mass(tb)))
    return k * fraction_vapour_pressure(tb, t_k) / (film_m * GAS_R * t_k)


def _mixture(c1, c2, c3, c4, c5, c6, c7, w_res, tb_0, tb_step):
    """``(mass, volume, moles)`` of the oil per released kg, the residue included: the volume of the
    densities :func:`fraction_density` (m3) and the amount (mol).  Where nothing is left it is an
    oil of the heaviest fraction alone, so that the ratios of the three stay finite."""
    light = w_res + c1 + c2 + c3 + c4 + c5 + c6
    h7 = ops.select(light + c7 > TRACE, c7, 1.0)
    tb2 = tb_0 + tb_step
    tb3 = tb_0 + 2.0 * tb_step
    tb4 = tb_0 + 3.0 * tb_step
    tb5 = tb_0 + 4.0 * tb_step
    tb6 = tb_0 + 5.0 * tb_step
    tb7 = tb_0 + 6.0 * tb_step
    volume = (w_res / RESIDUE_DENSITY + c1 / fraction_density(tb_0) + c2 / fraction_density(tb2)
              + c3 / fraction_density(tb3) + c4 / fraction_density(tb4)
              + c5 / fraction_density(tb5) + c6 / fraction_density(tb6)
              + h7 / fraction_density(tb7))
    moles = (w_res / RESIDUE_MOLAR_MASS + c1 / fraction_molar_mass(tb_0)
             + c2 / fraction_molar_mass(tb2) + c3 / fraction_molar_mass(tb3)
             + c4 / fraction_molar_mass(tb4) + c5 / fraction_molar_mass(tb5)
             + c6 / fraction_molar_mass(tb6) + h7 / fraction_molar_mass(tb7))
    return light + h7, volume, moles


def _fractions_density(c1, c2, c3, c4, c5, c6, c7, rho_line, w_res, tb_0, tb_step, volume0):
    """The density (kg m-3) of the oil without water: that of the record's line, ``rho_line``, times
    the density of the present mixture over that of the released one, ``1/volume0``."""
    mass, volume, _moles = _mixture(c1, c2, c3, c4, c5, c6, c7, w_res, tb_0, tb_step)
    return rho_line * (volume0 * mass / volume)


def _decay(c1, c2, c3, c4, c5, c6, c7, a1, a2, a3, a4, a5, a6, a7, x):
    """The fractions after the exposure ``x`` (m3 s mol-1)."""
    return (c1 * ops.exp(-a1 * x), c2 * ops.exp(-a2 * x), c3 * ops.exp(-a3 * x),
            c4 * ops.exp(-a4 * x), c5 * ops.exp(-a5 * x), c6 * ops.exp(-a6 * x),
            c7 * ops.exp(-a7 * x))


def _fractions(c1, c2, c3, c4, c5, c6, c7, f, t_k, u10, dt, rho_line, w_res, tb_0, tb_step,
               volume0, film_m, slick_diam_m):
    """``(c1, ..., c7, f)`` after ``dt`` seconds at ``t_k`` K: every fraction evaporates by Raoult's
    law from the mixture (Jones 1997, Lehr et al. 2002), ``dc_i/dt = -a_i v(c) c_i`` with the molar
    volume ``v`` of the whole oil.  Two exponentials, the second with the molar volume in the
    middle of the step: exact for a constant ``v``, of second order, and no fraction grows or falls
    below 0 at any step.  ``f`` is the evaporated fraction, never less than it was."""
    a1 = _fraction_rate(tb_0, t_k, u10, film_m, slick_diam_m)
    a2 = _fraction_rate(tb_0 + tb_step, t_k, u10, film_m, slick_diam_m)
    a3 = _fraction_rate(tb_0 + 2.0 * tb_step, t_k, u10, film_m, slick_diam_m)
    a4 = _fraction_rate(tb_0 + 3.0 * tb_step, t_k, u10, film_m, slick_diam_m)
    a5 = _fraction_rate(tb_0 + 4.0 * tb_step, t_k, u10, film_m, slick_diam_m)
    a6 = _fraction_rate(tb_0 + 5.0 * tb_step, t_k, u10, film_m, slick_diam_m)
    a7 = _fraction_rate(tb_0 + 6.0 * tb_step, t_k, u10, film_m, slick_diam_m)
    scale = volume0 * rho_line
    _mass, volume, moles = _mixture(c1, c2, c3, c4, c5, c6, c7, w_res, tb_0, tb_step)
    d1, d2, d3, d4, d5, d6, d7 = _decay(c1, c2, c3, c4, c5, c6, c7, a1, a2, a3, a4, a5, a6, a7,
                                        0.5 * dt * (volume / scale / moles))
    _mass, volume, moles = _mixture(d1, d2, d3, d4, d5, d6, d7, w_res, tb_0, tb_step)
    n1, n2, n3, n4, n5, n6, n7 = _decay(c1, c2, c3, c4, c5, c6, c7, a1, a2, a3, a4, a5, a6, a7,
                                        dt * (volume / scale / moles))
    left = w_res + (n1 + n2 + n3 + n4 + n5 + n6 + n7)
    return n1, n2, n3, n4, n5, n6, n7, ops.maximum(f, 1.0 - left)


def _stage2_v3(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok,
               per, per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, oil_y, oil_rho,
               oil_mu, oil_c1, oil_c2, oil_c3, oil_c4, oil_c5, oil_c6, oil_c7, n_ts, n_wind,
               n_light, n_pour, teos10, temp_offset, film_m, entrain, jonswap, fetch, johansen,
               wind_used, q, rho_a, rho_b, nu_a, nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify,
               w_res, tb_0, tb_step, volume0, slick_diam_m):
    """One step of a record's oil that evaporates by boiling fractions: :func:`_record_step` with
    the density of the mixture at the step start (:func:`_fractions_density`) and the fraction of
    :func:`_fractions`.  The fractions keep their bits in a droplet and without a usable
    temperature, salinity or wind.

    Returns the outputs of :func:`_record_step`, then the seven fractions."""
    ts_ok, rho_w, nu, t = _water(temp, temp_ok, salt, salt_ok, z, teos10, temp_offset)
    wind_ok, speed = _wind(u10, v10, u10_ok, v10_ok)
    t_k = t + ZERO_CELSIUS
    rho_line = rho_a + rho_b * t_k
    n1, n2, n3, n4, n5, n6, n7, f_new = _fractions(
        oil_c1, oil_c2, oil_c3, oil_c4, oil_c5, oil_c6, oil_c7, oil_f_evap, t_k, speed, dt,
        rho_line, w_res, tb_0, tb_step, volume0, film_m, slick_diam_m)
    on = (status == 6) & ts_ok & wind_ok
    rho_oil = _fractions_density(oil_c1, oil_c2, oil_c3, oil_c4, oil_c5, oil_c6, oil_c7, rho_line,
                                 w_res, tb_0, tb_step, volume0)
    return _record_step(
        dt, status, ts_ok, rho_w, nu, t, wind_ok, speed, hs, hs_ok, per, per_ok, oil_d, oil_mass,
        oil_q0, oil_mass_evap, oil_f_evap, ops.select(on, f_new, oil_f_evap), oil_y, oil_rho,
        oil_mu, n_ts, n_wind, n_light, n_pour, entrain, jonswap, fetch, johansen, wind_used, q,
        rho_oil, nu_a, nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify) + (
        ops.select(on, n1, oil_c1), ops.select(on, n2, oil_c2), ops.select(on, n3, oil_c3),
        ops.select(on, n4, oil_c4), ops.select(on, n5, oil_c5), ops.select(on, n6, oil_c6),
        ops.select(on, n7, oil_c7))


def oil_stage2_v3_surface(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok,
                          hs, hs_ok, per, per_ok, oil_mass, oil_q0, oil_mass_evap, oil_f_evap,
                          oil_y, oil_rho, oil_mu, oil_c1, oil_c2, oil_c3, oil_c4, oil_c5, oil_c6,
                          oil_c7, n_ts, n_wind, n_light, n_pour, teos10, temp_offset, film_m,
                          entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b, nu_a, nu_k,
                          sigma_ow, y_max, f_bull, pour_c, emulsify, w_res, tb_0, tb_step, volume0,
                          slick_diam_m):
    """The step of an oil by boiling fractions without entrainment: the outputs of
    :func:`oil_stage2_v2_surface`, then the seven fractions (:func:`_stage2_v3`)."""
    (mass, evap, f, c_ts, c_wind, c_light, c_pour, _w, _rate, _h, _d50, _d_o, _sea_ok, y, rho, mu,
     n1, n2, n3, n4, n5, n6, n7) = _stage2_v3(
        dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok, per,
        per_ok, 0.0, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, oil_y, oil_rho, oil_mu, oil_c1,
        oil_c2, oil_c3, oil_c4, oil_c5, oil_c6, oil_c7, n_ts, n_wind, n_light, n_pour, teos10,
        temp_offset, film_m, entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b, nu_a,
        nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify, w_res, tb_0, tb_step, volume0,
        slick_diam_m)
    return (mass, evap, f, c_ts, c_wind, c_light, c_pour, y, rho, mu, n1, n2, n3, n4, n5, n6, n7)


def oil_stage2_v3_column(dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok,
                         hs, hs_ok, per, per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap,
                         oil_f_evap, oil_y, oil_rho, oil_mu, oil_c1, oil_c2, oil_c3, oil_c4,
                         oil_c5, oil_c6, oil_c7, n_ts, n_wind, n_light, n_pour, teos10, temp_offset,
                         film_m, entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b,
                         nu_a, nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify, w_res, tb_0,
                         tb_step, volume0, slick_diam_m):
    """The step of an oil by boiling fractions with entrainment: the outputs of
    :func:`oil_stage2_v2_column`, then the seven fractions (:func:`_stage2_v3`)."""
    return _stage2_v3(
        dt, status, z, temp, temp_ok, salt, salt_ok, u10, v10, u10_ok, v10_ok, hs, hs_ok, per,
        per_ok, oil_d, oil_mass, oil_q0, oil_mass_evap, oil_f_evap, oil_y, oil_rho, oil_mu, oil_c1,
        oil_c2, oil_c3, oil_c4, oil_c5, oil_c6, oil_c7, n_ts, n_wind, n_light, n_pour, teos10,
        temp_offset, film_m, entrain, jonswap, fetch, johansen, wind_used, q, rho_a, rho_b, nu_a,
        nu_k, sigma_ow, y_max, f_bull, pour_c, emulsify, w_res, tb_0, tb_step, volume0,
        slick_diam_m)


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (oil_init_status, oil_init_q0, oil_init_mass, oil_init_rho, oil_init_mu,
                    oil_wind_drag, oil_ice_lock, oil_stage2_v1_surface, oil_stage2_v1_column,
                    oil_w_term, oil_entrain, oil_entrain_ice, oil_book_surface,
                    oil_book_surface_ice, oil_book_column, oil_book_column_ice,
                    oil_stage2_v2_surface, oil_stage2_v2_column, oil_stage2_v3_surface,
                    oil_stage2_v3_column)


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

#: the evaporation laws by the value of ``const.evap_scheme``
EVAPORATION = ("none", "fingas_log", "medslik", "fractions")
#: those that read the 10-m wind
_WIND_LAWS = ("medslik", "fractions")
SEA_STATES = ("waves", "jonswap_from_wind")
PERIOD_KINDS = ("tp", "tm02", "tm01")
RISE_LAWS = ("tkalich", "johansen2000")
STOKES_ATTRIBUTIONS = ("fitted_with_stokes", "fitted_without_stokes", "unknown")
#: the wind drag with and without the stokes module, where ``windage`` is not set
WINDAGE_WITH_STOKES, WINDAGE_ALONE = 0.02, 0.03
DEFAULT_FETCH_M = 170000.0
DEFAULT_SLICK_DIAM_M = 100.0
#: the default quantum is this fraction of the largest release mass
QUANTUM_FRACTION = 2.0 ** -24
#: the ice concentration below which a node, or a cell, takes no part in the ice velocity
ICE_CONC_FLOOR = 0.01
#: the ice concentrations where the slick starts to follow the ice and follows it fully
ICE_RAMP_LIMITS = (ICE_LO, ICE_LO + ICE_SPAN)
_ICE_RAMP_TEXT = "alpha = clip((A - 0.3)/0.5, 0, 1)"
_SEED_LIMIT = 2 ** 64
#: the smallest normal float64: a quantum below it loses digits
_TINY = sys.float_info.min
#: the longest step, in time scales of the entrainment, that the closing line of a run accepts
DT_OVER_TAU_MAX = 0.3
ENTRAINMENT_CAVEAT = (
    "Wave entrainment is decided once per time step; the time a slick stays at the surface is "
    "biased by about (1/2 to 3/2) dt/tau, tau = 1/Q the entrainment time scale. Keep dt at or "
    "below 0.3 tau at the strongest wind of interest: about 5 % too much evaporation in a day.")
_RESUSPENSION = ("a beached oil particle would return to the water as a neutral particle without "
                 "a droplet diameter")
_BACKWARD = ("a backward oil run is defined for the surface slick only; valid: oil.vertical: "
             "false")
_ENTRAINMENT_VERTICAL = "entrainment needs vertical: true (droplets in the water column)"
_BOOLEAN = "true or false"
_STREAM = "the name of a data.aux_streams entry"
_VARIABLE = "the name of a variable of the run's output"
_POSITIVE_HOURS = "a finite number of hours > 0"


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value, valid: str, holds: Callable[[float], bool]) -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) for which
    ``holds`` is true, as a float."""
    if not _is_bool(value) and isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number) and holds(number):
            return number
    raise ValueError(f"{key}: {value!r}; valid: {valid}")


def _flag(key: str, value) -> bool:
    if not _is_bool(value):
        raise ValueError(f"{key}: {value!r}; valid: {_BOOLEAN}")
    return bool(value)


def _text(key: str, value, valid: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _choice(key: str, value, valid: Tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"{key}: {value!r}; valid: {', '.join(valid)}")
    return value


def _seed(key: str, value) -> int:
    if (_is_bool(value) or not isinstance(value, numbers.Integral)
            or not 0 <= int(value) < _SEED_LIMIT):
        raise ValueError(f"{key}: {value!r}; valid: an integer in [0, 2**64)")
    return int(value)


def _above_zero(x: float) -> bool:
    return x > 0.0


def _number(valid: str, holds: Callable[[float], bool]) -> Callable[[str, Any], float]:
    return lambda key, value: _real(key, value, valid, holds)


def _one_of(valid: Tuple[str, ...]) -> Callable[[str, Any], str]:
    return lambda key, value: _choice(key, value, valid)


def _named(valid: str) -> Callable[[str, Any], str]:
    return lambda key, value: _text(key, value, valid)


#: every key of the section with its parser ``(key, value) -> value``, in the order of the messages
_PARSERS: Mapping[str, Callable[[str, Any], Any]] = MappingProxyType({
    "record": _named("the path of an oil record file"),
    "rho_kgm3": _number("a number in (600, 1100) kg m-3", lambda x: 600.0 < x < 1100.0),
    "mu_pas": _number("a finite number > 0 (Pa s)", _above_zero),
    "sigma_ow": _number("a number in (0.001, 0.1) N m-1", lambda x: 0.001 < x < 0.1),
    "temp_var": _named(_VARIABLE),
    "salt_var": _named(_VARIABLE),
    "evaporation": _one_of(("fingas_log", "medslik", "fractions", "none")),
    "pct_d": _number("a number in [0, 100] (% of the mass distilled at 180 degC)",
                     lambda x: 0.0 <= x <= 100.0),
    "f_max": _number("a fraction in (0, 1]", lambda x: 0.0 < x <= 1.0),
    "p0_bar": _number("a finite number > 0 (bar)", _above_zero),
    "film_m": _number("a finite number > 0 (m)", _above_zero),
    "slick_diam_m": _number("a finite number > 0 (m)", _above_zero),
    "write_fractions": _flag,
    "vertical": _flag,
    "entrainment": _flag,
    "sea_state": _one_of(SEA_STATES),
    "fetch_m": _number("a finite number > 0 (m)", _above_zero),
    "period_kind": _one_of(PERIOD_KINDS),
    "sigma_log10": _number("a number in [0.1, 1]", lambda x: 0.1 <= x <= 1.0),
    "rise_law": _one_of(RISE_LAWS),
    "windage": _number("a fraction in [0, 0.1] (0.02 is 2 %), not a percent",
                       lambda x: 0.0 <= x <= 0.1),
    "stokes_attribution": _one_of(STOKES_ATTRIBUTIONS),
    "ice_ramp": _flag,
    "emulsification": _flag,
    "y_max": _number("a fraction in [0, 1)", lambda x: 0.0 <= x < 1.0),
    "f_bull": _number("a fraction in [0, 1]", lambda x: 0.0 <= x <= 1.0),
    "particle_mass_kg": _number("a finite number > 0 (kg)", _above_zero),
    "mass_max_kg": _number("a finite number > 0 (kg)", _above_zero),
    "mass_quantum_kg": _number(f"a finite number of kg >= {_TINY!r} (the smallest normal "
                               "float64)", lambda x: x >= _TINY),
    "atmos_stream": _named(_STREAM),
    "waves_stream": _named(_STREAM),
    "ice_stream": _named(_STREAM),
    "dt_vert_s": _number("a finite number > 0 (s)", _above_zero),
    "max_forcing_interval_h": _number(_POSITIVE_HOURS, _above_zero),
    "ice_max_interval_d": _number("a finite number of days > 0", _above_zero),
    "seed": _seed,
})
#: the keys of the section
KEYS: Tuple[str, ...] = tuple(_PARSERS)
#: the defaults that need nothing but the section (``emulsification``: on with a record)
_DEFAULTS: Mapping[str, Any] = MappingProxyType({
    "evaporation": "fingas_log", "sea_state": "waves", "fetch_m": DEFAULT_FETCH_M,
    "period_kind": "tp", "sigma_log10": 0.4, "rise_law": "tkalich", "ice_ramp": False,
    "particle_mass_kg": 1.0, "dt_vert_s": 60.0, "max_forcing_interval_h": 6.0,
    "ice_max_interval_d": 1.0,
})
#: the keys of the law ``fractions`` alone, with their defaults there
_FRACTION_DEFAULTS: Mapping[str, Any] = MappingProxyType({
    "slick_diam_m": DEFAULT_SLICK_DIAM_M, "write_fractions": False})
#: the numbers of the other laws, which ``fractions`` refuses
_NOT_FOR_FRACTIONS: Tuple[str, ...] = ("f_max", "pct_d", "p0_bar")
#: the keys whose default depends on the run or on another module: kept as given in the canonical
#: configuration, None where omitted
_AS_GIVEN: Tuple[str, ...] = ("vertical", "entrainment", "windage", "stokes_attribution",
                              "mass_max_kg", "mass_quantum_kg")
#: the three numbers of an oil without a record, and what a record gives in their place
_OIL_NUMBERS: Mapping[str, str] = MappingProxyType({
    "rho_kgm3": "the density", "mu_pas": "the viscosity",
    "sigma_ow": "the interfacial tension"})
_VALID_NUMBERS: Mapping[str, str] = MappingProxyType({
    "rho_kgm3": "a number in (600, 1100) kg m-3", "mu_pas": "a finite number > 0 (Pa s)",
    "sigma_ow": "a number in (0.001, 0.1) N m-1"})
#: keys of other models and versions, with what to write in this one
_RENAMED: Mapping[str, str] = MappingProxyType({
    "medslik_n_sub": "the MEDSLIK scheme takes 4 sub-steps per step in this version; remove the "
                     "key",
    "dt_vert": "valid: dt_vert_s (seconds, the sub-step of the droplet rise)",
})


def _check_oil(cfg: Mapping[str, Any]) -> None:
    """The oil itself: a record, or the three numbers; what only a record gives."""
    if cfg["record"] is not None:
        for key, what in _OIL_NUMBERS.items():
            if cfg[key] is not None:
                raise ValueError(f"{key} has no effect with a record (the record gives {what}); "
                                 "remove it")
        return
    if cfg["evaporation"] == "fractions":
        raise ValueError("evaporation: fractions needs an oil record (its distillation cuts); "
                         "valid: with record, or another oil.evaporation")
    for key in _OIL_NUMBERS:
        if cfg[key] is None:
            raise ValueError(f"{key} is required without a record; valid: {_VALID_NUMBERS[key]}")
    for key in ("y_max", "f_bull"):
        if cfg[key] is not None:
            raise ValueError(f"{key} replaces a value of an oil record; valid: with record, or "
                             f"leave {key} out")
    if cfg["emulsification"]:
        raise ValueError("emulsification: true needs an oil record (the largest water content and "
                         "the onset of the emulsion); valid: with record, or emulsification: "
                         "false")


def _check_evaporation(cfg: Mapping[str, Any]) -> None:
    law = cfg["evaporation"]
    if law == "fractions":
        for key in _NOT_FOR_FRACTIONS:
            if cfg[key] is not None:
                raise ValueError(f"{key} has no effect with evaporation: fractions (the record's "
                                 "distillation cuts say how much evaporates and how fast); remove "
                                 "it")
    else:
        for key in _FRACTION_DEFAULTS:
            if cfg[key] is not None:
                raise ValueError(f"{key} has no effect with evaporation: {law}; remove it, or set "
                                 "oil.evaporation: fractions")
    if law == "none":
        return
    if cfg["f_max"] is None and law != "fractions":
        raise ValueError(f"f_max is required with evaporation: {law} (the fraction of the oil "
                         "that can evaporate; it has no published default); valid: a fraction in "
                         "(0, 1]")
    if law == "fingas_log" and cfg["pct_d"] is None and cfg["record"] is None:
        raise ValueError("pct_d is required with evaporation: fingas_log without a record; valid: "
                         "a number in [0, 100] (% of the mass distilled at 180 degC)")
    needs = {"medslik": (("p0_bar", "bar"), ("film_m", "m")), "fractions": (("film_m", "m"),)}
    for key, unit in needs.get(law, ()):
        if cfg[key] is None:
            raise ValueError(f"{key} is required with evaporation: {law}; valid: a finite "
                             f"number > 0 ({unit})")


def _check_streams(cfg: Mapping[str, Any]) -> None:
    """The streams that a process needs whatever the shape of the run is."""
    if cfg["atmos_stream"] is None:
        if cfg["evaporation"] in _WIND_LAWS:
            raise ValueError(f"evaporation: {cfg['evaporation']} needs the 10-m wind: set "
                             "oil.atmos_stream, or oil.evaporation: fingas_log or none")
        if cfg["emulsification"]:
            raise ValueError("emulsification needs the 10-m wind: set oil.atmos_stream, or "
                             "oil.emulsification: false")
        if cfg["windage"] is None or cfg["windage"] > 0.0:
            raise ValueError("the wind drag on the slick needs the 10-m wind: set "
                             "oil.atmos_stream, or oil.windage: 0")
    if cfg["ice_ramp"] and cfg["ice_stream"] is None:
        raise ValueError("ice_ramp needs the ice concentration and velocity: set oil.ice_stream, "
                         "or oil.ice_ramp: false")


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------

#: the counters of the bookkeeping after the status resolution
_BOOKED = (("oil_n_entrained", "times the particle was mixed into the water"),
           ("oil_n_surfaced", "times the particle rose to the surface"),
           ("oil_n_beached", "times the particle was stranded"),
           ("oil_n_sea_state_invalid", "steps in the slick without a usable sea state"),
           ("oil_n_ice_invalid", "steps in the slick without a usable ice sample"))
#: the counters of the weathering at the step start
_WEATHERED = (("oil_n_ts_invalid", "steps without a usable temperature or salinity"),
              ("oil_n_wind_invalid", "steps in the slick without a usable wind"),
              ("oil_n_not_lighter", "steps in the slick with oil not lighter than the water"),
              ("oil_n_below_pour_point", "steps in the slick below the pour point of the oil"))
#: the run constants of the weathering kernel, in the order of its last parameters
_STAGE2_CONSTANTS = tuple(f"const.{name}" for name in (
    "teos10", "temp_offset", "evap_scheme", "pct_d", "f_max", "p0_bar", "film_m", "entrain",
    "jonswap", "fetch", "johansen", "wind_used", "q", "rho_o", "mu_o", "sigma_ow"))
#: the inputs of the entrainment kernel, and the ice sample it reads with ``ice_ramp``
_ENTRAIN_INPUTS = ("status0", "reason0", "g", "release_g", "oil_q_ent", "oil_hs", "dt", "seed",
                   "real_id", "pid", "module_id", "z_top", "z_bot")
_ENTRAIN_ICE = ("ice_conc", "ice_conc_ok")
#: the inputs of the booking kernel: without entrainment, with it, and the ice sample
_BOOK_SURFACE = ("status0", "status")
_BOOK_COLUMN = ("status0", "reason0", "status", "reason", "oil_sea_ok", "oil_d", "oil_d50",
                "oil_d_o", "seed", "real_id", "pid", "g", "module_id", "const.sigma_ln")
_BOOK_ICE = ("ice_conc", "ice_conc_ok", "ice_end_all_masked")
#: the same with a record
_RECORD_CONSTANTS = _STAGE2_CONSTANTS[:-3] + tuple(f"const.{name}" for name in (
    "rho_a", "rho_b", "nu_a", "nu_k", "sigma_ow", "y_max", "f_bull", "pour_c", "emulsify"))
#: the state of a record's oil
_RECORD_STATE = ("oil_y", "oil_rho", "oil_mu")
#: the same with the boiling fractions, which need no number of the other laws
_FRACTION_CONSTANTS = tuple(name for name in _RECORD_CONSTANTS if name not in (
    "const.evap_scheme", "const.pct_d", "const.f_max", "const.p0_bar")) + tuple(
    f"const.{name}" for name in ("w_res", "tb_0", "tb_step", "volume0", "slick_diam_m"))
#: the state of the boiling fractions, from the lightest
_FRACTION_STATE = tuple(f"oil_c{i + 1}" for i in range(N_FRACTIONS))
#: degC: a record whose last cut lies below this and is not 100 % gets a line of its own
_LAST_CUT_LOW = 250.0
#: the counters in the order of the run-log line
_SUMMARY = ("oil_n_entrained", "oil_n_surfaced", "oil_n_beached", "oil_n_ts_invalid",
            "oil_n_wind_invalid", "oil_n_sea_state_invalid", "oil_n_ice_invalid",
            "oil_n_not_lighter", "oil_n_below_pour_point")


def _float(name: str, units: str, long_name: str, *, initial: float = 0.0, to_write: bool = True,
           initial_from: Optional[str] = None) -> PropertySpec:
    return PropertySpec(name, "float64", initial=initial, units=units, long_name=long_name,
                        to_write=to_write, initial_from=initial_from)


class _EntrainmentWatch:
    """The time step of one leg beside the time scale of the entrainment, the inverse of its rate
    (``oil_q_ent``, times the open-water fraction with ``ice_ramp``, as the entrainment kernel
    takes it): the largest rate met, and how many of the particle steps in which waves mix the
    slick in are longer than :data:`DT_OVER_TAU_MAX` of it.  In memory only."""

    def __init__(self, dt: float, evaporates: bool) -> None:
        self.dt = abs(float(dt))
        self.evaporates = evaporates
        self.rate = 0.0
        self.steps = self.coarse = 0

    def update(self, arrays: Mapping[str, np.ndarray]) -> None:
        # the rate of this step is that of the slick; other statuses may keep an old one, and
        # a particle that strands or leaves the mesh in the step is not entrained in it
        slick = (arrays["status0"] == 6) & (arrays["status"] == 6)
        rate = np.where(slick, arrays["oil_q_ent"], 0.0)
        if "ice_conc" in arrays:
            rate = rate * np.where(arrays["ice_conc_ok"] != 0.0,
                                   np.clip(1.0 - arrays["ice_conc"], 0.0, 1.0), 1.0)
        self.rate = max(self.rate, float(rate.max(initial=0.0)))
        self.steps += int(np.count_nonzero(rate > 0.0))
        self.coarse += int(np.count_nonzero(rate * self.dt > DT_OVER_TAU_MAX))

    def summary(self) -> Optional[str]:
        """The line of the smallest time scale; warns when more than 1 % of the steps are too
        long.  None when no wave mixed oil in."""
        if self.rate <= 0.0:
            return None
        tau = 1.0 / self.rate
        share = self.coarse / self.steps
        if share > 0.01:
            warnings.warn(
                f"modules.oil: the time step is too long for the mixing of the slick into the "
                f"water, whose time scale tau fell to {tau:.3g} s: dt = {self.dt:g} s is "
                f"{self.dt / tau:.2g} tau there, and above {DT_OVER_TAU_MAX:g} tau in {share:.0%} "
                "of the steps with mixing, so the oil stays at the surface too long"
                + (" and too much of it evaporates (in the first day about 5 % too much at 0.3 "
                   "tau, 16 % at 1 tau, 47 % at 4 tau); " if self.evaporates else "; ") +
                f"valid: numerics.dt of {DT_OVER_TAU_MAX * tau:.2g} s or less", UserWarning,
                stacklevel=2)
        return (f"oil: smallest time scale of the mixing into the water {tau:.3g} s; "
                f"dt = {self.dt:g} s, {self.dt / tau:.2g} of it (this job)")


def _switch(on: float) -> str:
    return "on" if on else "off"


class Oil:
    """Oil at the sea surface and in the water (the module docstring has the settings).

    ``for_run`` decides the effective ``vertical`` and ``entrainment`` from the shape of the run;
    the declaration (:meth:`properties`, :meth:`required_fields`, :meth:`kernels`,
    :meth:`resources`) is that of the instance it returns.
    """
    name = "oil"
    version = "1"
    module_id = MODULE_ID
    #: the keys whose value is a path (relative to the folder of the configuration file)
    PATH_KEYS = ("record",)

    def __init__(self, settings: Mapping[str, Any], *, vertical: Optional[bool] = None,
                 entrainment: Optional[bool] = None, record: Optional[OilRecord] = None) -> None:
        self.settings = {key: settings.get(key) for key in KEYS}
        #: the numbers of the record of ``settings["record"]``
        self.record = record
        self.seed = self.settings["seed"]
        self._vertical_run = vertical
        self._entrainment_run = entrainment

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Oil":
        """The configured module, its oil record read; refuses (ValueError) naming the key and the
        valid values, or the record and its field."""
        for key, text in _RENAMED.items():
            if key in raw:
                raise ValueError(f"{key}: {text}")
        unknown = sorted(str(k) for k in raw if k not in KEYS)
        if unknown:
            raise ValueError(f"unknown key{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}; "
                             f"valid: {', '.join(KEYS)}")
        cfg = {key: None if raw.get(key) is None else parse(key, raw[key])
               for key, parse in _PARSERS.items()}
        for key, value in _DEFAULTS.items():
            if cfg[key] is None:
                cfg[key] = value
        if cfg["evaporation"] == "fractions":
            for key, value in _FRACTION_DEFAULTS.items():
                if cfg[key] is None:
                    cfg[key] = value
        if cfg["emulsification"] is None:
            cfg["emulsification"] = cfg["record"] is not None
        if cfg["entrainment"] and cfg["vertical"] is False:
            raise ValueError(_ENTRAINMENT_VERTICAL)
        _check_oil(cfg)
        for key in ("temp_var", "salt_var"):
            if cfg[key] is None:
                raise ValueError(f"{key} is required; valid: {_VARIABLE}")
        _check_evaporation(cfg)
        _check_streams(cfg)
        if cfg["record"] is None:
            return cls(cfg)
        # the distillation cuts of a record are read only where a law uses them
        from_cuts = cfg["evaporation"] == "fingas_log" and cfg["pct_d"] is None
        return cls(cfg, record=read_record(cfg["record"], with_pct_d=from_cuts,
                                           with_f_bull=cfg["f_bull"] is None,
                                           with_fractions=cfg["evaporation"] == "fractions"))

    def canonical_config(self) -> Dict[str, Any]:
        """The keys given and the defaults that need nothing but the section; the keys whose
        default depends on the run or on another module as given, None where omitted.  A record is
        its file name and the SHA-256 of its bytes: a run resumes with the file in another folder,
        not with another file in its place."""
        out = {key: value for key, value in self.settings.items()
               if value is not None or key in _AS_GIVEN}
        if self.record is not None:
            out.update(record=self.record.name, record_sha256=self.record.sha256)
        return out

    def for_run(self, shape: RunShape) -> "Oil":
        """A copy holding the effective ``vertical`` (default: a 3-D run) and ``entrainment``
        (default: as ``vertical``).  Refuses droplets in a 2-D run, a 2-D run of another level than
        the surface, depth-linear u/v, entrainment without droplets, and entrainment without its
        sea state or its wind."""
        cfg = self.settings
        flat = shape.vertical == "2d"
        if flat and cfg["vertical"]:
            raise ValueError("vertical needs a 3-D run (mode.Fdrift3D: true); valid: vertical: "
                             "false")
        if flat and shape.sigma_layer not in (None, 0):
            raise ValueError(f"oil acts at the sea surface; this 2-D run tracks layer "
                             f"{shape.sigma_layer} (mode.sigma_layer); valid: mode.sigma_layer "
                             "null or 0")
        if flat and shape.sigma_mean:
            raise ValueError("oil acts at the sea surface; this 2-D run asks for the vertical "
                             "mean (mode.sigma_mean: true); valid: mode.sigma_mean false")
        if shape.uv_vertical != "layer":
            raise ValueError(f"mode.uv_vertical: {shape.uv_vertical}; valid: layer (the generic "
                             "driver of the slick's wind and ice terms)")
        vertical = not flat if cfg["vertical"] is None else cfg["vertical"]
        entrainment = vertical if cfg["entrainment"] is None else cfg["entrainment"]
        if entrainment and not vertical:
            raise ValueError(_ENTRAINMENT_VERTICAL)
        if entrainment:
            jonswap = cfg["sea_state"] == "jonswap_from_wind"
            if not jonswap and cfg["waves_stream"] is None:
                raise ValueError("entrainment needs the significant wave height and period: set "
                                 "oil.waves_stream, or oil.sea_state: jonswap_from_wind (a "
                                 "fetch-limited sea from the 10-m wind)")
            if cfg["atmos_stream"] is None:
                need = ("sea_state: jonswap_from_wind needs the 10-m wind" if jonswap else
                        "entrainment needs the 10-m wind (the breaking of the waves)")
                raise ValueError(f"{need}: set oil.atmos_stream, or oil.entrainment: false")
        return type(self)(cfg, vertical=vertical, entrainment=entrainment, record=self.record)

    # --- the effective settings ----------------------------------------------------------------

    @property
    def _vertical(self) -> bool:
        """Droplets in the water in this run (decided by :meth:`for_run`)."""
        if self._vertical_run is None:
            raise RuntimeError("modules.oil: the declaration before for_run(); vertical and "
                               "entrainment depend on the run")
        return self._vertical_run

    @property
    def _entrainment(self) -> bool:
        """The slick is mixed into the water by waves in this run (decided by :meth:`for_run`)."""
        return self._vertical and bool(self._entrainment_run)

    @property
    def _stage2_wind(self) -> bool:
        """A process of the weathering at the step start reads the wind."""
        return (self._entrainment or self.settings["evaporation"] in _WIND_LAWS
                or self.settings["emulsification"])

    @property
    def _by_fractions(self) -> bool:
        """The oil evaporates by the boiling fractions of its record."""
        return self.settings["evaporation"] == "fractions"

    def _record_value(self, key: str) -> Tuple[float, str]:
        """``y_max``, ``f_bull`` or ``pct_d`` in effect and its source: ``configured`` where the
        section gives it, else that of the record."""
        given = self.settings[key]
        if given is not None:
            return given, "configured"
        return getattr(self.record, key), getattr(self.record, f"{key}_source", "record")

    def _mass_max(self) -> float:
        given = self.settings["mass_max_kg"]
        return self.settings["particle_mass_kg"] if given is None else given

    def _mass_quantum(self) -> float:
        given = self.settings["mass_quantum_kg"]
        return self._mass_max() * QUANTUM_FRACTION if given is None else given

    # --- the declaration -----------------------------------------------------------------------

    def properties(self) -> Tuple[PropertySpec, ...]:
        """The masses and the nine counters; with entrainment also the droplet and the values
        its kernels hand on within a step; with a record the state of the emulsion; with the law
        ``fractions`` the seven fractions, which start at those of the record."""
        cfg = self.settings
        out = (
            _float("oil_mass", "kg", "mass of oil of the particle",
                   initial=min(cfg["particle_mass_kg"], self._mass_max()),
                   initial_from="seed_weight"),
            PropertySpec("oil_q0", "int64", initial=0, units="1", to_write=False,
                         long_name="released mass in quanta"),
            _float("oil_mass_evap", "kg", "evaporated mass of the particle"),
            _float("oil_f_evap", "1", "evaporated fraction of the released mass"),
        )
        if self._entrainment:
            out += (
                _float("oil_d", "m", "droplet diameter (0 before the first entrainment)"),
                _float("oil_w", "m s-1", "rise velocity of the droplet, positive down",
                       to_write=False),
                _float("oil_q_ent", "s-1", "entrainment rate of the slick", to_write=False),
                _float("oil_hs", "m", "significant wave height at the slick", to_write=False),
                _float("oil_d50", "m", "volume median droplet diameter", to_write=False),
                _float("oil_d_o", "m", "largest stable droplet diameter", to_write=False),
                PropertySpec("oil_sea_ok", "int8", initial=1, units="1", to_write=False,
                             long_name="1 where the sea state of the step is usable"),
            )
        if cfg["record"] is not None:
            out += (_float("oil_y", "1", "water content of the emulsion"),
                    _float("oil_rho", "kg m-3", "density of the oil"),
                    _float("oil_mu", "Pa s", "dynamic viscosity of the oil"))
        if self._by_fractions:
            oil = self.record.fractions
            out += tuple(
                _float(name, "1", "mass of the oil that boils near "
                                  f"{oil.tb_0 + i * oil.tb_step:.0f} K over the released mass",
                       initial=oil.w[i], to_write=cfg["write_fractions"])
                for i, name in enumerate(_FRACTION_STATE))
        return out + tuple(
            PropertySpec(name, "int32", initial=0, scope="trajectory", units="1", long_name=text)
            for name, text in _BOOKED + _WEATHERED)

    def required_fields(self) -> Tuple[FieldRequirement, ...]:
        """The run's temperature and salinity at the step start; the wind at every stage (wind
        drag) and at the step start (weathering, entrainment); the waves (entrainment from a wave
        stream); the ice (``ice_ramp``)."""
        cfg = self.settings
        out = tuple(FieldRequirement("primary", role, "passive_step", source_var=cfg[key])
                    for role, key in (("temp", "temp_var"), ("salt", "salt_var")))
        interval = 3600.0 * cfg["max_forcing_interval_h"]
        roles = ((("active_stage",) if self._has_wind_drag() else ())
                 + (("passive_step",) if self._stage2_wind else ()))
        out += tuple(FieldRequirement(cfg["atmos_stream"], "u10", role, north="v10",
                                      units="m s-1", warn_interval_s=interval) for role in roles)
        if self._reads_waves():
            out += tuple(FieldRequirement(cfg["waves_stream"], var, "passive_step", units=units,
                                          warn_interval_s=interval)
                         for var, units in (("hs", "m"), (cfg["period_kind"], "s")))
        if cfg["ice_ramp"]:
            out += (FieldRequirement(cfg["ice_stream"], "conc", "active_stage",
                                     evaluator="masked_uv", params={"floor": ICE_CONC_FLOOR},
                                     warn_interval_s=86400.0 * cfg["ice_max_interval_d"],
                                     cadence_key="ice_max_interval_d"),)
        return out

    def _has_wind_drag(self) -> bool:
        """``windage`` is not 0 (both defaults are above it)."""
        return self.settings["windage"] is None or self.settings["windage"] > 0.0

    def _reads_waves(self) -> bool:
        return self._entrainment and self.settings["sea_state"] == "waves"

    def kernels(self) -> Tuple[KernelSpec, ...]:
        """The initial state and the release mass in quanta; with a record the density and the
        viscosity at the release; the weathering at the start of every step; the wind drag
        (``windage`` above 0) and the ice lock (``ice_ramp``) of the slick; with entrainment the
        rise of the droplets and the entrainment; the counters after the status resolution."""
        out = (KernelSpec("init_particles", oil_init_status, (), ("status", "reason")),
               KernelSpec("init_particles", oil_init_q0, ("oil_mass", "const.q"), ("oil_q0",)),
               KernelSpec("init_particles", oil_init_mass, ("oil_mass", "const.q"),
                          ("oil_mass",)))
        if self.settings["record"] is not None:
            out += (KernelSpec("init_particles", oil_init_rho, ("const.rho15",), ("oil_rho",)),
                    KernelSpec("init_particles", oil_init_mu, ("const.mu15",), ("oil_mu",)))
        out += (self._stage2(),)
        if self._has_wind_drag():
            out += (KernelSpec("velocity_add", oil_wind_drag,
                               ("status", "time_dir", "field.u10", "field.v10", "field_ok.u10",
                                "field_ok.v10", "const.alpha_w"), ("du", "dv", "fail")),)
        if self.settings["ice_ramp"]:
            out += (KernelSpec("velocity_lock", oil_ice_lock,
                               ("lock_conc", "lock_conc_ok", "lock_uv_ok"), ("alpha",),
                               statuses=("SURFACED",), vel_lock_kind="field"),)
        return out + self._column_kernels() + (self._booking(),)

    def _column_kernels(self) -> Tuple[KernelSpec, ...]:
        """With entrainment: the rise of the droplets and the entrainment of the slick."""
        if not self._entrainment:
            return ()
        ice = self.settings["ice_ramp"]
        return (KernelSpec("vertical_velocity", oil_w_term, ("oil_w", "time_dir"), ("dw",)),
                KernelSpec("post_step", oil_entrain_ice if ice else oil_entrain,
                           _ENTRAIN_INPUTS + (_ENTRAIN_ICE if ice else ()),
                           ("status", "reason", "z")))

    def _booking(self) -> KernelSpec:
        """The ``post_resolve`` kernel: the counters of the resolved step, and with entrainment
        the diameter of the droplet."""
        counters = tuple(name for name, _text in _BOOKED)
        ice = self.settings["ice_ramp"]
        if self._entrainment:
            kernel = oil_book_column_ice if ice else oil_book_column
            inputs, outputs = _BOOK_COLUMN, ("oil_d",) + counters
        else:
            kernel = oil_book_surface_ice if ice else oil_book_surface
            inputs, outputs = _BOOK_SURFACE, counters
        return KernelSpec("post_resolve", kernel, inputs + (_BOOK_ICE if ice else ()) + counters,
                          outputs)

    def _stage2(self) -> KernelSpec:
        """The ``update_state`` kernel, with a record that of its oil.  The inputs of a process the
        run does not have are the run constants ``zero`` and ``one``."""
        def sampled(on, *roles):
            values = tuple(f"field.{r}" if on else "const.zero" for r in roles)
            return values, tuple(f"field_ok.{r}" if on else "const.one" for r in roles)
        wind, wind_ok = sampled(self._stage2_wind, "u10", "v10")
        inputs = ("dt", "status", "z", "field.temp", "field_ok.temp", "field.salt",
                  "field_ok.salt") + wind + wind_ok
        if self._reads_waves():
            period = self.settings["period_kind"]
            inputs += ("field.hs", "field_ok.hs", f"field.{period}", f"field_ok.{period}")
        else:
            inputs += ("const.zero", "const.one", "const.one", "const.one")
        counters = tuple(name for name, _text in _WEATHERED)
        own = _RECORD_STATE if self.settings["record"] is not None else ()
        if self._by_fractions:
            own += _FRACTION_STATE
        state = ("oil_mass", "oil_q0", "oil_mass_evap", "oil_f_evap") + own + counters
        outputs = ("oil_mass", "oil_mass_evap", "oil_f_evap") + counters
        kernel = oil_stage2_v2_surface if own else oil_stage2_v1_surface
        if self._by_fractions:
            kernel = oil_stage2_v3_surface
        if self._entrainment:
            kernel = oil_stage2_v2_column if own else oil_stage2_v1_column
            if self._by_fractions:
                kernel = oil_stage2_v3_column
            state = ("oil_d",) + state
            outputs += ("oil_w", "oil_q_ent", "oil_hs", "oil_d50", "oil_d_o", "oil_sea_ok")
        constants = (_FRACTION_CONSTANTS if self._by_fractions else
                     _RECORD_CONSTANTS if own else _STAGE2_CONSTANTS)
        return KernelSpec("update_state", kernel, inputs + state + constants, outputs + own,
                          statuses=("ALIVE", "SURFACED"))

    def resources(self) -> Resources:
        writes = ["status.initial"]
        if self._vertical:
            writes.append("boundary.surface")
        if self._has_wind_drag():
            writes.append("velocity.add")
        if self.settings["ice_ramp"]:
            writes.append("velocity.lock")
        if self._entrainment:
            writes += ["velocity.vertical", "status.proposal"]
        return Resources(writes=writes)

    def boundaries(self) -> Boundaries:
        """With ``vertical`` a droplet that reaches the surface joins the slick."""
        return Boundaries(surface=Outcome.TO_SURFACED if self._vertical else Outcome.CLAMP_ALIVE)

    def proposals(self) -> Tuple[Tuple[int, int], ...]:
        """``((ALIVE, NONE),)`` with entrainment, else none."""
        return ((1, 0),) if self._entrainment else ()

    def initial_pairs(self) -> Tuple[Tuple[int, int], ...]:
        """``((SURFACED, SURFACE_HIT),)``."""
        return ((6, 3),)

    def rng_streams(self) -> Dict[str, int]:
        """With entrainment ``entrain`` (1), the decision and the depth, and ``droplet_d`` (2)."""
        return {"entrain": 1, "droplet_d": 2} if self._entrainment else {}

    def capability_name(self) -> str:
        return "oil"

    def reads_ts_convention(self) -> bool:
        """The density of the water depends on ``data.ts_convention``."""
        return True

    def refuses_resuspension(self) -> str:
        return _RESUSPENSION

    def backward_policy(self) -> BackwardPolicy:
        """REFUSE with ``vertical``, else FREEZE_STATE (the slick drifts, its weathering does not
        run)."""
        return BackwardPolicy.REFUSE if self._vertical else BackwardPolicy.FREEZE_STATE

    def backward_refusal(self) -> Optional[str]:
        """Why a backward run is refused, or None where it is not."""
        return _BACKWARD if self._vertical else None

    # --- before the run --------------------------------------------------------------------------

    def _drag(self, context) -> Tuple[float, str]:
        """``(windage, attribution)`` in effect, the attribution "" where none is recorded."""
        given, attribution = self.settings["windage"], self.settings["stokes_attribution"]
        stokes = context.modules.get("stokes")
        if stokes is None:
            if attribution is not None:
                raise ValueError(f"stokes_attribution: {attribution} has no effect without the "
                                 "stokes module; remove it")
            return (WINDAGE_ALONE if given is None else given), ""
        if stokes.get("source") == "wind_fraction":
            raise ValueError("the stokes module with source wind_fraction adds a fixed fraction "
                             "of the 10-m wind along the wind, the same term as the oil wind drag; "
                             "valid: stokes.source: waves")
        if given is None:
            return WINDAGE_WITH_STOKES, attribution or STOKES_ATTRIBUTIONS[0]
        if attribution is None:
            raise ValueError(f"stokes_attribution is required with the stokes module and an "
                             f"explicit windage ({given!r}): a wind drag fitted to observed drift "
                             "may already contain the Stokes drift; valid: "
                             f"{', '.join(STOKES_ATTRIBUTIONS)}")
        return given, attribution

    def _check_column(self, context) -> None:
        """The sea surface at the top interface (with ``vertical``) and a release at depth 0."""
        levels = context.z_levels
        if (self._vertical and levels is not None and np.asarray(levels).size
                and float(levels[0]) != 0.0):
            raise ValueError("vertical: true needs the sea surface at the top interface "
                             f"(z_levels[0] = 0); the mesh's z_levels[0] is {float(levels[0]):g} "
                             "m; valid: vertical: false, or a mesh whose first interface is 0")
        depth = np.asarray(context.release_z, dtype=np.float64)
        below = np.flatnonzero(depth != 0.0)
        if below.size:
            i = int(below[0])
            raise ValueError(f"release depth {float(depth[i])!r} m at seed row {i + 1}; valid: 0 "
                             "(a surface release; subsurface releases arrive in a later version)")

    def _check_quantum(self) -> None:
        """The largest release mass in quanta: a float64 mass gives its whole number of quanta
        back, ``rint((n * q) / q) == n``, for every ``n`` below ``2**51``, and for a quantum that is
        a power of two (both operations exact) below ``2**53``."""
        q, largest = self._mass_quantum(), self._mass_max()
        if q < _TINY:
            key = "particle_mass_kg" if self.settings["mass_max_kg"] is None else "mass_max_kg"
            raise ValueError(f"{key} {largest!r}: the default mass_quantum_kg ({key} * 2**-24) is "
                             f"{q!r} kg; valid: a quantum >= {_TINY!r} kg (the smallest normal "
                             "float64)")
        n_max = float(np.rint(largest / q))
        exact = math.frexp(q)[0] == 0.5
        if n_max >= (2.0 ** 53 if exact else 2.0 ** 51):
            count = f"{n_max:.2g}".replace("e+", "e")
            valid = ("below 2**53 quanta" if exact else
                     "below 2**51 quanta for a quantum that is not a power of two")
            raise ValueError(f"mass_quantum_kg {q!r}: mass_max_kg / mass_quantum_kg is {count} "
                             f"quanta; valid: {valid} (the mass in quanta must round-trip exactly "
                             "through the float64 mass)")

    def _check_masses(self, weights) -> None:
        """The release masses: those of the seed file (``weights``), else ``particle_mass_kg``.
        Each is a finite mass above 0 and at most ``mass_max_kg``, of at least one quantum, and
        stays at most ``mass_max_kg`` when it is rounded to whole quanta."""
        q, largest = self._mass_quantum(), self._mass_max()
        masses = np.atleast_1d(np.asarray(
            self.settings["particle_mass_kg"] if weights is None else weights, dtype=np.float64))

        def refuse(bad, text, valid) -> None:
            slots = np.flatnonzero(bad)
            if not slots.size:
                return
            i = int(slots[0])
            m = float(masses[i])
            name = (f"particle_mass_kg {m!r}" if weights is None else
                    f"release mass {m!r} kg at seed row {i + 1} ({slots.size} of {masses.size} "
                    "release masses)")
            raise ValueError(f"{name} {text.format(float(np.rint(m / q) * q))}; valid: {valid}")

        refuse(~(np.isfinite(masses) & (masses > 0.0)), "is not a mass", "a finite number > 0 (kg)")
        refuse(masses > largest, f"is above mass_max_kg {largest!r}", "at most mass_max_kg")
        quanta = np.rint(masses / q)
        refuse(quanta == 0.0, f"rounds to 0 quanta of {q!r} kg",
               "more than half of mass_quantum_kg")
        refuse(quanta * q > largest, f"is {{!r}} kg in whole quanta of {q!r} kg, above mass_max_kg "
                                     f"{largest!r}", "mass_max_kg a whole number of quanta")

    def _check_statistics_weights(self, context) -> None:
        """The statistics weights beside the masses: with ``property: oil_mass`` the same quantum,
        the same largest value and kg."""
        weights = context.statistics_weights()
        if weights is None or weights["property"] != "oil_mass":
            return
        valid = "valid: the same value (kelp info prints it)"
        for key, mine, what in (("quantum", self._mass_quantum(), "the oil mass quantum"),
                                ("max", self._mass_max(), "the oil mass_max_kg")):
            if weights[key] != mine:
                raise ValueError(f"statistics.weights.{key} {weights[key]!r} differs from {what} "
                                 f"{mine!r}; {valid}")
        if weights["units"] != "kg":
            raise ValueError(f"statistics.weights.units {weights['units']}; valid: kg (oil_mass "
                             "is in kg)")

    def _temp_offset(self, context) -> float:
        seawater.check_salinity(context.field_units("primary", "salt"), self.settings["salt_var"])
        units = context.field_units("primary", "temp")
        try:
            return seawater.temp_offset(units)
        except ValueError:
            has = "no units attribute" if units is None else f"units {units!r}"
            raise ValueError(f"the temperature variable {self.settings['temp_var']} has {has}; "
                             "valid: " + ", ".join(seawater.TEMP_KELVIN + seawater.TEMP_CELSIUS)
                             ) from None

    def _constants(self, context, windage: float) -> Dict[str, float]:
        """The run constants.  A parameter of a process that is off gets a value with which every
        branch of the kernels stays finite."""
        cfg = self.settings
        law, entrain = cfg["evaporation"], self._entrainment
        jonswap = entrain and cfg["sea_state"] == "jonswap_from_wind"
        medslik = law == "medslik"
        by_fractions = law == "fractions"
        out = {
            "zero": 0.0, "one": 1.0,
            "teos10": context.ts_convention == "teos10",
            "temp_offset": self._temp_offset(context),
            "evap_scheme": EVAPORATION.index(law),
            "pct_d": self._record_value("pct_d")[0] if law == "fingas_log" else 0.0,
            "f_max": 1.0 if law == "none" or by_fractions else cfg["f_max"],
            "p0_bar": cfg["p0_bar"] if medslik else 0.0,
            "film_m": cfg["film_m"] if medslik or by_fractions else 1.0,
            "entrain": entrain, "jonswap": jonswap,
            "fetch": cfg["fetch_m"] if jonswap else DEFAULT_FETCH_M,
            "johansen": entrain and cfg["rise_law"] == "johansen2000",
            "wind_used": self._stage2_wind,
            "v2": cfg["record"] is not None,
            "ice": cfg["ice_ramp"], "emulsify": cfg["emulsification"],
            "q": self._mass_quantum(),
            "alpha_w": windage, "sigma_ln": cfg["sigma_log10"] * math.log(10.0),
        }
        oil = self.record
        if oil is None:
            out.update(rho_o=cfg["rho_kgm3"], mu_o=cfg["mu_pas"], sigma_ow=cfg["sigma_ow"])
        else:
            out.update(rho_a=oil.rho_a, rho_b=oil.rho_b, nu_a=oil.nu_a, nu_k=oil.nu_k,
                       rho15=oil.rho15, mu15=oil.mu15, sigma_ow=oil.sigma_ow,
                       y_max=self._record_value("y_max")[0],
                       f_bull=self._record_value("f_bull")[0], 
                       # without a pour point no temperature lies below it
                       pour_c=-ZERO_CELSIUS if math.isnan(oil.pour_c) else oil.pour_c)
        if by_fractions:
            parts = oil.fractions
            _mass, volume0, _moles = _mixture(*parts.w, parts.w_res, parts.tb_0, parts.tb_step)
            out.update(w_res=parts.w_res, tb_0=parts.tb_0, tb_step=parts.tb_step, volume0=volume0,
                       slick_diam_m=cfg["slick_diam_m"],
                       **{f"w{i + 1}": w for i, w in enumerate(parts.w)})
        return {name: float(value) for name, value in out.items()}

    def preflight(self, context) -> Preflight:
        """The checks before any output, the run constants, the sub-steps of the droplet rise and
        the lines of ``kelp info``."""
        cfg = self.settings
        windage, attribution = self._drag(context)
        self._check_column(context)
        weights = context.seed_weights()
        if weights is not None and cfg["mass_max_kg"] is None:
            raise ValueError("mass_max_kg is required with a weight column in the seed file (the "
                             "same mass quantum in every shard); valid: the largest release mass "
                             "of all seeds, kg")
        self._check_quantum()
        self._check_masses(weights)
        self._check_statistics_weights(context)
        constants = self._constants(context, windage)
        dt = abs(float(context.dt))
        n_sub = max(1, math.ceil(dt / cfg["dt_vert_s"])) if self._vertical else 1
        metadata = {
            "windage": windage,
            "stokes_attribution": attribution,
            "has_seed_weights": int(weights is not None),
            "mass_max_kg": self._mass_max(),
            "mass_quantum_kg": self._mass_quantum(),
            "particle_mass_kg": cfg["particle_mass_kg"],
            "ts_convention": str(context.ts_convention),
            "n_sub": n_sub,
            "max_forcing_interval_s": 3600.0 * cfg["max_forcing_interval_h"],
            "vertical": int(self._vertical),
            "dt_vert_s": cfg["dt_vert_s"],
            "period_kind": cfg["period_kind"],
            "sigma_log10": cfg["sigma_log10"],
        }
        if self.record is not None:
            metadata.update(
                record=self.record.name, record_sha256=self.record.sha256,
                record_product_type=self.record.product_type, record_api=self.record.api,
                rho_b_source=self.record.rho_b_source, nu_k_source=self.record.nu_k_source,
                **{f"{key}_source": self._record_value(key)[1]
                   for key in ("pct_d", "y_max", "f_bull")})
        notes = ((self._oil_note(),) + self._fraction_notes()
                 + (self._mass_note(weights), self._process_note(windage, attribution)))
        if self._vertical:
            notes += (f"sub-steps: {n_sub} (dt {dt:g} s / dt_vert_s {cfg['dt_vert_s']:g} s)",)
        return Preflight(n_sub=n_sub, constants=constants, notes=notes, metadata=metadata)

    def _oil_note(self) -> str:
        cfg, oil = self.settings, self.record
        if oil is None:
            return (f"oil properties: rho {cfg['rho_kgm3']!r} kg m-3, mu {cfg['mu_pas']!r} Pa s, "
                    f"sigma_ow {cfg['sigma_ow']!r} N m-1")

        def effective(label, key):
            value, source = self._record_value(key)
            return f"{label} {value:.4g}" + (" (configured)" if source == "configured" else "")
        parts = [f"rho15 {oil.rho15:.6g} kg m-3", f"mu15 {oil.mu15:.4g} Pa s",
                 f"sigma_ow {oil.sigma_ow:.4g} N m-1", effective("Y_max", "y_max"),
                 effective("F_bull", "f_bull"),
                 "no pour point" if math.isnan(oil.pour_c) else f"pour point {oil.pour_c:g} degC"]
        if oil.rho_b_source == "default":
            parts.append("density measured at one temperature: usual change with temperature")
        if oil.nu_k_source == "default":
            parts.append("viscosity measured at one temperature: usual change with temperature")
        if cfg["evaporation"] == "fingas_log":
            value, source = self._record_value("pct_d")
            parts.append(f"%D {value:.4g} ({source})")
        return f"record: {oil.name} ({oil.product_type}, API {oil.api:g}): " + ", ".join(parts)

    def _fraction_notes(self) -> Tuple[str, ...]:
        """With the law ``fractions``: the range of the fractions and the residue, and what a curve
        that ends early means."""
        if not self._by_fractions:
            return ()
        oil = self.record.fractions
        out = (f"fractions: {N_FRACTIONS} to {oil.high_c:.4g} degC, residue "
               f"{100.0 * oil.w_res:.3g} %",)
        if oil.last_c < _LAST_CUT_LOW and not oil.complete:
            out += (f"the last distillation cut of the record is at {oil.last_c:.4g} degC and "
                    "below 100 %: the rest of the oil is counted as not evaporating",)
        return out

    def _mass_note(self, weights) -> str:
        q, largest = self._mass_quantum(), self._mass_max()
        text = (f"mass: quantum {q!r} kg, max {largest:g} kg "
                f"({float(np.rint(largest / q)):.0f} quanta); ")
        if weights is None:
            return text + f"particle mass {self.settings['particle_mass_kg']:g} kg"
        return text + (f"{weights.size} seed masses {float(weights.min()):g}-"
                       f"{float(weights.max()):g} kg")

    def _process_note(self, windage: float, attribution: str) -> str:
        cfg = self.settings
        parts = [f"evaporation {cfg['evaporation']}"]
        if self._entrainment:
            sea = (f"waves '{cfg['waves_stream']}', hs and {cfg['period_kind']}"
                   if self._reads_waves()
                   else f"JONSWAP from the 10-m wind, fetch {cfg['fetch_m']:g} m")
            parts += [f"entrainment on ({sea})", f"rise {cfg['rise_law']}"]
        else:
            parts.append("entrainment off")
        parts.append((f"wind drag {windage:g}" if windage > 0.0 else "wind drag off")
                     + (f" ({attribution})" if attribution else ""))
        parts.append(f"ice ramp on ({_ICE_RAMP_TEXT} on surfaced oil, per stage; Kh unchanged)"
                     if cfg["ice_ramp"] else "ice ramp off")
        return "processes: " + ", ".join(parts)

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes, from the arguments alone; the switches are ``on`` or ``off``."""
        const, facts = preflight.constants, preflight.metadata
        law = EVAPORATION[int(const["evap_scheme"])]
        out: Dict[str, Any] = {"oil_form": "record" if const["v2"] else "properties",
                               "oil_evaporation": law}
        if law in ("fingas_log", "medslik"):
            out["oil_f_max"] = const["f_max"]
        if law == "fingas_log":
            out["oil_pct_d"] = const["pct_d"]
            out["oil_pct_d_source"] = facts.get("pct_d_source", "configured")
        if law == "medslik":
            out["oil_p0_bar"] = const["p0_bar"]
            out["oil_film_m"] = const["film_m"]
        if law == "fractions":
            numbers = range(N_FRACTIONS)
            out["oil_fractions_tb_k"] = tuple(const["tb_0"] + i * const["tb_step"]
                                              for i in numbers)
            out["oil_fractions_w"] = tuple(const[f"w{i + 1}"] for i in numbers)
            out["oil_residue"] = const["w_res"]
            out["oil_film_m"] = const["film_m"]
            out["oil_slick_diam_m"] = const["slick_diam_m"]
        out["oil_vertical"] = _switch(facts["vertical"])
        out["oil_entrainment"] = _switch(const["entrain"])
        if const["entrain"]:
            out["oil_sea_state"] = SEA_STATES[int(const["jonswap"])]
            if const["jonswap"]:
                out["oil_fetch_m"] = const["fetch"]
            else:
                out["oil_wave_period_role"] = facts["period_kind"]
            out["oil_sigma_log10"] = facts["sigma_log10"]
            out["oil_rise_law"] = RISE_LAWS[int(const["johansen"])]
        out["oil_windage"] = facts["windage"]
        if facts["stokes_attribution"]:
            out["oil_windage_stokes_attribution"] = facts["stokes_attribution"]
        out["oil_ice_ramp"] = _switch(const["ice"])
        if const["ice"]:
            out["oil_ice_ramp_limits"] = ICE_RAMP_LIMITS
            out["oil_kh_scale"] = 1.0
        out["oil_mass_quantum_kg"] = facts["mass_quantum_kg"]
        out["oil_mass_max_kg"] = facts["mass_max_kg"]
        if not facts["has_seed_weights"]:
            out["oil_particle_mass_kg"] = facts["particle_mass_kg"]
        if const["alpha_w"] > 0.0 or const["wind_used"]:
            out["oil_max_forcing_interval_s"] = facts["max_forcing_interval_s"]
        if facts["vertical"]:
            out["oil_dt_vert_s"] = facts["dt_vert_s"]
            out["oil_n_sub"] = facts["n_sub"]
        out["oil_temp_offset"] = const["temp_offset"]
        if facts["ts_convention"] == "teos10":
            out["oil_ts_convention"] = "teos10"
        if const["v2"]:
            for name in ("record", "record_sha256", "record_product_type", "record_api"):
                out[f"oil_{name}"] = facts[name]
            out["oil_density_fit"] = (const["rho_a"], const["rho_b"])
            out["oil_viscosity_fit"] = (const["nu_a"], const["nu_k"])
            out["oil_density_fit_source"] = facts["rho_b_source"]
            out["oil_viscosity_fit_source"] = facts["nu_k_source"]
            out["oil_rho15"] = const["rho15"]
            out["oil_mu15"] = const["mu15"]
        else:
            out["oil_rho_kgm3"] = const["rho_o"]
            out["oil_mu_pas"] = const["mu_o"]
        out["oil_sigma_ow"] = const["sigma_ow"]
        if const["v2"]:
            for name in ("y_max", "f_bull"):
                out[f"oil_{name}"] = const[name]
                out[f"oil_{name}_source"] = facts[f"{name}_source"]
            if const["pour_c"] > -ZERO_CELSIUS:         # absent where the record gives none
                out["oil_pour_point_c"] = const["pour_c"]
            out["oil_emulsification"] = _switch(const["emulsify"])
        if const["entrain"]:
            out["oil_entrainment_caveat"] = ENTRAINMENT_CAVEAT
        return out

    def leg_monitor(self, dt: float) -> Optional[_EntrainmentWatch]:
        """With entrainment the watch on the time step (:class:`_EntrainmentWatch`)."""
        return (_EntrainmentWatch(dt, self.settings["evaporation"] != "none")
                if self._entrainment else None)

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> str:
        """The run-log line with the totals of the nine counters, summed in 64 bits."""
        n = {name: int(np.sum(arrays[name], dtype=np.int64)) for name in _SUMMARY}
        return ("oil: entrained {}, surfaced {}, beached {}; invalid samples (particle-steps so "
                "far): temperature or salinity {}, wind {}, sea state {}, ice {}; oil not lighter "
                "than the water {}; below the pour point {}").format(*(n[k] for k in _SUMMARY))
