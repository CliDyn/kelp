"""Icebergs: bergs that drift with the current and the wind, melt, capsize and run aground.

A particle is one iceberg, or ``berg_scale`` equal ones.  It drifts at the sea surface (status
``SURFACED`` with the reason ``ICEBERG``, depth 0), rests while it is aground (``SETTLED``,
``GROUNDED``) and ends when it has melted (``RETIRED``, ``MELTED``).

Processes and their sources
===========================

- **Wind drift**: the closed solution of the balance of the Coriolis force, the water drag and the
  air drag (Wagner et al. 2017a, Eqs. 6-9), added to the current averaged over the draft.  A
  small berg moves with the wind at about 2 % of its speed; a large one moves with the current and
  slowly across the wind, to the right of it in the northern hemisphere and to the left in the
  southern one.  The article prints the two drag coefficients exchanged; 1.3 belongs to the air and
  0.9 to the water, as in the iceberg models after Martin and Adcroft (2010).
- **Sea ice**: in dense, strong ice the berg moves with the ice.  Its share grows from 0 to 1
  between the concentrations 0.86 and 0.90 and between the ice strengths 7000 and 10 000 N/m;
  the strength is ``20 000 h exp(-20 (1 - A))`` with the ice volume per area ``h`` (Rackow et al.
  2017, and the FESOM2 iceberg code, which starts the second ramp at 7000 N/m, not at the 8000
  N/m of the article).  A berg longer than ``lock_max_length_m`` takes no share of the ice velocity.
- **Melt at the base**: ``0.58 du^0.8 (T + 4) / L^0.2`` m/day with the speed ``du`` of the water
  that passes the keel and the length ``L`` (Weeks and Campbell 1973, the turbulent
  flow along a flat plate; used for the base since Bigg et al. 1997), only where the water at the
  surface is above its freezing point; or the balances of heat and salt at the base
  with the freezing point there (the three equations of Jenkins et al. 2010).  Either law takes
  ``sqrt(du^2 + slip_background^2)`` for the speed.
- **Melt at the sides**: ``7.62e-3 T + 1.29e-3 T^2`` m/day, never below 0, a fit to the melt of
  icebergs by rising water (Neshyba and Josberger 1980), with the temperature at the surface or
  averaged over the draft (Merino et al. 2016); or with the temperature above the freezing point
  in place of ``T`` (Rackow et al. 2017).
- **Erosion by waves** at the sides: ``(T + 2)/12`` times the sea state ``1.5 w^0.5 + 0.1 w`` of the
  wind ``w`` relative to the surface current (Martin and Adcroft 2010), or the form of England et
  al. (2020) with the wind alone; both times ``1 + cos(pi A^3)``, so that dense ice damps the waves.
- Each of the three rates is multiplied by a factor of the settings.
- **Capsize**: a berg rolls over its long side, and its width and thickness change places, when
  the width falls below ``sqrt(6 r (1 - r))`` times the thickness, ``r`` the density of the berg
  over that of the water (Wagner et al. 2017b, Eq. 3).
- **Breakup** (``breakup: england2020``): the foot under the water line bends the long side of a
  berg until pieces of ``3 l`` by ``l`` break off, ``l = pi / (2 sqrt 2) (B / (g rho_w))^(1/4)``
  with the stiffness ``B = E H^3 / (12 (1 - nu^2))`` (England et al. 2020).  Their number in a step
  is drawn from a Poisson distribution of ``breakup_rate_per_day``; each takes ``3 l^2 / W`` from
  the length, which stays above ``3 l``.  A berg aground and one in ice of a concentration above 0.5
  do not break.  The mass leaves the berg and is counted; the pieces are not followed here.
- **Breakup** (``breakup: huth2022``): no draw, but the area of the foot itself (Huth et al. 2022).
  The erosion lengthens the foot, the melt at the sides shortens it, and each time it covers ``3 l``
  by ``l_f`` a piece of ``3 l`` by ``l`` breaks off; ``l_f`` is the length of foot whose buoyancy
  bends the ice up to ``breakup_yield_stress`` (their Eq. 12).  A berg wider than ``3 l`` loses the
  area of a piece from both sides (Eq. 16), a narrower one ``3 l^2 / W`` from the length as above,
  and only the foot along its two short sides counts.  A berg aground neither grows a foot nor
  breaks; the ice concentration has no part in it but that it damps the erosion.  The article does
  not say how the eroded mass becomes an area of foot.  We read its wording, ice "eroded from the
  iceberg freeboard" and melted below the sea level, as the eroded volume over the freeboard minus
  the side melt over the draft: the foot stays with the berg until a piece takes it.
- **Grounding**: a berg rests while its draft exceeds the depth of the bed plus the elevation of
  the sea surface; it goes on melting and floats again when it is thin enough (Rackow et al. 2017).
- **Coasts**: a coast, and the front of an ice shelf, takes only the motion against it; the berg
  slides along (:func:`kelp.engine.coast.hold_at_coast`).

The melt of a step is taken from the thickness first, then from the sides by melt and by erosion
(as Marsh et al. 2015); the breakup comes last, with the sizes that the melt and the capsize
left.  Masses are kept as whole multiples of a quantum, so that the present mass, the three melted
masses and the mass broken off always add up exactly to the released mass.

Settings (defaults shown, except for the sizes and the names)
=============================================================

::

    length_m: {source: seed_column, column: 7}      # m, or one number for all bergs
    width_m: {source: seed_column, column: 8}       # m; length and width in either order
    thickness_m: {source: seed_column, column: 9}   # m, the whole thickness, not the draft
    scale: 1.0                  # bergs per particle; also {source: seed_column, column: k}
    temp_var: temp              # required with decay
    salt_var: salt              # required with basal_gate: freezing, basal_law: three_equation and
    #                             side_melt: rackow2017
    atmos_stream: atmos         # the 10-m wind, roles u10 and v10
    ice_stream: ice             # required with lock: roles conc, u, v and the thickness_source
    current: draft_mean         # draft_mean | surface
    lock: true                  # the berg moves with dense, strong ice
    lock_strength: true         # false: the ice concentration alone decides
    # lock_max_length_m: 80000  # m, a longer berg is not carried by the ice; default: no limit
    thickness_source: volume    # the role of the ice stream: volume (per area) | thickness
    decay: true                 # false: the bergs do not melt
    coeffs: martin_adcroft2010  # martin_adcroft2010 | england2020: the coefficients of the basal
    #                             and the side melt
    basal_law: weeks_campbell1973  # weeks_campbell1973 | three_equation (Jenkins et al. 2010)
    basal_level: keel           # keel | surface: the temperature of the basal melt, and for the
    #                             three equations the salinity
    slip_ref: keel              # keel | current: the water whose speed past the berg melts the base
    slip_background: 0.0        # m s-1, the rms speed at the base that the current does not have
    #                             (tides, eddies); only in the basal melt
    basal_gate: freezing        # freezing | none; with basal_law: weeks_campbell1973 only
    # with basal_law: three_equation only:
    # heat_transfer: 1.1e-3     # the transfer of heat per speed (Stanton number)
    # salt_transfer: 3.1e-5     # the same for salt
    # ice_temperature: -15.0    # degC, inside the berg
    side_melt: merino2016       # merino2016 (mean over the draft) | neshyba_josberger1980
    #                             (surface) | rackow2017
    erosion: martin_adcroft2010  # martin_adcroft2010 | england2020
    slip_floor: 0.01            # m s-1, the least speed of the water past the berg
    basal_factor: 1.0           # multiplies the melt at the base ...
    side_factor: 1.0            # ... at the sides ...
    erosion_factor: 1.0         # ... and the erosion; 0 switches the term off
    capsize: true
    breakup: none               # none | england2020 | huth2022 (needs decay)
    # with a breakup only:
    # breakup_youngs_modulus: 1.0e8  # Pa, of the ice; sets the size of the pieces. Default 1e8 for
    #                             england2020, whose article does not print it (it gives its l of
    #                             320-550 m), and 1e7 for huth2022, as the article recommends
    # with breakup: england2020 only:
    # breakup_rate_per_day: 4.0 # the mean number of pieces that break off in a day
    # seed: 7                   # of the draws; default: numerics.diffusion.seed
    # with breakup: huth2022 only:
    # breakup_yield_stress: 2.5e5  # Pa, of the ice; sets the length of the foot that breaks off
    grounding: true
    # bed_map: {map: bed, under: footprint}  # the bed from the map data.maps.bed, where it has a
    #                             value; under: footprint (the least depth within half a length of
    #                             the centre) | centre. Default: the bed of the mesh
    boundaries_as_coast: false  # true: a regional mesh, every edge of which acts as a coast
    rho_berg: 850.0             # kg m-3
    rho_water: 1025.0           # kg m-3
    c_air: 1.3                  # the drag coefficients of the wind drift
    c_water: 0.9
    # gamma: 0.018659           # the wind drift of a small berg per wind speed; default: from the
    #                             densities and the drag coefficients
    mass_quantum_kg: 1000.0
    max_forcing_interval_h: 6.0 # wind records further apart than this give a warning
    ocean_max_interval_d: 1.0   # the same for the run's own output ...
    ice_max_interval_d: 1.0     # ... and for the ice

A 2-D run has the surface layer only and needs ``current: surface``,
``side_melt: neshyba_josberger1980``, ``basal_level: surface`` and ``slip_ref: current``. Every
particle of a run is a berg: other physics modules but ``tides``, diffusion and backward runs are refused.

References
==========

- Bigg, G. R. et al. (1997), Cold Reg. Sci. Technol. 26, 113-135.
- England, M. R., T. J. W. Wagner and I. Eisenman (2020), Sci. Adv. 6, eabd1273.
- Huth, A., A. Adcroft and O. Sergienko (2022), J. Adv. Model. Earth Syst. 14, e2021MS002869.
- Jenkins, A., K. W. Nicholls and H. F. J. Corr (2010), J. Phys. Oceanogr. 40, 2298-2312.
- Marsh, R. et al. (2015), Geosci. Model Dev. 8, 1547-1562.
- Martin, T. and A. Adcroft (2010), Ocean Modelling 34, 111-124.
- Merino, N. et al. (2016), Ocean Modelling 104, 99-110.
- Neshyba, S. and E. G. Josberger (1980), J. Phys. Oceanogr. 10, 1681-1685.
- Rackow, T. et al. (2017), J. Geophys. Res. Oceans 122, 3170-3190.
- Wagner, T. J. W., R. W. Dell and I. Eisenman (2017a), J. Phys. Oceanogr. 47, 1605-1616.
- Wagner, T. J. W., A. A. Stern, R. W. Dell and I. Eisenman (2017b), Ocean Modelling 117, 88-96.
- Weeks, W. F. and W. J. Campbell (1973), J. Glaciol. 12(65), 207-233.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import inspect
import math
import numbers
import warnings
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops, seawater
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources, RunShape)

__all__ = ["KERNEL_FUNCTIONS", "KEYS", "MODULE_ID", "Iceberg", "foot_factor",
           "fragment_factor", "fragment_length", "iceberg_book", "iceberg_book_england",
           "iceberg_book_huth", "iceberg_drift", "iceberg_init_draft",
           "iceberg_init_longer", "iceberg_init_mass", "iceberg_init_quanta",
           "iceberg_init_shorter", "iceberg_init_status", "iceberg_init_value",
           "iceberg_init_volume", "iceberg_lock", "iceberg_lock_strong", "iceberg_step",
           "iceberg_step_2d"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["iceberg"])
MODULE_ID = 41

# Statuses in the kernels: 6 SURFACED, 7 SETTLED, 8 RETIRED; reasons: 6 MELTED, 10 GROUNDED,
# 12 ICEBERG (kelp.api.ParticleStatus, StatusReason).

PI = 3.141592653589793
DEG2RAD = PI / 180.0
OMEGA = 7.2921e-5           # rotation of the Earth, s-1
DAY = 86400.0               # s
F_MIN = 1e-7                # s-1: the least Coriolis parameter in the wind drift (the equator)
S_MIN = 1.0                 # m: the least size L W/(L + W) in the wind drift
A_ZONE = 0.86               # the ice concentration where the berg starts to follow the ice ...
A_SILL = 0.90               # ... and where it follows it fully
P_ZONE = 7000.0             # N m-1: the same for the strength of the ice
P_SILL = 10000.0
P_STAR = 20000.0            # N m-2: the ice strength per metre of ice ...
C_STAR = 20.0               # ... and its decay with the open water
T_ICE = -4.0                # degC: the temperature of the berg in the law of Weeks and Campbell
A1 = 8.7e-6                 # England et al. (2020): the erosion per (wind speed)^0.5 ...
A2 = 5.8e-7                 # ... and per wind speed
# the three equations (Jenkins et al. 2010): the freezing point at the base ...
TF_S = -0.0573              # degC per unit of salinity
TF_0 = 0.0832               # degC
TF_P = -7.53e-4             # degC per dbar
# ... and the heat of the water and of the ice
C_SEA = 3974.0              # J kg-1 K-1: the heat capacity of the water ...
C_ICE = 2009.0              # ... and of the ice
L_ICE = 3.34e5              # J kg-1: the latent heat of the ice
# the breakup
GRAVITY = 9.81              # m s-2
POISSON_RATIO = 0.3         # of the ice
BREAKUP_CONC = 0.5          # England et al. (2020): no breakup above this ice concentration


# ---------------------------------------------------------------------------
# Release
# ---------------------------------------------------------------------------

def iceberg_init_status():
    """The initial state of a berg: ``SURFACED`` (6) with the reason ``ICEBERG`` (12)."""
    return (6, 12)


def iceberg_init_longer(a, b):
    """The length: the longer of the two horizontal sides, m."""
    return ops.maximum(a, b)


def iceberg_init_shorter(a, b):
    """The width: the shorter of the two horizontal sides, m."""
    return ops.minimum(a, b)


def iceberg_init_value(x):
    """A property that starts at the value given (the thickness, the number of bergs)."""
    return x


def iceberg_init_draft(berg_thickness, ratio):
    """The draft, m; ``ratio`` is the density of the berg over that of the water."""
    return ratio * berg_thickness


def iceberg_init_volume(berg_length, berg_width, berg_thickness):
    """The volume of one berg, m3."""
    return berg_length * berg_width * berg_thickness


def iceberg_init_quanta(berg_v0, berg_scale, rho, q):
    """The released mass of all ``berg_scale`` bergs in quanta of ``q`` kg, a whole number."""
    return ops.rint(berg_scale * rho * berg_v0 / q)


def iceberg_init_mass(berg_q0, q):
    """The released mass, kg."""
    return berg_q0 * q


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

def _wagner_ab(lam):
    """The shares ``(a, b)`` of the wind drift across and along the wind: ``-alpha`` and ``beta``
    of Wagner et al. (2017a, Eq. 8), written without their cancelling differences.  One form
    below ``lam = 1`` and one above, each on a limited argument, so neither can overflow."""
    lo = ops.minimum(lam, 1.0)
    lo2 = lo * lo
    lo4 = lo2 * lo2
    s = ops.sqrt(1.0 + 4.0 * lo4)
    a_lo = 2.0 * lo / (1.0 + s)
    b_lo = lo * lo2 * ops.sqrt(2.0 / ((1.0 + lo4) * s + 1.0 + 3.0 * lo4))
    u = 1.0 / ops.maximum(lam, 1.0)
    u2 = u * u
    u4 = u2 * u2
    t = ops.sqrt(u4 + 4.0)
    a_hi = 2.0 * u / (u2 + t)
    b_hi = ops.sqrt(2.0 / ((u4 + 1.0) * t + u4 * u2 + 3.0 * u2))
    return ops.select(lam > 1.0, a_hi, a_lo), ops.select(lam > 1.0, b_hi, b_lo)


def iceberg_drift(status, time_dir, lat_geo, u_anom, v_anom, u_anom_ok, v_anom_ok, u10, v10,
                  u10_ok, v10_ok, berg_length, berg_width, gamma, c_water):
    """``(du, dv)``, the velocity of a drifting berg relative to the top layer of the ocean: the
    current averaged over the draft minus that of the top layer (``u_anom``, ``v_anom``) plus
    the wind drift of Wagner et al. (2017a, Eqs. 6-9).  A missing wind gives no wind drift, a
    missing column the velocity of the top layer; any status but ``SURFACED`` gives +0.0."""
    column_ok = (u_anom_ok != 0) & (v_anom_ok != 0)
    wind_ok = (u10_ok != 0) & (v10_ok != 0)
    ua = ops.select(wind_ok, u10, 0.0)
    va = ops.select(wind_ok, v10, 0.0)
    f = 2.0 * OMEGA * ops.sin(lat_geo * DEG2RAD)
    sides = berg_length + berg_width
    size = berg_length * berg_width / ops.select(sides > 0.0, sides, 1.0)
    lam = (gamma * c_water * ops.sqrt(ua * ua + va * va)
           / (PI * ops.maximum(ops.abs(f), F_MIN) * ops.maximum(size, S_MIN)))
    a, b = _wagner_ab(lam)
    a = ops.select(f < 0.0, -a, a)     # to the right of the wind in the north, left in the south
    du = ops.select(column_ok, u_anom, 0.0) + gamma * (a * va + b * ua)
    dv = ops.select(column_ok, v_anom, 0.0) + gamma * (b * va - a * ua)
    on = status == 6
    return ops.select(on, time_dir * du, 0.0), ops.select(on, time_dir * dv, 0.0)


# ---------------------------------------------------------------------------
# Sea-ice lock
# ---------------------------------------------------------------------------

def _ramp(x, zone, sill):
    """0 below ``zone``, 1 above ``sill``, linear between."""
    return ops.clip((x - zone) / (sill - zone), 0.0, 1.0)


def _carried(length, lock_max_length_m):
    """The ice can carry a berg of this ``length``: one of exactly the limit too."""
    return length <= lock_max_length_m


def iceberg_lock(lock_conc, lock_conc_ok, lock_uv_ok, berg_length, lock_max_length_m):
    """The share of the ice velocity in the velocity of the berg, from the ice concentration
    alone; 0 without a concentration or an ice velocity, and for a berg longer than the limit."""
    ok = (lock_conc_ok != 0) & (lock_uv_ok != 0) & _carried(berg_length, lock_max_length_m)
    return ops.select(ok, _ramp(ops.clip(lock_conc, 0.0, 1.0), A_ZONE, A_SILL), 0.0)


def iceberg_lock_strong(lock_conc, lock_conc_ok, lock_uv_ok, lock_thick, lock_thick_ok, berg_length,
                        lock_max_length_m):
    """As :func:`iceberg_lock`, times the ramp of the ice strength; 0 also without a thickness.
    ``lock_thick`` is the thickness of the ice itself, the volume per area over the concentration
    as sampled (a remapped one may exceed 1): the product with that concentration gives the
    volume back."""
    conc = ops.clip(lock_conc, 0.0, 1.0)
    strength = P_STAR * (lock_thick * lock_conc) * ops.exp(-C_STAR * (1.0 - conc))
    ok = ((lock_conc_ok != 0) & (lock_uv_ok != 0) & (lock_thick_ok != 0)
          & _carried(berg_length, lock_max_length_m))
    return ops.select(ok, _ramp(conc, A_ZONE, A_SILL) * _ramp(strength, P_ZONE, P_SILL), 0.0)


# ---------------------------------------------------------------------------
# Melt, capsize and grounding, once per step
# ---------------------------------------------------------------------------

def _t_freeze(s, p):
    """The freezing point of sea water, degC, at the practical salinity ``s`` and the pressure
    ``p`` in dbar (UNESCO)."""
    return (-0.0575 + 1.710523e-3 * ops.sqrt(ops.abs(s)) - 2.154996e-4 * s) * s - 7.53e-4 * p


def _three_equations(speed, temp, salt, p, ratio, g_t, g_s, t_ice):
    """The loss of the thickness, m/day, by the three equations (Jenkins et al. 2010) in water of
    ``temp`` degC and salinity ``salt`` that passes the base at ``speed`` m/s and the pressure
    ``p`` dbar; ``ratio`` is the density of the berg over that of the water, ``g_t`` and ``g_s``
    are the transfers of heat and salt per speed, ``t_ice`` is the temperature inside the berg.
    Never below 0; 0 in water without salt.

    With the salinity ``S_b`` at the base and the melt ``w`` in m of water per second,
    ``T_b = TF_S S_b + TF_0 + TF_P p``, ``C_SEA g_t speed (temp - T_b) = w (L_ICE + C_ICE (T_b -
    t_ice))`` and ``g_s speed (salt - S_b) = w S_b``.  For the melt per speed ``y = w / speed =
    g_s (salt / S_b - 1)`` they give ``heat y^2 + b y - g_s drive = 0`` with ``heat > 0``.  Its
    larger root is taken in the form that does not subtract, so it is exact also just above the
    freezing point."""
    fresh = TF_0 + TF_P * p             # the freezing point without salt
    heat = L_ICE + C_ICE * (fresh - t_ice)
    drive = C_SEA * g_t * ops.maximum(temp - (TF_S * salt + fresh), 0.0)
    b = g_s * heat - (C_SEA * g_t - C_ICE * g_s) * TF_S * salt - drive
    # s is above 0: without a drive b is above 0
    s = ops.abs(b) + ops.sqrt(b * b + 4.0 * heat * g_s * drive)
    y = ops.select(b > 0.0, 2.0 * g_s * drive / s, s / (2.0 * heat))
    return ops.select(salt > 0.0, speed * y / ratio * DAY, 0.0)


def _melt_rates(slip, t_top, t_keel, side_rate, t_mean, s_top, s_keel, s_mean, u_top, v_top, u10,
                v10, conc, berg_length, berg_draft, ratio, cb, b1, b2, t_offset, basal_keel, gate,
                three_eq, heat_transfer, salt_transfer, ice_temperature, side_kind, england,
                basal_factor, side_factor, erosion_factor):
    """``(basal, side, erosion)``, the loss of the thickness and, twice, of the length and the
    width, in m/day, each times its factor.  The ``side_rate`` is a mean over the draft in m/day
    already; the temperatures are the stored ones, ``t_offset`` above degC."""
    top = t_top - t_offset
    base = ops.select(basal_keel != 0, t_keel - t_offset, top)
    length = ops.select(berg_length > 0.0, berg_length, 1.0)
    basal = ops.maximum(cb * ops.pow(slip, 0.8) * (base - T_ICE) / ops.pow(length, 0.2), 0.0)
    basal = ops.select((gate == 0) | (top > _t_freeze(s_top, 0.0)), basal, 0.0)
    basal = ops.select(three_eq != 0,
                       _three_equations(slip, base, ops.select(basal_keel != 0, s_keel, s_top),
                                        berg_draft, ratio, heat_transfer, salt_transfer,
                                        ice_temperature), basal)
    # the pressure at half the draft: 1 dbar per metre
    drive = ops.maximum(t_mean - t_offset - _t_freeze(s_mean, 0.5 * berg_draft), 0.0)
    side = ops.select(side_kind == 0, side_rate,
                      ops.select(side_kind == 1, ops.maximum(b1 * top + b2 * top * top, 0.0),
                                 (b1 + b2 * drive) * drive))
    damp = 1.0 + ops.cos(PI * (conc * conc * conc))
    du = u10 - u_top
    dv = v10 - v_top
    w = ops.sqrt(du * du + dv * dv)
    waves = ops.maximum((1.0 / 12.0) * (top + 2.0) * (1.5 * ops.sqrt(w) + 0.1 * w) * damp, 0.0)
    wind = ops.sqrt(u10 * u10 + v10 * v10)
    waves_england = 0.5 * damp * (A1 * ops.sqrt(wind) + A2 * wind) * DAY
    erosion = ops.select(england != 0, waves_england, waves)
    return basal * basal_factor, side * side_factor, erosion * erosion_factor


def _quanta(volume, berg_v0, berg_q0, cap):
    """The mass of the berg in quanta at a ``volume``, at most ``cap``."""
    v0 = ops.select(berg_v0 > 0.0, berg_v0, 1.0)
    return ops.minimum(ops.rint(berg_q0 * (volume / v0)), cap)


def _second(_i, carry):
    """The body of a loop that takes over the second value of the carry."""
    return carry[1], carry[1]


def _step(dt, status0, held, slid, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref, u_ref_ok,
          v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel, t_keel_ok, side_rate,
          side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_keel, s_keel_ok, s_mean, s_mean_ok, u10,
          v10, u10_ok, v10_ok, conc, conc_ok, thick, thick_ok, all_masked, berg_length, berg_width,
          berg_thickness, berg_draft, berg_v0, berg_q0, berg_melt_basal, berg_melt_side,
          berg_melt_erosion, berg_calved, berg_n_capsized, berg_n_held, berg_n_slid, berg_n_locked,
          berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c,
          slip_floor, slip_background, cb, b1, b2, t_offset, decay, basal_keel, gate, three_eq,
          heat_transfer, salt_transfer, ice_temperature, side_kind, england, basal_factor,
          side_factor, erosion_factor, capsize, grounding, lock_on, strength_on, lock_max_length_m):
    """The step of one berg: melt, capsize, then the grounding test with the new draft.
    ``(status, reason)`` and the eighteen properties of :func:`iceberg_step`."""
    # the speed of the water past the base; a berg aground or held at a coast is at rest
    rest = (status0 == 7) | (held != 0)
    du = ops.select(rest, 0.0, u_start) - u_ref
    dv = ops.select(rest, 0.0, v_start) - v_ref
    slip = ops.maximum(ops.sqrt(du * du + dv * dv + slip_background * slip_background), slip_floor)

    # melt; a sample that is missing and needed leaves the berg as it is
    water_ok = ((u_ref_ok != 0) & (v_ref_ok != 0) & (u_top_ok != 0) & (v_top_ok != 0)
                & (t_top_ok != 0) & (t_keel_ok != 0) & (side_ok != 0) & (t_mean_ok != 0)
                & (s_top_ok != 0) & (s_keel_ok != 0) & (s_mean_ok != 0))
    wind_ok = (u10_ok != 0) & (v10_ok != 0)
    melts = (decay != 0) & water_ok
    ice = ops.select(conc_ok != 0, ops.clip(conc, 0.0, 1.0), 0.0)
    ua = ops.select(wind_ok, u10, 0.0)
    va = ops.select(wind_ok, v10, 0.0)
    basal, side, erosion = _melt_rates(slip, t_top, t_keel, side_rate, t_mean, s_top, s_keel,
                                       s_mean, u_top, v_top, ua, va, ice, berg_length, berg_draft,
                                       ratio, cb, b1, b2, t_offset, basal_keel, gate, three_eq,
                                       heat_transfer, salt_transfer, ice_temperature, side_kind,
                                       england, basal_factor, side_factor, erosion_factor)
    d_basal = ops.select(melts, basal, 0.0) / DAY * dt
    d_side = ops.select(melts, side, 0.0) / DAY * dt
    d_erosion = ops.select(melts, erosion, 0.0) / DAY * dt
    h = ops.maximum(berg_thickness - d_basal, 0.0)
    l1 = ops.maximum(berg_length - d_side, 0.0)
    w1 = ops.maximum(berg_width - d_side, 0.0)
    l2 = ops.maximum(l1 - d_erosion, 0.0)
    w2 = ops.maximum(w1 - d_erosion, 0.0)

    # the mass in quanta: the three losses add up to the difference
    q_old = berg_q0 - berg_melt_basal - berg_melt_side - berg_melt_erosion - berg_calved
    q1 = ops.select(melts, _quanta(berg_length * berg_width * h, berg_v0, berg_q0, q_old), q_old)
    q2 = ops.select(melts, _quanta(l1 * w1 * h, berg_v0, berg_q0, q1), q_old)
    q3 = ops.select(melts, _quanta(l2 * w2 * h, berg_v0, berg_q0, q2), q_old)
    gone = q3 == 0.0
    l2 = ops.select(gone, 0.0, l2)
    w2 = ops.select(gone, 0.0, w2)
    h = ops.select(gone, 0.0, h)

    # capsize
    rolls = (capsize != 0) & (h > 0.0) & (w2 / ops.select(h > 0.0, h, 1.0) < eps_c)
    length = ops.select(rolls, ops.maximum(l2, h), l2)
    width = ops.select(rolls, ops.minimum(l2, h), w2)
    thickness = ops.select(rolls, w2, h)
    draft = ratio * thickness

    # grounding; equality floats
    column = depth_nn + eta_nn
    bed_ok = ops.isfinite(column)
    tests = (grounding != 0) & bed_ok & (gone == 0)
    aground = status0 == 7
    grounds = tests & (draft > column) & (aground == 0)
    floats = tests & (draft <= column) & aground
    status = ops.select(gone, 8, ops.select(grounds, 7, ops.select(floats, 6, 0)))
    reason = ops.select(gone, 6, ops.select(grounds, 10, ops.select(floats, 12, 0)))

    # the depth of the water, 0 where the mesh has no bed or a value is missing: a loop of one pass
    # or none, because a value that is not finite may not enter a select
    known = ops.select(bed_ok & (depth_nn > 0.0), 1, 0)
    water = ops.fori_loop(0, known, _second, (0.0, column))[0]
    # the share of the ice in the velocity of the berg, with the ice at the step end and the length
    # that the drift of the step had
    uv_ok = all_masked == 0
    share = ops.select(strength_on != 0,
                       iceberg_lock_strong(conc, conc_ok, uv_ok, thick, thick_ok, berg_length,
                                           lock_max_length_m),
                       iceberg_lock(conc, conc_ok, uv_ok, berg_length, lock_max_length_m))
    locked = (lock_on != 0) & (status0 == 6) & (share >= LOCKED_SHARE)
    # the ice samples that the lock needed in this step
    no_ice = ((lock_on != 0) & (status0 == 6) & (ice >= A_ZONE)
              & _carried(berg_length, lock_max_length_m)
              & ((all_masked != 0) | ((strength_on != 0) & (thick_ok == 0))))
    return (status, reason, length, width, thickness, draft, water, q3 * q,
            berg_melt_basal + (q_old - q1), berg_melt_side + (q1 - q2),
            berg_melt_erosion + (q2 - q3), (q_old - q3) * q,
            berg_n_capsized + ops.select(rolls, 1.0, 0.0),
            berg_n_held + ops.select(held != 0, 1.0, 0.0),
            berg_n_slid + ops.select(slid != 0, 1.0, 0.0),
            berg_n_locked + ops.select(locked, 1.0, 0.0),
            berg_n_no_wind + ops.select(wind_ok == 0, 1.0, 0.0),
            berg_n_no_water + ops.select((decay != 0) & (water_ok == 0), 1.0, 0.0),
            berg_n_no_ice + ops.select(no_ice, 1.0, 0.0),
            berg_n_no_bed + ops.select((grounding != 0) & (bed_ok == 0), 1.0, 0.0))


def iceberg_step(dt, status0, held, slid, z_top, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref,
                 u_ref_ok, v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel,
                 t_keel_ok, side_rate, side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_keel,
                 s_keel_ok, s_mean, s_mean_ok, u10, v10, u10_ok, v10_ok, conc, conc_ok, thick,
                 thick_ok, all_masked, berg_length, berg_width, berg_thickness, berg_draft, berg_v0,
                 berg_q0, berg_melt_basal, berg_melt_side, berg_melt_erosion, berg_calved,
                 berg_n_capsized, berg_n_held, berg_n_slid, berg_n_locked, berg_n_no_wind,
                 berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c, slip_floor,
                 slip_background, cb, b1, b2, t_offset, decay, basal_keel, gate, three_eq,
                 heat_transfer, salt_transfer, ice_temperature, side_kind, england, basal_factor,
                 side_factor, erosion_factor, capsize, grounding, lock_on, strength_on,
                 lock_max_length_m):
    """One step of a berg in a 3-D run: ``(status, reason, z)`` and the properties ``berg_length``,
    ``berg_width``, ``berg_thickness``, ``berg_draft``, ``berg_water_depth``, ``berg_mass``,
    ``berg_melt_basal``, ``berg_melt_side``, ``berg_melt_erosion``, ``berg_dmelt``,
    ``berg_n_capsized``, ``berg_n_held``, ``berg_n_slid``, ``berg_n_locked``, ``berg_n_no_wind``,
    ``berg_n_no_water``, ``berg_n_no_ice``, ``berg_n_no_bed``.

    The samples are those of the step start, each with its validity (1 where the options do not
    ask for it); ``u_start``, ``v_start`` is the velocity of the berg there (of one that slid, that
    along the coast), ``u_ref``, ``v_ref`` the current that its slip refers to. The ice, the bed
    depth ``depth_nn`` and the elevation ``eta_nn`` are those of the step end. ``side_kind`` is 0
    for the mean of the rate over the draft, 1 for the surface, 2 for the temperature above the
    freezing point; ``three_eq`` turns on the three equations for the base.  ``berg_calved`` is the
    mass broken off before this step, in quanta (0 without a breakup)."""
    (status, reason, length, width, thickness, draft, water, mass, melt_basal, melt_side,
     melt_erosion, dmelt, n_capsized, n_held, n_slid, n_locked, n_no_wind, n_no_water, n_no_ice,
     n_no_bed) = _step(
        dt, status0, held, slid, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref, u_ref_ok,
        v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel, t_keel_ok, side_rate,
        side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_keel, s_keel_ok, s_mean, s_mean_ok, u10, v10,
        u10_ok, v10_ok, conc, conc_ok, thick, thick_ok, all_masked, berg_length, berg_width,
        berg_thickness, berg_draft, berg_v0, berg_q0, berg_melt_basal, berg_melt_side,
        berg_melt_erosion, berg_calved, berg_n_capsized, berg_n_held, berg_n_slid, berg_n_locked,
        berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c, slip_floor,
        slip_background, cb, b1, b2, t_offset, decay, basal_keel, gate, three_eq, heat_transfer,
        salt_transfer, ice_temperature, side_kind, england, basal_factor, side_factor,
        erosion_factor, capsize, grounding, lock_on, strength_on, lock_max_length_m)
    return (status, reason, z_top, length, width, thickness, draft, water, mass, melt_basal,
            melt_side, melt_erosion, dmelt, n_capsized, n_held, n_slid, n_locked, n_no_wind,
            n_no_water, n_no_ice, n_no_bed)


def iceberg_step_2d(dt, status0, held, slid, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref,
                    u_ref_ok, v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel,
                    t_keel_ok, side_rate, side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_keel,
                    s_keel_ok, s_mean, s_mean_ok, u10, v10, u10_ok, v10_ok, conc, conc_ok, thick,
                    thick_ok, all_masked, berg_length, berg_width, berg_thickness, berg_draft,
                    berg_v0, berg_q0, berg_melt_basal, berg_melt_side, berg_melt_erosion,
                    berg_calved, berg_n_capsized, berg_n_held, berg_n_slid, berg_n_locked,
                    berg_n_no_wind, berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c,
                    slip_floor, slip_background, cb, b1, b2, t_offset, decay, basal_keel, gate,
                    three_eq, heat_transfer, salt_transfer, ice_temperature, side_kind, england,
                    basal_factor, side_factor, erosion_factor, capsize, grounding, lock_on,
                    strength_on, lock_max_length_m):
    """:func:`iceberg_step` in a 2-D run: the same without the depth."""
    return _step(dt, status0, held, slid, depth_nn, eta_nn, u_start, v_start, u_ref, v_ref,
                 u_ref_ok, v_ref_ok, u_top, v_top, u_top_ok, v_top_ok, t_top, t_top_ok, t_keel,
                 t_keel_ok, side_rate, side_ok, t_mean, t_mean_ok, s_top, s_top_ok, s_keel,
                 s_keel_ok, s_mean, s_mean_ok, u10, v10, u10_ok, v10_ok, conc, conc_ok, thick,
                 thick_ok, all_masked, berg_length, berg_width, berg_thickness, berg_draft, berg_v0,
                 berg_q0, berg_melt_basal, berg_melt_side, berg_melt_erosion, berg_calved,
                 berg_n_capsized, berg_n_held, berg_n_slid, berg_n_locked, berg_n_no_wind,
                 berg_n_no_water, berg_n_no_ice, berg_n_no_bed, ratio, q, eps_c, slip_floor,
                 slip_background, cb, b1, b2, t_offset, decay, basal_keel, gate, three_eq,
                 heat_transfer, salt_transfer, ice_temperature, side_kind, england, basal_factor,
                 side_factor, erosion_factor, capsize, grounding, lock_on, strength_on,
                 lock_max_length_m)


def iceberg_no_map(z_top, depth_map_ok, berg_n_no_map):
    """The ``post_step`` kernel of a 3-D run with ``bed_map``: ``(status, reason, z)`` without a
    proposal, and ``berg_n_no_map``, the steps in which the map had no value under the berg."""
    return 0, 0, z_top, berg_n_no_map + ops.select(depth_map_ok == 0, 1.0, 0.0)


def iceberg_no_map_2d(depth_map_ok, berg_n_no_map):
    """:func:`iceberg_no_map` in a 2-D run, without a depth."""
    return 0, 0, berg_n_no_map + ops.select(depth_map_ok == 0, 1.0, 0.0)


def iceberg_book(status0, status, reason, berg_n_grounded, berg_n_refloated):
    """``(berg_n_grounded, berg_n_refloated)`` once the status of the step is settled.  A berg that
    runs aground in the step of its release counts."""
    grounded = (status == 7) & (reason == 10) & (status0 != 7)
    refloated = (status0 == 7) & (status == 6)
    return (berg_n_grounded + ops.select(grounded, 1.0, 0.0),
            berg_n_refloated + ops.select(refloated, 1.0, 0.0))


# ---------------------------------------------------------------------------
# Breakup, once the status of the step is settled
# ---------------------------------------------------------------------------

def fragment_factor(youngs_modulus: float, rho_water: float) -> float:
    """The factor of the length ``l`` of a piece (England et al. 2020): ``l = factor H^(3/4)`` in m
    for ice of the thickness ``H`` in m and ``youngs_modulus`` in Pa."""
    stiffness = youngs_modulus / (12.0 * (1.0 - POISSON_RATIO ** 2))
    return PI / (2.0 * math.sqrt(2.0)) * (stiffness / (GRAVITY * rho_water)) ** 0.25


def fragment_length(thickness, youngs_modulus: float, rho_water: float):
    """The length ``l`` of the pieces, m, that break off a berg of this ``thickness`` (a number or
    an array, m); a piece is ``l`` by ``3 l``."""
    return fragment_factor(youngs_modulus, rho_water) * thickness ** 0.75


def foot_factor(youngs_modulus: float, yield_stress: float, rho_berg: float,
                rho_water: float) -> float:
    """The factor of the length ``l_f`` of the foot that breaks the ice above it (Huth et al. 2022,
    Eqs. 12 and 13): ``l_f = factor H^(1/4)`` in m for ice of the thickness ``H`` in m, both moduli
    in Pa and the densities in kg m-3."""
    stiffness = youngs_modulus / (12.0 * (1.0 - POISSON_RATIO ** 2))
    return (math.exp(PI / 4.0) * rho_water * yield_stress
            / (6.0 * rho_berg * GRAVITY * (rho_water - rho_berg))
            * (GRAVITY * rho_water / stiffness) ** 0.25)


def _poisson_pass(i, carry):
    """Adds the probability of ``i`` events and counts it when ``u`` is not below the sum."""
    k, total, term, u, lam = carry
    total = total + term
    return k + ops.select(u >= total, 1.0, 0.0), total, term * lam / (i + 1.0), u, lam


def _poisson(u, lam):
    """The number of events, 0 to 32, of a Poisson distribution of the mean ``lam`` that belongs to
    ``u`` in [0, 1): the number of ``j`` with ``u >= P(k <= j)``."""
    return ops.fori_loop(0, 32, _poisson_pass, (0.0, 0.0, ops.exp(-lam), u, lam))[0]


def _length_events(length, width, l):
    """The largest number of losses of ``3 l^2 / width`` after which the length is still above
    ``3 l``; 0 for a berg that is not longer than that."""
    piece = 3.0 * l * l
    x = (length - 3.0 * l) * width / ops.select(piece > 0.0, piece, 1.0)
    return ops.maximum(-ops.floor(-x) - 1.0, 0.0)


def _calve(k, l1, w1, berg_length, berg_width, berg_thickness, berg_v0, berg_q0, q3, q):
    """``(length, width, quanta that left, mass in kg, pieces that left)`` of a berg of ``q3``
    quanta that ``k`` pieces leave with the sides ``l1`` and ``w1``.  The mass follows from the
    volume, as in the step, so no rounding adds up; without a piece, or where less than a quantum
    would stay, the berg is as it was."""
    q4 = _quanta(l1 * w1 * berg_thickness, berg_v0, berg_q0, q3)
    breaks = (k > 0.0) & (q4 >= 1.0)
    q_new = ops.select(breaks, q4, q3)
    return (ops.select(breaks, ops.maximum(l1, w1), berg_length),
            ops.select(breaks, ops.minimum(l1, w1), berg_width), q3 - q_new, q_new * q,
            ops.select(breaks, k, 0.0))


def iceberg_book_england(status0, status, reason, conc, conc_ok, seed, real_id, pid, g, module_id,
                         berg_length, berg_width, berg_thickness, berg_v0, berg_q0,
                         berg_melt_basal, berg_melt_side, berg_melt_erosion, berg_calved,
                         berg_n_grounded, berg_n_refloated, q, frag, lam):
    """:func:`iceberg_book` and the breakup of England et al. (2020): ``(berg_n_grounded,
    berg_n_refloated, berg_length, berg_width, berg_mass, berg_calved)``.

    The sizes and the masses are those the step left, ``conc`` the ice concentration at the step end
    (without one the water is open), ``frag`` is :func:`fragment_factor` and ``lam`` the mean number
    of pieces in a step."""
    grounded, refloated = iceberg_book(status0, status, reason, berg_n_grounded, berg_n_refloated)
    q3 = berg_q0 - berg_melt_basal - berg_melt_side - berg_melt_erosion - berg_calved
    l = frag * ops.pow(berg_thickness, 0.75)
    may = ((status0 != 7) & (status == 6)) & ((conc_ok == 0) | (conc <= BREAKUP_CONC))
    u = ops.rng_uniform01(seed, real_id, pid, g, ops.comp_code(0, 1, module_id))
    k = ops.select(may, ops.minimum(_poisson(u, lam), _length_events(berg_length, berg_width, l)),
                   0.0)
    l1 = berg_length - k * (3.0 * l * l / ops.select(berg_width > 0.0, berg_width, 1.0))
    length, width, calved, mass, _k = _calve(k, l1, berg_width, berg_length, berg_width,
                                             berg_thickness, berg_v0, berg_q0, q3, q)
    return grounded, refloated, length, width, mass, berg_calved + calved


def iceberg_book_huth(status0, status, reason, berg_length, berg_width, berg_thickness, berg_scale,
                      berg_v0, berg_q0, berg_melt_basal, berg_melt_side, berg_melt_erosion,
                      berg_calved, berg_foot, berg_foot_erosion, berg_foot_side, berg_n_grounded,
                      berg_n_refloated, ratio, rho, q, frag, foot):
    """:func:`iceberg_book` and the breakup of Huth et al. (2022): ``(berg_n_grounded,
    berg_n_refloated, berg_length, berg_width, berg_mass, berg_calved, berg_foot,
    berg_foot_erosion, berg_foot_side)``.

    ``berg_foot`` is the area of the foot of one berg in m2, ``berg_foot_erosion`` and
    ``berg_foot_side`` are the quanta eroded and melted at the sides up to the last step: what came
    since changes the foot, or is passed over where the berg is aground or not longer than ``3 l``.
    The sizes and the masses are those the step left, ``frag`` is :func:`fragment_factor` and
    ``foot`` :func:`foot_factor`."""
    grounded, refloated = iceberg_book(status0, status, reason, berg_n_grounded, berg_n_refloated)
    q3 = berg_q0 - berg_melt_basal - berg_melt_side - berg_melt_erosion - berg_calved
    l = frag * ops.pow(berg_thickness, 0.75)
    three = 3.0 * l
    wide = berg_width > three
    grows = ((status0 != 7) & (status == 6)) & (berg_length > three)

    # the foot: the eroded volume over the freeboard minus that melted at the sides over the draft
    sides = berg_length + berg_width
    share = ops.select(wide, 1.0, berg_width / ops.select(sides > 0.0, sides, 1.0))
    h = ops.select(berg_thickness > 0.0, berg_thickness, 1.0)
    volume = q / (ops.select(berg_scale > 0.0, berg_scale, 1.0) * rho)     # of a quantum, per berg
    gain = ((berg_melt_erosion - berg_foot_erosion) / (h * (1.0 - ratio))
            - (berg_melt_side - berg_foot_side) / (h * ratio))
    area = ops.select(grows, ops.maximum(berg_foot + share * gain * volume, 0.0), berg_foot)

    # the pieces: from both sides until the width is 3 l, then from the length alone
    under = three * (foot * ops.pow(berg_thickness, 0.25))                 # the foot of a piece
    piece = three * l
    both = -ops.floor(-(berg_length + three) * (berg_width - three)
                      / ops.select(piece > 0.0, piece, 1.0))
    k = ops.select(grows, ops.minimum(ops.floor(area / ops.select(under > 0.0, under, 1.0)),
                                      ops.select(wide, both,
                                                 _length_events(berg_length, berg_width, l))), 0.0)
    # k times Eq. 16 at once; the root is real for every k that the sides allow
    d = 0.5 * (sides - ops.sqrt(sides * sides - 4.0 * k * piece))
    l1 = berg_length - ops.select(wide, d,
                                  k * (piece / ops.select(berg_width > 0.0, berg_width, 1.0)))
    w1 = berg_width - ops.select(wide, d, 0.0)
    length, width, calved, mass, k = _calve(k, l1, w1, berg_length, berg_width, berg_thickness,
                                            berg_v0, berg_q0, q3, q)
    return (grounded, refloated, length, width, mass, berg_calved + calved,
            ops.maximum(area - k * under, 0.0), berg_melt_erosion, berg_melt_side)


#: every kernel of the module
KERNEL_FUNCTIONS = (iceberg_init_status, iceberg_init_longer, iceberg_init_shorter,
                    iceberg_init_value, iceberg_init_draft, iceberg_init_volume,
                    iceberg_init_quanta, iceberg_init_mass, iceberg_drift, iceberg_lock,
                    iceberg_lock_strong, iceberg_step, iceberg_step_2d, iceberg_no_map,
                    iceberg_no_map_2d, iceberg_book,
                    iceberg_book_england, iceberg_book_huth)


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

#: the ranges of the sizes of one berg, m
SIZE_RANGES: Mapping[str, Tuple[float, float]] = MappingProxyType({
    "length_m": (1.0, 500000.0), "width_m": (1.0, 500000.0), "thickness_m": (1.0, 1000.0)})
_SIZES = tuple(SIZE_RANGES)
#: ``const.side_kind`` by its index
SIDE_MELTS = ("merino2016", "neshyba_josberger1980", "rackow2017")
#: ``(cb, b1, b2)`` of the basal and the side melt (m, degC, day): Bigg et al. (1997) as in the
#: Martin and Adcroft (2010), and England et al. (2020)
COEFFS: Mapping[str, Tuple[float, float, float]] = MappingProxyType({
    "martin_adcroft2010": (0.58, 7.62e-3, 1.29e-3),
    "england2020": (0.57888, 0.0076032, 0.001296)})
BREAKUPS = ("none", "england2020", "huth2022")
#: how a map of the bed is read under a berg
MAP_RULES = ("footprint", "centre")
#: the default of ``breakup_youngs_modulus`` by breakup, Pa
YOUNGS_MODULI: Mapping[str, float] = MappingProxyType({"england2020": 1e8, "huth2022": 1e7})
#: the largest mean number of pieces in a step: the draw ends at 32
LAM_MAX = 8.0
RHO_AIR = 1.2               # kg m-3
#: the ice concentration below which a node takes no part in the ice velocity
ICE_CONC_FLOOR = 0.01
#: a step counts as one in the grip of the ice from this share of the ice velocity on
LOCKED_SHARE = 0.5
#: ``const.lock_max_length_m`` without a limit: a run constant is finite
NO_LIMIT = float(np.finfo(np.float64).max)
#: a berg narrower than this part of its thickness draws a warning
NARROW = 0.1
#: a longer time step draws a warning, s
LONG_STEP = 86400.0
#: a mesh that covers less of the globe is regional: the world ocean covers 0.71 of it, the ocean
#: of one hemisphere about 0.40
GLOBAL_SHARE = 0.55
#: the share of the berg steps with a missing sample above which the end of a job warns
MISSING_SHARE = 0.01
_BACKWARD = ("a berg cannot be un-melted or un-grounded: backward runs are refused; valid: "
             "mode.time_dir: 1.0")
_COLUMN = "{source: seed_column, column: k} with k >= 7"
_STREAM = "the name of a data.aux_streams entry"
_VARIABLE = "the name of a variable of the run's output"
_SEED_COLUMN_MIN = 7
_SEED_LIMIT = 2 ** 64


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value, valid: str, holds: Callable[[float], bool]) -> float:
    """A finite real number (a boolean refused) for which ``holds`` is true, as a float."""
    if not _is_bool(value) and isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number) and holds(number):
            return number
    raise ValueError(f"{key}: {value!r}; valid: {valid}")


def _number(valid: str, holds: Callable[[float], bool]) -> Callable[[str, Any], float]:
    return lambda key, value: _real(key, value, valid, holds)


def _per_berg(valid: str, holds: Callable[[float], bool]) -> Callable[[str, Any], Any]:
    """The parser of a number or ``{source: seed_column, column: k}``."""
    def parse(key: str, value):
        if not isinstance(value, Mapping):
            return _real(key, value, f"{valid}, or {_COLUMN}", holds)
        column = value.get("column")
        if (set(value) != {"source", "column"} or value["source"] != "seed_column"
                or _is_bool(column) or not isinstance(column, numbers.Integral)
                or column < _SEED_COLUMN_MIN):
            raise ValueError(f"{key}: {dict(value)!r}; valid: {_COLUMN} (columns 1-6 are the seed "
                             "file's own)")
        return {"source": "seed_column", "column": int(column)}
    return parse


def _size(key: str) -> Callable[[str, Any], Any]:
    lo, hi = SIZE_RANGES[key]
    return _per_berg(f"a number in [{lo:.0f}, {hi:.0f}] (m)", lambda x: lo <= x <= hi)


def _flag(key: str, value) -> bool:
    if not _is_bool(value):
        raise ValueError(f"{key}: {value!r}; valid: true or false")
    return bool(value)


def _one_of(*valid: str) -> Callable[[str, Any], str]:
    def parse(key: str, value) -> str:
        if not isinstance(value, str) or value not in valid:
            raise ValueError(f"{key}: {value!r}; valid: {', '.join(valid)}")
        return value
    return parse


def _named(valid: str) -> Callable[[str, Any], str]:
    def parse(key: str, value) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key}: {value!r}; valid: {valid}")
        return value
    return parse


def _seed(key: str, value) -> int:
    if (_is_bool(value) or not isinstance(value, numbers.Integral)
            or not 0 <= int(value) < _SEED_LIMIT):
        raise ValueError(f"{key}: {value!r}; valid: an integer in [0, 2**64)")
    return int(value)


def _bed_map(key: str, value) -> Dict[str, str]:
    """``{map: <name>, under: footprint | centre}``, ``under`` by default ``footprint``."""
    valid = f"{{map: <name>, under: {' | '.join(MAP_RULES)}}} with the name of a map of data.maps"
    given = dict(value) if isinstance(value, Mapping) else {}
    out = {"map": given.pop("map", None), "under": given.pop("under", None) or MAP_RULES[0]}
    if (given or not (isinstance(out["map"], str) and out["map"])
            or out["under"] not in MAP_RULES):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return out


def _above_zero(x: float) -> bool:
    return x > 0.0


_FACTOR = _number("a number in [0, 100] (0 switches the term off)", lambda x: 0.0 <= x <= 100.0)
_TRANSFER = _number("a number in (0, 0.1]", lambda x: 0.0 < x <= 0.1)


#: every key of the section with its parser ``(key, value) -> value`` and its default (None: none)
_KEYS: Mapping[str, Tuple[Callable[[str, Any], Any], Any]] = MappingProxyType({
    **{key: (_size(key), None) for key in _SIZES},
    "scale": (_per_berg("a finite number > 0", _above_zero), 1.0),
    "temp_var": (_named(_VARIABLE), None),
    "salt_var": (_named(_VARIABLE), None),
    "atmos_stream": (_named(_STREAM), None),
    "ice_stream": (_named(_STREAM), None),
    "current": (_one_of("draft_mean", "surface"), "draft_mean"),
    "lock": (_flag, True),
    "lock_strength": (_flag, True),
    "lock_max_length_m": (_number("a finite number > 0 (m)", _above_zero), None),
    "thickness_source": (_one_of("volume", "thickness"), "volume"),
    "decay": (_flag, True),
    "coeffs": (_one_of(*COEFFS), "martin_adcroft2010"),
    "basal_law": (_one_of("weeks_campbell1973", "three_equation"), "weeks_campbell1973"),
    "basal_level": (_one_of("keel", "surface"), "keel"),
    "slip_ref": (_one_of("keel", "current"), "keel"),
    "slip_background": (_number("a number in [0, 0.3] (m s-1)", lambda x: 0.0 <= x <= 0.3), 0.0),
    "basal_gate": (_one_of("freezing", "none"), "freezing"),
    "heat_transfer": (_TRANSFER, 1.1e-3),
    "salt_transfer": (_TRANSFER, 3.1e-5),
    "ice_temperature": (_number("a number in [-60, 0] (degC)", lambda x: -60.0 <= x <= 0.0),
                        -15.0),
    "side_melt": (_one_of(*SIDE_MELTS), "merino2016"),
    "erosion": (_one_of("martin_adcroft2010", "england2020"), "martin_adcroft2010"),
    "slip_floor": (_number("a number in [0, 0.1] (m s-1)", lambda x: 0.0 <= x <= 0.1), 0.01),
    "basal_factor": (_FACTOR, 1.0),
    "side_factor": (_FACTOR, 1.0),
    "erosion_factor": (_FACTOR, 1.0),
    "capsize": (_flag, True),
    "breakup": (_one_of(*BREAKUPS), "none"),
    "breakup_rate_per_day": (_number("a number in (0, 100]", lambda x: 0.0 < x <= 100.0), 4.0),
    # the default depends on the breakup (YOUNGS_MODULI)
    "breakup_youngs_modulus": (_number("a number in [1e6, 1e10] (Pa)", lambda x: 1e6 <= x <= 1e10),
                               None),
    "breakup_yield_stress": (_number("a number in [1e3, 1e7] (Pa)", lambda x: 1e3 <= x <= 1e7),
                             2.5e5),
    "seed": (_seed, None),
    "grounding": (_flag, True),
    "bed_map": (_bed_map, None),
    "boundaries_as_coast": (_flag, False),
    "rho_berg": (_number("a number in (800, 920) kg m-3", lambda x: 800.0 < x < 920.0), 850.0),
    "rho_water": (_number("a number in [990, 1040) kg m-3", lambda x: 990.0 <= x < 1040.0),
                  1025.0),
    "c_air": (_number("a finite number > 0", _above_zero), 1.3),
    "c_water": (_number("a finite number > 0", _above_zero), 0.9),
    "gamma": (_number("a fraction in [0, 0.1] (0.018659 is 1.8659 % of the wind speed)",
                      lambda x: 0.0 <= x <= 0.1), None),
    "mass_quantum_kg": (_number("a finite number > 0 (kg)", _above_zero), 1000.0),
    "max_forcing_interval_h": (_number("a finite number of hours > 0", _above_zero), 6.0),
    "ocean_max_interval_d": (_number("a finite number of days > 0", _above_zero), 1.0),
    "ice_max_interval_d": (_number("a finite number of days > 0", _above_zero), 1.0),
})
#: the keys of the section
KEYS: Tuple[str, ...] = tuple(_KEYS)
#: the keys that only one of the laws of the basal melt reads
_LAW_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "weeks_campbell1973": ("basal_gate",),
    "three_equation": ("heat_transfer", "salt_transfer", "ice_temperature")})
#: the keys that each breakup reads
_BREAKUP_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "england2020": ("breakup_rate_per_day", "breakup_youngs_modulus", "seed"),
    "huth2022": ("breakup_youngs_modulus", "breakup_yield_stress")})


def _drop_keys_of_others(cfg: Dict[str, Any], raw: Mapping[str, Any], choice: str,
                         table: Mapping[str, Tuple[str, ...]]) -> None:
    """Sets the keys of ``table`` that the setting ``choice`` does not read to None; refuses one
    that is given."""
    for key in dict.fromkeys(key for keys in table.values() for key in keys):
        readers = [law for law, keys in table.items() if key in keys]
        if cfg[choice] in readers:
            continue
        if raw.get(key) is not None:
            valid = f"{choice}: {' or '.join(readers)}"
            raise ValueError(f"{key}: {cfg[key]} belongs to {valid}, and this run has {choice}: "
                             f"{cfg[choice]}; valid: no {key}, or {valid}")
        cfg[key] = None


def _check_required(cfg: Mapping[str, Any]) -> None:
    """The keys without a default that the settings need."""
    for key in _SIZES:
        if cfg[key] is None:
            raise ValueError(f"{key} is required; valid: a number of metres, or {_COLUMN}")
    if cfg["atmos_stream"] is None:
        raise ValueError("atmos_stream is required (the 10-m wind, roles u10 and v10); valid: "
                         f"{_STREAM}")
    if cfg["lock"] and cfg["ice_stream"] is None:
        raise ValueError("lock: true needs ice_stream, the stream of the sea ice (conc, u, v) in "
                         "data.aux_streams; valid: ice_stream: <name>, or lock: false (bergs then "
                         "never move with the ice and no ice damps their erosion)")
    if cfg["bed_map"] is not None and not cfg["grounding"]:
        raise ValueError(f"bed_map: the map {cfg['bed_map']['map']} is read by the test of the "
                         "grounding, and this run has grounding: false; valid: no bed_map, or "
                         "grounding: true")
    if cfg["lock_max_length_m"] is not None and not cfg["lock"]:
        raise ValueError(f"lock_max_length_m: {cfg['lock_max_length_m']} belongs to lock: true, "
                         "and this run has lock: false; valid: no lock_max_length_m, or lock: true")
    if not cfg["decay"]:
        if cfg["breakup"] == "huth2022":
            raise ValueError("breakup: huth2022 needs decay: true (the foot under the waterline "
                             "grows by the erosion); valid: decay: true, or breakup: england2020")
        return
    if cfg["slip_ref"] == "keel" and cfg["current"] == "surface":
        raise ValueError("slip_ref: keel takes the speed of the water past the base from the "
                         "current at the keel, and current: surface leaves the run with that of "
                         "the top layer; valid: slip_ref: current, or current: draft_mean (3-D "
                         "runs)")
    if cfg["temp_var"] is None:
        raise ValueError(f"temp_var is required with decay: true; valid: {_VARIABLE}")
    if cfg["salt_var"] is None:
        for key, value, other in (("side_melt", "rackow2017", "side_melt: merino2016"),
                                  ("basal_law", "three_equation",
                                   "basal_law: weeks_campbell1973 with basal_gate: none"),
                                  ("basal_gate", "freezing", "basal_gate: none")):
            if cfg[key] == value:
                raise ValueError(f"salt_var is required with {key}: {value} (the freezing point "
                                 f"depends on the salinity); valid: {_VARIABLE}, or {other}")


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------

_SIZE_PROPERTIES = (("berg_length", "length of a berg"), ("berg_width", "width of a berg"),
                    ("berg_thickness", "thickness of a berg"), ("berg_draft", "draft of a berg"))
_MELTS = (("berg_melt_basal", "mass melted at the base since the release"),
          ("berg_melt_side", "mass melted at the sides since the release"),
          ("berg_melt_erosion", "mass eroded by waves since the release"))
_CALVED = ("berg_calved", "mass broken off as fragments since the release")
#: what ``breakup: huth2022`` keeps from step to step; the two masses are in quanta
_FOOT = (("berg_foot", "float64", "area of the foot under the water line of one berg"),
         ("berg_foot_erosion", "int64", "eroded mass that the foot has taken account of"),
         ("berg_foot_side", "int64", "side melt that the foot has taken account of"))
_COUNTERS = (("berg_n_grounded", "times the berg ran aground"),
             ("berg_n_refloated", "times the berg floated again"),
             ("berg_n_capsized", "times the berg capsized"),
             ("berg_n_held", "steps held at a coast or at an ice shelf"),
             ("berg_n_slid", "steps slid along a coast or an ice shelf"),
             ("berg_n_locked", "steps in the grip of the sea ice (at least half of the velocity)"),
             ("berg_n_no_wind", "steps without a usable wind"),
             ("berg_n_no_water", "steps without a usable current, temperature or salinity"),
             ("berg_n_no_ice", "steps in dense sea ice without a usable ice velocity or thickness"),
             ("berg_n_no_bed", "steps without a usable depth of the bed or elevation"))
#: the counter of a run with ``bed_map``
_NO_MAP = ("berg_n_no_map", "steps in which the map of the bed had no value under the berg")
#: the properties the step kernels write, in the order of their outputs
_STEP_WRITES = ("berg_length", "berg_width", "berg_thickness", "berg_draft",
                "berg_water_depth", "berg_mass", "berg_melt_basal", "berg_melt_side",
                "berg_melt_erosion", "berg_dmelt",
                "berg_n_capsized", "berg_n_held", "berg_n_slid", "berg_n_locked",
                "berg_n_no_wind", "berg_n_no_water", "berg_n_no_ice", "berg_n_no_bed")
#: the fixed inputs of the step kernels, by parameter; the other parameters are fields, properties
#: and constants
_STEP_FIXED = ("dt", "status0", "held", "slid", "z_top", "depth_nn", "eta_nn", "u_start", "v_start")
_STEP_CONSTANTS = ("ratio", "q", "eps_c", "slip_floor", "slip_background", "cb", "b1", "b2",
                   "t_offset", "decay", "basal_keel", "gate", "three_eq", "heat_transfer",
                   "salt_transfer", "ice_temperature", "side_kind", "england", "basal_factor",
                   "side_factor", "erosion_factor", "capsize", "grounding", "lock_on",
                   "strength_on", "lock_max_length_m")
#: what the closing warning calls the three counters it watches
_WATCHED = (("berg_n_no_wind", "no usable wind (no wind drift and too little erosion)"),
            ("berg_n_no_water", "no usable current, temperature or salinity (no melt)"),
            ("berg_n_no_bed", "no usable depth of the bed or elevation (no grounding)"))


class _MissingWatch:
    """The share of the berg steps of one job in which a sample was missing.  In memory only."""

    def __init__(self) -> None:
        self.steps = 0
        self.missing = {name: 0 for name, _text in _WATCHED}
        self._before: Optional[Dict[str, int]] = None

    def update(self, arrays: Mapping[str, np.ndarray]) -> None:
        """One step, its counters already written.  A counter grows by at most 1 per step, so in
        the first step of a job one above 1 holds steps of an earlier job."""
        now = {name: int(np.sum(arrays[name], dtype=np.int64)) for name in self.missing}
        for name in self.missing:
            self.missing[name] += (int(np.count_nonzero(arrays[name] == 1))
                                   if self._before is None else now[name] - self._before[name])
        self._before = now
        status0 = arrays["status0"]
        self.steps += int(np.count_nonzero((status0 == 6) | (status0 == 7)))

    def summary(self) -> None:
        """Warns about each sample missing in more than 1 % of the berg steps; no line."""
        for name, text in _WATCHED:
            if self.missing[name] > MISSING_SHARE * self.steps:
                warnings.warn(f"modules.iceberg: {self.missing[name] / self.steps:.0%} of the berg "
                              f"steps of this job had {text}; {name} has the steps per berg",
                              UserWarning, stacklevel=2)


def _first_row(bad: np.ndarray) -> int:
    """The first true row, from 1.  A pulsed release repeats the rows of the seed file, so the
    first one is a row of the file."""
    return int(np.flatnonzero(bad)[0]) + 1


class Iceberg:
    """Icebergs (the module docstring has the settings).  ``for_run`` decides between the kernels
    of a 2-D and a 3-D run; the declaration is that of the instance it returns."""
    name = "iceberg"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, settings: Mapping[str, Any], *, flat: Optional[bool] = None) -> None:
        self.settings = {key: settings[key] for key in KEYS}
        self._flat = flat

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Iceberg":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        for key in raw:
            if key not in KEYS:
                raise ValueError(f"{key}: unknown setting; valid: {', '.join(KEYS)}")
        cfg = {key: default if raw.get(key) is None else parse(key, raw[key])
               for key, (parse, default) in _KEYS.items()}
        _drop_keys_of_others(cfg, raw, "basal_law", _LAW_KEYS)
        _drop_keys_of_others(cfg, raw, "breakup", _BREAKUP_KEYS)
        if cfg["breakup_youngs_modulus"] is None:
            cfg["breakup_youngs_modulus"] = YOUNGS_MODULI.get(cfg["breakup"])
        _check_required(cfg)
        return cls(cfg)

    def canonical_config(self) -> Dict[str, Any]:
        """Every key at its value in effect; None for a name that is not set, for no limit of the
        length in the ice lock, for a ``gamma`` from the densities and the drag coefficients, for a
        key of another law of the basal melt or of another breakup, and for a seed not given.
        ``bed_map`` only when it is set."""
        return {key: value for key, value in self.settings.items()
                if key != "bed_map" or value is not None}

    def for_run(self, shape: RunShape) -> "Iceberg":
        """The module in a 2-D or a 3-D run.  A 2-D run is refused with a setting that needs
        layers, and when it tracks another level than the surface."""
        flat = shape.vertical == "2d"
        if flat:
            cfg = self.settings
            if cfg["current"] == "draft_mean":
                raise ValueError("current: draft_mean averages the current over the draft and "
                                 "needs all layers; valid: mode.Fdrift3D: true, or for surface "
                                 "output only current: surface with "
                                 "side_melt: neshyba_josberger1980, "
                                 "basal_level: surface and slip_ref: current")
            if cfg["decay"]:
                for key, value in (("side_melt", "neshyba_josberger1980"),
                                   ("basal_level", "surface")):
                    if cfg[key] != value:
                        raise ValueError(f"{key}: {cfg[key]} needs the temperature below the "
                                         "surface; valid: mode.Fdrift3D: true, or for surface "
                                         f"output only {key}: {value}")
            if shape.sigma_layer not in (None, 0):
                raise ValueError("icebergs drift at the sea surface; this 2-D run tracks layer "
                                 f"{shape.sigma_layer} (mode.sigma_layer); valid: "
                                 "mode.sigma_layer null or 0")
            if shape.sigma_mean:
                raise ValueError("icebergs drift at the sea surface; this 2-D run asks for the "
                                 "vertical mean (mode.sigma_mean: true); valid: mode.sigma_mean "
                                 "false")
        return type(self)(self.settings, flat=flat)

    # --- the effective settings ----------------------------------------------------------------

    @property
    def _strength(self) -> bool:
        """The strength of the ice takes part in the lock."""
        return self.settings["lock"] and self.settings["lock_strength"]

    @property
    def _three_eq(self) -> bool:
        """The base melts by the three equations."""
        return self.settings["basal_law"] == "three_equation"

    @property
    def _breaks(self) -> bool:
        """Pieces break off the bergs."""
        return self.settings["breakup"] != "none"

    @property
    def _foot(self) -> bool:
        """The breakup follows the foot of a berg."""
        return self.settings["breakup"] == "huth2022"

    @property
    def _counters(self) -> Tuple[Tuple[str, str], ...]:
        """The counters of the run."""
        return _COUNTERS + ((_NO_MAP,) if self.settings["bed_map"] is not None else ())

    @property
    def _gamma(self) -> float:
        """The wind drift of a small berg per wind speed (Wagner et al. 2017a, Eq. 7)."""
        cfg = self.settings
        if cfg["gamma"] is not None:
            return cfg["gamma"]
        berg, water = cfg["rho_berg"], cfg["rho_water"]
        return math.sqrt(RHO_AIR * (water - berg) / (water * berg) * cfg["c_air"] / cfg["c_water"])

    @property
    def _ratio(self) -> float:
        """The density of the berg over that of the water."""
        return self.settings["rho_berg"] / self.settings["rho_water"]

    # --- the declaration -----------------------------------------------------------------------

    def properties(self) -> Tuple[PropertySpec, ...]:
        """The sizes and masses, the melt by process, the mass broken off (with a breakup), and the
        counters: 144 bytes per particle, 152 with ``breakup: england2020``, 176 with
        ``huth2022``, which keeps the foot too; 4 more with ``bed_map``."""
        quanta = f"{self.settings['mass_quantum_kg']:g} kg"
        return (
            tuple(PropertySpec(name, "float64", initial=0.0, units="m", long_name=text)
                  for name, text in _SIZE_PROPERTIES)
            + (PropertySpec("berg_water_depth", "float64", initial=0.0, units="m",
                            long_name="depth of the water at the berg (bed of the nearest node, "
                                      "on C-grids of the containing cell, plus elevation), 0 "
                                      "where not known"),
               PropertySpec("berg_mass", "float64", initial=0.0, units="kg",
                            long_name="mass of all bergs of the particle"),)
            + tuple(PropertySpec(name, "int64", initial=0, units=quanta, long_name=text)
                    for name, text in _MELTS + ((_CALVED,) if self._breaks else ()))
            + (PropertySpec("berg_dmelt", "float64", initial=0.0, units="kg", reset=True,
                            long_name="mass melted in the step that ends at the record"),
               PropertySpec("berg_scale", "float64", initial=0.0, units="1", scope="trajectory",
                            long_name="bergs per particle"),
               PropertySpec("berg_q0", "int64", initial=0, units=quanta, scope="trajectory",
                            long_name="released mass"),
               PropertySpec("berg_v0", "float64", initial=0.0, units="m3", to_write=False,
                            long_name="volume of one berg at the release"))
            + tuple(PropertySpec(name, dtype, initial=0, to_write=False, long_name=text,
                                 units=quanta if dtype == "int64" else "m2")
                    for name, dtype, text in (_FOOT if self._foot else ()))
            + tuple(PropertySpec(name, "int32", initial=0, units="1", scope="trajectory",
                                 long_name=text) for name, text in self._counters))

    def required_fields(self) -> Tuple[FieldRequirement, ...]:
        """The current averaged over the draft (every stage), the water and the wind of the step
        start for the melt, the wind at every stage, and the ice."""
        cfg = self.settings
        ocean = {"warn_interval_s": 86400.0 * cfg["ocean_max_interval_d"],
                 "cadence_key": "ocean_max_interval_d"}
        wind = {"units": "m s-1", "warn_interval_s": 3600.0 * cfg["max_forcing_interval_h"],
                "cadence_key": "max_forcing_interval_h"}
        ice = {"warn_interval_s": 86400.0 * cfg["ice_max_interval_d"],
               "cadence_key": "ice_max_interval_d"}
        draft = {"depth_from": "berg_draft"}
        temp, salt = {"source_var": cfg["temp_var"]}, {"source_var": cfg["salt_var"]}
        out: List[FieldRequirement] = []

        def primary(role: str, evaluator: Optional[str] = None, kind: str = "passive_step", **kw):
            out.append(FieldRequirement("primary", role, kind, evaluator=evaluator, **ocean, **kw))
        deep = cfg["current"] == "draft_mean"
        if deep:
            primary("u_anom", "column_anomaly", "active_stage", north="v_anom", **draft)
        if cfg["decay"]:
            if deep:
                primary("u_ref", "column_at" if cfg["slip_ref"] == "keel" else "column_mean",
                        north="v_ref", **draft)
            primary("u_top", "column_top", north="v_top")
            primary("t_top", **temp)
            keel = cfg["basal_level"] == "keel"
            if cfg["basal_gate"] == "freezing" or (self._three_eq and not keel):
                primary("s_top", **salt)
            if keel:
                primary("t_keel", **temp, **draft)
                if self._three_eq:
                    primary("s_keel", **salt, **draft)
            if cfg["side_melt"] == "merino2016":
                _cb, b1, b2 = COEFFS[cfg["coeffs"]]
                primary("side_rate", "column_mean", params={"c1": b1, "c2": b2},
                        offset_const="t_offset", **temp, **draft)
            elif cfg["side_melt"] == "rackow2017":
                primary("t_mean", "column_mean", **temp, **draft)
                primary("s_mean", "column_mean", **salt, **draft)
        # the sample of the step start also counts the steps without a wind, so without melt too
        out += [FieldRequirement(cfg["atmos_stream"], "u10", kind, north="v10", **wind)
                for kind in ("active_stage", "passive_step")]
        if cfg["ice_stream"] is not None:
            out.append(FieldRequirement(cfg["ice_stream"], "conc", "active_stage",
                                        evaluator="masked_uv", params={"floor": ICE_CONC_FLOOR},
                                        **ice))
            if self._strength:
                role = cfg["thickness_source"]
                out.append(FieldRequirement(cfg["ice_stream"], role, "passive_step",
                                            evaluator="conc_at",
                                            params={"volume": float(role == "volume")}, **ice))
        return tuple(out)

    def kernels(self) -> Tuple[KernelSpec, ...]:
        """The release, the drift, the ice lock (``lock``), the step, and once the
        status is resolved the two counters and the breakup."""
        def init(function, inputs, *outputs):
            return KernelSpec("init_particles", function, inputs, outputs)

        def given(key):
            value = self.settings[key]
            return f"const.{key}" if isinstance(value, float) else f"seed_column_{value['column']}"
        out = (
            init(iceberg_init_status, (), "status", "reason"),
            init(iceberg_init_longer, (given("length_m"), given("width_m")), "berg_length"),
            init(iceberg_init_shorter, (given("length_m"), given("width_m")), "berg_width"),
            init(iceberg_init_value, (given("thickness_m"),), "berg_thickness"),
            init(iceberg_init_value, (given("scale"),), "berg_scale"),
            init(iceberg_init_draft, ("berg_thickness", "const.ratio"), "berg_draft"),
            init(iceberg_init_volume, ("berg_length", "berg_width", "berg_thickness"), "berg_v0"),
            init(iceberg_init_quanta, ("berg_v0", "berg_scale", "const.rho", "const.q"),
                 "berg_q0"),
            init(iceberg_init_mass, ("berg_q0", "const.q"), "berg_mass"),
            KernelSpec("velocity_add", iceberg_drift,
                       ("status", "time_dir", "lat_geo") + self._sampled("u_anom", "v_anom")
                       + ("field.u10", "field.v10", "field_ok.u10", "field_ok.v10", "berg_length",
                          "berg_width", "const.gamma", "const.c_water"), ("du", "dv"),
                       needs_geo_pos=True),
        )
        if self.settings["lock"]:
            thick = ("lock_thick", "lock_thick_ok") if self._strength else ()
            out += (KernelSpec("velocity_lock",
                               iceberg_lock_strong if self._strength else iceberg_lock,
                               ("lock_conc", "lock_conc_ok", "lock_uv_ok") + thick
                               + ("berg_length", "const.lock_max_length_m"), ("alpha",),
                               statuses=("SURFACED",), vel_lock_kind="field"),)
        out += (self._step(),)
        if self.settings["bed_map"] is not None:
            count = ("depth_map_ok", _NO_MAP[0])
            out += ((KernelSpec("post_step", iceberg_no_map_2d, count,
                                ("status", "reason", _NO_MAP[0])),) if self._flat else
                    (KernelSpec("post_step", iceberg_no_map, ("z_top",) + count,
                                ("status", "reason", "z", _NO_MAP[0])),))
        return out + (self._book(),)

    def _book(self) -> KernelSpec:
        """The ``post_resolve`` kernel, its inputs by the names of its parameters."""
        counters = ("berg_n_grounded", "berg_n_refloated")
        if not self._breaks:
            return KernelSpec("post_resolve", iceberg_book,
                              ("status0", "status", "reason") + counters, counters)
        source = {**self._ice_conc(), **{name: f"const.{name}" for name in (
            "ratio", "rho", "q", "frag", "lam", "foot")}}
        function = iceberg_book_huth if self._foot else iceberg_book_england
        return KernelSpec("post_resolve", function,
                          tuple(source.get(p, p) for p in inspect.signature(function).parameters),
                          counters + ("berg_length", "berg_width", "berg_mass", "berg_calved")
                          + (tuple(name for name, _dtype, _text in _FOOT) if self._foot else ()))

    def _ice_conc(self) -> Dict[str, str]:
        """The inputs of the ice concentration at the step end; 0 and not valid without ice."""
        ice = self.settings["ice_stream"] is not None
        return {"conc": "ice_conc" if ice else "const.zero",
                "conc_ok": "ice_conc_ok" if ice else "const.zero"}

    def _sampled(self, *roles: str) -> Tuple[str, ...]:
        """The inputs of the samples ``roles``, then of their validities; the constants 0 and 1
        for a role the settings do not ask for."""
        asked = {role for req in self.required_fields() for role in (req.var, req.north)}
        return (tuple(f"field.{r}" if r in asked else "const.zero" for r in roles)
                + tuple(f"field_ok.{r}" if r in asked else "const.one" for r in roles))

    def _step(self) -> KernelSpec:
        """The ``post_step`` kernel, its inputs by the names of its parameters."""
        if self._flat is None:
            raise RuntimeError("modules.iceberg: kernels() before for_run(); the step depends on "
                               "the run")
        current = ("u_ref", "v_ref") if self.settings["current"] == "draft_mean" else (
            "u_top", "v_top")
        source = {name: name for name in _STEP_FIXED}
        source.update({name: f"const.{name}" for name in _STEP_CONSTANTS})
        for names, roles in ((("u_ref", "v_ref", "u_ref_ok", "v_ref_ok"), current),
                             (("u_top", "v_top", "u_top_ok", "v_top_ok"), ("u_top", "v_top")),
                             (("u10", "v10", "u10_ok", "v10_ok"), ("u10", "v10")),
                             (("side_rate", "side_ok"), ("side_rate",)),
                             *(((r, f"{r}_ok"), (r,))
                               for r in ("t_top", "t_keel", "t_mean", "s_top", "s_keel",
                                         "s_mean"))):
            source.update(zip(names, self._sampled(*roles), strict=True))
        ice = self.settings["ice_stream"] is not None
        source.update(self._ice_conc(),
                      thick="ice_thick" if self._strength else "const.zero",
                      thick_ok="ice_thick_ok" if self._strength else "const.one",
                      all_masked="ice_end_all_masked" if ice else "const.zero")
        if not self._breaks:
            source["berg_calved"] = "const.zero"
        function = iceberg_step_2d if self._flat else iceberg_step
        # what is left are properties, under their own names
        inputs = tuple(source.get(p, p) for p in inspect.signature(function).parameters)
        head = ("status", "reason") if self._flat else ("status", "reason", "z")
        return KernelSpec("post_step", function, inputs, head + _STEP_WRITES)

    def resources(self) -> Resources:
        return Resources(writes=("velocity.add", "status.initial", "status.proposal")
                         + (("velocity.lock",) if self.settings["lock"] else ()))

    def bed_map(self) -> Optional[Tuple[str, str, str]]:
        """The map of the bed, how it is read, and the property with the length of a berg."""
        asked = self.settings["bed_map"]
        return None if asked is None else (asked["map"], asked["under"], "berg_length")

    def proposals(self) -> Tuple[Tuple[int, int], ...]:
        """Aground ``(SETTLED, GROUNDED)``, afloat again ``(SURFACED, ICEBERG)``, melted
        ``(RETIRED, MELTED)``."""
        return ((7, 10), (6, 12), (8, 6))

    def initial_pairs(self) -> Tuple[Tuple[int, int], ...]:
        """``((SURFACED, ICEBERG),)``."""
        return ((6, 12),)

    def rng_streams(self) -> Dict[str, int]:
        """With ``breakup: england2020`` the number of pieces, ``breakup`` (1)."""
        return {"breakup": 1} if self.settings["breakup"] == "england2020" else {}

    def backward_policy(self) -> BackwardPolicy:
        return BackwardPolicy.REFUSE

    def backward_refusal(self) -> str:
        return _BACKWARD

    # --- before the run --------------------------------------------------------------------------

    def _released(self, context) -> Dict[str, np.ndarray]:
        """``length_m``, ``width_m``, ``thickness_m`` and ``scale`` of the released bergs, checked:
        one value per particle from a seed column, one value for a number."""
        out = {}
        for key in _SIZES + ("scale",):
            value = self.settings[key]
            if isinstance(value, float):
                out[key] = np.array([value])
                continue
            x = out[key] = np.asarray(context.seed_column(value["column"]), dtype=np.float64)
            lo, hi = SIZE_RANGES.get(key, (0.0, np.inf))
            bad = ~(x > 0.0) if key == "scale" else ~((x >= lo) & (x <= hi))
            if not bad.any():
                continue
            row = _first_row(bad)
            head = f"{key} of {np.count_nonzero(bad)} of {x.size} bergs is"
            first = f"the first in seed row {row} ({x[row - 1]:g})"
            if key == "scale":
                raise ValueError(f"{head} not above 0, {first}; valid: the number of bergs of the "
                                 "particle, > 0")
            raise ValueError(f"{head} outside [{lo:.0f}, {hi:.0f}] m, {first}; sizes are in "
                             "metres; valid: length_m and width_m in [1, 500000], thickness_m in "
                             "[1, 1000]")
        return out

    @staticmethod
    def _warn_narrow(sizes: Mapping[str, np.ndarray]) -> None:
        """Warns about bergs much narrower than thick, as from sides in km and a thickness in m."""
        length, width, thickness = np.broadcast_arrays(*(sizes[key] for key in _SIZES))
        bad = np.minimum(length, width) < NARROW * thickness
        if bad.any():
            row = _first_row(bad)
            i = row - 1
            warnings.warn(f"modules.iceberg: {np.count_nonzero(bad)} of {bad.size} bergs are "
                          f"narrower than {NARROW:g} of their thickness, the first in seed row "
                          f"{row} (length_m {length[i]:g}, width_m {width[i]:g}, thickness_m "
                          f"{thickness[i]:g}); such a berg rolls over and over; all three sizes "
                          "are in metres", UserWarning, stacklevel=2)

    def _masses(self, sizes: Mapping[str, np.ndarray]) -> np.ndarray:
        """The released masses in quanta, as the release kernels form them; refuses a mass below
        one quantum and one whose quanta are not exact in float64."""
        q = self.settings["mass_quantum_kg"]
        volume = iceberg_init_volume(np.maximum(sizes["length_m"], sizes["width_m"]),
                                     np.minimum(sizes["length_m"], sizes["width_m"]),
                                     sizes["thickness_m"])
        quanta = np.rint(sizes["scale"] * self.settings["rho_berg"] * volume / q)
        for bad, what, valid in (
                (quanta < 1.0, f"below one quantum of {q:g} kg", "a smaller mass_quantum_kg"),
                (quanta >= 2.0 ** 53, f"2**53 or more quanta of {q:g} kg",
                 "a larger mass_quantum_kg")):
            if bad.any():
                raise ValueError(f"the mass of {np.count_nonzero(bad)} of {quanta.size} bergs is "
                                 f"{what}, the first in seed row {_first_row(bad)}; valid: {valid}")
        return quanta

    def _check_mesh(self, context, keel: float) -> None:
        """The top interface, the bed, and the layers down to the deepest keel."""
        levels = context.z_levels
        cut = context.sigma is not None and context.sigma[-1] > 0.0
        if not self._flat and cut:
            raise ValueError(f"mode.max_levels keeps the upper {100 * (1 - context.sigma[-1]):.3g} % of the "
                             "water, and a berg needs the column down to the bed; valid: no max_levels")
        if not self._flat and levels is not None and float(levels[0]) != 0.0:
            raise ValueError("icebergs need the sea surface at the top interface (z_levels[0] = "
                             f"0); the mesh's z_levels[0] is {float(levels[0]):g} m; valid: a mesh "
                             "whose first interface is 0")
        if self.settings["grounding"] and not np.any(np.asarray(context.depth) > 0.0):
            raise ValueError("grounding needs the bed depth and the mesh has none "
                             "(zbar_n_bottom of the FESOM2 mesh file; a depth variable or 3-D "
                             "output on HEALPix; a bathymetry or a mesh file with levels on a "
                             "C-grid); valid: a mesh with depths, or grounding: false")
        full, asked = context.z_levels_full, {r.var for r in self.required_fields() if r.depth_from}
        if levels is None or full is None or len(full) <= len(levels) or not asked:
            return
        kept = len(levels)
        # the interfaces down to the first one at the keel or below it
        enough = int(np.searchsorted(full, keel)) + 1
        if "t_keel" in asked:
            # the temperature at the keel lies between the middles of two layers: both are read
            full = np.asarray(full, dtype=np.float64)
            enough = max(enough, int(np.searchsorted(0.5 * (full[1:] + full[:-1]), keel)) + 2)
        if kept >= enough:
            return
        what = f"the deepest keel is at {keel:.1f} m"
        if keel <= float(levels[-1]):
            what += (", whose temperature is taken between the middles of two layers "
                     "(basal_level: keel)")
        valid = (f"max_levels of at least {enough}, or no max_levels" if enough < len(full)
                 else "no max_levels")
        raise ValueError(f"mode.max_levels {kept} ends at {float(levels[-1]):g} m and {what}; "
                         f"valid: {valid}")

    def _temp_offset(self, context) -> float:
        """What to subtract from the temperature to get degC; refuses temperature or salinity
        without layers where the settings need them, an unknown unit of the temperature and a
        salinity in kg/kg."""
        if not self.settings["decay"]:
            return 0.0
        asked = {req.var for req in self.required_fields()}
        for role, key, setting, other in (
                ("t_keel", "temp_var", "basal_level: keel", "basal_level: surface"),
                ("s_keel", "salt_var", "basal_level: keel", "basal_level: surface"),
                ("side_rate", "temp_var", "side_melt: merino2016",
                 "side_melt: neshyba_josberger1980"),
                ("t_mean", "temp_var", "side_melt: rackow2017",
                 "side_melt: neshyba_josberger1980"),
                ("s_mean", "salt_var", "side_melt: rackow2017",
                 "side_melt: neshyba_josberger1980")):
            if role in asked and not context.field_has_depth("primary", role):
                raise ValueError(f"{setting} reads {self.settings[key]} below the surface, and the "
                                 f"variable has no layers; valid: a {key} with layers, or {other}")
        salt = next((role for role in ("s_top", "s_keel", "s_mean") if role in asked), None)
        if salt is not None:
            seawater.check_salinity(context.field_units("primary", salt),
                                    self.settings["salt_var"])
        units = context.field_units("primary", "t_top")
        try:
            return seawater.temp_offset(units)
        except ValueError:
            has = "no units attribute" if units is None else f"units {units!r}"
            raise ValueError(f"the temperature variable {self.settings['temp_var']} has {has}; "
                             "valid: " + ", ".join(seawater.TEMP_KELVIN + seawater.TEMP_CELSIUS)
                             ) from None

    def _check_edges(self, context) -> None:
        """A regional mesh, whose open edges would hold the bergs, unless that is asked for; a
        mesh that knows its open edges needs no such setting and takes none."""
        if self.settings["boundaries_as_coast"]:
            if context.open_edges_known:
                raise ValueError("boundaries_as_coast: true, and this mesh knows its open edges: "
                                 "bergs leave there and slide along the coast; valid: no "
                                 "boundaries_as_coast")
            return
        if context.open_edges_known:
            return
        if context.mesh_cut is not None:
            what = f"the mesh is cut out of a larger one ({context.mesh_cut})"
        else:
            share = context.mesh_share()
            if share >= GLOBAL_SHARE:
                return
            what = f"the mesh covers {100.0 * share:.2g} % of the globe"
        raise ValueError(f"{what}, so some of its edges are open water and not coast, and the mesh "
                         "does not say which; valid: a global mesh, or boundaries_as_coast: true "
                         "to hold bergs at every edge")

    def _check_statistics_weights(self, context, largest: float) -> None:
        """The statistics weights ``berg_mass`` and ``berg_dmelt`` have the quantum of the module
        and kg, and ``max`` leaves room for the largest berg (``largest``, kg)."""
        weights = context.statistics_weights()
        if weights is None or weights["property"] not in ("berg_mass", "berg_dmelt"):
            return
        q = self.settings["mass_quantum_kg"]
        if weights["quantum"] != q:
            raise ValueError(f"statistics.weights.quantum {weights['quantum']!r} differs from "
                             f"mass_quantum_kg {q!r}; valid: the same value")
        if weights["units"] != "kg":
            raise ValueError(f"statistics.weights.units {weights['units']}; valid: kg "
                             f"({weights['property']} is in kg)")
        if weights["property"] == "berg_mass" and weights["max"] < largest:
            raise ValueError(f"statistics.weights.max {weights['max']!r} is below the mass of the "
                             f"largest berg, {largest!r} kg; valid: at least that")

    def _breakup_constants(self, dt: float) -> Dict[str, float]:
        """The run constants of the breakup; refuses more pieces per step than the draw covers."""
        cfg = self.settings
        if not self._breaks:
            return {}
        frag = fragment_factor(cfg["breakup_youngs_modulus"], cfg["rho_water"])
        if self._foot:
            return {"frag": frag, "foot": foot_factor(
                cfg["breakup_youngs_modulus"], cfg["breakup_yield_stress"], cfg["rho_berg"],
                cfg["rho_water"])}
        lam = cfg["breakup_rate_per_day"] * dt / DAY
        if lam > LAM_MAX:
            raise ValueError(f"breakup_rate_per_day: {cfg['breakup_rate_per_day']:g} makes {lam:g} "
                             f"breakups per step of {dt:g} s; valid: at most {LAM_MAX:g} per step "
                             "(a shorter numerics.dt or a smaller rate)")
        return {"frag": frag, "lam": lam}

    def preflight(self, context) -> Preflight:
        """The checks before any output, the run constants and the lines of ``kelp info``."""
        cfg = self.settings
        sizes = self._released(context)
        z = np.asarray(context.release_z, dtype=np.float64)
        if np.any(z != 0.0):
            row = _first_row(z != 0.0)
            raise ValueError(f"release depth {float(z[row - 1]):g} m in seed row {row}; valid: 0 "
                             "(an iceberg floats at the sea surface)")
        dt = abs(float(context.dt))
        if dt > LONG_STEP:
            warnings.warn(f"modules.iceberg: numerics.dt {dt:g} s is longer than a day: a step "
                          "reads the wind at one or a few instants, so with a wind that changes "
                          "within the step the bergs drift too far; the melt and the depth of the "
                          "bed are taken once per step; a shorter step is more accurate",
                          UserWarning, stacklevel=2)
        breakup = self._breakup_constants(dt)
        drafts = self._ratio * sizes["thickness_m"]
        self._warn_narrow(sizes)
        self._check_mesh(context, float(drafts.max(initial=0.0)))
        t_offset = self._temp_offset(context)
        largest = float(self._masses(sizes).max(initial=0.0)) * cfg["mass_quantum_kg"]
        self._check_edges(context)
        self._check_statistics_weights(context, largest)
        cb, b1, b2 = COEFFS[cfg["coeffs"]]
        constants = {
            "zero": 0.0, "one": 1.0, "ratio": self._ratio, "rho": cfg["rho_berg"],
            "q": cfg["mass_quantum_kg"], "gamma": self._gamma, "c_water": cfg["c_water"],
            "eps_c": math.sqrt(6.0 * self._ratio * (1.0 - self._ratio)),
            "slip_floor": cfg["slip_floor"], "slip_background": cfg["slip_background"],
            "cb": cb, "b1": b1, "b2": b2, "t_offset": t_offset,
            "decay": cfg["decay"], "basal_keel": cfg["basal_level"] == "keel",
            "gate": cfg["basal_gate"] == "freezing", "three_eq": self._three_eq,
            "side_kind": SIDE_MELTS.index(cfg["side_melt"]),
            "england": cfg["erosion"] == "england2020",
            "capsize": cfg["capsize"], "grounding": cfg["grounding"], "lock_on": cfg["lock"],
            "strength_on": self._strength,
            "lock_max_length_m": (NO_LIMIT if cfg["lock_max_length_m"] is None
                                  else cfg["lock_max_length_m"]),
            **{key: cfg[key] for key in ("basal_factor", "side_factor", "erosion_factor")},
            # with the other law the step works out the three equations too, and drops them
            **{key: _KEYS[key][1] if cfg[key] is None else cfg[key]
               for key in _LAW_KEYS["three_equation"]},
            **{key: cfg[key] for key in _SIZES + ("scale",) if isinstance(cfg[key], float)},
            **breakup,
        }
        metadata = {"bed_stepped": int(context.bed_stepped)}
        if cfg["bed_map"] is not None:
            metadata["bed_map"] = (f"{context.maps[cfg['bed_map']['map']]}, "
                                   f"{cfg['bed_map']['under']}")
        return Preflight(constants={name: float(value) for name, value in constants.items()},
                         notes=self._notes(context, sizes, drafts), metadata=metadata)

    def _notes(self, context, sizes: Mapping[str, np.ndarray], drafts) -> Tuple[str, ...]:
        cfg = self.settings

        def span(x, unit=" m"):
            lo, hi = (f"{float(v):.4g}" for v in (x.min(initial=np.inf), x.max(initial=0.0)))
            return (lo if lo == hi else f"{lo}-{hi}") + unit
        notes = []
        if all(x.size for x in sizes.values()):
            notes.append(
                "sizes: length " + span(np.maximum(sizes["length_m"], sizes["width_m"]))
                + ", width " + span(np.minimum(sizes["length_m"], sizes["width_m"]))
                + f", thickness {span(sizes['thickness_m'])}, draft {span(drafts)}; "
                + f"bergs per particle {span(sizes['scale'], '')}")
        if cfg["decay"]:
            slip = ("at the keel" if cfg["slip_ref"] == "keel" else
                    "of the top layer" if cfg["current"] == "surface" else "over the draft")
            basal = (f"law {cfg['basal_law']} at the {cfg['basal_level']} with the slip against "
                     f"the current {slip}, background speed {cfg['slip_background']:g} m/s")
            if self._three_eq:
                basal += (f", heat transfer {cfg['heat_transfer']:g}, salt transfer "
                          f"{cfg['salt_transfer']:g}, ice at {cfg['ice_temperature']:g} degC")
            else:
                basal += (", only above the freezing point" if cfg["basal_gate"] == "freezing"
                          else ", always")
            melt = (f"coefficients {cfg['coeffs']}, basal {basal}, side {cfg['side_melt']}, "
                    f"erosion {cfg['erosion']}, factors basal {cfg['basal_factor']:g}, side "
                    f"{cfg['side_factor']:g}, erosion {cfg['erosion_factor']:g}")
        else:
            melt = "off"
        notes.append(f"current {cfg['current']}, wind drift gamma {self._gamma:.6g}; melt: {melt}; "
                     f"capsize {_switch(cfg['capsize'])}, grounding {_switch(cfg['grounding'])}")
        notes += self._breakup_note(context, sizes)
        if cfg["lock"]:
            notes.append(f"ice lock: concentration {A_ZONE:.2f}-{A_SILL:.2f}"
                         + (f" and strength {P_ZONE:.0f}-{P_SILL:.0f} N/m, from the "
                            f"{cfg['thickness_source']}"
                            if self._strength else "")
                         + ("" if cfg["lock_max_length_m"] is None else
                            f"; bergs longer than {cfg['lock_max_length_m']:.10g} m are not "
                            "carried by the ice"))
        else:
            notes.append("ice lock off")
        if cfg["ice_stream"] is None and cfg["decay"]:
            notes.append("no ice stream: erosion as in open water")
        if context.beaching_enabled:
            notes.append("numerics.beaching has no effect on icebergs")
        if cfg["grounding"] and context.bed_stepped:
            notes.append(("bed of the mesh" if cfg["bed_map"] else "bed") + ": stepped, the lower "
                         "interface of the deepest level with data (the store has no depth "
                         "variable)")
        if context.open_edges_known:
            # no z_levels and no sigma: layers of each cell its own
            of_cell = context.sigma is None and (context.z_levels is None or len(context.z_levels) > 0)
            bed = ("" if cfg["bed_map"] or not np.any(context.depth > 0.0)
                   else f"the bed is that of the {'cell' if of_cell else 'nearest node'}, ")
            surface = "its elevation" if context.layers_move else "0 m"
            notes.append(f"{bed}the sea surface at {surface}; bergs slide along closed sides and "
                         "leave through open edges")
        if cfg["bed_map"] is not None:
            rule = ("the least depth within half a length of the centre"
                    if cfg["bed_map"]["under"] == "footprint" else "the depth at the centre")
            notes.append(f"bed: the map {cfg['bed_map']['map']} "
                         f"({context.maps[cfg['bed_map']['map']]}), {rule}; the mesh where the "
                         "map has no value")
        size = sum(np.dtype(p.dtype).itemsize for p in self.properties())
        return tuple(notes) + (f"state: {size} bytes per particle",)

    def _breakup_note(self, context, sizes: Mapping[str, np.ndarray]) -> List[str]:
        """The breakup in effect; without one, how many bergs are long enough for it, if any."""
        cfg = self.settings
        if self._breaks:
            modulus = f"Young's modulus {cfg['breakup_youngs_modulus']:g} Pa"
            return [f"breakup: huth2022, {modulus}, yield stress {cfg['breakup_yield_stress']:g} Pa"
                    if self._foot else
                    f"breakup: england2020, {cfg['breakup_rate_per_day']:g} per day, {modulus}"]
        piece = fragment_length(sizes["thickness_m"], YOUNGS_MODULI["england2020"],
                                cfg["rho_water"])
        longer = np.maximum(sizes["length_m"], sizes["width_m"]) > 3.0 * piece
        if longer.size == 1:                # all sizes are numbers
            longer = np.repeat(longer, context.n_particles)
        if not longer.any():
            return []
        return [f"breakup: none; {np.count_nonzero(longer)} of {longer.size} bergs are longer than "
                "three fragment lengths and would lose fragments: they live too long in this run "
                "(breakup: england2020)"]

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: every setting at its value in effect (switches ``on`` or
        ``off``; a name that is not set is left out), and the fixed numbers.  The seed of the
        draws stands in ``modules_seeds``, which the core writes."""
        values = {**self.settings, "gamma": self._gamma}
        out: Dict[str, Any] = {}
        for key, value in values.items():
            if value is None or key in ("seed", "bed_map"):
                continue
            if isinstance(value, Mapping):
                value = f"seed column {value['column']}"
            out[f"iceberg_{key}"] = _switch(value) if _is_bool(value) else value
        if preflight.metadata["bed_stepped"]:
            out["iceberg_bed"] = "stepped"
        if "bed_map" in preflight.metadata:
            out.update(iceberg_bed="map", iceberg_bed_map=preflight.metadata["bed_map"])
        if not self._three_eq:
            out["iceberg_berg_temperature"] = T_ICE
        out.update(iceberg_rho_air=RHO_AIR, iceberg_coriolis_min=F_MIN, iceberg_size_min_m=S_MIN,
                   iceberg_lock_conc_limits=(A_ZONE, A_SILL),
                   iceberg_lock_strength_limits=(P_ZONE, P_SILL), iceberg_ice_p_star=P_STAR,
                   iceberg_ice_c_star=C_STAR, iceberg_england_a1=A1, iceberg_england_a2=A2)
        return out

    # --- the run log ---------------------------------------------------------------------------

    def leg_monitor(self, dt: float) -> _MissingWatch:
        """The watch on missing samples (:class:`_MissingWatch`)."""
        return _MissingWatch()

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> str:
        """The bergs by state and the totals of the events since the release."""
        status = arrays["status"]
        drifting, aground, melted = (int(np.count_nonzero(status == s)) for s in (6, 7, 8))
        n = {name: int(np.sum(arrays[name], dtype=np.int64)) for name, _text in self._counters}
        calved = ""
        if self._breaks:
            kg = (int(np.sum(arrays["berg_calved"], dtype=np.int64))
                  * self.settings["mass_quantum_kg"])
            calved = f", {kg:.0f} kg calved"
        return (f"iceberg: {drifting} drifting, {aground} aground, {melted} melted; went aground "
                f"{n['berg_n_grounded']} times, refloated {n['berg_n_refloated']}, capsized "
                f"{n['berg_n_capsized']}, held at a coast in {n['berg_n_held']} steps, slid along "
                f"one in {n['berg_n_slid']}, in the grip of the ice in {n['berg_n_locked']} steps"
                f"{calved}"
                + ("" if _NO_MAP[0] not in n else
                   f"; the map of the bed had no value in {n[_NO_MAP[0]]} steps"))


def _switch(on) -> str:
    return "on" if on else "off"
