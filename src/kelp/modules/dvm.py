"""Diel vertical migration: particles that swim towards a target depth band.

Each particle swims towards the band ``[z_t, z_b]`` (m, positive down) of a
rule with the capped band velocity, on top of the ocean's ``w`` and the
vertical diffusion kick, in the vertical column step::

    w_swim = clip(GAMMA·(z_t − z)/dt_sub, 0, w_down) + clip(GAMMA·(z_b − z)/dt_sub, −w_up, 0)

evaluated at the depth after the kick's fold: above the band the particle
descends at ``w_down``, below it rises at ``w_up``, inside it rests, and near
an edge the speed is cut so that the step stops on the edge.  ``GAMMA = 1 −
2**-51`` (one minus twice the float64 machine epsilon) keeps the rounded step
``z + w_swim·dt_sub`` short of an edge that lies on the sea surface or the
bed, so the swimming alone never triggers a boundary outcome.  The band is
clipped to the particle's column ``[z_top, z_bot]``: a band below the bed
collapses onto the bed.  The term has no ``time_dir`` factor: a band
attracts, so a backward run is refused.

The rules (``modules.dvm.rule``):

- ``solar_switch``: the day band while the sun's elevation ``h`` is above
  ``h_c``, else the night band (classical migration with the day band below
  the night band, reverse migration the other way round);
- ``isolume``: the band ``[z* − deadband, z* + deadband]`` around the depth
  ``z* = ln(max(I0, 1e-12·i_pref)/i_pref)/k_c`` where the light of a
  clear-sky solar source ``I0 = i_zen·tau(sin h)`` with the constant
  attenuation ``k_c`` equals the preferred irradiance ``i_pref``, clipped to
  ``[z_min, z_max]`` and then to the column (Richards et al. 1996, Eqs. 9-10).
  ``tau`` is ``sin h`` by day and falls through the twilight by a factor e per
  0.017 of ``sin h`` (:data:`TWILIGHT_S`), so that it is at the night value
  ``i_s = 1e-6`` when the sun is about 10 degrees below the horizon; with
  ``light.epsilon`` set it is the smoothing of Richards et al. (Eq. 8, with
  ``sin h`` in place of their clock argument), whose night light stays near
  ``epsilon/4·(1/|sin h| - 1)``;
- ``fixed_band``: one band.

The solar elevation is the low-precision formula set of the Astronomical
Almanac (Michalsky 1988), as printed by Zhang et al. (2021, Sect. 2.1-2.2,
Eqs. 1-8, with the coefficients of its code), at the particle's geographic
position (``lon_geo``, ``lat_geo``: un-rotated from the mesh frame) and the
time argument ``n_j2000`` of each sub-step (days since 2000-01-01 12:00 UT,
formed by the core from the run clock and the forcing axis's calendar).  The
error of the elevation is below about 0.03 degrees for 1950-2050.

Configuration (``modules.dvm``)::

    rule: solar_switch            # solar_switch | isolume | fixed_band
    w_down: 0.01                  # m/s, required; w_up = w_down if only one is given
    w_up: 0.01
    day_band: [100.0, 150.0]      # m, required for solar_switch
    night_band: [0.0, 30.0]       # m, required for solar_switch
    h_c: 0.0                      # deg, switch elevation
    # fixed_band:
    # band: [50.0, 80.0]          # m, [z_t, z_b], required for fixed_band, 0 <= z_t <= z_b
    # isolume:
    # i_pref: 5.0e-3              # in the irradiance unit of i_zen (solar) or light.units
    # light: {source: solar, i_zen: 1.0, i_s: 1.0e-6}                    # source required
    #        # epsilon: 1.0e-3 in it takes the smoothing of Richards et al. (1996) instead
    # light: {source: swr, stream: atmos, units: W m-2, f_par: 0.43}     # light from a field
    # light: {source: par0, stream: atmos, units: umol m-2 s-1}          # surface PAR
    # attenuation: {kind: constant, k_c: 0.04}
    # attenuation: {kind: chl, stream: bgc, k_w: 0.04, a_chl: 0.03}      # from chlorophyll
    # deadband: 0.0               # m
    # z_min: 0.0
    # z_max: null                 # null = the local bed
    dt_switch: 600.0              # s, the largest dt_sub for switch timing
    # write_phase: false          # solar_switch only: the uint8 dvm_phase per record

Valid ranges: ``w_down``, ``w_up`` in ``[1e-5, 0.3]`` m/s; each band ``0 <=
z_t <= z_b`` (the two bands are not compared); ``h_c`` in ``[-18, 10]``
degrees (0 the geometric horizon, -6 and -12 the starts of nautical and
astronomical twilight); ``i_pref > 0``, ``i_zen > 0``, ``i_s`` in ``[0,
1)``, ``epsilon > 0``; ``k_c`` in ``[0.02, 2]`` 1/m; ``deadband >= 0``;
``0 <= z_min <= z_max``; ``dt_switch >= 1`` s (``solar_switch`` and
``isolume`` only).

Light from a field (``isolume``): ``light.source: swr`` takes the surface
light ``I0 = f_par·swr`` from the role ``swr`` of the auxiliary stream
``light.stream`` (net shortwave, W m-2; ``f_par`` in ``[0.4, 0.5]``, default
0.43), ``light.source: par0`` takes ``I0`` from the role ``par`` (surface
PAR: a 2-D field, or the top level of a 3-D one) in ``light.units``;
``light.units`` (``W m-2`` or ``umol m-2 s-1``) is the unit of ``i_pref``
and of ``I0`` (``swr`` is in W m-2: no conversion).  The field is sampled
once per step at the step start and held over the step's sub-steps; where
the sample is missing the particle does not swim for that step.  The
attenuation ``attenuation.kind: chl`` is ``k = k_w + a_chl·max(Chl, 0)``
from the role ``chl`` of the stream ``attenuation.stream`` (mg m-3, at the
particle's depth; a 2-D field is used at every depth), ``k_w`` where Chl is
missing (``k_w > 0``, default 0.04 1/m; ``a_chl >= 0``, default 0.03 m2 per
mg Chl).  The light records may be at most 3 h apart (a warning above 1 h).

Below the base of an ice shelf it is night: the kernels of such a run that read
the solar time have the input ``under_ice`` (:meth:`DielMigration.kernels_under_ice`),
a field gives no light there.

The diagnostic ``write_phase: true`` (``solar_switch`` only) writes the
``uint8`` record property ``dvm_phase`` (0 night, 1 day: the switch's day
test at the step start and the step-start position; the record after step
``g`` holds the phase of step ``g``'s start; never in a restart).

Before any output the module checks the run (its ``preflight``): a rule that
reads the solar time (``solar_switch``, ``isolume`` with ``light.source:
solar``) needs a time axis with a calendar epoch in a calendar of
:data:`CALENDAR_MAPPINGS`; the sub-steps of the column step are set by
``dt_sub <= 0.5·Δz_min / max(w_down, w_up)`` (``Δz_min`` the thinnest full
wet layer of the whole column, so every shard gets the same number) and, with
the solar time, ``dt_sub <= dt_switch``; with light from a field a warning
names an outer step with ``|dt| > dt_switch`` (the held light is not refined
by sub-steps); a warning names an outer step with ``max(w_down, w_up)·|dt| >
0.5·Δz_min``.  The module has no random stream and no state.  The kernels
are pure scalar functions of :mod:`kelp.api.ops` (:data:`KERNEL_FUNCTIONS`).

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import dataclasses
import math
import numbers
import sys
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, OuterGuard, Preflight,
                      PropertySpec, Resources, SubstepGuard)
from kelp.api.preflight import START_DEPTH_TEXT

__all__ = ["CALENDAR_MAPPINGS", "D2R", "DielMigration", "GAMMA", "KERNEL_FUNCTIONS",
           "MODULE_ID", "TWO_PI", "band_velocity", "chl_attenuation", "dvm_phase_of",
           "isolume_band", "richards_tau", "sin_solar_elevation", "solar_tau", "twilight_tau",
           "w_fixed_band", "w_isolume",
           "w_isolume_field", "w_isolume_field_chl", "w_isolume_solar_chl", "w_solar_switch",
           "dvm_phase_of_ice", "w_isolume_ice", "w_isolume_solar_chl_ice", "w_solar_switch_ice"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["dvm"]); the module draws nothing
MODULE_ID = 33

PI = 3.141592653589793
#: degrees to radians
D2R = PI / 180.0
TWO_PI = 2.0 * PI
#: 1 - 2·eps of float64: the rounded step stops short of a band edge
GAMMA = 1.0 - 2.0 ** -51
#: the fall of the twilight: the light drops by a factor e per this much of sin h.  With 1.2e5 lux
#: at the zenith the light is 4 lux at -6 degrees and 0.01 lux at -12 degrees; the Glossary of
#: Meteorology (American Meteorological Society) gives 3.5-2 lux and 0.008 lux for a clear sky
TWILIGHT_S = 0.017


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def sin_solar_elevation(n, lon, lat):
    """``sin h`` of the sun at ``(lon, lat)`` (degrees east and north) and the time argument
    ``n`` (days since 2000-01-01 12:00 UT): the Almanac's mean longitude ``L``, mean anomaly
    ``g``, ecliptic longitude ``lam`` and obliquity ``eps``, the right ascension ``alpha``,
    the declination ``delta``, the equation of time ``E`` as an angle in ``(-pi, pi]`` and the
    longitude of the subsolar point ``lam_s``."""
    L = 280.460 + 0.9856474 * n
    g = (357.528 + 0.9856003 * n) * D2R
    lam = (L + 1.915 * ops.sin(g) + 0.020 * ops.sin(2.0 * g)) * D2R
    eps = (23.439 - 0.0000004 * n) * D2R
    alpha = ops.atan2(ops.cos(eps) * ops.sin(lam), ops.cos(lam))
    delta = ops.asin(ops.sin(eps) * ops.sin(lam))
    Lr = L * D2R
    E = ops.atan2(ops.sin(Lr - alpha), ops.cos(Lr - alpha))
    frac = n - ops.floor(n + 0.5)
    lam_s = -TWO_PI * frac - E
    phi = lat * D2R
    return (ops.sin(phi) * ops.sin(delta)
            + ops.cos(phi) * ops.cos(delta) * ops.cos(lam_s - lon * D2R))


def band_velocity(z, zt, zb, w_down, w_up, dt_sub):
    """The capped velocity towards the band ``[zt, zb]`` at the depth ``z``, m/s, positive
    down; zero inside the band."""
    return (ops.clip(GAMMA * (zt - z) / dt_sub, 0.0, w_down)
            + ops.clip(GAMMA * (zb - z) / dt_sub, -w_up, 0.0))


def richards_tau(s, i_s, eps):
    """The surface light of the solar source as a fraction of its zenith value at ``s = sin
    h``: ``i_s`` at night, near ``max(s, 0)`` by day, smooth at sunrise and sunset."""
    return i_s + 0.5 * (1.0 - i_s) * (1.0 + s + ops.sqrt(eps + s * s) - ops.sqrt(eps + 1.0))


def twilight_tau(s, i_s):
    """The surface light of the solar source as a fraction of its zenith value at ``s = sin
    h``: ``s`` by day, falling by a factor e per :data:`TWILIGHT_S` of ``s`` below the horizon,
    down to ``i_s`` at night."""
    return i_s + (1.0 - i_s) * (ops.maximum(s, 0.0) + TWILIGHT_S * ops.log(
        1.0 + ops.exp(-ops.abs(s) / TWILIGHT_S)))


def solar_tau(s, i_s, eps):
    """:func:`twilight_tau`, or with ``eps`` above 0 :func:`richards_tau`."""
    return ops.select(eps > 0.0, richards_tau(s, i_s, ops.maximum(eps, 0.0)),
                      twilight_tau(s, i_s))


def isolume_band(i0, i_pref, k, delta, z_min, z_max, z_top, z_bot):
    """``(zt, zb)``: the band ``[z* - delta, z* + delta]`` around the isolume of ``i_pref``
    under the surface light ``i0`` and the attenuation ``k``, clipped to ``[z_min, z_max]``
    and then to the column ``[z_top, z_bot]``."""
    zs = ops.log(ops.maximum(i0, 1e-12 * i_pref) / i_pref) / k
    zt = ops.clip(ops.clip(zs - delta, z_min, z_max), z_top, z_bot)
    zb = ops.clip(ops.clip(zs + delta, z_min, z_max), z_top, z_bot)
    return zt, zb


def w_solar_switch(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000,
                   w_down, w_up, day_t, day_b, night_t, night_b, sin_h_c):
    """The term of ``solar_switch``: towards the day band while ``sin h > sin h_c``, else
    towards the night band, each clipped to the column."""
    day = sin_solar_elevation(n_j2000, lon_geo, lat_geo) > sin_h_c
    zt = ops.clip(ops.select(day, day_t, night_t), z_top, z_bot)
    zb = ops.clip(ops.select(day, day_b, night_b), z_top, z_bot)
    return band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub)


def w_isolume(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000,
              w_down, w_up, i_pref, i_zen, i_s, eps, k_c, deadband, z_min, z_max):
    """The term of ``isolume``: towards the band around the depth where the clear-sky solar
    light ``i_zen·tau(sin h)`` (:func:`solar_tau`) attenuated by ``k_c`` equals ``i_pref``."""
    s = sin_solar_elevation(n_j2000, lon_geo, lat_geo)
    i0 = i_zen * solar_tau(s, i_s, eps)
    zt, zb = isolume_band(i0, i_pref, k_c, deadband, z_min, z_max, z_top, z_bot)
    return band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub)


def w_fixed_band(z_refl, dt_sub, z_top, z_bot, w_down, w_up, band_t, band_b):
    """The term of ``fixed_band``: towards the band clipped to the column."""
    zt = ops.clip(band_t, z_top, z_bot)
    zb = ops.clip(band_b, z_top, z_bot)
    return band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub)


def chl_attenuation(chl, chl_ok, k_w, a_chl):
    """The attenuation from chlorophyll, 1/m: ``k_w + a_chl·max(chl, 0)`` where the sample
    is valid (``chl_ok``), else the clear-water ``k_w``."""
    return ops.select(chl_ok > 0.5, k_w + a_chl * ops.maximum(chl, 0.0), k_w)


def w_isolume_field(z_refl, dt_sub, z_top, z_bot, light, light_ok, w_down, w_up, i_pref,
                    f_light, k_c, deadband, z_min, z_max):
    """The term of ``isolume`` with light from a field: towards the band around the depth
    where the surface light ``f_light·light`` (the step-start sample, held over the step)
    attenuated by ``k_c`` equals ``i_pref``; zero where the sample is missing."""
    zt, zb = isolume_band(f_light * light, i_pref, k_c, deadband, z_min, z_max, z_top, z_bot)
    return ops.select(light_ok > 0.5, band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub), 0.0)


def w_isolume_field_chl(z_refl, dt_sub, z_top, z_bot, light, light_ok, chl, chl_ok, w_down,
                        w_up, i_pref, f_light, k_w, a_chl, deadband, z_min, z_max):
    """:func:`w_isolume_field` with the attenuation :func:`chl_attenuation` of the
    step-start chlorophyll sample."""
    k = chl_attenuation(chl, chl_ok, k_w, a_chl)
    zt, zb = isolume_band(f_light * light, i_pref, k, deadband, z_min, z_max, z_top, z_bot)
    return ops.select(light_ok > 0.5, band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub), 0.0)


def w_isolume_solar_chl(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, chl, chl_ok,
                        w_down, w_up, i_pref, i_zen, i_s, eps, k_w, a_chl, deadband, z_min,
                        z_max):
    """:func:`w_isolume` (the clear-sky solar light of each sub-step) with the attenuation
    :func:`chl_attenuation` of the step-start chlorophyll sample."""
    s = sin_solar_elevation(n_j2000, lon_geo, lat_geo)
    i0 = i_zen * solar_tau(s, i_s, eps)
    k = chl_attenuation(chl, chl_ok, k_w, a_chl)
    zt, zb = isolume_band(i0, i_pref, k, deadband, z_min, z_max, z_top, z_bot)
    return band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub)


def dvm_phase_of(lon_geo, lat_geo, n_j2000, sin_h_c):
    """The diel phase of ``solar_switch`` (``update_state``, at the step start and the
    step-start position): 1 (day) while ``sin h > sin h_c``, else 0 (night)."""
    return ops.select(sin_solar_elevation(n_j2000, lon_geo, lat_geo) > sin_h_c, 1.0, 0.0)


# The same in a run with ice shelves, night where ``under_ice`` is not 0: no sun is as high as
# ``sin h = 2``, and the light in the zenith is 0.

def w_solar_switch_ice(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, under_ice,
                       w_down, w_up, day_t, day_b, night_t, night_b, sin_h_c):
    """:func:`w_solar_switch`, under the ice towards the night band."""
    return w_solar_switch(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, w_down, w_up,
                          day_t, day_b, night_t, night_b,
                          ops.select(under_ice != 0.0, 2.0, sin_h_c))


def w_isolume_ice(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, under_ice,
                  w_down, w_up, i_pref, i_zen, i_s, eps, k_c, deadband, z_min, z_max):
    """:func:`w_isolume` without light under the ice."""
    return w_isolume(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, w_down, w_up, i_pref,
                     ops.select(under_ice != 0.0, 0.0, i_zen), i_s, eps, k_c, deadband, z_min,
                     z_max)


def w_isolume_solar_chl_ice(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, under_ice,
                            chl, chl_ok, w_down, w_up, i_pref, i_zen, i_s, eps, k_w, a_chl,
                            deadband, z_min, z_max):
    """:func:`w_isolume_solar_chl` without light under the ice."""
    return w_isolume_solar_chl(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000, chl,
                               chl_ok, w_down, w_up, i_pref,
                               ops.select(under_ice != 0.0, 0.0, i_zen), i_s, eps, k_w, a_chl,
                               deadband, z_min, z_max)


def dvm_phase_of_ice(lon_geo, lat_geo, n_j2000, under_ice, sin_h_c):
    """:func:`dvm_phase_of`, 0 (night) under the ice."""
    return dvm_phase_of(lon_geo, lat_geo, n_j2000, ops.select(under_ice != 0.0, 2.0, sin_h_c))


#: every function a KernelSpec of this module may hold (and the helper chl_attenuation)
KERNEL_FUNCTIONS = (w_solar_switch, w_isolume, w_fixed_band, chl_attenuation, w_isolume_field,
                    w_isolume_field_chl, w_isolume_solar_chl, dvm_phase_of, w_solar_switch_ice,
                    w_isolume_ice, w_isolume_solar_chl_ice, dvm_phase_of_ice)
#: the kernel of a run with ice shelves for each that reads the solar time
_UNDER_ICE = {w_solar_switch: w_solar_switch_ice, w_isolume: w_isolume_ice,
              w_isolume_solar_chl: w_isolume_solar_chl_ice, dvm_phase_of: dvm_phase_of_ice}


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

RULES = ("solar_switch", "isolume", "fixed_band")
#: the keys of each rule, in the order of its canonical config
RULE_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "solar_switch": ("rule", "w_down", "w_up", "day_band", "night_band", "h_c", "dt_switch"),
    "isolume": ("rule", "w_down", "w_up", "i_pref", "light", "attenuation", "deadband",
                "z_min", "z_max", "dt_switch"),
    "fixed_band": ("rule", "w_down", "w_up", "band"),
})
#: the rules that may read the solar time (solar_switch always, isolume with light.source: solar)
SOLAR_RULES = ("solar_switch", "isolume")
#: calendar name (lower case) -> how its dates map to a Gregorian instant; the table of the
#: core's solar time (kelp.engine.solar_time.CALENDAR_MAPPINGS), which this module may not import
CALENDAR_MAPPINGS: Mapping[str, str] = MappingProxyType({
    "standard": "exact",
    "gregorian": "exact",
    "proleptic_gregorian": "exact",
    "noleap": "labels",
    "365_day": "labels",
    "360_day": "day_of_year",
    "all_leap": "day_of_year",
    "366_day": "day_of_year",
})
#: the run constant calendar_mapping of each mapping (read by attributes only)
_MAPPING_CODES: Mapping[str, int] = MappingProxyType({"exact": 0, "labels": 1, "day_of_year": 2})
SPEED_RANGE = (1.0e-5, 0.3)
H_C_RANGE = (-18.0, 10.0)
K_C_RANGE = (0.02, 2.0)
DEFAULT_H_C = 0.0
DEFAULT_DT_SWITCH = 600.0
DEFAULT_I_S = 1.0e-6
DEFAULT_K_C = 0.04
#: the fraction of the thinnest layer a particle may swim in one sub-step
LAYER_FRACTION = 0.5
LIGHT_SOURCES = ("solar", "swr", "par0")
#: the light sources read from an auxiliary stream (held over the outer step)
FIELD_SOURCES = ("swr", "par0")
ATTENUATIONS = ("constant", "chl")
#: the keys of each light source and of each attenuation kind, in canonical order
_LIGHT_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "solar": ("source", "i_zen", "i_s", "epsilon"),
    "swr": ("source", "stream", "units", "f_par"),
    "par0": ("source", "stream", "units"),
})
_ATTENUATION_KEYS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "constant": ("kind", "k_c"),
    "chl": ("kind", "stream", "k_w", "a_chl"),
})
#: the units of i_pref and of the surface light of a field source
LIGHT_UNITS = ("W m-2", "umol m-2 s-1")
#: the units of the net shortwave flux (light.source: swr)
SWR_UNITS = "W m-2"
#: the units class of the chlorophyll field
CHL_UNITS = "mg m-3"
#: the role names the module requests from its streams
LIGHT_ROLES: Mapping[str, str] = MappingProxyType({"swr": "swr", "par0": "par"})
CHL_ROLE = "chl"
#: the largest interval between the records of a light field the run accepts, and the interval
#: above which it warns, s (a field cue needs the diel cycle)
LIGHT_MAX_INTERVAL_S = 10800.0
LIGHT_WARN_INTERVAL_S = 3600.0
DEFAULT_F_PAR = 0.43
F_PAR_RANGE = (0.4, 0.5)
DEFAULT_K_W = 0.04
DEFAULT_A_CHL = 0.03
_SPEED_VALID = "valid: a finite number of m/s in [1e-05, 0.3]"
_BAND_VALID = "valid: [z_t, z_b] in m with 0 <= z_t <= z_b"
_POSITIVE = "valid: a finite number > 0"


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value, valid: str = "valid: a finite number") -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) as a float."""
    if _is_bool(value):
        raise ValueError(f"{key}: {bool(value)!r}; {valid}")
    if not isinstance(value, numbers.Real):
        raise ValueError(f"{key}: {value!r}; {valid}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key}: {value!r}; {valid}")
    return value


def _mapping(key: str, value, valid: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{key}: {value!r}; {valid}")
    return value


def _unknown(where: str, raw: Mapping, valid) -> None:
    unknown = sorted(str(k) for k in raw if k not in valid)
    if unknown:
        raise ValueError(f"{where}unknown key{'s' if len(unknown) > 1 else ''} "
                         f"{', '.join(unknown)}; valid: {', '.join(valid)}")


#: a key of every rule outside RULE_KEYS (checked by _write_phase; appended to the canonical
#: config only when true, so a configuration without it keeps its canonical form)
_EXTRA_KEYS = ("write_phase",)


def _check_keys(rule: str, raw: Mapping) -> None:
    """Refuses a key of another rule (naming the rules it belongs to) and an unknown key."""
    valid = RULE_KEYS[rule]
    for key in raw:
        if key in valid or key in _EXTRA_KEYS:
            continue
        owners = [r for r in RULES if key in RULE_KEYS[r]]
        if owners:
            raise ValueError(f"{key}: a key of rule {', '.join(owners)}, not of rule {rule}; "
                             f"valid: {', '.join(valid)}")
    _unknown("", {k: v for k, v in raw.items() if k not in _EXTRA_KEYS}, valid)


def _speed(key: str, value) -> float:
    value = _real(key, value, _SPEED_VALID)
    if not SPEED_RANGE[0] <= value <= SPEED_RANGE[1]:
        raise ValueError(f"{key}: {value!r}; {_SPEED_VALID}")
    return value


def _band(key: str, value) -> Tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{key}: {value!r}; {_BAND_VALID}")
    zt, zb = (_real(f"{key}[{i}]", v, _BAND_VALID) for i, v in enumerate(value))
    if not 0.0 <= zt <= zb:
        raise ValueError(f"{key}: [{zt!r}, {zb!r}]; {_BAND_VALID}")
    return zt, zb


def _ranged(key: str, value, lo: float, hi: float, valid: str) -> float:
    value = _real(key, value, valid)
    if not lo <= value <= hi:
        raise ValueError(f"{key}: {value!r}; {valid}")
    return value


def _positive(key: str, value) -> float:
    value = _real(key, value, _POSITIVE)
    if not value > 0.0:
        raise ValueError(f"{key}: {value!r}; {_POSITIVE}")
    return value


def _at_least_zero(key: str, value) -> float:
    valid = "valid: a finite number >= 0"
    value = _real(key, value, valid)
    if not value >= 0.0:
        raise ValueError(f"{key}: {value!r}; {valid}")
    return value


def _dt_switch(raw: Mapping) -> float:
    if raw.get("dt_switch") is None:
        return DEFAULT_DT_SWITCH
    valid = "valid: a finite number of seconds >= 1"
    value = _real("dt_switch", raw["dt_switch"], valid)
    if not value >= 1.0:
        raise ValueError(f"dt_switch: {value!r}; {valid}")
    return value


def _stream_name(key: str, value) -> str:
    valid = "valid: the name of an entry of data.aux_streams"
    if value is None:
        raise ValueError(f"{key} is required; {valid}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: {value!r}; {valid}")
    return value


_LIGHT_VALID = "valid: a mapping with source (solar, swr or par0) and its keys"


def _parse_light(raw) -> Dict[str, Any]:
    if raw is None:
        raise ValueError(f"light is required with rule isolume; {_LIGHT_VALID}")
    raw = _mapping("light", raw, _LIGHT_VALID)
    if "source" not in raw:
        raise ValueError("light.source is required with rule isolume; valid: "
                         + ", ".join(LIGHT_SOURCES))
    source = raw["source"]
    if not isinstance(source, str) or source not in LIGHT_SOURCES:
        raise ValueError(f"light.source: {source!r}; valid: {', '.join(LIGHT_SOURCES)}")
    _unknown("light: ", raw, _LIGHT_KEYS[source])
    if source == "solar":
        if raw.get("i_zen") is None:
            raise ValueError(f"light.i_zen is required; {_POSITIVE}")
        i_zen = _positive("light.i_zen", raw["i_zen"])
        i_s = DEFAULT_I_S
        if raw.get("i_s") is not None:
            valid = "valid: a finite number in [0, 1)"
            i_s = _real("light.i_s", raw["i_s"], valid)
            if not 0.0 <= i_s < 1.0:
                raise ValueError(f"light.i_s: {i_s!r}; {valid}")
        epsilon = None
        if raw.get("epsilon") is not None:
            epsilon = _positive("light.epsilon", raw["epsilon"])
        return {"source": source, "i_zen": i_zen, "i_s": i_s, "epsilon": epsilon}
    stream = _stream_name("light.stream", raw.get("stream"))
    units_valid = f"valid: {', '.join(LIGHT_UNITS)} (the units of i_pref and of the light)"
    units = raw.get("units")
    if units is None:
        raise ValueError(f"light.units is required with light.source {source}; {units_valid}")
    if not isinstance(units, str) or units not in LIGHT_UNITS:
        raise ValueError(f"light.units: {units!r}; {units_valid}")
    if source == "swr" and units != SWR_UNITS:
        raise ValueError(f"light.units: {units!r}: swr is in W m-2, so i_pref must be in "
                         "W m-2; there is no conversion")
    out: Dict[str, Any] = {"source": source, "stream": stream, "units": units}
    if source == "swr":
        f_par = DEFAULT_F_PAR
        if raw.get("f_par") is not None:
            f_par = _ranged("light.f_par", raw["f_par"], *F_PAR_RANGE,
                            "valid: a finite number in [0.4, 0.5]")
        out["f_par"] = f_par
    return out


def _parse_attenuation(raw) -> Dict[str, Any]:
    if raw is None:
        return {"kind": "constant", "k_c": DEFAULT_K_C}
    raw = _mapping("attenuation", raw, "valid: a mapping with kind (constant or chl) and its "
                   "keys")
    kind = raw.get("kind", "constant")
    if not isinstance(kind, str) or kind not in ATTENUATIONS:
        raise ValueError(f"attenuation.kind: {kind!r}; valid: {', '.join(ATTENUATIONS)}")
    _unknown("attenuation: ", raw, _ATTENUATION_KEYS[kind])
    if kind == "constant":
        k_c = DEFAULT_K_C
        if raw.get("k_c") is not None:
            k_c = _ranged("attenuation.k_c", raw["k_c"], *K_C_RANGE,
                          "valid: a finite number of 1/m in [0.02, 2]")
        return {"kind": "constant", "k_c": k_c}
    stream = _stream_name("attenuation.stream", raw.get("stream"))
    k_w = DEFAULT_K_W
    if raw.get("k_w") is not None:
        k_w = _real("attenuation.k_w", raw["k_w"], "valid: a finite number of 1/m > 0")
        if not k_w > 0.0:
            raise ValueError(f"attenuation.k_w: {k_w!r}; valid: a finite number of 1/m > 0")
    a_chl = DEFAULT_A_CHL
    if raw.get("a_chl") is not None:
        valid = "valid: a finite number of m2 per mg Chl >= 0"
        a_chl = _real("attenuation.a_chl", raw["a_chl"], valid)
        if not a_chl >= 0.0:
            raise ValueError(f"attenuation.a_chl: {a_chl!r}; {valid}")
    return {"kind": "chl", "stream": stream, "k_w": k_w, "a_chl": a_chl}


def _write_phase(rule: str, raw: Mapping) -> bool:
    """``write_phase`` (default false): true only with ``solar_switch``."""
    value = raw.get("write_phase")
    if value is None:
        return False
    if not _is_bool(value):
        raise ValueError(f"write_phase: {value!r}; valid: true or false")
    value = bool(value)
    if value and rule != "solar_switch":
        raise ValueError(f"write_phase: true is a diagnostic of rule solar_switch (its day/night "
                         f"test), not of rule {rule}; valid: write_phase: false, or rule: "
                         "solar_switch")
    return value


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class DielMigration:
    """Swimming towards a depth band chosen by a rule (the module docstring has the
    settings)."""
    name = "dvm"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, rule: str, w_down: float, w_up: float, params: Mapping[str, Any],
                 write_phase: bool = False) -> None:
        self.rule = rule
        self.w_down = float(w_down)
        self.w_up = float(w_up)
        #: the rule's own settings, as in the canonical config
        self.params = dict(params)
        #: the dvm_phase diagnostic (solar_switch only)
        self.write_phase = bool(write_phase)

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "DielMigration":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        rule = raw.get("rule", "solar_switch")
        if not isinstance(rule, str) or rule not in RULES:
            raise ValueError(f"rule: {rule!r}; valid: {', '.join(RULES)}")
        _check_keys(rule, raw)
        down, up = raw.get("w_down"), raw.get("w_up")
        if down is None and up is None:
            raise ValueError(f"w_down or w_up is required; {_SPEED_VALID}")
        w_down = _speed("w_down", down) if down is not None else None
        w_up = _speed("w_up", up) if up is not None else None
        w_down = w_up if w_down is None else w_down
        w_up = w_down if w_up is None else w_up
        params: Dict[str, Any] = {}
        if rule == "solar_switch":
            for key in ("day_band", "night_band"):
                if raw.get(key) is None:
                    raise ValueError(f"{key} is required with rule solar_switch; {_BAND_VALID}")
                params[key] = list(_band(key, raw[key]))
            params["h_c"] = (DEFAULT_H_C if raw.get("h_c") is None else _ranged(
                "h_c", raw["h_c"], *H_C_RANGE, "valid: a finite number of degrees in [-18, 10]"))
            params["dt_switch"] = _dt_switch(raw)
        elif rule == "isolume":
            if raw.get("i_pref") is None:
                raise ValueError(f"i_pref is required with rule isolume; {_POSITIVE}")
            params["i_pref"] = _positive("i_pref", raw["i_pref"])
            params["light"] = _parse_light(raw.get("light"))
            params["attenuation"] = _parse_attenuation(raw.get("attenuation"))
            params["deadband"] = (0.0 if raw.get("deadband") is None
                                  else _at_least_zero("deadband", raw["deadband"]))
            z_min = 0.0 if raw.get("z_min") is None else _at_least_zero("z_min", raw["z_min"])
            z_max = None
            if raw.get("z_max") is not None:
                z_max = _at_least_zero("z_max", raw["z_max"])
                if z_max < z_min:
                    raise ValueError(f"z_max: {z_max!r} is shallower than z_min {z_min!r}; "
                                     "valid: z_max >= z_min, or null (the local bed)")
            params["z_min"], params["z_max"] = z_min, z_max
            params["dt_switch"] = _dt_switch(raw)
        else:
            if raw.get("band") is None:
                raise ValueError(f"band is required with rule fixed_band; {_BAND_VALID}")
            params["band"] = list(_band("band", raw["band"]))
        return cls(rule, w_down, w_up, params, write_phase=_write_phase(rule, raw))

    def canonical_config(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"rule": self.rule, "w_down": self.w_down, "w_up": self.w_up}
        for key in RULE_KEYS[self.rule][3:]:
            value = self.params[key]
            out[key] = dict(value) if isinstance(value, dict) else (
                list(value) if isinstance(value, list) else value)
        if self.write_phase:
            out["write_phase"] = True
        return out

    # --- the settings ------------------------------------------------------------------------

    def _light(self) -> Optional[Mapping[str, Any]]:
        return self.params["light"] if self.rule == "isolume" else None

    def _attenuation(self) -> Optional[Mapping[str, Any]]:
        return self.params["attenuation"] if self.rule == "isolume" else None

    def _field_light(self) -> bool:
        """The light comes from a field (``swr`` or ``par0``)."""
        light = self._light()
        return light is not None and light["source"] in FIELD_SOURCES

    def _chl(self) -> bool:
        """The attenuation comes from chlorophyll."""
        att = self._attenuation()
        return att is not None and att["kind"] == "chl"

    def _solar_time(self) -> bool:
        """The rule reads the solar time (``solar_switch``; ``isolume`` with ``solar``)."""
        return self.rule == "solar_switch" or (self.rule == "isolume"
                                               and not self._field_light())

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        """``dvm_phase`` with ``write_phase: true``, else none."""
        if not self.write_phase:
            return ()
        return (PropertySpec("dvm_phase", "uint8", initial=0, to_write=True, restart=False,
                             flags=((0, "night"), (1, "day")),
                             long_name="diel phase at the step start"),)

    def required_fields(self):
        """The light field (``swr``: the role ``swr`` in W m-2; ``par0``: the top level of the
        role ``par`` in ``light.units``; each at most 3 h between records, a warning above
        1 h) and the chlorophyll field (the role ``chl`` in mg m-3), all ``passive_step``."""
        out = []
        light = self._light()
        if light is not None and light["source"] == "swr":
            out.append(FieldRequirement(light["stream"], LIGHT_ROLES["swr"], "passive_step",
                                        units=SWR_UNITS, max_interval_s=LIGHT_MAX_INTERVAL_S,
                                        warn_interval_s=LIGHT_WARN_INTERVAL_S))
        elif light is not None and light["source"] == "par0":
            out.append(FieldRequirement(light["stream"], LIGHT_ROLES["par0"], "passive_step",
                                        level="top", units=light["units"],
                                        max_interval_s=LIGHT_MAX_INTERVAL_S,
                                        warn_interval_s=LIGHT_WARN_INTERVAL_S))
        if self._chl():
            out.append(FieldRequirement(self.params["attenuation"]["stream"], CHL_ROLE,
                                        "passive_step", units=CHL_UNITS))
        return tuple(out)

    def resources(self) -> Resources:
        return Resources(writes=["velocity.vertical"])

    def backward_policy(self) -> BackwardPolicy:
        """REFUSE: a band attracts, so the swimming is not time-reversible."""
        return BackwardPolicy.REFUSE

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        """One ``vertical_velocity`` kernel of the rule (a rule reading the solar time reads
        the geographic position and the time argument ``n_j2000``; light and chlorophyll from
        a field are the inputs ``field.<role>``, ``field_ok.<role>``) and, with
        ``write_phase``, the ``update_state`` kernel :func:`dvm_phase_of`."""
        head = ("z_refl", "dt_sub", "z_top", "z_bot")
        geo = ("lon_geo", "lat_geo", "n_j2000")
        solar = self._solar_time()
        fields: Tuple[str, ...] = ()
        if self._field_light():
            role = LIGHT_ROLES[self.params["light"]["source"]]
            fields += (f"field.{role}", f"field_ok.{role}")
        if self._chl():
            fields += (f"field.{CHL_ROLE}", f"field_ok.{CHL_ROLE}")
        if self.rule == "isolume":
            fn = {(False, False): w_isolume, (False, True): w_isolume_solar_chl,
                  (True, False): w_isolume_field,
                  (True, True): w_isolume_field_chl}[(self._field_light(), self._chl())]
        else:
            fn = {"solar_switch": w_solar_switch, "fixed_band": w_fixed_band}[self.rule]
        names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        fixed = head + (geo if solar else ()) + fields
        inputs = fixed + tuple(f"const.{p}" for p in names[len(fixed):])
        out = [KernelSpec("vertical_velocity", fn, inputs, ("dw",), needs_geo_pos=solar)]
        if self.write_phase:
            out.append(KernelSpec("update_state", dvm_phase_of,
                                  ("lon_geo", "lat_geo", "n_j2000", "const.sin_h_c"),
                                  ("dvm_phase",), needs_geo_pos=True, statuses=("ALIVE",)))
        return tuple(out)

    def kernels_under_ice(self):
        """:meth:`kernels` of a run with particles below ice shelves: those that read the solar
        time read ``under_ice`` after it."""
        out = []
        for k in self.kernels():
            if k.function in _UNDER_ICE:
                at = k.inputs.index("n_j2000") + 1
                k = dataclasses.replace(k, function=_UNDER_ICE[k.function], inputs=(
                    *k.inputs[:at], "under_ice", *k.inputs[at:]))
            out.append(k)
        return tuple(out)

    # --- before the run --------------------------------------------------------------------------

    def _constants(self) -> Dict[str, float]:
        """The run constants the rule's kernel reads."""
        out = {"w_down": self.w_down, "w_up": self.w_up}
        p = self.params
        if self.rule == "solar_switch":
            out.update(day_t=p["day_band"][0], day_b=p["day_band"][1],
                       night_t=p["night_band"][0], night_b=p["night_band"][1],
                       sin_h_c=math.sin(p["h_c"] * D2R))
        elif self.rule == "isolume":
            light, att = p["light"], p["attenuation"]
            out.update(i_pref=p["i_pref"])
            if light["source"] == "solar":
                out.update(i_zen=light["i_zen"], i_s=light["i_s"],
                           eps=light["epsilon"] or 0.0)
            else:
                out.update(f_light=light["f_par"] if light["source"] == "swr" else 1.0)
            if att["kind"] == "chl":
                out.update(k_w=att["k_w"], a_chl=att["a_chl"])
            else:
                out.update(k_c=att["k_c"])
            out.update(deadband=p["deadband"], z_min=p["z_min"],
                       z_max=sys.float_info.max if p["z_max"] is None else p["z_max"])
        else:
            out.update(band_t=p["band"][0], band_b=p["band"][1])
        return {k: float(v) for k, v in out.items()}

    def _calendar_code(self, calendar: Optional[str]) -> int:
        """The code of the calendar's mapping; refuses (naming the rule) an axis without a
        calendar epoch and a calendar without a mapping."""
        if calendar is None:
            raise ValueError(f"rule {self.rule}: the solar time needs a time axis with a "
                             "calendar epoch (units 'seconds since <date>'); valid: such a time "
                             "axis, or rule: fixed_band")
        mapping = CALENDAR_MAPPINGS.get(str(calendar).lower())
        if mapping is None:
            raise ValueError(f"rule {self.rule}: time axis calendar {calendar!r} has no mapping "
                             f"to the solar time; valid: a time axis in "
                             f"{', '.join(CALENDAR_MAPPINGS)}, or rule: fixed_band")
        return _MAPPING_CODES[mapping]

    def _stream_info(self, context, stream: str, role: str, key: str):
        """The resolved stream role (``context.stream_field``); refuses a run that resolved
        none (the stream is resolved before the modules' preflight)."""
        info = context.stream_field(stream, role)
        if info is None:
            raise ValueError(f"{key} {stream!r}: the run resolved no role {role!r} of "
                             f"data.aux_streams.{stream} before the preflight; valid: a run "
                             "that resolves its auxiliary streams (run_tracking, kelp run, "
                             "kelp info)")
        return info

    def preflight(self, context) -> Preflight:
        """The checks before any output, the sub-step guards, the run constants and, with
        fields, the ``kelp info`` line and the source names of the fields."""
        if float(context.time_dir) < 0.0:
            raise ValueError("backward tracking: a band attracts, so the swimming is not "
                             "time-reversible; valid: mode.time_dir: 1")
        constants: Dict[str, float] = self._constants()
        if self._solar_time():
            constants["calendar_mapping"] = float(self._calendar_code(context.calendar))
        z_levels = context.z_levels
        z_top = (float(z_levels[0]) if z_levels is not None and np.asarray(z_levels).size
                 else 0.0)
        depth = np.asarray(context.depth, dtype=np.float64)
        dz = float(context.dz_min(z_top, float(depth.max()) if depth.size else z_top))
        w_max = max(self.w_down, self.w_up)
        substep, outer = [], []
        if math.isfinite(dz):
            bound = LAYER_FRACTION * dz / w_max
            detail = (f"{LAYER_FRACTION:g}·Δz_min / max(w_down, w_up) = {LAYER_FRACTION:g}·"
                      f"{dz:g} m / {w_max:g} m/s")
            substep.append(SubstepGuard("layer crossing", bound, "set", detail))
            outer.append(OuterGuard("layer crossing per step", bound,
                                    f"{detail}; {START_DEPTH_TEXT}"))
        if self._solar_time():
            dt_switch = float(self.params["dt_switch"])
            substep.append(SubstepGuard("switch timing", dt_switch, "set",
                                        f"dt_switch = {dt_switch:g} s"))
        elif self._field_light():
            # the field light is held over the outer step: sub-steps do not refine it
            dt_switch = float(self.params["dt_switch"])
            outer.append(OuterGuard("switch timing", dt_switch,
                                    f"dt_switch = {dt_switch:g} s; the light field is held "
                                    "over the step"))
        parts, metadata, notes = [], {}, self._solar_light_notes()
        if self._field_light():
            light = self.params["light"]
            role = LIGHT_ROLES[light["source"]]
            info = self._stream_info(context, light["stream"], role, "light.stream")
            names = " + ".join(info.source_names)
            parts.append(f"light {light['source']} from stream {light['stream']} ({names}, "
                         f"{light['units']})")
            metadata["light_variable"] = names
            metadata["light_units"] = str(light["units"])
        if self._chl():
            stream = self.params["attenuation"]["stream"]
            info = self._stream_info(context, stream, CHL_ROLE, "attenuation.stream")
            names = " + ".join(info.source_names)
            parts.append(f"attenuation chl from stream {stream} ({names}, {CHL_UNITS})")
            metadata["chl_variable"] = names
            if not info.has_depth:
                notes.append("chl: 2-D field, used at every depth")
        if parts:
            notes.insert(0, "; ".join(parts))
        return Preflight(n_sub=1, substep_guards=tuple(substep), outer_guards=tuple(outer),
                         constants=constants, notes=tuple(notes), metadata=metadata)

    def _solar_light_notes(self) -> list:
        """The log lines of the clear-sky light: its settings and, with a constant attenuation,
        the depth of the isolume by day, at the horizon and at night."""
        light, att = self._light(), self._attenuation()
        if light is None or self._field_light():
            return []
        eps = light["epsilon"]
        form = (f"falling by a factor e per {TWILIGHT_S:g} of sin h in the twilight"
                if eps is None else f"smoothed at the horizon with epsilon {eps:g}")
        out = [f"light solar: i_zen {light['i_zen']:g}, night fraction i_s {light['i_s']:g}, {form}"]
        if att["kind"] == "constant":
            p = self.params
            top, bed = p["z_min"], math.inf if p["z_max"] is None else p["z_max"]

            def depth(h):
                i0 = light["i_zen"] * solar_tau(math.sin(h * D2R), light["i_s"], eps or 0.0)
                return isolume_band(i0, p["i_pref"], att["k_c"], 0.0, top, bed, 0.0, bed)[0]
            out.append(f"isolume of i_pref {p['i_pref']:g}: {depth(45.0):.0f} m deep with the sun "
                       f"45 degrees high, {depth(0.0):.0f} m at the horizon, {depth(-6.0):.0f} m "
                       f"at -6, {depth(-12.0):.0f} m at -12 and {depth(-18.0):.0f} m at -18 "
                       "degrees")
        return out

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the rule, the run's sub-steps and, with the solar time, the
        calendar mapping of the time argument; ``h_c`` (``solar_switch``) or the light
        source and the attenuation (``isolume``); with light or chlorophyll from a field their
        streams, source variables and settings, with ``write_phase`` ``dvm_phase_written``;
        the same in every shard, leg and realization."""
        out: Dict[str, Any] = {"dvm_rule": self.rule, "dvm_n_sub": int(run.n_sub)}
        if self.rule == "solar_switch":
            out["dvm_h_c_deg"] = float(self.params["h_c"])
        if self.rule == "isolume":
            out["dvm_light_source"] = str(self.params["light"]["source"])
            out["dvm_attenuation"] = str(self.params["attenuation"]["kind"])
        if self._solar_time():
            code = int(preflight.constants["calendar_mapping"])
            out["dvm_calendar_mapping"] = next(m for m, c in _MAPPING_CODES.items() if c == code)
        meta = preflight.metadata
        if self._field_light():
            light = self.params["light"]
            out["dvm_light_stream"] = str(light["stream"])
            out["dvm_light_variable"] = str(meta["light_variable"])
            out["dvm_light_units"] = str(meta["light_units"])
            if light["source"] == "swr":
                out["dvm_f_par"] = float(light["f_par"])
        if self._chl():
            att = self.params["attenuation"]
            out["dvm_chl_stream"] = str(att["stream"])
            out["dvm_chl_variable"] = str(meta["chl_variable"])
            out["dvm_k_w"] = float(att["k_w"])
            out["dvm_a_chl"] = float(att["a_chl"])
        if self.write_phase:
            out["dvm_phase_written"] = 1
        return out
