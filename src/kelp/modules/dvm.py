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
  ``[z_min, z_max]`` and then to the column (Richards et al. 1996, Eqs. 8-10,
  with ``sin h`` in place of their clock argument);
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
    # i_pref: 5.0e-3              # in the irradiance unit of i_zen
    # light: {source: solar, i_zen: 1.0, i_s: 1.0e-6, epsilon: 1.0e-3}   # source required
    # attenuation: {kind: constant, k_c: 0.04}
    # deadband: 0.0               # m
    # z_min: 0.0
    # z_max: null                 # null = the local bed
    dt_switch: 600.0              # s, the largest dt_sub for switch timing

Valid ranges: ``w_down``, ``w_up`` in ``[1e-5, 0.3]`` m/s; each band ``0 <=
z_t <= z_b`` (the two bands are not compared); ``h_c`` in ``[-18, 10]``
degrees (0 the geometric horizon, -6 and -12 the starts of nautical and
astronomical twilight); ``i_pref > 0``, ``i_zen > 0``, ``i_s`` in ``[0,
1)``, ``epsilon > 0``; ``k_c`` in ``[0.02, 2]`` 1/m; ``deadband >= 0``;
``0 <= z_min <= z_max``; ``dt_switch >= 1`` s (``solar_switch`` and
``isolume`` only).  ``light.source: swr | par0`` and ``attenuation.kind:
chl`` are not in this version.

Before any output the module checks the run (its ``preflight``): the solar
rules need a time axis with a calendar epoch in a calendar of
:data:`CALENDAR_MAPPINGS`; the sub-steps of the column step are set by
``dt_sub <= 0.5·Δz_min / max(w_down, w_up)`` (``Δz_min`` the thinnest full
wet layer of the whole column, so every shard gets the same number) and, for
the solar rules, ``dt_sub <= dt_switch``; a warning names an outer step with
``max(w_down, w_up)·|dt| > 0.5·Δz_min``.  The module has no property, no
random stream and no state.  The kernels are pure scalar functions of
:mod:`kelp.api.ops` (:data:`KERNEL_FUNCTIONS`).

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
import sys
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import BackwardPolicy, KernelSpec, OuterGuard, Preflight, Resources, SubstepGuard

__all__ = ["CALENDAR_MAPPINGS", "D2R", "DielMigration", "GAMMA", "KERNEL_FUNCTIONS",
           "MODULE_ID", "TWO_PI", "band_velocity", "isolume_band", "richards_tau",
           "sin_solar_elevation", "w_fixed_band", "w_isolume", "w_solar_switch"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["dvm"]); the module draws nothing
MODULE_ID = 33

PI = 3.141592653589793
#: degrees to radians
D2R = PI / 180.0
TWO_PI = 2.0 * PI
#: 1 - 2·eps of float64: the rounded step stops short of a band edge
GAMMA = 1.0 - 2.0 ** -51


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
    light ``i_zen·tau(sin h)`` attenuated by ``k_c`` equals ``i_pref``."""
    s = sin_solar_elevation(n_j2000, lon_geo, lat_geo)
    i0 = i_zen * richards_tau(s, i_s, eps)
    zt, zb = isolume_band(i0, i_pref, k_c, deadband, z_min, z_max, z_top, z_bot)
    return band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub)


def w_fixed_band(z_refl, dt_sub, z_top, z_bot, w_down, w_up, band_t, band_b):
    """The term of ``fixed_band``: towards the band clipped to the column."""
    zt = ops.clip(band_t, z_top, z_bot)
    zb = ops.clip(band_b, z_top, z_bot)
    return band_velocity(z_refl, zt, zb, w_down, w_up, dt_sub)


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (w_solar_switch, w_isolume, w_fixed_band)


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
#: the solar rules: they read the time argument and the geographic position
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
DEFAULT_EPSILON = 1.0e-3
DEFAULT_K_C = 0.04
#: the fraction of the thinnest layer a particle may swim in one sub-step
LAYER_FRACTION = 0.5
LIGHT_SOURCES = ("solar",)
#: the light sources and attenuations of a later version (refused with their own message)
_LATER_SOURCES = ("swr", "par0")
_LATER_ATTENUATIONS = ("chl",)
_LIGHT_KEYS = ("source", "i_zen", "i_s", "epsilon")
_ATTENUATION_KEYS = ("kind", "k_c")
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


def _check_keys(rule: str, raw: Mapping) -> None:
    """Refuses a key of another rule (naming the rules it belongs to) and an unknown key."""
    valid = RULE_KEYS[rule]
    for key in raw:
        if key in valid:
            continue
        owners = [r for r in RULES if key in RULE_KEYS[r]]
        if owners:
            raise ValueError(f"{key}: a key of rule {', '.join(owners)}, not of rule {rule}; "
                             f"valid: {', '.join(valid)}")
    _unknown("", raw, valid)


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


def _parse_light(raw) -> Dict[str, Any]:
    if raw is None:
        raise ValueError("light is required with rule isolume; valid: a mapping with source "
                         "(solar) and i_zen")
    raw = _mapping("light", raw, "valid: a mapping with source (solar) and i_zen")
    if "source" not in raw:
        raise ValueError("light.source is required with rule isolume; valid: "
                         + ", ".join(LIGHT_SOURCES))
    source = raw["source"]
    if isinstance(source, str) and source in _LATER_SOURCES:
        # before the key check: a later source comes with keys of its own
        raise ValueError(f"light.source {source!r}: not in this version; use light.source: solar")
    _unknown("light: ", raw, _LIGHT_KEYS)
    if not isinstance(source, str) or source not in LIGHT_SOURCES:
        raise ValueError(f"light.source: {source!r}; valid: {', '.join(LIGHT_SOURCES)}")
    if raw.get("i_zen") is None:
        raise ValueError(f"light.i_zen is required; {_POSITIVE}")
    i_zen = _positive("light.i_zen", raw["i_zen"])
    i_s = DEFAULT_I_S
    if raw.get("i_s") is not None:
        valid = "valid: a finite number in [0, 1)"
        i_s = _real("light.i_s", raw["i_s"], valid)
        if not 0.0 <= i_s < 1.0:
            raise ValueError(f"light.i_s: {i_s!r}; {valid}")
    epsilon = DEFAULT_EPSILON
    if raw.get("epsilon") is not None:
        epsilon = _positive("light.epsilon", raw["epsilon"])
    return {"source": source, "i_zen": i_zen, "i_s": i_s, "epsilon": epsilon}


def _parse_attenuation(raw) -> Dict[str, Any]:
    if raw is None:
        return {"kind": "constant", "k_c": DEFAULT_K_C}
    raw = _mapping("attenuation", raw, "valid: a mapping with kind (constant) and k_c")
    kind = raw.get("kind", "constant")
    if isinstance(kind, str) and kind in _LATER_ATTENUATIONS:
        raise ValueError(f"attenuation.kind {kind!r}: not in this version; use attenuation.kind: "
                         "constant")
    _unknown("attenuation: ", raw, _ATTENUATION_KEYS)
    if kind != "constant":
        raise ValueError(f"attenuation.kind: {kind!r}; valid: constant")
    k_c = DEFAULT_K_C
    if raw.get("k_c") is not None:
        k_c = _ranged("attenuation.k_c", raw["k_c"], *K_C_RANGE,
                      "valid: a finite number of 1/m in [0.02, 2]")
    return {"kind": "constant", "k_c": k_c}


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class DielMigration:
    """Swimming towards a depth band chosen by a rule (the module docstring has the
    settings)."""
    name = "dvm"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, rule: str, w_down: float, w_up: float, params: Mapping[str, Any]) -> None:
        self.rule = rule
        self.w_down = float(w_down)
        self.w_up = float(w_up)
        #: the rule's own settings, as in the canonical config
        self.params = dict(params)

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
        return cls(rule, w_down, w_up, params)

    def canonical_config(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"rule": self.rule, "w_down": self.w_down, "w_up": self.w_up}
        for key in RULE_KEYS[self.rule][3:]:
            value = self.params[key]
            out[key] = dict(value) if isinstance(value, dict) else (
                list(value) if isinstance(value, list) else value)
        return out

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        return ()

    def required_fields(self):
        return ()

    def resources(self) -> Resources:
        return Resources(writes=["velocity.vertical"])

    def backward_policy(self) -> BackwardPolicy:
        """REFUSE: a band attracts, so the swimming is not time-reversible."""
        return BackwardPolicy.REFUSE

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        """One ``vertical_velocity`` kernel of the rule; the solar rules read the geographic
        position and the time argument ``n_j2000``."""
        head = ("z_refl", "dt_sub", "z_top", "z_bot")
        geo = ("lon_geo", "lat_geo", "n_j2000")
        fn = {"solar_switch": w_solar_switch, "isolume": w_isolume,
              "fixed_band": w_fixed_band}[self.rule]
        names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        solar = self.rule in SOLAR_RULES
        fixed = head + geo if solar else head
        inputs = fixed + tuple(f"const.{p}" for p in names[len(fixed):])
        return (KernelSpec("vertical_velocity", fn, inputs, ("dw",), needs_geo_pos=solar),)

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
            out.update(i_pref=p["i_pref"], i_zen=p["light"]["i_zen"], i_s=p["light"]["i_s"],
                       eps=p["light"]["epsilon"], k_c=p["attenuation"]["k_c"],
                       deadband=p["deadband"], z_min=p["z_min"],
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

    def preflight(self, context) -> Preflight:
        """The checks before any output, the sub-step guards and the run constants."""
        if float(context.time_dir) < 0.0:
            raise ValueError("backward tracking: a band attracts, so the swimming is not "
                             "time-reversible; valid: mode.time_dir: 1")
        constants: Dict[str, float] = self._constants()
        if self.rule in SOLAR_RULES:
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
            outer.append(OuterGuard("layer crossing per step", bound, detail))
        if self.rule in SOLAR_RULES:
            dt_switch = float(self.params["dt_switch"])
            substep.append(SubstepGuard("switch timing", dt_switch, "set",
                                        f"dt_switch = {dt_switch:g} s"))
        return Preflight(n_sub=1, substep_guards=tuple(substep), outer_guards=tuple(outer),
                         constants=constants)

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the rule, the run's sub-steps and, for the solar rules, the
        calendar mapping of the time argument and ``h_c`` (``solar_switch``) or the light
        source and the attenuation (``isolume``); the same in every shard, leg and
        realization."""
        out: Dict[str, Any] = {"dvm_rule": self.rule, "dvm_n_sub": int(run.n_sub)}
        if self.rule == "solar_switch":
            out["dvm_h_c_deg"] = float(self.params["h_c"])
        if self.rule == "isolume":
            out["dvm_light_source"] = str(self.params["light"]["source"])
            out["dvm_attenuation"] = str(self.params["attenuation"]["kind"])
        if self.rule in SOLAR_RULES:
            code = int(preflight.constants["calendar_mapping"])
            out["dvm_calendar_mapping"] = next(m for m, c in _MAPPING_CODES.items() if c == code)
        return out
