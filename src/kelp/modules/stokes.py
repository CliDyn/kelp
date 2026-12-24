"""Stokes drift: the wave-induced drift that an Eulerian-mean ocean velocity does not contain.

The module adds, at every integrator stage, the horizontal Stokes drift of
the waves to the ocean velocity through the ``velocity_add`` hook, from an
auxiliary stream (``data.aux_streams``):

- ``source: waves`` (the default): the surface Stokes vector ``u_s0`` of a
  wave product (the roles ``ust0``, ``vst0``), and in 3-D runs its decay with
  depth ``d`` below the sea surface, ``Δu_s = time_dir · u_s0 · F(d)``, with
  one of three profiles of the same transport

      V_s = c_V · (2π / T) · H_s² / 16                      [m² s⁻¹]

  (Breivik et al. 2014, Eq. 35, with the reduction factor ``c_V = 0.86`` of
  their Sect. 7; ``H_s`` the significant wave height, role ``hs``, ``T`` the
  mean period from the first spectral moment, role ``tm01``, or the role
  named by ``period_kind``).  The papers write the vertical coordinate
  ``z <= 0`` upward; here ``d = -z >= 0`` is the depth in m:

  * ``phillips`` (default): ``F = exp(-x) - β·sqrt(π·x)·erfc(sqrt(x))``,
    ``x = 2·k·d``, ``k = |u_s0|·(1 - 2β/3) / (2·V_s)``, ``β = 1`` (Breivik et
    al. 2016, Eqs. 19, 22-23 and Sect. 5); ``x`` is capped at 700, where
    ``F`` is about 7·10⁻³⁰⁸, and ``F`` is clipped at 0 from below;
  * ``exponential``: ``F = exp(-2·k_e·d) / (1 + 8·k_e·d)``, ``k_e =
    C_E·|u_s0| / V_s``, ``C_E = e^{1/4}·E1(1/4) / 8`` (Breivik et al. 2014,
    Eqs. 16, 18-19);
  * ``monochromatic``: ``F = exp(-2·k_m·d)``, ``k_m = |u_s0| / (2·V_s)``
    (Breivik et al. 2014, Eqs. 7-8).

  Each ``k`` makes ``∫₀^∞ F dd = V_s / |u_s0|``, so the three profiles carry
  the same transport.  In a 2-D run ``d = 0`` and every profile gives ``F =
  1``: the run reads the Stokes vector alone (no wave height, no period).
- ``source: wind_fraction`` (2-D runs only): ``Δu_s = time_dir · c_s · U10``
  along the 10-m wind (roles ``u10``, ``v10``), a rough estimate for waves in
  equilibrium with the local wind (Durgadoo et al. 2021, p. 11; Sutherland et
  al. 2024, p. 238).

Configuration (``modules.stokes``)::

    source: waves                 # waves | wind_fraction
    stream: waves                 # required: a data.aux_streams entry
    profile: phillips             # phillips | exponential | monochromatic (waves)
    transport_factor: 0.86        # c_V in (0, 1] (waves)
    period_kind: tm01             # tm01 | tm02 | tp: the period role (waves)
    on_missing: zero              # zero | fail (waves)
    # wind_fraction: 0.015        # c_s in (0, 0.03], required with wind_fraction
    max_forcing_interval_h: 6     # the largest interval between two records, h

``period_kind: tm02`` or ``tp`` is recorded, never converted: the transport
formula is written for the first-moment period.

Missing data.  A wave product masks the Stokes vector where its wave model
has no open water: the land, and some products the sea ice (ECWAM, for
example, masks its output under ice above a concentration threshold,
``CITHRSH`` in ``outsetwmask.F90``; the threshold is the product's).  A
missing surface sample gives no Stokes drift (``+0.0``); with ``on_missing:
zero`` the particle goes on and the step is counted in the trajectory-scope
``int32`` property ``stokes_missing_steps`` (from the step-start sample, for
the ``ALIVE`` and ``SURFACED`` particles, the ones Stokes drift moves, but
not for a particle that starts the step frozen in, ``SURFACED`` /
``FROZEN_IN``: it moves with the ice); with
``on_missing: fail`` the particle fails.  A calm sea (``u_s0 = 0``) gives no
drift and no failure, also with a missing height or period.  A finite
``u_s0 ≠ 0`` without a valid transport (a missing ``H_s`` or ``T``, ``H_s``
outside [0, 100] m, ``T`` below 0.1 s, or ``V_s = 0``) fails the particle;
its drift is ``u_s0`` at ``d = 0`` and 0 below (the limit ``k → ∞``).  The
bounds [0, 100] m and 0.1 s are chosen bounds against unphysical values, not
taken from a source.

The kernels are pure scalar functions of :mod:`kelp.api.ops`
(:data:`KERNEL_FUNCTIONS`); each returns ``du = time_dir · (its physical
drift)``.  This module imports only :mod:`kelp.api`, NumPy and the standard
library.
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources)

__all__ = ["CAVEAT_WAVES", "CAVEAT_WIND_FRACTION", "KERNEL_FUNCTIONS", "MODULE_ID", "Stokes",
           "count_missing", "stokes_exponential_fail", "stokes_exponential_zero",
           "stokes_monochromatic_fail", "stokes_monochromatic_zero", "stokes_phillips_fail",
           "stokes_phillips_zero", "stokes_surface_fail", "stokes_surface_zero",
           "stokes_wind_fraction"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["stokes"])
MODULE_ID = 36

# the status and the reason of a particle frozen in (kelp.api.ParticleStatus, StatusReason)
SURFACED = 6
FROZEN_IN = 11

PI = 3.141592653589793
#: β of the Phillips profile (Breivik et al. 2016, Sect. 5)
PHILLIPS_BETA = 1.0
#: the cap of x = 2·k·d in the Phillips profile (F(700) is about 7.0e-308, still a normal float)
PHILLIPS_X_CAP = 700.0
#: C_E = e^{1/4}·E1(1/4) / 8 (Breivik et al. 2014, Eq. 19), E1 the exponential integral
C_E = 0.16761068060392414
#: the largest significant wave height taken as valid, m (a chosen bound)
HS_MAX_M = 100.0
#: the shortest wave period taken as valid, s (a chosen bound)
PERIOD_MIN_S = 0.1


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def _phillips(s0, vs, d):
    """``F(d)`` of the Phillips profile, ``β = 1`` (Breivik et al. 2016, Eqs. 19, 22-23):
    ``F = exp(-x) - β·sqrt(π·x)·erfc(sqrt(x))``, ``x = min(2·k·d, 700)``,
    ``k = s0·(1 - 2β/3) / (2·vs)``; ``F >= 0``."""
    k = s0 * (1.0 - 2.0 * PHILLIPS_BETA / 3.0) / (2.0 * vs)
    x = ops.minimum(2.0 * k * d, PHILLIPS_X_CAP)
    return ops.maximum(ops.exp(-x) - PHILLIPS_BETA * ops.sqrt(PI * x) * ops.erfc(ops.sqrt(x)), 0.0)


def _exponential(s0, vs, d):
    """``F(d)`` of the exponential-integral profile (Breivik et al. 2014, Eqs. 16, 18-19):
    ``F = exp(-2·k_e·d) / (1 + 8·k_e·d)``, ``k_e = C_E·s0 / vs``."""
    k = C_E * s0 / vs
    return ops.exp(-2.0 * k * d) / (1.0 + 8.0 * k * d)


def _monochromatic(s0, vs, d):
    """``F(d)`` of the monochromatic profile (Breivik et al. 2014, Eqs. 7-8):
    ``F = exp(-2·k_m·d)``, ``k_m = s0 / (2·vs)``."""
    k = s0 / (2.0 * vs)
    return ops.exp(-2.0 * k * d)


def _depth(z, status):
    """The depth below the sea surface, m: ``max(z, 0)``, and 0 for a ``SURFACED`` particle."""
    return ops.select(status == 6, 0.0, ops.maximum(z, 0.0))   # 6 = SURFACED


def _transport(hs, hs_ok, period, period_ok, c_v):
    """``V_s = c_V·(2π/T)·H_s²/16`` (Breivik et al. 2014, Eq. 35, the factor ``c_V`` of their
    Sect. 7), m² s⁻¹; 0 where ``H_s`` or ``T`` is missing, ``H_s`` outside [0, 100] m or ``T``
    below 0.1 s (chosen bounds)."""
    ok_t = ((hs_ok != 0) & (period_ok != 0) & (period >= PERIOD_MIN_S) & (hs >= 0.0)
            & (hs <= HS_MAX_M))
    h = ops.select(ok_t, hs, 0.0)
    return ops.select(ok_t, c_v * (2.0 * PI / ops.select(ok_t, period, 1.0)) * h * h / 16.0, 0.0)


def _stokes_profile_term(time_dir, u0, v0, ust0_ok, vst0_ok, s0, ok_v, f):
    """``(du, dv, ok_s, bad)`` of a profile kernel: ``du = time_dir·F·u0`` (``dv`` likewise),
    ``+0.0`` where the surface sample is missing (``ok_s`` false: either component flag 0);
    ``bad``: a present, non-zero ``u_s0`` without a valid transport."""
    ok_s = (ust0_ok != 0) & (vst0_ok != 0)
    du = ops.select(ok_s, time_dir * f * u0, 0.0)
    dv = ops.select(ok_s, time_dir * f * v0, 0.0)
    return (du, dv, ok_s, ok_s & (s0 > 0.0) & (ok_v == 0))


def _speed_and_validity(u0, v0, hs, hs_ok, period, period_ok, c_v):
    """``(|u_s0|, V_s, ok_v)``, ``ok_v``: ``|u_s0| > 0`` and ``V_s > 0``."""
    s0 = ops.sqrt(u0 * u0 + v0 * v0)
    vs = _transport(hs, hs_ok, period, period_ok, c_v)
    return (s0, vs, (s0 > 0.0) & (vs > 0.0))


def stokes_phillips_zero(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok, period,
                         period_ok, c_v):
    """The 3-D Stokes drift with the Phillips profile; a missing surface sample gives ``+0.0``
    and no failure (``on_missing: zero``); ``fail = 1`` where ``u_s0 ≠ 0`` has no valid
    transport."""
    sv = _speed_and_validity(ust0, vst0, hs, hs_ok, period, period_ok, c_v)
    ok_v = sv[2]
    d = _depth(z, status)
    f = ops.select(ok_v, _phillips(ops.select(ok_v, sv[0], 1.0), ops.select(ok_v, sv[1], 1.0), d),
                   ops.select(d <= 0.0, 1.0, 0.0))
    term = _stokes_profile_term(time_dir, ust0, vst0, ust0_ok, vst0_ok, sv[0], ok_v, f)
    return (term[0], term[1], ops.select(term[3], 1, 0))


def stokes_phillips_fail(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok, period,
                         period_ok, c_v):
    """:func:`stokes_phillips_zero` with ``on_missing: fail``: a missing surface sample fails."""
    sv = _speed_and_validity(ust0, vst0, hs, hs_ok, period, period_ok, c_v)
    ok_v = sv[2]
    d = _depth(z, status)
    f = ops.select(ok_v, _phillips(ops.select(ok_v, sv[0], 1.0), ops.select(ok_v, sv[1], 1.0), d),
                   ops.select(d <= 0.0, 1.0, 0.0))
    term = _stokes_profile_term(time_dir, ust0, vst0, ust0_ok, vst0_ok, sv[0], ok_v, f)
    return (term[0], term[1], ops.select(term[3] | (term[2] == 0), 1, 0))


def stokes_exponential_zero(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok,
                            period, period_ok, c_v):
    """The 3-D Stokes drift with the exponential-integral profile (``on_missing: zero``)."""
    sv = _speed_and_validity(ust0, vst0, hs, hs_ok, period, period_ok, c_v)
    ok_v = sv[2]
    d = _depth(z, status)
    f = ops.select(ok_v, _exponential(ops.select(ok_v, sv[0], 1.0), ops.select(ok_v, sv[1], 1.0),
                                      d),
                   ops.select(d <= 0.0, 1.0, 0.0))
    term = _stokes_profile_term(time_dir, ust0, vst0, ust0_ok, vst0_ok, sv[0], ok_v, f)
    return (term[0], term[1], ops.select(term[3], 1, 0))


def stokes_exponential_fail(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok,
                            period, period_ok, c_v):
    """The 3-D Stokes drift with the exponential-integral profile (``on_missing: fail``)."""
    sv = _speed_and_validity(ust0, vst0, hs, hs_ok, period, period_ok, c_v)
    ok_v = sv[2]
    d = _depth(z, status)
    f = ops.select(ok_v, _exponential(ops.select(ok_v, sv[0], 1.0), ops.select(ok_v, sv[1], 1.0),
                                      d),
                   ops.select(d <= 0.0, 1.0, 0.0))
    term = _stokes_profile_term(time_dir, ust0, vst0, ust0_ok, vst0_ok, sv[0], ok_v, f)
    return (term[0], term[1], ops.select(term[3] | (term[2] == 0), 1, 0))


def stokes_monochromatic_zero(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok,
                              period, period_ok, c_v):
    """The 3-D Stokes drift with the monochromatic profile (``on_missing: zero``)."""
    sv = _speed_and_validity(ust0, vst0, hs, hs_ok, period, period_ok, c_v)
    ok_v = sv[2]
    d = _depth(z, status)
    f = ops.select(ok_v, _monochromatic(ops.select(ok_v, sv[0], 1.0),
                                        ops.select(ok_v, sv[1], 1.0), d),
                   ops.select(d <= 0.0, 1.0, 0.0))
    term = _stokes_profile_term(time_dir, ust0, vst0, ust0_ok, vst0_ok, sv[0], ok_v, f)
    return (term[0], term[1], ops.select(term[3], 1, 0))


def stokes_monochromatic_fail(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok,
                              period, period_ok, c_v):
    """The 3-D Stokes drift with the monochromatic profile (``on_missing: fail``)."""
    sv = _speed_and_validity(ust0, vst0, hs, hs_ok, period, period_ok, c_v)
    ok_v = sv[2]
    d = _depth(z, status)
    f = ops.select(ok_v, _monochromatic(ops.select(ok_v, sv[0], 1.0),
                                        ops.select(ok_v, sv[1], 1.0), d),
                   ops.select(d <= 0.0, 1.0, 0.0))
    term = _stokes_profile_term(time_dir, ust0, vst0, ust0_ok, vst0_ok, sv[0], ok_v, f)
    return (term[0], term[1], ops.select(term[3] | (term[2] == 0), 1, 0))


def stokes_surface_zero(time_dir, ust0, vst0, ust0_ok, vst0_ok):
    """The 2-D Stokes drift (``d = 0``, ``F = 1``): ``du = time_dir·u_s0``; ``+0.0`` and no
    failure where the sample is missing (``on_missing: zero``)."""
    ok_s = (ust0_ok != 0) & (vst0_ok != 0)
    return (ops.select(ok_s, time_dir * ust0, 0.0), ops.select(ok_s, time_dir * vst0, 0.0), 0)


def stokes_surface_fail(time_dir, ust0, vst0, ust0_ok, vst0_ok):
    """The 2-D Stokes drift; a missing sample gives ``+0.0`` and fails (``on_missing: fail``)."""
    ok_s = (ust0_ok != 0) & (vst0_ok != 0)
    return (ops.select(ok_s, time_dir * ust0, 0.0), ops.select(ok_s, time_dir * vst0, 0.0),
            ops.select(ok_s, 0, 1))


def stokes_wind_fraction(time_dir, u10, v10, u10_ok, v10_ok, c_s):
    """The surface Stokes drift as a fraction of the 10-m wind (Durgadoo et al. 2021, p. 11;
    Sutherland et al. 2024, p. 238): ``du = time_dir·c_s·u10``; a missing wind fails."""
    ok = (u10_ok != 0) & (v10_ok != 0)
    return (time_dir * c_s * u10, time_dir * c_s * v10, ops.select(ok, 0, 1))


def count_missing(stokes_missing_steps, status, reason, ust0_ok):
    """``stokes_missing_steps + 1`` where the step-start surface sample is missing (one validity
    for both components of the vector).  A particle frozen in at the step start (``SURFACED`` /
    ``FROZEN_IN``) moves with the ice for the whole step and takes no Stokes drift: it is not
    counted."""
    f_frozen = (status == SURFACED) & (reason == FROZEN_IN)
    return stokes_missing_steps + ops.select((ust0_ok != 0) | f_frozen, 0.0, 1.0)


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (stokes_phillips_zero, stokes_phillips_fail, stokes_exponential_zero,
                    stokes_exponential_fail, stokes_monochromatic_zero,
                    stokes_monochromatic_fail, stokes_surface_zero, stokes_surface_fail,
                    stokes_wind_fraction, count_missing)

_PROFILE_KERNELS = {
    ("phillips", "zero"): stokes_phillips_zero, ("phillips", "fail"): stokes_phillips_fail,
    ("exponential", "zero"): stokes_exponential_zero,
    ("exponential", "fail"): stokes_exponential_fail,
    ("monochromatic", "zero"): stokes_monochromatic_zero,
    ("monochromatic", "fail"): stokes_monochromatic_fail,
}
_SURFACE_KERNELS = {"zero": stokes_surface_zero, "fail": stokes_surface_fail}


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

SOURCES = ("waves", "wind_fraction")
PROFILES = ("phillips", "exponential", "monochromatic")
PERIOD_KINDS = ("tm01", "tm02", "tp")
ON_MISSING = ("zero", "fail")
#: the keys of the section
KEYS = ("source", "stream", "profile", "transport_factor", "period_kind", "on_missing",
        "wind_fraction", "max_forcing_interval_h")
#: the keys of source waves that have no effect with source wind_fraction, in the order checked
_WAVES_ONLY = ("profile", "transport_factor", "period_kind", "on_missing")
DEFAULT_TRANSPORT_FACTOR = 0.86
DEFAULT_MAX_FORCING_INTERVAL_H = 6.0
#: the largest wind fraction accepted
WIND_FRACTION_MAX = 0.03

#: stokes_velocity_caveat of source waves
CAVEAT_WAVES = (
    "The ocean velocity of this run is an Eulerian mean and does not contain the wave-induced "
    "Stokes drift, which is added from the wave stream. If the ocean model was coupled to a wave "
    "model, its currents already contain the wave-driven response that partly opposes the Stokes "
    "drift; if it was not, that response is missing and the added Stokes drift overstates the net "
    "wave transport.")
#: stokes_velocity_caveat of source wind_fraction
CAVEAT_WIND_FRACTION = (
    "The ocean velocity of this run is an Eulerian mean and does not contain the wave-induced "
    "Stokes drift, which is added as a fixed fraction of the 10-m wind (see "
    "stokes_wind_fraction), a rough estimate valid where the waves are in equilibrium with the "
    "local wind; swell and fetch-limited seas are not represented. If the ocean model was coupled "
    "to a wave model, its currents already contain the wave-driven response that partly opposes "
    "the Stokes drift; if it was not, that response is missing and the added Stokes drift "
    "overstates the net wave transport.")

_PROPERTY = "stokes_missing_steps"
_WIND_FRACTION_VALID = "valid: a fraction in (0, 0.03] (0.015 is 1.5 %)"


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _shown(value) -> str:
    """``repr`` of a configured value, a NumPy scalar as its Python value."""
    if isinstance(value, np.generic):
        value = value.item()
    return repr(value)


def _number(key: str, value, valid: str) -> float:
    """A finite real number (a boolean refused) as a float; else ``<key>: <value>; <valid>``."""
    if _is_bool(value) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ValueError(f"{key}: {_shown(value)}; {valid}")
    return float(value)


def _choice(key: str, value, valid: Tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"{key}: {_shown(value)}; valid: {', '.join(valid)}")
    return value


def _unknown(raw: Mapping) -> None:
    unknown = sorted(str(k) for k in raw if k not in KEYS)
    if unknown:
        raise ValueError(f"unknown key{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}; "
                         f"valid: {', '.join(KEYS)}")


def _stream_valid(period_kind: str) -> str:
    return (f"valid: the name of a data.aux_streams entry with the roles ust0, vst0, hs and "
            f"{period_kind} (source waves) or u10 and v10 (source wind_fraction)")


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class Stokes:
    """The Stokes drift of the waves (the module docstring has the settings and the sources)."""
    name = "stokes"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, source: str, stream: str, profile: str, transport_factor: float,
                 period_kind: str, on_missing: str, wind_fraction: Optional[float],
                 max_forcing_interval_h: float, form: Optional[str] = None) -> None:
        self.source = source
        self.stream = stream
        self.profile = profile
        self.transport_factor = float(transport_factor)
        self.period_kind = period_kind
        self.on_missing = on_missing
        self.wind_fraction = None if wind_fraction is None else float(wind_fraction)
        self.max_forcing_interval_h = float(max_forcing_interval_h)
        #: "profile" (3-D waves) or "surface" (2-D), set by for_run; None before it
        self.form = form

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Stokes":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        _unknown(raw)
        source = _choice("source", raw.get("source", "waves"), SOURCES)
        profile, transport_factor = "phillips", DEFAULT_TRANSPORT_FACTOR
        period_kind, on_missing, wind_fraction = "tm01", "zero", None
        if source == "wind_fraction":
            for key in _WAVES_ONLY:
                if key in raw:
                    raise ValueError(f"{key} has no effect with source wind_fraction (the term "
                                     "acts at the surface only); remove it")
            if "wind_fraction" not in raw:
                raise ValueError("wind_fraction is required with source wind_fraction; "
                                 f"{_WIND_FRACTION_VALID}")
            wind_fraction = _number("wind_fraction", raw["wind_fraction"],
                                    f"{_WIND_FRACTION_VALID}, not a percent")
            if not 0.0 < wind_fraction <= WIND_FRACTION_MAX:
                raise ValueError(f"wind_fraction: {_shown(raw['wind_fraction'])}; "
                                 f"{_WIND_FRACTION_VALID}, not a percent")
        else:
            if "wind_fraction" in raw:
                raise ValueError("wind_fraction has no effect with source waves; remove it")
            profile = _choice("profile", raw.get("profile", profile), PROFILES)
            valid = "valid: a finite number in (0, 1]"
            transport_factor = _number("transport_factor",
                                       raw.get("transport_factor", transport_factor), valid)
            if not 0.0 < transport_factor <= 1.0:
                raise ValueError(f"transport_factor: {_shown(raw['transport_factor'])}; {valid}")
            period_kind = _choice("period_kind", raw.get("period_kind", period_kind),
                                  PERIOD_KINDS)
            on_missing = _choice("on_missing", raw.get("on_missing", on_missing), ON_MISSING)
        stream = raw.get("stream")
        if stream is None:
            raise ValueError(f"stream is required; {_stream_valid(period_kind)}")
        if not isinstance(stream, str) or not stream:
            raise ValueError(f"stream: {_shown(stream)}; {_stream_valid(period_kind)}")
        valid = "valid: a finite number of hours > 0"
        hours = _number("max_forcing_interval_h",
                        raw.get("max_forcing_interval_h", DEFAULT_MAX_FORCING_INTERVAL_H), valid)
        if not hours > 0.0:
            raise ValueError(f"max_forcing_interval_h: {_shown(raw['max_forcing_interval_h'])}; "
                             f"{valid}")
        return cls(source, stream, profile, transport_factor, period_kind, on_missing,
                   wind_fraction, hours)

    def canonical_config(self) -> Dict[str, Any]:
        """The settings as JSON values (numbers as floats); the run shape is not part of it."""
        if self.source == "wind_fraction":
            return {"source": self.source, "stream": self.stream,
                    "wind_fraction": self.wind_fraction,
                    "max_forcing_interval_h": self.max_forcing_interval_h}
        return {"source": self.source, "stream": self.stream, "profile": self.profile,
                "transport_factor": self.transport_factor, "period_kind": self.period_kind,
                "on_missing": self.on_missing,
                "max_forcing_interval_h": self.max_forcing_interval_h}

    def for_run(self, shape) -> "Stokes":
        """A copy for the run's shape: ``"surface"`` in a 2-D run, ``"profile"`` in 3-D.

        Refuses ``source: wind_fraction`` in a 3-D run (it has no depth scale) and, in a 2-D
        run, a tracked sigma layer other than 0 and the vertical mean (the Stokes drift of a
        2-D run is the surface value)."""
        flat = shape.vertical == "2d"
        if self.source == "wind_fraction" and not flat:
            raise ValueError("source wind_fraction has no depth scale and is refused in 3-D "
                             "runs; valid: source waves")
        if flat and shape.sigma_layer not in (None, 0):
            raise ValueError(f"the Stokes drift is a surface value in a 2-D run; this run tracks "
                             f"layer {shape.sigma_layer} (mode.sigma_layer); valid: "
                             "mode.sigma_layer null or 0")
        if flat and shape.sigma_mean:
            raise ValueError("the Stokes drift is a surface value in a 2-D run; this run asks "
                             "for the vertical mean (mode.sigma_mean: true); valid: "
                             "mode.sigma_mean false")
        return type(self)(self.source, self.stream, self.profile, self.transport_factor,
                          self.period_kind, self.on_missing, self.wind_fraction,
                          self.max_forcing_interval_h, "surface" if flat else "profile")

    def _counts(self) -> bool:
        """The missing-sample counter runs (source waves, on_missing zero)."""
        return self.source == "waves" and self.on_missing == "zero"

    def _shaped(self) -> str:
        if self.form is None:
            raise RuntimeError("modules.stokes: the declarations depend on the run's shape; call "
                               "for_run first")
        return self.form

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        if not self._counts():
            return ()
        return (PropertySpec(_PROPERTY, "int32", initial=0, scope="trajectory", to_write=True,
                             units="1", long_name="steps without a surface Stokes drift sample "
                             "(drift set to zero)"),)

    def required_fields(self):
        form = self._shaped()
        limit = 3600.0 * self.max_forcing_interval_h
        if self.source == "wind_fraction":
            return (FieldRequirement(self.stream, "u10", "active_stage", north="v10",
                                     units="m s-1", warn_interval_s=limit),)
        out = [FieldRequirement(self.stream, "ust0", "active_stage", north="vst0",
                                units="m s-1", warn_interval_s=limit)]
        if form == "profile":
            out.append(FieldRequirement(self.stream, "hs", "active_stage", units="m",
                                        warn_interval_s=limit))
            out.append(FieldRequirement(self.stream, self.period_kind, "active_stage",
                                        units="s", warn_interval_s=limit))
        if self._counts():
            out.append(FieldRequirement(self.stream, "ust0", "passive_step", north="vst0",
                                        units="m s-1", warn_interval_s=limit))
        return tuple(out)

    def resources(self) -> Resources:
        return Resources(writes=("velocity.add",))

    def backward_policy(self) -> BackwardPolicy:
        """ALLOW: the drift is reversed with ``time_dir``."""
        return BackwardPolicy.ALLOW

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        """The ``velocity_add`` kernel of the source, the run shape and ``on_missing`` and, with
        the counter, the ``update_state`` kernel :func:`count_missing`."""
        form = self._shaped()
        outputs = ("du", "dv", "fail")
        if self.source == "wind_fraction":
            return (KernelSpec("velocity_add", stokes_wind_fraction,
                               ("time_dir", "field.u10", "field.v10", "field_ok.u10",
                                "field_ok.v10", "const.c_s"), outputs),)
        vector = ("field.ust0", "field.vst0", "field_ok.ust0", "field_ok.vst0")
        if form == "profile":
            period = self.period_kind
            add = KernelSpec("velocity_add", _PROFILE_KERNELS[(self.profile, self.on_missing)],
                             ("time_dir", "z", "status") + vector
                             + ("field.hs", "field_ok.hs", f"field.{period}",
                                f"field_ok.{period}", "const.c_v"), outputs)
        else:
            add = KernelSpec("velocity_add", _SURFACE_KERNELS[self.on_missing],
                             ("time_dir",) + vector, outputs)
        if not self._counts():
            return (add,)
        return (add, KernelSpec("update_state", count_missing,
                                (_PROPERTY, "status", "reason", "field_ok.ust0"), (_PROPERTY,),
                                statuses=("ALIVE", "SURFACED")))

    # --- before the run --------------------------------------------------------------------------

    def preflight(self, context) -> Preflight:
        """The run constants: ``c_v`` (3-D waves), ``c_s`` (wind fraction), none in 2-D waves."""
        form = self._shaped()
        if self.source == "wind_fraction":
            return Preflight(constants={"c_s": self.wind_fraction})
        if form == "profile":
            return Preflight(constants={"c_v": self.transport_factor})
        return Preflight()

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes of the trajectory store (all invariant over the run)."""
        form = self._shaped()
        out: Dict[str, Any] = {"stokes_source": self.source, "stokes_stream": self.stream}
        if self.source == "waves" and form == "profile":
            out["stokes_profile"] = self.profile
            out["stokes_transport_factor"] = self.transport_factor
            out["stokes_period_kind"] = self.period_kind
        out["stokes_depth_form"] = form
        if self.source == "waves":
            out["stokes_on_missing"] = self.on_missing
        else:
            out["stokes_wind_fraction"] = self.wind_fraction
        out["stokes_max_forcing_interval_s"] = 3600.0 * self.max_forcing_interval_h
        out["stokes_velocity_caveat"] = (CAVEAT_WAVES if self.source == "waves"
                                         else CAVEAT_WIND_FRACTION)
        return out
