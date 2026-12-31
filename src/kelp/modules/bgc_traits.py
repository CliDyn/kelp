"""Particles that carry a number of individuals (or any mass) that decays along the path.

Each particle is a super-individual (Scheffer et al., 1995): it stands for ``bgc_n``
individuals, and mortality lowers that number while the number of particles stays the same.
The weight starts, in every slot and before the first step, at the weight column (the fifth) of
the seed file, or at ``n0`` where the file has none.  Once per step, at the step start, the
weight of every ``ALIVE`` particle decays with the rate ``m`` (1/s) held over the step::

    N <- N * exp(-m * dt)

which is the exact solution of ``dN/dt = -m N`` for that step: never negative, and over many
steps ``N0 * exp(-sum(m_j * dt))`` to rounding.  ``dt`` is ``|numerics.dt|``.  A weight that
underflows to ``+0.0`` leaves the particle ``ALIVE``.

Configuration (``modules.bgc_traits``), with exactly one source of the mortality::

    m0: 1.157e-6                # 1/s: one rate for every particle
    # m0_median: 1.157e-6       # 1/s: a rate drawn once per particle, log-normal,
    # m0_sigma_ln: 0.5          #      median * exp(sigma_ln * Z)
    # seed: 7                   #      of that draw; default numerics.diffusion.seed
    # rate_var: mort            # a rate field: a variable of the run's own output, or
    # rate_stream: bgc          #      the role 'rate' of an auxiliary stream (no rate_var then)
    # rate_units: d-1           #      s-1 | d-1, required with a rate field
    q10: 2.0                    # optional temperature scaling of m0, default 1 (none)
    t_ref: 10.0                 # degC, required with q10 other than 1
    # temp_var: temp            # the variable of the run's own output (K or Celsius), or
    # temp_stream: met          #      the role 'temp' of an auxiliary stream (no temp_var then)
    n0: 1.0                     # individuals, where the seed file has no weight column
    # retire_below: 1000.0      # individuals; default off

- **Rate.** ``m = m0`` without a temperature; with one, ``m = m0 * q10 ** ((T - t_ref) / 10)``
  with ``T`` in degrees Celsius (273.15 is subtracted from a temperature in kelvin); with a rate
  field, the field itself in 1/s.  The exponent is limited to ``x_max = 700 / |ln q10|`` and
  ``m * dt`` to 800: both keep every number finite and change no weight at a temperature a model
  writes (``x_max`` is 1010 for ``q10 = 2``; ``exp(-745)`` is already ``+0.0``).
- **Samples without a value.** Where the temperature is missing, or the rate is missing or
  negative, ``m = 0`` for that step and ``bgc_invalid_rate_steps`` counts it; a rate of exactly 0
  is valid.
- **Draw.** One standard normal per particle, keyed by ``(seed, realization, particle id,
  max(release step, 0))`` and the stream ``init_draw`` (0) of this module (id 38), made at the
  release and kept in ``bgc_m0``: shards, restarts and threads give the same value.
- **Retirement.** With ``retire_below`` a particle that was ``ALIVE`` at the step start and ends
  the step with ``bgc_n < retire_below`` (strictly) becomes ``RETIRED`` with the reason
  ``MORTALITY``, also when it strands in the same step.
- **Backward runs** freeze the weights at their start values; with ``retire_below`` a backward
  run is refused.

Only ``ALIVE`` particles decay; any other status keeps its weight.  The module writes no
velocity: with or without it the positions are the same.  The kernels are pure scalar functions
of :mod:`kelp.api.ops` (:data:`KERNEL_FUNCTIONS`).

This module imports only :mod:`kelp.api`, NumPy and the standard library.

Scheffer, M., Baveco, J. M., DeAngelis, D. L., Rose, K. A., van Nes, E. H. (1995):
Super-individuals a simple solution for modelling large populations on an individual basis.
Ecological Modelling 80, 161-170.
"""
from __future__ import annotations

import math
import numbers
import warnings
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources)

__all__ = ["BgcTraits", "KERNEL_FUNCTIONS", "MODULE_ID", "bgc_decay_field", "bgc_decay_plain",
           "bgc_decay_q10", "bgc_draw_m0", "bgc_retire"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["bgc_traits"]): the low 16 bits of its draws' codes
MODULE_ID = 38


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def bgc_draw_m0(seed, real_id, pid, release_g, module_id, m0_median, sigma_ln):
    """The mortality rate of one particle, 1/s: ``m0_median * exp(sigma_ln * Z)``, ``Z`` a
    standard normal of the stream ``init_draw`` (0), keyed by the release step."""
    return m0_median * ops.exp(sigma_ln * ops.rng_normal(seed, real_id, pid, release_g,
                                                         ops.comp_code(0, 0, module_id)))


def bgc_decay_plain(dt, n, m0):
    """The weight after one step of the constant rate ``m0``."""
    return n * ops.exp(-ops.minimum(m0 * dt, 800.0))


def bgc_decay_q10(dt, n, m0, temp, temp_ok, q10, t_ref, temp_offset, x_max, invalid):
    """The weight after one step of the rate ``m0 * q10 ** ((T - t_ref) / 10)``, ``T = temp -
    temp_offset`` in degrees Celsius, and the count of the steps without a temperature (rate 0)."""
    ok = temp_ok > 0.5
    t = ops.select(ok, temp - temp_offset, t_ref)
    x = ops.clip((t - t_ref) / 10.0, -x_max, x_max)
    m = ops.select(ok, m0 * ops.pow(q10, x), 0.0)
    return (n * ops.exp(-ops.minimum(m * dt, 800.0)), invalid + ops.select(ok, 0, 1))


def bgc_decay_field(dt, n, rate, rate_ok, rate_factor, invalid):
    """The weight after one step of the sampled rate, ``rate_factor`` its factor to 1/s, and the
    count of the steps with a missing or negative rate (rate 0)."""
    ok = (rate_ok > 0.5) & (rate >= 0.0)
    m = ops.select(ok, rate, 0.0) * rate_factor
    return (n * ops.exp(-ops.minimum(m * dt, 800.0)), invalid + ops.select(ok, 0, 1))


def bgc_retire(status0, n, n_min):
    """The ``post_step`` proposal ``(status, reason)``: ``RETIRED`` (8) with ``MORTALITY`` (7)
    for a particle ``ALIVE`` (1) at the step start whose weight is below ``n_min``, else
    ``NO_CHANGE`` (0)."""
    c = (status0 == 1) & (n < n_min)
    return (ops.select(c, 8, 0), ops.select(c, 7, 0))


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (bgc_draw_m0, bgc_decay_plain, bgc_decay_q10, bgc_decay_field, bgc_retire)


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

#: the keys of the section, in the order of canonical_config
KEYS = ("m0", "m0_median", "m0_sigma_ln", "rate_var", "rate_units", "rate_stream", "q10", "t_ref",
        "temp_var", "temp_stream", "n0", "retire_below", "seed")
#: the numeric keys: each a finite number before any range is read
_NUMBERS = ("m0", "m0_median", "m0_sigma_ln", "q10", "t_ref", "n0", "retire_below")
#: the stream name of the run's own output
PRIMARY = "primary"
#: rate_units -> the factor to 1/s
RATE_FACTORS = MappingProxyType({"s-1": 1.0, "d-1": 1.0 / 86400.0})
#: the ``units`` spellings of a rate field recognised as per second or per day
RATE_SPELLINGS = MappingProxyType({
    **dict.fromkeys(("s-1", "1/s", "s^-1", "s**-1"), "s-1"),
    **dict.fromkeys(("d-1", "1/d", "day-1", "1/day", "d^-1", "d**-1",
                    "day**-1"), "d-1")})
#: the accepted ``units`` spellings of a temperature in kelvin (273.15 is subtracted)
KELVIN_UNITS = ("K", "kelvin", "Kelvin")
#: the accepted ``units`` spellings of a temperature in degrees Celsius, the ones KELP's derived
#: density accepts (this module cannot import them)
CELSIUS_UNITS = ("degC", "deg_C", "degree_C", "degrees_C", "degree_Celsius", "degrees_Celsius", "celsius",
                 "Celsius", "C", "grad C", "°C")
_UNITS_VALID = "valid: " + ", ".join(dict.fromkeys(("K", "degC", "C") + KELVIN_UNITS
                                                   + CELSIUS_UNITS))
#: the seed is a uint64
_SEED_LIMIT = 2 ** 64
#: the one status proposal of retirement: (RETIRED, MORTALITY)
_RETIRE_PROPOSALS = ((8, 7),)
#: the statuses that may last for days in which a weight does not decay
_STANDING = (("surfaced", 6), ("settled", 7), ("beached", 2))
_DRAW_INPUTS = ("seed", "real_id", "pid", "release_g", "module_id", "const.m0_median",
                "const.sigma_ln")
_SOURCES_TEXT = ("give exactly one mortality source: m0, m0_median, or a rate field (rate_var, "
                 "or rate_stream naming an auxiliary stream)")


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value) -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) as a float."""
    if not _is_bool(value) and isinstance(value, numbers.Real) and math.isfinite(value):
        return float(value)
    raise ValueError(f"{key}: {value!r}; valid: a finite number")


def _name(key: str, value, valid: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _parse_seed(value) -> int:
    valid = "valid: an integer in [0, 2**64)"
    if _is_bool(value) or not isinstance(value, numbers.Integral):
        raise ValueError(f"seed: {value!r}; {valid}")
    if not 0 <= int(value) < _SEED_LIMIT:
        raise ValueError(f"seed: {int(value)}; {valid}")
    return int(value)


def _parse_numbers(given: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """The numeric keys as floats (None: not given), every one finite before any range."""
    num = {key: _real(key, given[key]) if key in given else None for key in _NUMBERS}
    for key, ok, valid in (("m0", lambda x: x >= 0.0, ">= 0"),
                           ("m0_median", lambda x: x > 0.0, "> 0"),
                           ("m0_sigma_ln", lambda x: x >= 0.0, ">= 0"),
                           ("q10", lambda x: x > 0.0, "> 0"),
                           ("n0", lambda x: x > 0.0, "> 0"),
                           ("retire_below", lambda x: x > 0.0, "> 0")):
        if num[key] is not None and not ok(num[key]):
            raise ValueError(f"{key}: {num[key]!r}; valid: a finite number {valid}")
    return num


def _parse_stream(given: Mapping[str, Any], role: str) -> Tuple[str, Optional[str]]:
    """``(<role>_stream, <role>_var or None)``; refuses a variable beside an auxiliary stream."""
    stream_key, var_key = f"{role}_stream", f"{role}_var"
    stream = PRIMARY
    if stream_key in given:
        stream = _name(stream_key, given[stream_key],
                       f"{PRIMARY}, or the name of a stream of data.aux_streams")
    var = None
    if var_key in given:
        var = _name(var_key, given[var_key], "a variable name of the run's dataset")
        if stream != PRIMARY:
            raise ValueError(f"{var_key}: the stream '{stream}' names the variable in "
                             f"data.aux_streams.{stream}.variables; remove {var_key}")
    return stream, var


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class BgcTraits:
    """Super-individuals: a weight ``bgc_n`` that decays by mortality along the path, optionally
    scaled with temperature, and optional retirement below a threshold (the module docstring has
    the settings and the equations)."""
    name = "bgc_traits"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, settings: Mapping[str, Any]) -> None:
        #: the canonical configuration
        self.settings = dict(settings)

    def __getattr__(self, key: str) -> Any:
        """A setting by its key (``seed`` None when not set)."""
        settings = self.__dict__.get("settings")
        if settings is not None and key in KEYS:
            return settings.get(key)
        raise AttributeError(key)

    @property
    def mode(self) -> str:
        """``"constant"`` (``m0``), ``"drawn"`` (``m0_median``) or ``"field"`` (a rate field)."""
        if self.m0 is not None:
            return "constant"
        return "drawn" if self.m0_median is not None else "field"

    @property
    def _scaled(self) -> bool:
        """The rate depends on a sampled temperature."""
        return self.q10 != 1.0

    @property
    def _sampled(self) -> bool:
        return self._scaled or self.mode == "field"

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "BgcTraits":
        """The configured module; refuses (ValueError) naming the key and the valid values.  A
        key given as null counts as not given."""
        unknown = sorted(str(k) for k in raw if k not in KEYS)
        if unknown:
            raise ValueError(f"unknown key{'s' if len(unknown) > 1 else ''} "
                             f"{', '.join(unknown)}; valid: {', '.join(KEYS)}")
        given = {k: v for k, v in raw.items() if v is not None}
        num = _parse_numbers(given)
        q10 = 1.0 if num["q10"] is None else num["q10"]
        rate_stream, rate_var = _parse_stream(given, "rate")
        temp_stream, temp_var = _parse_stream(given, "temp")
        field = rate_var is not None or rate_stream != PRIMARY
        if "rate_stream" in given and not field:
            raise ValueError("give rate_var for a rate from the run's own output")
        if (num["m0"] is not None) + (num["m0_median"] is not None) + field != 1:
            raise ValueError(_SOURCES_TEXT)
        if (num["m0_median"] is None) != (num["m0_sigma_ln"] is None):
            missing = "m0_median" if num["m0_median"] is None else "m0_sigma_ln"
            raise ValueError(f"{missing} is required: m0_median and m0_sigma_ln go together")
        cls._check_units_key(given, field)
        if field and q10 != 1.0:
            raise ValueError(f"q10: {q10!r}: the rate field is the rate, nothing scales it; "
                             "valid: leave q10 out")
        if q10 != 1.0 and num["t_ref"] is None:
            raise ValueError("t_ref is required with q10 other than 1; valid: a finite number "
                             "of degrees Celsius")
        settings: Dict[str, Any] = {
            **num, "q10": q10, "n0": 1.0 if num["n0"] is None else num["n0"],
            "rate_var": rate_var, "rate_units": given.get("rate_units"),
            "rate_stream": rate_stream, "temp_stream": temp_stream,
            "temp_var": "temp" if temp_var is None and temp_stream == PRIMARY else temp_var}
        if "seed" in given:
            if num["m0_median"] is None:
                raise ValueError("seed: valid only with m0_median (nothing else is drawn)")
            settings["seed"] = _parse_seed(given["seed"])
        return cls({key: settings[key] for key in KEYS if key in settings})

    @staticmethod
    def _check_units_key(given: Mapping[str, Any], field: bool) -> None:
        valid = ", ".join(RATE_FACTORS)
        if not field:
            if "rate_units" in given:
                raise ValueError("rate_units: valid only with a rate field (m0 and m0_median are "
                                 "in s-1)")
        elif "rate_units" not in given:
            raise ValueError(f"rate_units is required with a rate field; valid: {valid}")
        elif not isinstance(given["rate_units"], str) or given["rate_units"] not in RATE_FACTORS:
            raise ValueError(f"rate_units: {given['rate_units']!r}; valid: {valid}")

    def canonical_config(self) -> Dict[str, Any]:
        """Every key with its value or default (null: not set), ``seed`` only when set."""
        return dict(self.settings)

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        """``bgc_n``; ``bgc_m0`` with a drawn rate; ``bgc_invalid_rate_steps`` with a sampled
        temperature or rate."""
        out = [PropertySpec("bgc_n", "float64", initial=self.n0, units="1",
                            long_name="individuals represented by the particle",
                            initial_from="seed_weight")]
        if self.mode == "drawn":
            out.append(PropertySpec("bgc_m0", "float64", initial=0.0, units="s-1",
                                    long_name="mortality rate drawn at the release",
                                    to_write=False))
        if self._sampled:
            out.append(PropertySpec("bgc_invalid_rate_steps", "int32", initial=0, units="1",
                                    long_name=f"steps without a valid {self._sample_word} "
                                              "(mortality 0 in them)", scope="trajectory"))
        return tuple(out)

    @property
    def _sample_word(self) -> str:
        return "rate" if self.mode == "field" else "temperature"

    def required_fields(self):
        """The temperature (``q10`` other than 1) or the rate, sampled once per step at its
        start; from the run's own output or from an auxiliary stream."""
        if not self._sampled:
            return ()
        role = "rate" if self.mode == "field" else "temp"
        stream, var = self.settings[f"{role}_stream"], self.settings[f"{role}_var"]
        return (FieldRequirement(stream, role, "passive_step",
                                 source_var=var if stream == PRIMARY else None),)

    def resources(self) -> Resources:
        return Resources(writes=("status.proposal",) if self.retire_below is not None else ())

    def backward_policy(self) -> BackwardPolicy:
        """FREEZE_STATE: a decay is not run backward, the weights keep their start values."""
        return BackwardPolicy.FREEZE_STATE

    def rng_streams(self) -> Dict[str, int]:
        """``init_draw`` (0) with a drawn rate."""
        return {"init_draw": 0} if self.mode == "drawn" else {}

    def kernels(self):
        """The ``update_state`` kernel of the rate's form; the draw at release; the retirement."""
        m0 = "bgc_m0" if self.mode == "drawn" else "const.m0"
        counted = ("bgc_n", "bgc_invalid_rate_steps")
        if self.mode == "field":
            decay = KernelSpec("update_state", bgc_decay_field,
                               ("dt", "bgc_n", "field.rate", "field_ok.rate", "const.rate_factor",
                                "bgc_invalid_rate_steps"), counted, statuses=("ALIVE",))
        elif self._scaled:
            decay = KernelSpec("update_state", bgc_decay_q10,
                               ("dt", "bgc_n", m0, "field.temp", "field_ok.temp", "const.q10",
                                "const.t_ref", "const.temp_offset", "const.x_max",
                                "bgc_invalid_rate_steps"), counted, statuses=("ALIVE",))
        else:
            decay = KernelSpec("update_state", bgc_decay_plain, ("dt", "bgc_n", m0), ("bgc_n",),
                               statuses=("ALIVE",))
        out = (decay,)
        if self.mode == "drawn":
            out = (KernelSpec("init_particles", bgc_draw_m0, _DRAW_INPUTS, ("bgc_m0",)),) + out
        if self.retire_below is not None:
            out += (KernelSpec("post_step", bgc_retire, ("status0", "bgc_n", "const.n_min"),
                               ("status", "reason")),)
        return out

    def proposals(self):
        """``((RETIRED, MORTALITY),)`` with ``retire_below``, else none."""
        return _RETIRE_PROPOSALS if self.retire_below is not None else ()

    def backward_proposals(self):
        """None: a backward run with ``retire_below`` is refused."""
        return ()

    # --- before the run --------------------------------------------------------------------------

    def _temp_offset(self, units: Optional[str]) -> float:
        """What is subtracted from the sampled temperature to give degrees Celsius."""
        if units in KELVIN_UNITS:
            return 273.15
        if units in CELSIUS_UNITS:
            return 0.0
        if units is None:
            raise ValueError(f"temp has no units attribute (kelvin or Celsius?); {_UNITS_VALID}")
        raise ValueError(f"the units '{units}' of temp are not a kelvin or Celsius spelling; "
                         f"{_UNITS_VALID}")

    def _constants(self, units: Optional[str]) -> Dict[str, float]:
        """The run constants the kernels read; ``units`` are the temperature's."""
        out: Dict[str, float] = {}
        if self.mode == "constant":
            out["m0"] = self.m0
        elif self.mode == "drawn":
            out.update(m0_median=self.m0_median, sigma_ln=self.m0_sigma_ln)
        else:
            out["rate_factor"] = RATE_FACTORS[self.rate_units]
        if self._scaled:
            out.update(q10=self.q10, t_ref=self.t_ref, temp_offset=self._temp_offset(units),
                       x_max=700.0 / abs(math.log(self.q10)))
        if self.retire_below is not None:
            out["n_min"] = self.retire_below
        return out

    def preflight(self, context) -> Preflight:
        """The run constants (with the offset of the temperature's units), the seed file's
        weights (each above 0) and the ``kelp info`` lines."""
        units = context.field_units(self.temp_stream, "temp") if self._scaled else None
        constants = self._constants(units)
        if self.mode == "field":
            self._check_rate_units(context.field_units(self.rate_stream, "rate"))
        weights = context.seed_weights()
        if weights is not None:
            bad = np.flatnonzero(~(weights > 0.0))
            if bad.size:
                i = int(bad[0])
                raise ValueError(f"seed weight {float(weights[i])!r} of particle "
                                 f"{int(context.particle_offset) + i} is not > 0; valid: a number "
                                 "of individuals > 0 in the fifth column")
        self._warn_standing(context)
        return Preflight(constants=constants, notes=self._notes(context, weights, units),
                         metadata={"n_init": "n0" if weights is None else "seed_weight"})

    @staticmethod
    def _warn_standing(context) -> None:
        """Warn when the run can bring particles into a status in which they no longer decay
        (a backward run decays nothing at all)."""
        where = [name.lower() for name in ("SURFACED", "SETTLED") if name in context.statuses]
        if context.resuspension != "never":
            where.append("beached")
        if not where or context.time_dir < 0:
            return
        warnings.warn("modules.bgc_traits: a particle that becomes "
                      f"{' or '.join(where)} in this run keeps its weight as long as it is so "
                      "(no mortality), and the total comes out too high for anything that goes on decaying there, such as a radionuclide or a "
                      "virus; keep such particles alive (clamp_alive as the outcome at the "
                      "surface and the bed), or, with a constant rate, take the weight as the "
                      "start weight times exp(-rate * age)", UserWarning, stacklevel=3)

    def _check_rate_units(self, found: Optional[str]) -> None:
        """Warn when the rate field declares the other time unit than ``rate_units``; the
        configured one stays in force."""
        declared = None if found is None else RATE_SPELLINGS.get(str(found).strip())
        if declared is None or declared == self.rate_units:
            return
        where = (f"the rate variable '{self.rate_var}' of the run's output"
                 if self.rate_stream == PRIMARY else
                 f"the role 'rate' of stream '{self.rate_stream}'")
        warnings.warn(f"modules.bgc_traits: {where} has the units '{str(found).strip()}', but "
                      f"rate_units is {self.rate_units}; the configured {self.rate_units} is "
                      "used", UserWarning, stacklevel=2)

    def _rate_note(self, units: Optional[str]) -> str:
        if self.mode == "field":
            source = (f"variable '{self.rate_var}' of the run's output"
                      if self.rate_stream == PRIMARY else f"stream '{self.rate_stream}'")
            return f"mortality from the field rate ({source}, units {self.rate_units})"
        if self.mode == "constant":
            text = f"mortality m0 = {self.m0:.4g} s-1 on every particle"
        else:
            text = (f"mortality drawn once per particle (log-normal, median {self.m0_median:.4g} "
                    f"s-1, sigma_ln {self.m0_sigma_ln:.15g})")
        if not self._scaled:
            return text
        source = (f"{self.temp_var} from the run's output" if self.temp_stream == PRIMARY
                  else f"role temp of stream '{self.temp_stream}'")
        return (f"{text}, times Q10 {self.q10:.15g} ** ((T - {self.t_ref:.15g} degC) / 10) with "
                f"T = {source} (units {units})")

    def _notes(self, context, weights: Optional[np.ndarray], units: Optional[str]
               ) -> Tuple[str, ...]:
        """The ``kelp info`` lines."""
        if weights is not None:
            setup = (f"bgc_n from the seed file's weight column on every particle ({weights.size} "
                     f"values from {float(weights.min()):.15g} to {float(weights.max()):.15g})")
        else:
            why = ("the seed file has no weight column" if int(context.n_particles)
                   else "no seed file to read")
            setup = f"bgc_n = n0 = {self.n0:.15g} on every particle ({why})"
        retire = ("none" if self.retire_below is None else
                  f"below {self.retire_below:.15g} individuals (retired, mortality)")
        specs = self.properties()
        size = {p.name: np.dtype(p.dtype).itemsize for p in specs}
        kept = sum(size[p.name] for p in specs if p.restart)
        out = [f"super-individual weight bgc_n, {self._rate_note(units)}", f"setup: {setup}",
               f"retirement: {retire}",
               f"per particle: {sum(size.values())} bytes (checkpoint {kept})"]
        if self.seed is not None:
            out.append(f"draws: seed {self.seed}")
        if context.time_dir < 0:
            out.append("backward: frozen, the weights keep their setup values")
        return tuple(out)

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> Optional[str]:
        """The run-log lines: with a sampled field the total of ``bgc_invalid_rate_steps`` so
        far; the particles whose weight stands still at the end (surfaced, settled or beached).
        None without either."""
        lines = []
        if self._sampled:
            total = int(np.sum(arrays["bgc_invalid_rate_steps"], dtype=np.int64))
            lines.append(f"bgc_traits: {total} particle-steps with an invalid "
                         f"{self._sample_word} sample so far, mortality 0 for them")
        status = np.asarray(arrays.get("status", ()))
        counts = {name: int(np.count_nonzero(status == code)) for name, code in _STANDING}
        if any(counts.values()):
            stands = np.isin(status, [code for _name, code in _STANDING])
            weight = np.asarray(arrays["bgc_n"], dtype=np.float64)
            lines.append(f"bgc_traits: the weight of {sum(counts.values())} of {status.size} "
                         "particles stands still at the end ("
                         + ", ".join(f"{n} {name}" for name, n in counts.items() if n)
                         + f"): {float(weight[stands].sum()):.6g} of "
                         f"{float(weight.sum()):.6g} individuals")
        return "\n".join(lines) or None

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the mode, the rate and where it comes from, the temperature
        scaling, where the start weights come from (``n_init``) and the retirement threshold."""
        out: Dict[str, Any] = {"mode": self.mode}
        if self.mode == "constant":
            out["m0"] = self.m0
        elif self.mode == "drawn":
            out.update(m0_median=self.m0_median, m0_sigma_ln=self.m0_sigma_ln)
        else:
            out["rate_units"] = self.rate_units
            out.update(self._source_attribute("rate"))
        out["q10"] = self.q10
        if self._scaled:
            out.update(t_ref=self.t_ref, temp_offset=float(preflight.constants["temp_offset"]))
            out.update(self._source_attribute("temp"))
        out.update(n0=self.n0, n_init=preflight.metadata["n_init"])
        if self.retire_below is not None:
            out["retire_below"] = self.retire_below
        return {f"bgc_traits_{key}": value for key, value in out.items()}

    def _source_attribute(self, role: str) -> Dict[str, str]:
        """``<role>_var`` (the run's own output) or ``<role>_stream``, never both."""
        key = f"{role}_var" if self.settings[f"{role}_stream"] == PRIMARY else f"{role}_stream"
        return {key: self.settings[key]}
