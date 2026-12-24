"""Regulated sinking: cells that sink faster or slower with the nutrients around them.

A phytoplankton cell carries a sinking index ``s`` between 0 (nitrate-replete,
near-neutral) and 1 (starved); its sinking velocity, positive down, is

    w = w_min + (w_max − w_min)·s.

Once per step the index of an ``ALIVE`` particle advances with the dissolved
inorganic nitrogen (DIN, mmol m⁻³) at the particle at the step start, held
over the step; both laws are exact for a constant DIN, so the index does not
depend on the step length there.

- ``relax``: ``ds/dt = (s_eq − s)/tau`` with the target
  ``s_eq = K_N/(K_N + max(DIN, 0))``::

      s_new = s_eq + (s − s_eq)·exp(−dt/tau)

- ``logistic``: below the depletion threshold (``DIN < n_dep``)
  ``ds/dt = s·(1 − s)/tau``, the form of Richardson and Cullen (1995), Eq. 3;
  at or above it ``s`` returns to the floor ``s_floor`` with ``tau_r``::

      s₊    = max(s, s_floor)
      s_new = 1/(1 + (1 − s₊)/s₊·exp(−dt/tau))               DIN < n_dep
      s_new = s_floor + (s₊ − s_floor)·exp(−dt/tau_r)        else

Where the DIN sample is missing the index is held for the step and the step
counted (``rs_invalid_din_steps``).  A step whose sinking distance
``|w|·dt`` exceeds ``layer_fraction`` of the thickness of the particle's model
layer is counted too (``rs_layer_cross_steps``).

The kernels are pure scalar functions of :mod:`kelp.api.ops`
(:data:`KERNEL_FUNCTIONS`); their speeds are in m s⁻¹ and their times in s.

**Settings** (:class:`RegulatedSinking`, section
``modules.regulated_sinking``).  Required: ``surface_outcome: clamp_alive`` and
``bed_outcome`` (``clamp_alive``, ``to_settled``, ``to_retired``).  ``w_min``
and ``w_max`` are given in m d⁻¹ (a negative value rises), ``tau`` and
``tau_r`` in h, ``k_n`` and ``n_dep`` in mmol m⁻³; ``s0`` is the index at
release.  The DIN comes from the run's own output (``din_var``) or from the
role ``din`` of an auxiliary stream (``bgc_stream``), its units from the
``units`` attribute or from ``din_units``; it must have a vertical dimension.
The module needs a 3-D z-level run and refuses backward runs.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, Boundaries, FieldRequirement, KernelSpec, OuterGuard,
                      Outcome, Preflight, PropertySpec, Resources, SubstepGuard)
from kelp.api.preflight import START_SAMPLE_TEXT

__all__ = ["KERNEL_FUNCTIONS", "LAWS", "MODULE_ID", "RegulatedSinking", "rs_logistic", "rs_relax",
           "rs_w_term"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["regulated_sinking"]); the module draws nothing
MODULE_ID = 40


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def _finish(dt, layer_dz, rs_s, s_new, ok, rs_invalid_din_steps, rs_layer_cross_steps, w_min,
            w_max, layer_fraction):
    """The outputs of an ``update_state`` kernel from the index ``s_new`` of its law: the index
    (held at ``rs_s`` where the DIN sample is missing), the velocity at that index and the two
    counters."""
    s = ops.select(ok, s_new, rs_s)
    w = w_min + (w_max - w_min) * s
    return (s, w, rs_invalid_din_steps + ops.select(ok, 0.0, 1.0),
            rs_layer_cross_steps
            + ops.select(ops.abs(w) * dt > layer_fraction * layer_dz, 1.0, 0.0))


def rs_relax(dt, layer_dz, rs_s, rs_invalid_din_steps, rs_layer_cross_steps, din, din_ok, w_min,
             w_max, tau, k_n, din_f, layer_fraction):
    """One step of the relaxation law: ``(rs_s, rs_w, rs_invalid_din_steps,
    rs_layer_cross_steps)``.  ``din·din_f`` is in mmol m⁻³; a negative DIN counts as 0."""
    ok = din_ok != 0
    d = ops.select(ok, din, 0.0) * din_f
    s_eq = k_n / (k_n + ops.maximum(d, 0.0))
    s_new = s_eq + (rs_s - s_eq) * ops.exp(-dt / tau)
    return _finish(dt, layer_dz, rs_s, s_new, ok, rs_invalid_din_steps, rs_layer_cross_steps,
                   w_min, w_max, layer_fraction)


def rs_logistic(dt, layer_dz, rs_s, rs_invalid_din_steps, rs_layer_cross_steps, din, din_ok, w_min,
                w_max, tau, n_dep, tau_r, s_floor, din_f, layer_fraction):
    """One step of the logistic law: ``(rs_s, rs_w, rs_invalid_din_steps,
    rs_layer_cross_steps)``.  ``din·din_f`` is in mmol m⁻³; a DIN equal to ``n_dep`` is
    replete."""
    ok = din_ok != 0
    d = ops.select(ok, din, 0.0) * din_f
    s_pos = ops.maximum(rs_s, s_floor)      # > 0: the growth form divides by it
    grow = 1.0 / (1.0 + (1.0 - s_pos) / s_pos * ops.exp(-dt / tau))
    recover = s_floor + (s_pos - s_floor) * ops.exp(-dt / tau_r)
    s_new = ops.select(d < n_dep, grow, recover)
    return _finish(dt, layer_dz, rs_s, s_new, ok, rs_invalid_din_steps, rs_layer_cross_steps,
                   w_min, w_max, layer_fraction)


def rs_w_term(rs_w, time_dir):
    """The vertical velocity of the step, positive down: ``rs_w·time_dir``."""
    return rs_w * time_dir


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (rs_relax, rs_logistic, rs_w_term)


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------

#: the keys of the section, in the order of canonical_config
KEYS = ("law", "w_min", "w_max", "tau", "k_n", "n_dep", "tau_r", "s_floor", "s0", "din_var",
        "bgc_stream", "din_units", "guard", "surface_outcome", "bed_outcome",
        "max_bgc_interval_s")
LAWS = ("relax", "logistic")
#: law -> the keys only it reads
LAW_KEYS = MappingProxyType({"relax": ("k_n",), "logistic": ("n_dep", "tau_r", "s_floor")})
#: seconds per day and per hour
DAY, HOUR = 86400.0, 3600.0
#: the default largest record interval of the DIN field, s (five days)
MAX_BGC_INTERVAL_S = 432000.0
DEFAULT_LAYER_FRACTION = 0.5
#: the ``units`` attributes known without a key -> the factor to mmol m-3
CONC_UNITS = MappingProxyType({"mmol/m3": 1.0, "mmol m-3": 1.0, "mmol m**-3": 1.0,
                               "mmol m^-3": 1.0, "mol/m3": 1e3, "mol m-3": 1e3, "mol m**-3": 1e3,
                               "mol m^-3": 1e3})
#: din_units -> the factor to mmol m-3
EXPLICIT_CONC = MappingProxyType({"mmol_m3": 1.0, "mol_m3": 1e3})
#: the stream name of the run's own output
PRIMARY = "primary"
SURFACE_OUTCOMES = ("clamp_alive",)
BED_OUTCOMES = ("clamp_alive", "to_settled", "to_retired")
#: the numeric keys with their defaults, read in this order
_NUMBERS = MappingProxyType({
    "w_min": 0.0, "w_max": 1.1, "tau": 25.0, "k_n": 1.95, "n_dep": 0.5, "tau_r": 24.0,
    "s_floor": 1.0 / 101.0, "s0": 0.0, "max_bgc_interval_s": MAX_BGC_INTERVAL_S})
#: the valid range of each numeric key (w_min and w_max: against each other)
_RANGES = (
    ("tau", lambda x: x > 0.0, "> 0 (h)"),
    ("k_n", lambda x: x > 0.0, "> 0 (mmol m-3)"),
    ("n_dep", lambda x: x > 0.0, "> 0 (mmol m-3)"),
    ("tau_r", lambda x: x > 0.0, "> 0 (h)"),
    ("s_floor", lambda x: 0.0 < x < 1.0, "in (0, 1)"),
    ("s0", lambda x: 0.0 <= x <= 1.0, "in [0, 1]"),
    ("max_bgc_interval_s", lambda x: x > 0.0, "> 0 (s)"),
)

_N_DIN, _N_CROSS = "rs_invalid_din_steps", "rs_layer_cross_steps"
#: the inputs of an update_state kernel, in the order of its arguments: _HEAD, the constants of the
#: law, _TAIL
_HEAD = ("dt", "layer_dz", "rs_s", _N_DIN, _N_CROSS, "field.din", "field_ok.din", "const.w_min",
         "const.w_max", "const.tau")
_TAIL = ("const.din_f", "const.layer_fraction")
_UPDATE = MappingProxyType({"relax": rs_relax, "logistic": rs_logistic})


def _real(key: str, value) -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) as a float."""
    if (not isinstance(value, (bool, np.bool_)) and isinstance(value, numbers.Real)
            and math.isfinite(value)):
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


def _parse_numbers(raw: Mapping[str, Any], law: str) -> Dict[str, float]:
    """The numeric keys as floats, every one finite before any range is read; refuses a key of the
    other law."""
    out = {key: _real(key, raw.get(key, default)) for key, default in _NUMBERS.items()}
    for other, keys in LAW_KEYS.items():
        for key in keys:
            if other != law and key in raw:
                raise ValueError(f"{key}: belongs to the {other} law; this module runs law {law}")
    if not out["w_min"] <= out["w_max"]:
        raise ValueError(f"w_min: {out['w_min']!r} is above w_max {out['w_max']!r}; valid: w_min "
                         "<= w_max (m/d, positive down)")
    for key, ok, valid in _RANGES:
        if not ok(out[key]):
            raise ValueError(f"{key}: {out[key]!r}; valid: a finite number {valid}")
    return out


def _parse_outcomes(raw: Mapping[str, Any]) -> Tuple[str, str]:
    for key, valid in (("surface_outcome", SURFACE_OUTCOMES), ("bed_outcome", BED_OUTCOMES)):
        if key not in raw:
            raise ValueError(f"{key} is required; valid: {', '.join(valid)}")
    if raw["surface_outcome"] == "to_surfaced":
        raise ValueError("surface_outcome: to_surfaced; a cell at the surface keeps its sinking "
                         "index and sinks again, so it is held there alive; valid: clamp_alive")
    return (_choice("surface_outcome", raw["surface_outcome"], SURFACE_OUTCOMES),
            _choice("bed_outcome", raw["bed_outcome"], BED_OUTCOMES))


def _parse_guard(raw) -> Dict[str, float]:
    """``{"layer_fraction": c_w}``."""
    raw = {} if raw is None else raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"guard: {raw!r}; valid: a mapping with layer_fraction")
    _unknown("guard: ", raw, ("layer_fraction",))
    fraction = _real("guard.layer_fraction", raw.get("layer_fraction", DEFAULT_LAYER_FRACTION))
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"guard.layer_fraction: {fraction!r}; valid: a number in (0, 1]")
    return {"layer_fraction": fraction}


def _parse_din(raw: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """Where the DIN comes from, and its units key (None: from the units attribute)."""
    stream, var = raw.get("bgc_stream"), None
    if stream is None:
        var = _name("din_var", raw.get("din_var", "DIN"), "a variable name of the run's dataset")
    else:
        valid = "the name of a stream of data.aux_streams"
        if _name("bgc_stream", stream, valid) == PRIMARY:
            raise ValueError(f"bgc_stream: {stream!r}; valid: {valid}")
        if "din_var" in raw:
            raise ValueError(f"din_var: the stream '{stream}' names the variable in "
                             f"data.aux_streams.{stream}.variables; remove din_var")
    units = raw.get("din_units")
    if units is not None:
        _choice("din_units", units, EXPLICIT_CONC)
    return {"din_var": var, "bgc_stream": stream, "din_units": units}


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class RegulatedSinking:
    """Cells whose sinking velocity ``rs_w`` follows an index ``rs_s`` that the DIN around them
    regulates (the module docstring has the settings and the equations)."""
    name = "regulated_sinking"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, settings: Mapping[str, Any]) -> None:
        #: every key of the section with its value or default
        self.settings = dict(settings)

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "RegulatedSinking":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        _unknown("", raw, KEYS)
        law = _choice("law", raw.get("law", LAWS[0]), LAWS)
        settings: Dict[str, Any] = {"law": law, **_parse_numbers(raw, law), **_parse_din(raw)}
        settings["guard"] = _parse_guard(raw.get("guard"))
        settings["surface_outcome"], settings["bed_outcome"] = _parse_outcomes(raw)
        return cls({key: settings[key] for key in KEYS})

    def canonical_config(self) -> Dict[str, Any]:
        """Every key with its value or default (null: not set), without ``din_var`` with
        ``bgc_stream``, ``bgc_stream`` without it, and the keys of the other law."""
        omitted = {"bgc_stream" if self.settings["bgc_stream"] is None else "din_var"}
        for law, keys in LAW_KEYS.items():
            if law != self.settings["law"]:
                omitted.update(keys)
        return {key: dict(value) if isinstance(value, dict) else value
                for key, value in self.settings.items() if key not in omitted}

    # --- the declaration -----------------------------------------------------------------------

    def _speeds(self) -> Tuple[float, float]:
        """``(w_min, w_max)`` in m s-1."""
        return self.settings["w_min"] / DAY, self.settings["w_max"] / DAY

    def _w_bound(self) -> float:
        """The largest speed of a cell, m s-1."""
        return max(abs(w) for w in self._speeds())

    def _source(self) -> Tuple[str, Optional[str]]:
        """``(stream, variable of the run's output or None)`` of the DIN."""
        stream = self.settings["bgc_stream"]
        return (PRIMARY, self.settings["din_var"]) if stream is None else (stream, None)

    def _described(self) -> str:
        stream, var = self._source()
        return f"din ({f'stream {stream}' if var is None else var})"

    def properties(self):
        """The index, the velocity at that index and the two counters."""
        s0 = self.settings["s0"]
        w_min, w_max = self._speeds()
        count = dict(initial=0, units="1", scope="trajectory")
        return (
            PropertySpec("rs_s", "float64", initial=s0, units="1",
                         long_name="sinking index, 0 nitrate-replete, 1 starved"),
            PropertySpec("rs_w", "float64", initial=w_min + (w_max - w_min) * s0, units="m s-1",
                         long_name="sinking velocity, positive down"),
            PropertySpec(_N_DIN, "int32", long_name="steps with an invalid DIN sample (index "
                         "held)", **count),
            PropertySpec(_N_CROSS, "int32", long_name="steps with |rs_w|·dt above layer_fraction "
                         "times the layer thickness", **count))

    def required_fields(self):
        """The DIN at the step start, from the run's own output or from ``bgc_stream``."""
        stream, var = self._source()
        return (FieldRequirement(stream, "din", "passive_step", source_var=var,
                                 warn_interval_s=self.settings["max_bgc_interval_s"]),)

    def resources(self) -> Resources:
        writes = ["velocity.vertical"]
        if self.settings["bed_outcome"] != "clamp_alive":
            writes.append("boundary.bottom")
        return Resources(writes=writes)

    def boundaries(self) -> Boundaries:
        return Boundaries(surface=Outcome[self.settings["surface_outcome"].upper()],
                          bottom=Outcome[self.settings["bed_outcome"].upper()])

    def backward_policy(self) -> BackwardPolicy:
        """REFUSE: the index depends on the nutrients met before."""
        return BackwardPolicy.REFUSE

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        """The ``update_state`` kernel of the law and the vertical term."""
        law = self.settings["law"]
        inputs = _HEAD + tuple(f"const.{key}" for key in LAW_KEYS[law]) + _TAIL
        return (KernelSpec("update_state", _UPDATE[law], inputs, ("rs_s", "rs_w", _N_DIN, _N_CROSS),
                           statuses=("ALIVE",)),
                KernelSpec("vertical_velocity", rs_w_term, ("rs_w", "time_dir"), ("dw",)))

    # --- before the run --------------------------------------------------------------------------

    def _din_factor(self, context) -> float:
        """The factor of the DIN to mmol m-3: from ``din_units`` when it is set, else from the units
        in effect.  The units are looked up in both cases."""
        units = context.field_units(self._source()[0], "din")
        if self.settings["din_units"] is not None:
            return EXPLICIT_CONC[self.settings["din_units"]]
        if units not in CONC_UNITS:
            raise ValueError(f"the units {units!r} of {self._described()} are not known; valid: "
                             f"set din_units to {' or '.join(EXPLICIT_CONC)}")
        return CONC_UNITS[units]

    def preflight(self, context) -> Preflight:
        """The units and the vertical dimension of the DIN, the guards of the largest speed, the run
        constants and the ``kelp info`` line."""
        s = self.settings
        z_top = float(context.z_levels[0])
        dz = float(context.dz_min(z_top, float(np.max(context.depth))))
        factor = self._din_factor(context)
        if not context.field_has_depth(self._source()[0], "din"):
            raise ValueError(
                f"{self._described()} has no vertical dimension; the module samples it at the "
                "particle's depth and does not spread a surface or column field over the water "
                "column; valid: a 3-D variable")
        w_min, w_max = self._speeds()
        constants = {"w_min": w_min, "w_max": w_max, "tau": s["tau"] * HOUR, "din_f": factor,
                     "layer_fraction": s["guard"]["layer_fraction"]}
        constants.update((key, s[key] * HOUR if key == "tau_r" else s[key])
                         for key in LAW_KEYS[s["law"]])
        substep, outer = self._layer_guards(context, dz)
        return Preflight(substep_guards=substep, outer_guards=outer, constants=constants,
                         notes=(self._note(factor),), metadata={"dz_min_m": dz})

    def _layer_guards(self, context, dz: float):
        """The layer-crossing guards ``(sub-step, outer)`` at the largest speed; none at speed 0."""
        w_bound, fraction = self._w_bound(), self.settings["guard"]["layer_fraction"]
        if w_bound == 0.0 or not math.isfinite(dz):
            return (), ()
        bound = fraction * dz / w_bound
        detail = f"c_w·Δz_min / max(|w_min|, |w_max|) = {fraction:g}·{dz:g} m / {w_bound:g} m/s"
        substep = ((SubstepGuard("layer crossing", bound, "warn", detail),)
                   if context.az_enabled else ())
        return substep, (OuterGuard("layer crossing", bound, f"{detail}; {START_SAMPLE_TEXT}"),)

    def _note(self, factor: float) -> str:
        """The ``kelp info`` line."""
        s = self.settings
        law = (f"k_n {s['k_n']:g}" if s["law"] == "relax" else
               f"n_dep {s['n_dep']:g}, tau_r {s['tau_r']:g} h, s_floor {s['s_floor']:g}")
        stream, var = self._source()
        source = f"stream {stream} role din" if var is None else var
        return (f"law {s['law']}, w {s['w_min']:g} .. {s['w_max']:g} m/d, tau {s['tau']:g} h, "
                f"{law}, s0 {s['s0']:g}; din {source} (factor {float(factor)!r}); guard w_max "
                f"{self._w_bound():g} m/s, layer_fraction {s['guard']['layer_fraction']:g}")

    # --- the run ---------------------------------------------------------------------------------

    def leg_summary(self, arrays: Mapping[str, np.ndarray]) -> Optional[str]:
        """The run-log line with the totals of the two counters so far."""
        n_din, n_cross = (int(np.sum(arrays[name], dtype=np.int64)) for name in (_N_DIN, _N_CROSS))
        return (f"regulated_sinking: {n_din} particle-steps with an invalid DIN sample so far "
                f"(index held), {n_cross} with a layer crossing so far")

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the settings in their own units, the source and factor of the DIN
        (the variable or the stream, never both), the largest speed (m s-1) and the outcomes."""
        s = self.settings
        out: Dict[str, Any] = {key: s[key] for key in ("law", "w_min", "w_max", "tau")
                               + LAW_KEYS[s["law"]] + ("s0",)}
        source = "din_var" if s["bgc_stream"] is None else "bgc_stream"
        out[source] = s[source]
        out.update(din_factor=float(preflight.constants["din_f"]), guard_w_max=self._w_bound(),
                   guard_layer_fraction=s["guard"]["layer_fraction"],
                   surface_outcome=s["surface_outcome"], bed_outcome=s["bed_outcome"],
                   n_sub=int(run.n_sub), dt_sub_s=float(run.dt_sub),
                   dz_min_m=float(preflight.metadata["dz_min_m"]))
        if s["max_bgc_interval_s"] != MAX_BGC_INTERVAL_S:
            out["max_bgc_interval_s"] = s["max_bgc_interval_s"]
        return {f"regulated_sinking_{key}": value for key, value in out.items()}
