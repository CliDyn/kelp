"""Windage: the push of the 10-m wind on the part of a floating object above the water.

The module adds, at every integrator stage, the horizontal velocity term

    du = time_dir · alpha · w(d) · (U10 − u_rel)
    dv = time_dir · alpha · w(d) · (V10 − v_rel)

to the ocean velocity (the ``velocity_add`` hook).  ``alpha`` is the wind
factor, the fraction of the 10-m wind ``(U10, V10)`` the object moves with
(Wagner et al. 2022, Eq. 6: the drift velocity is the current plus ``alpha``
times the wind); ``u_rel = (0, 0)`` for the absolute wind (the default) and
the stage's PHYSICAL ocean velocity ``(u_base, v_base)`` with ``relative_wind:
true``, the wind relative to the water (the relative form of OpenDrift,
``oceandrift.py`` and ``physics_methods.py``, "wind drift factor" with
``relative_wind``).  The ocean model's velocity holds the wind-driven current
of the water, not this push on the object, so the two add.

The weight ``w(d)`` of the depth ``d`` below the sea surface (OpenDrift's
wind drift depth, ``physics_methods.py``):

- ``depth: D`` (metres, default 0.1): ``w = clip(1 − d/D, 0, 1)``, full at the
  surface, falling linearly to zero at ``D``;
- ``depth: surface_only``: ``w = 1`` at ``d <= 0``, else 0;
- in a 2-D run ``w = 1`` (the particle is at the surface; the state's ``z``
  is not read).

In 3-D ``d = max(z, 0)``, the particle's depth itself (not measured from the
mesh's first interface), and ``d = 0`` for a ``SURFACED`` particle.  Where the
wind sample is missing (either component; the driver gives 0 there), the
particle fails with the forcing reason where it would feel the wind
(``alpha·w(d) > 0``); a particle below the taper or with ``alpha = 0`` does
not.  The term is multiplied by ``time_dir``: in a backward run the push is
reversed, while the relative wind subtracts the physical ocean velocity.

Configuration (``modules.windage``)::

    stream: atmos                 # required: a data.aux_streams entry with the roles u10, v10
    wind_factor: 0.03             # required: a fraction in [0, 0.1] (0.03 is 3 %)
    # wind_factor: {source: seed_column, column: 7}   # one value per seed row
    depth: 0.1                    # m in (0, 10], or surface_only
    relative_wind: false
    # stokes_attribution: fitted_without_stokes   # required with the stokes module
    max_forcing_interval_h: 6     # the longest interval between wind records, hours

``stokes_attribution`` (``fitted_with_stokes``, ``fitted_without_stokes``,
``unknown``) says whether the wind factor was fitted to drifter tracks that
already contain the Stokes drift; it is required in a run with the ``stokes``
module (source ``waves``) and refused without it.  A ``stokes`` module with
source ``wind_fraction`` adds the same kind of term and is refused beside
this one.

The kernels are pure scalar functions of :mod:`kelp.api.ops`
(:data:`KERNEL_FUNCTIONS`); the variant (2-D surface, taper or surface only;
absolute or relative) is chosen once, by :meth:`Windage.for_run`.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
import warnings
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, Preflight, PropertySpec,
                      Resources, RunShape)

__all__ = ["KERNEL_FUNCTIONS", "MODULE_ID", "Windage", "init_wind_factor",
           "windage_2d_absolute", "windage_2d_relative", "windage_surface_only_absolute",
           "windage_surface_only_relative", "windage_taper_absolute", "windage_taper_relative"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["windage"])
MODULE_ID = 35


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------

def _depth(z, status):
    """The depth below the sea surface: ``max(z, 0)``, and 0 for a ``SURFACED`` particle (6)."""
    return ops.select(status == 6, 0.0, ops.maximum(z, 0.0))   # 6 = SURFACED


def _taper(d, depth_m):
    """The taper weight ``clip(1 − d/D, 0, 1)`` (OpenDrift, ``physics_methods.py``)."""
    return ops.clip(1.0 - d / depth_m, 0.0, 1.0)


def _surface_only(d):
    """The weight of ``surface_only``: 1 at the surface (``d <= 0``), else 0."""
    return ops.select(d <= 0.0, 1.0, 0.0)


def _term(time_dir, w, du_wind, dv_wind, u10_ok, v10_ok, alpha):
    """``(du, dv, fail)``: ``time_dir·alpha·w`` times the wind vector ``(du_wind, dv_wind)``
    (absolute, or relative to the water); ``fail = 1`` where either wind component is
    missing and the particle would feel the wind (``alpha·w > 0``)."""
    ok = (u10_ok != 0) & (v10_ok != 0)
    f = alpha * w * time_dir
    return (f * du_wind, f * dv_wind, ops.select((ok == 0) & (alpha * w > 0.0), 1, 0))


def windage_2d_absolute(time_dir, u10, v10, u10_ok, v10_ok, alpha):
    """The term of a 2-D run (``w = 1``) with the absolute wind (Wagner et al. 2022, Eq. 6)."""
    return _term(time_dir, 1.0, u10, v10, u10_ok, v10_ok, alpha)


def windage_2d_relative(time_dir, u_base, v_base, u10, v10, u10_ok, v10_ok, alpha):
    """The term of a 2-D run (``w = 1``) with the wind relative to the physical ocean velocity
    of the stage (OpenDrift's ``relative_wind``)."""
    return _term(time_dir, 1.0, u10 - u_base, v10 - v_base, u10_ok, v10_ok, alpha)


def windage_taper_absolute(time_dir, z, status, u10, v10, u10_ok, v10_ok, alpha, depth_m):
    """The term with the taper ``clip(1 − d/depth_m, 0, 1)`` and the absolute wind."""
    w = _taper(_depth(z, status), depth_m)
    return _term(time_dir, w, u10, v10, u10_ok, v10_ok, alpha)


def windage_taper_relative(time_dir, z, status, u_base, v_base, u10, v10, u10_ok, v10_ok,
                           alpha, depth_m):
    """The term with the taper ``clip(1 − d/depth_m, 0, 1)`` and the relative wind."""
    w = _taper(_depth(z, status), depth_m)
    return _term(time_dir, w, u10 - u_base, v10 - v_base, u10_ok, v10_ok, alpha)


def windage_surface_only_absolute(time_dir, z, status, u10, v10, u10_ok, v10_ok, alpha):
    """The term at the sea surface only (``d <= 0``) with the absolute wind."""
    w = _surface_only(_depth(z, status))
    return _term(time_dir, w, u10, v10, u10_ok, v10_ok, alpha)


def windage_surface_only_relative(time_dir, z, status, u_base, v_base, u10, v10, u10_ok,
                                  v10_ok, alpha):
    """The term at the sea surface only (``d <= 0``) with the relative wind."""
    w = _surface_only(_depth(z, status))
    return _term(time_dir, w, u10 - u_base, v10 - v_base, u10_ok, v10_ok, alpha)


def init_wind_factor(column_value):
    """``wind_factor`` of the ``seed_column`` source: the particle's value in the seed file's
    column."""
    return column_value


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (windage_2d_absolute, windage_2d_relative, windage_taper_absolute,
                    windage_taper_relative, windage_surface_only_absolute,
                    windage_surface_only_relative, init_wind_factor)

#: (depth form, relative wind) -> the velocity_add kernel
_KERNELS = {
    ("surface", False): windage_2d_absolute,
    ("surface", True): windage_2d_relative,
    ("taper", False): windage_taper_absolute,
    ("taper", True): windage_taper_relative,
    ("surface_only", False): windage_surface_only_absolute,
    ("surface_only", True): windage_surface_only_relative,
}


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

#: the keys of the section
KEYS = ("stream", "wind_factor", "depth", "relative_wind", "stokes_attribution",
        "max_forcing_interval_h")
STOKES_ATTRIBUTIONS = ("fitted_with_stokes", "fitted_without_stokes", "unknown")
#: the largest wind factor (a fraction, not a percent)
WIND_FACTOR_MAX = 0.1
#: the deepest taper depth, m
DEPTH_MAX = 10.0
DEFAULT_DEPTH = 0.1
DEFAULT_MAX_FORCING_INTERVAL_H = 6.0
_SEED_COLUMN_MIN = 7
_STREAM_VALID = "valid: the name of a data.aux_streams entry with the roles u10 and v10"
_FACTOR_VALID = "valid: a fraction in [0, 0.1] (0.03 is 3 %)"
_COLUMN_VALID = "valid: an integer >= 7 (columns 1-6 are the seed file's own)"
_DEPTH_VALID = "valid: a finite depth in m with 0 < depth <= 10, or surface_only"
_INTERVAL_VALID = "valid: a finite number of hours > 0"
_LAYER_TEXT = ("the wind drag acts at the surface; this 2-D run tracks layer {layer} "
               "(mode.sigma_layer); valid: mode.sigma_layer null or 0")
_MEAN_TEXT = ("the wind drag acts at the surface; this 2-D run asks for the vertical mean "
              "(mode.sigma_mean: true); valid: mode.sigma_mean false")
_ATTRIBUTION_REQUIRED = ("stokes_attribution is required with the stokes module: a wind factor "
                         "fitted to drifter tracks may already contain the Stokes drift; valid: "
                         + ", ".join(STOKES_ATTRIBUTIONS))
_WIND_FRACTION_PAIR = ("the stokes module with source wind_fraction adds a fixed fraction of "
                       "the 10-m wind along the wind, the same term as windage; use one of the "
                       "two")


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(value) -> Optional[float]:
    """A finite real number (int or float, NumPy's included) as a float; None for a boolean, a
    value that is not a real number, or a value that is not finite."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _integer(value) -> Optional[int]:
    """An integer (NumPy's included) as an int; None for a boolean or any other value."""
    if _is_bool(value) or not isinstance(value, numbers.Integral):
        return None
    return int(value)


def _unknown(where: str, raw: Mapping, valid) -> None:
    unknown = sorted(str(k) for k in raw if k not in valid)
    if unknown:
        raise ValueError(f"{where}unknown key{'s' if len(unknown) > 1 else ''} "
                         f"{', '.join(unknown)}; valid: {', '.join(valid)}")


def _parse_wind_factor(raw) -> Tuple[str, Any]:
    """``("constant", alpha)`` or ``("seed_column", k)``."""
    if isinstance(raw, Mapping):
        if "source" not in raw:
            raise ValueError("wind_factor.source is required; valid: seed_column")
        source = raw["source"]
        if not (isinstance(source, str) and source == "seed_column"):
            raise ValueError(f"wind_factor.source: {source!r}; valid: seed_column")
        _unknown("wind_factor: ", raw, ("source", "column"))
        if "column" not in raw:
            raise ValueError(f"wind_factor.column is required; {_COLUMN_VALID}")
        column = _integer(raw["column"])
        if column is None or column < _SEED_COLUMN_MIN:
            raise ValueError(f"wind_factor.column: {raw['column']!r}; {_COLUMN_VALID}")
        return "seed_column", column
    alpha = _real(raw)
    if alpha is None or not 0.0 <= alpha <= WIND_FACTOR_MAX:
        raise ValueError(f"wind_factor: {raw!r}; {_FACTOR_VALID}, not a percent")
    return "constant", alpha


def _parse_depth(raw) -> Any:
    """A float in ``(0, 10]`` or the string ``"surface_only"``."""
    if isinstance(raw, str) and raw == "surface_only":
        return raw
    depth = _real(raw)
    if depth is None or not 0.0 < depth <= DEPTH_MAX:
        raise ValueError(f"depth: {raw!r}; {_DEPTH_VALID}")
    return depth


#: the modules that never lift a particle
_NO_LIFT = ("windage", "stokes", "sea_ice", "bgc_traits", "regulated_sinking")


def _brought_up(modules: Mapping[str, Mapping[str, Any]]) -> bool:
    """A module of the run may bring the particles to the surface or keep them there: any but
    :data:`_NO_LIFT` and a ``buoyancy`` whose one speed is not upward."""
    for name, settings in modules.items():
        w = settings.get("w_sink") if name == "buoyancy" else None
        sinks = w is not None and w.get("source") == "constant" and w["value"] >= 0.0
        if name not in _NO_LIFT and not sinks:
            return True
    return False


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class Windage:
    """The wind's push on a floating object, ``alpha`` times the 10-m wind, tapered with depth
    (the module docstring has the settings and the equations)."""
    name = "windage"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, stream: str, source: str, factor: Any, depth: Any, relative_wind: bool,
                 max_forcing_interval_h: float, stokes_attribution: Optional[str] = None,
                 form: Optional[str] = None) -> None:
        self.stream = stream
        #: ``constant`` or ``seed_column``
        self.source = source
        #: alpha (constant source) or the 1-based seed column (seed_column source)
        self.factor = factor
        #: the taper depth D in m, or ``"surface_only"``
        self.depth = depth
        self.relative_wind = bool(relative_wind)
        self.max_forcing_interval_h = float(max_forcing_interval_h)
        self.stokes_attribution = stokes_attribution
        #: the depth form of the run (``surface``, ``taper``, ``surface_only``), set by for_run
        self.form = form

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Windage":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        _unknown("", raw, KEYS)
        stream = raw.get("stream")
        if stream is None:
            raise ValueError(f"stream is required; {_STREAM_VALID}")
        if not isinstance(stream, str) or not stream:
            raise ValueError(f"stream: {stream!r}; {_STREAM_VALID}")
        if "wind_factor" not in raw:
            raise ValueError(f"wind_factor is required; {_FACTOR_VALID}, or {{source: "
                             "seed_column, column: k} with k >= 7")
        source, factor = _parse_wind_factor(raw["wind_factor"])
        depth = _parse_depth(raw["depth"]) if "depth" in raw else DEFAULT_DEPTH
        relative = raw.get("relative_wind", False)
        if not _is_bool(relative):
            raise ValueError(f"relative_wind: {relative!r}; valid: true or false")
        attribution = None
        if "stokes_attribution" in raw:
            attribution = raw["stokes_attribution"]
            if not (isinstance(attribution, str) and attribution in STOKES_ATTRIBUTIONS):
                raise ValueError(f"stokes_attribution: {attribution!r}; valid: "
                                 f"{', '.join(STOKES_ATTRIBUTIONS)}")
        interval = DEFAULT_MAX_FORCING_INTERVAL_H
        if "max_forcing_interval_h" in raw:
            interval = _real(raw["max_forcing_interval_h"])
            if interval is None or not interval > 0.0:
                raise ValueError(f"max_forcing_interval_h: {raw['max_forcing_interval_h']!r}; "
                                 f"{_INTERVAL_VALID}")
        return cls(stream, source, factor, depth, bool(relative), interval, attribution)

    def canonical_config(self) -> Dict[str, Any]:
        """The parsed settings (numbers as floats; ``stokes_attribution`` only when set)."""
        if self.source == "seed_column":
            factor: Any = {"source": "seed_column", "column": int(self.factor)}
        else:
            factor = float(self.factor)
        out: Dict[str, Any] = {
            "stream": self.stream,
            "wind_factor": factor,
            "depth": self.depth if isinstance(self.depth, str) else float(self.depth),
            "relative_wind": self.relative_wind,
            "max_forcing_interval_h": self.max_forcing_interval_h,
        }
        if self.stokes_attribution is not None:
            out["stokes_attribution"] = self.stokes_attribution
        return out

    def for_run(self, shape: RunShape) -> "Windage":
        """A copy holding the run's depth form: ``surface`` in a 2-D run (refused with a
        ``mode.sigma_layer`` other than null or 0 and with ``mode.sigma_mean``), else
        ``taper`` or ``surface_only`` from ``depth``."""
        if shape.vertical == "2d":
            if shape.sigma_layer not in (None, 0):
                raise ValueError(_LAYER_TEXT.format(layer=shape.sigma_layer))
            if shape.sigma_mean:
                raise ValueError(_MEAN_TEXT)
            form = "surface"
        else:
            form = "surface_only" if isinstance(self.depth, str) else "taper"
        return type(self)(self.stream, self.source, self.factor, self.depth, self.relative_wind,
                          self.max_forcing_interval_h, self.stokes_attribution, form)

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        """``wind_factor`` (float64, not written) with the ``seed_column`` source, else none."""
        if self.source != "seed_column":
            return ()
        return (PropertySpec("wind_factor", "float64", initial=0.0, units="1",
                             long_name="windage factor (fraction of the 10-m wind)",
                             to_write=False),)

    def required_fields(self):
        """The 10-m wind vector ``u10`` / ``v10`` of the stream, sampled at every stage."""
        return (FieldRequirement(self.stream, "u10", "active_stage", north="v10", units="m s-1",
                                 max_interval_s=3600.0 * self.max_forcing_interval_h),)

    def resources(self) -> Resources:
        return Resources(writes=("velocity.add",))

    def backward_policy(self) -> BackwardPolicy:
        """ALLOW: the term is multiplied by ``time_dir``."""
        return BackwardPolicy.ALLOW

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        """The ``velocity_add`` kernel of the depth form and the wind form, with ``alpha`` the
        constant ``const.alpha`` or the property ``wind_factor``; with the ``seed_column``
        source also the ``init_particles`` kernel :func:`init_wind_factor`."""
        if self.form is None:
            raise RuntimeError("modules.windage: kernels() before for_run(); the depth form "
                               "depends on the run")
        alpha = "wind_factor" if self.source == "seed_column" else "const.alpha"
        inputs: Tuple[str, ...] = ("time_dir",)
        if self.form != "surface":
            inputs += ("z", "status")
        if self.relative_wind:
            inputs += ("u_base", "v_base")
        inputs += ("field.u10", "field.v10", "field_ok.u10", "field_ok.v10", alpha)
        if self.form == "taper":
            inputs += ("const.depth_m",)
        out: Tuple[KernelSpec, ...] = (
            KernelSpec("velocity_add", _KERNELS[(self.form, self.relative_wind)], inputs,
                       ("du", "dv", "fail")),)
        if self.source == "seed_column":
            out += (KernelSpec("init_particles", init_wind_factor,
                               (f"seed_column_{int(self.factor)}",), ("wind_factor",)),)
        return out

    # --- before the run --------------------------------------------------------------------------

    def preflight(self, context) -> Preflight:
        """The range of the seed column's values, the rules beside the ``stokes`` module, and the
        run constants ``alpha`` (constant source) and ``depth_m`` (taper)."""
        if self.source == "seed_column":
            k = int(self.factor)
            values = np.asarray(context.seed_column(k), dtype=np.float64)
            bad = np.flatnonzero((values < 0.0) | (values > WIND_FACTOR_MAX))
            if bad.size:
                first = int(bad[0])
                raise ValueError(f"wind_factor (seed column {k}): {bad.size} particles outside "
                                 f"[0, 0.1], the first at seed row {first + 1} "
                                 f"({float(values[first])!r}); valid: fractions (0.03 is 3 %)")
        stokes = context.modules.get("stokes")
        if stokes is not None:
            if stokes.get("source") == "wind_fraction":
                raise ValueError(_WIND_FRACTION_PAIR)
            if self.stokes_attribution is None:
                raise ValueError(_ATTRIBUTION_REQUIRED)
        elif self.stokes_attribution is not None:
            raise ValueError(f"stokes_attribution: {self.stokes_attribution} has no effect "
                             "without the stokes module; remove it")
        constants: Dict[str, float] = {}
        if self.source == "constant":
            constants["alpha"] = float(self.factor)
        if self.form == "taper":
            constants["depth_m"] = float(self.depth)
        self._warn_below(context)
        return Preflight(constants=constants)

    def _warn_below(self, context) -> None:
        """Warn in a 3-D run in which nothing brings or keeps the particles at the surface: the
        seeds lie below the wind's depth, or the vertical mixing or the vertical velocity takes
        them down."""
        if self.form == "surface" or _brought_up(context.modules):
            return
        z = np.asarray(context.release_z, dtype=np.float64)
        surface_only = self.form == "surface_only"
        below = int(np.count_nonzero(z > 0.0 if surface_only else z >= float(self.depth)))
        reach = "at the surface (z = 0)" if surface_only else f"in the top {self.depth:g} m"
        if below:
            warnings.warn(f"modules.windage: {below} of {z.size} seeds lie below the reach of the "
                          f"wind, which acts only {reach}, and no module of the run lifts them: "
                          "they drift with the current alone; valid: "
                          "modules.buoyancy with a w_sink below 0 and surface_outcome: "
                          "to_surfaced, or a 2-D run", UserWarning,
                          stacklevel=3)
        if context.az_enabled:
            warnings.warn("modules.windage: the vertical diffusion mixes the particles down and "
                          f"the wind acts only {reach}, so the objects do not float and feel "
                          "little wind; valid: modules.buoyancy with a w_sink below 0 and "
                          "surface_outcome: to_surfaced, numerics.diffusion.az_enabled: false, or "
                          "a 2-D run", UserWarning,
                          stacklevel=3)
        elif below < z.size:
            warnings.warn("modules.windage: nothing keeps the particles at the surface: the "
                          "vertical velocity of the water takes them a few centimetres down, and "
                          f"the wind acts only {reach}; valid: modules.buoyancy with a w_sink "
                          "below 0 and surface_outcome: to_surfaced, or a 2-D run", UserWarning,
                          stacklevel=3)

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the stream, the wind factor and its source, the depth form (and
        the taper depth), the relative wind as 0 or 1, the forcing interval limit in seconds and,
        when set, the Stokes attribution."""
        seed = self.source == "seed_column"
        out: Dict[str, Any] = {
            "windage_stream": self.stream,
            "windage_wind_factor_source": self.source,
            "windage_wind_factor": int(self.factor) if seed else float(self.factor),
            "windage_depth_form": self.form,
        }
        if self.form == "taper":
            out["windage_taper_depth_m"] = float(self.depth)
        out["windage_relative_wind"] = 1 if self.relative_wind else 0
        out["windage_max_forcing_interval_s"] = 3600.0 * self.max_forcing_interval_h
        if self.stokes_attribution is not None:
            out["windage_stokes_attribution"] = self.stokes_attribution
        return out
