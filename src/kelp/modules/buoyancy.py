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
    guard:
      layer_fraction: 0.5         # c_w in (0, 1]
    seed: 7                       # optional; default numerics.diffusion.seed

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

Before any output the module checks the run (its ``preflight``): an
absorbing surface needs the top interface at 0 m; a warning names the
particles faster than 0.1 m/s; the layer-crossing guards
``max|w_sink|·dt_sub <= c_w·Δz_min`` (with the vertical diffusion kick) and
``max|w_sink|·|dt| <= c_w·Δz_min`` warn when the step is too long, naming,
for a source whose values differ per particle, how many particles are too
fast.  The kernels are pure scalar functions of :mod:`kelp.api.ops`
(:data:`KERNEL_FUNCTIONS`).

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
import warnings
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, Boundaries, KernelSpec, OuterGuard, Outcome, Preflight,
                      PropertySpec, Resources, SubstepGuard)

__all__ = ["Buoyancy", "KERNEL_FUNCTIONS", "MODULE_ID", "init_w_column", "init_w_constant",
           "init_w_lognormal", "init_w_normal", "init_w_uniform", "reentrain", "w_term"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["buoyancy"]): the low 16 bits of its draws' codes
MODULE_ID = 32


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


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (init_w_constant, init_w_column, init_w_uniform, init_w_normal,
                    init_w_lognormal, w_term, reentrain)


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
KEYS = ("w_sink", "surface_outcome", "bed_outcome", "guard", "seed", "reentrain")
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
#: the one status proposal of re-entrainment: (ALIVE, NONE)
_REENTRAIN_PROPOSALS = ((1, 0),)
_TAU_VALID = "valid: a finite number of seconds > 0"
_DEPTH_VALID = "valid: [d1, d2] in m with 0 <= d1 < d2"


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


def _parse_w_sink(raw) -> Tuple[str, Dict[str, Any]]:
    valid_sources = ", ".join(SOURCES)
    raw = _mapping("w_sink", raw, f"a mapping with source ({valid_sources}) and its parameters")
    if "source" not in raw:
        raise ValueError(f"w_sink.source is required; valid: {valid_sources}")
    source = raw["source"]
    if source == "per_group":
        raise ValueError("w_sink.source: per_group: KELP has no release groups; valid: "
                         "seed_column (one value per seed row), or " + valid_sources)
    if not isinstance(source, str) or source not in SOURCES:
        raise ValueError(f"w_sink.source: {source!r}; valid: {valid_sources}")
    names = SOURCES[source]
    _unknown(f"w_sink ({source}): ", raw, ("source",) + names)
    params: Dict[str, Any] = {}
    for name in names:
        key = f"w_sink.{name}"
        if name not in raw:
            raise ValueError(f"{key} is required with source {source}; valid: "
                             f"{', '.join(names)}")
        if name == "column":
            column = _integer(key, raw[name], f"an integer >= {_SEED_COLUMN_MIN} (columns 1-6 "
                              "are the seed file's own)")
            if column < _SEED_COLUMN_MIN:
                raise ValueError(f"{key}: {column}; valid: an integer >= {_SEED_COLUMN_MIN} "
                                 "(columns 1-6 are the seed file's own)")
            params[name] = column
        else:
            params[name] = _real(key, raw[name])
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
    if "f" in raw:
        raise ValueError("guard.f: the diffusion guard belongs to the vertical diffusion kick; "
                         "valid: the core key numerics.diffusion.az_guard_f")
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


def _parse_seed(value) -> Optional[int]:
    if value is None:
        return None
    seed = _integer("seed", value, "an integer in [0, 2**64)")
    if not 0 <= seed < _SEED_LIMIT:
        raise ValueError(f"seed: {seed}; valid: an integer in [0, 2**64)")
    return seed


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class Buoyancy:
    """Settling or rising particles: a per-particle ``w_sink`` (m/s, positive down) set at release,
    and the outcomes at the sea surface and the bed (the module docstring has the settings)."""
    name = "buoyancy"
    version = "1"
    module_id = MODULE_ID

    def __init__(self, source: str, params: Mapping[str, Any], surface_outcome: str,
                 bed_outcome: str, layer_fraction: float, seed: Optional[int],
                 reentrain: Optional[Tuple[float, float, float]] = None) -> None:
        self.source = source
        self.params = dict(params)
        self.surface_outcome = surface_outcome
        self.bed_outcome = bed_outcome
        self.layer_fraction = float(layer_fraction)
        self.seed = seed
        #: ``(tau, d1, d2)`` of re-entrainment, or None (off)
        self.reentrain = reentrain
        self._dz_min = math.nan

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "Buoyancy":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        if "dt_vert" in raw:
            raise ValueError("dt_vert: the sub-step of the vertical diffusion kick is a core "
                             "setting; valid: the core key numerics.diffusion.az_dt_sub_max")
        _unknown("", raw, KEYS)
        source, params = _parse_w_sink(raw.get("w_sink"))
        surface = _outcome(raw, "surface_outcome", SURFACE_OUTCOMES)
        bed = _outcome(raw, "bed_outcome", BED_OUTCOMES)
        entrain = _parse_reentrain(raw.get("reentrain"))
        if entrain is not None and surface != "to_surfaced":
            raise ValueError("reentrain: needs surface_outcome: to_surfaced; valid: "
                             "surface_outcome: to_surfaced, or leave reentrain out")
        return cls(source, params, surface, bed, _parse_guard(raw.get("guard")),
                   _parse_seed(raw.get("seed")), entrain)

    def canonical_config(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "w_sink": {"source": self.source, **self.params},
            "surface_outcome": self.surface_outcome,
            "bed_outcome": self.bed_outcome,
            "guard": {"layer_fraction": self.layer_fraction},
        }
        if self.seed is not None:
            out["seed"] = self.seed
        if self.reentrain is not None:
            tau, d1, d2 = self.reentrain
            out["reentrain"] = {"tau": tau, "depth": [d1, d2]}
        return out

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        return (PropertySpec("w_sink", "float64", initial=0.0, units="m s-1",
                             long_name="settling velocity, positive down"),)

    def required_fields(self):
        return ()

    def resources(self) -> Resources:
        writes = ["velocity.vertical"]
        if self.surface_outcome != "clamp_alive":
            writes.append("boundary.surface")
        if self.bed_outcome != "clamp_alive":
            writes.append("boundary.bottom")
        if self.reentrain is not None:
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
        """``init_draw`` (0) for a drawing source, ``entrain`` (1) with ``reentrain``."""
        streams = {"init_draw": 0} if self.source in DRAWING_SOURCES else {}
        if self.reentrain is not None:
            streams["entrain"] = 1
        return streams

    def kernels(self):
        """The init kernel of the source, the term ``w_sink * time_dir`` and, with
        ``reentrain``, the ``post_step`` kernel :func:`reentrain`."""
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
        return out

    def boundaries(self) -> Boundaries:
        return Boundaries(surface=Outcome[self.surface_outcome.upper()],
                          bottom=Outcome[self.bed_outcome.upper()])

    def proposals(self):
        """``((ALIVE, NONE),)`` with ``reentrain``, else none."""
        return _REENTRAIN_PROPOSALS if self.reentrain is not None else ()

    # --- before the run --------------------------------------------------------------------------

    def _constants(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.source != "seed_column":
            out.update((p, float(self.params[p])) for p in SOURCES[self.source])
        if self.reentrain is not None:
            out.update(zip(("tau", "d1", "d2"), self.reentrain))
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

    def preflight(self, context) -> Preflight:
        """The checks before any output, the guards and the run constants of the source."""
        z_levels = context.z_levels
        if (self.surface_outcome == "to_surfaced" and z_levels is not None
                and np.asarray(z_levels).size and float(z_levels[0]) != 0.0):
            raise ValueError(f"surface_outcome: to_surfaced needs the sea surface at the top "
                             f"interface (z_levels[0] = 0); the mesh's z_levels[0] is "
                             f"{float(z_levels[0]):g} m; valid: clamp_alive, or a mesh whose "
                             "first interface is 0")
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
        z_top = float(z_levels[0]) if z_levels is not None and np.asarray(z_levels).size else 0.0
        depth = np.asarray(context.depth, dtype=np.float64)
        dz = float(context.dz_min(z_top, float(depth.max()) if depth.size else z_top))
        self._dz_min = dz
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
            outer = (OuterGuard("layer crossing", bound, detail, particle_bounds=per_particle),)
        return Preflight(n_sub=1, substep_guards=substep, outer_guards=outer,
                         constants=self._constants())

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the outcomes, the source and its parameters, with
        ``reentrain`` its ``tau`` and depth interval, the run's sub-steps, ``c_w`` and the
        mesh-wide ``Δz_min`` (none depends on the particles)."""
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
        out.update({
            "buoyancy_n_sub": int(run.n_sub),
            "buoyancy_dt_sub_s": float(run.dt_sub),
            "buoyancy_guard_layer_fraction": self.layer_fraction,
            "buoyancy_dz_min_m": float(self._dz_min),
        })
        return out
