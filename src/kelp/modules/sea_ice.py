"""Sea ice, pure-ice mode: particles that drift with the sea-ice velocity.

The ice velocity is the run's primary 2-D field (``mode.var_u``,
``mode.var_v``).  The module asks the core to interpolate it with a
concentration mask: a field requirement on ``conc_var`` with the evaluator
``masked_uv`` and the floor ``conc_floor`` (stencil nodes with less ice, or
with no finite value, do not take part; the default 0.01 is the ice
threshold of the FESIM sea-ice model).  The core moves the particles, marks
a step whose stage found no ice node in its element (``ice_all_masked``) or
that ended outside the mesh (``ice_outside``), and evaluates, after the
beaching hook, the concentration ``A_p`` and the ice speed at the
particle's end-of-step position.  This module's one ``post_step`` kernel,
:func:`sea_ice_post`, then applies the rules below and proposes the status
changes, which the core settles with every other proposal of the step.

Configuration (``modules.sea_ice``)::

    mode: pure                  # the only mode of this version
    conc_var: a_ice             # required: the concentration variable
    conc_floor: 0.01            # mask floor, 0 < conc_floor <= conc_min
    conc_min: 0.15              # ice end threshold, conc_floor <= conc_min < 1
    min_ice_free_steps: 1       # N, an integer >= 1
    landfast: false             # the LANDFAST state (the keys below need it)
    # u_fast: 0.01              # m/s, > 0
    # A_fast: 0.85              # conc_min <= A_fast < 1
    # n_fast: null              # steps; null: ceil(7 d / |dt|)
    # release_steps: 1          # an integer >= 1
    # landfast_gate: coastal_element   # coastal_element | depth | none
    # depth_max: 25.0           # m, > 0; with landfast_gate: depth only
    year_class: false           # count the summer minima survived

**The ice end.**  A particle ``ALIVE`` or ``BEACHED`` counts the step
ends at which ``A_p`` is below ``conc_min`` or not finite
(``ice_free_streak``; ``A_p = conc_min`` is ice); the count resets at the
first step end with ice, and the particle becomes ``RETIRED`` with the
reason ``ICE_ABSENT`` when it reaches ``min_ice_free_steps``.  A step whose
stage found no ice node ends the particle at once, at its step-start
position (``ice_end_kind`` 2), whatever ``min_ice_free_steps`` is.  A step
that ended outside the mesh (also when ``beaching.on_failure`` then strands
the particle) neither counts nor resets the streak: an exit and an ice end
stay apart.  The end is recorded once per trajectory: ``ice_end_n`` (the
step-boundary index of the end, on the run's global step grid: ``g + 1``
for an end after the stop test in step ``g``, ``g`` for an all-masked
end), ``ice_end_kind`` (1 threshold, 2 all-masked) and ``ice_end_conc``
(``A_p`` at the end, at the step start for an all-masked end; NaN where
no stencil node is finite).  In a backward run the end means the ice
formed there.

**LANDFAST** (``landfast: true``).  Following the slow, packed ice proxy
of landfast ice (Laliberte et al. 2018: weekly concentration above 85 %
and speed below 1 cm/s), a particle that is ``ALIVE`` at the step start,
moves through a clean step (no all-masked or outside stage) and sits in
slow, packed ice (ice speed ``< u_fast``, ``A_p >= A_fast``) inside the
gate counts ``landfast_streak``; at ``n_fast`` consecutive steps it becomes
``BEACHED`` with the reason ``LANDFAST`` at its post-step position, which
the core then holds.  The gate is the beaching layer's coastal element
(``coastal_element``), the bed depth at the nearest node at most
``depth_max`` (``depth``), or none.  A particle the beaching layer strands
in the same step enters too (``BEACHED`` / ``NONE`` becomes ``LANDFAST``).
A ``LANDFAST`` particle is released (``ALIVE``) once the ice at its anchor
moves at ``u_fast`` or faster for ``release_steps`` consecutive steps;
coastal resuspension does not release it, and the ice end applies at the
anchor.  ``landfast_entries`` counts the entries; ``landfast_first_n``,
``landfast_first_lon`` and ``landfast_first_lat`` hold the first (the
geographic position).

**Year class** (``year_class: true``).  In a forward run ``year_class``
grows by one in each step whose interval ``(t_start, t_end]`` holds
15 September 00:00 (geographic latitude >= 0) or 15 March 00:00 (south),
the dates of the first-year ice area of the CICE sea-ice model, in the
calendar of the forcing time axis; 0 is first-year ice at release.  A
step that ends the particle as all-masked does not count it; a backward
run leaves it at 0.

The calendar inputs need a time axis with a calendar epoch (``seconds
since ...``): a run on an axis without one is refused before any output.
Every property is checkpointed; the 1-D summaries (``ice_end_*``, and with
the features on ``landfast_entries``, ``landfast_first_*``, ``year_class``)
are written once per trajectory.

This module imports only :mod:`kelp.api`, NumPy and the standard library.
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from kelp.api import ops
from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, ParticleStatus,
                      Preflight, PropertySpec, Resources, StatusReason)

__all__ = ["KERNEL_FUNCTIONS", "MODULE_ID", "SeaIce", "sea_ice_post"]

#: the module id (kelp.api.ids.BUILTIN_MODULE_IDS["sea_ice"])
MODULE_ID = 34

# status and reason codes the kernel reads and proposes (kelp.api.ParticleStatus, StatusReason)
NO_CHANGE = 0
ALIVE = 1
BEACHED = 2
RETIRED = 8
REASON_NONE = 0
ICE_ABSENT = 5
LANDFAST = 9
#: 15 September and 15 March 00:00 as 100*month + day
YEAR_CLASS_NORTH = 915.0
YEAR_CLASS_SOUTH = 315.0


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------

def sea_ice_post(g, time_dir, status0, status, reason, ice_conc, ice_conc_ok, ice_conc0,
                 ice_conc0_ok, ice_speed, ice_all_masked, ice_outside, coastal, depth_nn,
                 lon_geo, lat_geo, cal_md0, cal_md, cal_dyear, s, c, r, e, y, conc_min, n_free,
                 landfast, u_fast, a_fast, n_fast, n_release, gate, depth_max, yc_on):
    """The ``post_step`` rules of one particle: the ice end, LANDFAST entry and release,
    and the year class.

    ``s``, ``c``, ``r``, ``e``, ``y`` are ``ice_free_streak``,
    ``landfast_streak``, ``release_streak``, ``landfast_entries`` and
    ``year_class``; the constants are those of :meth:`SeaIce.preflight`
    (``gate``: 0 none, 1 coastal element, 2 depth).  Returns the proposal
    ``(status, reason)`` and the writes, in the order of the kernel's
    outputs: the five properties above, ``mask.end``, ``ice_end_n``,
    ``ice_end_kind``, ``mask.end_conc``, ``ice_end_conc``, ``mask.first``,
    ``landfast_first_n``, ``landfast_first_lon``, ``landfast_first_lat``.
    """
    f_act = ops.select((status == ALIVE) | (status == BEACHED), 1.0, 0.0)
    f_am = f_act * ops.select(ice_all_masked > 0.5, 1.0, 0.0)
    # not ok counts as ice-free; conc_min itself is ice
    f_ice = ops.select((ice_conc_ok > 0.5) & (ice_conc >= conc_min), 1.0, 0.0)
    # a step that ended outside is not an ice step: the streak holds
    f_out = ops.select(ice_outside > 0.5, 1.0, 0.0)
    s1 = ops.select((f_act > 0.5) & (f_out < 0.5), ops.select(f_ice > 0.5, 0.0, s + 1.0), s)
    f_thr = f_act * (1.0 - f_am) * (1.0 - f_out) * ops.select(s1 >= n_free, 1.0, 0.0)
    f_end = ops.maximum(f_am, f_thr)
    # LANDFAST entry: ALIVE at the step start, a clean step, ALIVE or stranded in this step
    f_ok = ops.select((ice_outside < 0.5) & (ice_all_masked < 0.5), 1.0, 0.0)
    f_cand = ops.select((status0 == ALIVE)
                        & ((status == ALIVE) | ((status == BEACHED) & (reason == REASON_NONE))),
                        1.0, 0.0)
    f_al = landfast * f_ok * f_cand * (1.0 - f_end)
    f_gate = ops.select(gate < 0.5, 1.0,
                        ops.select(gate < 1.5, ops.select(coastal > 0.5, 1.0, 0.0),
                                   ops.select(depth_nn <= depth_max, 1.0, 0.0)))
    f_slow = f_gate * ops.select((ice_speed < u_fast) & (ice_conc_ok > 0.5)
                                 & (ice_conc >= a_fast), 1.0, 0.0)
    c1 = f_al * ops.select(f_slow > 0.5, c + 1.0, 0.0)
    f_ent = f_al * ops.select(c1 >= n_fast, 1.0, 0.0)
    # release, at the anchor
    f_fast = (1.0 - f_end) * ops.select((status == BEACHED) & (reason == LANDFAST), 1.0, 0.0)
    r1 = f_fast * ops.select(ice_speed >= u_fast, r + 1.0, 0.0)
    f_rel = f_fast * ops.select(r1 >= n_release, 1.0, 0.0)
    # year class: forward, not on an all-masked end; the crossing of (t_start, t_end]
    x = ops.select(lat_geo >= 0.0, YEAR_CLASS_NORTH, YEAR_CLASS_SOUTH)
    f_x = ops.select((cal_dyear > 1.5)
                     | ((cal_dyear > 0.5) & (cal_dyear < 1.5) & ((cal_md0 < x) | (cal_md >= x)))
                     | ((cal_dyear < 0.5) & (cal_md0 < x) & (cal_md >= x)), 1.0, 0.0)
    f_fwd = ops.select(time_dir > 0.0, 1.0, 0.0)
    y1 = y + yc_on * f_fwd * f_act * (1.0 - f_am) * f_x
    status_out = ops.select(f_end > 0.5, RETIRED,
                            ops.select(f_ent > 0.5, BEACHED,
                                       ops.select(f_rel > 0.5, ALIVE, NO_CHANGE)))
    reason_out = ops.select(f_end > 0.5, ICE_ABSENT,
                            ops.select(f_ent > 0.5, LANDFAST, REASON_NONE))
    end_conc_ok = ops.select(f_am > 0.5, ice_conc0_ok, ice_conc_ok)
    return (status_out, reason_out,
            s1,                                               # ice_free_streak
            ops.select(f_ent > 0.5, 0.0, c1),                 # landfast_streak
            ops.select(f_rel > 0.5, 0.0, r1),                 # release_streak
            e + f_ent,                                        # landfast_entries
            y1,                                               # year_class
            f_end,                                            # mask.end
            ops.select(f_am > 0.5, g, g + 1.0),               # ice_end_n
            ops.select(f_am > 0.5, 2.0, 1.0),                 # ice_end_kind
            f_end * end_conc_ok,                              # mask.end_conc
            ops.select(f_am > 0.5, ice_conc0, ice_conc),      # ice_end_conc
            f_ent * ops.select(e < 0.5, 1.0, 0.0),            # mask.first
            g + 1.0,                                          # landfast_first_n
            lon_geo,                                          # landfast_first_lon
            lat_geo)                                          # landfast_first_lat


#: every function a KernelSpec of this module may hold
KERNEL_FUNCTIONS = (sea_ice_post,)

_POST_INPUTS = ("g", "time_dir", "status0", "status", "reason", "ice_conc", "ice_conc_ok",
                "ice_conc0", "ice_conc0_ok", "ice_speed", "ice_all_masked", "ice_outside",
                "coastal", "depth_nn", "lon_geo", "lat_geo", "cal_md0", "cal_md", "cal_dyear",
                "ice_free_streak", "landfast_streak", "release_streak", "landfast_entries",
                "year_class", "const.conc_min", "const.n_free", "const.landfast",
                "const.u_fast", "const.a_fast", "const.n_fast", "const.n_release", "const.gate",
                "const.depth_max", "const.yc_on")
_POST_OUTPUTS = ("status", "reason", "ice_free_streak", "landfast_streak", "release_streak",
                 "landfast_entries", "year_class", "mask.end", "ice_end_n", "ice_end_kind",
                 "mask.end_conc", "ice_end_conc", "mask.first", "landfast_first_n",
                 "landfast_first_lon", "landfast_first_lat")
_WRITE_WHEN = (("ice_end_n", "mask.end"), ("ice_end_kind", "mask.end"),
               ("ice_end_conc", "mask.end_conc"), ("landfast_first_n", "mask.first"),
               ("landfast_first_lon", "mask.first"), ("landfast_first_lat", "mask.first"))


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------

#: the keys of the section, in the order of canonical_config
KEYS = ("mode", "conc_var", "conc_floor", "conc_min", "min_ice_free_steps", "landfast",
        "u_fast", "A_fast", "n_fast", "release_steps", "landfast_gate", "depth_max",
        "year_class")
#: the keys that act only with landfast: true
LANDFAST_KEYS = ("u_fast", "A_fast", "n_fast", "release_steps", "landfast_gate", "depth_max")
MODES = ("pure",)
GATES = ("coastal_element", "depth", "none")
_GATE_CODES = {"none": 0.0, "coastal_element": 1.0, "depth": 2.0}
DEFAULTS: Mapping[str, Any] = {
    "mode": "pure", "conc_floor": 0.01, "conc_min": 0.15, "min_ice_free_steps": 1,
    "landfast": False, "u_fast": 0.01, "A_fast": 0.85, "n_fast": None, "release_steps": 1,
    "landfast_gate": "coastal_element", "depth_max": 25.0, "year_class": False,
}
#: the span of the landfast streak when n_fast is null: 7 days
FAST_SPAN_S = 7.0 * 86400.0

_END_COMMENT = ("step-boundary index on the run's global step grid; the time is that of record "
                "boundary n (same convention as end_record end_n)")


def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _number(key: str, value, valid: str) -> float:
    """A finite real number (a bool refused) as a float."""
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _count(key: str, value) -> int:
    """An integer >= 1 (a bool refused)."""
    if _is_bool(value) or not isinstance(value, numbers.Integral) or int(value) < 1:
        raise ValueError(f"{key}: {value!r}; valid: an integer >= 1")
    return int(value)


def _flag(key: str, value) -> bool:
    if not _is_bool(value):
        raise ValueError(f"{key}: {value!r}; valid: true or false")
    return bool(value)


# ---------------------------------------------------------------------------
# The module
# ---------------------------------------------------------------------------

class SeaIce:
    """Particles drifting with the sea ice (pure-ice mode): the concentration-masked ice
    velocity, the ice end, LANDFAST and the year class (the module docstring has the
    settings)."""
    name = "sea_ice"
    version = "2"
    module_id = MODULE_ID

    def __init__(self, settings: Mapping[str, Any]) -> None:
        #: every key of :data:`KEYS` with its value (defaults filled, ``n_fast`` as given)
        self.settings: Dict[str, Any] = {k: settings[k] for k in KEYS}

    def __getattr__(self, key: str):
        settings = self.__dict__.get("settings")
        if settings is not None and key in settings:
            return settings[key]
        raise AttributeError(key)

    # --- the configuration ---------------------------------------------------------------------

    @classmethod
    def parse_config(cls, raw: Mapping[str, Any]) -> "SeaIce":
        """The configured module; refuses (ValueError) naming the key and the valid values."""
        unknown = sorted(str(k) for k in raw if k not in KEYS)
        if unknown:
            raise ValueError(f"unknown key{'s' if len(unknown) > 1 else ''} "
                             f"{', '.join(unknown)}; valid: {', '.join(KEYS)}")
        out: Dict[str, Any] = dict(DEFAULTS)
        mode = raw.get("mode", "pure")
        if mode == "two_state":
            raise ValueError("mode: two_state arrives in a later version of KELP; valid: pure")
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError(f"mode: {mode!r}; valid: {', '.join(MODES)}")
        if "conc_var" not in raw:
            raise ValueError("conc_var is required: name the concentration variable (e.g. "
                             "a_ice, avg_siconc)")
        conc_var = raw["conc_var"]
        if not isinstance(conc_var, str) or not conc_var.strip():
            raise ValueError(f"conc_var: {conc_var!r}; valid: the name of the concentration "
                             "variable (e.g. a_ice, avg_siconc)")
        out["conc_var"] = conc_var
        for key in ("conc_floor", "conc_min", "u_fast", "A_fast", "depth_max"):
            if key in raw:
                out[key] = _number(key, raw[key], "a finite number")
        for key in ("min_ice_free_steps", "release_steps"):
            if key in raw:
                out[key] = _count(key, raw[key])
        if "n_fast" in raw and raw["n_fast"] is not None:
            out["n_fast"] = _count("n_fast", raw["n_fast"])
        for key in ("landfast", "year_class"):
            if key in raw:
                out[key] = _flag(key, raw[key])
        if "landfast_gate" in raw:
            gate = raw["landfast_gate"]
            if not isinstance(gate, str) or gate not in GATES:
                raise ValueError(f"landfast_gate: {gate!r}; valid: {', '.join(GATES)}")
            out["landfast_gate"] = gate
        floor, cmin = out["conc_floor"], out["conc_min"]
        if not 0.0 < floor <= cmin:
            raise ValueError(f"conc_floor: {floor!r} with conc_min {cmin!r}; valid: 0 < "
                             "conc_floor <= conc_min (the default 0.01 is the ice threshold of "
                             "the FESIM sea-ice model)")
        if not cmin < 1.0:
            raise ValueError(f"conc_min: {cmin!r} with conc_floor {floor!r}; valid: conc_floor "
                             "<= conc_min < 1")
        # the LANDFAST keys first: without landfast they are refused, and their bounds (the
        # defaults' too) apply only with landfast, so conc_min may exceed the default A_fast
        if not out["landfast"]:
            given = [k for k in LANDFAST_KEYS if k in raw]
            if given:
                raise ValueError(f"{given[0]}: has no effect without landfast: true; valid: "
                                 "landfast: true, or leave the key out")
        if "depth_max" in raw and out["landfast_gate"] != "depth":
            raise ValueError(f"depth_max: has no effect without landfast_gate: depth (the gate "
                             f"is {out['landfast_gate']}); valid: landfast_gate: depth, or "
                             "leave the key out")
        if out["landfast"]:
            bounded = ("u_fast", "depth_max") if out["landfast_gate"] == "depth" else ("u_fast",)
            for key in bounded:
                if not out[key] > 0.0:
                    raise ValueError(f"{key}: {out[key]!r}; valid: a finite number > 0")
            if not cmin <= out["A_fast"] < 1.0:
                raise ValueError(f"A_fast: {out['A_fast']!r} with conc_min {cmin!r}; valid: "
                                 "conc_min <= A_fast < 1")
        return cls(out)

    def canonical_config(self) -> Dict[str, Any]:
        """Every key with its value (defaults filled, ``n_fast`` as given: null or a count)."""
        return dict(self.settings)

    # --- the declaration -----------------------------------------------------------------------

    def properties(self):
        """Every property in every configuration (one kernel serves them all); the summaries of
        a feature that is off are kept, not written."""
        def feature(on: bool):
            return {"scope": "trajectory", "to_write": True} if on else {"to_write": False}
        lf, yc = feature(self.landfast), feature(self.year_class)
        return (
            PropertySpec("ice_free_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive step ends with the concentration below conc_min"),
            PropertySpec("ice_end_n", "int32", initial=-1, scope="trajectory",
                         long_name="step boundary of the ice end (-1: none)",
                         comment=_END_COMMENT),
            PropertySpec("ice_end_conc", "float64", initial=math.nan, scope="trajectory",
                         units="1",
                         long_name="sea-ice concentration at the particle at the ice end"),
            PropertySpec("ice_end_kind", "uint8", initial=0, scope="trajectory",
                         long_name="kind of the ice end",
                         flags=((0, "none"), (1, "threshold"), (2, "all_masked"))),
            PropertySpec("landfast_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive steps in slow, packed ice inside the gate"),
            PropertySpec("release_streak", "int32", initial=0, to_write=False,
                         long_name="consecutive steps with the ice moving at the anchor"),
            PropertySpec("landfast_entries", "int32", initial=0,
                         long_name="number of LANDFAST entries", **lf),
            PropertySpec("landfast_first_n", "int32", initial=-1,
                         long_name="step boundary of the first LANDFAST entry (-1: none)",
                         comment=_END_COMMENT if self.landfast else None, **lf),
            PropertySpec("landfast_first_lon", "float64", initial=math.nan, units="degrees_east",
                         long_name="longitude of the first LANDFAST entry", **lf),
            PropertySpec("landfast_first_lat", "float64", initial=math.nan,
                         units="degrees_north",
                         long_name="latitude of the first LANDFAST entry", **lf),
            PropertySpec("year_class", "int8", initial=0,
                         long_name="summer minima survived (0: first-year ice at release)",
                         **yc),
        )

    def required_fields(self):
        """The primary velocity interpolated with the concentration mask."""
        return (FieldRequirement("primary", self.conc_var, "active_stage", evaluator="masked_uv",
                                 params={"floor": float(self.conc_floor)}),)

    def resources(self) -> Resources:
        return Resources(writes=("status.proposal",))

    def backward_policy(self) -> BackwardPolicy:
        """ALLOW: the ice end means formation backward, and LANDFAST is symmetric in time."""
        return BackwardPolicy.ALLOW

    def rng_streams(self) -> Dict[str, int]:
        return {}

    def kernels(self):
        return (KernelSpec("post_step", sea_ice_post, _POST_INPUTS, _POST_OUTPUTS,
                           needs_geo_pos=True, write_when=_WRITE_WHEN),)

    def proposals(self):
        """``(RETIRED, ICE_ABSENT)``; with ``landfast`` also ``(BEACHED, LANDFAST)`` and
        ``(ALIVE, NONE)``."""
        out: Tuple[Tuple[int, int], ...] = ((int(ParticleStatus.RETIRED),
                                             int(StatusReason.ICE_ABSENT)),)
        if self.landfast:
            out += ((int(ParticleStatus.BEACHED), int(StatusReason.LANDFAST)),
                    (int(ParticleStatus.ALIVE), int(StatusReason.NONE)))
        return out

    def backward_proposals(self):
        """Every proposal: the rules hold in both directions of time."""
        return self.proposals()

    # --- before the run --------------------------------------------------------------------------

    def n_fast_steps(self, dt: float) -> int:
        """``n_fast``, or ``ceil(7 d / |dt|)`` when it is null."""
        if self.n_fast is not None:
            return int(self.n_fast)
        return max(1, int(math.ceil(FAST_SPAN_S / abs(float(dt)))))

    def preflight(self, context) -> Preflight:
        """The run constants of :func:`sea_ice_post`; refuses the depth gate on a mesh without
        bathymetry.  (The calendar inputs are checked by the core: every run of this module
        needs a time axis with a calendar epoch.)"""
        if self.landfast and self.landfast_gate == "depth":
            depth = np.asarray(context.depth, dtype=np.float64)
            if not (depth.size and bool(np.any(depth > 0.0))):
                raise ValueError("landfast_gate: depth needs the bed depth of the mesh, and "
                                 "every mesh depth is <= 0 (no bathymetry); valid: "
                                 "landfast_gate: coastal_element or none, or a mesh with "
                                 "bathymetry")
        constants = {
            "conc_min": float(self.conc_min),
            "n_free": float(self.min_ice_free_steps),
            "landfast": 1.0 if self.landfast else 0.0,
            "u_fast": float(self.u_fast),
            "a_fast": float(self.A_fast),
            "n_fast": float(self.n_fast_steps(context.dt)),
            "n_release": float(self.release_steps),
            "gate": _GATE_CODES[self.landfast_gate],
            "depth_max": float(self.depth_max),
            "yc_on": 1.0 if self.year_class else 0.0,
        }
        return Preflight(constants=constants)

    def attributes(self, preflight, run) -> Dict[str, Any]:
        """The global attributes: the settings and, with ``landfast``, the resolved
        ``n_fast``."""
        out: Dict[str, Any] = {
            "sea_ice_mode": str(self.mode),
            "sea_ice_conc_var": str(self.conc_var),
            "sea_ice_conc_floor": float(self.conc_floor),
            "sea_ice_conc_min": float(self.conc_min),
            "sea_ice_min_ice_free_steps": int(self.min_ice_free_steps),
            "sea_ice_landfast": int(bool(self.landfast)),
            "sea_ice_year_class": int(bool(self.year_class)),
        }
        if self.landfast:
            out.update({
                "sea_ice_u_fast": float(self.u_fast),
                "sea_ice_A_fast": float(self.A_fast),
                "sea_ice_n_fast": int(preflight.constants["n_fast"]),
                "sea_ice_release_steps": int(self.release_steps),
                "sea_ice_landfast_gate": str(self.landfast_gate),
            })
            if self.landfast_gate == "depth":
                out["sea_ice_depth_max"] = float(self.depth_max)
        return out
