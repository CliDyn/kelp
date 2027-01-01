"""Configuration schema and loader for kelp.

Parameters mirror the legacy Fortran tracker's namelist.
"""
from __future__ import annotations

import difflib
import glob
import math
import numbers
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Tuple, Union

import yaml

if TYPE_CHECKING:  # the section's parser is imported only when a config has one
    from ..statistics.config import StatisticsConfig


@dataclass
class ModeConfig:
    """Drift mode settings."""
    Fdrift2D: bool = True           # 2D tracking
    Fdrift3D: bool = False          # 3D tracking
    time_dir: float = 1.0               # +1.0 forward, -1.0 backward
    Vpuls: bool = False            # pulsation velocity (FESOM-C 2D baroclinic only)
    # Variable name overrides (None = reader auto-detects)
    var_u: Optional[str] = None
    var_v: Optional[str] = None
    var_w: Optional[str] = None
    var_eta: Optional[str] = None
    # 3D→2D reduction (when Fdrift2D=True and data has sigma layers)
    sigma_layer: Optional[int] = None   # extract this sigma layer (0=surface)
    sigma_mean: bool = False            # sigma-weighted vertical mean
    # 3D vertical interface limit (None = all interfaces)
    max_levels: Optional[int] = None    # keep only the first N interfaces from the surface
    # Scalar fields to sample along trajectories (TODO 2.4); dataset
    # variable names.  Empty list = sampling disabled (default path).
    sample_vars: List[str] = field(default_factory=list)
    # Opt into per-particle failure_reason tracking (int8 codes stamped by
    # every integrator path; flows into trajectory output +
    # checkpoints via the existing lazy writer plumbing).
    track_failure_reason: bool = False
    # Sign convention of the vertical velocity IN THE FILE (3-D only):
    # "up" = positive upward (FESOM2 ``w``, FESOM-C ``w`` = ``Wvel``, HEALPix
    # ``wo``/``avg_wo``), "down" = positive downward (KELP's internal
    # convention, e.g. ``utils/reconstruct_w.py`` output).  "auto" = the
    # variable's CF ``positive`` attribute, else the reader family default.
    w_positive: str = "auto"
    # Vertical rule for layer-centred horizontal velocity (3-D only):
    # "layer" = piecewise constant per layer (the default), "linear" =
    # linear in depth between the layer centres, constant above the first
    # centre and below a column's last wet centre.  On a z-level mesh:
    # node-layout u/v with numerics.uv_interp: barycentric (FESOM2
    # unod/vnod, HEALPix dual geometry), element-layout u/v with leastsq,
    # edge_leastsq or barycentric (FESOM2 u/v; the mesh diagnostic must
    # hold nlevels or zbar_e_bottom, no ice-shelf cavities).  On a sigma
    # mesh (FESOM-C, node or element u/v, the same interpolators): linear
    # in the sigma fraction s = z / H between the layer centres.  Speeds on
    # the cell sides (C-grids): per side, between the centres of its own
    # layers; w stays as it is, so the volume of a layer is no longer kept
    # exactly.  The output attribute ``uv_vertical = "linear"`` records that it was on.
    uv_vertical: str = "layer"
    # Where the vertical velocity of the water comes from (3-D only): None =
    # the reader's own way (the files, or the continuity of the flow), "file"
    # = the files, "zero" = none: no w is looked for, and particles move
    # relative to the layers only by their own speed and by mixing;
    # "continuity" = computed from u and v, where the reader can do it.
    w_source: Optional[str] = None

    def __post_init__(self) -> None:
        if self.sample_vars is None:
            self.sample_vars = []
        if isinstance(self.sample_vars, str):
            self.sample_vars = [self.sample_vars]
        self.sample_vars = [str(v) for v in self.sample_vars]
        wp = str(self.w_positive).strip().lower()
        if wp not in _VALID_W_POSITIVE:
            raise ValueError(
                f"mode.w_positive must be one of {_VALID_W_POSITIVE}, "
                f"got {self.w_positive!r}")
        self.w_positive = wp
        # time_dir multiplies every interpolated velocity while the clock
        # advances by its sign only, so anything but +-1 silently rescales
        # (2.0) or freezes (0.0) the flow.
        td = self.time_dir
        if (isinstance(td, bool) or not isinstance(td, numbers.Real)
                or float(td) not in (1.0, -1.0)):
            raise ValueError(
                "mode.time_dir must be 1 (forward) or -1 (backward), got "
                f"{td!r}")
        self.time_dir = float(td)
        # The element u/v reducer and the scalar/node reducer of FESOM-C
        # would resolve the pair in opposite orders.
        if self.sigma_layer is not None and self.sigma_mean:
            raise ValueError(
                "mode.sigma_layer and mode.sigma_mean are alternatives (one "
                "layer OR the thickness-weighted mean); set only one")
        uvv = str(self.uv_vertical).strip().lower()
        if uvv not in _VALID_UV_VERTICAL_OPTION:
            raise ValueError(
                f"mode.uv_vertical must be one of {_VALID_UV_VERTICAL_OPTION}, "
                f"got {self.uv_vertical!r}")
        if uvv == "linear" and not self.Fdrift3D:
            raise ValueError(
                "mode.uv_vertical: 'linear' interpolates the horizontal "
                "velocity in depth and needs 3-D tracking (mode.Fdrift3D: "
                "true); a 2-D run reads one level")
        self.uv_vertical = uvv
        if self.w_source is not None:
            self.w_source = str(self.w_source).strip().lower()
            if self.w_source not in _VALID_W_SOURCE:
                raise ValueError("mode.w_source must be 'file', 'zero' or 'continuity' (or null), "
                                 f"got {self.w_source!r}")
            if not self.Fdrift3D:
                raise ValueError(f"mode.w_source: {self.w_source} needs 3-D tracking "
                                 "(mode.Fdrift3D: true); a 2-D run uses no vertical velocity")
            unread = [f"mode.{key}" for key, given in (
                ("var_w", self.var_w), ("w_positive", self.w_positive != "auto")) if given]
            if self.w_source != "file" and unread:
                raise ValueError(f"mode.w_source: {self.w_source} reads no vertical velocity; remove "
                                 + " and ".join(unread))


_VALID_W_POSITIVE = ("auto", "up", "down")
_VALID_W_SOURCE = ("file", "zero", "continuity")
#: mode.uv_vertical: the vertical rule for layer-centred u/v
_VALID_UV_VERTICAL_OPTION = ("layer", "linear")
#: == numerics.integrators.INTEGRATORS (pinned by test)
_VALID_INTEGRATORS = ("euler", "rk2", "rk4", "rk45")
#: == numerics.vertical._W_METHOD_MAP (pinned by test)
_VALID_W_INTERP = ("nearest", "leastsq", "barycentric", "idw")
_VALID_ON_EXHAUSTED = ("stop", "cycle")
_VALID_TIME_AVERAGING = ("mean", "instant")
#: data.ts_convention: what the model's temperature and salinity are (the
#: derived densities of statistics.derived read it)
_VALID_TS_CONVENTIONS = ("eos80", "teos10")
#: grid-hash cells must lie in (0, this) degrees (== core.mesh bound)
_GRID_HASH_CELL_MAX = 45.0


def _is_boolean(value) -> bool:
    """True for ``bool`` and numpy's ``bool_`` (neither is a cell size or a
    count, though both convert to 1.0)."""
    t = type(value)
    return isinstance(value, bool) or (t.__module__ == "numpy"
                                       and t.__name__ in ("bool", "bool_"))
_VALID_DIFFUSION_SCHEMES = ("uniform", "em", "m1", "hastings1970")
_VALID_DIFFUSION_COMPOSITIONS = ("split", "combined", "split_rk")
_VALID_KH_EVAL_POSITIONS = ("start", "end")
_VALID_SAMPLE_INTERP = ("nearest", "leastsq", "barycentric", "idw")
_VALID_UV_INTERP = ("leastsq", "barycentric", "edge_leastsq", "side")
_VALID_EDGE_LSQ_BC = ("freeslip", "noslip")
_VALID_ELEM_SEARCH = ("local", "walk")
_VALID_TEMPORAL_RECONSTRUCTION = ("linear", "pchip")
_VALID_BEACH_CRITERIA = ("depth", "coastal_element", "on_failure", "stochastic")
_VALID_RESUSPENSION = ("never", "auto", "stochastic", "auto_or_stochastic")


@dataclass
class DiffusionConfig:
    """Stochastic diffusion parameters.

    When ``enabled`` is False, kelp behaves exactly as before — no
    random kicks, no extra reads, no metadata.  When True the integrator
    composes a stochastic kick with the deterministic step according to
    ``scheme`` and ``composition`` (see ``docs/diffusion.md``).
    """
    enabled: bool = False
    scheme: str = "uniform"                 # "uniform" | "em" | "m1" | "hastings1970"
    kh_zonal: float = 0.0                   # m^2/s, "uniform", and "hastings1970" without var_kh
    kh_meridional: float = 0.0              # m^2/s, likewise
    var_kh_zonal: Optional[str] = None      # dataset variable name
    var_kh_meridional: Optional[str] = None
    dres_m: Optional[float] = None          # central-diff offset in metres
    seed: int = 0                           # global RNG seed
    composition: str = "split"              # "split" | "combined" | "split_rk"
    # The split-RK stage: where to sample Kh and ∂K for split-RK kicks.
    #   "end"   — at the post-RK position (the default).
    #   "start" — at the pre-step position.
    # Ignored for split / combined modes.
    kh_eval_position: str = "end"
    # Vertical Az diffusion (TODO 2.2b) — split kick after the
    # deterministic step, 3-D runs only.  Default off = byte-identical.
    az_enabled: bool = False                # vertical Az kick on/off
    az_const: float = 0.0                   # m²/s, used when var_az unset
    var_az: Optional[str] = None            # dataset Az variable (readers that declare it)
    # The longest sub-step (s) of the Az kick; None: 300 s with var_az
    # (numerics.az_substeps.AZ_FIELD_DT_SUB_MAX), one kick per step with
    # az_const.  Its range is checked in a run that reads it
    # (check_az_dt_sub_max), before any output; the run records hold it only
    # there.
    az_dt_sub_max: Optional[float] = None
    # The horizontal diffusivity (m^2/s) of scheme "hastings1970": the name of a dataset variable
    # with one value per node (or cell), per column or per layer.  None: kh_zonal = kh_meridional.
    var_kh: Optional[str] = None
    # A number by which every value of the fields of the horizontal diffusivity (var_kh, or
    # var_kh_zonal and var_kh_meridional) is multiplied.  None: the fields as they are.
    var_kh_factor: Optional[float] = None

    def __post_init__(self) -> None:
        if self.scheme not in _VALID_DIFFUSION_SCHEMES:
            raise ValueError(
                f"DiffusionConfig.scheme must be one of {_VALID_DIFFUSION_SCHEMES}, "
                f"got {self.scheme!r}"
            )
        if self.composition not in _VALID_DIFFUSION_COMPOSITIONS:
            raise ValueError(
                f"DiffusionConfig.composition must be one of "
                f"{_VALID_DIFFUSION_COMPOSITIONS}, got {self.composition!r}"
            )
        if self.kh_eval_position not in _VALID_KH_EVAL_POSITIONS:
            raise ValueError(
                f"DiffusionConfig.kh_eval_position must be one of "
                f"{_VALID_KH_EVAL_POSITIONS}, got {self.kh_eval_position!r}"
            )
        if self.kh_zonal < 0 or self.kh_meridional < 0:
            raise ValueError(
                f"DiffusionConfig.kh_zonal/kh_meridional must be >= 0, "
                f"got ({self.kh_zonal}, {self.kh_meridional})"
            )
        if self.az_const < 0:
            raise ValueError(
                f"DiffusionConfig.az_const must be >= 0, got {self.az_const}"
            )
        if self.az_enabled and not self.enabled:
            raise ValueError(
                "DiffusionConfig.az_enabled requires enabled: true (the "
                "whole diffusion block is dormant otherwise) — for a "
                "vertical-only run set enabled: true and leave "
                "kh_zonal/kh_meridional at 0"
            )
        if self.enabled and not self.az_enabled and (self.var_az or self.az_const > 0):
            source = f"var_az = {self.var_az}" if self.var_az else f"az_const = {self.az_const}"
            warnings.warn(f"numerics.diffusion.{source} is not used: az_enabled is false, so the run "
                          "has no vertical mixing; set az_enabled: true, or remove the key", stacklevel=2)
        if self.az_enabled and self.scheme in ("em", "m1"):
            raise ValueError(
                "DiffusionConfig.az_enabled is not supported with "
                f"scheme={self.scheme!r} (v1): the vertical Az kick "
                "goes with scheme 'uniform' or 'hastings1970' only"
            )
        self._check_var_kh()
        self._check_var_kh_factor()
        # A real number (bool refused, NumPy numbers accepted), stored as a
        # Python float so the run record writes a number; the range is
        # check_az_dt_sub_max.
        val = self.az_dt_sub_max
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, numbers.Real):
                raise ValueError("numerics.diffusion.az_dt_sub_max must be a number (or null), "
                                 f"got {val!r}")
            self.az_dt_sub_max = float(val)
        if self.dres_m is not None and self.dres_m <= 0:
            raise ValueError(
                f"DiffusionConfig.dres_m must be positive when set, got {self.dres_m}"
            )
        # ``seed`` feeds the counter-RNG via ``np.uint64(...)`` (see
        # ``diffusion.py``).  Negative values would wrap to huge
        # positive uints, and values ≥ 2**64 would overflow the cast.
        # Reject both at construction time to surface the misuse here.
        if not (0 <= self.seed < (1 << 64)):
            raise ValueError(
                f"DiffusionConfig.seed must be in [0, 2**64), got {self.seed}"
            )

    def _check_var_kh(self) -> None:
        """The keys that go with ``scheme: hastings1970`` and its field ``var_kh``."""
        head = "numerics.diffusion."
        if self.var_kh:
            if not self.enabled:
                raise ValueError(f"{head}var_kh requires enabled: true (the whole diffusion block is "
                                 "dormant otherwise)")
            if self.scheme != "hastings1970":
                raise ValueError(f"{head}var_kh goes with scheme: hastings1970, got scheme "
                                 f"{self.scheme!r}" + ("" if self.scheme == "uniform" else
                                                       ", which reads var_kh_zonal and var_kh_meridional"))
            if self.kh_zonal > 0 or self.kh_meridional > 0:
                raise ValueError(f"{head}var_kh and kh_zonal / kh_meridional > 0 exclude each other: "
                                 "give the field or the number")
        if not self.enabled or self.scheme != "hastings1970":
            return
        unread = [k for k in ("var_kh_zonal", "var_kh_meridional", "dres_m") if getattr(self, k)]
        if unread:
            raise ValueError(f"{head}{', '.join(unread)}: scheme 'hastings1970' does not read "
                             f"{'it' if len(unread) == 1 else 'them'}; give one field, var_kh")
        if self.kh_zonal != self.kh_meridional:
            raise ValueError(f"{head}scheme 'hastings1970' has one diffusivity in all horizontal "
                             f"directions: kh_zonal and kh_meridional must be equal, got "
                             f"{self.kh_zonal:g} and {self.kh_meridional:g}")


    def _check_var_kh_factor(self) -> None:
        """A finite number above 0, with a field to multiply; stored as a Python float."""
        val, key = self.var_kh_factor, "numerics.diffusion.var_kh_factor"
        if val is None:
            return
        if (isinstance(val, bool) or not isinstance(val, numbers.Real)
                or not (math.isfinite(val) and val > 0.0)):
            raise ValueError(f"{key}: {val!r}; valid: a finite number above 0, or null")
        if self.enabled and not (self.scheme in ("em", "m1") or kh_field(self)):
            raise ValueError(f"{key} multiplies a field of the horizontal diffusivity, and this run has none: "
                             "remove it, or give the field (var_kh with scheme: hastings1970; in 2-D var_kh_zonal "
                             "and var_kh_meridional with scheme: em or m1)")
        self.var_kh_factor = float(val)


def kh_field(diffusion) -> Optional[str]:
    """The variable of the horizontal diffusivity (``diffusion.var_kh``) that the run reads, else
    None."""
    if getattr(diffusion, "enabled", False) and getattr(diffusion, "scheme", "") == "hastings1970":
        return getattr(diffusion, "var_kh", None) or None
    return None


def kh_factor(diffusion) -> float:
    """The number by which the fields of the horizontal diffusivity are multiplied
    (``diffusion.var_kh_factor``), 1 where it is not set."""
    factor = getattr(diffusion, "var_kh_factor", None)
    return 1.0 if factor is None else float(factor)


def kh_kick_runs(diffusion) -> bool:
    """The run has a horizontal random kick: a field of the diffusivity, a constant above zero, or
    the schemes ``em`` and ``m1``, which always read fields."""
    return bool(getattr(diffusion, "enabled", False)
                and (kh_field(diffusion) is not None or diffusion.scheme in ("em", "m1")
                     or diffusion.kh_zonal > 0.0 or diffusion.kh_meridional > 0.0))


def az_kick_runs(diffusion) -> bool:
    """The vertical ``A_z`` kick runs: diffusion and its ``A_z`` kick enabled, with a field or
    ``az_const > 0``."""
    return bool(getattr(diffusion, "enabled", False) and getattr(diffusion, "az_enabled", False)
                and (bool(getattr(diffusion, "var_az", None))
                     or float(getattr(diffusion, "az_const", 0.0)) > 0.0))


def check_az_dt_sub_max(diffusion) -> None:
    """The range of the longest sub-step of the vertical diffusion (finiteness first)."""
    sub = getattr(diffusion, "az_dt_sub_max", None)
    if sub is not None and not (math.isfinite(sub) and sub > 0.0):
        raise ValueError(f"numerics.diffusion.az_dt_sub_max: {sub!r}; valid: a finite number > 0 "
                         "(s), or null")


def var_az_refusal(mesh_type: str,
                   options: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The refusal of an ``A_z`` field (``diffusion.var_az``) on the reader
    ``mesh_type`` (``mesh.type``) with the mesh ``options``, or None on a reader
    that reads one (``ReaderDeclaration.var_az``).

    One text for the run's refusal and for the preflight of the modules (so
    ``kelp info`` refuses the run as the run does).
    """
    reads = _reader_declarations().declaration(mesh_type).var_az
    if reads is not None:
        why_not = reads(options or {})
        return None if why_not is None else f"diffusion.var_az: {why_not}"
    return (f"diffusion.var_az: the reader of mesh.type {mesh_type!r} reads no field of the "
            "vertical diffusivity; valid: the constant az_const")


def diffusion_3d_refusal(diff_cfg, integrator_name: str, mode_cfg) -> Optional[str]:
    """The refusal of spatially varying horizontal diffusion in a 3-D run, or None.

    The schemes ``em`` and ``m1`` read Kh fields and compose with the
    integrator as ``combined`` (Euler) or ``split_rk`` (RK2 / RK4); the 3-D
    steps implement neither, so every em / m1 run with ``mode.Fdrift3D`` is
    refused (the integrators keep their own refusal for direct callers).
    One text for the run's pre-output refusals and for ``kelp info``.
    """
    if not (getattr(diff_cfg, "enabled", False)
            and diff_cfg.scheme in ("em", "m1")
            and getattr(mode_cfg, "Fdrift3D", False)):
        return None
    return (f"numerics.diffusion.scheme {diff_cfg.scheme!r} (spatially varying Kh "
            "fields) is 2-D only: a 3-D run (mode.Fdrift3D: true) supports it with no "
            "numerics.integrator and no numerics.diffusion.composition (here integrator "
            f"{integrator_name!r}, composition {diff_cfg.composition!r}). In 3-D use "
            "scheme: uniform (composition: split) with constant kh_zonal / "
            "kh_meridional, optionally with the vertical Az kick (az_enabled), or "
            "track in 2-D; for a varying Kh in 3-D use scheme: hastings1970 with var_kh")


def var_kh_refusal(mesh_type: str,
                   options: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The refusal of ``diffusion.var_kh`` on the reader ``mesh_type`` with the mesh ``options``,
    or None on a reader that reads one (``ReaderDeclaration.var_kh``)."""
    reads = _reader_declarations().declaration(mesh_type).var_kh
    if reads is not None:
        why_not = reads(options or {})
        return None if why_not is None else f"numerics.diffusion.var_kh: {why_not}"
    return (f"numerics.diffusion.var_kh: the reader of mesh.type {mesh_type!r} reads no field of the "
            "horizontal diffusivity; valid: the constant kh_zonal = kh_meridional")


def hastings_refusal(config) -> Optional[str]:
    """Why a run cannot use ``numerics.diffusion.scheme: hastings1970``, or None.

    ``config`` is an ``AppConfig``.  One text for the run and for ``kelp info``.
    """
    num, diff = config.numerics, config.numerics.diffusion
    if not (diff.enabled and diff.scheme == "hastings1970"):
        return None
    head = "numerics.diffusion.scheme 'hastings1970' "
    if not config.mode.Fdrift3D:
        return f"{head}runs in 3-D only (mode.Fdrift3D: true); in 2-D use em"
    if num.periodic_lon is not None or num.periodic_lat is not None:
        return (f"{head}does not run with numerics.periodic_lon / periodic_lat in this version; "
                "valid: scheme: uniform")
    if diff.var_kh:
        return var_kh_refusal(config.mesh.type, config.mesh.options)
    return None


def resolve_composition(diff_cfg, integrator_name: str) -> str:
    """Resolve ``DiffusionConfig.composition`` against the integrator.

    Implements the composition rules of docs/diffusion.md §5:

    * uniform + any integrator → ``"split"``, hastings1970 likewise
    * em/m1   + Euler          → ``"combined"``
    * em/m1   + RK2 / RK4      → ``"split_rk"`` opt-in; any
      other composition value rejected.

    The user may override ``composition`` only when the override matches
    the auto-resolved value (uniform + any, em/m1 + Euler) or when it
    is the ``"split_rk"`` opt-in (em/m1 + RK).  Any other
    override is rejected with a clear NotImplementedError.

    Returns the resolved composition string.  Callers should record
    *this* value in writer metadata, not ``diff_cfg.composition``.
    """
    if not getattr(diff_cfg, "enabled", False):
        return diff_cfg.composition

    user_set = diff_cfg.composition != "split"

    if diff_cfg.scheme in ("uniform", "hastings1970"):
        if user_set and diff_cfg.composition != "split":
            raise NotImplementedError(
                f"diffusion.composition={diff_cfg.composition!r} on "
                f"scheme={diff_cfg.scheme!r} is not supported; {diff_cfg.scheme} always uses "
                "'split'."
            )
        return "split"

    # scheme is "em" or "m1"
    if integrator_name == "euler":
        if user_set and diff_cfg.composition != "combined":
            raise NotImplementedError(
                f"diffusion.composition={diff_cfg.composition!r} on "
                f"scheme={diff_cfg.scheme!r} + Euler is not "
                "supported; em/m1 + Euler must use 'combined'."
            )
        return "combined"

    # em/m1 + rk45: the adaptive path implements no variable-Kh kick at
    # all (v1) — reject before the split_rk opt-in can accept it.
    if integrator_name == "rk45":
        raise NotImplementedError(
            f"diffusion.scheme={diff_cfg.scheme!r} is not supported with "
            "integrator 'rk45' (v1); use scheme='uniform' or rk2/rk4 with "
            "composition='split_rk'."
        )

    # em/m1 + RK2/RK4: only "split_rk" is allowed, as an explicit opt-in.
    if diff_cfg.composition == "split_rk":
        return "split_rk"
    raise NotImplementedError(
        f"diffusion.scheme={diff_cfg.scheme!r} on integrator "
        f"{integrator_name!r} requires composition='split_rk' "
        "(an explicit opt-in).  Variable-Kh schemes compose with Euler via "
        "'combined' or with RK2/RK4 via 'split_rk'."
    )


@dataclass
class BeachingConfig:
    """Beaching model parameters (TODO 2.2).

    ``enabled=False`` (default) → byte-identical behaviour to no-beaching.
    """
    enabled: bool = False
    criteria: List[str] = field(default_factory=lambda: ["depth"])
    # depth criterion
    depth_min: float = 0.3        # m; beach when raw H < depth_min
    use_eta: bool = False         # H = depth (+ per-timestep eta when True)
    dry_mask_var: Optional[str] = None   # node var; >0.5 = dry (OR)
    zone_depth: Optional[float] = None   # stochastic zone; None → 2*depth_min
    # stochastic criterion
    t_beach: Optional[float] = 86400.0   # s; P = 1 - exp(-dt/t_beach)
    # resuspension
    resuspension: str = "never"   # never | auto | stochastic | auto_or_stochastic
    rewet_hysteresis: float = 0.1  # m above depth_min for auto release
    min_wet_steps: int = 1
    t_resuspend: Optional[float] = None
    seed: Optional[int] = None    # None → numerics.diffusion.seed

    def __post_init__(self) -> None:
        if isinstance(self.criteria, str):
            self.criteria = [self.criteria]
        if not self.enabled:
            return  # dormant: skip all validation
        bad = [c for c in self.criteria if c not in _VALID_BEACH_CRITERIA]
        if bad or not self.criteria:
            raise ValueError(
                f"beaching.criteria must be a non-empty subset of "
                f"{_VALID_BEACH_CRITERIA}, got {self.criteria!r}")
        if self.resuspension not in _VALID_RESUSPENSION:
            raise ValueError(
                f"beaching.resuspension must be one of "
                f"{_VALID_RESUSPENSION}, got {self.resuspension!r}")
        if "stochastic" in self.criteria and (
                self.t_beach is None or self.t_beach <= 0):
            raise ValueError(
                "beaching.t_beach (s) must be > 0 when the 'stochastic' "
                "criterion is enabled")
        if self.resuspension in ("stochastic", "auto_or_stochastic") and (
                self.t_resuspend is None or self.t_resuspend <= 0):
            raise ValueError(
                "beaching.t_resuspend (s) must be > 0 for stochastic "
                "resuspension")
        if self.min_wet_steps < 1:
            raise ValueError(
                f"beaching.min_wet_steps must be >= 1, got "
                f"{self.min_wet_steps}")
        if self.depth_min <= 0:
            raise ValueError(
                f"beaching.depth_min must be > 0, got {self.depth_min}")
        if self.seed is not None and not (0 <= int(self.seed) < 2**64):
            raise ValueError("beaching.seed must be in [0, 2**64)")


@dataclass
class NumericsConfig:
    """Numerical parameters."""
    dt: Optional[float] = None     # integration time step in seconds (None = auto-detect)
    file_dt: Optional[float] = None  # file time step in seconds (None = auto-detect from time coord)
    output_freq: int = 1                   # output interval (every output_freq steps)
    output_flush_every: int = 0    # NetCDF only: buffer N record points in RAM, then open(append)/write-batch/close so the file is unlocked & readable mid-run (0 = keep file open + sync each append, current/byte-identical behaviour; Zarr ignores this — it is already lock-free)
    output_float32: bool = False   # write the trajectory record variables (positions, velocities, sampled fields) in float32; default float64 (byte-identical)
    Dmin: float = 0.5              # minimum water depth (m)
    z0b_min: float = 0.1           # bottom roughness length scale (m)
    Dch: float = 1.0               # search radius for nearest node (degrees)
    integrator: str = "euler"      # euler / rk2 / rk4 / rk45 (adaptive, 2D leastsq only)
    # rk45 only (TODO 2.3): per-substep absolute position tolerance (m)
    # and minimum substep (s); h_min None -> dt * 1e-4 resolved at run.
    rk45_tol_m: float = 1.0
    rk45_h_min: Optional[float] = None
    uv_interp: str = "leastsq"     # u/v interpolation: leastsq (Fortran-parity default) / barycentric / edge_leastsq
    edge_leastsq_bc: str = "freeslip"  # edge_leastsq boundary ghosts: freeslip (mirror image: tangential kept, normal reversed) / noslip (-u_own); inert for other uv_interp methods
    # containing-element search: local (per-step nearest-node scan) / walk (search once at release, then
    # cross edges; unfused paths only); None: AppConfig sets walk with velocities on the cell sides, else local
    elem_search: Optional[str] = None
    w_interp: str = "leastsq"     # W interpolation: nearest / leastsq / barycentric / idw
    # scalar sampling: nearest / leastsq / barycentric / idw.  With velocities on the cell sides the
    # value in the containing cell: nearest = that of the layer, every other = linear in depth
    sample_interp: str = "leastsq"
    temporal_interp: bool = False  # interpolate velocity between file time steps
    temporal_reconstruction: str = "linear"  # time blend between snapshots: linear (default, byte-identical) / pchip (4-snapshot monotone cubic)
    velocity_float32: bool = False  # keep u/v/w in float32 (native FESOM2 dtype) to halve snapshot memory/IO; default float64 (byte-identical). TODO 5.3
    prefetch_size: int = 1          # bulk-read this many velocity snapshots per disk read (1 = per-timestep, byte-identical). Cuts I/O on big meshes. TODO 5.2
    prefetch_background: Union[bool, int] = False  # read the next record (velocities and every sampled scalar, statistics.variables included) in a helper thread while the steps run; the same reads, so byte-identical; true / 1: one record (prefetch window) more in memory, 2: the next two records, read one after the other (two more in memory)
    shared_fields_generation: Optional[str] = None  # namespace generation of the shared cache (default: $KELP_SHARED_FIELDS_GENERATION, else the SLURM array/job id): shards of one run share it, separate runs never reuse each other's snapshots
    shared_fields_dir: Optional[str] = None  # node-shared snapshot cache root: ONE co-resident process reads+publishes each processed snapshot, sibling shard processes attach the same bytes read-only (mmap). Point at node tmpfs or a run dir on the shared FS. None = off (byte-identical); incompatible knobs fail open with a warning. TODO 6.9
    checkpoint_freq: int = 0       # write restart checkpoint every N steps (0 = off)
    # Periodic boundary windows for idealized regional domains (channels,
    # ridges): after each step ALIVE particles outside [lo, hi) are folded
    # back in (post-step, before beaching/record).  Contract: the MESH must
    # carry a ghost band beyond the window at least one step's displacement
    # wide (the fold does not create seam connectivity).  None = off,
    # byte-identical.
    periodic_lon: Optional[Tuple[float, float]] = None
    periodic_lat: Optional[Tuple[float, float]] = None
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    beaching: BeachingConfig = field(default_factory=BeachingConfig)
    # Resume mode (kelp.resume): "auto" continues from the latest complete
    # checkpoint of this run; "never" (default) always starts at step 0.
    resume: str = "never"
    # Wall-clock budget in minutes: stop at a step boundary before it with a
    # complete checkpoint (exit code 75). None = no budget.
    max_wall_minutes: Optional[float] = None
    # Fixed-length leg stop: stop at the first global step g > start_step_i
    # with g % stop_every == 0 (exit code 75). Integer >= 1; None = off.
    stop_every: Optional[int] = None

    def __post_init__(self) -> None:
        # Allow ``diffusion`` to be passed as a plain dict (from YAML) and
        # convert it into a DiffusionConfig.  Unknown keys are dropped to
        # match the lenient behaviour of ``_build_section``.
        if self.diffusion is None:          # an empty YAML block is null
            self.diffusion = DiffusionConfig()
        if self.beaching is None:
            self.beaching = BeachingConfig()
        for _blk, _cls in (("diffusion", DiffusionConfig),
                           ("beaching", BeachingConfig)):
            if not isinstance(getattr(self, _blk), (dict, _cls)):
                raise ValueError(
                    f"numerics.{_blk} must be a mapping of keys (or empty), "
                    f"got {getattr(self, _blk)!r}")
        if isinstance(self.diffusion, dict):
            valid = {f.name for f in DiffusionConfig.__dataclass_fields__.values()}
            filtered = {k: v for k, v in self.diffusion.items() if k in valid}
            self.diffusion = DiffusionConfig(**filtered)
        if isinstance(self.beaching, dict):
            valid = {f.name for f in BeachingConfig.__dataclass_fields__.values()}
            filtered = {k: v for k, v in self.beaching.items() if k in valid}
            self.beaching = BeachingConfig(**filtered)
        # Checked here: at first use the integrator would be refused only
        # after the output file had been created.
        if self.integrator not in _VALID_INTEGRATORS:
            raise ValueError(
                f"numerics.integrator must be one of {_VALID_INTEGRATORS}, "
                f"got {self.integrator!r}"
            )
        if self.w_interp not in _VALID_W_INTERP:
            raise ValueError(
                f"numerics.w_interp must be one of {_VALID_W_INTERP}, "
                f"got {self.w_interp!r}"
            )
        if self.uv_interp not in _VALID_UV_INTERP:
            raise ValueError(
                f"numerics.uv_interp must be one of {_VALID_UV_INTERP}, "
                f"got {self.uv_interp!r}"
            )
        if self.edge_leastsq_bc not in _VALID_EDGE_LSQ_BC:
            raise ValueError(
                f"numerics.edge_leastsq_bc must be one of "
                f"{_VALID_EDGE_LSQ_BC}, got {self.edge_leastsq_bc!r}"
            )
        if self.elem_search is not None and self.elem_search not in _VALID_ELEM_SEARCH:
            raise ValueError(
                f"numerics.elem_search must be one of {_VALID_ELEM_SEARCH}, "
                f"got {self.elem_search!r}"
            )
        # Periodic windows: 2 finite floats, hi > lo; the LON window must
        # lie inside [-180, 180] — the integrators normalize every
        # position to that branch after displacement (wrap_lon), so a
        # window like [300, 307] would misfold even stationary particles
        # (305 -> -55 -> wrong fold).  Express the channel in the
        # [-180, 180) branch instead.  Lat window inside the poles.
        for _pname in ("periodic_lon", "periodic_lat"):
            _win = getattr(self, _pname)
            if _win is None:
                continue
            if isinstance(_win, (str, bytes)):   # '12' iterated to (1, 2)
                raise ValueError(
                    f"numerics.{_pname} must be a [lo, hi] pair of "
                    f"numbers, got the string {_win!r}"
                )
            try:
                _vals = [float(v) for v in _win]
            except (TypeError, ValueError):
                raise ValueError(
                    f"numerics.{_pname} must be a [lo, hi] pair of "
                    f"numbers, got {_win!r}"
                ) from None
            if len(_vals) != 2 or not all(math.isfinite(v) for v in _vals):
                raise ValueError(
                    f"numerics.{_pname} must be two finite numbers "
                    f"[lo, hi], got {_win!r}"
                )
            lo, hi = _vals
            if hi <= lo:
                raise ValueError(
                    f"numerics.{_pname}: hi must exceed lo, got "
                    f"[{lo}, {hi}]"
                )
            if _pname == "periodic_lon" and (lo <= -180.0 or hi >= 180.0):
                raise ValueError(
                    f"numerics.periodic_lon window must lie STRICTLY "
                    f"inside (-180, 180): tracking normalizes longitudes "
                    f"to that branch after every displacement, and a "
                    f"window (or its ghost band) touching the ±180 cut "
                    f"lets the branch wrap relocate positions across the "
                    f"fold (silent misfold). Express the channel away "
                    f"from the dateline. Got [{lo}, {hi}]"
                )
            if _pname == "periodic_lat" and (lo <= -90.0 or hi >= 90.0):
                raise ValueError(
                    f"numerics.periodic_lat window must lie strictly "
                    f"inside (-90, 90) — clamp_lat would swallow the "
                    f"overshoot at a pole before the fold. Got "
                    f"[{lo}, {hi}]"
                )
            setattr(self, _pname, (lo, hi))
        if self.sample_interp not in _VALID_SAMPLE_INTERP:
            raise ValueError(
                f"numerics.sample_interp must be one of {_VALID_SAMPLE_INTERP}, "
                f"got {self.sample_interp!r}"
            )
        if self.temporal_reconstruction not in _VALID_TEMPORAL_RECONSTRUCTION:
            raise ValueError(
                "numerics.temporal_reconstruction must be one of "
                f"{_VALID_TEMPORAL_RECONSTRUCTION}, got "
                f"{self.temporal_reconstruction!r}"
            )
        if self.rk45_tol_m <= 0:
            raise ValueError(
                f"numerics.rk45_tol_m must be > 0 m, got {self.rk45_tol_m!r}"
            )
        if self.rk45_h_min is not None and self.rk45_h_min <= 0:
            raise ValueError(
                "numerics.rk45_h_min must be > 0 seconds (or null for the "
                f"dt-derived default), got {self.rk45_h_min!r}"
            )
        # Reject bool (isinstance(True, int) is True), non-int (quoted "4",
        # fractional 1.9), and < 1 — fail-fast rather than silently truncating
        # in _VelCache or crashing later on a string comparison.
        if self.shared_fields_dir is not None and not isinstance(
                self.shared_fields_dir, str):
            raise ValueError(
                "numerics.shared_fields_dir must be a directory path "
                f"string or null, got {self.shared_fields_dir!r}")
        if (isinstance(self.prefetch_size, bool)
                or not isinstance(self.prefetch_size, int)
                or self.prefetch_size < 1):
            raise ValueError(
                "numerics.prefetch_size must be an integer >= 1, got "
                f"{self.prefetch_size!r}"
            )
        if not (isinstance(self.prefetch_background, bool)
                or (isinstance(self.prefetch_background, int)
                    and self.prefetch_background in (0, 1, 2))):
            raise ValueError(
                "numerics.prefetch_background must be true, false, 0, 1 or 2 "
                f"(records read ahead), got {self.prefetch_background!r}")
        # Reject bool / non-int / negative (0 = disabled = keep-file-open).
        if (isinstance(self.output_flush_every, bool)
                or not isinstance(self.output_flush_every, int)
                or self.output_flush_every < 0):
            raise ValueError(
                "numerics.output_flush_every must be an integer >= 0 "
                f"(0 = disabled), got {self.output_flush_every!r}"
            )
        # A string or an int would read as truthy: only a YAML boolean.
        if not isinstance(self.output_float32, bool):
            raise ValueError(
                "numerics.output_float32 must be true or false, got "
                f"{self.output_float32!r}")
        if not isinstance(self.resume, str) or self.resume not in ("never", "auto"):
            raise ValueError(
                "numerics.resume must be 'never' or 'auto', got "
                f"{self.resume!r}"
            )
        # Reject bool / non-number / non-finite / <= 0; an int is stored as float.
        if self.max_wall_minutes is not None:
            mw = self.max_wall_minutes
            if (isinstance(mw, bool) or not isinstance(mw, numbers.Real)
                    or not math.isfinite(float(mw)) or float(mw) <= 0.0):
                raise ValueError(
                    "numerics.max_wall_minutes must be a finite number of "
                    f"minutes > 0 (or null), got {mw!r}"
                )
            self.max_wall_minutes = float(mw)
        # Reject bool / non-int / < 1 (None = stop at any step boundary).
        if self.stop_every is not None:
            se = self.stop_every
            if isinstance(se, bool) or not isinstance(se, int) or se < 1:
                raise ValueError(
                    "numerics.stop_every must be an integer >= 1 (or null), "
                    f"got {se!r}"
                )


def _reader_declarations():
    """What the readers declare (``kelp.readers._declare``), imported on first
    use: the one place the configuration asks a model."""
    from ..readers import _declare
    return _declare


def _side_interp_conflict(mesh_type: str, named) -> ValueError:
    return ValueError(
        f"mesh.type {mesh_type!r} with velocities on the cell sides uses "
        f"numerics.uv_interp: side (set automatically); got {named!r}")


#: mesh.grid_hash_cell_rule values (== core.mesh.GRID_HASH_CELL_RULES, pinned by test)
_GRID_HASH_CELL_RULES = ("occupancy", "legacy")


@dataclass
class MeshConfig:
    """Mesh source settings."""
    type: str = "fesomc"           # the name of a reader (kelp.readers): fesomc / fesom2 / healpix / ...
    meshpath: str = ""             # path to mesh files (ASCII dir or NC file)
    # Earth radius (m) for mesh-derived areas/metrics.  None -> the mesh
    # family default chosen by the reader: FESOM2 6_367_500.0 (the FESOM
    # namelist value), FESOM-C 6_400_000.0 (legacy Fortran family value).
    # Set explicitly only to match a model build with a non-default radius.
    r_earth: Optional[float] = None
    # Nearest-node grid-hash cell size (degrees).  None -> chosen by
    # grid_hash_cell_rule below (by default measured per mesh, starting
    # from the reader's cell sqrt(domain_area / n_nodes) * 2, floored at
    # 0.05 deg).  An explicit value is pinned and always wins; with
    # exact_nearest on, the anchor of every point inside an element is exact
    # for any cell and only the speed changes (docs/configuration.md).
    grid_hash_cell_size: Optional[float] = None
    # Exact nearest-node anchor guard: every 3x3-window hit that is not
    # provably the true nearest is resolved by the in-kernel exact search.
    # Default ON; False = the unguarded anchors bit for bit.
    exact_nearest: bool = True
    # Automatic grid-hash cell rule when grid_hash_cell_size is not set:
    # "occupancy" (default) measures window occupancy / scan
    # cost on element centres and takes the cheapest safe cell
    # (core.mesh.choose_grid_hash_cell; applied by run_tracking / kelp info
    # after the exact_nearest flag); "legacy" keeps the reader's mean-spacing
    # cell.  An explicit
    # grid_hash_cell_size always wins.  The resolved cell is stamped in the
    # output metadata (grid_hash_cell, grid_hash_cell_rule).
    grid_hash_cell_rule: Optional[str] = "occupancy"
    # Coordinate-frame rotation for pole-safe tracking (FESOM2, HEALPix,
    # FESOM 1.4 and velocities on the cell sides; the other readers refuse it).
    # None (default) -> no rotation, byte-identical behaviour.
    # "fesom2"       -> the standard FESOM Euler angles (50, 15, -90):
    #                   the computational pole sits on Greenland.
    # [a, b, g]      -> custom Euler angles in degrees.
    rotation: Optional[Union[str, List[float]]] = None
    # --- healpix-only keys (ignored by the other readers) ---------------
    # Zoom fallback when the store carries no healpix crs attrs:
    # nside = 2**healpix_zoom.
    healpix_zoom: Optional[int] = None
    # Regional crop at mesh build: pixel-centre test against [W, E, S, N]
    # (degrees; W > E = a window crossing the dateline).
    crop_bbox: Optional[List[float]] = None
    # Vertical interface depths for stores whose level axis is indices
    # (GRIB): a FESOM aux3d.out path OR an inline list of metres.  Also
    # feeds the deepest-finite-level bathymetry in 2-D.
    levels: Optional[Union[str, List[float]]] = None
    # Mesh mapping of the pixelation (docs/healpix.md §1 and §1b):
    # "dual"  -> nodes = pixel centres, corner dual cells as elements
    #            (node-layout u/v => uv_interp: barycentric);
    # "pixel" -> elements = the pixels themselves, nodes = pixel corners
    #            (element-layout u/v => the fused leastsq kernels;
    #            v1 is 2-D only, no sampling / spatial Kh).
    healpix_geometry: str = "dual"
    # The variables of mesh.meshpath whose finite values at record 0 (on the
    # tracked level) form the wet mask, in place of the u / v found there:
    # one or two names, e.g. [uo, vo] of an ocean-velocity store when the
    # tracked velocity (sea ice) is NaN in open water.  The data store's grid
    # must equal that store's (checked in the reader's prepare).  None (the
    # default) = the mask from u and v of mesh.meshpath, as before; required
    # by a pure-ice HEALPix run.  Dropped from the run record, the statistics
    # compatibility record and the shared-fields tag while None.
    wet_mask_vars: Optional[List[str]] = None
    # --- fesom14-only key (refused for the other mesh types) ------------
    # Euler angles [alpha, beta, gamma] (degrees, as in the run's namelist)
    # of the rotated frame a FESOM 1.4 ASCII mesh is stored in; the reader
    # rotates the coordinates back to geographic on load.  None = the mesh
    # is geographic.  Never defaulted: the reader warns when a global mesh
    # without an Arctic node is loaded without it.  Unrelated to `rotation`
    # (the frame KELP tracks in).
    input_rotation: Optional[List[float]] = None
    # The options the reader of ``type`` declares (kelp.readers._declare), with
    # their defaults.  In a file they are keys of the mesh section itself.
    options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.r_earth is not None and self.r_earth <= 0:
            raise ValueError(
                f"mesh.r_earth must be > 0 when set, got {self.r_earth}"
            )
        self.exact_nearest = bool(self.exact_nearest)
        if self.grid_hash_cell_rule is None:        # YAML null = the default, like the siblings
            self.grid_hash_cell_rule = "occupancy"
        rule = str(self.grid_hash_cell_rule).lower()
        if rule not in _GRID_HASH_CELL_RULES:
            raise ValueError(
                "mesh.grid_hash_cell_rule must be 'occupancy' or 'legacy', "
                f"got {self.grid_hash_cell_rule!r}")
        self.grid_hash_cell_rule = rule
        if self.grid_hash_cell_size is not None:
            try:
                if _is_boolean(self.grid_hash_cell_size):
                    raise TypeError("a boolean")              # true -> 1.0
                cell = float(self.grid_hash_cell_size)
            except (TypeError, ValueError):
                cell = float("nan")
            # The mesh refuses a pinned cell outside (0, 45) on every rebuild;
            # accepting it here would break the first rebuild after the pin.
            if not math.isfinite(cell) or not 0.0 < cell < _GRID_HASH_CELL_MAX:
                raise ValueError(
                    "mesh.grid_hash_cell_size must be a finite value in "
                    f"(0, {_GRID_HASH_CELL_MAX:g}) degrees when set, got "
                    f"{self.grid_hash_cell_size!r}"
                )
            self.grid_hash_cell_size = cell
        self.options = _reader_declarations().resolve_mesh_options(self.type, self.options)
        if self.healpix_geometry not in ("dual", "pixel"):
            raise ValueError(
                "mesh.healpix_geometry must be 'dual' or 'pixel', got "
                f"{self.healpix_geometry!r}"
            )
        if self.wet_mask_vars is not None:
            if self.type != "healpix":
                raise ValueError("mesh.wet_mask_vars applies to mesh.type healpix only")
            names = self.wet_mask_vars
            ok = (isinstance(names, (list, tuple)) and 1 <= len(names) <= 2
                  and all(isinstance(n, str) and n.strip() for n in names))
            if not ok:
                raise ValueError(
                    "mesh.wet_mask_vars must be a list of one or two variable names "
                    f"of mesh.meshpath (e.g. [uo, vo]), got {names!r}")
            self.wet_mask_vars = [str(n) for n in names]
        if self.healpix_zoom is not None:
            if (isinstance(self.healpix_zoom, bool)
                    or not isinstance(self.healpix_zoom, int)
                    or self.healpix_zoom < 0):
                raise ValueError(
                    f"mesh.healpix_zoom must be an integer >= 0, got "
                    f"{self.healpix_zoom!r}")
        if self.crop_bbox is not None:
            try:
                if isinstance(self.crop_bbox, (str, bytes)):
                    raise TypeError("a string, not a list")   # '1234' -> 4 digits
                vals = [float(x) for x in self.crop_bbox]
            except (TypeError, ValueError):
                vals = None
            if (vals is None or len(vals) != 4
                    or not all(math.isfinite(v) for v in vals)):
                raise ValueError(
                    "mesh.crop_bbox must be [W, E, S, N] (4 finite degrees), "
                    f"got {self.crop_bbox!r}")
            if not (-90.0 <= vals[2] < vals[3] <= 90.0):
                raise ValueError(
                    "mesh.crop_bbox latitudes must satisfy "
                    f"-90 <= S < N <= 90, got S={vals[2]}, N={vals[3]}")
            self.crop_bbox = vals
        if self.levels is not None and not isinstance(self.levels, str):
            try:
                vals = [float(x) for x in self.levels]
            except (TypeError, ValueError):
                vals = None
            if (vals is None or len(vals) < 2
                    or not all(math.isfinite(v) for v in vals)):
                raise ValueError(
                    "mesh.levels must be an aux3d.out path or a list of "
                    f">= 2 finite interface depths (m), got {self.levels!r}")
            self.levels = vals
        if self.rotation is not None:
            if isinstance(self.rotation, str):
                if self.rotation != "fesom2":
                    raise ValueError(
                        f"mesh.rotation must be 'fesom2' or a 3-list of "
                        f"Euler angles, got {self.rotation!r}")
            else:
                try:
                    vals = [float(x) for x in self.rotation]
                except (TypeError, ValueError):
                    vals = None
                if (vals is None or len(vals) != 3
                        or not all(math.isfinite(v) for v in vals)):
                    raise ValueError(
                        f"mesh.rotation must be 'fesom2' or a 3-list of "
                        f"finite Euler angles (deg), got {self.rotation!r}")
                self.rotation = vals
        if self.input_rotation is not None and self.type != "fesom14":
            # the other readers would ignore it: a mesh stored in a rotated
            # frame would then be read as geographic without a word
            raise ValueError(
                "mesh.input_rotation is set, but mesh.type is "
                f"{self.type!r}: the angles of the frame a mesh is stored in "
                "apply to FESOM 1.4 ASCII meshes only (mesh.type: fesom14). "
                "Remove mesh.input_rotation (mesh.rotation sets the frame "
                "KELP tracks in)")
        if self.input_rotation is not None:
            vals = None
            if not isinstance(self.input_rotation, (str, bytes)):
                try:
                    items = list(self.input_rotation)
                    if not any(_is_boolean(x) for x in items):
                        vals = [float(x) for x in items]
                except (TypeError, ValueError):
                    vals = None
            if (vals is None or len(vals) != 3
                    or not all(math.isfinite(v) for v in vals)):
                raise ValueError(
                    "mesh.input_rotation must be the 3 finite Euler angles "
                    "[alpha, beta, gamma] (deg) of the frame a FESOM 1.4 "
                    "ASCII mesh is stored in, as in the run's namelist, got "
                    f"{self.input_rotation!r}")
            self.input_rotation = vals


def ts_convention_refusal(value: object) -> str:
    """The message refusing ``value`` as ``data.ts_convention``."""
    return ("data.ts_convention must be 'eos80' (potential temperature and practical "
            "salinity: FESOM2, FESOM 1.4, FESOM-C, every model run with EOS-80) or 'teos10' "
            "(Conservative Temperature and Absolute Salinity: a model run with TEOS-10), "
            f"got {value!r}")


# ---------------------------------------------------------------------------
# data.aux_streams: the auxiliary streams of a run
# ---------------------------------------------------------------------------

#: The readers of plain fields and of nodes that a stream may name
#: (``data.aux_streams.<name>.reader``); the others, on the nodes or the cells of
#: the run's own mesh, are those of the registry with ``open_stream``.
STREAM_READERS: Tuple[str, ...] = ("cf_latlon", "fesom2", "healpix")
#: The keys of one stream, in the order the refusals list them.
AUX_STREAM_KEYS: Tuple[str, ...] = (
    "reader", "path", "variables", "time_averaging", "time_stamp", "time_window",
    "time_offset", "vector_frame", "lon_name", "lat_name", "time_name", "healpix_zoom")
#: The stream name the run's own velocity data would take; no stream may use it.
_RESERVED_STREAM_NAME = "primary"
_STREAM_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
_ROLE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
_GRIB_SUFFIXES = (".grib", ".grb", ".grib2", ".grb2")
_GRIB_MAGIC = b"GRIB"
_STAMP_KEYS = ("time_stamp", "time_window", "time_offset")
_VARIABLE_FORMS = ("a variable name, a non-empty list of variable names (summed) or "
                   "{name: <variable name or list>, units: <units>}")
_NO_CLOCK = (
    "no clock: say how the records are placed in time, e.g. time_averaging: mean (model "
    "means stamped at the end of their window), time_stamp: start with its time_window (a "
    "product stamped at the window start, as stores written from GRIB), or time_stamp: "
    "end + time_window: 1 h (hourly means stamped at the end of their hour)")


@dataclass(frozen=True)
class AuxVariable:
    """One role of a stream: the source variable(s) read for it.

    Attributes
    ----------
    role : str
        The role name modules ask for (``swr``, ``chl``, ``u10``).
    names : tuple of str
        The source variable(s), in config order; more than one are summed
        elementwise at load.
    units : str or None
        The units the configuration states for the role, or None.
    """
    role: str
    names: Tuple[str, ...]
    units: Optional[str] = None


@dataclass(frozen=True)
class AuxStreamConfig:
    """The settings of one auxiliary stream (``data.aux_streams.<name>``).

    Built by :func:`parse_aux_streams`; ``path`` holds the paths as given,
    made absolute against the configuration folder when the stream comes
    from a YAML file.  Exactly one clock form is set: ``time_averaging``, or
    ``time_stamp`` + ``time_window`` (with ``time_offset`` optionally).
    """
    name: str
    reader: str
    path: Tuple[str, ...]
    variables: Tuple[AuxVariable, ...]
    time_averaging: Optional[str] = None
    time_stamp: Optional[str] = None
    time_window: Optional[str] = None
    time_offset: Optional[str] = None
    vector_frame: str = "geographic"
    lon_name: Optional[str] = None
    lat_name: Optional[str] = None
    time_name: Optional[str] = None
    healpix_zoom: Optional[int] = None
    fill_gaps: bool = False     # data.fill_gaps, set by the run: no key of the stream

    @property
    def prefix(self) -> str:
        """The head of every message about the stream."""
        return f"data.aux_streams.{self.name}: "

    def canonical(self) -> dict:
        """The record and attribute form of the stream: every key, ``None``
        included, ``path`` as a list, ``variables`` as ``{role: {"names":
        [...], "units": ...}}``."""
        return {
            "name": self.name,
            "reader": self.reader,
            "path": list(self.path),
            "variables": {v.role: {"names": list(v.names), "units": v.units}
                          for v in self.variables},
            "time_averaging": self.time_averaging,
            "time_stamp": self.time_stamp,
            "time_window": self.time_window,
            "time_offset": self.time_offset,
            "vector_frame": self.vector_frame,
            "lon_name": self.lon_name,
            "lat_name": self.lat_name,
            "time_name": self.time_name,
            "healpix_zoom": self.healpix_zoom,
        }


def _stream_path(p: str, config_dir: Optional[Path]) -> str:
    """``p`` made absolute against ``config_dir`` (``~`` expanded) as
    :func:`_resolve_paths` does for the other paths; kept as given without a
    folder."""
    if config_dir is None:
        return p
    expanded = Path(p).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str((config_dir / expanded).resolve())


def _refuse_grib(prefix: str, paths: Tuple[str, ...]) -> None:
    """Refuse a GRIB file among ``paths``: by its suffix, or by the first four
    bytes of every file that exists (a glob: of each match)."""
    for p in paths:
        expanded = str(Path(p).expanduser())
        files = (sorted(glob.glob(expanded)) if any(c in expanded for c in "*?[")
                 else [expanded])
        for f in [p] + files:
            if Path(f).suffix.lower() in _GRIB_SUFFIXES:
                raise ValueError(f"{prefix}path {f!r} is a GRIB file; convert to NetCDF or "
                                 "Zarr first")
        for f in files:
            if not Path(f).is_file():
                continue
            try:
                with open(f, "rb") as fh:
                    head = fh.read(len(_GRIB_MAGIC))
            except OSError:
                continue
            if head == _GRIB_MAGIC:
                raise ValueError(f"{prefix}path {f!r} is a GRIB file; convert to NetCDF or "
                                 "Zarr first")


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _parse_aux_variable(prefix: str, role: Any, value: Any) -> AuxVariable:
    if not isinstance(role, str) or _ROLE_NAME_RE.fullmatch(role) is None:
        raise ValueError(f"{prefix}variables: the role name {role!r} must be a lower-case "
                         "letter followed by lower-case letters, digits or underscores")
    where = f"{prefix}variables.{role}"
    units = None
    if isinstance(value, Mapping):
        unknown = [k for k in value if k not in ("name", "units")]
        if unknown:
            raise ValueError(f"{where}: unknown key {unknown[0]!r}; valid: name, units")
        if "name" not in value:
            raise ValueError(f"{where}: name is required ({_VARIABLE_FORMS})")
        units = value.get("units")
        if units is not None and not _is_name(units):
            raise ValueError(f"{where}.units must be a non-empty string, got {units!r}")
        value = value["name"]
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{where}: the list of variable names is empty")
        names = tuple(value)
    else:
        names = (value,)
    if not all(_is_name(n) for n in names):
        raise ValueError(f"{where} must be {_VARIABLE_FORMS}, got {value!r}")
    return AuxVariable(role=role, names=names, units=units)


def _parse_paths(prefix: str, raw: Any, config_dir: Optional[Path]) -> Tuple[str, ...]:
    """A ``path`` key: one text or a list, made absolute against ``config_dir``; no GRIB file."""
    entries = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    if not entries or not all(_is_name(p) for p in entries):
        raise ValueError(f"{prefix}path must be a non-empty string or a non-empty list of "
                         f"non-empty strings, got {raw!r}")
    path = tuple(_stream_path(p, config_dir) for p in entries)
    _refuse_grib(prefix, path)
    return path


def _parse_clock(prefix: str, opts: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    """The four time keys of ``opts`` (those that are set): exactly one form, ``time_averaging``
    or ``time_stamp`` + ``time_window`` (with ``time_offset`` optionally)."""
    averaging = opts.get("time_averaging")
    stamp_keys = [k for k in _STAMP_KEYS if k in opts]
    if averaging is not None and stamp_keys:
        raise ValueError(f"{prefix}time_averaging and {' / '.join(stamp_keys)} are two ways to "
                         "place the records in time; give one of them")
    if averaging is not None and averaging not in _VALID_TIME_AVERAGING:
        raise ValueError(f"{prefix}time_averaging must be 'mean' or 'instant', got "
                         f"{averaging!r}")
    stamps = {k: opts.get(k) for k in _STAMP_KEYS}
    if stamp_keys:
        try:  # the primary's own check of the record-time options
            DataConfig(**stamps)
        except ValueError as exc:
            raise ValueError(f"{prefix}{exc}") from None
    if averaging is None and "time_stamp" not in opts:
        raise ValueError(f"{prefix}{_NO_CLOCK}")
    return {"time_averaging": averaging, **stamps}


def _parse_aux_stream(name: Any, raw: Any, config_dir: Optional[Path],
                      registry: Any) -> AuxStreamConfig:
    """One stream of :func:`parse_aux_streams`; ``registry`` is ``kelp.readers``
    (only used without a name of :data:`STREAM_READERS`)."""
    prefix = f"data.aux_streams.{name}: "
    if not isinstance(name, str) or _STREAM_NAME_RE.fullmatch(name) is None:
        raise ValueError(f"{prefix}a stream name is a lower-case letter followed by at most 31 "
                         "lower-case letters, digits or underscores")
    if name == _RESERVED_STREAM_NAME:
        raise ValueError(f"{prefix}the name {name!r} is reserved for the run's own velocity "
                         "data; choose another name")
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}the settings must be a mapping of keys, got "
                         f"{type(raw).__name__} {raw!r}")
    unknown = [k for k in raw if k not in AUX_STREAM_KEYS]
    if unknown:
        listed = ", ".join(repr(k) for k in unknown)
        raise ValueError(f"{prefix}unknown key{'s' if len(unknown) > 1 else ''} {listed}; "
                         f"valid: {', '.join(AUX_STREAM_KEYS)}")
    opts = {k: v for k, v in raw.items() if v is not None}
    # reader
    reader = opts.get("reader")
    if reader is None:
        raise ValueError(f"{prefix}reader is required; "
                         f"valid: {', '.join(registry.stream_reader_names())}")
    if not isinstance(reader, str):
        raise ValueError(f"{prefix}reader must be a reader name, got {reader!r}; "
                         f"valid: {', '.join(registry.stream_reader_names())}")
    if reader not in STREAM_READERS:
        try:
            found = registry.get_reader(reader)
        except KeyError as exc:
            raise ValueError(f"{prefix}{exc.args[0]}") from None
        if not hasattr(found, "open_stream"):
            raise ValueError(f"{prefix}reader {reader!r} is not a stream reader in this version; "
                             f"valid: {', '.join(registry.stream_reader_names())}")
    # path
    raw_path = opts.get("path")
    if raw_path is None:
        raise ValueError(f"{prefix}path is required: a file, a directory, a glob, a Zarr "
                         "store, a kerchunk reference, or a list of these")
    path = _parse_paths(prefix, raw_path, config_dir)
    # variables
    raw_vars = opts.get("variables")
    if raw_vars is None:
        raise ValueError(f"{prefix}variables is required: a mapping from a role name to "
                         f"{_VARIABLE_FORMS}")
    if not isinstance(raw_vars, Mapping):
        raise ValueError(f"{prefix}variables must be a mapping from role names to variable "
                         f"names, got {raw_vars!r}")
    if not raw_vars:
        raise ValueError(f"{prefix}variables is empty; name at least one role, e.g. "
                         "swr: <variable name>")
    variables = tuple(_parse_aux_variable(prefix, r, v) for r, v in raw_vars.items())
    clock = _parse_clock(prefix, opts)
    # the vector frame
    frame = opts.get("vector_frame", "geographic")
    if frame == "grid":
        raise ValueError(f"{prefix}vector_frame: grid-relative vectors are not rotated in this "
                         "version; valid: geographic")
    if frame != "geographic":
        raise ValueError(f"{prefix}vector_frame must be 'geographic', got {frame!r}")
    # the keys of one reader
    for key in ("lon_name", "lat_name", "time_name"):
        if key in opts:
            if reader != "cf_latlon":
                raise ValueError(f"{prefix}{key} is a key of reader cf_latlon; this stream's "
                                 f"reader is {reader}")
            if not _is_name(opts[key]):
                raise ValueError(f"{prefix}{key} must be a variable name, got {opts[key]!r}")
    zoom = opts.get("healpix_zoom")
    if zoom is not None:
        if reader != "healpix":
            raise ValueError(f"{prefix}healpix_zoom is a key of reader healpix; this stream's "
                             f"reader is {reader}")
        if (_is_boolean(zoom) or not isinstance(zoom, numbers.Integral) or zoom < 0):
            raise ValueError(f"{prefix}healpix_zoom must be an integer >= 0, got {zoom!r}")
        zoom = int(zoom)
    return AuxStreamConfig(
        name=name, reader=reader, path=path, variables=variables, **clock,
        vector_frame=frame, lon_name=opts.get("lon_name"), lat_name=opts.get("lat_name"),
        time_name=opts.get("time_name"), healpix_zoom=zoom)


def parse_aux_streams(raw: Any, config_dir: Optional[Path]
                      ) -> Optional[Dict[str, AuxStreamConfig]]:
    """Parse ``data.aux_streams`` strictly.

    Parameters
    ----------
    raw : mapping or None
        Stream name -> its settings (the keys of :data:`AUX_STREAM_KEYS`).
    config_dir : Path or None
        The configuration folder: relative paths are made absolute against
        it (``~`` expanded); ``None`` keeps them as given.

    Returns
    -------
    dict or None
        Stream name -> :class:`AuxStreamConfig` in config order; ``None`` for
        ``None`` or an empty mapping (no stream).

    Raises
    ------
    ValueError
        A message beginning ``data.aux_streams.<name>: `` for a refused name,
        key or value (a GRIB file among the paths included: its suffix, or
        the first four bytes of a file that exists), and for two names ``x``
        and ``x_time``, whose trajectory attributes would collide.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("data.aux_streams must be a mapping of stream names to their settings "
                         f"(or empty), got {type(raw).__name__} {raw!r}")
    if not raw:
        return None
    registry = None
    if any(isinstance(settings, Mapping) and settings.get("reader") not in STREAM_READERS
           for settings in raw.values()):
        # imported only where a stream names no reader of STREAM_READERS
        from .. import readers as registry
    parsed = {name: _parse_aux_stream(name, settings, config_dir, registry)
              for name, settings in raw.items()}
    for name in parsed:
        # aux_stream_<x>_time is the clock attribute of x and the settings
        # attribute of x_time: the two names would write one attribute
        if f"{name}_time" in parsed:
            raise ValueError(
                f"data.aux_streams.{name}_time: the stream names {name} and {name}_time "
                f"collide: the trajectory attribute aux_stream_{name}_time would hold both "
                f"the settings of {name}_time and the clock of {name}; rename one of them")
    return parsed


def _parsed_streams(value: Any) -> bool:
    """True when ``value`` is a mapping built by :func:`parse_aux_streams`."""
    return (isinstance(value, Mapping) and bool(value)
            and all(isinstance(v, AuxStreamConfig) and v.name == k for k, v in value.items()))


# ---------------------------------------------------------------------------
# data.maps: static 2-D fields on a longitude-latitude grid
# ---------------------------------------------------------------------------

#: The keys of one map, in the order the refusals list them.
MAP_KEYS: Tuple[str, ...] = ("path", "variable", "positive", "units", "lon_name", "lat_name")
_POSITIVE = ("up", "down")


@dataclass(frozen=True)
class MapConfig:
    """The settings of one map (``data.maps.<name>``), built by :func:`parse_maps`.

    A map is one 2-D variable without a time, on a rectilinear longitude-latitude
    grid, that a physics module reads.

    Attributes
    ----------
    name : str
    path : str
        The file or Zarr store, absolute when it comes from a YAML file.
    variable : str
        The variable in it.
    positive : str or None
        ``"up"`` (heights) or ``"down"`` (depths), where the variable has no CF
        attribute ``positive`` or a wrong one.
    units : str or None
        The units, where the variable has no attribute or a wrong one.
    lon_name, lat_name : str or None
        The coordinate variables, where they cannot be told by their attributes.
    """
    name: str
    path: str
    variable: str
    positive: Optional[str] = None
    units: Optional[str] = None
    lon_name: Optional[str] = None
    lat_name: Optional[str] = None

    def canonical(self) -> dict:
        """The form of the run records: every key, ``None`` included."""
        return {"name": self.name, **{key: getattr(self, key) for key in MAP_KEYS}}


def _parse_map(name: Any, raw: Any, config_dir: Optional[Path]) -> MapConfig:
    """One map of :func:`parse_maps`."""
    prefix = f"data.maps.{name}: "
    if not isinstance(name, str) or _STREAM_NAME_RE.fullmatch(name) is None:
        raise ValueError(f"{prefix}the name {name!r} is refused; valid: a lower-case letter "
                         "followed by at most 31 lower-case letters, digits or underscores")
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}the settings are {raw!r}; valid: a mapping of the keys "
                         f"{', '.join(MAP_KEYS)}")
    unknown = [k for k in raw if k not in MAP_KEYS]
    if unknown:
        listed = ", ".join(repr(k) for k in unknown)
        raise ValueError(f"{prefix}unknown key{'s' if len(unknown) > 1 else ''} {listed}; "
                         f"valid: {', '.join(MAP_KEYS)}")
    opts = {k: v for k, v in raw.items() if v is not None}
    for key, valid in (("path", "one file or Zarr store"),
                       ("variable", "the name of a variable of the file")):
        if key not in opts:
            raise ValueError(f"{prefix}{key} is required; valid: {valid}")
    for key, valid in (("path", "one file or Zarr store, not a list"),
                       ("variable", "the name of a variable of the file"),
                       ("units", "a units text"), ("lon_name", "the name of a variable"),
                       ("lat_name", "the name of a variable")):
        if key in opts and not _is_name(opts[key]):
            raise ValueError(f"{prefix}{key} {opts[key]!r}; valid: {valid}")
    if any(c in opts["path"] for c in "*?["):
        raise ValueError(f"{prefix}path {opts['path']!r} is a pattern; valid: one file or Zarr "
                         "store")
    if opts.get("positive") not in (None, *_POSITIVE):
        raise ValueError(f"{prefix}positive {opts['positive']!r}; valid: up (the values are "
                         "heights) or down (they are depths)")
    opts["path"] = _stream_path(opts["path"], config_dir)
    _refuse_grib(prefix, (opts["path"],))
    return MapConfig(name=name, **opts)


def parse_maps(raw: Any, config_dir: Optional[Path]) -> Optional[Dict[str, MapConfig]]:
    """Parse ``data.maps`` strictly.

    Parameters
    ----------
    raw : mapping or None
        Map name -> its settings (the keys of :data:`MAP_KEYS`).
    config_dir : Path or None
        The configuration folder, as for :func:`parse_aux_streams`.

    Returns
    -------
    dict or None
        Map name -> :class:`MapConfig` in config order; ``None`` for ``None`` or
        an empty mapping.

    Raises
    ------
    ValueError
        ``data.maps.<name>: ...; valid: ...`` for a refused name, key or value.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"data.maps: {raw!r}; valid: a mapping of map names to their settings "
                         f"({', '.join(MAP_KEYS)})")
    return {name: _parse_map(name, settings, config_dir)
            for name, settings in raw.items()} or None


def _parsed_maps(value: Any) -> bool:
    """True when ``value`` is a mapping built by :func:`parse_maps`."""
    return (isinstance(value, Mapping) and bool(value)
            and all(isinstance(v, MapConfig) and v.name == k for k, v in value.items()))


# ---------------------------------------------------------------------------
# data.eddy_velocity: the eddy-induced velocity of the ocean model
# ---------------------------------------------------------------------------

#: The keys of the block, in the order the refusals list them.
EDDY_VELOCITY_KEYS: Tuple[str, ...] = (
    "path", "var_u", "var_v", "var_w", "axes", "time_averaging", *_STAMP_KEYS)


@dataclass(frozen=True)
class EddyVelocityConfig:
    """The settings of ``data.eddy_velocity``, built by :func:`parse_eddy_velocity`: the
    velocity by which a model without eddies moves heat and salt besides the current (Gent and
    McWilliams 1990), added to the current of the run.

    Attributes
    ----------
    path : tuple of str
        Where its files are; empty: with those of the currents (``data.ncinput``,
        :func:`eddy_velocity_paths`).
    var_u, var_v, var_w : str
        The variables.
    axes : tuple of float or None
        The Euler angles (degrees) of the frame ``var_u`` and ``var_v`` are written in; None:
        east and north.
    time_averaging, time_stamp, time_window, time_offset : str or None
        The clock, exactly one form, as for an auxiliary stream.
    """
    path: Tuple[str, ...]
    var_u: str
    var_v: str
    var_w: str
    axes: Optional[Tuple[float, float, float]]
    time_averaging: Optional[str] = None
    time_stamp: Optional[str] = None
    time_window: Optional[str] = None
    time_offset: Optional[str] = None
    fill_gaps: bool = False     # data.fill_gaps, set by the run: no key of the block
    name: ClassVar[str] = "eddy_velocity"
    prefix: ClassVar[str] = "data.eddy_velocity: "

    def canonical(self) -> dict:
        """The form of the run records: every key, ``None`` included, ``path`` as a list,
        ``axes`` as a list or ``"geographic"``."""
        return {**{key: getattr(self, key) for key in EDDY_VELOCITY_KEYS},
                "path": list(self.path),
                "axes": "geographic" if self.axes is None else list(self.axes)}


def _parse_axes(prefix: str, value: Any, named: Mapping[str, Tuple[float, float, float]]
                ) -> Optional[Tuple[float, float, float]]:
    """``axes`` as three angles, None for geographic; ``named``: the frames of the reader."""
    if value == "geographic":
        return None
    if isinstance(value, str) and value in named:
        return named[value]
    if (isinstance(value, (list, tuple)) and len(value) == 3
            and all(isinstance(a, numbers.Real) and not _is_boolean(a) and math.isfinite(a)
                    for a in value)):
        return tuple(float(a) for a in value)
    frames = "".join(f", {name} (= {', '.join(f'{a:g}' for a in angles)})"
                     for name, angles in named.items())
    said = "axes is required" if value is None else f"axes {value!r}"
    raise ValueError(f"{prefix}{said}; valid: geographic{frames} or the three angles [alpha, "
                     "beta, gamma] of the model's namelist, in degrees")


def parse_eddy_velocity(raw: Any, config_dir: Optional[Path], mesh_type: str
                        ) -> Optional[EddyVelocityConfig]:
    """Parse ``data.eddy_velocity`` strictly.

    Parameters
    ----------
    raw : mapping or None
        The keys of :data:`EDDY_VELOCITY_KEYS`; only ``axes`` is required.  Without a clock
        the records are means stamped at the end of their window (``time_averaging: mean``).
    config_dir : Path or None
        The configuration folder, as for :func:`parse_aux_streams`.
    mesh_type : str
        ``mesh.type``: its reader declares the names of the variables and of the axes.

    Returns
    -------
    EddyVelocityConfig or None
        None for None (no block).

    Raises
    ------
    ValueError
        ``data.eddy_velocity: ...`` for a reader that adds no such velocity and for a refused
        key or value.
    """
    if raw is None:
        return None
    prefix = EddyVelocityConfig.prefix
    declarations = _reader_declarations()
    declared = declarations.declaration(mesh_type).eddy_velocity
    if declared is None:
        raise ValueError(f"{prefix}the reader of mesh.type {mesh_type!r} adds no eddy-induced "
                         "velocity; valid: mesh.type "
                         + " or ".join(declarations.eddy_velocity_types()))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix}the settings must be a mapping of the keys "
                         f"{', '.join(EDDY_VELOCITY_KEYS)}, got {type(raw).__name__} {raw!r}")
    unknown = [k for k in raw if k not in EDDY_VELOCITY_KEYS]
    if unknown:
        listed = ", ".join(repr(k) for k in unknown)
        raise ValueError(f"{prefix}unknown key{'s' if len(unknown) > 1 else ''} {listed}; "
                         f"valid: {', '.join(EDDY_VELOCITY_KEYS)}")
    names = {key: raw.get(key, getattr(declared, key)) for key in ("var_u", "var_v", "var_w")}
    if names["var_w"] is None:
        raise ValueError(f"{prefix}var_w is null: without the vertical part the water is pushed "
                         "through bed and surface; valid: the name of its variable, or no key "
                         f"for {declared.var_w}")
    for key, value in names.items():
        if not _is_name(value):
            raise ValueError(f"{prefix}{key} {value!r}; valid: the name of one variable")
    opts = {k: v for k, v in raw.items() if v is not None}
    if not any(k in opts for k in ("time_averaging", *_STAMP_KEYS)):
        opts["time_averaging"] = "mean"
    path = _parse_paths(prefix, opts["path"], config_dir) if "path" in opts else ()
    axes = _parse_axes(prefix, opts.get("axes"), declared.axes)
    try:
        clock = _parse_clock(prefix, opts)
    except ValueError as exc:   # the shared check names the keys of the currents
        own = prefix.removesuffix(": ")
        raise ValueError(re.sub(r"\bdata\.(?=time_)", f"{own}.", str(exc))) from None
    return EddyVelocityConfig(path=path, **names, axes=axes, **clock)


def eddy_velocity_paths(data: "DataConfig") -> Tuple[str, ...]:
    """Where the files of ``data.eddy_velocity`` are: its ``path``, else ``data.ncinput``."""
    if data.eddy_velocity.path:
        return data.eddy_velocity.path
    given = data.ncinput
    return tuple(given) if isinstance(given, (list, tuple)) else (given,)


def refuse_unread_streams(cfg) -> None:
    """Refuse auxiliary streams and maps in a run without physics modules.

    Every entry (``load_config``, ``resolve_config``, ``kelp info``,
    ``kelp run``, ``run_tracking``) calls it before the modules are resolved,
    so a path that skips the resolution never lets a stream into a record.

    Raises
    ------
    ValueError
        ``data.aux_streams.<first name> is read by no module; remove it``
        when ``cfg.data.aux_streams`` is not empty and ``cfg.modules`` is
        absent or empty; the same for ``data.maps``.
    """
    if getattr(cfg, "modules", None):
        return
    for key in ("aux_streams", "maps"):
        given = getattr(getattr(cfg, "data", None), key, None)
        if given:
            raise ValueError(f"data.{key}.{next(iter(given))} is read by no module; remove it")


@dataclass
class DataConfig:
    """Input/output paths and data properties.

    ``time_averaging`` describes whether the velocity fields in the input
    files are **time-averaged** (``"mean"``) or **instantaneous snapshots**
    (``"instant"``).  This is important because time-averaged output
    (e.g. FESOM2 monthly means) has timestamps at the *end* of the
    averaging window, so the effective time must be shifted to the
    *midpoint* of each window.  This field should always be set
    explicitly; if omitted a warning is printed with a suggestion based
    on the mesh type.  ``time_stamp`` / ``time_window`` / ``time_offset``
    say what the stamps mean, for every mesh type: with any reader but
    FESOM 1.4 the stamp and the window (with the offset when the stamps sit
    early or late) take the place of ``time_averaging`` (refused next to
    them when the run starts), and the record times are resolved from them
    once, at the open.  ``mesh.type: fesom14`` is the exception: its reader
    resolves what time each record represents from the files,
    ``time_averaging`` is refused there, the keys decide over the files'
    time bounds and output schedule, and the offset may also be given
    alone.

    ``fill_gaps`` (default False) lets a run go on over a record that is missing in an
    otherwise even series (:func:`kelp.readers.check_missing_records`).

    ``ts_convention`` says what the model's temperature and salinity are:
    ``"eos80"`` (default; potential temperature and practical salinity, as
    FESOM2, FESOM 1.4, FESOM-C and every model run with EOS-80 write) or
    ``"teos10"`` (Conservative Temperature and Absolute Salinity, of a model
    run with TEOS-10).  It is read by the derived densities of
    ``statistics.derived`` and by the modules that say so
    (``reads_ts_convention()``: ``buoyancy`` with a settling law).  Only
    ``teos10`` is ever recorded, so no key and an explicit ``eos80`` are the
    same run: in the ``data`` section of the run record and of a statistics
    store's compatibility record when such a module is configured, in the
    ``statistics`` section when it has ``derived`` entries.

    ``aux_streams`` holds the auxiliary streams (``data.aux_streams``): fields
    read from other files on their own clock, for the physics modules.
    ``None`` (default) or stream name -> :class:`AuxStreamConfig`;
    :func:`load_config` parses the YAML mapping with the configuration
    folder, :class:`AppConfig` a raw mapping set in code (paths kept as
    given).

    ``maps`` holds the maps (``data.maps``): static 2-D fields on a
    longitude-latitude grid that a physics module reads.  ``None`` (default)
    or map name -> :class:`MapConfig`, parsed like the streams
    (:func:`parse_maps`).

    ``eddy_velocity`` holds the eddy-induced velocity of the ocean model that is
    added to the current (``data.eddy_velocity``).  ``None`` (default) or an
    :class:`EddyVelocityConfig`, parsed like the streams
    (:func:`parse_eddy_velocity`).
    """
    ncinput: str | list[str] = ""              # velocity NetCDF file or directory
    ncinput_u: str | list[str] = ""            # separate u file(s), for a reader that takes them (structured C-grid output)
    ncinput_v: str | list[str] = ""            # separate v file (empty = u+v in same ncinput)
    ncinput_w: str | list[str] = ""            # separate w file (empty = no w or w in ncinput)
    ncinput_eta: str | list[str] = ""          # separate ssh store (healpix: the 2-D store; empty = ssh in ncinput or auto-derived sibling)
    ncinput_scalars: str | list[str] = ""      # separate files or stores of the scalars a run reads (healpix, C-grid output)
    inicloud: str = ""             # initial particle positions file
    output_path: str = ""          # trajectory NetCDF output (empty = in-memory only)
    time_averaging: Optional[str] = None  # "mean" or "instant" (None triggers warning)
    # Global index of inicloud's first particle in the full release (a shard
    # of a sharded run); None = the seed file's '# kelp particle_offset N'
    # header (utils/split_seeds.py) or 0.  Keys every random draw.
    particle_offset: Optional[int] = None
    # --- what each record's time stamp means (every mesh type) ---------
    # fesom14: passed to the reader's open_dataset only when set; the reader
    # also resolves without them (time bounds, output schedule) and takes
    # the offset alone.  Any other mesh type: they take the place of
    # time_averaging (refused next to them when the run starts) and the
    # opened dataset's time axis is resolved from them
    # (readers.apply_time_options); the offset needs the stamp and the
    # window.  time_stamp: start | centre | end | instant (where the stamp
    # sits in its averaging window; instant = snapshots); time_window:
    # calendar_month | calendar_year | calendar_day | '<number>
    # <s|min|h|d>' (the averaging window, or the snapshot cadence); the two
    # are given together or not at all, and for fesom14 then decide over
    # the files' time bounds and output schedule.  time_offset:
    # '<+-number> <s|min|h|d>' added to the raw stamps before anything else
    # (e.g. a raw job that started mid-day).
    time_stamp: Optional[str] = None
    time_window: Optional[str] = None
    time_offset: Optional[str] = None
    # a record missing in an otherwise even series stops the run; true: a straight line in
    # time across the gap, for the currents, the streams and the eddy-induced velocity (not
    # recorded: what a run computes does not depend on it)
    fill_gaps: bool = False
    # eos80 | teos10: what the model's temperature and salinity are (only the
    # derived densities of statistics.derived read it)
    ts_convention: str = "eos80"
    # auxiliary streams: stream name -> AuxStreamConfig (parse_aux_streams);
    # None = no stream (dropped from the run and compatibility records)
    aux_streams: Optional[Dict[str, AuxStreamConfig]] = None
    # static maps: map name -> MapConfig (parse_maps); None = no map (dropped
    # from the run and compatibility records)
    maps: Optional[Dict[str, MapConfig]] = None
    # the eddy-induced velocity added to the current (parse_eddy_velocity); None =
    # not added (dropped from the run and compatibility records)
    eddy_velocity: Optional[EddyVelocityConfig] = None

    def __post_init__(self) -> None:
        if (self.time_stamp is not None or self.time_window is not None
                or self.time_offset is not None):
            # the reader's own check, imported only when a key is set
            from ..readers.fesom14._timeaxis import TimeOptions
            TimeOptions(stamp=self.time_stamp, window=self.time_window,
                        offset=self.time_offset).validate()
        if self.particle_offset is not None:
            from .release import check_particle_offset
            try:
                self.particle_offset = check_particle_offset(self.particle_offset)
            except ValueError:
                raise ValueError(
                    "data.particle_offset must be an integer >= 0 or null, got "
                    f"{self.particle_offset!r}") from None
        if (self.time_averaging is not None
                and self.time_averaging not in _VALID_TIME_AVERAGING):
            raise ValueError(
                "data.time_averaging must be 'mean', 'instant' or null, got "
                f"{self.time_averaging!r}")
        if not isinstance(self.fill_gaps, bool):
            raise ValueError(f"data.fill_gaps must be true or false, got {self.fill_gaps!r}")
        if self.ts_convention not in _VALID_TS_CONVENTIONS:
            raise ValueError(ts_convention_refusal(self.ts_convention))


@dataclass
class TimeConfig:
    """Time control.

    Two ways to specify the tracking window (``n_steps`` takes priority):

    * ``n_steps`` — number of tracking steps to perform.
    * ``end_time_idx`` — last file time index (legacy); converted to
      ``n_steps = end_time_idx - start_time_idx``.

    ``on_exhausted`` controls what happens when file time indices run out:

    * ``"stop"`` — halt the simulation (default).
    * ``"cycle"`` — wrap around to file index 0 (periodic forcing).
    """
    start_time_idx: int = 0                  # first file time index
    end_time_idx: Optional[int] = None       # legacy: last time index (use n_steps instead)
    n_steps: Optional[int] = None            # number of tracking steps (preferred)
    on_exhausted: str = "stop"               # "stop" or "cycle"
    num_runs: int = 1                        # number of realizations
    run_interval: int = 0                    # time layers between realizations
    # Delayed/staggered release (TODO 2.5): replicate the seed set into
    # ``n_pulses`` pulses at the same location(s), pulse p released
    # ``p * pulse_interval`` seconds after the run start.  n_pulses=1 +
    # pulse_interval=0 (defaults) => feature off, byte-identical.  Composes
    # additively with an optional per-particle 4th seed column (release_sec).
    n_pulses: int = 1                        # number of release pulses
    pulse_interval: float = 0.0              # seconds between pulses
    # Date-based regime (resolved by run_tracking._resolve_start_date):
    # start_date overrides start_time_idx; duration_days converts to
    # n_steps = duration_days * 86400 / dt.  With start_date the length is
    # n_steps or duration_days; end_time_idx alone is refused.
    start_date: Optional[str] = None         # e.g. "2020-01-01T00:00"
    duration_days: Optional[float] = None    # e.g. 27.9
    max_age_days: Optional[float] = None     # maximum particle age in days (None = off)
    release_dates: Optional[List[str]] = None  # explicit calendar release instants (ISO)

    def __post_init__(self) -> None:
        # resolve_time_params checked on_exhausted, but the start_date +
        # duration_days path never calls it: without this check 'Cycle'
        # would run as 'stop'.
        if self.on_exhausted not in _VALID_ON_EXHAUSTED:
            raise ValueError(
                f"time.on_exhausted must be one of {_VALID_ON_EXHAUSTED}, "
                f"got {self.on_exhausted!r}")
        # duration_days is converted only together with start_date; alone it
        # was dropped silently.
        if self.duration_days is not None:
            dd = self.duration_days
            if (isinstance(dd, bool) or not isinstance(dd, numbers.Real)
                    or not math.isfinite(float(dd)) or float(dd) <= 0.0):
                raise ValueError(
                    "time.duration_days must be a finite number of days > 0, "
                    f"got {dd!r}")
            if self.start_date is None:
                raise ValueError(
                    "time.duration_days needs time.start_date (it is converted "
                    "to n_steps from the start date); with start_time_idx set "
                    "time.n_steps instead")
        # end_time_idx - start_time_idx ignores the record start_date resolves
        # to: the window length would come from the wrong start
        if (self.start_date is not None and self.end_time_idx is not None
                and self.n_steps is None and self.duration_days is None):
            raise ValueError(
                "time.end_time_idx cannot set the length of a run that starts "
                "at time.start_date; use time.duration_days or time.n_steps "
                "with time.start_date")
        if self.max_age_days is not None:
            ma = self.max_age_days
            if (isinstance(ma, bool) or not isinstance(ma, numbers.Real)
                    or not math.isfinite(float(ma)) or float(ma) <= 0.0):
                raise ValueError(
                    "time.max_age_days must be a finite number of days > 0, "
                    f"got {ma!r}")
            self.max_age_days = float(ma)
        if self.release_dates is not None:
            import datetime as _dt
            from .release import parse_iso_date
            raw = self.release_dates
            if not isinstance(raw, (list, tuple)) or len(raw) == 0:
                raise ValueError(
                    "time.release_dates must be a non-empty list of ISO dates, "
                    f"got {raw!r}")
            normalized: List[str] = []
            for i, item in enumerate(raw):
                if isinstance(item, bool) or not isinstance(item, (str, _dt.date)):
                    raise ValueError(
                        f"time.release_dates[{i}] must be an ISO date string, "
                        f"got {type(item).__name__} {item!r}")
                text = str(item).strip()
                parse_iso_date(text, key=f"time.release_dates[{i}]")
                normalized.append(text)
            if isinstance(self.pulse_interval, bool):
                raise ValueError(
                    "time.pulse_interval must be a number of seconds, got "
                    f"{self.pulse_interval!r}; omit it next to time.release_dates")
            if self.pulse_interval and float(self.pulse_interval) != 0.0:
                raise ValueError(
                    "time.release_dates cannot be combined with "
                    f"time.pulse_interval != 0 (got {self.pulse_interval!r})")
            if isinstance(self.n_pulses, bool):
                raise ValueError(
                    "time.n_pulses must be an integer, got "
                    f"{self.n_pulses!r}; omit it next to time.release_dates (it "
                    "is set from the number of release dates)")
            if self.n_pulses not in (1, len(normalized)):
                raise ValueError(
                    f"time.n_pulses = {self.n_pulses!r} does not equal the number "
                    f"of time.release_dates ({len(normalized)}); omit "
                    "time.n_pulses so it is set from the number of release dates")
            if self.num_runs > 1:
                raise ValueError(
                    "time.release_dates cannot be combined with "
                    f"time.num_runs > 1 (got num_runs={self.num_runs!r})")
            self.n_pulses = len(normalized)
            self.release_dates = normalized


@dataclass
class AppConfig:
    """Top-level application configuration."""
    mode: ModeConfig = field(default_factory=ModeConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)
    data: DataConfig = field(default_factory=DataConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    # the optional ``statistics:`` section (strictly validated by
    # ``kelp.statistics.config.parse_statistics``); None = no in-run statistics
    statistics: Optional[StatisticsConfig] = None
    # the optional ``modules:`` section, raw: module name -> its settings (validated by the module registry
    # at load and again when a run starts); {} = no module
    modules: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # velocities on the cell sides have one interpolator: it replaces the
        # default ``leastsq``; naming any other one is a contradiction
        on_sides = _reader_declarations().velocity_layout(self.mesh) == "side"
        if self.numerics.elem_search is None:
            # the same results; no compiled whole-step kernel exists on the cell sides that the walk
            # would switch off, so it is the faster one there
            self.numerics.elem_search = "walk" if on_sides else "local"
        if on_sides:
            if self.numerics.uv_interp == "leastsq":
                self.numerics.uv_interp = "side"
            elif self.numerics.uv_interp != "side":
                raise _side_interp_conflict(self.mesh.type, self.numerics.uv_interp)
        # a raw data.aux_streams mapping set in code: parsed here, its relative
        # paths kept as given (load_config parses the YAML's with the config folder)
        streams = getattr(self.data, "aux_streams", None)
        if streams is not None and not _parsed_streams(streams):
            self.data.aux_streams = parse_aux_streams(streams, None)
        maps = getattr(self.data, "maps", None)     # the same for data.maps
        if maps is not None and not _parsed_maps(maps):
            self.data.maps = parse_maps(maps, None)
        eddy = getattr(self.data, "eddy_velocity", None)    # and for data.eddy_velocity
        if eddy is not None and not isinstance(eddy, EddyVelocityConfig):
            self.data.eddy_velocity = parse_eddy_velocity(eddy, None, self.mesh.type)
        # the one place that turns an absent or null ``modules:`` section into {}
        if self.modules is None:
            self.modules = {}
        if not isinstance(self.modules, Mapping):
            raise ValueError(
                "config section 'modules' must be a mapping of module names to their settings "
                f"(or empty), got {type(self.modules).__name__} {self.modules!r}")


def _load_yaml(path: Path) -> dict:
    """Read a YAML file, return dict."""
    try:
        return yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Config file not found: {path}") from exc


#: Where a configuration holds which keys: dotted section -> its dataclass.
_SECTION_CLASSES = {
    "mode": ModeConfig, "numerics": NumericsConfig, "numerics.diffusion": DiffusionConfig,
    "numerics.beaching": BeachingConfig, "mesh": MeshConfig, "data": DataConfig,
    "time": TimeConfig,
}

#: A key that starts with this belongs to the user: ignored without a word.
_USER_KEY_PREFIX = "x-"


def unknown_keys(data: Any) -> List[Tuple[str, str]]:
    """The keys of a configuration that nothing reads, each with the likely name.

    Covers the top level, ``mode``, ``numerics`` with ``diffusion`` and
    ``beaching``, ``mesh``, ``data`` and ``time``; ``statistics``, ``modules``,
    ``data.aux_streams``, ``data.maps`` and ``data.eddy_velocity`` refuse unknown keys
    themselves.  A key that starts with ``x-`` is the user's own and never listed.

    Parameters
    ----------
    data : dict
        The parsed YAML mapping.

    Returns
    -------
    list of (str, str)
        The dotted key and a hint (``""`` when no known name is near).
    """
    if not isinstance(data, Mapping):
        return []
    names = {"": tuple(f for f in AppConfig.__dataclass_fields__)}
    names.update({sec: tuple(cls.__dataclass_fields__) for sec, cls in _SECTION_CLASSES.items()})
    # a file gives the options of the readers as keys of the mesh section
    names["mesh"] = (*(k for k in names["mesh"] if k != "options"),
                     *_reader_declarations().declared_options())
    out = []
    for section, known in names.items():
        block: Any = data
        for part in section.split(".") if section else ():
            block = block.get(part) if isinstance(block, Mapping) else None
        if not isinstance(block, Mapping):
            continue
        lower = {k.lower(): k for k in known}
        for key in block:
            text = str(key)
            if text in known or text.startswith(_USER_KEY_PREFIX):
                continue
            homes = [f"{sec}.{text}" if sec else text for sec, ks in names.items()
                     if sec != section and text in ks]
            near = difflib.get_close_matches(text.lower(), list(lower), n=1, cutoff=0.6)
            if homes:
                hint = "it belongs at " + " or ".join(homes)
            elif near:
                hint = f"did you mean {lower[near[0]]}?"
            else:
                hint = ""
            out.append((f"{section}.{text}" if section else text, hint))
    return out


def _warn_unknown_keys(data: Any, path: Path) -> None:
    """One warning that lists every key of the file nothing reads."""
    found = unknown_keys(data)
    if not found:
        return
    many = len(found) > 1
    listed = "; ".join(key + (f" ({hint})" if hint else "") for key, hint in found)
    warnings.warn(
        f"{path.name}: {len(found)} unknown key{'s have' if many else ' has'} no effect: "
        f"{listed}. The run uses the defaults instead; correct or remove "
        f"{'them' if many else 'it'} (a key that starts with {_USER_KEY_PREFIX} is ignored "
        "without this warning)", UserWarning, stacklevel=3)


def _validate_config_dict(data: dict) -> dict:
    """Check that required sections are present."""
    required = {"mode", "numerics", "mesh", "data", "time"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Config missing sections: {sorted(missing)}")
    return data


def _build_section(cls, data: dict, section: str):
    """Create a dataclass instance from a config section, dropping the keys
    :func:`unknown_keys` has listed."""
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    # An empty YAML block (`mode:` with nothing under it) is null: defaults.
    # Anything else that is not a mapping is a malformed section.
    raw = data.get(section)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"config section {section!r} must be a mapping of keys (or "
            f"empty), got {type(raw).__name__} {raw!r}")
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    if cls is MeshConfig:
        filtered["options"] = _reader_declarations().split_mesh_section(raw, valid_keys)
    return cls(**filtered)


def _resolve_paths(cfg: AppConfig, config_dir: Path) -> None:
    """Resolve relative paths in config relative to the config file directory.

    Expands ``~`` and makes relative paths absolute using *config_dir*
    as the base.  Modifies *cfg* in place.
    """
    def _resolve(p):
        if isinstance(p, (list, tuple)):          # a YAML list of files / globs
            return [_resolve(q) for q in p]
        if not p:
            return p
        expanded = Path(p).expanduser()
        if expanded.is_absolute():
            return str(expanded)
        return str((config_dir / expanded).resolve())

    cfg.mesh.meshpath = _resolve(cfg.mesh.meshpath)
    if isinstance(cfg.mesh.levels, str):
        cfg.mesh.levels = _resolve(cfg.mesh.levels)
    cfg.data.ncinput = _resolve(cfg.data.ncinput)
    cfg.data.ncinput_u = _resolve(cfg.data.ncinput_u)
    cfg.data.ncinput_v = _resolve(cfg.data.ncinput_v)
    cfg.data.ncinput_w = _resolve(cfg.data.ncinput_w)
    cfg.data.ncinput_eta = _resolve(cfg.data.ncinput_eta)
    cfg.data.ncinput_scalars = _resolve(cfg.data.ncinput_scalars)
    cfg.data.inicloud = _resolve(cfg.data.inicloud)
    cfg.data.output_path = _resolve(cfg.data.output_path)
    # the stream paths still relative (a stream parsed without the folder),
    # then the GRIB check again on what they name now
    streams = cfg.data.aux_streams
    if streams:
        for name, spec in streams.items():
            path = tuple(_stream_path(p, config_dir) for p in spec.path)
            if path != spec.path:
                _refuse_grib(spec.prefix, path)
                streams[name] = replace(spec, path=path)
    for name, spec in (cfg.data.maps or {}).items():
        cfg.data.maps[name] = replace(spec, path=_stream_path(spec.path, config_dir))
    eddy = cfg.data.eddy_velocity
    if eddy is not None:
        path = tuple(_stream_path(p, config_dir) for p in eddy.path)
        if path != eddy.path:
            _refuse_grib(eddy.prefix, path)
            cfg.data.eddy_velocity = replace(eddy, path=path)


def load_config(path: str) -> AppConfig:
    """Load an AppConfig from a YAML file.

    Relative paths in the config are resolved relative to the config
    file's directory (not the current working directory).  ``~`` is
    expanded.  Keys nothing reads are ignored and listed in one warning
    (:func:`unknown_keys`).

    Parameters
    ----------
    path : str
        Path to the YAML configuration file.

    Returns
    -------
    AppConfig
        Fully populated configuration object with absolute paths.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    ValueError
        If required sections are missing; a ``statistics:`` section that
        :func:`kelp.statistics.config.check_statuses` refuses for the run's
        statuses (an item type that does not handle the module statuses 6-8
        the run's modules declare, or a ``counts`` / ``snapshots`` status list
        naming a status the run cannot hold); a ``data.aux_streams`` entry
        :func:`parse_aux_streams` refuses, a ``data.maps`` entry
        :func:`parse_maps` refuses, a ``data.eddy_velocity`` block
        :func:`parse_eddy_velocity` refuses, or streams or maps in a run without
        modules (:func:`refuse_unread_streams`).
    """
    config_path = Path(path).resolve()
    data = _load_yaml(config_path)
    # before the sections are read: the misspelt name may be why one is missing or refused
    _warn_unknown_keys(data, config_path)
    data = _validate_config_dict(data)
    raw_mesh = data.get("mesh")
    mesh_type = raw_mesh.get("type", MeshConfig.type) if isinstance(raw_mesh, dict) else None
    normalise = _reader_declarations().declaration(mesh_type).normalise_yaml
    if normalise is not None:
        data = normalise(data)
    # TimeConfig.__post_init__ allows n_pulses == len(release_dates) so
    # dataclasses.replace works; refuse explicit n_pulses > 1 or any non-zero
    # pulse_interval alongside release_dates on the raw YAML mapping.
    raw_time = data.get("time")
    if isinstance(raw_time, dict) and raw_time.get("release_dates") is not None:
        raw_np = raw_time.get("n_pulses")
        if (raw_np is not None and not isinstance(raw_np, bool)
                and isinstance(raw_np, numbers.Real) and raw_np > 1):
            raise ValueError(
                "time.release_dates cannot be combined with time.n_pulses > 1 "
                f"(got n_pulses={raw_np!r}); omit time.n_pulses so it is set "
                "from the number of release dates")
        raw_pi = raw_time.get("pulse_interval")
        if (raw_pi is not None and not isinstance(raw_pi, bool)
                and isinstance(raw_pi, numbers.Real) and float(raw_pi) != 0.0):
            raise ValueError(
                "time.release_dates cannot be combined with "
                f"time.pulse_interval != 0 (got pulse_interval={raw_pi!r})")
    statistics = None
    if "statistics" in data:  # strict parser, imported only when the section is there
        from ..statistics.config import parse_statistics
        statistics = parse_statistics(data["statistics"], config_path.parent)
    # the auxiliary streams, the maps and the eddy-induced velocity: taken out of the data
    # section and parsed with the config folder (relative paths resolved against it, not the
    # working directory)
    aux_streams = maps = raw_eddy = None
    raw_data = data.get("data")
    if isinstance(raw_data, dict):
        raw_data = dict(raw_data)
        aux_streams = parse_aux_streams(raw_data.pop("aux_streams", None), config_path.parent)
        maps = parse_maps(raw_data.pop("maps", None), config_path.parent)
        raw_eddy = raw_data.pop("eddy_velocity", None)
        data = {**data, "data": raw_data}
    mode_cfg = _build_section(ModeConfig, data, "mode")
    numerics_cfg = _build_section(NumericsConfig, data, "numerics")
    mesh_cfg = _build_section(MeshConfig, data, "mesh")
    # AppConfig cannot tell an explicit ``uv_interp: leastsq`` from the default
    named = (data.get("numerics") or {}).get("uv_interp")
    if (named not in (None, "side")
            and _reader_declarations().velocity_layout(mesh_cfg) == "side"):
        raise _side_interp_conflict(mesh_cfg.type, named)
    data_cfg = _build_section(DataConfig, data, "data")
    data_cfg.aux_streams = aux_streams
    data_cfg.maps = maps
    data_cfg.eddy_velocity = parse_eddy_velocity(raw_eddy, config_path.parent, mesh_cfg.type)
    cfg = AppConfig(
        mode=mode_cfg,
        numerics=numerics_cfg,
        mesh=mesh_cfg,
        data=data_cfg,
        time=_build_section(TimeConfig, data, "time"),
        statistics=statistics,
        modules=data.get("modules"),
    )
    _resolve_paths(cfg, config_path.parent)
    if cfg.modules:  # the path settings of the modules (PATH_KEYS), in place
        from ..engine.registry import resolve_module_paths
        resolve_module_paths(cfg.modules, config_path.parent)
    # a stream with no module to read it, before the modules are resolved
    refuse_unread_streams(cfg)
    resolved = None
    if cfg.modules:  # the registry, imported only when the section is there
        from ..engine.registry import resolve_config
        resolved = resolve_config(cfg)
    if cfg.statistics is not None:
        # the in-run statistics and the statuses the modules declare
        from ..statistics.config import check_statuses
        check_statuses(cfg.statistics,
                       declared=(resolved.declared if resolved is not None else None),
                       expiry=cfg.time.max_age_days is not None,
                       primary_mask=(resolved.primary_mask if resolved is not None else None),
                       velocity_writers=(resolved.velocity_writers if resolved is not None
                                         else ()),
                       lock_writer=(resolved.lock_writer if resolved is not None else None),
                       properties=(resolved.properties if resolved is not None else None),
                       property_modules=(resolved.property_modules if resolved is not None
                                         else None))
    return cfg


def resolve_time_params(time_cfg: TimeConfig) -> Tuple[int, int]:
    """Resolve (start_time_idx, n_steps) from a TimeConfig.

    Priority: ``n_steps`` > ``end_time_idx``.

    Parameters
    ----------
    time_cfg : TimeConfig

    Returns
    -------
    (start_time_idx, n_steps)

    Raises
    ------
    ValueError
        If neither ``n_steps`` nor ``end_time_idx`` is set, or if
        ``on_exhausted`` has an invalid value.
    """
    if time_cfg.on_exhausted not in ("stop", "cycle"):
        raise ValueError(
            f"on_exhausted must be 'stop' or 'cycle', got '{time_cfg.on_exhausted}'"
        )

    start = time_cfg.start_time_idx

    if time_cfg.n_steps is not None:
        return start, time_cfg.n_steps

    if time_cfg.end_time_idx is not None:
        return start, time_cfg.end_time_idx - start

    raise ValueError("TimeConfig must specify either 'n_steps' or 'end_time_idx'")


def resolve_n_steps(time_cfg: TimeConfig, dt: float) -> int:
    """The number of steps of a run that starts at ``time.start_date``.

    ``int(duration_days * 86400 / dt)`` when ``time.duration_days`` is set,
    else the ``n_steps`` of :func:`resolve_time_params`.

    Parameters
    ----------
    time_cfg : TimeConfig
    dt : float
        The run's step (s).

    Returns
    -------
    int

    Raises
    ------
    ValueError
        As :func:`resolve_time_params`, when neither ``duration_days`` nor a
        step count is set.
    """
    if time_cfg.duration_days is not None:
        return int(time_cfg.duration_days * 86400.0 / dt)
    return resolve_time_params(time_cfg)[1]


__all__ = [
    "ModeConfig",
    "NumericsConfig",
    "DiffusionConfig",
    "BeachingConfig",
    "MeshConfig",
    "DataConfig",
    "TimeConfig",
    "AppConfig",
    "load_config",
    "resolve_time_params",
    "resolve_n_steps",
    "unknown_keys",
    "hastings_refusal",
    "kh_factor",
    "kh_field",
    "kh_kick_runs",
    "var_az_refusal",
    "var_kh_refusal",
]
