"""The capability matrix of physics modules: which runs a module may join.

:func:`run_facts` reads the facts of a run from its configuration
(backend, mesh, vertical coordinate, integrator, diffusion scheme and its
resolved composition, time direction, maximum age, and the facts a masked
primary field needs); :data:`ROWS` is the table of
verdicts, the first matching row decides.  :func:`render_markdown` prints
the table that ``docs/capabilities.md`` carries.

This module imports only the standard library and ``kelp.core.config``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Tuple

from ..core.config import resolve_composition

__all__ = ["ROWS", "CapabilityRow", "RunFacts", "check_capabilities", "render_markdown",
           "run_facts", "verdict"]


@dataclass(frozen=True)
class RunFacts:
    """The facts of a run the module checks read.

    Attributes
    ----------
    backend : str
        ``"numba"``.
    mesh : str
        ``"side"`` for velocities on the cell sides, whatever the model (the
        reader's declaration), else ``mesh.type``.
    vertical : str
        ``"2d"``, ``"z_level"``, ``"sigma"`` (layers that are fixed shares of the water column) or ``"terrain"`` (layers that
        follow the bottom, on cell sides).
    integrator : str
        ``numerics.integrator``.
    diffusion : str
        ``"off"`` or the diffusion scheme.
    composition : str or None
        The resolved diffusion composition; None when diffusion is off or the
        combination of scheme and integrator is one the run refuses.
    time_dir : float
        ``mode.time_dir``.
    max_age : bool
        ``time.max_age_days`` is set (the run declares ``EXPIRED``); False by
        default.  Not part of :meth:`describe`.
    sample_vars : tuple of str
        ``mode.sample_vars``, the sampled fields the trajectory output
        writes; ``()`` by default.  Not part of :meth:`describe`.
    uv_interp : str
        ``numerics.uv_interp`` (default ``"leastsq"``).
    pchip : bool
        ``numerics.temporal_reconstruction`` is ``"pchip"``.
    sigma_layer : int or None
        ``mode.sigma_layer``.
    healpix_geometry : str
        ``mesh.healpix_geometry`` (default ``"dual"``).
    on_exhausted : str
        ``time.on_exhausted`` (default ``"stop"``).
    var_uv_set : bool
        ``mode.var_u`` and ``mode.var_v`` are both named (neither None nor empty).
    clock_declared : bool
        ``data.time_averaging`` or ``data.time_stamp`` is set, or the reader takes the clock from
        the files (``ReaderDeclaration.clock_from_files``).
    wet_mask_vars_set : bool
        ``mesh.wet_mask_vars`` is set.

    uv_vertical : str
        ``mode.uv_vertical`` (default ``"layer"``).
    aux_streams : tuple of (str, str, tuple of str)
        The auxiliary streams of ``data.aux_streams``, in configuration
        order: the stream name, its reader and its role names (in the order
        of its ``variables``); ``()`` without streams.  The module registry
        checks the field requirements against them.
    sigma_mean : bool
        ``mode.sigma_mean``; False by default.  The module registry passes it,
        with ``vertical`` and ``sigma_layer``, to a module's ``for_run``.
    sample_interp : str
        ``numerics.sample_interp`` (default ``"leastsq"``), read by the checks
        of a scalar averaged over a depth.
    maps : tuple of str
        The names of the maps of ``data.maps``, in configuration order.

    The fields from ``uv_interp`` to ``wet_mask_vars_set`` are read only by
    the checks of a masked primary field (``ResolvedModules.primary_mask``);
    none of the fields after ``time_dir`` is part of :meth:`describe` or of
    any record.
    """
    backend: str
    mesh: str
    vertical: str
    integrator: str
    diffusion: str
    composition: Optional[str]
    time_dir: float
    max_age: bool = False
    sample_vars: Tuple[str, ...] = ()
    uv_interp: str = "leastsq"
    pchip: bool = False
    sigma_layer: Optional[int] = None
    healpix_geometry: str = "dual"
    on_exhausted: str = "stop"
    var_uv_set: bool = False
    clock_declared: bool = False
    wet_mask_vars_set: bool = False
    uv_vertical: str = "layer"
    aux_streams: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = ()
    sigma_mean: bool = False
    sample_interp: str = "leastsq"
    maps: Tuple[str, ...] = ()

    def describe(self) -> str:
        """``"backend numba, mesh fesom2, vertical 2d, integrator rk2, diffusion off"``."""
        return (f"backend {self.backend}, mesh {self.mesh}, vertical {self.vertical}, "
                f"integrator {self.integrator}, diffusion {self.diffusion}")


def run_facts(config) -> RunFacts:
    """The facts of the run of ``config`` (an ``AppConfig`` or any object with
    its ``mode``, ``mesh`` and ``numerics`` attributes; without a ``time``
    attribute ``max_age`` is False; ``sample_vars`` from ``mode.sample_vars``).
    The facts of a masked primary field are read with their defaults where
    the object lacks the section or the key (``time``, ``data``,
    ``mesh.wet_mask_vars``, ...); ``aux_streams`` from ``data.aux_streams``
    (each stream's ``reader`` and the ``role`` of each of its ``variables``).

    A combination of diffusion scheme and integrator that the run refuses
    (``NotImplementedError`` of :func:`kelp.core.config.resolve_composition`)
    gives ``composition = None`` here; the run refuses it itself, before any
    output.
    """
    from ..readers._declare import declaration, velocity_layout, vertical_form
    if not config.mode.Fdrift3D:
        vertical = "2d"
    else:
        vertical = vertical_form(config.mesh)
    integrator = config.numerics.integrator
    diff_cfg = config.numerics.diffusion
    if getattr(diff_cfg, "enabled", False):
        diffusion = diff_cfg.scheme
        try:
            composition = resolve_composition(diff_cfg, integrator)
        except NotImplementedError:
            composition = None
    else:
        diffusion = "off"
        composition = None
    mode, mesh, numerics = config.mode, config.mesh, config.numerics
    time_cfg = getattr(config, "time", None)
    data_cfg = getattr(config, "data", None)
    return RunFacts(backend="numba", mesh=velocity_layout(config.mesh) or config.mesh.type,
                    vertical=vertical, integrator=integrator,
                    diffusion=diffusion, composition=composition,
                    time_dir=float(config.mode.time_dir),
                    max_age=getattr(time_cfg, "max_age_days", None) is not None,
                    sample_vars=tuple(str(v) for v in
                                      (getattr(config.mode, "sample_vars", None) or ())),
                    uv_interp=str(getattr(numerics, "uv_interp", "leastsq")),
                    pchip=getattr(numerics, "temporal_reconstruction", "linear") == "pchip",
                    sigma_layer=getattr(mode, "sigma_layer", None),
                    healpix_geometry=str(getattr(mesh, "healpix_geometry", "dual")),
                    on_exhausted=str(getattr(time_cfg, "on_exhausted", "stop")),
                    var_uv_set=bool(getattr(mode, "var_u", None))
                    and bool(getattr(mode, "var_v", None)),
                    clock_declared=(getattr(data_cfg, "time_averaging", None) is not None
                                    or getattr(data_cfg, "time_stamp", None) is not None
                                    or declaration(mesh.type).clock_from_files),
                    wet_mask_vars_set=bool(getattr(mesh, "wet_mask_vars", None)),
                    uv_vertical=str(getattr(mode, "uv_vertical", "layer")),
                    aux_streams=_stream_facts(getattr(data_cfg, "aux_streams", None)),
                    maps=tuple(getattr(data_cfg, "maps", None) or ()),
                    sigma_mean=bool(getattr(mode, "sigma_mean", False)),
                    sample_interp=str(getattr(numerics, "sample_interp", "leastsq")))


def _stream_facts(streams) -> Tuple[Tuple[str, str, Tuple[str, ...]], ...]:
    """``(name, reader, role names)`` of each configured stream, in configuration order."""
    if not streams:
        return ()
    return tuple((str(name), str(spec.reader), tuple(str(v.role) for v in spec.variables))
                 for name, spec in streams.items())


@dataclass(frozen=True)
class CapabilityRow:
    """One row of the capability matrix; ``"*"`` matches any value.  ``module`` names one module or
    several, with commas between them.  ``mesh`` ``"nodes"`` stands for every mesh whose reader declares
    ``velocity_terms`` (scalars on the nodes, u and v on the nodes or the elements), ``"node_streams"`` for
    every mesh whose reader declares that: it can open the sea ice of its model as a stream."""
    row_id: str
    backend: str
    mesh: str
    vertical: str
    integrator: str
    diffusion: str
    module: str
    allowed: bool
    reason: str

    def matches(self, facts: RunFacts, module_name: str) -> bool:
        """Whether every column of the row matches the run and the module."""
        mesh = self.mesh
        if mesh in ("nodes", "node_streams"):
            from ..readers._declare import node_stream_types, velocity_term_types
            declared = velocity_term_types() if mesh == "nodes" else node_stream_types()
            mesh = facts.mesh if facts.mesh in declared else mesh
        pairs = ((self.backend, facts.backend), (mesh, facts.mesh),
                 (self.vertical, facts.vertical), (self.integrator, facts.integrator),
                 (self.diffusion, facts.diffusion))
        return (all(want == "*" or want == got for want, got in pairs)
                and (self.module == "*" or module_name in self.module.split(", ")))


#: the reason of the rows that allow a module with velocities on the cell sides in 3-D
_SIDE_3D = "the bed, the layer and the fields of the containing cell"
#: the reason of the rows that refuse icebergs in a run with diffusion
_ICEBERG_DIFFUSION = (
    "numerics.diffusion.enabled: true; a random walk stands for unresolved eddies acting on water "
    "parcels, not on a berg of hundreds of metres; valid: numerics.diffusion.enabled: false")

_TIDES = "tidal currents of an atlas for a model run without tides"

ROWS: Tuple[CapabilityRow, ...] = (
    CapabilityRow("rk45", "numba", "*", "*", "rk45", "*", "*", False,
                  "the adaptive RK45 step has no module hooks"),
    CapabilityRow("tides_fesom2", "numba", "fesom2", "*", "*", "*", "tides", True, _TIDES),
    CapabilityRow("tides_fesom14", "numba", "fesom14", "*", "*", "*", "tides", True, _TIDES),
    CapabilityRow("tides_healpix", "numba", "healpix", "*", "*", "*", "tides", True, _TIDES),
    CapabilityRow("tides_side_2d", "numba", "side", "2d", "*", "*", "tides", True, _TIDES),
    CapabilityRow("tides_side_z", "numba", "side", "z_level", "*", "*", "tides", True, _TIDES),
    CapabilityRow("tides_fesomc", "numba", "fesomc", "*", "*", "*", "tides", True, _TIDES),
    CapabilityRow("tides_other", "*", "*", "*", "*", "*", "tides", False,
                  "tidal currents of an atlas are added on the meshes of FESOM2, FESOM 1.4, FESOM-C and HEALPix "
                  "and, in 2-D and on z-levels, on meshes with velocities on the cell sides"),
    CapabilityRow("side_terrain", "numba", "side", "terrain", "*", "*",
                  "buoyancy, buoyancy/v3, buoyancy/resuspend, dvm, biofouling, regulated_sinking, "
                  "bgc_traits, windage, stokes, oil, sea_ice/two_state", True,
                  _SIDE_3D + ", whose layers follow the bottom"),
    CapabilityRow("side_3d_buoyancy", "numba", "side", "z_level", "*", "*",
                  "buoyancy", True, _SIDE_3D),
    CapabilityRow("side_3d_buoyancy_v3", "numba", "side", "z_level", "*", "*",
                  "buoyancy/v3", True, _SIDE_3D),
    CapabilityRow("side_3d_buoyancy_resuspend", "numba", "side", "z_level", "*", "*",
                  "buoyancy/resuspend", True, _SIDE_3D),
    CapabilityRow("side_3d_dvm", "numba", "side", "z_level", "*", "*",
                  "dvm", True, _SIDE_3D),
    CapabilityRow("side_3d_biofouling", "numba", "side", "z_level", "*", "*",
                  "biofouling", True, _SIDE_3D),
    CapabilityRow("side_3d_regulated_sinking", "numba", "side", "z_level", "*", "*",
                  "regulated_sinking", True, _SIDE_3D),
    CapabilityRow("side_3d_bgc_traits", "numba", "side", "z_level", "*", "*",
                  "bgc_traits", True, _SIDE_3D),
    CapabilityRow("side_3d_windage", "numba", "side", "z_level", "*", "*",
                  "windage", True, _SIDE_3D),
    CapabilityRow("side_3d_stokes", "numba", "side", "z_level", "*", "*",
                  "stokes", True, _SIDE_3D),
    CapabilityRow("side_3d_oil", "numba", "side", "z_level", "*", "*",
                  "oil", True, _SIDE_3D),
    CapabilityRow("side_3d_sea_ice", "numba", "side", "z_level", "*", "*",
                  "sea_ice/two_state", True, _SIDE_3D),
    CapabilityRow("iceberg_side", "numba", "side", "*", "*", "off", "iceberg", True,
                  "icebergs with the current, the bed and the ice of the containing cell"),
    CapabilityRow("iceberg_side_diffusion", "numba", "side", "*", "*", "*", "iceberg", False,
                  _ICEBERG_DIFFUSION),
    CapabilityRow("side_terrain_other", "numba", "side", "terrain", "*", "*", "*", False,
                  "on layers that follow the bottom a 3-D run takes buoyancy, dvm, biofouling, "
                  "regulated_sinking, bgc_traits, windage, stokes, oil, iceberg and sea_ice with mode: "
                  "two_state"),
    CapabilityRow("side_3d", "numba", "side", "z_level", "*", "*", "*", False,
                  "with velocities on the cell sides a 3-D run takes buoyancy, dvm, biofouling, "
                  "regulated_sinking, bgc_traits, windage, stokes, oil, iceberg and sea_ice with mode: "
                  "two_state"),
    CapabilityRow("buoyancy_2d", "*", "*", "2d", "*", "*", "buoyancy", False,
                  "buoyancy needs a 3-D run (mode.Fdrift3D: true)"),
    CapabilityRow("buoyancy_sigma", "numba", "*", "sigma", "*", "*", "buoyancy", True,
                  "the vertical column step on the end-of-step sigma column"),
    CapabilityRow("dvm_2d", "*", "*", "2d", "*", "*", "dvm", False,
                  "diel migration needs a 3-D run (mode.Fdrift3D: true)"),
    CapabilityRow("dvm_sigma", "numba", "*", "sigma", "*", "*", "dvm", True,
                  "the vertical column step on the end-of-step sigma column"),
    CapabilityRow("buoyancy_v3_2d", "*", "*", "2d", "*", "*", "buoyancy/v3", False,
                  "buoyancy with a settling law needs a 3-D run (mode.Fdrift3D: true)"),
    CapabilityRow("buoyancy_resuspend_2d", "*", "*", "2d", "*", "*", "buoyancy/resuspend", False,
                  "buoyancy with resuspend needs a 3-D run (mode.Fdrift3D: true)"),
    CapabilityRow("buoyancy_v3_sigma", "numba", "*", "sigma", "*", "*", "buoyancy/v3", True,
                  "the settling law with the water and the layer of the step-start sigma column"),
    CapabilityRow("buoyancy_resuspend_sigma", "numba", "*", "sigma", "*", "*",
                  "buoyancy/resuspend", True, "the lowest layer and the bed of the end-of-step "
                  "sigma column"),
    CapabilityRow("oil_fesom2_2d", "numba", "fesom2", "2d", "*", "*", "oil", True,
                  "oil on the FESOM2 mesh"),
    CapabilityRow("oil_fesom2_z", "numba", "fesom2", "z_level", "*", "*", "oil", True,
                  "oil on the FESOM2 mesh"),
    CapabilityRow("oil_healpix_2d", "numba", "healpix", "2d", "*", "*", "oil", True,
                  "oil on the HEALPix dual mesh"),
    CapabilityRow("oil_healpix_z", "numba", "healpix", "z_level", "*", "*", "oil", True,
                  "oil on the HEALPix dual mesh"),
    CapabilityRow("oil_side_2d", "numba", "side", "2d", "*", "*", "oil", True,
                  "oil with the water and the ice of the containing cell"),
    CapabilityRow("oil_nodes", "numba", "nodes", "*", "*", "*", "oil", True,
                  "oil with the water of the nodes around it, also on sigma layers"),
    CapabilityRow("oil_other", "*", "*", "*", "*", "*", "oil", False,
                  "oil does not run on this mesh in this version"),
    CapabilityRow("iceberg_nodes", "numba", "nodes", "*", "*", "off", "iceberg", True,
                  "icebergs with the current around them over their draft, also on sigma layers"),
    CapabilityRow("iceberg_other", "*", "*", "*", "*", "off", "iceberg", False,
                  "icebergs do not run on this mesh in this version"),
    CapabilityRow("iceberg_diffusion", "*", "*", "*", "*", "*", "iceberg", False,
                  _ICEBERG_DIFFUSION),
    CapabilityRow("biofouling_2d", "*", "*", "2d", "*", "*", "biofouling", False,
                  "the module moves particles in the vertical and needs a 3-D run; valid: "
                  "mode.Fdrift3D true"),
    CapabilityRow("regulated_sinking_2d", "*", "*", "2d", "*", "*", "regulated_sinking", False,
                  "the module moves particles in the vertical and needs a 3-D run; valid: "
                  "mode.Fdrift3D true"),
    CapabilityRow("sigma_nodes", "numba", "nodes", "sigma", "*", "*",
                  "biofouling, regulated_sinking, bgc_traits, windage, stokes", True,
                  "the surface, the bed and the layer of the sigma column of the particle"),
    CapabilityRow("sigma_sea_ice", "numba", "node_streams", "sigma", "*", "*", "sea_ice/two_state", True,
                  "two-state ice above sigma layers: a particle in the ice lies at the surface"),
    CapabilityRow("sigma_other", "numba", "*", "sigma", "*", "*", "*", False,
                  "on sigma layers a 3-D run takes buoyancy, dvm, biofouling, regulated_sinking, "
                  "bgc_traits, windage, stokes, oil, iceberg and two-state sea_ice in this version"),
    CapabilityRow("sea_ice_two_state_fesom2", "numba", "fesom2", "*", "*", "*",
                  "sea_ice/two_state", True, "two-state ice on the FESOM2 node mesh"),
    CapabilityRow("sea_ice_two_state_healpix", "numba", "healpix", "*", "*", "*",
                  "sea_ice/two_state", True, "two-state ice on the HEALPix dual mesh"),
    CapabilityRow("sea_ice_two_state_side", "numba", "side", "2d", "*", "*",
                  "sea_ice/two_state", True, "two-state ice of the containing cell"),
    CapabilityRow("sea_ice_two_state_nodes", "numba", "node_streams", "*", "*", "*",
                  "sea_ice/two_state", True, "two-state ice of the nodes around the particle"),
    CapabilityRow("sea_ice_two_state_other", "*", "*", "*", "*", "*", "sea_ice/two_state", False,
                  "two-state ice does not run on this mesh in this version"),
    CapabilityRow("sea_ice_fesom2", "numba", "fesom2", "2d", "*", "off", "sea_ice/pure", True,
                  "pure-ice mode on the FESOM2 node mesh"),
    CapabilityRow("sea_ice_healpix", "numba", "healpix", "2d", "*", "off", "sea_ice/pure", True,
                  "pure-ice mode on the HEALPix dual mesh"),
    CapabilityRow("sea_ice_side", "numba", "side", "2d", "*", "off", "sea_ice/pure", True,
                  "pure-ice mode with the ice of the containing cell"),
    CapabilityRow("sea_ice_nodes", "numba", "node_streams", "2d", "*", "off", "sea_ice/pure", True,
                  "pure-ice mode with the ice of the nodes around the particle"),
    CapabilityRow("sea_ice_other", "*", "*", "*", "*", "*", "sea_ice/pure", False,
                  "pure-ice mode runs in 2-D with horizontal diffusion off, where the reader "
                  "gives the ice at the nodes or on the cell sides"),
    CapabilityRow("default", "*", "*", "*", "*", "*", "*", True,
                  "the fixed-step Euler, RK2 and RK4 paths"),
)


def verdict(facts: RunFacts, module_name: str, rows=None) -> CapabilityRow:
    """The first row of ``rows`` (default :data:`ROWS`) that matches."""
    if rows is None:
        rows = ROWS
    for row in rows:
        if row.matches(facts, module_name):
            return row
    raise ValueError(f"modules: no capability row matches module {module_name!r} with "
                     f"{facts.describe()}")


def refuse_unsupported(facts: RunFacts, module_names: Iterable[str], rows=None) -> None:
    """Refuse (ValueError) the first module that this run cannot take with any settings, before its
    settings are read.  A module that has rows for its forms (``"<name>/<form>"``) is left to
    :func:`check_capabilities` as long as one of them is allowed."""
    rows = ROWS if rows is None else rows
    names = {n for row in rows for n in row.module.split(", ")}
    for name in sorted(module_names):
        forms = [n for n in names if n.startswith(f"{name}/")]
        if not any(verdict(facts, n, rows).allowed for n in (name, *forms)):
            check_capabilities(facts, [name], rows)


def check_capabilities(facts: RunFacts, module_names: Iterable[str],
                       rows=None, *, capability_names: Optional[Mapping[str, str]] = None
                       ) -> Dict[str, CapabilityRow]:
    """Refuses (ValueError) the first module (by name) whose row refuses:
    "modules: module 'x' is not supported with <facts.describe()>: row 'rk45': <reason>".

    The Module column of a row matches ``capability_names[name]`` (a module's
    ``capability_name()``, e.g. ``"sea_ice/pure"``), the module's name when the mapping
    does not give one.  Returns the allowing row of every module, keyed by name in name
    order."""
    out: Dict[str, CapabilityRow] = {}
    for name in sorted(module_names):
        matched = name if capability_names is None else capability_names.get(name, name)
        row = verdict(facts, matched, rows)
        if not row.allowed:
            raise ValueError(f"modules: module {name!r} is not supported with "
                             f"{facts.describe()}: row {row.row_id!r}: {row.reason}")
        out[name] = row
    return out


def render_markdown(rows=None) -> str:
    """The Markdown table of docs/capabilities.md: columns Row, Backend, Mesh, Vertical, Integrator,
    Diffusion, Module, Allowed, Reason; "*" printed as "any", allowed as "yes" / "no"; one row per
    CapabilityRow in table order; a final line "The first matching row decides." """
    if rows is None:
        rows = ROWS

    def cell(v: str) -> str:
        return "any" if v == "*" else v

    lines = ["| Row | Backend | Mesh | Vertical | Integrator | Diffusion | Module | Allowed | Reason |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.row_id} | {cell(r.backend)} | {cell(r.mesh)} | {cell(r.vertical)} | "
                     f"{cell(r.integrator)} | {cell(r.diffusion)} | {cell(r.module)} | "
                     f"{'yes' if r.allowed else 'no'} | {r.reason} |")
    lines.append("")
    lines.append("The first matching row decides.")
    return "\n".join(lines) + "\n"
