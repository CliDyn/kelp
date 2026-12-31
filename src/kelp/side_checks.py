"""What a run may use, asked with the mesh just loaded: what its reader does not
run and, with velocities on the cell sides (``mesh.sides``), a list of the core;
what a 3-D run cannot do on a mesh with ice-shelf cavities.

``run_tracking``, ``kelp info`` and ``kelp.statistics.FlowSampler`` ask here,
before any output.  Nothing of the tracking loop or the integrators is
imported, so ``kelp info`` stays light.  :func:`long_step_text` looks at the first
record of the run and warns.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import numpy as np

from .core.config import (NumericsConfig, diffusion_3d_refusal, hastings_refusal,
                          resolve_composition)
from .core.geometry import great_circle_distance
from .core.mesh import build_elem_areas, grid_hash_dense_for_elements
from .core.side_grid import _CORNERS, SideLayers
from .numerics.ceiling import Ceiling, ceiling_of
from .numerics.vertical_uv import DL_ELEMENT_UV_INTERP, refuse_elem_cavities

#: the share of the cells of a record that a step may cross whole without a warning
#: (:func:`long_step_text`): a few cells in a strait or near a pole, where few particles go
LONG_STEP_SHARE = 0.01

#: values of ``mode.uv_vertical`` (== core.config._VALID_UV_VERTICAL_OPTION)
_UV_VERTICAL_OPTIONS = ("layer", "linear")

#: ``mode.uv_vertical: linear`` on a z-level or sigma mesh: the u/v
#: interpolators that evaluate a depth-linear field, per u/v layout (the
#: integrators' entry table, ``integrators._check_depth_linear_entry``;
#: speeds on the cell sides: ``numerics.side_velocity._side_speed``)
_LINEAR_UV_INTERP = {"node": ("barycentric",),
                     "element": DL_ELEMENT_UV_INTERP,
                     "side": ("side",)}


def sample_rule(config) -> str:
    """How a run reads scalars at its particles, as it prints and records it:
    ``numerics.sample_interp``; with velocities on the cell sides ``"linear in depth"`` or, with
    ``nearest``, ``"cell and layer value"``, and ``"cell value"`` in 2-D."""
    n = config.numerics
    if n.uv_interp != "side":
        return n.sample_interp
    if not config.mode.Fdrift3D:
        return "cell value"
    return "cell and layer value" if n.sample_interp == "nearest" else "linear in depth"


def refuse_run(config, reader, mesh) -> None:
    """Refuse a ``mode.w_source`` the files or the reader contradict, the options
    the step of velocities on the cell sides does not support, what the reader
    itself does not run (its optional ``check_run(mesh, config)``), then a mesh that
    gives the ice-shelf cavities by half (:func:`refuse_under_ice` looks at the
    settings, once the dataset is open); with ``data.eddy_velocity`` also what
    does not go with it.

    Parameters
    ----------
    config : AppConfig
    reader : reader class
        The one that loaded the mesh.
    mesh : Mesh
        As loaded: ``mode.max_levels`` is compared with its full table.

    Raises
    ------
    NotImplementedError
        Naming every option that is not supported; also by the reader.
    ValueError
        :func:`~kelp.readers._w_source.refuse_w_source`;
        :func:`~kelp.core.config.hastings_refusal`; a 3-D run on a mesh whose ``sides``
        have no ``vertical``; ice-shelf cavities in the levels of the nodes or of the
        elements only; also by the reader;
        :func:`~kelp.readers._eddy.refuse_eddy_velocity`.
    """
    from .readers._declare import declaration
    from .readers._w_source import refuse_w_source
    refuse_w_source(config, declaration(config.mesh.type))
    refusal = hastings_refusal(config)
    if refusal is not None:
        raise ValueError(refusal)
    if config.data.eddy_velocity is not None:
        from .readers._eddy import refuse_eddy_velocity
        refuse_eddy_velocity(config)
    if config.numerics.uv_interp == "side":
        _refuse_side_options(config, mesh)
    check_run = getattr(reader, "check_run", None)
    if check_run is not None:
        check_run(mesh, config)
    if config.mode.Fdrift3D and mesh.sides is not None and mesh.sides.vertical is None:
        raise ValueError(
            f"mode.Fdrift3D: the mesh that the reader of mesh.type {config.mesh.type!r} built has "
            "no vertical grid (sides.vertical); set mode.Fdrift3D: false or give a mesh file with "
            "the layers")
    of_nodes, of_elements = _cavities(mesh)
    if config.mode.Fdrift3D and of_nodes != of_elements and not _icebergs_alone(config.modules):
        has, lacks = ("nodes", "elements") if of_nodes else ("elements", "nodes")
        raise ValueError(
            f"{_mesh_name(mesh)} has ice-shelf cavities by the first wet layer of its {has}, but "
            f"not by that of its {lacks}: a 3-D run needs a mesh file that gives the first wet "
            "layer of both nodes and elements (ulevels_nod2D and ulevels, with nlevels or "
            "zbar_e_bottom)")


def _icebergs_alone(modules) -> bool:
    """Whether icebergs are all that a run tracks: they stop at the front of an ice shelf, so
    nothing of the run looks below the ice.  ``modules``: names, or None."""
    return set(modules or ()) == {"iceberg"}


def _cavities(mesh):
    """Whether the levels of the nodes and those of the elements know ice-shelf cavities."""
    md = getattr(mesh, "metadata", None) or {}
    return md.get("node_first_layer") is not None, ceiling_of(mesh) is not None


def _mesh_name(mesh) -> str:
    meshpath = (getattr(mesh, "metadata", None) or {}).get("meshpath")
    return f"mesh {meshpath!r}" if meshpath else "this mesh"


def _sampled_with_depth(config, ds, resolved) -> list:
    """The scalars with a depth that a run takes from its own output with
    ``numerics.sample_interp``: of ``mode.sample_vars``, ``statistics.variables`` and what its
    modules (``resolved``) read."""
    from .readers import _added_read_vars
    names = [*(config.mode.sample_vars or ()), *_added_read_vars(config),
             *(() if resolved is None else resolved.primary_scalars)]
    return [n for n in dict.fromkeys(map(str, names))
            if n in ds and {"nz1", "nz", "depth", "level"} & set(ds[n].dims)]


def refuse_under_ice(config, mesh, ds, probed: Optional[str] = None, resolved=None) -> None:
    """Refuse the settings that a 3-D run cannot use on a mesh with ice-shelf cavities.

    Least squares and the inverse distance take values of neighbours that may lie
    in the ice; so does every interpolation of currents on elements.  One text names
    every setting to change.  A run of icebergs alone is not looked at.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
    ds : xr.Dataset
        The opened output of the model.
    probed : str, optional
        The layout of the currents that the reader's ``probe_uv_layout`` found.
    resolved : ResolvedModules, optional
        The physics modules of the run.

    Raises
    ------
    ValueError
        ``numerics.w_interp`` ``leastsq`` or ``idw`` in a run that reads a vertical
        velocity; ``numerics.sample_interp`` likewise in one that samples scalars with a depth;
        currents on elements.
    """
    from .readers._w_source import no_water_w
    if (not config.mode.Fdrift3D or not any(_cavities(mesh))
            or _icebergs_alone(config.modules)):
        return
    num, far = config.numerics, ("leastsq", "idw")
    bad = []
    if num.w_interp in far and not no_water_w(config.mode):
        bad.append(f"numerics.w_interp {num.w_interp!r}: set barycentric (or nearest)")
    if num.sample_interp in far and (names := _sampled_with_depth(config, ds, resolved)):
        bad.append(f"numerics.sample_interp {num.sample_interp!r}, with which the run samples "
                   f"{', '.join(names)}: set barycentric (or nearest)")
    if probed == "element":
        bad.append("currents on elements: use the currents on nodes (mode.var_u, mode.var_v) with "
                   "numerics.uv_interp: barycentric")
    if bad:
        if probed == "node" and num.uv_interp in ("leastsq", "edge_leastsq"):
            bad.append(f"numerics.uv_interp {num.uv_interp!r}: currents on nodes need barycentric")
        raise ValueError(
            f"not supported in 3-D on a mesh with ice-shelf cavities ({_mesh_name(mesh)}), because "
            "values of neighbours that may lie in the ice would be taken: " + "; ".join(bad))


def particle_ceiling(mode, modules, mesh) -> Optional[Ceiling]:
    """The base of the ice that a run keeps its particles below: None in 2-D, on a
    mesh without cavities, and for icebergs alone, which stop at the front.
    ``modules``: the names of the run's physics modules, or None."""
    if not mode.Fdrift3D or _icebergs_alone(modules):
        return None
    return ceiling_of(mesh)


def ice_shelf_line(config, mesh) -> Optional[str]:
    """What a run and ``kelp info`` say about :func:`particle_ceiling`; None without one."""
    ceiling = particle_ceiling(config.mode, config.modules, mesh)
    if ceiling is None:
        return None
    top = ceiling.top[ceiling.top > 0.0]
    return (f"  {'Ice shelves:':<19}{ceiling.n_under} of {ceiling.top.size} elements; particles stay "
            f"below the ice (tops {top.min():g} to {top.max():g} m)")


def _refuse_side_options(config, mesh) -> None:
    """The list of what the step of velocities on the cell sides supports."""
    n, mode, diff = config.numerics, config.mode, config.numerics.diffusion
    three_d, beach = bool(mode.Fdrift3D), n.beaching
    vertical = None if mesh.sides is None else mesh.sides.vertical
    # the step reads this whole table, whatever mode.max_levels keeps of mesh.sigma
    known = isinstance(vertical, (type(None), SideLayers))
    n_levels = vertical.n_layers + 1 if three_d and known and vertical is not None else 0
    on_terrain = getattr(mesh, "vertical_coord", "zlevel") == "terrain"
    allowed = {
        f"integrator {n.integrator}": n.integrator in ("euler", "rk2", "rk4"),
        "numerics.temporal_reconstruction": n.temporal_reconstruction == "linear",
        f"numerics.diffusion.scheme {diff.scheme!r} (valid: 'uniform'"
        + (", 'hastings1970')" if three_d else ")"): (
            not diff.enabled or diff.scheme in ("uniform", "hastings1970")),
        f"kh_zonal != kh_meridional in 3-D ({diff.kh_zonal:g} and {diff.kh_meridional:g} m2/s; "
        "give both the same value)": (not (diff.enabled and three_d and diff.scheme == "uniform")
                                      or diff.kh_zonal == diff.kh_meridional),
        "diffusion in 3-D with the depth of partial cells on the full layer (cell_metres "
        "'porous')": (not (diff.enabled and three_d)
                      or getattr(vertical, "cell_metres", None) != "porous"),
        f"beaching.criteria {beach.criteria} (give on_failure, which strands a step that ends on "
        "land, alone or with coastal_element or stochastic; the criterion "
        "depth is for cells that fall dry and needs beaching.dry_mask_var, a variable of the "
        "cells above 0.5 where they are dry)":
            not beach.enabled or ("on_failure" in beach.criteria
                                  and ("depth" not in beach.criteria or bool(beach.dry_mask_var))),
        "beaching.use_eta and zone_depth (the water is not measured against a depth in these runs; cells "
        "that fall dry are told by beaching.dry_mask_var)":
            not beach.enabled or not (beach.use_eta or beach.zone_depth is not None),
        f"mode.max_levels {mode.max_levels} in 3-D (the step uses all {n_levels} interfaces of the "
        "mesh; remove the key)": mode.max_levels is None or mode.max_levels >= n_levels,
        f"vertical grid {type(vertical).__name__}": known,
        "mode.sigma_layer and mode.sigma_mean on layers that follow the bottom (a 2-D run takes the "
        "top layer)": not on_terrain or (mode.sigma_layer is None and not mode.sigma_mean),
    }
    bad = [name for name, ok in allowed.items() if not ok]
    if bad:
        raise NotImplementedError(
            "velocities on the cell sides (a C-grid) do not support: " + ", ".join(bad))


def unread_sampling_text(config) -> Optional[str]:
    """The warning when ``numerics.sample_interp`` names an interpolation from cell to cell and the
    velocities lie on the cell sides, where there is none (:func:`sample_rule`); None otherwise."""
    method = config.numerics.sample_interp
    if config.numerics.uv_interp != "side" or method in (NumericsConfig.sample_interp, "nearest"):
        return None
    return (f"numerics.sample_interp: {method} is not read with velocities on the cell sides (a "
            "C-grid): a sampled value is that of the cell the particle is in, in 3-D linear in depth "
            "between the centres of its layers; remove the key, or set nearest for the value of the "
            "layer")


def check_layout(config, mesh, probed: Optional[str]) -> None:
    """The reader's declaration, on which the configuration and the engine have
    decided, the loaded mesh and the records (``probed``: the layout its
    ``probe_uv_layout`` found, None without one) agree about velocities on the
    cell sides; in 3-D the mesh holds one table of interfaces.

    Raises
    ------
    ValueError
        They do not.
    """
    from .readers._declare import velocity_layout, vertical_form
    declared, built = velocity_layout(config.mesh) == "side", mesh.sides is not None
    records = declared if probed is None else probed == "side"
    if config.numerics.uv_interp == "side" and not (declared or built or records):
        raise ValueError(
            "numerics.uv_interp 'side' and velocities on the cell sides go together; the reader of "
            f"mesh.type {config.mesh.type!r} gives none here")
    if not declared == built == records:
        yes = {True: "yes", False: "no"}
        raise ValueError(
            f"mesh.type {config.mesh.type!r}: velocities on the cell sides: {yes[declared]} by "
            f"the reader's declaration, {yes[built]} in the loaded mesh, {yes[records]} in the "
            "records; the three must agree")
    if not (built and config.mode.Fdrift3D):
        return
    form, said = "terrain" if mesh.vertical_coord == "terrain" else "z_level", vertical_form(config.mesh)
    if said != form:
        raise ValueError(f"mesh.type {config.mesh.type!r}: the layers of the loaded mesh have the form "
                         f"{form!r}, the reader's declaration says {said!r}")
    if not np.array_equal(mesh.sigma, mesh.sides.vertical.nominal):
        raise ValueError(f"mesh.type {config.mesh.type!r}: mesh.sigma differs from "
                         "sides.vertical.nominal; both hold the depths of the layer interfaces")


def refuse_run_options(config, reader, mesh, ds, resolved=None) -> None:
    """The refusals of option combinations a run makes before any output
    exists, on the loaded mesh and the opened dataset (metadata only): the
    u/v layout against ``numerics.uv_interp``, spatial Kh on the readers
    without it and in 3-D, the combined diffusion drift, the periodic windows
    and the rk45 limits.  ``run_tracking``, ``kelp info`` and
    ``kelp.statistics.FlowSampler`` call it, and before it, with the mesh just
    loaded, :func:`refuse_run` and :func:`_check_uv_vertical_option`.
    ``resolved``: the run's ``ResolvedModules``, or None."""
    # -- uv_interp x uv_layout fail-fast (pre-writer; spec 2026-06-06) --
    # The probe is metadata-only (dims/sizes).  Readers without it keep
    # the step-0 in-loop guard as backstop.
    probe_fn = getattr(reader, "probe_uv_layout", None)
    probed = None if probe_fn is None else probe_fn(ds, config.mode, mesh)
    check_layout(config, mesh, probed)
    refuse_under_ice(config, mesh, ds, probed, resolved)
    if probed is not None:
        # mode.uv_vertical: linear also refuses element u/v on a mesh
        # without the element bottoms or with ice-shelf cavities here
        _validate_uv_compat(probed,
                            config.numerics.uv_interp,
                            uv_vertical_option=_uv_vertical_option(
                                config.mode),
                            mesh=mesh)
    if (getattr(mesh, "metadata", None)
            and mesh.metadata.get("healpix_geometry") == "pixel"
            and config.numerics.diffusion.enabled
            and config.numerics.diffusion.scheme in ("em", "m1")):
        # Pre-writer twin of the reader's fail-fast: without it the
        # NotImplementedError fires on the first velocity read, AFTER
        # the output file was created (2026-08 review round 3).
        raise ValueError(
            "healpix pixel geometry v1 does not support spatial Kh "
            "fields (em/m1 diffusion) — use the dual geometry or "
            "uniform Kh.")
    if (config.mesh.type == "fesom14"
            and config.numerics.diffusion.enabled
            and config.numerics.diffusion.scheme in ("em", "m1")):
        # Same pre-writer rule: the reader never reads diffusivity fields,
        # so the step would fail on the missing Kh after the output exists.
        raise ValueError(
            f"mesh.type 'fesom14': diffusion scheme "
            f"{config.numerics.diffusion.scheme!r} reads spatial Kh fields "
            "(diffusion.var_kh_zonal / var_kh_meridional), which FESOM 1.4 "
            "output does not carry. Use diffusion.scheme: uniform with "
            "kh_zonal / kh_meridional.")
    # -- spatially varying Kh in 3-D (pre-writer): the 3-D steps implement
    # neither the combined nor the split_rk kick; without this the
    # integrator's refusal fired in step 0, after the writer had created the
    # output (the integrator check stays as the backstop for direct callers)
    refusal = diffusion_3d_refusal(config.numerics.diffusion,
                                   config.numerics.integrator, config.mode)
    if refusal is not None:
        raise ValueError(refusal)
    # -- combined-diffusion x uv_interp fail-fast (pre-writer) --
    # em/m1 + Euler auto-resolves to composition='combined', whose drift
    # kernel is element-centre leastsq math; without this guard the
    # conflict only surfaced inside step 0, AFTER the writer had created
    # the output file (review 2026-07-02; the run_single_realization /
    # euler_step check remains as the backstop for direct callers).
    _diff_pre = config.numerics.diffusion
    if (_diff_pre.enabled and _diff_pre.scheme in ("em", "m1")
            and config.numerics.uv_interp != "leastsq"
            and resolve_composition(
                _diff_pre, config.numerics.integrator) == "combined"):
        raise ValueError(
            "diffusion scheme 'em'/'m1' with integrator 'euler' resolves "
            "to composition='combined', whose drift kernel is element-"
            "centre leastsq math — incompatible with numerics.uv_interp="
            f"{config.numerics.uv_interp!r}.  Use uv_interp: leastsq, or "
            "integrator rk2/rk4 with diffusion.composition: split_rk.")

    # -- periodic-window fail-fasts (pre-writer) --
    # The windows act on MESH-FRAME coordinates; a rotated mesh would
    # fold rotated longitudes while the user reasons geographically.
    # The raising sanity checks (window/mesh non-overlap, dateline
    # straddle) also run here so a typo'd config cannot leave an empty
    # output file behind; run_single_realization repeats both (with the
    # ghost-side warnings) as the direct-caller backstop.
    if (getattr(config.numerics, "periodic_lon", None) is not None
            or getattr(config.numerics, "periodic_lat", None) is not None):
        if getattr(mesh, "rotation_angles", None) is not None:
            raise ValueError(
                "numerics.periodic_lon/periodic_lat apply to MESH-FRAME "
                "coordinates and cannot be combined with mesh.rotation "
                "(the fold would act on rotated longitudes)."
            )
        _validate_periodic_windows(
            mesh, getattr(config.numerics, "periodic_lon", None),
            getattr(config.numerics, "periodic_lat", None), warn=False)

    # -- rk45 fail-fasts (pre-writer, TODO 2.3) --
    # The adaptive integrator is v1-narrow: 2-D + leastsq + linear time
    # interpolation only.  Reject unsupported combinations BEFORE the
    # writer creates the output file (node-layout + leastsq is already
    # rejected by the uv-compat probe above).
    if config.numerics.integrator == "rk45":
        if config.mode.Fdrift3D:
            raise NotImplementedError(
                "integrator 'rk45' is 2-D only (v1); use rk2/rk4 for 3-D "
                "runs")
        if config.numerics.uv_interp != "leastsq":
            raise NotImplementedError(
                "integrator 'rk45' supports uv_interp='leastsq' only "
                f"(v1), got {config.numerics.uv_interp!r} — node-layout "
                "runs need rk2/rk4 + barycentric")
        if getattr(config.numerics, "temporal_reconstruction",
                   "linear") == "pchip":
            raise ValueError(
                "integrator 'rk45' does not support "
                "temporal_reconstruction='pchip' (v1) — per-particle "
                "substep times cannot use the 4-snapshot bundle yet")
        if getattr(config.numerics, "elem_search", "local") == "walk":
            raise ValueError(
                "elem_search='walk' is not supported with integrator "
                "'rk45' (v1): carried elements would be neither used nor "
                "updated")
        md = getattr(mesh, "metadata", None) or {}
        if (md.get("healpix_geometry") == "pixel" and not md.get("exact_nearest", False)
                and not grid_hash_dense_for_elements(mesh)):
            # rk45_step's own refusal, which comes at the first step
            raise ValueError(
                "integrator 'rk45' on HEALPix pixels with mesh.exact_nearest: false: the search "
                "of the nearest pixel is not exact everywhere on this mesh (cells of the search "
                "grid lie empty, as they do near the poles); set mesh.exact_nearest: true (the default), rotate "
                "the mesh (mesh.rotation), or use rk2 or rk4")


def _uv_vertical_option(mode) -> str:
    """``mode.uv_vertical`` ("layer" when the mode has none, e.g. None)."""
    return getattr(mode, "uv_vertical", "layer")


def _linear_uv_interp_table() -> str:
    return "; ".join(
        f"{layout} layout: " + ", ".join(repr(n) for n in names)
        for layout, names in _LINEAR_UV_INTERP.items())


def _linear_option_layout_error(uv_layout, uv_interp=None) -> ValueError:
    """The refusal of ``mode.uv_vertical: linear`` for a u/v layout outside
    the table, or (``uv_interp`` given) an interpolator outside the
    layout's row."""
    if uv_layout not in _LINEAR_UV_INTERP:
        return ValueError(
            "mode.uv_vertical: 'linear' needs node, element or side layout u/v, "
            f"got uv_layout={uv_layout!r} (drop the option)")
    return ValueError(
        f"mode.uv_vertical: 'linear' on {uv_layout} layout u/v (uv_layout="
        f"{uv_layout!r}) needs numerics.uv_interp "
        + " or ".join(repr(n) for n in _LINEAR_UV_INTERP[uv_layout])
        + f", got {uv_interp!r}")


def _check_linear_element_mesh(mesh) -> None:
    """Refuse ``mode.uv_vertical: linear`` on element-layout u/v where a
    z-level mesh cannot support it: no element bottoms
    (``mesh.metadata["uv_data_last_elem"]`` / ``["elem_bed"]``, which the
    FESOM2 reader sets from the mesh diagnostic's ``nlevels`` or
    ``zbar_e_bottom``), or ice-shelf cavities
    (``mesh.metadata["elem_ulevels"]`` above 1 anywhere).  The message
    names the mesh file (``mesh.metadata["meshpath"]``).  A sigma mesh
    passes: every layer of every element is wet, so it needs no
    element bottoms and has no cavities.
    """
    if getattr(mesh, "vertical_coord", "zlevel") == "sigma":
        return
    md = getattr(mesh, "metadata", None) or {}
    meshpath = md.get("meshpath")
    where = f"mesh {meshpath!r}" if meshpath else "this mesh"
    missing = [k for k in ("uv_data_last_elem", "elem_bed")
               if md.get(k) is None]
    if missing:
        raise ValueError(
            "mode.uv_vertical: 'linear' on element-layout u/v needs each "
            f"element's bottom, and {where} declares none ("
            + " and ".join(f"mesh.metadata[{k!r}]" for k in missing)
            + " not set): the mesh diagnostic has neither nlevels nor "
            "zbar_e_bottom (an ASCII mesh directory never has them); use "
            "the run's full fesom.mesh.diag.nc, or re-extract the region "
            "with utils/extract_fesom_region.py, which keeps them")
    refuse_elem_cavities(mesh)


def _check_uv_vertical_option(option: str, *, fdrift3d: bool, mesh, uv_interp,
                              reader) -> None:
    """Refuse ``mode.uv_vertical`` where the run's facts rule it out.

    Checked after the mesh is loaded (``run_tracking``) and at the entry of
    ``run_single_realization``: the value, and for ``"linear"`` 3-D
    tracking, a z-level or sigma mesh (there the integrators evaluate
    u/v at the sigma fraction ``s = z / H_p``), a ``numerics.uv_interp`` of
    the layout table (node layout: ``barycentric``; element layout:
    ``leastsq``, ``edge_leastsq``, ``barycentric``; cell sides: ``side`` —
    the interpolators that evaluate depth-linear u/v) and a reader whose u/v are layer-centred (a
    reader that stores them on levels, ``native_uv_vertical = "level"``, is
    depth-linear without the option).  The layout itself, its row of the
    table and a z-level mesh's element bottoms are checked where the layout
    is known (``_validate_uv_compat``: the pre-writer probe, the entry
    probe of ``run_single_realization``, the step-0 guard; and the cache
    marking).
    """
    if option not in _UV_VERTICAL_OPTIONS:
        raise ValueError(
            f"mode.uv_vertical must be one of {_UV_VERTICAL_OPTIONS}, got "
            f"{option!r}")
    if option != "linear":
        return
    if not fdrift3d:
        raise ValueError(
            "mode.uv_vertical: 'linear' needs 3-D tracking (mode.Fdrift3D: "
            "true)")
    coord = getattr(mesh, "vertical_coord", "zlevel")
    if coord not in ("zlevel", "sigma", "terrain"):
        raise ValueError(
            "mode.uv_vertical: 'linear' needs a z-level or sigma mesh or layers that "
            "follow the bottom, this "
            f"mesh has vertical_coord {coord!r}")
    if not any(uv_interp in names for names in _LINEAR_UV_INTERP.values()):
        raise ValueError(
            "mode.uv_vertical: 'linear' needs a u/v interpolator that "
            f"evaluates depth-linear fields ({_linear_uv_interp_table()}), "
            f"got numerics.uv_interp {uv_interp!r}")
    if getattr(reader, "native_uv_vertical", "layer") == "level":
        name = getattr(reader, "__name__", type(reader).__name__)
        raise ValueError(
            f"mode.uv_vertical: 'linear' is for layer-centred u/v; reader "
            f"{name} stores u/v on the levels (native_uv_vertical='level'), "
            "which are always interpolated linearly in depth — remove the "
            "option")


def _validate_uv_compat(uv_layout: str, uv_interp: str,
                        uv_vertical_option: str = "layer", *,
                        mesh=None) -> None:
    """leastsq / edge_leastsq are element-centre math and cannot consume
    node-based velocities — fail with the actionable fix.  With
    ``mode.uv_vertical: linear`` the layout and the interpolator must be
    in the layout table (node layout: ``barycentric``; element layout:
    ``leastsq``, ``edge_leastsq``, ``barycentric``; cell sides: ``side``),
    and element-layout u/v on a z-level ``mesh`` (when given) need the element bottoms and no
    ice-shelf cavities (:func:`_check_linear_element_mesh`; a sigma mesh
    needs neither)."""
    if (uv_layout == "side") != (uv_interp == "side"):
        raise ValueError(
            "numerics.uv_interp 'side' and velocities on the cell sides "
            f"(uv_layout='side') go together; got uv_layout={uv_layout!r}, "
            f"uv_interp={uv_interp!r}.")
    if uv_layout == "node" and uv_interp in ("leastsq", "edge_leastsq"):
        raise ValueError(
            "node-based velocities (uv_layout='node', e.g. FESOM2 "
            "unod/vnod) require numerics.uv_interp: 'barycentric' — "
            f"{uv_interp!r} interpolates element-centre values.")
    if uv_vertical_option != "linear":
        return
    if uv_interp not in _LINEAR_UV_INTERP.get(uv_layout, ()):
        raise _linear_option_layout_error(uv_layout, uv_interp)
    if uv_layout == "element" and mesh is not None:
        _check_linear_element_mesh(mesh)


def _validate_periodic_windows(mesh, periodic_lon, periodic_lat,
                               warn=True):
    """Sanity-check periodic windows against the mesh (fail fast on the
    configs whose failure mode would otherwise be silent).

    Raises
    ------
    ValueError
        * window and mesh extent do not overlap (every fold would land
          off-mesh — silent mass death);
        * with ``periodic_lon``: the mesh straddles the ±180 branch cut
          (the integrators normalize positions to [-180, 180) after
          every displacement, so a position crossing the cut RELOCATES
          into the mesh's far side and the fold teleports it — round-2
          review measured a 340° jump; dateline channels are
          unsupported with periodic lon windows).

    Warns (``warn=True``)
    ---------------------
    RuntimeWarning per window side the mesh does not extend past —
    particles crossing that side die OUTSIDE before the fold can catch
    them (the ghost-band contract).

    Longitude comparisons are BRANCH-AWARE: mesh node lons are unwrapped
    around the window centre first, so a mesh stored in the 0..360
    branch (e.g. nodes 349..356 with window [-10, -5]) validates
    correctly (review round 2: raw min/max false-rejected it).
    """
    for _axis, _win, _vals in (
        ("lon", periodic_lon, mesh.nodes_lon),
        ("lat", periodic_lat, mesh.nodes_lat),
    ):
        if _win is None:
            continue
        lo, hi = float(_win[0]), float(_win[1])
        if _axis == "lon":
            # Window-branch view of the mesh (unwrap around the window
            # centre — 0..360-branch meshes validate correctly).
            c = 0.5 * (lo + hi)
            m = c + ((np.asarray(_vals) - c + 180.0) % 360.0) - 180.0
            vmin, vmax = float(np.min(m)), float(np.max(m))
            # SYMMETRIC dateline rule (round-3 review: the previous
            # wrap-span heuristic caught +180 but not -180): the whole
            # mesh — channel AND ghost band — must sit strictly inside
            # (-180, 180) in the window's branch.  The integrators
            # normalize positions to that branch after every
            # displacement, so a mesh reaching the cut either gets
            # crossings RELOCATED into its far side (teleported fold) or
            # has its ghost band made unreachable (silent mass death at
            # the seam).  Global meshes wrap natively at ±180 and need
            # no periodic window — also rejected here.
            if vmin <= -180.0 or vmax >= 180.0:
                raise ValueError(
                    "numerics.periodic_lon: the mesh (in the window's "
                    "branch) touches or crosses the ±180 cut — tracking "
                    "normalizes positions to [-180, 180) after every "
                    "displacement, which would teleport folds or make "
                    "the ghost band unreachable. The channel INCLUDING "
                    "its ghost band must lie strictly inside (-180, "
                    "180); global meshes wrap natively and need no "
                    "periodic window."
                )
        else:
            vmin = float(np.min(_vals))
            vmax = float(np.max(_vals))
        if vmax <= lo or vmin >= hi:
            raise ValueError(
                f"numerics.periodic_{_axis} window [{lo}, {hi}] does "
                f"not overlap the mesh extent [{vmin}, {vmax}] — "
                f"every fold would land off-mesh."
            )
        if not warn:
            continue
        if vmin >= lo:
            warnings.warn(
                f"mesh does not extend past the WEST/SOUTH side of "
                f"the periodic_{_axis} window [{lo}, {hi}] (mesh "
                f"{_axis} min = {vmin}): particles crossing that "
                f"side die OUTSIDE before the fold — add a ghost "
                f"band there if that side is reachable.",
                RuntimeWarning,
            )
        if vmax <= hi:
            warnings.warn(
                f"mesh does not extend past the EAST/NORTH side of "
                f"the periodic_{_axis} window [{lo}, {hi}] (mesh "
                f"{_axis} max = {vmax}): particles crossing that "
                f"side die OUTSIDE before the fold — add a ghost "
                f"band there if that side is reachable.",
                RuntimeWarning,
            )


def _median_width(mesh) -> float:
    """The median width (m) of a wet column: the square root of the area of a cell, or of the part of
    its elements that belongs to a node."""
    area = np.asarray(build_elem_areas(mesh), dtype=np.float64)
    if mesh.sides is not None:
        area = area[np.asarray(mesh.sides.cell_levels) > 0]
    else:
        nodes = np.atleast_2d(mesh.elem_nodes)
        known = nodes >= 0
        share = np.broadcast_to((area / known.sum(axis=1))[:, None], nodes.shape)
        area = np.bincount(nodes[known], weights=share[known], minlength=mesh.n_nodes)
        # on sigma layers a node above the datum has water at times
        area = area[(area > 0.0) & ((np.asarray(mesh.depth) > 0.0) | (mesh.vertical_coord == "sigma"))]
    return float(np.sqrt(np.median(area))) if area.size else math.nan


def kick_size_line(mesh, k_max: float, dt: float) -> Tuple[str, Optional[str]]:
    """What a run of ``diffusion.scheme: hastings1970`` and ``kelp info`` say about the length of its
    horizontal kicks, and the warning when they are long, else None.

    A kick tests the bed and the diffusivity where it ends, not on the way: one that is long beside
    the cells can pass over a narrow ridge.

    Parameters
    ----------
    mesh : Mesh
    k_max : float
        The largest diffusivity (m2/s) of the first records (:func:`kelp.readers._kh.check_kh_source`).
    dt : float
        The step (s).
    """
    kick, width = math.sqrt(2.0 * k_max * abs(dt)), _median_width(mesh)
    line = (f"  {'Horizontal kicks:':<19}up to {kick:.4g} m along each axis (standard deviation, Kh = "
            f"{k_max:.4g} m2/s); median width of a column {width:.4g} m")
    if not kick > 0.5 * width:
        return line, None
    return line, (f"numerics.diffusion: the horizontal kicks (up to {kick:.4g} m along each axis) are "
                  f"longer than half the median width of a column ({width:.4g} m): the bed, an ice shelf "
                  "and the diffusivity are tested only where a kick ends, so it can pass over a narrow "
                  "ridge or a strip without mixing; a shorter numerics.dt makes the kicks shorter (a "
                  "quarter of it halves them)")


def long_step_text(mesh, vel, dt: float, temporal_interp: bool) -> Optional[str]:
    """The warning when a step carries particles across more than one cell in more than
    ``LONG_STEP_SHARE`` of the wet cells, every layer of a cell counted; None otherwise.

    What the strongest flow through one of its four sides brings in ``dt``, over the volume of the
    cell, is the part of the cell that a particle crosses there in one step, as the step
    function moves it: speed times ``dt`` over the width of the cell in that direction.
    A closed side and one without a number (no ice there) have no flow.

    Parameters
    ----------
    mesh : Mesh
        A mesh with ``sides``.
    vel : VelocityField
        The first record of the run; without ``w`` that of a 2-D run.
    dt : float
        The step (s), positive.
    temporal_interp : bool
        ``numerics.temporal_interp``; without it a step is as long as the records are apart.
    """
    sides, u = mesh.sides, np.atleast_2d(vel.u)
    n = sides.n_wet
    ids, levels = sides.cell_sides[:n].T.astype(np.intp, order="C"), sides.cell_levels[:n]
    layers = sides.vertical if vel.w is not None else None
    width = sides.side_width
    if not width.size:
        a, b = np.moveaxis(mesh.elem_nodes[:n][:, _CORNERS], -1, 0)
        width = np.empty(sides.n_sides)
        width[sides.cell_sides[:n]] = great_circle_distance(
            mesh.nodes_lon[a], mesh.nodes_lat[a], mesh.nodes_lon[b], mesh.nodes_lat[b])
    size = (sides.cell_area if sides.cell_area.size else build_elem_areas(mesh))[:n] / dt
    if vel.stretch is not None:
        size = size * vel.stretch[:n]
    crossed = []
    for k in range(u.shape[0]):
        flow = np.abs(u[k]) * width
        if layers is not None:
            flow *= layers.side_thickness(k)
        most = np.fmax.reduce(flow.take(ids), initial=0.0)
        if layers is None:
            crossed.append(most / size)
        else:
            most /= size * layers.thickness(k, slice(n), levels, true=True)
            crossed.append(most[k < levels])
    crossed = np.concatenate(crossed)
    many = int(np.count_nonzero(crossed > 1.0))
    if many <= LONG_STEP_SHARE * crossed.size:
        return None
    rank = crossed.size - 1 - int(LONG_STEP_SHARE * crossed.size)
    strong = np.partition(crossed, rank)[rank]
    short, longer = (f"{float(f'{dt / (p * strong):.2g}'):g}" for p in (10, 3))
    return (f"numerics.dt: {dt:g} s is long for this grid: in {many} of {crossed.size} cells "
            + ("(every layer counted) " if layers is not None else "")
            + f"a particle crosses more than one whole cell in a step, up to {crossed.max():.1f} "
            "cells, by the speeds of the first record. Particles then jump over cells and cut the "
            f"corners of the coast. With a step of {short} to {longer} s they cross no more than a "
            f"tenth to a third of a cell in {1.0 - LONG_STEP_SHARE:.0%} of the cells"
            + ("" if temporal_interp else "; it needs numerics.temporal_interp: true"))
