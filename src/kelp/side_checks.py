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
from typing import Optional, Tuple

import numpy as np

from .core.config import NumericsConfig, hastings_refusal
from .core.geometry import great_circle_distance
from .core.mesh import build_elem_areas
from .core.side_grid import _CORNERS, SideLayers

#: the share of the cells of a record that a step may cross whole without a warning
#: (:func:`long_step_text`): a few cells in a strait or near a pole, where few particles go
LONG_STEP_SHARE = 0.01
from .numerics.ceiling import Ceiling, ceiling_of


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
    refuse_w_source(config, declaration(config.mesh.type).computes_w(config.mesh.options))
    refusal = hastings_refusal(config, getattr(mesh, "vertical_coord", "zlevel"))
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
        "depth is for cells that fall dry, which these runs do not have)":
            not beach.enabled or ("on_failure" in beach.criteria and "depth" not in beach.criteria),
        "beaching.use_eta, dry_mask_var and zone_depth (no cell falls dry in these runs)":
            not beach.enabled or not (beach.use_eta or beach.dry_mask_var
                                      or beach.zone_depth is not None),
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
        area = area[(area > 0.0) & (np.asarray(mesh.depth) > 0.0)]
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
