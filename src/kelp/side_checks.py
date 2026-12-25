"""What a run may use, asked with the mesh just loaded: what its reader does not
run and, with velocities on the cell sides (``mesh.sides``), a list of the core.

``run_tracking``, ``kelp info`` and ``kelp.statistics.FlowSampler`` ask here,
before any output.  Nothing of the tracking loop or the integrators is
imported, so ``kelp info`` stays light.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .core.config import NumericsConfig, az_kick_runs
from .core.side_grid import SideLayers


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
    the step of velocities on the cell sides does not support, then what the reader
    itself does not run (its optional ``check_run(mesh, config)``).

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
        :func:`~kelp.readers._w_source.refuse_w_source`; a 3-D run on a mesh whose ``sides``
        have no ``vertical``; also by the reader.
    """
    from .readers._declare import declaration
    from .readers._w_source import refuse_w_source
    refuse_w_source(config, declaration(config.mesh.type).computes_w(config.mesh.options))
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
        f"numerics.diffusion.scheme {diff.scheme!r} (valid: 'uniform')": (
            not diff.enabled or diff.scheme == "uniform"),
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
        f"numerics.diffusion.var_az {diff.var_az!r} on layers that follow the bottom (give a "
        "constant A_z, az_const, without var_az)": not (on_terrain and az_kick_runs(diff) and diff.var_az),
        "mode.sigma_layer and mode.sigma_mean on layers that follow the bottom (a 2-D run takes the "
        "top layer)": not on_terrain or (mode.sigma_layer in (None, 0) and not mode.sigma_mean),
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
                         "sides.vertical.zw; both hold the depths of the layer interfaces")
