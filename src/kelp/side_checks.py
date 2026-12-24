"""What a run may use, asked with the mesh just loaded: what its reader does not
run and, with velocities on the cell sides (``mesh.sides``), a list of the core.

``run_tracking``, ``kelp info`` and ``kelp.statistics.FlowSampler`` ask here,
before any output.  Nothing of the tracking loop or the integrators is
imported, so ``kelp info`` stays light.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .core.geometry import METERS_PER_DEG_LAT, RAD2DEG, great_circle_distance
from .core.side_grid import ZLevelSides


def refuse_run(config, reader, mesh) -> None:
    """Refuse the options the step of velocities on the cell sides does not
    support, then what the reader itself does not run (its optional
    ``check_run(mesh, config)``).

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
        A 3-D run on a mesh whose ``sides`` have no ``vertical``; also by the reader.
    """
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
    n_levels = vertical.zw.size if three_d and isinstance(vertical, ZLevelSides) else 0
    allowed = {
        f"integrator {n.integrator}": n.integrator in ("euler", "rk2", "rk4"),
        "numerics.temporal_reconstruction": n.temporal_reconstruction == "linear",
        f"diffusion scheme {diff.scheme!r}": not diff.enabled or diff.scheme == "uniform",
        f"kh_zonal != kh_meridional in 3-D ({diff.kh_zonal:g} and {diff.kh_meridional:g} m2/s; "
        "give both the same value)": (not (diff.enabled and three_d and diff.scheme == "uniform")
                                      or diff.kh_zonal == diff.kh_meridional),
        "diffusion in 3-D with the depth of partial cells on the full layer (cell_metres "
        "'porous')": (not (diff.enabled and three_d)
                      or getattr(vertical, "cell_metres", None) != "porous"),
        f"beaching.criteria {beach.criteria} (give on_failure, which strands a step that ends on "
        "land, alone or with coastal_element or stochastic; depth has no meaning on fixed levels)":
            not beach.enabled or ("on_failure" in beach.criteria and "depth" not in beach.criteria),
        "beaching.use_eta, dry_mask_var and zone_depth (nothing falls dry on fixed levels)":
            not beach.enabled or not (beach.use_eta or beach.dry_mask_var
                                      or beach.zone_depth is not None),
        f"elem_search {n.elem_search!r} in 3-D": n.elem_search == "local" or not three_d,
        f"mode.uv_vertical {mode.uv_vertical!r}": mode.uv_vertical == "layer",
        f"mode.max_levels {mode.max_levels} in 3-D (the step uses all {n_levels} interfaces of the "
        "mesh; remove the key)": mode.max_levels is None or mode.max_levels >= n_levels,
        f"vertical grid {type(vertical).__name__}": isinstance(vertical, (type(None), ZLevelSides)),
    }
    bad = [name for name, ok in allowed.items() if not ok]
    if bad:
        raise NotImplementedError(
            "velocities on the cell sides (a C-grid) do not support: " + ", ".join(bad))


def has_side_kick(config, mesh) -> bool:
    """Whether the run makes the horizontal diffusion kick of the 3-D step on cell sides."""
    diff = config.numerics.diffusion
    return bool(config.mode.Fdrift3D and mesh.sides is not None and diff.enabled
                and diff.kh_zonal > 0.0)


def _two_digits_down(x: float) -> float:
    """``x`` > 0 rounded down to two significant digits."""
    unit = 10.0 ** (math.floor(math.log10(x)) - 1)
    return float(f"{math.floor(x / unit * (1.0 + 1e-12)) * unit:.2g}")


def kick_length_warning(config, mesh, dt: float) -> Optional[str]:
    """The warning of a run whose horizontal kick is long against its cells, else None.

    Only the end point of a kick is tested for land, so a kick longer than a cell may pass a
    wall one cell wide.  The bound: three standard deviations of one kick,
    ``3 sqrt(2 Kh |dt|)``, within the shortest side of the wet cells.

    Parameters
    ----------
    config : AppConfig
    mesh : Mesh
    dt : float
        The step (s).
    """
    if not has_side_kick(config, mesh):
        return None
    kh = float(config.numerics.diffusion.kh_zonal)
    a = mesh.elem_nodes[:mesh.sides.n_wet]
    b = np.roll(a, -1, axis=1)
    side = great_circle_distance(mesh.nodes_lon[a], mesh.nodes_lat[a], mesh.nodes_lon[b],
                                 mesh.nodes_lat[b], radius=METERS_PER_DEG_LAT * RAD2DEG)
    shortest = float(side[side > 1.0].min())    # below 1 m: two corners on the pole
    length = 3.0 * math.sqrt(2.0 * kh * abs(float(dt)))
    if length <= shortest:
        return None
    return ("the horizontal kick: three standard deviations of one kick (3 sqrt(2 Kh dt) = "
            f"{length:.4g} m) exceed the shortest side of the wet cells ({shortest:.4g} m); only "
            "the end point of a kick is tested, so a kick may pass a wall one cell wide; "
            f"numerics.dt <= {_two_digits_down(shortest ** 2 / (18.0 * kh)):g} s satisfies the "
            "bound")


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
    from .readers._declare import velocity_layout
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
    if built and config.mode.Fdrift3D and not np.array_equal(mesh.sigma, mesh.sides.vertical.zw):
        raise ValueError(f"mesh.type {config.mesh.type!r}: mesh.sigma differs from "
                         "sides.vertical.zw; both hold the depths of the layer interfaces")
