"""What the NEMO reader declares: its options of the ``mesh:`` section, the older
name of its interpolator, its refusals."""
from __future__ import annotations

from .._declare import MeshOption, ReaderDeclaration


def is_cgrid(options) -> bool:
    """The exact C-grid path (``mesh.nemo_grid: cgrid``)."""
    return options.get("nemo_grid") == "cgrid"


def _normalise_yaml(raw: dict) -> dict:
    """``numerics.uv_interp: nemo_cgrid`` is the older name of ``side``."""
    numerics = raw.get("numerics")
    if isinstance(numerics, dict) and numerics.get("uv_interp") == "nemo_cgrid":
        return {**raw, "numerics": {**numerics, "uv_interp": "side"}}
    return raw


def _refuse_config(config) -> None:
    """3-D tracking only on the exact C-grid path; the T-point path is 2-D."""
    if config.mode.Fdrift3D and not is_cgrid(config.mesh.options):
        raise NotImplementedError(
            "the NEMO reader is 3-D only with mesh.nemo_grid: cgrid; set "
            "mode.Fdrift3D: false for the T-point path.")


def _needs(config) -> None:
    """The depth of a partial bottom cell is its own thickness."""
    options = config.mesh.options
    if (config.mode.Fdrift3D and is_cgrid(options)
            and options["nemo_partial_cells"] == "porous"):
        raise ValueError("mesh.nemo_partial_cells: porous in the run configuration: a partial "
                         "bottom cell then spans the full reference layer in metres while the "
                         "velocity is the physical one, so velocity x depth overstates its "
                         "transport by the reference thickness over the cell's own; valid: "
                         "mesh.nemo_partial_cells: shrunk (the same fluxes, the bottom cell "
                         "in its own thickness)")


DECLARATION = ReaderDeclaration(
    mesh_options=(
        # "tpoint": quads of T-points with face -> T averaging (uv_interp barycentric);
        # "cgrid": the exact Arakawa C-grid, F-point cells, needs glamf/gphif in meshpath
        MeshOption("nemo_grid", "tpoint", ("tpoint", "cgrid"), in_every_record=True),
        # 3-D C-grid: metres of the fractional level in a partial bottom cell: "shrunk"
        # (NEMO <= 4.2: the cell spans e3t_0) or "porous" (NEMO 5: the full reference
        # layer e3t_1d).  Only the depth in metres differs.
        MeshOption("nemo_partial_cells", "shrunk", ("shrunk", "porous"), in_every_record=True)),
    velocity_layout=lambda options: "side" if is_cgrid(options) else None,
    normalise_yaml=_normalise_yaml, refuse_config=_refuse_config, needs=_needs)
