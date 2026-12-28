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
        MeshOption("nemo_partial_cells", "shrunk", ("shrunk", "porous"), in_every_record=True),
        # 3-D C-grid: "auto": the layers move when the e3t of the grid_T files does;
        # "off": the layers of the mesh file at rest
        MeshOption("moving_layers", "auto", ("auto", "off"), record_default=False),
        # moving layers without e3u / e3v in the files: how thick a side is
        # (readers._sides.side_stretch)
        MeshOption("nemo_side_thickness", "layer", ("layer", "column"), record_default=False)),
    velocity_layout=lambda options: "side" if is_cgrid(options) else None,
    normalise_yaml=_normalise_yaml, needs=_needs, scalar_files=is_cgrid,
    computes_w=is_cgrid,
    var_az=lambda options: None if is_cgrid(options) else (
        "mesh.type 'nemo' reads A_z with nemo_grid: cgrid only; use the constant az_const"),
    var_kh=lambda options: None if is_cgrid(options) else (
        "mesh.type 'nemo' reads a diffusivity with nemo_grid: cgrid only"),
    time_averaging_default="instant",
    time_stamp_hint=("NEMO (XIOS) stamps a mean at the CENTRE of its averaging window, which needs "
                     "no midpoint shift",
                     " To say so explicitly, set data.time_stamp: centre and data.time_window."),
    stamps_centred=True)
