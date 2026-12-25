"""What the Oceananigans reader declares: its options of the ``mesh:`` section and how the
model stamps its records."""
from __future__ import annotations

from .._declare import MeshOption, ReaderDeclaration


def _normalise_yaml(raw: dict) -> dict:
    """YAML reads an unquoted date as a date; ``mesh.time_origin`` is kept as text."""
    mesh = raw.get("mesh")
    origin = mesh.get("time_origin") if isinstance(mesh, dict) else None
    if hasattr(origin, "isoformat"):
        return {**raw, "mesh": {**mesh, "time_origin": origin.isoformat()}}
    return raw


DECLARATION = ReaderDeclaration(
    mesh_options=(
        # 3-D on a vertical axis that moves (r_aaf, r_aac): "auto": the layers move with the sea
        # surface height of the files; "off": the layers at rest
        MeshOption("moving_layers", "auto", ("auto", "off"), record_default=False),
        # the date (ISO text) of second 0 of a model clock without a date
        MeshOption("time_origin", None, record_default=False)),
    velocity_layout=lambda options: "side",
    normalise_yaml=_normalise_yaml,
    scalar_files=lambda options: True,
    computes_w=lambda options: True,
    time_averaging_default="instant",
    time_stamp_hint=("Oceananigans stamps an average at the END of its window, a snapshot with its "
                     "own time",
                     " For averages set data.time_averaging: mean."),
    var_az=lambda options: ("mesh.type 'oceananigans' runs support the constant az_const only (the "
                            "model writes no diffusivity by itself)"))
