"""What the MITgcm reader declares."""
from .._declare import MeshOption, ReaderDeclaration

DECLARATION = ReaderDeclaration(
    # no file tells how the layers of a run moved.  "rstar": all layers stretch with the sea
    # surface (select_rStar > 0); "off": layers at rest; None: at rest too, but the transport form
    # UVELMASS, VVELMASS is refused
    mesh_options=(MeshOption("moving_layers", None, (None, "off", "rstar"), record_default=False),),
    velocity_layout=lambda options: "side",
    scalar_files=lambda options: True,
    computes_w=lambda options: True,
    time_averaging_default="mean",
    time_stamp_hint=("MITgcm stamps the averages of its diagnostics at the END of the averaging "
                     "interval, state files and snapshots with their own time",
                     " For state files and snapshots set data.time_averaging: instant."),
    var_az=lambda options: ("mesh.type 'mitgcm' runs support the constant az_const only (the value "
                            "of its diagnostics at the sea floor is not established)"),
    var_kh=lambda options: None)
