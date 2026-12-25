"""What the MITgcm reader declares."""
from .._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(
    velocity_layout=lambda options: "side",
    scalar_files=lambda options: True,
    computes_w=lambda options: True,
    time_averaging_default="mean",
    time_stamp_hint=("MITgcm stamps the averages of its diagnostics at the END of the averaging "
                     "interval, state files and snapshots with their own time",
                     " For state files and snapshots set data.time_averaging: instant."),
    var_az=lambda options: ("mesh.type 'mitgcm' runs support the constant az_const only (the value "
                            "of its diagnostics at the sea floor is not established)"))
