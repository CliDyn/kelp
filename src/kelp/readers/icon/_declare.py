"""What the ICON-O reader declares: how the model stamps its records."""
from __future__ import annotations

from .._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(
    velocity_layout=lambda options: "side",
    scalar_files=lambda options: True,
    computes_w=lambda options: True,
    time_averaging_default="mean",
    time_stamp_hint=("ICON-O stamps a mean at the END of its interval, and a snapshot with its own time; files "
                     "of CMIP6 are stamped at the centre",
                     " Set mean for the means of the model, instant for its snapshots; for files of CMIP6 set "
                     "data.time_stamp: centre and data.time_window in its place."),
    var_az=lambda options: ("mesh.type 'icon' reads no field of the vertical diffusivity; use the "
                            "constant az_const"),
    var_kh=lambda options: None)
