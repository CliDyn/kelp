"""What the FVCOM reader declares: sigma layers, snapshots, a field of the vertical diffusivity."""
from __future__ import annotations

from .._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(
    vertical=lambda options: "sigma",
    time_averaging_default="instant",
    time_stamp_hint=("FVCOM writes snapshots, each stamped with its own time", ""),
    var_az=lambda options: None, velocity_terms=True, node_streams=True)
