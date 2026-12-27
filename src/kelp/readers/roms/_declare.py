"""What the ROMS reader declares: its options of the ``mesh:`` section, layers that follow the
bottom, and how the model stamps its records."""
from __future__ import annotations

from .._declare import MeshOption, ReaderDeclaration, origin_as_text

DECLARATION = ReaderDeclaration(
    mesh_options=(
        # which of the two transforms of the vertical the model used, for files that do not say it
        MeshOption("vertical_transform", None, (None, 1, 2), record_default=False),
        # the date (ISO text) of second 0 of a model clock without a date
        MeshOption("time_origin", None, record_default=False)),
    velocity_layout=lambda options: "side",
    vertical=lambda options: "terrain",
    normalise_yaml=origin_as_text,
    scalar_files=lambda options: True,
    computes_w=lambda options: True,
    time_averaging_default="instant",
    time_stamp_hint=("ROMS and CROCO stamp an average at the CENTRE of its window and a snapshot with "
                     "its own time, so both are right at their stamps",
                     " For averages set data.time_stamp: centre and data.time_window in its place, for "
                     "snapshots instant."),
    stamps_centred=True, always_instant=True,
    var_az=lambda options: None, var_kh=lambda options: None)
