"""What the MOM6 reader declares: its option of the ``mesh:`` section and how the model stamps
its records."""
from __future__ import annotations

from .._declare import MeshOption, ReaderDeclaration

DECLARATION = ReaderDeclaration(
    mesh_options=(
        # the reference density (kg m-3) by which the mass transports are divided (RHO_0 of the run)
        MeshOption("rho0", None, record_default=False),),
    velocity_layout=lambda options: "side",
    scalar_files=lambda options: True,
    computes_w=lambda options: True,
    time_averaging_default="instant",
    time_stamp_hint=("MOM6 stamps an average at the CENTRE of its window and a snapshot with its own "
                     "time, so both are right at their stamps",
                     " For averages set data.time_stamp: centre and data.time_window in its place, for "
                     "snapshots instant."),
    stamps_centred=True, always_instant=True,
    var_az=lambda options: ("mesh.type 'mom6' reads no field of the vertical diffusivity; use the "
                            "constant az_const"),
    var_kh=lambda options: None)
