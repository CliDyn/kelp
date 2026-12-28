"""What the reader of currents at cell centres declares."""
from .._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(
    velocity_layout=lambda options: "side",
    scalar_files=lambda options: True,
    var_az=lambda options: ("mesh.type 'lonlat_centre' runs support the constant az_const only (it "
                            "reads no vertical diffusivity from the files)"),
    var_kh=lambda options: None)
