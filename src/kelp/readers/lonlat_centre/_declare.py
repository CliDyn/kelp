"""What the reader of currents at cell centres declares."""
from .._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(
    velocity_layout=lambda options: "side",
    scalar_files=lambda options: True,
    var_az=lambda options: None, var_kh=lambda options: None)
