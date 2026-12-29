"""What the FESOM-C reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(
    vertical=lambda options: "sigma",
    time_stamp_hint=("FESOM-C typically writes instantaneous snapshots", ""),
    var_az=lambda options: None, var_kh=lambda options: None, velocity_terms=True)
