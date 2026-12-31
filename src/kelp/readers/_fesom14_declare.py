"""What the FESOM 1.4 reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(var_kh=lambda options: None, var_az=lambda options: None,
                                velocity_terms=True, node_streams=True, clock_from_files=True)
