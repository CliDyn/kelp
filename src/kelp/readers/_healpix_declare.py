"""What the HEALPix reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(scalar_files=lambda options: True, var_az=lambda options: None,
                                var_kh=lambda options: None, velocity_terms=True, node_streams=True)
