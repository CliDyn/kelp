"""What the HEALPix reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(scalar_files=lambda options: True)
