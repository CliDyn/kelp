"""What the FESOM2 reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(var_az=lambda options: None)
