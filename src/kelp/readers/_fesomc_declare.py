"""What the FESOM-C reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(var_az=lambda options: None)
