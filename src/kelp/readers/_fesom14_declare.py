"""What the FESOM 1.4 reader declares."""
from ._declare import ReaderDeclaration

DECLARATION = ReaderDeclaration(var_kh=lambda options: None)
