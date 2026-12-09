"""The modules that register the statistics item types.

Importing this module registers every item type of the package
(:data:`kelp.statistics.base.ITEM_TYPES`).  Every process that runs, merges
or reads statistics imports it, so each knows every type a store can hold.
A module that defines item types is listed here.
"""
from . import age_moments  # noqa: F401
from . import along_path  # noqa: F401
from . import budget  # noqa: F401
from . import excursions  # noqa: F401
from . import face_transports  # noqa: F401
from . import field_events  # noqa: F401
from . import items  # noqa: F401
from . import pair_separation  # noqa: F401
from . import regions  # noqa: F401
from . import sums  # noqa: F401
