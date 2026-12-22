"""CF flags of the coded columns of the end-of-store tables.

:func:`table_flags` gives ``flag_values`` and ``flag_meanings`` of a table
column that holds codes.  The store writes them on the arrays under
``gen_<n>/tables/`` (runs and merges alike) and ``StatisticsResult.table``
puts them on its variables, also for a store written without them: the
meanings come from what the store itself records (``end_status_codes``,
``position_states``) or from code lists that never change; a column whose
meanings a store does not record gets none.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.particles import StatusReason, failure_reason_to_string

__all__ = ["REASON_FLAGS", "flag_attrs", "item_types", "table_flags"]

#: Every reason code with its name (the codes are fixed, a run declares some of them).
REASON_FLAGS: Tuple[Tuple[int, str], ...] = tuple(
    (int(r), failure_reason_to_string(int(r))) for r in StatusReason)

#: ``(item type, column)`` -> the fixed codes of a table column (``-1``: no entry).
_FIXED: Dict[Tuple[str, str], Tuple[Tuple[int, str], ...]] = {
    ("regions", "first_cause"): ((-1, "none"), (0, "left"), (1, "beached"), (2, "outside"),
                                 (3, "expired")),
    ("pair_separation", "cause"): ((-1, "open"), (0, "beached"), (1, "outside"),
                                   (2, "expired")),
}


def flag_attrs(pairs: Sequence[Tuple[int, str]]) -> Dict[str, Any]:
    """``{"flag_values": [...], "flag_meanings": "..."}`` of ``(code, name)`` pairs."""
    return {"flag_values": [int(c) for c, _ in pairs],
            "flag_meanings": " ".join(name for _, name in pairs)}


def _named(names: Any) -> Optional[List[Tuple[int, str]]]:
    """The pairs of a stored name list whose position is the code; ``None`` without one."""
    return [(k, str(n)) for k, n in enumerate(names)] if names else None


def item_types(root_attrs: Mapping[str, Any]) -> Dict[str, str]:
    """Item name -> type, from the configuration a store carries (``{}`` without one)."""
    text = root_attrs.get("statistics_config")
    items = json.loads(text).get("items", []) if text else []
    return {str(it["name"]): str(it["type"]) for it in items}


def table_flags(table: str, column: str, item_type: Optional[str], *,
                root_attrs: Mapping[str, Any], item_attrs: Mapping[str, Any]) -> Dict[str, Any]:
    """The flag attributes of one table column, ``{}`` when it holds no codes.

    Parameters
    ----------
    table : str
        The item's name, or ``_set``.
    column : str
    item_type : str or None
        The item's type (``None`` for ``_set``).
    root_attrs : mapping
        The attributes of the store (``end_status_codes``).
    item_attrs : mapping
        The attributes of the item's dense group (``position_states``).
    """
    pairs: Optional[Sequence[Tuple[int, str]]] = None
    if table == "_set":
        if column == "end_status":
            pairs = _named(root_attrs.get("end_status_codes"))
        elif column == "end_reason":
            pairs = REASON_FLAGS
    elif item_type == "snapshots":
        if column == "state":
            pairs = _named(item_attrs.get("position_states"))
    else:
        pairs = _FIXED.get((str(item_type), column))
    return flag_attrs(pairs) if pairs else {}
