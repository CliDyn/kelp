"""Checks of the values in a module's configuration, shared by the built-in modules.

Each function returns the checked value or refuses it (ValueError) with the
key, the value and what is valid.
"""
from __future__ import annotations

import math
import numbers
from typing import Any, Mapping

import numpy as np


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(key: str, value: Any) -> float:
    """A finite real number (int or float, NumPy's included; a boolean refused) as a float."""
    if not _is_bool(value) and isinstance(value, numbers.Real) and math.isfinite(value):
        return float(value)
    raise ValueError(f"{key}: {value!r}; valid: a finite number")


def _flag(key: str, value: Any) -> bool:
    if not _is_bool(value):
        raise ValueError(f"{key}: {value!r}; valid: true or false")
    return bool(value)


def _name(key: str, value: Any, valid: str) -> str:
    """A text that is not empty; ``valid`` says what it names."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key}: {value!r}; valid: {valid}")
    return value


def _choice(key: str, value: Any, valid) -> str:
    """One of the texts ``valid``."""
    if not isinstance(value, str) or value not in valid:
        raise ValueError(f"{key}: {value!r}; valid: {', '.join(valid)}")
    return value


def _unknown(where: str, raw: Mapping, valid) -> None:
    """Refuses the keys of ``raw`` that are not in ``valid``; ``where``: the
    section, with its colon ("" at the top)."""
    unknown = sorted(str(k) for k in raw if k not in valid)
    if unknown:
        raise ValueError(f"{where}unknown key{'s' if len(unknown) > 1 else ''} "
                         f"{', '.join(unknown)}; valid: {', '.join(valid)}")
