"""Module ids of the built-in physics modules.

An id is the low 16 bits of the component code of every random draw of the module
(kelp.numerics.rng.comp_code). An id is fixed once assigned: never reassigned, never reused.
"""
from __future__ import annotations

from types import MappingProxyType

__all__ = ["BUILTIN_MODULE_IDS"]

#: module name -> module id; each MODULE_ID_MIN <= id < 2**16, all different.
BUILTIN_MODULE_IDS = MappingProxyType({"buoyancy": 32, "dvm": 33, "sea_ice": 34, "windage": 35,
                                       "stokes": 36, "oil": 37, "bgc_traits": 38,
                                       "biofouling": 39, "regulated_sinking": 40,
                                       "iceberg": 41, "tides": 42})
