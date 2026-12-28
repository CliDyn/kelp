"""The interfaces, the floors and the sub-steps of the vertical ``A_z`` kick.

Shared by the vertical column step of the physics modules (``engine/column.py``,
``engine/preflight.py``) and by the core kick of the runs without one (``tracking.py``).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

__all__ = ["AZ_FIELD_DT_SUB_MAX", "az_columns", "az_dt_sub_max", "az_sub_steps", "sub_steps_text"]

#: the longest sub-step (s) of the kick in an ``A_z`` field when
#: ``numerics.diffusion.az_dt_sub_max`` is not set
AZ_FIELD_DT_SUB_MAX = 300.0


def az_columns(mesh) -> Tuple[np.ndarray, np.ndarray]:
    """The columns ``VelocityField.az`` lives on: the depths of the interfaces ``(K,)`` (``(K, N)``
    where they differ from column to column) and the
    floor of each column ``(N,)`` (m, positive down); of the cells on a 3-D mesh with
    velocities on the cell sides (``sides.az_columns``), else of the nodes.  On a sigma mesh the
    axis of all columns is ``1 - sigma``, from 0 at the surface to 1 at the bed: the layers rest
    on it, and the height of the water at a particle is their stretch."""
    if mesh.sides is not None and mesh.sides.vertical is not None:
        return mesh.sides.az_columns
    if mesh.sigma_nodes is not None:
        return 1.0 - mesh.sigma_nodes, np.ones(mesh.n_nodes)
    if mesh.vertical_coord == "sigma":
        return 1.0 - np.asarray(mesh.sigma, dtype=np.float64), np.ones(mesh.n_nodes)
    return mesh.z_levels, mesh.depth


def az_dt_sub_max(dt_sub_max: Optional[float], var_az: Optional[str]) -> Optional[float]:
    """The longest sub-step of the kick (s): the key ``numerics.diffusion.az_dt_sub_max``
    where it is set, else :data:`AZ_FIELD_DT_SUB_MAX` with a field (``var_az``) and None (one
    kick in each step) with a constant ``A_z``."""
    return AZ_FIELD_DT_SUB_MAX if dt_sub_max is None and var_az else dt_sub_max


def az_sub_steps(dt: float, dt_sub_max: Optional[float], var_az: Optional[str] = None) -> int:
    """The number of sub-steps of the kick in a step of ``dt`` seconds, none longer than
    :func:`az_dt_sub_max`."""
    longest = az_dt_sub_max(dt_sub_max, var_az)
    return 1 if longest is None else max(1, math.ceil(abs(float(dt)) / float(longest)))


def sub_steps_text(dt: float, n_sub: int) -> str:
    """The number and the length of the sub-steps, as the run and ``kelp info`` say them."""
    return f"{n_sub} sub-step{'s' if n_sub > 1 else ''} of {abs(float(dt)) / n_sub:g} s"
