"""Fields on sigma layers, for the readers whose mesh has ``vertical_coord == "sigma"``."""
from __future__ import annotations

import numpy as np

__all__ = ["layer_mean"]


def layer_mean(field: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """The mean over the water column, weighted by the thickness of the layers.

    Parameters
    ----------
    field : np.ndarray, (K-1, N) or (K, N)
        On the layers, or on the interfaces between them: these are averaged to layers first.
    sigma : np.ndarray, (K,)
        The interfaces.
    """
    thick = np.abs(np.diff(sigma))
    if field.shape[0] == thick.size + 1:
        field = 0.5 * (field[:-1] + field[1:])
    return np.average(field, axis=0, weights=thick)
