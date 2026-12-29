"""Which triangles hold ice in FVCOM: the mask the model lays over the speed of its ice
(``mod_ice2d.F``, ``UICE2 = UICE2 * ISICEC``)."""
from __future__ import annotations

import numpy as np

#: densities of ice and snow in the model (``ice_constants.F``), kg/m3
RHO_ICE, RHO_SNOW = 917.0, 330.0
#: the least cover, and the least mass of ice and snow (kg/m2), that the model counts as ice
LEAST_COVER, LEAST_MASS = 0.001, 0.01


def elements_with_ice(cover, extra, u, v, mesh) -> np.ndarray:
    """``(E,)`` bool: the elements whose speed is one of ice.

    By the rule of the model: two of the three nodes and the mean of the three have ice.  An element
    that moves counts too: the model made its mask a step before the record.  So ice at rest counts
    with its speed 0, and open water, where the model writes 0, does not.

    Parameters
    ----------
    cover : np.ndarray (N,)
        Ice cover, 0 to 1.
    extra : mapping
        ``vice`` and ``vsno``, metres over the whole cell, where the files hold them; without ``vice``
        the cover alone decides.
    u, v : np.ndarray (E,)
    mesh : Mesh
    """
    tri = np.asarray(mesh.elem_nodes)
    node, mean = cover > LEAST_COVER, cover[tri].mean(axis=1) > LEAST_COVER
    if "vice" in extra:
        mass = np.where(node, RHO_ICE * extra["vice"] + RHO_SNOW * extra.get("vsno", 0.0), 0.0)
        node, mean = node & (mass > LEAST_MASS), mean & (mass[tri].mean(axis=1) > LEAST_MASS)
    return (node[tri].sum(axis=1) >= 2) & mean | (u != 0) | (v != 0)
