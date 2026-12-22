"""A plain-Python reference of one vertical column step, written independently of
the generated column driver.

The order of one sub-step (Visser 1997; Nordam et al. 2019):

1. the ``A_z`` kick: ``dz = (dA_z/dz)·dt_sub + sqrt(2·A_z·dt_sub)·xi`` (a
   negative ``A_z`` drops drift and noise), folded back into the column by
   specular reflection;
2. the vertical velocity terms, evaluated at the folded depth and summed left
   to right;
3. the advection ``z_refl + w·dt_sub``, never reflected; a strict crossing of
   the sea surface or the bed puts the particle on that boundary and, unless the
   outcome is ``clamp_alive``, gives it a status and a reason and ends its
   sub-steps.

The fold, the ``A_z`` profile and the draw are the 1.3.1 functions
``reflect_depth``, ``az_column_value_gradient`` and ``_standard_normal`` of
``kelp.numerics.diffusion``, called from Python as they are (compiled unless
``NUMBA_DISABLE_JIT=1``: the compiled draw and its Python form may differ in
the last bit, through the C library's ``log`` and ``cos``), the draw with the key
``(k << 32) | 1`` of sub-step ``k``, or a value the test injects.  The order
of the operations is this file's own.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

from kelp.numerics import diffusion as _diff

#: (status, reason, stop) of each outcome at the sea surface and at the bed
TOP = {"clamp_alive": (1, 0, False), "to_surfaced": (6, 3, True), "to_retired": (8, 3, True)}
BED = {"clamp_alive": (1, 0, False), "to_settled": (7, 4, True), "to_retired": (8, 4, True)}


reflect = _diff.reflect_depth
az_value_gradient = _diff.az_column_value_gradient
standard_normal = _diff._standard_normal


def vertical_key(k: int) -> np.uint64:
    """The draw key of sub-step ``k``: ``(k << 32) | 1`` (``k = 0`` is the 1.3.1 key)."""
    return np.uint64((int(k) << 32) | 1)


def substep(z: float, w: float, az: float, gz: float, xi: float, dt_sub: float, z_top: float,
            z_bot: float, top: Tuple[int, int, bool], bed: Tuple[int, int, bool],
            kick: bool = True) -> Tuple[float, int, int, bool]:
    """One sub-step of one particle.

    ``z_bot`` is raised to ``z_top`` where it is smaller.  Returns ``(z, status,
    reason, stop)`` with status and reason ``0`` (no change) unless an
    absorbing outcome fired.
    """
    zb = z_bot if z_bot >= z_top else z_top
    if kick:
        if az < 0.0:
            az, gz = 0.0, 0.0
        dz = gz * dt_sub + math.sqrt(2.0 * az * dt_sub) * xi
        z_refl = reflect(z + dz, z_top, zb)
    else:
        z_refl = z
    z_next = z_refl + w * dt_sub
    if z_next < z_top:
        status, reason, stop = top
        return z_top, (status if stop else 0), (reason if stop else 0), stop
    if z_next > zb:
        status, reason, stop = bed
        return zb, (status if stop else 0), (reason if stop else 0), stop
    return z_next, 0, 0, False


def column_step(*, alive, z, z_bot, nn, pid_offset: int, seed: int, real_id: int, g: int,
                n_sub: int, dt_sub: float, kick: bool, zlevel: bool, has_field: bool,
                az_field, az_const: float, z_levels, node_depth, z_top: float,
                top: Tuple[int, int, bool], bed: Tuple[int, int, bool],
                w_of: Optional[Callable[[int, int, float, float], float]] = None,
                xi_of: Optional[Callable[[int, int], float]] = None):
    """One column step of every particle, sub-step by sub-step.

    ``w_of(i, k, z_refl, zb)`` gives the summed vertical velocity of particle
    ``i`` in sub-step ``k`` (``None``: no term, ``z = z_refl``, no crossing
    test); ``xi_of(i, k)`` an injected normal (``None``: the real draw).
    Returns ``(z_out, status, reason)``.
    """
    P = len(z)
    z_out = np.array(z, dtype=np.float64, copy=True)
    status = np.zeros(P, dtype=np.int8)
    reason = np.zeros(P, dtype=np.int8)
    for i in range(P):
        if not alive[i]:
            continue
        zi = float(z[i])
        zb = float(z_bot[i])
        if zb < z_top:
            zb = z_top
        pid = np.uint64(pid_offset) + np.uint64(i)
        for k in range(n_sub):
            if kick:
                if zlevel and has_field:
                    node = int(nn[i])
                    az, gz = az_value_gradient(az_field, z_levels, node, zi, node_depth[node])
                else:
                    az, gz = az_const, 0.0
                if az < 0.0:
                    az, gz = 0.0, 0.0
                if xi_of is None:
                    xi = standard_normal(np.uint64(seed), np.uint64(real_id), pid, np.uint64(g),
                                         vertical_key(k))
                else:
                    xi = xi_of(i, k)
                dz = gz * dt_sub + math.sqrt(2.0 * az * dt_sub) * xi
                z_refl = reflect(zi + dz, z_top, zb)
            else:
                z_refl = zi
            if w_of is None:
                zi = z_refl
                continue
            z_next = z_refl + w_of(i, k, z_refl, zb) * dt_sub
            if z_next < z_top:
                zi = z_top
                if top[2]:
                    status[i], reason[i] = top[0], top[1]
                    break
            elif z_next > zb:
                zi = zb
                if bed[2]:
                    status[i], reason[i] = bed[0], bed[1]
                    break
            else:
                zi = z_next
        z_out[i] = zi
    return z_out, status, reason


def term_sum(terms: Sequence[Callable[..., float]]):
    """Left-to-right sum of the given term callables (each ``f(i, k, z_refl, zb)``)."""
    def w_of(i, k, z_refl, zb):
        acc = terms[0](i, k, z_refl, zb)
        for f in terms[1:]:
            acc = acc + f(i, k, z_refl, zb)
        return acc
    return w_of
