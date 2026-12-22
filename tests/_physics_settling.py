"""A test physics module: the settling velocity of a small particle.

Cheng's (1997) formula, written branch-free with the scalar functions of
``kelp.api.ops``: the size enters through a safe value (``d_safe``) so both
branches of every ``ops.select`` stay finite, also for ``d_eq = 0`` and for
a particle as dense as the water.
"""
from kelp.api import ops

G = 9.80665


def settling_velocity(d_eq, rho_p, rho_w, nu_w):
    """Settling velocity in m/s, positive down (negative for a buoyant particle)."""
    drho_rel = (rho_p - rho_w) / rho_w
    pos = d_eq > 0.0
    d_safe = ops.select(pos, d_eq, 1.0)
    d_star = d_safe * ops.cbrt((ops.abs(drho_rel) * G) / (nu_w * nu_w))
    term = ops.sqrt(25.0 + 1.2 * d_star * d_star) - 5.0
    w_mag = ops.select(pos, (nu_w / d_safe) * term * ops.sqrt(term), 0.0)
    return ops.select(drho_rel >= 0.0, w_mag, -w_mag)


KERNEL_FUNCTIONS = (settling_velocity,)
