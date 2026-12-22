"""A test physics module: a terminal velocity from a drag law, plus noise.

Schiller-Naumann drag solved by Newton steps: ``f(w) = a w + b w**1.687 - k``
with ``a = 24 nu / d``, ``b = 3.6 (d / nu)**-0.313``, ``k = 4 g d |drho| / 3``;
``f`` is convex and increasing and the Stokes velocity lies above the root,
so Newton converges from it.  It uses both loop forms of a kernel (a count
through ``ops.fori_loop`` with a tuple carry, and a fixed ``range``) and one
counter-based normal draw.  ``d = 0`` gives a zero velocity: the size enters
through a safe value, so both branches of every ``ops.select`` stay finite.
"""
from kelp.api import ops

G = 9.80665
W_FLOOR = 1e-12
N_ITER = 6


def _f_and_df(w, d, nu, k):
    a = 24.0 * nu / d
    b = 3.6 * ops.pow(d / nu, -0.313)
    f = a * w + b * ops.pow(w, 1.687) - k
    df = a + 1.687 * b * ops.pow(w, 0.687)
    return f, df


def _newton_body(i, carry):
    w, d, nu, k = carry
    f, df = _f_and_df(w, d, nu, k)
    return (ops.maximum(w - f / df, W_FLOOR), d, nu, k)


def drag_velocity(d, rho_p, rho_w, nu_w, sigma_w, seed, real_id, pid, g, module_id):
    """Terminal velocity in m/s, positive down, plus ``sigma_w`` times a normal draw."""
    drho = (rho_p - rho_w) / rho_w
    pos = d > 0.0
    d_safe = ops.select(pos, d, 1.0)
    k = 4.0 * G * d_safe * ops.abs(drho) / 3.0
    w0 = ops.maximum(G * d_safe * d_safe * ops.abs(drho) / (18.0 * nu_w), W_FLOOR)
    w = ops.fori_loop(0, N_ITER, _newton_body, (w0, d_safe, nu_w, k))[0]
    for _ in range(2):
        f, df = _f_and_df(w, d_safe, nu_w, k)
        w = ops.maximum(w - f / df, W_FLOOR)
    w = ops.select(pos, w, 0.0)
    noise = sigma_w * ops.rng_normal(seed, real_id, pid, g, ops.comp_code(0, 0, module_id))
    return ops.select(drho >= 0.0, w, -w) + noise


KERNEL_FUNCTIONS = (drag_velocity,)
