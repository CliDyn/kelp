"""The reference the kernels of ``kelp.modules.biofouling`` and
``kelp.modules.regulated_sinking`` are tested against.

A NumPy transcription, elementwise on arrays, made from the published
equations and independent of ``kelp.modules`` and
``kelp.api.seawater``: its seawater state and settling laws are those of
``tests/_seawater_reference.py``.  Not a test module (nothing is collected
from it).

Conventions: ``z`` in metres, positive down; ``w`` positive down (``w > 0``
sinks); SI units, rates in s-1.  An invalid sample is NaN here; the compiled
driver gives a kernel 0.0 with a flag of 0 in its place.

Sources: Kooi et al. (2017), Environ. Sci. Technol. 51, 7963-7971 (the
biofilm of a spherical particle, Eqs. 4-15 and p. 7966-7968); Lobelle et al.
(2021), J. Geophys. Res. Oceans 126, e2020JC017098 (ambient algae and growth
from a host model, no settling encounter while a particle is held at the
surface); Fischer et al. (2022), Biogeosciences 19, 2211-2234 (growth from
the primary production, its cap); Dietrich (1982) and Cheng (2009), the
settling laws; Richardson and Cullen (1995), Mar. Ecol. Prog. Ser. 128, Eq. 3
and p. 84 (regulated sinking).
"""
import math

import numpy as np

from tests import _seawater_reference as seawater

ops = seawater.ops
G = seawater.G
PI = 3.141592653589793
DAY = 86400.0
T_SAFE, S_SAFE = 10.0, 35.0     # placeholder water of an invalid sample (result discarded)

# ---------------------------------------------------------------------------
# The biofilm of a sphere
# ---------------------------------------------------------------------------

K_BOLTZMANN = 1.380649e-23      # J K-1
KOOI_T_OFFSET = 273.16          # K, Kooi Eq. 15 as coded by Lobelle and Fischer
DIETRICH_SPHERE_CSF = 1.0       # Corey shape factor of a sphere
DIETRICH_SPHERE_POWERS = 6.0    # Powers roundness of a sphere
C_MG_PER_MMOL = 12.011          # mg C per mmol C
N_MG_PER_MMOL = 14.007          # mg N per mmol N
KOOI_MG_C_PER_CELL = 2726e-9    # mg C cell-1, Kooi p. 7966
MEDUSA_MG_N_PER_CELL = 356.04e-9  # mg N cell-1, Lobelle p. 4

KOOI_DEFAULTS = {
    "law": "dietrich1982",
    "rho_bf": 1388.0,           # kg m-3, Kooi p. 7966
    "v_a": 2.0e-16,             # m3 per cell, Kooi p. 7968
    "a0": 0.0,                  # cells m-2, clean particles
    "m_a": 0.39 / DAY,          # s-1 grazing mortality, Kooi p. 7966
    "r20": 0.1 / DAY,           # s-1 respiration at 20 degC, Kooi p. 7966
    "q10": 2.0,                 # Kooi p. 7966
    "gamma": 1.728e5 / DAY,     # s-1 shear rate, Lobelle and Fischer
    "mu_max": 1.85 / DAY,       # s-1, Kooi p. 7966; cap as in Fischer p. 2216
    "collision_eff": 1.0,
    "dt_ode": 3600.0,           # s
}


def algal_cell_radius(v_a):
    """r_A = (3 V_A / (4 pi))^(1/3) (m); Kooi p. 7968: 3.6 um for 2.0e-16 m3."""
    return ops.cbrt(0.75 * v_a / PI)


def biofilm_geometry(a, r_pl, rho_pl, rho_bf, v_a):
    """Kooi Eqs. 5-10 in compact form, phi = V_bf / V_pl = 3 V_A A / r_pl."""
    phi = 3.0 * v_a * a / r_pl
    return r_pl * ops.cbrt(1.0 + phi), (rho_pl + phi * rho_bf) / (1.0 + phi)


def biofilm_geometry_kooi(a, r_pl, rho_pl, rho_bf, v_a):
    """Kooi Eqs. 5-10 term by term."""
    theta_pl = 4.0 * PI * r_pl ** 2                       # Eq. 9
    v_pl = 4.0 / 3.0 * PI * r_pl ** 3                     # Eq. 8
    v_bf = v_a * a * theta_pl                             # Eq. 10
    v_tot = v_bf + v_pl                                   # Eq. 7
    t_bf = np.cbrt(3.0 * v_tot / (4.0 * PI)) - r_pl       # Eq. 6
    r_tot = r_pl + t_bf
    rho_tot = ((r_pl ** 3 * rho_pl + ((r_pl + t_bf) ** 3 - r_pl ** 3) * rho_bf)
               / (r_pl + t_bf) ** 3)                      # Eq. 5
    return r_tot, rho_tot


def settling_velocity(law, r_tot, rho_tot, rho_w, nu):
    """w (m s-1, positive down) of the fouled sphere, d = 2 r_tot (Kooi Eq. 4)."""
    delta = (rho_tot - rho_w) / rho_w
    d = 2.0 * r_tot
    if law == "dietrich1982":
        return seawater.w_dietrich1982(d, delta, nu, DIETRICH_SPHERE_CSF, DIETRICH_SPHERE_POWERS)
    if law == "stokes":
        return seawater.w_stokes(d, delta, nu)
    if law == "cheng2009":
        return seawater.w_cheng2009(d, delta, nu)
    raise ValueError(law)


def encounter_kernel(r_tot, r_a, t_c, mu, u_set, gamma):
    """beta_A (m3 s-1), Kooi Eqs. 14-15: Brownian motion, differential settling and shear."""
    tk = t_c + KOOI_T_OFFSET
    d_pl = K_BOLTZMANN * tk / (6.0 * PI * mu * r_tot)
    d_a = K_BOLTZMANN * tk / (6.0 * PI * mu * r_a)
    rs = r_tot + r_a
    return (4.0 * PI * (d_pl + d_a) * rs + 0.5 * PI * r_tot * r_tot * u_set
            + 1.3 * gamma * rs * rs * rs)


PHI1_SMALL = 1e-8
PHI1_MID = 0.5
PHI1_XMAX = 30.0


def phi1(x):
    """(e^x - 1)/x without cancellation and without expm1; x clipped at 30 above."""
    xc = ops.minimum(x, PHI1_XMAX)
    small = ops.abs(xc) < PHI1_SMALL
    mid = ops.abs(xc) <= PHI1_MID
    xs = ops.select(small, 1.0, xc)
    xm = ops.select(mid, xs, 0.5)
    t = ops.tanh(0.5 * xm)
    f_mid = 2.0 * t / ((1.0 - t) * xm)
    f_big = (ops.exp(xs) - 1.0) / xs
    return ops.select(small, 1.0 + 0.5 * xc, ops.select(mid, f_mid, f_big))


def biofilm_substep(a, h, lam, coll):
    """Exponential Euler step of dA/dt = coll + lam A with coll and lam frozen over h."""
    x = lam * h
    return a * ops.exp(ops.minimum(x, PHI1_XMAX)) + coll * h * phi1(x)


def loss_rate(t_c, m_a, r20, q10):
    """m_A + R20 Q10^((T - 20)/10) (s-1), Kooi Eq. 11 terms 3-4."""
    return m_a + r20 * ops.pow(q10, (t_c - 20.0) / 10.0)


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def scaled_sum(arrays, factors):
    """sum_i f_i x_i, each variable converted before the sum; ok = every x_i finite."""
    tot, ok = 0.0, True
    for x, f in zip(arrays, factors):
        fin = np.isfinite(x)
        ok = ok & fin
        tot = tot + ops.select(fin, x, 0.0) * f
    return tot, ok


def ambient_algae(algae, algae_f, cells_per_unit, mu_max, npp=None, npp_f=None, denom=None,
                  denom_f=None):
    """Ambient algae A_A (cells m-3) and attached growth mu_A (s-1) from a host model
    (Lobelle p. 4, Fischer pp. 2215-2216): ``(A_A, mu_A, ok)``.

    mu_A = clip(NPP / D, 0, mu_max) with D the denominator variables, by default the algae.
    ``npp`` None: no growth.  Any sample that is not finite: A_A = 0, mu_A = 0 and ok False.
    Negative sums are clipped to 0."""
    algae = _as_list(algae)
    c_sum, ok = scaled_sum(algae, algae_f)
    if npp is None:
        c = ops.select(ok, ops.maximum(c_sum, 0.0), 0.0)
        return c * cells_per_unit, 0.0 * c, ok
    npp_sum, ok_n = scaled_sum(_as_list(npp), npp_f)
    if denom is None:
        d_sum, ok_d = c_sum, ok
    else:
        d_sum, ok_d = scaled_sum(_as_list(denom), denom_f)
    ok = ok & ok_n & ok_d
    c = ops.select(ok, ops.maximum(c_sum, 0.0), 0.0)
    d = ops.select(ok, ops.maximum(d_sum, 0.0), 0.0)
    pos = d > 0.0
    d_safe = ops.select(pos, d, 1.0)
    mu_a = ops.select(pos & ok, ops.clip(ops.select(ok, npp_sum, 0.0) / d_safe, 0.0, mu_max), 0.0)
    return c * cells_per_unit, mu_a, ok


def cells_per_unit(basis):
    """Cells per (mmol m-3) for the basis of the algae fields."""
    if basis == "carbon":
        return C_MG_PER_MMOL / KOOI_MG_C_PER_CELL
    if basis == "nitrogen":
        return N_MG_PER_MMOL / MEDUSA_MG_N_PER_CELL
    raise ValueError(basis)


def n_ode_substeps(dt_abs, dt_ode):
    """The sub-steps of a run: max(1, ceil(|dt| / dt_ode))."""
    return max(1, int(math.ceil(dt_abs / dt_ode)))


def biofilm_step(a, h, n_ode, r_pl, rho_pl, p, law, t_c, rho_w, mu, nu, a_amb, mu_a, held_top,
                 on_bed=False):
    """n_ode sub-steps of length h of Kooi Eq. 11 in the water of the step start.

    The loss and growth rates are constant over the step; the collision term follows the current
    A.  ``held_top``: the particle is at the top of the column at the start of the step; while it
    is held there and rises, its settling encounter speed is 0 (Lobelle p. 5).  ``on_bed``: the
    particle is on the bed at the start of the step; as long as it is at least as dense as the
    water it lies there and ``dA/dt = -loss A``, whose solution is an exponential."""
    survival = np.exp(-h * loss_rate(t_c, p["m_a"], p["r20"], p["q10"]))
    lam = mu_a - loss_rate(t_c, p["m_a"], p["r20"], p["q10"])
    r_a = algal_cell_radius(p["v_a"])
    theta = 4.0 * PI * r_pl * r_pl
    for _ in range(n_ode):
        r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, p["rho_bf"], p["v_a"])
        w = settling_velocity(law, r_tot, rho_tot, rho_w, nu)
        u_set = ops.select(held_top & (w < 0.0), 0.0, ops.abs(w))
        beta = encounter_kernel(r_tot, r_a, t_c, mu, u_set, p["gamma"])
        coll = p["collision_eff"] * beta * a_amb / theta
        a = np.where(on_bed & (rho_tot >= rho_w), a * survival, biofilm_substep(a, h, lam, coll))
    r_tot, rho_tot = biofilm_geometry(a, r_pl, rho_pl, p["rho_bf"], p["v_a"])
    w = settling_velocity(law, r_tot, rho_tot, rho_w, nu)
    return a, r_tot, rho_tot, w


def ts_valid(temp, salt):
    """A sample is usable when T and S are finite and S >= 0."""
    return np.isfinite(temp) & np.isfinite(salt) & (salt >= 0.0)


def biofouling_update(a, r_pl, rho_pl, z, z_top, temp, salt, algae, npp, dt_abs, n_ode, p,
                      ts_convention="eos80", temp_offset=0.0, basis="carbon", algae_f=None,
                      npp_f=None, denom=None, denom_f=None, on_bed=False):
    """One step of ALIVE particles: ``(A, r_tot, rho_tot, w, ts_ok, bgc_ok)``.

    algae, npp, denom: one array or a list of arrays, each with its own factor (to mmol m-3;
    npp_f to mmol m-3 s-1, by default from mmol m-3 d-1).  npp None: no growth.  temp_offset:
    273.15 for a temperature in kelvin.  Invalid T or S: A, r_tot, rho_tot unchanged, w = 0.
    Invalid algae, npp or denom: A_A = 0 and mu_A = 0 for the step."""
    ts_ok = ts_valid(temp, salt)
    t_c = ops.select(ts_ok, temp - temp_offset, T_SAFE)
    s_s = ops.select(ts_ok, salt, S_SAFE)
    sa, ct, rho_w, mu, nu = seawater.seawater_state(t_c, s_s, z, ts_convention)
    algae = _as_list(algae)
    algae_f = [1.0] * len(algae) if algae_f is None else list(algae_f)
    if npp is not None:
        npp = _as_list(npp)
        npp_f = [1.0 / DAY] * len(npp) if npp_f is None else list(npp_f)
    if denom is not None:
        denom = _as_list(denom)
        denom_f = [1.0] * len(denom) if denom_f is None else list(denom_f)
    a_amb, mu_a, bgc_ok = ambient_algae(algae, algae_f, cells_per_unit(basis), p["mu_max"],
                                        npp, npp_f, denom, denom_f)
    held = z <= z_top
    h = dt_abs / n_ode
    a_new, r_tot, rho_tot, w = biofilm_step(a, h, n_ode, r_pl, rho_pl, p, p["law"], t_c, rho_w, mu,
                                            nu, a_amb, mu_a, held, on_bed)
    a_out = ops.select(ts_ok, a_new, a)
    r0, rho0 = biofilm_geometry(a, r_pl, rho_pl, p["rho_bf"], p["v_a"])
    return (a_out, ops.select(ts_ok, r_tot, r0), ops.select(ts_ok, rho_tot, rho0),
            ops.select(ts_ok, w, 0.0), ts_ok, bgc_ok)


def layer_cross(alive, w, dt_abs, dz_layer):
    """|w| |dt| > 1/2 dz_layer (strict), ALIVE only."""
    return alive & (ops.abs(w) * dt_abs > 0.5 * dz_layer)


def biofouling_counts(alive, ts_ok, bgc_ok, w, dt_abs, dz_layer):
    """The increments of one step, per particle: T or S invalid; T, S valid and a
    biogeochemical sample invalid; T, S valid and |w| |dt| > 1/2 dz_layer."""
    return {"invalid_ts_steps": (alive & ~ts_ok).astype(np.int64),
            "invalid_bgc_steps": (alive & ts_ok & ~bgc_ok).astype(np.int64),
            "layer_cross_steps": layer_cross(alive & ts_ok, w, dt_abs, dz_layer).astype(np.int64)}


OUTER_STEP_LIMITS = ((1e-4, 120.0), (1e-5, 600.0), (0.0, 3600.0))


def outer_step_limit(r_pl_max):
    """The largest outer step without a warning: 120 s above 0.1 mm, 600 s above 10 um, else
    3600 s."""
    for r, lim in OUTER_STEP_LIMITS:
        if r_pl_max > r:
            return lim
    return OUTER_STEP_LIMITS[-1][1]


# ---------------------------------------------------------------------------
# Regulated sinking
# ---------------------------------------------------------------------------
def din_target(din, k_n):
    """``s_eq = K_N / (K_N + max(DIN, 0))``: 1 when depleted, towards 0 when replete."""
    return k_n / (k_n + ops.maximum(din, 0.0))


def relax_update(s, s_eq, dt_abs, tau):
    """The exact update of ``ds/dt = (s_eq - s)/tau`` with ``s_eq`` frozen over the step."""
    return s_eq + (s - s_eq) * ops.exp(-dt_abs / tau)


def logistic_update(s, depleted, dt_abs, ts, tau_r, s_floor):
    """Depleted: the exact logistic step ``ds/dt = s(1 - s)/T_s``; replete: ``s`` relaxes to
    ``s_floor`` with ``tau_r``."""
    s_safe = ops.maximum(s, s_floor)
    grow = 1.0 / (1.0 + (1.0 - s_safe) / s_safe * ops.exp(-dt_abs / ts))
    rec = s_floor + (s_safe - s_floor) * ops.exp(-dt_abs / tau_r)
    return ops.select(depleted, grow, rec)


def regulated_w(s, w_min, w_max):
    """The sinking velocity at the index ``s``."""
    return w_min + (w_max - w_min) * s


def regulated_update(s, din, dt_abs, p, law, din_factor=1.0):
    """One step of ``ALIVE`` particles: ``(s, w, ok)``.  Where ``din`` is not finite ``s`` is
    unchanged and ``ok`` false."""
    ok = np.isfinite(din)
    d = ops.select(ok, din, 0.0) * din_factor
    if law == "relax":
        s_new = relax_update(s, din_target(d, p["k_n"]), dt_abs, p["tau"])
    elif law == "logistic":
        s_new = logistic_update(s, d < p["n_dep"], dt_abs, p["tau"], p["tau_r"], p["s_floor"])
    else:
        raise ValueError(law)
    s_out = ops.select(ok, s_new, s)
    return s_out, regulated_w(s_out, p["w_min"], p["w_max"]), ok
