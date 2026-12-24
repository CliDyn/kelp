"""The reference the kernels of the oil module are tested against.

A NumPy transcription, elementwise on arrays or scalars, made from the published formulas and
independent of ``kelp.modules.oil``.  Not a test module (nothing is collected from it).

Conventions: SI units, temperatures in degrees Celsius, ``z`` and vertical speeds positive down.
"""
import numpy as np

from tests import _seawater_reference as sea


def release_quanta(mass_kg, quantum_kg):
    """``(Q0, Q0 * quantum)``: a release mass in whole quanta, rounded half to even, and the mass
    the particle carries from its release."""
    q0 = np.rint(np.asarray(mass_kg, dtype=np.float64) / quantum_kg)
    return q0.astype(np.int64), q0 * quantum_kg


# ---------------------------------------------------------------------------
# Weathering and entrainment rate at the start of a step
# ---------------------------------------------------------------------------
#
# Statuses: 1 ALIVE (a droplet), 6 SURFACED (the slick).  ``ts_ok`` and the other validity flags
# are booleans; a sample that is not usable may hold NaN.

ALIVE, SURFACED = 1, 6
G = sea.G
FINGAS_A, FINGAS_B, FINGAS_T0 = 0.165, 0.045, 15.0
MED_C, MED_R, MED_VMOL, MED_C1, MED_GAMMA = 12.0, 8.2e-5, 2.0e-4, 8.0e-4, 0.78
LI_A, LI_B, LI_C = 4.604e-10, 1.805, -1.023
CB_BW, U0_BW = 0.032, 5.0
DV50_R, DV50_P, DV50_Q = 1.791, 0.460, -0.518
JS_HC, JS_HMAX, JS_TC, JS_TMAX = 0.0016, 0.243, 0.286, 8.134
RE_SWITCH = 50.0
T_SAFE, S_SAFE, T_KELVIN = 10.0, 35.0, 273.15


def water_state(temp, salt, z, ts_convention, temp_offset):
    """``(ts_ok, t, rho_w, nu)``: usable where both are finite and the salinity is not negative;
    elsewhere a water of 10 degC and 35."""
    ok = np.isfinite(temp) & np.isfinite(salt) & (np.where(np.isfinite(salt), salt, -1.0) >= 0.0)
    t_s = np.where(ok, temp - temp_offset, T_SAFE)
    s_s = np.where(ok, salt, S_SAFE)
    _sa, _ct, rho_w, _mu, nu = sea.seawater_state(t_s, s_s, z, ts_convention)
    return ok, t_s, rho_w, nu


def fingas_coeff(pct_d, temp_c):
    """``B = (0.165 %D + 0.045 (T - 15)) / 100`` per ln(minute): Fingas (2004)."""
    return (FINGAS_A * pct_d + FINGAS_B * (temp_c - FINGAS_T0)) / 100.0


def fingas_step(f_evap, b_coef, dt, f_max, surfaced):
    """``F <- min(F + B ln(1 + (dt/60 s) exp(-F/B)), F_max)`` where ``B > 0`` and ``surfaced``:
    ``F = B ln(1 + t/1 min)`` continued from the present F."""
    pos = b_coef > 0.0
    bs = np.where(pos, b_coef, 1.0)
    f_new = np.minimum(f_evap + bs * np.log(1.0 + (dt / 60.0) * np.exp(-f_evap / bs)), f_max)
    return np.where(surfaced & pos, f_new, f_evap)


def medslik_rate(u10, temp_k, p0_bar, h_film):
    """``k`` (s-1) of ``dF/dt = k (1 - F) exp(-12 F)``: De Dominicis et al. (2013) Eqs. B2-B4 with
    an area per volume of ``1/h_film``."""
    km = MED_C1 * np.power(3.6 * np.maximum(u10, 0.0) / 1.0, MED_GAMMA)
    return km / h_film * p0_bar * MED_VMOL / (MED_R * temp_k)


def medslik_step(f_evap, k, dt, f_max, surfaced, n_sub=4):
    """``n_sub`` classical Runge-Kutta steps of ``dy/dt = k max(12 - ln y, 0)``, ``y = exp(12 F)``,
    capped at ``f_max``."""
    h = dt / n_sub
    y0 = np.exp(MED_C * f_evap)
    y = y0
    for _ in range(n_sub):
        k1 = k * np.maximum(MED_C - np.log(y), 0.0)
        k2 = k * np.maximum(MED_C - np.log(y + 0.5 * h * k1), 0.0)
        k3 = k * np.maximum(MED_C - np.log(y + 0.5 * h * k2), 0.0)
        k4 = k * np.maximum(MED_C - np.log(y + h * k3), 0.0)
        y = y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    f = np.minimum(f_evap + (np.log(y) - np.log(y0)) / MED_C, f_max)
    return np.where(surfaced, f, f_evap)


def evaporation_step(scheme, f_evap, status, temp_c, ts_ok, u10, dt, pct_d, f_max, p0_bar, h_film):
    """The evaporated fraction after the step by ``scheme`` (``fingas_log``, ``medslik``,
    ``none``): only in the slick, with a usable water and for MEDSLIK a finite wind."""
    surf = status == SURFACED
    if scheme == "fingas_log":
        b = fingas_coeff(pct_d, np.where(ts_ok, temp_c, FINGAS_T0))
        return fingas_step(f_evap, b, dt, f_max, surf & ts_ok)
    if scheme == "medslik":
        okw = np.isfinite(u10)
        k = medslik_rate(np.where(okw, u10, 0.0), np.where(ts_ok, temp_c, FINGAS_T0) + T_KELVIN,
                         p0_bar, h_film)
        return medslik_step(f_evap, k, dt, f_max, surf & ts_ok & okw)
    return f_evap


def jonswap_hs_tp(u10, fetch):
    """The fetch-limited sea of Carter (1982): ``(Hs, Tp)``, ``(0 m, 1 s)`` without wind."""
    pos = u10 > 0.0
    us = np.where(pos, np.maximum(u10, 1e-3), 1.0)
    x = G * fetch / (us * us)
    hs = np.minimum(JS_HMAX, JS_HC * np.sqrt(x)) * us * us / G
    tp = np.minimum(JS_TMAX, JS_TC * np.cbrt(x)) * us / G
    return np.where(pos, hs, 0.0), np.where(pos, tp, 1.0)


def sea_state_valid(hs, tp):
    """``0 <= Hs <= 100 m`` and a period of at least 0.1 s, both finite."""
    return np.isfinite(hs) & np.isfinite(tp) & (hs >= 0.0) & (hs <= 100.0) & (tp >= 0.1)


def breaking_fraction(u10, tp):
    """``0.032 (U10 - 5)/Tp`` above 5 m/s, else 0 (s-1): Roehrs et al. (2018) Eq. 2."""
    tps = np.where(tp >= 0.1, tp, 1.0)
    return np.where(u10 > U0_BW, CB_BW * (u10 - U0_BW) / tps, 0.0)


def li_numbers(rho_w, rho_o, mu_o, sigma_ow, hs):
    """``(d_o, We, Oh, ok)``: Roehrs et al. (2018) Eqs. 3-5; ``ok`` where the oil is lighter than
    the water."""
    ok = (rho_w > rho_o) & (sigma_ow > 0.0) & (mu_o > 0.0) & (rho_o > 0.0)
    drho = np.where(ok, rho_w - rho_o, 1.0)
    sig = np.where(ok, sigma_ow, 1.0)
    d_o = 4.0 * np.sqrt(sig / (drho * G))
    we = rho_w * G * np.maximum(hs, 0.0) * d_o / sig
    oh = np.where(ok, mu_o, 1.0) / np.sqrt(np.where(ok, rho_o, 1.0) * sig * d_o)
    return d_o, we, oh, ok


def li_entrainment_rate(we, oh, fbw, ok):
    """``4.604e-10 We^1.805 Oh^-1.023 F_bw`` (s-1): Li et al. (2017), Roehrs et al. Eq. 1."""
    return np.where(ok, LI_A * np.power(we, LI_B) * np.power(oh, LI_C) * fbw, 0.0)


def li_dv50(d_o, we, oh):
    """``1.791 d_o (1 + 10 Oh)^0.460 We^-0.518``, ``d_o`` in a calm: Li et al. (2017), Roehrs et
    al. Eq. 12."""
    wes = np.where(we > 0.0, we, 1.0)
    d = d_o * DV50_R * np.power(1.0 + 10.0 * oh, DV50_P) * np.power(wes, DV50_Q)
    return np.where(we > 0.0, d, d_o)


def entrainment_rate(status, ts_ok, rho_w, rho_o, mu_o, sigma_ow, hs, tp, u10):
    """``(Q, d_o, d50)`` of the slick; ``Q = 0`` in a droplet, without a usable water, sea state
    or wind, and for oil that is not lighter than the water."""
    ssv = sea_state_valid(hs, tp)
    fin_u = np.isfinite(u10)
    hss, tps = np.where(ssv, hs, 0.0), np.where(ssv, tp, 1.0)
    us = np.where(fin_u, u10, 0.0)
    d_o, we, oh, ok = li_numbers(rho_w, rho_o, mu_o, sigma_ow, hss)
    fbw = breaking_fraction(us, tps)
    use = (status == SURFACED) & ts_ok & ssv & fin_u & ok
    q = np.where(use, li_entrainment_rate(we, oh, fbw, ok), 0.0)
    return q, d_o, li_dv50(d_o, we, oh)


def _signed(w_abs, delta):
    return np.where(delta < 0.0, -w_abs, w_abs)


def w_rise_tkalich(d, rho_o, rho_w, nu):
    """Stokes' law up to ``Re_S = 50``, ``sqrt((8/3) g |Delta| d)`` above: Tkalich and Chan
    (2002) Eq. 13; positive down."""
    delta = sea.excess_density(rho_o, rho_w)
    w_s = sea.w_stokes(d, delta, nu)
    re_s = d * np.abs(w_s) / nu
    w_n = _signed(np.sqrt(8.0 / 3.0 * G * np.abs(delta) * d), delta)
    return np.where(re_s <= RE_SWITCH, w_s, w_n)


def w_rise_johansen(d, rho_o, rho_w, nu):
    """``(1/w1 + 1/w2)^-1`` with Stokes' law ``w1`` and ``w2 = 1.054 sqrt(d g |Delta|)``: Johansen
    (2000) as printed by Nordam et al. (2019) Eqs. 8a-8b; positive down."""
    delta = sea.excess_density(rho_o, rho_w)
    w1 = np.abs(sea.w_stokes(d, delta, nu))
    w2 = 1.054 * np.sqrt(d * G * np.abs(delta))
    s = w1 + w2
    w = np.where(s > 0.0, w1 * w2 / np.where(s > 0.0, s, 1.0), 0.0)
    return _signed(w, delta)


def evaporated_quanta(q0, f_evap):
    """``E = floor(Q0 F + 1/2)``."""
    return np.floor(q0 * f_evap + 0.5)


def mass_update(q0, f_evap, quantum, m_prev, e_prev, surfaced):
    """``((Q0 - E) q, E q)`` of the slick; every other particle keeps its two masses."""
    e = evaporated_quanta(q0, f_evap)
    return np.where(surfaced, (q0 - e) * quantum, m_prev), np.where(surfaced, e * quantum, e_prev)


def stage2_counts(status, ts_ok, u10, v10, rho_o, rho_w, *, wind_process, entrainment):
    """One step's ``(ts_invalid, wind_invalid, not_lighter)`` of each particle, as booleans."""
    surf = status == SURFACED
    fin_w = np.isfinite(u10) & np.isfinite(v10)
    return ((surf | (status == ALIVE)) & ~ts_ok, surf & ~fin_w & wind_process,
            surf & ts_ok & (rho_o >= rho_w) & entrainment)


# --- the drift of the slick: wind drag and ice ---

#: the ice concentrations where a slick starts to follow the ice and follows it fully
#: (Nordam et al. 2019)
ICE_START, ICE_FULL = 0.3, 0.8


def wind_drag(u10, v10, factor, status, time_dir):
    """``(du, dv, failed)`` of the 10-m wind (NaN where missing): ``time_dir * factor * wind`` for
    the slick (Roehrs et al. 2018, p. 1587), +0.0 elsewhere; ``failed`` where the slick has no
    wind."""
    slick = np.asarray(status) == SURFACED
    known = np.isfinite(u10) & np.isfinite(v10)
    du = np.where(slick & known, (time_dir * factor) * np.where(known, u10, 0.0), 0.0)
    dv = np.where(slick & known, (time_dir * factor) * np.where(known, v10, 0.0), 0.0)
    return du, dv, slick & ~known


def ice_share(conc, u_ice, status):
    """The share of the ice velocity in the velocity of an oil particle: the ramp from
    :data:`ICE_START` to :data:`ICE_FULL` for the slick where the concentration and the ice
    velocity exist (not NaN), +0.0 elsewhere."""
    use = (np.asarray(status) == SURFACED) & np.isfinite(conc) & np.isfinite(u_ice)
    ramp = (np.where(use, conc, 0.0) - ICE_START) / (ICE_FULL - ICE_START)
    return np.where(use, np.clip(ramp, 0.0, 1.0), 0.0)


def slick_velocity(water, wind, factor, ice, share):
    """``(1 - share) * (water + factor * wind) + share * ice``: one component, m/s."""
    return (1.0 - share) * (water + factor * wind) + share * ice


# ---------------------------------------------------------------------------
# Entrainment, the droplet, and the counts of a resolved step
# ---------------------------------------------------------------------------
#
# Statuses besides ALIVE and SURFACED: 2 BEACHED, 3 OUTSIDE.  Reasons: 0 none, 3 the surface.
# The draws are those of KELP's counter: a chain of SplitMix64 steps over (seed, realization,
# particle, global step, code), the code (stream << 16) | module id.

BEACHED, OUTSIDE, SURFACE_HIT = 2, 3, 3
MODULE, STREAM_ENTRAIN, STREAM_DROPLET = 37, 1, 2
BAND = (1.15, 1.85)
D_SMALLEST = 1e-6
ICE_ON_RAMP = 0.3


def _splitmix64(x):
    u = np.uint64
    x = x + u(0x9E3779B97F4A7C15)
    x = (x ^ (x >> u(30))) * u(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> u(27))) * u(0x94D049BB133111EB)
    return x ^ (x >> u(31))


def two_uniforms(seed, real_id, pid, step, stream):
    """The high and the low 32 bits of the hash as uniforms in ``(0, 1)``."""
    h = np.full(np.shape(pid), seed, dtype=np.uint64)
    for key in (real_id, pid, step, (stream << 16) | MODULE):
        h = _splitmix64(h ^ np.asarray(key).astype(np.uint64))
    return tuple(part.astype(np.float64) * 2.0 ** -32 + 2.0 ** -33
                 for part in (h >> np.uint64(32), h & np.uint64(0xFFFFFFFF)))


def normal(seed, real_id, pid, step, stream):
    """The cosine half of Box and Muller."""
    u1, u2 = two_uniforms(seed, real_id, pid, step, stream)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def entrain_probability(q, dt, ice=0.0):
    """``1 - exp(-Q (1 - A) dt)``: Roehrs et al. (2018) Eq. 6, the rate reduced by the ice."""
    return 1.0 - np.exp(-q * np.clip(1.0 - ice, 0.0, 1.0) * dt)


def entrain_draw(seed, real_id, pid, step, p, hs, z_top, z_bot):
    """``(goes, depth)``: ``u1 < p``, and a depth uniform in 1.15 to 1.85 wave heights clipped to
    the column (Delvigne and Sweeney 1988)."""
    u1, u2 = two_uniforms(seed, real_id, pid, step, STREAM_ENTRAIN)
    low = np.clip(BAND[0] * hs, z_top, z_bot)
    high = np.clip(BAND[1] * hs, low, z_bot)
    return u1 < p, low + (high - low) * u2


def droplet_draw(seed, real_id, pid, step, d50, sigma_ln, d_o):
    """A log-normal diameter around ``d50``, between 1 um and ``d_o``."""
    z = normal(seed, real_id, pid, step, STREAM_DROPLET)
    return np.clip(np.exp(np.log(d50) + sigma_ln * z), D_SMALLEST, d_o)


def droplet_after(status0, reason0, status, old, fresh):
    """``oil_d`` after a step: fresh where the slick was entrained, kept in the water, else 0."""
    entered = (status0 == SURFACED) & (reason0 == SURFACE_HIT) & (status == ALIVE)
    return np.where(status == ALIVE, np.where(entered, fresh, old), 0.0)


def step_counts(status0, reason0, status, reason, sea_ok, conc=None, conc_ok=None, masked=None):
    """The increments ``(entrained, surfaced, stranded, sea state, ice)`` per particle.  With ice
    (``conc`` given) a particle that left the domain has no sample at the end of the step, and
    waves missing under ice are not counted."""
    slick = status0 == SURFACED
    entrained = slick & (reason0 == SURFACE_HIT) & (status == ALIVE)
    surfaced = (status0 == ALIVE) & (status == SURFACED) & (reason == SURFACE_HIT)
    stranded = (slick | (status0 == ALIVE)) & (status == BEACHED)
    if conc is None:
        sea, ice = slick & ~sea_ok, np.zeros(np.shape(slick), dtype=bool)
    else:
        inside = slick & (status != OUTSIDE)
        sea = inside & ~sea_ok & ~(conc_ok & (conc > 0.0))
        ice = inside & (~conc_ok | ((conc > ICE_ON_RAMP) & masked))
    return tuple(c.astype(np.int64) for c in (entrained, surfaced, stranded, sea, ice))


# --- the oil of a record: its state in the water and the emulsion ---

EVAP_VISCOSITY, MOONEY_A, MOONEY_B, UPTAKE = 4.0, 2.5, 0.65, 1.6e-6


def mooney_factor(y):
    """``exp(2.5 Y/(1 - 0.65 Y))``: Mooney (1951), De Dominicis et al. (2013) Eq. B14."""
    return np.exp(MOONEY_A * y / (1.0 - MOONEY_B * y))


def oil_state(temp_c, f_evap, y, rho_w, rho_a, rho_b, nu_a, nu_k):
    """``(rho, mu)``: the oil ``rho = a + b T``, ``nu = A exp(k/T)`` (T in K) at the sea
    temperature, its viscosity times ``exp(4 F)`` and Mooney's factor, its density mixed with that
    of the water content."""
    temp_k = temp_c + T_KELVIN
    rho_oil = rho_a + rho_b * temp_k
    mu = rho_oil * nu_a * np.exp(nu_k / temp_k) * np.exp(EVAP_VISCOSITY * f_evap)
    return (1.0 - y) * rho_oil + y * rho_w, mu * mooney_factor(y)


def emulsion_water(y, f_evap, f_bull, y_max, u10, dt, takes_up):
    """``Y_max - (Y_max - Y) exp(-K (U + 1)^2 dt/Y_max)`` where ``takes_up``, from ``F >= F_bull``
    on, for ``Y_max > 0`` and a finite wind; else ``Y``: De Dominicis et al. (2013) Eq. B15."""
    usable = np.isfinite(u10)
    gate = takes_up & usable & (f_evap >= f_bull) & (y_max > 0.0)
    top = np.where(y_max > 0.0, y_max, 1.0)
    rate = UPTAKE * (np.where(usable, u10, 0.0) + 1.0) ** 2
    return np.where(gate, top - (top - y) * np.exp(-rate * dt / top), y)


# ---------------------------------------------------------------------------
# Evaporation by boiling fractions
# ---------------------------------------------------------------------------
#
# ``c`` holds the seven fractions in its last axis, ``tb`` their boiling points (K); everything per
# released kg of oil.

GAS = 8.314462618
RHO_RES, M_RES = 1050.0, 0.8


def cut_density(tb):
    """kg m-3, Riazi (2005) with the Watson factor 11.8."""
    return np.power(1.8 * tb, 1.0 / 3.0) / 11.8 * 1000.0


def cut_molar_mass(tb):
    """kg mol-1, Riazi (2005)."""
    return 1e-3 * np.power(49.677 * (6.98291 - np.log(1070.0 - tb)), 1.5)


def cut_pressure(tb, t_k):
    """Pa: Antoine's equation after Lyman et al. (1982)."""
    c = 0.19 * tb - 18.0
    return 101325.0 * np.exp((4.4036 + np.log(tb)) * (tb - c) ** 2 / (0.97 * tb)
                             * (1.0 / (tb - c) - 1.0 / (t_k - c)))


def cut_rates(tb, t_k, wind, film, length):
    """``a`` of ``dc/dt = -a v c``: Mackay and Matsugu (1973) over ``R T`` and the thickness."""
    k = (0.0048 * np.maximum(wind, 1.0) ** 0.78 * length ** (-1.0 / 9.0) * 1.380277
         * (0.018 / cut_molar_mass(tb)) ** (1.0 / 3.0))
    return k * cut_pressure(tb, t_k) / (film * GAS * t_k)


def cut_volume(c, res, tb):
    """m3 per released kg, of the densities of the fractions."""
    return res / RHO_RES + np.sum(c / cut_density(tb), axis=-1)


def cut_mixture_density(c, res, tb, fresh, line):
    """The record's ``line`` times the density of the mixture over that of the ``fresh`` one."""
    return line * (res + np.sum(c, axis=-1)) / cut_volume(c, res, tb) * cut_volume(fresh, res, tb)


def cut_molar_volume(c, res, tb, fresh, line):
    """m3 mol-1 of the whole oil."""
    moles = res / M_RES + np.sum(c / cut_molar_mass(tb), axis=-1)
    return cut_volume(c, res, tb) / (cut_volume(fresh, res, tb) * line) / moles


def cut_step(c, a, volume, dt):
    """The two exponentials of a step; ``volume(c)`` the molar volume."""
    half = c * np.exp(-a * (0.5 * dt * volume(c))[..., None])
    return c * np.exp(-a * (dt * volume(half))[..., None])


def cut_solution(c, a, volume, seconds, dt=1.0):
    """The ordinary differential equation by the classical Runge-Kutta method in steps of ``dt``."""
    def slope(x):
        return -a * volume(x)[..., None] * x
    for _ in range(int(round(seconds / dt))):
        k1 = slope(c)
        k2 = slope(c + 0.5 * dt * k1)
        k3 = slope(c + 0.5 * dt * k2)
        c = c + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + slope(c + dt * k3))
    return c
