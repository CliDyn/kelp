"""The reference the functions of ``kelp.api.seawater`` are tested against.

A NumPy transcription, elementwise on arrays or scalars, made from the
published formulas and independent of ``kelp.api.seawater``: it carries its
own copy of the TEOS-10 polynomials and writes powers as ``**``.  Not a test
module (nothing is collected from it).

Conventions: ``z`` in metres, positive down; ``w`` positive down (``w > 0``
sinks); SI units; ``Delta = (rho_p - rho_w) / rho_w``.

Sources: Roquet et al. (2015), Ocean Modelling 90 (the 75-term polynomial,
transcribed from GSW-C); Sharqawy et al. (2010) Eqs. 22-23; Cheng (1997)
Eq. 9; Cheng (2009) Eq. 2; Zhiyao et al. (2008) Eq. 11; Dietrich (1982)
Eqs. 5-19; Francalanci et al. (2021) Eqs. 16-21; Maggi (2013) Eqs. 7-13;
Waldschlaeger and Schuettrumpf (2019) Eqs. 7-14; Nordam et al. (2023),
App. B4.

:func:`sweep_rows` gives the inputs of the finiteness checks.
"""
import itertools

import numpy as np


class ops:
    """The NumPy counterparts of the names of ``kelp.api.ops``."""
    select = staticmethod(np.where)
    abs = staticmethod(np.abs)
    sqrt = staticmethod(np.sqrt)
    cbrt = staticmethod(np.cbrt)
    exp = staticmethod(np.exp)
    log10 = staticmethod(np.log10)
    pow = staticmethod(np.power)
    tanh = staticmethod(np.tanh)
    minimum = staticmethod(np.minimum)
    maximum = staticmethod(np.maximum)
    clip = staticmethod(np.clip)


G = 9.81                    # m s-2

# ---------------------------------------------------------------------------
# Equation of state
# ---------------------------------------------------------------------------

# TEOS-10 constants (GSW_TEOS10_CONSTANTS).
SSO = 35.16504                       # Standard Ocean Reference Salinity, g/kg
UPS = SSO / 35.0                     # practical to reference salinity, g/kg
SFAC = 0.0248826675584615            # 1 / (40 * UPS)
OFFSET = 5.971840214030754e-1        # deltaS * SFAC with deltaS = 24
CP0 = 3991.86795711963               # J/(kg K)

# Coefficients of the 75-term specific volume polynomial (GSW_SPECVOL_COEFFICIENTS).
V000 = 1.0769995862e-3
V001 = -6.0799143809e-5
V002 = 9.9856169219e-6
V003 = -1.1309361437e-6
V004 = 1.0531153080e-7
V005 = -1.2647261286e-8
V006 = 1.9613503930e-9
V010 = -3.1038981976e-4
V011 = 2.4262468747e-5
V012 = -5.8484432984e-7
V013 = 3.6310188515e-7
V014 = -1.1147125423e-7
V020 = 6.6928067038e-4
V021 = -3.4792460974e-5
V022 = -4.8122251597e-6
V023 = 1.6746303780e-8
V030 = -8.5047933937e-4
V031 = 3.7470777305e-5
V032 = 4.9263106998e-6
V040 = 5.8086069943e-4
V041 = -1.7322218612e-5
V042 = -1.7811974727e-6
V050 = -2.1092370507e-4
V051 = 3.0927427253e-6
V060 = 3.1932457305e-5
V100 = -1.5649734675e-5
V101 = 1.8505765429e-5
V102 = -1.1736386731e-6
V103 = -3.6527006553e-7
V104 = 3.1454099902e-7
V110 = 3.5009599764e-5
V111 = -9.5677088156e-6
V112 = -5.5699154557e-6
V113 = -2.7295696237e-7
V120 = -4.3592678561e-5
V121 = 1.1100834765e-5
V122 = 5.4620748834e-6
V130 = 3.4532461828e-5
V131 = -9.8447117844e-6
V132 = -1.3544185627e-6
V140 = -1.1959409788e-5
V141 = 2.5909225260e-6
V150 = 1.3864594581e-6
V200 = 2.7762106484e-5
V201 = -1.1716606853e-5
V202 = 2.1305028740e-6
V203 = 2.8695905159e-7
V210 = -3.7435842344e-5
V211 = -2.3678308361e-7
V212 = 3.9137387080e-7
V220 = 3.5907822760e-5
V221 = 2.9283346295e-6
V222 = -6.5731104067e-7
V230 = -1.8698584187e-5
V231 = -4.8826139200e-7
V240 = 3.8595339244e-6
V300 = -1.6521159259e-5
V301 = 7.9279656173e-6
V302 = -4.6132540037e-7
V310 = 2.4141479483e-5
V311 = -3.4558773655e-6
V312 = 7.7618888092e-9
V320 = -1.4353633048e-5
V321 = 3.1655306078e-7
V330 = 2.2863324556e-6
V400 = 6.9111322702e-6
V401 = -3.4102187482e-6
V402 = -6.3352916514e-8
V410 = -8.7595873154e-6
V411 = 1.2956717783e-6
V420 = 4.3703680598e-6
V500 = -8.0539615540e-7
V501 = 5.0736766814e-7
V510 = -3.3052758900e-7
V600 = 2.0543094268e-7


def _pot_enthalpy(x2, x, y):
    """Potential enthalpy polynomial of ``gsw_ct_from_pt`` (times ``CP0``).

    ``x2 = SFAC * SA``, ``x = sqrt(x2)``, ``y = pt * 0.025``.  Arithmetic only,
    so it serves NumPy arrays and scalars alike.
    """
    return (61.01362420681071 + y*(168776.46138048015 + y*(-2735.2785605119625 + y*(2574.2164453821433
        + y*(-1536.6644434977543 + y*(545.7340497931629 + (-50.91091728474331 - 18.30489878927802*y)*y)))))
        + x2*(268.5520265845071 + y*(-12019.028203559312 + y*(3734.858026725145 + y*(-2046.7671145057618
        + y*(465.28655623826234 + (-0.6370820302376359 - 10.650848542359153*y)*y))))
        + x*(937.2099110620707 + y*(588.1802812170108 + y*(248.39476522971285 + (-3.871557904936333
        - 2.6268019854268356*y)*y)) + x*(-1687.914374187449 + x*(246.9598888781377 + x*(123.59576582457964
        - 48.5891069025409*x)) + y*(936.3206544460336 + y*(-942.7827304544439 + y*(369.4389437509002
        + (-33.83664947895248 - 9.987880382780322*y)*y)))))))


def _specvol_poly(xs, ys, z):
    """Specific volume polynomial of ``gsw_specvol`` (m3 kg-1).

    ``xs = sqrt(SFAC * SA + OFFSET)``, ``ys = CT * 0.025``, ``z = p * 1e-4``.
    Arithmetic only, as :func:`_pot_enthalpy`.
    """
    return (V000 + xs*(V010 + xs*(V020 + xs*(V030 + xs*(V040 + xs*(V050 + V060*xs))))) + ys*(V100 + xs*(V110
        + xs*(V120 + xs*(V130 + xs*(V140 + V150*xs)))) + ys*(V200 + xs*(V210 + xs*(V220 + xs*(V230 + V240*xs)))
        + ys*(V300 + xs*(V310 + xs*(V320 + V330*xs)) + ys*(V400 + xs*(V410 + V420*xs) + ys*(V500 + V510*xs
        + V600*ys))))) + z*(V001 + xs*(V011 + xs*(V021 + xs*(V031 + xs*(V041 + V051*xs)))) + ys*(V101 + xs*(V111
        + xs*(V121 + xs*(V131 + V141*xs))) + ys*(V201 + xs*(V211 + xs*(V221 + V231*xs)) + ys*(V301 + xs*(V311
        + V321*xs) + ys*(V401 + V411*xs + V501*ys)))) + z*(V002 + xs*(V012 + xs*(V022 + xs*(V032 + V042*xs)))
        + ys*(V102 + xs*(V112 + xs*(V122 + V132*xs)) + ys*(V202 + xs*(V212 + V222*xs) + ys*(V302 + V312*xs
        + V402*ys))) + z*(V003 + xs*(V013 + V023*xs) + ys*(V103 + V113*xs + V203*ys) + z*(V004 + V014*xs
        + V104*ys + z*(V005 + V006*z))))))


def _ct_from_pt(sa, pt):
    """Conservative Temperature (degC) from Absolute Salinity (g/kg) and
    potential temperature (degC, 0 dbar), ``gsw_ct_from_pt``; NumPy arrays or
    scalars, ``sa >= 0``."""
    x2 = SFAC * sa
    x = ops.sqrt(x2)
    y = pt * 0.025
    return _pot_enthalpy(x2, x, y) / CP0


# ---------------------------------------------------------------------------
# Seawater state
# ---------------------------------------------------------------------------


def absolute_salinity(salt, ts_convention):
    """SA (g/kg): Reference Salinity ``SP * 35.16504 / 35`` for practical salinity."""
    if ts_convention == "eos80":
        return salt * UPS
    if ts_convention == "teos10":
        return salt * 1.0
    raise ValueError("data.ts_convention must be eos80 | teos10")


def conservative_temperature(temp, sa, ts_convention):
    """CT (degC) from the model temperature (degC)."""
    if ts_convention == "eos80":
        return _ct_from_pt(ops.maximum(sa, 0.0), temp)
    if ts_convention == "teos10":
        return temp * 1.0
    raise ValueError("data.ts_convention must be eos80 | teos10")


def rho_insitu(sa, ct, z):
    """In-situ density (kg m-3) with ``p [dbar] = z [m]`` (Roquet et al. 2015, Sect. 2)."""
    xs = ops.sqrt(SFAC * sa + OFFSET)
    return 1.0 / _specvol_poly(xs, ct * 0.025, z * 1e-4)


def mu_water(t):
    """Pure-water dynamic viscosity (kg m-1 s-1), Sharqawy et al. (2010) Eq. 23."""
    u = t + 64.993
    return 4.2844e-5 + 1.0 / (0.157 * u * u - 91.296)


def mu_seawater(t, s_kgkg):
    """Seawater dynamic viscosity (kg m-1 s-1), Sharqawy et al. (2010) Eq. 22;
    t in degC, S in kg/kg."""
    A = 1.541 + 1.998e-2 * t - 9.52e-5 * t * t
    B = 7.974 - 7.561e-2 * t + 4.724e-4 * t * t
    return mu_water(t) * (1.0 + A * s_kgkg + B * s_kgkg * s_kgkg)


THETA_FROM_CT_ITERS = 2         # fixed-point steps; error <= 4.4e-3 K


def potential_temperature(temp, sa, ts_convention):
    """theta (degC) for the viscosity; from CT by fixed-point steps
    ``theta - (CT(SA, theta) - CT)`` that start at ``theta = CT``."""
    if ts_convention == "eos80":
        return temp * 1.0
    if ts_convention == "teos10":
        sa0 = ops.maximum(sa, 0.0)
        th = temp * 1.0
        for _ in range(THETA_FROM_CT_ITERS):
            th = th - (_ct_from_pt(sa0, th) - temp)
        return th
    raise ValueError("data.ts_convention must be eos80 | teos10")


def seawater_state(temp, salt, z, ts_convention):
    """``(sa, ct, rho_w, mu, nu)`` from the model's temperature (degC) and salinity."""
    sa = absolute_salinity(salt, ts_convention)
    ct = conservative_temperature(temp, sa, ts_convention)
    theta = potential_temperature(temp, sa, ts_convention)
    rho_w = rho_insitu(sa, ct, z)
    mu = mu_seawater(theta, ops.maximum(sa, 0.0) * 1e-3)
    return sa, ct, rho_w, mu, mu / rho_w


def excess_density(rho_p, rho_w):
    """Delta = (rho_p - rho_w)/rho_w; its sign gives the sign of w."""
    return (rho_p - rho_w) / rho_w


def _signed(w_abs, delta):
    return ops.select(delta < 0.0, -w_abs, w_abs)


def _dstar(d, delta, nu):
    """d* = d (|Delta| g / nu^2)^(1/3); D* = d*^3."""
    return d * ops.cbrt(ops.abs(delta) * G / (nu * nu))


def _stokes_scale(d, delta, nu):
    """|Delta| g d^2 / nu (m s-1); every explicit law is this times a factor."""
    return ops.abs(delta) * G * d * d / nu


# ---------------------------------------------------------------------------
# Settling / rise velocity laws, w (m s-1, positive down)
# ---------------------------------------------------------------------------
def w_stokes(d, delta, nu):
    """Stokes: w = Delta g d^2 / (18 nu); valid for Re <= 1 (Cheng 1997)."""
    return delta * G * d * d / (18.0 * nu)


def w_cheng1997(d, delta, nu):
    """Cheng (1997) Eq. 9, natural sand grains: Re = (sqrt(25 + 1.2 d*^2) - 5)^1.5,
    rewritten without cancellation: w = (|Delta| g d^2/nu) (1.2/(sqrt(25+1.2 d*^2)+5))^1.5."""
    ds = _dstar(d, delta, nu)
    fac = ops.pow(1.2 / (ops.sqrt(25.0 + 1.2 * ds * ds) + 5.0), 1.5)
    return _signed(_stokes_scale(d, delta, nu) * fac, delta)


def w_cheng2009(d, delta, nu):
    """Cheng (2009) Eq. 2, smooth spheres, explicit in d*:
    C_D = 432/d*^3 (1 + 0.022 d*^3)^0.54 + 0.47 (1 - exp(-0.15 d*^0.45)),
    w* = sqrt(4 d* / (3 C_D)), rewritten as w = (|Delta| g d^2/nu) sqrt(4/(3 Q)),
    Q = C_D d*^3."""
    ds = _dstar(d, delta, nu)
    d3 = ds * ds * ds
    Q = 432.0 * ops.pow(1.0 + 0.022 * d3, 0.54) + 0.47 * d3 * (1.0 - ops.exp(-0.15 * ops.pow(ds, 0.45)))
    return _signed(_stokes_scale(d, delta, nu) * ops.sqrt(4.0 / (3.0 * Q)), delta)


def w_zhiyao2008(d, delta, nu):
    """Zhiyao et al. (2008) Eq. 11, natural sediment:
    w = (nu/d) d*^3 (38.1 + 0.93 d*^(12/7))^(-7/8) = (|Delta| g d^2/nu)(38.1 + 0.93 d*^(12/7))^(-7/8)."""
    ds = _dstar(d, delta, nu)
    fac = ops.pow(38.1 + 0.93 * ops.pow(ds, 12.0 / 7.0), -7.0 / 8.0)
    return _signed(_stokes_scale(d, delta, nu) * fac, delta)


DIETRICH_DSTAR_MIN = 0.05       # Eq. 9 not below (Eq. 8 instead); p. 1618
DIETRICH_LMIN = -1.3010299956639813   # log10(0.05)
DIETRICH_LMAX = 9.698970004336019     # log10(5e9)


def w_dietrich1982(d, delta, nu, csf, powers):
    """Dietrich (1982): W* = R3 10^(R1 + R2) (Eq. 19), W* = w^3/(|Delta| g nu),
    D* = |Delta| g d^3/nu^2 (Eqs. 5-6), d the nominal diameter.
    R1: Eq. 9, or Eq. 8 (W* = D*^2/5832) for D* < 0.05.  R2: Eq. 16 (CSF > 0.2).
    R3: Eq. 18 (Powers roundness P).  R2 and R3 at max(D*, 0.05)."""
    Dst = ops.abs(delta) * G * d * d * d / (nu * nu)
    l9 = ops.clip(ops.log10(ops.maximum(Dst, DIETRICH_DSTAR_MIN)), DIETRICH_LMIN, DIETRICH_LMAX)
    R1_9 = (-3.76715 + 1.92944 * l9 - 0.09815 * l9 ** 2 - 0.00575 * l9 ** 3 + 0.00056 * l9 ** 4)
    W8 = Dst * Dst / 5832.0
    R2 = (ops.log10(1.0 - (1.0 - csf) / 0.85)
          - ops.pow(1.0 - csf, 2.3) * ops.tanh(l9 - 4.6)
          + 0.3 * (0.5 - csf) * (1.0 - csf) ** 2 * (l9 - 4.6))
    R3 = ops.pow(0.65 - (csf / 2.83) * ops.tanh(l9 - 4.6), 1.0 + (3.5 - powers) / 2.5)
    W_sphere = ops.select(Dst < DIETRICH_DSTAR_MIN, W8, ops.pow(10.0, R1_9))
    Wst = R3 * W_sphere * ops.pow(10.0, R2)
    return _signed(ops.cbrt(Wst * ops.abs(delta) * G * nu), delta)


def francalanci_shape(a, b, c):
    """Francalanci et al. (2021): csf = c/sqrt(ab) (p. 2); Dg = a csf^0.34 (b/a)^0.5
    (Eq. 19); E = c ((a^2+b^2+c^2)/3)^(-1/2), Janke's shape factor (Eq. 17 prints
    a for c; Dietrich 1982, p. 1620, defines it with c); C1 = 18 E^-0.38 (Eq. 16);
    C2 = 0.3708 csf^-0.1602 (Eq. 20); n = 0.4942 csf^-0.059 (Eq. 21).  a >= b >= c."""
    csf = c / ops.sqrt(a * b)
    Dg = a * ops.pow(csf, 0.34) * ops.sqrt(b / a)
    E = c / ops.sqrt((a * a + b * b + c * c) / 3.0)
    C1 = 18.0 * ops.pow(E, -0.38)
    C2 = 0.3708 * ops.pow(csf, -0.1602)
    n = 0.4942 * ops.pow(csf, -0.059)
    return csf, Dg, C1, C2, n


def w_francalanci2021(a, b, c, delta, nu):
    """Francalanci et al. (2021) Eq. 18: W* = D*^2/(C1 + (0.75 C2 D*^3)^n),
    W* = w/(g|R| nu)^(1/3), D* = Dg (g|R|/nu^2)^(1/3), rewritten as
    w = (|R| g Dg^2/nu) / (C1 + (0.75 C2 D*^3)^n).  R = Delta."""
    csf, Dg, C1, C2, n = francalanci_shape(a, b, c)
    ds = _dstar(Dg, delta, nu)
    den = C1 + ops.pow(0.75 * C2 * ds * ds * ds, n)
    return _signed(_stokes_scale(Dg, delta, nu) / den, delta)


MAGGI_ALPHA = 9.0 / 8.0         # Eq. 9
MAGGI_BETA = 7.0 / 8.0          # Eq. 9
PI = 3.141592653589793
SQRT_PI = 1.7724538509055159    # sqrt(pi)


def maggi_fractal_dimension(L, Lp, delta_f, gamma_f):
    """d = delta_f (L/Lp)^gamma_f (Maggi 2013, Eq. 7)."""
    return delta_f * ops.pow(L / Lp, gamma_f)


def w_maggi2013(L, Lp, delta_f, gamma_f, delta, nu):
    """Maggi (2013) Eq. 11 with the sphere-equivalent shape functions Eq. 13:
    ell = L/Lp, d = delta_f ell^gamma_f (Eq. 7), dp = alpha/d^2 + beta (Eq. 9),
    H = (3/9) sqrt(pi) (L^2 pi/4)^(dp/2), K = (pi/6) L, Z^2 = (pi^2/36) L^2 ell^(d-3).
    Eq. 11 divided by rho_f and rewritten without cancellation.  Delta is the
    excess density of the primary particles; L, Lp in m."""
    ell = L / Lp
    dfr = delta_f * ops.pow(ell, gamma_f)
    dp = MAGGI_ALPHA / (dfr * dfr) + MAGGI_BETA
    H = (3.0 / 9.0) * SQRT_PI * ops.pow(L * L * PI / 4.0, dp / 2.0)
    K = (PI / 6.0) * L
    Z2 = (PI ** 2 / 36.0) * L * L * ops.pow(ell, dfr - 3.0)
    root = ops.sqrt(324.0 * nu * nu * H * H + 6.0 * G * L ** 3 * ops.abs(delta) * Z2)
    num = 2.0 * G * L * L * delta * Z2
    den = K * (18.0 * nu * H + root)
    zero = den == 0.0
    return ops.select(zero, 0.0, num / ops.select(zero, 1.0, den))


# Waldschlaeger & Schuettrumpf (2019), implicit in Re.  With x = sqrt(Re) and
# K = C_D Re^2 = (4/3) d*^3, every law is a x^2 + b x^3 + c x^4 = K
# (Eqs. 11-14), except the non-fibre sinking law Eq. 10, which is explicit.
WALD_NEWTON_ITERS = 6


def _wald_coeffs(csf, powers, fibre, sinking):
    """Polynomial coefficients (a, b, c) of a x^2 + b x^3 + c x^4 = K.  P is
    not used for fibres (Waldschlaeger p. 1963), so a fibre's P is replaced by
    6 before the division: the unused branch stays finite for any P."""
    p_safe = ops.select(fibre, 6.0, powers)
    f = ops.pow(6.0 / p_safe, 1.0 - csf)
    a_nf = 20.0 * f                                  # Eq. 12 (rising, non-fibre)
    b_nf = 10.0 * f
    c_nf = ops.sqrt(1.195 - csf) * f
    b_fb = ops.select(sinking, 4.7, 10.0)            # Eq. 11 (sinking) / Eq. 13 (rising) fibre
    c_fb = ops.sqrt(csf)
    a = ops.select(fibre, 0.0, a_nf)
    b = ops.select(fibre, b_fb, b_nf)
    c = ops.select(fibre, c_fb, c_nf)
    return a, b, c


def wald_initial_guess(a, b, c, K):
    """Smallest single-term root: an upper bound on the root, within sqrt(3)."""
    a_pos = a > 0.0
    xa = ops.select(a_pos, ops.sqrt(K / ops.select(a_pos, a, 1.0)), 1e300)
    xb = ops.cbrt(K / b)
    xc = ops.sqrt(ops.sqrt(K / c))
    return ops.minimum(xa, ops.minimum(xb, xc))


def wald_newton(a, b, c, K, n_iter):
    """Fixed-count Newton for g(x) = a x^2 + b x^3 + c x^4 - K from above.
    g is increasing and convex for x > 0, so the iterates decrease monotonically
    to the root.  Returns x = sqrt(Re)."""
    x = wald_initial_guess(a, b, c, K)
    for _ in range(n_iter):
        g = ((c * x + b) * x + a) * x * x - K
        gp = ((4.0 * c * x + 3.0 * b) * x + 2.0 * a) * x
        ok = gp > 0.0
        x = x - ops.select(ok, g / ops.select(ok, gp, 1.0), 0.0)
    return x


def w_waldschlager2019(d_equi, c_axis, delta, nu, csf, powers, is_fibre,
                       variant="symmetric", n_iter=WALD_NEWTON_ITERS):
    """Eq. 14 with C_D from Eqs. 10-13.  d = d_equi = cbrt(abc) (Eq. 7) for
    non-fibres, d = c (Eq. 8) for fibres.  variant "symmetric": the rising laws
    (Eqs. 12, 13) in both directions (Nordam et al. 2023, App. B4);
    "original": Eqs. 10/11 for sinking and 12/13 for rising particles."""
    fibre = is_fibre > 0
    d = ops.select(fibre, c_axis, d_equi)
    ds = _dstar(d, delta, nu)
    K = (4.0 / 3.0) * ds * ds * ds
    if variant == "symmetric":
        a, b, c = _wald_coeffs(csf, powers, fibre, False)
        x = wald_newton(a, b, c, K, n_iter)
        Re = x * x
    elif variant == "original":
        sinking = delta > 0.0
        a, b, c = _wald_coeffs(csf, powers, fibre, sinking)
        x = wald_newton(a, b, c, K, n_iter)
        Re_eq10 = ops.pow(K * csf / 3.0, 0.6)        # Eq. 10: C_D = 3/(CSF Re^(1/3))
        Re = ops.select(sinking & (is_fibre <= 0), Re_eq10, x * x)
    else:
        raise ValueError(variant)
    return _signed(nu * Re / d, delta)


LAWS = ("stokes", "cheng1997", "cheng2009", "zhiyao2008", "dietrich1982",
        "francalanci2021", "maggi2013", "waldschlager2019_symmetric",
        "waldschlager2019_original")


def w_sink(law, p, delta, nu):
    """Dispatch on the static law name.  p: dict of particle properties
    (axes a >= b >= c in m, powers, is_fibre, Lp, delta_f, gamma_f)."""
    a, b, c = p["a"], p["b"], p["c"]
    d_equi = ops.cbrt(a * b * c)                     # Waldschlaeger Eq. 7
    csf = c / ops.sqrt(a * b)                        # Corey shape factor
    if law == "stokes":
        return w_stokes(d_equi, delta, nu)
    if law == "cheng1997":
        return w_cheng1997(d_equi, delta, nu)
    if law == "cheng2009":
        return w_cheng2009(d_equi, delta, nu)
    if law == "zhiyao2008":
        return w_zhiyao2008(d_equi, delta, nu)
    if law == "dietrich1982":
        return w_dietrich1982(d_equi, delta, nu, csf, p["powers"])
    if law == "francalanci2021":
        return w_francalanci2021(a, b, c, delta, nu)
    if law == "maggi2013":
        return w_maggi2013(d_equi, p["Lp"], p["delta_f"], p["gamma_f"], delta, nu)
    if law == "waldschlager2019_symmetric":
        return w_waldschlager2019(d_equi, c, delta, nu, csf, p["powers"], p["is_fibre"], "symmetric")
    if law == "waldschlager2019_original":
        return w_waldschlager2019(d_equi, c, delta, nu, csf, p["powers"], p["is_fibre"], "original")
    raise ValueError(law)


# ---------------------------------------------------------------------------
# The inputs of the finiteness checks
# ---------------------------------------------------------------------------

#: relative excess densities on both sides of neutral, near it and at it
SWEEP_DELTAS = (-0.5, -1e-9, 0.0, 1e-9, 1e-3, 1.7)
SWEEP_SIZES = (1e-7, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2)


def sweep_rows():
    """``{function name of kelp.api.seawater: rows of Python floats}``: water of -2.5 to 40 degC,
    0 to 42 g/kg and 0 to 6000 m in both conventions; spheres, flat fragments and fibres of
    0.1 um to 5 cm with ``SWEEP_DELTAS`` (Dietrich only where ``csf > 0.2``); a fibre with the
    roundness 0 and an aggregate whose fractal dimension is below 1."""
    waters = [(t, s, z) for t in (-2.5, 0.0, 10.0, 40.0) for s in (0.0, 5.0, 35.0, 42.0)
              for z in (0.0, 100.0, 6000.0)]
    rng = np.random.default_rng(3)
    waters += [tuple(map(float, r)) for r in zip(rng.uniform(-2.5, 40.0, 150),
                                                 rng.uniform(0.0, 42.0, 150),
                                                 rng.uniform(0.0, 6000.0, 150))]
    rows = {
        "pot_enthalpy": [(SFAC * s, float(np.sqrt(SFAC * s)), t * 0.025) for t, s, _ in waters],
        "specvol_poly": [(float(np.sqrt(SFAC * s + OFFSET)), t * 0.025, z * 1e-4)
                         for t, s, z in waters],
        "ct_from_pt": [(s, t) for t, s, _ in waters],
        "theta_from_ct": [(s, t) for t, s, _ in waters],
        "mu_water": [(t,) for t, _, _ in waters],
        "mu_seawater": [(t, s * 1e-3) for t, s, _ in waters],
        "state": [(t, s, z, teos) for t, s, z in waters for teos in (0.0, 1.0)],
        "ts_valid": [(10.0, 1.0, 35.0, 1.0), (10.0, 1.0, 0.0, 1.0), (0.0, 0.0, 35.0, 1.0),
                     (10.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), (10.0, 1.0, -1.0, 1.0)],
        "excess_density": [(rho_p, rho_w) for rho_p in (20.0, 900.0, 1025.0, 2650.0)
                           for rho_w in (990.0, 1025.0, 1060.0)],
    }
    nus = [float(seawater_state(t, s, z, "eos80")[4])
           for t, s, z in ((-2.5, 42.0, 0.0), (10.0, 35.0, 100.0), (40.0, 0.0, 6000.0))]
    laws = {name: [] for name in ("w_stokes", "w_cheng1997", "w_cheng2009", "w_zhiyao2008",
                                  "w_dietrich1982", "w_francalanci2021", "w_maggi2013",
                                  "w_waldschlager2019_symmetric", "w_waldschlager2019_original")}
    shapes = []
    for size in SWEEP_SIZES:
        for a, b, c, powers, fibre in ((size, size, size, 6.0, 0.0),
                                       (size, 0.7 * size, 0.25 * size, 3.5, 0.0),
                                       (size, 0.3 * size, 0.3 * size, 0.0, 1.0)):
            shapes.append((a, b, c))
            d = float(np.cbrt(a * b * c))
            shape = float(c / np.sqrt(a * b))
            for delta, nu in itertools.product(SWEEP_DELTAS, nus):
                for law in ("w_stokes", "w_cheng1997", "w_cheng2009", "w_zhiyao2008"):
                    laws[law].append((d, delta, nu))
                if shape > 0.2:
                    laws["w_dietrich1982"].append((d, delta, nu, shape, powers))
                laws["w_francalanci2021"].append((a, b, c, delta, nu))
                laws["w_maggi2013"].append((d, min(1e-6, d), 2.4, -0.01, delta, nu))
                for law in ("w_waldschlager2019_symmetric", "w_waldschlager2019_original"):
                    laws[law].append((d, c, delta, nu, shape, powers, fibre))
    laws["w_maggi2013"] += [(1e-3, 1e-8, 1.0, -0.2, delta, 1e-6) for delta in SWEEP_DELTAS]
    rows["d_equi"] = rows["csf"] = shapes
    rows.update(laws)
    return rows
