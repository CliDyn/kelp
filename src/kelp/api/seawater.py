"""Seawater for module kernels: density, viscosity and published settling laws.

A physics module calls these functions from its kernels as
``seawater.<name>(...)``, beside ``ops``::

    from kelp.api import ops, seawater

    def settle(d, rho_p, t, s, z, teos10):
        rho_w, nu = seawater.state(t, s, z, teos10)
        return seawater.w_cheng2009(d, seawater.excess_density(rho_p, rho_w), nu)

A kernel may call the names of :data:`KERNEL_NAMES` and load those of
:data:`KERNEL_CONSTANTS`; the temperature units (:data:`TEMP_KELVIN`,
:data:`TEMP_CELSIUS`, :func:`temp_offset`) and :func:`check_salinity` are for a
module's host code (its ``preflight``).  The functions follow the rules of module kernels: scalars,
arithmetic and ``ops`` only, both branches of every ``ops.select`` finite.

Units are SI.  Temperatures are in degrees Celsius, salinities in g/kg
(practical salinity as its number), depths and velocities positive down
(``w > 0`` sinks), ``delta = (rho_p - rho_w) / rho_w`` the relative excess
density of the particle.

**Density.** ``1 / v(SA, CT, p)`` with the 75-term polynomial for specific
volume of Roquet et al. (2015) and ``p [dbar] = z [m]``, the convention of a
Boussinesq ocean model.  The two polynomials, their constants and the
coefficients ``V000`` ... ``V600`` are transcribed from the Gibbs SeaWater
(GSW) Oceanographic Toolbox in C, GSW-C 3.05.0-3
(https://github.com/TEOS-10/GSW-C, functions ``gsw_ct_from_pt`` and
``gsw_specvol``, coefficients ``GSW_SPECVOL_COEFFICIENTS``; BSD 3-clause
licence; http://www.teos-10.org), operation for operation in the toolbox's
evaluation order: no fused multiply-add, no reassociation, no powers.
``kelp.statistics.eos`` evaluates ``sigma2`` from the same two functions, so
their text decides the bits of both.  The polynomial is evaluated outside the
oceanographic funnel it was fitted in without a warning.

**Viscosity.** Sharqawy et al. (2010), Eqs. 22 and 23, at the potential
temperature; fitted for 0-180 degC and extrapolated below 0 degC.

**Settling and rise velocities.** Nine laws, ``w_<law>``, each of the
magnitude of ``delta`` with the sign of ``delta`` put on the result.  The
explicit laws are written as ``|delta| g d^2 / nu`` times a function of
``d* = d (|delta| g / nu^2)^(1/3)``, exact algebra of the printed forms that
divides by neither ``d*`` nor the Reynolds number.  Release checks
(``CSF > 0.2`` for Dietrich, a fractal dimension in ``[1, 3]`` for Maggi)
belong to the calling module.

References
----------
- Cheng (1997), J. Hydraul. Eng. 123(2), 149-152, doi 10.1061/(ASCE)0733-9429(1997)123:2(149).
- Cheng (2009), Powder Technol. 189, 395-398, doi 10.1016/j.powtec.2008.07.006.
- Dietrich (1982), Water Resour. Res. 18(6), 1615-1626, doi 10.1029/WR018i006p01615.
- Francalanci, Paris and Solari (2021), Environ. Pollut. 290, 118068,
  doi 10.1016/j.envpol.2021.118068.
- Maggi (2013), J. Geophys. Res. Oceans 118, 2118-2132, doi 10.1002/jgrc.20086.
- Nordam, Kristiansen, Nepstad, van Sebille and Booth (2023), Geosci. Model Dev. 16,
  5339-5363, doi 10.5194/gmd-16-5339-2023.
- Roquet, Madec, McDougall and Barker (2015), Ocean Modelling 90, 29-43,
  doi 10.1016/j.ocemod.2015.04.002.
- Sharqawy, Lienhard and Zubair (2010), Desalin. Water Treat. 16, 354-380,
  doi 10.5004/dwt.2010.1079.
- Waldschlaeger and Schuettrumpf (2019), Environ. Sci. Technol. 53, 1958-1966,
  doi 10.1021/acs.est.8b06794.
- Zhiyao, Tingting, Fumin and Ruijie (2008), Water Sci. Eng. 1(1), 37-43,
  doi 10.1016/S1674-2370(15)30017-X.

The module imports ``kelp.api.ops`` only.
"""
from __future__ import annotations

from kelp.api import ops

__all__ = [
    "KERNEL_CONSTANTS", "KERNEL_FUNCTIONS", "KERNEL_NAMES", "TEMP_CELSIUS", "TEMP_KELVIN",
    "temp_offset", "check_salinity", "G", "T_SAFE", "S_SAFE",
    "pot_enthalpy", "specvol_poly", "ct_from_pt", "theta_from_ct", "mu_water", "mu_seawater",
    "state", "ts_valid", "excess_density", "d_equi", "csf",
    "w_stokes", "w_cheng1997", "w_cheng2009", "w_zhiyao2008", "w_dietrich1982",
    "w_francalanci2021", "w_maggi2013", "w_waldschlager2019_symmetric",
    "w_waldschlager2019_original",
]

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

G = 9.81                             # m s-2, in every law
T_SAFE = 10.0                        # water that stands in for an invalid sample, degC ...
S_SAFE = 35.0                        # ... and its salinity (the caller discards the result)

THETA_FROM_CT_ITERS = 2              # fixed-point steps of theta_from_ct (error <= 4.4e-3 K)
WALD_NEWTON_ITERS = 6                # Newton steps of the implicit laws (round-off after 5)

DIETRICH_DSTAR_MIN = 0.05            # Dietrich (1982) Eq. 8 below, Eq. 9 from here on, p. 1618
DIETRICH_LMIN = -1.3010299956639813  # log10(0.05)
DIETRICH_LMAX = 9.698970004336019    # log10(5e9), the upper end of Eq. 9, p. 1618

MAGGI_ALPHA = 9.0 / 8.0              # Maggi (2013) Eq. 9
MAGGI_BETA = 7.0 / 8.0
PI = 3.141592653589793
PI2 = PI ** 2
SQRT_PI = 1.7724538509055159         # sqrt(pi)

#: the ``units`` spellings of a temperature in kelvin (minus 273.15 gives degrees Celsius) ...
TEMP_KELVIN = ("K", "kelvin", "Kelvin")
#: ... and in degrees Celsius: the table of the statistics' derived densities
TEMP_CELSIUS = ("degC", "deg_C", "degree_C", "degrees_C", "degree_Celsius", "degrees_Celsius", "celsius",
                "Celsius", "C", "grad C", "°C")


def temp_offset(units) -> float:
    """The number to subtract from a temperature of the unit ``units`` to get degrees Celsius.

    Host code: a module calls it in its ``preflight`` and hands the result to
    its kernels as a constant.

    Parameters
    ----------
    units : str or None
        The ``units`` attribute of the temperature variable.

    Returns
    -------
    float
        273.15 for a spelling of :data:`TEMP_KELVIN`, 0.0 for one of
        :data:`TEMP_CELSIUS`.

    Raises
    ------
    ValueError
        Any other value, ``None`` included: the unit is never guessed.
    """
    if units in TEMP_KELVIN:
        return 273.15
    if units in TEMP_CELSIUS:
        return 0.0
    raise ValueError(f"temperature units {units!r}; valid: {', '.join(TEMP_KELVIN + TEMP_CELSIUS)}")


def check_salinity(units, variable: str) -> None:
    """Refuse a salinity in kg/kg (0.035 where the laws of sea water take 35), by the ``units``
    attribute of its ``variable``.

    Host code, for everything that computes with a salinity.  Any other text passes, and so does
    None: models write practical salinity as ``psu``, ``1``, ``1e-3``, ``0.001``, ``g/kg`` or with
    no units.
    """
    text = str(units or "").replace("**", "").replace("^", "").replace(".", " ").replace("*", " ")
    if " ".join(text.replace("/", " / ").split()).lower() in ("kg / kg", "kg kg-1"):
        raise ValueError(f"the salinity variable {variable} has units {units!r}, so its values are "
                         "near 0.035; valid: practical salinity or g/kg (near 35): multiply the "
                         "variable by 1000 and set its units to g/kg")


# ---------------------------------------------------------------------------
# The state of the water at a particle
# ---------------------------------------------------------------------------


def pot_enthalpy(x2, x, y):
    """Potential enthalpy polynomial of ``gsw_ct_from_pt`` (times ``CP0``).

    ``x2 = SFAC * SA``, ``x = sqrt(x2)``, ``y = pt * 0.025``.  Arithmetic only,
    so it serves NumPy arrays, Python scalars and compiled kernels alike.
    """
    return (61.01362420681071 + y*(168776.46138048015 + y*(-2735.2785605119625 + y*(2574.2164453821433
        + y*(-1536.6644434977543 + y*(545.7340497931629 + (-50.91091728474331 - 18.30489878927802*y)*y)))))
        + x2*(268.5520265845071 + y*(-12019.028203559312 + y*(3734.858026725145 + y*(-2046.7671145057618
        + y*(465.28655623826234 + (-0.6370820302376359 - 10.650848542359153*y)*y))))
        + x*(937.2099110620707 + y*(588.1802812170108 + y*(248.39476522971285 + (-3.871557904936333
        - 2.6268019854268356*y)*y)) + x*(-1687.914374187449 + x*(246.9598888781377 + x*(123.59576582457964
        - 48.5891069025409*x)) + y*(936.3206544460336 + y*(-942.7827304544439 + y*(369.4389437509002
        + (-33.83664947895248 - 9.987880382780322*y)*y)))))))


def specvol_poly(xs, ys, z):
    """Specific volume polynomial of ``gsw_specvol`` (m3 kg-1).

    ``xs = sqrt(SFAC * SA + OFFSET)``, ``ys = CT * 0.025``, ``z = p * 1e-4``.
    Arithmetic only, as :func:`pot_enthalpy`.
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


def ct_from_pt(sa, pt):
    """Conservative Temperature (degC) from Absolute Salinity ``sa >= 0`` (g/kg) and potential
    temperature ``pt`` (degC, reference pressure 0 dbar), ``gsw_ct_from_pt``."""
    x2 = SFAC * sa
    x = ops.sqrt(x2)
    y = pt * 0.025
    return pot_enthalpy(x2, x, y) / CP0


def theta_from_ct(sa, ct):
    """Potential temperature (degC) from Absolute Salinity ``sa >= 0`` (g/kg) and Conservative
    Temperature ``ct`` (degC).

    ``THETA_FROM_CT_ITERS`` fixed-point steps ``theta - (ct_from_pt(sa, theta) - ct)`` from
    ``theta = ct``: within 4.4e-3 K for -2.5 to 40 degC and 0 to 42 g/kg, enough for the
    viscosity (the density never uses it)."""
    th = ct
    for _ in range(THETA_FROM_CT_ITERS):
        th = th - (ct_from_pt(sa, th) - ct)
    return th


def mu_water(t):
    """Dynamic viscosity of pure water (kg m-1 s-1) at ``t`` degC, Sharqawy et al. (2010) Eq. 23."""
    u = t + 64.993
    return 4.2844e-5 + 1.0 / (0.157 * u * u - 91.296)


def mu_seawater(t, s_kgkg):
    """Dynamic viscosity of seawater (kg m-1 s-1) at ``t`` degC and the salinity ``s_kgkg`` in
    kg/kg, Sharqawy et al. (2010) Eq. 22."""
    a = 1.541 + 1.998e-2 * t - 9.52e-5 * t * t
    b = 7.974 - 7.561e-2 * t + 4.724e-4 * t * t
    return mu_water(t) * (1.0 + a * s_kgkg + b * s_kgkg * s_kgkg)


def state(t, s, z, teos):
    """In-situ density and kinematic viscosity of the water at a particle.

    ``t`` (degC) and ``s`` are the model's temperature and salinity, ``z`` the depth (m,
    positive down) and ``teos`` the run's convention as a number: 0.0 for potential temperature
    and practical salinity (``data.ts_convention: eos80``; Reference Salinity stands in for
    Absolute Salinity), 1.0 for Conservative Temperature and Absolute Salinity (``teos10``).

    Returns ``(rho_w, nu)`` in kg m-3 and m2 s-1.  The same water given in either convention
    has the same ``rho_w`` bit for bit; ``nu`` differs by the error of :func:`theta_from_ct`."""
    te = teos > 0.5
    sa = ops.select(te, s, s * UPS)
    sa0 = ops.maximum(sa, 0.0)
    ct = ops.select(te, t, ct_from_pt(sa0, t))
    theta = ops.select(te, theta_from_ct(sa0, t), t)
    rho_w = 1.0 / specvol_poly(ops.sqrt(SFAC * sa0 + OFFSET), ct * 0.025, z * 1e-4)
    nu = mu_seawater(theta, sa0 * 1e-3) / rho_w
    return rho_w, nu


def ts_valid(t, t_ok, s, s_ok):
    """True where the sampled temperature and salinity are usable: both valid (``t_ok``,
    ``s_ok`` not 0) and the salinity not negative.  The value of ``t`` does not enter: an invalid
    sample arrives as 0.0 with ``t_ok = 0``."""
    return (t_ok != 0.0) & (s_ok != 0.0) & (s >= 0.0)


# ---------------------------------------------------------------------------
# Particle size, shape and excess density
# ---------------------------------------------------------------------------


def excess_density(rho_p, rho_w):
    """``delta = (rho_p - rho_w) / rho_w``; its sign is the sign of the velocity."""
    return (rho_p - rho_w) / rho_w


def d_equi(a, b, c):
    """The equivalent diameter ``(a b c)^(1/3)`` of a particle with the axes ``a >= b >= c``,
    Waldschlaeger and Schuettrumpf (2019) Eq. 7."""
    return ops.cbrt(a * b * c)


def csf(a, b, c):
    """The Corey shape factor ``c / sqrt(a b)`` of a particle with the axes ``a >= b >= c``."""
    return c / ops.sqrt(a * b)


def _signed(w_abs, delta):
    """``w_abs`` with the sign of ``delta`` (``+0.0`` stays at ``delta = 0``)."""
    return ops.select(delta < 0.0, -w_abs, w_abs)


def _dstar(d, delta, nu):
    """The dimensionless diameter ``d* = d (|delta| g / nu^2)^(1/3)``."""
    return d * ops.cbrt(ops.abs(delta) * G / (nu * nu))


def _stokes_scale(d, delta, nu):
    """``|delta| g d^2 / nu`` (m s-1): every explicit law is this times a function of ``d*``."""
    return ops.abs(delta) * G * d * d / nu


# ---------------------------------------------------------------------------
# Settling and rise velocities (m s-1, positive down)
# ---------------------------------------------------------------------------


def w_stokes(d, delta, nu):
    """Stokes' law ``delta g d^2 / (18 nu)`` for a sphere; valid for a Reynolds number up to 1."""
    return delta * G * d * d / (18.0 * nu)


def w_cheng1997(d, delta, nu):
    """Natural sand grains, Cheng (1997) Eq. 9, ``Re = (sqrt(25 + 1.2 d*^2) - 5)^1.5``, written
    without its cancellation at small ``d*``."""
    ds = _dstar(d, delta, nu)
    fac = ops.pow(1.2 / (ops.sqrt(25.0 + 1.2 * ds * ds) + 5.0), 1.5)
    return _signed(_stokes_scale(d, delta, nu) * fac, delta)


def w_cheng2009(d, delta, nu):
    """Smooth spheres, Cheng (2009) Eq. 2: ``C_D = 432/d*^3 (1 + 0.022 d*^3)^0.54 + 0.47 (1 -
    exp(-0.15 d*^0.45))`` and ``w* = sqrt(4 d* / (3 C_D))``, with ``q = C_D d*^3``."""
    ds = _dstar(d, delta, nu)
    d3 = ds * ds * ds
    q = 432.0 * ops.pow(1.0 + 0.022 * d3, 0.54) + 0.47 * d3 * (1.0 - ops.exp(-0.15 * ops.pow(ds, 0.45)))
    return _signed(_stokes_scale(d, delta, nu) * ops.sqrt(4.0 / (3.0 * q)), delta)


def w_zhiyao2008(d, delta, nu):
    """Natural sediment, Zhiyao et al. (2008) Eq. 11:
    ``w = (nu/d) d*^3 (38.1 + 0.93 d*^(12/7))^(-7/8)``."""
    ds = _dstar(d, delta, nu)
    fac = ops.pow(38.1 + 0.93 * ops.pow(ds, 12.0 / 7.0), -7.0 / 8.0)
    return _signed(_stokes_scale(d, delta, nu) * fac, delta)


def w_dietrich1982(d, delta, nu, csf, powers):
    """Natural grains with a shape (``csf > 0.2``) and a Powers roundness (``powers``, 0 to 6),
    Dietrich (1982): ``W* = R3 10^(R1 + R2)`` (Eq. 19) with ``W* = w^3 / (|delta| g nu)`` and
    ``D* = |delta| g d^3 / nu^2`` (Eqs. 5-6), ``d`` the nominal diameter.

    ``R1`` is Eq. 9, or ``W* = D*^2 / 5832`` (Eq. 8) for ``D* < 0.05``; ``R2`` is Eq. 16 and
    ``R3`` Eq. 18, both at ``max(D*, 0.05)``: the shape corrections are frozen in the Stokes
    range, so ``w`` stays proportional to ``delta`` there."""
    dst = ops.abs(delta) * G * d * d * d / (nu * nu)
    l9 = ops.clip(ops.log10(ops.maximum(dst, DIETRICH_DSTAR_MIN)), DIETRICH_LMIN, DIETRICH_LMAX)
    r1 = (-3.76715 + 1.92944 * l9 - 0.09815 * (l9 * l9) - 0.00575 * (l9 * l9 * l9)
          + 0.00056 * (l9 * l9 * l9 * l9))
    w8 = dst * dst / 5832.0
    r2 = (ops.log10(1.0 - (1.0 - csf) / 0.85)
          - ops.pow(1.0 - csf, 2.3) * ops.tanh(l9 - 4.6)
          + 0.3 * (0.5 - csf) * ((1.0 - csf) * (1.0 - csf)) * (l9 - 4.6))
    r3 = ops.pow(0.65 - (csf / 2.83) * ops.tanh(l9 - 4.6), 1.0 + (3.5 - powers) / 2.5)
    w_sphere = ops.select(dst < DIETRICH_DSTAR_MIN, w8, ops.pow(10.0, r1))
    wst = r3 * w_sphere * ops.pow(10.0, r2)
    return _signed(ops.cbrt(wst * ops.abs(delta) * G * nu), delta)


def _francalanci_shape(a, b, c):
    """``(d_g, c1, c2, n)`` of Francalanci et al. (2021), Eqs. 19, 16, 20 and 21.

    The shape factor in ``c1`` is Janke's ``E = c / sqrt((a^2 + b^2 + c^2) / 3)`` with the
    shortest axis ``c`` (Dietrich 1982, p. 1620); Eq. 17 prints the longest axis in its place,
    which Fig. 4 of that article contradicts."""
    shape = csf(a, b, c)
    d_g = a * ops.pow(shape, 0.34) * ops.sqrt(b / a)
    e = c / ops.sqrt((a * a + b * b + c * c) / 3.0)
    c1 = 18.0 * ops.pow(e, -0.38)
    c2 = 0.3708 * ops.pow(shape, -0.1602)
    n = 0.4942 * ops.pow(shape, -0.059)
    return d_g, c1, c2, n


def w_francalanci2021(a, b, c, delta, nu):
    """Microplastics of any shape with the axes ``a >= b >= c``, Francalanci et al. (2021)
    Eq. 18: ``W* = d*^2 / (c1 + (0.75 c2 d*^3)^n)`` with ``d*`` of the diameter ``d_g``."""
    d_g, c1, c2, n = _francalanci_shape(a, b, c)
    ds = _dstar(d_g, delta, nu)
    den = c1 + ops.pow(0.75 * c2 * ds * ds * ds, n)
    return _signed(_stokes_scale(d_g, delta, nu) / den, delta)


def w_maggi2013(d, l_p, delta_f, gamma_f, delta, nu):
    """Particles and fractal aggregates of the size ``d`` made of primary particles of the size
    ``l_p``, Maggi (2013) Eq. 11 with the sphere-equivalent shape functions of Eq. 13.

    The fractal dimension is ``delta_f (d / l_p)^gamma_f`` (Eq. 7) and ``delta`` the excess
    density of the primary particles.  Lengths in m: the formula is dimensional.  Eq. 11 is
    divided by the density of the water and written without its cancellation at small ``delta``;
    the result is 0 where the denominator vanishes."""
    ell = d / l_p
    dfr = delta_f * ops.pow(ell, gamma_f)
    dp = MAGGI_ALPHA / (dfr * dfr) + MAGGI_BETA
    h = (3.0 / 9.0) * SQRT_PI * ops.pow(d * d * PI / 4.0, dp / 2.0)
    k = (PI / 6.0) * d
    z2 = (PI2 / 36.0) * d * d * ops.pow(ell, dfr - 3.0)
    root = ops.sqrt(324.0 * nu * nu * h * h + 6.0 * G * (d * d * d) * ops.abs(delta) * z2)
    num = 2.0 * G * d * d * delta * z2
    den = k * (18.0 * nu * h + root)
    zero = den == 0.0
    return ops.select(zero, 0.0, num / ops.select(zero, 1.0, den))


# Waldschlaeger and Schuettrumpf (2019) is implicit in the Reynolds number: with x = sqrt(Re) and
# k = C_D Re^2 = (4/3) d*^3 (Eq. 14), Eqs. 11-13 read a x^2 + b x^3 + c x^4 = k.


def _wald_coeffs(csf, powers, fibre, sinking):
    """The coefficients ``(a, b, c)`` of Eq. 12 (no fibre), Eq. 13 (fibre) or, for a fibre with
    ``sinking``, Eq. 11.  The roundness is not used for fibres: it is replaced by 6 before the
    division, so a fibre may carry any value."""
    p_safe = ops.select(fibre, 6.0, powers)
    f = ops.pow(6.0 / p_safe, 1.0 - csf)
    a_nf = 20.0 * f
    b_nf = 10.0 * f
    c_nf = ops.sqrt(1.195 - csf) * f
    b_fb = ops.select(sinking, 4.7, 10.0)
    c_fb = ops.sqrt(csf)
    a = ops.select(fibre, 0.0, a_nf)
    b = ops.select(fibre, b_fb, b_nf)
    c = ops.select(fibre, c_fb, c_nf)
    return a, b, c


def _wald_guess(a, b, c, k):
    """The smallest of the three single-term roots: at or above the root, at most ``sqrt(3)``
    times it."""
    a_pos = a > 0.0
    xa = ops.select(a_pos, ops.sqrt(k / ops.select(a_pos, a, 1.0)), 1e300)
    xb = ops.cbrt(k / b)
    xc = ops.sqrt(ops.sqrt(k / c))
    return ops.minimum(xa, ops.minimum(xb, xc))


def _wald_newton(a, b, c, k):
    """``x = sqrt(Re)`` with ``a x^2 + b x^3 + c x^4 = k`` by ``WALD_NEWTON_ITERS`` Newton steps.

    The left side is increasing and convex for ``x > 0`` and the guess lies above the root, so
    the iterates fall to it; ``k = 0`` gives 0."""
    x = _wald_guess(a, b, c, k)
    for _ in range(WALD_NEWTON_ITERS):
        g = ((c * x + b) * x + a) * x * x - k
        gp = ((4.0 * c * x + 3.0 * b) * x + 2.0 * a) * x
        ok = gp > 0.0
        x = x - ops.select(ok, g / ops.select(ok, gp, 1.0), 0.0)
    return x


def w_waldschlager2019_symmetric(d, c_axis, delta, nu, csf, powers, is_fibre):
    """Microplastic fragments and fibres, Waldschlaeger and Schuettrumpf (2019) with the laws of
    rising particles (Eqs. 12 and 13) in both directions, as Nordam et al. (2023, App. B4).

    ``d`` is the equivalent diameter (:func:`d_equi`), ``c_axis`` the shortest axis, which is the
    diameter of a fibre (Eq. 8), ``powers`` the roundness (0 to 6, unused for a fibre) and
    ``is_fibre`` 1 for a fibre, 0 otherwise."""
    fibre = is_fibre > 0.0
    size = ops.select(fibre, c_axis, d)
    ds = _dstar(size, delta, nu)
    k = (4.0 / 3.0) * ds * ds * ds
    a, b, c = _wald_coeffs(csf, powers, fibre, False)
    x = _wald_newton(a, b, c, k)
    return _signed(nu * (x * x) / size, delta)


def w_waldschlager2019_original(d, c_axis, delta, nu, csf, powers, is_fibre):
    """As :func:`w_waldschlager2019_symmetric` with the published pairs: Eq. 10 (fragment) and
    Eq. 11 (fibre) for sinking, Eqs. 12 and 13 for rising particles.  Eq. 10,
    ``C_D = 3 / (csf Re^(1/3))``, is explicit and far faster than Stokes' law for small grains."""
    fibre = is_fibre > 0.0
    size = ops.select(fibre, c_axis, d)
    ds = _dstar(size, delta, nu)
    k = (4.0 / 3.0) * ds * ds * ds
    sinking = delta > 0.0
    a, b, c = _wald_coeffs(csf, powers, fibre, sinking)
    x = _wald_newton(a, b, c, k)
    re_eq10 = ops.pow(k * csf / 3.0, 0.6)
    re = ops.select(sinking & (is_fibre <= 0.0), re_eq10, x * x)
    return _signed(nu * re / size, delta)


#: the functions a kernel may call as ``seawater.<name>``
KERNEL_FUNCTIONS = (pot_enthalpy, specvol_poly, ct_from_pt, theta_from_ct, mu_water, mu_seawater,
                    state, ts_valid, excess_density, d_equi, csf,
                    w_stokes, w_cheng1997, w_cheng2009, w_zhiyao2008, w_dietrich1982,
                    w_francalanci2021, w_maggi2013, w_waldschlager2019_symmetric,
                    w_waldschlager2019_original)
KERNEL_NAMES = tuple(f.__name__ for f in KERNEL_FUNCTIONS)
#: the constants a kernel may load as ``seawater.<name>``
KERNEL_CONSTANTS = ("G", "T_SAFE", "S_SAFE")
