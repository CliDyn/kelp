"""The kernels of ``kelp.modules.biofouling`` against the published model.

The expected values come from ``tests/_biofouling_reference.py``, a NumPy
transcription of the published equations, or are numbers computed with a
fourth-order Runge-Kutta reference of the same equation.  The kernels run
compiled; with ``NUMBA_DISABLE_JIT=1`` the same tests run their Python form.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kelp.api import seawater
from kelp.modules import biofouling as bf
from tests import _biofouling_reference as ref
from tests import test_physics_ast as physics_ast

DAY = 86400.0
LAWS = ("dietrich1982", "stokes", "cheng2009")
GROWTHS = ("none", "npp", "npp_denom")
CARBON = ref.cells_per_unit("carbon")
P = ref.KOOI_DEFAULTS
R_A = float(ref.algal_cell_radius(P["v_a"]))

# The arguments of the kernels, in order.
HEAD = ("n_ode", "dt", "z", "layer_dz", "on_bed", "bf_a", "bf_r_tot", "bf_rho_tot",
        "bf_invalid_ts_steps", "bf_invalid_bgc_steps", "bf_layer_cross_steps", "temp", "temp_ok",
        "salt", "salt_ok", "algae", "algae_ok")
NPP = ("npp", "npp_ok", "npp_f")
DENOM = ("npp_denom", "npp_denom_ok", "denom_f")
TAIL = ("r_pl", "rho_pl", "rho_bf", "v_a", "r_a", "theta", "m_a", "r20", "q10", "gamma", "mu_max",
        "eps", "cells", "z_top", "temp_offset", "teos10", "algae_f", "layer_fraction")
SPHERE = ("csf", "powers")
OUT = ("a", "r_tot", "rho_tot", "w", "invalid_ts", "invalid_bgc", "layer_cross")


def arguments(law, growth):
    """The argument names of ``bf_<law>_<growth>``."""
    middle = {"none": (), "npp": NPP, "npp_denom": NPP + DENOM}[growth]
    return HEAD + middle + TAIL + (SPHERE if law == "dietrich1982" else ())


_COMPILED: dict = {}


def compiled(name, n_args, n_out, first_is_int=False):
    """``f(cols) -> out``: the function ``name`` of the module on each row of ``cols`` (float64,
    one column per argument), compiled (plain Python without the JIT)."""
    if name not in _COMPILED:
        from numba import njit
        from kelp.backends.numba import ops_numba
        ops_numba.register_physics_modules(("kelp.api.seawater", "kelp.modules.biofouling"))
        args = [f"c[i, {k}]" for k in range(n_args)]
        if first_is_int:
            args[0] = "np.int64(c[i, 0])"
        call = f"bf.{name}({', '.join(args)})"
        target = ", ".join(f"out[i, {k}]" for k in range(n_out))
        source = (f"def loop(c):\n    out = np.empty((c.shape[0], {n_out}))\n"
                  f"    for i in range(c.shape[0]):\n        {target} = {call}\n    return out\n")
        namespace = {"np": np, "bf": bf}
        exec(source, namespace)
        _COMPILED[name] = njit(namespace["loop"])
    return _COMPILED[name]


def columns(names, values):
    """The rows of a function's arguments: ``values`` broadcast to one column per name."""
    return stacked([values[n] for n in names])


def stacked(args):
    """The broadcast ``args`` as the columns of one float64 array."""
    rows = np.broadcast_arrays(*[np.asarray(a, dtype=np.float64) for a in args])
    return np.stack(rows, axis=-1).reshape(-1, len(args))


def helper(name, *args):
    """A one-valued function of the module on broadcast arrays."""
    return compiled(name, len(args), 1)(stacked(args))[:, 0]


def defaults(**over):
    """The arguments of a clean 0.1 mm sphere at the surface in water of 20 degC and 35, with
    the constants of Kooi et al. (2017); ``theta``, ``r_a`` and the fouled size and density
    follow ``r_pl``, ``v_a`` and ``bf_a`` unless given."""
    v = dict(n_ode=1, dt=3600.0, z=0.0, layer_dz=5.0, on_bed=0.0, bf_a=1e9,
             bf_invalid_ts_steps=0.0, bf_invalid_bgc_steps=0.0, bf_layer_cross_steps=0.0, temp=20.0,
             temp_ok=1.0, salt=35.0, salt_ok=1.0, algae=1.0, algae_ok=1.0, npp=0.5, npp_ok=1.0,
             npp_f=1.0 / DAY, npp_denom=1.0, npp_denom_ok=1.0, denom_f=1.0, r_pl=1e-4, rho_pl=920.0,
             rho_bf=P["rho_bf"], v_a=P["v_a"], m_a=P["m_a"], r20=P["r20"], q10=P["q10"],
             gamma=P["gamma"], mu_max=P["mu_max"], eps=1.0, cells=CARBON, z_top=0.0,
             temp_offset=0.0, teos10=0.0, algae_f=1.0, layer_fraction=0.5, csf=1.0, powers=6.0)
    v.update(over)
    r_pl = np.asarray(v["r_pl"], dtype=np.float64)
    v.setdefault("r_a", ref.algal_cell_radius(np.asarray(v["v_a"], dtype=np.float64)))
    v.setdefault("theta", 4.0 * ref.PI * r_pl * r_pl)
    a = np.asarray(v["bf_a"], dtype=np.float64)
    r_tot, rho_tot = ref.biofilm_geometry(a, r_pl, v["rho_pl"], v["rho_bf"], v["v_a"])
    v.setdefault("bf_r_tot", r_tot)
    v.setdefault("bf_rho_tot", rho_tot)
    return v


def run(law="dietrich1982", growth="npp", **over):
    """``bf_<law>_<growth>`` on :func:`defaults` with ``over``: a dict of the outputs' arrays."""
    names = arguments(law, growth)
    out = compiled(f"bf_{law}_{growth}", len(names), len(OUT), first_is_int=True)(
        columns(names, defaults(**over)))
    return dict(zip(OUT, out.T))


# ---------------------------------------------------------------------------
# Every kernel against the reference
# ---------------------------------------------------------------------------


def _table(n=10_000):
    """``(values, basis)``: random particles, water, algae and steps; an invalid sample is 0.0
    with a flag of 0, as the driver gives it."""
    rng = np.random.default_rng(20261221)
    r_pl = 10.0 ** rng.uniform(-7.0, -3.0, n)
    rho_pl = rng.uniform(30.0, 1000.0, n)
    teos10 = (rng.random(n) < 0.5).astype(float)
    kelvin = rng.random(n) < 0.3
    t_c, salt = rng.uniform(-2.0, 35.0, n), rng.uniform(0.0, 40.0, n)
    z_top = rng.choice([0.0, 2.5], n)
    held = rng.random(n) < 0.5
    z = np.where(held, z_top, z_top + rng.uniform(1e-9, 4000.0, n))
    rho_bf = rng.choice([1388.0, 1170.0], n)
    v_a = rng.choice([2.0e-16, 5.0e-17], n)
    # the biofilm that makes the particle neutral in water of 1025 kg m-3, times 0 to 10
    phi = np.maximum((1025.0 - rho_pl) / (rho_bf - 1025.0), 1e-3)
    a = rng.uniform(0.0, 10.0, n) * phi * r_pl / (3.0 * v_a)
    a[rng.random(n) < 0.05] = 0.0
    dt, dt_ode = rng.uniform(60.0, DAY, n), rng.uniform(60.0, DAY, n)
    dt[:200], dt_ode[:200] = DAY, DAY
    n_ode = np.array([ref.n_ode_substeps(x, y) for x, y in zip(dt, dt_ode)])
    algae, denom = rng.uniform(-1.0, 50.0, n), rng.uniform(-1.0, 50.0, n)
    ok = {k: (rng.random(n) >= 0.05).astype(float)
          for k in ("temp", "algae", "npp", "npp_denom")}
    salt_ok = (rng.random(n) >= 0.01).astype(float)
    algae_f, denom_f = rng.choice([1.0, 1e3], n), rng.choice([1.0, 1e3], n)
    npp_f = rng.choice([1.0 / DAY, 1.0, 1e3, 1e3 / DAY, 1.0 / (12.011 * DAY)], n)
    npp_d = rng.uniform(-0.5, 5.0, n) * np.abs(algae)  # mmol m-3 d-1
    values = dict(
        n_ode=n_ode, dt=dt, z=z, z_top=z_top, layer_dz=10.0 ** rng.uniform(-3.0, 3.0, n),
        layer_fraction=rng.choice([0.25, 0.5, 1.0], n), bf_a=a,
        temp=np.where(ok["temp"] > 0, t_c + np.where(kelvin, 273.15, 0.0), 0.0), temp_ok=ok["temp"],
        temp_offset=np.where(kelvin, 273.15, 0.0),
        salt=np.where(salt_ok > 0, salt, 0.0), salt_ok=salt_ok,
        algae=np.where(ok["algae"] > 0, algae / algae_f, 0.0), algae_ok=ok["algae"],
        algae_f=algae_f,
        npp=np.where(ok["npp"] > 0, npp_d / (npp_f * DAY), 0.0),
        npp_ok=ok["npp"], npp_f=npp_f,
        npp_denom=np.where(ok["npp_denom"] > 0, denom / denom_f, 0.0), npp_denom_ok=ok["npp_denom"],
        denom_f=denom_f, r_pl=r_pl, rho_pl=rho_pl, rho_bf=rho_bf, v_a=v_a, teos10=teos10,
        m_a=rng.uniform(0.0, 1.0, n) / DAY, r20=rng.uniform(0.0, 0.5, n) / DAY,
        q10=rng.uniform(1.0, 3.0, n), gamma=rng.uniform(0.0, 4.0, n),
        mu_max=rng.uniform(0.5, 3.0, n) / DAY, eps=rng.uniform(0.1, 1.0, n),
        cells=np.where(teos10 > 0, ref.cells_per_unit("nitrogen"), CARBON),
        bf_invalid_ts_steps=rng.integers(0, 1000, n), bf_invalid_bgc_steps=rng.integers(0, 1000, n),
        bf_layer_cross_steps=rng.integers(0, 1000, n),
        on_bed=(rng.random(n) < 0.3).astype(float))
    return defaults(**values)


@pytest.fixture(scope="module")
def table():
    return _table()


def _expected(v, law, growth):
    """The reference's outputs on the table (grouped by the sub-steps and the convention, which
    are single values of one reference call)."""
    out = np.empty((v["dt"].size, len(OUT)))

    def nan(name, i):
        return np.where(v[f"{name}_ok"][i] > 0, v[name][i], np.nan)

    key = v["n_ode"] * 2 + (v["teos10"] > 0)
    for k in np.unique(key):
        i = np.flatnonzero(key == k)
        p = {"law": law, "collision_eff": v["eps"][i],
             **{q: v[q][i] for q in ("rho_bf", "v_a", "m_a", "r20", "q10", "gamma", "mu_max")}}
        res = ref.biofouling_update(
            v["bf_a"][i], v["r_pl"][i], v["rho_pl"][i], v["z"][i], v["z_top"][i], nan("temp", i),
            nan("salt", i), nan("algae", i), None if growth == "none" else nan("npp", i),
            v["dt"][i], int(k) // 2, p, ts_convention="teos10" if k % 2 else "eos80",
            temp_offset=v["temp_offset"][i], basis="nitrogen" if k % 2 else "carbon",
            algae_f=[v["algae_f"][i]],
            npp_f=None if growth == "none" else [v["npp_f"][i]],
            denom=nan("npp_denom", i) if growth == "npp_denom" else None,
            denom_f=[v["denom_f"][i]] if growth == "npp_denom" else None,
            on_bed=v["on_bed"][i] > 0)
        out[i, :4] = np.stack(res[:4], axis=-1)
        # the reference counts at half a layer: a layer of 2·fraction·dz has its half there
        counts = ref.biofouling_counts(np.ones(i.size, dtype=bool), res[4], res[5], res[3],
                                       v["dt"][i], 2.0 * v["layer_fraction"][i] * v["layer_dz"][i])
        for c, name in enumerate(("invalid_ts_steps", "invalid_bgc_steps", "layer_cross_steps")):
            out[i, 4 + c] = v[f"bf_{name}"][i] + counts[name]
    return dict(zip(OUT, out.T))


@pytest.mark.parametrize("growth", GROWTHS)
@pytest.mark.parametrize("law", LAWS)
def test_conformance_table(table, law, growth):
    """Each kernel on 10^4 random rows equals the reference: ``A``, radius and density within
    1e-12, ``w`` within 1e-12 and 1e-15 m/s, the three counters exactly.

    Mutants, each red: the biofilm volume with 4 for 3; the settling law with the radius for the
    diameter; the settling encounter without its 1/2; the growth plus the loss rate; ``w`` of the
    biofilm at the step start; the temperature offset of the Brownian term 0; the dynamic
    viscosity replaced by the kinematic one; an explicit Euler sub-step; the factor of the layer
    test a fixed 1/2; the collision efficiency dropped; ``on_bed`` not read."""
    got = run(law, growth, **table)
    want = _expected(table, law, growth)
    for name in ("a", "r_tot", "rho_tot"):
        np.testing.assert_allclose(got[name], want[name], rtol=1e-12, atol=0.0, err_msg=name)
    np.testing.assert_allclose(got["w"], want["w"], rtol=1e-12, atol=1e-15, err_msg="w")
    for name in ("invalid_ts", "invalid_bgc", "layer_cross"):
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
    # the table reaches both outcomes of every counter
    for name in ("invalid_ts", "invalid_bgc", "layer_cross"):
        step = got[name] - table[f"bf_{name}_steps"]
        assert 100 < step.sum() < step.size - 100, name


def test_kooi_geometry():
    """The compact radius and density equal the published term-by-term form within 1e-12."""
    rng = np.random.default_rng(81)
    a = 10.0 ** rng.uniform(-2, 13, 2000)
    r = 10.0 ** rng.uniform(-7, -3, 2000)
    rho = rng.uniform(30.0, 1400.0, 2000)
    got = compiled("biofilm_geometry", 5, 2)(stacked([a, r, rho, 1388.0, 2.0e-16]))
    r_tot, rho_tot = ref.biofilm_geometry_kooi(a, r, rho, 1388.0, 2.0e-16)
    assert np.max(np.abs(got[:, 0] / r_tot - 1.0)) <= 1e-12
    assert np.max(np.abs(got[:, 1] / rho_tot - 1.0)) <= 1e-12


# ---------------------------------------------------------------------------
# Onset of sinking
# ---------------------------------------------------------------------------

RADII = np.array([1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
#: days until a clean particle of each radius sinks, held at the surface and with its rise speed
#: in the encounter (a fourth-order Runge-Kutta reference with 300 s steps)
ONSET_HELD = np.array([27.45194, 27.09422, 24.02778, 10.35719, 0.06430])
ONSET_FREE = np.array([14.93977, 17.88942, 22.39249, 10.35308, 0.06430])
#: the hourly step minus the reference (s), held
ONSET_ERROR = np.array([-122.1, 19.1, -0.1, 13.0, -10.5])


def _onsets(z_top):
    """``(interpolated crossing, first step end with w > 0)`` in seconds, with 1 h steps."""
    a = np.zeros(RADII.size)
    crossing, first = np.full(RADII.size, np.nan), np.full(RADII.size, np.nan)
    w0 = run(r_pl=RADII, bf_a=a, dt=0.0, z_top=z_top, temp=25.0, npp=0.8)["w"]
    for k in range(1, 28 * 24 + 1):
        out = run(r_pl=RADII, bf_a=a, z_top=z_top, temp=25.0, npp=0.8)
        a, w = out["a"], out["w"]
        new = np.isnan(first) & (w > 0.0)
        first[new] = 3600.0 * k
        crossing[new] = 3600.0 * (k - 1 + (-w0 / np.where(new, w - w0, 1.0))[new])
        w0 = w
    return crossing, first


def test_onsets():
    """At the surface in water of 25 degC and 35 with 1 mmol C m-3 of algae that grow at
    0.8 d-1, spheres of 920 kg m-3 begin to sink at the reference times; held at the surface the
    hourly step differs from the reference by the known errors, and the first step end with
    ``w > 0`` is the end of the step that holds the onset.  Without the held rule (the column's
    top above the particle) large particles sink far sooner.

    Mutant: the held rule removed -> the held onsets are the free ones -> red."""
    crossing, first = _onsets(z_top=0.0)
    np.testing.assert_allclose(crossing - ONSET_HELD * DAY, ONSET_ERROR, atol=0.6)
    np.testing.assert_array_equal(first, 3600.0 * np.ceil(crossing / 3600.0))
    crossing, first = _onsets(z_top=-1.0)
    assert np.max(np.abs(crossing - ONSET_FREE * DAY)) <= 180.0
    np.testing.assert_array_equal(first, 3600.0 * np.ceil(crossing / 3600.0))


# ---------------------------------------------------------------------------
# The sub-step
# ---------------------------------------------------------------------------


def test_positivity_and_exactness():
    """The sub-step never gives a negative ``A``, equals the closed form for constant rates and
    composes; ``phi1`` equals ``expm1(x)/x`` up to the clip at ``x = 30``; over 3 d at 20 degC
    without algae ``A`` falls to 0.229925 of its value.

    Mutants: an explicit Euler sub-step (its ratio is -0.47) -> red; ``1 + t`` in the middle
    branch of ``phi1`` -> red; the middle branch dropped -> red; the exponent not clipped ->
    red."""
    rng = np.random.default_rng(82)
    n = 100_000
    a = np.where(rng.uniform(size=n) < 0.1, 0.0, 10.0 ** rng.uniform(-3, 14, n))
    c = np.where(rng.uniform(size=n) < 0.1, 0.0, 10.0 ** rng.uniform(-6, 8, n))
    lam = rng.uniform(-1e-2, 3e-5, n)
    lam[:5] = [0.0, 1e-12, -1e-12, -1e-9, 1e-9]
    h = 10.0 ** rng.uniform(0, 6, n)
    new = helper("biofilm_substep", a, h, lam, c)
    assert np.all(np.isfinite(new))
    assert new.min() == 0.0

    x = lam * h
    keep = np.abs(x) < 30.0
    nonzero = x != 0.0
    closed = np.where(nonzero, a * np.exp(x) + c * np.expm1(x) / np.where(nonzero, lam, 1.0),
                      a + c * h)
    big = keep & (closed > 1e-300)
    assert np.max(np.abs(new[big] / closed[big] - 1.0)) <= 1e-14

    one = new[keep][:2000]
    many = a[keep][:2000]
    for _ in range(7):
        many = helper("biofilm_substep", many, h[keep][:2000] / 7.0, lam[keep][:2000],
                      c[keep][:2000])
    big = one > 1e-300
    assert np.max(np.abs(many[big] / one[big] - 1.0)) <= 5e-14

    x = np.concatenate([np.logspace(-14, math.log10(30.0), 4000), -np.logspace(-14, 3, 4000),
                        [1e-8, -1e-8, np.nextafter(1e-8, 0), -np.nextafter(1e-8, 0), 0.0, 0.5, -0.5,
                         np.nextafter(0.5, 1), -np.nextafter(0.5, 1), 30.0]])
    want = np.where(x == 0.0, 1.0, np.expm1(x) / np.where(x == 0.0, 1.0, x))
    assert np.max(np.abs(helper("phi1", x) / want - 1.0)) <= 5e-15
    # the exponent is clipped at 30
    assert np.all(helper("phi1", [31.0, 1e3, 1e300]) == helper("phi1", 30.0))
    assert np.all(helper("biofilm_substep", 2.0, [30.0, 31.0, 1e300], 1.0, 0.0)
                  == pytest.approx(2.0 * math.exp(30.0), rel=1e-15))

    loss = helper("loss_rate", 20.0, P["m_a"], P["r20"], P["q10"])[0]
    assert loss * DAY == pytest.approx(0.49, abs=1e-12)
    ratio = run(growth="none", algae=0.0, dt=3.0 * DAY, bf_a=1e9)["a"][0] / 1e9
    assert ratio == pytest.approx(0.229925, abs=5e-7)


# ---------------------------------------------------------------------------
# Rows with known answers
# ---------------------------------------------------------------------------


def _one_step(a, u_set, r_pl=1e-4):
    """``A`` after one sub-step of 1 h at 20 degC, 35 and z = 0 with the encounter speed
    ``u_set``, 1 mmol C m-3 of algae and a growth of 0.5 d-1, from the reference."""
    rho_w, mu, nu = ref.seawater.seawater_state(20.0, 35.0, 0.0, "eos80")[2:]
    r_tot, _ = ref.biofilm_geometry(a, r_pl, 920.0, P["rho_bf"], P["v_a"])
    beta = ref.encounter_kernel(r_tot, R_A, 20.0, mu, u_set, P["gamma"])
    lam = 0.5 / DAY - ref.loss_rate(20.0, P["m_a"], P["r20"], P["q10"])
    return float(ref.biofilm_substep(a, 3600.0, lam, beta * CARBON / (4.0 * ref.PI * r_pl ** 2)))


def _speed(a, r_pl=1e-4):
    rho_w, _, nu = ref.seawater.seawater_state(20.0, 35.0, 0.0, "eos80")[2:]
    r_tot, rho_tot = ref.biofilm_geometry(a, r_pl, 920.0, P["rho_bf"], P["v_a"])
    return float(ref.settling_velocity("dietrich1982", r_tot, rho_tot, rho_w, nu))


def test_held_rule_rows():
    """A particle at the top of the column meets no algae by its own rise, exactly at ``z_top``
    included; a rising particle 1e-9 m below it does, and so does a sinking one at the top.

    Mutants: the held rule removed -> red; ``z < z_top`` -> red at the equality; the encounter of
    a held particle 0 whatever the sign of ``w`` -> red in the sinking row."""
    w = _speed(1e9)
    assert w < 0.0
    held = run(z=0.0, z_top=0.0)["a"][0]
    free = run(z=0.0, z_top=-1.0)["a"][0]
    below = run(z=1e-9, z_top=0.0)["a"][0]
    assert held == pytest.approx(_one_step(1e9, 0.0), rel=1e-12)
    assert free == pytest.approx(_one_step(1e9, abs(w)), rel=1e-12)
    assert below == pytest.approx(free, rel=1e-11)
    assert held < free * (1.0 - 1e-3)
    assert run(z=7.5, z_top=7.5)["a"][0] < run(z=7.5 + 1e-9, z_top=7.5)["a"][0] * (1.0 - 1e-3)

    w = _speed(1e12)
    assert w > 0.0
    heavy = run(bf_a=1e12, z=0.0, z_top=0.0)["a"][0]
    assert heavy == run(bf_a=1e12, z=0.0, z_top=-1.0)["a"][0]
    assert heavy == pytest.approx(_one_step(1e12, w), rel=1e-12)
    assert heavy > _one_step(1e12, 0.0) * (1.0 + 1e-6)


@pytest.mark.parametrize("growth", GROWTHS)
@pytest.mark.parametrize("law", LAWS)
def test_on_the_bed(law, growth):
    """On the bed a sphere that is not lighter than the water only loses biofilm, as if there were
    no algae at all: ``a e^(-loss dt)`` for any number of sub-steps, also when it is exactly as
    dense as the water.  A lighter sphere has the bits of the same sphere off the bed.  A sphere
    that turns light within the step collects and grows again from the next sub-step on.

    Mutants: the collisions kept on the bed -> red; the growth kept -> red (with production);
    ``w > 0`` for ``w >= 0`` -> red (the neutral sphere); the rule read once at the start of the
    step -> red (the last part); the rule for a light sphere too -> red."""
    loss = (0.39 + 0.1) / DAY                                   # at 20 degC
    water = dict(z=50.0, z_top=0.0)
    for n_ode, dt in ((1, 3600.0), (4, 3600.0), (3, DAY)):
        heavy = dict(bf_a=[1e12, 1e13], n_ode=n_ode, dt=dt, **water)
        got = run(law, growth, on_bed=1.0, **heavy)
        assert (got["w"] > 0.0).all()
        np.testing.assert_allclose(got["a"], np.array(heavy["bf_a"]) * math.exp(-loss * dt),
                                   rtol=1e-14)
        none = run(law, growth, on_bed=1.0, **heavy, algae=0.0, algae_ok=0.0)
        np.testing.assert_array_equal(got["a"], none["a"])
        assert (run(law, growth, **heavy)["a"] > got["a"] * (1.0 + 1e-6)).all()
        light = dict(bf_a=[0.0, 1e6, 1e9], n_ode=n_ode, dt=dt, **water)
        off, on = run(law, growth, **light), run(law, growth, on_bed=1.0, **light)
        assert (off["w"] < 0.0).all()
        for name in OUT:
            np.testing.assert_array_equal(on[name], off[name], err_msg=name)

    rho_w = seawater.state(20.0, 35.0, 50.0, 0.0)[0]
    neutral = dict(rho_pl=rho_w, bf_a=0.0, **water)
    assert run(law, growth, on_bed=1.0, **neutral)["a"][0] == 0.0
    assert run(law, growth, **neutral)["a"][0] > 0.0

    # just heavier than the water, many algae: a day in 24 sub-steps is 24 steps of an hour
    phi = (rho_w - 920.0) / (P["rho_bf"] - rho_w)
    a = a0 = 1.05 * phi * 1e-4 / (3.0 * P["v_a"])
    speeds = []
    for _ in range(24):
        one = run(law, growth, on_bed=1.0, bf_a=a, algae=20.0, **water)
        a = one["a"][0]
        speeds.append(one["w"][0])
    day = run(law, growth, on_bed=1.0, bf_a=a0, n_ode=24, dt=DAY, algae=20.0, **water)
    assert day["a"][0] == a
    assert speeds[0] > 0.0 and min(speeds) < 0.0
    assert a > a0 * math.exp(-loss * DAY) * (1.0 + 1e-3)


@pytest.mark.parametrize("growth", GROWTHS)
@pytest.mark.parametrize("law", LAWS)
def test_invalid_samples(law, growth):
    """Without temperature or salinity (or with a negative salinity) the biofilm, the radius and
    the density keep their bits, ``w`` is 0 and only that counter moves; without algae (or
    production, or its denominator) the biofilm only decays, which is counted; negative algae
    count as none, uncounted.

    Mutants: the new ``A`` taken with invalid water -> red; the biogeochemical counter moved with
    invalid water -> red."""
    keep = dict(bf_a=1e9, bf_r_tot=1.25e-4, bf_rho_tot=987.0, z=10.0, bf_invalid_ts_steps=4.0,
                bf_invalid_bgc_steps=5.0, bf_layer_cross_steps=6.0, layer_dz=1e-9)
    for bad in (dict(temp=0.0, temp_ok=0.0), dict(salt=0.0, salt_ok=0.0), dict(salt=-1e-9),
                dict(temp=0.0, temp_ok=0.0, algae=0.0, algae_ok=0.0)):
        out = run(law, growth, **{**keep, **bad})
        assert [out[k][0] for k in OUT] == [1e9, 1.25e-4, 987.0, 0.0, 5.0, 5.0, 6.0], bad

    decay = 1e9 * math.exp(-0.49 / DAY * 3600.0)
    bad_bgc = [dict(algae=0.0, algae_ok=0.0)]
    if growth != "none":
        bad_bgc.append(dict(npp=0.0, npp_ok=0.0))
    if growth == "npp_denom":
        bad_bgc.append(dict(npp_denom=0.0, npp_denom_ok=0.0))
    for bad in bad_bgc:
        out = run(law, growth, **{**keep, **bad})
        assert out["a"][0] == pytest.approx(decay, rel=1e-14), bad
        assert out["w"][0] < 0.0
        assert [out[k][0] for k in OUT[4:]] == [4.0, 6.0, 7.0], bad

    out = run(law, growth, **{**keep, "algae": -0.1, "npp": 0.0})
    assert out["a"][0] == pytest.approx(decay, rel=1e-14)
    assert [out[k][0] for k in OUT[4:]] == [4.0, 5.0, 7.0]


def _rates(npp, algae, denom=None):
    """``(A_A, mu_A in d-1, ok)`` of the ambient algae with production in mmol m-3 d-1."""
    npp, algae = np.asarray(npp, dtype=float), np.asarray(algae, dtype=float)
    denom = algae if denom is None else np.asarray(denom, dtype=float)

    def pair(x):
        return np.where(np.isfinite(x), x, 0.0), np.isfinite(x)

    v = dict(zip(("algae", "algae_ok", "npp", "npp_ok", "denom", "denom_ok"),
                 pair(algae) + pair(npp) + pair(denom)))
    names = bf._rates_npp.__code__.co_varnames[:bf._rates_npp.__code__.co_argcount]
    v.update(algae_f=1.0, npp_f=1.0 / DAY, denom_f=1.0, cells=CARBON, mu_max=P["mu_max"])
    out = compiled("_rates_npp", len(names), 3)(columns(names, v))
    return out[:, 0], np.round(out[:, 1] * DAY, 12), out[:, 2]


def test_growth_rows():
    """The growth is the production per algae, at most 1.85 d-1, never negative, 0 without
    algae; with its own denominator the collisions still count the algae alone.

    Mutant: the denominator ignored (the algae used) -> 1.85 instead of 0.5 d-1 -> red."""
    a_amb, mu, ok = _rates([2.0, 1.85, -0.3, 0.5, 0.5, 1.6], [1.0, 1.0, 1.0, -0.1, 0.0, 2.0])
    assert mu.tolist() == [1.85, 1.85, 0.0, 0.0, 0.0, 0.8]
    assert a_amb.tolist() == [CARBON, CARBON, CARBON, 0.0, 0.0, 2.0 * CARBON]
    assert np.all(ok == 1.0)

    a_amb, mu, ok = _rates([2.0, 2.0], [1.0, 1.0], [4.0, np.nan])
    assert (a_amb.tolist(), mu.tolist(), ok.tolist()) == ([CARBON, 0.0], [0.5, 0.0], [1.0, 0.0])

    # the same through the kernels: 2 mmol m-3 d-1 over 4 mmol m-3 is 0.5 over the algae's 1
    for law in LAWS:
        split = run(law, "npp_denom", npp=2.0, npp_denom=4.0)
        plain = run(law, "npp", npp=0.5)
        assert split["a"][0] == plain["a"][0]
        lost = run(law, "npp_denom", npp=2.0, npp_denom=0.0, npp_denom_ok=0.0)
        assert lost["a"][0] == pytest.approx(1e9 * math.exp(-0.49 / DAY * 3600.0), rel=1e-14)


@pytest.mark.parametrize("law", LAWS)
def test_growth_none_equals_no_production(law):
    """Without growth a kernel gives the bits of the production kernel with production 0."""
    rows = dict(bf_a=[0.0, 1e9, 1e12], z=[0.0, 10.0, 500.0], n_ode=3, dt=7200.0)
    none, zero = run(law, "none", **rows), run(law, "npp", npp=0.0, **rows)
    for name in OUT:
        np.testing.assert_array_equal(none[name], zero[name], err_msg=name)


def test_kelvin_offset():
    """293.15 K with the offset 273.15 is 20 degC."""
    celsius, kelvin = run(z=10.0), run(z=10.0, temp=293.15, temp_offset=273.15)
    for name in ("a", "r_tot", "rho_tot", "w"):
        assert kelvin[name][0] == pytest.approx(celsius[name][0], rel=1e-12), name


def test_laws_differ():
    """A 0.5 mm sphere of 1100 kg m-3 sinks with the speed of the kernel's own law."""
    rho_w, _, nu = ref.seawater.seawater_state(20.0, 35.0, 0.0, "eos80")[2:]
    speeds = []
    for law in LAWS:
        w = run(law, "none", r_pl=5e-4, rho_pl=1100.0, bf_a=0.0, algae=0.0)["w"][0]
        assert w == pytest.approx(float(ref.settling_velocity(law, 5e-4, 1100.0, rho_w, nu)),
                                  rel=1e-12)
        speeds.append(w)
    assert len({round(w, 5) for w in speeds}) == 3


def test_counter_boundaries():
    """The layer counter is strict: 2.5 m in a step through a 5 m layer with the fraction 1/2 is
    not counted, one more ulp is; the three counters of five particles.

    Mutants: ``>=`` -> red; the biogeochemical counter moved with invalid water -> red."""
    w = (0.01, 0.05, 0.001, 0.02, 0.0078125)         # |w| dt = 3.2, 16, 0.32, 6.4, 2.5 m
    ts_ok = (True, False, True, True, True)
    bgc_ok = (True, False, False, True, False)
    out = np.array([bf._finish(ts_ok[k], bgc_ok[k], 1.0, 1.0, 1.0, w[k], 1.0, 1.0, 1.0, 0.0, 0.0,
                               0.0, 320.0, 5.0, 0.5) for k in range(5)])
    assert out[:, 4:].sum(axis=0).tolist() == [1.0, 2.0, 2.0]

    for law in LAWS:
        w = abs(run(law)["w"][0])
        dz = 2.0 * (w * 3600.0)
        assert run(law, layer_dz=dz)["layer_cross"][0] == 0.0
        assert run(law, layer_dz=math.nextafter(dz, 0.0))["layer_cross"][0] == 1.0


def test_w_term():
    """The compiled velocity term is ``bf_w`` times the direction of time."""
    got = helper("bf_w_term", [0.01, -0.02, 0.01, -0.02], [1.0, 1.0, -1.0, -1.0])
    assert got.tolist() == [0.01, -0.02, -0.01, 0.02]


# ---------------------------------------------------------------------------
# The rules of module kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", bf.KERNEL_FUNCTIONS, ids=lambda fn: fn.__name__)
def test_rule3_and_ast(fn, monkeypatch):
    """The module follows the rules of kernel functions, its ten kernels are enrolled, and the
    rows of the finite-branch check reach every branch of a kernel.

    Mutants: ``phi1`` dividing by ``x`` without its safe value -> red at ``x = 0``; the growth
    dividing by the denominator itself -> red at 0."""
    assert physics_ast.check_module(bf) == []
    assert "kelp.modules.biofouling" in physics_ast.PHYSICS_MODULES
    names = {f"bf_{law}_{growth}" for law in LAWS for growth in GROWTHS} | {"bf_w_term"}
    assert {f.__name__ for f in bf.KERNEL_FUNCTIONS} == names
    rows = physics_ast.RULE3_INPUTS[f"kelp.modules.biofouling.{fn.__name__}"]
    physics_ast.check_select_branches(fn, rows, monkeypatch)
    if fn is bf.bf_w_term:
        assert [fn(*row) for row in rows] == [w * s for w, s in rows]
        return

    _, law, growth = fn.__name__.split("_", 2)
    params = fn.__code__.co_varnames[:fn.__code__.co_argcount]
    assert params == arguments(law, growth)
    seen_x, seen_w, seen_delta = set(), set(), set()
    phi1, law_function = bf.phi1, getattr(seawater, f"w_{law}")
    state = {}

    def record_phi1(x):
        seen_x.add(x)
        return phi1(x)

    def record_law(d, delta, *rest):
        w = law_function(d, delta, *rest)
        seen_delta.add(delta)
        seen_w.add((state["held"], (w > 0.0) - (w < 0.0)))
        return w

    monkeypatch.setattr(bf, "phi1", record_phi1)
    monkeypatch.setattr(seawater, f"w_{law}", record_law)
    values = [dict(zip(params, row)) for row in rows]
    for v, row in zip(values, rows):
        state["held"] = v["z"] <= v["z_top"]
        fn(*row)
    assert {0.0, 1e-9, -1e-9, 1e-8, -1e-8, 0.3, -0.3, 0.5, -0.5, 0.7, -0.7, 30.0, 31.0} <= seen_x
    assert {(h, s) for h in (True, False) for s in (-1, 1)} <= seen_w
    assert 0.0 in seen_delta
    assert {0.0, 1e14} <= {v["bf_a"] for v in values}
    assert {(1.0, 1e9), (1.0, 1e12)} <= {(v["on_bed"], v["bf_a"]) for v in values}
    assert {0.0, 1.0} <= {v["temp_ok"] for v in values} & {v["salt_ok"] for v in values} \
        & {v["algae_ok"] for v in values}
    assert any(v["algae"] < 0.0 for v in values) and any(v["algae"] == 0.0 for v in values)
    assert any(v["salt"] < 0.0 for v in values)
    if growth == "npp_denom":
        assert any(v["npp_denom"] == 0.0 and v["npp"] > 0.0 for v in values)
    physics_ast.check_integer_outputs(fn, rows, {4: "int32", 5: "int32", 6: "int32"})
