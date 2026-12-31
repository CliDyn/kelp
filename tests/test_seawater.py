"""``kelp.api.seawater``: density, viscosity, the temperature units and the convention.

The published and pinned numbers are those of the TEOS-10 polynomial (Roquet et al. 2015),
GSW-C and Sharqawy et al. (2010).  ``tests/data/sigma2_pinned.npz`` holds ``sigma2`` of
``kelp.statistics.eos`` as 64-bit patterns, written while that module still carried its own
copy of the polynomials; :data:`DIGESTS` was taken from the same code.  The settling laws are
in ``tests/test_seawater_laws.py``.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kelp.api import ops, seawater
from kelp.statistics import eos
from tests import _seawater_reference as ref

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED = REPO_ROOT / "tests" / "data" / "sigma2_pinned.npz"

#: SHA-256 of the float64 bytes of each function on 10**5 draws (``_digest_inputs``)
DIGESTS = {
    "sigma2_teos10": "03012aea2722d2a649d658ec82235cc579381f323927d18058525f3e363a1076",
    "sigma2_teos10_ct_sa": "d86d3b9053c2444cae6d156559b66453d48d089e03096831a0953a8e53b4712e",
}


@pytest.fixture(scope="module")
def pinned():
    with np.load(PINNED) as f:
        return {name: f[name] for name in f.files}


def _digest_inputs():
    """10**5 temperatures in -2 to 35 degC and salinities in 0 to 42."""
    rng = np.random.default_rng(20261222)
    return rng.uniform(-2.0, 35.0, 100_000), rng.uniform(0.0, 42.0, 100_000)


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def test_sigma2_bits_unchanged(pinned):
    """``sigma2`` of both conventions, compiled and in NumPy, has the bits it had when
    ``eos.py`` carried the polynomials itself: 1006 stored values and the digest of 10**5.

    Mutant: ``eos.py`` keeping a copy of the polynomial with the last digit of one
    coefficient changed -> red."""
    pairs = ((eos.sigma2_teos10, "theta", "sp", "sigma2_pt_sp"),
             (eos._sigma2_numpy, "theta", "sp", "sigma2_pt_sp"),
             (eos.sigma2_teos10_ct_sa, "ct", "sa", "sigma2_ct_sa"),
             (eos._sigma2_ct_sa_numpy, "ct", "sa", "sigma2_ct_sa"))
    assert pinned["theta"].size == 1006 and np.isnan(pinned["theta"]).sum() == 1
    t, s = _digest_inputs()
    for function, first, second, want in pairs:
        got = _bits(function(pinned[first], pinned[second]))
        assert np.array_equal(got, pinned[want]), function.__name__
        digest = DIGESTS["sigma2_teos10_ct_sa" if want == "sigma2_ct_sa" else "sigma2_teos10"]
        assert hashlib.sha256(function(t, s).tobytes()).hexdigest() == digest, function.__name__


def test_eos_uses_the_library():
    """``eos.py`` has no polynomial and no constant of its own.

    Mutant: a copy of either polynomial kept in ``eos.py`` -> red."""
    assert eos._pot_enthalpy is seawater.pot_enthalpy
    assert eos._specvol_poly is seawater.specvol_poly
    for name in ("SSO", "UPS", "SFAC", "OFFSET", "CP0"):
        assert getattr(eos, name) == getattr(seawater, name)
    assert not [name for name in vars(eos) if name[:1] == "V" and name[1:].isdigit()]


def test_roquet_check_value():
    """The specific volume at 30 g/kg, 10 degC and 1000 dbar: the published check value
    9.732819628e-4 m3 kg-1 (Roquet et al. 2015, App. C.3), and the density of ``state`` at
    1000 m is its inverse.

    Mutant: the pressure of ``state`` left at 0 (potential density) -> red."""
    want = 9.732819627722662e-4
    assert abs(want - 9.732819628e-4) <= 5e-14
    assert seawater.specvol_poly(math.sqrt(seawater.SFAC * 30.0 + seawater.OFFSET), 10.0 * 0.025,
                                 1000.0 * 1e-4) == want
    assert seawater.state(10.0, 30.0, 1000.0, 1.0)[0] == 1.0 / want


def test_ct_from_pt(pinned):
    """Conservative Temperature: the pinned value, and the bits of ``eos._ct_from_pt``."""
    assert seawater.ct_from_pt(35.0 * seawater.UPS, 10.0) == 9.989811727177308
    ok = np.isfinite(pinned["theta"]) & (pinned["sa"] >= 0.0)
    assert ok.sum() == 1004
    theta, sa = pinned["theta"][ok], pinned["sa"][ok]
    got = [seawater.ct_from_pt(s, t) for s, t in zip(sa.tolist(), theta.tolist())]
    assert np.array_equal(_bits(got), _bits(eos._ct_from_pt(sa, theta)))


def test_viscosity():
    """Pure water at 20 degC (Sharqawy et al. 2010, Eq. 23) and the kinematic viscosity of
    seawater of 35 g/kg at 0 and 30 degC at the surface."""
    assert seawater.mu_water(20.0) == pytest.approx(1.00176187021141e-3, rel=4.5e-16)
    sp = 35.0 / seawater.UPS
    assert seawater.state(0.0, sp, 0.0, 0.0)[1] == pytest.approx(1.8537078716996615e-6, rel=4.5e-16)
    assert seawater.state(30.0, sp, 0.0, 0.0)[1] == pytest.approx(8.424500971591105e-7, rel=4.5e-16)


def test_theta_from_ct():
    """Two fixed-point steps from Conservative to potential temperature: at most 4.4e-3 K off over
    -2.5 to 40 degC and 0 to 42 g/kg, and the viscosity of brackish ``teos10`` water within 2e-4.

    Mutants: one step -> 0.09 K, red; the Conservative Temperature handed to the viscosity
    (``theta = t`` in both conventions) -> 2.7 % off at 5 g/kg, red."""
    worst = 0.0
    for theta in np.linspace(-2.5, 40.0, 171).tolist():
        for sa in np.linspace(0.0, 42.0, 85).tolist():
            back = seawater.theta_from_ct(sa, seawater.ct_from_pt(sa, theta))
            worst = max(worst, abs(back - theta))
    assert worst <= 4.4e-3
    assert worst == pytest.approx(4.394208529490129e-3, rel=1e-9)
    dev = 0.0
    for theta in np.linspace(-2.0, 30.0, 321).tolist():
        rho_w, nu = seawater.state(seawater.ct_from_pt(5.0, theta), 5.0, 0.0, 1.0)
        dev = max(dev, abs(nu * rho_w / seawater.mu_seawater(theta, 5.0 * 1e-3) - 1.0))
    assert dev <= 2e-4
    assert dev == pytest.approx(4.4773127446662286e-5, rel=1e-6)


def test_temperature_units():
    """The units table is the one of the statistics' derived densities; any other unit, or
    none, is refused.

    Mutant: 0.0 for the kelvin spellings -> red."""
    from kelp.statistics import collection
    assert (seawater.TEMP_KELVIN + seawater.TEMP_CELSIUS
            == collection.THETA_KELVIN + collection.THETA_CELSIUS)
    assert [seawater.temp_offset(u) for u in seawater.TEMP_KELVIN] == [273.15] * 3
    assert [seawater.temp_offset(u) for u in seawater.TEMP_CELSIUS] == [0.0] * 11
    for units in ("degF", None):
        with pytest.raises(ValueError) as err:
            seawater.temp_offset(units)
        assert str(err.value) == (
            f"temperature units {units!r}; valid: K, kelvin, Kelvin, degC, deg_C, degree_C, degrees_C, "
            "degree_Celsius, degrees_Celsius, celsius, Celsius, C, grad C, °C")
    assert 283.15 - seawater.temp_offset("K") == pytest.approx(10.0, rel=3.6e-15)


def test_conventions_agree(pinned):
    """The same water as (potential temperature, practical salinity) and as (Conservative
    Temperature, Absolute Salinity): one density bit for bit, the viscosity within the error of
    ``theta_from_ct``."""
    theta, sp = pinned["theta"], pinned["sp"]
    keep = np.flatnonzero((theta <= 30.0) & (sp >= 5.0) & (sp <= 40.0))[:200]
    assert keep.size == 200
    z = np.random.default_rng(11).uniform(0.0, 5000.0, 200)
    worst = 0.0
    for t, s, depth in zip(theta[keep].tolist(), sp[keep].tolist(), z.tolist()):
        sa = s * seawater.UPS
        rho_a, nu_a = seawater.state(t, s, depth, 0.0)
        rho_b, nu_b = seawater.state(seawater.ct_from_pt(sa, t), sa, depth, 1.0)
        assert rho_a == rho_b
        worst = max(worst, abs(nu_b / nu_a - 1.0))
    assert 0.0 < worst <= 4.33e-5


def test_ts_valid():
    """Both samples valid and the salinity not negative; salinity 0 is water."""
    assert [seawater.ts_valid(*row) for row in (
        (10.0, 1.0, 35.0, 1.0), (10.0, 1.0, 0.0, 1.0), (0.0, 0.0, 35.0, 1.0),
        (10.0, 1.0, 0.0, 0.0), (10.0, 1.0, -1e-300, 1.0))] == [True, True, False, False, False]


def test_state_and_laws_finite():
    """Every kernel function on the sweep of ``_seawater_reference.sweep_rows``: no error of the
    Python reference, every value finite; every law has the sign of ``delta`` and is 0 at
    ``delta = 0``."""
    rows = ref.sweep_rows()
    assert set(rows) == set(seawater.KERNEL_NAMES)
    assert sum(map(len, rows.values())) <= 20_000
    with np.errstate(all="raise"):
        for function in seawater.KERNEL_FUNCTIONS:
            name = function.__name__
            position = (list(inspect.signature(function).parameters).index("delta")
                        if name.startswith("w_") else None)
            for row in rows[name]:
                result = function(*row)
                values = result if isinstance(result, tuple) else (result,)
                assert all(math.isfinite(v) for v in values), (name, row, result)
                if position is not None:
                    assert np.sign(result) == np.sign(row[position]), (name, row, result)


_ONE_PROCESS = """
import sys
import numpy as np
from numba import njit
from kelp.api import seawater
from kelp.backends.numba.fingerprint import walk
from kelp.backends.numba.ops_numba import forget_compiled_physics, register_physics_modules
from kelp.statistics import eos

pinned = np.load(sys.argv[1])


def sigma2():
    for f, a, b, want in ((eos.sigma2_teos10, "theta", "sp", "sigma2_pt_sp"),
                          (eos.sigma2_teos10_ct_sa, "ct", "sa", "sigma2_ct_sa")):
        assert np.array_equal(f(pinned[a], pinned[b]).view(np.uint64), pinned[want]), f.__name__


def settle(t, s, z, teos, d, rho_p):
    rho_w, nu = seawater.state(t, s, z, teos)
    return seawater.w_cheng2009(d, seawater.excess_density(rho_p, rho_w), nu)


def kernels():
    code = walk([settle])
    assert "kelp.api.seawater" in code.closure, code.closure
    register_physics_modules(("kelp.api.seawater",))
    state = njit(lambda t, s, z, teos: seawater.state(t, s, z, teos))
    compiled = njit(settle)
    for t, s, z in ((-1.0, 34.0, 10.0), (12.0, 35.0, 1500.0), (28.0, 5.0, 0.0)):
        for teos in (0.0, 1.0):
            np.testing.assert_allclose(state(t, s, z, teos), seawater.state(t, s, z, teos),
                                       rtol=1e-12, atol=0.0)
            for rho_p in (950.0, 1100.0):
                np.testing.assert_allclose(compiled(t, s, z, teos, 1e-3, rho_p),
                                           settle(t, s, z, teos, 1e-3, rho_p), rtol=1e-12, atol=0.0)
    forget_compiled_physics()


for step in sys.argv[2:]:
    {"sigma2": sigma2, "kernels": kernels}[step]()
print("ok")
"""


@pytest.mark.parametrize("order", [("sigma2", "kernels", "sigma2"),
                                   ("kernels", "sigma2", "kernels")], ids=["eos_first", "kernels_first"])
def test_seawater_registered_and_eos_in_one_process(order):
    """The statistics' ``sigma2`` and a module kernel in one process, in either order: ``sigma2``
    keeps its bits, the kernel compiles to the values of the Python reference, and the walk that
    fingerprints a driver accepts the library.

    ``eos.py`` compiles ``pot_enthalpy`` with ``njit`` while the drivers register the same
    function for their kernels."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run([sys.executable, "-c", _ONE_PROCESS, str(PINNED), *order],
                          env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip() == "ok"


def test_placeholders_and_names():
    """The placeholder water is valid; the exported lists hold what a kernel may use."""
    assert (seawater.T_SAFE, seawater.S_SAFE, seawater.G) == (10.0, 35.0, 9.81)
    assert seawater.KERNEL_CONSTANTS == ("G", "T_SAFE", "S_SAFE")
    assert [f.__name__ for f in seawater.KERNEL_FUNCTIONS] == list(seawater.KERNEL_NAMES)
    assert all(getattr(seawater, n) is f for n, f in zip(seawater.KERNEL_NAMES,
                                                         seawater.KERNEL_FUNCTIONS))
    assert "temp_offset" not in seawater.KERNEL_NAMES
    assert seawater.ops is ops


@pytest.mark.parametrize("value, want", [(None, "eos80"), ("eos80", "eos80"),
                                         ("teos10", "teos10")])
def test_context_carries_the_convention(tmp_path, value, want):
    """``build_context`` hands ``data.ts_convention`` to the modules' preflight.

    Mutant: ``build_context`` without the argument -> ``"eos80"`` for a ``teos10`` run, red."""
    from kelp.engine import preflight
    from tests._column_mesh import column_mesh
    from tests.test_ts_convention_record import LEVELS, convention_config
    cfg = convention_config(tmp_path, value, modules=None)
    ctx = preflight.build_context(cfg, column_mesh(LEVELS), dt=60.0, time_dir=1.0,
                                  integrator="euler", time_units="seconds", calendar=None,
                                  t_first=0.0, t_last=60.0, n_particles=1, particle_offset=0,
                                  release_step=None, seed_path=None, first_record=None)
    assert ctx.ts_convention == want
