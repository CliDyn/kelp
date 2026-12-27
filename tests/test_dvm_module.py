"""The diel vertical migration module (``kelp.modules.dvm``): the solar geometry and the band
velocity against their formulas and published numbers, the configuration and its refusals,
the declaration and the capability rows, the preflight guards over the wet column, the
calendar refusals, the attributes and the ``kelp info`` lines.

The reference numbers are those of the low-precision solar formulas of the Astronomical
Almanac (Michalsky 1988, as printed by Zhang et al. 2021) in float64 at seven check points,
the winter switching calendar at 79° N, 12° E, single sub-steps of the capped band velocity
with a given diffusion kick, 200 000 random trials at a band edge on a column boundary, and
the isolume band of Richards et al. (1996, Eqs. 9-10) with a deadband.

Parse refusals are tested through ``load_config`` on a YAML config, ``kelp info`` and ``kelp
run`` (each raises the ``ValueError``); preflight refusals through ``run_tracking`` (no
output) and ``kelp info`` (``error: modules.dvm:``, exit 1).  Only synthetic data written into
``tmp_path``.  Each test names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import datetime as _dt
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.api import BackwardPolicy, Boundaries, KernelSpec, OuterGuard, SubstepGuard
from kelp.api.preflight import START_DEPTH_TEXT
from kelp.core.config import load_config
from kelp.engine import capabilities, registry
from kelp.engine import preflight as pre
from kelp.engine.solar_time import CALENDAR_MAPPINGS, days_since_j2000
from kelp.modules import dvm
from tests import _column_mesh as cm
from tests import _column_reference as cr

#: interfaces with a 5 m top layer
Z_STEP = (0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0)
#: interfaces 50 m apart
Z_50 = (0.0, 50.0, 100.0, 150.0, 200.0)
DT = 3600.0
EPOCH = "2009-05-01 00:00:00"
UNITS = "seconds since " + EPOCH
SOLAR = {"rule": "solar_switch", "w_down": 0.01, "day_band": [100.0, 150.0],
         "night_band": [0.0, 30.0]}
ISOLUME = {"rule": "isolume", "w_down": 0.01, "i_pref": 5.0e-3,
           "light": {"source": "solar", "i_zen": 1.0}}
FIXED = {"rule": "fixed_band", "w_down": 0.01, "band": [50.0, 80.0]}
RULES = {"solar_switch": SOLAR, "isolume": ISOLUME, "fixed_band": FIXED}
KICK = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3}


@pytest.fixture(autouse=True)
def generated(tmp_path_factory, monkeypatch):
    """Drivers built in-process go into a folder of the test's own."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def _section(rule="solar_switch", **settings):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in RULES[rule].items()}
    out.update(settings)
    return out


def _yaml(tmp_path, modules, *, three_d=True, mesh_type="fesom2", time_dir=1.0,
          integrator="euler", name="config.yaml"):
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir},
           "mesh": {"type": mesh_type}, "numerics": {"integrator": integrator},
           "data": {}, "time": {}, "modules": modules}
    path = Path(tmp_path) / name
    path.write_text(yaml.safe_dump(doc))
    return path


def _load(tmp_path, modules, **kw):
    return load_config(str(_yaml(tmp_path, modules, **kw)))


def _refused(tmp_path, modules, **kw):
    """The messages of the refusal of ``modules`` by ``load_config``, ``kelp info`` and ``kelp
    run`` (``load_config`` and ``kelp run`` raise the resolution's ValueError, ``kelp info``
    prints it as one error line and exits with status 1)."""
    from kelp.cli.main import main
    from tests._info_refusal import info_error
    cfg = str(_yaml(tmp_path, modules, **kw))
    messages = []
    for call in (lambda: load_config(cfg), lambda: main(["run", cfg])):
        with pytest.raises(ValueError) as exc:
            call()
        messages.append(str(exc.value))
    messages.insert(1, info_error(cfg))
    return messages


def _preflight(tmp_path, modules, *, dt=DT, z_levels=Z_STEP, depth=None, diffusion=None,
               calendar="proleptic_gregorian", time_units=UNITS):
    """``(preflighted modules, UserWarning texts)`` of a 3-D config with ``modules`` on the
    one-column mesh with ``z_levels`` and the bed at ``depth``."""
    doc = yaml.safe_load(_yaml(tmp_path, modules).read_text())
    if diffusion is not None:
        doc["numerics"]["diffusion"] = diffusion
    path = Path(tmp_path) / "preflight.yaml"
    path.write_text(yaml.safe_dump(doc))
    cfg = load_config(str(path))
    resolved = registry.resolve_config(cfg)
    ctx = pre.build_context(
        cfg, cm.column_mesh(z_levels, depth), dt=dt, time_dir=1.0, integrator="euler",
        time_units=time_units, calendar=calendar, t_first=0.0, t_last=10 * dt, n_particles=0,
        particle_offset=0, release_step=None, seed_path=None, first_record=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = pre.preflight_modules(resolved, ctx, diffusion=cfg.numerics.diffusion)
    return got, [str(w.message) for w in caught if w.category is UserWarning]


def _info(cfg, capsys):
    from kelp.cli.main import main
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # the warnings are lines of the output too
        rc = main(["info", str(cfg)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _run(cfg):
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


_COMPILED: dict = {}


def _compiled():
    """Jitted wrappers of the module's functions (plain Python without the JIT)."""
    if not _COMPILED:
        from numba import njit
        from kelp.backends.numba import ops_numba
        ops_numba.register_physics_modules(("kelp.modules.dvm",))

        @njit
        def sin_h(n, lon, lat):
            return dvm.sin_solar_elevation(n, lon, lat)

        @njit
        def day_flags(n, lon, lat, sin_h_c):
            # the kernel of solar_switch at 50 m between a day band at 100 m and a night band
            # at the surface: it descends by day and rises by night
            out = np.empty(n.shape[0], dtype=np.bool_)
            for i in range(n.shape[0]):
                w = dvm.w_solar_switch(50.0, 60.0, 0.0, 300.0, lon, lat, n[i], 0.01, 0.01,
                                       100.0, 100.0, 0.0, 0.0, sin_h_c)
                out[i] = w > 0.0
            return out

        _COMPILED.update(sin_h=sin_h, day_flags=day_flags)
    return _COMPILED


def _column_driver(module, folder):
    """The generated column driver of ``module``'s one term and its constants array."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    spec, = module.kernels()
    term = bind_kernel(spec, dvm.MODULE_ID)
    layout = hd.layout_of((term,), "vertical_velocity")
    driver = hd.ColumnDriver((term,), layout, folder=folder)
    by_key = {hd.constant_key(dvm.MODULE_ID, k): v for k, v in module._constants().items()}
    consts = np.array([by_key[k] for k in layout.constants], dtype=np.float64)
    return driver, consts


def _drive(driver, consts, z, z_bot, *, dt_sub, n_sub=1, kick=False, az_const=0.0,
           top=cr.TOP["to_surfaced"], bed=cr.BED["to_settled"], seed=7, g=3):
    n = z.shape[0]
    return driver(np.ones(n, bool), np.ascontiguousarray(z, dtype=np.float64),
                  np.ascontiguousarray(z_bot, dtype=np.float64), np.zeros(n, np.int32),
                  np.zeros(n, np.uint64), pid_offset=0, seed=seed, real_id=0, g=g, t_n=0.0,
                  time_dir=1.0, dt=dt_sub * n_sub, dt_sub=dt_sub, n_sub=n_sub, kick=kick,
                  zlevel=True, has_field=False, az_field=None, az_const=az_const,
                  z_levels=None, z_top=0.0, top=top, bottom=bed,
                  consts=consts, particle={})


# ---------------------------------------------------------------------------
# 1. the solar geometry
# ---------------------------------------------------------------------------

#: UTC, longitude (deg east), latitude (deg north) and sin h of the low-precision formulas
CHECK_POINTS = [
    ("2009-05-01T00:00", 5.0, 60.0, -0.2555516921860672),
    ("2009-05-01T12:00", 5.0, 60.0, 0.7071881258061321),
    ("2005-12-14T01:30", -0.00617, -63.95267, -0.0150723602833872),
    ("2009-06-21T00:00", 15.0, 75.0, 0.1543699612058913),
    ("2009-12-21T11:00", 12.0, 79.0, -0.2155411897118128),
    ("1958-01-01T06:00", -150.0, -30.0, -0.1925382257003991),
    ("2049-09-22T18:00", 100.0, 0.0, -0.9785777358234932),
]


def _n_at(iso: str) -> float:
    """The solar time argument of a UTC instant, from the run clock of an axis ``seconds since
    2000-01-01 00:00:00`` (proleptic Gregorian)."""
    t = (_dt.datetime.fromisoformat(iso) - _dt.datetime(2000, 1, 1)).total_seconds()
    return float(days_since_j2000(t, "seconds since 2000-01-01 00:00:00",
                                  "proleptic_gregorian"))


def test_sin_solar_elevation_points():
    """``sin h`` at seven check points (both hemispheres, polar day and night, 1958 and 2049)
    equals the low-precision Almanac formulas in float64 to 1e-12, in Python and through the
    compiled code, and the two are equal bit for bit.

    Mutants: ``lam_s = TWO_PI * frac - E`` -> red; the obliquity without its ``n`` term -> red;
    the longitude counted positive west -> red.  (``frac = n - floor(n)`` shifts ``lam_s`` by a
    whole turn and leaves ``sin h`` unchanged to rounding: an equivalent mutant.)"""
    sin_h = _compiled()["sin_h"]
    for iso, lon, lat, want in CHECK_POINTS:
        n = _n_at(iso)
        got = dvm.sin_solar_elevation(n, lon, lat)
        assert abs(got - want) <= 1e-12, (iso, got, want)
        compiled = float(sin_h(n, lon, lat))
        assert np.float64(compiled).tobytes() == np.float64(got).tobytes(), (iso, compiled, got)
    assert dvm.D2R == math.pi / 180.0 and dvm.TWO_PI == 2.0 * math.pi
    assert dvm.GAMMA == 1.0 - 2.0 * np.finfo(np.float64).eps


#: (h_c, last switching day, first switching day after) at 79° N, 12° E, winter 2009/10
_SWITCH_TABLE = [(0.0, "2009-10-21", "2010-02-20"), (-6.0, "2009-11-09", "2010-02-02"),
                 (-12.0, "2009-12-10", "2010-01-01")]


def _longest_gap(days):
    best = None
    for a, b in zip(days[:-1], days[1:]):
        gap = (b - a).days
        if gap > 1 and (best is None or gap > best[2]):
            best = (a, b, gap)
    return best


def test_switching_calendar_at_79n():
    """Sampled every 60 s at 79° N, 12° E from 2009-10-01 to 2010-03-01 (the solar time
    argument of an axis ``seconds since 2009-10-01`` in the proleptic Gregorian calendar), the
    kernel of ``solar_switch`` switches on the days of the published winter calendar: the last
    switching day before the polar night and the first after it, for ``h_c = 0, -6, -12``
    degrees, to +-1 day (``sin_h_c`` from the module's run constants).

    Mutant: ``sin_h_c = sin(h_c)`` with ``h_c`` in degrees -> red."""
    day_flags = _compiled()["day_flags"]
    step = 60.0
    n_days = (_dt.date(2010, 3, 1) - _dt.date(2009, 10, 1)).days
    per_day = int(86400 / step)
    t = np.arange(n_days * per_day + 1, dtype=np.float64) * step
    n = days_since_j2000(t, "seconds since 2009-10-01 00:00:00", "proleptic_gregorian")
    first = _dt.date(2009, 10, 1)
    for h_c, last, again in _SWITCH_TABLE:
        module = dvm.DielMigration.parse_config(_section(h_c=h_c))
        flags = day_flags(n, 12.0, 79.0, module._constants()["sin_h_c"])
        days = [first + _dt.timedelta(days=d) for d in range(n_days)
                if flags[d * per_day:(d + 1) * per_day + 1].any()
                and not flags[d * per_day:(d + 1) * per_day + 1].all()]
        gap = _longest_gap(days)
        assert gap is not None, (h_c, "no polar night without switching", days[:3])
        a, b, _ = gap
        assert abs((a - _dt.date.fromisoformat(last)).days) <= 1, (h_c, a)
        assert abs((b - _dt.date.fromisoformat(again)).days) <= 1, (h_c, b)


# ---------------------------------------------------------------------------
# 2. the band velocity
# ---------------------------------------------------------------------------

#: sqrt(2·A_z·dt_sub) with A_z = 1e-2 m²/s and dt_sub = 60 s
_KICK_STEP = math.sqrt(2.0 * 1.0e-2 * 60.0)


def _one_substep(z0, band, xi):
    """``(z, status, reason)`` of one sub-step of the Python reference with the normal ``xi``:
    the kick folded into the column [0, 300] m, then the term of ``fixed_band`` (0.02 m/s down,
    0.005 m/s up) at the folded depth, the surface outcome ``to_surfaced``."""
    module = dvm.DielMigration.parse_config(
        {"rule": "fixed_band", "w_down": 0.02, "w_up": 0.005, "band": list(band)})
    c = module._constants()

    def w_of(i, k, z_refl, zb):
        return dvm.w_fixed_band(z_refl, 60.0, 0.0, zb, c["w_down"], c["w_up"], c["band_t"],
                                c["band_b"])

    z, status, reason = cr.column_step(
        alive=[True], z=[z0], z_bot=[300.0], nn=[0], pid_offset=0, seed=1, real_id=0, g=0,
        n_sub=1, dt_sub=60.0, kick=True, zlevel=True, has_field=False, az_field=None,
        az_const=1.0e-2, z_levels=None, z_top=0.0, top=cr.TOP["to_surfaced"],
        bed=cr.BED["to_settled"], w_of=w_of, xi_of=lambda i, k: xi)
    return float(z[0]), int(status[0]), int(reason[0])


def test_band_velocity_rows(tmp_path):
    """One sub-step with the kick ``sqrt(2·A_z·dt_sub)·xi`` (``A_z = 1e-2``, ``dt_sub = 60 s``)
    and asymmetric speeds (0.02 m/s down, 0.005 m/s up): from 50 m on the band [50, 50] with
    ``xi = +1`` the particle ends at 50.79544511501 m; from 0.3 m on the band [0, 0] with ``xi
    = -1`` (the kick folded at the surface) at 0.49544511501 m, ALIVE under ``to_surfaced``;
    both to 1e-12 m.  The compiled column driver of ``fixed_band`` with the kick and the
    real draws equals the Python reference (term at the folded depth, the swimming step not
    folded) on 64 particles over 4 sub-steps to 1e-12 m.

    Mutants: ``w_down`` and ``w_up`` swapped -> red; the term at ``z_k`` instead of
    ``z_refl`` (the driver's template) -> red; the swimming step folded with the kick -> red."""
    z, status, reason = _one_substep(50.0, (50.0, 50.0), +1.0)
    assert abs(z - 50.79544511501) <= 1e-12, z
    assert (status, reason) == (0, 0)
    z, status, reason = _one_substep(0.3, (0.0, 0.0), -1.0)
    assert abs(z - 0.49544511501) <= 1e-12, z
    assert (status, reason) == (0, 0)
    assert 0.3 - _KICK_STEP < 0.0                      # the kick alone crosses the surface

    module = dvm.DielMigration.parse_config(
        {"rule": "fixed_band", "w_down": 0.02, "w_up": 0.005, "band": [50.0, 50.0]})
    driver, consts = _column_driver(module, tmp_path / "drv")
    z0 = np.concatenate([np.linspace(0.05, 2.0, 16), np.linspace(45.0, 55.0, 32),
                         np.linspace(296.0, 299.9, 16)])
    bed = np.full(z0.size, 300.0)
    with np.errstate(over="ignore"):    # uint64 wrap-around of the draws, without the JIT
        got, status, _ = _drive(driver, consts, z0, bed, dt_sub=60.0, n_sub=4, kick=True,
                                az_const=1.0e-2)
    c = module._constants()

    def w_of(i, k, z_refl, zb):
        return dvm.w_fixed_band(z_refl, 60.0, 0.0, zb, c["w_down"], c["w_up"], c["band_t"],
                                c["band_b"])

    with np.errstate(over="ignore"):
        want, want_status, _ = cr.column_step(
            alive=np.ones(z0.size, bool), z=z0, z_bot=bed, nn=np.zeros(z0.size, np.int32),
            pid_offset=0, seed=7, real_id=0, g=3, n_sub=4, dt_sub=60.0, kick=True,
            zlevel=True, has_field=False, az_field=None, az_const=1.0e-2, z_levels=None,
            z_top=0.0, top=cr.TOP["to_surfaced"], bed=cr.BED["to_settled"],
            w_of=w_of)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    assert status.tolist() == want_status.tolist()


def test_band_edge_never_crossed(tmp_path):
    """200 000 random trials per ``dt_sub`` in (10, 60, 600/7, 3600/11) s at ``w = 0.01`` m/s,
    each starting within one sub-step's reach of a band edge on a column boundary: the band
    [0, 0] at the surface and the band clipped to a bed between 0.05 and 3981 m.  The step
    ``z + w·dt_sub`` crosses neither boundary (no ``z < 0``, no ``z > bed``) and stops within
    1e-14 m of the surface, through ``band_velocity`` in Python and through the compiled
    column driver of ``fixed_band`` (no kick, one sub-step, absorbing outcomes at both
    boundaries: no particle changes status).

    Mutant: ``GAMMA = 1.0`` -> red (thousands of crossings)."""
    module_surface = dvm.DielMigration.parse_config(
        {"rule": "fixed_band", "w_down": 0.01, "band": [0.0, 0.0]})
    module_bed = dvm.DielMigration.parse_config(
        {"rule": "fixed_band", "w_down": 0.01, "band": [1.0e9, 1.0e9]})
    surface, c_surface = _column_driver(module_surface, tmp_path / "surface")
    bed_driver, c_bed = _column_driver(module_bed, tmp_path / "bed")
    rng = np.random.default_rng(20261214)
    w = 0.01
    n_trials = 200000
    for dts in (10.0, 60.0, 600.0 / 7.0, 3600.0 / 11.0):
        reach = w * dts
        zs = rng.uniform(0.0, reach, n_trials)
        zs = zs[zs > 0.0]
        bots = 10.0 ** rng.uniform(-1.3, 3.6, n_trials)
        zb = bots - rng.uniform(0.0, 1.0, n_trials) * np.minimum(reach, bots)
        bv = dvm.band_velocity
        zn_s = np.array([z + bv(z, 0.0, 0.0, w, w, dts) * dts for z in zs.tolist()])
        zn_b = np.array([z + bv(z, b, b, w, w, dts) * dts
                         for z, b in zip(zb.tolist(), bots.tolist())])
        assert int(np.count_nonzero(zn_s < 0.0)) == 0, dts
        assert int(np.count_nonzero(zn_b > bots)) == 0, dts
        assert float(np.max(np.abs(zn_s))) < 1e-14, dts
        got_s, st_s, _ = _drive(surface, c_surface, zs, np.full(zs.size, 1.0e4), dt_sub=dts)
        got_b, st_b, _ = _drive(bed_driver, c_bed, zb, bots, dt_sub=dts)
        assert int(np.count_nonzero(st_s)) == 0 and int(np.count_nonzero(st_b)) == 0, dts
        assert float(np.max(np.abs(got_s))) < 1e-14, dts
        assert (got_b <= bots).all() and (got_s >= 0.0).all()
        np.testing.assert_array_equal(got_s, zn_s)
        np.testing.assert_array_equal(got_b, zn_b)


def test_isolume_band_rows():
    """The isolume band ``z* = ln(max(I0, 1e-12·I_pref)/I_pref)/k`` with the deadband and the
    clips: ``k = 0.1``, ``I_pref = e^-4``, ``I0 = 1``, deadband 5 m gives [35, 45] m (1e-9) and
    swimmers from 20, 60 and 40 m end at 35, 45 and 40 m after 400 sub-steps of 60 s at 0.01
    m/s (1e-9); ``I0 = 0`` with ``I_pref = 1e-3`` puts ``z*`` at -276.310211 m (1e-6, the
    floor) and the band at [0, 0]; ``z_max = 30`` gives [30, 30]; a 25 m column [25, 25];
    ``z_min = 30`` on a 25 m column [25, 25] (the column clip last).  The night fraction and the
    sunrise smoothing of Richards et al. (1996, Eq. 8) keep ``I0 >= I_zen·I_s``.

    Mutants: no ``1e-12·I_pref`` floor -> red (a domain error at ``I0 = 0``); the column clip
    before the ``[z_min, z_max]`` clip -> red (the ``z_min`` row)."""
    big = sys.float_info.max
    k, i_pref = 0.1, math.exp(-4.0)
    zt, zb = dvm.isolume_band(1.0, i_pref, k, 5.0, 0.0, big, 0.0, 300.0)
    assert abs(zt - 35.0) <= 1e-9 and abs(zb - 45.0) <= 1e-9, (zt, zb)
    for z0, end in ((20.0, 35.0), (60.0, 45.0), (40.0, 40.0)):
        z = z0
        for _ in range(400):
            z = z + dvm.band_velocity(z, zt, zb, 0.01, 0.01, 60.0) * 60.0
        assert abs(z - end) <= 1e-9, (z0, z)
    zt0, zb0 = dvm.isolume_band(0.0, 1e-3, k, 0.0, -1e9, big, -1e9, 300.0)
    assert abs(zt0 - (-276.310211)) <= 1e-6 and zb0 == zt0, (zt0, zb0)
    assert dvm.isolume_band(0.0, 1e-3, k, 0.0, 0.0, big, 0.0, 300.0) == (0.0, 0.0)
    assert dvm.isolume_band(1.0, i_pref, k, 5.0, 0.0, 30.0, 0.0, 300.0) == (30.0, 30.0)
    assert dvm.isolume_band(1.0, i_pref, k, 5.0, 0.0, big, 0.0, 25.0) == (25.0, 25.0)
    assert dvm.isolume_band(1.0, i_pref, k, 5.0, 30.0, big, 0.0, 25.0) == (25.0, 25.0)
    for s in (-1.0, -0.2, 0.0, 0.3, 1.0):
        tau = dvm.richards_tau(s, 1e-6, 1e-3)
        assert 1e-6 <= tau <= 1.0 + 1e-15, (s, tau)
    assert abs(dvm.richards_tau(1.0, 1e-6, 1e-3) - 1.0) < 1e-15
    assert abs(dvm.richards_tau(-1.0, 1e-6, 1e-3) - 1e-6) < 1e-9


def test_twilight_of_the_solar_light():
    """The clear-sky light falls through the twilight as measured: with 1.2e5 lux at the zenith
    and no night light, 2-5.2 lux at -6 degrees (3.5-2 lux in the Glossary of Meteorology, 5.2
    lux measured by others) and 0.008 lux at -12 degrees, both within a factor of 1.3; ``sin h``
    within 1 % above 5 degrees; the night value ``i_s = 1e-6`` within 1 % from -15 degrees down;
    never a jump: at the equator (15 degrees an hour) the depth of an isolume moves by less than
    70 m in 10 minutes at ``k = 0.04`` 1/m (187 m with ``richards_tau`` at ``eps = 1e-6``).  With ``eps`` above 0 the light is that of
    ``richards_tau`` bit for bit.  Mutants: the twilight falling twice as slowly -> red (the
    lux); ``richards_tau`` with ``eps = 1e-3`` or ``1e-6`` in its place -> red (the lux);
    ``eps`` not read -> red (the last lines)."""
    def tau(h, i_s=1e-6, eps=0.0):
        return dvm.solar_tau(math.sin(math.radians(h)), i_s, eps)
    assert 2.0 / 1.3 < 1.2e5 * tau(-6.0, 0.0) < 5.2 * 1.3
    assert 0.008 / 1.3 < 1.2e5 * tau(-12.0, 0.0) < 0.008 * 1.3
    for h in (5.0, 20.0, 60.0, 90.0):
        assert abs(tau(h) / math.sin(math.radians(h)) - 1.0) < 0.01, h
    for h in (-15.0, -18.0, -30.0, -90.0):
        assert 1e-6 <= tau(h) < 1.01e-6, h
    depth = [math.log(tau(0.25 * i)) / 0.04 for i in range(-120, 121)]
    assert (np.diff(depth) >= 0.0).all()
    assert max(b - a for a, b in zip(depth, depth[10:])) < 70.0
    for h in (-90.0, -12.0, 0.0, 45.0):
        s = math.sin(math.radians(h))
        assert dvm.solar_tau(s, 1e-6, 1e-3) == dvm.richards_tau(s, 1e-6, 1e-3)


def test_night_at_the_equator_is_night(tmp_path):
    """An animal that follows 1e-6 of the zenith light (about half the full moon) at the
    equator, equinox, swimming at 5 cm/s with ``k_c = 0.06`` 1/m: in the upper metre from an hour
    after sunset to an hour before sunrise, below 100 m from 8 to 16 h local time.  The log lines
    name ``i_s``, the twilight and the depths of the isolume; with ``epsilon: 1e-3`` they name
    ``epsilon``.  Mutants: ``eps = 1e-3`` in the kernel call, the former default -> red (91 m at
    20 h); the notes left out -> red."""
    n0 = _n_at("2010-03-21T12:00:00")
    z, track = 50.0, {}
    for i in range(24 * 6 * 2):
        t = i * 600.0
        for j in range(12):
            z += 50.0 * dvm.w_isolume(z, 50.0, 0.0, 300.0, 0.0, 0.0, n0 + (t + 50.0 * j) / 86400.0,
                                      0.05, 0.05, 1e-3, 1000.0, 1e-6, 0.0, 0.06, 0.0, 0.0, 1e9)
        track[12.0 + (t + 600.0) / 3600.0] = z
    # sunset at 18:07 and sunrise at 06:07 (the equation of time is 7 minutes)
    night = [v for h, v in track.items() if 19.2 <= h <= 29.0]
    assert len(night) > 55 and max(night) < 1.0, max(night)
    assert min(v for h, v in track.items() if 32.0 <= h <= 40.0) > 100.0
    for eps, words in (({}, "falling by a factor e per 0.017 of sin h in the twilight"),
                       ({"epsilon": 1e-3}, "smoothed at the horizon with epsilon 0.001")):
        section = {"rule": "isolume", "w_down": 0.05, "i_pref": 1e-3,
                   "light": {"source": "solar", "i_zen": 1000.0, **eps},
                   "attenuation": {"kind": "constant", "k_c": 0.06}}
        got, _ = _preflight(tmp_path, {"dvm": section})
        out = [x for x in got.plan.lines if x.startswith("  modules.dvm:       ")]
        assert out[0] == ("  modules.dvm:       light solar: i_zen 1000, night fraction i_s 1e-06, "
                          + words)
        assert out[1].endswith("1 m at -12 and 0 m at -18 degrees" if not eps else
                               "114 m at -12 and 105 m at -18 degrees"), out


# ---------------------------------------------------------------------------
# 3. the configuration
# ---------------------------------------------------------------------------

_SPEED_VALID = "valid: a finite number of m/s in [1e-05, 0.3]"
_BAND_VALID = "valid: [z_t, z_b] in m with 0 <= z_t <= z_b"
_FIXED_KEYS = "valid: rule, w_down, w_up, band"


def _without(base, *keys, **settings):
    def build():
        out = _section(base)
        out.update(settings)
        for key in keys:
            out.pop(key)
        return out
    return build


def _with_light(**light):
    def build():
        out = _section("isolume")
        out["light"] = dict(light)
        return out
    return build


_REFUSALS = [
    ("no_speed", _without("solar_switch", "w_down"),
     "w_down or w_up is required; " + _SPEED_VALID),
    ("speed_0", _without("solar_switch", w_down=0), "w_down: 0.0; " + _SPEED_VALID),
    ("speed_1e-6", _without("solar_switch", w_down=1e-6), "w_down: 1e-06; " + _SPEED_VALID),
    ("speed_0.5", _without("solar_switch", w_up=0.5), "w_up: 0.5; " + _SPEED_VALID),
    ("speed_true", _without("solar_switch", w_down=True), "w_down: True; " + _SPEED_VALID),
    ("band_reversed", _without("solar_switch", day_band=[150.0, 100.0]),
     "day_band: [150.0, 100.0]; " + _BAND_VALID),
    ("band_negative", _without("solar_switch", night_band=[-1.0, 10.0]),
     "night_band: [-1.0, 10.0]; " + _BAND_VALID),
    ("band_three", _without("solar_switch", day_band=[1, 2, 3]),
     "day_band: [1, 2, 3]; " + _BAND_VALID),
    ("h_c_-20", _without("solar_switch", h_c=-20),
     "h_c: -20.0; valid: a finite number of degrees in [-18, 10]"),
    ("rule_unknown", _without("solar_switch", rule="lunar"),
     "rule: 'lunar'; valid: solar_switch, isolume, fixed_band"),
    ("no_i_pref", _without("isolume", "i_pref"),
     "i_pref is required with rule isolume; valid: a finite number > 0"),
    ("no_light", _without("isolume", "light"),
     "light is required with rule isolume; valid: a mapping with source (solar, swr or par0) "
     "and its keys"),
    ("no_light_source", _with_light(i_zen=1.0),
     "light.source is required with rule isolume; valid: solar, swr, par0"),
    ("source_unknown", _with_light(source="moon", i_zen=1.0),
     "light.source: 'moon'; valid: solar, swr, par0"),
    ("source_swr_solar_keys", _with_light(source="swr", i_zen=1.0),
     "light: unknown key i_zen; valid: source, stream, units, f_par"),
    ("source_par0_solar_keys", _with_light(source="par0", i_zen=1.0),
     "light: unknown key i_zen; valid: source, stream, units"),
    ("source_swr_no_stream", _with_light(source="swr", f_par=0.43),
     "light.stream is required; valid: the name of an entry of data.aux_streams"),
    ("attenuation_chl_no_stream",
     _without("isolume", attenuation={"kind": "chl", "k_w": 0.04, "a_chl": 0.03}),
     "attenuation.stream is required; valid: the name of an entry of data.aux_streams"),
    ("no_i_zen", _with_light(source="solar"),
     "light.i_zen is required; valid: a finite number > 0"),
    ("attenuation_unknown", _without("isolume", attenuation={"kind": "kd490"}),
     "attenuation.kind: 'kd490'; valid: constant, chl"),
    ("k_c_3", _without("isolume", attenuation={"kind": "constant", "k_c": 3}),
     "attenuation.k_c: 3.0; valid: a finite number of 1/m in [0.02, 2]"),
    ("i_s_1", _with_light(source="solar", i_zen=1.0, i_s=1),
     "light.i_s: 1.0; valid: a finite number in [0, 1)"),
    ("epsilon_0", _with_light(source="solar", i_zen=1.0, epsilon=0),
     "light.epsilon: 0.0; valid: a finite number > 0"),
    ("z_max_above_z_min", _without("isolume", z_min=50, z_max=40),
     "z_max: 40.0 is shallower than z_min 50.0; valid: z_max >= z_min, or null (the local bed)"),
    ("light_unknown", _with_light(source="solar", i_zen=1.0, colour="blue"),
     "light: unknown key colour; valid: source, i_zen, i_s, epsilon"),
    ("fixed_no_band", _without("fixed_band", "band"),
     "band is required with rule fixed_band; " + _BAND_VALID),
    ("fixed_day_band", _without("fixed_band", day_band=[0.0, 10.0]),
     "day_band: a key of rule solar_switch, not of rule fixed_band; " + _FIXED_KEYS),
    ("fixed_dt_switch", _without("fixed_band", dt_switch=600.0),
     "dt_switch: a key of rule solar_switch, isolume, not of rule fixed_band; " + _FIXED_KEYS),
    ("dt_switch_0.5", _without("solar_switch", dt_switch=0.5),
     "dt_switch: 0.5; valid: a finite number of seconds >= 1"),
    ("unknown_key", _without("solar_switch", speed=1.0),
     "unknown key speed; valid: rule, w_down, w_up, day_band, night_band, h_c, dt_switch"),
]


@pytest.mark.parametrize("name, build, message", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_config_refusals(name, build, message, tmp_path):
    """Each refusal of the section from the configured entry (``load_config``, ``kelp info``
    and ``kelp run`` raise it), naming the key and the valid values.

    Mutant per row: the check dropped -> red (the row's config accepted, or refused later with
    another message)."""
    for text in _refused(tmp_path, {"dvm": build()}):
        assert text == f"modules.dvm: {message}", text


def test_config_canonical(tmp_path):
    """Each rule's canonical config fills its defaults (``w_up = w_down``, ``h_c = 0``,
    ``dt_switch = 600``, ``i_s = 1e-6``, ``epsilon`` not set, ``attenuation = {kind: constant,
    k_c: 0.04}``, ``deadband = 0``, ``z_min = 0``, ``z_max = None``), as JSON values (floats,
    lists); ``w_down`` alone sets ``w_up`` and ``w_up`` alone sets ``w_down``; ``attenuation``
    null or without ``k_c`` takes the defaults; reverse migration (a day band above the night
    band) is accepted; NumPy numbers through ``parse_config``.

    Mutant: ``w_up`` defaulting to a constant -> red."""
    def canonical(section, name):
        cfg = _load(tmp_path, {"dvm": section}, name=name)
        return registry.resolve_config(cfg).modules[0].config

    assert canonical(_section(w_down=0.02), "a.yaml") == {
        "rule": "solar_switch", "w_down": 0.02, "w_up": 0.02, "day_band": [100.0, 150.0],
        "night_band": [0.0, 30.0], "h_c": 0.0, "dt_switch": 600.0}
    only_up = _section()
    only_up.pop("w_down")
    only_up["w_up"] = 0.03
    got = canonical(only_up, "b.yaml")
    assert (got["w_down"], got["w_up"]) == (0.03, 0.03)
    assert canonical({**ISOLUME, "w_down": 0.004}, "c.yaml") == {
        "rule": "isolume", "w_down": 0.004, "w_up": 0.004, "i_pref": 5.0e-3,
        "light": {"source": "solar", "i_zen": 1.0, "i_s": 1.0e-6, "epsilon": None},
        "attenuation": {"kind": "constant", "k_c": 0.04}, "deadband": 0.0, "z_min": 0.0,
        "z_max": None, "dt_switch": 600.0}
    for attenuation in (None, {"kind": "constant"}, {"k_c": 0.04}):
        got = canonical({**ISOLUME, "attenuation": attenuation}, "d.yaml")
        assert got["attenuation"] == {"kind": "constant", "k_c": 0.04}
    got = canonical({**ISOLUME, "z_max": 400, "z_min": 10, "deadband": 2}, "e.yaml")
    assert (got["z_min"], got["z_max"], got["deadband"]) == (10.0, 400.0, 2.0)
    assert canonical(dict(FIXED), "f.yaml") == {"rule": "fixed_band", "w_down": 0.01,
                                                "w_up": 0.01, "band": [50.0, 80.0]}
    reverse = canonical(_section(day_band=[0.0, 20.0], night_band=[50.0, 80.0], h_c=-12,
                                 w_up=0.005), "g.yaml")
    assert (reverse["day_band"], reverse["night_band"]) == ([0.0, 20.0], [50.0, 80.0])
    assert (reverse["h_c"], reverse["w_up"]) == (-12.0, 0.005)
    default_rule = _section()
    default_rule.pop("rule")
    assert canonical(default_rule, "h.yaml")["rule"] == "solar_switch"
    inst = dvm.DielMigration.parse_config({"rule": "fixed_band", "w_down": np.float32(0.25),
                                           "band": [np.int64(0), np.float64(5.0)]})
    cfg = inst.canonical_config()
    assert type(cfg["w_down"]) is float and cfg["band"] == [0.0, 5.0]
    assert all(type(v) is float for v in cfg["band"])


# ---------------------------------------------------------------------------
# 4. the declaration and the capability rows
# ---------------------------------------------------------------------------

_GEO = ("z_refl", "dt_sub", "z_top", "z_bot", "lon_geo", "lat_geo", "n_j2000")
_KERNELS = {
    "solar_switch": KernelSpec(
        "vertical_velocity", dvm.w_solar_switch,
        _GEO + ("const.w_down", "const.w_up", "const.day_t", "const.day_b", "const.night_t",
                "const.night_b", "const.sin_h_c"), ("dw",), needs_geo_pos=True),
    "isolume": KernelSpec(
        "vertical_velocity", dvm.w_isolume,
        _GEO + ("const.w_down", "const.w_up", "const.i_pref", "const.i_zen", "const.i_s",
                "const.eps", "const.k_c", "const.deadband", "const.z_min", "const.z_max"),
        ("dw",), needs_geo_pos=True),
    "fixed_band": KernelSpec(
        "vertical_velocity", dvm.w_fixed_band,
        ("z_refl", "dt_sub", "z_top", "z_bot", "const.w_down", "const.w_up", "const.band_t",
         "const.band_b"), ("dw",)),
}


@pytest.mark.parametrize("rule", list(RULES))
def test_declaration_and_capability(rule, tmp_path):
    """Name, version and id 33 (``kelp.api.ids``); no property; writes ``velocity.vertical``
    only; default boundaries and no proposals; no random stream; one ``vertical_velocity``
    kernel per rule with exactly its inputs (``needs_geo_pos`` and ``n_j2000`` for the two
    solar rules, neither for ``fixed_band``), every kernel in ``KERNEL_FUNCTIONS``; refused in
    2-D (row ``dvm_2d``), with RK45 (row ``rk45``), on the NEMO C-grid in 3-D and backward
    (``mode.time_dir: -1``, from ``kelp run`` too); allowed on FESOM-C sigma (row
    ``dvm_sigma``) and on FESOM2, FESOM 1.4 and HEALPix z-levels; the table of
    ``docs/capabilities.md`` is the rendered one.

    Mutants: the ``dvm_sigma`` row after ``fesomc_sigma`` -> red; ``BackwardPolicy.ALLOW`` ->
    red."""
    from kelp.api.ids import BUILTIN_MODULE_IDS
    assert BUILTIN_MODULE_IDS["dvm"] == 33 == dvm.MODULE_ID
    assert registry.BUILTIN_MODULES["dvm"] == "kelp.modules.dvm:DielMigration"
    resolved = registry.resolve_config(_load(tmp_path, {"dvm": _section(rule)}))
    m, = resolved.modules
    assert (m.name, m.version, m.module_id) == ("dvm", "1", 33)
    assert m.properties == ()
    assert m.writes == frozenset({"velocity.vertical"}) and m.reads == frozenset()
    assert m.kernels == (_KERNELS[rule],)
    assert all(k.function in dvm.KERNEL_FUNCTIONS for k in m.kernels)
    assert {dvm.w_solar_switch, dvm.w_isolume, dvm.w_fixed_band} <= set(dvm.KERNEL_FUNCTIONS)
    assert dict(m.rng_streams) == {}
    assert m.backward is BackwardPolicy.REFUSE
    assert m.optional.get("boundaries", Boundaries()) == Boundaries()
    assert tuple(m.optional.get("proposals", ())) == ()
    assert m.capability.row_id == "default"
    assert not resolved.needs_reasons

    for text in _refused(tmp_path, {"dvm": _section(rule)}, three_d=False, name="2d.yaml"):
        assert text.endswith("row 'dvm_2d': diel migration needs a 3-D run "
                             "(mode.Fdrift3D: true)"), text
    for text in _refused(tmp_path, {"dvm": _section(rule)}, integrator="rk45", name="r.yaml"):
        assert "row 'rk45'" in text, text
    for text in _refused(tmp_path, {"dvm": _section(rule)}, time_dir=-1.0, name="b.yaml"):
        assert text == ("modules.dvm: backward tracking refused by the module (backward "
                        "policy refuse)"), text
    cfg = _load(tmp_path, {"dvm": _section(rule)}, mesh_type="fesomc", name="s.yaml")
    assert registry.resolve_config(cfg).modules[0].capability.row_id == "dvm_sigma"
    facts = capabilities.RunFacts(backend="numba", mesh="side", vertical="z_level",
                                  integrator="rk2", diffusion="off", composition=None,
                                  time_dir=1.0)
    row = capabilities.verdict(facts, "dvm")
    assert row.row_id == "side_3d_dvm" and row.allowed
    for mesh in ("fesom2", "fesom14", "healpix"):
        row = capabilities.verdict(
            capabilities.RunFacts(backend="numba", mesh=mesh, vertical="z_level",
                                  integrator="rk4", diffusion="off", composition=None,
                                  time_dir=1.0), "dvm")
        assert row.row_id == "default" and row.allowed
    ids = [r.row_id for r in capabilities.ROWS]
    assert ids.index("dvm_2d") < ids.index("fesomc_sigma")
    assert ids.index("dvm_sigma") < ids.index("fesomc_sigma")
    text = (Path(__file__).parents[1] / "docs" / "capabilities.md").read_text()
    block = text.split("do not edit by hand -->", 1)[1].split("<!-- end of capability-matrix",
                                                              1)[0]
    assert block.strip() == capabilities.render_markdown().strip()


def test_calendar_names_match_the_solar_time(tmp_path):
    """The module's own calendar table (it may not import the engine) equals the solar time's
    ``CALENDAR_MAPPINGS``; the preflight compares names lower-case (``NOLEAP``, ``Gregorian``
    accepted, with their mapping in the run constant ``calendar_mapping``).

    Mutant: the calendar name compared as written -> red on ``NOLEAP``."""
    assert dict(dvm.CALENDAR_MAPPINGS) == dict(CALENDAR_MAPPINGS)
    for calendar, code in (("NOLEAP", 1.0), ("Gregorian", 0.0), ("360_DAY", 2.0)):
        got, _ = _preflight(tmp_path, {"dvm": _section()}, calendar=calendar)
        assert got.modules[0].preflight.constants["calendar_mapping"] == code


# ---------------------------------------------------------------------------
# 5. the preflight
# ---------------------------------------------------------------------------

def _guards(got):
    pf = got.modules[0].preflight if len(got.modules) == 1 else \
        next(m.preflight for m in got.modules if m.name == "dvm")
    return pf, {g.name: g for g in pf.substep_guards}


def test_preflight_guards(tmp_path, capsys):
    """The sub-step count is ``max(N_Az, ceil(|dt| / (0.5·Δz_min / max(w_down, w_up))),
    ceil(|dt| / dt_switch))``, ``Δz_min`` the thinnest full wet layer of the whole column:
    on the interfaces [0, 5, 10, 20, 50, 100, 300] m at 0.01 m/s and ``dt = 3600 s``,
    ``solar_switch`` and ``fixed_band`` get 15 (the layer term), ``dt_switch: 100`` 36; a bed
    0.3 m below the interface at 100 m counts no layer of 0.3 m (15); the bands deep in the
    column give 15 too; on 50 m layers at 1e-3 m/s ``solar_switch`` gets 6 (the switch term)
    and ``fixed_band`` 1 without a switch guard; the outer-step guard ``layer crossing per
    step`` warns; on a sigma column ``Δz_min = min|Δσ|·median(depth)``; with buoyancy (1e-3
    m/s and the kick) the run takes DVM's 15 and buoyancy's sub-step warning disappears; with
    the kick and ``az_dt_sub_max: 60`` the run takes 60.  ``kelp info`` prints the column step
    and the warning, and ``run_tracking`` writes ``column_n_sub = 15``.

    Mutants: ``Δz_min`` over the band range -> red (the deep bands); the switch guard also for
    ``fixed_band`` -> red (the 50 m layers); the factor 0.5 dropped -> red."""
    detail = "0.5·Δz_min / max(w_down, w_up) = 0.5·5 m / 0.01 m/s"
    got, warned = _preflight(tmp_path, {"dvm": _section()})
    pf, guards = _guards(got)
    assert got.plan.n_sub == 15 and pf.n_sub == 1
    assert guards == {"layer crossing": SubstepGuard("layer crossing", 250.0, "set", detail),
                      "switch timing": SubstepGuard("switch timing", 600.0, "set",
                                                    "dt_switch = 600 s")}
    why = f"{detail}; {START_DEPTH_TEXT}"
    assert pf.outer_guards == (OuterGuard("layer crossing per step", 250.0, why),)
    outer = [t for t in warned if "outer-step guard" in t]
    assert outer == [f"modules.dvm: the outer-step guard 'layer crossing per step' ({why}) "
                     "needs |dt| <= 250 s; the run's dt is 3600 s; a dt of at most 250 s that "
                     "fits the records satisfies it (more sub-steps do not help); a second run with "
                     "half the present step shows whether the result needs it"]
    got, _ = _preflight(tmp_path, {"dvm": _section("fixed_band")})
    pf, guards = _guards(got)
    assert got.plan.n_sub == 15 and set(guards) == {"layer crossing"}
    got, _ = _preflight(tmp_path, {"dvm": _section(dt_switch=100.0)})
    assert got.plan.n_sub == 36
    got, _ = _preflight(tmp_path, {"dvm": _section()}, depth=100.3)
    assert got.plan.n_sub == 15
    got, _ = _preflight(tmp_path, {"dvm": _section(day_band=[200.0, 250.0],
                                                   night_band=[150.0, 160.0])})
    assert got.plan.n_sub == 15
    got, _ = _preflight(tmp_path, {"dvm": _section("fixed_band", band=[150.0, 250.0])})
    assert got.plan.n_sub == 15
    # thick layers and a slow swimmer: the switch term decides for the solar rules only
    got, _ = _preflight(tmp_path, {"dvm": _section(w_down=1e-3)}, z_levels=Z_50)
    pf, guards = _guards(got)
    assert got.plan.n_sub == 6 and guards["layer crossing"].dt_sub_max == 25000.0
    got, _ = _preflight(tmp_path, {"dvm": _section("isolume", w_down=1e-3)}, z_levels=Z_50)
    assert got.plan.n_sub == 6
    got, _ = _preflight(tmp_path, {"dvm": _section("fixed_band", w_down=1e-3)}, z_levels=Z_50)
    pf, guards = _guards(got)
    assert got.plan.n_sub == 1 and set(guards) == {"layer crossing"}
    # asymmetric speeds: the faster one
    got, _ = _preflight(tmp_path, {"dvm": _section("fixed_band", w_down=0.002, w_up=0.01)})
    assert got.plan.n_sub == 15
    got, _ = _preflight(tmp_path, {"dvm": _section("fixed_band", w_down=0.01, w_up=0.002)})
    assert got.plan.n_sub == 15
    # with buoyancy and the kick: buoyancy's sub-step warning goes with DVM's sub-steps
    buoy = {"w_sink": {"source": "constant", "value": 1e-3}, "surface_outcome": "clamp_alive",
            "bed_outcome": "clamp_alive"}
    _, warned = _preflight(tmp_path, {"buoyancy": buoy}, diffusion=KICK)
    assert [t for t in warned if "modules.buoyancy: the sub-step guard" in t]
    got, warned = _preflight(tmp_path, {"buoyancy": buoy, "dvm": _section("fixed_band")},
                             diffusion=KICK)
    assert got.plan.n_sub == 15
    assert not [t for t in warned if "modules.buoyancy: the sub-step guard" in t], warned
    got, _ = _preflight(tmp_path, {"dvm": _section()},
                        diffusion={**KICK, "az_dt_sub_max": 60.0})
    assert got.plan.n_sub == 60

    # a sigma column: Δz_min = min|Δσ|·median(depth) = 0.1·20 m
    from tests.test_buoyancy_runs import _sigma_config, _sigma_file
    from tests.test_fesomc_w_contract import SIG_U
    sigma_data = _sigma_file(tmp_path / "fesomc.nc", [0.0] * 4)
    dz = float(np.abs(np.diff(SIG_U)).min()) * 20.0
    want = math.ceil(600.0 / (0.5 * dz / 0.004))
    assert want == 3
    cfg = _sigma_config(tmp_path / "sigma", sigma_data, [(5.0, 0.0, 5.0)], dt=600.0, n_steps=1,
                        modules={"dvm": _section("fixed_band", w_down=0.004)})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    assert (f"  Column step:       N_sub {want}, dt_sub 200 s, 1 vertical velocity term"
            in out.splitlines()), out

    # the configured entry: kelp info and a run
    mesh, data = cm.column_files(tmp_path / "data", Z_STEP, t0=EPOCH)
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows([2.0, 60.0]), dt=DT,
                           n_steps=1, modules={"dvm": _section("fixed_band")},
                           diffusion={"az_enabled": False})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    lines = out.splitlines()
    assert "  Column step:       N_sub 15, dt_sub 240 s, 1 vertical velocity term" in lines
    assert any(line.startswith("  warning: modules.dvm: the outer-step guard 'layer crossing "
                               "per step'") for line in lines), out
    _run(cfg)
    from tests.test_modules_run import _global_attrs
    stored = _global_attrs(tmp_path / "run" / "out.nc")
    assert int(stored["column_n_sub"]) == 15 and int(stored["dvm_n_sub"]) == 15
    assert float(stored["column_dt_sub_s"]) == 240.0


@pytest.mark.parametrize("rule", list(RULES))
@pytest.mark.parametrize("axis", ["julian", "no_epoch"])
def test_calendar_refusals(rule, axis, tmp_path, capsys):
    """``solar_switch`` and ``isolume`` on a ``julian`` axis and on an axis without a calendar
    epoch are refused by the module's own preflight, with the key ``rule`` in the message
    (before the core's check of ``n_j2000``), by ``run_tracking`` before any output and by
    ``kelp info`` (exit 1); ``fixed_band``, which reads no time, runs on both axes.

    Mutant: the module's calendar check dropped (the core still refuses) -> red on the
    message."""
    kw = {"calendar": "julian", "t0": EPOCH} if axis == "julian" else {"time_units": "seconds"}
    mesh, data = cm.column_files(tmp_path / "data", Z_STEP, **kw)
    cfg = cm.column_config(tmp_path / "run", mesh, data, cm.seed_rows([2.0, 60.0]), dt=DT,
                           n_steps=1, modules={"dvm": _section(rule)},
                           diffusion={"az_enabled": False})
    if rule == "fixed_band":
        _run(cfg)
        assert (tmp_path / "run" / "out.nc").exists()
        return
    if axis == "julian":
        want = (f"modules.dvm: rule {rule}: time axis calendar 'julian' has no mapping to the "
                "solar time; valid: a time axis in standard, gregorian, proleptic_gregorian, "
                "noleap, 365_day, 360_day, all_leap, 366_day, or rule: fixed_band")
    else:
        want = (f"modules.dvm: rule {rule}: the solar time needs a time axis with a calendar "
                "epoch (units 'seconds since <date>'); valid: such a time axis, or rule: "
                "fixed_band")
    from kelp.tracking import run_tracking
    with pytest.raises(ValueError) as exc:
        run_tracking(load_config(str(cfg)))
    assert str(exc.value) == want
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["config.yaml", "seeds.dat"]
    rc, out, err = _info(cfg, capsys)
    assert rc == 1, (out, err)
    assert err.strip() == f"error: {want}", err


# ---------------------------------------------------------------------------
# 6. the attributes and kelp info
# ---------------------------------------------------------------------------

def test_attributes_and_info(tmp_path, capsys):
    """The ``dvm_*`` attributes per rule with their types (the run's ``N_sub``; the calendar
    mapping from the run constant; the light source and the attenuation for ``isolume`` only,
    ``h_c`` for ``solar_switch`` only), the core's ``column_n_sub`` and ``column_dt_sub_s``;
    written into the NetCDF and the Zarr store of a configured run with ``modules =
    "dvm:1"`` and no property variable; ``kelp info`` prints the module block, the column step,
    the solar time (solar rules only) and the attributes.

    Mutant: ``dvm_light_source`` written for ``solar_switch`` -> red."""
    want = {
        "solar_switch": {"dvm_rule": "solar_switch", "dvm_n_sub": 15, "dvm_h_c_deg": -6.0,
                         "dvm_calendar_mapping": "labels"},
        "isolume": {"dvm_rule": "isolume", "dvm_n_sub": 15, "dvm_light_source": "solar",
                    "dvm_attenuation": "constant", "dvm_calendar_mapping": "labels"},
        "fixed_band": {"dvm_rule": "fixed_band", "dvm_n_sub": 15},
    }
    for rule, attrs in want.items():
        section = _section(rule, h_c=-6) if rule == "solar_switch" else _section(rule)
        got, _ = _preflight(tmp_path, {"dvm": section}, calendar="noleap")
        mine = {k: v for k, v in got.plan.attributes.items() if k.startswith("dvm_")}
        assert mine == attrs, (rule, mine)
        assert {k: type(v) for k, v in mine.items()} == {k: type(v) for k, v in attrs.items()}
        assert got.plan.attributes["column_n_sub"] == 15
        assert got.plan.attributes["column_dt_sub_s"] == 240.0

    from tests.test_modules_run import _global_attrs
    mesh, data = cm.column_files(tmp_path / "data", Z_STEP, t0=EPOCH)
    for rule, output in (("solar_switch", "out.nc"), ("isolume", "out.zarr")):
        cfg = cm.column_config(tmp_path / rule, mesh, data, cm.seed_rows([2.0, 60.0]), dt=DT,
                               n_steps=2, modules={"dvm": _section(rule)},
                               diffusion={"az_enabled": False}, output=output)
        rc, out, err = _info(cfg, capsys)
        assert rc == 0, err
        lines = out.splitlines()
        for line in ("    dvm 1 (id 33)", "      properties:    none",
                     "      writes:        velocity.vertical", "      backward:      refuse",
                     "      capability:    allowed (row default)",
                     "  Column step:       N_sub 15, dt_sub 240 s, 1 vertical velocity term",
                     "  Solar time:        calendar proleptic_gregorian, mapping exact"):
            assert line in lines, (line, out)
        attr_line = next(line for line in lines if line.startswith("  Attributes:"))
        assert f"dvm_rule = '{rule}'" in attr_line and "dvm_n_sub = 15" in attr_line
        assert "dvm_calendar_mapping = 'exact'" in attr_line
        assert ("dvm_light_source" in attr_line) is (rule == "isolume")
        assert ("dvm_h_c_deg = 0" in attr_line) is (rule == "solar_switch")
        _run(cfg)
        stored = _global_attrs(tmp_path / rule / output)
        assert stored["modules"] == "dvm:1"
        assert stored["dvm_rule"] == rule and int(stored["dvm_n_sub"]) == 15
        assert stored["dvm_calendar_mapping"] == "exact"
        assert int(stored["column_n_sub"]) == 15
        assert float(stored["column_dt_sub_s"]) == 240.0
        assert ("dvm_light_source" in stored) is (rule == "isolume")
        assert ("dvm_h_c_deg" in stored) is (rule == "solar_switch")
        store = tmp_path / rule / output
        if output.endswith(".zarr"):
            import zarr
            names = set(zarr.open_group(str(store), mode="r").array_keys())
        else:
            import netCDF4
            with netCDF4.Dataset(str(store)) as ds:
                names = set(ds.variables)
        assert {"lon", "lat", "z"} <= names, names
        assert not [v for v in names if "dvm" in v or v in ("w_swim", "band")], names
    rc, out, err = _info(cm.column_config(tmp_path / "fixed", mesh, data,
                                          cm.seed_rows([2.0]), dt=DT, n_steps=1,
                                          modules={"dvm": _section("fixed_band")},
                                          diffusion={"az_enabled": False}), capsys)
    assert rc == 0, err
    assert "Solar time:" not in out and "Column step:" in out
