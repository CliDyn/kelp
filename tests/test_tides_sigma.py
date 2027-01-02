"""``modules.tides`` on the sigma layers of FESOM-C and FVCOM, in 2-D and in 3-D, and beside particles that sink.

On such layers the steps themselves keep the share of the water a particle has above it; the module adds the current and no
vertical speed of its own.  The atlas is made up and uniform; expected paths are worked out here."""
import numpy as np
import pytest

from kelp.core.particles import ParticleStatus
from kelp.numerics.tides import power_law_share, time_factors
from tests import _sigma_column as sc
from tests import _surface_drift_synth as sd
from tests import test_buoyancy_resuspend_sigma as sand
from tests._fvcom_files import DT, Case, write, write_fesomc
from tests._node_levels import generalized
from tests._tides_files import write_fes
from tests.test_sigma_modules import FLAT, GROUPS, _run, twins    # noqa: F401 (twins: a fixture)
from tests.test_fvcom_node_levels import _counts
from tests.test_tides_run import CONS, tides
from tests.test_tides_forces import atlas as one_wave, tide as one_tide

EAST = {"m2": 0.25 + 0.1j, "k1": -0.1 + 0.05j}
NORTH = {"m2": 0.02 - 0.05j, "k1": 0.03j}
ALIVE = int(ParticleStatus.ALIVE)
SPEED = 0.05                                    # of the model, eastward


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def bed(x):
    """20 m at 0 E, 400 m more per degree."""
    return 20.0 + 400.0 * np.asarray(x)


def level(t):
    """The sea level of the model (m), linear between the records."""
    return np.interp(t, DT * np.arange(5), 1.5 * np.sin(2 * np.pi * np.arange(5) / 4))


def tide(t):
    """The tide of the atlas ``t`` seconds after the first record, 25 February 2023."""
    days = float((np.datetime64("2023-02-25") - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D"))
    f = np.ravel(time_factors(CONS, days + t / 86400.0))
    return tuple(float(sum((z[c] * f[k]).real for k, c in enumerate(CONS))) for z in (EAST, NORTH))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("model,three_d,time_dir,integrator", [
    ("fesomc", True, 1.0, "rk2"), ("fesomc", True, -1.0, "rk4"), ("fesomc", False, 1.0, "rk4"),
    ("fvcom", True, 1.0, "rk4"), ("fvcom", False, 1.0, "rk2")])
def test_current_plus_tide_over_a_slope(tmp_path, model, three_d, time_dir, integrator):
    """The way is that of the sum, and the particle keeps its share of the water under a sea level that rises and falls.
    Mutants: the vertical speed of z-levels on top -> z is off by metres; no tide -> the way is off by a kilometre."""
    case = Case(nx=17, ny=9, bed=lambda x, y: bed(x), zeta=lambda x, y, t: level(t) + 0 * x,
                u=lambda x, y, s, t: SPEED + 0 * x, n_times=5)
    data = {"fesomc": write_fesomc, "fvcom": write}[model](tmp_path / "flow.nc", case)
    write_fes(tmp_path / "atlas", CONS, lambda c, x, y: EAST[c], lambda c, x, y: NORTH[c])
    share = np.array([0.1, 0.5, 0.9])
    start = 0.0 if time_dir > 0 else 4 * DT
    x0, y0 = 0.08, 0.04
    out = _run(tmp_path, "run", model, data, data,
               [(x0, y0, s * (bed(x0) + level(start)) if three_d else 0.0) for s in share], tides(tmp_path / "atlas"),
               steps=36, dt=300.0, integrator=integrator, three_d=three_d, z0b_min=0.0,
               mode={"time_dir": time_dir}, **({} if time_dir > 0 else {"start": 4}))
    lon, lat = sd.rk4_geo([x0], [y0], lambda t, x, y: tuple(
        time_dir * a for a in (SPEED + tide(start + time_dir * t)[0], tide(start + time_dir * t)[1])), 60.0, 180)
    off = np.hypot(*sd.local_m(float(lon[0]), float(lat[0]), out["lon"][:, -1], out["lat"][:, -1]))
    assert (out["status"] == ALIVE).all() and off.max() < 1.0
    assert abs(float(lon[0]) - x0) > 0.01
    if three_d:
        np.testing.assert_allclose(out["z"][:, -1], share * (bed(lon[0]) + level(start + time_dir * 3 * DT)), atol=0.01)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_levels_that_differ_from_node_to_node(tmp_path, time_dir):
    """FVCOM with layers of 5 m at the surface and at the bed and equal ones between: a particle keeps its layer and its
    place in it, so 14 m deep it stays at 14 m, and near the bed it keeps its height over it, while the tide carries it
    over a slope.  Mutants: the vertical speed of z-levels on top; the share of the water kept."""
    slope = lambda x: 100.0 + 2000.0 * np.asarray(x)
    case = Case(nx=17, ny=9, siglev=generalized, bed=lambda x, y: slope(x), u=lambda x, y, s, t: 0 * x, n_times=5)
    data = write(tmp_path / "flow.nc", case)
    write_fes(tmp_path / "atlas", CONS, lambda c, x, y: EAST[c], lambda c, x, y: 0j)
    x0 = 0.08
    out = _run(tmp_path, "run", "fvcom", data, data, [(x0, 0.04, z) for z in (14.0, slope(x0) - 7.0)],
               tides(tmp_path / "atlas"), steps=36, dt=300.0, integrator="rk4", mode={"time_dir": time_dir},
               **({} if time_dir > 0 else {"start": 4}))
    far = np.abs(out["lon"] - x0).max() * 2000.0
    assert far > 15.0 and (out["status"] == ALIVE).all()
    # the shares of the nodes are linear in a triangle, the 5 m are exact at its corners
    np.testing.assert_allclose(out["z"][0], 14.0, atol=0.05)
    np.testing.assert_allclose(out["z"][1], slope(out["lon"][1]) - 7.0, atol=0.05)


def test_the_stress_in_the_true_lowest_layer(tmp_path):
    """FVCOM with a lowest layer of 5 m in 160 m of water: the tide at the bed is that 2.5 m above it, not at half a
    twentieth of the water (4 m).  Mutant: the share of equal layers."""
    from tests.test_fvcom_reader import _config, _run as run
    case = Case(nx=11, ny=9, siglev=generalized, bed=lambda x, y: 157.0 + 100.0 * x, u=lambda x, y, s, t: 0.1 + 0 * x)
    data = write(tmp_path / "flow.nc", case)
    east = -0.1 + 0.3j
    module = one_wave(tmp_path / "atlas", "m2", east, 0j)
    days = float((np.datetime64("2023-02-25") - np.datetime64("2000-01-01T12:00")) / np.timedelta64(1, "D"))
    u = (east * np.ravel(time_factors(("m2",), days + 600.0 / 86400.0))[0]).real
    want, equal = (sand._tau(0.1 + power_law_share(above, 160.0) * u, 2.5) for above in (2.5, 4.0))
    assert abs(equal / want - 1.0) > 0.05
    lifted = []
    for factor in (0.98, 1.02):
        grains = {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-2}, "surface_outcome": "clamp_alive",
                               "bed_outcome": "to_settled",
                               "resuspend": {"rate": 1.0e4, "height": 1.0, "roughness": 4.0e-4,
                                             "critical_stress": float(factor * want)}}}
        config = _config(data, tmp_path, seeds=((0.03, 0.03, 160.0),), n_steps=2, modules={**grains, **module})
        with pytest.warns(UserWarning):
            run(config)
        lifted.append(int(_counts(config.data.output_path)["buoyancy_n_lifts"].max()))
    assert lifted == [1, 0]


def test_the_stress_on_the_bed_holds_the_tide(tmp_path):
    """Grains at rest in the lowest of ten layers of 30 m of water, 1.5 m above the bed in its middle: the stress is
    that of the model current and the share of the tide there.  Mutant: the tide of the mean over the depth."""
    data = sc.sigma_file(tmp_path / "flow.nc", 30.0, [0.0] * 4, u=[0.1] * 10)
    east, north = 0.2 + 0.3j, 0.4 - 0.1j
    module = one_wave(tmp_path / "atlas", "m2", east, north)
    u, v = one_tide(data, "m2", east, north, 600.0)
    share = power_law_share(1.5, 30.0)
    speed, whole = np.hypot(0.1 + share * u, share * v), np.hypot(0.1 + u, v)
    assert abs(whole / speed - 1.0) > 0.05 and speed > 0.15
    sand._assert_stress(tmp_path, sand._tau(speed, 1.5), data, 30.0, modules=module)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("group,model", [("film", "fesom2"), ("cells", "fvcom")])
def test_sinking_particles_in_the_tide(twins, group, model):    # noqa: F811
    """Plastic with a biofilm and sinking algae over a flat bed, in water that is the same everywhere: the tide carries
    them away and changes neither their depth nor what they carry.  Mutant: the rule against a second vertical speed
    without its exception -> refused."""
    folder = twins["folder"]
    seeds = [(0.03, 0.03, z) for z in (5.0, 15.0, 30.0, FLAT)]
    modules = {k: v for k, v in GROUPS[group].items() if k in ("biofouling", "regulated_sinking")}
    write_fes(folder / "atlas", CONS, lambda c, x, y: EAST[c], lambda c, x, y: NORTH[c])
    out = []
    for name, more in (("calm", {}), ("tide", tides(folder / "atlas"))):
        out.append(_run(folder, f"{group}_{name}", model, *twins[model], seeds, {**modules, **more}))
    calm, tide_ = out
    for name in ("z", "bf_a", "rs_s"):
        if name in calm:
            np.testing.assert_allclose(tide_[name], calm[name], rtol=1e-6, atol=1e-6, err_msg=name)
    assert np.ptp(calm["z"], axis=1).max() > 0.5
    assert np.abs(tide_["lon"][:, -1] - calm["lon"][:, -1]).min() * 111e3 > 200.0
