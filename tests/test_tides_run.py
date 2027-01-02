"""Configured runs with ``modules.tides`` over a synthetic FESOM2 mesh and a made-up atlas.

The expected paths come from the test's own integration (``tests/_surface_drift_synth.rk4_geo``) of the
current and of the sum of the constituents, whose factors in time are checked against other programs in
``tests/test_tides_arguments.py``.  Everything lies in ``tmp_path``."""
import io
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.engine.solar_time import days_since_j2000
from kelp.numerics.tides import time_factors
from tests import _oil_case as oc
from tests import _surface_drift_synth as sd
from tests._info_refusal import refusal as run_refusal
from tests._tides_files import write_fes, write_tpxo

H = sd.H
#: harmonic constants (m/s) of the uniform tide
EAST = {"m2": 0.5 * np.exp(-1j * np.radians(70.0)), "k1": 0.1 * np.exp(-1j * np.radians(200.0))}
NORTH = {"m2": 0.3 * np.exp(-1j * np.radians(160.0)), "k1": 0.05 * np.exp(-1j * np.radians(20.0))}
CONS = ("m2", "k1")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def tide(t, east=EAST, north=NORTH):
    """The uniform tide (m/s) at ``t`` seconds after 2005-01-01."""
    f = time_factors(CONS, float(days_since_j2000([t], sd.EPOCH, "standard")[0]))
    return tuple(float(sum((z[c] * f[k]).real for k, c in enumerate(CONS))) for z in (east, north))


def atlas(folder, scale=1.0, write=write_fes, **kw):
    return write(folder, CONS, lambda c, x, y: scale * EAST[c], lambda c, x, y: scale * NORTH[c], **kw)


def tides(folder, **kw):
    return {"tides": {"atlas": "fes2014", "path": str(folder), "constituents": list(CONS), **kw}}


def patch(tmp, u=0.0, v=0.0, *, hours=30, **kw):
    """The files of a patch of 1 x 1 degree around (10 E, 40 N)."""
    mesh = sd.fesom2_mesh(tmp / "data", lon0=9.5, lat0=39.5, nx=21, ny=21, step=0.05, **kw)
    return mesh, sd.fesom2_flow(tmp / "data" / "uv.nc", mesh, sd.hourly(hours), u, v,
                                None if "z_levels" not in kw else 0.0)


def go(folder, case, modules, *, seeds=((10.0, 40.0),), steps=288, dt=300.0, **kw):
    return sd.traj(sd.run(sd.config(folder, *case, modules=modules, streams=kw.pop("streams", None), dt=dt,
                                    n_steps=steps, seeds=list(seeds), **kw))["traj"])


def km(t, lon, lat):
    return np.hypot(*sd.local_m(lon, lat, float(t["lon"][0, -1]), float(t["lat"][0, -1]))) / 1e3


# --- the path ------------------------------------------------------------------------------

@pytest.mark.parametrize("integrator,near_m", [("rk4", 0.05), ("rk2", 1.0)])
def test_current_plus_tide_and_back(tmp_path, integrator, near_m):
    """24 h in a steady current and a uniform tide of two constituents: the end is that of the test's own
    integration, and the backward run comes back to the start.

    Mutants: the tide at the start of the step for every stage -> red; without ``time_dir`` -> red (the
    way back misses by kilometres); the phase with the other sign -> red."""
    case, folder = patch(tmp_path, 0.1, -0.05), atlas(tmp_path / "atlas")
    fwd = go(tmp_path / "f", case, tides(folder), integrator=integrator)
    lon, lat = sd.rk4_geo([10.0], [40.0], lambda t, x, y: tuple(a + b for a, b in zip((0.1, -0.05), tide(t))),
                          60.0, 1440)
    assert km(fwd, float(lon[0]), float(lat[0])) * 1e3 < near_m
    assert km(fwd, 10.0, 40.0) > 1.0
    end = (float(fwd["lon"][0, -1]), float(fwd["lat"][0, -1]))
    back = go(tmp_path / "b", case, tides(folder), integrator=integrator, seeds=[end], start=24, time_dir=-1.0)
    assert km(back, 10.0, 40.0) * 1e3 < near_m
    assert (fwd["tides_missing_steps"] == 0).all()
    # the recorded velocity is that of the last step: current plus tide
    u, v = tide(287 * 300.0)
    assert fwd["vel_u"][0, -1] == pytest.approx(0.1 + u, abs=1e-6)
    assert fwd["vel_v"][0, -1] == pytest.approx(-0.05 + v, abs=1e-6)


def test_an_atlas_that_changes_from_place_to_place(tmp_path):
    """The current is that of the place of the stage: 24 h in a tide whose strength and phase change along the
    way, against the test's own integration.  Mutant: the place of the start of the step for every stage -> red."""
    grow = lambda x: 1.0 + 0.5 * (x - 10.0)
    east = lambda c, x, y: grow(np.asarray(x)) * EAST[c]
    # nodes 5 degrees apart: linear between those at 10 E and 15 E, and from there to 5 E
    folder = write_fes(tmp_path / "atlas", CONS, east, lambda c, x, y: 0.4 * (np.asarray(y) - 40.0) * NORTH[c]
                       + NORTH[c])
    t = go(tmp_path / "a", patch(tmp_path, 0.1, -0.05), tides(folder), steps=48, dt=1800.0, seeds=[(10.1, 40.1)])

    def current(at, x, y):
        u, v = tide(at)
        return 0.1 + grow(x) * u, -0.05 + (1.0 + 0.4 * (y - 40.0)) * v
    lon, lat = sd.rk4_geo([10.1], [40.1], current, 60.0, 1440)
    assert km(t, float(lon[0]), float(lat[0])) * 1e3 < 1.0


def test_a_calendar_without_the_29th_of_february(tmp_path):
    """The date of the record counts: on the 1st of March of 2004 a ``noleap`` run has the tide of that day.
    Mutant: ``noleap`` read as the true calendar -> red (the tide of a day before)."""
    import xarray as xr
    mesh, data = patch(tmp_path, hours=60)
    ds = xr.load_dataset(data, decode_times=False)
    ds["time"].attrs.update(units="seconds since 2004-02-28 00:00:00", calendar="noleap")
    ds.to_netcdf(data)
    t = go(tmp_path / "a", (mesh, data), tides(atlas(tmp_path / "atlas")), steps=24, dt=3600.0, start=30)
    # 2004-03-01 06:00 is 1520.75 days after 2000-01-01 12:00
    first = time_factors(CONS, 1520.75)
    assert t["vel_u"][0, 0] == pytest.approx(sum((EAST[c] * first[k]).real for k, c in enumerate(CONS)), abs=1e-6)


def test_both_atlases_and_the_rotated_frame(tmp_path):
    """The other format of files and a run in the rotated frame give the same path.
    Mutant: the vector not turned into the frame of the mesh -> red (hundreds of metres)."""
    case = patch(tmp_path)
    ref = go(tmp_path / "a", case, tides(atlas(tmp_path / "fes")), steps=72)
    tpxo = go(tmp_path / "b", case, tides(atlas(tmp_path / "tpxo", write=write_tpxo), atlas="tpxo9_atlas"), steps=72)
    turned = go(tmp_path / "c", case, tides(tmp_path / "fes"), steps=72, rotation="fesom2")
    for other, near_m in ((tpxo, 0.5), (turned, 2.0)):
        assert km(other, float(ref["lon"][0, -1]), float(ref["lat"][0, -1])) * 1e3 < near_m


# --- what stays as it was ------------------------------------------------------------------

def test_a_tide_of_zero_changes_nothing(tmp_path):
    """The path of a run without the module, bit for bit."""
    case = patch(tmp_path, lambda t, x, y: 0.1 + 0.2 * (y - 40.0), 0.05)
    plain = go(tmp_path / "a", case, None, steps=48)
    still = go(tmp_path / "b", case, tides(atlas(tmp_path / "atlas", 0.0)), steps=48)
    for name in ("lon", "lat", "status", "vel_u"):
        assert np.array_equal(plain[name], still[name]), name
    assert "tides_missing_steps" not in plain


def test_land_of_the_atlas(tmp_path):
    """Where the atlas has no water the tide is 0, every step is counted and the particle goes on.
    Mutant: a particle without a value fails -> red."""
    folder = atlas(tmp_path / "atlas", lon=np.arange(0.0, 360.0, 1.0), lat=np.arange(-90.0, 90.1, 1.0),
                   dry=lambda x, y: (x > 9.0) & (x < 12.0))
    t = go(tmp_path / "a", patch(tmp_path, 0.01), tides(folder), seeds=[(10.2, 40.0), (9.7, 40.0)], steps=24)
    assert list(t["tides_missing_steps"]) == [24, 0]
    assert (t["status"] == 1).all()
    assert (t["lat"][0] == 40.0).all() and abs(t["lat"][1, -1] - 40.0) > 1e-4


def test_the_tide_of_the_nearest_water(tmp_path):
    """``on_missing: nearest``: a tide that is the same everywhere moves a particle over the land of the atlas as in open
    water; the steps are counted all the same, and the run says from how far the values come.  A mesh all over that land runs too."""
    axes = dict(lon=np.arange(0.0, 360.0, 0.25), lat=np.arange(30.0, 50.1, 0.25))
    case = patch(tmp_path, 0.01)
    wet = go(tmp_path / "wet", case, tides(atlas(tmp_path / "all", **axes)), seeds=[(10.3, 40.0)], steps=24)
    land = atlas(tmp_path / "some", dry=lambda x, y: (abs(x - 10.0) < 0.9) & (abs(y - 40.0) < 0.9), **axes)
    cfg = sd.config(tmp_path / "near", *case, modules=tides(land, on_missing="nearest"), streams=None, dt=300.0, n_steps=24,
                    seeds=[(10.3, 40.0)])
    # from 10.3 E to 11 E on 40 N, the nearest water of both corners
    assert "1 of 1 points without a value (there the tide of the nearest one, up to 60 km away)" in _info(cfg)
    out = sd.run(cfg)["traj"]
    near = sd.traj(out)
    assert list(near["tides_missing_steps"]) == [24] and sd.attrs(out)["tides_on_missing"] == "nearest"
    for name in ("lon", "lat"):
        np.testing.assert_allclose(near[name], wet[name], atol=1e-9)


def test_nearer_water_beyond_the_part_of_the_atlas(tmp_path):
    """The part of the atlas around the mesh has water in one corner only, and nearer water lies beyond its edge: that
    one is taken.  Mutant: the atlas read once, with the usual margin -> red."""
    def dry(x, y):
        corner = (abs(x - 8.5) < 0.1) & (abs(y - 38.5) < 0.1)
        return (abs(x - 10.0) < 2.2) & (abs(y - 40.0) < 2.2) & ~corner
    folder = atlas(tmp_path / "atlas", lon=np.arange(0.0, 360.0, 0.25), lat=np.arange(30.0, 50.1, 0.25), dry=dry)
    cfg = sd.config(tmp_path / "a", *patch(tmp_path, 0.01), modules=tides(folder, on_missing="nearest"), streams=None,
                    dt=300.0, n_steps=3, seeds=[(10.3, 40.0)])
    assert "up to 166 km away" in _info(cfg)            # 12.25 E 40 N; the corner is 227 km away


# --- with the older options ------------------------------------------------------------------

def test_with_wind_waves_and_diffusion(tmp_path):
    """The drifts add up; a random walk of equal draws moves the path with the tide by the same way.  A stream
    may have any name, that of the constants of an atlas too."""
    times = sd.hourly(12)
    case, folder = patch(tmp_path, 0.05), atlas(tmp_path / "atlas")
    axes = dict(lon=np.arange(9.0, 11.01, 0.5), lat=np.arange(39.0, 41.01, 0.5))
    streams = {"harmonic": sd.stream(sd.wind_file(tmp_path / "w.nc", times, 8.0, -6.0, **axes), sd.WIND_ROLES),
               "waves": sd.stream(sd.wave_file(tmp_path / "s.nc", times, 0.08, 0.06, **axes),
                                  {"ust0": "ust0", "vst0": "vst0"})}
    drift = {"windage": {"stream": "harmonic", "wind_factor": 0.02, "stokes_attribution": "fitted_without_stokes"},
             "stokes": {"stream": "waves"}}
    walk = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 5.0, "kh_meridional": 5.0, "seed": 3}}
    kw = dict(steps=60, streams=streams, numerics=walk)
    a = go(tmp_path / "a", case, drift, **kw)
    b = go(tmp_path / "b", case, {**drift, **tides(folder)}, **kw)
    lon, lat = sd.rk4_geo([10.0], [40.0], lambda t, x, y: tide(t), 60.0, 300)
    way = sd.local_m(10.0, 40.0, float(lon[0]), float(lat[0]))
    ends = [sd.local_m(10.0, 40.0, float(t["lon"][0, -1]), float(t["lat"][0, -1])) for t in (a, b)]
    # 5 h of a tide of 0.5 m/s; the metric of the two paths differs by some metres
    assert np.hypot(ends[1][0] - ends[0][0] - way[0], ends[1][1] - ends[0][1] - way[1]) < 10.0
    assert np.hypot(*way) > 1000.0


def test_with_velocities_on_the_elements(tmp_path):
    """The current of the elements by least squares, plus the tide."""
    mesh, _ = patch(tmp_path)
    data = sd.fesom2_flow(tmp_path / "data" / "elem.nc", mesh, sd.hourly(12), 0.1, -0.05, layout="elem")
    t = go(tmp_path / "a", (mesh, data), tides(atlas(tmp_path / "atlas")), steps=72, uv_interp="leastsq")
    lon, lat = sd.rk4_geo([10.0], [40.0], lambda t, x, y: tuple(a + b for a, b in zip((0.1, -0.05), tide(t))),
                          60.0, 360)
    assert km(t, float(lon[0]), float(lat[0])) * 1e3 < 0.05


def test_data_that_repeat_and_two_realizations(tmp_path):
    """Six hours of records four times over: the tide goes on with the clock of the run.  Both realizations
    get it.  Mutant: the time of the repeated record -> red."""
    mesh, data = patch(tmp_path, 0.1, -0.05, hours=7)
    cfg = sd.config(tmp_path / "a", mesh, data, modules=tides(atlas(tmp_path / "atlas")), streams=None, dt=300.0,
                    n_steps=288, seeds=[(10.0, 40.0)])
    doc = yaml.safe_load(cfg.read_text())
    doc["time"].update(on_exhausted="cycle", num_runs=2)
    cfg.write_text(yaml.safe_dump(doc))
    assert oc.kelp("run", cfg)[0] == 0
    lon, lat = sd.rk4_geo([10.0], [40.0], lambda t, x, y: tuple(a + b for a, b in zip((0.1, -0.05), tide(t))),
                          60.0, 1440)
    ends = [km(sd.traj(f), float(lon[0]), float(lat[0])) * 1e3 for f in sorted((tmp_path / "a").glob("out*.nc"))]
    assert len(ends) == 2 and max(ends) < 0.05


def test_a_particle_frozen_in_gets_no_tide(tmp_path):
    """Beside sea ice in two states: in dense ice the path has the bits of the run without tides, in the
    water the tide moves the particle.  Mutant: the module after the lock of the ice -> red."""
    from tests import _ice_strip as strip
    folder = atlas(tmp_path / "atlas")

    def go_ice(name, modules, conc, state):
        return strip.run(strip.strip_case(tmp_path / name, **strip.world_a(
            times=strip.daily(3), n_steps=48, dt=3600.0, mesh={"x_km": (0.0, 600.0),
                                                               "levels": (0.0, 50.0, 100.0)}, conc=conc, modules=modules,
            module={"initial_state": state})))
    a, b = (go_ice(n, m, 0.9, "ice") for n, m in (("ice", {}), ("ice_tide", tides(folder))))
    assert (b.state == strip.ICE).all()
    for name in ("lon", "lat", "z"):
        assert np.array_equal(a.t[name], b.t[name]), name
    assert (b.t["tides_missing_steps"] == 0).all()
    a, b = (go_ice(n, m, 0.05, "water") for n, m in (("water", {}), ("water_tide", tides(folder))))
    assert np.abs(a.x_km - b.x_km).max() > 1.0


# --- jobs, information, refusals -------------------------------------------------------------

def _info(cfg, code=0):
    """What ``kelp info`` prints, with its messages of an error; its exit code is ``code``."""
    from kelp.cli import main as cli
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert (cli.main(["info", str(cfg)]) or 0) == code, out.getvalue()
    return out.getvalue()


def test_attributes_and_info(tmp_path):
    """What the output and ``kelp info`` say: the atlas, its source, the constituents, the points without a
    value, a long step; no folder of the user in the output."""
    folder = atlas(tmp_path / "atlas")
    cfg = sd.config(tmp_path / "a", *patch(tmp_path), modules=tides(folder), streams=None, dt=7200.0, n_steps=3,
                    seeds=[(10.0, 40.0)], integrator="euler")
    text = _info(cfg)
    for part in ("Tides (modules.tides):", "FES2014", "constituents:  m2 k1", "0 of 1 points without a value",
                 "must not contain tides", "Lyard", "warning: modules.tides: the step of 7200 s is longer",
                 "a step of 3720 s or less"):
        assert part in text, part
    out = sd.run(cfg)["traj"]
    a = sd.attrs(out)
    assert (a["tides_atlas"], a["tides_constituents"]) == ("fes2014", "m2 k1")
    assert "Lyard" in a["tides_reference"] and a["velocity_add_modules"] == "tides"
    assert not any(str(folder) in str(v) for v in a.values())


def test_records_that_can_hold_a_tide(tmp_path):
    """Files with several records a day hold the tide of the model, if it has one, and the run would count it
    twice: ``kelp info`` and the run say so and name a check.  Files with a record a day pass without it."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    module = tides(atlas(tmp_path / "atlas"))
    mesh, hourly = patch(tmp_path)
    daily = sd.fesom2_flow(tmp_path / "data" / "daily.nc", mesh, sd.hourly(4) * 24, 0.0, 0.0)
    for name, data, hours in (("hourly", hourly, 1), ("daily", daily, 24)):
        cfg = sd.config(tmp_path / name, mesh, data, modules=module, streams=None, dt=3600.0, n_steps=2,
                        seeds=[(10.0, 40.0)], integrator="euler")
        text = _info(cfg)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with redirect_stdout(io.StringIO()):
                run_tracking(load_config(str(cfg)))
        said = [str(w.message) for w in seen if "two highs a day" in str(w.message)]
        assert ("a record every 1 h" in text, len(said)) == ((True, 1) if hours == 1 else (False, 0)), (name, said)


def test_a_record_missing_in_the_currents(tmp_path):
    """Hourly files without the record of hour 3.  Without ``data.fill_gaps`` ``kelp info`` and the run stop.  With it
    both still say that the files can hold a tide, and the tide of the atlas is that of the instant, not a line
    across the gap: over a steady current the tracks are those of the complete files."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    module = tides(atlas(tmp_path / "atlas"))
    mesh, whole = patch(tmp_path, 0.1)
    holed = sd.fesom2_flow(tmp_path / "data" / "holed.nc", mesh, np.delete(sd.hourly(7), 3), 0.1, 0.0)
    got = {}
    for name, data, fill in (("whole", whole, False), ("filled", holed, True), ("refused", holed, False)):
        cfg = sd.config(tmp_path / name, mesh, data, modules=module, streams=None, dt=900.0, n_steps=20,
                        seeds=[(10.0, 40.0)], integrator="rk4")
        doc = yaml.safe_load(cfg.read_text())
        doc["data"]["fill_gaps"] = fill
        cfg.write_text(yaml.safe_dump(doc))
        if name == "refused":
            assert "a record is missing" in _info(cfg, 1)
            with pytest.raises(ValueError, match="a record is missing"):
                run_tracking(load_config(str(cfg)))
            continue
        text = _info(cfg)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with redirect_stdout(io.StringIO()):
                run_tracking(load_config(str(cfg)))
        assert "a record every 1 h" in text and any("a record every 1 h" in str(w.message) for w in seen), name
        got[name] = sd.traj(doc["data"]["output_path"])
    for key in ("lon", "lat", "vel_u", "vel_v"):
        np.testing.assert_allclose(got["filled"][key], got["whole"][key], rtol=0, atol=1e-10)
    assert np.ptp(got["whole"]["vel_u"]) > 0.05, "no tide in the run"


def test_all_constituents_by_default(tmp_path):
    """Without a list a run takes the whole folder, and says what it took and left out.  The step is judged by
    the tides that matter: M8, a hundredth of M2, asks for none of 15 minutes."""
    size = {"m2": 0.5, "m8": 0.005, "m1": 0.3}
    write = lambda names, folder: write_fes(folder, names, lambda c, x, y: size[c] + 0j, lambda c, x, y: 0j)
    case, module = patch(tmp_path), tides(write(("m2", "m8", "m1"), tmp_path / "all"))
    del module["tides"]["constituents"]
    cfg = sd.config(tmp_path / "a", *case, modules=module, streams=None, dt=3600.0, n_steps=5, seeds=[(10.0, 40.0)])
    text = _info(cfg)
    assert "constituents:  m2 m8 (all of the folder)" in text and "left out:      m1 (KELP does not know them)" in text
    assert "follows the tide well" not in text
    out = sd.run(cfg)["traj"]
    assert sd.attrs(out)["tides_constituents"] == "m2 m8"


def test_every_constituent_reaches_the_current(tmp_path):
    """All that KELP knows, each with a current of its own: the first velocity of a run is the sum of all.
    Mutant: a sum that stops after some of them -> red."""
    from kelp.numerics.tides import CONSTITUENTS, time_factors
    names = tuple(CONSTITUENTS)
    size = {c: 0.01 + 0.002 * k for k, c in enumerate(names)}
    module = tides(write_fes(tmp_path / "all", names, lambda c, x, y: size[c] + 0j, lambda c, x, y: 0j))
    del module["tides"]["constituents"]
    cfg = sd.config(tmp_path / "a", *patch(tmp_path), modules=module, streams=None, dt=300.0, n_steps=1,
                    seeds=[(10.0, 40.0)], integrator="euler")
    out = sd.run(cfg)["traj"]
    assert sd.attrs(out)["tides_constituents"].split() == list(names)
    parts = np.array([size[c] for c in names]) * time_factors(
        names, float(days_since_j2000([0.0], sd.EPOCH, "standard")[0])).real
    assert sd.traj(out)["vel_u"][0, 0] == pytest.approx(parts.sum(), abs=1e-6)
    assert np.abs(parts[-6:]).min() > 1e-4


def test_resumed_run(tmp_path):
    """A run cut in three jobs gives the bytes of one run; it does not go on with another file of the
    atlas, and does with the same files in another folder."""
    import shutil
    case, folder = patch(tmp_path, 0.05), atlas(tmp_path / "atlas")

    def config(name):
        return sd.config(tmp_path / name, *case, modules=tides(folder), streams=None, dt=300.0, n_steps=30,
                         seeds=[(10.0, 40.0), (9.8, 40.1)])
    whole = sd.run(config("whole"))["traj"]
    cfg = config("cut")
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 12)[0] == 75
    shutil.copytree(folder, tmp_path / "moved")
    cfg.write_text(cfg.read_text().replace(str(folder), str(tmp_path / "moved")))
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 12)[0] == 75
    assert oc.kelp("run", cfg, "--resume")[0] == 0
    ends = [sd.traj(path) for path in (cfg.parent / whole.name, whole)]
    for name in ("lon", "lat", "vel_u", "status", "tides_missing_steps"):
        assert np.array_equal(ends[0][name], ends[1][name], equal_nan=True), name
    cfg = config("other")
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 12)[0] == 75
    before, doc = cfg.read_text(), yaml.safe_load(cfg.read_text())
    doc["modules"]["tides"]["on_missing"] = "nearest"
    cfg.write_text(yaml.safe_dump(doc))
    with run_refusal(ValueError, match="modules"):
        oc.kelp("run", cfg, "--resume")
    cfg.write_text(before)
    atlas(folder, 1.1)
    with run_refusal(ValueError, match=r"data_stat\.modules\.tides"):
        oc.kelp("run", cfg, "--resume")


@pytest.mark.parametrize("change,text", [
    ({"path": "nowhere"}, "path: the folder"),
    ({"constituents": ["m2", "s2"]}, "constituents: no file for s2"), ("dry", "only land"),
    ("beside", "no value at any node of the mesh"), ("away", "no value at any node of the mesh"),
    ("calendar", "calendar 360_day"), ("epoch", "has no epoch"), ("tpoint", "tides_other")])
def test_refused_before_any_output(tmp_path, change, text):
    """The run and ``kelp info`` refuse the same, and no file is written."""
    import xarray as xr
    mesh, data = patch(tmp_path, hours=6)
    beside = dict(lon=np.arange(8.0, 12.1, 0.25), lat=np.arange(38.0, 42.1, 0.25),         # water around the mesh, none in it
                  dry=lambda x, y: (abs(x - 10.0) < 0.9) & (abs(y - 40.0) < 0.9))
    away = dict(lon=np.arange(11.5, 15.1, 0.25), lat=np.arange(38.0, 42.1, 0.25))          # a cut-out that ends before the mesh
    folder = atlas(tmp_path / "atlas", **{"dry": dict(dry=lambda x, y: x < 100.0), "beside": beside, "away": away}.get(
        change if isinstance(change, str) else "", {}))
    more = {"on_missing": "nearest"} if change == "away" else change if isinstance(change, dict) else {}
    cfg = sd.config(tmp_path / "a", mesh, data, modules=tides(folder, **more),
                    streams=None, n_steps=3, seeds=[(10.0, 40.0)])
    if change == "tpoint":
        doc = yaml.safe_load(cfg.read_text())
        doc["mesh"]["type"] = "nemo"
        cfg.write_text(yaml.safe_dump(doc))
    elif change in ("calendar", "epoch"):
        ds = xr.load_dataset(data, decode_times=False)
        ds["time"].attrs.update({"calendar": {"calendar": "360_day"}, "epoch": {"units": "seconds"}}[change])
        ds.to_netcdf(data)
    assert text in _info(cfg, 1)
    with run_refusal(ValueError, match=text):
        sd.run(cfg)
    assert not list(Path(cfg).parent.glob("out*"))
