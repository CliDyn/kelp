"""Configured runs in which a push carries particles over a strip of land in one step
(``kelp.engine.coast.crossed_land`` in the step loop).

The case is the box of ``tests/_iceberg_case.py`` around 50 W, 65 S with a wall of land one cell
wide from its southern to its northern border (50 to 49.5 W; on HEALPix one pixel, a hole two
elements wide), so no way leads round it.  Wind, waves, ice and the diffusion kick know nothing of
the wall: before the line of the step was followed, a step longer than the wall is wide ended in
the water behind it.

Each test names in its docstring the change of the source (mutant) that turns it red; "the check
switched off" means ``coast_line = None`` in the loop.
"""
from __future__ import annotations

import numba
import numpy as np
import pytest

from kelp import tracking
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.core.particles import make_state
from kelp.engine import coast
from tests import _iceberg_case as ic, _oil_case as oc, _resume_helpers as rh
from tests import _side_iceberg_case as side, _surface_drift_synth as sd
from tests._bitwise import assert_bitwise
from tests._iceberg_case import DAY, HOUR, row
from tests.test_coast_line import ask

ALIVE, BEACHED, OUTSIDE, SURFACED = (int(s) for s in (S.ALIVE, S.BEACHED, S.OUTSIDE, S.SURFACED))
OUT_OF_BOUNDS = int(R.OUT_OF_BOUNDS)
WALL = -50.0, -49.5
LAYOUTS = ["node", "element", "healpix", "sides"]
STRAND = {"beaching": {"enabled": True, "criteria": ["on_failure"]}}


@pytest.fixture(autouse=True)
def _drivers(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "coast_drivers"))


def _wall(lon, lat):
    return (lon > WALL[0]) & (lon < WALL[1])


def _sea(folder, layout, days, *, wall=True, three_d=False, **kw):
    if layout == "sides":
        return side.nemo(folder, days=days, three_d=three_d, land=_wall if wall else None, **kw)[0]
    if layout == "healpix":
        return ic.ocean(folder, layout, days=days, three_d=three_d, half=8.0, **kw,
                        land=(lambda lon, lat: np.abs(lon + 49.75) < 1.1) if wall else None)
    return ic.ocean(folder, layout, days=days, three_d=three_d, step=0.5,
                    land=_wall if wall else None, **kw)


def _config(folder, sea, seeds, streams, modules, *, dt, n_steps=1, numerics=None, change=None,
            integrator="rk2", **kw):
    """The YAML of a run on ``sea`` with ``modules`` (None: none) in place of the icebergs."""
    def edit(doc):
        if sea.layout == "nemo":
            side.on_sides(sea)(doc)
        doc["mode"]["track_failure_reason"] = True
        if modules is None or "iceberg" not in modules:
            del doc["modules"]
        if modules is not None:
            doc.setdefault("modules", {}).update(
                {k: {**doc["modules"].get(k, {}), **v} for k, v in modules.items()})
        if change is not None:
            change(doc)
    return ic.berg_config(folder, sea, seeds, streams, dt=dt, n_steps=n_steps, numerics=numerics,
                          integrator=integrator, change=edit, **kw)


def _track(cfg):
    path, log, _ = ic.launch(cfg)
    return {**ic.read(path), "log": log}


def _records(dt, n=2):
    return np.arange(n + 1) * dt / DAY


# ---------------------------------------------------------------------------
# the two cases it was found with
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["node", "element", "sides"])
def test_iceberg(tmp_path, layout):
    """A small and a larger berg just west of the wall in a west wind of 35 m/s: one step of 18 h
    would take them 40 km to the east, over the wall of 23 km.  They slide along its western side;
    a third berg farther west drifts on.

    Mutants, each red: the check switched off (the bergs end east of the wall); ``crossed`` not
    read in ``hold_at_coast``."""
    dt = 18 * HOUR
    sea = _sea(tmp_path, layout, _records(dt))
    seeds = [row(-50.05, -65.1, 60, 40, 30), row(-50.05, -64.8, 300, 200, 30),
             row(-52.4, -64.8, 300, 200, 30)]
    streams = {"atmos": ic.wind(tmp_path, _records(dt), 35.0, 0.0)}
    cfg = _config(tmp_path, sea, seeds, streams, {"iceberg": {
        "max_forcing_interval_h": 48}}, dt=dt, integrator="euler")
    t = ic.run(cfg)
    lon, lat = t["lon"][:, 0], t["lat"][:, 0]
    assert t["berg_n_slid"].tolist() == [1, 1, 0] and not t["berg_n_held"].any()
    np.testing.assert_allclose(lon[:2], -50.05, rtol=0, atol=1e-9)
    assert (np.abs(lat - [-65.1, -64.8, -64.8]) < 0.05).all() and -52.0 < lon[2] < -50.5
    assert lon[2] + 52.4 > 0.6                          # farther than the wall is wide


@pytest.mark.parametrize("beach", [False, True])
def test_oil(tmp_path, beach):
    """An oil slick in the same wind, 3 % of which drags it over the wall in one step of 8 h: it
    ends where the step began, or is stranded there with beaching on.

    Mutant: the check switched off -> red."""
    dt = 8 * HOUR
    sea = _sea(tmp_path, "node", _records(dt))
    t = _track(_config(
        tmp_path, sea, [(-50.05, -65.1, 0.0, 0.0, 1.0), (-52.4, -65.1, 0.0, 0.0, 1.0)],
        {"atmos": ic.wind(tmp_path, _records(dt), 35.0, 0.0)},
        {"oil": {"atmos_stream": "atmos", "temp_var": "temp", "evaporation": "none",
                 "salt_var": "salt", "rho_kgm3": 870.0, "mu_pas": 0.03, "sigma_ow": 0.025,
                 "mass_max_kg": 2.0, "max_forcing_interval_h": 24}},
        dt=dt, integrator="euler", numerics=STRAND if beach else None))
    assert t["status"][:, 0].tolist() == [BEACHED if beach else OUTSIDE, SURFACED]
    assert t["lon"][0, 0] == -50.05 and t["lat"][0, 0] == -65.1
    assert t["failure_reason"][0, 0] == (0 if beach else OUT_OF_BOUNDS)
    assert t["lon"][1, 0] > -51.8


# ---------------------------------------------------------------------------
# the drift modules on every mesh
# ---------------------------------------------------------------------------

#: per layout the length of a step (h) and the seeds: beside the wall, two elements off it, far off
WINDAGE = {"healpix": (120, [-53.8, -57.0, -67.0])}


@pytest.mark.parametrize("beach", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_windage(tmp_path, layout, beach):
    """Three particles in a west wind; the first two would pass the wall in one step.  They end
    where the step began: ``OUTSIDE``, and with ``on_failure`` ``BEACHED``; on a mesh whose edges
    say no more than that it ends there only the one that began beside the edge is stranded.  The
    third one is free.

    Mutants, each red: the check switched off; the check for icebergs only."""
    hours, x = WINDAGE.get(layout, (24, [-50.4, -51.2, -53.5]))
    dt = hours * HOUR
    sea = _sea(tmp_path, layout, _records(dt))
    seeds = [(lon, -65.1, 0.0, 0.0, 0.0) for lon in x]
    t = _track(_config(tmp_path, sea, seeds, {"atmos": ic.wind(tmp_path, _records(dt), 35.0, 0.0,
                                                               half=12.0)},
                       {"windage": {"stream": "atmos", "wind_factor": 0.03,
                                    "max_forcing_interval_h": 240}}, dt=dt, integrator="euler",
                       numerics=STRAND if beach else None))
    want = [OUTSIDE, OUTSIDE] if not beach else [BEACHED, BEACHED if layout == "sides" else OUTSIDE]
    assert t["status"][:, 0].tolist() == [*want, ALIVE]
    np.testing.assert_array_equal(t["lon"][:2, 0], x[:2])
    np.testing.assert_array_equal(t["lat"][:2, 0], [-65.1] * 2)
    np.testing.assert_array_equal(t["failure_reason"][:2, 0],
                                  [0 if s == BEACHED else OUT_OF_BOUNDS for s in want])
    way = 0.03 * 35.0 * dt / (ic.M * np.cos(np.deg2rad(65.1)))
    np.testing.assert_allclose(t["lon"][2, 0], x[2] + way, rtol=0, atol=1e-9)
    assert x[1] + way > (WALL[1] if layout != "healpix" else -47.6)
    said = "2 left the water at the coast in this call (pushed onto or across land)" in t["log"]
    assert said == (layout == "sides" and not beach)


@pytest.mark.parametrize("layout", ["node", "sides"])
def test_pure_ice(tmp_path, layout):
    """Particles of drifting ice are carried over the wall no more either.

    Mutant: ``ice_args`` left out of the condition -> red."""
    dt = DAY
    days = _records(dt)
    if layout == "sides":
        sea, streams = side.nemo(tmp_path, days=days, three_d=False, land=_wall,
                                 ice={"conc": 0.9, "u": 1.0, "v": 0.0, "volume": 1.0})
    else:
        sea = _sea(tmp_path, layout, days)
        streams = {"ice": ic.ice(tmp_path, sea, days, conc=0.9, u=1.0)}
    names = streams["ice"]["variables"]
    path = str(tmp_path / "ice.nc")

    def pure(doc):
        del doc["data"]["aux_streams"]
        doc["data"]["ncinput"] = path
        if layout == "sides":
            doc["data"].update(ncinput_u=path, ncinput_v=path)
        doc["mode"].update(var_u=names["u"], var_v=names["v"])
        for key in ("var_eta", "var_w"):
            doc["mode"].pop(key, None)
        doc["numerics"].pop("sample_interp", None)
    conc = names["conc"] if isinstance(names["conc"], str) else names["conc"]["name"]
    seeds = [(-50.4, -65.1, 0.0), (-53.5, -65.1, 0.0)]
    t = _track(_config(tmp_path, sea, seeds, {}, {"sea_ice": {"mode": "pure", "conc_var": conc}},
                       dt=dt, integrator="euler", change=pure))
    assert t["status"][:, 0].tolist() == [OUTSIDE, ALIVE]
    assert t["lon"][0, 0] == -50.4 and t["lon"][1, 0] > -51.8


# ---------------------------------------------------------------------------
# the kick, and what is left alone
# ---------------------------------------------------------------------------

def _kick(kh, **kw):
    return {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": kh,
                          "kh_meridional": kh, "seed": 3, **kw}}


@pytest.mark.parametrize("layout, three_d", [("node", False), ("node", True), ("sides", False)])
def test_kick(tmp_path, layout, three_d):
    """400 particles west of the wall, kicks of 40 km (one standard deviation) in three steps of a
    day: nobody is found east of it.

    Mutants: the kick left out of the condition; the kick in 2-D on cell sides left out."""
    sea = _sea(tmp_path, layout, _records(DAY, 4), three_d=three_d)
    rng = np.random.default_rng(0)
    seeds = [(x, y, 5.0 if three_d else 0.0) for x, y in zip(rng.uniform(-52.0, -50.05, 400),
                                                           rng.uniform(-66.0, -64.0, 400))]
    t = _track(_config(tmp_path, sea, seeds, {}, None, dt=DAY, n_steps=3,
                       numerics=_kick(4e4 ** 2 / (2.0 * DAY))))
    assert not (t["lon"] > WALL[1]).any()
    assert 50 < (t["status"][:, -1] == OUTSIDE).sum() < 350


@pytest.mark.parametrize("scheme", ["em", "m1"])
def test_kick_with_diffusivities_of_the_file(tmp_path, scheme):
    """The same in 2-D with diffusivities from the file under their default names, which the
    configuration need not say.

    Mutant: the condition asks for ``var_kh_zonal`` or a number -> red."""
    import xarray as xr
    sea = _sea(tmp_path, "node", _records(DAY, 4))
    ds = xr.load_dataset(sea.data)
    for name in ("Kh_zonal", "Kh_meridional"):
        ds[name] = ds["ssh"].dims, np.full(ds["ssh"].shape, 4e4 ** 2 / (2.0 * DAY))
    ds.to_netcdf(sea.data)
    rng = np.random.default_rng(0)
    seeds = [(x, y, 0.0) for x, y in zip(rng.uniform(-52.0, -50.05, 400), rng.uniform(-66.0, -64.0, 400))]
    t = _track(_config(tmp_path, sea, seeds, {}, None, dt=DAY, n_steps=3, numerics={
        "diffusion": {"enabled": True, "scheme": scheme, "composition": "split_rk", "seed": 3}}))
    assert not (t["lon"] > WALL[1]).any()
    assert 50 < (t["status"][:, -1] == OUTSIDE).sum() < 350


def test_kick_on_a_mesh_with_an_ice_shelf(tmp_path):
    """There the kick is made after the step function: the same run with a shelf far to the east gives
    the same records, bit for bit, also for the particles that the wall ends.

    Mutant: the kick over land not looked at in such a run -> red."""
    got = []
    for name, ulevels in (("sea", None), ("ice", lambda x: np.where(x.mean(axis=1) > -47.0, 3, 1))):
        sea = _sea(tmp_path / name, "node", _records(DAY, 4), three_d=True, ulevels=ulevels)
        rng = np.random.default_rng(0)
        seeds = np.c_[rng.uniform(-52.0, -50.05, 200), rng.uniform(-66.0, -64.0, 200), np.full(200, 5.0)]
        got.append(_track(_config(tmp_path / name, sea, [tuple(p) for p in seeds], {}, None, dt=DAY,
                                  n_steps=3, numerics=_kick(4e4 ** 2 / (2.0 * DAY)))))
    sea, ice = got
    assert "Ice shelves:" in ice["log"] and "Ice shelves:" not in sea["log"]
    assert (ice["status"] == OUTSIDE).any() and not (ice["lon"] > WALL[1]).any()
    for k in ("lon", "lat", "z", "status", "failure_reason"):
        np.testing.assert_array_equal(ice[k], sea[k], err_msg=k)


def test_a_cape_can_be_rounded(tmp_path):
    """A wall that ends at 65 S and a current that turns round a point south of its tip, with a
    weak wind: one rk4 step takes the particle round the tip in an arc of 100 degrees.  Its straight
    line cuts the wall 0.1 degrees south of the tip, and it goes on.

    Mutant: no way round -> red."""
    turn, centre = 1.75 / DAY, (-49.75, -65.74)
    c = np.cos(np.deg2rad(centre[1]))
    sea = ic.ocean(tmp_path, "node", days=_records(DAY), three_d=False, step=0.5,
                   land=lambda lon, lat: _wall(lon, lat) & (lat < -65.0),
                   u=lambda d, z, lon, lat: turn * ic.M * (lat - centre[1]),
                   v=lambda d, z, lon, lat: -turn * ic.M * c * (lon - centre[0]))
    start = centre[0] - 0.766 / c, centre[1] + 0.643
    t = _track(_config(tmp_path, sea, [(*start, 0.0)],
                       {"atmos": ic.wind(tmp_path, _records(DAY), 2.0, 0.0)},
                       {"windage": {"stream": "atmos", "wind_factor": 0.03,
                                    "max_forcing_interval_h": 48}}, dt=DAY, integrator="rk4"))
    end = t["lon"][0, 0], t["lat"][0, 0]
    assert t["status"][0, 0] == ALIVE and end[0] > -48.5 and end[1] < -65.0
    from kelp.core.config import MeshConfig
    from kelp.readers import get_reader
    mesh = get_reader("fesom2").load_mesh(MeshConfig(type="fesom2", meshpath=str(sea.mesh)))
    e, _ = coast._locate(mesh, *(np.array([a]) for a in start))
    assert coast._met(*(np.array([a]) for a in (*start, *end)), e, mesh.elem_nodes, mesh.nodes_lon,
                      mesh.nodes_lat, coast.water_neighbors(mesh),
                      np.zeros(mesh.n_elements, bool)).tolist() == [coast.COAST]
    assert ask(mesh, start, end).tolist() == [coast.FREE]


@pytest.mark.parametrize("what", ["currents", "currents on sides", "beaching", "sinking"])
def test_not_asked_without_a_push(tmp_path, monkeypatch, what):
    """Runs with currents alone (also on cell sides), with beaching and with particles that sink
    build no table and follow no line.

    Mutant: the condition on every run -> red."""
    def never(*args, **kw):
        raise AssertionError("asked")
    for name in ("crossed_land", "coast_distance", "stopped_on_the_way"):
        monkeypatch.setattr(coast, name, never)
    sinking = what == "sinking"
    sea = _sea(tmp_path, "sides" if "sides" in what else "node", _records(DAY), three_d=sinking,
               **{"u": 0.05})
    t = _track(_config(tmp_path, sea, [(-52.0, -65.1, 0.0)], {},
                       {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-4},
                                     "surface_outcome": "clamp_alive",
                                     "bed_outcome": "clamp_alive"}} if sinking else None, dt=DAY,
                       numerics={"beaching": STRAND}.get(what)))
    assert t["status"][0, 0] == ALIVE and t["lon"][0, 0] != -52.0


# ---------------------------------------------------------------------------
# one run made in different ways
# ---------------------------------------------------------------------------

def test_one_run_made_in_five_ways(tmp_path):
    """300 particles under wind and kicks, some of them stopped at the wall: whole, in three jobs,
    in two shards, on one thread and with ``elem_search: walk`` the output is the same.

    Mutant: the answer dropped in the first 20 rows of a call -> red in the shards."""
    dt, n = DAY, 6
    sea = _sea(tmp_path, "node", _records(dt, n + 1))
    streams = {"atmos": ic.wind(tmp_path, _records(dt, n + 1), lambda d, lon, lat: 20.0 * np.cos(d),
                                5.0)}
    rng = np.random.default_rng(1)
    seeds = sd.seeds_file(tmp_path / "seeds.dat", [(x, y, 0.0, DAY * (i % 2)) for i, (x, y) in
                                                   enumerate(zip(rng.uniform(-53.0, -47.0, 300),
                                                                 rng.uniform(-67.0, -63.0, 300)))])

    def make(name, **numerics):
        return _config(tmp_path / name, sea, seeds, streams, {"windage": {
            "stream": "atmos", "wind_factor": 0.03, "max_forcing_interval_h": 48}}, dt=dt,
            n_steps=n, output="out.zarr", numerics={**_kick(4000.0), **numerics})
    whole = make("whole")
    oc.quietly(lambda: rh.uncut(whole))
    want = ic.read(tmp_path / "whole" / "out.zarr")
    assert 30 < (want["status"][:, -1] == OUTSIDE).sum() < 270

    codes = []
    oc.quietly(lambda: codes.extend(rh.jobs(make("legs"), (2, 4))))
    assert codes == [75, 75, 0]
    rh.assert_runs_equal(tmp_path / "legs", tmp_path / "whole", label="three jobs")

    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        oc.quietly(lambda: rh.uncut(make("thread")))
    finally:
        numba.set_num_threads(threads)

    parts = oc.split(whole, tmp_path / "shards", 2)
    for part in parts:
        code, text = oc.kelp("run", part)
        assert code == 0, text
    oc.quietly(lambda: oc.utils("concat_trajectories").main(
        [str(tmp_path / "joined.zarr"), *(str(p.parent / "out.zarr") for p in parts)]))
    oc.quietly(lambda: rh.uncut(make("walk", elem_search="walk")))
    for path in (tmp_path / "joined.zarr", tmp_path / "thread" / "out.zarr",
                 tmp_path / "walk" / "out.zarr"):
        got = ic.read(path)
        assert set(got) == set(want)
        for name in want:
            assert_bitwise(got[name], want[name], f"{path}: {name}")


# ---------------------------------------------------------------------------
# an open edge
# ---------------------------------------------------------------------------

#: what pushes, whether in 3-D, and the wind (m/s) to the east and to the north: 35 takes the end of
#: the step over the edge, 70 its middle too
EXITS = [("euler", False, 0, 35), ("rk2", False, 0, 35), ("rk2", False, 0, 70),
         ("rk4", False, 0, 35), ("rk4", False, 0, 70), ("euler", True, 0, 35),
         ("rk4", True, 0, 70), ("euler", False, 35, 35), ("rk4", False, 70, 70),
         ("euler", True, 35, 35), ("current", False, 0, 0), ("current", True, 0, 0),
         ("ice", False, 0, 0), ("kick", False, 0, 0), ("kick", True, 0, 0)]


@pytest.mark.parametrize("what, three_d, east, north", EXITS)
def test_an_exit_beside_a_coast(tmp_path, monkeypatch, what, three_d, east, north):
    """The grid ends at 60.5 S in open water; land lies from 50 to 49.5 W and north of 61.5 S.
    With ``on_failure``, steps from a cell west of the land that end outside the mesh: where the
    straight line comes to 60.5 S before it comes to the land the particle has left the mesh and
    stays ``OUTSIDE``, else it is stranded.

    Mutants, each red: ``met`` not used in the beaching hook; ``tried`` not noted at the end or
    at a stage of the Euler, RK2, RK4 or 3-D step, or at a kick (each in its own case)."""
    dt = 20 * HOUR
    days, at, z = _records(dt), (-50.25, -61.1), 0.0 if north or not three_d else 5.0
    tried = []
    real = coast.left_the_mesh

    def look(before, after, mesh, **kw):
        tried.append(np.column_stack(after.tried[:2]))
        return real(before, after, mesh, **kw)
    monkeypatch.setattr(coast, "left_the_mesh", look)
    sea, streams = side.nemo(
        tmp_path, days=days, three_d=three_d, border="open", v=1.05 if what == "current" else 0.0,
        land=lambda x, y: (x > -50.0) & (x < -49.5) & (y > -61.5),
        ice={"conc": 0.9, "u": 0.0, "v": 1.05, "volume": 1.0} if what == "ice" else None)
    modules = change = None
    numerics = {**STRAND, **(_kick(6e4 ** 2 / (2.0 * dt)) if what == "kick" else {})}
    if what == "ice":
        names, path = streams["ice"]["variables"], str(tmp_path / "ice.nc")
        streams, modules = {}, {"sea_ice": {"mode": "pure", "conc_var": names["conc"]["name"]}}

        def change(doc):
            del doc["data"]["aux_streams"]
            doc["data"].update(ncinput=path, ncinput_u=path, ncinput_v=path)
            doc["mode"].update(var_u=names["u"], var_v=names["v"])
            for key in ("var_eta", "var_w"):
                doc["mode"].pop(key, None)
            doc["numerics"].pop("sample_interp", None)
    elif north:
        streams = {"atmos": ic.wind(tmp_path, days, east, north, half=12.0)}
        modules = {"windage": {"stream": "atmos", "wind_factor": 0.03,
                               "max_forcing_interval_h": 24}}
    t = _track(_config(tmp_path, sea, [(*at, z)] * (300 if what == "kick" else 1), streams, modules,
                       dt=dt, integrator=what if north else "euler", numerics=numerics,
                       change=change))
    status, reason = t["status"][:, 0], t["failure_reason"][:, 0]
    (end,) = tried
    dx, dy = end[:, 0] - at[0], end[:, 1] - at[1]
    failed = (dx != 0.0) | (dy != 0.0)                 # the start where no step failed
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (dy > 0.6) & (at[0] + dx * 0.6 / dy < -50.0)
    assert (status[out] == OUTSIDE).all() and (reason[out] != 0).all()
    land = (dy > 0.6) & (dx > 0) & ~out
    assert (status[land] == BEACHED).all() and (reason[land] == 0).all()
    if what == "kick":
        assert out.sum() > 5
    else:
        assert failed.all() and out.all() == (not east) and land.all() == bool(east)


@pytest.mark.parametrize("three_d", [False, True])
def test_a_kick_out_after_the_way_past_an_island(tmp_path, monkeypatch, three_d):
    """The current carries 500 particles past the western side of an island (50 to 49.5 W, 61.5 to
    61 S); from there the diffusion kick takes some over the open edge at 60.5 S.  They have left,
    also where the line from the start of the step to the end of the kick crosses the island.

    Mutant: the line drawn from the start of the step -> red (stranded)."""
    seen = []
    real = coast.left_the_mesh

    def look(before, after, mesh, **kw):
        seen.append((before.lon.copy(), before.lat.copy(), *(x.copy() for x in after.tried)))
        return real(before, after, mesh, **kw)
    monkeypatch.setattr(coast, "left_the_mesh", look)
    dt = 16 * HOUR
    sea, _ = side.nemo(tmp_path, days=_records(dt), three_d=three_d, border="open", v=0.95,
                       land=lambda x, y: (x > -50.0) & (x < -49.5) & (y > -61.5) & (y < -61.0))
    t = _track(_config(tmp_path, sea, [(-50.25, -61.25, 5.0 if three_d else 0.0)] * 500, {}, None,
                       dt=dt, integrator="euler",
                       numerics={**STRAND, **_kick(6e4 ** 2 / (2.0 * dt))}))
    (lon0, lat0, lon2, lat2, lon1, lat1), = seen
    out = lat2 > -60.5
    assert (lat1[out] > -61.0).all() and (lon1[out] == lon0[out]).all()   # past the island
    at = lon0 + (lon2 - lon0) * (-61.0 - lat0) / np.where(out, lat2 - lat0, 1.0)
    assert (out & (at > -50.0)).sum() > 5                    # the line from the start crosses it
    assert (t["status"][out, 0] == OUTSIDE).all()


def test_a_kick_out_with_a_wind_of_nothing(tmp_path):
    """300 particles west of a coast, 0.6 degrees from an open edge, 3-D, kicks of 60 km: those the
    kick takes over the edge have left, those it would put on land stay; the numbers are those of a run
    without wind, in which the kick is made inside the step.

    Mutant: what the later kick met first not looked at -> red (stranded)."""
    dt = 20 * HOUR
    days = _records(dt)
    sea, _ = side.nemo(tmp_path, days=days, three_d=True, border="open",
                       land=lambda x, y: (x > -50.0) & (x < -49.5) & (y > -61.5))
    wind = {"atmos": ic.wind(tmp_path, days, 0.0, 0.0, half=12.0)}
    plain, still = (_track(_config(
        tmp_path / name, sea, [(-50.25, -61.1, 5.0)] * 300, streams, modules, dt=dt, integrator="euler",
        numerics={**STRAND, **_kick(6e4 ** 2 / (2.0 * dt))}))
        for name, streams, modules in (("plain", {}, None), ("wind", wind, {"windage": {
            "stream": "atmos", "wind_factor": 0.03, "max_forcing_interval_h": 24}})))
    assert (plain["status"][:, 0] == OUTSIDE).sum() > 5
    for k in ("lon", "lat", "z", "status", "failure_reason"):
        np.testing.assert_array_equal(still[k], plain[k], err_msg=k)


@pytest.mark.parametrize("border", ["open", "land"])
@pytest.mark.parametrize("degrees", [2.25, 5.6])
def test_a_long_step_over_a_strip_and_out(tmp_path, border, degrees):
    """Land from 51 to 50.5 W; the wind takes a particle from 49.25 W, where no cell touches a
    coast, to the water behind the land or in the same step beyond the last cell, at 54.5 W.  It
    strands in both cases, and at the closed border of a grid; without land it leaves an open one.

    Mutants, each red: a failed step judged by the cell it began in alone (``OUTSIDE``); only
    grids with an open edge looked at (the closed border)."""
    dt = 24 * HOUR
    days, out = _records(dt), degrees > 5.0
    speed = degrees * 111120.0 * np.cos(np.deg2rad(65.1)) / (0.03 * dt)
    for strip in (True, False):
        folder = tmp_path / str(strip)
        sea, _ = side.nemo(folder, days=days, three_d=False, border=border,
                           land=(lambda x, y: (x > -51.0) & (x < -50.5)) if strip else None)
        t = _track(_config(folder, sea, [(-49.25, -65.1, 0.0)],
                           {"atmos": ic.wind(folder, days, -speed, 0.0, half=12.0)},
                           {"windage": {"stream": "atmos", "wind_factor": 0.03,
                                        "max_forcing_interval_h": 24}},
                           dt=dt, integrator="euler", numerics=STRAND))
        want = (BEACHED if strip or (out and border == "land") else OUTSIDE if out else ALIVE)
        assert t["status"][0, 0] == want
        assert (t["failure_reason"][0, 0] != 0) == (want == OUTSIDE)


def test_a_kick_out_after_a_flow_over_land():
    """The flow was pushed over the wall, and the kick went over an open edge behind it: the
    particle was stopped by the wall and has not left the mesh.

    Mutant: the flow before the kick not looked at -> red."""
    from tests.test_side_coast import _shore
    mesh = _shore((slice(None), 5))                          # the wall from 50 to 49.5 W
    before = make_state(np.array([-50.1]), np.array([-65.1]))
    failed = before.replace(status=np.array([S.OUTSIDE], np.int32))
    table = {"neighbors": coast.water_neighbors(mesh), "closed": coast.shelf_elements(mesh)}
    south = mesh.nodes_lat.min() - 1.0
    for start in (-50.1, -49.2):
        after = failed.replace(tried=(np.array([start]), np.array([south]),
                                      np.array([start]), np.array([-65.1])))
        assert coast.left_the_mesh(before, after, mesh, **table).tolist() == [
            coast.OPEN if start == -50.1 else coast.COAST]


@pytest.mark.parametrize("met, want", [(coast.OPEN, OUTSIDE), (coast.COAST, BEACHED)])
def test_a_line_that_comes_back(tmp_path, monkeypatch, met, want):
    """A step beside land that ends in the water, with a line that is said to meet an open edge
    first (no grid with straight borders has one): with ``on_failure`` too the particle has left.

    Mutant: ``crossed == OPEN`` left out of ``met`` -> red (stranded)."""
    monkeypatch.setattr(coast, "crossed_land", lambda *a, **kw: np.array([met], np.int8))
    days = _records(HOUR)
    sea = _sea(tmp_path, "sides", days, border="open")
    t = _track(_config(tmp_path, sea, [(-50.25, -65.1, 0.0)], {"atmos": ic.wind(
        tmp_path, days, 0.0, 5.0, half=12.0)}, {"windage": {
            "stream": "atmos", "wind_factor": 0.03, "max_forcing_interval_h": 24}}, dt=HOUR,
        integrator="euler", numerics=STRAND))
    assert t["status"][0, 0] == want and t["lat"][0, 0] == -65.1


def test_over_an_open_edge(tmp_path):
    """A line that comes to an open edge of the grid first has left the mesh: a particle is
    ``OUTSIDE`` also with beaching, an iceberg leaves with its velocity and does not slide, and
    none of them counts as pushed over land.

    Mutants, each red: ``OPEN`` stranded; ``OPEN`` counted; ``leaves`` from the slide alone."""
    from tests.test_side_coast import _shore
    mesh, n = _shore(), 3
    lon = np.array([-50.1, -50.1, -50.1])
    before = make_state(lon, np.full(n, -65.1)).replace(failure_reason=np.zeros(n, np.int8))
    after = before.replace(lon=lon + 0.6, nearest_node=np.zeros(n, np.int32), u=np.full(n, 0.1),
                           v=np.zeros(n))
    crossed = np.array([coast.FREE, coast.COAST, coast.OPEN], np.int8)
    for strand in (False, True):
        state, at_land = tracking._end_on_land(before, after, mesh, strand=strand, crossed=crossed)
        assert at_land == 1
        assert state.status.tolist() == [ALIVE, BEACHED if strand else OUTSIDE, OUTSIDE]
        assert state.failure_reason.tolist() == [0, 0 if strand else OUT_OF_BOUNDS, OUT_OF_BOUNDS]
        np.testing.assert_array_equal(state.lon, [after.lon[0], lon[1], lon[2]])
    berg = {"status": np.full(n, S.SURFACED, np.int32),
            "failure_reason": np.full(n, R.ICEBERG, np.int8)}
    before, after = before.replace(**berg), after.replace(**berg)
    state, held, slid = coast.hold_at_coast(
        before, after, before.status, before.failure_reason, mesh, shelf=coast.shelf_elements(mesh),
        first=np.zeros(n, bool), seconds=HOUR, crossed=crossed)
    assert state.status.tolist() == [SURFACED, SURFACED, OUTSIDE]
    assert (held + slid).tolist() == [0, 1, 0] and state.u[2] == 0.1
    np.testing.assert_array_equal(state.lon[[0, 2]], [after.lon[0], lon[2]])
