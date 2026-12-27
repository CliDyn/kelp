"""Whole runs with ``numerics.diffusion.scheme: hastings1970``: every reader that takes a field, the
instant of the field, and the runs in which the kick is made after the rules of the coast or of an
ice shelf.  The kick itself: ``test_hastings_kick.py``.

Each test names the change of the source (mutant) that turns it red.
"""
import shutil

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.particles import ParticleStatus as S
from tests import _cavity_case as cavity
from tests import _iceberg_case as ic
from tests import _kh_cases as kc
from tests import _resume_helpers as rh
from tests import _shelf_case as shelf
from tests import _side_iceberg_case as side
from tests import test_coast_line_runs as strip
from tests.test_coast_line_runs import _drivers  # noqa: F401  (a folder of its own for the drivers)

M = ic.M
ALIVE, OUTSIDE, SURFACED = int(S.ALIVE), int(S.OUTSIDE), int(S.SURFACED)


def _run(cfg):
    """The variables of the output of a run and the printed text as ``log``."""
    ran = shelf.kelp("run", cfg)
    assert ran.code == 0, ran.err
    out = yaml.safe_load(cfg.read_text())["data"]["output_path"]
    with xr.open_dataset(cfg.parent / out, decode_times=False) as ds:
        got = {k: ds[k].values for k in ds.variables}
    return {**got, "log": ran.out}


def _way(t):
    """East and north way (m) from the release to every record, ``(particles, records)``."""
    x0, y0 = t["release_lon"][:, None], t["release_lat"][:, None]
    return (t["lon"] - x0) * M * np.cos(np.deg2rad(y0)), (t["lat"] - y0) * M


# ---------------------------------------------------------------------------
# the field of every reader
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reader,direction", [
    *((r, 1.0) for r in kc.READERS if r != "fesom14"), ("fesom2", -1.0), ("mitgcm", -1.0)])
def test_only_the_layer_with_mixing_moves(tmp_path, reader, direction):
    """100 m2/s in the second layer and 0 in the others, water at rest: the particles of the second layer
    move, by ``sqrt(2 K dt)``, those above and below do not, forward and backward.

    Mutant: the layer below taken."""
    n = 40
    _, place, depths = kc.write(tmp_path / "probe", reader)
    path, _, _ = kc.write(tmp_path, reader, times=(1.0,) * 4, seeds=[(*place, z) for z in np.repeat(depths, n)],
                          mode={"time_dir": direction}, time={"start_time_idx": 0 if direction > 0 else 3})
    t = _run(path)
    x, y = (a.reshape(3, n, -1) for a in _way(t))
    dt = yaml.safe_load(path.read_text())["numerics"]["dt"]
    assert (t["status"] == ALIVE).all() and x.shape[2] >= 3
    np.testing.assert_allclose(np.stack([x, y])[:, [0, 2]], 0.0, atol=1e-5)
    assert np.abs(t["z"] - t["release_z"][:, None]).max() < 1e-6
    assert (np.abs(x[1]) > 0).all()
    np.testing.assert_allclose(np.sqrt((x[1, :, 0] ** 2 + y[1, :, 0] ** 2).mean()), np.sqrt(400.0 * dt),
                               rtol=0.35)


@pytest.mark.parametrize("reader", ["fesom2", "healpix"])
def test_fields_of_another_scheme_in_the_files_are_left_alone(tmp_path, reader):
    """Files with ``Kh`` and ``Kh_meridional``, default names of the 2-D schemes ``em`` and ``m1``: the
    tracks are those without the second one.  Mutant: the pair is read in every run with diffusion."""
    path, _, _ = kc.write(tmp_path, reader)
    alone = _run(path)
    data = yaml.safe_load(path.read_text())["data"]["ncinput"]
    with xr.open_dataset(data, decode_times=False) as ds:
        more = ds[["Kh"]].rename(Kh="Kh_meridional").load() * np.nan
    if data.endswith(".zarr"):
        more.drop_vars(more.coords).to_zarr(data, mode="a")
    else:
        more.drop_vars(more.coords).to_netcdf(data, mode="a")
    both = _run(path)
    for name in ("lon", "lat", "z"):
        np.testing.assert_array_equal(both[name], alone[name])


@pytest.mark.parametrize("reader", ["fesom14", "nemo"])
def test_a_field_without_depth_moves_every_layer(tmp_path, reader):
    """One value per column.  Mutant: the field read as the first layer."""
    path, _, _ = kc.write(tmp_path, reader, layers=False)
    x, _ = _way(_run(path))
    assert (np.abs(x[:, -1]) > 0).all()


def _lengths(tmp_path, reader, times, n_steps, **numerics):
    """East and north way of five particles in each step, relative to a run whose records are alike."""
    ways = []
    for name, factors in (("one", (1.0,) * len(times)), ("grows", times)):
        _, place, depths = kc.write(tmp_path / name, reader)
        path, _, _ = kc.write(tmp_path / name, reader, times=factors, seeds=[(*place, depths[1])] * 5,
                              numerics=numerics, time={"n_steps": n_steps})
        ways.append(np.diff(np.stack(_way(_run(path))), axis=2, prepend=0.0))
    return ways[1] / ways[0]


@pytest.mark.parametrize("reader,between", [("fesom2", 3600.0), ("mitgcm", 86400.0)])
def test_the_field_is_that_of_the_start_of_the_step(tmp_path, reader, between):
    """The second record is nine times the first.  ``K`` does not change along the layer, so every kick
    is accepted, and its length is the square root of ``K`` at the start of the step, on the line between
    the two records.

    Mutants, each red: the first record; the next record; the field at the end of the step."""
    dt = 600.0
    want = np.sqrt(1.0 + 8.0 * np.arange(4) * dt / between)
    got = _lengths(tmp_path, reader, (1.0, 9.0), 4, dt=dt)
    np.testing.assert_allclose(got, want * np.ones((2, 5, 1)), rtol=2e-3)


def test_without_interpolation_the_field_is_that_of_the_record(tmp_path):
    """``temporal_interp: false``: one record per step.  Mutant: the next record."""
    got = _lengths(tmp_path, "fesom2", (1.0, 4.0, 1.0, 1.0), 3, dt=3600.0, temporal_interp=False)
    np.testing.assert_allclose(got, np.array([1.0, 2.0, 1.0]) * np.ones((2, 5, 1)), rtol=2e-3)


# ---------------------------------------------------------------------------
# the kick after the rules of the coast
# ---------------------------------------------------------------------------

def _walk(kh, **kw):
    return {"diffusion": {"enabled": True, "scheme": "hastings1970", "kh_zonal": kh, "kh_meridional": kh,
                          "seed": 3, **kw}}


@pytest.mark.parametrize("layout", ["node", "sides", "moving"])
def test_the_kick_after_the_rule_of_the_coast_is_the_same_kick(tmp_path, layout):
    """400 particles on the western side of a cape, a current of 0.6 m/s along it to the north, past its
    tip, kicks of 40 km and ``A_z``, three steps of a day.  With a wind of nothing the line of the flow
    is followed and the kick made after that: the numbers are those of the run without wind, bit for
    bit, also where the kick leads down the other side of the cape.  ``moving``: cell sides with layers
    that move with the surface.

    Mutants, each red: the kick made in the step in a run with wind too (one line is drawn from the
    start of the step to the end of the kick, over the cape, and the particle ends); the kick made
    twice; ``moving``: the later kick without the thickness of the end of the step."""
    _the_same_with_no_wind(tmp_path, layout, _walk(4e4 ** 2 / (2.0 * ic.DAY), az_enabled=True, az_const=1e-3))


def _the_same_with_no_wind(tmp_path, layout, walk):
    sea_kw = dict(days=strip._records(ic.DAY, 4), three_d=True, v=0.6,
                  land=lambda lon, lat: strip._wall(lon, lat) & (lat < -65.0))
    sea = (side.nemo(tmp_path, **sea_kw)[0] if layout != "node"
           else ic.ocean(tmp_path, "node", step=0.5, **sea_kw))
    if layout == "moving":
        with xr.open_dataset(tmp_path / "ocean_T.nc") as ds, xr.open_dataset(tmp_path / "mesh.nc") as mesh:
            ds, rest = ds.load(), mesh["e3t_0"].values
        stretch = np.resize([1.0, 1.1, 0.9, 1.05], ds["temp"].shape[0])
        ds["e3t"] = ds["temp"].dims, stretch[:, None, None, None] * rest, {"units": "m"}
        ds.to_netcdf(tmp_path / "ocean_T.nc")
    rng = np.random.default_rng(0)
    seeds = [tuple(p) for p in zip(rng.uniform(-50.3, -50.05, 400), rng.uniform(-65.4, -65.1, 400),
                                   rng.uniform(1.0, 300.0, 400))]
    wind = {"atmos": ic.wind(tmp_path, strip._records(ic.DAY, 4), 0.0, 0.0, half=12.0)}
    got = []
    for name, streams, modules in (("plain", {}, None), ("wind", wind, {"windage": {
            "stream": "atmos", "wind_factor": 0.03, "max_forcing_interval_h": 240}})):
        folder = tmp_path / name
        folder.mkdir()
        got.append(strip._track(strip._config(folder, sea, seeds, streams, modules, dt=ic.DAY, n_steps=3,
                                              numerics=walk)))
    plain, wind = got
    first = plain["lon"][:, 0], plain["lat"][:, 0]
    assert ((first[0] > strip.WALL[1]) & (first[1] < -65.0)).sum() > 5
    assert (plain["status"][:, -1] == ALIVE).mean() > 0.9
    moved = np.abs(np.diff(plain["lon"], axis=1)) > 0.05
    assert 0.3 < moved.mean() < 0.95 and (np.diff(plain["z"], axis=1) != 0).any()
    for k in ("lon", "lat", "z", "status", "failure_reason"):
        np.testing.assert_array_equal(wind[k], plain[k], err_msg=k)


def test_the_uniform_kick_on_cell_sides_comes_after_the_rule_of_the_coast(tmp_path):
    """The same with ``scheme: uniform``, whose kick on cell sides looks at the coast itself.  Mutant: that
    kick made in the step: 9 of the 400 particles, which went round the cape, end at it."""
    walk = _walk(4e4 ** 2 / (2.0 * ic.DAY), az_enabled=True, az_const=1e-3)
    walk["diffusion"]["scheme"] = "uniform"
    _the_same_with_no_wind(tmp_path, "sides", walk)


@pytest.mark.parametrize("layout", ["node", "sides"])
def test_wind_along_a_cape_loses_no_particle(tmp_path, layout):
    """Wind along both sides of a cape of 23 km, still water, kicks of 40 km: the wind leads none onto
    land, so every particle is in the water to the end, and none passes over the cape away from its tip.

    Mutant: the line of the kick not looked at."""
    sea_kw = dict(days=strip._records(ic.DAY, 4), three_d=True, v=0.0,
                  land=lambda lon, lat: strip._wall(lon, lat) & (lat < -65.0))
    sea = (side.nemo(tmp_path, **sea_kw)[0] if layout == "sides"
           else ic.ocean(tmp_path, "node", step=0.5, **sea_kw))
    rng = np.random.default_rng(1)
    seeds = [tuple(p) for p in zip(rng.uniform(-50.3, -50.05, 400), rng.uniform(-66.0, -65.3, 400),
                                   rng.uniform(1.0, 300.0, 400))]
    t = strip._track(strip._config(
        tmp_path, sea, seeds, {"atmos": ic.wind(tmp_path, strip._records(ic.DAY, 4), 0.0, 5.0, half=12.0)},
        {"windage": {"stream": "atmos", "wind_factor": 0.03, "max_forcing_interval_h": 240}}, dt=ic.DAY,
        n_steps=3, numerics=_walk(4e4 ** 2 / (2.0 * ic.DAY))))
    assert (t["status"] == ALIVE).all()
    lon, lat = (np.c_[t[f"release_{k}"], t[k]] for k in ("lon", "lat"))
    assert not (strip._wall(lon, lat) & (lat < -65.0)).any()
    # the kick begins 13 km north of the start of the step, 0.117 degrees
    x0, x1, y0, y1 = lon[:, :-1], lon[:, 1:], lat[:, :-1] + 0.117, lat[:, 1:]
    over = (x0 < strip.WALL[0]) != (x1 < strip.WALL[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        at = y0 + (y1 - y0) * (np.mean(strip.WALL) - x0) / (x1 - x0)
    length = np.hypot((x1 - x0) * np.cos(np.deg2rad(65.3)), y1 - y0)
    # the water leads round a tip that reaches less than about 0.6 lengths beyond the line (engine.coast)
    assert over.sum() > 5 and (-65.0 - at[over] < 0.65 * length[over]).all()


# ---------------------------------------------------------------------------
# ice shelves
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ice(tmp_path_factory):
    """Ice of 100 m east of 1 E north of 60.2 N; ``Kh`` other in every layer."""
    y = cavity._grid()[1][cavity._grid()[2]].mean(axis=1)
    kh = 1000.0 / (1.0 + np.arange(cavity.N_LAYERS))
    return cavity.build(tmp_path_factory.mktemp("ice"),
                        lambda x: np.where((x > 1.0) & (y > 60.2), 100.0, 0.0), scalars={"Kh": kh})


def _field(**kw):
    return {"diffusion": {"enabled": True, "scheme": "hastings1970", "var_kh": "Kh", "seed": 5, **kw}}


def _sea(ice, folder):
    """The mesh of ``ice`` without the ice, with the same ``Kh`` of every layer."""
    sea = shelf.build(folder, u=0.0, extra={"Kh": 0.0})
    with xr.open_dataset(ice.shelf.data / "Kh.fesom.2010.nc") as ds:
        kh = ds.load()
    a = kh["Kh"].values
    kh["Kh"] = kh["Kh"].dims, np.broadcast_to(np.nanmax(a, axis=2, keepdims=True), a.shape)
    kh.to_netcdf(sea.data / "Kh.fesom.2010.nc")
    return sea


def test_no_kick_ends_in_the_ice(ice, tmp_path):
    """Particles around a corner of the ice, above and below its base, still water, steps of an hour with
    ``A_z``: none is lost or ends above the base.  In the first step a particle is where the same run
    without the ice has it, or, where that is in the ice, it has not moved at all.

    Mutant: the kick inside the step function (the rule of the ice then lets a particle slide along)."""
    rng = np.random.default_rng(2)
    n = 3000
    x, y, z = rng.uniform(0.9, 1.1, n), rng.uniform(60.15, 60.25, n), rng.uniform(5.0, 390.0, n)
    z = np.where((x > 1.0) & (y > 60.2), np.maximum(z, 101.0), z)
    t, free = (_run(shelf.config(c, tmp_path / name, np.c_[x, y, z], dt=3600.0, n_steps=24,
                                 numerics=_field(az_enabled=True, az_const=1e-2)))
               for name, c in (("ice", ice.shelf), ("sea", _sea(ice, tmp_path / "s"))))
    assert (t["status"] == ALIVE).all()
    assert (t["z"] >= ice.top_at(t["lon"], t["lat"]) - 1e-9).all()
    assert "stopped at its face" in t["log"] and "came onto its base" not in t["log"]
    lon, lat, there = t["lon"][:, 0], t["lat"][:, 0], (free["lon"][:, 0], free["lat"][:, 0])
    into = z < ice.top_at(*there)
    assert into.sum() > 20
    np.testing.assert_array_equal(lon[~into], there[0][~into])
    np.testing.assert_allclose(np.c_[lon, lat][into], np.c_[x, y][into], atol=1e-9)


def test_an_even_cloud_stays_even_beside_the_ice(ice, tmp_path):
    """One step with kicks of 2.7 km, all particles in one layer, evenly spread round the corner of the
    ice: in the water beside each of its two faces and at the corner as many come as go.

    Mutant: a kick into the ice ended at its face."""
    n, z = 300_000, 40.0
    layer = int(np.searchsorted(cavity.LEVELS, z, side="right")) - 1
    rng = np.random.default_rng(9)
    seeds = np.c_[rng.uniform(0.76, 1.22, n), rng.uniform(60.095, 60.285, n), np.full(n, z)]
    seeds = seeds[(seeds[:, 0] < 1.0) | (seeds[:, 1] < 60.2)]
    t = _run(shelf.config(ice.shelf, tmp_path / "r", seeds, n_steps=1, numerics=_field(),
                          dt=2700.0 ** 2 / (2.0 * 1000.0 / (1.0 + layer))))
    end = np.c_[t["lon"][:, -1], t["lat"][:, -1]]
    assert (t["status"] == ALIVE).all()
    for x0, x1, y0, y1 in ((0.95, 1.0, 60.175, 60.2), (0.975, 1.0, 60.2, 60.225), (1.0, 1.05, 60.1875, 60.2)):
        was, now = ((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1) for p in (seeds, end))
        came, went = np.count_nonzero(now & ~was), np.count_nonzero(was & ~now)
        print(f"beside the ice: {came} came, {went} went")
        assert came > 1000 and abs(came - went) < 3.0 * np.sqrt(came + went)


def test_the_open_sea_beside_ice_has_the_same_numbers(ice, tmp_path):
    """Far from the ice the run is that on the mesh without it, bit for bit.
    Mutant: another step in the draws of the later kick."""
    sea = _sea(ice, tmp_path / "sea")
    seeds = np.c_[np.full(200, 0.4), np.full(200, 60.23), np.linspace(2.0, 390.0, 200)]
    a, b = (_run(shelf.config(s, tmp_path / name, seeds, dt=1800.0, n_steps=12,
                              numerics=_field(az_enabled=True, az_const=1e-2)))
            for name, s in (("a", ice.shelf), ("b", sea)))
    for k in ("lon", "lat", "z"):
        np.testing.assert_array_equal(a[k], b[k])
    assert (a["lon"][:, -1] != a["lon"][:, 0]).mean() > 0.9


# ---------------------------------------------------------------------------
# with other parts of a run
# ---------------------------------------------------------------------------

def _sections(**kw):
    rng = np.random.default_rng(6)
    n = 60
    seeds = np.c_[rng.uniform(0.6, 1.2, n), rng.uniform(60.1, 60.3, n), rng.uniform(105.0, 390.0, n)]
    return seeds, {"numerics": _field(az_enabled=True, az_const=1e-2), **kw}


def test_the_field_as_a_sample_leaves_the_tracks(ice, tmp_path):
    """``Kh`` sampled along the tracks, and in a statistic: the tracks are the same bits.
    Mutant: a variable of a statistic taken off the records that the step reads."""
    stats = {"statistics": {
        "grids": {"g": {"lonlat": {"lon": [0.0, 2.0, 0.5], "lat": [60.0, 60.4, 0.2]}}},
        "variables": ["Kh"], "quantities": {"Kh": {"quantum": 1e-2, "max": 1e4}},
        "items": [{"name": "k", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["Kh"]}]}}
    seeds, base = _sections()
    base["numerics"]["sample_interp"] = "barycentric"
    got = [_run(shelf.config(ice.shelf, tmp_path / str(i), seeds, dt=1800.0, n_steps=10, **{**base, **more}))
           for i, more in enumerate(({}, {"mode": {"sample_vars": ["Kh"]}}, stats))]
    for t in got[1:]:
        for k in ("lon", "lat", "z", "status"):
            np.testing.assert_array_equal(t[k], got[0][k], err_msg=k)
    assert np.nanmax(got[1]["Kh"]) > 50.0


@pytest.mark.chain
def test_jobs_shards_and_records_read_ahead(ice, tmp_path):
    """Cut after steps 5 and 10, in two shards, with records read ahead: the numbers of one run.
    Mutants: the step of the call in the draws; the particles of a shard numbered from 0."""
    seeds, base = _sections()
    base["data"] = {"output_path": "tracks.nc"}

    def config(name, rows=slice(None), **more):
        return shelf.config(ice.shelf, tmp_path / name, seeds[rows], dt=1800.0, n_steps=14, **{**base, **more})
    whole_cfg = config("whole")
    assert shelf.kelp("run", whole_cfg, "--resume").code == 0
    whole = tmp_path / "whole"
    with xr.open_dataset(whole / "tracks.nc", decode_times=False) as ds:
        want = {k: ds[k].values for k in ("lon", "lat", "z", "status")}
    cut = config("cut")
    shutil.copy2(whole / "seeds.dat", tmp_path / "cut")
    assert [shelf.kelp("run", cut, "--resume", "--stop-every", "5").code for _ in range(3)] == [75, 75, 0]
    rh.assert_runs_equal(tmp_path / "cut", whole, traj_name="tracks.nc")
    for k, rows in enumerate((slice(0, 25), slice(25, None))):
        t = _run(config(f"s{k}", rows, data={"output_path": "tracks.nc", "particle_offset": rows.start}))
        for name in want:
            np.testing.assert_array_equal(t[name], want[name][rows], err_msg=name)
    ahead = _run(config("ahead", numerics={**base["numerics"], "prefetch_size": 3}))
    for name in want:
        np.testing.assert_array_equal(ahead[name], want[name], err_msg=name)


@pytest.mark.parametrize("layer,moves", [(0, True), (1, False)])
def test_particles_at_the_surface_have_the_first_layer(tmp_path, layer, moves):
    """Grains that rose to the surface and float there are kicked with ``K`` of the first layer.
    Mutant: the layer below taken."""
    kh = np.zeros(cavity.N_LAYERS)
    kh[layer] = 200.0
    c = cavity.build(tmp_path / "c", lambda x: 0.0 * x, scalars={"Kh": kh})
    seeds = np.c_[np.full(30, 1.03), np.full(30, 60.23), np.full(30, 0.0)]
    t = _run(shelf.config(c.shelf, tmp_path / "r", seeds, dt=1800.0, n_steps=8, numerics=_field(),
                          modules={"buoyancy": {"w_sink": {"source": "constant", "value": -1e-3},
                                                "surface_outcome": "to_surfaced",
                                                "bed_outcome": "clamp_alive"}}))
    assert (t["status"][:, 1:] == SURFACED).all() and (t["z"][:, 1:] == 0.0).all()
    way = np.abs(t["lon"][:, -1] - t["lon"][:, 1])
    assert (way > 0).all() if moves else (way < 1e-9).all()
