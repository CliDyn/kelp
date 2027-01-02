"""``modules.tides`` on the meshes of the other models: FESOM 1.4, HEALPix, and velocities on the cell sides
(NEMO, MITgcm) in 2-D and in 3-D on z-levels.

The water of the model is at rest or moves with one speed, the atlas is made up and uniform.  Expected paths come
from the test's own integration."""
import numpy as np
import pytest
import yaml

from tests import _iceberg_case as ic
from tests import _side_iceberg_case as side
from tests import _surface_drift_synth as sd
from tests._tides_files import write_fes
from tests.test_tides_run import EAST, NORTH, CONS, tide

LON0, LAT0 = ic.LON0, ic.LAT0
HOURS = 24
DAYS = np.arange(0.0, 2.1, 0.25)


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def bed(lon, lat):
    """300 m in the west to 100 m in the east, 50 m per degree."""
    return np.clip(200.0 - 50.0 * (np.asarray(lon) - LON0), 100.0, 300.0) + 0.0 * np.asarray(lat)


def sea(folder, mesh, *, three_d=True, u=0.05, floor=bed):
    """The files of a model around (50 W, 65 S)."""
    if mesh == "healpix":
        return ic.ocean(folder, "healpix", days=DAYS, three_d=three_d, u=u, bed=floor)
    if mesh == "nemo":
        return side.nemo(folder, days=DAYS, three_d=three_d, u=u, bed=floor)[0]
    return side.mitgcm(folder, days=DAYS, three_d=three_d, u=u)[0]


def tides(folder, east=EAST, north=NORTH, **kw):
    write_fes(folder, CONS, lambda c, x, y: east[c], lambda c, x, y: north[c])
    return {"tides": {"atlas": "fes2014", "path": str(folder), "constituents": list(CONS), **kw}}


def config(folder, ocean, modules, seeds, *, dt=600.0, steps=HOURS * 6, streams=None, **kw):
    """The run of ``ocean`` with ``modules`` in place of the iceberg."""
    def change(doc):
        doc["modules"] = modules
    make = ic.berg_config if ocean.layout == "healpix" else side.config
    return make(folder, ocean, sd.seeds_file(folder / "seeds.dat", seeds), streams or {}, dt=dt, n_steps=steps,
                change=change, integrator=kw.pop("integrator", "rk4"), **kw)


def go(folder, ocean, modules, seeds, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    return sd.traj(sd.run(config(folder, ocean, modules, seeds, **kw))["traj"])


@pytest.mark.parametrize("mesh,three_d", [("healpix", False), ("healpix", True), ("nemo", False), ("nemo", True),
                                          ("mitgcm", True)])
def test_current_plus_tide(tmp_path, mesh, three_d):
    """The end is that of the sum of the current and the tide; without the module it is not."""
    ocean = sea(tmp_path / "sea", mesh, three_d=three_d, floor=300.0)
    t = go(tmp_path / "a", ocean, tides(tmp_path / "atlas"), [(LON0 + 0.1, LAT0 + 0.1, 20.0)])
    lon, lat = sd.rk4_geo([LON0 + 0.1], [LAT0 + 0.1], lambda t, x, y: (0.05 + tide(t)[0], tide(t)[1]), 60.0,
                          60 * HOURS)
    off = np.hypot(*sd.local_m(float(lon[0]), float(lat[0]), float(t["lon"][0, -1]), float(t["lat"][0, -1])))
    assert (t["status"] == 1).all() and off < 5.0
    if three_d:
        # a flat bed: no vertical motion; the floor of the MITgcm files differs from cell to cell
        assert np.abs(t["z"] - 20.0).max() < (4.0 if mesh == "mitgcm" else 1e-6)


@pytest.mark.parametrize("mesh", ["healpix", "nemo"])
def test_share_of_the_depth_over_a_slope(tmp_path, mesh):
    """Over a slope of 50 m per degree the particle keeps z / H, and the way back ends where it began.
    On cell sides a particle that passes into the next cell keeps its share of the layer it is in, also without a
    tide.  In the lowest layer, which is 25 m thinner from cell to cell here, that is a jump on top, and it is
    taken back when the tide brings the particle back.  On HEALPix the bed of the pixel holds the lowest one."""
    ocean = sea(tmp_path / "sea", mesh, u=0.0)
    module = tides(tmp_path / "atlas", {"m2": 1.0 + 0j, "k1": 0j}, {"m2": 0j, "k1": 0j})
    share = np.array([0.1, 0.4, 0.8])
    seeds = [(LON0 + 0.02, LAT0 + 0.1, float(s * bed(LON0 + 0.02, LAT0))) for s in share]
    t = go(tmp_path / "a", ocean, module, seeds)
    assert (t["status"] == 1).all() and np.ptp(t["lon"], axis=1).min() > 0.2
    off = np.abs(t["z"] / bed(t["lon"], t["lat"]) - share[:, None])
    assert off[:2].max() < 0.004 and off[2].max() < 0.1
    back = 50 + np.abs(t["lon"][2, 50:] - seeds[2][0]).argmin()
    assert mesh == "healpix" or off[2, back] < 0.004
    # and in time from the end: the two higher ones are again where they were released
    ends = [(float(t["lon"][i, -1]), float(t["lat"][i, -1]), float(t["z"][i, -1])) for i in range(2)]
    b = go(tmp_path / "b", ocean, module, ends, mode={"time_dir": -1.0}, time={"start_time_idx": 4})
    assert np.hypot(*sd.local_m(LON0 + 0.02, LAT0 + 0.1, b["lon"][:, -1], b["lat"][:, -1])).max() < 5.0
    np.testing.assert_allclose(b["z"][:, -1], [s[2] for s in seeds[:2]], atol=0.6)


def test_near_a_step_of_the_bed(tmp_path):
    """200 m and 100 m deep cells side by side: a particle near the bed of the deep cell stays in the water, at or
    above the bed of the cell it is in, and does not end higher than the water that rises over the step."""
    step = lambda lon, lat: np.where(np.asarray(lon) < LON0, 200.0, 100.0)
    ocean = sea(tmp_path / "sea", "nemo", u=0.0, floor=step)
    module = tides(tmp_path / "atlas", {"m2": 1.0 + 0j, "k1": 0j}, {"m2": 0j, "k1": 0j})
    seeds = [(LON0 - 0.1, LAT0 + 0.1, 190.0), (LON0 + 0.1, LAT0 + 0.1, 95.0), (LON0 - 0.1, LAT0 + 0.1, 20.0)]
    t = go(tmp_path / "a", ocean, module, seeds)
    assert (t["status"] == 1).all()
    assert (t["z"] <= step(t["lon"], 0.0)).all() and (t["z"] > 0.0).all()
    assert t["z"][2].min() > 9.0 and t["z"][2].max() < 21.0


def test_the_bed_at_the_corners(tmp_path):
    """Between cells whose floors follow a slope the bed at a corner is that of the slope; elsewhere the mesh has its
    own.  Mutant: ``mesh.depth`` (the deepest cell around a corner) -> half a cell too deep."""
    from kelp.core.config import load_config
    from kelp.engine.harmonics import node_beds
    from kelp.readers import get_reader, load_run_mesh
    grid = {}
    for mesh in ("nemo", "healpix"):
        ocean = sea(tmp_path / mesh, mesh)
        cfg = load_config(str(config(tmp_path / mesh, ocean, tides(tmp_path / "atlas"), [(LON0, LAT0, 1.0)])))
        grid[mesh] = load_run_mesh(get_reader(cfg.mesh.type), cfg)
    assert node_beds(grid["healpix"]) is None
    nemo = grid["nemo"]
    beds, lon, lat = node_beds(nemo), np.asarray(nemo.nodes_lon), np.asarray(nemo.nodes_lat)
    inner = (np.abs(lon - LON0) < 1.0) & (np.abs(lat - LAT0) < 1.1)
    assert inner.sum() >= 4
    np.testing.assert_allclose(beds[inner], bed(lon[inner], lat[inner]), atol=1e-3)
    assert (np.asarray(nemo.depth)[inner] - beds[inner]).min() > 5.0


def test_the_share_at_the_bed(tmp_path):
    """The share of the tide in the lowest layer, from the last interface above the bed, of the cell that holds a
    point.  Mutant: the first cell for every point."""
    from kelp.core.config import load_config
    from kelp.engine.harmonics import HarmonicSource
    from kelp.numerics.tides import power_law_share
    from kelp.readers import get_reader
    ocean = sea(tmp_path / "sea", "nemo", floor=lambda lon, lat: np.where(np.asarray(lon) < LON0, 300.0, 110.0))
    cfg = load_config(str(config(tmp_path, ocean, tides(tmp_path / "atlas"), [(LON0, LAT0, 1.0)])))
    reader = get_reader(cfg.mesh.type)
    grid = reader.load_mesh(cfg.mesh)
    source = HarmonicSource.__new__(HarmonicSource)
    source._bed_share, source.node_top, source.node_bed = None, None, None
    got = source._share_at_bed(grid, np.array([LON0 - 1.0, LON0 + 1.0]), np.full(2, LAT0 + 0.1))
    lowest = [max(z for z in ic.LEVELS if z < d) for d in (300.0, 110.0)]
    want = [float(power_law_share(0.5 * (d - z), d)) for d, z in zip((300.0, 110.0), lowest)]
    np.testing.assert_allclose(got, want, rtol=1e-9)


def test_an_iceberg_on_cell_sides_moves_with_the_tide(tmp_path):
    """Without wind and Coriolis differences set aside: a berg in still water goes the way of the tide, out and
    back, and hardly moves without it."""
    ocean = sea(tmp_path / "sea", "nemo", u=0.0, floor=400.0)
    streams = {"atmos": ic.wind(tmp_path, DAYS)}
    berg = {**ic.SIZE_COLUMNS, "temp_var": "temp", "salt_var": "salt", "atmos_stream": "atmos", "lock": False,
            "decay": False}
    far = {}
    for name, extra in (("still", {}), ("tide", tides(tmp_path / "atlas"))):
        t = go(tmp_path / name, ocean, {"iceberg": berg, **extra}, [ic.row(LON0 + 0.1, LAT0 + 0.1, 400.0, 300.0, 200.0)],
               streams=streams, integrator="rk2")
        far[name] = np.hypot(*sd.local_m(LON0 + 0.1, LAT0 + 0.1, t["lon"][0], t["lat"][0])).max()
    assert far["still"] < 100.0 and far["tide"] > 2000.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_fesom14(tmp_path, monkeypatch):
    """Currents on the levels: a uniform tide over still water, by the dates of the files, and the depth kept over
    the flat bed.  Mutant: the clock a day late."""
    import netCDF4
    from tests import test_fesom14_column_runs as fc
    from tests import test_fesom14_tracking as ft
    out = fc._run(tmp_path, monkeypatch, ft._zero, [(11.3, 41.2, 20.0)], tides(tmp_path / "atlas"))
    with netCDF4.Dataset(tmp_path / "tracks.nc") as d:
        first = netCDF4.num2date(d["time"][0] - 3600.0, d["time"].units, d["time"].calendar)
    t0 = float((np.datetime64(first.isoformat()) - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
    lon, lat = sd.rk4_geo([11.3], [41.2], lambda t, x, y: tide(t0 + t), 60.0, 60 * HOURS)
    way = np.hypot(*sd.local_m(11.3, 41.2, out["lon"][0], out["lat"][0]))
    off = np.hypot(*sd.local_m(float(lon[0]), float(lat[0]), out["lon"][0, -1], out["lat"][0, -1]))
    assert way.max() > 3000.0 and (out["status"] == 1).all() and off < 100.0
    assert np.abs(out["z"] - 20.0).max() < 1e-6
    assert out["tides_missing_steps"][0] == 0


@pytest.mark.parametrize("mesh,vertical,allowed", [
    ("fesom14", "z_level", True), ("healpix", "2d", True), ("side", "2d", True), ("side", "z_level", True),
    ("side", "terrain", True), ("fesomc", "sigma", True), ("fvcom", "2d", True), ("fvcom", "sigma", True), ("nemo", "2d", False)])
def test_where_it_runs(mesh, vertical, allowed):
    from kelp.engine.capabilities import RunFacts, verdict
    row = verdict(RunFacts(backend="numba", mesh=mesh, vertical=vertical, integrator="rk4", diffusion="off",
                           composition=None, time_dir=1.0), "tides")
    assert row.allowed is allowed and (allowed or "tidal" in row.reason)
