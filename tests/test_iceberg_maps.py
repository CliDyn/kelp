"""Icebergs over the sea bed of a map (``data.maps`` with ``modules.iceberg.bed_map``): a bank the
mesh does not have, the counter of missing values, the same bytes however the run is made, and what
is refused and said.

The depth under a berg is worked out here again from the array of the map, by the distance of every
cell to the written position; nothing comes from the module or its kernels.  The runs also pass the
check of ``tests/_iceberg_case`` of what holds in every record.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests._info_refusal import refusal as run_refusal
from tests import _iceberg_case as ic
from tests import _oil_case as oc
from tests import _resume_helpers as rh
from tests import _side_iceberg_case as side
from tests import _surface_drift_synth as sd
from tests import test_coast_line_runs as line
from tests._bitwise import assert_bitwise
from tests._iceberg_case import HOUR, LAT0, LON0, RATIO, SETTLED, SURFACED, row
from tests._map_file import centres, write
from tests.test_iceberg_restart import MAP as MELT_MAP
from tests.test_iceberg_restart import _drivers, _same  # noqa: F401  (_drivers: a fixture)
from tests.test_iceberg_runs import calm, info, refusal
from tests.test_map_sampling import _every_cell, _map

BED = {"map": "bed", "under": "footprint"}


def _with_map(path, under="footprint", **spec):
    """The keywords of ``ic.berg_config`` for a bed from ``path``."""
    return {"data": {"maps": {"bed": {"path": str(path), "variable": "z", "positive": "down",
                                      **spec}}},
            "berg": {"bed_map": {"map": "bed", "under": under}}}


def _bank(lon, lat):
    """400 m, a ridge of 150 m from 49.9 to 49.6 W south of 64.8 S (a quarter of a cell of the
    mesh), a shoal of 150 m at 49.51 W, 64.489 S and an island at 49.6 W, 64.7 S; no value east
    of 48.8 W."""
    bed = np.full(lon.shape, 400.0)
    bed[(lon > -49.9) & (lon < -49.6) & (lat < -64.8)] = 150.0
    bed[(np.abs(lon + 49.51) < 0.011) & (np.abs(lat + 64.489) < 0.006)] = 150.0
    bed[(lon > -49.7) & (lon < -49.5) & (np.abs(lat + 64.7) < 0.03)] = -20.0
    return np.where(lon < -48.8, bed, np.nan)


def _expected(m, t, first_length, under, mesh=400.0):
    """Depth of the bed under every berg at every record (records = steps), and where the map gives
    it.  The length of a step is that of the record before."""
    n, steps = t["lon"].shape
    length = np.c_[first_length, t["berg_length"][:, :-1]]
    radius = 0.5 * length if under == "footprint" else np.zeros((n, steps))
    found = _every_cell(m, t["lon"].ravel(), t["lat"].ravel(), radius.ravel()).reshape(n, steps)
    has = np.isfinite(found)
    return np.where(has, np.maximum(found, 1.0), mesh), has


@pytest.mark.parametrize("layout,rotation", [("node", None), ("element", None), ("healpix", None),
                                             ("node", "fesom2"), ("nemo", None)])
def test_a_bank_the_mesh_does_not_have(tmp_path, layout, rotation):
    """The bed of the mesh is 400 m deep everywhere.  Over the map a berg of 200 m draft drifts onto
    the ridge and stays; one of 8 km length whose centre passes 1.2 km north of the shoal runs
    aground by its footprint and passes with ``under: centre``; one of 50 m draft runs onto the
    island, where the water is 1 m deep; one north of them all drifts off the map, floats there over
    the mesh and counts the steps.  Without the map all of them drift by.  The written depth of the
    water is the least depth of the map under the berg, on nodes, elements, HEALPix cells, on a
    turned mesh and on the cells of a C-grid.

    Mutants: the depth of the mesh in place of the map -> red; the position not turned back -> red
    (fesom2); the radius the whole length -> red; the depth not held at 1 m -> red; a missing value
    not counted -> red."""
    recs = np.arange(0.0, 6.3, 0.25)
    if layout == "nemo":
        sea, config = side.nemo(tmp_path, days=recs, u=0.25)[0], side.config
    else:
        sea, config = ic.ocean(tmp_path, layout, days=recs, u=0.25,
                               half=6.0 if layout == "healpix" else 4.0), ic.berg_config
    path = write(tmp_path / "bed.nc", centres(-52, -48, 0.02), centres(-66, -64, 0.01), _bank)
    lon, lat = centres(-52, -48, 0.02), centres(-66, -64, 0.01)
    m = _map(lon, lat, _bank(*np.meshgrid(lon, lat)))
    sizes = [(900, 800, 200), (8000, 5000, 200), (600, 500, 50), (900, 800, 200)]
    starts = [(LON0 - 0.3, LAT0), (LON0 - 0.3, -64.478), (LON0 - 0.3, -64.7), (LON0 - 0.3, -64.2)]
    seeds = [row(*p, a, b, d / RATIO) for p, (a, b, d) in zip(starts, sizes)]
    streams = {"atmos": calm(tmp_path, recs)}
    kw = dict(dt=3 * HOUR, n_steps=48, mesh={"rotation": rotation} if rotation else {})
    ends = {}
    for under in (None, "footprint", "centre"):
        t = ic.run(config(tmp_path, sea, seeds, streams, output=f"{under}.nc", **kw,
                          **({} if under is None else _with_map(path, under))))
        ends[under] = t["status"][:, -1].tolist()
        if under is None:
            assert "berg_n_no_map" not in t
            continue
        bed, has = _expected(m, t, [s[0] for s in sizes], under)
        np.testing.assert_allclose(t["berg_water_depth"], bed, rtol=1e-6)
        np.testing.assert_array_equal(t["berg_n_no_map"], (~has).sum(axis=1))
        off = [1, 3] if under == "centre" else [3]          # they drift off the map in the east
        assert (t["berg_n_no_map"] > 10).nonzero()[0].tolist() == off
        assert not t["berg_n_no_bed"].any()
        assert t["berg_water_depth"][2, -1] == 1.0
        assert f"the map of the bed had no value in {(~has).sum()} steps" in t["log"]
    drift, stand = SURFACED, SETTLED
    assert ends == {None: [drift] * 4, "footprint": [stand, stand, stand, drift],
                    "centre": [stand, drift, stand, drift]}


def test_surface_run(tmp_path):
    """A run on the surface layer alone reads the map too: the ridge stops the berg.

    Mutant: the kernel of the 3-D run in a 2-D one -> red (refused)."""
    recs = np.arange(0.0, 3.3, 0.25)
    sea = ic.ocean(tmp_path, days=recs, u=0.25, three_d=False)
    path = write(tmp_path / "bed.nc", centres(-52, -48, 0.02), centres(-66, -64, 0.01), _bank)
    t = ic.run(ic.berg_config(tmp_path, sea, [row(LON0 - 0.3, LAT0, 900, 800, 200 / RATIO),
                                              row(LON0 + 1.3, LAT0, 900, 800, 200 / RATIO)],
                              {"atmos": calm(tmp_path, recs)}, dt=3 * HOUR, n_steps=24,
                              **_with_map(path)))
    assert t["status"][0, -1] == SETTLED and t["berg_water_depth"][0, -1] == 150.0
    assert t["berg_n_no_map"].tolist() == [0, 24] and t["status"][1, -1] == SURFACED


@pytest.mark.parametrize("layout", ["node", "sides"])
def test_the_bed_where_a_slide_ends(tmp_path, layout):
    """In one step of 18 h a wind to the east takes two bergs to a wall and a third one past
    nothing: the depth of the water is that of the map where the slide along the wall ends, neither
    where the step began nor behind the wall.  The bed of the map is a plane, so its bilinear value
    is exact.

    Mutant: the map read at the position before the coast check -> red."""
    dt = 18 * HOUR
    recs = line._records(dt)
    sea = line._sea(tmp_path, layout, recs)
    plane = lambda lon, lat: 2000.0 + 3000.0 * (lat + 65.0) + 500.0 * (lon + 50.0)
    path = write(tmp_path / "bed.nc", centres(-54, -47, 0.05), centres(-66, -64, 0.05), plane)
    seeds = [row(-50.05, -65.1, 60, 40, 30), row(-50.05, -64.8, 300, 200, 30),
             row(-52.4, -64.8, 300, 200, 30)]
    t = ic.run(line._config(tmp_path, sea, seeds, {"atmos": ic.wind(tmp_path, recs, 35.0, 0.0)},
                            {"iceberg": {"max_forcing_interval_h": 48}}, dt=dt,
                            integrator="euler", **_with_map(path, "centre")))
    assert t["berg_n_slid"].tolist() == [1, 1, 0]
    lon, lat = t["lon"][:, 0], t["lat"][:, 0]
    assert (np.abs(lat[:2] - [-65.1, -64.8]) > 1e-3).all()      # 3 m of depth and more
    np.testing.assert_allclose(t["berg_water_depth"][:, 0], plane(lon, lat), rtol=0, atol=0.05)


# ---------------------------------------------------------------------------
# the same bytes
# ---------------------------------------------------------------------------

def _relief(lon, lat):
    """The bank of the fleet with an edge the mesh cannot have, without values in the north-east."""
    bed = np.where((lon > -50.03) & (lat < -65.02), 200.0 + 3.0 * np.sin(20.0 * lon), 400.0)
    return np.where((lon > -47.0) & (lat > -64.5), np.nan, bed)


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """The fleet with every event, over the map, in one job."""
    folder = tmp_path_factory.mktemp("whole")
    path = write(folder / "bed.nc", centres(-60, -40, 0.05), centres(-70, -60, 0.05), _relief)
    kw = _with_map(path)
    cfg, sea, streams = ic.fleet(folder, statistics=MELT_MAP, output="out.zarr", **kw)
    oc.quietly(lambda: rh.uncut(cfg))
    store = rh._discover_outputs(folder)[0]
    t = ic.read(store)
    ic.check_every_record(t)
    assert t["berg_n_no_map"][6] > 0 and t["berg_n_grounded"].sum() >= 3
    return SimpleNamespace(folder=folder, cfg=cfg, sea=sea, streams=streams, store=store, t=t,
                           path=path)


def _again(whole, folder, **kw):
    return ic.fleet(folder, whole.sea, whole.streams, **{
        "statistics": MELT_MAP, "output": "out.zarr", "seeds": whole.folder / "seeds.dat",
        **_with_map(whole.path), **kw})[0]


def test_a_map_equal_to_the_bed_of_the_mesh(tmp_path):
    """Over a flat bed of 200 m under a tide, on which bergs run aground and float again, the map of
    the same bed changes no byte of any variable; the output has the counter, 0, and names the map.

    Mutant: the depth not rounded to the precision of the map -> red (the last bit)."""
    recs = np.arange(0.0, 6.3, 0.25)
    sea = ic.ocean(tmp_path, days=recs, u=0.1, bed=200.0,
                   ssh=lambda d, z, lon, lat: 1.2 * np.sin(np.pi * d) + 0.0 * lon)
    path = write(tmp_path / "bed.nc", centres(-60, -40, 0.1), centres(-70, -60, 0.1),
                 lambda lon, lat: 200.0 + 0.0 * lon)
    seeds = [row(LON0 - 1, LAT0 + 0.4 * i, 5000, 800, d / RATIO)
             for i, d in enumerate((199.5, 200.3, 203.0, 100.0))]
    out, streams = {}, {"atmos": calm(tmp_path, recs)}
    for name, kw in (("mesh", {}), ("map", _with_map(path))):
        out[name] = ic.run(ic.berg_config(tmp_path, sea, seeds, streams, dt=3 * HOUR, n_steps=48,
                                          output=f"{name}.nc", **kw))
    assert out["mesh"]["berg_n_refloated"].sum() >= 3
    assert not out["map"].pop("berg_n_no_map").any()
    _same(out["map"], out["mesh"], "map")
    a, b = (ic.attrs(tmp_path / f"{name}.nc") for name in ("map", "mesh"))
    assert (a.pop("iceberg_bed"), a.pop("iceberg_bed_map")) == ("map", "bed.nc, z, footprint")
    volatile = ("history", "kelp_run_record", "modules_record")
    assert ({k: str(v) for k, v in a.items() if k not in volatile}
            == {k: str(v) for k, v in b.items() if k not in volatile})


def test_resumed(whole, tmp_path):
    """Three jobs give the files of the run in one job, the counter of the map with them.

    Mutant: the bed of the mesh from the second job on -> red."""
    cfg, codes = _again(whole, tmp_path), []
    oc.quietly(lambda: codes.extend(rh.jobs(cfg, (3, 17))))
    assert codes == [75, 75, 0]
    rh.assert_runs_equal(tmp_path, whole.folder, label="cut")


def test_another_map_is_not_resumed(whole, tmp_path):
    """A stopped job goes on over the same map only: another file under the same name, another rule,
    another reading of the file and no map are refused with the name of the setting.

    Mutants: ``maps.<name>`` not in the fingerprints -> red (the changed file goes on); ``bed_map``
    left out of the canonical configuration -> red."""
    path = write(tmp_path / "bed.nc", centres(-60, -40, 0.05), centres(-70, -60, 0.05), _relief)
    cfg = _again(whole, tmp_path, statistics=None, **_with_map(path))
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 5)[0] == 75
    for named, kw in ((r"modules\.iceberg\.config\.bed_map", _with_map(path, "centre")),
                      (r"run\.data\.maps", {"data": {}, "berg": {}}),
                      (r"run\.data\.maps\.bed\.positive", _with_map(path, positive="up"))):
        _again(whole, tmp_path, statistics=None, **kw)
        with run_refusal(ValueError, match=named):
            oc.kelp("run", cfg, "--resume")
    _again(whole, tmp_path, statistics=None, **_with_map(path))
    write(path, centres(-60, -40, 0.05), centres(-70, -60, 0.05),
          lambda lon, lat: _relief(lon, lat) + 1.0)
    with run_refusal(ValueError, match=r"data_stat\.maps\.bed"):
        oc.kelp("run", cfg, "--resume")


def test_a_store_written_again_is_not_resumed(whole, tmp_path):
    """New values in the chunks of the same Zarr store stop the resumed run as a new file does.

    Mutant: only the top level of the store in the fingerprint -> red (the run goes on)."""
    import xarray as xr
    path = tmp_path / "bed.zarr"
    lon, lat = centres(-60, -40, 0.05), centres(-70, -60, 0.05)
    bed = xr.DataArray(_relief(*np.meshgrid(lon, lat)), dims=("lat", "lon"), attrs={"units": "m"},
                       coords={"lon": ("lon", lon, {"units": "degrees_east"}),
                               "lat": ("lat", lat, {"units": "degrees_north"})}).to_dataset(name="z")
    bed.to_zarr(path, zarr_format=3)                    # the chunks lie in folders of their own
    cfg = _again(whole, tmp_path, statistics=None, **_with_map(path))
    assert oc.kelp("run", cfg, "--resume", "--stop-every", 5)[0] == 75
    (bed[["z"]].drop_vars(["lon", "lat"]) + 1.0).to_zarr(path, mode="r+")
    with run_refusal(ValueError, match=r"data_stat\.maps\.bed"):
        oc.kelp("run", cfg, "--resume")


def test_a_shoal_under_a_long_berg_beside_the_mesh(tmp_path):
    """A berg of 200 km near the western edge of the mesh has a shoal under it 1.6 degrees beyond
    that edge; ``under: centre`` reads the map no farther than before.

    Mutant: a box of one degree around the mesh for ``footprint`` -> red (400 m)."""
    from types import SimpleNamespace
    from kelp.core.config import MapConfig
    from kelp.engine.maps import load_run_map
    from kelp.engine.registry import BedMapUse
    mesh = SimpleNamespace(nodes_lon=np.array([-52.0, -48.0, -48.0, -52.0]),
                           nodes_lat=np.array([-66.0, -66.0, -63.0, -63.0]),
                           elem_nodes=np.array([[0, 1, 2, 3]]), rotation_angles=None)
    path = write(tmp_path / "bed.nc", centres(-60, -40, 0.1), centres(-70, -60, 0.1),
                 lambda lon, lat: np.where((np.abs(lon + 53.6) < 0.06) & (np.abs(lat + 65.05) < 0.06),
                                           50.0, 400.0))
    config = SimpleNamespace(data=SimpleNamespace(
        maps={"bed": MapConfig("bed", path, "z", positive="down")}))
    west = {}
    for under in ("footprint", "centre"):
        use = SimpleNamespace(bed_map=BedMapUse(module="iceberg", map="bed", under=under, length="berg_length"))
        bed = load_run_map(config, mesh, use)
        west[under] = bed.lonlat.lon[0]
        found = bed.depth(np.array([-51.9]), np.array([-65.05]), np.array([200e3]))
        assert found.tolist() == [50.0 if under == "footprint" else 400.0]
    assert west["footprint"] < -57.0 and west["centre"] > -53.2


def test_the_reach_is_that_of_the_longest_berg():
    """Half of the greatest length the module takes.  Mutant: the limit raised alone -> red."""
    from kelp.engine.maps import REACH
    from kelp.modules import iceberg
    assert 2.0 * REACH == iceberg.SIZE_RANGES["length_m"][1]


def test_shards_and_their_seeds(whole, tmp_path):
    """Two shards, merged, are the whole run; the tool that makes the seeds of the meltwater reads
    the depth of the map from it."""
    parts = oc.split(whole.cfg, tmp_path / "shards", 2)
    for part in parts:
        code, text = oc.kelp("run", part)
        assert code == 0, text
    oc.quietly(lambda: oc.utils("concat_trajectories").main(
        [str(tmp_path / "out.zarr"), *(str(p.parent / "out.zarr") for p in parts)]))
    rh.assert_stores_bitwise(tmp_path / "out.zarr", whole.store, label="shards",
                             skip_attrs=("kelp_run_record", "sharded_from"))
    from tests.test_iceberg_chain import rows, seed_tool, tool
    seed_tool(tool.meltwater, [tmp_path / "out.zarr"], tmp_path / "water.dat", mass=1e9)
    assert len(rows(tmp_path / "water.dat")) > 10


def test_two_realizations(whole, tmp_path):
    """Both realizations of a run read the one map: each is the single run from its start."""
    kw = dict(statistics=None, output="out.nc", change=lambda doc: doc["time"].update(n_steps=12))
    ic.launch(_again(whole, tmp_path / "two", time={"num_runs": 2, "run_interval": 4}, **kw))
    for k in range(2):
        single = ic.run(_again(whole, tmp_path / f"one{k}", time={"start_time_idx": 4 * k}, **kw))
        _same(ic.read(tmp_path / "two" / f"out_r{k}.nc"), single, f"realization {k}")


# ---------------------------------------------------------------------------
# what is said and refused
# ---------------------------------------------------------------------------

def _small(folder, **kw):
    recs = np.arange(0.0, 1.1, 0.25)
    folder.mkdir(exist_ok=True)
    sea = ic.ocean(folder, days=recs)
    seeds = [row(lon, LAT0, 900, 800, 200) for lon in (LON0, -47.9, LON0 - 1.0)]
    return ic.berg_config(folder, sea, seeds, {"atmos": calm(folder, recs)}, dt=6 * HOUR,
                          n_steps=2, **kw)


def test_info(tmp_path):
    """``kelp info`` and the run name the file, the part of it that is read, the cells, the memory,
    the depths and the release points without a value; a map coarser than the mesh is warned about
    once.

    Mutants: a warning whatever the size of the cells -> red; the points with a value counted ->
    red."""
    fine = write(tmp_path / "bed.nc", centres(-180, 180, 0.5), centres(-90, 90, 0.5),
                 lambda lon, lat: np.where(lon > -48.0, np.nan, np.where(lat > -61.0, -35.0,
                                                                         420.0)))
    cfg = _small(tmp_path / "a", **_with_map(fine))
    lines = ("Maps (data.maps):\n"
             "  bed: bed.nc, z\n"
             "    box:      lon -61.00 to -39.00, lat -71.25 to -58.75, 46 x 26 cells of 23.5 x "
             "55.6 km, 0.0 MB\n"
             "    depth:    -35 to 420 m (land is negative)\n"
             "    release:  1 of 3 points without a value\n")
    text = info(cfg)
    assert lines in text and "coarse" not in text and "warning: data.maps" not in text
    assert ("modules.iceberg:   bed: the map bed (bed.nc, z), the least depth within half a length "
            "of the centre; the mesh where the map has no value") in text
    t = ic.run(cfg)
    assert lines in t["log"] and not any("data.maps" in w for w in t["warnings"])
    assert t["berg_n_no_map"].tolist() == [0, 2, 0]

    coarse = write(tmp_path / "coarse.nc", centres(-180, 180, 2), centres(-90, 90, 2),
                   lambda lon, lat: 400.0 + 0.0 * lon)
    cfg = _small(tmp_path / "b", **_with_map(coarse))
    said = "data.maps.bed: the cells of the map (222 km) are larger than the median distance of the"
    assert info(cfg).count(said) == 1
    assert sum(said in w for w in ic.run(cfg)["warnings"]) == 1


def test_info_of_a_map_without_values_and_of_pulses(tmp_path):
    """A map without a value over the mesh is said to have none, and every pulse counts in the
    release points, in ``kelp info`` as in the run.

    Mutants: the range of no value asked for -> red (an error); the points of one pulse in
    ``kelp info`` -> red (2 of 3)."""
    path = write(tmp_path / "bed.nc", centres(-60, -40, 0.5), centres(-70, -60, 0.5),
                 lambda lon, lat: np.nan * lon)
    cfg = _small(tmp_path / "run", time={"n_pulses": 2, "pulse_interval": 6 * HOUR},
                 **_with_map(path))
    lines = "    depth:    no value in the box\n    release:  6 of 6 points without a value\n"
    assert lines in info(cfg)
    assert lines in ic.run(cfg)["log"]


def test_refused(tmp_path):
    """The run and ``kelp info`` refuse in the same words, before any output: a map nobody reads, a
    map that is not there, one of another place, and a module without its map."""
    path = write(tmp_path / "bed.nc", centres(0, 20, 0.5), centres(-90, 90, 0.5),
                 lambda lon, lat: 400.0 + 0.0 * lon)
    kw = _with_map(path)
    folder = tmp_path / "run"
    assert "bed.nc has no cell over the mesh (lon -54.00 to -46.00" in refusal(_small(folder, **kw))
    assert refusal(_small(folder, data=kw["data"])) == (
        "data.maps.bed is read by no module; remove it")
    assert refusal(_small(folder, berg=kw["berg"])) == (
        "modules.iceberg: bed_map: data.maps has no map 'bed'; valid: a map data.maps.bed")
    assert "data.maps.bed: cannot open " in refusal(_small(folder, **_with_map("none.nc")))


def test_a_direct_call_needs_the_map(tmp_path, monkeypatch):
    """``run_single_realization`` for a module with a map refuses a call that does not give it.

    Mutant: the check left out -> red (the run goes on over the bed of the mesh)."""
    from kelp.engine import maps
    path = write(tmp_path / "bed.nc", centres(-60, -40, 0.5), centres(-70, -60, 0.5),
                 lambda lon, lat: 400.0 + 0.0 * lon)
    cfg = _small(tmp_path / "run", **_with_map(path))
    monkeypatch.setattr(maps, "load_run_map", lambda *a: None)
    with pytest.raises(ValueError, match="modules.iceberg: the bed comes from the map 'bed' and "
                                         "bed_map does not give it"):
        ic.launch(cfg)
