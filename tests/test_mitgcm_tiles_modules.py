"""Physics modules and statistics of the MITgcm reader on tiles that are turned against each other.

:func:`sea` writes one closed sea as one raster and cut into 16 tiles, with its ice; wind and waves
are files of latitudes and longitudes.  Random numbers belong to a particle and a step, not to a
cell, so every run on the tiles gives the numbers of the run on the raster, the random ones too.
A cell there is more than twice as high as wide, so a side taken for another one shows.  Where no
raster can go, around a corner of three cells, and for the directions, the answer is known.
"""
import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import FailureReason, ParticleStatus
from kelp.statistics import FlowSampler, open_statistics
from tests import _iceberg_case as ic, _surface_drift_synth as sd
from tests._mitgcm_files import DZ, box, four_quarters, in_tiles, make, save, three_rhombi, uniform
from tests.test_mitgcm_moving import SPEED, _files, _gyre, _only
from tests.test_mitgcm_reader import ALIVE, DATED, H, M, _same, _track, _uneven_flow, _yaml
from tests.test_side_modules import LAW

BEACHED, SURFACED, SETTLED = (int(ParticleStatus[n]) for n in ("BEACHED", "SURFACED", "SETTLED"))
HOUR, N, MID, LAT0 = 3600, 26, 13, -65.0
TILES = four_quarters(12, MID)
#: land on one side of the turned joints: cells (row, column) east of 5 E, north of it south of 65 S
AT_JOINTS = tuple((j, MID) for j in (16, 17, 18)) + tuple((MID - 1, i) for i in (17, 18, 19))
#: seconds of 2020-01-01 on the clock of the wind files
T0 = float((np.datetime64("2020-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
ROLES = {"u": "SIuice", "v": "SIvice", "conc": {"name": "SIarea", "units": "1"}, "volume": "SIheff"}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


@pytest.fixture(scope="module")
def sea(tmp_path_factory):
    """The folder with ``raster`` and ``tiles``: a gyre between closed coasts around 5 E 65 S, partial
    lowest cells, a sea surface that moves (J 0.8 to 1.2), another temperature in every cell, ice; the
    wind has another direction in every place and record."""
    d = tmp_path_factory.mktemp("sea")
    shore = tuple((j, i) for j in range(N) for i in range(N) if {j, i} & {0, 1, N - 2, N - 1})
    b = box(5.0 - MID * H, H, N, LAT0 - 1.3, LAT0 + 1.3, N, islands=shore + AT_JOINTS)
    b.edges[MID] = LAT0
    lon, lat = b.corners
    rng = np.random.default_rng(8)
    amp = (1.0, 0.7, 1.2, 0.9, 1.1)
    grid, data, truth = _files(b, lambda g: [0.2 * a for a in _gyre(g, lon - 5.0, lat - LAT0)], amp=amp,
                               eta0=rng.uniform(-3.0, 3.0, (N, N)), dt_file=12 * HOUR)
    assert 0.6 < truth["J"].min() < 0.9 and 1.1 < truth["J"].max() < 1.5
    data = _only(data, SPEED)
    noise = rng.uniform(-1.0, 1.0, data.THETA.shape)
    deep = np.cumsum(DZ)[:, None, None]
    for name, a, units in (("THETA", 6.0 - 0.05 * deep + noise, "degC"),
                           ("SALT", 34.0 + 0.01 * deep + 0.2 * noise, "psu")):
        data[name] = data[name].dims, a, {"units": units}

    ice = make("xmitgcm", lambda *at: 0.3 * _uneven_flow(*at), b, amp=amp, dt_file=12 * HOUR)[1]
    wet = b.levels > 0
    for name, a in (("THETA", np.where(lon[1:, 1:] < 5.3, 0.95, 0.3)), ("SALT", rng.uniform(0.2, 2.5, (N, N)))):
        ice[name] = ice[name].dims, np.broadcast_to(np.where(wet, a, 0.0), ice[name].shape).copy()

    cut = {"raster": lambda ds: (grid, ds), "tiles": lambda ds: in_tiles(grid, ds, b.corners, TILES, 6, "llc")}
    names = dict(zip(("UVEL", "VVEL", "THETA", "SALT"), ("SIuice", "SIvice", "SIarea", "SIheff")))
    for form, split in cut.items():
        g, ds = split(data)
        for name in ("THETA", "SALT"):
            ds[name].attrs = data[name].attrs
        save(d / form, g, ds)
        ds = split(ice)[1][list(names)].rename(names)
        ds.isel({ds.SIarea.dims[1]: 0}, drop=True).to_netcdf(d / form / "ice.nc")

    u = lambda t, x, y: 9.0 * np.cos((t - T0) / 4e4) + 3.0 * (y - LAT0)
    v = lambda t, x, y: -7.0 + 5.0 * (x - 5.0)
    times, places = T0 + 6.0 * HOUR * np.arange(9), {"lon": np.arange(2.0, 8.1, 0.5),
                                                     "lat": np.arange(LAT0 - 3.0, LAT0 + 3.1, 0.5)}
    sd.wind_file(d / "wind.nc", times, u, v, **places)
    sd.wave_file(d / "waves.nc", times, lambda *a: -0.01 * v(*a), lambda *a: 0.01 * u(*a), 2.0, 6.0, **places)
    return d


def _seeds(n, seed=6, deepest=30.0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(4.0, 6.0, n), rng.uniform(LAT0 - 1.0, LAT0 + 1.0, n),
                            rng.uniform(min(1.0, deepest), deepest, n)])


def _air(folder, *names):
    """Of the streams ``wind`` and ``waves`` those named."""
    roles = {"wind": sd.WIND_ROLES, "waves": sd.WAVE_ROLES}
    return {name: sd.stream(folder.parent / f"{name}.nc", roles[name]) for name in names}


def _ice(folder):
    return {"ice": sd.stream(folder / "ice.nc", ROLES, reader="mitgcm")}


def _statistics(path):
    """Every array of the statistics of a run, as ``item.array``."""
    items = open_statistics(str(path)).items
    return {f"{i}.{v}": items[i][v].values for i in items for v in items[i].variables}


def _run(folder, tag, seeds, three_d=True, n_steps=40, first=None, **more):
    """``first``: the seeds are a shard that begins with this particle."""
    more = dict(more)
    more["data"] = {"output_path": f"{tag}.nc", **more.get("data", {})}
    if three_d:
        more.setdefault("mesh", {}).setdefault("moving_layers", "rstar")
    path = _yaml(folder, seeds, tag=tag, three_d=three_d, n_steps=n_steps, **more)
    if first is not None:
        rows = folder / f"{tag}.dat"
        rows.write_text(f"# kelp particle_offset {first}\n" + rows.read_text())
    _track(path)
    out = ic.read(folder / f"{tag}.nc")                     # with the counters of the modules
    if "statistics" in more:
        out.update(_statistics(folder / f"{tag}_stats.zarr"))
    return out


def _both(sea, tag, seeds, **more):
    """The run on the tiles, asked to be that on the raster; ``more``: sections or ``f(folder)``."""
    out = {}
    for form in ("raster", "tiles"):
        sections = {k: v(sea / form) if callable(v) else v for k, v in more.items()}
        out[form] = _run(sea / form, tag, seeds, **sections)
    want, got = out["raster"], out["tiles"]
    assert set(got) == set(want)
    for name in want:
        a, b = np.asarray(got[name]), np.asarray(want[name])
        if b.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)
    x = np.column_stack([want["release_lon"], want["lon"]]) - 5.0
    y = np.column_stack([want["release_lat"], want["lat"]]) - LAT0
    assert ((x.min(1) < 0) & (x.max(1) > 0)).sum() > 3 and ((y.min(1) < 0) & (y.max(1) > 0)).sum() > 3
    return got


# ---------------------------------------------------------------------------
# directions
# ---------------------------------------------------------------------------

GRID = {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [-1.0, 1.0, 0.25]}}


@pytest.mark.parametrize("rotation", [None, "fesom2"])
def test_u_is_east_and_v_is_north_in_every_tile(tmp_path, rotation):
    """A uniform current of (0.3, -0.2) m/s in the output, the sums, against a reference, through the
    faces of a grid and in the sampler of the flow.
    Mutants: the speeds of a cell along its own axes, for the run or for the sampler alone."""
    flat = box(5.0 - MID * H, H, N, -1.3, 1.3, N, lowest=4)
    grid, data = make("xmitgcm", uniform(0.3, -0.2), flat, dt_file=24 * HOUR)
    save(tmp_path, *in_tiles(grid, data, flat.corners, TILES, 6, "cs"))
    ref = np.full((8, 8), 1.0)
    xr.Dataset({"um": (("lat", "lon"), 0.1 * ref), "vm": (("lat", "lon"), 0.05 * ref)}, coords={
        "lat": -0.875 + 0.25 * np.arange(8), "lon": 4.125 + 0.25 * np.arange(8)}).to_netcdf(tmp_path / "ref.nc")
    statistics = {"grids": {"map": GRID},
                  "references": {"mean": {"grid": "map", "file": "ref.nc", "u": "um", "v": "vm"}},
                  "items": [{"name": "flow", "type": "sums", "by": ["cell"], "grid": "map",
                             "quantities": ["u", "v", "u_eddy", "v_eddy"], "reference": "mean",
                             "products": [["u_eddy", "v_eddy"]]},
                            {"name": "faces", "type": "face_transports", "by": [], "grid": "map"}]}
    rng = np.random.default_rng(2)
    seeds = np.column_stack([rng.uniform((4.3, -0.7), (5.7, 0.7), (60, 2)), np.zeros(60)])
    out = _run(tmp_path, "run", seeds, three_d=False, n_steps=12, mesh={"rotation": rotation or "unset"},
               statistics=statistics, time=DATED)
    assert (out["status"] == ALIVE).all()
    near = dict(rtol=2e-3)
    np.testing.assert_allclose(out["vel_u"], 0.3, **near)
    np.testing.assert_allclose(out["vel_v"], -0.2, **near)
    n = out["flow.n"]
    assert (n > 0).sum() > 30
    for name, value in (("u", 0.3), ("v", -0.2), ("u_eddy", 0.2), ("v_eddy", -0.25)):
        np.testing.assert_allclose(out[f"flow.mean_{name}"][n > 0], value, rtol=3e-3, err_msg=name)
    np.testing.assert_allclose(out["flow.moment_u_eddy__v_eddy"][n > 0], -0.05, rtol=5e-3)
    assert out["faces.east"].sum() > 20 and (out["faces.east"] >= 0).all()
    assert out["faces.north"].sum() < -10 and (out["faces.north"] <= 0).all()
    with FlowSampler(str(tmp_path / "run.yaml")) as sampler:
        u, v, *_ = sampler.velocity(*seeds[:, :2].T)
    np.testing.assert_allclose(u, 0.3, **near)
    np.testing.assert_allclose(v, -0.2, **near)


def test_statistics_of_an_uneven_flow(sea):
    """Sums and products of the speeds and of the temperature, transports by depth, in a backward run.
    Mutants: the sampler along the axes of the cell; the temperature of the first tile in every tile."""
    lonlat = {"lon": [4.0, 6.0, 0.25], "lat": [LAT0 - 1.0, LAT0 + 1.0, 0.25]}
    out = _both(sea, "sums", _seeds(110), mode={"time_dir": -1.0}, time={"start_time_idx": 4}, statistics={
        "variables": ["THETA"], "quantities": {"THETA": {"quantum": 1e-3, "max": 50.0}},
        "grids": {"map": {"lonlat": lonlat}}, "depth_bins": {"layers": [0.0, 10.0, 30.0, 100.0]},
        "items": [{"name": "flow", "type": "sums", "by": ["cell", "depth"], "grid": "map", "depth_bins": "layers",
                   "quantities": ["u", "v", "THETA"], "products": [["u", "v"], ["v", "THETA"]]},
                  {"name": "faces", "type": "face_transports", "by": [], "grid": "map",
                   "faces": ["east", "north", "down"], "vertical": {"depth_bins": "layers"}}]})
    assert out["flow.n"].sum() > 2000 and np.abs(out["faces.north"]).sum() > 20


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_wind_and_waves(sea, three_d):
    """``windage`` (of the wind over the current) and ``stokes``, 2-D in a rotated frame.
    Mutant: the current along the axes of the cell where the wind is added."""
    out = _both(sea, f"wind{three_d}", _seeds(60, deepest=5.0), three_d=three_d, modules={
        "windage": {"stream": "wind", "wind_factor": 0.03, "stokes_attribution": "unknown", "relative_wind": True,
                    **({"depth": 10.0} if three_d else {})},
        "stokes": {"stream": "waves"}}, data=lambda d: {"aux_streams": _air(d, "wind", "waves")},
        mesh={} if three_d else {"rotation": "fesom2"})
    assert np.nanmax(np.abs(out["vel_v"])) > 0.2


def test_frozen_into_the_ice(sea):
    """``sea_ice`` with ``mode: two_state``: the speeds of the ice stream lie on the sides of the tiles.
    Mutant: these speeds along the axes of the cell."""
    out = _both(sea, "frozen", _seeds(60, deepest=0.0), modules={"sea_ice": {"mode": "two_state", "stream": "ice"}},
                data=lambda d: {"aux_streams": _ice(d)})
    frozen = (out["status"] == SURFACED) & (out["failure_reason"] == int(FailureReason.FROZEN_IN))
    assert 200 < frozen.sum() < frozen.size - 200


def test_pure_ice(sea):
    """``sea_ice`` with ``mode: pure``: the ice is the flow of the run, slow ice over shallow water is held.
    Mutant: the speeds of the ice along the axes of the cell."""
    out = _both(sea, "pure", _seeds(150, deepest=0.0), three_d=False, mode={"var_u": "SIuice", "var_v": "SIvice"},
                data={"ncinput": "ice.nc"}, modules={"sea_ice": {
                    "conc_var": "SIarea", "landfast": True, "landfast_gate": "depth",
                    "depth_max": 55.0, "u_fast": 0.08, "n_fast": 1}})
    assert out["landfast_entries"].any()


# ---------------------------------------------------------------------------
# random walk
# ---------------------------------------------------------------------------

def _kicks(kh, az=None, seed=5):
    more = {} if az is None else {"az_enabled": True, "az_const": az}
    return {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": kh, "kh_meridional": kh, "seed": seed,
                          **more}}


@pytest.mark.parametrize("corner", ["turned joints", "three cells"])
def test_a_cloud_spreads_evenly_over_the_joints(tmp_path, corner):
    """Water at rest, all particles start where the turned joints meet: mean 0, variance 2 K t in every
    direction, as many in each third of the circle.
    Mutant: the turned joints taken for coast, so that no kick leads over them."""
    if corner == "three cells":
        save(tmp_path, *three_rhombi(uniform(0.0, 0.0), True))
    else:
        flat = box(5.0 - MID * H, H, N, -1.3, 1.3, N, lowest=4)
        flat.edges[MID] = 0.0
        save(tmp_path, *in_tiles(*make("xmitgcm", uniform(0.0, 0.0), flat), flat.corners, TILES, 6, "llc"))
    P, K, n = 9000, 1500.0, 10
    seeds = np.tile([5.0 + 1e-5, 2e-5, 10.0], (P, 1))
    out = _run(tmp_path, "cloud", seeds, n_steps=n, numerics={"integrator": "euler", **_kicks(K, 1e-3)},
               mesh={"moving_layers": "unset"})
    assert (out["status"] == ALIVE).all()
    x, y = (M * (out[c][:, -1] - s) for c, s in (("lon", 5.0), ("lat", 0.0)))
    var = 2.0 * K * n * HOUR                                # (0.093 deg)^2
    assert max(abs(x.mean()), abs(y.mean())) < 4.0 * np.sqrt(var / P)
    turn = np.deg2rad(30.0 * np.arange(6))[:, None]
    np.testing.assert_allclose((x * np.cos(turn) + y * np.sin(turn)).var(axis=1), var, rtol=4.0 * np.sqrt(2.0 / P))
    third = np.bincount((np.rad2deg(np.arctan2(y, x)) % 360.0 // 120.0).astype(int), minlength=3)
    assert np.abs(third - P / 3).max() < 4.0 * np.sqrt(P * 2.0 / 9.0)


def test_the_same_kicks_as_on_the_raster(sea):
    """Horizontal and vertical kicks in a flow: those over land or below the floor are not done.
    Mutant: the turned joints taken for coast."""
    out = _both(sea, "kicks", _seeds(150), numerics=_kicks(300.0, 5e-3))
    assert np.abs(np.diff(out["lon"], axis=1)).max() > H


# ---------------------------------------------------------------------------
# coasts, icebergs, oil
# ---------------------------------------------------------------------------

BEACHING = {"beaching": {"enabled": True, "criteria": ["on_failure", "coastal_element", "stochastic"],
                         "resuspension": "auto_or_stochastic", "min_wet_steps": 3, "t_beach": 20 * HOUR,
                         "t_resuspend": 8 * HOUR, "seed": 9}}


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_beaching_at_a_coast_on_a_joint(sea, three_d):
    """Wind drives the particles onto land that begins at a turned joint.
    Mutants: the coast looked for on the west and south sides of a cell alone; the turned joints taken for coast."""
    out = _both(sea, f"beach{three_d}", _seeds(150, deepest=5.0), three_d=three_d, modules={
        "windage": {"stream": "wind", "wind_factor": 0.03, **({"depth": 10.0} if three_d else {})}},
        numerics={**BEACHING, **_kicks(20.0)}, data=lambda d: {"aux_streams": _air(d, "wind")})
    x, y = ((out[c][out["status"] == BEACHED] - at) for c, at in (("lon", 5.0), ("lat", LAT0)))
    west = (np.abs(x) < H) & (y > 0.3) & (y < 0.6)
    south = (np.abs(y) < H) & (x > 0.4) & (x < 0.7)
    assert west.any() and south.any()


BERGS = [ic.row(x, LAT0 + y, 40.0 * k, 30.0 * k, 10.0 + 1.5 * k, scale=2.0) for k, (x, y) in enumerate(
    np.random.default_rng(12).uniform((4.6, -0.5), (5.4, 0.5), (40, 2)), start=1)]


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_icebergs(sea, three_d):
    """Bergs drift with the mean current over their draft, wind and ice, melt in the water of their cells,
    slide along the coast at the joints, break up and run aground.
    Mutants: the mean over the draft along the axes of the cell; the turned joints taken for coast."""
    section = {**ic.SIZE_COLUMNS, "temp_var": "THETA", "salt_var": "SALT", "atmos_stream": "wind",
               "ice_stream": "ice", **ic.BREAK, **({} if three_d else {**ic.SURFACE, "grounding": False})}
    out = _both(sea, f"berg{three_d}", BERGS, three_d=three_d, modules={"iceberg": section},
                numerics={"integrator": "rk2"}, data=lambda d: {"aux_streams": {**_air(d, "wind"), **_ice(d)}})
    assert out["berg_n_slid"].any() and out["berg_n_locked"].any() and out["berg_melt_side"].any()
    assert (out["status"] == SETTLED).any() == three_d


def test_an_oil_spill_beside_ice(sea):
    """Slicks and droplets under wind, waves and ice, which evaporate and stir by the water of their cells.
    Mutants: the speeds of the ice along the axes of the cell; the temperature of the first tile."""
    out = _both(sea, "oil", _seeds(60, deepest=0.0), modules={"oil": {
        "rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025, "temp_var": "THETA", "salt_var": "SALT",
        "evaporation": "fingas_log", "pct_d": 18.0, "f_max": 0.6, "seed": 7, "atmos_stream": "wind",
        "waves_stream": "waves", "ice_stream": "ice", "ice_ramp": True}},
        numerics={"dt": 1800, "integrator": "rk2", **_kicks(20.0, 5e-3)}, n_steps=60, data=lambda d: {"aux_streams": {
            **_air(d, "wind"), **_ice(d), "waves": sd.stream(d.parent / "waves.nc", {"hs": "hs", "tp": "tm01"})}})
    assert ((out["status"] == ALIVE) & (out["z"] > 0)).sum() > 200 and out["oil_f_evap"].max() > 0.1


# ---------------------------------------------------------------------------
# straight lines in depth
# ---------------------------------------------------------------------------

def test_linear_in_depth(sea):
    """Speeds, temperature and salinity on straight lines between the layers, grains that sink by them.
    Mutants: the thickness of the south sides, or the temperature, of the first tile in every tile."""
    out = _both(sea, "linear", _seeds(100, deepest=20.0), mode={"uv_vertical": "linear",
                                                                "sample_vars": ["THETA", "SALT"]},
                modules={"buoyancy": {**LAW, "temp_var": "THETA", "salt_var": "SALT"}})
    assert np.ptp(out["z"], axis=1).max() > 5.0


# ---------------------------------------------------------------------------
# ways of running
# ---------------------------------------------------------------------------

def test_the_ways_of_running_give_the_same_bits(sea):
    """Wind, kicks, stranding, sampled water and sums on the moving layers of the tiles: cut and resumed,
    read ahead, through the shared cache as its writer and its reader, in two shards.
    Mutants: a shard that counts its particles from 0, for the kicks or for stranding; the cache without the
    stretch of the layers."""
    d, seeds = sea / "tiles", _seeds(60, deepest=5.0)
    lonlat = {"lon": [4.0, 6.0, 0.25], "lat": [LAT0 - 1.0, LAT0 + 1.0, 0.25]}

    def run(tag, rows=seeds, statistics=True, first=None, **numerics):
        more = {"statistics": {
            "variables": ["THETA"], "quantities": {"THETA": {"quantum": 1e-3, "max": 50.0}},
            "grids": {"map": {"lonlat": lonlat}},
            "items": [{"name": "warm", "type": "sums", "by": ["cell"], "grid": "map", "quantities": ["THETA"]}]}}
        return _run(d, tag, rows, first=first, mode={"sample_vars": ["THETA"]},
                    modules={"windage": {"stream": "wind", "wind_factor": 0.03, "depth": 10.0}},
                    data={"aux_streams": _air(d, "wind")}, **(more if statistics else {}),
                    numerics={**BEACHING, **_kicks(20.0, 5e-3), **numerics})
    whole = run("whole", prefetch_background=0)
    assert (whole["status"] == BEACHED).any()
    cache = {"shared_fields_dir": str(d / "cache"), "shared_fields_generation": "one"}
    for tag, numerics in (("cut", {"resume": "auto", "stop_every": 15}), ("ahead", {"prefetch_size": 2}),
                          ("writes", cache), ("reads", cache)):
        _same(run(tag, **numerics), whole)
    assert [p for p in (d / "cache").rglob("*") if p.is_file()]
    parts = [run(f"shard{k}", seeds[at], False, at.start or 0) for k, at in enumerate((slice(25), slice(25, None)))]
    for name in ("lon", "lat", "z", "status", "vel_u", "vel_v", "vel_w", "THETA"):
        np.testing.assert_array_equal(np.concatenate([p[name] for p in parts]), whole[name], err_msg=name)
