"""``modules.oil`` in runs with velocities on the cell sides, 2-D and 3-D.

The oil sees the water, the ice, the bed and the coast of the cell it is in.  Most cases take the
four tiles of ``tests/test_side_reader_contract.py`` (a shore along the west edge, cells of 0.04
degrees); positions are in cells around the point where the tiles meet.  The rest take small boxes
of the two C-grid readers.  The expected values come from ``tests/_oil_reference.py`` (written from
the published equations, apart from the package), from arithmetic written out here, and from the
same spill on a node mesh (``tests/_oil_case.py``).
"""
import numba
import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.config import load_config
from kelp.core.particles import FailureReason
from kelp.numerics.side_velocity import BED_GAP
from kelp.statistics import open_statistics
from kelp.tracking import run_tracking
from tests import _oil_case as oc
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests import _resume_helpers as rh
from tests import _surface_drift_synth as sd
from tests._bitwise import assert_bitwise
from tests._oil_case import ALIVE, BEACHED, OUTSIDE, SURFACED
from tests.test_side_beaching import _beaching, _kh
from tests.test_side_drift import (FACTOR, GRID, SHORE, T0, TILES, _config, _integrate,
                                   the_reader)  # noqa: F401  (registers the reader)
from tests.test_side_ice_runs import DAY, MODELS, NAMES, _files
from tests.test_side_reader_contract import Flow, H, M, N, _lattice, _tiles, _write

DT, HOUR, SEED = 600.0, 3600.0, 7
REST = Flow.uniform(0.0, 0.0)
OUT_OF_BOUNDS, SURFACE_HIT = int(FailureReason.OUT_OF_BOUNDS), int(FailureReason.SURFACE_HIT)
OIL = {"rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025, "temp_var": "temp",
       "salt_var": "salt", "evaporation": "fingas_log", "pct_d": 18.0, "f_max": 0.6, "seed": SEED}
#: an oil that does not change, for the tests of the drift
INERT = {k: v for k, v in OIL.items() if k not in ("pct_d", "f_max")} | {"evaporation": "none"}
COUNTERS = ("oil_n_entrained", "oil_n_surfaced", "oil_n_beached", "oil_n_ts_invalid",
            "oil_n_wind_invalid", "oil_n_sea_state_invalid", "oil_n_ice_invalid",
            "oil_n_not_lighter")
DIMS = pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _water(folder, temp=10.0):
    """Give the ocean file a salinity of 35 and the temperature ``temp``, a number or
    ``f(t, x, y)`` of the time since the first record (s) and the place."""
    ds = xr.load_dataset(folder / "data.nc")
    like = ds["mark"]
    x, y = (_tiles(lambda t, j, i, c=c: _lattice(t, j + 0.5, i + 0.5)[c], N, N) for c in (0, 1))
    times = (ds["time"].values - ds["time"].values[0]) / np.timedelta64(1, "s")
    value = np.stack([np.broadcast_to(temp(t, x, y) if callable(temp) else temp, x.shape)
                      for t in times])
    ds["temp"] = like.dims, np.broadcast_to(value[:, None], like.shape).copy(), {"units": "degC"}
    ds["salt"] = like.dims, np.full(like.shape, 35.0), {"units": "psu"}
    ds.to_netcdf(folder / "data.nc")


def _ocean(folder, flow=REST, *, hours, three_d, temp=10.0, flat=True):
    """The mosaic, a steady flow in hourly records."""
    _write(folder, flow, three_d=three_d, flat=flat, dt_file=3600, amp=(1.0,) * (hours + 1))
    _water(folder, temp)


def _forcing(folder, wind, *, hours, waves=None, ice=None, flat=True):
    """The streams ``atmos``, ``waves`` (height and peak period) and ``ice`` (speed to the east and
    north, concentration as a number or ``f(x, y)``) over ``hours`` hours."""
    every = 3.0 * HOUR
    times = T0 + every * np.arange(int(np.ceil(hours * HOUR / every)) + 1)
    sd.wind_file(folder / "wind.nc", times, *wind, **GRID)
    out = {"atmos": sd.stream(folder / "wind.nc", sd.WIND_ROLES)}
    if waves is not None:
        sd.wave_file(folder / "waves.nc", times, 0.0, 0.0, *waves, period_name="tp", **GRID)
        out["waves"] = sd.stream(folder / "waves.nc", {"hs": "hs", "tp": "tp"})
    if ice is not None:
        u, v, conc = ice
        _write(folder / "ice", Flow.uniform(u, v), flat=flat, dt_file=int(every),
               amp=(1.0,) * times.size)
        ds = xr.load_dataset(folder / "ice" / "data.nc").isel(z=0)
        x, y = (_tiles(lambda t, j, i, c=c: _lattice(t, j + 0.5, i + 0.5)[c], N, N)
                for c in (0, 1))
        a = np.broadcast_to(conc(x, y) if callable(conc) else conc, ds["mark"].shape)
        ds["mark"].values[:] = np.where(ds["levels"].values > 0, a, 0.0)
        ds.rename(U="siu", V="siv", mark="siconc").drop_vars("levels").to_netcdf(folder / "ice.nc")
        out["ice"] = sd.stream(folder / "ice.nc", dict(zip(("u", "v", "conc"), NAMES["nemo"])),
                               reader="sidedrift")
    return out


def _spill(folder, tag, seeds, oil, streams, *, n, three_d, masses=None, release=None, dt=DT,
           change=None, others=None, **numerics):
    """The configuration of a spill at the places ``seeds`` (cells)."""
    more = {"modules": {"oil": dict(oil), **(others or {})}, "data": {"aux_streams": streams}}
    seeds = np.asarray(seeds, float)
    path = _config(folder, tag, seeds, more, n_steps=n, dt=dt, **{"integrator": "rk2", **numerics})
    rows = np.column_stack([seeds * H, np.zeros(len(seeds)),
                            np.zeros(len(seeds)) if release is None else release])
    if masses is not None:
        rows = np.column_stack([rows, masses])
    sd.seeds_file(folder / f"{tag}.dat", rows)

    def edit(doc):
        doc["mode"].update(Fdrift2D=not three_d, Fdrift3D=three_d)
        if change is not None:
            change(doc)
    return oc.edit(path, edit)


def _run(path, *args):
    """The arrays of the run, the places in cells with the release first, and the log."""
    code, log = oc.kelp("run", path, *args)
    assert code == 0, log
    t = oc.arrays(path.with_suffix(".zarr"))
    x, y = (np.column_stack([t[f"release_{c}"], t[c]]) / H for c in ("lon", "lat"))
    return x, y, t, log


# ---------------------------------------------------------------------------
# the drift of the slick
# ---------------------------------------------------------------------------

@DIMS
def test_the_wind_drag(tmp_path, three_d):
    """Still water and a wind of 8 m/s: 144 m in every step of 600 s, 3 % of the wind, on every
    tile; the slick stays at the surface."""
    _ocean(tmp_path, hours=1, three_d=three_d)
    streams = _forcing(tmp_path, (6.4, 4.8), hours=1)
    oil = {**INERT, "atmos_stream": "atmos", "entrainment": False}
    x, y, t, _ = _run(_spill(tmp_path, "drag", TILES, oil, streams, n=3, three_d=three_d))
    np.testing.assert_allclose(np.diff(y) * M, 0.03 * 4.8 * DT, rtol=1e-9)
    want = _integrate("rk2", TILES, lambda _t: (0.03 * 6.4, 0.03 * 4.8), 3, DT)
    np.testing.assert_allclose([x * M, y * M], want * M, rtol=0, atol=1e-6)
    lat_m = M * np.cos(np.deg2rad(y[:, 1] * H))
    np.testing.assert_allclose(np.hypot(np.diff(x)[:, 0] * lat_m, np.diff(y)[:, 0] * M), 144.0,
                               rtol=1e-5)
    assert (t["status"] == SURFACED).all() and (t["failure_reason"] == SURFACE_HIT).all()
    if three_d:
        assert not t["z"].any()


ICE = (-0.3, 0.2)


def _zones(x, y):
    """Three zones of ice from the west to the east: 5, 55 and 80 %."""
    return np.select([x < -4.0, x < 4.0], [0.05, 0.55], 0.80)


@pytest.mark.parametrize("three_d, time_dir", [(False, 1.0), (False, -1.0), (True, 1.0)],
                         ids=["2d", "2d backward", "3d"])
def test_the_ice_ramp(tmp_path, three_d, time_dir):
    """Water and wind drag below 30 % of ice, half of them and half of the ice at 55 %, the ice
    alone at 80 %: by the concentration of the cell, also a tenth of a cell from the next zone.
    Mutants, each red: the mean concentration of the cells around the nearest node; the ice speed
    without the sign of the time."""
    current, wind = (0.1, 0.05), (6.4, 4.8)
    _ocean(tmp_path, Flow.uniform(*current), hours=3, three_d=three_d)
    streams = _forcing(tmp_path, wind, hours=3, ice=(*ICE, _zones))
    oil = {**INERT, "atmos_stream": "atmos", "ice_ramp": True, "ice_stream": "ice",
           "entrainment": False}
    seeds = np.array([[-8.5, 5.5], [-4.1, 5.5], [-3.9, -5.5], [0.5, 5.5], [3.9, 5.5], [4.1, -5.5],
                      [9.5, 5.5]])

    def back(doc):
        doc["mode"]["time_dir"] = time_dir
        if time_dir < 0:
            doc["time"]["start_date"] = "2020-01-01T03:00"
    x, y, t, _ = _run(_spill(tmp_path, "ramp", seeds, oil, streams, n=1, three_d=three_d,
                             change=back))
    share = np.array([0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0])
    u, v = (time_dir * ((1.0 - share) * (c + 0.03 * w) + share * i)
            for c, w, i in zip(current, wind, ICE))
    # the speed of a uniform flow is met to 5e-4 of its way between the uneven sides
    lat_m = M * np.cos(np.deg2rad(seeds[:, 1] * H))
    np.testing.assert_allclose((x[:, 1] - x[:, 0]) * lat_m, u * DT, rtol=0, atol=0.15)
    np.testing.assert_allclose((y[:, 1] - y[:, 0]) * M, v * DT, rtol=0, atol=0.15)
    assert (t["status"] == SURFACED).all() and not t["oil_n_ice_invalid"].any()


# ---------------------------------------------------------------------------
# what the module reads
# ---------------------------------------------------------------------------

SPILLS = {
    # the oil of a record under half a cover of ice, waves from a stream
    "record": {"f_max": 0.6, "ice_ramp": True, "ice_stream": "ice", "waves_stream": "waves"},
    # the same oil by boiling fractions
    "fractions": {"evaporation": "fractions", "film_m": 1e-3, "write_fractions": True,
                  "ice_ramp": True, "ice_stream": "ice", "waves_stream": "waves"},
    # the other laws: evaporation with the wind, the sea from the wind, the harmonic rise
    "numbers": {"evaporation": "medslik", "p0_bar": 0.1, "film_m": 1e-3,
                "sea_state": "jonswap_from_wind", "rise_law": "johansen2000"}}


@pytest.mark.parametrize("kind", sorted(SPILLS))
def test_the_spill_of_a_node_mesh(tmp_path, kind):
    """Six hours of a storm in warming water, on the four tiles and on a mesh with velocities on
    the nodes: the same mass, evaporation, droplets, depths and status of every parcel at every
    step, and the same counts.
    Mutants, each red: the entrainment without the ice at the end of the step (``record``); the
    temperature of the first of two records alone."""
    hours, P = 6, 48
    wind, waves = (8.0, 6.0), (2.0, 6.0)
    masses = 0.5 + 1.5 * ((np.arange(P) * 37) % P) / P
    recorded = kind != "numbers"
    if recorded:
        oil = {"temp_var": "temp", "salt_var": "salt", "seed": SEED,
               "record": str(rec.write(tmp_path))}
    else:
        oil = {k: v for k, v in OIL.items() if k != "pct_d"}
    oil = {**oil, "atmos_stream": "atmos", "mass_max_kg": 2.0, **SPILLS[kind]}

    nodes = oc.box(tmp_path / "nodes", hours=hours, current=(0.0, 0.0), wind=wind, hs=waves[0],
                   tp=waves[1])
    names = ("atmos", "waves") if recorded else ("atmos",)
    aux = oc.streams(nodes, *names)
    if recorded:
        aux["ice"] = oc.add_ice(tmp_path / "nodes", nodes, 0.5, 0.0, 0.0, hours=hours)
    seeds = oc.spill_seeds(P, releases=(0, 0, 6), masses=masses)
    cfg = oc.spill_config(tmp_path / "nodes_run", nodes, seeds, oil, n_steps=36, aux=aux)
    oc.tracked(cfg)
    want = oc.arrays(cfg.parent / "out.nc")

    here = tmp_path / "sides"
    _ocean(here, hours=hours, three_d=True, temp=lambda t, x, y: oc.surface_temp(t))
    streams = _forcing(here, wind, hours=hours, ice=(0.0, 0.0, 0.5) if recorded else None,
                       waves=waves if recorded else None)
    places = np.column_stack([np.linspace(-15.0, 15.0, P), np.linspace(-7.3, 9.1, P)])
    _, _, got, _ = _run(_spill(here, "sides", places, oil, streams, n=36, three_d=True,
                               masses=masses, release=[r[3] for r in seeds]))
    for name in ("status", *COUNTERS):
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
    assert_bitwise(got["oil_mass"], want["oil_mass"], "oil_mass")
    names = ["oil_mass_evap", "oil_f_evap", "oil_d", "z"]
    if recorded:
        names += ["oil_y", "oil_rho", "oil_mu"]
    if kind == "fractions":
        names += [f"oil_c{i}" for i in range(1, 8)]
    for name in names:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-11, atol=1e-11, err_msg=name)
    assert got["oil_n_entrained"].sum() > 20 and got["oil_n_surfaced"].sum() > 20
    assert (got["oil_f_evap"][:, -1] > 0.001).all() and not any(got[n].any() for n in COUNTERS[2:])


@DIMS
def test_the_temperature_of_the_cell(tmp_path, three_d):
    """Two waters of 5 and 20 degC side by side: the oil evaporates by the temperature of its own
    cell, also a tenth of a cell from the other water.
    Mutant: the temperature as the mean of the cells around the nearest node -> red."""
    _ocean(tmp_path, hours=6, three_d=three_d, temp=lambda t, x, y: np.where(x < 0.0, 5.0, 20.0))
    seeds = np.array([[-6.5, 3.5], [-0.1, 3.5], [0.1, 3.5], [6.5, 3.5]])
    oil = {**OIL, "windage": 0, "entrainment": False}
    _, _, t, _ = _run(_spill(tmp_path, "warm", seeds, oil, {}, n=36, three_d=three_d))
    f, slick = np.zeros(4), np.ones(4, bool)
    for g in range(36):
        f = ref.fingas_step(f, ref.fingas_coeff(18.0, np.array([5.0, 5.0, 20.0, 20.0])), DT, 0.6,
                            slick)
        np.testing.assert_allclose(t["oil_f_evap"][:, g], f, rtol=1e-12)
    assert f[2] > 1.1 * f[0] > 0.01


# ---------------------------------------------------------------------------
# files of the two C-grid readers, from ``kelp info`` to the output
# ---------------------------------------------------------------------------

STORM = {"wind": (20.0, 0.0), "waves": (10.0, 12.0)}


def _model_case(folder, model, three_d):
    """An ocean at rest with ice in the west and a strip of open water, in it one cell with the
    floor at 10 m among cells of 40 m or more; a storm with waves of 10 m."""
    from tests.test_nemo_cgrid3d import NX, NY
    levels = np.full((NY, NX) if model == "nemo" else (10, 12), 4)
    levels[4, 6] = 1
    mesh, ocean = _files(folder, model, levels=levels, every=DAY)
    ds = xr.load_dataset(folder / ocean)
    if model == "nemo":
        temp, salt, like = "thetao", "so", ("time_counter", "deptht", "y", "x")
        shape = (ds.sizes["time_counter"], 5, NY, NX)
    else:
        temp, salt = "THETA", "SALT"
        like, shape = ds[temp].dims, ds[temp].shape
    wet = np.arange(shape[1])[:, None, None] < levels
    for name, value, units in ((temp, 8.0, "degC"), (salt, 34.0, "psu")):
        ds[name] = like, np.broadcast_to(np.where(wet, value, 0.0), shape).copy(), {"units": units}
    ds.to_netcdf(folder / ocean)
    grid = {c: np.linspace(-1.0, 2.0, 7) for c in ("lon", "lat")}
    times = T0 + 3 * HOUR * np.arange(3)
    sd.wind_file(folder / "wind.nc", times, *STORM["wind"], **grid)
    sd.wave_file(folder / "waves.nc", times, 0.0, 0.0, *STORM["waves"], period_name="tp", **grid)
    first = 0.0 if model == "mitgcm" else -0.1
    y = 0.42 if model == "mitgcm" else 0.35
    # in the ice, over the shallow cell, over the deep one beside it
    x = np.concatenate([np.full(20, 0.32), np.full(40, 0.62), np.full(40, 0.52)]) + first
    x += np.tile(np.linspace(0.0, 0.01, 20), 5)
    seeds = np.column_stack([x, np.full(x.size, y), np.zeros(x.size), np.zeros(x.size)])
    sd.seeds_file(folder / "s.dat", seeds)
    u, v, conc, _ = NAMES[model]
    oil = {**OIL, "temp_var": temp, "salt_var": salt, "atmos_stream": "atmos", "ice_ramp": True,
           "ice_stream": "ice", **({"waves_stream": "waves"} if three_d else {})}
    aux = {"atmos": sd.stream("wind.nc", sd.WIND_ROLES),
           "ice": sd.stream("ice.nc", {"u": u, "v": v, "conc": conc}, reader=model)}
    if three_d:
        aux["waves"] = sd.stream("waves.nc", {"hs": "hs", "tp": "tp"})
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "track_failure_reason": True},
           "numerics": {"dt": DT, "integrator": "rk4", "temporal_interp": True}, "mesh": mesh,
           "data": {"ncinput": ocean, "inicloud": "s.dat", "output_path": "out.zarr",
                    "time_averaging": "instant", "aux_streams": aux},
           "modules": {"oil": oil}, "time": {"start_time_idx": 0, "n_steps": 6}}
    (folder / "run.yaml").write_text(yaml.safe_dump(raw))
    return folder / "run.yaml", seeds


@DIMS
@pytest.mark.parametrize("model", MODELS)
def test_a_spill_on_model_files(tmp_path, model, three_d):
    """In the ice the slick goes with it, 60 m a step; in open water with 3 % of the wind, 360 m.
    In 3-D the waves put droplets 11.5 to 18.5 m deep, and over the shallow cell on its bed, 1 mm
    above the floor; they rise and join the slick again.
    Mutant: the bed at the nearest node, which is that of the deepest cell beside it -> red."""
    path, seeds = _model_case(tmp_path, model, three_d)
    code, said = oc.kelp("info", path)
    assert code == 0, said
    assert f"allowed (row {'side_3d_oil' if three_d else 'oil_side_2d'})\n" in said
    assert "ice velocity: taken as normal speeds at the U and V points" in said
    assert f"entrainment {'on (waves' if three_d else 'off'}" in said
    code, log = oc.kelp("run", path)
    assert code == 0, log
    t = oc.arrays(tmp_path / "out.zarr")
    status = t["status"]
    lon = np.column_stack([t["release_lon"], t["lon"]])
    way = np.diff(lon) * M / H * np.cos(np.deg2rad(t["lat"]))
    at_top = np.column_stack([np.ones(len(seeds), bool), status == SURFACED])
    slick = at_top[:, :-1] & at_top[:, 1:]
    ice = np.arange(len(seeds)) < 20
    np.testing.assert_allclose(way[slick & ice[:, None]], 0.1 * DT, rtol=2e-3)
    np.testing.assert_allclose(way[slick & ~ice[:, None]], 0.03 * 20.0 * DT, rtol=2e-3)
    assert not any(t[n].any() for n in COUNTERS[2:])
    f = np.zeros(len(seeds))
    for g in range(6):
        f = ref.fingas_step(f, ref.fingas_coeff(18.0, 8.0), DT, 0.6, at_top[:, g])
        np.testing.assert_allclose(t["oil_f_evap"][:, g], f, rtol=1e-12)
    if not three_d:
        assert slick.all()
        return
    entered = np.zeros_like(status, dtype=bool)
    entered[:, 1:] = (status[:, :-1] == SURFACED) & (status[:, 1:] == ALIVE)
    np.testing.assert_array_equal(entered.sum(axis=1), t["oil_n_entrained"])
    shallow = (np.arange(len(seeds)) >= 20) & (np.arange(len(seeds)) < 60)
    assert entered[shallow].sum() > 20 and entered[~shallow & ~ice].sum() > 20
    np.testing.assert_array_equal(t["z"][shallow][entered[shallow]], 10.0 - BED_GAP)
    deep = t["z"][~shallow][entered[~shallow]]
    assert 11.5 <= deep.min() < 12.5 and 17.5 < deep.max() <= 18.5
    rise = (status[:, :-1] == ALIVE) & (status[:, 1:] == ALIVE)
    assert rise.sum() > 20 and (np.diff(t["z"])[rise] < 0.0).all()
    # the largest droplets rise more than 10 m in a step or two
    assert t["oil_n_surfaced"][shallow].sum() > 0
    assert (t["failure_reason"][status == SURFACED] == SURFACE_HIT).all()
    assert not t["z"][status == SURFACED].any()


# ---------------------------------------------------------------------------
# the coast, and the mass of the oil
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("beach", [False, True], ids=["bare", "beaching"])
@DIMS
def test_the_mass_at_the_coast(tmp_path, three_d, beach):
    """A gale onto the shore: slicks that reach land strand and keep their oil, without beaching
    they end as outside, and their oil stands there.  The oil of a seed on land is outside from the
    first step.  At the end of every step the oil of all statuses and the evaporated oil make up
    the release, in whole quanta.
    Mutants, each red: no coast rule in the run without beaching; the weights of the state before
    the step."""
    _ocean(tmp_path, hours=12, three_d=three_d)
    waves = (2.0, 6.0) if three_d else None
    streams = _forcing(tmp_path, (-12.0, 0.0), hours=12, waves=waves)
    P, quantum = 61, 2.0 * 2.0 ** -24
    shore = np.column_stack([np.linspace(-22.9, -20.5, 50), np.linspace(-9.7, 9.7, 50)])
    seeds = np.vstack([shore, np.column_stack([np.linspace(3.2, 9.1, 10), np.full(10, -5.5)]),
                       [[SHORE - 0.5, 3.5]]])
    masses = 0.5 + 1.5 * ((np.arange(P) * 7) % P) / P
    oil = {**OIL, "atmos_stream": "atmos", "mass_max_kg": 2.0,
           **({"waves_stream": "waves"} if three_d else {})}

    def add(doc):
        doc["statistics"] = {
            "windows": {"w": {"every_days": DT / 86400.0}},
            "weights": {"property": "oil_mass", "quantum": quantum, "max": 2.0, "units": "kg"},
            "grids": {"map": {"lonlat": {"lon": [-1.0, 1.0, 0.25], "lat": [-1.0, 1.0, 0.25]}}},
            "items": [{"name": "b", "type": "budget", "by": ["window"], "window": "w",
                       "weighted": True},
                      {"name": "f", "type": "failures", "grid": "map", "by": ["cell"],
                       "weighted": True}]}
    x, _, t, log = _run(_spill(tmp_path, "coast", seeds, oil, streams, n=72, three_d=three_d,
                               masses=masses, change=add, **(_beaching() if beach else {})))
    status, end = t["status"], BEACHED if beach else OUTSIDE
    ended = (status == end).any(axis=1)
    assert 10 < ended[:50].sum() and not ended[50:60].any()
    assert set(np.unique(status[:60])) <= {ALIVE, SURFACED, end}
    assert (status[60] == OUTSIDE).all() and (t["failure_reason"][60] == OUT_OF_BOUNDS).all()
    pushed = "" if beach else f"{ended[:60].sum()} left the water at the coast in this call "
    assert (f"    outside: {pushed + '(pushed onto or across land), ' if pushed else ''}"
            "1 started in a land cell of the mesh\n") in log
    if three_d:
        assert (status == ALIVE).any()
    # the last position is in the water beside the land, and the oil does not change any more
    first = np.argmax(status == end, axis=1)
    for p in np.flatnonzero(ended[:60]):
        g = first[p]
        assert SHORE < x[p, g + 1] < SHORE + 0.1
        assert (status[p, g:] == end).all() and (x[p, g + 1:] == x[p, g + 1]).all()
        assert (t["oil_mass"][p, g:] == t["oil_mass"][p, g]).all()
    np.testing.assert_array_equal(t["oil_n_beached"], (ended if beach else 0 * ended).astype(int))

    res = open_statistics(str(tmp_path / "coast_stats.zarr"))
    weight = res.items["b"]["weight"].transpose("window", "status")
    got = weight.values[:72] / quantum
    q0, _ = ref.release_quanta(masses, quantum)
    left, gone = (np.rint(t[n] / quantum) for n in ("oil_mass", "oil_mass_evap"))
    for name, code in (("alive", ALIVE), ("surfaced", SURFACED), ("beached", BEACHED),
                       ("outside", OUTSIDE)):
        column = got[:, [str(s) for s in weight["status"].values].index(name)]
        np.testing.assert_array_equal(column, np.where(status == code, left, 0.0).sum(axis=0),
                                      err_msg=name)
    np.testing.assert_array_equal(got.sum(axis=1) + gone.sum(axis=0), q0.sum())
    assert gone[:, -1].sum() > 0.01 * q0.sum()
    f = res.items["f"]["weight"]
    to = "beached" if beach else "outside"
    moved = sum(float(f.sel(transition=f"{a}_to_{to}").sum()) for a in ("alive", "surfaced")
                if f"{a}_to_{to}" in f["transition"].values)
    np.testing.assert_allclose(moved / quantum, left[ended, first[ended]].sum(), rtol=0, atol=0.5)


# ---------------------------------------------------------------------------
# cut runs, shards, refusals
# ---------------------------------------------------------------------------

def test_cut_and_split(tmp_path):
    """Everything together over an uneven floor: current, ice, waves, both mixings, a coast,
    parcels released later, statistics.  A run cut twice, one with one thread that reads ahead, and
    three shards write the stores of the whole run, the counters included.
    Mutant: the mixing of a shard draws as if its first parcel were number 0 -> red."""
    _ocean(tmp_path, Flow.rotation(2e-6), hours=6, three_d=True, flat=False)
    streams = _forcing(tmp_path, (-9.0, 4.0), hours=6, waves=(3.0, 7.0), flat=False,
                       ice=(-0.2, 0.1, lambda x, y: np.clip(0.4 + 0.04 * y, 0.0, 1.0)))
    P = 60
    rng = np.random.default_rng(3)
    seeds = np.column_stack([rng.uniform(-22.9, -19.0, P), rng.uniform(-9.0, 9.0, P)])
    masses = rng.uniform(0.5, 2.0, P)
    release = DT * np.array([0, 0, 5])[np.arange(P) % 3]
    oil = {**OIL, "atmos_stream": "atmos", "waves_stream": "waves", "ice_stream": "ice",
           "ice_ramp": True, "mass_max_kg": 2.0}
    mixing = _kh(5.0)
    mixing["diffusion"].update(az_enabled=True, az_const=5e-3)

    def add(doc):
        doc["statistics"] = {
            "windows": {"w": {"every_days": DT / 86400.0}},
            "weights": {"property": "oil_mass", "quantum": 2.0 ** -23, "max": 2.0, "units": "kg"},
            "items": [{"name": "b", "type": "budget", "by": ["window"], "window": "w",
                       "weighted": True}]}

    def config(folder, **numerics):
        def same_seeds(doc):            # one file for all: its date is in the record of the run
            add(doc)
            doc["data"]["inicloud"] = str(tmp_path / "whole" / "out.dat")
        folder.mkdir()
        for name in ("grid.nc", "data.nc"):
            (folder / name).symlink_to(tmp_path / name)
        return _spill(folder, "out", seeds, oil, streams, n=30, three_d=True, masses=masses,
                      release=release, change=same_seeds, **mixing, **_beaching(), **numerics)
    whole = config(tmp_path / "whole", prefetch_background=0)
    _, _, t, _ = _run(whole, "--resume")
    assert {ALIVE, SURFACED, BEACHED} <= set(np.unique(t["status"][:, -1]))
    assert t["oil_n_entrained"].sum() > 20 and not t["oil_n_ice_invalid"].any()

    legs = config(tmp_path / "legs", prefetch_background=0)
    codes = [oc.kelp("run", legs, "--resume", "--stop-every", 11)[0] for _ in range(3)]
    assert codes == [75, 75, 0]
    rh.assert_runs_equal(legs.parent, whole.parent, label="three jobs")

    ahead = config(tmp_path / "ahead", prefetch_background=2)
    before = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        _run(ahead, "--resume")
    finally:
        numba.set_num_threads(before)
    rh.assert_runs_equal(ahead.parent, whole.parent, label="one thread, records read ahead")

    def links(k, doc):
        folder = tmp_path / "shards" / f"shard{k}"
        for name in ("grid.nc", "data.nc"):
            (folder / name).symlink_to(tmp_path / name)
    parts = oc.split(whole, tmp_path / "shards", 3, links)
    for cfg in parts:
        assert oc.kelp("run", cfg)[0] == 0
    oc.quietly(lambda: oc.utils("concat_trajectories").main(
        [str(tmp_path / "merged.zarr"), *(str(cfg.parent / "out.zarr") for cfg in parts)]))
    rh.assert_stores_bitwise(tmp_path / "merged.zarr", whole.parent / "out.zarr", label="shards",
                             skip_attrs=("kelp_run_record", "sharded_from"))


@pytest.mark.parametrize("what, words", [
    ("rk45", ["row 'rk45'"]),
    ("pchip", ["pchip"]),
    ("backward", ["a backward oil run is defined for the surface slick only"]),
    ("resuspension", ["numerics.beaching.resuspension: auto is refused", "valid: never"]),
    ("ice on latitudes", ["must be on the run's own mesh", "reader cf_latlon"]),
    ("another module", ["rule 'oil_windage'"]),
    ("statistics of the speed", ["u is the primary velocity sample", "(modules: oil)"]),
    ("below the surface", ["release depth 5.0 m at seed row 2"])])
def test_what_stays_refused(tmp_path, what, words):
    """By the run and by ``kelp info`` with the same words, before any output."""
    _ocean(tmp_path, hours=3, three_d=True)
    streams = _forcing(tmp_path, (5.0, 0.0), hours=3, waves=(1.0, 5.0))
    oil = {**OIL, "atmos_stream": "atmos", "waves_stream": "waves"}
    numerics, others = {}, {}
    if what == "rk45":
        numerics["integrator"] = "rk45"
    elif what == "pchip":
        numerics["temporal_reconstruction"] = "pchip"
    elif what == "resuspension":
        numerics.update(_beaching(resuspension="auto"))
    elif what == "ice on latitudes":
        streams["ice"] = sd.stream(tmp_path / "wind.nc", {"u": "u10", "v": "v10", "conc": "u10"})
        oil.update(ice_ramp=True, ice_stream="ice")
    elif what == "another module":
        others["windage"] = {"stream": "atmos", "wind_factor": FACTOR}

    def change(doc):
        if what == "backward":
            doc["mode"]["time_dir"] = -1.0
            doc["time"]["start_date"] = "2020-01-01T03:00"
        elif what == "statistics of the speed":
            doc["statistics"] = {
                "grids": {"g": {"lonlat": {"lon": [-1.0, 1.0, 0.5], "lat": [-1.0, 1.0, 0.5]}}},
                "items": [{"name": "m", "type": "sums", "grid": "g", "by": ["cell"],
                           "quantities": ["u", "v"]}]}
    path = _spill(tmp_path, "no", [[0.5, 0.5], [1.5, 0.5]], oil, streams, n=2, three_d=True,
                  others=others, change=change, **numerics)
    if what == "below the surface":
        sd.seeds_file(tmp_path / "no.dat", [(0.5 * H, 0.5 * H, 0.0), (1.5 * H, 0.5 * H, 5.0)])
    from tests._info_refusal import info_error
    said = info_error(path)
    with pytest.raises((ValueError, NotImplementedError)) as why:
        run_tracking(load_config(str(path)))
    for text in (said, str(why.value)):
        assert all(w in text for w in words), text
    assert not list(tmp_path.glob("no*.zarr"))
