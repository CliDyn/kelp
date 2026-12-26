"""Whole runs of the readers ``lonlat_centre`` and ``oceananigans``: the same field three ways,
closed paths, walls, the date line, backward, cut and resumed, read ahead and from the shared
cache, split files, ``kelp info``, ``FlowSampler``, seeds by transport and modules.

Each test names in its docstring the change of the source (mutant) that turns it red."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.particles import ParticleStatus
from kelp.modules.buoyancy import RHO_WATER
from kelp.statistics import FlowSampler
from tests._centre_files import fields, layers, save, static
from tests._mitgcm_files import R, Box as SideBox, around, make as mitgcm_files, save as mitgcm_save
from tests._oceananigans_files import Box, make
from tests.test_mitgcm_reader import DATED, M, _same, _track, _yaml

ALIVE = int(ParticleStatus.ALIVE)
READERS = ("lonlat_centre", "oceananigans")
ZW = np.array([0.0, 10.0, 22.5, 40.0, 60.0])
Z = np.array([5.0, 15.0, 30.0, 50.0])      # the levels of the centres: their interfaces are ZW


def _mid(a):
    return 0.5 * (a[1:] + a[:-1])


def _files(kind, folder, lon_f, lat_f, floor, u, v, *, amp=(1.0,), dt_file=86400.0, w=None,
           eta=None, parts=None):
    """The files of one reader on the cells between ``lon_f`` and ``lat_f``.

    ``floor (ny, nx)``: m, 0 = land.  ``u, v(lon, lat)``: m/s, the same in all layers, times
    ``amp`` per record.  ``w``: m/s up, for the centres alone.  ``eta``: per record, moving layers
    (``oceananigans``).  ``parts``: names of files that hold the records in halves.
    """
    folder.mkdir(exist_ok=True)
    amp = np.asarray(amp, float)
    lon_c, lat_c = _mid(lon_f), _mid(lat_f)
    nt, (ny, nx) = amp.size, floor.shape
    wet = floor[None] > ZW[:-1, None, None]
    if kind == "lonlat_centre":
        X, Y = np.meshgrid(lon_c, lat_c)
        data = {n: np.where(wet, f(X, Y), np.nan)[None] * amp[:, None, None, None]
                for n, f in (("uo", u), ("vo", v))}
        k, j, i = np.ogrid[:4, :ny, :nx]
        data["thetao"] = np.broadcast_to(np.where(wet, 1000.0 * k + nx * j + i, np.nan), data["uo"].shape)
        data["wo"] = np.where(wet, 0.0 if w is None else w, np.nan) * np.ones((nt, 1, 1, 1))
        ds = fields(lon_c, lat_c, Z, step=dt_file / 86400.0, labels={}, **data)
        save(folder / "static.nc", static(lon_c, lat_c, np.where(floor > 0, floor, np.nan)))
        name = "cur.nc"
    else:
        box = Box(lon_f, lat_f, ZW, floor)
        U = u(*np.meshgrid(lon_f, lat_c)) * np.ones((nt, 4, 1, 1)) * amp[:, None, None, None]
        V = v(*np.meshgrid(lon_c, lat_f)) * np.ones((nt, 4, 1, 1)) * amp[:, None, None, None]
        name = "a.nc"
        ds = make(folder / name, box, U, V, times=dt_file * np.arange(nt), start="2020-01-01T00:00:00",
                  eta=None if eta is None else np.asarray(eta)[:, None, None] * np.ones((1, ny, nx)),
                  moving=eta is not None)
    if kind == "lonlat_centre":
        save(folder / name, ds)
    for part, records in zip(parts or (), (slice(0, nt // 2), slice(nt // 2, None))):
        ds.isel(time=records).to_netcdf(folder / part)


def _cfg(kind, folder, seeds, *, data=None, mesh=None, three_d=True, **more):
    """Seeds and configuration of a run on the files of :func:`_files`."""
    if kind == "lonlat_centre":
        mesh = {"type": kind, "meshpath": "static.nc" if three_d else "unset", **(mesh or {})}
        data = {"ncinput": "cur.nc", "time_averaging": "unset", "time_stamp": "instant",
                "time_window": "1 d", **(data or {})}
    else:
        mesh = {"type": kind, "meshpath": "a.nc", **(mesh or {})}
        data = {"ncinput": "a.nc", **(data or {})}
    return _yaml(folder, seeds, three_d=three_d, mesh=mesh, data=data, **more)


def _faces(west, south, nx, ny, h):
    return west + h * np.arange(nx + 1), south + h * np.arange(ny + 1)


def _even(value):
    return lambda lon, lat: np.full(lon.shape, value)


def _km(a, b):
    """Distance (km) of the ends ``(lon, lat)``."""
    dlon = (a[0] - b[0] + 180.0) % 360.0 - 180.0
    return np.hypot(dlon * np.cos(np.deg2rad(a[1])), a[1] - b[1]) * M / 1000.0


# ---------------------------------------------------------------------------
# one field, three readers
# ---------------------------------------------------------------------------

def _gyre(folder, n):
    """A closed gyre on ``n x n`` cells of 1 / n degree in a ring of land, as MITgcm sides, as
    Oceananigans and as centres; 2-D, another speed in every layer.  The ends of the three runs."""
    h, L, peak = 1.0 / n, 1.0, 0.3
    psi0 = peak * L * np.deg2rad(1.0) * R / np.pi                      # m2 / s

    def psi(lon, lat):
        return psi0 * np.sin(np.pi * (lon - 5.0) / L) * np.sin(np.pi * (lat + 0.5) / L)

    lon_f, lat_f = _faces(5.0 - h, -0.5 - h, n + 2, n + 2, h)
    levels = np.zeros((n + 2, n + 2), int)
    levels[1:-1, 1:-1] = 4
    side = SideBox(lon_f[0], h, n + 2, lat_f, levels, np.ones(levels.shape))
    profile = (1.0, 0.6, 0.3, 0.1)
    grid, data = mitgcm_files("xmitgcm", around(psi), side, true_speed=True, profile=profile)
    mitgcm_save(folder / "mitgcm", grid, data)

    floor = np.where(levels > 0, 100.0, 0.0)
    u = np.concatenate([data.UVEL.values, 0 * data.UVEL.values[..., :1]], -1)
    v = np.concatenate([data.VVEL.values, 0 * data.VVEL.values[:, :, :1]], -2)
    (folder / "oce").mkdir()
    make(folder / "oce" / "a.nc", Box(lon_f, lat_f, np.array([0.0, 10.0, 30.0, 60.0, 100.0]), floor), u, v,
         times=[0.0, 86400.0], start="2020-01-01T00:00:00")

    X, Y = np.meshgrid(_mid(lon_f), _mid(lat_f))
    per_m = np.pi * psi0 / (L * np.deg2rad(1.0) * R)
    sx, cx = np.sin(np.pi * (X - 5.0)), np.cos(np.pi * (X - 5.0))
    sy, cy = np.sin(np.pi * (Y + 0.5)), np.cos(np.pi * (Y + 0.5))
    there = np.where(levels > 0, 1.0, np.nan)
    speeds = {"uo": -per_m * sx * cy * there, "vo": per_m * cx * sy / np.cos(np.deg2rad(Y)) * there}
    (folder / "centre").mkdir()
    save(folder / "centre" / "cur.nc", fields(_mid(lon_f), _mid(lat_f), Z, labels={}, **{
        k: np.stack([a * np.asarray(profile)[:, None, None]] * 2) for k, a in speeds.items()}))

    rng = np.random.default_rng(2)
    seeds = np.column_stack([rng.uniform(5.2, 5.8, 40), rng.uniform(-0.3, 0.3, 40), np.zeros(40)])
    ends = {}
    for tag, path in (
            ("mitgcm", _yaml(folder / "mitgcm", seeds, n_steps=24)),
            ("oceananigans", _cfg("oceananigans", folder / "oce", seeds, three_d=False, dt=3600, n_steps=24)),
            ("lonlat_centre", _cfg("lonlat_centre", folder / "centre", seeds, three_d=False, dt=3600,
                                   n_steps=24))):
        out, lon, lat = _track(path)
        assert (out["status"] == ALIVE).all()
        ends[tag] = lon[:, -1], lat[:, -1]
    assert _km(ends["mitgcm"], (seeds[:, 0], seeds[:, 1])).mean() > 5.0
    return ends


def test_the_same_field_three_ways(tmp_path):
    """Oceananigans equals the MITgcm sides to the rounding of its single precision; the centres
    miss them by the averaging, a quarter of it on cells of half the width.
    Mutants: a 2-D run of ``oceananigans`` takes the deepest layer (``_layers``); the side of the
    centres takes the speed of one cell, not the mean (``_to_sides``)."""
    miss = []
    for n in (8, 16):
        (tmp_path / str(n)).mkdir()
        ends = _gyre(tmp_path / str(n), n)
        assert _km(ends["oceananigans"], ends["mitgcm"]).max() < 0.02
        miss.append(_km(ends["lonlat_centre"], ends["mitgcm"]).mean())
    assert 3.0 < miss[0] / miss[1] < 5.0


# ---------------------------------------------------------------------------
# paths that are known
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", READERS)
def test_a_circle_closes(tmp_path, kind):
    """Solid rotation, one turn in 24 steps; the speed is even in each cell, so the path is that
    of the circle to within one cell.  Mutant: v of the other sign (``read_velocities`` of
    both readers)."""
    om = 2.0 * np.pi / 86400.0
    lon_f, lat_f = _faces(5.0, -0.5, 20, 20, 0.05)
    _files(kind, tmp_path, lon_f, lat_f, np.full((20, 20), 60.0), lambda x, y: -om * y * M,
           lambda x, y: om * (x - 5.5) * M, amp=(1.0, 1.0))
    angle = np.linspace(0.0, 2 * np.pi, 8, endpoint=False) + 0.1
    seeds = np.column_stack([5.5 + 0.25 * np.cos(angle), 0.25 * np.sin(angle), np.full(8, 5.0)])
    out, lon, lat = _track(_cfg(kind, tmp_path, seeds, dt=3600, n_steps=24))
    assert (out["status"] == ALIVE).all()
    assert np.abs(np.hypot(lon - 5.5, lat) - 0.25).max() < 0.02                    # cells of 0.05
    assert _km((lon[:, -1], lat[:, -1]), (lon[:, 0], lat[:, 0])).max() < 5.5
    assert _km((lon[:, 12], lat[:, 12]), (lon[:, 0], lat[:, 0])).min() > 50.0      # half a turn


@pytest.mark.parametrize("kind", READERS)
def test_a_channel_one_cell_wide(tmp_path, kind):
    """A wall of three columns with one open row; the flow runs east and toward that row.  All
    pass, and nobody is elsewhere than in the row between the walls.
    Mutants: the sides of land keep their speed (the last line of ``_to_sides``, centres); the
    v of the next face north (``v_ids`` in ``build_mesh``, oceananigans)."""
    h = 0.05
    lon_f, lat_f = _faces(5.0, -3.5 * h, 14, 7, h)
    floor = np.full((7, 14), 60.0)
    floor[[0, -1]] = 0.0
    floor[:, 4:7] = 0.0
    floor[3, 4:7] = 60.0

    def v(lon, lat):
        return -0.3 * np.where(np.abs(lat) > 0.4 * h, np.sign(lat), 0.0)

    _files(kind, tmp_path, lon_f, lat_f, floor, _even(0.5), v, amp=(1.0, 1.0))
    lon, lat = np.meshgrid(5.0 + h * np.array([1.2, 1.8, 2.5]), h * np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    seeds = np.column_stack([lon.ravel(), lat.ravel(), np.full(15, 5.0)])
    out, x, y = _track(_cfg(kind, tmp_path, seeds, dt=1800, n_steps=96))
    assert (out["status"] == ALIVE).all()
    inside = (x > lon_f[4]) & (x < lon_f[7])
    assert inside.any(axis=1).all() and (np.abs(y[inside]) <= 0.5 * h).all()
    assert (x[:, -1] > lon_f[7]).all()


@pytest.mark.parametrize("kind", READERS)
def test_across_the_date_line(tmp_path, kind):
    """A box whose longitudes go past 180: the paths of the same box at 10 E, shifted.
    Mutant: the corners wrapped to -180..180 before the widths are taken (``load``,
    ``build_mesh``)."""
    ends = []
    for tag, west in (("home", 9.5), ("line", 179.5)):
        lon_f, lat_f = _faces(west, -0.35, 10, 7, 0.1)

        def u(x, y, west=west):
            return 0.3 + 0.1 * np.sin(8.0 * (x - west))

        _files(kind, tmp_path / tag, lon_f, lat_f, np.full((7, 10), 60.0), u, _even(0.05), amp=(1.0, 1.0))
        seeds = np.column_stack([(west + np.array([0.43, 0.47, 0.55]) + 180.0) % 360.0 - 180.0,
                                 [-0.1, 0.0, 0.1], np.full(3, 5.0)])
        out, lon, lat = _track(_cfg(kind, tmp_path / tag, seeds, dt=1800, n_steps=24))
        assert (out["status"] == ALIVE).all()
        ends.append((lon, lat))
    (lon, lat), (far, far_lat) = ends
    np.testing.assert_allclose((far - lon - 170.0 + 180.0) % 360.0 - 180.0, 0.0, atol=1e-8)
    np.testing.assert_allclose(far_lat, lat, atol=1e-10)
    assert (far[0, 0] > 179.0) and (far[0, -1] < -179.0)


@pytest.mark.parametrize("kind", READERS)
def test_a_rotated_frame(tmp_path, kind):
    """``mesh.rotation: fesom2`` turns the corners alone: the same paths.
    Mutant: ``mesh.rotation_angles`` not set (``load``, ``load_mesh``)."""
    lon_f, lat_f = _faces(10.0, -0.5, 10, 10, 0.1)
    _files(kind, tmp_path, lon_f, lat_f, np.full((10, 10), 60.0), _even(0.3), _even(0.2), amp=(1.0, 1.0))
    seeds = [[10.3, -0.1, 12.0], [10.4, 0.1, 30.0]]
    runs = []
    for tag, mesh in (("plain", None), ("turned", {"rotation": "fesom2"})):
        out, lon, lat = _track(_cfg(kind, tmp_path, seeds, tag=tag, mesh=mesh, dt=1800, n_steps=24))
        assert (out["status"] == ALIVE).all()
        runs.append((lon, lat))
    assert _km(runs[1], runs[0]).max() < 0.05 and _km((runs[0][0][:, -1], runs[0][1][:, -1]),
                                                      np.asarray(seeds).T[:2]).min() > 10.0


@pytest.mark.parametrize("kind", READERS)
def test_backward_returns(tmp_path, kind):
    """A flow that changes with time, forward and then backward from the ends.
    Mutant: the clock of a backward run goes forward (``direction`` in ``tracking.py``)."""
    lon_f, lat_f = _faces(5.0, -0.5, 20, 20, 0.05)
    om = 2.0 * np.pi / (4 * 86400.0)
    _files(kind, tmp_path, lon_f, lat_f, np.full((20, 20), 60.0), lambda x, y: -om * y * M + 0.1,
           lambda x, y: om * (x - 5.5) * M, amp=(0.4, 1.0, 1.6, 0.7, 1.2), dt_file=21600.0)
    seeds = np.array([[5.4, 0.0, 5.0], [5.6, 0.1, 25.0], [5.5, -0.15, 45.0]])
    data = {"time_window": "6 h"} if kind == "lonlat_centre" else None
    out, lon, lat = _track(_cfg(kind, tmp_path, seeds, data=data, dt=900, n_steps=48,
                                time={"start_date": "2020-01-01T03:00", "start_time_idx": "unset"}))
    there = np.column_stack([lon[:, -1], lat[:, -1], out["z"][:, -1]])
    back, lon, lat = _track(_cfg(kind, tmp_path, there, tag="back", data=data, dt=900, n_steps=48,
                                 mode={"time_dir": -1},
                                 time={"start_date": "2020-01-01T15:00", "start_time_idx": "unset"}))
    assert _km((there[:, 0], there[:, 1]), seeds.T[:2]).min() > 5.0
    assert _km((lon[:, -1], lat[:, -1]), seeds.T[:2]).max() < 0.2
    np.testing.assert_allclose(back["z"][:, -1], seeds[:, 2], atol=0.2)


# ---------------------------------------------------------------------------
# the parts of KELP, on a sheared flow with partial cells and two modules
# ---------------------------------------------------------------------------

H, N_RUN, DT = 0.1, 24, 1800
LON_F, LAT_F = _faces(4.0, -0.5, 10, 10, H)
FLOOR = 45.0 + 15.0 * np.random.default_rng(7).random((10, 10))
FLOOR[4, 6] = FLOOR[7, 2] = 0.0
ETA = (0.0, 2.0, 4.0, 1.0, -2.0)
AMP = (1.0, -0.4, 1.3, 0.8, 1.1)
SEEDS = np.column_stack([np.random.default_rng(4).uniform((4.25, -0.25), (4.55, 0.25), (30, 2)),
                         np.random.default_rng(5).uniform(1.0, 40.0, 30)])
MODULES = {"buoyancy": {"w_sink": {"source": "constant", "value": 2e-4},
                        "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"},
           "dvm": {"rule": "fixed_band", "w_down": 0.001, "w_up": 0.0005, "band": [15.0, 25.0]}}
SAMPLE = {"lonlat_centre": "thetao", "oceananigans": "T"}


def _run(kind, folder, tag, *, data=None, **numerics):
    interval = {"time_window": "3 h"} if kind == "lonlat_centre" else {}
    out, *_ = _track(_cfg(kind, folder, SEEDS, tag=tag, data={**interval, **(data or {})}, dt=DT,
                          n_steps=N_RUN, numerics={"sample_interp": "nearest", **numerics}, modules=MODULES, time=DATED,
                          mode={"sample_vars": [SAMPLE[kind]]}))
    return out


@pytest.fixture(scope="module", params=READERS)
def whole(request, tmp_path_factory):
    """The reader, its folder and the uncut run; ``oceananigans`` with moving layers."""
    kind = request.param
    folder = tmp_path_factory.mktemp(kind)

    def u(lon, lat):
        return 0.15 + 0.1 * np.sin(31.0 * lon + 47.0 * lat)

    def v(lon, lat):
        return 0.1 * np.cos(29.0 * lon - 53.0 * lat)

    _files(kind, folder, LON_F, LAT_F, FLOOR, u, v, amp=AMP, dt_file=10800.0, w=1e-4,
           eta=ETA if kind == "oceananigans" else None, parts=("part_b.nc", "part_a.nc"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(folder / "generated"))
        yield kind, folder, _run(kind, folder, "whole")


def test_the_track_is_that_of_its_cell(whole):
    """The sampled T is that of the cell and layer of every position, never NaN, and the run has
    what the other tests need.  Mutants: scalars not turned over (``_scalar``, oceananigans); the cells
    of the scalars moved by one (``read_scalar_fields``, centres)."""
    kind, _, out = whole
    assert (out["status"] == ALIVE).all()
    t = out[SAMPLE[kind]]
    assert np.isfinite(t).all()
    i = np.floor((out["lon"] - LON_F[0]) / H).astype(int)
    j = np.floor((out["lat"] - LAT_F[0]) / H).astype(int)
    z = out["z"]
    if kind == "oceananigans":
        eta = np.interp(DT * np.arange(1, N_RUN + 1), 10800.0 * np.arange(len(ETA)), ETA)
        z = z / (1.0 + eta / FLOOR[j, i])
    k = np.searchsorted(ZW, z, side="right") - 1
    k = np.minimum(k, np.searchsorted(ZW[:-1], FLOOR[j, i]) - 1)
    clear = np.abs(z[..., None] - ZW[1:-1]).min(-1) > 0.3
    np.testing.assert_allclose(t[clear], (1000.0 * k + 10 * j + i)[clear], rtol=0, atol=1e-6)
    assert clear.mean() > 0.8 and len(set(k.ravel())) > 2 and len(set(zip(i.ravel(), j.ravel()))) > 8


def test_a_cut_and_resumed_run(whole):
    """Stopped every 5 steps.  Mutant: a resumed call takes its clock from the start of the run,
    not from the restart (``call_start, sim_time_start`` in ``tracking.py``)."""
    kind, folder, out = whole
    _same(_run(kind, folder, "cut", resume="auto", stop_every=5), out)


def test_read_ahead_and_shared_fields(whole):
    """Records read ahead in a thread; the run that writes the shared cache and the one that reads
    it.  Mutants: ``stretch`` or ``w`` not kept by the shared cache (``_SHARED_VEL_FIELDS``)."""
    kind, folder, out = whole
    _same(_run(kind, folder, "ahead", prefetch_size=3, prefetch_background=True), out)
    for tag in ("writes", "reads"):
        _same(_run(kind, folder, tag, shared_fields_dir=str(folder / "cache"),
                   shared_fields_generation="one"), out)
    assert [p for p in (folder / "cache").rglob("*") if p.is_file()]


def test_split_files(whole):
    """The records in two files whose names run against their times.
    Mutant: the files joined in the order of their names (``join``)."""
    kind, folder, out = whole
    _same(_run(kind, folder, "split", data={"ncinput": "part_*.nc"}), out)


def test_velocity_float32(whole):
    """Mutant: ``velocity_float32`` not acted on (``read_velocities``)."""
    kind, folder, out = whole
    single = _run(kind, folder, "single", velocity_float32=True)
    np.testing.assert_allclose(single["lon"], out["lon"], atol=1e-5)
    np.testing.assert_allclose(single["z"], out["z"], atol=1e-2)
    assert not np.array_equal(single["lon"], out["lon"])


def test_info_says_what_the_run_says(whole, capsys):
    """What the run says of its seeds, its time and its layers stands in ``kelp info``, which
    also says how the grid was read.  Mutant: ``mesh_layout`` returns nothing."""
    kind, folder, _ = whole
    path = folder / "whole.yaml"
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 0
    info = capsys.readouterr().out
    _run(kind, folder, "said")
    said = capsys.readouterr().out
    assert "mesh layout: 10 x 10 cells" in info
    words = ["Seeds:", "Run:", "Column step:", "mesh layout:", "Velocity:"] + (["moving layers: J from"] if kind == "oceananigans" else [])
    for word in words:
        line = next(x for x in said.splitlines() if word in x)
        assert line in info


@pytest.mark.parametrize("kind", READERS)
def test_flow_sampler_and_seeds_by_transport(tmp_path, kind, monkeypatch):
    """The sampled velocity of an even flow, and the transport across a meridian: speed times 60 m
    times the length.  Mutant: v of the other sign (``read_velocities``
    of both readers)."""
    path = Path(__file__).resolve().parents[1] / "utils" / "seed_by_transport.py"
    spec = importlib.util.spec_from_file_location("seed_by_transport_centre", path)
    tool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    lon_f, lat_f = _faces(5.0, -0.5, 10, 10, 0.1)
    _files(kind, tmp_path, lon_f, lat_f, np.full((10, 10), 60.0), _even(0.3), _even(-0.2), amp=(1.0, 1.0))
    run = _cfg(kind, tmp_path, [5.3, 0.0, 5.0], n_steps=2, time=DATED)
    lon, lat = np.random.default_rng(3).uniform((5.2, -0.3), (5.8, 0.3), (50, 2)).T
    with FlowSampler(str(run)) as sampler:
        u, v, *_ = sampler.velocity(lon, lat, np.full(50, 4.0))
        bed = sampler.bed_depth(lon, lat)
    np.testing.assert_allclose(u, 0.3, rtol=1e-3)
    np.testing.assert_allclose(v, -0.2, rtol=1e-3)
    np.testing.assert_allclose(bed, 60.0, rtol=1e-6)
    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump({
        "config": "run.yaml", "depth_edges": [0.0, 10.0, 30.0, 60.0], "release_sec": [0],
        "section": {"inline": [{"name": "line", "coords": [[5.53, -0.2], [5.53, 0.2]]}]},
        "max_piece_km": 5.0, "max_transport": 1.0e5, "output": "seeds.dat"}))
    assert tool.main([str(job)]) == 0
    rows = np.loadtxt(tmp_path / "seeds.dat")
    np.testing.assert_allclose(np.abs(rows[:, 4].sum()), 0.3 * 60.0 * 0.4 * M, rtol=2e-3)


@pytest.mark.parametrize("uv_vertical", ("layer", "linear"))
@pytest.mark.parametrize("kind", READERS)
def test_the_bed_feels_the_lowest_layer(tmp_path, kind, uv_vertical):
    """Grains on the bed under a flow of 0.9, 0.7, 0.5 and 0.3 m/s from the top layer down: the
    stress is that of 0.3 m/s, with u and v linear in depth too.  They rise under a critical stress
    1 % below it and stay under one 1 % above.
    Mutant: the speed of the layer above (another depth of the bed probe, ``buoyancy``)."""
    lon_f, lat_f = _faces(5.0, -0.5, 10, 10, 0.1)
    _files(kind, tmp_path, lon_f, lat_f, np.full((10, 10), 60.0), _even(1.0), _even(0.0), amp=(1.0, 1.0))
    name, var, shear = (("cur.nc", "uo", [0.9, 0.7, 0.5, 0.3]) if kind == "lonlat_centre"
                        else ("a.nc", "u", [0.3, 0.5, 0.7, 0.9]))           # the deepest layer first
    with xr.open_dataset(tmp_path / name, decode_times=False) as ds:
        ds = ds.load()
    ds[var] = ds[var] * np.reshape(shear, (1, 4, 1, 1)).astype(ds[var].dtype)
    ds.to_netcdf(tmp_path / name)
    tau = RHO_WATER * 0.0025 * 0.3 ** 2
    lifts = []
    for tag, critical in (("below", 0.99 * tau), ("above", 1.01 * tau)):
        module = {"w_sink": {"source": "constant", "value": 0.01},
                  "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
                  "resuspend": {"critical_stress": float(critical), "rate": 10.0, "height": 1.0,
                                "drag_coefficient": 0.0025}}
        _track(_cfg(kind, tmp_path, [[5.3, 0.0, 59.9], [5.4, 0.1, 59.9]], tag=tag, dt=600,
                              n_steps=12, mode={"uv_vertical": uv_vertical}, modules={"buoyancy": module}))
        with xr.open_zarr(tmp_path / f"{tag}.zarr", decode_times=False) as ds:
            lifts.append(np.asarray(ds["buoyancy_n_lifts"]))
    assert (lifts[0] > 0).all() and (lifts[1] == 0).all()


def test_files_of_one_name_are_told_apart(tmp_path, capsys):
    """u and v from files of the same name in two folders: the line of the run names the folders.
    Mutant: the names compared without them."""
    lon_f, lat_f = _faces(5.0, 50.0, 4, 3, 0.1)
    for folder in ("east", "north"):
        _files("lonlat_centre", tmp_path / folder, lon_f, lat_f, np.full((3, 4), 60.0), _even(0.1), _even(0.1))
    cfg = _cfg("lonlat_centre", tmp_path, [[5.2, 50.15, 0.0]], three_d=False,
               data={"ncinput": "east/cur.nc", "ncinput_v": "north/cur.nc"})
    assert kelp(["info", str(cfg)]) == 0
    assert "Velocity:          u = uo (east/cur.nc), v = vo (north/cur.nc)\n" in capsys.readouterr().out
