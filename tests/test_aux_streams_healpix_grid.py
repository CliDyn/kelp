"""Auxiliary streams on HEALPix pixels that are not the nodes of the run's mesh.

A stream with ``reader: healpix`` gives wind, waves or light to a run on any mesh.  Its values
stay on their pixels and are interpolated at the position of the particle from the four pixel
centres around it (``kelp.numerics.healpix_sampling``); healpy is the reference of these tests and
is used nowhere in the kernels.  Only on the dual mesh of a HEALPix run whose own store has the
same nside and ordering are the values node fields of that mesh.

Only synthetic files in ``tmp_path``.  Each test names the mutants that turn it red.
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.particles import ParticleStatus
from kelp.core.rotation import euler_matrix, rotate_lonlat, rotate_vectors
from tests import _surface_drift_synth as sd

hp = pytest.importorskip("healpy")

WHOLE = np.empty(0, dtype=np.int64)
ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
#: the Euler angles of the rotated frame of the run cases
ANGLES = (50.0, 15.0, -90.0)
WIND = (8.0, -6.0)
WINDAGE = {"windage": {"stream": "atmos", "wind_factor": 0.03}}
#: a uniform wind of 8, -6 m/s with a factor of 0.03 over 36 steps of 600 s from (10 E, 40 N)
STEPS, DT = 36, 600.0
START, END = (10.0, 40.0), sd.rk4_exact(10.0, 40.0, 0.03 * WIND[0], 0.03 * WIND[1], STEPS * DT)


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "hpgrid_drivers"))
        yield


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _points(n=4000, seed=0):
    """Random points, and the places where the pixel geometry changes: the poles and their
    surroundings, the limits of the caps, the equator, the longitudes 0, 360 and -180."""
    rng = np.random.default_rng(seed)
    lon = rng.uniform(-360.0, 720.0, n)
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    near = 90.0 - 10.0 ** rng.uniform(-9.0, 1.0, n // 4)
    cap = np.degrees(np.arcsin(2.0 / 3.0))
    lats = np.array([90.0, -90.0, cap, -cap, np.nextafter(cap, 90.0), np.nextafter(cap, 0.0), 0.0,
                     30.0, -75.0])
    lons = np.array([0.0, 360.0, -180.0, 180.0, 45.0, 90.0, -1e-14, 123.4])
    a, b = np.meshgrid(lons, lats)
    return (np.concatenate([lon, rng.uniform(0.0, 360.0, 2 * near.size), a.ravel()]),
            np.concatenate([lat, near, -near, b.ravel()]))


def _locate(lon, lat, nside, nest=False, index=WHOLE):
    from kelp.numerics.healpix_sampling import healpix_locate
    return healpix_locate(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                          nside, nest, index)


def _scalar(field, lon, lat, nside, nest=False, index=WHOLE):
    """``(value, ok)`` of one record at geographic points."""
    from kelp.numerics.healpix_sampling import sample_healpix_stage
    return sample_healpix_stage(field, field, False, 0.0, nside, nest, index, lon, lat,
                                np.ones(lon.size, dtype=bool), np.zeros((3, 3)), False)


def _vector(east, north, lon, lat, nside, *, angles=None):
    """``(u, v, ok)`` of one RING record at positions in the frame of ``angles``."""
    from kelp.numerics.healpix_sampling import sample_healpix_vector_stage
    R = np.zeros((3, 3)) if angles is None else np.ascontiguousarray(euler_matrix(*angles))
    return sample_healpix_vector_stage(east, north, east, north, False, 0.0, nside, False, WHOLE,
                                       lon, lat, np.ones(lon.size, dtype=bool), R,
                                       angles is not None)


def _store(path, nside, fields, times, *, order="nest", cells=None, crs=True, levels=None,
           dtype="f8"):
    """A HEALPix store: ``fields`` ``{name: value or f(t, lon, lat)}`` at the pixel centres;
    ``cells`` the NEST numbers of an extract; ``levels`` a level axis of that size, the values
    on its first level and 99 below."""
    pix = np.arange(12 * nside ** 2) if cells is None else np.asarray(cells)
    lon, lat = hp.pix2ang(nside, pix, nest=order == "nest", lonlat=True)
    data = {}
    for name, value in fields.items():
        rec = np.stack([np.broadcast_to(np.asarray(
            value(t, lon, lat) if callable(value) else value, dtype=dtype), lon.shape)
            for t in times])
        dims = ("time", "cell")
        if levels is not None:
            rec = np.stack([rec] + [np.full_like(rec, 99.0)] * (levels - 1), axis=1)
            dims = ("time", "level", "cell")
        data[name] = (dims, rec, {"units": "m s-1"})
    ds = xr.Dataset(data, coords={"time": ("time", np.asarray(times, dtype=np.float64),
                                           {"units": sd.EPOCH, "calendar": "standard"})})
    if crs:
        ds["crs"] = ((), np.int32(0), {"grid_mapping_name": "healpix", "healpix_nside": nside,
                                       "healpix_order": order})
    if cells is not None:
        ds["healpix_index"] = (("cell",), pix.astype(np.int64))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return Path(path)


def _wind(path, nside=32, times=None, u=WIND[0], v=WIND[1], **kw):
    """The ``data.aux_streams`` entry of a wind store."""
    p = _store(path, nside, {"u10": u, "v10": v}, sd.hourly(8) if times is None else times, **kw)
    return {"atmos": sd.stream(p, sd.WIND_ROLES, reader="healpix")}


def _still_water(folder, *, step=0.05, half=0.2, n_rec=8, centre=START):
    n = int(round(2 * half / step)) + 1
    mesh = sd.fesom2_mesh(folder, lon0=centre[0] - half, lat0=centre[1] - half, nx=n, ny=n,
                          step=step)
    return mesh, sd.fesom2_flow(folder / "uv.nc", mesh, sd.hourly(n_rec), 0.0, 0.0)


def _config(folder, sea, streams, *, seeds=(START,), n_steps=STEPS, modules=WINDAGE, **kw):
    return sd.config(folder, *sea, modules=modules, streams=streams, n_steps=n_steps,
                     seeds=list(seeds), **kw)


def _change(cfg, **sections):
    doc = yaml.safe_load(cfg.read_text())
    for key, value in sections.items():
        doc[key] = {**doc.get(key, {}), **value}
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def _track(cfg):
    return sd.traj(sd.run(cfg)["traj"])


def _same_tracks(a, b):
    for name in ("lon", "lat", "status"):
        assert np.array_equal(a[name], b[name], equal_nan=True), name


def _refused(cfg, *texts):
    """Refused by ``kelp info`` and by the run with the same words, before any output."""
    from kelp.cli.main import main
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    config = load_config(str(cfg))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            run_tracking(config)
    said = str(exc.value)
    assert all(t in said for t in texts), said
    assert not Path(config.data.output_path).exists()
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["info", str(cfg)]) == 1
    assert said in out.getvalue()
    return said


# ---------------------------------------------------------------------------
# the pixels and weights around a point
# ---------------------------------------------------------------------------

def test_pixels_and_weights_equal_healpy():
    """The four pixels and weights of ``healpy.get_interp_weights`` at nside 1, 2, 4, 64 and
    1024: weights to 1e-9, pixels wherever the weight is above 1e-9.

    Mutants: the half spacing of every second ring dropped -> red; the pole reached without the
    mean of the first ring -> red; the south placed as the north -> red."""
    lon, lat = _points()
    for nside in (1, 2, 4, 64, 1024):
        cell, weight, ok = _locate(lon, lat, nside)
        assert ok.all()
        want_cell, want = (a.T for a in hp.get_interp_weights(nside, lon, lat, lonlat=True))
        np.testing.assert_allclose(weight.sum(axis=1), 1.0, atol=1e-14)
        for k in range(4):
            # the weight healpy gives to this pixel, and the reverse
            for a, wa, b, wb in ((cell, weight, want_cell, want), (want_cell, want, cell, weight)):
                pixel = a[:, k:k + 1]
                total_a = (wa * (a == pixel)).sum(axis=1)
                total_b = (wb * (b == pixel)).sum(axis=1)
                assert np.abs(total_a - total_b).max() < 1e-9, nside


def test_ring_centres_get_their_own_value():
    """At the centre of a pixel the value is that of the pixel, in every ring of nside 8 and at
    a sample of nside 1024.  Mutant: the ring poleward of a point off by one -> red."""
    for nside, pixels in ((8, np.arange(768)), (1024, np.arange(0, 12 * 1024 ** 2, 9973))):
        field = np.random.default_rng(3).uniform(-1.0, 1.0, 12 * nside ** 2)
        lon, lat = hp.pix2ang(nside, pixels, lonlat=True)
        value, ok = _scalar(field, lon, lat, nside)
        assert ok.all()
        np.testing.assert_allclose(value, field[pixels], atol=1e-8)


def test_ring_to_nest_of_every_pixel():
    """The NEST number of every pixel of nside 1 to 32 and of a sample at 1024.  Mutants: ``x``
    and ``y`` exchanged -> red; the row of the base pixel off by one in the belt -> red."""
    from kelp.numerics.healpix_sampling import _ring_start, _ring_to_nest_point
    for nside, pixels in [(n, np.arange(12 * n ** 2)) for n in (1, 2, 4, 8, 16, 32)] + [
            (1024, np.arange(0, 12 * 1024 ** 2, 1231))]:
        ring = hp.pix2ring(nside, pixels)
        got = [_ring_to_nest_point(int(r), int(p - _ring_start(int(r), nside)), nside)
               for r, p in zip(ring, pixels)]
        assert np.array_equal(got, hp.ring2nest(nside, pixels)), nside


# ---------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------

def test_constant_scalar_and_second_order():
    """A constant field gives the constant; the error of the sine of the latitude falls by about
    four when nside doubles.  Mutant: the nearest ring in place of the two -> red."""
    lon, lat = _points()
    value, ok = _scalar(np.full(12 * 16 ** 2, 7.25), lon, lat, 16)
    assert ok.all()
    np.testing.assert_allclose(value, 7.25, rtol=1e-14)
    errors = []
    for nside in (16, 32, 64):
        centre = hp.pix2ang(nside, np.arange(12 * nside ** 2), lonlat=True)[1]
        value, _ = _scalar(np.sin(np.radians(centre)), lon, lat, nside)
        errors.append(np.abs(value - np.sin(np.radians(lat))).max())
    assert 3.5 < errors[0] / errors[1] < 4.5 and 3.5 < errors[1] / errors[2] < 4.5, errors


def test_stores_of_every_order_give_the_same_values():
    """One field as a RING store, a NEST store and an extract that holds every pixel: the same
    bits.  Mutant: the RING number used in a NEST store -> red."""
    nside, lon, lat = 32, *_points()
    ring = np.random.default_rng(5).uniform(-1.0, 1.0, 12 * nside ** 2)
    nest = ring[hp.nest2ring(nside, np.arange(ring.size))]
    want, _ = _scalar(ring, lon, lat, nside)
    for index in (WHOLE, np.arange(ring.size)):
        value, ok = _scalar(nest, lon, lat, nside, nest=True, index=index)
        assert ok.all() and np.array_equal(value, want)


def test_one_missing_pixel():
    """One pixel without a value: no value exactly at the points that use it, whatever its
    weight; the others keep theirs.  Mutant: a pixel of small weight left out -> red."""
    nside, lon, lat = 4, *_points()
    field = np.random.default_rng(6).uniform(-1.0, 1.0, 12 * nside ** 2)
    whole, _ = _scalar(field, lon, lat, nside)
    for pixel in (0, 77, 191):              # the first ring, the belt, the last ring
        holed = field.copy()
        holed[pixel] = np.nan
        value, ok = _scalar(holed, lon, lat, nside)
        uses = (_locate(lon, lat, nside)[0] == pixel).any(axis=1)
        assert 0 < uses.sum() < lon.size
        assert np.array_equal(ok == 0.0, uses)
        assert np.array_equal(value, np.where(uses, 0.0, whole))


def test_extract_without_some_pixels():
    """An extract of the pixels between 20 and 50 N: the values of the whole store where it
    holds all four pixels, elsewhere none, and exactly there a point is outside its area.  The
    whole sphere has no outside.  Mutant: the place of the next pixel taken for a missing one ->
    red."""
    from kelp.engine.velocity_terms import outside_grid
    from kelp.readers.streams import HealpixGrid
    nside, lon, lat = 16, *_points()
    centre = hp.pix2ang(nside, np.arange(12 * nside ** 2), nest=True, lonlat=True)[1]
    index = np.flatnonzero((centre > 20.0) & (centre < 50.0))
    field = np.random.default_rng(7).uniform(-1.0, 1.0, centre.size)
    whole, _ = _scalar(field, lon, lat, nside, nest=True)
    value, ok = _scalar(field[index], lon, lat, nside, nest=True, index=index)
    held = np.isin(_locate(lon, lat, nside, nest=True)[0], index).all(axis=1)
    assert 0 < held.sum() < lon.size
    assert np.array_equal(ok == 1.0, held)
    assert np.array_equal(value, np.where(held, whole, 0.0))
    grid = HealpixGrid(nside=nside, order="nest", ncells=index.size, index=index)
    assert np.array_equal(outside_grid(grid, lon, lat), ~held)
    assert not outside_grid(HealpixGrid(nside=nside, order="ring", ncells=field.size), lon,
                            lat).any()


def test_two_records_and_unselected_slots():
    """Between two records the values are blended with the weight of the second; a slot that is
    not selected and a point without a finite position give 0 and ``ok`` 0.  Mutant: the weights
    of the records exchanged -> red."""
    from kelp.numerics.healpix_sampling import sample_healpix_stage, sample_healpix_vector_stage
    nside, lon, lat = 8, *_points()
    f = np.random.default_rng(8).uniform(-1.0, 1.0, (4, 12 * nside ** 2))
    lon[3] = np.nan
    sel = np.arange(lon.size) % 3 == 0
    args = (nside, False, WHOLE, lon, lat, sel, np.zeros((3, 3)), False)
    value, ok = sample_healpix_stage(f[0], f[1], True, 0.25, *args)
    a, b = _scalar(f[0], lon, lat, nside)[0], _scalar(f[1], lon, lat, nside)[0]
    good = sel & np.isfinite(lon)
    assert np.array_equal(ok == 1.0, good)
    np.testing.assert_allclose(value, np.where(good, 0.75 * a + 0.25 * b, 0.0), atol=1e-14)
    u, v, ok = sample_healpix_vector_stage(f[0], f[1], f[2], f[3], True, 0.25, *args)
    first, second = _vector(f[0], f[1], lon, lat, nside), _vector(f[2], f[3], lon, lat, nside)
    assert np.array_equal(ok == 1.0, good)
    for got, x, y in ((u, first[0], second[0]), (v, first[1], second[1])):
        np.testing.assert_allclose(got, np.where(good, 0.75 * x + 0.25 * y, 0.0), atol=1e-14)


# ---------------------------------------------------------------------------
# vectors
# ---------------------------------------------------------------------------

def _across(lon, lat):
    """East and north components of a wind of 1 m/s across the poles, along the meridian of
    0 E: the part of a fixed direction in space that is tangent to the sphere."""
    lo, la = np.radians(lon), np.radians(lat)
    return -np.sin(lo), -np.sin(la) * np.cos(lo)


@pytest.mark.parametrize("pole", [90.0, -90.0])
def test_wind_across_a_pole(pole):
    """A wind that blows across a pole keeps its speed and direction there, and the error around
    it falls with the square of the pixel size.

    Mutants: the components averaged as they are -> red (no wind at the pole); turned the other
    way -> red."""
    rng = np.random.default_rng(9)
    lon = rng.uniform(0.0, 360.0, 3000)
    errors = []
    for nside in (16, 32):
        ring = np.degrees(np.sqrt(2.0 / 3.0) / nside)      # the distance of the first ring
        lat = np.sign(pole) * (90.0 - np.r_[0.0, rng.uniform(0.0, 6.0 * ring, 2999)])
        u, v, ok = _vector(*_across(*hp.pix2ang(nside, np.arange(12 * nside ** 2), lonlat=True)),
                           lon, lat, nside)
        assert ok.all()
        want = _across(lon, lat)
        errors.append(np.hypot(u - want[0], v - want[1]).max())
    assert errors[0] < 0.01 and 3.0 < errors[0] / errors[1] < 5.0, errors


def test_vector_in_a_rotated_frame():
    """Positions in the frame of a rotated mesh, many of them near the geographic pole: the
    vector is that of healpy's pixels and weights, each pixel's components turned to the meridian
    of the point in the caps, then ``rotate_vectors``.  Mutants: the position not turned back ->
    red; the vector left geographic -> red."""
    nside, lon, lat = 32, *_points(1500)
    # not on the limits of the caps, where rounding decides whether a vector is turned
    lon, lat = (a[np.abs(np.abs(np.sin(np.radians(lat))) - 2.0 / 3.0) > 1e-9] for a in (lon, lat))
    east, north = np.random.default_rng(10).uniform(-10.0, 10.0, (2, 12 * nside ** 2))
    R = euler_matrix(*ANGLES)
    u, v, ok = _vector(east, north, *rotate_lonlat(lon, lat, R), nside, angles=ANGLES)
    assert ok.all()
    pixel, w = hp.get_interp_weights(nside, lon, lat, lonlat=True)
    centre = hp.pix2ang(nside, pixel, lonlat=True)[0]
    cap = np.abs(np.sin(np.radians(lat))) > 2.0 / 3.0
    turn = np.radians(np.mod(centre - lon + 180.0, 360.0) - 180.0) * np.sin(np.radians(lat)) * cap
    ue = (w * (np.cos(turn) * east[pixel] - np.sin(turn) * north[pixel])).sum(axis=0)
    vn = (w * (np.sin(turn) * east[pixel] + np.cos(turn) * north[pixel])).sum(axis=0)
    want = rotate_vectors(ue, vn, lon, lat, R)
    # close to the pole the positions there and back lose the longitude, and with it the frame of
    # the components; the speed stays
    far = np.abs(lat) < 90.0 - 0.02
    np.testing.assert_allclose(u[far], want[0][far], atol=1e-6)
    np.testing.assert_allclose(v[far], want[1][far], atol=1e-6)
    np.testing.assert_allclose(np.hypot(u, v), np.hypot(ue, vn), atol=1e-5)


# ---------------------------------------------------------------------------
# the grid of a stream
# ---------------------------------------------------------------------------

def _opened(path, mesh, *, roles=None, **kw):
    from kelp.core.config import ModeConfig
    from kelp.readers.healpix import HealpixReader
    from tests.test_aux_streams_mesh import _spec
    spec = _spec("atmos", "healpix", path, roles or {"u10": "u10"}, time_averaging="instant", **kw)
    ds = HealpixReader.open_stream(spec, mesh, ModeConfig())
    return ds, HealpixReader.stream_grid(ds, spec, mesh, ModeConfig())


def _healpix_mesh(folder, geometry="dual"):
    """The mesh of a HEALPix run at nside 16 with a NEST store."""
    from kelp.core.config import MeshConfig, ModeConfig
    from kelp.readers.healpix import HealpixReader
    from tests._sea_ice_synth import pixel_field, write_healpix_store
    ocean = write_healpix_store(folder / "ocean.nc", {"uo": pixel_field({"ocean": 0.1}),
                                                      "vo": pixel_field({"ocean": 0.0})})
    return HealpixReader.load_mesh(MeshConfig(type="healpix", meshpath=str(ocean),
                                              healpix_geometry=geometry), mode_cfg=ModeConfig())


@pytest.mark.filterwarnings("ignore:healpix pixel mesh:RuntimeWarning")
def test_which_grid_a_stream_gets(tmp_path):
    """The run's own nside and ordering on a dual mesh: node fields of the mesh.  Another nside,
    another ordering, the pixel geometry: the pixels of the store.  Mutants: the ordering not
    compared -> red; every stream on its pixels -> red."""
    from kelp.readers.streams import HealpixGrid, MeshGrid
    dual, pixel = _healpix_mesh(tmp_path / "d"), _healpix_mesh(tmp_path / "p", "pixel")
    times = sd.hourly(2)
    paths = {(n, o): _store(tmp_path / f"{o}{n}.nc", n, {"u10": 1.0}, times, order=o)
             for n, o in ((16, "nest"), (32, "nest"), (16, "ring"))}
    grid = _opened(paths[16, "nest"], dual)[1]
    assert isinstance(grid, MeshGrid) and grid.mesh is dual
    for key, mesh in (((32, "nest"), dual), ((16, "ring"), dual), ((16, "nest"), pixel)):
        grid = _opened(paths[key], mesh)[1]
        assert isinstance(grid, HealpixGrid)
        assert (grid.nside, grid.order, grid.ncells, grid.index) == (*key, 12 * key[0] ** 2, None)
        assert not grid.verticals


def test_store_without_a_crs(tmp_path):
    """A store that does not say its nside is read at ``healpix_zoom`` in NEST order, and refused
    without it.  Mutant: nside taken from the number of cells -> red."""
    path = _store(tmp_path / "w.nc", 8, {"u10": lambda t, lon, lat: lat}, sd.hourly(2), crs=False)
    grid = _opened(path, None, healpix_zoom=3)[1]
    assert (grid.nside, grid.order) == (8, "nest")
    with pytest.raises(ValueError, match="data.aux_streams.atmos: .* carries no healpix crs .*"
                                         "set healpix_zoom"):
        _opened(path, None)


def test_record_is_the_top_level_of_every_pixel(tmp_path):
    """A record holds every pixel as float64, missing values as they are; of a variable with
    levels the first one, and only when the module asks for the top; a level axis of one entry (a
    wind at 10 m) is no depth.  Two variables of a role are summed.  Mutants: the last level ->
    red (99); a single level refused -> red."""
    from kelp.readers.healpix import HealpixReader

    def field(t, lon, lat):
        return np.where(lat > 80.0, np.nan, lat + t)

    times = sd.hourly(3)
    lat = hp.pix2ang(8, np.arange(768), nest=True, lonlat=True)[1]
    want = np.where(lat > 80.0, np.nan, lat + times[2]).astype("f4")
    for levels in (None, 1, 5):
        ds, grid = _opened(_store(tmp_path / f"{levels}.nc", 8, {"u10": field, "b": field}, times,
                                  levels=levels, dtype="f4"), None, roles={"u10": ["u10", "b"]})
        assert grid.verticals == ({"u10": ("level", 5), "b": ("level", 5)} if levels == 5 else {})
        read = HealpixReader.read_stream_record
        rec = read(ds, 2, grid, {"u10": ("u10", "b"), "one": ("b",)}, "top", None)
        assert rec["u10"].dtype == rec["one"].dtype == np.float64
        assert np.array_equal(rec["one"], want.astype("f8"), equal_nan=True)
        assert np.array_equal(rec["u10"], 2.0 * want.astype("f8"), equal_nan=True)
        if levels == 5:
            with pytest.raises(ValueError, match="full 3-D sampling on a HEALPix stream"):
                read(ds, 2, grid, ["u10"], None, None)
        else:
            assert np.array_equal(read(ds, 2, grid, ["b"], None, None)["b"], rec["one"],
                                  equal_nan=True)


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _at_the_end(track, tol=1e-9):
    assert (track["status"] == ALIVE).all()
    np.testing.assert_allclose([track["lon"][0, -1], track["lat"][0, -1]], END, atol=tol, rtol=0)


@pytest.mark.parametrize("scheme", ["rk4", "rk2"])
def test_uniform_wind_on_a_triangular_mesh(tmp_path, scheme):
    """A uniform wind at nside 32 moves a particle in still water by the exact way, and the
    backward run brings it back.  Mutant: east and north exchanged -> red."""
    sea = _still_water(tmp_path / "sea")
    wind = _wind(tmp_path / "wind.nc")
    out = _track(_config(tmp_path / "fwd", sea, wind, integrator=scheme))
    tol = 1e-9 if scheme == "rk4" else 1e-6
    _at_the_end(out, tol)
    back = _track(_config(tmp_path / "bwd", sea, wind, integrator=scheme, start=6, time_dir=-1.0,
                          seeds=[(out["lon"][0, -1], out["lat"][0, -1])]))
    np.testing.assert_allclose([back["lon"][0, -1], back["lat"][0, -1]], START, atol=tol)


@pytest.mark.parametrize("nside, order", [(32, "nest"), (16, "ring")])
def test_uniform_wind_on_a_healpix_mesh(tmp_path, nside, order):
    """The same on a HEALPix run at nside 16 in NEST order: wind at nside 32, and at nside 16 in
    RING order.  Mutant: such a store refused, as before -> red."""
    from tests.test_surface_drift_runs import _hp_block, _hp_config, _hp_store
    zero = np.full(12 * 16 ** 2, np.nan)
    zero[_hp_block(*START)] = 0.0
    ocean = _hp_store(tmp_path / "ocean.nc", {"uo": zero, "vo": zero}, sd.hourly(8))
    _wind(tmp_path / "wind.nc", nside, order=order)
    _at_the_end(_track(_hp_config(tmp_path / "run", ocean, tmp_path / "wind.nc", [START])))


def test_uniform_wind_on_a_cgrid_mesh(tmp_path):
    """The same on a mesh with velocities on the cell sides, tiles whose axes point in four
    directions.  Mutant: the wind turned with the tile -> red."""
    from kelp import readers
    from tests import _side_reader, test_side_drift as side
    side._write(tmp_path, side.Flow.uniform(0.0, 0.0), dt_file=side.SPAN)
    more = {"modules": {"windage": {"stream": "atmos", "wind_factor": side.FACTOR}},
            "data": {"aux_streams": _wind(tmp_path / "wind.nc", 64,
                                          side.T0 + side.SPAN * np.arange(2))}}
    readers.register(side.NAME, _side_reader.DECLARATION)(_side_reader.SideReader)
    try:
        x, y, out, _ = side._run(side._config(tmp_path, "still", side.TILES, more))
    finally:
        del readers._READERS[side.NAME], readers._DECLARATIONS[side.NAME]
    want = side._integrate("rk4", side.TILES, lambda t: tuple(side.FACTOR * w for w in WIND), 6)
    np.testing.assert_allclose([x, y], want, rtol=0, atol=1e-9)
    assert (out["status"] == ALIVE).all()


def test_same_wind_on_both_grids(tmp_path):
    """One smooth wind that turns in space and time, as a latitude-longitude file of 0.25 degrees
    and as HEALPix of nside 256 (0.35 degrees along a ring): both tracks end within 10 m of the integration of
    the wind itself, after 13 km of drift.  Mutant: the value of the nearest pixel -> red."""
    def u(t, lon, lat):
        return 20.0 * np.sin(np.radians(12.0 * lon) + t / 4e5)

    def v(t, lon, lat):
        return 20.0 * np.cos(np.radians(9.0 * lat) - t / 5e5)

    times = sd.hourly(8)
    sea = _still_water(tmp_path / "sea", half=0.4, step=0.1)
    axis = np.arange(-2.0, 2.01, 0.25)
    regular = sd.wind_file(tmp_path / "ll.nc", times, u, v, lon=10.0 + axis, lat=40.0 + axis)
    seeds = [(10.0, 40.0), (10.17, 39.83), (9.85, 40.11)]
    want = sd.rk4_geo(*np.transpose(seeds),
                      lambda t, lon, lat: (0.03 * u(t, lon, lat), 0.03 * v(t, lon, lat)), DT, STEPS)
    assert sd.chord_m(*want, *np.transpose(seeds)).min() > 5e3
    for name, streams in (("ll", {"atmos": sd.stream(regular, sd.WIND_ROLES)}),
                          ("hp", _wind(tmp_path / "hp.nc", 256, times, u, v))):
        out = _track(_config(tmp_path / name, sea, streams, seeds=seeds))
        assert sd.chord_m(*sd.ends(out), *want).max() < 10.0, (name, sd.chord_m(*sd.ends(out), *want))


def test_run_in_a_rotated_frame_near_the_pole(tmp_path):
    """A mesh around the geographic pole in the rotated frame, wind across the pole at nside 32:
    the particle goes straight over the pole with 3 % of the wind.

    Mutant: the components of the first ring averaged as they are -> red (it stops at the
    pole)."""
    R = euler_matrix(*ANGLES)
    x = np.linspace(-1.0, 1.0, 21)
    lon0, lat0 = (float(a[0]) for a in rotate_lonlat(np.array([0.0]), np.array([90.0]), R))
    # a patch that is regular in the rotated frame, written with its geographic positions
    from kelp.core.rotation import unrotate_lonlat
    from tests._fesom2_synth import grid_geometry, write_meshdiag
    lon, lat, tri = grid_geometry(x.size, x.size, lon0 - 1.0, lat0 - 1.0, 0.1)
    lon, lat = unrotate_lonlat(lon, lat, R)
    (tmp_path / "mesh").mkdir()
    mesh = write_meshdiag(tmp_path / "mesh" / "fesom.mesh.diag.nc", "ugrid",
                          geometry=(lon, lat, tri))
    times = sd.hourly(30)
    flow = sd.fesom2_flow(tmp_path / "uv.nc", mesh, times, 0.0, 0.0)
    wind = _wind(tmp_path / "wind.nc", 32, times,
                 lambda t, lo, la: 20.0 * _across(lo, la)[0],
                 lambda t, lo, la: 20.0 * _across(lo, la)[1])
    n, dt = 28, 3600.0
    start = 90.0 - 0.5 * n * dt * 0.6 / sd.M          # half of the way before the pole, at 180 E
    out = _track(_config(tmp_path / "run", (mesh, flow), wind, seeds=[(180.0, start)], n_steps=n,
                         dt=dt, rotation="fesom2"))
    assert (out["status"] == ALIVE).all()
    lon1, lat1 = (float(a[0]) for a in sd.ends(out))
    assert sd.chord_m(lon1, lat1, 0.0, start) < 100.0, (lon1, lat1)


def test_light_at_the_step_start(tmp_path, monkeypatch):
    """A scalar read once per step (as light, waves or nutrients are): the samples of the step
    start are the interpolated values at the particles.  Mutant: the field of a slot without a
    live particle sampled too -> red."""
    from types import SimpleNamespace
    from kelp.engine.velocity_terms import sample_passive
    from kelp.readers.healpix import HealpixReader
    ds, grid = _opened(_store(tmp_path / "s.nc", 8, {"u10": lambda t, lon, lat: lat + t},
                              sd.hourly(2)), None)
    records = {k: HealpixReader.read_stream_record(ds, k, grid, ["u10"], None, None)
               for k in range(2)}
    fields = [SimpleNamespace(module_id=5, role="u10", north=None, kind="passive_step")]
    plan = SimpleNamespace(grid=grid, fields=fields,
                           axis=SimpleNamespace(name="atmos", seconds=sd.hourly(2)))
    lon, lat = _points(50)
    status = np.full(lon.size, ALIVE)
    status[::4] = int(ParticleStatus.ALIVE) - 1
    state = SimpleNamespace(lon=lon, lat=lat, z=np.zeros(lon.size), status=status,
                            n_particles=lon.size)
    got, ok = sample_passive(plan, records, SimpleNamespace(rotation_angles=None), state, 900.0,
                             0.01)["atmos", 5, "u10"]
    a, b = (_scalar(records[k]["u10"], lon, lat, 8, nest=True)[0] for k in range(2))
    live = status == ALIVE
    assert np.array_equal(ok == 1.0, live)
    np.testing.assert_allclose(got, np.where(live, 0.75 * a + 0.25 * b, 0.0), rtol=1e-13)


def test_light_for_vertical_migration(tmp_path):
    """Diel vertical migration in 3-D under hourly light that is the same everywhere but not
    in time: the depths of the run with that light on a latitude-longitude grid.  Mutant: the
    record of the step before -> red."""
    from tests import test_dvm_field_light as dvm
    depths = {}
    for name in ("cf_latlon", "healpix"):
        folder = tmp_path / name
        folder.mkdir()
        stamps = np.arange(len(dvm.SWR_HOURS)) * dvm.H
        if name == "healpix":
            path = _store(folder / "light.nc", 32, {"swr": lambda t, lon, lat: dvm.SWR_HOURS[
                int(round(t / dvm.H))] + 5.0}, stamps)
            with xr.open_dataset(path, decode_times=False) as ds:
                ds = ds.load()
        else:
            axis = np.arange(2.0, 8.01, 0.5)
            ds = xr.Dataset({"swr": (("time", "lat", "lon"), np.broadcast_to(
                np.asarray(dvm.SWR_HOURS)[:, None, None] + 5.0, (stamps.size, 13, 13)))},
                coords={"time": ("time", stamps, {}), "lat": ("lat", axis, {"units":
                        "degrees_north"}), "lon": ("lon", axis, {"units": "degrees_east"})})
        ds["swr"].attrs["units"] = "W m-2"
        ds["time"].attrs.update(units=dvm.EPOCH, calendar=dvm.CALENDAR)
        path = folder / "swr.nc"
        ds.to_netcdf(path)
        stream = {"reader": name, "path": str(path), "variables": {"swr": "swr"},
                  "time_stamp": "end", "time_window": "1 h"}
        cfg = dvm._case(folder, modules_cfg=dvm._isolume(
            {"source": "swr", "stream": "atmos", "units": "W m-2"}), streams={"atmos": stream},
            n_steps=24)
        depths[name] = np.asarray(dvm._run(cfg)[0]["z"], dtype=np.float64)
    np.testing.assert_allclose(depths["healpix"], depths["cf_latlon"], rtol=0, atol=1e-9)
    assert np.ptp(depths["healpix"], axis=1).min() > 10.0


def test_wind_for_icebergs(tmp_path):
    """Icebergs at 65 S on a triangular mesh under a wind of constant components: within 1 m of
    the run with that wind on a latitude-longitude grid after 100 km, with its melt.  In the caps
    the vectors of the four pixels are turned, so such a wind is exact only to the second order of
    the pixel size (14 m at nside 32).  Mutant: the north component read as the east
    one -> red."""
    from tests import _iceberg_case as ic
    days = np.arange(4.0)
    sea = ic.ocean(tmp_path / "sea", "node", days=days, u=0.1)
    winds = {"ll": ic.wind(tmp_path, days, 9.0, -4.0),
             "hp": _wind(tmp_path / "hp.nc", 256, days * 86400.0, 9.0, -4.0)["atmos"]}
    out = {name: ic.run(ic.berg_config(
        tmp_path / name, sea, [ic.row(-50.0, -65.0, 300.0, 200.0, 100.0)], {"atmos": wind},
        dt=3600.0, n_steps=48)) for name, wind in winds.items()}
    assert abs(out["ll"]["lon"][0, -1] - out["ll"]["lon"][0, 0]) > 0.05
    assert sd.chord_m(*(out[k][c][:, -1] for k in ("hp", "ll") for c in ("lon", "lat"))).max() < 1.0
    np.testing.assert_allclose(out["hp"]["berg_mass"], out["ll"]["berg_mass"], rtol=1e-6)


# ---------------------------------------------------------------------------
# the ways a run reads its records
# ---------------------------------------------------------------------------

def _gusts(seed=11, n=8):
    """East and north winds that differ in every record and pixel of nside 64."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(-20.0, 20.0, (n, 2, 12 * 64 ** 2))
    return [lambda t, lon, lat, k=k: values[int(round(t / sd.H)) % n, k] for k in range(2)]


def test_read_ahead_gives_the_same_tracks(tmp_path):
    """``prefetch_background`` 2 and none: the same bits.  Mutant: the record read ahead stored
    under the next number -> red."""
    sea = _still_water(tmp_path / "sea")
    wind = _wind(tmp_path / "wind.nc", 64, None, *_gusts())
    _same_tracks(*(_track(_config(tmp_path / str(k), sea, wind,
                                  numerics={"prefetch_background": k})) for k in (0, 2)))


def test_resumed_run_equals_the_uncut_run(tmp_path):
    """A run cut after steps 7 and 20 and resumed twice: the bits of the uncut one."""
    from tests import _resume_helpers as rh
    sea = _still_water(tmp_path / "sea")
    wind = _wind(tmp_path / "wind.nc", 64, None, *_gusts())
    whole = _track(_config(tmp_path / "whole", sea, wind))
    cfg = _config(tmp_path / "cut", sea, wind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rh.jobs(cfg, [7, 20])
    _same_tracks(sd.traj(rh._discover_outputs(cfg.parent)[0]), whole)


def test_discrete_mode_equals_the_latitude_longitude_stream(tmp_path):
    """Without interpolation of the ocean in time (one Euler step per record), a wind uniform in
    space that changes with time: the tracks of the same wind on a latitude-longitude file."""
    def u(t, lon, lat):
        return 10.0 * np.cos(t / 9000.0) + 0.0 * lon

    times = sd.hourly(8)
    sea = _still_water(tmp_path / "sea")
    axis = np.arange(-1.0, 1.01, 0.5)
    regular = sd.wind_file(tmp_path / "ll.nc", times, u, -6.0, lon=10.0 + axis, lat=40.0 + axis)
    ends = [sd.ends(_track(_config(
        tmp_path / name, sea, streams, n_steps=6, integrator="euler", dt=3600.0,
        numerics={"temporal_interp": False})))
        for name, streams in (("ll", {"atmos": sd.stream(regular, sd.WIND_ROLES)}),
                              ("hp", _wind(tmp_path / "hp.nc", 32, times, u, -6.0)))]
    np.testing.assert_allclose(ends[1], ends[0], rtol=0, atol=1e-12)
    assert abs(ends[0][1][0] - 40.0) > 0.03


def test_two_realizations(tmp_path):
    """Two realizations two records apart: the second is the run that starts there."""
    sea = _still_water(tmp_path / "sea")
    wind = _wind(tmp_path / "wind.nc", 64, None, *_gusts())
    both = _change(_config(tmp_path / "both", sea, wind, n_steps=12),
                   time={"num_runs": 2, "run_interval": 2})
    from tests.test_aux_streams_cache import _run
    _run(both)
    late = _config(tmp_path / "late", sea, wind, n_steps=12, start=2)
    _run(late)
    _same_tracks(sd.traj(both.parent / "out_r1.nc"), sd.traj(late.parent / "out.nc"))


def test_repeated_with_the_ocean(tmp_path):
    """``time.on_exhausted: cycle``: hourly wind of one day over two and a half days against files
    with four days written out, bit for bit.  Mutant: the entry of the repeated axis read as a
    record of the file -> red."""
    from tests import test_aux_streams_cycle as cy
    winds = np.random.default_rng(12).uniform(-20.0, 20.0, (24, 2, 12 * 16 ** 2))

    def entry(path, days):
        times = cy.HOURLY[None, :] + cy.DAY * np.arange(days)[:, None]
        at = [lambda t, lon, lat, k=k: winds[int(t % cy.DAY // cy.H), k] for k in range(2)]
        return _wind(path, 16, times.ravel(), *at)["atmos"]

    kw = {"modules": WINDAGE, "n_steps": 60}
    cy._run(cy._config(tmp_path, cy._ocean(tmp_path / "o1.nc"), entry(tmp_path / "w1.nc", 1),
                       start=1, out="a.nc", **kw))
    cy._run(cy._config(tmp_path, cy._ocean(tmp_path / "o4.nc", passes=range(4)),
                       entry(tmp_path / "w4.nc", 4), start=1, cycle=False, out="b.nc", **kw))
    cy._same(tmp_path / "a.nc", tmp_path / "b.nc")


def test_own_nside_never_reaches_the_pixel_kernels(tmp_path, monkeypatch):
    """Wind at the nside and ordering of a HEALPix run is read as node fields of the mesh, as
    before: no call of the kernels for pixels.  Mutant: every HEALPix stream on its pixels ->
    red."""
    import kelp.numerics.healpix_sampling as kernels
    from tests.test_surface_drift_runs import _hp_block, _hp_config, _hp_store
    for name in ("healpix_locate", "sample_healpix_stage", "sample_healpix_vector_stage"):
        monkeypatch.setattr(kernels, name, None)
    zero = np.full(12 * 16 ** 2, np.nan)
    zero[_hp_block(*START)] = 0.0
    ocean = _hp_store(tmp_path / "ocean.nc", {"uo": zero, "vo": zero}, sd.hourly(8))
    _wind(tmp_path / "wind.nc", 16)
    _at_the_end(_track(_hp_config(tmp_path / "run", ocean, tmp_path / "wind.nc", [START])))


# ---------------------------------------------------------------------------
# what the run says, and what it refuses
# ---------------------------------------------------------------------------

def _block(cfg):
    from tests.test_module_run_messages import _kelp
    return _kelp("info", cfg)[0].splitlines()


def test_info_names_the_grid_and_its_memory(tmp_path):
    """``kelp info``: nside, ordering and number of cells, no area for the whole sphere, and the
    memory of two components on every pixel in two records.  Mutant: the memory of the nodes of
    the mesh -> red."""
    lines = _block(_config(tmp_path / "run", _still_water(tmp_path / "sea"),
                           _wind(tmp_path / "wind.nc", 64, order="ring")))
    assert "    grid:      HEALPix nside 64, ring ordering, 49152 cells" in lines
    assert not any(line.startswith("    area:") for line in lines)
    assert "    resident:  up to 3 records, 2.4 MB" in lines


def test_extract_smaller_than_the_mesh(tmp_path):
    """Wind for the pixels west of 10.05 E alone: the block names the area and the particle that
    starts outside, the run warns of it, stops it and the one that drifts out, and counts both at
    the end.  Mutant: an extract taken for the whole sphere -> red."""
    from tests.test_module_run_messages import _told
    lon, lat = hp.pix2ang(1024, np.arange(12 * 1024 ** 2), nest=True, lonlat=True)
    cells = np.flatnonzero((lon > 8.0) & (lon < 10.05) & (np.abs(lat - 40.0) < 2.0))
    area = f"a HEALPix extract of {cells.size} cells ({100 * cells.size / lon.size:.3g} % of the sphere)"
    cfg = _config(tmp_path / "run", _still_water(tmp_path / "sea"),
                  _wind(tmp_path / "wind.nc", 1024, u=100.0, v=0.0, cells=cells),
                  seeds=[(9.81, 40.0), (9.95, 40.0), (10.19, 40.0)], n_steps=6)
    texts, log = _told(cfg, "data.aux_streams.atmos: ")
    assert texts == [f"data.aux_streams.atmos: 1 of 3 particles start outside the area of the "
                     f"stream ({area}); windage stops such a particle in the first step that "
                     "needs a value there (status 'outside'): take a forcing file that covers "
                     "the seeds"]
    lines = _block(cfg)
    assert (f"    grid:      HEALPix nside 1024, nest ordering, {cells.size} cells (a regional "
            "extract)") in lines
    (line,) = [x for x in lines if x.startswith("    area:")]
    assert line.startswith(f"    area:      {area}: smaller than the ocean mesh (")
    assert "1 of 3 particles start outside" in line
    out = sd.traj(cfg.parent / "out.nc")
    assert out["status"][:, -1].tolist() == [ALIVE, OUTSIDE, OUTSIDE]
    assert f"because they left the area of the stream ({area})" in log


def test_full_depth_refused(tmp_path):
    """Wind on five levels read by a module that does not ask for the top one: refused, the
    variable named.  Mutant: the first level taken without a word -> red."""
    _refused(_config(tmp_path / "run", _still_water(tmp_path / "sea"),
                     _wind(tmp_path / "wind.nc", levels=5)),
             "data.aux_streams.atmos: u10: full 3-D sampling on a HEALPix stream is refused",
             "level: top")


def test_sea_ice_off_the_mesh_refused(tmp_path):
    """Icebergs on a triangular mesh with sea ice on HEALPix pixels: refused before any output,
    for the ice between the floes needs the nodes of the run's own mesh.  Mutant: the check
    dropped -> red (another error, deep in the run)."""
    from tests import _iceberg_case as ic
    days = np.arange(3.0)
    sea = ic.ocean(tmp_path, "node", days=days)
    path = _store(tmp_path / "ice.nc", 32, {"a": 0.9, "u": 0.1, "v": 0.0, "h": 1.0}, days * 86400.0)
    streams = {"atmos": ic.wind(tmp_path, days, 5.0, 0.0),
               "ice": sd.stream(path, {"conc": {"name": "a", "units": "1"}, "u": "u", "v": "v",
                                       "volume": {"name": "h", "units": "m"}}, reader="healpix")}
    cfg = ic.berg_config(tmp_path / "run", sea, [ic.row(-50.0, -65.0, 300.0, 200.0, 100.0)],
                         streams, dt=3600.0, n_steps=4)
    _refused(cfg, "data.aux_streams.ice: the ice velocity that modules.iceberg reads must be on "
                  "the run's own mesh", "nside 32, nest ordering",
             "an aux stream with the reader of the run's mesh")


def _ice_on_pixels(path, times):
    """The entry of an ice stream at nside 32 with the roles of two-state ice and of oil."""
    return sd.stream(_store(path, 32, {"uice": 0.1, "vice": 0.0, "a_ice": 0.5}, times),
                     {"u": "uice", "v": "vice", "conc": {"name": "a_ice", "units": "1"}},
                     reader="healpix")


def test_two_state_ice_off_the_mesh_refused(tmp_path):
    """The same for particles that freeze in (``sea_ice``, ``mode: two_state``)."""
    from tests import _ice_strip as strip
    cfg = strip.strip_case(tmp_path / "run", **strip.world_a(
        times=strip.daily(3), n_steps=4, mesh={"x_km": (0.0, 600.0)}))
    doc = yaml.safe_load(cfg.read_text())
    doc["data"]["aux_streams"]["ice"] = _ice_on_pixels(tmp_path / "ice.nc", strip.daily(3))
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _refused(cfg, "data.aux_streams.ice: the ice velocity that modules.sea_ice reads must be on "
                  "the run's own mesh")


def test_oil_ice_off_the_mesh_refused(tmp_path):
    """The same for oil among ice (``ice_ramp``)."""
    from tests import test_oil_entrainment as oil
    cfg = oil._spill(tmp_path, ice_ramp=True, ice_stream="ice")
    doc = yaml.safe_load(cfg.read_text())
    doc["data"]["aux_streams"]["ice"] = _ice_on_pixels(tmp_path / "ice.nc", sd.hourly(4))
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    _refused(cfg, "data.aux_streams.ice: the ice velocity that modules.oil reads must be on the "
                  "run's own mesh")


def test_unordered_extract_refused(tmp_path):
    """The pixels of an extract are found by their order.  Mutant: the check dropped -> red (the
    values missing)."""
    path = _store(tmp_path / "w.nc", 8, {"u10": 1.0}, sd.hourly(2), cells=[5, 4, 9])
    with pytest.raises(ValueError, match="healpix_index must be strictly increasing"):
        _opened(path, None)


@pytest.mark.filterwarnings("ignore:healpix pixel mesh:RuntimeWarning")
def test_unordered_extract_at_the_nside_of_the_run_refused(tmp_path):
    """The same for a stream on the pixels of the run's own mesh.  Mutant: the order looked at for
    another nside only -> red (it says that pixels are missing)."""
    path = _store(tmp_path / "w.nc", 16, {"u10": 1.0}, sd.hourly(2), cells=[5, 4, 9])
    with pytest.raises(ValueError, match="healpix_index must be strictly increasing"):
        _opened(path, _healpix_mesh(tmp_path / "d"))
