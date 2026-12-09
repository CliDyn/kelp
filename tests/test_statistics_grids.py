"""Tests of ``kelp.statistics.grids``: lon-lat and HEALPix grids, the NEST pixel
kernels, depth bins, labels (file, boxes, polygons) and input hashes.

The pixel table of ``test_ang2pix_nest_table`` was generated once with
``healpy.ang2pix(nside, lon, lat, nest=True, lonlat=True)`` (healpy 1.19) and is
written into the test, so the test itself needs no healpy.
"""
import hashlib
import inspect
import json
import os
import shutil

import numpy as np
import pytest
import xarray as xr

from kelp.core.rotation import FESOM2_ANGLES, euler_matrix, unrotate_lonlat
from kelp.statistics import grids as G
from kelp.statistics.config import GridSpec, LabelsSpec
from tests._bitwise import assert_bitwise


def _ll(lon, lat, name="g"):
    return G.build_grid(GridSpec(name, "lonlat", lon=tuple(lon), lat=tuple(lat)))


def _arr(*v):
    return np.array(v, dtype=np.float64)


def _py(fn):
    return getattr(fn, "py_func", fn)


# ---------------------------------------------------------------------------
# Lon-lat grids
# ---------------------------------------------------------------------------

def test_lonlat_half_open_cells():
    g = _ll((0.0, 2.0, 0.5), (10.0, 11.0, 0.5))
    assert (g.nlon, g.nlat, g.n_cells) == (4, 2, 8)
    assert g.lon_edges.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert g.lat_edges.tolist() == [10.0, 10.5, 11.0]
    cells = g.cell_of(_arr(0.5, 0.0, 2.0, 1.9999), _arr(10.5, 10.0, 10.0, 10.9999))
    assert cells.dtype == np.int32
    assert cells.tolist() == [1 * 4 + 1, 0, -1, 7]
    # the upper latitude edge and points below the grid are outside too
    assert g.cell_of(_arr(0.5, 0.5, -0.1), _arr(11.0, 9.99, 10.5)).tolist() == [-1, -1, -1]
    # centres and coordinates: cell = j * nlon + i
    lon_c, lat_c = g.centres()
    assert lon_c.tolist() == [0.25, 0.75, 1.25, 1.75] * 2
    assert lat_c.tolist() == [10.25] * 4 + [10.75] * 4
    co = g.coords()
    assert set(co) == {"cell_lon", "cell_lat"}
    assert np.array_equal(co["cell_lon"], lon_c) and np.array_equal(co["cell_lat"], lat_c)
    assert np.array_equal(g.cell_of(lon_c, lat_c), np.arange(8))


def test_lonlat_antimeridian():
    g = _ll((170.0, 190.0, 1.0), (0.0, 1.0, 1.0))
    assert g.nlon == 20
    assert g.cell_of(_arr(-175.0, 180.0, -180.0), _arr(0.5, 0.5, 0.5)).tolist() == [15, 10, 10]
    assert g.cell_of(_arr(169.5, -170.0, 190.0), _arr(0.5, 0.5, 0.5)).tolist() == [-1, -1, -1]


def _far_from_lon_edges(lon, edges, tol=1e-9):
    d = np.abs(np.mod(lon[None, :] - edges[:, None] + 180.0, 360.0) - 180.0)
    return d.min(axis=0) > tol


def _far_from_pixel_edges(nside, lon, lat, tol=1e-9):
    pix = G.ang2pix_nest(nside, lon, lat)
    ok = np.ones(lon.size, dtype=bool)
    for dlon, dlat in ((tol, 0.0), (-tol, 0.0), (0.0, tol), (0.0, -tol),
                       (tol, tol), (-tol, -tol), (tol, -tol), (-tol, tol)):
        ok &= G.ang2pix_nest(nside, lon + dlon, lat + dlat) == pix
    return ok


def test_lon_convention_0_360_equals_pm180():
    rng = np.random.default_rng(20261130)
    n = 1000
    # lon-lat grids: one in the -180..180 branch, one across the antimeridian
    for glon, glat, lo, hi in (((-85.0, 1.0, 0.025), (-70.0, -30.0, 0.025), -95.0, 11.0),
                               ((170.0, 190.0, 0.5), (-60.0, -40.0, 0.5), 160.0, 200.0)):
        g = _ll(glon, glat)
        lon = rng.uniform(lo, hi, n)
        lon = np.where(lon > 180.0, lon - 360.0, lon)          # given in -180..180
        lat = rng.uniform(glat[0] - 2.0, glat[1] + 2.0, n)
        keep = _far_from_lon_edges(lon, g.lon_edges)
        assert keep.sum() > 0.99 * n
        lon, lat = lon[keep], lat[keep]
        c = g.cell_of(lon, lat)
        assert (c >= 0).mean() > 0.3
        assert np.array_equal(c, g.cell_of(lon + 360.0, lat))
        assert np.array_equal(c, g.cell_of(lon - 360.0, lat))
    # HEALPix grids, with and without a box
    for spec in (GridSpec("hb", "healpix", nside=64, box=(-85.0, 1.0, -70.0, -30.0)),
                 GridSpec("hn", "healpix", nside=32)):
        g = G.build_grid(spec)
        lon = rng.uniform(-180.0, 180.0, n)
        lat = rng.uniform(-80.0, -20.0, n)
        keep = _far_from_pixel_edges(spec.nside, lon, lat)
        assert keep.sum() > 0.99 * n
        lon, lat = lon[keep], lat[keep]
        c = g.cell_of(lon, lat)
        assert (c >= 0).any()
        assert np.array_equal(c, g.cell_of(lon + 360.0, lat))
        assert np.array_equal(c, g.cell_of(lon - 360.0, lat))
    # boxes (one across the antimeridian)
    boxes = [(-70.0, -30.0, -70.0, -52.0), (-70.0, -30.0, -52.0, -30.0), (170.0, 190.0, -60.0, -40.0)]
    lon = rng.uniform(-180.0, 180.0, n)
    lat = rng.uniform(-75.0, -25.0, n)
    edges = np.array(sorted({b[0] for b in boxes} | {b[1] for b in boxes}))
    keep = _far_from_lon_edges(lon, edges)
    lon, lat = lon[keep], lat[keep]
    lab = G.boxes_label(lon, lat, boxes)
    assert set(np.unique(lab).tolist()) == {-1, 0, 1, 2}
    assert np.array_equal(lab, G.boxes_label(lon + 360.0, lat, boxes))
    assert np.array_equal(lab, G.boxes_label(lon - 360.0, lat, boxes))


def test_decimal_edges_and_neighbours():
    g = _ll((-85.0, 1.0, 0.025), (-70.0, -30.0, 1.0))
    assert g.nlon == 3440
    e = g.lon_edges
    lat1 = _arr(-69.5)
    for lit, k in ((-84.975, 1), (-84.95, 2), (-84.9, 4)):
        assert e[k] == lit
        assert g.cell_of(_arr(lit), lat1)[0] == k
    nlon = g.nlon
    k = np.arange(nlon + 1)
    lat = np.full(k.size, -69.5)
    above = g.cell_of(np.nextafter(e, np.inf), lat)
    below = g.cell_of(np.nextafter(e, -np.inf), lat)
    # one float above edge k: column k (outside past the last edge)
    assert np.array_equal(above, np.where(k < nlon, k, -1))
    # one float below edge k: column k - 1
    assert np.array_equal(below[1:], k[1:] - 1)
    # the seam keeps its side: (start - 1 ulp) + 360 rounds onto start + 360, yet
    # the point lies west of start -- outside a regional axis ...
    assert g.cell_of(_arr(np.nextafter(-85.0, -np.inf)), lat1)[0] == -1
    # ... and in the LAST column of a full-turn axis
    full = _ll((10.0, 370.0, 1.0), (0.0, 1.0, 1.0))
    assert full.cell_of(_arr(np.nextafter(10.0, -np.inf)), _arr(0.5))[0] == 359
    # the same literals in the 0..360 branch
    for lit, k in ((275.025, 1), (275.05, 2), (275.1, 4)):
        exp = np.searchsorted(e, lit - 360.0, side="right") - 1
        assert exp in (k, k - 1)
        assert g.cell_of(_arr(lit), lat1)[0] == exp


def test_lonlat_grid_cell_count_refused():
    # 72000 x 36000 = 2,592,000,000 cells: more than an int32 cell index holds
    with pytest.raises(ValueError, match=r"fine.*2592000000.*int32"):
        _ll((-180.0, 180.0, 0.005), (-90.0, 90.0, 0.005), name="fine")


def test_irregular_grid_refused(tmp_path):
    with pytest.raises(ValueError, match="whole number"):
        _ll((0.0, 1.0, 0.3), (0.0, 1.0, 0.5))
    with pytest.raises(ValueError, match="whole number"):
        _ll((0.0, 1.0, 0.5), (0.0, 1.0, 0.3))
    step = 0.5
    c = np.arange(10) * step + 0.25
    c[4] += 1e-6 * step
    p = tmp_path / "grid.nc"
    xr.Dataset(coords={"lon": c, "lat": _arr(0.25, 0.75)}).to_netcdf(p)
    with pytest.raises(ValueError, match="regular"):
        G.build_grid(GridSpec("f", "lonlat", file=str(p)))


def test_grid_from_file_coords(tmp_path):
    p = tmp_path / "grid.nc"
    xr.Dataset({"x": (("lat", "lon"), np.zeros((2, 3)))},
               coords={"lon": _arr(0.25, 0.75, 1.25), "lat": _arr(10.25, 10.75)}).to_netcdf(p)
    g = G.build_grid(GridSpec("f", "lonlat", file=str(p)))
    assert g.lon_edges.tolist() == [0.0, 0.5, 1.0, 1.5]
    assert g.lat_edges.tolist() == [10.0, 10.5, 11.0]
    assert (g.nlon, g.nlat) == (3, 2)
    assert g.cell_of(_arr(0.25, 1.25, 1.5), _arr(10.25, 10.75, 10.25)).tolist() == [0, 5, -1]
    lon_c, _ = g.centres()
    assert lon_c[:3].tolist() == [0.25, 0.75, 1.25]


# ---------------------------------------------------------------------------
# HEALPix kernels
# ---------------------------------------------------------------------------

def _healpy_points(seed=12345, n=100000):
    rng = np.random.default_rng(seed)
    lon = [rng.uniform(-180.0, 540.0, n)]
    lat = [np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))]
    # both polar caps densely (the sin(theta) branch near the poles)
    m = n // 10
    lon.append(rng.uniform(-180.0, 360.0, m))
    lat.append(rng.uniform(89.0, 90.0, m) * rng.choice([-1.0, 1.0], m))
    # the poles at many longitudes
    pl = np.arange(-180.0, 361.0, 15.0)
    lon += [pl, pl]
    lat += [np.full(pl.size, 90.0), np.full(pl.size, -90.0)]
    # the meridians 0, 90, 180, 270 at many latitudes
    ml = np.linspace(-90.0, 90.0, 3601)
    for mer in (0.0, 90.0, 180.0, 270.0):
        lon.append(np.full(ml.size, mer))
        lat.append(ml)
    return np.concatenate(lon), np.concatenate(lat)


def test_ang2pix_nest_matches_healpy():
    hp = pytest.importorskip("healpy")
    lon, lat = _healpy_points()
    for nside in (1, 2, 16, 128, 1024):
        got = G.ang2pix_nest(nside, lon, lat)
        assert got.dtype == np.int64
        exp = hp.ang2pix(nside, lon, lat, nest=True, lonlat=True)
        bad = np.flatnonzero(got != exp)
        assert bad.size == 0, (nside, bad[:5], lon[bad[:5]], lat[bad[:5]], got[bad[:5]], exp[bad[:5]])


def test_ang2pix_nest_matches_healpy_on_pixel_boundaries():
    """Points on pixel boundaries (longitudes k * 90 / nside on the equator and on
    the ring latitudes): the inputs are formed in healpy's own order, so even a
    point on a boundary falls in healpy's pixel."""
    hp = pytest.importorskip("healpy")
    for nside in (2, 16, 1024):
        lon = np.arange(-4 * nside, 8 * nside + 1) * (90.0 / nside)
        rings = np.degrees(np.arcsin(np.array([0.0, 2.0 / 3.0, -2.0 / 3.0, 0.5, 1.0 / 3.0])))
        lat = np.concatenate([np.zeros(lon.size)] + [np.full(lon.size, r) for r in rings])
        lon = np.tile(lon, rings.size + 1)
        got = G.ang2pix_nest(nside, lon, lat)
        exp = hp.ang2pix(nside, lon, lat, nest=True, lonlat=True)
        assert np.array_equal(got, exp), nside


_TABLE_POINTS = [
    (0.0, 0.0), (45.0, 0.0), (90.0, 30.0), (-30.0, -20.0), (179.9, 41.0), (-179.9, -41.0),
    (200.0, 41.8103149), (10.0, -41.9), (300.0, 60.0), (-60.0, -60.0), (123.4, 80.0),
    (-123.4, -80.0), (33.3, 82.0), (210.0, -85.0), (5.0, 89.5), (275.0, -89.9), (0.0, 90.0),
    (0.0, -90.0), (90.0, 70.0), (180.0, -70.0), (270.0, 50.0), (720.5, 10.0), (-359.5, -10.0),
    (-85.0, -52.0),
]
_TABLE_PIX = {
    4: [76, 90, 95, 189, 111, 96, 42, 138, 62, 178, 31, 160, 15, 160, 15, 176, 15, 128, 30, 162,
        58, 76, 67, 186],
    1024: [4980736, 5941930, 6253226, 12412077, 7339924, 6291563, 2774693, 9082273, 4069503,
           11721536, 2071996, 10510915, 1035179, 10495120, 1048507, 11534344, 1048575, 8388608,
           2013946, 10652170, 3862206, 5008111, 4418080, 12190811],
}


def test_ang2pix_nest_table():
    lon = np.array([p[0] for p in _TABLE_POINTS])
    lat = np.array([p[1] for p in _TABLE_POINTS])
    for nside, exp in _TABLE_PIX.items():
        assert G.ang2pix_nest(nside, lon, lat).tolist() == exp, nside


def test_pix2ang_roundtrip():
    try:
        import healpy as hp
    except ImportError:
        hp = None
    for nside in (1, 2, 16):
        pix = np.arange(12 * nside * nside, dtype=np.int64)
        lon, lat = G.pix2ang_nest(nside, pix)
        assert lon.dtype == np.float64 and lat.dtype == np.float64
        assert lon.min() >= 0.0 and lon.max() < 360.0
        assert np.array_equal(G.ang2pix_nest(nside, lon, lat), pix)
        if hp is not None:
            hlon, hlat = hp.pix2ang(nside, pix, nest=True, lonlat=True)
            np.testing.assert_allclose(lon, hlon, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(lat, hlat, rtol=0.0, atol=1e-12)


def test_kernels_python_fallback_agrees():
    lon, lat = _healpy_points(seed=3, n=3000)
    lon = np.concatenate([lon, _arr(np.nan, 10.0, np.inf)])
    lat = np.concatenate([lat, _arr(10.0, np.nan, 0.0)])
    for nside in (1, 4, 1024):
        a = G.ang2pix_nest(nside, lon, lat)
        b = _py(G.ang2pix_nest)(nside, lon, lat)
        assert np.array_equal(a, b), nside
        assert a[-3:].tolist() == [-1, -1, -1]           # non-finite position: no pixel
        pix = np.unique(np.concatenate([a[a >= 0], [0, 12 * nside * nside - 1]]))
        l1, b1 = G.pix2ang_nest(nside, pix)
        l2, b2 = _py(G.pix2ang_nest)(nside, pix)
        assert np.array_equal(l1, l2) and np.array_equal(b1, b2), nside
    x = np.array([-540.0, -180.0, -179.5, 0.0, 179.5, 180.0, 190.0, 540.0])
    w = G.wrap180(x)
    assert w.tolist() == [180.0, 180.0, -179.5, 0.0, 179.5, 180.0, -170.0, 180.0]
    assert np.array_equal(w, _py(G.wrap180)(x))
    assert G.wrap180(190.0) == -170.0


def test_wrap180_neighbours_of_the_half_turn():
    """Every finite input lands in (-180, 180]: both float neighbours of -180 and
    +180 and the exact half-turn, in the compiled and the Python path, scalar and
    array; -180 + 1 ulp keeps its sign (the old ceil formula gave +180 + 1 ulp)."""
    below_m, above_m = np.nextafter(-180.0, -np.inf), np.nextafter(-180.0, 0.0)
    below_p, above_p = np.nextafter(180.0, 0.0), np.nextafter(180.0, np.inf)
    x = np.array([below_m, -180.0, above_m, below_p, 180.0, above_p,
                  -540.0, 540.0, -900.0, 359.75, -0.0])
    want = [below_m + 360.0, 180.0, above_m, below_p, 180.0, above_p - 360.0,
            180.0, 180.0, 180.0, -0.25, 0.0]
    assert above_m == -179.99999999999997 and above_p - 360.0 == -179.99999999999997
    for fn in (G.wrap180, _py(G.wrap180)):
        w = fn(x)
        assert w.tolist() == want
        assert [float(fn(float(v))) for v in x] == want
        assert np.all((w > -180.0) & (w <= 180.0))
    rng = np.random.default_rng(7)
    y = np.concatenate([rng.uniform(-1e4, 1e4, 20000),
                        180.0 * rng.integers(-40, 41, 2000) + rng.normal(0.0, 1e-12, 2000)])
    w = G.wrap180(y)
    assert np.all((w > -180.0) & (w <= 180.0))
    assert np.array_equal(w, _py(G.wrap180)(y))
    assert np.all(np.abs(np.fmod(y - w, 360.0)) < 1e-9)


def test_healpix_box_keeps_centres():
    nside = 16
    g = G.build_grid(GridSpec("hp", "healpix", nside=nside, box=(-85.0, 1.0, -70.0, -30.0)))
    allpix = np.arange(12 * nside * nside, dtype=np.int64)
    lonc, latc = G.pix2ang_nest(nside, allpix)
    keep = (np.mod(lonc - (-85.0), 360.0) < 86.0) & (latc >= -70.0) & (latc < -30.0)
    assert g.pixel.dtype == np.int64
    assert np.array_equal(g.pixel, allpix[keep])
    assert g.n_cells == keep.sum() > 0
    assert np.array_equal(g.coords()["pixel"], g.pixel)
    lon_c, lat_c = g.centres()
    assert np.array_equal(lon_c, lonc[keep]) and np.array_equal(lat_c, latc[keep])
    cells = g.cell_of(lonc[keep], latc[keep])
    assert cells.dtype == np.int32
    assert np.array_equal(cells, np.arange(g.n_cells))
    # a point inside the box whose pixel centre is outside the box -> -1
    rng = np.random.default_rng(5)
    lon = rng.uniform(-85.0, 1.0, 20000)
    lat = rng.uniform(-70.0, -30.0, 20000)
    pix = G.ang2pix_nest(nside, lon, lat)
    out = ~np.isin(pix, g.pixel)
    assert out.any()
    assert (g.cell_of(lon[out], lat[out]) == -1).all()
    inside = g.cell_of(lon[~out], lat[~out])
    assert np.array_equal(g.pixel[inside], pix[~out])
    # without a box the cell is the pixel id
    g2 = G.build_grid(GridSpec("h2", "healpix", nside=4))
    assert g2.n_cells == 192
    assert np.array_equal(g2.pixel, np.arange(192))
    assert np.array_equal(g2.cell_of(lon, lat), G.ang2pix_nest(4, lon, lat))


def test_healpix_grid_refusals():
    with pytest.raises(ValueError, match="no pixel centre"):
        G.build_grid(GridSpec("hp", "healpix", nside=1, box=(10.0, 10.5, 10.0, 10.5)))
    with pytest.raises(ValueError, match="int32"):
        G.build_grid(GridSpec("hp", "healpix", nside=2 ** 14))


# ---------------------------------------------------------------------------
# Depth bins
# ---------------------------------------------------------------------------

def test_depth_bins_half_open():
    d = G.DepthBins("layers", (0.0, 100.0, 350.0))
    assert d.n == 2 and d.name == "layers"
    idx = d.index(_arr(0.0, 100.0, 99.999, 350.0, -1.0, np.nan))
    assert idx.dtype == np.int32
    assert idx.tolist() == [0, 1, 0, -1, -1, -1]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def _labels_file(path, data, lon, lat, dims=("layer", "lat", "lon")):
    xr.Dataset({"lab": (dims, data)}, coords={"lon": lon, "lat": lat}).to_netcdf(path)


def test_labels_file_layers(tmp_path):
    g = _ll((0.0, 2.0, 0.5), (10.0, 11.0, 0.5))
    lon, lat = _arr(0.25, 0.75, 1.25, 1.75), _arr(10.25, 10.75)
    data = np.array([[[0, 1, 2, 3], [4, 5, -1, 0]],
                     [[1, 1, 1, 1], [0, 0, 0, 0]]], dtype=np.int16)
    p = tmp_path / "lab.nc"
    _labels_file(p, data, lon, lat)
    spec = LabelsSpec("strips", "g", file=str(p), var="lab")
    assert G.labels_shape(spec, g) == (2, 8)
    L = G.load_labels(spec, g)
    assert (L.name, L.grid, L.n_layers, L.n_labels, L.names) == ("strips", "g", 2, 6, None)
    assert L.data.dtype == np.int32 and L.data.shape == (2, 8)
    assert np.array_equal(L.data, data.reshape(2, 8))
    at = L.at(np.array([0, 5, -1, 6], dtype=np.int32))
    assert at.dtype == np.int32 and at.shape == (2, 4)
    assert at[:, 2].tolist() == [-1, -1]
    assert at[0].tolist() == [0, 5, -1, -1]
    assert at[1].tolist() == [1, 0, -1, 0]
    # a (lat, lon) file: one layer
    p1 = tmp_path / "lab1.nc"
    _labels_file(p1, data[0], lon, lat, dims=("lat", "lon"))
    s1 = LabelsSpec("one", "g", file=str(p1), var="lab")
    assert G.labels_shape(s1, g) == (1, 8)
    assert G.load_labels(s1, g).at(np.array([1, -1])).tolist() == [[1, -1]]
    # coordinates off the grid
    p2 = tmp_path / "off.nc"
    _labels_file(p2, data, lon + 0.1, lat)
    with pytest.raises(ValueError, match=r"\(4,\).*0\.35.*0\.25"):
        G.load_labels(LabelsSpec("off", "g", file=str(p2), var="lab"), g)
    # a float variable
    p3 = tmp_path / "float.nc"
    _labels_file(p3, data.astype(np.float32), lon, lat)
    with pytest.raises(ValueError, match="integer"):
        G.load_labels(LabelsSpec("flt", "g", file=str(p3), var="lab"), g)
    # a value below -1
    bad = data.copy()
    bad[1, 0, 0] = -2
    p4 = tmp_path / "neg.nc"
    _labels_file(p4, bad, lon, lat)
    with pytest.raises(ValueError, match="-2"):
        G.load_labels(LabelsSpec("neg", "g", file=str(p4), var="lab"), g)
    # wrong dims
    p5 = tmp_path / "dims.nc"
    xr.Dataset({"lab": (("y", "x"), data[0])}).to_netcdf(p5)
    with pytest.raises(ValueError, match="dims"):
        G.labels_shape(LabelsSpec("dims", "g", file=str(p5), var="lab"), g)


def test_labels_file_on_healpix(tmp_path):
    nside = 2
    npix = 12 * nside * nside
    data = np.stack([np.arange(npix) % 5, np.arange(npix) % 3]).astype(np.int32)
    p = tmp_path / "hl.nc"
    xr.Dataset({"lab": (("layer", "cell"), data)}).to_netcdf(p)
    gb = G.build_grid(GridSpec("hb", "healpix", nside=nside, box=(-90.0, 90.0, -60.0, 60.0)))
    spec = LabelsSpec("hl", "hb", file=str(p), var="lab")
    assert G.labels_shape(spec, gb) == (2, gb.n_cells)
    L = G.load_labels(spec, gb)
    assert np.array_equal(L.data, data[:, gb.pixel])
    assert L.n_labels == 5
    gn = G.build_grid(GridSpec("hn", "healpix", nside=nside))
    assert np.array_equal(G.load_labels(LabelsSpec("hl", "hn", file=str(p), var="lab"), gn).data, data)
    p2 = tmp_path / "short.nc"
    xr.Dataset({"lab": (("cell",), np.zeros(npix - 1, np.int32))}).to_netcdf(p2)
    with pytest.raises(ValueError, match=str(npix)):
        G.labels_shape(LabelsSpec("s", "hn", file=str(p2), var="lab"), gn)


def test_healpix_labels_file_pixel_ids_must_be_nest(tmp_path):
    nside = 2
    npix = 12 * nside * nside
    gn = G.build_grid(GridSpec("hn", "healpix", nside=nside))
    nest = np.arange(npix, dtype=np.int64)
    lab = (nest % 7).astype(np.int32)
    # explicit pixel ids 0 .. 12 nside**2 - 1 in ascending NEST order: accepted
    p = tmp_path / "nest.nc"
    xr.Dataset({"lab": (("cell",), lab)}, coords={"cell": nest}).to_netcdf(p)
    assert np.array_equal(G.load_labels(LabelsSpec("n", "hn", file=str(p), var="lab"), gn).data[0], lab)
    # the same labels in RING order (rings north to south, each from longitude 0
    # eastward), with each position's NEST id as the cell coordinate: refused
    lon_c, lat_c = G.pix2ang_nest(nside, nest)
    ring_to_nest = np.lexsort((lon_c, -lat_c))
    assert not np.array_equal(ring_to_nest, nest)
    p2 = tmp_path / "ring.nc"
    xr.Dataset({"lab": (("cell",), lab[ring_to_nest])},
               coords={"cell": ring_to_nest}).to_netcdf(p2)
    spec = LabelsSpec("r", "hn", file=str(p2), var="lab")
    with pytest.raises(ValueError, match=r"\(48,\).*NEST.*RING"):
        G.load_labels(spec, gn)
    # with a box the ids are checked before the subset
    gb = G.build_grid(GridSpec("hb", "healpix", nside=nside, box=(-90.0, 90.0, -60.0, 60.0)))
    with pytest.raises(ValueError, match="NEST"):
        G.load_labels(LabelsSpec("r", "hb", file=str(p2), var="lab"), gb)


def test_label_layer_required_for_layered_labels():
    assert G.label_layer(1, None, "x.layer") == 0
    assert G.label_layer(3, 2, "x.layer") == 2
    with pytest.raises(ValueError, match=r"x\.layer.*3 layers"):
        G.label_layer(3, None, "x.layer")
    with pytest.raises(ValueError, match=r"x\.layer"):
        G.label_layer(2, 2, "x.layer")


def test_boxes_rasterised_by_centre():
    g = _ll((0.0, 4.0, 1.0), (0.0, 1.0, 1.0))           # centres 0.5 .. 3.5
    spec = LabelsSpec("b", "g", boxes=(("first", (1.5, 3.5, 0.0, 2.0)),
                                       ("second", (0.5, 2.5, 0.0, 2.0))))
    assert G.labels_shape(spec, g) == (1, 4)
    L = G.load_labels(spec, g)
    # 0.5: second only; 1.5: west edge of first (inside, first wins over second);
    # 2.5: first; 3.5: east edge of first -> outside, not in second
    assert L.data.tolist() == [[1, 0, 0, -1]]
    assert L.names == ["first", "second"] and L.n_labels == 2 and L.n_layers == 1
    # the same rule on points: west / south edge inside, east / north edge outside
    box = [(1.5, 3.5, 0.0, 2.0)]
    assert G.boxes_label(_arr(1.5, 3.5, 2.0, 2.0), _arr(1.0, 1.0, 0.0, 2.0), box).tolist() == [0, -1, 0, -1]


def test_full_turn_box_covers_every_longitude():
    # (lon - 10) % 360 rounds up to 360 for the float just below 10; a box of
    # width exactly 360 still holds it.  Latitude stays half-open.
    full = [(10.0, 370.0, -10.0, 10.0)]
    lon = _arr(np.nextafter(10.0, -np.inf), 10.0, 370.0)
    assert G.boxes_label(lon, np.zeros(3), full).tolist() == [0, 0, 0]
    assert G.boxes_label(_arr(123.4, 123.4, np.nan), _arr(-10.0, 10.0, 0.0), full).tolist() == [0, -1, -1]


def _polygon_file(path, features):
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": name},
         "geometry": {"type": "Polygon", "coordinates": rings}} for name, rings in features]}
    path.write_text(json.dumps(fc))


def test_polygon_centre_on_edge(tmp_path):
    g = _ll((0.0, 4.0, 1.0), (0.0, 4.0, 1.0))           # centres 0.5 .. 3.5 both ways
    square = [[1.5, 0.5], [3.5, 0.5], [3.5, 3.5], [1.5, 3.5], [1.5, 0.5]]
    hole = [[2.2, 1.2], [2.8, 1.2], [2.8, 1.8], [2.2, 1.8], [2.2, 1.2]]
    everything = [[-1.0, -1.0], [5.0, -1.0], [5.0, 5.0], [-1.0, 5.0], [-1.0, -1.0]]
    p = tmp_path / "poly.geojson"
    _polygon_file(p, [("sq", [square, hole]), ("all", [everything])])
    spec = LabelsSpec("pg", "g", polygons=str(p))
    assert G.labels_shape(spec, g) == (1, 16)
    L = G.load_labels(spec, g)
    assert L.names == ["sq", "all"] and L.n_labels == 2
    # rows j (lat centre j + 0.5), columns i (lon centre i + 0.5): the west edge
    # (lon 1.5) and the south edge (lat 0.5) are inside, the east edge (lon 3.5)
    # and the north edge (lat 3.5) outside; the hole removes the cell (2.5, 1.5)
    assert L.data.reshape(4, 4).tolist() == [[1, 0, 0, 1],
                                             [1, 0, 1, 1],
                                             [1, 0, 0, 1],
                                             [1, 1, 1, 1]]
    # a polygon across the antimeridian, written with longitudes beyond 180 (the
    # unsplit form 170 -> -170 is refused: test_polygon_unsplit_antimeridian_refused)
    g2 = _ll((160.0, 200.0, 1.0), (0.0, 1.0, 1.0), name="g2")
    p2 = tmp_path / "am.geojson"
    _polygon_file(p2, [("am", [[[170.0, 0.0], [190.0, 0.0], [190.0, 10.0], [170.0, 10.0], [170.0, 0.0]]])])
    L2 = G.load_labels(LabelsSpec("am", "g2", polygons=str(p2)), g2)
    lab = L2.data[0]
    assert (lab[10:30] == 0).all() and (lab[:10] == -1).all() and (lab[30:] == -1).all()
    # not a polygon / no name -> refused
    p3 = tmp_path / "bad.geojson"
    p3.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [square]}}]}))
    with pytest.raises(ValueError, match="name"):
        G.load_labels(LabelsSpec("bad", "g", polygons=str(p3)), g)


#: A band 10 S .. 10 N, 160 W .. 160 E, its long edges cut into pieces of 80 degrees.
WIDE_BAND = [[-160.0, -10.0], [-80.0, -10.0], [0.0, -10.0], [80.0, -10.0], [160.0, -10.0],
             [160.0, 10.0], [80.0, 10.0], [0.0, 10.0], [-80.0, 10.0], [-160.0, 10.0],
             [-160.0, -10.0]]


def test_polygon_wider_than_180_does_not_fold(tmp_path):
    # every edge spans at most 160 degrees; the polygon spans 320 and is taken as
    # written, a planar polygon in (lon, lat)
    p = tmp_path / "band.geojson"
    _polygon_file(p, [("band", [WIDE_BAND])])
    g = _ll((4.0, 6.0, 2.0), (4.0, 6.0, 2.0))            # one cell, centre (5 E, 5 N)
    assert G.load_labels(LabelsSpec("b", "g", polygons=str(p)), g).data.tolist() == [[0]]
    # the whole band on a 10-degree grid: centres -175 .. 175, -15 .. 15
    gw = _ll((-180.0, 180.0, 10.0), (-20.0, 20.0, 10.0), name="gw")
    lab = G.load_labels(LabelsSpec("b", "gw", polygons=str(p)), gw).data[0].reshape(4, 36)
    lon_c = -175.0 + 10.0 * np.arange(36)
    inside_lon = np.abs(lon_c) < 160.0
    assert (lab[1:3][:, inside_lon] == 0).all() and (lab[1:3][:, ~inside_lon] == -1).all()
    assert (lab[0] == -1).all() and (lab[3] == -1).all()


def test_polygon_wider_than_180_counted_by_a_configured_run(tmp_path):
    import kelp.statistics.items  # noqa: F401  (registers the counts item type)
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    from tests import _stats_synth as synth

    p = tmp_path / "band.geojson"
    _polygon_file(p, [("band", [WIDE_BAND])])
    section = {"grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 2.0], "lat": [4.0, 6.0, 2.0]}}},
               "labels": {"band": {"grid": "g", "polygons": str(p)}},
               "items": [{"name": "c", "type": "counts", "labels": "band", "by": ["label"]}]}
    case = synth.case_2d(n_time=4)
    init = make_state(np.array([5.0]), np.array([5.0]))
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(section, case, tmp_path, n_particles=1, planned_steps=1,
                            numerics=numerics)
    synth.run(case, init, numerics, n_steps=1, stats=stats)
    d = {k: v.data for k, v in stats.item("c").commit().items()}
    assert d["count"].tolist() == [[1]] and d["outside"].tolist() == [0]


def test_polygon_full_turn_box_covers_every_longitude(tmp_path):
    # edges of exactly 360 degrees are taken literally: the box spans every longitude
    p = tmp_path / "south.geojson"
    _polygon_file(p, [("south", [[[-180.0, -90.0], [180.0, -90.0], [180.0, -60.0],
                                  [-180.0, -60.0], [-180.0, -90.0]]])])
    for name, lon in (("pm180", (-180.0, 180.0, 0.2)), ("p0to360", (0.0, 360.0, 0.2))):
        g = _ll(lon, (-90.0, -50.0, 1.0), name=name)
        lon_c, lat_c = g.centres()
        lab = G.load_labels(LabelsSpec("s", name, polygons=str(p)), g).data[0]
        assert ((lab == 0) == (lat_c < -60.0)).all() and ((lab == -1) == (lat_c > -60.0)).all()
    # the two outermost columns of the -180 .. 180 grid
    g = _ll((-180.0, 180.0, 0.2), (-90.0, -50.0, 1.0), name="pm180")
    lon_c, lat_c = g.centres()
    edge = np.isclose(np.abs(lon_c), 179.9) & (lat_c < -60.0)
    assert edge.sum() == 2 * 30
    assert (G.load_labels(LabelsSpec("s", "pm180", polygons=str(p)), g).data[0][edge] == 0).all()
    # HEALPix centres, longitudes in [0, 360)
    gh = G.build_grid(GridSpec("hp", "healpix", nside=8))
    lon_h, lat_h = gh.centres()
    lab = G.load_labels(LabelsSpec("s", "hp", polygons=str(p)), gh).data[0]
    assert np.array_equal(lab == 0, lat_h < -60.0) and (lat_h < -60.0).sum() > 0


def test_polygon_longitudes_beyond_180(tmp_path):
    # a centre is inside when the even-odd rule holds at lon, lon - 360 or lon + 360
    lon = _arr(-175.0, 160.0, 175.0, -165.0, 185.0)
    lat = np.full(5, 5.0)
    narrow = [np.array([[170.0, 0.0], [190.0, 0.0], [190.0, 10.0], [170.0, 10.0], [170.0, 0.0]])]
    assert G._polygons_label(lon, lat, [narrow]).tolist() == [0, -1, 0, -1, 0]
    # wider than 180, all beyond 180 in its east part (edges of 70 degrees)
    wide = [np.array([[90.0, 0.0], [160.0, 0.0], [230.0, 0.0], [300.0, 0.0],
                      [300.0, 10.0], [230.0, 10.0], [160.0, 10.0], [90.0, 10.0], [90.0, 0.0]])]
    lon = _arr(-175.0, -80.0, -50.0, 80.0, 100.0, 185.0)
    assert G._polygons_label(lon, np.full(6, 5.0), [wide]).tolist() == [0, 0, -1, -1, 0, 0]
    # an edge of exactly 180 degrees is taken literally
    half = [np.array([[0.0, 0.0], [180.0, 0.0], [180.0, 10.0], [0.0, 10.0], [0.0, 0.0]])]
    assert G._polygons_label(_arr(90.0, -90.0, 270.0), np.full(3, 5.0), [half]).tolist() == [0, -1, -1]
    # through the loader: the cell at -175 is labelled, the one at 160 is not
    p = tmp_path / "am.geojson"
    _polygon_file(p, [("am", [narrow[0].tolist()])])
    g = _ll((-180.0, 180.0, 5.0), (0.0, 10.0, 10.0))     # centres -177.5 .. 177.5
    lab = G.load_labels(LabelsSpec("am", "g", polygons=str(p)), g).data[0]
    lon_c, _ = g.centres()
    assert lab[np.isclose(lon_c, -177.5)].tolist() == [0] and lab[np.isclose(lon_c, 162.5)].tolist() == [-1]
    assert np.array_equal(lab == 0, (lon_c > 170.0) | (lon_c < -170.0))
    # the loader accepts the 180-degree edge (not refused) and keeps it literal
    _polygon_file(p, [("half", [half[0].tolist()])])
    lab = G.load_labels(LabelsSpec("half", "g", polygons=str(p)), g).data[0]
    assert np.array_equal(lab == 0, lon_c > 0.0)


def test_polygon_unsplit_antimeridian_refused(tmp_path):
    ok = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]
    am = [[170.0, 0.0], [-170.0, 0.0], [-170.0, 10.0], [170.0, 10.0], [170.0, 0.0]]
    p = tmp_path / "am.geojson"
    _polygon_file(p, [("fine", [ok]), ("pacific", [am])])
    g = _ll((160.0, 200.0, 1.0), (0.0, 1.0, 1.0))
    with pytest.raises(ValueError) as exc:
        G.load_labels(LabelsSpec("am", "g", polygons=str(p)), g)
    msg = str(exc.value)
    for part in (str(p), "'pacific'", "ring 0", "edge 0", "[170, 0]", "[-170, 0]", "340",
                 "split the polygon at the antimeridian", "RFC 7946", "170..190"):
        assert part in msg, (part, msg)
    # the edge in a hole is named with its ring; a 200-degree edge is refused too
    outer = [[100.0, -20.0], [260.0, -20.0], [260.0, 20.0], [100.0, 20.0], [100.0, -20.0]]
    hole = [[150.0, 0.0], [160.0, 0.0], [160.0, 5.0], [-40.0, 5.0], [150.0, 0.0]]
    _polygon_file(p, [("holed", [outer, hole])])
    with pytest.raises(ValueError, match=r"'holed'.*ring 1, edge 2 .*\[160, 5\].*\[-40, 5\].*200"):
        G.load_labels(LabelsSpec("am", "g", polygons=str(p)), g)


# ---------------------------------------------------------------------------
# Input hashes
# ---------------------------------------------------------------------------

def _chunk_files(root):
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f not in ("zarr.json", ".zarray", ".zattrs", ".zgroup", ".zmetadata"):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def test_input_sha256(tmp_path, monkeypatch):
    # a file: SHA-256 of its bytes; equal for a copy
    f = tmp_path / "a.bin"
    payload = bytes(range(256)) * 5000
    f.write_bytes(payload)
    shutil.copy(f, tmp_path / "b.bin")
    h = G.input_sha256(str(f))
    assert h == hashlib.sha256(payload).hexdigest()
    assert h == G.input_sha256(str(tmp_path / "b.bin"))
    # a Zarr directory
    z = tmp_path / "in.zarr"
    xr.Dataset({"lab": (("lat", "lon"), np.arange(12, dtype=np.int32).reshape(3, 4))},
               coords={"lon": _arr(0, 1, 2, 3), "lat": _arr(0, 1, 2)}).to_zarr(z, consolidated=False)
    z2 = tmp_path / "copy.zarr"
    shutil.copytree(z, z2)
    hz = G.input_sha256(str(z))
    assert hz == G.input_sha256(str(z2))
    assert hz != G.input_sha256(str(f))
    # independent of the order in which the directory is listed
    real_walk = os.walk

    def reversed_walk(top, *args, **kwargs):
        for root, dirs, files in reversed(list(real_walk(top, *args, **kwargs))):
            yield root, list(reversed(dirs)), list(reversed(files))

    monkeypatch.setattr(os, "walk", reversed_walk)
    assert G.input_sha256(str(z)) == hz
    monkeypatch.undo()
    # one byte of a chunk changes the hash
    chunk = _chunk_files(z2)[0]
    raw = bytearray(open(chunk, "rb").read())
    raw[-1] ^= 0xFF
    with open(chunk, "wb") as fh:
        fh.write(raw)
    assert G.input_sha256(str(z2)) != hz


# ---------------------------------------------------------------------------
# Rotated frames: geographic positions, particle by particle
# ---------------------------------------------------------------------------

#: A second frame without special angles.
_ANGLES_B = (138.0, 51.0, 25.0)
#: Degrees.  The kernel and ``unrotate_lonlat`` round differently (the matrix
#: product, a merged sin/cos call): measured 1.7e-12 at most further than 30 km
#: from a geographic pole.  1e-9 degrees is 0.1 mm.
_ROUNDOFF_DEG = 1e-9
#: Frame points whose geographic image is a pole and whose z component is one
#: float above 1 before the clip: (angles, lon, lat, latitude of the pole).
_CLIP_POINTS = [((138.0, 51.0, 25.0), 65.0, 39.00000000000001, 90.0),
                ((45.0, 143.0, 99.0), -9.0, -53.000000000000014, 90.0),
                ((-58.0, -82.0, 163.0), 107.0, 7.999999999999998, 90.0),
                ((-162.0, -103.0, 150.0), -60.0, 13.0, -90.0)]


def _frame_lattice():
    lon, lat = np.meshgrid(np.linspace(-179.0, 179.0, 64), np.linspace(-89.0, 89.0, 64))
    return lon.ravel().copy(), lat.ravel().copy()


def _close_to(got, want):
    """Degrees: latitudes within the bound, longitudes within it on the ground."""
    np.testing.assert_allclose(got[1], want[1], rtol=0.0, atol=_ROUNDOFF_DEG)
    on_ground = np.abs(G.wrap180(got[0] - want[0])) * np.cos(np.deg2rad(want[1]))
    assert on_ground.max() <= _ROUNDOFF_DEG, on_ground.max()


@pytest.mark.parametrize("angles", [FESOM2_ANGLES, _ANGLES_B])
def test_geographic_positions_against_unrotate_lonlat(angles):
    R = euler_matrix(*angles)
    lon, lat = _frame_lattice()
    # the frame poles, the half turn, zero, a longitude beyond one turn
    lon = np.concatenate([lon, _arr(-180.0, 0.0, 180.0, 359.5, -180.0, 0.0, 180.0, 0.0, 180.0,
                                    -180.0, 540.0)])
    lat = np.concatenate([lat, _arr(90.0, 90.0, 90.0, 90.0, -90.0, -90.0, -90.0, 0.0, 0.0,
                                    45.0, -45.0)])
    want = unrotate_lonlat(lon, lat, R)
    assert np.abs(want[1]).max() < 89.9           # every point further than 11 km from a pole
    got = G.geographic_positions(lon, lat, R)
    assert got[0].dtype == got[1].dtype == np.float64
    assert got[0].shape == got[1].shape == lon.shape
    assert ((got[0] >= -180.0) & (got[0] < 180.0)).all()
    _close_to(got, want)


def test_geographic_positions_is_per_particle():
    """A particle gets the same bits alone, in any batch and at any thread count."""
    numba = pytest.importorskip("numba")
    R = euler_matrix(*FESOM2_ANGLES)
    lon, lat = _frame_lattice()
    whole = G.geographic_positions(lon, lat, R)
    one = [G.geographic_positions(lon[i:i + 1], lat[i:i + 1], R) for i in range(lon.size)]
    assert_bitwise(np.concatenate([o[0] for o in one]), whole[0], "lon, one by one")
    assert_bitwise(np.concatenate([o[1] for o in one]), whole[1], "lat, one by one")
    cut = lon.size // 2 + 1
    first = G.geographic_positions(lon[:cut], lat[:cut], R)
    second = G.geographic_positions(lon[cut:], lat[cut:], R)
    assert_bitwise(np.concatenate([first[0], second[0]]), whole[0], "lon, two shards")
    assert_bitwise(np.concatenate([first[1], second[1]]), whole[1], "lat, two shards")
    before = numba.get_num_threads()
    try:
        for threads in (1, min(8, numba.config.NUMBA_NUM_THREADS)):
            numba.set_num_threads(threads)
            got = G.geographic_positions(lon, lat, R)
            assert_bitwise(got[0], whole[0], f"lon, {threads} threads")
            assert_bitwise(got[1], whole[1], f"lat, {threads} threads")
    finally:
        numba.set_num_threads(before)
    _close_to(_py(G._unrotate_kernel)(lon, lat, R), whole)       # the Python path


def test_geographic_positions_at_a_pole_and_non_finite():
    for angles, lo, la, pole in _CLIP_POINTS:
        R = euler_matrix(*angles)
        for fn in (G.geographic_positions, _py(G._unrotate_kernel)):
            with np.errstate(invalid="ignore"):
                lon, lat = fn(_arr(lo), _arr(la), R)
            assert np.isfinite(lon[0]) and abs(lat[0] - pole) <= 1e-5, (angles, lon[0], lat[0])
    R = euler_matrix(*FESOM2_ANGLES)
    lon, lat = _arr(np.nan, 10.0, 20.0, np.inf), _arr(10.0, np.nan, 30.0, 5.0)
    with np.errstate(invalid="ignore"):
        got = G.geographic_positions(lon, lat, R)
        want = unrotate_lonlat(lon, lat, R)
    for a, b in zip(got, want):
        assert np.isnan(a).tolist() == np.isnan(b).tolist() == [True, True, False, True]
    empty = G.geographic_positions(np.empty(0), np.empty(0), R)
    assert empty[0].shape == empty[1].shape == (0,) and empty[0].dtype == np.float64


def test_geographic_positions_kernel_is_declared_parallel():
    """The declaration, not a timing: the particle loop is a ``prange`` of a
    ``parallel=True`` kernel (skipped where the kernel runs as Python)."""
    k = G._unrotate_kernel
    if not hasattr(k, "py_func"):
        pytest.skip("the kernel runs as Python here")
    assert k.targetoptions.get("parallel") is True
    assert "in prange(" in inspect.getsource(k.py_func)
