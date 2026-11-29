"""w from continuity on HEALPix NEST pixels: geometry, divergence, filter, fill.

The finite-volume geometry of the pixels (spherical quadrilaterals through the
four HEALPix corners), the layer divergence with the linear edge
reconstruction, the conservative masked filter, the coastal ring-1 fill, and
the top-down integration of one record (``reconstruct_w_record``).  Analytic
fields on the unit sphere (``C`` = unit centre vector):

- potential flow ``V = U0 (g - C (C.g))``, ``g = (y, x, 0)``: divergence
  ``-6 U0 x y / R``;
- solenoidal flow ``V = U0 C x (G - C (C.G))``, ``G = (z, 2y, x)``:
  divergence 0.

Errors are quoted in units of ``6 U0 / R``.  Synthetic data only.
"""
from functools import lru_cache

import numpy as np
import pytest

healpy = pytest.importorskip("healpy")

from kelp.w_reconstruct_healpix import (
    FILL_MAX_PASS,
    FILTER_ALPHA,
    R_EARTH,
    build_geometry,
    coast_ring,
    fill_from_neighbours,
    filter_passes,
    layer_divergence,
    pixel_km,
    reconstruct_w_record,
    smooth_masked,
)
import kelp.w_reconstruct_healpix as whr

U0 = 0.1  # m/s
SCALE = 6.0 * U0 / R_EARTH


@lru_cache(maxsize=None)
def _geom(nside):
    return build_geometry(nside)


@lru_cache(maxsize=None)
def _lonlat(nside):
    lon, lat = healpy.pix2ang(nside, np.arange(12 * nside * nside),
                              nest=True, lonlat=True)
    return np.where(lon > 180.0, lon - 360.0, lon), lat


def _fields(g, kind):
    """(u, v, analytic divergence) of an analytic flow at the pixel centres."""
    x, y, z = g.C[:, 0], g.C[:, 1], g.C[:, 2]
    if kind == "potential":
        gx, gy, gz = y, x, 0.0 * x
        rg = x * gx + y * gy + z * gz
        V = np.stack([gx - x * rg, gy - y * rg, gz - z * rg], 1) * U0
        div = -6.0 * U0 * x * y / R_EARTH
    else:
        gx, gy, gz = z, 2.0 * y, x
        rg = x * gx + y * gy + z * gz
        G = np.stack([gx - x * rg, gy - y * rg, gz - z * rg], 1)
        V = np.cross(g.C, G) * U0
        div = 0.0 * x
    return (V * g.EE).sum(1), (V * g.EN).sum(1), div


# ---------------------------------------------------------------------------
# Task 1: geometry, divergence, filter, ring and fill
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nside", [8, 16])
def test_geometry_tiles_the_sphere(nside):
    g = _geom(nside)
    npix = 12 * nside * nside
    assert g.nside == nside and g.npix == npix
    assert (g.nb >= 0).all()
    me = np.arange(npix)[:, None]
    back = np.all([(g.nb[g.nb[:, e]] == me).any(1) for e in range(4)], 0)
    assert back.all()
    assert abs(g.area.sum() - 4 * np.pi) / (4 * np.pi) < 1e-12
    # the 8-neighbour table is healpy's, -1 = missing
    ref = np.asarray(healpy.get_all_neighbours(nside, np.arange(npix),
                                               nest=True)).T
    assert np.array_equal(g.nb8, ref)
    assert g.nb.dtype == np.int32 and g.nb8.dtype == np.int32
    assert np.allclose(np.linalg.norm(g.C, axis=1), 1.0, atol=1e-14)


def test_divergence_potential_flow_converges():
    maxerr, rmserr = [], []
    for nside in (16, 32, 64):
        g = _geom(nside)
        u, v, div = _fields(g, "potential")
        d = layer_divergence(u, v, g)
        assert d.shape == (g.npix,) and d.dtype == np.float64
        maxerr.append(np.abs(d - div).max() / SCALE)
        rmserr.append(np.sqrt(np.mean((d - div) ** 2)) / SCALE)
    maxerr, rmserr = np.array(maxerr), np.array(rmserr)
    assert (maxerr <= [7.2e-3, 4.1e-3, 2.2e-3]).all(), maxerr
    assert (rmserr <= [1.5e-3, 5.5e-4, 2.0e-4]).all(), rmserr
    assert np.log2(maxerr[1] / maxerr[2]) > 0.8


def test_divergence_free_flow():
    g = _geom(64)
    u, v, _ = _fields(g, "solenoidal")
    d = layer_divergence(u, v, g)
    assert np.sqrt(np.mean(d ** 2)) / SCALE <= 3.5e-4
    assert np.abs(d).max() / SCALE <= 4.5e-3


@pytest.mark.parametrize("nside", [16, 32])
def test_masked_divergence_is_exactly_conservative(nside):
    g = _geom(nside)
    u, v, _ = _fields(g, "potential")
    land = np.random.default_rng(1).random(g.npix) < 0.3
    u[land] = np.nan
    v[land] = np.nan
    d = layer_divergence(u, v, g)
    assert (d[land] == 0.0).all()
    assert abs((d * g.area).sum()) / (np.abs(d) * g.area).sum() < 1e-12
    # float32 input gives the float64 result of its float64 copy; out/work reused
    out = np.full(g.npix, 7.0)
    work = np.empty((g.npix, 4, 3))
    d32 = layer_divergence(u.astype(np.float32), v.astype(np.float32), g,
                           out=out, work=work)
    assert d32 is out
    ref = layer_divergence(u.astype(np.float32).astype(np.float64),
                           v.astype(np.float32).astype(np.float64), g)
    assert np.array_equal(d32, ref)


def test_filter_passes():
    assert filter_passes(2.0) == (10, 2.0)
    assert filter_passes(1.0)[0] == 2
    with pytest.raises(ValueError, match="minimum"):
        filter_passes(0.3)
    # the n = 0 message names the threshold sqrt(alpha) and one pass sqrt(2 alpha)
    with pytest.raises(ValueError, match=r"0\.447.*0\.632"):
        filter_passes(np.sqrt(FILTER_ALPHA))
    for km in (12.7, 13.0):  # the ICON width at nside 1024
        assert filter_passes(km / pixel_km(1024))[0] == 10
    assert 2.0 * pixel_km(1024) == pytest.approx(12.73, abs=0.01)
    assert pixel_km(16) == pytest.approx(407.48, abs=0.01)
    for bad in (True, False, np.bool_(True), np.nan, np.inf, -np.inf, 0.0,
                -1.0):
        with pytest.raises(ValueError):
            filter_passes(bad)
    for alpha in (0.0, -0.2):
        with pytest.raises(ValueError, match="alpha"):
            filter_passes(2.0, alpha)
    n, s = filter_passes(4.0, 0.25)
    assert n == 32 and s == pytest.approx(4.0)


def test_filter_conserves_and_respects_the_mask():
    nside = 32
    g = _geom(nside)
    lon, lat = _lonlat(nside)
    rng = np.random.default_rng(1)
    mask = np.sin(np.deg2rad(lon) * 3) + np.cos(np.deg2rad(lat) * 4) > -0.3
    x = np.where(mask, rng.normal(size=g.npix), np.nan)
    tot, ref = np.nansum(x), np.nansum(np.abs(x))
    variances = []
    for s in (1, 2, 4, 8):
        sm = smooth_masked(x, mask, g, filter_passes(s)[0])
        assert sm.dtype == np.float64
        assert abs(np.nansum(sm) - tot) < 1e-9 * ref
        assert np.isnan(sm[~mask]).all() and np.isfinite(sm[mask]).all()
        variances.append(np.nanvar(sm))
    assert all(a > b for a, b in zip(variances, variances[1:]))
    c = smooth_masked(np.where(mask, 3.0, np.nan), mask, g, filter_passes(8)[0])
    assert np.nanmax(np.abs(c[mask] - 3.0)) < 1e-12
    # two basins split by a dry band around the globe: nothing crosses it
    band = np.abs(lat) > 10
    y = np.where(band, np.where(lat > 10, 1.0, 0.0), np.nan)
    s8 = smooth_masked(y, band, g, 160)
    assert (s8[lat < -10] == 0.0).all()
    assert np.abs(s8[lat > 10] - 1.0).max() < 1e-12
    # no passes: x on the mask, NaN outside; x must be finite on the mask
    s0 = smooth_masked(x, mask, g, 0)
    assert np.array_equal(s0, np.where(mask, x, np.nan), equal_nan=True)
    with pytest.raises(ValueError, match="finite"):
        smooth_masked(np.where(mask, np.nan, 0.0), mask, g, 2)
    with pytest.raises(ValueError):
        smooth_masked(x, mask, g, -1)


def test_filter_point_spread_width():
    # A point at 45 E, 10 N (the equatorial zone, where the pixels lie on a
    # locally square lattice): n passes spread it to sqrt(2 alpha n) px. In
    # the polar caps (|lat| > 41.8 deg) the spread is a few per cent wider
    # (up to ~13 % next to the zone boundary).
    nside = 32
    g = _geom(nside)
    p0 = healpy.ang2pix(nside, 45.0, 10.0, nest=True, lonlat=True)
    d = np.zeros(g.npix)
    d[p0] = 1.0
    allwet = np.ones(g.npix, bool)
    ang = np.arccos(np.clip(g.C @ g.C[p0], -1.0, 1.0))
    px = np.sqrt(4 * np.pi / g.npix)
    for s in (1, 2, 4):
        n, s_th = filter_passes(s)
        f = smooth_masked(d, allwet, g, n)
        r2 = ((ang / px) ** 2 * f).sum() / f.sum()  # pixels^2, two axes
        measured = np.sqrt(r2 / 2)
        assert abs(measured / s_th - 1) < 0.03, (s, measured, s_th)


def test_coast_ring_and_fill():
    nside = 16
    g = _geom(nside)
    lon, lat = _lonlat(nside)
    wet = ~((lat > 30) & (lon > 0) & (lon < 60))
    r1 = coast_ring(wet, g)
    assert r1.dtype == np.bool_
    for i in range(g.npix):
        rule = bool(wet[i]) and any(j >= 0 and not wet[j] for j in g.nb8[i])
        assert rule == bool(r1[i])
    r2 = np.array([bool(wet[i]) and not r1[i]
                   and any(j >= 0 and r1[j] for j in g.nb8[i])
                   for i in range(g.npix)])
    assert r1.any() and r2.any() and not (r1 & r2).any()
    w = np.where(wet, 1.0, np.nan)
    w[r1] = 100.0
    f = fill_from_neighbours(w, r1, g)
    assert (f[wet] == 1.0).all() and np.isnan(f[~wet]).all()
    w2 = np.where(wet, 1.0, np.nan)
    w2[r1 | r2] = 50.0
    f2 = fill_from_neighbours(w2, r1 | r2, g)
    assert (f2[wet] == 1.0).all()
    assert FILL_MAX_PASS == 4
    # a target without any source within max_pass keeps its own value
    f3 = fill_from_neighbours(w2, r1 | r2, g, max_pass=1)
    assert (f3[r1] == 50.0).all() and (f3[r2] == 1.0).all()
    assert (w2[r1 | r2] == 50.0).all()  # input untouched


def test_python_fallback_matches_jit():
    nside = 8
    g = _geom(nside)
    npix = g.npix
    lon, lat = _lonlat(nside)
    B = whr._corners(nside)
    cand = np.asarray(healpy.get_all_neighbours(nside, np.arange(npix),
                                                nest=True)).T.copy()
    tol2 = (1e-6 * np.sqrt(4 * np.pi / npix)) ** 2
    u, v, _ = _fields(g, "potential")
    land = (lat > 30) & (lon > 0) & (lon < 60)
    u[land] = np.nan
    v[land] = np.nan
    wet = ~land
    Ve = np.empty((npix, 4, 3))
    whr._edge_values(u, v, g.EE, g.EN, g.nb8, g.d8, g.dm, Ve)
    rng = np.random.default_rng(5)
    x = np.where(wet, rng.normal(size=npix), 0.0)
    ring = coast_ring(wet, g)
    wfill = np.where(wet & ~ring, rng.normal(size=npix), np.nan)
    src = ~ring & np.isfinite(wfill)

    def same(kernel, *args):
        a1 = [np.copy(a) if isinstance(a, np.ndarray) else a for a in args]
        a2 = [np.copy(a) if isinstance(a, np.ndarray) else a for a in args]
        r1 = kernel(*a1)
        r2 = getattr(kernel, "py_func", kernel)(*a2)
        assert r1 == r2
        for p, q in zip(a1, a2):
            if isinstance(p, np.ndarray):
                assert np.array_equal(p, q, equal_nan=True), kernel

    same(whr._match_edges, B, cand, tol2, np.full((npix, 4), -9, np.int64))
    same(whr._tri_excess, B[3, 0], B[3, 1], B[3, 2])
    same(whr._edge_geom, B, g.C, np.full((npix, 4, 3), -9.0),
         np.full(npix, -9.0))
    same(whr._offsets, B, g.C, g.EE, g.EN, g.nb8, np.zeros((npix, 8, 2)),
         np.zeros((npix, 4, 2)))
    same(whr._edge_values, u, v, g.EE, g.EN, g.nb8, g.d8, g.dm,
         np.full((npix, 4, 3), -9.0))
    same(whr._div_from_edges, Ve, g.nb, g.nL, g.area, R_EARTH,
         np.full(npix, -9.0))
    same(whr._smooth_pass, x, wet, g.nb, FILTER_ALPHA, np.full(npix, -9.0))
    same(whr._ring1, wet, g.nb8, np.zeros(npix, np.bool_))
    same(whr._fill_pass, wfill, ring, src, g.nb8, np.full(npix, -9.0),
         np.zeros(npix, np.bool_))


# ---------------------------------------------------------------------------
# Task 2: one record, top-down (reconstruct_w_record)
# ---------------------------------------------------------------------------

_Z12 = np.array([0.0, 10, 25, 50, 100, 200, 400, 700, 1100, 1600, 2300, 3000])


def _synth(nside=16, flat=False):
    """A record in the layout of the DestinE stores: potential flow times a
    depth profile, a variable bed (deepest wet layer ``kb``, 4..10 of 11
    layers) and land north of 60 N at every depth; u, v float32 as read,
    d(eta)/dt float64, NaN on land. ``flat``: every column wet to the last
    layer (the land kept)."""
    g = _geom(nside)
    lon, lat = _lonlat(nside)
    z = _Z12
    K = z.size
    lam, phi = np.deg2rad(lon), np.deg2rad(lat)
    u0, v0, _ = _fields(g, "potential")
    zc = 0.5 * (z[1:] + z[:-1])
    prof = np.cos(np.pi * zc / 3000.0)
    kb = (K - 2 - 3 * (1 + np.sin(3 * lam) * np.cos(2 * phi))).astype(int)
    kb = np.clip(kb, 1, K - 2)
    land = lat > 60
    if flat:
        kb[:] = K - 2
    u = np.full((K - 1, g.npix), np.nan, np.float32)
    v = np.full((K - 1, g.npix), np.nan, np.float32)
    for k in range(K - 1):
        wetk = (k <= kb) & ~land
        u[k] = np.where(wetk, prof[k] * u0, np.nan)
        v[k] = np.where(wetk, prof[k] * v0, np.nan)
    detadt = np.where(land, np.nan, 1e-7 * g.C[:, 0])
    kb = np.where(land, -1, kb)
    return g, z, u, v, detadt, kb, land


def test_column_integral_matches_analytic():
    g = _geom(64)
    z = np.array([0, 10, 30, 70, 150, 300, 600, 1000.0])
    zc = 0.5 * (z[1:] + z[:-1])
    gz = np.cos(np.pi * zc / 1000.0)
    u, v, div0 = _fields(g, "potential")
    w = reconstruct_w_record(gz[:, None] * u[None], gz[:, None] * v[None],
                             np.zeros(g.npix), z, g, n_passes=0,
                             coastal_fill=False, bed_zero=False)
    assert w.shape == (z.size, g.npix) and w.dtype == np.float32
    h = np.diff(z)
    w_a = np.zeros((z.size, g.npix))
    for k in range(1, z.size):  # positive up: dw/dD = div
        w_a[k] = w_a[k - 1] + div0 * gz[k - 1] * h[k - 1]
    assert np.isfinite(w).all()
    rel = np.nanmax(np.abs(w[:-1] - w_a[:-1])) / np.abs(w_a[:-1]).max()
    assert rel < 5e-3, rel


def test_positive_up_from_rising_surface():
    g = _geom(8)
    z = np.array([0.0, 10, 30, 70])
    zero = np.zeros((3, g.npix), np.float32)
    w = reconstruct_w_record(zero, zero, np.full(g.npix, 1e-6), z, g)
    assert (w[:3] == np.float32(1e-6)).all() and (w[3] == 0.0).all()


def test_bed_interface_and_below():
    g, z, u, v, detadt, kb, land = _synth()
    K, N = z.size, g.npix
    ocean = ~land
    cols = np.arange(N)
    w1 = reconstruct_w_record(u, v, detadt, z, g)
    w0 = reconstruct_w_record(u, v, detadt, z, g, bed_zero=False)
    # bed_zero True: 0 at the bed interface, NaN below it and on land
    assert (w1[kb[ocean] + 1, cols[ocean]] == 0.0).all()
    below = np.arange(K)[:, None] > (kb + 1)[None, :]
    assert np.isnan(w1[below & ocean[None, :]]).all()
    assert np.isnan(w1[:, land]).all() and np.isnan(w0[:, land]).all()
    assert np.isnan(w0[below & ocean[None, :]]).all()
    # bed_zero False: the top-down value at the bed interface
    h = np.diff(z)
    S = np.zeros(N)
    ref = np.full(N, np.nan)
    for k in range(K - 1):
        S += layer_divergence(u[k], v[k], g) * h[k]
        at = ocean & (kb == k)
        ref[at] = detadt[at] + S[at]
    got = w0[kb[ocean] + 1, cols[ocean]]
    np.testing.assert_allclose(got, ref[ocean], rtol=1e-6)
    assert (got != 0.0).any()
    # interfaces 0..kb are the same under both settings
    above = np.arange(K)[:, None] <= kb[None, :]
    assert np.array_equal(np.where(above, w0, 0.0), np.where(above, w1, 0.0),
                          equal_nan=True)
    assert np.isfinite(w1[above]).all()


def test_column_without_ssh_stays_empty():
    g, z, u, v, detadt, kb, land = _synth()
    ocean = ~land
    gap = ocean & (np.random.default_rng(7).random(g.npix) < 0.05)
    # and every wet pixel next to the land at the surface
    gap |= coast_ring(ocean, g)
    detadt = np.where(gap, np.nan, detadt)
    for n_passes in (0, 4):
        w = reconstruct_w_record(u, v, detadt, z, g, n_passes=n_passes)
        assert np.isnan(w[:, gap]).all()
        fin = np.isfinite(w)
        assert not (~fin[:-1] & fin[1:]).any()  # every column a finite prefix
        ok = ocean & ~gap
        assert (fin.sum(0)[ok] == kb[ok] + 2).all()


def test_filter_keeps_interface_sums():
    g, z, u, v, detadt, kb, land = _synth(flat=True)
    valid = ~land  # flat bed, no zos gap: the same wet pixels at every depth
    # break the east-west symmetry of the layout (with it every interface
    # sum is exactly 0 on both sides and the check would be empty): add the
    # tangential part of a constant vector to the flow, offset d(eta)/dt
    c = np.array([0.3, 0.2, 0.1]) * U0
    V = c[None, :] - g.C * (g.C @ c)[:, None]
    u = u + ((V * g.EE).sum(1)).astype(np.float32)
    v = v + ((V * g.EN).sum(1)).astype(np.float32)
    detadt = np.where(land, np.nan, 1e-7 * (g.C[:, 0] + 0.5))
    w0 = reconstruct_w_record(u, v, detadt, z, g, n_passes=0,
                              coastal_fill=False)
    wf = reconstruct_w_record(u, v, detadt, z, g, n_passes=10,
                              coastal_fill=False)
    assert not np.array_equal(w0, wf, equal_nan=True)
    for k in range(z.size - 1):  # equal-area pixels: plain sums
        a32, b32 = wf[k, valid], w0[k, valid]
        a, b = a32.astype(np.float64), b32.astype(np.float64)
        # the float64 sums agree to 1e-10; the float32 output adds at most
        # half a float32 spacing per value
        rounding = 0.5 * (np.spacing(np.abs(a32)).astype(np.float64).sum()
                          + np.spacing(np.abs(b32)).astype(np.float64).sum())
        assert abs(a.sum() - b.sum()) <= 1e-10 * np.abs(b).sum() + rounding, k
        assert abs(b.sum()) > 1e-3 * np.abs(b).sum()  # not a cancelling sum


def test_nothing_crosses_land():
    nside = 32
    g = _geom(nside)
    lon, lat = _lonlat(nside)
    z = np.array([0.0, 50, 150, 400, 1000])
    zc = 0.5 * (z[1:] + z[:-1])
    band = np.abs(lat) < 10
    north = lat >= 10
    south_wet = lat <= -10
    u0, v0, _ = _fields(g, "potential")
    prof = np.cos(np.pi * zc / 1000.0)
    u = np.where(band, np.nan, np.where(north, prof[:, None] * u0, 0.0))
    v = np.where(band, np.nan, np.where(north, prof[:, None] * v0, 0.0))
    detadt = np.where(band, np.nan, np.where(north, 1e-7 * g.C[:, 0], 0.0))
    w = reconstruct_w_record(u, v, detadt, z, g, n_passes=40,
                             coastal_fill=True)
    assert (w[:, south_wet] == 0.0).all()
    assert (np.abs(w[1:-1, north]) > 0).any()
    assert np.isnan(w[:, band]).all()


def test_coastal_fill_changes_only_ring_one():
    g, z, u, v, detadt, kb, land = _synth()
    K = z.size
    wa = reconstruct_w_record(u, v, detadt, z, g, coastal_fill=True)
    wb = reconstruct_w_record(u, v, detadt, z, g, coastal_fill=False)
    wet = np.isfinite(u) & np.isfinite(v)
    surf = wet[0] & np.isfinite(detadt)
    changed_any = False
    for k in range(K):
        same = (wa[k] == wb[k]) | (np.isnan(wa[k]) & np.isnan(wb[k]))
        changed = ~same
        if k <= K - 2:
            allowed = coast_ring(wet[max(k - 1, 0)], g) & wet[k] & surf
        else:
            allowed = np.zeros(g.npix, bool)
        assert not (changed & ~allowed).any(), k
        changed_any |= bool(changed.any())
    assert changed_any


def test_record_input_checks():
    g, z, u, v, detadt, kb, land = _synth()
    N = g.npix
    with pytest.raises(ValueError, match="0"):
        reconstruct_w_record(u, v, detadt, z + 5.0, g)
    bad = z.copy()
    bad[3] = bad[2]
    with pytest.raises(ValueError, match="increasing"):
        reconstruct_w_record(u, v, detadt, bad, g)
    with pytest.raises(ValueError, match="shape"):
        reconstruct_w_record(u[:-1], v[:-1], detadt, z, g)
    with pytest.raises(ValueError, match="shape"):
        reconstruct_w_record(u, v[:, :-1], detadt, z, g)
    with pytest.raises(ValueError, match="shape"):
        reconstruct_w_record(u, v, detadt[:-1], z, g)
    with pytest.raises(ValueError):
        reconstruct_w_record(u, v, detadt, z, g, n_passes=-1)
    assert reconstruct_w_record(u, v, detadt, z, g).shape == (z.size, N)
