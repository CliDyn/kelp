"""The compiled sum over the constituents at the positions of the particles."""
import numpy as np
import pytest

from kelp.core.rotation import euler_matrix, rotate_lonlat, rotate_vectors
from kelp.numerics.tides import harmonic_has_value, harmonic_vector_stage, nearest_with_value

NO_R = np.zeros((3, 3))
NONE = np.zeros((0, 0), dtype=np.int32)


def pack(z):
    """complex (lat, lon, nc) -> the float32 layout of the sampler."""
    out = np.empty(z.shape[:2] + (2 * z.shape[2],), dtype=np.float32)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


def grid(nlon=9, nlat=7, nc=3, seed=1, shift=0.0):
    rng = np.random.default_rng(seed)
    lon, lat = 10.0 + shift + 0.5 * np.arange(nlon), 40.0 + 0.5 * np.arange(nlat)
    z = rng.normal(size=(nlat, nlon, nc)) + 1j * rng.normal(size=(nlat, nlon, nc))
    return lon, lat, pack(z), z


def stage(east, north, f, lon, lat, sel=None, R=None, periodic=False, near=False):
    f = np.asarray(f, dtype=np.complex128)
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    sel = np.ones(lon.size, dtype=bool) if sel is None else np.asarray(sel)
    near = [nearest_with_value(g[2], g[0], g[1]) if near else NONE for g in (east, north)]
    return harmonic_vector_stage(east[2], east[0], east[1], periodic, north[2], north[0], north[1],
                                 periodic, f.real.copy(), f.imag.copy(), lon, lat, sel,
                                 NO_R if R is None else np.ascontiguousarray(R), R is not None, *near)


def by_hand(g, f, lon, lat):
    glon, glat, _z32, z = g
    i, j = int((lon - glon[0]) // 0.5), int((lat - glat[0]) // 0.5)
    x, y = (lon - glon[i]) / 0.5, (lat - glat[j]) / 0.5
    value = ((1 - y) * ((1 - x) * z[j, i] + x * z[j, i + 1])
             + y * ((1 - x) * z[j + 1, i] + x * z[j + 1, i + 1]))
    return float(np.sum((value * f).real))


def test_sum_and_bilinear_value_on_two_grids():
    east, north = grid(seed=1), grid(seed=2, shift=0.25)
    f = np.array([1.1 * np.exp(0.3j), 0.9 * np.exp(-2.0j), 1.0j])
    lon, lat = [11.13, 12.9, 13.51], [40.2, 41.77, 42.6]
    u, v, ok = stage(east, north, f, lon, lat)
    np.testing.assert_array_equal(ok, 1.0)
    np.testing.assert_allclose(u, [by_hand(east, f, a, b) for a, b in zip(lon, lat)], atol=1e-6)
    np.testing.assert_allclose(v, [by_hand(north, f, a, b) for a, b in zip(lon, lat)], atol=1e-6)


def test_phases_on_both_sides_of_zero():
    """350 and 10 degrees meet at 0, not at 180."""
    lon, lat = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    z = np.exp(-1j * np.radians([[350.0, 10.0], [350.0, 10.0]]))[..., None]
    g = (lon, lat, pack(z))
    u, _v, _ok = stage(g, g, [1.0], [0.5], [0.5])
    assert u[0] == pytest.approx(np.cos(np.radians(10.0)), abs=1e-6)


def test_corners_on_land_are_left_out():
    lon, lat = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    z = np.array([[1.0, 3.0], [np.nan, np.nan]], dtype=complex)[..., None]
    g = (lon, lat, pack(z))
    u, v, ok = stage(g, g, [1.0], [0.25, 0.25, 0.25], [0.0, 0.9, 1.0])
    np.testing.assert_allclose(u, [1.5, 1.5, 0.0], atol=1e-6)      # 0.75 * 1 + 0.25 * 3
    np.testing.assert_array_equal(ok, [1.0, 1.0, 0.0])             # on the line of the dry corners: none
    np.testing.assert_array_equal(v[2], 0.0)


def test_the_nearest_node_with_a_value():
    """At 60 N one degree of longitude is half as long as one of latitude: the nearest node is chosen by the distance,
    also over the seam of the circle of longitude.  Where a corner has a value nothing changes.
    Mutants: the nearest by the number of nodes -> red; the nearest in cells with a value too -> red."""
    lon, lat = np.arange(0.0, 360.0, 1.0), np.arange(55.0, 66.0, 1.0)
    z = np.full((lat.size, lon.size, 1), np.nan, dtype=complex)
    z[5, 13], z[8, 10], z[5, 358] = 1.0, 2.0, 3.0                # 60 N: 13 E, 358 E; 63 N: 10 E
    g = (lon, lat, pack(z))
    at = [10.0, 1.0, 13.5, 10.3], [60.0, 60.0, 60.0, 62.8]
    u, v, ok = stage(g, g, [1.0], *at, periodic=True, near=True)
    np.testing.assert_allclose(u, [1.0, 3.0, 1.0, 2.0], atol=1e-6)
    np.testing.assert_array_equal(ok, 1.0)
    np.testing.assert_array_equal(stage(g, g, [1.0], *at, periodic=True)[2], [0.0, 0.0, 1.0, 1.0])
    # beside the coast: the corners with a value alone, with and without
    g = (lat[:2], lat[:2], pack(np.array([[1.0, 3.0], [np.nan, np.nan]], dtype=complex)[..., None]))
    for near in (False, True):
        assert stage(g, g, [1.0], [55.25], [55.9], near=near)[0][0] == pytest.approx(1.5, abs=1e-6)


def test_one_component_on_land_gives_no_value():
    east = grid(nc=1)
    dry = (east[0], east[1], np.full_like(east[2], np.nan))
    u, v, ok = stage(east, dry, [1.0], [11.1], [41.1])
    assert (u[0], v[0], ok[0]) == (0.0, 0.0, 0.0)


def test_outside_and_not_selected():
    g = grid(nc=1)
    u, v, ok = stage(g, g, [1.0], [11.1, 30.0, 11.1], [41.1, 41.1, 80.0], sel=[False, True, True])
    np.testing.assert_array_equal(np.stack([u, v, ok]), 0.0)


def test_seam_of_a_periodic_grid():
    lon, lat = np.arange(0.0, 360.0, 90.0), np.array([-1.0, 1.0])
    z = np.broadcast_to(np.array([1.0, 2.0, 3.0, 5.0], dtype=complex)[None, :, None], (2, 4, 1))
    g = (lon, lat, pack(z))
    u, _v, ok = stage(g, g, [1.0], [315.0, -45.0], [0.0, 0.0], periodic=True)
    np.testing.assert_allclose(u, 3.0, atol=1e-6)
    np.testing.assert_array_equal(ok, 1.0)


def test_rotated_frame():
    """A position of the tracking frame is looked up at its geographic place, and the vector is
    turned into the tracking frame."""
    east, north = grid(seed=3), grid(seed=4)
    f = np.array([1.0, 0.5j, -1.0])
    R = euler_matrix(50.0, 15.0, -90.0)
    lon, lat = np.array([11.3, 13.1]), np.array([40.7, 42.2])
    u0, v0, _ = stage(east, north, f, lon, lat)
    lon_r, lat_r = rotate_lonlat(lon, lat, R)
    u, v, ok = stage(east, north, f, lon_r, lat_r, R=R)
    want = rotate_vectors(u0, v0, lon, lat, R)
    np.testing.assert_allclose(u, want[0], atol=1e-9)
    np.testing.assert_allclose(v, want[1], atol=1e-9)
    np.testing.assert_array_equal(ok, 1.0)


def test_has_value_is_the_verdict_of_the_sum():
    east, north = grid(seed=5, nc=2), grid(seed=6, nc=2, shift=0.25)
    rng = np.random.default_rng(7)
    for g in (east, north):
        g[2][rng.random(g[2].shape[:2]) < 0.6] = np.nan
    lon, lat = rng.uniform(9.5, 15.0, 400), rng.uniform(39.5, 43.5, 400)
    sel = rng.random(400) < 0.9
    ok = stage(east, north, [1.0, 1.0], lon, lat, sel=sel)[2]
    assert 0 < ok.sum() < sel.sum()
    np.testing.assert_array_equal(
        harmonic_has_value(east[2], east[0], east[1], False, north[2], north[0], north[1], False,
                           lon, lat, sel, NO_R, False), ok)
