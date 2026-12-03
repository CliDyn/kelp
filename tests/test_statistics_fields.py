"""Static gridded inputs of the in-run statistics: fields and references.

A field on a lon-lat grid is interpolated bilinearly between the four
surrounding cell CENTRES (periodic in longitude on a full turn, NaN outside the
hull of the centres, NaN at any NaN corner, NaN at a non-finite position); on a
HEALPix grid it takes the value of the pixel that holds the position.  A file's
coordinates must equal the grid's cell centres, and a file is never reordered.

A reference velocity is decoded once, layer by layer, to int32 with the
quantum and bound of ``u`` for the eastward and of ``v`` for the northward
component; the mask of NaN and fill values comes first and is stored as the
reserved value ``-2**31``.  The layer dim is present exactly when the
reference is bound to depth bins, with one layer per bin.

Synthetic files in ``tmp_path`` only.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.statistics import fields as F
from kelp.statistics.base import Statistic, register_item
from kelp.statistics.collection import resolve_inputs
from kelp.statistics.config import (FieldSpec, GridSpec, ItemSpec, ReferenceSpec,
                                    inputs_estimate, parse_statistics)
from kelp.statistics.fields import (REFERENCE_INVALID, bilinear, field_shape, load_field,
                                    load_reference, reference_shape)
from kelp.statistics.grids import DepthBins, ang2pix_nest, build_grid, input_sha256
from kelp.statistics.quantities import Quantity

#: The bounds of u and v at the default quantum and max.
Q_U = Quantity("u", "m s-1", 1e-3, 6.0, 6000)
Q_V = Quantity("v", "m s-1", 1e-3, 6.0, 6000)


def _grid(name, lon, lat):
    return build_grid(GridSpec(name, "lonlat", lon=tuple(lon), lat=tuple(lat)))


def _hp(name, nside, box=None):
    return build_grid(GridSpec(name, "healpix", nside=nside, box=box))


def _centres(grid):
    return grid.lon_centres(), grid.lat_centres()


def _write(path, variables, *, lon=None, lat=None, encoding=None):
    """A NetCDF file of ``variables`` (name -> (dims, data)) with 1-D ``lon`` /
    ``lat`` coordinates when given."""
    coords = {}
    if lon is not None:
        coords["lon"] = ("lon", np.asarray(lon, dtype=np.float64))
    if lat is not None:
        coords["lat"] = ("lat", np.asarray(lat, dtype=np.float64))
    xr.Dataset({k: v for k, v in variables.items()}, coords=coords).to_netcdf(
        path, encoding=encoding)
    return str(path)


def _field(tmp_path, grid, data, *, name="f", dims=("lat", "lon"), fname="field.nc",
           encoding=None, lon=None, lat=None):
    lon_c, lat_c = _centres(grid)
    path = _write(tmp_path / fname, {"zos": (dims, data)},
                  lon=lon_c if lon is None else lon, lat=lat_c if lat is None else lat,
                  encoding=None if encoding is None else {"zos": encoding})
    return FieldSpec(name, grid.name, path, "zos")


#: A regional grid: 40 x 40 cells of 0.5 degrees, centres -59.75 ... -40.25 E, -69.75 ... -50.25 N.
REGIONAL = ((-60.0, -40.0, 0.5), (-70.0, -50.0, 0.5))
#: A full turn of longitude at 0.5 degrees, centres -179.75 ... 179.75.
FULL_TURN = ((-180.0, 180.0, 0.5), (-70.0, -50.0, 0.5))


def _plane(grid):
    lon_c, lat_c = _centres(grid)
    LON, LAT = np.meshgrid(lon_c, lat_c)
    return 2.0 * LON + 3.0 * LAT


# ---------------------------------------------------------------------------
# The bilinear rule
# ---------------------------------------------------------------------------

def test_bilinear_reproduces_a_plane(tmp_path):
    g = _grid("ll", *REGIONAL)
    f = load_field(_field(tmp_path, g, _plane(g)), g)
    lon_c, lat_c = _centres(g)
    rng = np.random.default_rng(11)
    lon = rng.uniform(lon_c[0], lon_c[-1], 5000)
    lat = rng.uniform(lat_c[0], lat_c[-1], 5000)
    got = f.at(0, lon, lat)
    assert got.dtype == np.float64 and got.shape == (5000,)
    assert np.max(np.abs(got - (2.0 * lon + 3.0 * lat))) < 1e-12
    # on the grid's centres the value is the stored one, bit for bit
    LON, LAT = np.meshgrid(lon_c, lat_c)
    assert f.at(0, LON.ravel(), LAT.ravel()).tobytes() == _plane(g).ravel().tobytes()
    # a whole turn away (positions on a 2**-30 lattice, so the shift is exact): the same bits
    x = np.round(lon[:50] * 2.0 ** 30) / 2.0 ** 30
    assert f.at(0, x + 360.0, lat[:50]).tobytes() == f.at(0, x, lat[:50]).tobytes()
    assert f.at(0, x - 720.0, lat[:50]).tobytes() == f.at(0, x, lat[:50]).tobytes()


def test_bilinear_hull_and_nan(tmp_path):
    g = _grid("ll", *REGIONAL)
    lon_c, lat_c = _centres(g)
    c_first, c_last, c_mid, lat_last = lon_c[0], lon_c[-1], lon_c[20], lat_c[-1]
    f = load_field(_field(tmp_path, g, _plane(g)), g)
    assert np.isfinite(f.at(0, [c_last], [-60.0]))[0]                         # the last centre is inside
    assert np.isfinite(f.at(0, [c_first], [lat_c[0]]))[0]                     # and the first corner
    assert np.isnan(f.at(0, [c_last + 1e-9, c_first - 1e-9, c_mid], [-60.0, -60.0, lat_last + 1e-9])).all()
    assert np.isnan(f.at(0, [c_mid], [lat_c[0] - 1e-9]))[0]
    # between the last centre and the last edge: outside the hull of the centres
    assert np.isnan(f.at(0, [0.5 * (c_last + g.lon_edges[-1])], [-60.0]))[0]
    nan_data = _plane(g)
    nan_data[10, 10] = np.nan
    f_nan = load_field(_field(tmp_path, g, nan_data, fname="nan.nc"), g)
    assert np.isnan(f_nan.at(0, [lon_c[9]], [lat_c[10]]))[0]                  # a NaN corner with weight 0 still gives NaN
    assert np.isnan(f_nan.at(0, [lon_c[10]], [lat_c[9]]))[0]
    # four corners without the NaN one: a number
    assert np.isfinite(f_nan.at(0, [lon_c[8] + 0.1], [lat_c[10]]))[0]
    # the mask: NaN outside it, the same value inside
    m = np.array([True, False])
    out = f.at(0, [c_mid, c_mid], [-60.0, -60.0], m)
    assert out[0] == f.at(0, [c_mid], [-60.0])[0] and np.isnan(out[1])


def test_bilinear_is_periodic_on_a_full_turn_grid(tmp_path):
    g = _grid("gl", *FULL_TURN)
    lon_c, lat_c = _centres(g)
    LON, LAT = np.meshgrid(lon_c, lat_c)

    def exact(lon, lat):                     # periodic, and not symmetric about the seam
        return np.sin(np.deg2rad(lon)) + 0.01 * lat

    f = load_field(_field(tmp_path, g, exact(LON, LAT)), g)
    lat = np.array([-55.1, -60.3, -52.7, -69.0])
    # the same point on two branches (every shift below is exact in float64)
    a = f.at(0, np.array([179.9, 180.0, 179.75 + 2.0 ** -40, 540.0]), lat)
    b = f.at(0, np.array([179.9 - 360.0, -180.0, 179.75 + 2.0 ** -40 - 720.0, -540.0]), lat)
    assert np.isfinite(a).all()
    assert a.tobytes() == b.tobytes()                                         # one point, one value, any branch
    assert abs(f.at(0, [180.0 - 1e-9], lat[:1]) - f.at(0, [-180.0 + 1e-9], lat[:1]))[0] < 1e-9   # continuous across the seam
    # in the seam cell: the plain blend of the last and the first column
    x = 179.75 + 0.125                                   # a quarter of the way across the seam gap
    row = 30
    want = 0.75 * exact(179.75, lat_c[row]) + 0.25 * exact(-179.75, lat_c[row])
    assert abs(f.at(0, [x], [lat_c[row]])[0] - want) < 1e-12
    assert abs(f.at(0, [x - 360.0], [lat_c[row]])[0] - want) < 1e-12
    # across the seam as everywhere: within h**2 / 8 of the periodic function
    h2 = np.deg2rad(0.5) ** 2 / 8.0
    xs = np.linspace(179.75, 180.25, 41)
    for branch in (0.0, -360.0, 360.0):
        err = f.at(0, xs + branch, np.full(41, lat_c[row])) - exact(xs, lat_c[row])
        assert np.max(np.abs(err)) <= h2 * 1.0001


def test_bilinear_of_a_non_finite_position_is_nan(tmp_path):
    for name, axes in (("ll", REGIONAL), ("gl", FULL_TURN)):
        g = _grid(name, *axes)
        f = load_field(_field(tmp_path, g, _plane(g), fname=f"{name}.nc"), g)
        lon_c, lat_c = _centres(g)
        got = f.at(0, [np.nan, lon_c[3], np.inf, -np.inf, lon_c[3]],
                   [lat_c[3], np.inf, np.nan, lat_c[3], -np.inf])
        assert got.shape == (5,) and np.isnan(got).all()


def test_compiled_kernel_equals_the_python_rule(tmp_path):
    g = _grid("gl", *FULL_TURN)
    lon_c, lat_c = _centres(g)
    LON, LAT = np.meshgrid(lon_c, lat_c)
    data = (np.cos(np.deg2rad(LON)) + 0.01 * LAT).astype(np.float32)
    data[5, 7] = np.nan
    rng = np.random.default_rng(5)
    lon = np.concatenate([rng.uniform(-540.0, 540.0, 400), [179.75, 179.9, -180.0, lon_c[7]]])
    lat = np.concatenate([rng.uniform(-71.0, -49.0, 400), [-60.0, -55.0, -69.75, lat_c[5]]])
    got = bilinear(data, lon_c, lat_c, True, lon, lat)
    py = getattr(F._bilinear_at, "py_func", F._bilinear_at)
    want = np.array([py(data, lon_c, lat_c, True, x, y) for x, y in zip(lon, lat)])
    assert got.tobytes() == want.tobytes()


# ---------------------------------------------------------------------------
# Field files
# ---------------------------------------------------------------------------

def test_field_dim_and_dtype_are_kept(tmp_path):
    g = _grid("ll", *REGIONAL)
    data = np.stack([_plane(g) + e for e in range(3)]).astype(np.float32)
    spec = _field(tmp_path, g, data, dims=("field", "lat", "lon"))
    f = load_field(spec, g)
    assert (f.name, f.grid, f.kind, f.n_entries) == ("f", "ll", "lonlat", 3)
    assert f.data.dtype == np.float32 and f.data.shape == (3, 40, 40)
    assert not f.data.flags.writeable and f.nbytes == 3 * 40 * 40 * 4
    assert field_shape(spec, g) == (3, (40, 40), np.dtype(np.float32))
    lon_c, lat_c = _centres(g)
    for e in range(3):
        assert f.at(e, [lon_c[4]], [lat_c[6]])[0] == float(data[e, 6, 4])
    with pytest.raises(IndexError, match="entry 3"):
        f.at(3, [lon_c[4]], [lat_c[6]])
    # a (lat, lon) variable: one entry
    f1 = load_field(_field(tmp_path, g, _plane(g), fname="one.nc"), g)
    assert f1.n_entries == 1 and f1.data.dtype == np.float64


def test_packed_field_is_decoded(tmp_path):
    g = _grid("ll", *REGIONAL)
    data = _plane(g) / 1000.0
    data[3, 4] = np.nan
    enc = {"dtype": "int16", "scale_factor": 0.0001, "add_offset": -0.1, "_FillValue": -32767}
    f = load_field(_field(tmp_path, g, data, encoding=enc), g)
    assert np.isnan(f.data[0, 3, 4])
    ok = np.isfinite(data)
    assert np.isfinite(f.data[0][ok]).all()
    assert np.max(np.abs(f.data[0][ok] - data[ok])) <= 0.5e-4 + 1e-9
    lon_c, lat_c = _centres(g)
    assert np.isnan(f.at(0, [lon_c[4]], [lat_c[3]]))[0]


def test_packed_field_shape_reports_the_decoded_dtype(tmp_path):
    for sf, want in ((np.float32(0.01), np.float32), (0.01, np.float64)):
        g = _grid("ll", *REGIONAL)
        sub = tmp_path / np.dtype(want).name
        sub.mkdir()
        enc = {"dtype": "int16", "scale_factor": sf, "_FillValue": np.int16(-32767)}
        spec = _field(sub, g, _plane(g) / 100.0, encoding=enc, name="ssh_mean")
        f = load_field(spec, g)
        assert field_shape(spec, g)[2] == f.data.dtype == np.dtype(want)
        section = {"grids": {"ll": {"lonlat": {"lon": list(REGIONAL[0]), "lat": list(REGIONAL[1])}}},
                   "fields": {"ssh_mean": {"grid": "ll", "file": spec.file, "var": "zos"}},
                   "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}
        cfg = parse_statistics(section, sub)
        assert dict(inputs_estimate(cfg))["fields.ssh_mean"] == f.nbytes == 1600 * np.dtype(want).itemsize


def test_field_file_coordinates_must_equal_the_grid(tmp_path):
    g = _grid("gl", (-180.0, 180.0, 1.0), (-10.0, 10.0, 1.0))
    lon_c, lat_c = _centres(g)
    data = np.zeros((20, 360))
    # the same cells written on the longitude branch 0 ... 360
    order = np.argsort(np.mod(lon_c, 360.0))
    shifted = FieldSpec("f", "gl", _write(tmp_path / "lon360.nc",
                                          {"zos": (("lat", "lon"), data[:, order])},
                                          lon=np.mod(lon_c, 360.0)[order], lat=lat_c), "zos")
    for fn in (load_field, field_shape):
        with pytest.raises(ValueError, match=r"^statistics\.fields\.f: the file's lon coordinate "
                                             r"\(360,\) \[0\.5, .*does not equal the cell "
                                             r"centres of grid 'gl'.*valid: the grid's cell centres"):
            fn(shifted, g)
    # latitudes written north to south
    desc = _field(tmp_path, g, data[::-1], fname="desc.nc", lat=lat_c[::-1])
    with pytest.raises(ValueError, match=r"^statistics\.fields\.f: the file's lat coordinate "
                                         r"\(20,\) \[9\.5, 8\.5"):
        load_field(desc, g)
    # a missing coordinate, the wrong dims, a missing variable
    p = tmp_path / "nolat.nc"
    xr.Dataset({"zos": (("lat", "lon"), data)}, coords={"lon": lon_c}).to_netcdf(p)
    with pytest.raises(ValueError, match="has no 'lat' coordinate"):
        load_field(FieldSpec("f", "gl", str(p), "zos"), g)
    swapped = _field(tmp_path, g, data.T, fname="swapped.nc", dims=("lon", "lat"))
    with pytest.raises(ValueError, match=r"has dims \('lon', 'lat'\); valid on the lonlat grid "
                                         r"'gl': \('field', 'lat', 'lon'\) or \('lat', 'lon'\)"):
        load_field(swapped, g)
    with pytest.raises(ValueError, match=r"^statistics\.fields\.f\.var: 'sst' is not a variable"):
        load_field(dataclasses.replace(desc, var="sst"), g)
    with pytest.raises(ValueError, match=r"^statistics\.fields\.f\.grid: bound to 'other', given grid 'gl'"):
        load_field(dataclasses.replace(desc, grid="other"), g)


def test_healpix_field_is_nearest_pixel(tmp_path):
    nside = 4
    npix = 12 * nside * nside
    data = np.arange(npix, dtype=np.float64) + 0.5
    p = _write(tmp_path / "hp.nc", {"zos": (("cell",), data)})
    g = _hp("hp", nside)
    spec = FieldSpec("f", "hp", p, "zos")
    f = load_field(spec, g)
    assert (f.kind, f.n_entries, f.data.shape) == ("healpix", 1, (1, npix))
    assert field_shape(spec, g) == (1, (npix,), np.dtype(np.float64))
    rng = np.random.default_rng(2)
    lon = rng.uniform(-400.0, 400.0, 2000)
    lat = rng.uniform(-90.0, 90.0, 2000)
    assert np.array_equal(f.at(0, lon, lat), ang2pix_nest(nside, lon, lat) + 0.5)
    assert np.isnan(f.at(0, [np.nan, 10.0], [0.0, np.inf])).all()
    mask = np.zeros(2000, dtype=bool)
    mask[::3] = True
    got = f.at(0, lon, lat, mask)
    assert np.isnan(got[~mask]).all() and np.array_equal(got[mask], f.at(0, lon[mask], lat[mask]))
    # a box: the box's cells from the full-length file, NaN outside the box
    gb = _hp("hp", nside, box=(-90.0, 90.0, -60.0, 60.0))
    fb = load_field(spec, gb)
    assert fb.data.shape == (1, gb.n_cells) and np.array_equal(fb.data[0], data[gb.pixel])
    cell = gb.cell_of(lon, lat)
    want = np.where(cell >= 0, data[gb.pixel][np.maximum(cell, 0)], np.nan)
    assert np.array_equal(fb.at(0, lon, lat), want, equal_nan=True)
    assert (cell < 0).any() and (cell >= 0).any()
    # (field, cell): two entries
    p2 = _write(tmp_path / "hp2.nc", {"zos": (("field", "cell"), np.stack([data, -data]))})
    f2 = load_field(FieldSpec("f", "hp", p2, "zos"), g)
    assert f2.n_entries == 2 and np.array_equal(f2.at(1, lon, lat), -f.at(0, lon, lat))
    f2b = load_field(FieldSpec("f", "hp", p2, "zos"), gb)        # two entries, a box
    assert f2b.data.shape == (2, gb.n_cells)
    assert np.array_equal(f2b.data, np.stack([data, -data])[:, gb.pixel])
    # the full length is required; pixel ids in RING order are refused
    p3 = _write(tmp_path / "short.nc", {"zos": (("cell",), data[:-1])})
    with pytest.raises(ValueError, match=f"valid: {npix}"):
        load_field(FieldSpec("f", "hp", p3, "zos"), g)
    p4 = tmp_path / "ring.nc"
    xr.Dataset({"zos": (("cell",), data)},
               coords={"cell": np.arange(npix)[::-1].copy()}).to_netcdf(p4)
    with pytest.raises(ValueError, match="NEST"):
        load_field(FieldSpec("f", "hp", str(p4), "zos"), g)


def test_field_on_a_one_column_grid_is_refused(tmp_path):
    for lon, lat in (((0.0, 1.0, 1.0), (0.0, 4.0, 1.0)), ((0.0, 4.0, 1.0), (0.0, 1.0, 1.0))):
        g = _grid("thin", lon, lat)
        spec = _field(tmp_path, g, np.zeros((g.nlat, g.nlon)), fname=f"thin{g.nlon}.nc")
        for fn in (load_field, field_shape):
            with pytest.raises(ValueError, match=r"^statistics\.fields\.f\.grid: .*bilinear needs "
                                                 r"at least 2 x 2 cell centres; valid: "):
                fn(spec, g)


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

#: A lon-lat grid of 4 x 2 cells of one degree (cell = 4 j + i).
SMALL = ((0.0, 4.0, 1.0), (0.0, 2.0, 1.0))


def _reference_file(tmp_path, grid, u, v, *, dims=("layer", "lat", "lon"), fname="ref.nc",
                    encoding=None):
    lon_c, lat_c = _centres(grid)
    return _write(tmp_path / fname, {"uo": (dims, u), "vo": (dims, v)}, lon=lon_c, lat=lat_c,
                  encoding=encoding)


def _ref_spec(path, depth_bins="layers", name="eul_mean", grid="ll"):
    return ReferenceSpec(name, grid, depth_bins, path, "uo", "vo")


def test_reference_decoding(tmp_path):
    g = _grid("ll", *SMALL)
    layers = DepthBins("layers", [0.0, 100.0, 500.0])
    u = np.full((2, 2, 4), 0.1)
    u[0, 1, 1] = np.nan                     # cell 5 of layer 0
    u[0, 1, 2] = 0.2495                     # cell 6: 249.5 -> 250 (half to even)
    u[1] = -1.0
    v = np.full((2, 2, 4), 0.1)
    v[0, 0, 3] = np.nan                     # cell 3 of layer 0: a fill value in the file
    enc = {"vo": {"_FillValue": -999.0}}
    path = _reference_file(tmp_path, g, u, v, encoding=enc)
    spec = _ref_spec(path)
    assert reference_shape(spec, g, layers) == (2, (2, 4))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)     # no NaN is ever cast to an integer
        r = load_reference(spec, g, layers, Q_U, Q_V)
    assert (r.name, r.grid, r.depth_bins, r.n_layers) == ("eul_mean", "ll", "layers", 2)
    assert r.iu.dtype == np.int32 and r.iu.shape == (2, 8) and r.iu[0, 5] == REFERENCE_INVALID   # a NaN cell
    assert r.iv[0, 3] == REFERENCE_INVALID and r.iu[0, 3] == 100
    assert not r.iu.flags.writeable and r.nbytes == 2 * 2 * 8 * 4
    assert (r.iu[1] == -1000).all() and (r.iv[1] == 100).all()
    iu, iv, ok = r.at(np.array([5, 6, -1, 6]), np.array([0, 0, 0, -1]))
    assert ok.tolist() == [False, True, False, False] and iu[1] == 250          # 0.2495 m/s -> 250 (rint, half-even 249.5 -> 250)
    assert iu.dtype == iv.dtype == np.int64 and iv[1] == 100
    assert iu[~ok].tolist() == [0, 0, 0] and iv[~ok].tolist() == [0, 0, 0]
    # one component without a value makes the reference invalid there
    iu, iv, ok = r.at(np.array([3, 3, 7]), np.array([0, 1, 1]))
    assert ok.tolist() == [False, True, True] and iu.tolist() == [0, -1000, -1000]
    # a 2-D reference: no layer dim, one layer
    p2 = _reference_file(tmp_path, g, u[0], v[0], dims=("lat", "lon"), fname="ref2d.nc")
    r2 = load_reference(_ref_spec(p2, depth_bins=None), g, None, Q_U, Q_V)
    assert r2.iu.shape == (1, 8) and np.array_equal(r2.iu[0], r.iu[0])
    assert reference_shape(_ref_spec(p2, depth_bins=None), g) == (1, (2, 4))


def test_reference_refusals(tmp_path):
    g = _grid("ll", *SMALL)
    layers = DepthBins("layers", [0.0, 100.0, 500.0])
    ones = np.full((3, 2, 4), 0.5)
    three = _reference_file(tmp_path, g, ones, ones, fname="three.nc")
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean: the layer dim of "
                                         r"'uo' has length 3; valid: 2 \(one layer per bin of "
                                         r"depth_bins 'layers'\)"):
        load_reference(_ref_spec(three), g, layers, Q_U, Q_V)
    with pytest.raises(ValueError, match="has length 3"):
        reference_shape(_ref_spec(three), g, layers)
    # a value beyond the bound of u: refused with the variable, the layer and the cell
    u = np.full((2, 2, 4), 0.5)
    u[1, 0, 2] = 7.0
    fast = _reference_file(tmp_path, g, u, ones[:2], fname="fast.nc")
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean\.u: 'uo' holds 7\.0 "
                                         r"m s-1 at layer 1, cell 2 \(lon 2\.5, lat 0\.5\), beyond "
                                         r"the bound of u .*valid: "):
        load_reference(_ref_spec(fast), g, layers, Q_U, Q_V)
    # beyond the bound of v but within the bound of u
    q_v = Quantity("v", "m s-1", 1e-3, 1.0, 1000)
    v = np.full((2, 2, 4), 0.5)
    v[0, 1, 3] = 2.0
    vfast = _reference_file(tmp_path, g, ones[:2], v, fname="vfast.nc")
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean\.v: 'vo' holds 2\.0 "
                                         r"m s-1 at layer 0, cell 7"):
        load_reference(_ref_spec(vfast), g, layers, Q_U, q_v)
    load_reference(_ref_spec(vfast), g, layers, Q_U, Q_V)
    # a layer dim without depth bins (a 2-D run), and depth bins without a layer dim
    layered = _reference_file(tmp_path, g, ones[:2], ones[:2], fname="layered.nc")
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean: 'uo' has dims "
                                         r"\('layer', 'lat', 'lon'\); valid on the lonlat grid "
                                         r"'ll': \('lat', 'lon'\) \(a reference without "
                                         r"depth_bins has no layer dim\)"):
        load_reference(_ref_spec(layered, depth_bins=None), g, None, Q_U, Q_V)
    flat = _reference_file(tmp_path, g, ones[0], ones[0], dims=("lat", "lon"), fname="flat.nc")
    with pytest.raises(ValueError, match=r"valid on the lonlat grid 'll': \('layer', 'lat', 'lon'\)"
                                         r" \(a reference bound to depth_bins 'layers' has a "
                                         r"layer dim of 2 entries"):
        load_reference(_ref_spec(flat), g, layers, Q_U, Q_V)
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean\.depth_bins: "):
        load_reference(_ref_spec(layered), g, None, Q_U, Q_V)
    # an int32 store needs i_max < 2**31 - 1 for each component
    q_fine = Quantity("v", "m s-1", 1e-9, 6.0, 6_000_000_000)
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.v: .*i_max 6000000000.*int32"):
        load_reference(_ref_spec(layered), g, layers, Q_U, q_fine)
    q_edge = Quantity("u", "m s-1", 1.0, 2.0 ** 31 - 1, 2 ** 31 - 1)
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.u: "):
        load_reference(_ref_spec(layered), g, layers, q_edge, Q_V)
    load_reference(_ref_spec(layered), g, layers,
                   Quantity("u", "m s-1", 1.0, 2.0 ** 31 - 2, 2 ** 31 - 2), Q_V)
    # a missing component
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean\.v: 'vv' is not"):
        load_reference(dataclasses.replace(_ref_spec(layered), v="vv"), g, layers, Q_U, Q_V)


def test_reference_values_at_the_bounds(tmp_path):
    # +-max and +-(max + half a quantum) round to +-i_max (half to even) and
    # are kept; +-inf is no value; +-(max + a quantum) is refused
    g = _grid("ll", *SMALL)
    u = np.array([[6.0, -6.0, 6.0005, -6.0005], [np.inf, -np.inf, 0.0, 0.1]])
    p = _reference_file(tmp_path, g, u, np.zeros((2, 4)), dims=("lat", "lon"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = load_reference(_ref_spec(p, depth_bins=None), g, None, Q_U, Q_V)
    inv = REFERENCE_INVALID
    assert r.iu[0].tolist() == [6000, -6000, 6000, -6000, inv, inv, 0, 100]
    iu, _iv, ok = r.at(np.arange(8), np.zeros(8, dtype=np.int64))
    assert ok.tolist() == [True] * 4 + [False, False, True, True]
    assert iu.tolist() == [6000, -6000, 6000, -6000, 0, 0, 0, 100]
    for x in (-6.001, 6.001):
        w = u.copy()
        w[0, 2] = x
        p = _reference_file(tmp_path, g, w, np.zeros((2, 4)), dims=("lat", "lon"),
                            fname=f"beyond{x}.nc")
        with pytest.raises(ValueError, match=rf"^statistics\.references\.eul_mean\.u: 'uo' holds "
                                             rf"{x!r} m s-1 at layer 0, cell 2 \(lon 2\.5, lat "
                                             rf"0\.5\), beyond the bound of u"):
            load_reference(_ref_spec(p, depth_bins=None), g, None, Q_U, Q_V)
    # the largest int32 bound: +-(2**31 - 2) are kept and are not the invalid value
    big = 2.0 ** 31 - 2
    q_big = Quantity("u", "m s-1", 1.0, big, 2 ** 31 - 2)
    u = np.array([[big, -big, 0.0, 1.0], [np.nan, 2.0, 3.0, 4.0]])
    p = _reference_file(tmp_path, g, u, np.zeros((2, 4)), dims=("lat", "lon"), fname="big.nc")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = load_reference(_ref_spec(p, depth_bins=None), g, None, q_big, Q_V)
    assert r.iu[0].tolist() == [2 ** 31 - 2, -(2 ** 31 - 2), 0, 1, inv, 2, 3, 4]
    iu, _iv, ok = r.at(np.array([0, 1, 4]), np.zeros(3, dtype=np.int64))
    assert ok.tolist() == [True, True, False] and iu.tolist() == [2 ** 31 - 2, -(2 ** 31 - 2), 0]
    u[0, 1] = -(2.0 ** 31 - 1)
    p = _reference_file(tmp_path, g, u, np.zeros((2, 4)), dims=("lat", "lon"), fname="big1.nc")
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean\.u: 'uo' holds "
                                         r"-2147483647\.0 m s-1 at layer 0, cell 1 "):
        load_reference(_ref_spec(p, depth_bins=None), g, None, q_big, Q_V)


def test_healpix_reference_reads_the_cells_of_the_box(tmp_path):
    nside = 2
    npix = 12 * nside * nside
    g = _hp("hp", nside)
    gb = _hp("hp", nside, box=(-90.0, 90.0, -60.0, 60.0))
    outside = int(np.setdiff1d(np.arange(npix), gb.pixel)[0])
    u = np.full(npix, 0.3)
    u[outside] = 7.0                       # beyond the bound of u, outside the box
    p = _write(tmp_path / "hpref.nc", {"uo": (("cell",), u), "vo": (("cell",), np.zeros(npix))})
    spec = ReferenceSpec("r", "hp", None, p, "uo", "vo")
    r = load_reference(spec, gb, None, Q_U, Q_V)
    assert r.iu.shape == (1, gb.n_cells) and (r.iu == 300).all()
    with pytest.raises(ValueError, match=rf"at layer 0, cell {outside} \(NEST pixel {outside}\)"):
        load_reference(spec, g, None, Q_U, Q_V)


def test_reference_components_use_their_own_quanta(tmp_path):
    g = _grid("ll", *SMALL)
    path = _reference_file(tmp_path, g, np.full((2, 4), 0.25), np.full((2, 4), 0.25),
                           dims=("lat", "lon"))
    section = {"grids": {"ll": {"lonlat": {"lon": list(SMALL[0]), "lat": list(SMALL[1])}}},
               "quantities": {"u": {"quantum": 2e-3}},
               "references": {"eul_mean": {"grid": "ll", "file": path, "u": "uo", "v": "vo"}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}
    r = resolve_inputs(parse_statistics(section, tmp_path)).references["eul_mean"]
    assert (r.iu == 125).all() and (r.iv == 250).all()            # 0.25 / 2e-3 and 0.25 / 1e-3


def test_reference_depth_bins_refusal_comes_before_the_loader(tmp_path):
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig,
                                  TimeConfig)
    from kelp.tracking import run_tracking
    from tests.test_tracking import _make_fesom2_3x3_3d

    mesh_dir, vel_path, _ = _make_fesom2_3x3_3d(tmp_path, n_time=4, u_val=0.1, v_val=0.0,
                                                w_val=0.0)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("5.0 5.0 20.0\n5.2 5.1 40.0\n")
    g = _grid("ll", (3.0, 7.0, 0.5), (3.0, 7.0, 0.5))
    ref = _reference_file(tmp_path, g, np.zeros((2, 8, 8)), np.zeros((2, 8, 8)))
    section = {"grids": {"ll": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "depth_bins": {"layers": [0.0, 50.0, 100.0]},
               "references": {"eul_mean": {"grid": "ll", "file": ref, "u": "uo", "v": "vo"}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}
    out = tmp_path / "traj.nc"
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="euler"),
        mesh=MeshConfig(type="fesom2", meshpath=str(mesh_dir)),
        data=DataConfig(ncinput=str(vel_path), inicloud=str(seeds), output_path=str(out),
                        time_averaging="instant"),
        time=TimeConfig(start_time_idx=0, n_steps=3),
        statistics=parse_statistics(section, tmp_path))
    with pytest.raises(ValueError) as exc:
        run_tracking(cfg)
    msg = str(exc.value)
    assert msg.startswith("statistics.references.eul_mean.depth_bins: missing"), msg
    assert "dims" not in msg, msg
    assert not out.exists() and not list(tmp_path.glob("*_stats.zarr"))


def test_a_run_refuses_the_int32_bound_before_the_reference_file(tmp_path):
    # u at quantum 1e-9: i_max 6e9 does not fit the int32 store; refused with
    # the bound, before the file (whose dims are wrong as well) is opened
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig,
                                  TimeConfig)
    from kelp.tracking import run_tracking
    from tests.test_tracking import _make_fesom2_3x3_3d

    mesh_dir, vel_path, _ = _make_fesom2_3x3_3d(tmp_path, n_time=4, u_val=0.1, v_val=0.0,
                                                w_val=0.0)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("5.0 5.0 20.0\n5.2 5.1 40.0\n")
    g = _grid("ll", (3.0, 7.0, 0.5), (3.0, 7.0, 0.5))
    flat = _reference_file(tmp_path, g, np.zeros((8, 8)), np.zeros((8, 8)), dims=("lat", "lon"))
    section = {"grids": {"ll": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "depth_bins": {"layers": [0.0, 50.0, 100.0]},
               "quantities": {"u": {"quantum": 1e-9}},
               "references": {"eul_mean": {"grid": "ll", "file": flat, "u": "uo", "v": "vo",
                                           "depth_bins": "layers"}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}
    out = tmp_path / "traj.nc"
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="euler"),
        mesh=MeshConfig(type="fesom2", meshpath=str(mesh_dir)),
        data=DataConfig(ncinput=str(vel_path), inicloud=str(seeds), output_path=str(out),
                        time_averaging="instant"),
        time=TimeConfig(start_time_idx=0, n_steps=3),
        statistics=parse_statistics(section, tmp_path))
    with pytest.raises(ValueError, match=INT32_REFUSAL):
        run_tracking(cfg)
    assert not out.exists() and not list(tmp_path.glob("*_stats.zarr"))


# ---------------------------------------------------------------------------
# The inputs of a section: provenance, stage-1 bytes, kelp info
# ---------------------------------------------------------------------------

def _section_with_inputs(tmp_path, *, three_d=False):
    g = _grid("ll", *REGIONAL)
    field = _field(tmp_path, g, np.stack([_plane(g), -_plane(g)]).astype(np.float32),
                   dims=("field", "lat", "lon"), name="ssh_mean")
    hp = _hp("hp", 2)
    npix = 48
    dims = ("layer", "cell") if three_d else ("cell",)
    shape = (2, npix) if three_d else (npix,)
    ref = _write(tmp_path / "mean_uv.nc", {"uo": (dims, np.full(shape, 0.1)),
                                           "vo": (dims, np.full(shape, -0.2))})
    eul = {"grid": "hp", "file": ref, "u": "uo", "v": "vo"}
    if three_d:
        eul["depth_bins"] = "layers"
    section = {"grids": {"ll": {"lonlat": {"lon": list(REGIONAL[0]), "lat": list(REGIONAL[1])}},
                         "hp": {"healpix": 2}},
               "depth_bins": {"layers": [0.0, 100.0, 500.0]},
               "fields": {"ssh_mean": {"grid": "ll", "file": field.file, "var": "zos"}},
               "references": {"eul_mean": eul},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}
    assert hp.n_cells == npix
    return section, field.file, ref


def test_inputs_provenance_and_stage1_bytes(tmp_path):
    section, field_file, ref_file = _section_with_inputs(tmp_path)
    cfg = parse_statistics(section, tmp_path)
    inp = resolve_inputs(cfg)
    assert set(inp.provenance) >= {"fields.ssh_mean", "references.eul_mean"}
    assert inp.provenance["fields.ssh_mean"] == {"sha256": input_sha256(field_file), "grid": "ll",
                                                 "path": field_file}
    assert inp.provenance["references.eul_mean"] == {"sha256": input_sha256(ref_file),
                                                     "grid": "hp", "path": ref_file}
    est = dict(inputs_estimate(cfg))
    assert est["fields.ssh_mean"] == inp.fields["ssh_mean"].nbytes == 2 * 1600 * 4
    assert est["references.eul_mean"] == inp.references["eul_mean"].nbytes == 2 * 48 * 4
    assert inp.fields["ssh_mean"].n_entries == 2 and (inp.references["eul_mean"].iv == -200).all()
    # the decoded size of the inputs holds both
    plain = resolve_inputs(parse_statistics(
        {k: v for k, v in section.items() if k not in ("fields", "references")}, tmp_path))
    assert inp.nbytes == plain.nbytes + 2 * 1600 * 4 + 2 * 48 * 4
    # the mappings are read-only
    with pytest.raises(TypeError):
        inp.fields["x"] = None


def test_format1_inputs_unchanged(tmp_path):
    section = {"grids": {"ll": {"lonlat": {"lon": [0.0, 10.0, 0.5], "lat": [0.0, 5.0, 0.5]}}},
               "labels": {"halves": {"grid": "ll", "boxes": {"west": [0, 5, 0, 5],
                                                            "east": [5, 10, 0, 5]}}},
               "depth_bins": {"layers": [0.0, 100.0, 500.0]},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}]}
    cfg = parse_statistics(section, tmp_path)
    inp = resolve_inputs(cfg)
    assert sorted(inp.provenance) == ["labels.halves"]
    assert dict(inp.fields) == {} and dict(inp.references) == {}
    # grid edges (21 + 11) x 8, labels (200 cells + 1) x 4, depth edges 3 x 8
    assert inp.nbytes == (21 + 11) * 8 + 201 * 4 + 3 * 8
    assert [k for k, _ in inputs_estimate(cfg)] == ["grids.ll", "labels.halves"]


@register_item("test_fields_probe")
class _FieldsProbe(Statistic):
    """Reads the fields and references of its inputs when it is built."""

    def __init__(self, spec, inputs):
        super().__init__(spec, inputs)
        f = inputs.fields["ssh_mean"]
        r = inputs.references["eul_mean"]
        self.seen = (f.n_entries, f.kind, f.grid, r.grid, r.depth_bins, r.n_layers)
        self._bins = f.n_entries * r.n_layers

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"count": (("entry",), (self._bins,))}

    def accumulators(self, weight_term: int = 1):
        return []

    def start(self, ctx, state_in):
        pass

    def update(self, view):
        pass

    def commit(self):
        return {}


def _info_config(section, tmp_path, *, three_d=False):
    from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig, TimeConfig

    return AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d),
                     numerics=NumericsConfig(dt=3600.0), mesh=MeshConfig(type="healpix"),
                     data=DataConfig(), time=TimeConfig(n_steps=4),
                     statistics=parse_statistics(section, tmp_path))


INT32_REFUSAL = (r"^statistics\.quantities\.u: max / quantum = 6\.0 / 1e-09 gives i_max "
                 r"6000000000, but the reference 'eul_mean' \(statistics\.references\.eul_mean\) "
                 r"is stored as int32, which needs i_max < 2\*\*31 - 1; valid: ")


def test_kelp_info_refuses_the_int32_bound_of_a_reference(tmp_path):
    from kelp.statistics.config import info_lines

    section, _f, ref = _section_with_inputs(tmp_path)
    info_lines(_info_config(section, tmp_path), None)
    fine = dict(section, quantities={"u": {"quantum": 1e-9}})
    with pytest.raises(ValueError, match=INT32_REFUSAL):
        info_lines(_info_config(fine, tmp_path), None)
    # before the reference file is read: also with a file of the wrong dims
    bad = _write(tmp_path / "bad_ref.nc", {"uo": (("layer", "cell"), np.zeros((2, 48))),
                                           "vo": (("layer", "cell"), np.zeros((2, 48)))})
    refs = {"eul_mean": dict(section["references"]["eul_mean"], file=bad)}
    with pytest.raises(ValueError, match=r"^statistics\.references\.eul_mean: 'uo' has dims"):
        info_lines(_info_config(dict(section, references=refs), tmp_path), None)
    with pytest.raises(ValueError, match=INT32_REFUSAL):
        info_lines(_info_config(dict(fine, references=refs), tmp_path), None)
    # the same for v
    fine_v = dict(section, quantities={"v": {"quantum": 1e-9}})
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.v: .*i_max 6000000000"):
        info_lines(_info_config(fine_v, tmp_path), None)


def test_kelp_info_refuses_a_field_on_a_one_column_grid(tmp_path):
    from kelp.statistics.config import info_lines

    g = _grid("thin", (0.0, 1.0, 1.0), (0.0, 4.0, 1.0))
    spec = _field(tmp_path, g, np.zeros((g.nlat, g.nlon)), fname="thin.nc")
    section = {"grids": {"thin": {"lonlat": {"lon": [0.0, 1.0, 1.0], "lat": [0.0, 4.0, 1.0]}}},
               "fields": {"f": {"grid": "thin", "file": spec.file, "var": "zos"}},
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "thin"}]}
    with pytest.raises(ValueError, match=r"^statistics\.fields\.f\.grid: .*bilinear needs at "
                                         r"least 2 x 2 cell centres; valid: "):
        info_lines(_info_config(section, tmp_path), None)


def test_kelp_info_stub_carries_fields_and_references(tmp_path):
    from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig, TimeConfig
    from kelp.statistics.config import info_lines

    section, _f, _r = _section_with_inputs(tmp_path, three_d=True)
    parsed = parse_statistics(section, tmp_path)
    parsed = dataclasses.replace(parsed, items=(ItemSpec(name="probe", type="test_fields_probe"),))
    cfg = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
                    numerics=NumericsConfig(dt=3600.0), mesh=MeshConfig(type="healpix"),
                    data=DataConfig(), time=TimeConfig(n_steps=4), statistics=parsed)
    lines = info_lines(cfg, None)
    item = [ln for ln in lines if ln.lstrip().startswith("item probe ")]
    assert item == ["    item probe (test_fields_probe, by []): 4 bins, 32 B"], lines
    inputs_line = [ln for ln in lines if "inputs (from metadata)" in ln][0]
    assert f"fields.ssh_mean {2 * 1600 * 4 / 1024:.1f} KiB" in inputs_line
    assert "references.eul_mean 768 B" in inputs_line
