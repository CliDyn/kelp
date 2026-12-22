"""The ``cf_latlon`` stream reader: CF latitude-longitude files, the file
combine, the grid and the bilinear locator.

A stream of reader ``cf_latlon`` is a set of NetCDF (or Zarr) files on a
rectilinear grid with 1-D coordinates (CF conventions §4.1, §4.2, §5.1).  Each
source variable is combined across its own files, every file's time decoded
from its own raw numbers with ``cftime`` (its own epoch and calendar), the
dates of all variables of the stream unified into one calendar, the files
concatenated by position; every other variable must hold exactly the
instants of the first one.  The locator finds the cell of a point by search
(uneven latitudes accepted), wraps a periodic grid with one cell from the last
column to the first plus 360 degrees, takes the preceding cell at a closed
upper end, and forms the bilinear value only where the four corners are
finite.

Every expected value is computed by this file's own plain-Python code in the
pinned order of operations, never by the functions under test.
"""
from __future__ import annotations

import bisect
import math
import warnings
from datetime import timedelta
from pathlib import Path

import cftime
import netCDF4
import numpy as np
import pytest

from kelp.core.config import AuxStreamConfig, AuxVariable, ModeConfig

PREFIX = "data.aux_streams.atmos: "


# ---------------------------------------------------------------------------
# helpers: files
# ---------------------------------------------------------------------------

def _write_nc(path, dims, variables, global_attrs=None):
    """Write a NetCDF file with full control over dtypes and attributes.

    ``dims``: ``{name: size}``; ``variables``: ``{name: (dims, values, attrs,
    dtype or None)}``.  No automatic masking or scaling.
    """
    with netCDF4.Dataset(str(path), "w") as nc:
        for d, n in dims.items():
            nc.createDimension(d, n)
        for name, (vdims, values, attrs, dtype) in variables.items():
            values = np.asarray(values)
            attrs = dict(attrs or {})
            fill = attrs.pop("_FillValue", None)
            var = nc.createVariable(name, dtype or values.dtype, vdims, fill_value=fill)
            var.set_auto_maskandscale(False)
            if attrs:
                var.setncatts(attrs)
            var[...] = values
        if global_attrs:
            nc.setncatts(global_attrs)
    return str(path)


LON4 = np.array([0.0, 10.0, 20.0, 30.0])
LAT3 = np.array([-10.0, 0.0, 10.0])


def _cf_file(path, fields, times, *, units="hours since 2005-01-01 00:00:00",
             calendar="standard", lon=LON4, lat=LAT3, time_dim="time",
             lon_name="lon", lat_name="lat", lon_attrs=None, lat_attrs=None,
             time_attrs=None, extra_vars=None, var_attrs=None):
    """A file with ``fields`` ``{name: (nt, nlat, nlon) array}`` on ``(lat, lon)``."""
    nt = len(times)
    variables = {
        time_dim: ((time_dim,), np.asarray(times, dtype=np.float64),
                   {"units": units, "calendar": calendar, **(time_attrs or {})}, None),
        lat_name: ((lat_name,), np.asarray(lat, dtype=np.float64),
                   lat_attrs if lat_attrs is not None else
                   {"units": "degrees_north", "standard_name": "latitude"}, None),
        lon_name: ((lon_name,), np.asarray(lon, dtype=np.float64),
                   lon_attrs if lon_attrs is not None else
                   {"units": "degrees_east", "standard_name": "longitude"}, None),
    }
    for name, values in fields.items():
        variables[name] = ((time_dim, lat_name, lon_name), np.asarray(values, dtype=np.float64),
                           dict((var_attrs or {}).get(name, {})), None)
    for name, spec in (extra_vars or {}).items():
        variables[name] = spec
    dims = {time_dim: nt, lat_name: len(lat), lon_name: len(lon)}
    for spec in (extra_vars or {}).values():
        for d, n in zip(spec[0], np.shape(spec[1])):
            dims.setdefault(d, n)
    return _write_nc(path, dims, variables)


def _spec(paths, roles, **kw):
    """A stream of reader cf_latlon; ``roles``: ``{role: name or tuple of names}``."""
    variables = tuple(AuxVariable(role, (names,) if isinstance(names, str) else tuple(names))
                      for role, names in roles.items())
    if not any(k in kw for k in ("time_averaging", "time_stamp")):
        kw["time_averaging"] = "instant"
    return AuxStreamConfig(name=kw.pop("name", "atmos"), reader="cf_latlon",
                           path=tuple(str(p) for p in paths), variables=variables, **kw)


def _open(spec):
    from kelp.readers.cf_latlon import CfLatLonReader
    mode = ModeConfig()
    ds = CfLatLonReader.open_stream(spec, None, mode)
    grid = CfLatLonReader.stream_grid(ds, spec, None, mode)
    return ds, grid


def _source_vars(ds):
    from kelp.readers.streams import source_vars
    return {sv.name: sv for sv in source_vars(ds)}


def _field(nt, lat=LAT3, lon=LON4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-5.0, 5.0, size=(nt, len(lat), len(lon)))


def _hourly(day0_hours, n):
    return [day0_hours + k for k in range(n)]


def _dt(*a, calendar="proleptic_gregorian"):
    return cftime.datetime(*a, calendar=calendar)


# ---------------------------------------------------------------------------
# helpers: the test's own bilinear value, in the pinned order of operations
# ---------------------------------------------------------------------------

def _locate(lam, phi, glon, glat, periodic):
    """(i, i1, x1, j, j1, ok) by the rule of the locator, in plain Python."""
    glon = [float(x) for x in glon]
    glat = [float(x) for x in glat]
    nlon, nlat = len(glon), len(glat)
    if not (glon[0] <= lam < glon[0] + 360.0):
        lam = glon[0] + ((lam - glon[0]) % 360.0)
    i = bisect.bisect_right(glon, lam) - 1
    if i < nlon - 1:
        i1, x1 = i + 1, glon[i + 1]
    elif periodic:
        i1, x1 = 0, glon[0] + 360.0
    elif lam == glon[nlon - 1]:
        i, i1, x1 = nlon - 2, nlon - 1, glon[nlon - 1]
    else:
        return None
    if phi < glat[0] or phi > glat[nlat - 1]:
        return None
    j = bisect.bisect_right(glat, phi) - 1
    if j == nlat - 1:
        j = nlat - 2
    j1 = j + 1
    wx = (lam - glon[i]) / (x1 - glon[i])
    wy = (phi - glat[j]) / (glat[j1] - glat[j])
    return i, i1, j, j1, wx, wy


def _value(f, cell, order="xy"):
    """The bilinear value of the design, or None for a non-finite corner."""
    if cell is None:
        return None
    i, i1, j, j1, wx, wy = cell
    c00, c01 = float(f[j, i]), float(f[j, i1])
    c10, c11 = float(f[j1, i]), float(f[j1, i1])
    if not all(math.isfinite(c) for c in (c00, c01, c10, c11)):
        return None
    if order == "xy":
        return (1.0 - wy) * ((1.0 - wx) * c00 + wx * c01) + wy * ((1.0 - wx) * c10 + wx * c11)
    # the other order (a mutant's): y first inside, x outside
    return (1.0 - wx) * ((1.0 - wy) * c00 + wy * c10) + wx * ((1.0 - wy) * c01 + wy * c11)


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def _grid(lon, lat, periodic):
    from kelp.readers.streams import LatLonGrid
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    return LatLonGrid(lon=lon, lat=lat, periodic=periodic, flip_lat=False, flip_lon=False,
                      drop_last_lon=False, nlon=lon.size, nlat=lat.size, vertical=None)


def _sample(f, lon, lat, glon, glat, periodic):
    from kelp.numerics.stream_sampling import latlon_locate, latlon_value
    i, i1, j, j1, wx, wy, ok = latlon_locate(np.atleast_1d(np.asarray(lon, float)),
                                             np.atleast_1d(np.asarray(lat, float)),
                                             np.asarray(glon, float), np.asarray(glat, float),
                                             periodic)
    value, ok2 = latlon_value(np.ascontiguousarray(f, dtype=np.float64), i, i1, j, j1, wx, wy, ok)
    return value, ok2, (i, i1, j, j1, wx, wy, ok)


# ---------------------------------------------------------------------------
# 1. the locator and the bilinear value
# ---------------------------------------------------------------------------

def test_affine_field_exact_even_and_gaussian():
    """``f = 2 + 0.3·lon − 0.7·lat`` is reproduced to 1e-12 at 200 random interior
    points on an even 1-degree regional grid (lon 10-30, lat -10-10) and on the 32
    Gaussian latitudes of ``leggauss(32)`` (lon 0-359 step 1, periodic).

    Mutant: a uniform latitude step assumed (``j`` and ``wy`` from
    ``(lat - lat[0]) / dlat``) -> red on the Gaussian set (errors of order 0.1).
    """
    rng = np.random.default_rng(7)
    cases = []
    glon = np.arange(10.0, 31.0)
    glat = np.arange(-10.0, 11.0)
    cases.append((glon, glat, False, (10.5, 29.5), (-9.5, 9.5)))
    x, _ = np.polynomial.legendre.leggauss(32)
    gauss = np.degrees(np.arcsin(x))
    assert np.all(np.diff(gauss) > 0) and not np.allclose(np.diff(gauss), np.diff(gauss)[0])
    cases.append((np.arange(0.0, 360.0), gauss, True, (1.0, 358.0), (gauss[0] + 0.01, gauss[-1] - 0.01)))
    for glon, glat, periodic, lon_rng, lat_rng in cases:
        f = 2.0 + 0.3 * glon[None, :] - 0.7 * glat[:, None]
        lon = rng.uniform(*lon_rng, size=200)
        lat = rng.uniform(*lat_rng, size=200)
        value, ok, _ = _sample(f, lon, lat, glon, glat, periodic)
        assert ok.all()
        np.testing.assert_allclose(value, 2.0 + 0.3 * lon - 0.7 * lat, rtol=0, atol=1e-12)


@pytest.mark.parametrize("glon,point", [((0.0, 90.0, 180.0, 270.0), 315.0),
                                        ((-180.0, -90.0, 0.0, 90.0), 135.0)])
def test_periodic_seam_explicit_corners(glon, point):
    """Four columns 90 degrees apart, two latitudes ``0, 10``, column values
    ``c0 = 1, c1 = 2, c2 = 3, c3 = 5`` (rows equal): the point midway between
    the last column and the first plus 360 (315 on ``0 … 270``, 135 on
    ``−180 … 90``) gives ``(1 − 0.5)·5 + 0.5·1 = 3.0`` with ``wx = 0.5``.

    Mutants: no wrap cell (``i = nlon − 1`` gives ``ok = 0``) -> red; the wrap
    cell reading column ``nlon`` -> red (IndexError or a wrong value).
    """
    glat = (0.0, 10.0)
    f = np.array([[1.0, 2.0, 3.0, 5.0], [1.0, 2.0, 3.0, 5.0]])
    for lat in (0.0, 5.0, 10.0):
        value, ok, (i, i1, j, j1, wx, wy, okl) = _sample(f, point, lat, glon, glat, True)
        assert ok[0] == 1
        assert (i[0], i1[0], wx[0]) == (3, 0, 0.5)
        assert value[0] == 3.0


def test_closed_upper_ends():
    """Regional grid lon ``0, 1, 2, 3``, lat ``0, 1, 2``, ``f[j, i] = 10·j + i``:
    a point exactly on the last latitude (``(1.5, 2.0)``) returns that row's
    value ``21.5`` from the preceding cell with ``wy = 1``; exactly on the last
    longitude (``(3.0, 0.5)``) that column's value ``8.0`` with ``wx = 1``; the
    corner ``(3, 2)`` gives ``23``; one ulp beyond either end gives ``ok = 0``.

    Mutant: the closed end reading index ``n`` -> red (IndexError or wrong value).
    """
    glon = np.arange(4.0)
    glat = np.arange(3.0)
    f = 10.0 * glat[:, None] + glon[None, :]
    value, ok, (i, i1, j, j1, wx, wy, _) = _sample(f, [1.5, 3.0, 3.0], [2.0, 0.5, 2.0],
                                                   glon, glat, False)
    assert ok.tolist() == [1, 1, 1]
    assert value.tolist() == [21.5, 8.0, 23.0]
    assert (j[0], j1[0], wy[0]) == (1, 2, 1.0)
    assert (i[1], i1[1], wx[1]) == (2, 3, 1.0)
    value, ok, _ = _sample(f, [1.5, np.nextafter(3.0, 4.0)], [np.nextafter(2.0, 3.0), 0.5],
                           glon, glat, False)
    assert ok.tolist() == [0, 0]
    assert value.tolist() == [0.0, 0.0]


def test_era5_layout_flip_and_wrap_cell(tmp_path):
    """An ERA5-style file: latitudes ``90 … −90`` step 0.25, longitudes ``0 …
    359.75``, the time named ``valid_time`` (seconds since 1970), packed
    ``int16`` with ``scale_factor = 0.01``, ``add_offset = 100``, size-1
    ``expver`` and ``number`` dimensions: the grid is flipped in latitude and
    periodic; the point ``(359.9, 45.1)`` blends column 1439 and column 0
    (``wx = 0.6``) in the wrap cell; the record and the value equal the test's
    own unpacking and bilinear value bit for bit.

    Mutants: no latitude flip -> red (the record rows reversed); no wrap cell
    -> red (``ok = 0``).
    """
    lat = 90.0 - 0.25 * np.arange(721)
    lon = 0.25 * np.arange(1440)
    rng = np.random.default_rng(3)
    packed = rng.integers(-5000, 5000, size=(2, 1, 1, 721, 1440)).astype(np.int16)
    t0 = (cftime.date2num(_dt(2005, 1, 1), "seconds since 1970-01-01",
                          calendar="proleptic_gregorian"))
    path = _write_nc(tmp_path / "era5.nc",
                     {"valid_time": 2, "expver": 1, "number": 1, "latitude": 721, "longitude": 1440},
                     {"valid_time": (("valid_time",), np.array([t0, t0 + 3600.0]),
                                     {"units": "seconds since 1970-01-01",
                                      "calendar": "proleptic_gregorian",
                                      "standard_name": "time"}, None),
                      "expver": (("expver",), np.array([1], dtype=np.int32), {}, None),
                      "number": (("number",), np.array([0], dtype=np.int32), {}, None),
                      "latitude": (("latitude",), lat, {"units": "degrees_north",
                                                        "standard_name": "latitude"}, None),
                      "longitude": (("longitude",), lon, {"units": "degrees_east",
                                                          "standard_name": "longitude"}, None),
                      "u10": (("valid_time", "expver", "number", "latitude", "longitude"), packed,
                              {"scale_factor": np.float64(0.01), "add_offset": np.float64(100.0),
                               "_FillValue": np.int16(-32767), "units": "m s**-1"}, np.int16)})
    spec = _spec([path], {"u10": "u10"})
    from kelp.readers.cf_latlon import CfLatLonReader
    ds, grid = _open(spec)
    assert grid.flip_lat and not grid.flip_lon and grid.periodic and not grid.drop_last_lon
    assert (grid.nlat, grid.nlon) == (721, 1440)
    assert grid.lat[0] == -90.0 and grid.lat[-1] == 90.0
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"u10": ("u10",)}, None, ModeConfig())
    expected = (packed[1, 0, 0].astype(np.float64) * 0.01 + 100.0)[::-1, :]
    assert rec["u10"].dtype == np.float64 and rec["u10"].shape == (721, 1440)
    assert np.array_equal(_bits(rec["u10"]), _bits(expected))
    from kelp.numerics.stream_sampling import sample_latlon
    values, ok = sample_latlon([rec["u10"]], None, 0.0, grid, np.array([359.9]), np.array([45.1]))
    cell = _locate(359.9, 45.1, grid.lon, grid.lat, True)
    assert cell[:2] == (1439, 0) and abs(cell[4] - 0.6) < 1e-9
    assert ok.tolist() == [1]
    assert _bits(values[0])[0] == _bits([_value(expected, cell)])[0]


def test_duplicate_cyclic_column_dropped(tmp_path):
    """Longitudes ``0 … 360`` step 1 (361 columns, the last repeating the
    first): the duplicate is dropped (``nlon == 360``), the grid is periodic and
    the record has 360 columns.

    Mutant: the duplicate kept -> red (``nlon == 361``, the grid not periodic
    by the gap rule: the gap 0 is not a cell).
    """
    lon = np.arange(0.0, 361.0)
    lat = np.array([-1.0, 0.0, 1.0])
    f = _field(2, lat=lat, lon=lon)
    f[:, :, -1] = f[:, :, 0]
    path = _cf_file(tmp_path / "a.nc", {"swr": f}, [0.0, 1.0], lon=lon, lat=lat)
    spec = _spec([path], {"swr": "swr"})
    from kelp.readers.cf_latlon import CfLatLonReader
    ds, grid = _open(spec)
    assert grid.drop_last_lon and grid.periodic and grid.nlon == 360 and grid.lon.size == 360
    rec = CfLatLonReader.read_stream_record(ds, 0, grid, {"swr": ("swr",)}, None, ModeConfig())
    assert rec["swr"].shape == (3, 360)
    assert np.array_equal(rec["swr"], f[0, :, :360])


def test_no_value_cases():
    """No value (``ok = 0``, ``value = 0``, never ``0·NaN``): a point outside a
    regional box (lon 10-30), poleward of the last row, and a point exactly on
    column 1 (``wx = 0``) whose cell's other column holds a NaN corner of
    weight 0.

    Mutant: renormalisation over the finite corners -> red (the grid-line point
    gets the value of column 1).
    """
    glon = np.array([10.0, 20.0, 30.0])
    glat = np.array([-10.0, 0.0, 10.0])
    f = np.arange(9.0).reshape(3, 3)
    f[1, 2] = np.nan
    value, ok, _ = _sample(f, [5.0, 15.0, 20.0, 15.0], [0.0, 10.5, 5.0, -5.0],
                           glon, glat, False)
    assert ok.tolist() == [0, 0, 0, 1]
    assert value[:3].tolist() == [0.0, 0.0, 0.0]
    assert np.isfinite(value).all()


def test_rounding_sensitive_fixture():
    """Corner values and two records from ``default_rng(20261221)`` on an uneven
    periodic grid, 300 points and three sample weights ``alpha`` (0.3, 0.71,
    1/3): ``sample_latlon`` equals the test's own value bit for bit, space per
    record first, then ``(1 − alpha)·fa + alpha·fb``.  The fixture is sensitive
    to the order: blending time before space differs bitwise at some point, and
    so does applying ``wy`` inside and ``wx`` outside.

    Mutants: time blended before space -> red; ``wx``/``wy`` swapped in the
    expression -> red.
    """
    from kelp.numerics.stream_sampling import sample_latlon
    rng = np.random.default_rng(20261221)
    glon = np.sort(rng.uniform(0.0, 359.0, size=40))
    glon[0] = 0.0
    glat = np.sort(rng.uniform(-80.0, 80.0, size=25))
    fa = rng.normal(size=(25, 40)) * 7.3
    fb = rng.normal(size=(25, 40)) * 7.3
    grid = _grid(glon, glat, True)
    lon = rng.uniform(-180.0, 540.0, size=300)
    lat = rng.uniform(glat[0], glat[-1], size=300)
    time_first = space_swapped = 0
    for alpha in (0.3, 0.71, 1.0 / 3.0):
        values, ok = sample_latlon([fa], [fb], alpha, grid, lon, lat)
        assert ok.all()
        expected, tf, sw = [], [], []
        for lam, phi in zip(lon, lat):
            cell = _locate(float(lam), float(phi), glon, glat, True)
            va, vb = _value(fa, cell), _value(fb, cell)
            expected.append((1.0 - alpha) * va + alpha * vb)
            tf.append(_value((1.0 - alpha) * fa + alpha * fb, cell))
            sw.append((1.0 - alpha) * _value(fa, cell, "yx") + alpha * _value(fb, cell, "yx"))
        assert np.array_equal(_bits(values[0]), _bits(expected))
        time_first += int(np.sum(_bits(tf) != _bits(expected)))
        space_swapped += int(np.sum(_bits(sw) != _bits(expected)))
    assert time_first > 0 and space_swapped > 0


# ---------------------------------------------------------------------------
# 2. files and time
# ---------------------------------------------------------------------------

def test_files_time_and_join(tmp_path):
    """The combine of files and variables.

    - ``u10`` in two files (hours 0-5 and 6-11 of 2005-01-01), ``v10`` in two
      files lacking 05:00: refused naming ``v10``, the missing instant and the
      remedy (separate streams);
    - a list role ``[PhyChl, DiaChl]`` with ``DiaChl`` lacking 03:00: the same;
    - one variable in two files, ``hours since 1900-01-01`` and ``days since
      2005-01-01``: one strictly increasing hourly axis of 12 records;
    - two files overlapping at 04:00: refused naming both files and the stamp;
    - a file on another latitude set: refused (``u10: <file> is on another grid``);
    - under ``time_averaging: instant`` two files sharing 2005-01-02T00:00:
      refused naming both files and the stamp.

    Mutants: a coordinate merge with an outer join -> red (the missing record
    padded with NaN, no refusal); the cross-file order check removed -> red (the
    shared stamp passes).
    """
    u = _field(12, seed=1)
    _cf_file(tmp_path / "u10_a.nc", {"u10": u[:6]}, _hourly(0, 6))
    _cf_file(tmp_path / "u10_b.nc", {"u10": u[6:]}, _hourly(6, 6))
    v_hours = [h for h in range(12) if h != 5]
    _cf_file(tmp_path / "v10_a.nc", {"v10": u[[h for h in v_hours if h < 6]]},
             [h for h in v_hours if h < 6])
    _cf_file(tmp_path / "v10_b.nc", {"v10": u[6:]}, _hourly(6, 6))
    spec = _spec([tmp_path / "u10_*.nc", tmp_path / "v10_*.nc"], {"u10": "u10", "v10": "v10"})
    with pytest.raises(ValueError) as exc:
        _open(spec)
    msg = str(exc.value)
    assert msg.startswith(PREFIX)
    assert "variable 'v10' lacks 2005-01-01T05:00:00" in msg
    assert "variables at different cadences or with different records go into separate streams" in msg

    # a list role with one member missing a record
    _cf_file(tmp_path / "chl.nc", {"PhyChl": u[:6]}, _hourly(0, 6))
    _cf_file(tmp_path / "dia.nc", {"DiaChl": u[[0, 1, 2, 4, 5]]}, [0, 1, 2, 4, 5])
    spec = _spec([tmp_path / "chl.nc", tmp_path / "dia.nc"], {"chl": ("PhyChl", "DiaChl")})
    with pytest.raises(ValueError, match=r"variable 'DiaChl' lacks 2005-01-01T03:00:00.*"
                                         r"separate streams"):
        _open(spec)

    # two epochs, one axis
    p1 = _cf_file(tmp_path / "e1.nc", {"swr": u[:6]},
                  _hours_since_1900(0, 6), units="hours since 1900-01-01 00:00:00")
    p2 = _cf_file(tmp_path / "e2.nc", {"swr": u[6:]}, [h / 24.0 for h in range(6, 12)],
                  units="days since 2005-01-01")
    ds, grid = _open(_spec([p2, p1], {"swr": "swr"}))
    sv = _source_vars(ds)["swr"]
    assert sv.files == (p1, p2)
    assert len(sv.instants) == 12 and ds.sizes["time"] == 12
    for k, t in enumerate(sv.instants):
        assert abs(t - _dt(2005, 1, 1, k, calendar="standard")) <= timedelta(milliseconds=1)
    assert all(b > a for a, b in zip(sv.instants[:-1], sv.instants[1:]))
    from kelp.readers.cf_latlon import CfLatLonReader
    for k in (0, 5, 6, 11):
        rec = CfLatLonReader.read_stream_record(ds, k, grid, {"swr": ("swr",)}, None, ModeConfig())
        assert np.array_equal(rec["swr"], u[k])

    # overlapping files
    pa = _cf_file(tmp_path / "o_a.nc", {"swr": u[:6]}, _hourly(0, 6))
    pb = _cf_file(tmp_path / "o_b.nc", {"swr": u[4:10]}, _hourly(4, 6))
    with pytest.raises(ValueError) as exc:
        _open(_spec([pa, pb], {"swr": "swr"}, time_averaging="mean"))
    assert f"swr: {pa} and {pb} overlap at 2005-01-01T04:00:00; leave one of them out" in str(exc.value)

    # another grid
    pc = _cf_file(tmp_path / "g_a.nc", {"u10": u[:6]}, _hourly(0, 6))
    pd_ = _cf_file(tmp_path / "g_b.nc", {"u10": u[6:]}, _hourly(6, 6), lat=LAT3 + 0.5)
    with pytest.raises(ValueError, match=f"u10: {pd_} is on another grid"):
        _open(_spec([pc, pd_], {"u10": "u10"}))

    # a shared stamp under time_averaging: instant
    pe = _cf_file(tmp_path / "d_a.nc", {"swr": u[:2]}, [0.0, 24.0])
    pf = _cf_file(tmp_path / "d_b.nc", {"swr": u[2:4]}, [24.0, 48.0])
    with pytest.raises(ValueError) as exc:
        _open(_spec([pe, pf], {"swr": "swr"}, time_averaging="instant"))
    assert f"swr: {pe} and {pf} overlap at 2005-01-02T00:00:00; leave one of them out" in str(exc.value)


def _hours_since_1900(h0, n):
    base = cftime.date2num(cftime.datetime(2005, 1, 1, calendar="standard"),
                           "hours since 1900-01-01 00:00:00", calendar="standard")
    return [float(base) + h0 + k for k in range(n)]


def test_calendar_labels_2300(tmp_path):
    """A two-component stream in 2300 whose files carry ``standard`` (``u10``)
    and ``proleptic_gregorian`` (``v10``): one axis of 6 hourly records, both
    variables in ``proleptic_gregorian``, the instants of one variable minus the
    other's equal to zero; ``noleap`` with ``standard`` is refused naming both
    files and both calendars.

    Mutant: the calendar unification skipped -> red (cftime refuses the
    difference of dates in two calendars).
    """
    u = _field(6, seed=2)
    units = "hours since 2300-01-01 00:00:00"
    pu = _cf_file(tmp_path / "u.nc", {"u10": u}, _hourly(0, 6), units=units, calendar="standard")
    pv = _cf_file(tmp_path / "v.nc", {"v10": u}, _hourly(0, 6), units=units,
                  calendar="proleptic_gregorian")
    ds, _ = _open(_spec([pu, pv], {"u10": "u10", "v10": "v10"}))
    sv = _source_vars(ds)
    assert sv["u10"].calendar == sv["v10"].calendar == "proleptic_gregorian"
    for a, b in zip(sv["u10"].instants, sv["v10"].instants):
        assert a - b == timedelta(0)
    assert sv["u10"].source_labels[0] == "2300-01-01T00:00:00"
    pn = _cf_file(tmp_path / "n.nc", {"v10": u}, _hourly(0, 6), units=units, calendar="noleap")
    with pytest.raises(ValueError) as exc:
        _open(_spec([pu, pn], {"u10": "u10", "v10": "v10"}))
    msg = str(exc.value)
    assert "different calendars" in msg
    assert f"{pu} (standard)" in msg and f"{pn} (noleap)" in msg


def test_stamp_options_keep_source_stamps(tmp_path):
    """Monthly means stamped at the month start (``time_stamp: start``,
    ``time_window: calendar_month``), January to April 2005 in two files that
    also carry ``time_bnds``: the source stamps are the 1st of each month at
    00:00, the instants the window centres 2005-01-16T12:00, 2005-02-15T00:00,
    2005-03-16T12:00, 2005-04-16T00:00, the windows the calendar months, and no
    warning is issued (the bounds are never read).

    Mutant: the options resolved per variable by the bounds-reading resolver ->
    red (the override warning; the source stamps lost).
    """
    units = "days since 2005-01-01"
    starts = [0.0, 31.0, 59.0, 90.0]
    ends = [31.0, 59.0, 90.0, 120.0]
    f = _field(4, seed=4)
    paths = []
    for k, sl in enumerate((slice(0, 2), slice(2, 4))):
        bnds = np.stack([starts[sl], ends[sl]], axis=1)
        paths.append(_cf_file(tmp_path / f"m{k}.nc", {"chl": f[sl]}, starts[sl], units=units,
                              time_attrs={"bounds": "time_bnds"},
                              extra_vars={"time_bnds": (("time", "nv"), bnds, {"units": units}, None)}))
    spec = _spec(paths, {"chl": "chl"}, time_stamp="start", time_window="calendar_month")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds, _ = _open(spec)
    sv = _source_vars(ds)["chl"]
    std = "standard"
    assert list(sv.source_stamps) == [_dt(2005, m, 1, calendar=std) for m in (1, 2, 3, 4)]
    assert list(sv.instants) == [_dt(2005, 1, 16, 12, calendar=std), _dt(2005, 2, 15, calendar=std),
                                 _dt(2005, 3, 16, 12, calendar=std), _dt(2005, 4, 16, calendar=std)]
    assert sv.source_labels == ("2005-01-01T00:00:00", "2005-02-01T00:00:00",
                                "2005-03-01T00:00:00", "2005-04-01T00:00:00")
    assert sv.windows.shape == (4, 2)
    assert sv.windows[1, 0] == _dt(2005, 2, 1, calendar=std)
    assert sv.windows[1, 1] == _dt(2005, 3, 1, calendar=std)
    assert sv.calendar == "standard"


def test_stamp_option_stream_unifies_calendars_across_variables(tmp_path):
    """Hourly means stamped at the end of their hour (``time_stamp: end``,
    ``time_window: 1 h``), ``u10`` in ``standard``, ``v10`` in
    ``proleptic_gregorian``, 2005: one axis, both in ``proleptic_gregorian``,
    the first instant 2005-01-01T00:30 (the centre of the hour ending at
    01:00); ``u10`` in ``standard`` with ``v10`` in ``noleap``: refused with the
    calendar text naming both files and both calendars.

    Mutant: calendars unified per variable -> red (the second case fails with
    the missing-instant message instead).
    """
    u = _field(6, seed=5)
    pu = _cf_file(tmp_path / "u.nc", {"u10": u}, _hourly(1, 6), calendar="standard")
    pv = _cf_file(tmp_path / "v.nc", {"v10": u}, _hourly(1, 6), calendar="proleptic_gregorian")
    spec = _spec([pu, pv], {"u10": "u10", "v10": "v10"}, time_stamp="end", time_window="1 h")
    ds, _ = _open(spec)
    sv = _source_vars(ds)
    assert sv["u10"].calendar == sv["v10"].calendar == "proleptic_gregorian"
    assert sv["u10"].instants[0] == _dt(2005, 1, 1, 0, 30)
    assert sv["u10"].source_stamps[0] == _dt(2005, 1, 1, 1)
    assert ds.sizes["time"] == 6
    pn = _cf_file(tmp_path / "n.nc", {"v10": u}, _hourly(1, 6), calendar="noleap")
    spec = _spec([pu, pn], {"u10": "u10", "v10": "v10"}, time_stamp="end", time_window="1 h")
    with pytest.raises(ValueError) as exc:
        _open(spec)
    msg = str(exc.value)
    assert "its files use different calendars" in msg
    assert f"{pu} (standard)" in msg and f"{pn} (noleap)" in msg


# ---------------------------------------------------------------------------
# 3. refusals and levels
# ---------------------------------------------------------------------------

def _refusal_cases(tmp_path):
    f = _field(2)
    t = [0.0, 1.0]
    cases = []
    # 2-D coordinates
    lat2, lon2 = np.meshgrid(LAT3, LON4, indexing="ij")
    p = _write_nc(tmp_path / "curv.nc", {"time": 2, "y": 3, "x": 4},
                  {"time": (("time",), np.array(t), {"units": "hours since 2005-01-01"}, None),
                   "lat": (("y", "x"), lat2, {"units": "degrees_north",
                                              "standard_name": "latitude"}, None),
                   "lon": (("y", "x"), lon2, {"units": "degrees_east",
                                              "standard_name": "longitude"}, None),
                   "swr": (("time", "y", "x"), f, {}, None)})
    cases.append(("2d", p, {}, "2-D latitude or longitude coordinates"))
    # rotated pole
    p = _cf_file(tmp_path / "rot.nc", {"swr": f}, t, var_attrs={"swr": {"grid_mapping": "crs"}},
                 extra_vars={"crs": ((), np.int32(0),
                                     {"grid_mapping_name": "rotated_latitude_longitude"}, None)})
    cases.append(("rotated", p, {}, "grid_mapping 'rotated_latitude_longitude'"))
    # radians
    p = _cf_file(tmp_path / "rad.nc", {"swr": f}, t,
                 lon_attrs={"units": "radians", "standard_name": "longitude"})
    cases.append(("radians", p, {}, "in radians"))
    # one latitude
    p = _cf_file(tmp_path / "onelat.nc", {"swr": f[:, :1]}, t, lat=[0.0])
    cases.append(("one_lat", p, {}, "fewer than two latitudes"))
    # a size-2 expver
    p = _write_nc(tmp_path / "expver.nc", {"time": 2, "expver": 2, "lat": 3, "lon": 4},
                  {"time": (("time",), np.array(t), {"units": "hours since 2005-01-01"}, None),
                   "lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
                   "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
                   "swr": (("time", "expver", "lat", "lon"), np.stack([f, f], axis=1), {}, None)})
    cases.append(("expver", p, {}, "dimension 'expver' of size 2"))
    # a GRIB file
    p = tmp_path / "data.bin"
    p.write_bytes(b"GRIB" + bytes(40))
    cases.append(("grib", str(p), {}, "is a GRIB file; convert to NetCDF or Zarr first"))
    # a missing variable
    p = _cf_file(tmp_path / "miss.nc", {"ssr": f, "tp": f}, t)
    cases.append(("missing", p, {}, "variable 'swr' is in none of the files of the stream; "
                                    "present: ssr, tp"))
    # non-monotonic longitudes
    p = _cf_file(tmp_path / "nonmono.nc", {"swr": f}, t, lon=[0.0, 20.0, 10.0, 30.0])
    cases.append(("nonmonotonic", p, {}, "not monotonic"))
    return cases


def test_refusals(tmp_path):
    """Refused before any record is read, each message beginning with
    ``data.aux_streams.atmos:``: 2-D coordinates; a ``grid_mapping`` naming
    ``rotated_latitude_longitude``; longitudes in radians; one latitude; a
    size-2 ``expver``; a GRIB file; a missing variable (the present ones
    listed); non-monotonic longitudes.  At the read: a 3-D variable without
    ``level: top`` ("full 3-D sampling on a latitude-longitude stream is refused
    in this version"); ``level: top`` without a numeric vertical coordinate
    ("cannot tell the top level").  ``mesh.type: cf_latlon`` is refused ("cf_latlon
    reads auxiliary streams only").

    Mutant: each refusal removed -> red for its case (DID NOT RAISE or another
    message).
    """
    for case, path, kw, text in _refusal_cases(tmp_path):
        with pytest.raises(ValueError) as exc:
            _open(_spec([path], {"swr": "swr"}, **kw))
        assert str(exc.value).startswith(PREFIX), case
        assert text in str(exc.value), (case, str(exc.value))

    from kelp.readers.cf_latlon import CfLatLonReader
    f3 = np.random.default_rng(1).normal(size=(2, 3, 3, 4))
    lev = _write_nc(tmp_path / "lev.nc", {"time": 2, "plev": 3, "lat": 3, "lon": 4},
                    {"time": (("time",), np.array([0.0, 1.0]), {"units": "hours since 2005-01-01"}, None),
                     "plev": (("plev",), np.array([1000.0, 500.0, 10.0]), {}, None),
                     "lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
                     "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
                     "par": (("time", "plev", "lat", "lon"), f3, {}, None)})
    ds, grid = _open(_spec([lev], {"par": "par"}))
    with pytest.raises(ValueError, match="full 3-D sampling on a latitude-longitude stream is "
                                         "refused in this version"):
        CfLatLonReader.read_stream_record(ds, 0, grid, {"par": ("par",)}, None, ModeConfig())
    nocoord = _write_nc(tmp_path / "nocoord.nc", {"time": 2, "level": 3, "lat": 3, "lon": 4},
                        {"time": (("time",), np.array([0.0, 1.0]),
                                  {"units": "hours since 2005-01-01"}, None),
                         "lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
                         "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
                         "par": (("time", "level", "lat", "lon"), f3, {}, None)})
    ds, grid = _open(_spec([nocoord], {"par": "par"}))
    with pytest.raises(ValueError, match="cannot tell the top level"):
        CfLatLonReader.read_stream_record(ds, 0, grid, {"par": ("par",)}, "top", ModeConfig())

    from kelp.readers import get_reader, mesh_reader
    assert get_reader("cf_latlon") is CfLatLonReader and CfLatLonReader.stream_only
    with pytest.raises(ValueError, match="cf_latlon reads auxiliary streams only"):
        mesh_reader("cf_latlon")
    assert mesh_reader("fesom2") is get_reader("fesom2")


def test_mesh_type_cf_latlon_refused_by_info(tmp_path, capsys):
    """``kelp info`` on a configuration with ``mesh.type: cf_latlon`` prints the
    refusal on one line and exits 1 (no traceback, no "unknown mesh type").

    Mutant: the stream-only check removed -> red (the reader's missing
    ``load_mesh`` raises an AttributeError).
    """
    import yaml
    from kelp.cli.main import main
    cfg = {"mode": {"Fdrift2D": True, "time_dir": 1.0},
           "numerics": {"dt": 100.0, "integrator": "euler", "output_freq": 1},
           "mesh": {"type": "cf_latlon", "meshpath": str(tmp_path / "m.nc")},
           "data": {"ncinput": str(tmp_path / "d.nc"), "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": 3}}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert main(["info", str(path)]) == 1
    err = capsys.readouterr().err
    assert "cf_latlon reads auxiliary streams only" in err
    assert "unknown mesh type" not in err


@pytest.mark.parametrize("axis,values,top", [("plev", (1000.0, 500.0, 10.0), 2),
                                             ("depth", (5.0, 0.5, 50.0), 1)])
def test_level_top_smallest_abs(tmp_path, axis, values, top):
    """``level: top`` reads the level whose coordinate has the smallest absolute
    value: index 2 on a ``plev`` axis ``1000, 500, 10``, index 1 on a ``depth``
    axis ``5, 0.5, 50``; the record equals that level of the file.

    Mutant: the first level taken -> red (index 0).
    """
    from kelp.readers.cf_latlon import CfLatLonReader
    f3 = np.random.default_rng(11).normal(size=(2, 3, 3, 4))
    p = _write_nc(tmp_path / "lev.nc", {"time": 2, axis: 3, "lat": 3, "lon": 4},
                  {"time": (("time",), np.array([0.0, 1.0]), {"units": "hours since 2005-01-01"}, None),
                   axis: ((axis,), np.array(values), {}, None),
                   "lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
                   "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
                   "par": (("time", axis, "lat", "lon"), f3, {}, None)})
    ds, grid = _open(_spec([p], {"par": "par"}))
    assert grid.vertical is not None and grid.vertical[0] == axis
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"par": ("par",)}, "top", ModeConfig())
    assert np.array_equal(rec["par"], f3[1, top])


def test_list_role_summed_and_names(tmp_path):
    """A list role ``[PhyChl, DiaChl]`` is read as the elementwise sum (NaN where
    either is NaN); a time coordinate named by ``time_name`` and coordinates
    named by ``lon_name`` / ``lat_name`` without CF attributes are found.

    Mutant: only the first member read -> red.
    """
    from kelp.readers.cf_latlon import CfLatLonReader
    a = _field(3, seed=21)
    b = _field(3, seed=22)
    b[1, 0, 0] = np.nan
    p = _cf_file(tmp_path / "chl.nc", {"PhyChl": a, "DiaChl": b}, [0.0, 1.0, 2.0], time_dim="t",
                 lon_name="x", lat_name="y", lon_attrs={}, lat_attrs={})
    spec = _spec([p], {"chl": ("PhyChl", "DiaChl")}, time_name="t", lon_name="x", lat_name="y")
    ds, grid = _open(spec)
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"chl": ("PhyChl", "DiaChl")}, None,
                                            ModeConfig())
    expected = a[1] + b[1]
    assert np.isnan(rec["chl"][0, 0])
    assert np.array_equal(rec["chl"], expected, equal_nan=True)
    assert set(_source_vars(ds)) == {"PhyChl", "DiaChl"}


def test_surface_view():
    """``surface_view`` turns a 3-D mode into a 2-D view reading the surface row
    (``sigma_layer`` None): also for a depth-linear 3-D mode, which a 2-D mode
    cannot carry (``uv_vertical`` back to ``layer``)."""
    from kelp.readers.streams import surface_view
    mode = ModeConfig(Fdrift3D=True, uv_vertical="linear", sigma_layer=None, max_levels=20)
    view = surface_view(mode)
    assert (view.Fdrift3D, view.sigma_layer, view.uv_vertical, view.max_levels) == \
        (False, None, "layer", 20)
    assert mode.Fdrift3D and mode.uv_vertical == "linear"


# ---------------------------------------------------------------------------
# 4. review fixes: the wrap rule, folders, vertical axes, epochs, bounds,
#    and the paths no test held before
# ---------------------------------------------------------------------------

def test_regional_box_across_greenwich_closed_east_edge():
    """A regional grid ``linspace(-10.1, 0.3, 11)`` crossing 0 degrees east: a
    point exactly on the last longitude ``0.3`` has a value (``wx = 1``, that
    column's value), and a point exactly on each column has ``wx = 0`` and that
    column's value; a point already in ``[lon0, lon0 + 360)`` is never shifted.
    On a grid starting at 0 degrees the rule is bit for bit the plain
    ``lon0 + ((lon - lon0) % 360)``.

    Red before: ``lon0 + ((0.3 - lon0) % 360)`` rounds to ``0.3000000000000007``
    and the closed end gives no value (``ok = 0``).
    """
    glon = np.linspace(-10.1, 0.3, 11)
    glat = np.array([0.0, 10.0])
    f = 3.0 * glat[:, None] + np.arange(11.0)[None, :]
    value, ok, (i, i1, _, _, wx, _, _) = _sample(f, [glon[-1]], [5.0], glon, glat, False)
    assert ok.tolist() == [1]
    assert (i[0], i1[0], wx[0]) == (9, 10, 1.0)
    assert value[0] == 15.0 + 10.0
    value, ok, (i, _, _, _, wx, _, _) = _sample(f, glon[:-1], np.full(10, 5.0), glon, glat, False)
    assert ok.all() and np.all(wx == 0.0) and i.tolist() == list(range(10))
    assert value.tolist() == [15.0 + k for k in range(10)]
    rng = np.random.default_rng(5)
    g0 = np.arange(0.0, 360.0, 2.5)
    lam = rng.uniform(0.0, 360.0, size=500)
    lat = rng.uniform(0.0, 10.0, size=500)
    from kelp.numerics.stream_sampling import latlon_locate
    _, _, _, _, wx, _, ok = latlon_locate(lam, lat, g0, glat, True)
    plain = g0[0] + ((lam - g0[0]) % 360.0)
    cell = np.floor(plain / 2.5).astype(np.int64)
    assert ok.all()
    assert np.array_equal(_bits(wx), _bits((plain - g0[cell]) / 2.5))


def test_folder_with_static_file(tmp_path):
    """A forcing folder holding ``u10_2005.nc`` and a static ``land_mask.nc``
    (no time axis) opens: the static file carries none of the requested
    variables and is skipped before it is read as a stream file.  A folder
    holding only the static file is refused with the missing-variable message.

    Red before: ``cannot find the time axis of .../land_mask.nc``.
    """
    folder = tmp_path / "forcing"
    folder.mkdir()
    u = _field(3, seed=31)
    _cf_file(folder / "u10_2005.nc", {"u10": u}, [0.0, 1.0, 2.0])
    _write_nc(folder / "land_mask.nc", {"lat": 3, "lon": 4},
              {"lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
               "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
               "lsm": (("lat", "lon"), np.ones((3, 4)), {}, None)})
    from kelp.readers.cf_latlon import CfLatLonReader
    ds, grid = _open(_spec([folder], {"u10": "u10"}))
    assert list(ds.data_vars) == ["u10"]
    assert _source_vars(ds)["u10"].files == (str(folder / "u10_2005.nc"),)
    rec = CfLatLonReader.read_stream_record(ds, 2, grid, {"u10": ("u10",)}, None, ModeConfig())
    assert np.array_equal(rec["u10"], u[2])
    only = tmp_path / "static"
    only.mkdir()
    (folder / "land_mask.nc").rename(only / "land_mask.nc")
    with pytest.raises(ValueError) as exc:
        _open(_spec([only], {"u10": "u10"}))
    assert str(exc.value) == (PREFIX + "variable 'u10' is in none of the files of the stream; "
                              "present: lsm")


def test_vertical_axis_per_variable(tmp_path):
    """A stream holding a 2-D ``swr``, a 3-D ``par`` on a numeric ``depth`` axis
    and a 3-D ``chl`` on a ``lev`` axis without a coordinate: the grid records
    each 3-D variable's vertical dimension and its numeric values
    (``grid.verticals``; empty values for ``lev``), none for ``swr``, so a run
    can refuse a full 3-D role or ``level: top`` on ``chl`` before any output.
    The read keeps its own refusals.

    Red before: ``'LatLonGrid' object has no attribute 'verticals'``.
    """
    rng = np.random.default_rng(13)
    f2 = rng.normal(size=(2, 3, 4))
    f3 = rng.normal(size=(2, 3, 3, 4))
    g3 = rng.normal(size=(2, 2, 3, 4))
    p = _write_nc(tmp_path / "mixed.nc", {"time": 2, "depth": 3, "lev": 2, "lat": 3, "lon": 4},
                  {"time": (("time",), np.array([0.0, 1.0]), {"units": "hours since 2005-01-01"}, None),
                   "depth": (("depth",), np.array([5.0, 0.5, 50.0]), {}, None),
                   "lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
                   "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
                   "swr": (("time", "lat", "lon"), f2, {}, None),
                   "par": (("time", "depth", "lat", "lon"), f3, {}, None),
                   "chl": (("time", "lev", "lat", "lon"), g3, {}, None)})
    ds, grid = _open(_spec([p], {"swr": "swr", "par": "par", "chl": "chl"}))
    assert set(grid.verticals) == {"par", "chl"}
    assert grid.verticals["par"][0] == "depth"
    assert grid.verticals["par"][1].tolist() == [5.0, 0.5, 50.0]
    assert grid.verticals["chl"][0] == "lev" and grid.verticals["chl"][1].size == 0
    assert grid.vertical[0] == "depth"
    from kelp.readers.cf_latlon import CfLatLonReader
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"swr": ("swr",), "par": ("par",)},
                                            "top", ModeConfig())
    assert np.array_equal(rec["swr"], f2[1]) and np.array_equal(rec["par"], f3[1, 1])
    with pytest.raises(ValueError, match="cannot tell the top level"):
        CfLatLonReader.read_stream_record(ds, 0, grid, {"chl": ("chl",)}, "top", ModeConfig())
    with pytest.raises(ValueError, match="full 3-D sampling"):
        CfLatLonReader.read_stream_record(ds, 0, grid, {"par": ("par",)}, None, ModeConfig())


def test_pre_gregorian_epoch_with_later_stamps(tmp_path):
    """A ``standard`` file stamped against ``days since 0001-01-01`` (records on
    2005-01-01 and 02) and a ``proleptic_gregorian`` file against ``days since
    2005-01-03`` (01-03 and 01-04) form one stream: every decoded stamp lies
    after 1582-10-15, so both calendars count as one; the epoch is never read
    after decoding.  A ``standard`` file stamped in 1500 next to a proleptic one
    is still refused.

    Red before: ``its files use different calendars``.
    """
    std = "standard"
    n1 = cftime.date2num([_dt(2005, 1, 1, calendar=std), _dt(2005, 1, 2, calendar=std)],
                         "days since 0001-01-01", calendar=std)
    u = _field(4, seed=41)
    a = _cf_file(tmp_path / "a.nc", {"u10": u[:2]}, n1, units="days since 0001-01-01",
                 calendar=std)
    b = _cf_file(tmp_path / "b.nc", {"u10": u[2:]}, [0.0, 1.0], units="days since 2005-01-03",
                 calendar="proleptic_gregorian")
    ds, _ = _open(_spec([a, b], {"u10": "u10"}))
    sv = _source_vars(ds)["u10"]
    assert sv.calendar == "proleptic_gregorian"
    assert list(sv.source_stamps) == [_dt(2005, 1, d) for d in (1, 2, 3, 4)]
    n0 = cftime.date2num([_dt(1500, 1, 1, calendar=std)], "days since 0001-01-01", calendar=std)
    c = _cf_file(tmp_path / "c.nc", {"u10": u[:1]}, n0, units="days since 0001-01-01",
                 calendar=std)
    with pytest.raises(ValueError, match="its files use different calendars"):
        _open(_spec([c, b], {"u10": "u10"}))


@pytest.mark.parametrize("linked,bdim", [(True, "two"), (False, "nv")])
def test_bounds_variable_never_coordinate(tmp_path, linked, bdim):
    """``lon_bnds(x, <bdim>)`` and ``lat_bnds(y, <bdim>)`` with degree units,
    written before ``lon(x)`` and ``lat(y)``: the bounds are never taken as the
    coordinates — named by the coordinate's ``bounds`` attribute (on a vertex
    dimension of any name), or (without the attribute) 2-D with a bounds
    dimension (``nv``).  The grid is ``lon``, ``lat``.

    Red before: ``has 2-D latitude or longitude coordinates ('lon_bnds' ...)``.
    Mutants: the named or the shaped rule removed -> red for its case.
    """
    lon_b = np.stack([LON4 - 5.0, LON4 + 5.0], axis=1)
    lat_b = np.stack([LAT3 - 5.0, LAT3 + 5.0], axis=1)
    f = _field(2, seed=51)
    lon_attrs = {"units": "degrees_east", **({"bounds": "lon_bnds"} if linked else {})}
    lat_attrs = {"units": "degrees_north", **({"bounds": "lat_bnds"} if linked else {})}
    p = _write_nc(tmp_path / "bnds.nc", {"time": 2, "y": 3, "x": 4, bdim: 2},
                  {"lon_bnds": (("x", bdim), lon_b, {"units": "degrees_east"}, None),
                   "lat_bnds": (("y", bdim), lat_b, {"units": "degrees_north"}, None),
                   "time": (("time",), np.array([0.0, 1.0]), {"units": "hours since 2005-01-01"}, None),
                   "lon": (("x",), LON4, lon_attrs, None),
                   "lat": (("y",), LAT3, lat_attrs, None),
                   "u10": (("time", "y", "x"), f, {}, None)})
    from kelp.readers.cf_latlon import CfLatLonReader
    ds, grid = _open(_spec([p], {"u10": "u10"}))
    assert grid.lon.tolist() == LON4.tolist() and grid.lat.tolist() == LAT3.tolist()
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"u10": ("u10",)}, None, ModeConfig())
    assert np.array_equal(rec["u10"], f[1])


def test_descending_longitudes_flipped(tmp_path):
    """Longitudes ``30, 20, 10, 0`` (descending): the grid is flipped in
    longitude and every record with it; a sample equals the test's own
    bilinear value on the flipped record.

    Mutant: no longitude flip of the records -> red.
    """
    f = _field(2, seed=61)
    p = _cf_file(tmp_path / "desc.nc", {"swr": f}, [0.0, 1.0], lon=LON4[::-1])
    from kelp.readers.cf_latlon import CfLatLonReader
    from kelp.numerics.stream_sampling import sample_latlon
    ds, grid = _open(_spec([p], {"swr": "swr"}))
    assert grid.flip_lon and not grid.flip_lat and grid.lon.tolist() == LON4.tolist()
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"swr": ("swr",)}, None, ModeConfig())
    expected = f[1][:, ::-1]
    assert np.array_equal(rec["swr"], expected)
    values, ok = sample_latlon([rec["swr"]], None, 0.0, grid, np.array([12.5]), np.array([3.0]))
    assert ok.tolist() == [1]
    assert values[0][0] == _value(expected, _locate(12.5, 3.0, grid.lon, grid.lat, False))


def test_sample_latlon_no_value_in_any_field_or_record():
    """Two fields, the second with a NaN corner at the point's cell: no value
    for the point in either field (``ok = 0``, both values 0); two records, the
    second with that NaN: the blended value is 0, never ``(1 − α)·va``.

    Mutant: the zeroing of every value where any is missing removed -> red.
    """
    from kelp.numerics.stream_sampling import sample_latlon
    glon = np.array([0.0, 10.0, 20.0])
    glat = np.array([0.0, 10.0])
    grid = _grid(glon, glat, False)
    fa = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    fb = fa.copy()
    fb[1, 1] = np.nan
    lon, lat = np.array([5.0, 15.0]), np.array([5.0, 5.0])
    values, ok = sample_latlon([fa, fb], None, 0.0, grid, lon, lat)
    assert ok.tolist() == [0, 0]
    assert values[0].tolist() == [0.0, 0.0] and values[1].tolist() == [0.0, 0.0]
    values, ok = sample_latlon([fa], [fb], 0.25, grid, lon, lat)
    assert ok.tolist() == [0, 0] and values[0].tolist() == [0.0, 0.0]
    values, ok = sample_latlon([fa], [fa], 0.25, grid, lon, lat)
    assert ok.tolist() == [1, 1] and np.all(values[0] != 0.0)


def test_non_finite_points_have_no_value():
    """Points with a NaN or infinite longitude or latitude have no value
    (``ok = 0``, value 0) on a periodic and on a regional grid.

    Mutant: the finite-point guard of the locator removed -> red.
    """
    glat = np.array([-10.0, 0.0, 10.0])
    lon = [np.nan, np.inf, -np.inf, 5.0, 5.0, 5.0]
    lat = [0.0, 0.0, 0.0, np.nan, np.inf, -np.inf]
    for glon, periodic in ((np.arange(0.0, 360.0, 90.0), True), (np.array([0.0, 10.0]), False)):
        f = np.ones((3, glon.size))
        value, ok, _ = _sample(f, lon, lat, glon, glat, periodic)
        assert ok.tolist() == [0] * 6
        assert value.tolist() == [0.0] * 6


def test_time_offset_shifts_the_stamps(tmp_path):
    """``time_offset: +1 h`` with ``time_stamp: end``, ``time_window: 1 h`` on
    hourly stamps 01:00-03:00: the source stamps are the written ones plus one
    hour, the instants half an hour before them (the window centres).

    Mutant: the offset ignored by the combine -> red.
    """
    f = _field(3, seed=71)
    p = _cf_file(tmp_path / "off.nc", {"swr": f}, [1.0, 2.0, 3.0])
    ds, _ = _open(_spec([p], {"swr": "swr"}, time_stamp="end", time_window="1 h",
                        time_offset="+1 h"))
    sv = _source_vars(ds)["swr"]
    std = "standard"
    assert list(sv.source_stamps) == [_dt(2005, 1, 1, h, calendar=std) for h in (2, 3, 4)]
    assert list(sv.instants) == [_dt(2005, 1, 1, h, 30, calendar=std) for h in (1, 2, 3)]


@pytest.mark.parametrize("attrs", [{"axis": "T"}, {"standard_name": "time"}])
def test_time_axis_found_by_attribute(tmp_path, attrs):
    """A time dimension named ``t`` (not a known name, no ``time_name``) is found
    by its coordinate's ``axis: T`` or ``standard_name: time``.

    Mutant: ``axis: T`` not read -> red for that case.
    """
    f = _field(2, seed=81)
    p = _cf_file(tmp_path / "t.nc", {"swr": f}, [0.0, 1.0], time_dim="t", time_attrs=attrs)
    ds, _ = _open(_spec([p], {"swr": "swr"}))
    assert ds.sizes["time"] == 2


@pytest.mark.parametrize("attrs", [{"axis": "Z"}, {"positive": "down"}])
def test_vertical_axis_found_by_attribute(tmp_path, attrs):
    """A vertical dimension named ``k`` (not a known name) is taken as vertical
    by its coordinate's ``axis: Z`` or ``positive`` attribute; ``level: top``
    reads its level of smallest absolute value.

    Mutant: ``axis: Z`` or ``positive`` not read -> red for that case (the
    dimension refused as neither time, latitude, longitude nor vertical).
    """
    from kelp.readers.cf_latlon import CfLatLonReader
    f3 = np.random.default_rng(91).normal(size=(2, 3, 3, 4))
    p = _write_nc(tmp_path / "k.nc", {"time": 2, "k": 3, "lat": 3, "lon": 4},
                  {"time": (("time",), np.array([0.0, 1.0]), {"units": "hours since 2005-01-01"}, None),
                   "k": (("k",), np.array([10.0, 2.0, 30.0]), attrs, None),
                   "lat": (("lat",), LAT3, {"units": "degrees_north"}, None),
                   "lon": (("lon",), LON4, {"units": "degrees_east"}, None),
                   "par": (("time", "k", "lat", "lon"), f3, {}, None)})
    ds, grid = _open(_spec([p], {"par": "par"}))
    rec = CfLatLonReader.read_stream_record(ds, 1, grid, {"par": ("par",)}, "top", ModeConfig())
    assert np.array_equal(rec["par"], f3[1, 1])
