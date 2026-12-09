"""Point-major statistics inputs and the per-step field values shared by items.

A lon-lat field of several entries and a label map of several layers are held
point-major (the entries / layers of one cell side by side).  Every value is
compared bit for bit with the layer-major rule it replaces: the bilinear kernel
on one entry's ``(nlat, nlon)`` array, and the label gather ``ext[:, cell]``.
``StepView.field_end`` evaluates every entry of a field once per particle and
step; items naming the same field read the same values, equal to
``FieldInput.at``.

Synthetic arrays and files in ``tmp_path`` only.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pytest
import xarray as xr

from kelp.core.particles import ParticleState
from kelp.statistics import fields as F
from kelp.statistics.base import StepView
from kelp.statistics.config import FieldSpec, GridSpec
from kelp.statistics.fields import FieldInput, bilinear, load_field
from kelp.statistics.grids import Labels, build_grid

try:
    import numba
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False

#: A full turn of longitude at 0.5 degrees, centres -179.75 ... 179.75.
FULL_TURN = ((-180.0, 180.0, 0.5), (-70.0, -50.0, 0.5))
#: A regional grid: 40 x 40 cells of 0.5 degrees.
REGIONAL = ((-60.0, -40.0, 0.5), (-70.0, -50.0, 0.5))


def _thread_counts() -> Tuple[int, ...]:
    if not _HAVE_NUMBA:
        return (1,)
    cap = int(numba.config.NUMBA_NUM_THREADS)
    return tuple(t for t in (1, 2, 3) if t <= cap)


def _with_threads(n_threads: int, fn):
    if not _HAVE_NUMBA:
        return fn()
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(n_threads)
        return fn()
    finally:
        numba.set_num_threads(before)


def _grid(name, lon, lat):
    return build_grid(GridSpec(name, "lonlat", lon=tuple(lon), lat=tuple(lat)))


def _entries(grid, n_e: int, seed: int, dtype=np.float32) -> np.ndarray:
    """``(n_e, nlat, nlon)`` values with NaN cells (a different set per entry)."""
    rng = np.random.default_rng(seed)
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    LON, LAT = np.meshgrid(lon_c, lat_c)
    out = np.stack([np.cos(np.deg2rad(LON) * (1 + e)) + 0.01 * LAT * e
                    + rng.normal(0.0, 0.1, LON.shape) for e in range(n_e)]).astype(dtype)
    for e in range(n_e):
        hole = rng.random(LON.shape) < 0.03
        out[e][hole] = np.nan
    return out


def _positions(grid, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Positions inside and around the grid, every longitude branch, the seam,
    exact cell centres, a NaN and an infinity."""
    rng = np.random.default_rng(seed)
    lon_c, lat_c = grid.lon_centres(), grid.lat_centres()
    lon = rng.uniform(-540.0, 540.0, n)
    lat = rng.uniform(lat_c[0] - 1.0, lat_c[-1] + 1.0, n)
    lon[:6] = [179.75, 179.9, -180.0, lon_c[7], np.nan, 10.0]
    lat[:6] = [-60.0, -55.0, -69.75, lat_c[5], -60.0, np.inf]
    return lon, lat


def _ref_at(data: np.ndarray, grid, e: int, lon, lat, mask=None) -> np.ndarray:
    """The rule before the point-major layout: the bilinear kernel on entry ``e``."""
    return bilinear(np.ascontiguousarray(data[e]), grid.lon_centres(), grid.lat_centres(),
                    grid.full_turn, lon, lat, mask)


# ---------------------------------------------------------------------------
# FieldInput: point-major values equal the layer-major kernel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("box", [FULL_TURN, REGIONAL], ids=["full_turn", "regional"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_point_major_field_equals_the_layer_major_kernel(box, dtype):
    g = _grid("g", *box)
    data = _entries(g, 5, seed=1, dtype=dtype)
    f = FieldInput("f", g, data)
    assert f.data.shape == data.shape and f.data.dtype == data.dtype
    assert np.array_equal(f.data, data, equal_nan=True) and not f.data.flags.writeable
    assert f.nbytes == data.nbytes and f.n_entries == 5
    lon, lat = _positions(g, 3000, seed=2)
    mask = np.random.default_rng(3).random(lon.size) < 0.7
    idx = np.flatnonzero(mask)
    for n_threads in _thread_counts():
        def run():
            out = np.full((5, lon.size), -7.0)
            f.entries_at(lon, lat, idx, out)
            return [f.at(e, lon, lat, mask) for e in range(5)], out
        got, allv = _with_threads(n_threads, run)
        for e in range(5):
            want = _ref_at(data, g, e, lon, lat, mask)
            assert got[e].tobytes() == want.tobytes()
            assert allv[e, idx].tobytes() == want[idx].tobytes()
            assert np.all(allv[e, ~mask] == -7.0)          # columns outside idx untouched


def test_pick_at_takes_one_entry_per_position():
    g = _grid("g", *FULL_TURN)
    data = _entries(g, 4, seed=4)
    f = FieldInput("f", g, data)
    lon, lat = _positions(g, 1000, seed=5)
    ent = np.random.default_rng(6).integers(-1, 4, lon.size)
    got = f.pick_at(lon, lat, ent)
    for e in range(4):
        m = ent == e
        assert got[m].tobytes() == _ref_at(data, g, e, lon[m], lat[m]).tobytes()
    assert np.isnan(got[ent < 0]).all()
    with pytest.raises(IndexError):
        f.pick_at(lon[:3], lat[:3], np.array([0, 4, 1]))


def test_point_major_input_is_taken_as_it_is():
    g = _grid("g", *REGIONAL)
    data = _entries(g, 3, seed=7)
    pm = np.ascontiguousarray(np.moveaxis(data, 0, 2))
    a = FieldInput("f", g, data)
    b = FieldInput("f", g, pm, point_major=True)
    assert np.array_equal(a.data, b.data, equal_nan=True)
    lon, lat = _positions(g, 500, seed=8)
    for e in range(3):
        assert a.at(e, lon, lat).tobytes() == b.at(e, lon, lat).tobytes()


def test_load_field_streams_the_entries_into_the_point_major_array(tmp_path):
    g = _grid("g", *REGIONAL)
    data = _entries(g, 4, seed=9)
    path = tmp_path / "f.nc"
    xr.Dataset({"zos": (("field", "lat", "lon"), data)},
               coords={"lon": g.lon_centres(), "lat": g.lat_centres()}).to_netcdf(
        path, encoding={"zos": {"scale_factor": 1e-4, "add_offset": 0.5, "dtype": "int16",
                                "_FillValue": -32768}})
    f = load_field(FieldSpec("f", "g", str(path), "zos"), g)
    with xr.open_dataset(path, decode_times=False, mask_and_scale=True) as ds:
        want = np.asarray(ds["zos"].values)
    assert f.data.dtype == want.dtype
    assert f.data.tobytes() == np.ascontiguousarray(want).tobytes()
    # a field without the field dim keeps one entry
    xr.Dataset({"zos": (("lat", "lon"), data[0])},
               coords={"lon": g.lon_centres(), "lat": g.lat_centres()}).to_netcdf(
        tmp_path / "f1.nc")
    f1 = load_field(FieldSpec("f", "g", str(tmp_path / "f1.nc"), "zos"), g)
    assert f1.n_entries == 1 and np.array_equal(f1.data[0], data[0], equal_nan=True)


# ---------------------------------------------------------------------------
# Labels: point-major gather equals ext[:, cell]
# ---------------------------------------------------------------------------

def _ref_labels_at(data: np.ndarray, cell) -> np.ndarray:
    n_layers, n_cells = data.shape
    ext = np.empty((n_layers, n_cells + 1), dtype=np.int32)
    ext[:, :n_cells] = data
    ext[:, n_cells] = -1
    return ext[:, np.asarray(cell)]


@pytest.mark.parametrize("n_layers", [1, 3, 17])
def test_point_major_labels_equal_the_layer_major_gather(n_layers):
    rng = np.random.default_rng(10)
    n_cells = 50_000
    data = rng.integers(-1, 40, (n_layers, n_cells)).astype(np.int64)
    lab = Labels("l", "g", data)
    assert lab.data.dtype == np.int32 and lab.data.shape == (n_layers, n_cells)
    assert np.array_equal(lab.data, data) and not lab.data.flags.writeable
    assert lab.nbytes == n_layers * (n_cells + 1) * 4
    assert lab.n_labels == int(data.max()) + 1
    cell = rng.integers(-1, n_cells, 20_000).astype(np.int32)
    cell[:3] = [-1, 0, n_cells - 1]
    for n_threads in _thread_counts():
        got = _with_threads(n_threads, lambda: lab.at(cell))
        want = _ref_labels_at(data, cell)
        assert got.dtype == np.int32 and got.flags.c_contiguous
        assert got.shape == want.shape and np.array_equal(got, want)
    for c in (np.array(7), np.array([[3, -1], [5, 9]]), cell.astype(np.int64),
              np.array([], dtype=np.int64)):
        assert np.array_equal(lab.at(c), _ref_labels_at(data, np.asarray(c, dtype=np.int64)))


# ---------------------------------------------------------------------------
# StepView: one evaluation per particle and step, shared by the items
# ---------------------------------------------------------------------------

def _state(lon, lat) -> ParticleState:
    n = lon.shape[0]
    return ParticleState(lon=np.asarray(lon, dtype=np.float64),
                         lat=np.asarray(lat, dtype=np.float64), z=np.zeros(n),
                         status=np.zeros(n, dtype=np.int8),
                         nearest_node=np.full(n, -1, dtype=np.int32))


class _Counting:
    """A FieldInput whose ``entries_at`` counts the particles it evaluates."""

    def __init__(self, f: FieldInput):
        self._f = f
        self.name = f.name
        self.n_entries = f.n_entries
        self.evaluated = 0

    def entries_at(self, lon, lat, idx, out):
        self.evaluated += int(np.asarray(idx).size)
        self._f.entries_at(lon, lat, idx, out)

    def pick_at(self, lon, lat, entry):
        return self._f.pick_at(lon, lat, entry)


def test_field_end_equals_at_and_evaluates_each_particle_once():
    g = _grid("g", *FULL_TURN)
    data = _entries(g, 6, seed=11)
    f = FieldInput("f", g, data)
    lon0, lat0 = _positions(g, 4000, seed=12)
    lon1, lat1 = _positions(g, 4000, seed=13)
    view = StepView(3, None, _state(lon0, lat0), _state(lon1, lat1), lon0, lat0, lon1, lat1)
    cf = _Counting(f)
    rng = np.random.default_rng(14)
    m1 = rng.random(lon1.size) < 0.5
    m2 = rng.random(lon1.size) < 0.5
    for e in range(6):                       # one item's loop over the entries
        assert view.field_end(cf, e, m1).tobytes() == f.at(e, lon1, lat1, m1).tobytes()
    assert cf.evaluated == int(m1.sum())
    for e in (5, 0, 2):                      # a second item with another mask
        assert view.field_end(cf, e, m2).tobytes() == f.at(e, lon1, lat1, m2).tobytes()
    assert cf.evaluated == int((m1 | m2).sum())
    sel = np.flatnonzero(rng.random(lon1.size) < 0.3)
    ent = rng.integers(-1, 6, sel.size)
    got = view.field_end_pick(cf, sel, ent)
    want = np.full(sel.size, np.nan)
    for e in range(6):
        m = ent == e
        want[m] = f.at(e, lon1, lat1)[sel[m]]
    assert got.tobytes() == want.tobytes()
    assert cf.evaluated == int((m1 | m2).sum())     # picks evaluate nothing into the cache
    with pytest.raises(IndexError):
        view.field_end(cf, 6, m1)


def test_field_end_pick_without_held_values_evaluates_alone():
    g = _grid("g", *REGIONAL)
    data = _entries(g, 3, seed=15)
    f = FieldInput("f", g, data)
    lon1, lat1 = _positions(g, 800, seed=16)
    view = StepView(0, None, _state(lon1, lat1), _state(lon1, lat1), lon1, lat1, lon1, lat1)
    cf = _Counting(f)
    sel = np.arange(0, 800, 3)
    ent = np.arange(sel.size) % 4 - 1
    got = view.field_end_pick(cf, sel, ent)
    assert cf.evaluated == 0
    assert got.tobytes() == f.pick_at(lon1[sel], lat1[sel], ent).tobytes()


class _CountingPicks(_Counting):
    """Counts the positions ``pick_at`` evaluates as well."""

    def __init__(self, f: FieldInput):
        super().__init__(f)
        self.picked = 0

    def pick_at(self, lon, lat, entry):
        self.picked += int(np.asarray(entry).size)
        return self._f.pick_at(lon, lat, entry)


@pytest.mark.parametrize("held", [False, True])
def test_a_second_pick_of_the_same_entries_takes_the_kept_values(held):
    # two age_moments items on one field and age pick the same entries of the
    # same particles in a step: one evaluation (RED before the pick cache:
    # "assert 2 * n == n")
    g = _grid("g", *REGIONAL)
    data = _entries(g, 3, seed=19)
    f = FieldInput("f", g, data)
    lon1, lat1 = _positions(g, 600, seed=20)
    view = StepView(0, None, _state(lon1, lat1), _state(lon1, lat1),
                    lon1, lat1, lon1, lat1, shared_picks=("f",))
    cf = _CountingPicks(f)
    if held:                                  # a field_events item took some particles
        view.field_end(cf, 0, np.arange(600) < 150)
    sel = np.arange(0, 600, 2)
    ent = np.arange(sel.size) % 4 - 1
    first = view.field_end_pick(cf, sel, ent)
    n = cf.picked
    second = view.field_end_pick(cf, sel, ent)
    assert cf.picked == n
    want = f.pick_at(lon1[sel], lat1[sel], ent)
    assert first.tobytes() == want.tobytes() and second.tobytes() == want.tobytes()
    # another entry for some of them: those are evaluated again, the rest kept
    ent2 = ent.copy()
    ent2[:10] = (ent2[:10] + 2) % 3
    third = view.field_end_pick(cf, sel, ent2)
    assert third.tobytes() == f.pick_at(lon1[sel], lat1[sel], ent2).tobytes()
    assert cf.picked - n <= 10


def test_configured_age_moments_share_the_end_positions(tmp_path, monkeypatch):
    import xarray as xr
    from kelp.tracking import run_tracking
    from tests._stats_synth import case_2d_config

    axis = np.arange(3.25, 7, .5)
    _, lat = np.meshgrid(axis, axis)
    field_path = tmp_path / "field.nc"
    xr.Dataset({"f": (("field", "lat", "lon"), np.stack([lat - 5, lat - 5.25]))},
               coords={"lat": axis, "lon": axis}).to_netcdf(field_path)
    item = {"name": "a", "type": "age_moments", "across": "f", "ages_days": [1 / 24]}
    cfg = case_2d_config(tmp_path, n_steps=1, statistics={
        "trajectories": "none",
        "grids": {"g": {"lonlat": {"lon": [3, 7, .5], "lat": [3, 7, .5]}}},
        "fields": {"f": {"grid": "g", "file": str(field_path), "var": "f"}},
        "quantities": {"f": {"quantum": .001, "max": 10}},
        "items": [item, dict(item, name="b")],
    })
    original = FieldInput.pick_at
    picks = []

    def pick(field, lon, lat, entry):
        picks.append(len(entry))
        return original(field, lon, lat, entry)

    monkeypatch.setattr(FieldInput, "pick_at", pick)
    run_tracking(cfg)
    assert picks == [6]


def test_compiled_entry_kernels_equal_their_python_rule():
    """The compiled point-major kernels and the Python fallback rule agree."""
    g = _grid("g", *FULL_TURN)
    data = _entries(g, 3, seed=17)
    f = FieldInput("f", g, data)
    lon, lat = _positions(g, 300, seed=18)
    py = getattr(F._bilinear_at, "py_func", F._bilinear_at)
    for e in range(3):
        want = np.array([py(np.ascontiguousarray(data[e]), g.lon_centres(), g.lat_centres(),
                            True, x, y) for x, y in zip(lon, lat)])
        assert f.at(e, lon, lat).tobytes() == want.tobytes()
