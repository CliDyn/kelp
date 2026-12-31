"""Streams of a model with fields on the nodes and the elements of the run's own mesh
(``readers/_node_streams.py``), read from FVCOM files."""
from __future__ import annotations

import netCDF4
import numpy as np
import pytest

from kelp.core.config import MeshConfig, ModeConfig, parse_aux_streams
from kelp.engine.units import check_units, units_class
from kelp.readers import get_reader
from kelp.readers.streams import source_vars
from tests import _surface_drift_synth as sd
from tests._fvcom_files import DT, M, Case, write
from tests.test_sigma_modules import generated  # noqa: F401  (the drivers run as plain Python)
from tests.test_sigma_modules import _run

ROLES = {"u10": "uwind_speed", "v10": "vwind_speed"}
ICE = {"u": "uuice", "v": "vvice", "conc": "aice", "volume": "vice"}
TWO_D, THREE_D = ModeConfig(Fdrift2D=True), ModeConfig(Fdrift2D=False, Fdrift3D=True)


def _spec(path, roles, reader="fvcom"):
    paths = [str(p) for p in path] if isinstance(path, list) else str(path)
    return parse_aux_streams({"own": {"reader": reader, "path": paths, "variables": roles,
                                      "time_averaging": "instant"}}, None)["own"]


def _open(path, roles, mode=TWO_D, vectors=("u10", "v10")):
    first = path[0] if isinstance(path, list) else path
    reader = get_reader("fvcom")
    mesh = reader.load_mesh(MeshConfig(type="fvcom", meshpath=str(first)), mode)
    spec = _spec(path, roles)
    ds = reader.open_stream(spec, mesh, mode, vector_roles=vectors)
    grid = reader.stream_grid(ds, spec, mesh, mode)
    return mesh, ds, lambda k, names=roles, level=None, **kw: reader.read_stream_record(ds, k, grid, names, level,
                                                                                       mode, **kw)


def _uneven(**kw):
    """A mesh whose triangles differ in size: the columns of nodes are squeezed to the west."""
    case = Case(nx=9, ny=7, **kw)
    case.lon = 0.08 * (case.lon / 0.08) ** 2
    return case


def _wind(case, east, north):
    lon, lat = case.lon[case.tri].mean(1), case.lat[case.tri].mean(1)
    for name, f in (("uwind_speed", east), ("vwind_speed", north)):
        case.extra[name] = ("time", "nele"), np.array([f(lon, lat, t) for t in case.t], float)
    return case


def _by_hand(case, values, active=None):
    """The mean over the elements around each node, weighted by their area, one node after the other."""
    x, y = case.lon * M * np.cos(np.deg2rad(case.lat)), case.lat * M
    area = np.array([0.5 * abs((x[b] - x[a]) * (y[c] - y[a]) - (x[c] - x[a]) * (y[b] - y[a])) for a, b, c in case.tri])
    out = np.zeros(case.lon.size)
    for n in range(case.lon.size):
        around = [e for e, t in enumerate(case.tri) if n in t and (active is None or active[e])]
        if around:
            out[n] = sum(area[e] * values[e] for e in around) / sum(area[e] for e in around)
    return out


def test_elements_become_nodes_by_area(tmp_path):
    """Mutants: the plain mean; the sum without its weights."""
    case = _wind(_uneven(), lambda x, y, t: 5.0 + 60.0 * x + t / DT, lambda x, y, t: -3.0 + 0 * x)
    _, _, read = _open(write(tmp_path / "a.nc", case), ROLES)
    got = read(2)
    np.testing.assert_allclose(got["u10"], _by_hand(case, case.extra["uwind_speed"][1][2]), rtol=1e-5)
    np.testing.assert_allclose(got["v10"], -3.0, rtol=1e-12)
    # a gradient of 60 m/s per degree: at a node inside the mesh the mean misses the value by less than
    # the gradient times the longest edge
    inside = (case.lon > 0.001) & (case.lon < 0.07) & (case.lat > 0.005) & (case.lat < 0.055)
    miss = np.abs(got["u10"] - (7.0 + 60.0 * case.lon))[inside]
    assert 1e-3 < miss.max() < 60.0 * 0.02


def test_fields_on_the_nodes_are_not_touched(tmp_path):
    """Mutants: a layer taken from the bed; the level cut left out."""
    case = _uneven()
    rng = np.random.default_rng(0)
    flat, layers = rng.random((4, case.lon.size)), rng.random((4, 4, case.lon.size))
    case.extra = {"short_wave": (("time", "node"), flat), "DIN": (("time", "siglay", "node"), layers)}
    path, roles = write(tmp_path / "a.nc", case), {"swr": "short_wave", "din": "DIN"}
    _, _, read = _open(path, roles)
    np.testing.assert_array_equal(read(1)["swr"], flat[1])
    np.testing.assert_array_equal(read(1)["din"], layers[1, 0])
    _, _, read = _open(path, roles, THREE_D)
    np.testing.assert_array_equal(read(3)["din"], layers[3])
    np.testing.assert_array_equal(read(3, level="top")["din"], layers[3, 0])


def _icy(case, cover, u):
    """Ice 0.5 m thick with the ``cover`` of the nodes, and the speed ``u`` of the elements as the model
    leaves it."""
    n_t = case.t.size
    stack = lambda a: np.repeat(np.asarray(a, float)[None], n_t, 0)
    case.extra.update(aice=(("time", "node"), stack(cover)), vice=(("time", "node"), stack(0.5 * cover)),
                      uuice=(("time", "nele"), stack(u)), vvice=(("time", "nele"), stack(-0.5 * u)))
    return case


def test_the_ice_edge_is_not_slowed_by_open_water(tmp_path):
    """The model sets the speed to 0 where an element has no ice.  Mutants: all elements in the mean; one
    node with ice is enough."""
    case = _uneven()
    cover = np.where(case.lon < 0.03, 0.9, 0.0)
    active = (cover[case.tri] > 0).sum(1) >= 2
    assert 0 < active.sum() < len(active)
    _, _, read = _open(write(tmp_path / "a.nc", _icy(case, cover, np.where(active, 0.2, 0.0))), ICE, vectors=())
    got = read(0, ice_guard=("conc", "u", "v", 1.0, 0.15), open_water_ok=("u", "v", "conc", "volume"))
    ice = cover > 0
    np.testing.assert_allclose(got["u"][ice], 0.2, rtol=1e-6)
    np.testing.assert_allclose(got["v"][ice], -0.1, rtol=1e-6)
    np.testing.assert_allclose(got["volume"], 0.5 * cover, rtol=1e-6)
    around = np.zeros(ice.size, bool)
    around[case.tri[active]] = True
    assert (got["u"][~around] == 0).all() and (~around).any()


def test_ice_at_rest_keeps_its_zero(tmp_path):
    """Landfast ice beside drifting ice: the elements at rest count.  Mutant: only elements that move."""
    case = _uneven()
    lonc = case.lon[case.tri].mean(1)
    u = np.where(lonc < 0.02, 0.0, 0.3)
    _, _, read = _open(write(tmp_path / "a.nc", _icy(case, 0 * case.lon + 0.95, u)), ICE, vectors=())
    got = read(0, ice_guard=("conc", "u", "v", 1.0, 0.15), open_water_ok=("u", "v", "conc", "volume"))
    np.testing.assert_allclose(got["u"], _by_hand(case, u), rtol=1e-5, atol=1e-12)
    assert ((got["u"] > 0.01) & (got["u"] < 0.29)).any()


@pytest.mark.parametrize("cover, thick, at_rest", [(0.0009, 0.5, False), (0.5, 1e-5, False), (0.5, 1e-3, True)])
def test_the_model_counts_ice_by_cover_and_mass(tmp_path, cover, thick, at_rest):
    """An element at rest beside a moving one counts from a cover of 0.001 and 0.01 kg/m2 on.  Mutants:
    without the limit of the cover; without that of the mass."""
    case = _uneven()
    west = case.lon < 0.03
    u = np.where((case.lon[case.tri] >= 0.03).all(1), 0.3, 0.0)
    _icy(case, np.where(west, cover, 0.9), u)
    case.extra["vice"] = ("time", "node"), np.repeat(np.where(west, thick, 0.45)[None], case.t.size, 0)
    _, _, read = _open(write(tmp_path / "a.nc", case), ICE, vectors=())
    got = read(0, ice_guard=("conc", "u", "v", 1.0, 0.15), open_water_ok=("u", "v", "conc", "volume"))
    edge = np.zeros(case.lon.size, bool)
    edge[case.tri[(case.lon[case.tri] >= 0.03).sum(1) == 1]] = True      # beside elements with two thin nodes
    edge &= case.lon >= 0.03
    assert edge.any()
    # elements with two nodes of the thick ice count in every case; with one, only where the west has ice
    by_mean = _by_hand(case, u, (case.lon[case.tri] >= 0.03).sum(1) >= (0 if at_rest else 2))
    np.testing.assert_allclose(got["u"][edge], by_mean[edge], rtol=1e-5)


def test_two_files_with_the_record_between_them_twice(tmp_path):
    """The model ends a file with the record the next one begins with.  Mutant: the record kept twice."""
    case = _wind(_uneven(n_times=6), lambda x, y, t: t / DT + 0 * x, lambda x, y, t: 0 * x)
    parts = [write(tmp_path / f"{n}.nc", case, records=r) for n, r in (("b", slice(0, 4)), ("a", slice(3, 6)))]
    _, ds, read = _open(parts, ROLES)
    assert ds.sizes["time"] == 6
    times = source_vars(ds)[0].instants
    assert [(t - times[0]).total_seconds() for t in times] == list(case.t)
    np.testing.assert_allclose([read(k)["u10"].mean() for k in range(6)], np.arange(6.0), atol=1e-6)


def test_speeds_along_the_axes_of_a_projection_are_turned(tmp_path):
    """x and y of the file turned by 30 degrees against east and north.  Mutants: not turned; turned after
    the mean with the numbers of another element."""
    a = np.deg2rad(30.0)
    case = Case()
    case = _wind(case, lambda x, y, t: 0 * x + 8.0 * np.cos(a), lambda x, y, t: 0 * x - 8.0 * np.sin(a))
    path = write(tmp_path / "a.nc", case, system="Cartesian")
    with netCDF4.Dataset(str(path), "a") as nc:
        east, north = case.lon * M, case.lat * M
        nc["x"][:], nc["y"][:] = np.cos(a) * east + np.sin(a) * north, -np.sin(a) * east + np.cos(a) * north
    _, _, read = _open(path, ROLES)
    got = read(0)
    np.testing.assert_allclose(got["u10"], 8.0, rtol=2e-3)
    np.testing.assert_allclose(got["v10"], 0.0, atol=2e-2)


@pytest.mark.parametrize("roles, extra, text", [
    ({"u10": "nothing", "v10": "vwind_speed"}, {}, "nothing"),
    ({"u10": "deep", "v10": "vwind_speed"}, {"deep": (("time", "siglay", "nele"), None)}, "deep .* has the dimensions"),
])
def test_what_cannot_be_read_is_refused(tmp_path, roles, extra, text):
    case = _wind(_uneven(), lambda x, y, t: 0 * x, lambda x, y, t: 0 * x)
    case.extra.update({k: (d, np.zeros((4, 4, len(case.tri)))) for k, (d, _) in extra.items()})
    with pytest.raises(ValueError, match=f"data.aux_streams.own: .*{text}"):
        _open(write(tmp_path / "a.nc", case), roles)


def test_files_of_another_mesh_are_refused(tmp_path):
    path = write(tmp_path / "a.nc", _wind(_uneven(), lambda x, y, t: 0 * x, lambda x, y, t: 0 * x))
    other = write(tmp_path / "b.nc", _wind(Case(nx=5), lambda x, y, t: 0 * x, lambda x, y, t: 0 * x))
    reader = get_reader("fvcom")
    mesh = reader.load_mesh(MeshConfig(type="fvcom", meshpath=str(path)), TWO_D)
    with pytest.raises(ValueError, match="data.aux_streams.own: .*the run's mesh"):
        reader.open_stream(_spec(other, ROLES), mesh, TWO_D)
    mesh.name = "fesom2"
    with pytest.raises(ValueError, match="data.aux_streams.own: .*mesh.type fvcom"):
        reader.open_stream(_spec(path, ROLES), mesh, TWO_D)


def test_the_units_of_the_model():
    assert units_class("meters s-1") == "m s-1"
    assert check_units("m s-1", [("uwind_speed", "meters s-1")], None, "data.aux_streams.own") == "meters s-1"


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
@pytest.mark.parametrize("three_d", [False, True])
def test_a_run_with_the_wind_of_the_model(tmp_path, three_d):
    """A steady wind from the files of the model moves a particle at the surface by its factor.
    Mutant: the gate of the streams closed for this reader."""
    case = _wind(Case(u=lambda x, y, s, t: 0 * x, n_times=4), lambda x, y, t: 0 * x + 10.0, lambda x, y, t: 0 * x - 4.0)
    path = write(tmp_path / "a.nc", case)
    with netCDF4.Dataset(str(path), "a") as nc:
        for name in ROLES.values():
            nc[name].units = "meters s-1"
    out = _run(tmp_path, "own", "fvcom", path, path, [[0.03, 0.03, 0.0]],
               {"windage": {"stream": "own", "wind_factor": 0.03}},
               streams={"own": {**sd.stream(path, ROLES), "reader": "fvcom", "time_averaging": "instant"}},
               three_d=three_d)
    seconds = 12 * 600.0
    np.testing.assert_allclose((out["lon"][0, -1] - 0.03) * M, 0.3 * seconds, rtol=1e-4)
    np.testing.assert_allclose((out["lat"][0, -1] - 0.03) * M, -0.12 * seconds, rtol=1e-4)
