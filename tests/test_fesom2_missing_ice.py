"""Missing values (NaN) in the sea ice of FESOM2 output.

Since 2026 the model writes a fill value in place of every number below 1e-30, so the exact zeros
of its ice (no ice in the averaging window, ice at rest at the coast and at the front of an ice
shelf) arrive as NaN.  Older output holds the zeros.  Both must give the same run, on every path
that reads the ice.

Each test names in its docstring the change of the source that turns it red.
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.readers import get_reader
from tests import _ice_strip as st
from tests import _iceberg_case as ib
from tests import _oil_case as oc
from tests._bitwise import assert_bitwise
from tests._fesom2_synth import grid_geometry, write_meshdiag

DAY, KM = st.DAY, st.KM
#: the strip: node columns every 2 km from 0 to 120 km, node rows at -3, -1, 1 and 3 km
END, SIDE = 120.0 * KM, 3.0 * KM
MESH = {"x_km": (0.0, 120.0)}
#: the fields whose exact zeros the model writes as missing; a thickness is none of them
ZEROS = ("a_ice", "m_ice", "uice", "vice")
#: what the version of the model that does so writes with every variable
WRITER = {"mesh": "fesom_mesh"}


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _conc(edge=lambda d: 60.0, gone=(), front=None, thick=0.9, thin=0.0):
    """Ice of ``thick`` (a fraction) west of the edge (km, a function of the day) and in the last
    20 km of the strip, ``thin`` elsewhere; on the days ``gone`` all of it is ``thin``.  None under
    the ice shelf west of ``front`` (km)."""
    def f(t, x, y):
        d = t / DAY
        ice = (x <= edge(d) * KM + 1.0) | (x >= END - 20.0 * KM)
        out = np.where(ice & (d not in gone), thick - 0.02 * d, thin)
        return out if front is None else np.where(x >= front * KM - 1.0, out, 0.0)
    return f


def _speed(conc, size, front=None):
    """The speed of the ice, exactly 0 at the coast, at the front and where the concentration is
    below 0.01, as in the model."""
    def f(t, x, y):
        rest = (np.abs(y) > SIDE - 1.0) | (x < 1.0) | (x > END - 1.0)
        if front is not None:
            rest |= x <= front * KM + 1.0
        there = (conc(t, x, y) >= 0.01) & ~rest
        return np.where(there, size * (1.0 + 0.1 * np.sin(t / DAY) + 0.01 * x / END), 0.0)
    return f


def _pure_file(tmp, strip_args, times, conc, front=None, percent=False, **fields):
    """Write the ice (with a speed to the north too) as the run's own output."""
    st.ice_file(Path(tmp) / "ocean.nc", st.strip_mesh(tmp, **strip_args), times,
                _speed(conc, 0.06, front), _written(conc, percent), _speed(conc, 0.0005, front),
                **fields)


def _written(conc, percent=False):
    """The concentration as the file holds it."""
    return (lambda t, x, y: 100.0 * conc(t, x, y)) if percent else conc


def _volume(conc):
    return lambda t, x, y: 1.5 * conc(t, x, y)


def _blank(path, names=ZEROS) -> int:
    """Rewrite the file as the model writes it since 2026: NaN for every 0 of the ice."""
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    n = 0
    for name in names:
        if name in ds:
            n += int((ds[name].values == 0.0).sum())
            ds[name] = ds[name].where(ds[name] != 0.0)
    ds.to_netcdf(path)
    return n


def _shelf(path, front):
    """Put an ice shelf over the elements west of ``front`` (km) into a mesh file."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    tri = ds["face_nodes"].values.astype(int) - 1
    under = ds["lon"].values[tri].mean(axis=1) * st.M < front * KM
    dim = ds["face_nodes"].dims[0]
    ds["ulevels"] = ((dim,), np.where(under, 2, 1).astype(np.int32))
    ds["nlevels"] = ((dim,), np.full(under.size, 3, dtype=np.int32))
    ds.to_netcdf(path)


def _same(got, want, what=""):
    assert set(got) == set(want)
    for name in want:
        assert_bitwise(got[name], want[name], f"{what} {name}")


# ---------------------------------------------------------------------------
# pure ice
# ---------------------------------------------------------------------------

#: in the pack; towards the ice edge; at the edge; between moving ice and the coast; in the element
#: in the corner of the strip that has all its nodes on the coast; beside the front at 20 km
SEEDS = [(30.0, 0.0), (55.0, 0.0), (61.0, 0.3), (40.0, 2.0), (119.5, -2.7), (21.0, 0.3)]
STEADY = {"dt": 6 * st.HOUR, "n_steps": 20}
#: a step a day that takes the record of its end, no blend of two records
RECORDS = {"dt": DAY, "n_steps": 5, "sections": {"numerics": {"temporal_interp": False}}}
#: a mean concentration of 0.005, too little for the model to give it a speed, where the next
#: record has 0.3 with a speed
THIN = {"edge": lambda d: 40.0 + 6.0 * d, "thick": 0.3, "thin": 0.005}
CASES = {
    "edge": ({}, STEADY),
    "edge, euler": ({}, {**STEADY, "integrator": "euler"}),
    "edge, rk4, window": ({}, {**STEADY, "integrator": "rk4",
                               "sections": {"numerics": {"prefetch_size": 3}}}),
    "edge, background": ({}, {**STEADY, "sections": {"numerics": {"prefetch_background": 1}}}),
    "edge, shared": ({}, {**STEADY, "shared": True}),
    "edge, rotated": ({}, {**STEADY, "mesh": {**MESH, "rotated": True}}),
    "front of an ice shelf": ({"front": 20.0}, STEADY),
    "edge moves": ({"edge": lambda d: 60.0 - 4.0 * d}, RECORDS),
    "a record without ice": ({"gone": (3.0,)}, RECORDS),
    "first records without ice": ({"gone": (0.0, 1.0)}, RECORDS),
    "edge moves, blended": ({"edge": lambda d: 60.0 - 4.0 * d}, STEADY),
    "edge advances, blended": ({"edge": lambda d: 40.0 + 6.0 * d}, STEADY),
    "a record without ice, blended": ({"gone": (3.0,)}, STEADY),
    "thin ice, blended": (THIN, STEADY),
    "thin ice, blended, percent": (THIN, {**STEADY, "percent": True}),
}


def _pure(tmp, blank, world, *, shared=False, sections=None, percent=False, **kw):
    conc, front = _conc(**world), world.get("front")
    sections = dict(sections or {})
    if shared:
        sections["numerics"] = {"shared_fields_dir": str(Path(tmp) / "cache"),
                                "shared_fields_generation": "g"}
    kw.setdefault("mesh", MESH)
    cfg = st.pure_case(tmp, u=_speed(conc, 0.06, front), conc=conc, x0=SEEDS, volume=_volume(conc),
                       module={"diagnostics": True, "conc_units": "%" if percent else "1"},
                       sections=sections, **kw)
    _pure_file(tmp, kw["mesh"], st.daily(6), conc, front, percent, volume=_volume(conc))
    if front is not None:
        _shelf(Path(tmp) / "mesh" / "fesom.mesh.diag.nc", front)
    if blank:
        assert _blank(Path(tmp) / "ocean.nc") > 100
        with xr.open_dataset(Path(tmp) / "ocean.nc", decode_times=False) as ds:
            ice = ds["a_ice"].values > 0
            assert np.isnan(ds["uice"].values[ice]).mean() > 0.4
    return st.run(cfg)


@pytest.mark.parametrize("case", CASES)
def test_pure_ice_equals_the_run_with_zeros(case, tmp_path):
    """The two outputs hold the same bits: at an ice edge, beside the coast and the front of an ice
    shelf, in the corner element, with a record without ice.  Much more than 5 % of the nodes with
    ice lie on the coast and have no speed.

    Mutants: the concentration left missing -> red; the speed left missing where the record has no
    ice, or less than 1 % -> red in the blended cases; the speed left missing at the coast -> red, at
    the front -> red there."""
    world, kw = CASES[case]
    want = _pure(tmp_path / "zero", False, world, **kw)
    got = _pure(tmp_path / "nan", True, world, **kw)
    if case == "edge":
        path = np.ptp(want.x_km, axis=1)
        assert path[0] > 5.0 and path[4] == 0.0               # the pack moves, the corner does not
        assert want.status[4, -1] == want.status[0, -1]       # and is still ice
        assert 0.3 < path[3] / path[0] < 0.7                  # slower towards the coast
        assert want.status[2, -1] != want.status[0, -1]       # out of the ice
    _same(got.t, want.t, f"{case}:")


@pytest.mark.parametrize("stream", [False, True], ids=["pure", "two_state"])
def test_a_thickness_stays_as_it_is(stream, tmp_path):
    """The thickness of the ice itself (``thickness_var``, role ``thickness``): a node without a
    value has none and stays out of the mean, so the thickness beside the edge is that of the ice.

    Mutant: the rule of the volume for the thickness -> red."""
    conc = _conc()

    def thickness(t, x, y):
        return np.where(conc(t, x, y) > 0, 2.0, np.nan)
    kw = dict(conc=conc, x0=[(60.5, 0.0)], n_steps=2, mesh=MESH, dt=st.HOUR, thickness=thickness)
    if stream:
        cfg = st.strip_case(tmp_path, ice_u=0.0, **kw, module={
            "diagnostics": True, "thickness_source": "thickness", "initial_state": "ice"})
        _blank(tmp_path / "ice.nc", ("a_ice",))
    else:
        cfg = st.pure_case(tmp_path, u=0.0, **kw, module={"diagnostics": True})
        _pure_file(tmp_path, MESH, st.daily(2), conc, thickness=thickness)
        _blank(tmp_path / "ocean.nc")
    np.testing.assert_allclose(st.run(cfg).t["ice_thick_max"], [2.0], rtol=1e-6)


def test_the_concentration_beside_one_ice_node(tmp_path):
    """The centre of an element with ice of 0.9 at one corner: 0.3 by hand, 0.9 with that corner
    alone.

    Mutant: the concentration left missing -> red."""
    def conc(t, x, y):
        return np.where((np.abs(x - 60.0 * KM) < 1.0) & (np.abs(y - 1.0 * KM) < 1.0), 0.9, 0.0)
    # the element (58, -1), (60, -1), (60, 1) km
    cfg = st.pure_case(tmp_path, u=0.0, conc=conc, x0=[(178.0 / 3.0, -1.0 / 3.0)], n_steps=1,
                       mesh=MESH, module={"diagnostics": True})
    _blank(tmp_path / "ocean.nc", ("a_ice",))
    np.testing.assert_allclose(st.run(cfg).t["ice_conc_release"], [0.3], rtol=1e-6)


# ---------------------------------------------------------------------------
# streams: two_state, iceberg, oil
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("world, percent", [
    ({}, False), ({"front": 20.0}, False), ({"gone": (3.0,)}, False), (THIN, False), (THIN, True)],
    ids=["edge", "front", "gone", "thin", "thin, percent"])
def test_two_state_equals_the_run_with_zeros(world, percent, tmp_path):
    """The ice as a stream, with its volume, in a run that changes between water and ice.

    Mutants: the stream read without the rules -> red; the front left out -> red there."""
    conc, front = _conc(**world), world.get("front")
    r = {}
    for name in ("zero", "nan"):
        cfg = st.strip_case(
            tmp_path / name, x0=SEEDS, n_steps=20, ocean_u=0.03, ice_u=_speed(conc, 0.06, front),
            ice_v=_speed(conc, 0.01, front), conc=_written(conc, percent), volume=_volume(conc),
            mesh=MESH,
            module={"diagnostics": True, "counts": True, "thickness_source": "volume",
                    "initial_state": "ice"},
            sections={"numerics": {"prefetch_background": 1}})
        if front is not None:
            _shelf(tmp_path / name / "mesh" / "fesom.mesh.diag.nc", front)
        if name == "nan":
            assert _blank(tmp_path / name / "ice.nc") > 100
        r[name] = st.run(cfg)
    assert (r["zero"].state == st.ICE).any() and (r["zero"].state == st.WATER).any()
    _same(r["nan"].t, r["zero"].t)


def test_iceberg_equals_the_run_with_zeros(tmp_path):
    """Bergs beside an ice edge with the drag and the lock of the ice and its volume in the
    strength, one of them in the element in the south-east corner.

    Mutant: the stream read without the rules -> red."""
    days = np.arange(0.0, 5.1, 1.0)
    sea = ib.ocean(tmp_path, days=days, three_d=False, u=0.05, v=0.02)
    lon0, lon1, lat0, lat1 = sea.lon.min(), sea.lon.max(), sea.lat.min(), sea.lat.max()

    def conc(d, lon, lat):
        return np.where((lon <= -50.5) | (lon > lon1 - 1.5), 0.95, 0.0)

    def u(d, lon, lat):
        coast = (lon == lon0) | (lon == lon1) | (lat == lat0) | (lat == lat1)
        return np.where((conc(d, lon, lat) > 0) & ~coast, 0.1 + 0.02 * np.sin(d), 0.0)

    seeds = [ib.row(lon, lat, 900, 700, 120) for lon, lat in
             ((-51.2, -65.0), (-52.0, -64.4), (-50.6, -65.2), (-53.4, -65.5),
              (lon1 - 0.25, lat0 + 0.1))]
    air = ib.wind(tmp_path, days, 5.0, 3.0)
    out = {}
    for name in ("zero", "nan"):
        folder = tmp_path / name
        folder.mkdir()
        ice = ib.ice(folder, sea, days, conc, u, lambda d, lo, la: 0.2 * u(d, lo, la),
                     lambda d, lo, la: 2.0 * conc(d, lo, la))
        if name == "nan":
            assert _blank(folder / "ice.nc") > 50
        out[name] = ib.run(ib.berg_config(folder, sea, seeds, {"atmos": air, "ice": ice},
                                          dt=6 * ib.HOUR, n_steps=16))
        del out[name]["log"], out[name]["warnings"]
    assert out["zero"]["berg_n_locked"].sum() > 0
    _same(out["nan"], out["zero"], "iceberg")


def test_oil_equals_the_run_with_zeros(tmp_path):
    """Oil beside an ice edge.

    Mutant: the stream read without the rules -> red."""
    files = oc.box(tmp_path, hours=12, three_d=False)
    mesh = get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(files.mesh)))
    lon, lat = np.unique(mesh.nodes_lon), np.unique(mesh.nodes_lat)
    edge, step = lon[lon.size // 2], lon[1] - lon[0]

    def conc(t, x, y):
        return np.where(x <= edge + 1e-9, 0.9, 0.0)

    def speed(t, x, y):
        inside = (x > lon[0]) & (x < lon[-1]) & (y > lat[0]) & (y < lat[-1])
        return np.where(inside, 0.1, 0.0) * (conc(t, x, y) > 0)

    seeds = [(edge + f * step, float(lat[lat.size // 2]) + 0.2 * step)
             for f in (-1.5, 0.2, 0.5, 0.8)]
    out = {}
    for name in ("zero", "nan"):
        ice = oc.add_ice(tmp_path / name, files, conc, speed,
                         lambda t, x, y: 0.2 * speed(t, x, y), hours=12)
        if name == "nan":
            assert _blank(tmp_path / name / "ice.nc") > 50
        oil = {"atmos_stream": "atmos", "ice_ramp": True, "ice_stream": "ice", "seed": 7,
               "temp_var": "temp", "salt_var": "salt", "f_max": 0.6, "pct_d": 18.0,
               "rho_kgm3": 890.0, "mu_pas": 0.08, "sigma_ow": 0.025}
        cfg = oc.spill_config(tmp_path / name, files, seeds, oil, n_steps=24,
                              aux={**oc.streams(files, "atmos"), "ice": ice})
        oc.tracked(cfg)
        out[name] = oc.arrays(tmp_path / name / "out.nc")
    assert not out["zero"]["oil_n_ice_invalid"].any()
    _same(out["nan"], out["zero"], "oil")


# ---------------------------------------------------------------------------
# sampled fields
# ---------------------------------------------------------------------------

SUMS = {"variables": ["a_ice"], "quantities": {"a_ice": {"quantum": 1e-6, "max": 1.0}},
        "grids": {"g": {"lonlat": {"lon": [0.0, 1.1, 0.1], "lat": [-0.1, 0.1, 0.1]}}},
        "items": [{"name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["a_ice"]}]}


def _sampled(folder, blank, how):
    """A run in the water (no module) that samples the ice; the ice is in the ocean file."""
    conc = _conc(edge=lambda d: 60.0 - 4.0 * d, gone=(3.0,))
    cfg = st.strip_case(folder, x0=[*SEEDS, (70.0, 0.0)], n_steps=20, ocean_u=0.05, sea_ice=False,
                        mesh=MESH, sections={"mode": {"sample_vars": ["a_ice"]},
                                             "numerics": {"sample_interp": how},
                                             "statistics": SUMS})
    strip = st.strip_mesh(folder, **MESH)
    with xr.open_dataset(folder / "ocean.nc", decode_times=False) as ds:
        ds = ds.load()
    ds["a_ice"] = (("time", "nod2"), np.stack([conc(float(t), strip.x, strip.y)
                                               for t in ds["time"].values]), WRITER)
    ds.to_netcdf(folder / "ocean.nc")
    if blank:
        assert _blank(folder / "ocean.nc") > 100
    return st.run(cfg)


@pytest.mark.parametrize("how", ["leastsq", "nearest", "barycentric", "idw"])
def test_a_sampled_concentration_equals_the_run_with_zeros(how, tmp_path):
    """``mode.sample_vars`` and ``statistics`` give 0 in open water and the same bits elsewhere.

    Mutant: the sampled field left missing -> red."""
    want, got = (_sampled(tmp_path / name, name == "nan", how) for name in ("zero", "nan"))
    assert (want.t["a_ice"][-1] == 0.0).all()
    _same(got.t, want.t, how)
    a, b = (r.statistics().items["m"] for r in (got, want))
    assert set(a.data_vars) == set(b.data_vars) and len(b.data_vars) > 1
    for name in b.data_vars:
        assert_bitwise(a[name].values, b[name].values, f"{how} statistics {name}")


# ---------------------------------------------------------------------------
# the read itself
# ---------------------------------------------------------------------------

LON, LAT, TRI = grid_geometry(9, 7, 0.0, 0.0, 0.1)
N, E = LON.size, len(TRI)
COAST = (LON < 0.05) | (LON > 0.75) | (LAT < 0.05) | (LAT > 0.55)
SHELF = LON[TRI - 1].mean(axis=1) < 0.2                       # elements under an ice shelf
FRONT = np.abs(LON - 0.2) < 0.01


def _mesh(folder, shelf=None):
    """The mesh as loaded; ``shelf``: with an ice shelf told by ``"elements"``, ``"nodes"``."""
    kw = {"ulevels": np.where(SHELF, 2, 1), "nlevels": np.full(E, 4)} if shelf == "elements" else {}
    path = write_meshdiag(Path(folder) / "fesom.mesh.diag.nc", "ugrid", geometry=(LON, LAT, TRI),
                          zbar=-np.array([0.0, 10.0, 20.0, 40.0]), **kw)
    if shelf:
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ds["ulevels_nod2D"] = (("nod2",), np.where(LON < 0.15, 2, 1).astype(np.int32))
        ds.to_netcdf(path)
    return get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(path)))


def _store(**fields):
    """Two records in memory, NaN everywhere but where ``fields`` say."""
    full = {n: np.broadcast_to(np.asarray(fields.get(n, np.nan), float), (2, N)).copy()
            for n in (*ZEROS, "ssh")}
    return xr.Dataset({n: (("time", "nod2"), a, WRITER) for n, a in full.items()},
                      coords={"time": ("time", np.array(["2000-01-01", "2000-01-02"],
                                                        dtype="datetime64[ns]"))})


def _read_pure(mesh, ds, *, floor=0.01, scale=1.0, **kw):
    reader = get_reader("fesom2")
    mode = SimpleNamespace(Fdrift3D=False, sigma_layer=None, var_u="uice", var_v="vice",
                           max_levels=None)
    return reader.read_velocities(
        ds, 1, mesh, mode, sample_vars=["a_ice", "m_ice"], **kw,
        ice=reader.ice_read_kwargs(conc_var="a_ice", floor=floor, scale=scale, thick_var="m_ice",
                                   thick_is_volume=True)["ice"])


@pytest.mark.parametrize("shelf", [None, "elements", "nodes"])
@pytest.mark.parametrize("single", [False, True], ids=["float64", "float32"])
def test_the_speed_of_the_ice(shelf, single, tmp_path):
    """Missing at the coast and in the elements under an ice shelf, those of its front included: 0.
    At any other node with ice it stays missing.  The store in memory keeps its NaN.

    Mutants: every missing speed set to 0 -> red; the nodes of the front left out -> red with a
    shelf; the zeros written into the store -> red."""
    mesh = _mesh(tmp_path, shelf)
    rest = COAST | ((LON < 0.25) if shelf else False)
    u = np.where(rest, np.nan, 0.1)
    gap = int(np.flatnonzero(~rest)[3])
    u[gap] = np.nan
    ds = _store(a_ice=0.8, uice=u, vice=-u)
    before = ds.copy(deep=True)
    vel = _read_pure(mesh, ds, velocity_float32=single)
    want = np.where(rest, 0.0, u).astype(np.float32 if single else np.float64)
    assert np.isnan(want).sum() == 1
    assert_bitwise(vel.u, want)
    assert_bitwise(vel.v, np.where(rest, 0.0, -u).astype(want.dtype))
    assert (vel.scalars["m_ice"] == 0.0).all()
    xr.testing.assert_identical(ds, before)


@pytest.mark.parametrize("scale", [1.0, 0.01], ids=["fraction", "percent"])
def test_the_speed_of_thin_ice(scale, tmp_path):
    """Off the coast a missing speed is 0 below a concentration of 1 %, whatever the floor of the
    run, and stays missing from 1 % on.

    Mutants: the limit taken as 0, from the floor, or without the units -> red."""
    mesh = _mesh(tmp_path)
    conc = np.full(N, 0.8)
    thin, limit = np.flatnonzero(~COAST)[[4, 9]]
    conc[thin], conc[limit] = 0.0099, 0.0101
    u = np.where(COAST, 0.0, 0.1)
    u[[thin, limit]] = np.nan
    for floor in (0.001, 0.15):
        vel = _read_pure(mesh, _store(a_ice=conc / scale, uice=u, vice=u), floor=floor, scale=scale)
        for a in (vel.u, vel.v):
            assert a[thin] == 0.0 and np.flatnonzero(np.isnan(a)).tolist() == [limit]
    # nothing but thin ice: no speed to miss
    _read_pure(mesh, _store(a_ice=0.005 / scale), floor=0.001, scale=scale)


def test_one_component_of_the_speed_missing(tmp_path):
    """Missing beside a value of the other component: 0.  Not where the record holds nothing of
    that component: it was not written.

    Mutants: a node without one component left out; without the look at the whole record -> red."""
    mesh = _mesh(tmp_path)
    u, v = np.where(COAST, np.nan, 0.1), np.where(COAST, np.nan, -0.2)
    no_u, no_v, none = np.flatnonzero(~COAST)[[2, 5, 8]]
    u[[no_u, none]], v[[no_v, none]] = np.nan, np.nan
    vel = _read_pure(mesh, _store(a_ice=0.8, uice=u, vice=v))
    assert (vel.u[no_u], vel.v[no_u], vel.u[no_v], vel.v[no_v]) == (0.0, -0.2, 0.1, 0.0)
    assert np.flatnonzero(np.isnan(vel.u) | np.isnan(vel.v)).tolist() == [none]
    from kelp.readers.fesom2 import _ice_speed
    got = _ice_speed(u, np.full(N, np.nan), np.full(N, 0.8), 1.0, mesh)[1]
    np.testing.assert_array_equal(np.isnan(got), ~COAST)


@pytest.mark.parametrize("marked", [True, False], ids=["fesom2", "another file"])
def test_the_sea_level_of_the_velocity_record(marked, tmp_path):
    """The sea level read with the velocity: a missing value of FESOM2 is 0 before two records are
    mixed in time; in a file without its mark it stays missing.

    Mutant: the array as stored -> red."""
    mesh = _mesh(tmp_path)
    ds = _store(a_ice=0.8, uice=0.1, vice=0.1, ssh=np.where(LON < 0.3, np.nan, 3.0))
    if not marked:
        ds["ssh"].attrs.clear()
    np.testing.assert_array_equal(_read_pure(mesh, ds).eta,
                                  np.where(LON < 0.3, 0.0 if marked else np.nan, 3.0))


def test_a_speed_missing_everywhere_under_ice_is_refused(tmp_path):
    """Ice without a speed at any node off the coast: the read stops and names the variables, the
    record and the count.  A record without ice is read.

    Mutant: the refusal removed -> red."""
    mesh = _mesh(tmp_path)
    vel = _read_pure(mesh, _store())
    assert (vel.scalars["a_ice"] == 0.0).all() and (vel.u[COAST] == 0.0).all()
    with pytest.raises(ValueError) as err:
        _read_pure(mesh, _store(a_ice=0.8))
    for part in ("'uice'", "'vice'", "2000-01-02", f"{int((~COAST).sum())} nodes", "'a_ice'"):
        assert part in str(err.value), (part, str(err.value))
    _read_pure(mesh, _store(a_ice=0.8), scale=0.01)           # percent: below the floor, no ice


def test_a_pure_run_without_speeds_stops(tmp_path):
    """The same in a run, before any output.

    Mutant: the refusal removed -> red."""
    cfg = st.pure_case(tmp_path, u=0.0, conc=_conc(), x0=30.0, n_steps=4, mesh=MESH)
    _blank(tmp_path / "ocean.nc")
    with pytest.raises(ValueError, match="the speed of the ice .* has no value in the record of"):
        st.run(cfg)
    assert not (tmp_path / "out.nc").exists()


def test_under_an_ice_shelf(tmp_path):
    """Under an ice shelf the concentration and the volume are 0; a sampled field stays missing.

    Mutants: ``ssh`` filled under the shelf -> red; the concentration left missing there -> red."""
    mesh = _mesh(tmp_path, "elements")
    under = mesh.metadata["node_first_layer"] > 0
    assert 0 < under.sum() < N
    vel = _read_pure(mesh, _store())
    assert (vel.scalars["a_ice"] == 0.0).all() and (vel.scalars["m_ice"] == 0.0).all()
    got = get_reader("fesom2").read_scalar_fields(_store(), 1, mesh, ["ssh", "a_ice"])
    for a in got.values():
        np.testing.assert_array_equal(np.isnan(a), under)
        assert (a[~under] == 0.0).all()


def test_a_field_with_layers_keeps_its_gaps(tmp_path):
    """In a sampled field with layers a missing value also marks the ground: it stays, in a 2-D run
    that reads one layer too.

    Mutant: the rule for every sampled field -> red."""
    mesh = _mesh(tmp_path)
    ds = xr.Dataset({"temp": (("time", "nz1", "nod2"), np.full((1, 3, N), np.nan), WRITER)})
    got = get_reader("fesom2").read_scalar_fields(ds, 0, mesh, ["temp"])["temp"]
    assert got.shape == (N,) and np.isnan(got).all()


def test_a_gap_of_another_file_stays_missing(tmp_path):
    """A sampled field without the mark of the model keeps its gaps: a temperature is not 0 there.
    The ice of a module needs no mark.

    Mutant: the rule for every file -> red."""
    mesh = _mesh(tmp_path)
    ds = _store(ssh=np.where(LON < 0.3, np.nan, 3.0))
    for name in ds.data_vars:
        ds[name].attrs.clear()
    read = get_reader("fesom2").read_scalar_fields
    np.testing.assert_array_equal(np.isnan(read(ds, 1, mesh, ["ssh"])["ssh"]), LON < 0.3)
    assert (read(ds, 1, mesh, ["a_ice"], ice_names=("a_ice",))["a_ice"] == 0.0).all()


def test_a_record_the_file_does_not_have_stays_missing(tmp_path):
    """A file with fewer records than the velocities: the records it lacks are no zeros.

    Mutant: the mark kept in the padded field -> red."""
    from kelp.readers import _align_onto_time_axis
    mesh = _mesh(tmp_path)
    ds = _store(ssh=3.0)
    part = _align_onto_time_axis(ds["ssh"], ds["a_ice"].isel(time=[0]), "a_ice",
                                 allow_missing=True)
    got = get_reader("fesom2").read_scalar_fields(xr.Dataset({"a_ice": part}), 1, mesh, ["a_ice"])
    assert np.isnan(got["a_ice"]).all() and ds["a_ice"].attrs == WRITER


def test_kelp_info_with_a_first_record_without_ice(tmp_path):
    """``kelp info`` on output whose first records hold no ice, missing everywhere: the units come
    from the first record with ice, and the text is that of the output with zeros.

    Mutant: a refusal of a record without any value -> red."""
    from kelp.cli.main import main
    conc = _conc(gone=(0.0, 1.0))
    text = {}
    for name in ("zero", "nan"):
        cfg = st.pure_case(tmp_path / name, u=0.0, conc=conc, x0=SEEDS, n_steps=20, mesh=MESH)
        _pure_file(tmp_path / name, MESH, st.daily(6), conc)
        if name == "nan":
            _blank(tmp_path / name / "ocean.nc")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            with contextlib.suppress(SystemExit):
                main(["info", str(cfg)])
        text[name] = re.sub(r"\(\d+\.\d+s\)", "", out.getvalue().replace(str(tmp_path / name), ""))
    assert "at record 2" in text["zero"], text["zero"]
    assert text["nan"] == text["zero"]
