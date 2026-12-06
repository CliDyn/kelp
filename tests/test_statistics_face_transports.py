"""In-run statistics: the ``face_transports`` item.

Signed crossings of the faces of a lon-lat grid (``east``, ``north``,
``down``), the vertical bin of a horizontal face, the ``by`` keys, the
crossings without a face (``outside``), the weight twins, the headroom and
the store layout.

Most tests drive a set by hand (``begin``, then ``update`` with hand-made
pre-step and post-hook states), so every expected face follows from the rule
alone: :func:`_hand` begins a set on ``case_2d`` or ``case_3d`` and
:func:`_move` applies one step.  Random steps never meet a grid corner, so
the identity test also holds steps aimed exactly through corners (a
meridian, a parallel and a depth edge at one step fraction), the same moved
by one unit in the last place, ends on edges and steps across the seam.  The
run-level tests use ``case_2d`` with a constant eastward flow.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import kelp.statistics.item_types  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics import face_walk as FW
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

DEPTH = [0.0, 50.0, 200.0, 500.0, 1000.0]
#: A 1-degree full-turn grid from 0, a 2-degree full-turn grid from -180, a
#: regional grid 0-4 E x 0-4 N, and the 0.5-degree grid over the 2-D mesh.
GRIDS = {"g1": {"lonlat": {"lon": [0, 360, 1], "lat": [-90, 90, 1]}},
         "g2": {"lonlat": {"lon": [-180, 180, 2], "lat": [-90, 90, 2]}},
         "r": {"lonlat": {"lon": [0, 4, 1], "lat": [0, 4, 1]}},
         "m": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
SIGN_CONVENTION = (
    "east, north, down: +1 per crossing toward larger longitude, latitude, depth and -1 per "
    "crossing the other way, in physical time, also in a backward run (the weight twins: "
    "the particle's weight with that sign); outside: 1 per crossing without a face, "
    "unsigned (its twin: the absolute weight)")


def _ft(name, grid, **kw):
    return {"name": name, "type": "face_transports", "grid": grid, **kw}


def _section(items, **top):
    out = {"grids": GRIDS, "depth_bins": {"z": DEPTH, "zz": [0.0, 50.0, 100.0]}, "items": items}
    out.update(top)
    return out


def _hand(tmp_path, section, n, *, three_d=False, n_steps=40, scalars=False, **kw):
    """A set begun by hand at global step 0 (record clock origin 0.0) on
    ``case_3d`` or ``case_2d`` (four records) with ``n`` particles."""
    case = (synth.case_3d(n_time=4, scalars=scalars) if three_d
            else synth.case_2d(n_time=4, scalars=scalars))
    dt = float(case.file_dt)
    if three_d:
        numerics = NumericsConfig(dt=dt, integrator="euler", uv_interp="barycentric",
                                  w_interp="barycentric", temporal_interp=True)
    else:
        numerics = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    init_kw = kw.pop("init", None)
    if init_kw is None:
        init = make_state(np.full(n, 5.0), np.full(n, 5.0), np.full(n, 20.0) if three_d else None)
    else:
        init = init_kw
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=n_steps,
                            numerics=numerics, **kw)
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=dt, direction=1, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0)
    return SimpleNamespace(stats=stats, init=init, case=case, numerics=numerics, dt=dt)


def _states(h, p0, p1, status0=ALIVE, status1=ALIVE):
    init = h.init
    n = init.n_particles

    def one(p, status):
        kw = {"lon": np.asarray(p[0], dtype=np.float64) + np.zeros(n),
              "lat": np.asarray(p[1], dtype=np.float64) + np.zeros(n),
              "status": (np.asarray(status) + np.zeros(n, dtype=np.int64)).astype(init.status.dtype)}
        if len(p) > 2:
            kw["z"] = np.asarray(p[2], dtype=np.float64) + np.zeros(n)
        return init.replace(**kw)
    return one(p0, status0), one(p1, status1)


def _move(h, g, p0, p1, status0=ALIVE, status1=ALIVE, fields=None):
    """``stats.update`` of global step ``g`` from the positions ``p0`` to ``p1``
    (``(lon, lat[, z])``, arrays or scalars) with the given statuses."""
    prev, state = _states(h, p0, p1, status0, status1)
    h.stats.update(prev, state, g, fields=fields)


def _fields(h, g, names=("thetao",), land_east_of=None):
    """The forcing of step ``g`` for a sampling set (records ``g`` and ``g + 1``);
    with ``land_east_of`` the scalars are NaN at every node at or east of that
    longitude (land, as model output writes it)."""
    from kelp.statistics.base import Bracket, StepFields
    c = h.case
    snaps = [c.reader.read_velocities(c.ds, r, c.mesh, c.mode, sample_vars=list(names))
             for r in (g, g + 1)]
    if land_east_of is not None:
        land = np.asarray(c.mesh.nodes_lon) >= land_east_of
        for snap in snaps:
            for name in names:
                x = np.array(snap.scalars[name], dtype=np.float64)
                x[..., land] = np.nan
                snap.scalars[name] = x
    s0, s1 = snaps
    return StepFields(Bracket(s0, s0, 0.0), Bracket(s1, s1, 0.0), c.mesh, h.numerics)


def _dense(h, name):
    return {k: v.data for k, v in h.stats.item(name).commit().items()}


def _store(tmp_path, h, g_last, name="s.zarr"):
    from kelp.statistics import open_statistics
    h.stats.commit(g_last)
    return open_statistics(str(tmp_path / name))


def _ds_of(arrays, item):
    """An xarray dataset of an item's committed arrays and coordinates."""
    coords = item.coords()
    cdims = item.coord_dims()
    dims = item.commit()
    return xr.Dataset({k: (v.dims, v.data) for k, v in dims.items()},
                      coords={c: (cdims[c], v) for c, v in coords.items()})


def _net_inflow(east, north, down, full_turn):
    """Inflow minus outflow of every cell ``([depth,] lat, lon)``, by slices."""
    if full_turn:
        net = east - np.concatenate([east[..., 1:], east[..., :1]], axis=-1)
    else:
        net = east[..., :-1] - east[..., 1:]
    net = net + north[..., :-1, :] - north[..., 1:, :]
    if down is not None:
        net = net + down[:-1] - down[1:]
    return net


def _content_change(lon_e, lat_e, full, depth_e, steps):
    """Step ends minus step starts of every cell of the moved steps."""
    lon0, lat0, z0, lon1, lat1, z1 = steps
    moved = (lon0 != lon1) | (lat0 != lat1) | (z0 != z1)
    nd = 1 if depth_e is None else len(depth_e) - 1
    out = np.zeros((nd, lat_e.size - 1, lon_e.size - 1), dtype=np.int64)
    for lon, lat, z, w in ((lon0, lat0, z0, -1), (lon1, lat1, z1, 1)):
        i, j, d = FW.end_cells(lon_e, lat_e, full, depth_e, lon[moved], lat[moved], z[moved])
        ok = (i >= 0) & (j >= 0) & (d >= 0)
        np.add.at(out, (d[ok], j[ok], i[ok]), w)
    return out


# ---------------------------------------------------------------------------
# Step sets of the identity test (2-degree full-turn grid from -180)
# ---------------------------------------------------------------------------

def _branches(rng, lon):
    return lon + 360.0 * rng.integers(-1, 2, lon.shape)


def _step_kinds(rng, n):
    """Six kinds of ``n`` steps each: random small, random large, through
    corners, corners moved by one unit in the last place, across the seam,
    ends on edges; longitudes on other branches."""
    lon_e = -180.0 + 2.0 * np.arange(181)
    lat_e = -88.0 + 2.0 * np.arange(89)
    dep = np.array(DEPTH)
    out = []
    lon0 = rng.uniform(-180, 180, n)
    lat0 = rng.uniform(-80, 80, n)
    z0 = rng.uniform(-20, 1100, n)
    out.append((lon0, lat0, z0, lon0 + rng.uniform(-5, 5, n),
                lat0 + rng.uniform(-5, 5, n), z0 + rng.uniform(-300, 300, n)))
    lon0 = rng.uniform(-180, 180, n)
    lat0 = rng.uniform(-70, 70, n)
    z0 = rng.uniform(-20, 1100, n)
    out.append((lon0, lat0, z0, lon0 + rng.uniform(-180, 180, n),
                lat0 + rng.uniform(-20, 20, n), z0 + rng.uniform(-300, 300, n)))
    x, y, z = rng.choice(lon_e, n), rng.choice(lat_e, n), rng.choice(dep, n)
    dx = rng.integers(-192, 193, n) / 32.0
    dy = rng.integers(-192, 193, n) / 32.0
    dz = rng.integers(-64, 65, n) * 4.0
    t = rng.choice([0.25, 0.5, 0.75], n)
    corners = (x - t * dx, y - t * dy, z - t * dz, x + (1 - t) * dx, y + (1 - t) * dy,
               z + (1 - t) * dz)
    out.append(corners)
    ulp = []
    for a in corners:
        k = rng.integers(-1, 2, n)
        ulp.append(np.where(k > 0, np.nextafter(a, np.inf),
                            np.where(k < 0, np.nextafter(a, -np.inf), a)))
    out.append(tuple(ulp))
    a = rng.uniform(178.0, 180.0, n)
    b = rng.uniform(-180.0, -178.0, n)
    swap = rng.uniform(size=n) < 0.5
    lat0 = rng.uniform(-60, 60, n)
    z0 = rng.uniform(0, 900, n)
    out.append((np.where(swap, b, a), lat0, z0, np.where(swap, a, b),
                lat0 + rng.uniform(-3, 3, n), z0 + rng.uniform(-60, 60, n)))
    i0 = rng.integers(0, lon_e.size, n)
    j0 = rng.integers(0, lat_e.size, n)
    d0 = rng.integers(0, dep.size, n)
    e0 = (lon_e[i0], lat_e[j0], dep[d0])
    e1 = (lon_e[i0] + rng.integers(-2, 3, n) * 2.0 + rng.choice([0.0, 0.7], n),
          np.clip(lat_e[j0] + rng.integers(-2, 3, n) * 2.0 + rng.choice([0.0, 0.3], n), -88, 88),
          dep[d0] + rng.choice([0.0, 30.0, -30.0], n))
    out.append(e0 + e1 if rng.uniform() < 0.5 else e1 + e0)
    lon0 = np.concatenate([k[0] for k in out])
    steps = [np.concatenate([k[c] for k in out]) for c in range(6)]
    steps[0] = _branches(rng, lon0)
    steps[3] = _branches(rng, steps[3])
    return tuple(steps)


def _identity_run(tmp_path, n_steps=30, per_kind=50):
    section = _section([
        _ft("ft3", "g2", faces=["east", "north", "down"], vertical={"depth_bins": "z"}),
        _ft("ft2", "g2"),
    ])
    rng = np.random.default_rng(20261204)
    all_steps = [_step_kinds(rng, per_kind) for _ in range(n_steps)]
    n = all_steps[0][0].size
    h = _hand(tmp_path, section, n, three_d=True, n_steps=n_steps,
              output_path=str(tmp_path / "s.zarr"))
    for g, st in enumerate(all_steps):
        _move(h, g, st[:3], st[3:])
    return h, all_steps


def test_cell_identity_through_the_store(tmp_path):
    h, all_steps = _identity_run(tmp_path)
    res = _store(tmp_path, h, len(all_steps) - 1)
    lon_e = -180.0 + 2.0 * np.arange(181)
    lat_e = -90.0 + 2.0 * np.arange(91)
    want3 = sum(_content_change(lon_e, lat_e, True, np.array(DEPTH), st) for st in all_steps)
    want2 = sum(_content_change(lon_e, lat_e, True, None, st) for st in all_steps)
    d3, d2 = res.items["ft3"], res.items["ft2"]
    assert d3["east"].dims == ("vertical", "lat", "lon_edge")
    assert d3["down"].dims == ("depth_edge", "lat", "lon")
    net3 = _net_inflow(d3["east"].values, d3["north"].values, d3["down"].values, True)
    net2 = _net_inflow(d2["east"].values, d2["north"].values, None, True)
    assert np.abs(want3).sum() > 1000 and np.abs(want2).sum() > 1000
    assert int(d3["outside"].sum()) > 0                  # depths outside the bins were met
    diff3 = int(np.count_nonzero(net3 != want3))
    diff2 = int(np.count_nonzero(net2 != want2[0]))
    assert (diff3, diff2) == (0, 0)


# ---------------------------------------------------------------------------
# Hand cases
# ---------------------------------------------------------------------------

def test_diagonal_step_adds_to_the_known_faces(tmp_path):
    h = _hand(tmp_path, _section([_ft("ft", "g1")]), 1, n_steps=2,
              output_path=str(tmp_path / "s.zarr"))
    _move(h, 0, (0.5, 0.25), (1.25, 1.5))
    ds = _store(tmp_path, h, 0).items["ft"]
    assert int(ds["north"].sel(lat_edge=1.0, lon=0.5)) == 1
    assert int(ds["east"].sel(lat=1.5, lon_edge=1.0)) == 1
    assert int(np.abs(ds["north"]).sum()) == 1 and int(np.abs(ds["east"]).sum()) == 1
    assert ds["outside"].values.tolist() == [0, 0]


def test_vertical_bin_is_the_walks_with_down(tmp_path):
    section = _section([_ft("ft", "g1", faces=["east", "north", "down"],
                            vertical={"depth_bins": "zz"})])
    h = _hand(tmp_path, section, 2, three_d=True, n_steps=2)
    # particle 0: the meridian 1.0 and the depth edge 50 at frac 0.5 (east first, in bin 0);
    # particle 1: the depth edge at frac 0.25, the meridian at 0.5 (east in bin 1)
    _move(h, 0, ([0.5, 0.5], [0.5, 2.5], [25.0, 40.0]), ([1.5, 1.5], [0.5, 2.5], [75.0, 80.0]))
    ds = _ds_of(None, h.stats.item("ft"))
    east = ds["east"]
    assert int(east.sel(lat=0.5, lon_edge=1.0, vertical=0)) == 1
    assert int(east.sel(lat=0.5, lon_edge=1.0, vertical=1)) == 0
    assert int(east.sel(lat=2.5, lon_edge=1.0, vertical=1)) == 1
    assert int(ds["down"].sel(depth_edge=50.0, lat=0.5, lon=1.5)) == 1   # after the meridian
    assert int(ds["down"].sel(depth_edge=50.0, lat=2.5, lon=0.5)) == 1   # before it
    assert int(np.abs(ds["down"]).sum()) == 2 and int(np.abs(east).sum()) == 2


def test_vertical_bin_is_the_interpolated_depth_without_down(tmp_path):
    section = _section([_ft("ft", "g1", faces=["east"], vertical={"depth_bins": "zz"})])
    h = _hand(tmp_path, section, 3, three_d=True, n_steps=2)
    # 0: z 10 -> 80 across the meridian 1.0 at frac 0.5: depth 45, bin 0 (the end is in bin 1)
    # 1: from the meridian 1.0 westward, z 40 -> 80: frac 0, the start depth, bin 0
    # 2: onto the meridian 1.0 eastward, z 40 -> 80: frac 1, the end depth, bin 1
    _move(h, 0, ([0.5, 1.0, 0.5], [0.5, 1.5, 2.5], [10.0, 40.0, 40.0]),
          ([1.5, 0.5, 1.0], [0.5, 1.5, 2.5], [80.0, 80.0, 80.0]))
    east = _ds_of(None, h.stats.item("ft"))["east"]
    assert int(east.sel(lat=0.5, lon_edge=1.0, vertical=0)) == 1
    assert int(east.sel(lat=1.5, lon_edge=1.0, vertical=0)) == -1
    assert int(east.sel(lat=2.5, lon_edge=1.0, vertical=1)) == 1
    assert int(np.abs(east).sum()) == 3


def _scalar_hand(tmp_path, items, n, *, edges=None, **kw):
    section = _section(items, variables=["thetao"])
    dump = []
    h = _hand(tmp_path, section, n, scalars=True, n_steps=3, sample_dump=dump, **kw)
    return h, dump


def test_vertical_bin_from_a_scalar(tmp_path):
    # thetao = 10 + 0.5 (lat - 5) + 2e-5 t on the 2-D case; particle 0 crosses the
    # parallel 5.0 in step 0 at frac 0.25: X0 = 9.95, X1 = 10.222, at the crossing 10.018
    # -> bin 1 of [9.9, 10.0, 10.1, 10.3] (X0 is in bin 0, X1 in bin 2); particle 1
    # crosses nothing and is not sampled
    item = _ft("ft", "m", faces=["north"],
               vertical={"variable": "thetao", "edges": [9.9, 10.0, 10.1, 10.3]})
    h, dump = _scalar_hand(tmp_path, [item], 2)
    _move(h, 0, ([4.2, 4.6], [4.9, 4.2]), ([4.2, 4.62], [5.3, 4.25]), fields=_fields(h, 0))
    north = _ds_of(None, h.stats.item("ft"))["north"]
    assert int(north.sel(vertical=1, lat_edge=5.0, lon=4.25)) == 1
    assert int(np.abs(north).sum()) == 1
    assert sorted((r["where"], r["index"].tolist()) for r in dump) == [("end", [0]),
                                                                       ("start", [0])]
    x = {r["where"]: float(r["value"][0]) for r in dump}
    assert abs(x["start"] - 9.95) < 1e-9 and abs(x["end"] - 10.222) < 1e-9


def test_scalar_axis_nan_goes_outside_and_only_event_particles_are_sampled(tmp_path):
    # thetao is NaN at the nodes at and east of 6.5 (land).  0: across the parallel 5.0
    # to a point on land (X1 NaN): outside, never a bin;  1: from the parallel 5.0
    # southward to a point on land: frac 0, X0 = 10.0 itself, bin 1 of [9, 10, 11],
    # sign -1;  2: no crossing, not sampled
    item = _ft("ft", "m", faces=["north"], vertical={"variable": "thetao",
                                                     "edges": [9.0, 10.0, 11.0]})
    h, dump = _scalar_hand(tmp_path, [item], 3)
    _move(h, 0, ([4.2, 4.2, 4.6], [4.9, 5.0, 4.2]), ([6.8, 6.8, 4.62], [5.3, 4.8, 4.25]),
          status1=[BEACHED, ALIVE, ALIVE], fields=_fields(h, 0, land_east_of=6.5))
    d = _dense(h, "ft")
    ds = _ds_of(None, h.stats.item("ft"))
    assert int(ds["north"].sel(vertical=1, lat_edge=5.0, lon=4.25)) == -1
    assert int(np.abs(d["north"]).sum()) == 1                       # nothing in bin 0 or 1 for 0
    assert d["outside"].tolist() == [1]
    assert sorted((r["where"], r["index"].tolist()) for r in dump) == [("end", [0, 1]),
                                                                       ("start", [0, 1])]
    end = [r for r in dump if r["where"] == "end"][0]["value"]
    assert np.isnan(end).all()                                     # both ends on land


def test_face_outside_the_grid_or_the_bins_adds_to_outside_of_its_family(tmp_path):
    section = _section([_ft("ft", "r", faces=["east", "north", "down"],
                            vertical={"depth_bins": "zz"}, weighted=True)],
                       weights={"quantum": 0.5, "units": "Sv"})
    h = _hand(tmp_path, section, 2, three_d=True, n_steps=4,
              particle_weights=np.array([1.5, -1.0]), output_path=str(tmp_path / "s.zarr"))
    # q = [3, -2].  Step 0: both cross a meridian north of the grid (no row), 0 eastward,
    # 1 westward.  Step 1: 0 crosses a parallel east of the grid (no column), 1 a depth
    # edge east of it.  Step 2: 0 crosses a meridian below the depth bins (no bin), 1
    # crosses a face of the grid westward with its negative weight.
    _move(h, 0, ([0.5, 1.5], [5.5, 5.5], [25.0, 25.0]), ([1.5, 0.5], [5.5, 5.5], [25.0, 25.0]))
    _move(h, 1, ([5.5, 5.5], [0.5, 0.5], [25.0, 25.0]), ([5.5, 5.5], [1.5, 0.5], [25.0, 75.0]))
    _move(h, 2, ([0.5, 1.5], [0.5, 0.5], [150.0, 25.0]), ([1.5, 0.5], [0.5, 0.5], [150.0, 25.0]))
    from kelp.statistics.store import read_generation
    h.stats.commit(2)
    raw = {k: v[0] for k, v in read_generation(str(tmp_path / "s.zarr"))["dense"]["ft"].items()}
    from kelp.statistics import open_statistics
    ds = open_statistics(str(tmp_path / "s.zarr")).items["ft"]
    assert ds["face"].values.tolist() == ["east", "north", "down"]
    assert raw["outside"].tolist() == [3, 1, 1]
    assert raw["outside_weight"].tolist() == [3 + 2 + 3, 3, 2]
    assert int(ds["east"].sel(vertical=0, lat=0.5, lon_edge=1.0)) == -1
    assert int(raw["east_weight"].reshape(-1)[np.flatnonzero(raw["east"].reshape(-1))][0]) == 2
    for name in ("east", "north", "down"):
        expect = 1 if name == "east" else 0
        assert int(np.count_nonzero(raw[name])) == expect, name
        assert int(np.count_nonzero(raw[name + "_weight"])) == expect, name
    assert float(ds["east_weight"].sel(vertical=0, lat=0.5, lon_edge=1.0)) == 1.0   # 2 * 0.5


def _subset_steps(rng, n):
    """Generic steps (no corner) inside the depth bins of ``zz``, around the
    regional grid ``r`` (some of them outside it)."""
    lon0 = rng.uniform(-1.5, 5.5, n)
    lat0 = rng.uniform(-1.5, 5.5, n)
    z0 = rng.uniform(5.0, 95.0, n)
    return (lon0, lat0, z0, lon0 + rng.uniform(-1.5, 1.5, n), lat0 + rng.uniform(-1.5, 1.5, n),
            np.clip(z0 + rng.uniform(-60.0, 60.0, n), 5.0, 95.0))


@pytest.mark.parametrize("faces", [["north"], ["east"], ["east", "down"], ["down"]])
def test_subsets_of_the_families(faces, tmp_path):
    section = _section([
        _ft("full", "r", faces=["east", "north", "down"], vertical={"depth_bins": "zz"}),
        _ft("sub", "r", faces=faces, vertical={"depth_bins": "zz"}),
    ])
    rng = np.random.default_rng(7)
    n = 400
    h = _hand(tmp_path, section, n, three_d=True, n_steps=6)
    for g in range(6):
        st = _subset_steps(rng, n)
        _move(h, g, st[:3], st[3:])
    full, sub = _dense(h, "full"), _dense(h, "sub")
    for fam in ("east", "north", "down"):
        if fam in faces:
            assert np.abs(full[fam]).sum() > 20, fam
            np.testing.assert_array_equal(sub[fam], full[fam], fam)
        else:
            assert fam not in sub
    assert sub["outside"].shape == (len(faces),)
    order = ["east", "north", "down"]
    assert sub["outside"].tolist() == [int(full["outside"][order.index(f)]) for f in faces]
    assert all(int(full["outside"][k]) > 0 for k in range(3))
    item = h.stats.item("sub")
    coords = item.coords()
    assert coords["face"].tolist() == faces
    for c in ("lat", "lon", "lat_edge", "lon_edge"):
        assert c in coords
    assert ("depth_edge" in coords) == ("down" in faces)
    assert item.primary_array == tuple(faces)


def test_subsets_of_the_families_sample_only_listed_crossings(tmp_path):
    # faces [north] with a scalar axis: particle 0 crosses only the meridian 4.5
    # (an east face, not listed) and is not sampled; particle 1 crosses the parallel 5.0
    item = _ft("ft", "m", faces=["north"], vertical={"variable": "thetao",
                                                     "edges": [9.0, 10.0, 11.0]})
    h, dump = _scalar_hand(tmp_path, [item], 2)
    _move(h, 0, ([4.4, 4.2], [4.2, 4.9]), ([4.6, 4.2], [4.2, 5.3]), fields=_fields(h, 0))
    assert sorted((r["where"], r["index"].tolist()) for r in dump) == [("end", [1]),
                                                                       ("start", [1])]
    assert int(np.abs(_dense(h, "ft")["north"]).sum()) == 1


def test_start_does_not_need_a_count_array(tmp_path):
    section = _section([_ft("a", "g1"), _ft("b", "g1", by=["window", "cohort"], window="d")],
                       windows={"d": {"every_days": 1}},
                       cohorts={"by": ["release_time"]})
    h = _hand(tmp_path, section, 3, n_steps=30)
    a, b = h.stats.item("a"), h.stats.item("b")
    assert a._stride == {}
    flat, bad = a._by_flat(0, np.array([0, 1, 2]), np.array([0.0, 0.5, 1.0]), {})
    assert flat.tolist() == [0, 0, 0] and not bad.any()
    sh = b.shapes(windows=h.stats.ctx.windows, cohort_table=h.stats.ctx.cohort_table,
                  three_d=False, track_reason=False)
    n_w, n_c = sh["east"][1][:2]
    assert sh["east"][0][:2] == ("window", "cohort")
    assert b._stride == {"window": n_c, "cohort": 1}
    flat, bad = b._by_flat(25, np.array([0, 1]), np.array([0.5, 0.5]), {})
    w1 = int(h.stats.ctx.windows["d"].index(h.stats.ctx.clock.time(25, 0.5)))
    assert flat.tolist() == [w1 * n_c + int(h.stats.ctx.cohort[0]),
                             w1 * n_c + int(h.stats.ctx.cohort[1])]
    for item in (a, b):
        assert "count" not in item.commit() and "weight" not in item.commit()


def test_window_is_the_window_of_the_crossing_time(tmp_path):
    # step 23 ends at midnight (24 h); its crossing at frac 0.25 lies in the first day
    section = _section([_ft("ft", "g1", by=["window"], window="d")],
                       windows={"d": {"every_days": 1}})
    h = _hand(tmp_path, section, 1, n_steps=30)
    _move(h, 23, (0.75, 0.5), (1.75, 0.5))
    ds = _ds_of(None, h.stats.item("ft"))
    east = ds["east"].sel(lat=0.5, lon_edge=1.0)
    starts = ds["window_start"].values
    assert int(east[np.flatnonzero(starts == 0.0)[0]]) == 1
    assert int(np.abs(ds["east"]).sum()) == 1


def _groups_file(tmp_path, particle, group, group_values):
    path = Path(tmp_path) / "groups.nc"
    xr.Dataset({"particle": ("row", np.asarray(particle, dtype=np.int64)),
                "job": ("row", np.zeros(len(particle), dtype=np.int64)),
                "group": ("row", np.asarray(group, dtype=np.int32))},
               attrs={"group_values": np.asarray(group_values, dtype=np.int32)}
               ).to_netcdf(path)
    return path


def test_by_keys_split_the_arrays(tmp_path):
    from kelp.statistics.hashing import hash_classes
    n = 8
    gpath = _groups_file(tmp_path, np.arange(n), [0, 1, 2, 0, 1, 2, 0, 1], [0, 1, 2])
    section = _section(
        [_ft("base", "m"), _ft("coh", "m", by=["cohort"]), _ft("cls", "m", by=["class"]),
         _ft("grp", "m", by=["group"])],
        cohorts={"by": ["release_label"], "release_label": {"labels": "src"}},
        labels={"src": {"grid": "m", "boxes": {"box": [3.0, 5.0, 3.0, 5.0]}}},
        classes={"count": 4, "seed": 20261204},
        groups={"file": str(gpath), "var": "group"})
    # particle 7 is released outside the box: it has no cohort
    init = make_state(np.array([4.0] * 7 + [6.5]), np.array([4.0] * 7 + [6.5]))
    h = _hand(tmp_path, section, n, n_steps=3, init=init)
    lat = 3.25 + 0.5 * np.arange(n)                    # one row per particle
    _move(h, 0, (np.full(n, 3.4), lat), (np.full(n, 3.6), lat))
    base = _ds_of(None, h.stats.item("base"))["east"].sel(lon_edge=3.5).values
    assert base.tolist() == [1] * n
    ctx = h.stats.ctx
    keys = {"cohort": ctx.cohort, "class": hash_classes(20261204, 0, np.arange(n), 4),
            "group": ctx.group}
    assert len(set(keys["class"].tolist())) >= 2 and len(set(keys["group"].tolist())) == 3
    assert keys["cohort"][7] == -1 and (keys["cohort"][:7] >= 0).all()
    for name, key in (("coh", "cohort"), ("cls", "class"), ("grp", "group")):
        ds = _ds_of(None, h.stats.item(name))
        east = ds["east"].sel(lon_edge=3.5).values          # (key, lat)
        assert ds["east"].dims == (key, "lat", "lon_edge")
        want = np.zeros_like(east)
        for p in range(n):
            if keys[key][p] >= 0:
                want[int(keys[key][p]), p] = 1
        np.testing.assert_array_equal(east, want, name)
        expect_out = 1 if key == "cohort" else 0
        assert ds["outside"].values.tolist() == [expect_out, 0], name
        base_east = _ds_of(None, h.stats.item("base"))["east"].values
        np.testing.assert_array_equal(ds["east"].sum(key).values,
                                      base_east - _particle7(ds, key), name)


def _particle7(ds, key):
    """The face of particle 7 when it is in no bin of ``key`` (cohort), else 0."""
    out = np.zeros(ds["east"].sum(key).shape, dtype=np.int64)
    if key == "cohort":
        j = int(np.flatnonzero(ds["lat"].values == 6.75)[0])
        i = int(np.flatnonzero(ds["lon_edge"].values == 3.5)[0])
        out[j, i] = 1
    return out


def test_not_eligible_steps_add_nothing(tmp_path):
    h = _hand(tmp_path, _section([_ft("ft", "g1")]), 5, n_steps=2)
    # 0 BEACHED before the step; 1 OUTSIDE after it; 2 released later; 3 not moved
    # (standing on the meridian 1.0); 4 counts
    _move(h, 0, ([0.5, 0.5, 0.5, 1.0, 0.5], [0.5, 1.5, 2.5, 3.5, 4.5]),
          ([1.5, 1.5, 1.5, 1.0, 1.5], [0.5, 1.5, 2.5, 3.5, 4.5]),
          status0=[BEACHED, ALIVE, NOT_RELEASED, ALIVE, ALIVE],
          status1=[BEACHED, OUTSIDE, ALIVE, ALIVE, ALIVE])
    d = _dense(h, "ft")
    assert int(np.abs(d["east"]).sum()) == 1 and int(np.abs(d["north"]).sum()) == 0
    east = _ds_of(None, h.stats.item("ft"))["east"]
    assert int(east.sel(lat=4.5, lon_edge=1.0)) == 1
    assert d["outside"].tolist() == [0, 0]


def test_beached_end_is_counted(tmp_path):
    h = _hand(tmp_path, _section([_ft("ft", "g1")]), 1, n_steps=2)
    _move(h, 0, (0.5, 0.5), (1.5, 0.5), status1=BEACHED)
    east = _ds_of(None, h.stats.item("ft"))["east"]
    assert int(east.sel(lat=0.5, lon_edge=1.0)) == 1 and int(np.abs(east).sum()) == 1


def test_layout(tmp_path):
    section = _section(
        [_ft("full", "g1", by=["window", "cohort"], window="d",
             vertical={"variable": "thetao", "edges": [0.0, 10.0, 20.0, 40.0]}),
         _ft("reg", "r")],
        windows={"d": {"every_days": 1}}, cohorts={"by": ["release_time"]},
        variables=["thetao"])
    h = _hand(tmp_path, section, 2, n_steps=3, scalars=True,
              output_path=str(tmp_path / "s.zarr"))
    res = _store(tmp_path, h, 2)
    full, reg = res.items["full"], res.items["reg"]
    assert full["east"].dims == ("window", "cohort", "vertical", "lat", "lon_edge")
    assert full["north"].dims == ("window", "cohort", "vertical", "lat_edge", "lon")
    assert full["outside"].dims == ("face",)
    assert full["east"].shape[2:] == (3, 180, 360) and full["north"].shape[2:] == (3, 181, 360)
    assert full["lon_edge"].values.tolist() == list(np.arange(360.0))
    assert full["lat_edge"].values.tolist() == list(np.arange(-90.0, 90.5, 1.0))
    assert full["lon"].values[0] == 0.5 and full["lat"].values[0] == -89.5
    assert full["vertical_lo"].values.tolist() == [0.0, 10.0, 20.0]
    assert full["vertical_hi"].values.tolist() == [10.0, 20.0, 40.0]
    assert full["vertical_lo"].dims == ("vertical",)
    assert full["face"].values.tolist() == ["east", "north"]
    assert "window_start" in full.coords and "count" not in full.data_vars
    a = full.attrs
    assert a["measure"] == "signed face crossings" and a["sign_convention"] == SIGN_CONVENTION
    assert (a["faces"], a["vertical"], a["vertical_from"], a["lon_full_turn"]) == (
        ["east", "north"], "variable:thetao", "crossing", 1)
    assert a["vertical_units"] == "degC"
    assert reg["east"].dims == ("lat", "lon_edge") and reg["east"].shape == (4, 5)
    assert reg["north"].shape == (5, 4)
    assert reg["lon_edge"].values.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    r = reg.attrs
    assert (r["vertical"], r["vertical_from"], r["lon_full_turn"]) == ("none", "none", 0)
    assert "vertical_units" not in r and "vertical" not in reg.dims
    assert sorted(reg.data_vars) == ["east", "north", "outside"]


def test_layout_with_down(tmp_path):
    section = _section([_ft("ft", "r", by=["cohort"], faces=["down", "north"],
                            vertical={"depth_bins": "zz"})],
                       cohorts={"by": ["release_time"]})
    h = _hand(tmp_path, section, 2, three_d=True, n_steps=2,
              output_path=str(tmp_path / "s.zarr"))
    ds = _store(tmp_path, h, 1).items["ft"]
    assert ds["north"].dims == ("cohort", "vertical", "lat_edge", "lon")
    assert ds["down"].dims == ("cohort", "depth_edge", "lat", "lon")
    assert ds["down"].shape[1:] == (3, 4, 4)
    assert ds["depth_edge"].values.tolist() == [0.0, 50.0, 100.0]
    assert ds["face"].values.tolist() == ["north", "down"]
    assert (ds.attrs["vertical"], ds.attrs["vertical_from"], ds.attrs["vertical_units"]) == (
        "depth_bins:zz", "walk", "m")
    assert sorted(ds.data_vars) == ["down", "north", "outside"]


def test_weight_twins_are_decoded_by_the_reader(tmp_path):
    from kelp.statistics.store import read_generation
    section = _section([_ft("ft", "g1", weighted=True)], weights={"quantum": 0.5, "units": "Sv"})
    h = _hand(tmp_path, section, 2, n_steps=2, particle_weights=np.array([1.5, -2.0]),
              output_path=str(tmp_path / "s.zarr"))
    _move(h, 0, ([0.5, 1.5], [0.5, 0.5]), ([1.5, 0.5], [0.5, 0.5]))   # q 3 east, q -4 west
    res = _store(tmp_path, h, 0)
    raw = read_generation(str(tmp_path / "s.zarr"))["dense"]["ft"]
    ds = res.items["ft"]
    assert raw["east_weight"][0].dtype == np.int64 and ds["east"].dtype == np.int64
    assert ds["east_weight"].dtype == np.float64
    np.testing.assert_array_equal(ds["east_weight"].values,
                                  raw["east_weight"][0].astype(np.float64) * 0.5)
    assert int(ds["east"].sel(lat=0.5, lon_edge=1.0)) == 0               # +1 - 1
    assert float(ds["east_weight"].sel(lat=0.5, lon_edge=1.0)) == (3 + 4) * 0.5
    assert ds["east_weight"].attrs["units"] == "Sv"
    assert sorted(ds.data_vars) == ["east", "east_weight", "north", "north_weight",
                                    "outside", "outside_weight"]


def test_headroom(tmp_path):
    from kelp.statistics import clock as _clock
    section = _section([_ft("a", "g2", faces=["east", "north", "down"],
                            vertical={"depth_bins": "z"}, by=["window"], window="d"),
                        _ft("b", "g2")],
                       windows={"d": {"every_days": 1}})
    h = _hand(tmp_path, section, 2, three_d=True, n_steps=3)
    clock = h.stats.plan.clock
    accs = {x.name: x for x in h.stats.item("a").accumulators_for(1, clock, 100, {})}
    assert sorted(accs) == ["down", "east", "north", "outside"]
    assert accs["outside"].multiplicity == 180 + 90 + 1 + 5 and accs["outside"].step_bound is None
    wb = _clock.window_step_bound(h.stats.inputs.window_specs["d"], clock)
    for name in ("east", "north", "down"):
        assert (accs[name].multiplicity, accs[name].max_term, accs[name].step_bound) == (1, 1, wb)
    accs_b = {x.name: x for x in h.stats.item("b").accumulators_for(1, clock, 100, {})}
    assert accs_b["outside"].multiplicity == 180 + 90 + 1
    assert accs_b["east"].step_bound is None and accs_b["north"].step_bound is None
    # a weighted item: the twins with the weight term; the outside twin reaches 2**63 first
    big = _section([_ft("w", "g2", weighted=True)], weights={"quantum": 1.0},
                   headroom={"particles": 1024, "steps": 1024})
    with pytest.raises(ValueError, match=r"statistics item 'w': the accumulator "
                                         r"'outside_weight' could reach"):
        _hand(tmp_path, big, 2, n_steps=3, particle_weights=np.array([2.0 ** 40, 1.0]))
    ok = _hand(tmp_path, big, 2, n_steps=3, particle_weights=np.array([2.0 ** 30, 1.0]))
    tw = {x.name: x for x in ok.stats.item("w").accumulators_for(2 ** 30, ok.stats.plan.clock,
                                                                 1024, {})}
    assert (tw["east_weight"].multiplicity, tw["east_weight"].max_term) == (1, 2 ** 30)
    assert (tw["outside_weight"].multiplicity, tw["outside_weight"].max_term) == (271, 2 ** 30)


def test_same_store_at_1_and_8_threads(tmp_path):
    import numba
    before = numba.get_num_threads()
    out = []
    try:
        for k, threads in enumerate((1, min(8, numba.config.NUMBA_NUM_THREADS))):
            numba.set_num_threads(threads)
            d = tmp_path / f"t{k}"
            d.mkdir()
            h, _steps = _identity_run(d, n_steps=6)
            out.append({n: _dense(h, n) for n in ("ft3", "ft2")})
    finally:
        numba.set_num_threads(before)
    for name in ("ft3", "ft2"):
        assert sorted(out[0][name]) == sorted(out[1][name])
        for arr in out[0][name]:
            np.testing.assert_array_equal(out[0][name][arr], out[1][name][arr])


def test_item_runs_on_a_rotated_mesh(tmp_path):
    # one particle from (0 E, 5 N) in a 1 m/s eastward flow, three RK2 steps of one
    # hour: step ends at 1, 2, 3 cell widths, every edge half a width from them
    from kelp.core.config import MeshConfig, ModeConfig
    from kelp.readers import get_reader
    from kelp.tracking import _maybe_rotate_seeds
    from tests.test_rotated_frame import _midlat_fesom2_files
    dx = 3600.0 / (math.cos(math.radians(5.0)) * 111120.0)
    section = {"grids": {"g": {"lonlat": {"lon": [-0.5 * dx, 3.5 * dx, dx],
                                          "lat": [4.95, 5.05, 0.1]}}},
               "items": [_ft("ft", "g")]}
    result = {}
    for rotation in (None, "fesom2"):
        tmp = tmp_path / str(rotation)
        tmp.mkdir()
        mp, dp, _lon, _lat = _midlat_fesom2_files(tmp, tag="ft", lat_centre=5.0,
                                                   lon_centre=0.0, n_time=8)
        reader = get_reader("fesom2")
        mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation=rotation))
        ds = reader.open_dataset(str(dp))
        case = synth.Case(mesh=mesh, ds=ds, reader=reader,
                          mode=ModeConfig(Fdrift2D=True, Fdrift3D=False),
                          file_times=np.arange(8, dtype=np.float64) * 3600.0, file_dt=3600.0)
        init = _maybe_rotate_seeds(make_state(np.array([0.0]), np.array([5.0])), mesh)
        numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
        stats = synth.stats_for(section, case, tmp, n_particles=1, planned_steps=3,
                                numerics=numerics)
        synth.run(case, init, numerics, n_steps=3, stats=stats)
        ds.close()
        result[rotation] = {k: v.data for k, v in stats.item("ft").commit().items()}
    plain, rot = result[None], result["fesom2"]
    assert plain["east"][0].tolist() == [0, 1, 1, 1, 0]          # regional: nlon + 1 edges
    for name in plain:
        np.testing.assert_array_equal(rot[name], plain[name], name)


# ---------------------------------------------------------------------------
# Run-level: a uniform zonal flow, forward and backward
# ---------------------------------------------------------------------------

def _zonal_run(tmp_path, lon0, direction):
    case = synth.case_2d(n_time=10, u=0.3)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, output_freq=1)
    section = {"grids": {"m": GRIDS["m"]}, "weights": {"quantum": 0.5, "units": "Sv"},
               "items": [_ft("ft", "m", weighted=True)]}
    weights = np.array([1.5, 2.0, 0.5, 3.0, 1.0, 2.5])
    lat = np.array([3.6, 4.2, 4.8, 5.4, 6.0, 6.6])
    init = make_state(np.asarray(lon0, dtype=np.float64), lat)
    store = tmp_path / "s.zarr"
    stats = synth.stats_for(section, case, tmp_path, n_particles=6, planned_steps=8,
                            numerics=numerics, particle_weights=weights,
                            output_path=str(store))
    rec = synth.run(case, init, numerics, n_steps=8, direction=direction,
                    stats=stats)["record"].to_arrays()
    from kelp.statistics import open_statistics
    ds = open_statistics(str(store)).items["ft"]
    return ds, rec, weights


def test_uniform_zonal_flow_through_a_meridian_gives_the_weight_sum(tmp_path):
    lon0 = np.array([4.44, 4.46, 4.48, 4.49, 4.30, 4.495])
    ds, rec, weights = _zonal_run(tmp_path, lon0, 1)
    assert rec["lon"].shape == (8, 6)
    crossed = (lon0 < 4.5) & (rec["lon"][-1] >= 4.5)
    assert 2 <= int(crossed.sum()) < 6
    east = ds["east"].sel(lon_edge=4.5)
    assert int(east.sum()) == int(crossed.sum())
    assert float(ds["east_weight"].sel(lon_edge=4.5).sum()) == float(weights[crossed].sum())
    assert int(np.abs(ds["east"]).sum()) == int(crossed.sum())   # no other face
    assert int(np.abs(ds["north"]).sum()) == 0


def test_backward_run_signs_are_physical(tmp_path):
    lon0 = np.array([4.51, 4.53, 4.55, 4.505, 4.70, 4.52])
    ds, rec, weights = _zonal_run(tmp_path, lon0, -1)
    crossed = (lon0 >= 4.5) & (rec["lon"][-1] < 4.5)               # moving west in the run
    assert 2 <= int(crossed.sum()) < 6
    assert int(ds["east"].sel(lon_edge=4.5).sum()) == int(crossed.sum())   # eastward in time
    assert float(ds["east_weight"].sel(lon_edge=4.5).sum()) == float(weights[crossed].sum())


# ---------------------------------------------------------------------------
# The by index of the event items
# ---------------------------------------------------------------------------

def _reference_by_flat(item, g, particle, frac, keys):
    """The flat ``by`` index of the event items, written out per key."""
    ctx, sp, inp = item._ctx, item.spec, item.inputs
    from kelp.statistics import clock as _clock
    flat = np.zeros(particle.size, dtype=np.int64)
    bad = np.zeros(particle.size, dtype=bool)
    for key in sp.by:
        if key == "window":
            idx = ctx.windows[sp.window].index(ctx.clock.time(g, frac))
        elif key == "cohort":
            idx = ctx.cohort[particle]
        elif key == "group":
            idx = ctx.group[particle]
        elif key == "class":
            idx = ctx.hash_class[particle]
        elif key == "age":
            idx = inp.age_bins[sp.age_bins].index(
                _clock.age_seconds(g, frac, ctx.release_step[particle], ctx.clock.dt))
        else:
            idx = keys[key]
        idx = np.asarray(idx).astype(np.int64)
        flat += idx * item._stride[key]
        bad |= idx < 0
    return flat, bad


def test_by_flat_refactor_keeps_the_event_items(tmp_path):
    n = 8
    gpath = _groups_file(tmp_path, np.arange(n), [0, 1, 2, 0, 1, 2, 0, 1], [0, 1, 2])
    line = {"name": "m", "coords": [[4.5, 3.0], [4.5, 7.0]]}
    section = _section(
        [{"name": "x", "type": "crossings", "lines": {"inline": [line]},
          "by": ["line", "direction", "window", "cohort", "age", "class", "group"],
          "window": "d", "age_bins": "a"}],
        windows={"d": {"every_days": 0.25}},
        age_bins={"a": {"every_days": 0.125, "max_days": 0.5}},
        cohorts={"by": ["release_label"], "release_label": {"labels": "src"}},
        labels={"src": {"grid": "m", "boxes": {"box": [3.0, 5.0, 3.0, 5.0]}}},
        classes={"count": 3, "seed": 5}, groups={"file": str(gpath), "var": "group"})
    init = make_state(np.array([4.0] * 7 + [6.5]), np.array([4.0] * 7 + [6.5])).replace(
        release_step=np.array([0, 0, 0, 1, 2, 3, 0, 0], dtype=np.int32))
    h = _hand(tmp_path, section, n, n_steps=12, init=init)
    item = h.stats.item("x")
    rng = np.random.default_rng(3)
    for g in (0, 3, 5, 11):
        particle = rng.integers(0, n, 40)
        frac = rng.choice([0.0, 0.25, 0.5, 1.0], 40)
        keys = {"line": np.zeros(40, dtype=np.int64),
                "direction": rng.integers(0, 2, 40).astype(np.int8)}
        got = item._by_flat(g, particle, frac, keys)
        want = _reference_by_flat(item, g, particle, frac, keys)
        np.testing.assert_array_equal(got[0][~want[1]], want[0][~want[1]])
        np.testing.assert_array_equal(got[1], want[1])
        assert (~want[1]).sum() > 0 and want[1].sum() > 0
        before = item.commit()
        pre = rng.uniform(size=40) < 0.2
        item._bin(g, particle, frac, keys, pre)
        after = item.commit()
        exp = before["count"].data.copy()
        sel = ~(want[1] | pre)
        np.add.at(exp.reshape(-1), want[0][sel], 1)
        np.testing.assert_array_equal(after["count"].data, exp)
        assert int(after["outside"].data - before["outside"].data) == int((want[1] | pre).sum())
