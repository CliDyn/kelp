"""Seeds weighted by their share of the volume transport through a section:
``kelp.statistics.seeding`` (the quadrature, with analytic velocity
functions) and ``utils/seed_by_transport.py`` (end to end on the on-disk
synthetic cases of ``_stats_synth``: the 2-D node-velocity case and the 3-D
node case of the golden runs).

Weights are magnitudes ``|T_ij|``; the sign of each seed's transport is kept
beside it (``sign``) and summed into ``instant_transport``.  All data is
synthetic.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.geometry import METERS_PER_DEG_LAT as MPD
from kelp.statistics.seeding import n_split, seeds_by_transport
from tests import _stats_synth as synth

REPO = Path(__file__).resolve().parents[1]
T0 = synth.T0
FILE_DT = synth.FILE_DT

#: A meridional section at 10E from 40N to 42N in 8 pieces, vertex order northward:
#: its + side (the left of the vertex order) is the west.
MERIDIONAL = dict(lon_a=np.full(8, 10.0), lat_a=40.0 + 0.25 * np.arange(8),
                  lon_b=np.full(8, 10.0), lat_b=40.25 + 0.25 * np.arange(8))
DEPTH = [0.0, 100.0, 300.0]


def _uniform(u, v, calls=None):
    def vel(lon, lat, z, rs):
        if calls is not None:
            calls.append((np.array(lon), np.array(lat), None if z is None else np.array(z), rs))
        return np.full(np.shape(lon), float(u)), np.full(np.shape(lon), float(v))
    return vel


def _reversed(sec):
    return dict(lon_a=sec["lon_b"][::-1], lat_a=sec["lat_b"][::-1],
                lon_b=sec["lon_a"][::-1], lat_b=sec["lat_a"][::-1])


def _piece_metric(la, pa, lb, pb):
    c = math.cos(math.radians(0.5 * (pa + pb)))
    d = math.fmod(lb - la, 360.0)
    d = d - 360.0 if d > 180.0 else (d + 360.0 if d <= -180.0 else d)
    return d * c * MPD, (pb - pa) * MPD


# ---------------------------------------------------------------------------
# The library
# ---------------------------------------------------------------------------

def test_uniform_flow_gives_u_l_h():
    rows = seeds_by_transport(_uniform(-0.2, 0.0), **MERIDIONAL, depth_edges=DEPTH,
                              thickness=None, release_sec=[0.0], max_transport=2.0e4)
    want = 0.2 * 2 * MPD * 300.0
    assert abs(rows["weight"].sum() - want) <= 1e-9 * want
    assert rows["weight"].max() <= 2.0e4 and (rows["weight"] > 0).all()
    # westward flow crosses toward the + side (the west of a northward section)
    assert (rows["sign"] == 1).all()
    assert abs(rows["instant_transport"][0] - want) <= 1e-9 * want
    assert rows["instant_weight"][0] == rows["weight"].sum()
    assert rows["instant_rows"][0] == rows["weight"].size


def test_plus_side_is_the_left_of_the_vertex_order():
    want = 0.2 * 2 * MPD * 300.0
    kw = dict(depth_edges=DEPTH, thickness=None, release_sec=[0.0], max_transport=2.0e4)
    east = seeds_by_transport(_uniform(0.2, 0.0), **MERIDIONAL, **kw)
    assert (east["sign"] == -1).all() and (east["weight"] > 0).all()
    assert abs(east["instant_transport"][0] + want) <= 1e-9 * want
    assert seeds_by_transport(_uniform(0.2, 0.0), **MERIDIONAL, direction="positive",
                              **kw)["weight"].size == 0
    neg = seeds_by_transport(_uniform(0.2, 0.0), **MERIDIONAL, direction="negative", **kw)
    assert neg["weight"].size == east["weight"].size
    # the section reversed: its + side is the east
    rev = seeds_by_transport(_uniform(0.2, 0.0), **_reversed(MERIDIONAL), **kw)
    assert (rev["sign"] == 1).all()
    assert abs(rev["instant_transport"][0] - want) <= 1e-9 * want
    # a zonal section eastward: its + side is the north
    zonal = dict(lon_a=np.array([10.0]), lat_a=np.array([40.0]),
                 lon_b=np.array([10.5]), lat_b=np.array([40.0]))
    north = seeds_by_transport(_uniform(0.0, 0.1), **zonal, **kw)
    assert (north["sign"] == 1).all()


def test_oblique_section_uses_the_tangent_plane_length():
    k = np.arange(10, dtype=np.float64)
    ob = dict(lon_a=10.0 + 0.2 * k, lat_a=60.0 + 0.1 * k,
              lon_b=10.2 + 0.2 * k, lat_b=60.1 + 0.1 * k)
    rows = seeds_by_transport(_uniform(0.1, 0.3), **ob, depth_edges=DEPTH, thickness=None,
                              release_sec=[0.0], max_transport=5.0e3)
    want = 0.0
    for la, pa, lb, pb in zip(ob["lon_a"], ob["lat_a"], ob["lon_b"], ob["lat_b"]):
        dx, dy = _piece_metric(la, pa, lb, pb)
        want += (0.3 * dx - 0.1 * dy) * 300.0
    assert want > 0
    assert abs(rows["instant_transport"][0] - want) <= 1e-12 * want
    assert rows["weight"].max() <= 5.0e3


def test_n_split_is_the_smallest_n():
    assert ([n_split(t, 1.0) for t in (1.0, 1.0000001, 4.0, 4.0000001, 8.99, 9.0, 1e-9)]
            == [1, 2, 2, 3, 3, 3, 1])
    assert n_split(150000.0, 2.0e4) == 3 and n_split(-150000.0, 2.0e4) == 3
    assert n_split(5.0, 1.0, power=1) == 5 and n_split(5.0000001, 1.0, power=1) == 6
    assert n_split(0.0, 1.0) == 1
    for bad in ((math.inf, 1.0), (math.nan, 1.0), (1.0, 0.0), (1.0, -1.0), (1.0, math.nan),
                (1.0, math.inf), (1e300, 1e-300)):
        with pytest.raises(ValueError):                     # never an endless loop
            n_split(*bad)
    # the smallest n by construction over a range of ratios
    for t in np.linspace(0.0, 400.0, 4001):
        n = n_split(float(t), 1.0)
        assert t / n ** 2 <= 1.0 and (n == 1 or t / (n - 1) ** 2 > 1.0)


def _sheared(lon, lat, z, rs):
    lat = np.asarray(lat, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    return -0.1 * (1.0 + 4.0 * (lat - 40.0)) * (1.0 + z / 100.0), np.zeros_like(lat)


def test_each_sub_cell_has_its_own_weight():
    one = dict(lon_a=np.array([10.0]), lat_a=np.array([40.0]),
               lon_b=np.array([10.0]), lat_b=np.array([40.25]))
    dy = 0.25 * MPD
    rows = seeds_by_transport(_sheared, **one, depth_edges=[0.0, 100.0], thickness=None,
                              release_sec=[0.0], max_transport=1.0e4)
    t_c = 0.1 * (1.0 + 4.0 * 0.125) * 1.5 * dy * 100.0
    n = n_split(t_c, 1.0e4)
    assert n >= 3 and rows["weight"].size == n * n
    assert (rows["n"] == n).all()
    want_lat, want_z, want_w = [], [], []
    for i in range(n):                                   # along the piece, then down
        for j in range(n):
            lat = 40.0 + (i + 0.5) / n * 0.25
            z = (j + 0.5) / n * 100.0
            want_lat.append(lat)
            want_z.append(z)
            want_w.append(0.1 * (1.0 + 4.0 * (lat - 40.0)) * (1.0 + z / 100.0) * dy * 100.0
                          / n ** 2)
    np.testing.assert_allclose(rows["lat"], want_lat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows["depth"], want_z, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rows["weight"], want_w, rtol=1e-13, atol=0)
    assert np.unique(rows["weight"]).size > n          # not the centre's weight repeated


def test_direction_filter_acts_per_sub_cell():
    one = dict(lon_a=np.array([10.0]), lat_a=np.array([40.0]),
               lon_b=np.array([10.0]), lat_b=np.array([40.25]))

    def vel(lon, lat, z, rs):                 # changes sign at 40.1N; the centre is positive
        lat = np.asarray(lat, dtype=np.float64)
        return -(lat - 40.1), np.zeros_like(lat)
    kw = dict(depth_edges=[0.0, 100.0], thickness=None, release_sec=[0.0],
              max_transport=5.0e3)
    both = seeds_by_transport(vel, **one, **kw)
    assert both["weight"].size == 16 and (both["n"] == 4).all()
    pos = seeds_by_transport(vel, **one, direction="positive", **kw)
    neg = seeds_by_transport(vel, **one, direction="negative", **kw)
    assert pos["weight"].size == 8 and neg["weight"].size == 8
    assert (pos["lat"] > 40.1).all() and (neg["lat"] < 40.1).all()
    assert (pos["sign"] == 1).all() and (neg["sign"] == -1).all()
    assert pos["instant_filtered"][0] == 8 and neg["instant_filtered"][0] == 8
    assert math.isclose(pos["instant_transport"][0] + neg["instant_transport"][0],
                        both["instant_transport"][0], rel_tol=1e-12)


def test_dry_and_zero_points_give_no_row():
    def vel(lon, lat, z, rs):
        lat = np.asarray(lat, dtype=np.float64)
        u = np.where(lat > 41.0, np.nan, -0.2)
        return u, np.where(lat > 41.0, np.nan, 0.0)
    kw = dict(depth_edges=DEPTH, thickness=None, release_sec=[0.0], max_transport=2.0e4)
    rows = seeds_by_transport(vel, **MERIDIONAL, **kw)
    half = 0.5 * 0.2 * 2 * MPD * 300.0
    assert abs(rows["weight"].sum() - half) <= 1e-9 * half
    assert (rows["lat"] < 41.0).all() and rows["instant_nan"][0] > 0
    zero = seeds_by_transport(_uniform(0.0, 0.0), **MERIDIONAL, **kw)
    assert zero["weight"].size == 0
    assert zero["instant_zero"][0] == zero["instant_cells"][0] == 16    # no split: one per cell
    assert zero["instant_transport"][0] == 0.0


def test_finer_split_converges_to_the_section_transport():
    sec = dict(lon_a=np.full(4, 10.0), lat_a=40.0 + 0.5 * np.arange(4),
               lon_b=np.full(4, 10.0), lat_b=40.5 + 0.5 * np.arange(4))

    def vel(lon, lat, z, rs):                 # u_n = 0.3 cos(2.5 s) exp(-z / 150), s in [0, 1]
        s = (np.asarray(lat, dtype=np.float64) - 40.0) / 2.0
        return (-0.3 * np.cos(2.5 * s) * np.exp(-np.asarray(z, dtype=np.float64) / 150.0),
                np.zeros_like(s))
    exact = 0.3 * (math.sin(2.5) / 2.5) * 2.0 * MPD * 150.0 * (1.0 - math.exp(-2.0))
    errs = []
    for mx in (1e6, 1e5, 1e4, 1e3):
        rows = seeds_by_transport(vel, **sec, depth_edges=DEPTH, thickness=None,
                                  release_sec=[0.0], max_transport=mx)
        errs.append(abs(rows["instant_transport"][0] - exact) / exact)
    # measured 2.4e-2, 3.1e-3, 4.8e-4, 5.6e-5
    assert all(b < a for a, b in zip(errs, errs[1:])), errs
    assert 1e-2 < errs[0] < 5e-2 and errs[-1] < 1e-4, errs


def test_two_d_split_is_along_the_piece():
    calls = []
    rows = seeds_by_transport(_uniform(-0.2, 0.0, calls), **MERIDIONAL, depth_edges=None,
                              thickness=50.0, release_sec=[0.0], max_transport=1.0e5)
    assert len(calls) == 2 and all(c[2] is None for c in calls)     # no depth in 2-D
    t = 0.2 * 0.25 * MPD * 50.0                    # per piece
    n = n_split(t, 1.0e5, power=1)
    assert n == 3 and rows["weight"].size == 8 * n
    assert (rows["depth"] == 0.0).all()
    np.testing.assert_allclose(rows["weight"], t / n, rtol=1e-14)
    np.testing.assert_allclose(rows["lat"][:n], 40.0 + 0.25 * (np.arange(n) + 0.5) / n,
                               rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="depth_edges, thickness: give exactly one"):
        seeds_by_transport(_uniform(-0.2, 0.0), **MERIDIONAL, depth_edges=DEPTH,
                           thickness=50.0, release_sec=[0.0], max_transport=1.0e5)
    with pytest.raises(ValueError, match="depth_edges, thickness: give exactly one"):
        seeds_by_transport(_uniform(-0.2, 0.0), **MERIDIONAL, depth_edges=None,
                           thickness=None, release_sec=[0.0], max_transport=1.0e5)


def test_section_across_the_antimeridian():
    from kelp.statistics.lines import build_line_set
    kw = dict(depth_edges=DEPTH, thickness=None, release_sec=[0.0], max_transport=2.0e4)

    def pieces(coords):
        ls = build_line_set([{"name": "s", "coords": np.array(coords),
                              "depth_range": None, "segment_ids": None}], 40.0)
        return dict(lon_a=np.asarray(ls.lon_a), lat_a=np.asarray(ls.lat_a),
                    lon_b=np.asarray(ls.lon_b), lat_b=np.asarray(ls.lat_b))
    calls = []
    across = pieces([[179.5, 10.0], [-179.5, 12.0]])
    rows = seeds_by_transport(_uniform(0.1, 0.3, calls), **across, **kw)
    shifted = seeds_by_transport(_uniform(0.1, 0.3), **pieces([[-0.5, 10.0], [0.5, 12.0]]),
                                 **kw)
    dx, dy = _piece_metric(179.5, 10.0, -179.5, 12.0)
    assert abs(dx - 1.0 * math.cos(math.radians(11.0)) * MPD) < 1e-6      # 1 degree, not -359
    want = 0.0
    for la, pa, lb, pb in zip(*(across[k] for k in ("lon_a", "lat_a", "lon_b", "lat_b"))):
        dx, dy = _piece_metric(la, pa, lb, pb)
        want += (0.3 * dx - 0.1 * dy) * 300.0
    assert abs(rows["instant_transport"][0] - want) <= 1e-9 * abs(want)
    assert abs(rows["instant_transport"][0] - shifted["instant_transport"][0]) <= \
        1e-12 * abs(want)
    assert rows["weight"].size == shifted["weight"].size
    for lon, *_ in calls:
        assert ((lon >= -180.0) & (lon < 180.0)).all()
    assert ((rows["lon"] >= -180.0) & (rows["lon"] < 180.0)).all()
    assert (np.abs(rows["lon"]) > 179.0).all()


def test_release_instants_are_rows_in_order():
    def vel(lon, lat, z, rs):
        return np.full(np.shape(lon), -0.1 if rs == 0.0 else -0.3), np.zeros(np.shape(lon))
    rows = seeds_by_transport(vel, **MERIDIONAL, depth_edges=DEPTH, thickness=None,
                              release_sec=[7200.0, 0.0], max_transport=2.0e4)
    q = rows["instant"]
    assert (np.diff(q) >= 0).all() and q[0] == 0 and q[-1] == 1
    assert (rows["release_sec"][q == 0] == 7200.0).all()
    assert (rows["release_sec"][q == 1] == 0.0).all()
    tr = rows["instant_transport"]
    assert math.isclose(tr[0], 3.0 * tr[1], rel_tol=1e-12)
    assert math.isclose(tr[1], 0.1 * 2 * MPD * 300.0, rel_tol=1e-9)
    assert (rows["instant_rows"] == np.bincount(q)).all()


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

def _tool():
    spec = importlib.util.spec_from_file_location("seed_by_transport_tool",
                                                  REPO / "utils" / "seed_by_transport.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod              # the module's dataclass looks itself up there
    spec.loader.exec_module(mod)
    return mod


#: a counts item weighted by the seed file's fifth column
WEIGHTED_STATS = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
                  "weights": {"quantum": 1.0, "units": "m3 s-1"},
                  "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g",
                             "weighted": True}]}


def _write_lin(path):
    """``unod`` / ``vnod`` of the 2-D case: westward and changing along the section."""
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as src:
        ds = src.load()
    t = np.asarray(ds["time"].values, dtype=np.float64)
    gx, gy = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)
    lon, lat = gx.ravel()[None, :], gy.ravel()[None, :]
    ds["unod"] = (("time", "nod2"), -0.2 - 0.05 * (lat - 5.0) + 0.01 * (lon - 5.0)
                  + 1e-6 * t[:, None])
    ds["vnod"] = (("time", "nod2"), 0.05 + 0.0 * lat + 0.0 * t[:, None])
    ds.to_netcdf(path)


def _case2d(tmp_path, statistics=None, **kw):
    yml = synth.case_2d_yaml(tmp_path, statistics=statistics, node_velocity=True,
                             n_steps=3, **kw)
    from kelp.core.config import load_config
    _write_lin(load_config(str(yml)).data.ncinput)
    return yml


def _dump_run_yaml(cfg, path):
    """An ``AppConfig`` as a YAML file of its non-default fields."""
    doc = {}
    for section in ("mode", "numerics", "mesh", "data", "time"):
        obj = getattr(cfg, section)
        default = type(obj)()
        doc[section] = {f.name: synth._yaml_value(getattr(obj, f.name))
                        for f in dataclasses.fields(obj)
                        if getattr(obj, f.name) != getattr(default, f.name)}
    doc["mesh"].update(doc["mesh"].pop("options", {}))      # keys of the section in a file
    Path(path).write_text(yaml.safe_dump(doc, sort_keys=False))
    return Path(path)


def _case3d(tmp_path):
    from tests.test_statistics_velocity import _cfg3d
    cfg, _ = _cfg3d(tmp_path)
    return _dump_run_yaml(cfg, Path(tmp_path) / "run3d.yaml"), cfg


GATE = [{"name": "gate", "coords": [[5.0, 4.0], [5.0, 6.0]]}]


def _job(tmp_path, run_config, name="job.yaml", **keys):
    doc = {"config": str(run_config), "section": {"inline": GATE}, "max_piece_km": 50.0,
           "thickness": 50.0, "release_sec": [0.0, 3600.0], "max_transport": 1.0e5,
           "output": "transport_seeds.dat"}
    for k, v in keys.items():
        if v is None:
            doc.pop(k, None)
        else:
            doc[k] = v
    path = Path(tmp_path) / name
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _printed(out):
    sums = {}
    for line in out.splitlines():
        if line.startswith("release_sec "):
            rs = float(line.split()[1].rstrip(":"))
            w = float(line.split("sum of weights ")[1].split()[0])
            net = float(line.split("+ side ")[1].split()[0])
            sums[rs] = (w, net)
    return sums


def test_tool_writes_a_seed_file_a_run_reads(tmp_path, capsys):
    from kelp.core.config import load_config
    from kelp.core.release import read_particle_offset, read_seed_weights, read_seeds_with_release
    tool = _tool()
    yml = _case2d(tmp_path, statistics=WEIGHTED_STATS)
    job = _job(tmp_path, yml)
    assert tool.main([str(job)]) == 0
    out = capsys.readouterr().out
    seeds = tmp_path / "transport_seeds.dat"
    lon, lat, z, rs = read_seeds_with_release(str(seeds))
    w = read_seed_weights(str(seeds))
    assert lon.size == w.size > 0 and (z == 0.0).all() and (w > 0).all()
    assert read_particle_offset(str(seeds)) is None
    sums = _printed(out)
    assert sorted(sums) == [0.0, 3600.0]
    for r, (total, net) in sums.items():
        assert w[rs == r].sum() == total                         # the printed sums, exactly
        assert net > 0.0                                          # westward across a northward gate
    assert "largest N: " in out
    text = seeds.read_text()
    assert "time.n_pulses: 1" in text and "m3 s-1" in text
    # a weighted run on the file starts without a rounding warning for the release times
    cfg = load_config(str(yml))
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(
        cfg.data, inicloud=str(seeds), output_path=str(tmp_path / "run.zarr")))
    from kelp.tracking import run_tracking
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(cfg)
    assert not [c for c in caught if "release" in str(c.message)], \
        [str(c.message) for c in caught]
    assert (tmp_path / "run_stats.zarr").is_dir()
    # --force replaces the output; without it the existing file is refused
    assert tool.main([str(job)]) == 1
    assert tool.main([str(job), "--force"]) == 0


def test_tool_weights_equal_the_library_on_the_sampled_velocity(tmp_path):
    from kelp.core.release import read_seed_weights, read_seeds_with_release
    from kelp.statistics import FlowSampler
    tool = _tool()
    yml, cfg = _case3d(tmp_path)
    gate = [{"name": "gate", "coords": [[4.8, 4.7], [5.2, 5.3]]}]
    job = _job(tmp_path, yml, thickness=None, depth_edges=[0.0, 20.0, 60.0],
               section={"inline": gate}, max_piece_km=10.0, max_transport=1.0e4)
    assert tool.main([str(job)]) == 0
    lon, lat, z, rs = read_seeds_with_release(str(tmp_path / "transport_seeds.dat"))
    w = read_seed_weights(str(tmp_path / "transport_seeds.dat"))
    j = tool.load_job(job, force=True)
    with FlowSampler(cfg) as fs:
        lib = seeds_by_transport(tool.sampler_velocity(fs), lon_a=j.lon_a, lat_a=j.lat_a,
                                 lon_b=j.lon_b, lat_b=j.lat_b, depth_edges=[0.0, 20.0, 60.0],
                                 thickness=None, release_sec=[0.0, 3600.0],
                                 max_transport=1.0e4, bed=tool.sampler_bed(fs),
                                 ahead_m=tool.AHEAD_M)
    for name, col in (("lon", lon), ("lat", lat), ("depth", z), ("release_sec", rs),
                      ("weight", w)):
        np.testing.assert_array_equal(col, lib[name], err_msg=name)
    assert ((z > 0.0) & (z < 60.0)).all() and (lib["n"] > 1).any()


def _refusals_2d(tmp_path, yml):
    """(job keys, key the message starts with, a fragment of the message)."""
    geo = tmp_path / "gate.geojson"
    geo.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"name": "gate", "depth_range": [0, 100]},
        "geometry": {"type": "LineString", "coordinates": [[5.0, 4.0], [5.0, 6.0]]}}]}))
    inline_dr = [{"name": "gate", "coords": [[5.0, 4.0], [5.0, 6.0]], "depth_range": [0, 50]}]
    return [
        (dict(colour="red"), "colour", "unknown key"),
        (dict(config=None), "config", "missing"),
        (dict(section=None), "section", "missing"),
        (dict(release_sec=None), "release_sec", "missing"),
        (dict(max_transport=None), "max_transport", "missing"),
        (dict(output=None), "output", "missing"),
        (dict(thickness=None, depth_edges=[0.0, 50.0]), "depth_edges", "the run is 2-D"),
        (dict(thickness=None), "thickness", "missing"),
        (dict(depth_edges=[0.0, 50.0]), "depth_edges", "given together with thickness"),
        (dict(thickness=0.0), "thickness", "got 0.0"),
        (dict(thickness=float("inf")), "thickness", "got inf"),
        (dict(thickness="50"), "thickness", "is text"),
        (dict(max_piece_km=0.0), "max_piece_km", "got 0.0"),
        (dict(max_transport=-1.0), "max_transport", "got -1.0"),
        (dict(max_transport="1e4"), "max_transport", "write 10000.0 or 1.0e+4"),
        (dict(max_transport=float("nan")), "max_transport", "got nan"),
        (dict(direction="up"), "direction", "positive, negative, both"),
        (dict(release_sec=[]), "release_sec", "got []"),
        (dict(release_sec=[-3600.0]), "release_sec", "the entry -3600.0"),
        (dict(release_sec=[float("inf")]), "release_sec", "the entry inf"),
        (dict(release_sec=[1800.0]), "release_sec", "not a whole number"),
        (dict(release_sec=[0.0, 0.0000001]), "release_sec", "same release step"),
        (dict(section={"file": str(geo)}), "section.file: line 'gate': depth_range",
         "depth_range is not read"),
        (dict(section={"inline": inline_dr}), "section.inline[0].depth_range",
         "remove it or give the range as depth_edges"),
        (dict(section={"inline": GATE, "file": str(geo)}), "section", "got"),
        (dict(config=str(tmp_path / "missing.yaml")), "config", "is not a file"),
    ]


def test_tool_refusals(tmp_path, monkeypatch, capsys):
    import re

    import kelp.statistics.velocity as velocity
    tool = _tool()
    yml = _case2d(tmp_path / "c2")
    opened = []
    real_init = velocity.FlowSampler.__init__

    def spy_init(self, *a, **k):
        opened.append(1)
        return real_init(self, *a, **k)
    monkeypatch.setattr(velocity.FlowSampler, "__init__", spy_init)
    for n, (keys, key, fragment) in enumerate(_refusals_2d(tmp_path, yml)):
        job = _job(tmp_path, yml, name=f"job{n}.yaml", **keys)
        assert tool.main([str(job)]) == 1, keys
        err = capsys.readouterr().err
        assert err.startswith(f"error: {key}:"), (keys, err)
        assert fragment in err and "valid:" in err, (keys, err)
    # 3-D: thickness is the layer of a 2-D run
    yml3, _ = _case3d(tmp_path / "c3")
    job = _job(tmp_path, yml3, name="job3d.yaml")
    with pytest.raises(ValueError, match=r"^thickness: the run is 3-D"):
        tool.load_job(job)
    job = _job(tmp_path, yml3, name="job3d_none.yaml", thickness=None)
    with pytest.raises(ValueError, match=r"^depth_edges: the run is 3-D .*missing"):
        tool.load_job(job)
    for bad in ([0.0], [0.0, float("nan")], [10.0, 5.0], [0.0, 10.0, 10.0]):
        job = _job(tmp_path, yml3, name="job3d_bad.yaml", thickness=None, depth_edges=bad)
        with pytest.raises(ValueError, match=r"^depth_edges: got"):
            tool.load_job(job)
    # a pulsed run, release dates, several realizations
    for name, value, key in (("n_pulses", 2, "time.n_pulses"),
                             ("release_dates", [T0], "time.release_dates"),
                             ("num_runs", 2, "time.num_runs")):
        doc = yaml.safe_load(Path(yml).read_text())
        doc["time"][name] = value
        if name == "n_pulses":
            doc["time"]["pulse_interval"] = 3600.0
        other = tmp_path / f"run_{name}.yaml"
        other.write_text(yaml.safe_dump(doc))
        with pytest.raises(ValueError, match=rf"^{re.escape(key)}: "):
            tool.load_job(_job(tmp_path, other, name=f"job_{name}.yaml"))
    assert opened == []                         # every refusal above came before the data
    # an existing output without --force
    (tmp_path / "transport_seeds.dat").write_text("1 2 0 0 1\n")
    with pytest.raises(ValueError, match=r"^output: .*exists; valid: .*--force"):
        tool.load_job(_job(tmp_path, yml, name="job_exists.yaml"))
    assert opened == []
    # no row: the direction filter took all, or every velocity was NaN
    job = _job(tmp_path, yml, name="job_dir.yaml", direction="negative", output="d.dat")
    assert tool.main([str(job)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: section: the job yields no seed: the direction filter took "
                          "all"), err
    off = [{"name": "far", "coords": [[20.0, 4.0], [20.0, 6.0]]}]
    job = _job(tmp_path, yml, name="job_nan.yaml", section={"inline": off}, output="n.dat")
    assert tool.main([str(job)]) == 1
    err = capsys.readouterr().err
    assert "every velocity was NaN" in err, err
    assert not (tmp_path / "d.dat").exists() and not (tmp_path / "n.dat").exists()


def test_tool_on_a_two_d_case(tmp_path):
    import kelp.statistics.velocity as velocity
    from kelp.core.release import read_seeds_with_release
    tool = _tool()
    yml = _case2d(tmp_path)
    seen = []
    real = velocity.FlowSampler.velocity

    def spy(self, lon, lat, z=None, *, release_sec=0.0):
        seen.append(z)
        return real(self, lon, lat, z, release_sec=release_sec)
    mp = pytest.MonkeyPatch()
    mp.setattr(velocity.FlowSampler, "velocity", spy)
    try:
        assert tool.main([str(_job(tmp_path, yml))]) == 0
    finally:
        mp.undo()
    assert seen and all(z is None for z in seen)          # the wrapper hands no depth
    # the wrapper drops a depth in a 2-D run on its own, whatever the caller hands it
    from kelp.core.config import load_config
    from kelp.statistics import FlowSampler
    with FlowSampler(load_config(str(yml))) as fs:
        u, v = tool.sampler_velocity(fs)(np.array([5.0]), np.array([5.0]), np.zeros(1), 0.0)
    assert np.isfinite(u).all() and np.isfinite(v).all()
    lon, lat, z, rs = read_seeds_with_release(str(tmp_path / "transport_seeds.dat"))
    assert (z == 0.0).all() and lon.size > 0
    assert set(rs.tolist()) == {0.0, 3600.0}
    # the flow goes to the west: every seed stands 1 cm to the east of the section
    np.testing.assert_allclose((lon - 5.0) * MPD * np.cos(np.radians(lat)), tool.AHEAD_M, rtol=1e-3)


def test_header_does_not_disturb_the_seed_header_parser(tmp_path):
    from kelp.core.release import read_particle_offset
    tool = _tool()
    yml = _case2d(tmp_path)
    assert tool.main([str(_job(tmp_path, yml))]) == 0
    seeds = tmp_path / "transport_seeds.dat"
    assert read_particle_offset(str(seeds)) is None
    sys.path.insert(0, str(REPO / "utils"))
    try:
        from split_seeds import split_seeds
    finally:
        sys.path.remove(str(REPO / "utils"))
    with pytest.warns(UserWarning, match="sharded runs"):
        shards = split_seeds(seeds, 2, outdir=tmp_path / "shards")
    n = 0
    for k, shard in enumerate(shards):
        rows = [ln for ln in Path(shard).read_text().splitlines()
                if ln.strip() and not ln.startswith("#")]
        assert rows and all(len(r.split()) == 5 for r in rows)
        n += len(rows)
    data = [ln for ln in seeds.read_text().splitlines() if not ln.startswith("#")]
    assert n == len(data)
    # a header line the parser would read as a shard header is refused
    from kelp.statistics.seeding import write_seed_file
    rows = {c: np.zeros(1) for c in ("lon", "lat", "depth", "release_sec", "weight")}
    with pytest.raises(ValueError, match="particle-offset header"):
        write_seed_file(tmp_path / "x.dat", rows, ["see particle_offset below"])
    assert not (tmp_path / "x.dat").exists()


# ---------------------------------------------------------------------------
# Fixes of the job checks, the shipped example, a backward run, two lines
# ---------------------------------------------------------------------------

def test_n_split_refuses_a_ratio_it_cannot_count():
    assert n_split(2.0 ** 52, 1.0) == 2 ** 26
    with pytest.raises(ValueError, match=r"^max_transport: .*above 2\*\*52"):
        n_split(2.0 ** 53, 1.0)
    with pytest.raises(ValueError, match=r"^max_transport: "):
        n_split(1.0e6, 1.0e-12, power=1)


def test_library_refuses_depth_edges_above_the_surface():
    with pytest.raises(ValueError, match=r"^depth_edges: .*positive down"):
        seeds_by_transport(_uniform(-0.2, 0.0), **MERIDIONAL, depth_edges=[-10.0, 0.0, 50.0],
                           release_sec=[0.0], max_transport=1.0e6)


def test_tool_refuses_depth_dt_and_release_past_the_run(tmp_path):
    tool = _tool()
    yml3, _ = _case3d(tmp_path / "c3")
    job = _job(tmp_path, yml3, name="neg.yaml", thickness=None, depth_edges=[-50.0, 0.0, 30.0])
    with pytest.raises(ValueError, match=r"^depth_edges: got .*positive down"):
        tool.load_job(job)
    yml = _case2d(tmp_path / "c2")                       # 3 steps of numerics.dt = 3600
    job = _job(tmp_path, yml, name="end.yaml", release_sec=[0.0, 10800.0])
    with pytest.raises(ValueError, match=r"^release_sec: the entry 10800.0 is the release step "
                                         r"3, at or past the end of the run \(3 steps"):
        tool.load_job(job)
    assert tool.load_job(_job(tmp_path, yml, name="last.yaml",
                              release_sec=[7200.0])).release_sec == (7200.0,)
    # the run's length from time.duration_days
    doc = yaml.safe_load(Path(yml).read_text())
    doc["time"].pop("n_steps")
    doc["time"]["duration_days"] = 0.125                  # 10800 s: 3 steps
    dur = tmp_path / "run_duration.yaml"
    dur.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match=r"^release_sec: .*at or past the end of the run"):
        tool.load_job(_job(tmp_path, dur, name="dur.yaml", release_sec=[10800.0]))
    for bad in (0.0, -3600.0, float("nan"), float("inf")):
        doc = yaml.safe_load(Path(yml).read_text())
        doc["numerics"]["dt"] = bad
        other = tmp_path / "run_dt.yaml"
        other.write_text(yaml.safe_dump(doc))
        with pytest.raises(ValueError, match=r"^numerics.dt: .*a finite step above 0"):
            tool.load_job(_job(tmp_path, other, name="dt.yaml"))


def test_the_shipped_example_parses(tmp_path):
    """The example job, with its config and section replaced by files of a
    synthetic case, passes every check of the job."""
    tool = _tool()
    doc = yaml.safe_load((REPO / "utils" / "seed_by_transport_example.yaml").read_text())
    assert isinstance(doc["max_transport"], float), doc["max_transport"]
    yml3, cfg = _case3d(tmp_path / "c3")
    geo = tmp_path / "section.geojson"
    geo.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"name": "gate"},
        "geometry": {"type": "LineString", "coordinates": [[5.0, 4.0], [5.0, 6.0]]}}]}))
    doc3 = yaml.safe_load(Path(yml3).read_text())
    doc3["numerics"]["dt"] = 86400.0
    doc3["time"]["n_steps"] = 3
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump(doc3))
    text = (REPO / "utils" / "seed_by_transport_example.yaml").read_text()
    job = tmp_path / "example.yaml"
    job.write_text(text)
    j = tool.load_job(job)
    assert j.max_transport == 1.0e4 and j.depth_edges == (0.0, 50.0, 100.0, 200.0)
    assert j.release_sec == (0.0, 86400.0, 172800.0) and j.direction == "both"
    assert j.output == tmp_path / "seeds_by_transport.dat"


def test_backward_run_takes_the_velocity_of_its_release_steps(tmp_path):
    """mode.time_dir: -1 started at the last record: release step r reads the
    flow r steps back in time, and the weights follow the time-dependent u."""
    from kelp.core.release import read_seed_weights, read_seeds_with_release
    tool = _tool()
    yml = _case2d(tmp_path, n_time=6)
    doc = yaml.safe_load(Path(yml).read_text())
    t_last = np.datetime64(str(T0)) + np.timedelta64(5, "h")
    doc["mode"]["time_dir"] = -1.0
    doc["time"]["start_date"] = str(t_last)
    back = tmp_path / "run_back.yaml"
    back.write_text(yaml.safe_dump(doc))
    job = _job(tmp_path, back, release_sec=[0.0, 3600.0, 7200.0], max_transport=1.0e12,
               max_piece_km=1.0e4)
    assert tool.main([str(job)]) == 0
    lon, lat, z, rs = read_seeds_with_release(str(tmp_path / "transport_seeds.dat"))
    w = read_seed_weights(str(tmp_path / "transport_seeds.dat"))
    # u = -0.2 - 0.05 (lat - 5) + 1e-6 t on lon 5, v = 0.05; one piece, N = 1:
    # T = (v dx - u dy) h at the section's centre (lat 5), dx = 0
    for r in (0.0, 3600.0, 7200.0):
        t = 5 * 3600.0 - r
        expected = 0.2 * 2.0 * MPD * 50.0 - 1e-6 * t * 2.0 * MPD * 50.0
        got = w[rs == r]
        assert got.size == 1 and abs(got[0] - expected) <= 1e-9 * expected, (r, got, expected)


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
@pytest.mark.parametrize("rotation", [None, [30.0, 40.0, 20.0]])
def test_the_release_section_counts_every_seed(tmp_path, rotation, time_dir):
    """The weighted crossings of the section the seeds stand on are its transport, in each of the two
    directions, forward and backward: the flow turns from the east to the west along it.  A seed
    exactly on the line would count only when it leaves to the west, and on a rotated mesh the
    rounding of its position would decide.  Mutants: seeds on the line; behind it."""
    import xarray as xr
    from kelp.core.config import load_config
    from kelp.core.release import read_seeds_with_release
    from kelp.statistics import open_statistics
    from kelp.tracking import run_tracking
    stats = {"weights": {"quantum": 1.0, "units": "m3 s-1"},
             "items": [{"name": "x", "type": "crossings", "by": ["direction"], "weighted": True,
                        "lines": {"inline": GATE}}]}
    kw = {} if rotation is None else {"rotation": rotation}
    yml = _case2d(tmp_path, statistics=stats, n_time=6, **kw)
    data = load_config(str(yml)).data.ncinput
    with xr.open_dataset(data, decode_times=False) as src:
        ds = src.load()
    lat = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)[1].ravel()
    ds["unod"] = ds["unod"] * 0.0 - 0.3 * (lat - 5.0)
    ds["vnod"] = ds["vnod"] * 0.0
    ds.to_netcdf(data)
    doc = yaml.safe_load(Path(yml).read_text())
    if time_dir < 0:
        doc["mode"]["time_dir"] = -1.0
        doc["time"]["start_date"] = str(np.datetime64(str(T0)) + np.timedelta64(5, "h"))
    doc["data"]["inicloud"] = str(tmp_path / "transport_seeds.dat")
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump(doc))
    tool = _tool()
    job = _job(tmp_path, run, release_sec=[0.0])
    assert tool.main([str(job)]) == 0
    rows = tool.compute_rows(tool.load_job(job, force=True))
    want = [float(rows["weight"][rows["sign"] == s].sum()) for s in (1, -1)]
    assert min(want) > 1e5
    run_tracking(load_config(str(run)))
    out = Path(load_config(str(run)).data.output_path)
    got = open_statistics(str(out.with_name(out.stem + "_stats.zarr"))).items["x"]["weight"].values
    np.testing.assert_allclose(got.ravel(), want, atol=rows["weight"].size)
    lon = read_seeds_with_release(str(tmp_path / "transport_seeds.dat"))[0]
    assert 0 < np.abs(lon - 5.0).max() * MPD < 0.02


def test_section_of_two_lines(tmp_path):
    """Two lines of one section: each gives the rows of its own pieces, in
    the order of the lines, and the sums add up."""
    from kelp.core.release import read_seed_weights, read_seeds_with_release
    tool = _tool()
    yml = _case2d(tmp_path)
    two = [{"name": "south", "coords": [[5.0, 4.0], [5.0, 5.0]]},
           {"name": "north", "coords": [[6.0, 5.0], [6.0, 6.0]]}]
    job = _job(tmp_path, yml, section={"inline": two}, release_sec=[0.0],
               max_transport=1.0e12, max_piece_km=1.0e4)
    assert tool.main([str(job)]) == 0
    lon, lat, z, rs = read_seeds_with_release(str(tmp_path / "transport_seeds.dat"))
    w = read_seed_weights(str(tmp_path / "transport_seeds.dat"))
    j = tool.load_job(job, force=True)
    assert [line["name"] for line in j.lines] == ["south", "north"]
    np.testing.assert_allclose(lon, [5.0, 6.0], rtol=0, atol=2e-7)      # 1 cm beside the section
    np.testing.assert_allclose(lat, [4.5, 5.5], rtol=0, atol=1e-12)
    # u = -0.2 - 0.05 (lat - 5) + 0.01 (lon - 5) at t = 0, v = 0.05, dx = 0
    for k, (lo, la) in enumerate(((5.0, 4.5), (6.0, 5.5))):
        u = -0.2 - 0.05 * (la - 5.0) + 0.01 * (lo - 5.0)
        expected = -u * MPD * 50.0
        assert abs(w[k] - expected) <= 1e-9 * expected, (k, w[k], expected)


def test_a_section_taken_the_short_way_is_told(tmp_path):
    tool = _tool()
    wide = [{"name": "w200", "coords": [[-100.0, 5.0], [100.0, 5.0]]}]
    job = _job(tmp_path, _case2d(tmp_path), section={"inline": wide})
    with pytest.warns(UserWarning, match=r"section: 1 of 1 section lines .*line 'w200', .*through longitude 180"):
        tool.load_job(job, force=True)


# ---------------------------------------------------------------------------
# The bed: each depth cell is clipped to the run's bed
# ---------------------------------------------------------------------------

def test_cells_are_clipped_to_the_bed():
    """A bed at 130 m: the cell 100..300 m keeps 100..130 m, split from the
    transport of its wet part; the sum is u L 130 m exactly, no sub-cell lies
    below the bed, and a cell wholly below it gives no row."""
    calls = []
    beds = []

    def bed(lon, lat, rs):
        beds.append(np.array(lon))
        return np.full(np.shape(lon), 130.0)
    kw = dict(depth_edges=[0.0, 100.0, 300.0, 500.0], release_sec=[0.0], max_transport=2.0e5)
    rows = seeds_by_transport(_uniform(-0.2, 0.0, calls), **MERIDIONAL, bed=bed, **kw)
    exact = 0.2 * 2.0 * MPD * 130.0
    assert abs(rows["weight"].sum() - exact) <= 1e-12 * exact
    assert (rows["depth"] < 130.0).all() and (rows["depth"] > 0.0).all()
    cut = rows["depth"] > 100.0
    # the wet part's transport fixes N: 0.2 * 0.25 deg * 30 m, not the whole cell's
    t_wet = 0.2 * 0.25 * MPD * 30.0
    assert (rows["n"][cut] == n_split(t_wet, 2.0e5)).all()
    np.testing.assert_allclose(np.unique(rows["depth"][cut]),
                               100.0 + (np.arange(n_split(t_wet, 2.0e5)) + 0.5) * 30.0
                               / n_split(t_wet, 2.0e5), rtol=0, atol=1e-9)
    assert rows["instant_below_bed"][0] == 8                # the 300..500 cell of 8 pieces
    assert all(z is None or (z < 130.0).all() for _, _, z, _ in calls)
    assert len(calls) == 2 and len(beds) == 2
    with pytest.raises(ValueError, match=r"^bed: given for a 2-D layer"):
        seeds_by_transport(_uniform(-0.2, 0.0), **MERIDIONAL, thickness=50.0, bed=bed,
                           release_sec=[0.0], max_transport=1.0e6)
    with pytest.raises(ValueError, match=r"^bed: returned the shape"):
        seeds_by_transport(_uniform(-0.2, 0.0), **MERIDIONAL, bed=lambda lo, la, r: [1.0],
                           **kw)


def test_bed_read_per_column():
    """A bed that steps from 50 to 150 m half-way along one piece: each
    column clips its own cell, so the sum is u (L/2 50 + L/2 150) exactly
    when N is even."""
    def bed(lon, lat, rs):
        return np.where(np.asarray(lat) < 40.125, 50.0, 150.0)
    sec = dict(lon_a=np.array([10.0]), lat_a=np.array([40.0]), lon_b=np.array([10.0]),
               lat_b=np.array([40.25]))
    rows = seeds_by_transport(_uniform(-0.2, 0.0), **sec, depth_edges=[0.0, 200.0],
                              release_sec=[0.0], max_transport=6.0e4, bed=bed)
    n = int(rows["n"][0])
    assert n % 2 == 0
    exact = 0.2 * 0.125 * MPD * (50.0 + 150.0)
    assert abs(rows["weight"].sum() - exact) <= 1e-12 * exact
    shallow = rows["lat"] < 40.125
    assert (rows["depth"][shallow] < 50.0).all() and (rows["depth"][~shallow] > 50.0).any()


def _rows(cfg, gate, edges, max_transport=1.0e12, release_sec=(0.0,)):
    """The library's rows on the tool's velocity and bed of the run ``cfg``."""
    from kelp.statistics import FlowSampler
    from kelp.statistics.lines import build_line_set, load_lines
    tool = _tool()
    ls = build_line_set(load_lines({"inline": gate}), 1.0e4)
    with FlowSampler(cfg) as fs:
        return seeds_by_transport(tool.sampler_velocity(fs), lon_a=ls.lon_a, lat_a=ls.lat_a,
                                  lon_b=ls.lon_b, lat_b=ls.lat_b, depth_edges=edges,
                                  release_sec=list(release_sec), max_transport=max_transport,
                                  bed=tool.sampler_bed(fs))


def _fesom2_bed_cfg(tmp_path, depth):
    """The 3-D FESOM2 node case (levels 0/10/25/50/100 m, nodes 4..6 by 4..6
    degrees) with the bed ``depth(lon, lat)`` and u = -0.2, v = 0 in every
    layer, also below the bed (the run clamps a particle to its bed)."""
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests._fesom2_synth import write_meshdiag
    tmp = Path(tmp_path)
    tmp.mkdir(parents=True, exist_ok=True)
    case = synth.case_3d(n_time=4, node_velocity=True, depth=depth)
    mesh = case.mesh
    mesh_path = write_meshdiag(
        tmp / "fesom.mesh.diag.nc", "ugrid",
        geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat),
                  np.asarray(mesh.elem_nodes, dtype=np.int32) + 1),
        zbar=-np.asarray(mesh.sigma, dtype=np.float64),
        zbar_n_bottom=-np.asarray(mesh.depth, dtype=np.float64))
    ds = case.ds.copy(deep=True).assign_coords(
        time=("time", np.arange(4, dtype=np.float64) * FILE_DT,
              {"units": "seconds since 2001-01-31 00:00:00", "calendar": "proleptic_gregorian"}))
    ds["unod"] = (ds["unod"].dims, np.full(ds["unod"].shape, -0.2))
    ds["vnod"] = (ds["vnod"].dims, np.zeros(ds["vnod"].shape))
    nc = tmp / "vel3d.nc"
    ds.to_netcdf(nc)
    return AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod",
                        var_w="w", var_eta="ssh"),
        numerics=NumericsConfig(dt=FILE_DT, integrator="rk2", uv_interp="barycentric",
                                w_interp="barycentric", temporal_interp=True),
        mesh=MeshConfig(type="fesom2", meshpath=str(mesh_path)),
        data=DataConfig(ncinput=str(nc), inicloud=str(tmp / "none.dat"),
                        output_path=str(tmp / "out3d.nc"), time_averaging="instant"),
        time=TimeConfig(start_date=T0, n_steps=3))


def _check_wet(rows, bed, u, length):
    """Rows above the bed only, and on a uniform flow the sum of weights is
    |u| x wet thickness x length, to rounding."""
    assert rows["weight"].size > 0
    assert (rows["depth"] < bed).all(), rows["depth"][rows["depth"] >= bed]
    exact = abs(u) * length * bed
    got = rows["weight"].sum()
    assert abs(got - exact) <= 1e-9 * exact, (got, exact)


def test_bed_fesom2_rows_stop_at_the_bed(tmp_path):
    cfg = _fesom2_bed_cfg(tmp_path, lambda lon, lat: np.full(np.shape(lon), 30.0))
    gate = [{"name": "g", "coords": [[5.0, 4.2], [5.0, 4.8]]}]
    rows = _rows(cfg, gate, [0.0, 20.0, 64.0, 500.0])
    _check_wet(rows, 30.0, 0.2, 0.6 * MPD)
    assert rows["instant_below_bed"][0] == 1                 # the 64..500 m cell
    from kelp.statistics import FlowSampler
    with FlowSampler(cfg) as fs:
        np.testing.assert_array_equal(fs.bed_depth([5.0, 4.6], [4.5, 5.4]),
                                      [np.nextafter(30.0, 0.0)] * 2)


def test_bed_fesom2_variable_bathymetry(tmp_path):
    """30 m at and south of 4.5N, 100 m (the deepest level) north of it; an
    element with a node on each side of the step is 30 m deep. Each
    row lies above the bed of the element that holds it, the deep part of the
    section has rows below 30 m, and a section on each side alone sums to
    its wet thickness exactly."""
    cfg = _fesom2_bed_cfg(tmp_path, lambda lon, lat: np.where(np.asarray(lat) <= 4.5,
                                                                30.0, 100.0))
    gate = [{"name": "g", "coords": [[5.0, 4.2], [5.0, 5.8]]}]
    edges = [0.0, 20.0, 64.0, 150.0, 500.0]
    rows = _rows(cfg, gate, edges, max_transport=2.0e5)
    from kelp.statistics import FlowSampler
    with FlowSampler(cfg) as fs:
        bed = fs.bed_depth(rows["lon"], rows["lat"])
    south, north_bed = np.nextafter([30.0, 100.0], 0.0)       # just above the bed of the element
    assert set(np.unique(bed)) == {south, north_bed}
    assert (rows["depth"] < bed).all(), rows["depth"][rows["depth"] >= bed]
    assert (rows["depth"][bed == north_bed] > 30.0).any()
    lo, hi = 0.2 * 1.6 * MPD * 30.0, 0.2 * 1.6 * MPD * 100.0
    assert lo < rows["weight"].sum() < hi
    north = _rows(cfg, [{"name": "n", "coords": [[5.0, 5.6], [5.0, 5.9]]}], edges)
    _check_wet(north, 100.0, 0.2, 0.3 * MPD)


def test_bed_depth_outside_the_mesh_and_with_max_levels(tmp_path):
    """Outside the mesh the bed of the nearest node; never below the last level that is kept."""
    cfg = _fesom2_bed_cfg(tmp_path, lambda lon, lat: np.where(np.asarray(lat) <= 5.0,
                                                                25.0, 100.0))
    from kelp.statistics import FlowSampler
    with FlowSampler(cfg) as fs:
        np.testing.assert_array_equal(fs.bed_depth([5.0, 5.0], [3.0, 7.0]), [25.0, 100.0])
    cfg = dataclasses.replace(cfg, mode=dataclasses.replace(cfg.mode, max_levels=3))
    with FlowSampler(cfg) as fs:                        # the levels kept: 0, 10 and 25 m
        np.testing.assert_array_equal(fs.bed_depth([5.0, 5.0, 5.0], [3.0, 7.0, 5.7]),
                                      [25.0, 25.0, 25.0])


@pytest.mark.parametrize("deptho", [False, True], ids=["wet_levels", "deepest_level"])
def test_bed_healpix(tmp_path, deptho):
    """Two wet layers of 0/10/30/70 m (bed 30 m), or a bathymetry of 123 m
    below the deepest level (70 m, where the layers of the data end)."""
    pytest.importorskip("healpy")
    import xarray as xr
    from kelp.core.config import (AppConfig, DataConfig, ModeConfig, NumericsConfig,
                                  TimeConfig)
    from tests.test_healpix_3d import _store_3d
    from tests.test_healpix_reader import LEVELS_M, _mesh_cfg
    store = _store_3d(tmp_path, u_value=0.2, n_finite_levels=None if deptho else
                      _healpix_two_layers(), with_deptho=deptho)
    with xr.open_dataset(store) as ds:
        t0 = str(ds["time"].values[0])[:19]
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=3600.0, integrator="rk2", uv_interp="barycentric",
                                w_interp="barycentric", temporal_interp=True),
        mesh=dataclasses.replace(_mesh_cfg(store), levels=LEVELS_M),
        data=DataConfig(ncinput=str(store), inicloud=str(tmp_path / "none.dat"),
                        output_path=str(tmp_path / "out.nc"), time_averaging="instant"),
        time=TimeConfig(start_date=t0, n_steps=2))
    gate = [{"name": "g", "coords": [[45.0, -10.0], [45.0, 10.0]]}]
    if deptho:
        _check_wet(_rows(cfg, gate, [0.0, 50.0, 100.0, 200.0]), 70.0, 0.2, 20.0 * MPD)
    else:
        _check_wet(_rows(cfg, gate, [0.0, 20.0, 64.0, 500.0]), 30.0, 0.2, 20.0 * MPD)


def _healpix_two_layers():
    from tests.test_healpix_reader import NSIDE, _pix_lonlat, _wet
    _, lat = _pix_lonlat(NSIDE, "nest")
    return np.where(_wet(lat), 2, 0)


def test_bed_fesom14_two_level_column(tmp_path):
    """FESOM 1.4 levels 0/10/25/50 m, the northern row two levels deep (bed
    10 m), u = 0.1 + 0.002 z on the levels at the first record (linear in
    depth, so the midpoint rule is exact): the rows stop at 10 m and sum to
    the depth integral of u over the wet column, to rounding."""
    pytest.importorskip("netCDF4")
    from tests.test_fesom14_tracking import _cfg
    cfg = _cfg(tmp_path)
    gate = [{"name": "g", "coords": [[11.5, 43.55], [11.5, 43.95]]}]
    rows = _rows(cfg, gate, [0.0, 4.0, 30.0])
    assert rows["weight"].size > 0 and (rows["depth"] < 10.0).all(), rows["depth"]
    exact = 0.4 * MPD * (0.1 * 10.0 + 0.001 * 10.0 ** 2)
    assert abs(rows["weight"].sum() - exact) <= 1e-9 * exact, (rows["weight"].sum(), exact)


def test_bed_fesomc_sigma_column_with_its_surface(tmp_path):
    """FESOM-C: 10 m of bathymetry and a surface 2 m up: the column of the
    run is 12 m deep, and the rows stop there."""
    pytest.importorskip("netCDF4")
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests.test_fesomc_w_contract import _write
    t = np.arange(3) * 3600.0
    u = np.full((3, 8, 2), -0.2)
    nc = _write(tmp_path / "sigma.nc", t, np.full((3, 9), 2.0), np.zeros((3, 3, 9)),
                sig=np.array([1.0, 0.5, 0.0]), u_elem=u)
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        mesh=MeshConfig(type="fesomc", meshpath=str(nc)),
        numerics=NumericsConfig(dt=1800.0, integrator="rk2", temporal_interp=True),
        data=DataConfig(ncinput=str(nc), inicloud=str(tmp_path / "none.dat"),
                        output_path=str(tmp_path / "out.nc")),
        time=TimeConfig(start_date="2000-01-01", n_steps=2))
    gate = [{"name": "g", "coords": [[4.85, -0.5], [4.85, 0.5]]}]
    _check_wet(_rows(cfg, gate, [0.0, 8.0, 44.0]), 12.0, 0.2, 1.0 * MPD)
    from kelp.statistics import FlowSampler
    with FlowSampler(cfg) as fs:
        np.testing.assert_allclose(fs.bed_depth([4.85, 5.2], [0.0, 0.3]), 12.0, rtol=1e-12)


@pytest.mark.parametrize("partial", ["full", "shrunk"])
def test_bed_nemo_cgrid_floor_of_the_cell(tmp_path, partial):
    """NEMO C-grid, two wet levels of 10 m: the floor is 20 m, or 16 m with a
    shrunk partial bottom cell of 6 m; ``bed_depth`` gives it (the depth of
    ``s = nlev``, below which the run's velocity is zero), the rows stop
    there, and the sum equals that of the wet column alone."""
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from kelp.statistics import FlowSampler
    from tests.test_nemo_cgrid import D
    from tests.test_nemo_cgrid3d import DZ, K, NX, NY, _write_case
    floor = 20.0 if partial == "full" else 16.0
    nl = np.full((NY, NX), 2)
    u = np.zeros((K, NY, NX))
    u[:2] = 0.2
    e3b = np.full((NY, NX), DZ if partial == "full" else 6.0)
    gt, mm = _write_case(tmp_path, nl, e3b, u, np.zeros_like(u), n_time=3)
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="euler", temporal_interp=True),
        mesh=MeshConfig(type="nemo", meshpath=mm, options={"nemo_grid": "cgrid"}),
        data=DataConfig(ncinput=gt, inicloud=str(tmp_path / "none.dat"),
                        output_path=str(tmp_path / "out.nc"), time_averaging="instant"),
        time=TimeConfig(start_date="2020-01-01T00:00", n_steps=2))
    pts = (np.array([3.5 * D, 2.2 * D]), np.array([2.5 * D, 3.7 * D]))
    with FlowSampler(cfg) as fs:
        np.testing.assert_allclose(fs.bed_depth(*pts), floor, rtol=0, atol=1e-12)
        z = np.array([floor - 1e-6, floor + 1e-6])
        uu, _ = fs.velocity(np.full(2, pts[0][0]), np.full(2, pts[1][0]), z)
        assert uu[0] != 0.0 and uu[1] == 0.0                # the run's velocity ends there
    gate = [{"name": "g", "coords": [[3.5 * D, 1.5 * D], [3.5 * D, 3.5 * D]]}]
    wet = _rows(cfg, gate, [0.0, floor])
    rows = _rows(cfg, gate, [0.0, 10.0, 50.0])
    assert rows["weight"].size > 0 and (rows["depth"] < floor).all(), rows["depth"]
    np.testing.assert_allclose(rows["weight"].sum(), wet["weight"].sum(), rtol=1e-12)


def _nemo_cfg(tmp_path, partial="shrunk"):
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from tests.test_nemo_cgrid3d import K, NX, NY, _write_case
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    nl = np.full((NY, NX), 2)
    u = np.zeros((K, NY, NX))
    u[:2] = 0.2
    gt, mm = _write_case(tmp_path, nl, np.full((NY, NX), 6.0), u, np.zeros_like(u), n_time=3)
    return AppConfig(
        mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
        numerics=NumericsConfig(dt=600.0, integrator="euler", temporal_interp=True),
        mesh=MeshConfig(type="nemo", meshpath=mm, options={"nemo_grid": "cgrid", "nemo_partial_cells": partial}),
        data=DataConfig(ncinput=gt, inicloud=str(tmp_path / "none.dat"),
                        output_path=str(tmp_path / "out.nc"), time_averaging="instant"),
        time=TimeConfig(start_date="2020-01-01T00:00", n_steps=2))


def test_tool_refuses_porous_partial_cells(tmp_path, monkeypatch):
    """mesh.nemo_partial_cells: porous measures a partial bottom cell on the
    full reference layer while the velocity is the physical one: refused
    before any data is opened; shrunk (the same fluxes) is accepted."""
    import kelp.statistics.velocity as velocity
    from tests.test_nemo_cgrid import D
    tool = _tool()
    opened = []
    real_init = velocity.FlowSampler.__init__

    def spy_init(self, *a, **k):
        opened.append(1)
        return real_init(self, *a, **k)
    monkeypatch.setattr(velocity.FlowSampler, "__init__", spy_init)
    gate = [{"name": "g", "coords": [[3.5 * D, 1.5 * D], [3.5 * D, 3.5 * D]]}]
    keys = dict(thickness=None, depth_edges=[0.0, 10.0, 50.0], section={"inline": gate},
                release_sec=[0.0], max_piece_km=1.0e4)
    porous = _dump_run_yaml(_nemo_cfg(tmp_path / "p", "porous"), tmp_path / "porous.yaml")
    with pytest.raises(ValueError, match=r"^mesh.nemo_partial_cells: porous .*valid: "
                                         r"mesh.nemo_partial_cells: shrunk"):
        tool.load_job(_job(tmp_path, porous, name="porous_job.yaml", **keys))
    assert opened == []
    shrunk = _dump_run_yaml(_nemo_cfg(tmp_path / "s", "shrunk"), tmp_path / "shrunk.yaml")
    job = _job(tmp_path, shrunk, name="shrunk_job.yaml", **keys)
    assert tool.main([str(job)]) == 0
    z = np.loadtxt(tmp_path / "transport_seeds.dat", usecols=2)
    # the wet column is 16 m (10 m + a 6 m partial bottom cell)
    assert z.size > 0 and (z < 16.0).all()
    with velocity.FlowSampler(_nemo_cfg(tmp_path / "s", "shrunk")) as fs:
        np.testing.assert_allclose(fs.bed_depth([3.5 * D], [2.5 * D]), 16.0, atol=1e-12)


def test_tool_refuses_a_mesh_with_porous_cells(tmp_path, monkeypatch, capsys):
    """A reader whose declaration says nothing about it: the loaded mesh is
    asked, and no seed file is written."""
    import dataclasses

    from kelp import readers
    from kelp.readers._declare import declaration
    from tests.test_nemo_cgrid import D
    tool = _tool()
    monkeypatch.setitem(readers._DECLARATIONS, "nemo",
                        dataclasses.replace(declaration("nemo"), needs=None))
    gate = [{"name": "g", "coords": [[3.5 * D, 1.5 * D], [3.5 * D, 3.5 * D]]}]
    porous = _dump_run_yaml(_nemo_cfg(tmp_path / "p", "porous"), tmp_path / "porous.yaml")
    job = _job(tmp_path, porous, thickness=None, depth_edges=[0.0, 10.0, 50.0],
               section={"inline": gate}, release_sec=[0.0], max_piece_km=1.0e4)
    assert tool.main([str(job)]) == 1
    assert "the run's mesh measures a partial bottom cell" in capsys.readouterr().err
    assert not (tmp_path / "transport_seeds.dat").exists()


def test_bed_fesomc_follows_max_levels(tmp_path):
    """FESOM-C sigma 1 / 0.5 / 0, a 12 m column, u -0.2 in the upper layer
    and -0.8 in the lower: with mode.max_levels: 2 the run keeps the upper
    layer (0..6 m) and reads it below too, so the bed is 6 m and the rows sum
    to 0.2 x 6 m x L; without the cut the bed stays 12 m."""
    pytest.importorskip("netCDF4")
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from kelp.statistics import FlowSampler
    from tests.test_fesomc_w_contract import _write
    t = np.arange(3) * 3600.0
    u = np.broadcast_to(np.array([-0.2, -0.8])[None, None, :], (3, 8, 2)).copy()
    nc = _write(tmp_path / "sigma.nc", t, np.full((3, 9), 2.0), np.zeros((3, 3, 9)),
                sig=np.array([1.0, 0.5, 0.0]), u_elem=u)

    def cfg(**mode):
        return AppConfig(
            mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, **mode),
            mesh=MeshConfig(type="fesomc", meshpath=str(nc)),
            numerics=NumericsConfig(dt=1800.0, integrator="rk2", temporal_interp=True),
            data=DataConfig(ncinput=str(nc), inicloud=str(tmp_path / "none.dat"),
                            output_path=str(tmp_path / "out.nc")),
            time=TimeConfig(start_date="2000-01-01", n_steps=2))
    gate = [{"name": "g", "coords": [[4.85, -0.5], [4.85, 0.5]]}]
    cut = cfg(max_levels=2)
    with FlowSampler(cut) as fs:
        np.testing.assert_allclose(fs.bed_depth([4.85, 5.2], [0.0, 0.3]), 6.0, rtol=1e-12)
    _check_wet(_rows(cut, gate, [0.0, 4.0, 12.0]), 6.0, 0.2, 1.0 * MPD)
    with FlowSampler(cfg()) as fs:
        np.testing.assert_allclose(fs.bed_depth([4.85], [0.0]), 12.0, rtol=1e-12)


def test_no_seed_message_counts_the_sub_cells_below_the_bed(tmp_path):
    """direction: negative on a flow toward the + side with a cell below the
    bed: the message names every sub-cell (removed, no velocity, zero, below
    the bed) and the counts add up."""
    import re
    tool = _tool()
    cfg = _fesom2_bed_cfg(tmp_path / "f2", lambda lon, lat: np.full(np.shape(lon), 30.0))
    yml = _dump_run_yaml(cfg, tmp_path / "f2" / "run.yaml")
    gate = [{"name": "g", "coords": [[5.0, 4.2], [5.0, 4.8]]}]
    job = _job(tmp_path, yml, thickness=None, depth_edges=[0.0, 20.0, 100.0, 200.0],
               section={"inline": gate}, release_sec=[0.0], max_transport=1.0e12,
               max_piece_km=100.0, direction="negative")
    with pytest.raises(ValueError, match=r"the direction filter took all") as exc:
        tool.compute_rows(tool.load_job(job))
    msg = str(exc.value)
    m = re.search(r"removed (\d+) sub-cells .*\((\d+) had no velocity, (\d+) zero transport, "
                  r"(\d+) lay below the run's bed\)", msg)
    assert m, msg
    removed, nan, zero, below = map(int, m.groups())
    assert below == 1 and removed + nan + zero + below == 3, msg
