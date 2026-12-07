"""Tests for kelp.statistics.config: the strict ``statistics:`` config section.

Synthetic configurations only; nothing here reads a data file (the parser
resolves paths, it does not open them).
"""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import kelp
from kelp.core.config import load_config
from kelp.statistics.config import (
    BY_KEYS,
    STATISTICS_FORMAT,
    Destinations,
    StatisticsConfig,
    check_destinations,
    parse_statistics,
    resolve_destination,
)


BASE_YAML = """\
mode: {Fdrift2D: true}
numerics: {dt: 600.0}
mesh: {type: fesom2, meshpath: mesh.nc}
data: {ncinput: data.nc, output_path: out/traj.nc}
time: {start_time_idx: 0, n_steps: 10}
"""

# A full section of the common keys and item types, without ``fields`` and ``variables``.
FULL_SECTION = """\
statistics:
  output_path: run_stats.zarr
  max_memory_gb: 8
  job: 0
  trajectories: all
  grids:
    hp128: {healpix: 128, box: [-85, 1, -70, -30]}
    ll25:  {lonlat: {lon: [-85.0, 1.0, 0.025], lat: [-70.0, -30.0, 0.025]}}
  labels:
    strips:  {grid: ll25, file: strips.nc, var: label}
    sectors: {grid: ll25, boxes: {drake: [-70, -30, -70, -52], malvinas: [-70, -30, -52, -30]}}
  depth_bins: {layers6: [0, 100, 350, 750, 1250, 2000, 6000]}
  age_bins:   {days10: {every_days: 10, max_days: 400}, days1: {every_days: 1, max_days: 400}}
  headroom:   {particles: 20000000, steps: 9000}
  windows:    {daily: {every: 1D}, monthly: {every: 1M}}
  cohorts:    {by: [release_time, release_depth]}
  items:
    - {name: presence, type: counts, grid: hp128, by: [cell, depth, window, cohort], depth_bins: layers6, window: monthly}
    - {name: strip_counts, type: counts, labels: strips, by: [label, cohort, age], age_bins: days1, min_follow_up_days: 10}
    - {name: lost, type: failures, grid: hp128, by: [cell, depth], depth_bins: layers6}
    - {name: sections, type: crossings, lines: {file: sections.geojson}, by: [line, line_segment, direction, depth, window], depth_bins: layers6, window: daily, per_particle: true}
    - {name: h1000, type: horizon_crossings, depth: 1000, area: {labels: sectors}, by: [label, direction, window], window: monthly}
"""


def _write_config(tmp_path, extra=""):
    path = tmp_path / "cfg.yaml"
    path.write_text(BASE_YAML + extra)
    return path


def _minimal():
    """A small valid section: one grid, one window, one counts item."""
    return {
        "output_path": "s.zarr",
        "grids": {"g": {"healpix": 8}},
        "labels": {"l": {"grid": "g", "boxes": {"a": [0, 10, 0, 10]}}},
        "windows": {"w": {"every": "1D"}},
        "depth_bins": {"d": [0, 100, 500]},
        "age_bins": {"a": {"every_days": 1, "max_days": 10}},
        "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}],
    }


def _refused(raw, tmp_path, path, *words):
    """Parse ``raw``; the ValueError must start with ``path`` and end with a valid list."""
    with pytest.raises(ValueError) as exc:
        parse_statistics(raw, tmp_path)
    msg = str(exc.value)
    assert msg.startswith(path), msg
    assert "valid:" in msg, msg
    for word in words:
        assert word in msg, msg
    return msg


def test_absent_section_is_none(tmp_path):
    cfg = load_config(str(_write_config(tmp_path)))
    assert cfg.statistics is None


def test_spec_example_parses(tmp_path):
    cfg = load_config(str(_write_config(tmp_path, FULL_SECTION)))
    st = cfg.statistics
    assert isinstance(st, StatisticsConfig)
    assert [it.type for it in st.items] == [
        "counts", "counts", "failures", "crossings", "horizon_crossings"]
    assert [it.name for it in st.items] == [
        "presence", "strip_counts", "lost", "sections", "h1000"]
    assert st.items[1].options["min_follow_up_days"] == 10
    assert st.trajectories.kind == "all"
    assert st.headroom == {"particles": 20000000, "steps": 9000}
    assert st.max_memory_gb == 8
    assert st.job == 0
    assert st.output_path == str((tmp_path / "run_stats.zarr").resolve())
    hp = st.grids["hp128"]
    assert (hp.kind, hp.nside, hp.box) == ("healpix", 128, (-85.0, 1.0, -70.0, -30.0))
    ll = st.grids["ll25"]
    assert (ll.kind, ll.lon, ll.lat) == ("lonlat", (-85.0, 1.0, 0.025), (-70.0, -30.0, 0.025))
    assert st.labels["sectors"].boxes == (
        ("drake", (-70.0, -30.0, -70.0, -52.0)), ("malvinas", (-70.0, -30.0, -52.0, -30.0)))
    assert st.labels["strips"].var == "label"
    assert st.depth_bins["layers6"] == (0.0, 100.0, 350.0, 750.0, 1250.0, 2000.0, 6000.0)
    assert st.age_bins["days10"].every_days == 10 and st.age_bins["days10"].max_days == 400
    assert st.windows["monthly"].every == "1M"
    assert st.cohorts.by == ("release_time", "release_depth")
    presence = st.items[0]
    assert presence.by == ("cell", "depth", "window", "cohort")
    assert (presence.grid, presence.depth_bins, presence.window) == ("hp128", "layers6", "monthly")
    sections = st.items[3]
    assert sections.options["per_particle"] is True
    assert sections.options["max_piece_km"] == 5
    assert sections.options["lines"] == {"file": str((tmp_path / "sections.geojson").resolve())}
    h1000 = st.items[4]
    assert h1000.options["depth"] == 1000
    assert h1000.options["area"]["labels"] == "sectors"
    assert STATISTICS_FORMAT == 1
    assert BY_KEYS == {
        "counts": ("cell", "label", "depth", "window", "cohort", "age", "class", "group"),
        "failures": ("cell", "label", "depth", "window", "cohort", "age", "class", "group"),
        "crossings": ("line", "line_segment", "direction", "depth", "window", "cohort",
                      "age", "class", "group"),
        "horizon_crossings": ("label", "direction", "window", "cohort", "age", "class", "group"),
        "snapshots": ("cell", "label", "depth", "window", "cohort", "class", "group"),
        "sums": ("cell", "label", "depth", "window", "cohort", "age", "class", "group"),
        "field_events": ("hold", "field", "level", "direction", "depth", "label", "window",
                         "cohort", "age", "class", "group"),
        "regions": ("cohort", "window", "age", "class", "group"),
        "age_moments": ("cohort", "class", "group", "field_index"),
        "budget": ("window", "cohort", "class", "group"),
        "along_path": (),
        "pair_separation": ("cohort", "group"),
        "face_transports": ("window", "cohort", "class", "group"),
        "field_excursions": ("field", "level", "side", "release_side", "label", "depth",
                             "window", "cohort", "age", "class", "group"),
    }


@pytest.mark.parametrize("place", ["top", "grid", "labels", "window", "item"])
def test_unknown_key_refused(tmp_path, place):
    raw = _minimal()
    if place == "top":
        raw["bogus"] = 1
        path = "statistics.bogus"
    elif place == "grid":
        raw["grids"]["g"]["bogus"] = 1
        path = "statistics.grids.g.bogus"
    elif place == "labels":
        raw["labels"]["l"]["bogus"] = 1
        path = "statistics.labels.l.bogus"
    elif place == "window":
        raw["windows"]["w"]["bogus"] = 1
        path = "statistics.windows.w.bogus"
    else:
        raw["items"][0]["bogus"] = 1
        path = "statistics.items[0].bogus"
    _refused(raw, tmp_path, path)


def test_by_vocabulary(tmp_path):
    raw = _minimal()
    raw["items"] = [{"name": "x", "type": "crossings", "by": ["cell"],
                     "lines": {"file": "l.geojson"}}]
    _refused(raw, tmp_path, "statistics.items[0].by", "'cell'",
             "line, line_segment, direction, depth, window, cohort, age")

    raw = _minimal()
    raw["items"][0]["labels"] = "l"            # grid and labels on one counts item
    _refused(raw, tmp_path, "statistics.items[0]", "grid", "labels")

    raw = _minimal()
    del raw["items"][0]["grid"]                # by: cell without grid
    _refused(raw, tmp_path, "statistics.items[0].grid", "cell")


def test_missing_reference_refused(tmp_path):
    raw = _minimal()
    raw["items"][0]["by"] = ["cell", "depth"]  # depth without depth_bins
    _refused(raw, tmp_path, "statistics.items[0].depth_bins", "depth")

    raw = _minimal()
    raw["items"][0]["by"] = ["cell", "window"]
    raw["items"][0]["window"] = "nope"
    _refused(raw, tmp_path, "statistics.items[0].window", "nope", "w")

    raw = _minimal()
    raw["items"][0]["grid"] = "nope"
    _refused(raw, tmp_path, "statistics.items[0].grid", "nope")

    raw = _minimal()
    raw["items"][0]["by"] = ["cell", "cohort"]  # cohort without statistics.cohorts
    _refused(raw, tmp_path, "statistics.items[0].by", "statistics.cohorts")


@pytest.mark.parametrize("change, path", [
    (lambda r: r.update(max_memory_gb="8"), "statistics.max_memory_gb"),
    (lambda r: r.update(trajectories={"every_nth": 0}), "statistics.trajectories.every_nth"),
    (lambda r: r["grids"].update(g={"healpix": 100}), "statistics.grids.g.healpix"),
    (lambda r: r["depth_bins"].update(d=[0, 100, 50]), "statistics.depth_bins.d"),
    (lambda r: r["age_bins"].update(a={"every_days": 10, "max_days": 25}),
     "statistics.age_bins.a.max_days"),
    (lambda r: r["windows"].update(w={"every": "2D"}), "statistics.windows.w.every"),
    (lambda r: r.update(job=-1), "statistics.job"),
    (lambda r: r.update(job=True), "statistics.job"),
    (lambda r: r.update(headroom={"particles": 10}), "statistics.headroom.steps"),
], ids=["memory_str", "every_nth_0", "nside_100", "edges_not_increasing",
        "age_not_whole", "every_2D", "job_negative", "job_bool", "headroom_partial"])
def test_types_refused(tmp_path, change, path):
    raw = _minimal()
    change(raw)
    _refused(raw, tmp_path, path)


def test_paths_resolve_like_config_paths(tmp_path):
    extra = """\
statistics:
  output_path: out/s.zarr
  grids:
    g: {lonlat: {file: grids/centres.nc}}
  labels:
    lf: {grid: g, file: lab/labels.nc, var: label}
    lp: {grid: g, polygons: TILDE_POLYS}
  items:
    - {name: c, type: crossings, by: [line], lines: {file: lines/sections.geojson}}
"""
    extra = extra.replace("TILDE_POLYS", os.path.join("~", "polys.geojson"))
    cfg = load_config(str(_write_config(tmp_path, extra)))
    st = cfg.statistics
    base = tmp_path.resolve()
    assert st.output_path == str(base / "out" / "s.zarr")
    assert Path(cfg.data.output_path).parent == Path(st.output_path).parent
    assert st.grids["g"].file == str(base / "grids" / "centres.nc")
    assert st.labels["lf"].file == str(base / "lab" / "labels.nc")
    assert st.labels["lp"].polygons == str(Path("~", "polys.geojson").expanduser())
    assert not st.labels["lp"].polygons.startswith("~")
    assert st.items[0].options["lines"]["file"] == str(base / "lines" / "sections.geojson")


def test_destination_rules(tmp_path):
    raw = _minimal()
    del raw["output_path"]
    st = parse_statistics(raw, tmp_path)
    assert resolve_destination(st, "d/traj.nc", 0, 1) == "d/traj_stats.zarr"
    assert resolve_destination(st, "d/traj.zarr", 0, 1) == "d/traj_stats.zarr"
    # the realization's own trajectory file already carries its _r suffix
    assert resolve_destination(st, "d/traj_r1.nc", 1, 2) == "d/traj_r1_stats.zarr"
    with pytest.raises(ValueError) as exc:
        resolve_destination(st, None, 0, 1)
    assert str(exc.value).startswith("statistics.output_path")

    d = tmp_path / "d"                      # a relative output_path resolves against the config folder
    raw["output_path"] = "d/s.zarr"
    st = parse_statistics(raw, tmp_path)
    assert resolve_destination(st, None, 0, 1) == str(d / "s.zarr")
    assert resolve_destination(st, "d/traj.nc", 0, 1) == str(d / "s.zarr")
    assert resolve_destination(st, "d/traj_r1.nc", 1, 2) == str(d / "s_r1.zarr")
    assert resolve_destination(st, "d/traj_r0.nc", 0, 2) == str(d / "s_r0.zarr")

    raw["output_path"] = "s.nc"
    _refused(raw, tmp_path, "statistics.output_path", ".zarr")


def test_check_destinations(tmp_path):
    raw = _minimal()
    del raw["output_path"]
    st = parse_statistics(raw, tmp_path)
    d = str(tmp_path)
    foo = os.path.join(d, "foo.nc")
    assert check_destinations(st, [foo], checkpointing=True) == [Destinations(
        trajectory=foo, store=os.path.join(d, "foo_stats.zarr"),
        restart=os.path.join(d, "foo_stats_restart.nc"))]
    (only,) = check_destinations(st, [foo], checkpointing=False)
    assert only.restart is None and only.store == os.path.join(d, "foo_stats.zarr")
    two = check_destinations(st, [os.path.join(d, "t_r0.nc"), os.path.join(d, "t_r1.nc")],
                             checkpointing=True)
    assert [x.store for x in two] == [os.path.join(d, "t_r0_stats.zarr"),
                                      os.path.join(d, "t_r1_stats.zarr")]

    raw_none = dict(raw, trajectories="none")
    st_none = parse_statistics(raw_none, tmp_path)
    (dn,) = check_destinations(st_none, [foo], checkpointing=False)
    assert dn.trajectory is None and dn.store == os.path.join(d, "foo_stats.zarr")
    with pytest.raises(ValueError) as exc:
        check_destinations(st, [None], checkpointing=False)   # no destination at all
    assert str(exc.value).startswith("statistics.output_path")

    def refused(stats, paths, checkpointing, *names):
        with pytest.raises(ValueError) as exc:
            check_destinations(stats, paths, checkpointing=checkpointing)
        msg = str(exc.value)
        for name in names:
            assert name in msg, msg
        return msg

    # a store equal to a trajectory path
    x = os.path.join(d, "x.zarr")
    st_x = parse_statistics(dict(raw, output_path=x), tmp_path)
    refused(st_x, [x], False, x, "trajectory file", "statistics store")
    # the same after normalisation
    refused(st_x, [os.path.join(d, "sub", "..", "x.zarr")], False, "trajectory file",
            "statistics store")

    # the restart of the store foo_stats.zarr would replace the trajectory file
    store = os.path.join(d, "foo_stats.zarr")
    traj = os.path.join(d, "foo_stats_restart.nc")
    st_foo = parse_statistics(dict(raw, output_path=store), tmp_path)
    refused(st_foo, [traj], True, traj, "trajectory file", "statistics restart file")
    assert check_destinations(st_foo, [traj], checkpointing=False)[0].restart is None

    # a trajectory inside the store directory
    a = os.path.join(d, "a.zarr")
    ab = os.path.join(d, "a.zarr", "b.zarr")
    st_a = parse_statistics(dict(raw, output_path=a), tmp_path)
    refused(st_a, [ab], False, a, ab, "inside")

    # realization 1's store equal to realization 0's trajectory
    q_stats = os.path.join(d, "q_stats.zarr")
    refused(st, [q_stats, os.path.join(d, "q.nc")], False, q_stats,
            "realization 0 trajectory file", "realization 1 statistics store")


def test_duplicate_item_names_refused(tmp_path):
    raw = _minimal()
    raw["items"].append(copy.deepcopy(raw["items"][0]))
    _refused(raw, tmp_path, "statistics.items[1].name", "duplicate")


@pytest.mark.parametrize("raw", [None, {}, {"output_path": "s.zarr"},
                                 {"output_path": "s.zarr", "items": []}],
                         ids=["null", "empty_mapping", "no_items", "empty_items"])
def test_empty_section_refused(tmp_path, raw):
    with pytest.raises(ValueError) as exc:
        parse_statistics(raw, tmp_path)
    assert str(exc.value).startswith("statistics"), str(exc.value)


def test_empty_section_refused_by_load_config(tmp_path):
    with pytest.raises(ValueError, match="statistics"):
        load_config(str(_write_config(tmp_path, "statistics:\n")))


_ORDER_A = """\
output_path: s.zarr
job: 3
grids:
  g: {healpix: 8, box: [0, 10, 0, 10]}
windows: {w: {every: 1D}}
items:
  - {name: n, type: counts, by: [cell, window], grid: g, window: w, every_steps: 2}
"""

_ORDER_B = """\
items:
  - {every_steps: 2, window: w, grid: g, by: [cell, window], type: counts, name: n}
windows: {w: {every: 1D}}
grids:
  g: {box: [0, 10, 0, 10], healpix: 8}
job: 3
output_path: s.zarr
"""


def test_canonical_text_is_stable(tmp_path):
    a = parse_statistics(yaml.safe_load(_ORDER_A), tmp_path)
    b = parse_statistics(yaml.safe_load(_ORDER_B), tmp_path)
    assert a.text == b.text
    assert json.loads(a.text)["job"] == 3
    compat = a.compat_dict()
    for key in ("output_path", "max_memory_gb", "trajectories", "job"):
        assert key not in compat
    assert compat == b.compat_dict()
    assert compat["items"][0]["name"] == "n"


_BOXES = """\
output_path: s.zarr
grids: {g: {healpix: 8}}
labels:
  l: {grid: g, boxes: {%s}}
windows: {w: {every: 1D}}
cohorts: {by: [%s]}
items:
%s
"""
_BOX_AB = "a: [0, 10, 0, 10], b: [5, 15, 5, 15]"
_BOX_BA = "b: [5, 15, 5, 15], a: [0, 10, 0, 10]"
_COH_FWD = "release_time, release_depth"
_COH_REV = "release_depth, release_time"
_ITEM_1 = "  - {name: one, type: counts, by: [label], labels: l}\n"
_ITEM_2 = "  - {name: two, type: counts, by: [cell, cohort], grid: g}\n"


def _ordered(tmp_path, boxes, cohorts, items):
    return parse_statistics(yaml.safe_load(_BOXES % (boxes, cohorts, items)), tmp_path)


def test_canonical_text_keeps_meaningful_order(tmp_path):
    ref = _ordered(tmp_path, _BOX_AB, _COH_FWD, _ITEM_1 + _ITEM_2)
    variants = [
        _ordered(tmp_path, _BOX_BA, _COH_FWD, _ITEM_1 + _ITEM_2),   # overlapping boxes swapped
        _ordered(tmp_path, _BOX_AB, _COH_FWD, _ITEM_2 + _ITEM_1),   # items swapped
        _ordered(tmp_path, _BOX_AB, _COH_REV, _ITEM_1 + _ITEM_2),   # cohorts.by reversed
    ]
    assert ref.labels["l"].boxes[0][0] == "a"
    assert variants[0].labels["l"].boxes[0][0] == "b"
    for other in variants:
        assert other.text != ref.text
        assert other.compat_dict() != ref.compat_dict()


def test_config_module_is_import_light():
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys, kelp.statistics.config, kelp.statistics, kelp.statistics.weights\n"
        "heavy = [m for m in ('numba', 'xarray', 'kelp.tracking', 'kelp.numerics',\n"
        "                     'kelp.statistics.collection', 'kelp.statistics.read')\n"
        "         if m in sys.modules]\n"
        "print(kelp.statistics.config.__file__)\n"
        "print(','.join(heavy))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True).stdout.splitlines()
    assert out[0].startswith(src), out
    assert out[1] == "", out


def test_check_destinations_resolves_links_and_refuses_every_nesting(tmp_path):
    """Destinations are compared as the file system resolves them: a symbolic
    link in a parent does not hide that two destinations are one path, and a
    destination below another one (a store below a NetCDF trajectory file,
    not only below a .zarr directory) is refused; the message names both."""
    raw = _minimal()
    del raw["output_path"]
    (tmp_path / "actual").mkdir()
    os.symlink(tmp_path / "actual", tmp_path / "alias")

    def refused(stats, paths, checkpointing, *words):
        with pytest.raises(ValueError) as exc:
            check_destinations(stats, paths, checkpointing=checkpointing)
        msg = str(exc.value)
        assert msg.startswith("statistics.output_path") and "valid:" in msg, msg
        for word in words:
            assert word in msg, msg
        return msg

    # the trajectory store through the link is the statistics store
    store = str(tmp_path / "actual" / "out.zarr")
    traj = str(tmp_path / "alias" / "out.zarr")
    st = parse_statistics(dict(raw, output_path=store), tmp_path)
    refused(st, [traj], False, store, traj, "same path", "trajectory file", "statistics store")
    # ... and a NetCDF trajectory file through the link is the restart file
    st = parse_statistics(dict(raw, output_path=str(tmp_path / "actual" / "s.zarr")), tmp_path)
    refused(st, [str(tmp_path / "alias" / "s_restart.nc")], True, "same path",
            "statistics restart file")
    # a store below the NetCDF trajectory file
    nc = str(tmp_path / "out.nc")
    below = str(tmp_path / "out.nc" / "stats.zarr")
    st = parse_statistics(dict(raw, output_path=below), tmp_path)
    refused(st, [nc], True, nc, below, "inside")
    # ... also when the trajectory file is named through the link
    st = parse_statistics(dict(raw, output_path=str(tmp_path / "actual" / "o.nc" / "s.zarr")),
                          tmp_path)
    refused(st, [str(tmp_path / "alias" / "o.nc")], False, "inside")
    # distinct destinations behind the link pass
    st = parse_statistics(dict(raw, output_path=str(tmp_path / "actual" / "s.zarr")), tmp_path)
    (ok,) = check_destinations(st, [str(tmp_path / "alias" / "t.nc")], checkpointing=True)
    assert ok.trajectory == str(tmp_path / "alias" / "t.nc")


@pytest.mark.parametrize("every, max_days, n", [
    (0.1, 0.3, 3), (0.1, 0.7, 7), (0.2, 1.4, 7), (1.0 / 3.0, 1.0, 3), (0.25, 1.0, 4),
    (1.0, 10.0, 10)])
def test_decimal_age_bin_widths_accepted(tmp_path, every, max_days, n):
    """``max_days / every_days`` within 1e-9 (relative) of a whole number is
    that number of bins, in the parser and in ``AgeBins`` alike; the edges
    stay multiples of ``every_days``."""
    import numpy as np

    from kelp.statistics.clock import AgeBins

    raw = _minimal()
    raw["age_bins"] = {"a": {"every_days": every, "max_days": max_days}}
    st = parse_statistics(raw, tmp_path)
    assert (st.age_bins["a"].every_days, st.age_bins["a"].max_days) == (every, max_days)
    bins = AgeBins.from_spec(st.age_bins["a"])
    assert bins.n == n
    assert np.array_equal(bins.edges_days, every * np.arange(n + 1, dtype=np.float64))
    assert bins.index(np.array([0.0, (n - 0.5) * every * 86400.0, n * every * 86400.0 * 1.001]
                               )).tolist() == [0, n - 1, -1]


@pytest.mark.parametrize("every, max_days", [(0.3, 1.0), (10, 25), (1.0, 3.000001),
                                             (2.0, 1.0)])
def test_age_bins_off_a_whole_ratio_refused(tmp_path, every, max_days):
    from kelp.statistics.clock import AgeBins

    raw = _minimal()
    raw["age_bins"] = {"a": {"every_days": every, "max_days": max_days}}
    _refused(raw, tmp_path, "statistics.age_bins.a.max_days", "whole multiple")
    with pytest.raises(ValueError, match="whole multiple"):
        AgeBins(float(every), float(max_days))


# ---------------------------------------------------------------------------
# snapshots: where the particles are at given ages
# ---------------------------------------------------------------------------

def _snapshots(**change):
    """``_minimal`` with release-time cohorts and one snapshots item; a value of
    None in ``change`` removes that key of the item."""
    raw = _minimal()
    raw["cohorts"] = {"by": ["release_time"]}
    item = {"name": "s", "type": "snapshots", "by": ["cell", "cohort"], "grid": "g",
            "ages_days": [0.5, 1, 2.5]}
    for key, value in change.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    raw["items"] = [item]
    return raw


def test_snapshots_item_parses(tmp_path):
    (it,) = parse_statistics(_snapshots(), tmp_path).items
    assert (it.type, it.by, it.grid, it.age_bins) == ("snapshots", ("cell", "cohort"), "g", None)
    assert it.options == {"status": "alive", "ages_days": (0.5, 1.0, 2.5), "weighted": False}
    assert [type(a) for a in it.options["ages_days"]] == [float, float, float]
    # the labels form and the other status; the canonical text carries both options
    st = parse_statistics(_snapshots(by=["label", "cohort"], grid=None, labels="l",
                                     status="alive_and_beached"), tmp_path)
    (it,) = st.items
    assert (it.by, it.grid, it.labels) == (("label", "cohort"), None, "l")
    assert it.options == {"status": "alive_and_beached", "ages_days": (0.5, 1.0, 2.5),
                          "weighted": False}
    assert json.loads(st.text)["items"][0]["options"] == {
        "status": "alive_and_beached", "ages_days": [0.5, 1.0, 2.5], "weighted": False}


@pytest.mark.parametrize("change, pat", [
    ({"ages_days": None},            r"items\[0\]\.ages_days: missing"),          # key removed
    ({"ages_days": []},              r"ages_days: got 0 ages; valid"),
    ({"ages_days": list(range(1, 258))}, r"ages_days: got 257 ages; valid"),
    ({"ages_days": [1, 1]},          r"ages_days: ages not strictly increasing: \[1, 1\]; valid"),
    ({"ages_days": [2, 1]},          r"ages_days: ages not strictly increasing: \[2, 1\]; valid"),
    ({"ages_days": [0, 1]},          r"ages_days: ages_days\[0\] = 0 is not > 0; valid"),
    ({"ages_days": [float("nan")]},  r"ages_days: ages_days\[0\] = nan is not a finite number; valid"),
    ({"ages_days": "1"},             r"ages_days"),
    ({"by": ["cell", "age"]},        r"unknown by key 'age' for a snapshots item"),
    ({"age_bins": "a"},              r"items\[0\]\.age_bins: unknown key"),
    ({"every_steps": 2},             r"items\[0\]\.every_steps: unknown key"),
    ({"min_follow_up_days": 1},      r"items\[0\]\.min_follow_up_days: unknown key"),
    ({"status": "dead"},             r"items\[0\]\.status"),
    ({"labels": "l"},                r"grid or labels, not both"),
])
def test_snapshots_refusals(tmp_path, change, pat):
    with pytest.raises(ValueError, match=pat) as exc:
        parse_statistics(_snapshots(**change), tmp_path)
    msg = str(exc.value)
    assert msg.startswith("statistics.items[0]") and "valid:" in msg, msg


def test_snapshot_steps():
    from kelp.statistics.config import snapshot_steps

    assert snapshot_steps([0.125, 0.25, 0.5, 1.0, 1.125], 3600.0, "p") == (3, 6, 12, 24, 27)
    assert snapshot_steps([0.125, 0.25, 0.5, 1.0, 1.125], 1800.0, "p") == (6, 12, 24, 48, 54)
    assert snapshot_steps([0.1, 0.3], 8640.0, "p") == (1, 3)              # decimal ages, 1e-9 relative
    with pytest.raises(ValueError, match=r"p\.ages_days\[0\].*7\.2 steps.*0\.2916666666666667, "
                                         r"0\.3333333333333333"):
        snapshot_steps([0.3], 3600.0, "p")
    with pytest.raises(ValueError, match=r"ages_days\[1\].*both resolve to step 24"):
        snapshot_steps([1.0, 1.0000000000001], 3600.0, "p")              # two ages, one step
    with pytest.raises(ValueError, match=r"ages_days\[0\]") as exc:
        snapshot_steps([1e-9], 3600.0, "p")                              # below one step
    # the hint names the smallest valid age, never 0.0 days
    assert ">= 1 step (0.041666666666666664 days)" in str(exc.value)
    assert "0.0 days" not in str(exc.value)
    # numerics.dt that is not a finite number > 0 (kelp info reads it unchecked)
    for bad in (0.0, -3600.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"p: dt = .* s is not a finite number > 0; "
                                             r"valid: numerics\.dt > 0"):
            snapshot_steps([0.125], bad, "p")


# ---------------------------------------------------------------------------
# statistics.weights and the per-item weighted key
# ---------------------------------------------------------------------------

_DROP = object()


def _five_items(weighted=_DROP):
    """One item of each of the five types, each with ``weighted`` when given."""
    items = [
        {"name": "c", "type": "counts", "by": ["cell"], "grid": "g"},
        {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"},
        {"name": "x", "type": "crossings", "by": ["line"],
         "lines": {"inline": [{"name": "L", "coords": [[1, 1], [2, 2]]}]}},
        {"name": "h", "type": "horizon_crossings", "by": ["direction"], "depth": 100},
        {"name": "s", "type": "snapshots", "by": ["cell"], "grid": "g", "ages_days": [1]},
    ]
    if weighted is not _DROP:
        for it in items:
            it["weighted"] = weighted
    return items


def test_weights_key_parses(tmp_path):
    from kelp.statistics.config import WeightsSpec

    raw = _minimal()
    raw["weights"] = {"quantum": 0.5, "units": "Sv"}
    raw["items"] = _five_items(weighted=True)
    cfg = parse_statistics(raw, tmp_path)
    assert cfg.weights == WeightsSpec(0.5, "Sv")
    assert [it.type for it in cfg.items] == ["counts", "failures", "crossings",
                                             "horizon_crossings", "snapshots"]
    for it in cfg.items:
        assert it.options["weighted"] is True, it.type
    assert json.loads(cfg.text)["weights"] == {"quantum": 0.5, "units": "Sv"}
    assert cfg.compat_dict()["weights"] == {"quantum": 0.5, "units": "Sv"}
    # units are optional; an integer quantum is kept as a float
    raw["weights"] = {"quantum": 2}
    cfg = parse_statistics(raw, tmp_path)
    assert cfg.weights == WeightsSpec(2.0, None) and type(cfg.weights.quantum) is float
    assert json.loads(cfg.text)["weights"] == {"quantum": 2.0, "units": None}
    # a section without the key: weights null, every item weighted: false
    raw = _minimal()
    raw["items"] = _five_items()
    cfg = parse_statistics(raw, tmp_path)
    assert cfg.weights is None and json.loads(cfg.text)["weights"] is None
    assert cfg.compat_dict()["weights"] is None
    for it in cfg.items:
        assert it.options["weighted"] is False, it.type
    assert [o["options"]["weighted"] for o in json.loads(cfg.text)["items"]] == [False] * 5


@pytest.mark.parametrize("weights, weighted, pat", [
    (_DROP,                             True,  r"items\[0\]\.weighted.*needs statistics\.weights"),
    ({"quantum": 0.5},                  False, r"statistics\.weights: no item has weighted: true"),
    ({"quantum": 0.5},                  _DROP, r"statistics\.weights: no item has weighted: true"),
    ({"units": "Sv"},                   True,  r"statistics\.weights\.quantum"),          # missing
    ({"quantum": 0},                    True,  r"statistics\.weights\.quantum"),
    ({"quantum": -1},                   True,  r"statistics\.weights\.quantum"),
    ({"quantum": float("nan")},         True,  r"statistics\.weights\.quantum"),
    ({"quantum": "x"},                  True,  r"statistics\.weights\.quantum"),
    ({"quantum": 0.5, "units": 5},      True,  r"statistics\.weights\.units"),
    ({"quantum": 0.5, "units": ""},     True,  r"statistics\.weights\.units"),
    ({"quantum": 0.5, "unit": "Sv"},    True,  r"statistics\.weights\.unit: unknown key"),
    (None,                              True,  r"statistics\.weights: got None"),         # explicit null
    ({"quantum": 0.5},                  "yes", r"items\[0\]\.weighted: got 'yes'"),
])
def test_weights_refusals(tmp_path, weights, weighted, pat):
    raw = _minimal()
    if weights is not _DROP:
        raw["weights"] = weights
    if weighted is not _DROP:
        raw["items"][0]["weighted"] = weighted
    with pytest.raises(ValueError, match=pat) as exc:
        parse_statistics(raw, tmp_path)
    assert "valid:" in str(exc.value), str(exc.value)


def test_piece_bytes_is_the_size_of_a_built_line_set():
    """The estimate's bytes per piece of a line set against a built one: a meridian from 80 S
    to 80 N in pieces of 5 km (the coordinates, the ids, the turns and the hash)."""
    import numpy as np

    from kelp.statistics import config as C
    from kelp.statistics.collection import _array_bytes
    from kelp.statistics.lines import build_line_set
    line = {"name": "s", "coords": np.array([(0.0, -80.0 + 8.0 * i) for i in range(21)]),
            "depth_range": None, "segment_ids": None}
    ls = build_line_set([line], max_piece_km=5.0)
    assert ls.n_pieces == 3560
    per_piece = _array_bytes(ls) / ls.n_pieces
    assert abs(per_piece - C._PIECE_BYTES) < 1.0, per_piece


_UNKNOWN_GRIDS = {"g": {"lonlat": {"lon": [0.0, 10.0, 1.0], "lat": [0.0, 10.0, 1.0]}}}
_UNKNOWN_ITEM = {"name": "a", "type": "counts", "grid": "g", "by": ["cell"]}


@pytest.mark.parametrize("raw, message", [
    ({"grids": _UNKNOWN_GRIDS, "items": [_UNKNOWN_ITEM], "no_such": 1},
     "statistics.no_such: unknown key 'no_such'; valid: output_path, max_memory_gb, job, "
     "trajectories, grids, labels, depth_bins, age_bins, headroom, windows, cohorts, weights, "
     "items, variables, quantities, beyond_max, fields, references, groups, classes, "
     "end_record, seed_grid, pairs, derived"),
    ({"grids": _UNKNOWN_GRIDS, "items": [dict(_UNKNOWN_ITEM, no_such=1)]},
     "statistics.items[0].no_such: unknown key 'no_such'; valid: name, type, by, grid, labels, "
     "depth_bins, window, age_bins, status, every_steps, every_steps_origin, "
     "min_follow_up_days, weighted"),
    ({"grids": {"g": dict(_UNKNOWN_GRIDS["g"], no_such=1)}, "items": [_UNKNOWN_ITEM]},
     "statistics.grids.g.no_such: unknown key 'no_such'; valid: healpix, box, lonlat"),
    ({"grids": _UNKNOWN_GRIDS, "items": [dict(_UNKNOWN_ITEM, type="no_such")]},
     "statistics.items[0].type: unknown item type 'no_such'; valid: counts, failures, "
     "crossings, horizon_crossings, snapshots, sums, field_events, regions, age_moments, "
     "budget, along_path, pair_separation, face_transports, field_excursions"),
    ({"grids": _UNKNOWN_GRIDS, "items": [dict(_UNKNOWN_ITEM, by=["cell", "no_such"])]},
     "statistics.items[0].by: unknown by key 'no_such' for a counts item; valid: cell, label, "
     "depth, window, cohort, age, class, group"),
    ({"grids": _UNKNOWN_GRIDS, "cohorts": {"by": ["no_such"]}, "items": [_UNKNOWN_ITEM]},
     "statistics.cohorts.by: unknown cohort key 'no_such'; valid: release_time, "
     "release_depth, release_label"),
    ({"grids": _UNKNOWN_GRIDS,
      "items": [{"name": "ft", "type": "face_transports", "grid": "g", "faces": ["west"]}]},
     "statistics.items[0].faces: unknown face family 'west'; valid: east, north, down"),
], ids=["top_key", "item_key", "sub_key", "item_type", "by_key", "cohort_key", "face_family"])
def test_unknown_name_messages_are_exact(tmp_path, raw, message):
    """Each kind of unknown name is refused with this exact text: the dotted
    path, the unknown name in quotes, and the full list of valid names."""
    with pytest.raises(ValueError) as exc:
        parse_statistics(copy.deepcopy(raw), tmp_path)
    assert str(exc.value) == message
