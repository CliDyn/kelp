"""Particle weights in fixed point (``statistics.weights``, ``weighted: true``).

The integer weight of particle p is ``q_p = rint(w_p / quantum)`` (int64,
half to even), formed once; ``kelp.statistics.weights.resolve_weights``
refuses before any output what fixed point cannot hold, and keeps the exact
sum ``sum_q`` (a Python integer) and a SHA-256 of the ``q_p`` bytes for the
compatibility record.  Synthetic weights only.

A ``weighted: true`` item keeps an int64 twin of each of its count arrays
(``weight`` beside ``count``, ``outside_weight``, ``ended_weight``,
``no_cohort_weight``) that adds ``q_p`` exactly where its count adds 1; the
headroom of a twin uses the term ``max(1, max |q_p|)``.  The hand-driven tests
use ``tests/_stats_synth.py::hand_set`` / ``hand_step`` (a resting state whose
statuses each step sets), so every expected sum follows from the rule alone.
"""
import dataclasses
import hashlib
import json
import re

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.config import WeightsSpec
from kelp.statistics.weights import record_section, resolve_weights
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)

#: ``g``: 0.5-degree cells over the whole mesh; ``gw``: its western part (to 5.5 E).
GRIDS = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}},
         "gw": {"lonlat": {"lon": [3, 5.5, 0.5], "lat": [3, 7, 0.5]}}}
#: Two source boxes: ``south`` (3-5 N) and ``north`` (5-6 N); north of 6 N no label.
SRC = {"src": {"grid": "g", "boxes": {"south": [3, 7, 3, 5], "north": [3, 7, 5, 6]}}}
#: The count arrays of an item and their weight twins.
TWINS = {"count": "weight", "outside": "outside_weight", "ended": "ended_weight",
         "no_cohort": "no_cohort_weight"}


def test_resolve_rounds_half_to_even():
    pw = resolve_weights(WeightsSpec(0.5, "Sv"), np.array([0.75, 1.25, 1.75, -1.25, 2.0, 0.0]),
                         n_particles=6)
    assert pw.q.dtype == np.int64 and pw.q.tolist() == [2, 2, 4, -2, 4, 0]
    #                       truncation gives [1, 2, 3, -2, 4, 0], half up [2, 3, 4, -2, 4, 0]
    assert not pw.q.flags.writeable
    assert (pw.max_abs_q, pw.max_term, pw.sum_q, pw.n) == (4, 4, 10, 6) and type(pw.sum_q) is int
    assert pw.max_rel_error == 0.25 / 0.75                              # the weight 0.75 became 1.0
    assert pw.sha256 == hashlib.sha256(np.array([2, 2, 4, -2, 4, 0], dtype="<i8").tobytes()).hexdigest()
    assert pw.record() == {"quantum": 0.5, "units": "Sv", "particles": 6, "sum_q": 10,
                           "sha256": pw.sha256}


def test_resolve_zero_weights():                                         # spec review A, F5
    pw = resolve_weights(WeightsSpec(1.0), np.zeros(3), n_particles=3)
    assert (pw.q.tolist(), pw.max_abs_q, pw.max_term, pw.max_rel_error, pw.sum_q) == ([0, 0, 0], 0, 1, 0.0, 0)


@pytest.mark.parametrize("weights, n, pat", [
    ([1.0, float("nan")],  2, r"statistics\.weights:.*particle 1.*not finite"),
    ([float("inf"), 1.0],  2, r"particle 0.*not finite"),
    ([1.0, 2.0 ** 53],     2, r"particle 1.*2\*\*53"),
    ([1e-4, 3.0, 2e-4],    3, r"2 non-zero weights round to 0.*0\.0001.*quantum <= 0\.0001"),
    ([0.5, 3.0],           2, r"1 non-zero weight.* round"),      # the tie 0.5 rounds to 0, half to even
    ([1.0, 2.0, 3.0],      2, r"3 weights.*2 particles"),
])
def test_resolve_refusals(weights, n, pat):
    with pytest.raises(ValueError, match=pat) as exc:
        resolve_weights(WeightsSpec(1.0), np.array(weights), n_particles=n)
    msg = str(exc.value)
    assert msg.startswith("statistics.weights:") and "valid:" in msg, msg


def test_largest_admissible_weight_and_the_exact_sum():
    pw = resolve_weights(WeightsSpec(1.0), np.full(100_003, 2.0 ** 53 - 1), n_particles=100_003)
    assert pw.max_abs_q == 2 ** 53 - 1
    assert pw.sum_q == 100_003 * (2 ** 53 - 1) > 2 ** 63        # an int64 sum would wrap


def test_record_section_is_canonical_json():
    """The text of the record is canonical JSON (keys sorted, compact); a sum of
    any size stays an exact JSON integer; the digest is that of the text."""
    record = {"sum_q": 3 * 2 ** 63 + 1, "units": None, "quantum": 0.5, "particles": 7,
              "sha256": "ab"}
    sec = record_section(record)
    assert sec["text"] == ('{"particles":7,"quantum":0.5,"sha256":"ab",'
                           f'"sum_q":{3 * 2 ** 63 + 1},"units":null}}')
    assert json.loads(sec["text"]) == record
    assert sec["sha256"] == hashlib.sha256(sec["text"].encode("utf-8")).hexdigest()


def test_merged_record():
    """The record of a ``shards`` or ``jobs`` merge: the first part's quantum and
    units, the particles and ``sum_q`` summed as Python integers (exact in
    JSON above 2**53), the digest of the ``(offset, count, digest)`` triples
    for ``shards`` (decision 5) and None for ``jobs``."""
    from kelp.statistics.weights import merged_record

    a = {"quantum": 0.5, "units": "Sv", "particles": 4, "sum_q": 2 ** 62, "sha256": "aa"}
    b = dict(a, particles=np.int64(2), sum_q=2 ** 62, sha256="bb")
    m = merged_record("shards", [(0, 4, a), (4, 2, b)])
    assert (m["particles"], m["sum_q"], m["quantum"], m["units"]) == (6, 2 ** 63, 0.5, "Sv")
    assert type(m["particles"]) is int and type(m["sum_q"]) is int
    assert m["sha256"] == hashlib.sha256(b'[[0,4,"aa"],[4,2,"bb"]]').hexdigest()
    back = json.loads(record_section(m)["text"])
    assert back == m and back["sum_q"] == 2 ** 63 and type(back["sum_q"]) is int
    j = merged_record("jobs", [(0, 4, a), (0, 2, b)])
    assert j["sha256"] is None and (j["particles"], j["sum_q"]) == (6, 2 ** 63)
    assert json.loads(record_section(j)["text"])["sha256"] is None
    with pytest.raises(ValueError, match=r"legs"):
        merged_record("legs", [(0, 4, a)])


def test_compat_record_holds_the_weights(tmp_path):
    """With ``statistics.weights`` the set's compatibility record has a sixth
    section ``weights``, the canonical JSON of ``ParticleWeights.record()``;
    the other five are those of the record without weights.  A set without
    weights keeps five sections."""
    from kelp.core.config import AppConfig, MeshConfig
    from kelp.statistics.collection import compat_record
    from kelp.statistics.config import parse_statistics

    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    weighted = synth.stats_for(SV, case, tmp_path, n_particles=6, planned_steps=2,
                               numerics=numerics, particle_weights=SV_WEIGHTS)
    pw = weighted.weights
    rec = weighted.compat["weights"]
    assert json.loads(rec["text"]) == pw.record() and rec == record_section(pw.record())
    assert sorted(weighted.compat) == ["data_stat", "provenance", "resolved", "run",
                                       "statistics", "weights"]
    plain = synth.stats_for({"grids": GRIDS, "items": [_counts("n", ["cell"], grid="g")]},
                            case, tmp_path, n_particles=6, planned_steps=2, numerics=numerics)
    assert "weights" not in plain.compat and len(plain.compat) == 5
    # the keyword of compat_record: only the sixth section differs
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(SV, tmp_path))
    kw = dict(temporal_interp=True, composition=None, time_averaging="instant",
              inputs=weighted.inputs)
    without = compat_record(cfg, case.mesh, **kw)
    with_w = compat_record(cfg, case.mesh, weights=pw, **kw)
    assert sorted(without) == sorted(set(with_w) - {"weights"})
    assert {k: with_w[k] for k in without} == without and with_w["weights"] == rec



# ---------------------------------------------------------------------------
# Weighted sums beside the counts
# ---------------------------------------------------------------------------

def _dense(stats, name):
    """``{array name: (data, dims)}`` of an item's snapshot."""
    return {k: (v.data, v.dims) for k, v in stats.item(name).commit().items()}


def _counts(name, by, **kw):
    return dict({"name": name, "type": "counts", "by": list(by)}, **kw)


def _snap(name, by, ages, **kw):
    return dict({"name": name, "type": "snapshots", "by": list(by), "ages_days": list(ages)},
                **kw)


def test_weights_are_summed_per_bin(tmp_path):
    section = {"grids": GRIDS, "weights": {"quantum": 0.5},
               "items": [_counts("n", ["cell"], grid="gw", weighted=True)]}
    #      p0, p1 in one cell   p2 in another   p3 east of gw
    lon = [4.1, 4.1, 4.6, 6.1]
    lat = [4.1, 4.1, 4.1, 4.1]
    stats, init = synth.hand_set(tmp_path, section, lon, lat, [0] * 4,
                                 particle_weights=np.array([0.5, 1.5, -1.0, 2.0]))
    assert stats.weights.q.tolist() == [1, 3, -2, 4]
    for g in range(2):
        synth.hand_step(stats, init, g, [ALIVE] * 4)
    d = _dense(stats, "n")
    count, weight = d["count"][0], d["weight"][0]
    assert count.sum() == 6 and sorted(weight[weight != 0].tolist()) == [-4, 8]  # (1 + 3) * 2, -2 * 2
    assert int(d["outside"][0]) == 2 and int(d["outside_weight"][0]) == 8
    assert weight.dtype == np.int64 and d["outside_weight"][0].dtype == np.int64
    assert d["weight"][1] == d["count"][1] and d["outside_weight"][1] == d["outside"][1]
    assert np.flatnonzero(weight).tolist() == np.flatnonzero(count).tolist()
    shapes = stats.plan.shapes["n"]
    assert shapes["weight"] == shapes["count"] and shapes["outside_weight"] == shapes["outside"]


def test_weight_equals_count_with_unit_weights(tmp_path):
    """Weights all 1 at quantum 1.0: every twin equals its count bit for bit
    (counts, failures, crossings and snapshots; a particle without a cohort in
    ``no_cohort``, a particle that leaves the mesh in the failures and in
    ``ended``)."""
    from tests.test_statistics_crossings import BANDS_LAT, BANDS_LON, STRAIGHT, VEE, ZIG

    case = synth.case_2d(n_time=8)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # the bands seeds and one particle that leaves the mesh at the east edge in step 0
    lon, lat = BANDS_LON + [6.98], BANDS_LAT + [4.5]
    init = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    n = init.n_particles
    grids = dict(GRIDS, wide={"lonlat": {"lon": [2, 8, 0.5], "lat": [2, 8, 0.5]}})
    section = {
        "grids": grids, "labels": SRC, "weights": {"quantum": 1.0},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
        "items": [
            _counts("c", ["cell", "cohort"], grid="g", weighted=True),
            # a grid wider than the mesh: the particle that leaves it still has a cell
            {"name": "f", "type": "failures", "by": ["cell"], "grid": "wide", "weighted": True},
            {"name": "x", "type": "crossings", "by": ["line", "direction"], "weighted": True,
             "lines": {"inline": [ZIG, VEE, STRAIGHT]}},
            _snap("s", ["cell", "cohort"], [0.125, 0.25], grid="g", weighted=True),
        ]}
    stats = synth.stats_for(section, case, tmp_path, n_particles=n, planned_steps=6,
                            numerics=numerics, particle_weights=np.ones(n))
    synth.run(case, init, numerics, n_steps=6, stats=stats)
    seen = {}
    for item in ("c", "f", "x", "s"):
        d = _dense(stats, item)
        for count_name, twin in TWINS.items():
            if count_name not in d:
                continue
            assert twin in d, (item, twin)
            assert d[twin][1] == d[count_name][1], (item, twin)
            assert_bitwise(d[twin][0], d[count_name][0])
            seen[(item, count_name)] = int(d[count_name][0].sum())
    assert sorted(k for k in seen) == sorted(
        [("c", "count"), ("c", "outside"), ("f", "count"), ("f", "outside"),
         ("x", "count"), ("x", "outside"),
         ("s", "count"), ("s", "outside"), ("s", "ended"), ("s", "no_cohort")])
    # the comparisons are not trivial
    for key in (("c", "count"), ("f", "count"), ("x", "count"), ("s", "count"),
                ("s", "ended"), ("s", "no_cohort")):
        assert seen[key] > 0, key


def _write_layered_labels(path):
    """Two label layers on the 0.5-degree grid over the mesh: layer 0 west 0 /
    east 1; layer 1 label 2 south of 5 N, no label north of it."""
    import xarray as xr
    centres = 3.25 + 0.5 * np.arange(8)
    lon, lat = np.meshgrid(centres, centres)
    layer0 = np.where(lon < 5.0, 0, 1)
    layer1 = np.where(lat < 5.0, 2, -1)
    xr.Dataset({"label": (("layer", "lat", "lon"), np.stack([layer0, layer1]).astype(np.int32))},
               coords={"lon": centres, "lat": centres}).to_netcdf(path)
    return str(path)


@pytest.mark.parametrize("item_type", ["counts", "snapshots"])
def test_label_layers_add_the_weight_once_per_layer(tmp_path, item_type):
    """A label item adds the particle's ``q_p`` once on every layer, at that
    layer's label (or to that layer's ``outside``); the particles of
    different labels carry different weights, so a weight array laid out
    particle-major instead of layer-major is caught."""
    section = {"grids": {"g": GRIDS["g"]}, "weights": {"quantum": 1.0},
               "labels": {"strips": {"grid": "g",
                                     "file": _write_layered_labels(tmp_path / "lab.nc"),
                                     "var": "label"}},
               "items": [dict({"name": "l", "type": item_type, "by": ["label"],
                               "labels": "strips", "weighted": True},
                              **({"ages_days": [1 / 24]} if item_type == "snapshots" else {}))]}
    #      p0: west / 2   p1: east / 2   p2: west / no label
    lon = [4.1, 6.1, 4.1]
    lat = [4.1, 4.1, 6.1]
    stats, init = synth.hand_set(tmp_path, section, lon, lat, [0] * 3,
                                 particle_weights=np.array([1.0, 10.0, 100.0]))
    synth.hand_step(stats, init, 0, [ALIVE] * 3)
    d = _dense(stats, "l")
    weight = d["weight"][0].reshape(2, 3)                  # (layer, label)
    outside = d["outside_weight"][0].reshape(2)
    assert weight.tolist() == [[101, 10, 0], [0, 0, 11]]
    assert outside.tolist() == [0, 100]
    for layer in range(2):
        assert int(weight[layer].sum() + outside[layer]) == 111
    count = d["count"][0].reshape(2, 3)
    assert count.tolist() == [[2, 1, 0], [0, 0, 2]]
    acc = {a.name: (a.multiplicity, a.max_term) for a in stats.item("l").accumulators(100)}
    assert acc["weight"] == (2, 100) and acc["outside_weight"] == (2, 100)
    assert acc["count"] == (2, 1)


def test_event_weight_is_the_particles(tmp_path):
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # about 0.0097 degrees east per step: both cross the meridian at 5.12 E in step 0
    init = make_state(np.array([5.115, 5.116]), np.array([4.0, 5.0]))
    line = {"name": "m", "coords": [[5.12, 3.0], [5.12, 7.0]]}
    section = {"weights": {"quantum": 1.0},
               "items": [{"name": "x", "type": "crossings", "by": ["line"], "weighted": True,
                          "per_particle": True, "log": True,
                          "lines": {"inline": [line]}}]}
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=2,
                            numerics=numerics, particle_weights=np.array([2.0, 5.0]))
    synth.run(case, init, numerics, n_steps=2, stats=stats)
    item = stats.item("x")
    d = _dense(stats, "x")
    assert d["count"][0].tolist() == [2] and d["weight"][0].tolist() == [7]
    assert int(d["outside"][0]) == 0 and int(d["outside_weight"][0]) == 0
    table = item.write_open_state()
    rows = item.take_rows()
    assert table["count"].data.tolist() == [[1], [1]]
    assert rows["particle"].tolist() == [0, 1]
    assert "weight" not in table and "weight" not in rows
    assert not any("weight" in k for k in list(table) + list(rows))
    pieces = stats.inputs.line_sets["x"].n_pieces
    acc = {a.name: (a.multiplicity, a.max_term) for a in item.accumulators(5)}
    assert acc == {"count": (pieces, 1), "outside": (pieces, 1), "weight": (pieces, 5),
                   "outside_weight": (pieces, 5)}


def test_snapshot_weight_twins(tmp_path):
    """The scenario of ``test_statistics_snapshots.py::test_where_a_particle_is_counted``
    with item ``a`` weighted by the powers of two."""
    section = {"grids": GRIDS, "labels": SRC, "weights": {"quantum": 1.0},
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
               "items": [_snap("a", ["cell", "cohort"], [0.125, 0.25], grid="gw",
                               weighted=True),
                         _snap("b", ["cell", "cohort"], [0.125, 0.25], grid="gw",
                               status="alive_and_beached")]}
    #      p0 in gw   p1 east of gw   p2 beached   p3 lost   p4, p5 released north of the labels
    lon = [4.1, 6.1, 4.1, 4.6, 4.1, 4.1]
    lat = [4.1, 4.1, 5.5, 5.5, 6.5, 6.6]
    stats, init = synth.hand_set(tmp_path, section, lon, lat, [0] * 6,
                                 particle_weights=np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]))
    first = [ALIVE, ALIVE, BEACHED, OUTSIDE, BEACHED, ALIVE]       # steps 0-2
    later = [ALIVE, ALIVE, ALIVE, OUTSIDE, BEACHED, ALIVE]         # steps 3-5: p2 resuspended
    for g in range(6):
        synth.hand_step(stats, init, g, first if g < 3 else later)
    a, b = _dense(stats, "a"), _dense(stats, "b")
    assert a["weight"][0].sum(axis=0).T.tolist() == [[1, 0], [1, 4]]
    assert a["outside_weight"][0].tolist() == [[2, 0], [2, 0]]
    assert a["ended_weight"][0].tolist() == [[[0, 0], [4, 8]], [[0, 0], [0, 8]]]
    assert a["no_cohort_weight"][0].tolist() == [48, 48]
    for count_name, twin in TWINS.items():
        assert a[twin][1] == a[count_name][1] and a[twin][0].dtype == np.int64
        assert twin not in b                                        # b is not weighted
    shapes = stats.plan.shapes
    assert list(shapes["a"]) == ["count", "outside", "ended", "no_cohort", "weight",
                                 "outside_weight", "ended_weight", "no_cohort_weight"]
    assert list(_dense(stats, "a")) == list(shapes["a"])
    assert list(shapes["b"]) == ["count", "outside", "ended", "no_cohort"]


@pytest.mark.parametrize("weights, refused", [
    ([1.0, 2.0 ** 43], True),          # 2**10 * 2**10 * 1 * 2**43 = 2**63
    ([1.0, 2.0 ** 43 - 1], False),
    ([-(2.0 ** 43), 1.0], True),       # by absolute value
    ([0.0, 0.0], False),               # term max(1, 0) = 1
])
def test_weighted_headroom(tmp_path, weights, refused):
    section = {"grids": GRIDS, "headroom": {"particles": 1024, "steps": 1024},
               "weights": {"quantum": 1.0},
               "items": [_counts("n", ["cell"], grid="g", weighted=True)]}
    store = tmp_path / "s.zarr"
    kw = dict(particle_weights=np.array(weights), output_path=str(store))
    if refused:
        with pytest.raises(ValueError, match=r"'weight'.*max term"):
            synth.hand_set(tmp_path, section, [4.1, 4.6], [4.1, 4.1], [0, 0], **kw)
        assert not store.exists()
    else:
        stats, _init = synth.hand_set(tmp_path, section, [4.1, 4.6], [4.1, 4.1], [0, 0], **kw)
        assert stats.weights.max_term == max(1, int(max(abs(w) for w in weights)))


def test_weighted_headroom_without_weighted_items_passes(tmp_path):
    """The same particles and scope without a weighted item: the term is 1."""
    section = {"grids": GRIDS, "headroom": {"particles": 1024, "steps": 1024},
               "items": [_counts("n", ["cell"], grid="g")]}
    stats, _init = synth.hand_set(tmp_path, section, [4.1, 4.6], [4.1, 4.1], [0, 0])
    assert stats.weights is None and stats.ctx.weight_q is None
    assert "weight" not in stats.plan.shapes["n"]


def test_a_weighted_set_needs_its_weights(tmp_path):
    weighted = {"grids": GRIDS, "weights": {"quantum": 0.5, "units": "Sv"},
                "items": [_counts("n", ["cell"], grid="g", weighted=True)]}
    plain = {"grids": GRIDS, "items": [_counts("n", ["cell"], grid="g")]}
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)

    def build(section, **kw):
        return synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                               numerics=numerics, **kw)

    with pytest.raises(ValueError, match="particle_weights"):
        build(weighted)
    with pytest.raises(ValueError, match=r"3 weights for 2 particles"):
        build(weighted, particle_weights=np.array([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match=r"statistics\.weights"):
        build(plain, particle_weights=np.array([1.0, 1.0]))
    # a resolved ParticleWeights: of the run's particles, with the section's quantum and units
    good = resolve_weights(WeightsSpec(0.5, "Sv"), np.array([1.0, 2.0]), n_particles=2)
    s = build(weighted, particle_weights=good)
    assert s.weights is good and s.weights.q.tolist() == [2, 4]
    for other, pat in ((resolve_weights(WeightsSpec(0.5, "Sv"), np.ones(3), n_particles=3),
                        r"3 particles.*2"),
                       (resolve_weights(WeightsSpec(0.25, "Sv"), np.ones(2), n_particles=2),
                        r"quantum"),
                       (resolve_weights(WeightsSpec(0.5, "m3"), np.ones(2), n_particles=2),
                        r"units")):
        with pytest.raises(ValueError, match=pat):
            build(weighted, particle_weights=other)
    # a set whose weights went missing after the build: refused by begin, before any store
    store = tmp_path / "s.zarr"
    init = make_state(np.array([4.1, 4.6]), np.array([4.1, 4.1]))
    for broken in (None, resolve_weights(WeightsSpec(0.5, "Sv"), np.ones(3), n_particles=3)):
        s = build(weighted, particle_weights=np.array([1.0, 2.0]), output_path=str(store))
        s.weights = broken
        with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.weighted"):
            s.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                    on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                    n_steps=4, particle_offset=0, realization_id=0)
        assert not store.exists() and s.ctx is None


SV = {"grids": GRIDS, "weights": {"quantum": 0.5, "units": "Sv"},
      "items": [_counts("n", ["cell"], grid="g", weighted=True),
                _counts("plain", ["cell"], grid="g")]}
SV_WEIGHTS = np.array([0.75, 1.25, 1.75, -1.25, 2.0, 0.0])


def _sv_run(tmp_path):
    """Six particles weighted in Sv, two hourly steps, with a store."""
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.array([3.6, 4.1, 4.6, 5.1, 5.6, 6.1]), np.full(6, 4.6))
    store = tmp_path / "s.zarr"
    stats = synth.stats_for(SV, case, tmp_path, n_particles=6, planned_steps=2,
                            numerics=numerics, particle_weights=SV_WEIGHTS,
                            output_path=str(store))
    synth.run(case, init, numerics, n_steps=2, stats=stats)
    return stats, store


def test_summary_line_and_item_attributes(tmp_path):
    from kelp.statistics.store import read_generation

    stats, store = _sv_run(tmp_path)
    lines = stats.summary_lines()
    hit = [i for i, ln in enumerate(lines) if re.search(
        r"^    weights: quantum 0\.5 Sv, max \|q_p\| = 4, largest relative rounding error "
        r"0\.333$", ln)]
    assert len(hit) == 1, lines
    items = [i for i, ln in enumerate(lines) if ln.startswith("    n (") or
             ln.startswith("    plain (")]
    assert hit[0] == max(items) + 1                        # after the item lines
    attrs = read_generation(str(store))["item_attrs"]
    assert attrs["n"]["weight_quantum"] == 0.5 and attrs["n"]["weight_units"] == "Sv"
    assert "weight_quantum" not in attrs["plain"] and "weight_units" not in attrs["plain"]
    # without units: the quantum alone
    section = dict(SV, weights={"quantum": 0.5})
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.full(6, 4.1), np.full(6, 4.6))
    s2 = synth.stats_for(section, case, tmp_path, n_particles=6, planned_steps=2,
                         numerics=numerics, particle_weights=SV_WEIGHTS,
                         output_path=str(tmp_path / "b.zarr"))
    synth.run(case, init, numerics, n_steps=2, stats=s2)
    assert any(re.search(r"^    weights: quantum 0\.5, max", ln) for ln in s2.summary_lines())
    a2 = read_generation(str(tmp_path / "b.zarr"))["item_attrs"]["n"]
    assert a2["weight_quantum"] == 0.5 and "weight_units" not in a2


def test_open_statistics_decodes_the_weights(tmp_path):
    from kelp.statistics import open_statistics
    from kelp.statistics.store import read_generation

    _stats, store = _sv_run(tmp_path)
    gen = read_generation(str(store))
    raw = gen["dense"]["n"]["weight"][0]
    assert raw.dtype == np.int64 and int(np.abs(raw).sum()) > 0
    res = open_statistics(str(store))
    ds = res.items["n"]
    assert ds["weight"].dtype == np.float64 and ds["count"].dtype == np.int64
    assert_bitwise(ds["weight"].values, raw.astype(np.float64) * 0.5)
    assert_bitwise(ds["outside_weight"].values,
                   gen["dense"]["n"]["outside_weight"][0].astype(np.float64) * 0.5)
    assert ds["weight"].attrs["units"] == "Sv" and ds["outside_weight"].attrs["units"] == "Sv"
    assert "units" not in ds["count"].attrs and ds["outside"].dtype == np.int64
    assert ds.attrs["weight_quantum"] == 0.5
    plain = res.items["plain"]
    assert sorted(plain.data_vars) == ["count", "outside"]
