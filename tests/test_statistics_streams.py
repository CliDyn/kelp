"""Row streams of the statistics store and store format 2.

An item writes its event rows to one or more streams: the unnamed stream at
``rows/<item>/`` and named streams at ``rows/<item>__<stream>/``.  The
subkey of a stream is zero, one or more columns; the canonical order of its
rows is ``(job, particle, *subkey, g, ordinal)``.  A stream registered with
one subkey column given as text keeps the record entry of the original
stores; a stream with a list subkey or a name records its item, its name and
the step columns a jobs merge rebases (only where a value is >= 0).  Stores
of format 1 and 2 are read and merged; the inputs of one merge have one
format.  Every process that runs, merges or reads statistics knows every item
type.
"""
from __future__ import annotations

import dataclasses
import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import kelp
from kelp.core.config import NumericsConfig
from kelp.core.particles import make_state
from kelp.statistics.base import Accumulator, DenseArray, Statistic, StreamSpec, register_item
from kelp.statistics.config import ItemSpec, parse_statistics
from kelp.statistics.store import (StatisticsStore, complete_generations, iter_canonical_rows,
                                   read_record)
from tests import _stats_synth as synth

I8, I16, I32, I64, F64 = (np.dtype(t) for t in (np.int8, np.int16, np.int32, np.int64,
                                                np.float64))
#: A stream of hold rows: subkey (field, level, hold), step columns g and at_g.
HOLD_COLS = {"particle": I64, "field": I16, "level": I16, "hold": I8, "g": I64, "frac": F64,
             "ordinal": I32, "at_g": I64}
HOLD_SUBKEY = ["field", "level", "hold"]
#: A stream of the original layout: subkey line.
LINE_COLS = {"particle": I64, "line": I32, "g": I64, "frac": F64, "ordinal": I32}
#: A stream without subkey (one event per particle and step).
FLAT_COLS = {"particle": I64, "g": I64, "frac": F64, "ordinal": I32, "direction": I8}
#: The calendar of the stores written by hand.
EPOCH = ("seconds since 2001-01-01 00:00:00", "proleptic_gregorian")
GRID = {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}}
#: A counts item, with a merged scope large enough for every merge here.
HAND = {"grids": GRID, "headroom": {"particles": 100, "steps": 100},
        "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
_EMPTY = dict(dense={}, coords={}, item_attrs={}, tables={}, coverage={})


def _columns(cols):
    return [[c, np.dtype(dt).str] for c, dt in cols.items()]


def _concat(blocks):
    blocks = list(blocks)
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def _hold_rows(keys, at_g):
    """Rows of the hold stream from ``(particle, field, level, hold, g, ordinal)`` keys."""
    k = np.asarray(keys, dtype=np.int64).reshape(-1, 6)
    return {"particle": k[:, 0], "field": k[:, 1], "level": k[:, 2], "hold": k[:, 3],
            "g": k[:, 4], "frac": 0.25 + 0.01 * np.arange(len(k)), "ordinal": k[:, 5],
            "at_g": np.asarray(at_g, dtype=np.int64)}


def _distinct_hold_keys(n, seed):
    """``n`` distinct canonical keys in random order, two particles of which
    hold rows that disagree between the order by field and the order by hold."""
    every = np.array(list(itertools.product(range(4), range(2), range(3), range(2), range(3),
                                            range(2))), dtype=np.int64)
    rng = np.random.default_rng(seed)
    return every[rng.choice(len(every), size=n, replace=False)]


# ---------------------------------------------------------------------------
# The store: named streams, list subkeys, the record
# ---------------------------------------------------------------------------

def test_named_stream_with_list_subkey_is_canonical(tmp_path):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {}, fmt=2)
    s = st.stream("fronts", HOLD_COLS, HOLD_SUBKEY, name="holds", step_columns=("g", "at_g"))
    keys = _distinct_hold_keys(80, seed=5)
    a = _hold_rows(keys[:40], np.arange(40))
    b = _hold_rows(keys[40:], -np.ones(40))
    s.append(a)
    s.flush()                                    # two parts, particles interleaved
    s.append(b)
    st.commit_generation(1, covered=(0, 2), **_EMPTY)
    rec = read_record(path, 1)
    assert rec["streams"]["fronts__holds"] == {
        "subkey": ["field", "level", "hold"], "columns": _columns(HOLD_COLS),
        "item": "fronts", "stream": "holds", "step_columns": ["g", "at_g"]}
    assert [e[:2] for e in rec["rows"]["fronts__holds"]] == [["p00000001", 40],
                                                             ["p00000002", 40]]
    assert os.path.isdir(os.path.join(path, "rows", "fronts__holds", "p00000002"))
    want = _concat([a, b])
    order = np.lexsort((want["ordinal"], want["g"], want["hold"], want["level"], want["field"],
                        want["particle"]))
    for chunk_rows in (7, 1000):
        got = _concat(iter_canonical_rows(path, "fronts", stream="holds",
                                          chunk_rows=chunk_rows))
        for c in HOLD_COLS:
            np.testing.assert_array_equal(got[c], want[c][order], err_msg=c)
    with pytest.raises(ValueError, match="fronts__holds"):
        list(iter_canonical_rows(path, "fronts"))           # the item has no unnamed stream
    with pytest.raises(ValueError, match="already has a row stream"):
        st.stream("fronts", HOLD_COLS, HOLD_SUBKEY, name="holds")
    with pytest.raises(ValueError, match="level"):
        st.stream("fronts", {c: d for c, d in HOLD_COLS.items() if c != "level"}, HOLD_SUBKEY,
                  name="other")
    with pytest.raises(ValueError, match="at_g"):
        st.stream("fronts", {c: d for c, d in HOLD_COLS.items() if c != "at_g"}, HOLD_SUBKEY,
                  name="third", step_columns=("g", "at_g"))


def test_empty_subkey_stream(tmp_path):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {}, fmt=2)
    s = st.stream("h40", FLAT_COLS, [])
    rows = {"particle": np.array([3, 1, 3, 0, 1]), "g": np.array([2, 4, 1, 0, 0]),
            "frac": np.array([0.1, 0.2, 0.3, 0.4, 0.5]), "ordinal": np.zeros(5, dtype=int),
            "direction": np.array([0, 1, 1, 0, 0])}
    s.append(rows)
    st.commit_generation(1, covered=(0, 4), **_EMPTY)
    assert read_record(path, 1)["streams"]["h40"] == {
        "subkey": [], "columns": _columns(FLAT_COLS), "item": "h40", "stream": None,
        "step_columns": ["g"]}
    got = _concat(iter_canonical_rows(path, "h40"))
    assert got["particle"].tolist() == [0, 1, 1, 3, 3]
    assert got["g"].tolist() == [0, 0, 4, 1, 2]
    assert got["frac"].tolist() == [0.4, 0.5, 0.2, 0.3, 0.1]


def test_unnamed_string_subkey_record_is_unchanged(tmp_path):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {})
    s = st.stream("sec", LINE_COLS, "line")
    s.append({"particle": np.array([1, 0]), "line": np.array([0, 1]), "g": np.array([0, 0]),
              "frac": np.array([0.5, 0.5]), "ordinal": np.array([0, 0])})
    st.commit_generation(1, covered=(0, 0), **_EMPTY)
    assert read_record(path, 1)["streams"]["sec"] == {"subkey": "line",
                                                      "columns": _columns(LINE_COLS)}
    # the crossing log of a run: the record entry of the original stores, format 1
    import zarr
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    section = {"items": [{"name": "x", "type": "crossings", "by": ["line"], "log": True,
                          "lines": {"inline": [{"name": "m", "coords": [[5.0, 3.0],
                                                                        [5.0, 7.0]]}]}}]}
    store = tmp_path / "run_stats.zarr"
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                            numerics=numerics, output_path=str(store))
    synth.run(case, make_state(np.array([4.98, 4.985]), np.array([5.0, 5.2])), numerics,
              n_steps=4, stats=stats)
    rec = read_record(str(store), complete_generations(str(store))[-1])
    assert rec["streams"]["x"]["subkey"] == "line"
    assert sorted(rec["streams"]["x"]) == ["columns", "subkey"]
    assert sum(e[1] for e in rec["rows"]["x"]) == 2               # both particles crossed
    assert dict(zarr.open_group(str(store), mode="r").attrs)["kelp_statistics_format"] == 1


# ---------------------------------------------------------------------------
# An item with a named stream, driven by hand
# ---------------------------------------------------------------------------

@register_item("test_stream_rows")
class _HoldRows(Statistic):
    """One row per particle and step in the named stream ``holds``: field
    ``p % 2``, level ``(p // 2) % 3``, hold 0, ``at_g = g`` for even
    particles and ``-1`` for odd ones; ``count`` counts the rows."""

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"count": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("count", 1, 1)]

    def start(self, ctx, state_in):
        self._ids = ctx.particle_offset + np.arange(ctx.n_particles, dtype=np.int64)
        self._n = np.zeros((), dtype=np.int64)
        self._rows = []

    def update(self, view):
        p = self._ids
        g = np.full(p.size, view.g, dtype=np.int64)
        self._rows.append({"particle": p, "field": p % 2, "level": (p // 2) % 3,
                           "hold": np.zeros(p.size), "g": g, "frac": np.full(p.size, 0.5),
                           "ordinal": np.zeros(p.size), "at_g": np.where(p % 2 == 0, g, -1)})
        self._n += p.size

    def commit(self):
        return {"count": DenseArray(self._n.copy(), ())}

    def streams(self):
        return {"holds": StreamSpec(dict(HOLD_COLS), tuple(HOLD_SUBKEY), ("g", "at_g"))}

    def take_stream_rows(self):
        rows, self._rows = self._rows, []
        return {"holds": _concat(rows) if rows else None}


def _section(job=0, item=True, **top):
    """``HAND`` with ``statistics.job``; ``item``: the counts item replaced by
    the item with the named stream."""
    cfg = parse_statistics(dict(HAND, job=job, **top), Path("."))
    if item:
        cfg = dataclasses.replace(cfg, items=(ItemSpec(name="r", type="test_stream_rows"),))
    return cfg


def _hand_store(tmp, name, cfg, *, t_g0=0.0, n_steps=4, n_particles=3, particle_offset=0):
    """A store written by a statistics set driven by hand (no tracker): the
    particles stand at 5 E, 5 N; ``begin``, one ``update`` per step, ``commit``.
    Returns the store path and the restart payload of the commit."""
    import xarray as xr
    ds = xr.Dataset(coords={"time": ("time", np.arange(2, dtype=np.float64),
                                     {"units": EPOCH[0], "calendar": EPOCH[1]})})
    case = dataclasses.replace(synth.case_2d(n_time=2), ds=ds)
    num = NumericsConfig(dt=3600.0, integrator="euler")
    path = Path(tmp) / name
    stats = synth.stats_for(cfg, case, tmp, n_particles=n_particles, planned_steps=n_steps,
                            numerics=num, output_path=str(path), particle_offset=particle_offset)
    lon, lat = np.full(n_particles, 5.0), np.full(n_particles, 5.0)
    stats.begin(mesh=case.mesh, state=make_state(lon, lat), mode=case.mode, numerics=num,
                t_g0=float(t_g0), on_axis=True, epoch=EPOCH, dt=3600.0, direction=1,
                start_step_i=0, n_steps=n_steps, particle_offset=particle_offset,
                realization_id=0)
    for g in range(n_steps):
        stats.update(make_state(lon, lat), make_state(lon, lat), g)
    return path, stats.commit(n_steps - 1)


def _merge(inputs, out, kind, **kw):
    from kelp.statistics.merge import concat_statistics
    return concat_statistics([str(p) for p in inputs], str(out), kind=kind, **kw)


def _set_format(path, fmt):
    import zarr
    zarr.open_group(str(path), mode="r+").attrs["kelp_statistics_format"] = fmt


def test_jobs_merge_rebases_every_step_column_where_nonnegative(tmp_path):
    a, _ = _hand_store(tmp_path, "a.zarr", _section(job=0), n_particles=4)
    b, _ = _hand_store(tmp_path, "b.zarr", _section(job=1), n_particles=4, t_g0=8 * 3600.0)
    out = _merge([b, a], tmp_path / "m.zarr", "jobs")
    rec_a = read_record(str(a), 1)
    rec_m = read_record(str(out), 1)
    assert rec_m["streams"]["r__holds"] == rec_a["streams"]["r__holds"]
    assert rec_a["streams"]["r__holds"]["step_columns"] == ["g", "at_g"]
    got = _concat(iter_canonical_rows(str(out), "r", stream="holds"))
    for job, path, rebase in ((0, a, 0), (1, b, 8)):
        own = _concat(iter_canonical_rows(str(path), "r", stream="holds"))
        m = got["job"] == job
        assert m.sum() == own["g"].size == 16
        np.testing.assert_array_equal(got["g"][m], own["g"] + rebase)
        assert (own["at_g"] == -1).sum() == 8
        np.testing.assert_array_equal(
            got["at_g"][m], np.where(own["at_g"] >= 0, own["at_g"] + rebase, -1))
        for c in ("particle", "field", "level", "hold", "frac", "ordinal"):
            np.testing.assert_array_equal(got[c][m], own[c], err_msg=c)
    assert got["at_g"][got["job"] == 1].tolist().count(-1) == 8      # -1 stays -1


def test_result_rows_takes_a_stream_name(tmp_path):
    from kelp.statistics.read import open_statistics
    path, payload = _hand_store(tmp_path, "a.zarr", _section(beyond_max="count"), n_steps=3)
    assert payload["meta"]["format"] == 2
    res = open_statistics(str(path))
    assert res.attrs["kelp_statistics_format"] == 2
    blocks = list(res.rows("r", stream="holds"))
    got = _concat(blocks)
    want = _concat(iter_canonical_rows(str(path), "r", stream="holds"))
    for c in HOLD_COLS:
        np.testing.assert_array_equal(got[c], want[c], err_msg=c)
    np.testing.assert_array_equal(got["time"], res.clock.time(got["g"], got["frac"]))
    with pytest.raises(ValueError, match="r__holds"):
        list(res.rows("r"))


def test_a_section_with_a_format_2_key_writes_format_2(tmp_path):
    import zarr
    one, p1 = _hand_store(tmp_path, "one.zarr", _section(item=False))
    two, p2 = _hand_store(tmp_path, "two.zarr", _section(item=False, beyond_max="count"))
    assert dict(zarr.open_group(str(one), mode="r").attrs)["kelp_statistics_format"] == 1
    assert dict(zarr.open_group(str(two), mode="r").attrs)["kelp_statistics_format"] == 2
    assert (p1["meta"]["format"], p2["meta"]["format"]) == (1, 2)
    with pytest.raises(ValueError, match="kelp_statistics_format 3"):
        StatisticsStore.create(str(tmp_path / "three.zarr"), {}, fmt=3)


def test_merge_refuses_mixed_formats(tmp_path):
    import zarr
    a, _ = _hand_store(tmp_path, "a.zarr", _section(job=0, item=False))
    b, _ = _hand_store(tmp_path, "b.zarr", _section(job=1, item=False, beyond_max="count"),
                       t_g0=4 * 3600.0)
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"statistics merge \(--kind jobs\): the inputs "
                                         r".*a\.zarr and .*b\.zarr have kelp_statistics_format "
                                         r"1 and 2; the stores of one merge have one statistics "
                                         r"configuration"):
        _merge([b, a], out, "jobs")
    assert not out.exists()
    # one format: merged, and the output keeps it
    c, _ = _hand_store(tmp_path, "c.zarr", _section(job=0, item=False, beyond_max="count"))
    merged = _merge([b, c], out, "jobs")
    assert dict(zarr.open_group(str(merged), mode="r").attrs)["kelp_statistics_format"] == 2


def test_reader_accepts_formats_1_and_2_and_refuses_3(tmp_path):
    from kelp.statistics.read import open_statistics
    path, _ = _hand_store(tmp_path, "a.zarr", _section(item=False))
    b, _ = _hand_store(tmp_path, "b.zarr", _section(item=False), particle_offset=3)
    assert open_statistics(str(path)).attrs["kelp_statistics_format"] == 1
    _set_format(path, 2)
    assert open_statistics(str(path)).attrs["kelp_statistics_format"] == 2
    _set_format(path, 3)
    newer = (r"kelp_statistics_format 3: the store was written by a newer KELP version that "
             r"reads format 3; this version reads formats 1 and 2\. A newer KELP version is "
             r"needed to read it")
    with pytest.raises(ValueError, match=r"statistics store .*a\.zarr: " + newer):
        open_statistics(str(path))
    with pytest.raises(ValueError, match=r"statistics merge \(--kind shards\): the input "
                                         r".*a\.zarr: " + newer):
        _merge([path, b], tmp_path / "m.zarr", "shards", expected_particles=6)
    _set_format(path, True)
    with pytest.raises(ValueError, match=r"kelp_statistics_format True is not a format of the "
                                         r"statistics store; this version reads formats 1 and 2"):
        open_statistics(str(path))


# ---------------------------------------------------------------------------
# Every process knows every item type
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module", ["kelp.statistics.merge", "kelp.statistics.read",
                                    "kelp.statistics.collection"])
def test_every_item_type_is_registered_in_a_fresh_process(module):
    # the registry after importing the module alone equals the registry after
    # importing every module of the package; the registered types are types of
    # the configuration; nothing loads the sampler
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import importlib, pkgutil, sys\n"
        f"import {module}\n"
        "from kelp.statistics.base import ITEM_TYPES as R\n"
        "from kelp.statistics.config import ITEM_TYPES as N\n"
        "assert 'kelp.statistics.sampler' not in sys.modules\n"
        "first = set(R)\n"
        "assert first and first <= set(N), sorted(first - set(N))\n"
        "import kelp.statistics as pkg\n"
        "for m in pkgutil.iter_modules(pkg.__path__):\n"
        "    if m.name != 'sampler':\n"
        "        importlib.import_module('kelp.statistics.' + m.name)\n"
        "assert set(R) == first, sorted(set(R) - first)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


@pytest.mark.xfail(strict=True, reason="sums and field_events have no item class yet")
def test_every_item_type_of_the_configuration_has_a_class():
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = ("import kelp.statistics.read\n"
            "from kelp.statistics.base import ITEM_TYPES as R\n"
            "from kelp.statistics.config import ITEM_TYPES as N\n"
            "assert set(N) <= set(R), sorted(set(N) - set(R))\n")
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
