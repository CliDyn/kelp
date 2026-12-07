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

The sorted parts of a stream are merged in canonical order in bounded
memory: a coarse index of every part (every stride-th particle) chooses
particle ranges, one range is read at a time, and the output equals one
sort of all rows whatever ``chunk_rows`` is.

An end-of-store table has its rows along the row dim its item class
declares: a merge concatenates the arrays with that dim (shards in
particle-range order, jobs by job key; legs take the last input's), a jobs
merge adds ``job`` and ``last_covered_step`` along it and rebases each step
column by its own rule (``count``: where the table's count is > 0;
``nonneg``: where the value is >= 0), and a read table carries
``last_covered_step`` along it.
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
from kelp.statistics.base import (ITEM_TYPES, Accumulator, DenseArray, StateArray, Statistic,
                                  StreamSpec, register_item, table_step_rules)
from kelp.statistics.config import ItemSpec, parse_statistics
from kelp.statistics import store as store_mod
from kelp.statistics.store import (StatisticsStore, complete_generations, iter_canonical_rows,
                                   merge_sorted_parts, read_record)
from tests import _stats_synth as synth

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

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


def _hand_store(tmp, name, cfg, *, t_g0=0.0, n_steps=4, n_particles=3, particle_offset=0,
                lon=None, planned_steps=None, start_step=0, restart=None):
    """A store written by a statistics set driven by hand (no tracker): the
    particles stand at 5 E, 5 N (``lon``: their longitudes at the step
    boundaries, ``(n_steps + 1, n_particles)``, latitude 5 N); ``begin``, one
    ``update`` per step, ``commit``.  ``restart`` (the payload of an earlier
    commit) resumes at global step ``start_step`` through ``preflight``.
    Returns the store path and the restart payload of the commit."""
    import xarray as xr
    ds = xr.Dataset(coords={"time": ("time", np.arange(2, dtype=np.float64),
                                     {"units": EPOCH[0], "calendar": EPOCH[1]})})
    case = dataclasses.replace(synth.case_2d(n_time=2), ds=ds)
    num = NumericsConfig(dt=3600.0, integrator="euler")
    path = Path(tmp) / name
    planned = n_steps if planned_steps is None else planned_steps
    stats = synth.stats_for(cfg, case, tmp, n_particles=n_particles, planned_steps=planned,
                            numerics=num, output_path=str(path), particle_offset=particle_offset,
                            start_step_i=start_step, restart=restart)
    lons = (np.full((n_steps + 1, n_particles), 5.0) if lon is None
            else np.asarray(lon, dtype=np.float64))
    lat = np.full(n_particles, 5.0)
    if restart is not None:
        stats.preflight(state=make_state(lons[0], lat), mesh=case.mesh, mode=case.mode,
                        numerics=num, ds=ds, sim_time_start=None, start_time_idx=start_step,
                        file_times=None, n_time_total=2, on_exhausted="stop",
                        temporal_interp=False, dt=3600.0, direction=1, start_step_i=start_step,
                        n_steps=n_steps, particle_offset=particle_offset, realization_id=0)
    stats.begin(mesh=case.mesh, state=make_state(lons[0], lat), mode=case.mode, numerics=num,
                t_g0=float(t_g0), on_axis=True, epoch=EPOCH, dt=3600.0, direction=1,
                start_step_i=start_step, n_steps=n_steps, particle_offset=particle_offset,
                realization_id=0)
    for k in range(n_steps):
        stats.update(make_state(lons[k], lat), make_state(lons[k + 1], lat), start_step + k)
    return path, stats.commit(start_step + n_steps - 1)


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


def test_every_item_type_of_the_configuration_has_a_class():
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # an item type the build refuses (collection._UNBUILT_KEYS) has no class yet
    code = ("import kelp.statistics.read\n"
            "from kelp.statistics import collection\n"
            "from kelp.statistics.base import ITEM_TYPES as R\n"
            "from kelp.statistics.config import ITEM_TYPES as N\n"
            "unbuilt = set(getattr(collection, '_UNBUILT_KEYS', {}))\n"
            "assert set(N) - unbuilt <= set(R), sorted(set(N) - unbuilt - set(R))\n")
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


# ---------------------------------------------------------------------------
# The merge of sorted parts in bounded memory
# ---------------------------------------------------------------------------

def _write_parts(path, cols, subkey, parts_rows):
    """A store with one part per element of ``parts_rows`` (columns of the
    exact dtypes); returns the ``(parts, columns)`` arguments of
    :func:`merge_sorted_parts`."""
    st = StatisticsStore.create(str(path), {})
    s = st.stream("x", cols, subkey)
    for rows in parts_rows:
        s.append(rows)
        s.flush()
    parts = [(os.path.join(str(path), "rows", "x", e[0]), e[1], f"part {e[0]}") for e in s.parts]
    return parts, [(c, np.dtype(d)) for c, d in cols.items()]


def _one_lexsort(parts_rows, subkey):
    """All rows in part order, sorted once by ``(particle, *subkey, g, ordinal)``
    (stable: equal keys keep the part order)."""
    cat = {c: np.concatenate([r[c] for r in parts_rows]) for c in parts_rows[0]}
    keys = [cat["ordinal"], cat["g"]] + [cat[k] for k in reversed(subkey)] + [cat["particle"]]
    order = np.lexsort(tuple(keys))
    return {c: v[order] for c, v in cat.items()}


def _line_rows(rng, particles, g):
    """Rows of the ``LINE_COLS`` layout for the given particles at step ``g``."""
    n = len(particles)
    return {"particle": np.asarray(particles, dtype=I64),
            "line": rng.integers(0, 3, n).astype(I32), "g": np.full(n, g, dtype=I64),
            "frac": rng.random(n), "ordinal": np.arange(n, dtype=I32)}


def _stride(total, n_parts, chunk_rows):
    """The rows between two entries of a part's coarse index."""
    return max(1, chunk_rows // (2 * n_parts), -(-total // store_mod.ROW_INDEX_MAX))


#: The merge of the parts listed in the JSON file ``argv[1]``, measured with
#: ``tracemalloc`` in a fresh interpreter after the first block of a merge of
#: one part has loaded the modules the merge uses; prints the peak and every
#: block's size and end keys.  It stops at the first block whose peak reaches
#: the limit.
_MEASURE_MERGE = """
import json, sys, tracemalloc
import numpy as np
from kelp.statistics.store import merge_sorted_parts
spec = json.load(open(sys.argv[1]))
parts = [tuple(p) for p in spec["parts"]]
columns = [(c, np.dtype(d)) for c, d in spec["columns"]]
warm = merge_sorted_parts(parts[:1], columns, "line", chunk_rows=10 ** 9)
next(warm)
warm.close()
del warm
key = ("particle", "line", "g", "ordinal")
out = {"sizes": [], "first": [], "last": [], "peak": 0}
tracemalloc.start()
for block in merge_sorted_parts(parts, columns, "line", chunk_rows=spec["chunk_rows"]):
    out["peak"] = tracemalloc.get_traced_memory()[1]
    out["sizes"].append(int(block["particle"].size))
    out["first"].append([int(block[c][0]) for c in key])
    out["last"].append([int(block[c][-1]) for c in key])
    del block
    if out["peak"] >= spec["limit"]:
        break
out["peak"] = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(json.dumps(out))
"""


def test_merge_under_a_memory_limit(tmp_path):
    # 12 parts of 50 000 rows, 20 000 particles interleaved over all parts:
    # an index of every particle value of every part (8 B per row, held
    # together, concatenated and sorted) alone takes about 14 MB.  Measured
    # in a fresh interpreter, so that what other tests allocated, freed or
    # interned is not part of the peak.
    import json
    rng = np.random.default_rng(3)
    n_parts, n_rows, n_particles, chunk = 12, 50_000, 20_000, 20_000
    parts_rows = [_line_rows(rng, rng.integers(0, n_particles, n_rows), k)
                  for k in range(n_parts)]
    parts, columns = _write_parts(tmp_path / "s.zarr", LINE_COLS, "line", parts_rows)
    del parts_rows
    limit = 10 * 2 ** 20
    spec = tmp_path / "merge.json"
    spec.write_text(json.dumps({"parts": parts, "columns": [[c, d.str] for c, d in columns],
                                "chunk_rows": chunk, "limit": limit}))
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    done = subprocess.run([sys.executable, "-c", _MEASURE_MERGE, str(spec)], env=env,
                          cwd=str(tmp_path), check=True, capture_output=True, text=True)
    got = json.loads(done.stdout.splitlines()[-1])
    peak = got["peak"]
    assert peak < limit, f"peak {peak / 2 ** 20:.1f} MiB in the first {len(got['sizes'])} blocks"
    bound = chunk + n_parts * _stride(n_parts * n_rows, n_parts, chunk)
    assert sum(got["sizes"]) == n_parts * n_rows and len(got["sizes"]) > 1
    assert all(0 < n <= bound for n in got["sizes"]), (max(got["sizes"]), bound)
    for last, first in zip(got["last"][:-1], got["first"][1:]):
        assert last < first                                  # the canonical order continues


def test_bounded_merge_equals_one_lexsort(tmp_path):
    # 30 parts of 4 000 rows, each part holding 10 of 60 particles; the
    # subkey is a list; equal keys are told apart by frac (the row's number)
    rng = np.random.default_rng(8)
    cols = {"particle": I64, "field": I16, "level": I16, "g": I64, "frac": F64, "ordinal": I32}
    subkey = ["field", "level"]
    parts_rows = []
    for k in range(30):
        own = rng.choice(60, size=10, replace=False)
        n = 4000
        parts_rows.append({"particle": rng.choice(own, n).astype(I64),
                           "field": rng.integers(0, 4, n).astype(I16),
                           "level": rng.integers(0, 5, n).astype(I16),
                           "g": rng.integers(0, 10, n).astype(I64),
                           "frac": k * n + np.arange(n, dtype=F64),
                           "ordinal": rng.integers(0, 2, n).astype(I32)})
    parts, columns = _write_parts(tmp_path / "s.zarr", cols, subkey, parts_rows)
    want = _one_lexsort(parts_rows, subkey)
    n_particles = np.unique(want["particle"]).size
    n_blocks = {}
    for chunk_rows in (1, 12_000, 10 ** 9):
        blocks = list(merge_sorted_parts(parts, columns, subkey, chunk_rows=chunk_rows))
        got = _concat(blocks)
        for c in cols:
            np.testing.assert_array_equal(got[c], want[c], err_msg=f"{c}, chunk_rows {chunk_rows}")
            assert got[c].dtype == cols[c]
        for a, b in zip(blocks[:-1], blocks[1:]):
            assert a["particle"][-1] < b["particle"][0]      # no particle split
        n_blocks[chunk_rows] = len(blocks)
    assert n_blocks[1] == n_particles                        # one range per particle
    assert 1 < n_blocks[12_000] < n_particles
    assert n_blocks[10 ** 9] == 1


def test_one_particle_larger_than_chunk_rows_is_not_split(tmp_path):
    rng = np.random.default_rng(4)
    parts_rows = [_line_rows(rng, np.concatenate([np.full(10, 5), rng.integers(0, 10, 6)]), k)
                  for k in range(3)]                         # particle 5: ten rows per part
    parts, columns = _write_parts(tmp_path / "s.zarr", LINE_COLS, "line", parts_rows)
    want = _one_lexsort(parts_rows, ["line"])
    rows5 = int((want["particle"] == 5).sum())
    for chunk_rows in (1, 4, 12):
        blocks = list(merge_sorted_parts(parts, columns, "line", chunk_rows=chunk_rows))
        assert len(blocks) > 1
        for p in np.unique(want["particle"]):
            holding = [b for b in blocks if (b["particle"] == p).any()]
            assert len(holding) == 1, (p, chunk_rows)
        (block5,) = [b for b in blocks if (b["particle"] == 5).any()]
        assert int((block5["particle"] == 5).sum()) == rows5 > chunk_rows
        got = _concat(blocks)
        for c in LINE_COLS:
            np.testing.assert_array_equal(got[c], want[c], err_msg=f"{c}, chunk_rows {chunk_rows}")


@pytest.mark.parametrize("index_max, chunk_rows", [(1000, 600), (None, 41)])
def test_ranges_stay_few_when_chunk_rows_is_small_against_the_parts(index_max, chunk_rows,
                                                                    tmp_path, monkeypatch):
    # 40 parts of 500 rows, 10 000 particles interleaved.  chunk_rows holds
    # fewer than two index entries per part: the stride is set by
    # ROW_INDEX_MAX (1000 entries for 20 000 rows: stride 20), or chunk_rows
    # is below 2 x 40 (stride 1).  A range still spans one index entry per
    # part, so the ranges, and the row offsets (8 B per part and range),
    # stay within the size of the index; a range holds at most
    # (per_range + 2 * n_parts) strides and the rows of its last particle.
    if index_max is not None:
        monkeypatch.setattr(store_mod, "ROW_INDEX_MAX", index_max)
    rng = np.random.default_rng(12)
    n_parts, n_rows = 40, 500
    parts_rows = [_line_rows(rng, rng.integers(0, 10_000, n_rows), k) for k in range(n_parts)]
    parts, columns = _write_parts(tmp_path / "s.zarr", LINE_COLS, "line", parts_rows)
    stride = _stride(n_parts * n_rows, n_parts, chunk_rows)
    assert chunk_rows // stride < 2 * n_parts
    entries = n_parts * (n_rows // stride + 1)               # the most index entries
    blocks = list(merge_sorted_parts(parts, columns, "line", chunk_rows=chunk_rows))
    offsets = 8 * n_parts * (len(blocks) + 1)                # every range has rows
    assert len(blocks) <= entries // n_parts + 1, \
        f"{len(blocks)} ranges, offsets {offsets} B, for an index of {entries} entries"
    want = _one_lexsort(parts_rows, ["line"])
    most = int(np.unique(want["particle"], return_counts=True)[1].max())
    assert max(b["particle"].size for b in blocks) <= 3 * n_parts * stride + most
    got = _concat(blocks)
    one = _concat(merge_sorted_parts(parts, columns, "line", chunk_rows=10 ** 9))
    for c in LINE_COLS:
        np.testing.assert_array_equal(got[c], one[c], err_msg=c)
        np.testing.assert_array_equal(got[c], want[c], err_msg=c)
        assert got[c].dtype == LINE_COLS[c]
    for a, b in zip(blocks[:-1], blocks[1:]):
        assert a["particle"][-1] < b["particle"][0]          # no particle split


@pytest.mark.parametrize("part_rows, chunk_rows", [([1], 3), ([1, 1], 7), ([2], 3),
                                                   ([1, 2, 3, 4, 5], 7), ([1], 1)])
def test_fewer_rows_than_a_range(part_rows, chunk_rows, tmp_path):
    rng = np.random.default_rng(sum(part_rows) + chunk_rows)
    parts_rows = [_line_rows(rng, rng.integers(0, 3, n), k) for k, n in enumerate(part_rows)]
    parts, columns = _write_parts(tmp_path / "s.zarr", LINE_COLS, "line", parts_rows)
    parts.append((str(tmp_path / "no_such_part"), 0, "a part without rows"))   # skipped
    got = _concat(merge_sorted_parts(parts, columns, "line", chunk_rows=chunk_rows))
    want = _one_lexsort(parts_rows, ["line"])
    for c in LINE_COLS:
        np.testing.assert_array_equal(got[c], want[c], err_msg=c)
    assert list(merge_sorted_parts(parts[-1:], columns, "line", chunk_rows=chunk_rows)) == []


def test_part_length_mismatch_is_refused(tmp_path):
    import json
    rng = np.random.default_rng(6)
    parts_rows = [_line_rows(rng, rng.integers(0, 4, 5), k) for k in range(2)]
    parts, columns = _write_parts(tmp_path / "s.zarr", LINE_COLS, "line", parts_rows)
    bad = parts[:1] + [(parts[1][0], 6, "the second part")]
    blocks = merge_sorted_parts(bad, columns, "line", chunk_rows=1)
    with pytest.raises(ValueError, match=r"^the second part holds 5 rows, its record entry "
                                         r"says 6$"):
        next(blocks)                                         # before any block
    # through the record of a generation
    path = tmp_path / "g.zarr"
    st = StatisticsStore.create(str(path), {})
    s = st.stream("x", LINE_COLS, "line")
    for rows in parts_rows:
        s.append(rows)
        s.flush()
    st.commit_generation(1, covered=(0, 1), **_EMPTY)
    rec = path / "gen_000001" / "record" / "zarr.json"
    doc = json.loads(rec.read_text())
    doc["attributes"]["rows"]["x"][1][1] = 4
    rec.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match=r"statistics store .*g\.zarr: part x/p00000002 holds "
                                         r"5 rows, its record entry says 4"):
        next(iter_canonical_rows(str(path), "x"))


class _CountingArray:
    def __init__(self, arr, key, reads):
        self._arr, self._key, self._reads = arr, key, reads

    def __getitem__(self, sel):
        self._reads[self._key] = self._reads.get(self._key, 0) + 1
        return self._arr[sel]


class _CountingGroup:
    def __init__(self, group, path, reads):
        self._group, self._path, self._reads = group, path, reads

    def __getitem__(self, name):
        return _CountingArray(self._group[name], (os.path.basename(self._path), name),
                              self._reads)


def test_parts_in_canonical_order_are_each_read_once(tmp_path, monkeypatch):
    # the shape of a merged store: parts of EVENT_FLUSH_ROWS rows in
    # canonical order (disjoint particle ranges), read in ranges of
    # 4 x EVENT_FLUSH_ROWS rows
    import zarr
    monkeypatch.setattr(store_mod, "EVENT_FLUSH_ROWS", 1000)
    rng = np.random.default_rng(9)
    path = tmp_path / "s.zarr"
    st = StatisticsStore.create(str(path), {})
    s = st.stream("x", LINE_COLS, "line")
    particles = np.repeat(np.arange(750, dtype=np.int64), 10)       # 7.5 parts
    s.append(_line_rows(rng, particles, 0))
    st.commit_generation(1, covered=(0, 0), **_EMPTY)
    entries = read_record(str(path), 1)["rows"]["x"]
    assert [e[1] for e in entries] == [1000] * 7 + [500]
    reads = {}
    real = zarr.open_group

    def counting(store=None, *args, **kw):
        return _CountingGroup(real(store, *args, **kw), str(store), reads)

    with monkeypatch.context() as m:
        m.setattr(zarr, "open_group", counting)
        got = _concat(iter_canonical_rows(str(path), "x", chunk_rows=4 * 1000))
    assert got["particle"].size == 7500
    np.testing.assert_array_equal(got["particle"], particles)
    names = [e[0] for e in entries]
    for name in names:
        assert reads[(name, "particle")] <= 3, name                # two passes and one range
        for c in LINE_COLS:
            if c != "particle":
                assert reads[(name, c)] == 1, (name, c)             # one range
    assert set(n for n, _c in reads) == set(names)


def test_concat_statistics_output_does_not_depend_on_chunk_rows(tmp_path, monkeypatch):
    from concat_statistics import main
    from tests._gen_statistics_golden import manifest_of
    monkeypatch.setattr(store_mod, "EVENT_FLUSH_ROWS", 5)
    a, _ = _hand_store(tmp_path, "a.zarr", _section(job=0), n_particles=4, n_steps=6)
    b, _ = _hand_store(tmp_path, "b.zarr", _section(job=1), n_particles=4, n_steps=6,
                       t_g0=6 * 3600.0)
    assert len(read_record(str(a), 1)["rows"]["r__holds"]) > 2      # rows in several parts
    seen = []
    real = store_mod.merge_sorted_parts

    def spy(*args, **kw):
        seen.append(kw["chunk_rows"])
        return real(*args, **kw)

    monkeypatch.setattr(store_mod, "merge_sorted_parts", spy)
    default = _merge([b, a], tmp_path / "d.zarr", "jobs")
    small = _merge([b, a], tmp_path / "s.zarr", "jobs", chunk_rows=7)
    assert seen == [4 * 5] * 2 + [7] * 2                     # default: 4 x EVENT_FLUSH_ROWS
    assert len(read_record(str(default), 1)["rows"]["r__holds"]) > 2
    want = manifest_of(default)
    assert manifest_of(small) == want
    tool = tmp_path / "t.zarr"
    assert main(["--kind", "jobs", str(tool), str(a), str(b), "--chunk-rows", "7"]) == 0
    assert seen[-1] == 7
    assert manifest_of(tool) == want
    for bad in (0, -3, True, 2.5):
        with pytest.raises(ValueError, match=r"chunk_rows .*; valid: a whole number >= 1"):
            _merge([b, a], tmp_path / "z.zarr", "jobs", chunk_rows=bad)
        assert not (tmp_path / "z.zarr").exists()


# ---------------------------------------------------------------------------
# Tables with other row dims and per-column step rules
# ---------------------------------------------------------------------------

class _PendingProbe(Statistic):
    """An end-of-store table of pending entries along the row dim
    ``pending``: ``particle`` (global index), ``key``, ``g`` (-1: none),
    sorted by ``(particle, key)``; ``g`` is rebased in a jobs merge where it
    is >= 0.  The rows of the next store built are :attr:`next_table`."""

    table_row_dim = "pending"
    table_sort_key = ("particle", "key")
    table_step_rules = {"g": "nonneg"}
    next_table = ((), (), ())

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"count": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("count", 1, 1)]

    def start(self, ctx, state_in):
        p, k, g = self.next_table
        self._table = {"particle": np.asarray(p, dtype=np.int64),
                       "key": np.asarray(k, dtype=np.int16), "g": np.asarray(g, dtype=np.int64)}
        self._n = np.zeros((), dtype=np.int64)

    def update(self, view):
        self._n += 1

    def commit(self):
        return {"count": DenseArray(self._n.copy(), ())}

    def write_open_state(self):
        return {c: StateArray(a.copy(), ("pending",)) for c, a in self._table.items()}


@pytest.fixture
def pending_probe():
    register_item("_pending_probe")(_PendingProbe)
    yield _PendingProbe
    ITEM_TYPES.pop("_pending_probe", None)
    _PendingProbe.next_table = ((), (), ())


def _probe_store(tmp, name, table, *, job=0, run_particles=None, **kw):
    """A store of the pending probe item whose table holds ``table`` =
    ``(particle, key, g)`` (see :func:`_hand_store` for ``kw``);
    ``run_particles``: the store is a shard of a run of that many particles
    (its ``expected_particles``)."""
    import zarr
    cfg = parse_statistics(dict(HAND, job=job, beyond_max="count"), Path("."))
    cfg = dataclasses.replace(cfg, items=(ItemSpec(name="probe", type="_pending_probe"),))
    _PendingProbe.next_table = table
    path, payload = _hand_store(tmp, name, cfg, **kw)
    if run_particles is not None:
        zarr.open_group(str(path), mode="r+").attrs["expected_particles"] = [0, run_particles]
    return path, payload


def _tables(path):
    return store_mod.read_generation(str(path))["tables"]


def test_pending_table_concats_over_shards(tmp_path, pending_probe):
    s0, _ = _probe_store(tmp_path, "s0.zarr", ([0, 2], [1, 0], [3, -1]), run_particles=9)
    s1, _ = _probe_store(tmp_path, "s1.zarr", ([], [], []), particle_offset=3, run_particles=9)
    s2, _ = _probe_store(tmp_path, "s2.zarr", ([6, 7, 7], [2, 0, 1], [-1, 2, 0]),
                         particle_offset=6, run_particles=9)
    tables = _tables(_merge([s2, s0, s1], tmp_path / "m.zarr", "shards"))
    t = tables["probe"]
    np.testing.assert_array_equal(t["particle"][0], [0, 2, 6, 7, 7])       # sorted: the uncut run's table
    assert t["particle"][1] == ("pending",)
    np.testing.assert_array_equal(t["key"][0], [1, 0, 2, 0, 1])
    np.testing.assert_array_equal(t["g"][0], [3, -1, -1, 2, 0])            # no rebase in shards
    assert [t[c][0].dtype for c in ("particle", "key", "g")] == [I64, I16, I64]
    assert sorted(t) == ["g", "key", "particle"]
    np.testing.assert_array_equal(tables["_set"]["particle"][0], np.arange(9))


def test_empty_pending_table_merges(tmp_path, pending_probe):
    from kelp.statistics.read import open_statistics
    none = ([], [], [])
    shards = [_probe_store(tmp_path, f"s{k}.zarr", none, particle_offset=3 * k,
                           run_particles=9)[0] for k in range(3)]
    t = _tables(_merge(shards, tmp_path / "s.zarr", "shards"))["probe"]
    assert {c: (a.shape, a.dtype, dims) for c, (a, dims) in t.items()} == {
        "particle": ((0,), I64, ("pending",)), "key": ((0,), I16, ("pending",)),
        "g": ((0,), I64, ("pending",))}
    a, _ = _probe_store(tmp_path, "a.zarr", none, job=0)
    b, _ = _probe_store(tmp_path, "b.zarr", none, job=1, t_g0=8 * 3600.0)
    merged = _merge([b, a], tmp_path / "j.zarr", "jobs")
    t = _tables(merged)["probe"]
    assert sorted(t) == ["g", "job", "key", "last_covered_step", "particle"]
    assert all(arr.shape == (0,) and dims == ("pending",) for arr, dims in t.values())
    ds = open_statistics(str(merged)).table("probe")
    assert ds["last_covered_step"].dims == ("pending",) and ds.sizes["pending"] == 0


def test_legs_take_the_last_pending_table(tmp_path, pending_probe):
    a, payload = _probe_store(tmp_path, "a.zarr", ([0, 1], [0, 0], [2, -1]), planned_steps=8)
    b, _ = _probe_store(tmp_path, "b.zarr", ([1, 2, 2], [0, 0, 1], [5, -1, 7]), planned_steps=8,
                        start_step=4, restart=payload)
    assert read_record(str(b), 1)["covered_steps"] == [4, 7]
    merged = _merge([b, a], tmp_path / "m.zarr", "legs")
    t = _tables(merged)["probe"]
    np.testing.assert_array_equal(t["particle"][0], [1, 2, 2])
    np.testing.assert_array_equal(t["key"][0], [0, 0, 1])
    np.testing.assert_array_equal(t["g"][0], [5, -1, 7])
    assert t["g"][1] == ("pending",) and sorted(t) == ["g", "key", "particle"]


def test_jobs_merge_rebases_nonneg_only_and_adds_job_columns(tmp_path, pending_probe):
    a, _ = _probe_store(tmp_path, "a.zarr", ([0, 2], [0, 1], [3, -1]), job=0)
    b, _ = _probe_store(tmp_path, "b.zarr", ([0, 2], [0, 1], [3, -1]), job=1, t_g0=8 * 3600.0)
    tables = _tables(_merge([b, a], tmp_path / "m.zarr", "jobs"))
    t = tables["probe"]
    np.testing.assert_array_equal(t["g"][0], [3, -1, 11, -1])              # job 1: 3 + 8, the -1 kept
    np.testing.assert_array_equal(t["job"][0], [0, 0, 1, 1])
    assert t["job"][1] == ("pending",)
    np.testing.assert_array_equal(t["last_covered_step"][0], [3, 3, 11, 11])
    assert t["last_covered_step"][1] == ("pending",)
    np.testing.assert_array_equal(t["particle"][0], [0, 2, 0, 2])          # job keys: (job, particle)
    np.testing.assert_array_equal(t["key"][0], [0, 1, 0, 1])
    s = tables["_set"]                                                     # the set's table: by particle
    assert s["job"][0].tolist() == [0] * 3 + [1] * 3 and s["job"][1] == ("particle",)
    assert s["last_covered_step"][0].tolist() == [3] * 3 + [11] * 3


def test_table_attaches_last_covered_step_along_the_row_dim(tmp_path, pending_probe):
    from kelp.statistics.read import open_statistics
    store, _ = _probe_store(tmp_path, "a.zarr", ([1, 2], [0, 0], [0, -1]), run_particles=6)
    res = open_statistics(str(store))
    ds = res.table("probe")
    assert ds["last_covered_step"].dims == ("pending",) and ds.sizes["pending"] == 2
    assert ds["last_covered_step"].values.tolist() == [3, 3]
    s = res.table("_set")
    assert s["last_covered_step"].dims == ("particle",) and s.sizes["particle"] == 3
    empty, _ = _probe_store(tmp_path, "e.zarr", ([], [], []))
    ds = open_statistics(str(empty)).table("probe")
    assert ds["last_covered_step"].dims == ("pending",) and ds.sizes["pending"] == 0
    # a table group whose item type is not registered: refused, never a default
    other, _ = _probe_store(tmp_path, "o.zarr", ([], [], []), particle_offset=3,
                            run_particles=6)
    ITEM_TYPES.pop("_pending_probe")
    with pytest.raises(ValueError, match=r"statistics store .*a\.zarr: the table group 'probe' "
                                         r"belongs to no known item type"):
        res.table("probe")
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"statistics merge: the table group 'probe' belongs to "
                                         r"no known item type"):
        _merge([store, other], out, "shards")
    assert not out.exists()


def test_crossings_summary_keeps_the_count_rule(tmp_path):
    # a crossings summary (dims particle, line) through a jobs merge: first_g
    # and last_g rebased where the count is > 0; a missing entry keeps its 0
    section = {"headroom": {"particles": 100, "steps": 100},
               "items": [{"name": "x", "type": "crossings", "by": ["line"],
                          "per_particle": True,
                          "lines": {"inline": [{"name": "m", "coords": [[5.0, 3.0],
                                                                        [5.0, 7.0]]}]}}]}
    lon = np.array([[4.9, 4.0, 4.9], [4.9, 4.0, 5.1], [4.9, 4.0, 5.1], [5.1, 4.0, 5.1],
                    [5.1, 4.0, 4.9]])                   # crossings: p0 at step 2, p2 at 0 and 3
    a, _ = _hand_store(tmp_path, "a.zarr", parse_statistics(dict(section, job=0), tmp_path),
                       lon=lon)
    b, _ = _hand_store(tmp_path, "b.zarr", parse_statistics(dict(section, job=1), tmp_path),
                       lon=lon, t_g0=8 * 3600.0)
    own = _tables(a)["x"]
    assert own["count"][0][:, 0].tolist() == [1, 0, 2]
    assert (own["first_g"][0][:, 0].tolist(), own["last_g"][0][:, 0].tolist()) == (
        [2, 0, 0], [2, 0, 3])
    t = _tables(_merge([b, a], tmp_path / "m.zarr", "jobs"))["x"]
    assert t["count"][0][:, 0].tolist() == [1, 0, 2] * 2
    assert t["first_g"][0][:, 0].tolist() == [2, 0, 0, 10, 0, 8]
    assert t["last_g"][0][:, 0].tolist() == [2, 0, 3, 10, 0, 11]
    assert t["first_g"][1] == ("particle", "line")
    assert t["job"][0].tolist() == [0] * 3 + [1] * 3 and t["job"][1] == ("particle",)
    assert t["last_covered_step"][0].tolist() == [3] * 3 + [11] * 3
    assert t["last_covered_step"][1] == ("particle",)


class _TableProbe(Statistic):
    """An end-of-store table along ``particle`` given by hand: the arrays of
    :attr:`next_table` (column -> (values, dims)) in the next store built;
    ``None``: the item writes no table (``{}``).  The step rules are the
    class attribute ``table_step_rules`` the test sets."""

    next_table = None

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"n": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("n", 1, 1)]

    def start(self, ctx, state_in):
        t = type(self).next_table
        self._table = (None if t is None else
                       {c: (np.asarray(a, dtype=np.int64), tuple(d)) for c, (a, d) in t.items()})
        self._n = np.zeros((), dtype=np.int64)

    def update(self, view):
        self._n += 1

    def commit(self):
        return {"n": DenseArray(self._n.copy(), ())}

    def write_open_state(self):
        if self._table is None:
            return {}
        return {c: StateArray(a.copy(), d) for c, (a, d) in self._table.items()}


@pytest.fixture
def table_probe(monkeypatch):
    register_item("_table_probe")(_TableProbe)
    monkeypatch.setattr(_TableProbe, "table_step_rules", None)
    yield _TableProbe
    ITEM_TYPES.pop("_table_probe", None)
    _TableProbe.next_table = None


def _table_store(tmp, name, table, *, job=0, run_particles=None, **kw):
    """A store of the table probe whose table is ``table`` (see
    :class:`_TableProbe`; ``kw`` and ``run_particles`` as for
    :func:`_probe_store`)."""
    import zarr
    cfg = parse_statistics(dict(HAND, job=job, beyond_max="count"), Path("."))
    cfg = dataclasses.replace(cfg, items=(ItemSpec(name="probe", type="_table_probe"),))
    _TableProbe.next_table = table
    path, payload = _hand_store(tmp, name, cfg, **kw)
    if run_particles is not None:
        zarr.open_group(str(path), mode="r+").attrs["expected_particles"] = [0, run_particles]
    return path


P1 = ("particle",)
PL = ("particle", "line")


def test_a_table_that_some_inputs_lack_is_refused(tmp_path, table_probe):
    # one shard's item wrote its table, the other's wrote none ({}): refused in
    # either order, naming the input without it; nothing is written
    has = _table_store(tmp_path, "s0.zarr", {"first_g": ([2, -1, 0], P1)}, run_particles=6)
    lacks = _table_store(tmp_path, "s1.zarr", None, particle_offset=3, run_particles=6)
    assert "probe" in _tables(has) and "probe" not in _tables(lacks)
    for order in ([has, lacks], [lacks, has]):
        out = tmp_path / "m.zarr"
        with pytest.raises(ValueError, match=r"^statistics merge \(--kind shards\): generation 1 "
                                             r"of .*s1\.zarr has no table 'probe', which other "
                                             r"inputs have"):
            _merge(order, out, "shards")
        assert not out.exists()
    a = _table_store(tmp_path, "a.zarr", {"first_g": ([2, -1, 0], P1)}, job=0)
    b = _table_store(tmp_path, "b.zarr", None, job=1, t_g0=8 * 3600.0)
    with pytest.raises(ValueError, match=r"^statistics merge \(--kind jobs\): generation 1 of "
                                         r".*b\.zarr has no table 'probe'"):
        _merge([b, a], tmp_path / "j.zarr", "jobs")
    assert not (tmp_path / "j.zarr").exists()


@pytest.mark.parametrize("t_g0", [0.0, 8 * 3600.0])
def test_count_rule_needs_a_count_array_of_the_column_shape(t_g0, tmp_path, table_probe,
                                                            monkeypatch):
    # job 1 starts with job 0 (no rebase) or 8 steps later: refused either way
    monkeypatch.setattr(_TableProbe, "table_step_rules", {"seen_g": "count"})
    no_count = {"seen_g": ([3, -1, 0], P1)}
    a = _table_store(tmp_path, "a.zarr", no_count, job=0)
    b = _table_store(tmp_path, "b.zarr", no_count, job=1, t_g0=t_g0)
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"^statistics merge: the step column 'seen_g' of the "
                                         r"table 'probe' is rebased where the table's count is "
                                         r"> 0, but the table has no count array$"):
        _merge([b, a], out, "jobs")
    assert not out.exists()
    other_shape = {"count": ([[1, 0], [0, 0], [2, 1]], PL), "seen_g": ([3, -1, 0], P1)}
    a = _table_store(tmp_path, "c.zarr", other_shape, job=0)
    b = _table_store(tmp_path, "d.zarr", other_shape, job=1, t_g0=t_g0)
    with pytest.raises(ValueError, match=r"^statistics merge: the step column 'seen_g' of the "
                                         r"table 'probe' has the shape \(3,\), the table's count "
                                         r"\(3, 2\); the rule count needs the same shape$"):
        _merge([b, a], out, "jobs")
    assert not out.exists()


def test_an_unknown_step_rule_is_refused(tmp_path, table_probe, monkeypatch):
    monkeypatch.setattr(_TableProbe, "table_step_rules", {"seen_g": "later"})
    with pytest.raises(ValueError, match=r"^x: the step column 'seen_g' of the table 'probe' "
                                         r"has the rule 'later'; valid: count, nonneg$"):
        table_step_rules(_TableProbe, "probe", context="x")
    a = _table_store(tmp_path, "a.zarr", {"seen_g": ([3, -1, 0], P1)}, job=0)
    b = _table_store(tmp_path, "b.zarr", {"seen_g": ([3, -1, 0], P1)}, job=1, t_g0=8 * 3600.0)
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"^statistics merge: the step column 'seen_g' of the "
                                         r"table 'probe' has the rule 'later'"):
        _merge([b, a], out, "jobs")
    assert not out.exists()


def test_one_table_with_count_nonneg_and_unruled_step_columns(tmp_path, table_probe,
                                                             monkeypatch):
    # first_g (particle, line): + 8 in job 1 where count > 0; seen_g
    # (particle,): + 8 where >= 0; tag_g has no rule and stays
    monkeypatch.setattr(_TableProbe, "table_step_rules", {"first_g": "count", "seen_g": "nonneg"})
    a = _table_store(tmp_path, "a.zarr", {
        "count": ([[1, 0], [0, 0], [2, 1]], PL), "first_g": ([[2, 0], [0, 0], [0, 3]], PL),
        "seen_g": ([3, -1, 0], P1), "tag_g": ([1, 2, 3], P1)}, job=0)
    b = _table_store(tmp_path, "b.zarr", {
        "count": ([[0, 1], [1, 1], [0, 0]], PL), "first_g": ([[0, 1], [3, 2], [0, 0]], PL),
        "seen_g": ([-1, 0, 2], P1), "tag_g": ([4, 5, 6], P1)}, job=1, t_g0=8 * 3600.0)
    t = _tables(_merge([b, a], tmp_path / "m.zarr", "jobs"))["probe"]
    want = {"count": ([[1, 0], [0, 0], [2, 1], [0, 1], [1, 1], [0, 0]], PL),
            "first_g": ([[2, 0], [0, 0], [0, 3], [0, 9], [11, 10], [0, 0]], PL),
            "seen_g": ([3, -1, 0, -1, 8, 10], P1), "tag_g": ([1, 2, 3, 4, 5, 6], P1),
            "job": ([0, 0, 0, 1, 1, 1], P1), "last_covered_step": ([3, 3, 3, 11, 11, 11], P1)}
    assert sorted(t) == sorted(want)
    for c, (values, dims) in want.items():
        assert t[c][0].tolist() == values and tuple(t[c][1]) == dims, c
        assert t[c][0].dtype == I64, c


def _add_set_columns(path, columns):
    """Write extra ``particle``-dim arrays into ``gen_000001/tables/_set`` of
    a hand-built store and update its generation record checksum."""
    import zarr
    gen_dir = store_mod._gen_name(1)
    root = zarr.open_group(str(path), mode="r+")
    grp = root[gen_dir]["tables"]["_set"]
    for name, arr in columns.items():
        a = np.asarray(arr, dtype=np.int64)
        z = grp.create_array(name, shape=a.shape, dtype=a.dtype, chunks=a.shape,
                             dimension_names=("particle",))
        z[...] = a
    # Recompute tables_sha256 in the generation record so read_generation(verify=True) passes
    raw = store_mod.read_generation(str(path), 1, verify=False)
    rec = dict(raw["record"])
    rec["tables_sha256"] = store_mod._sha256_arrays(
        [(item, name, a) for item, arrays in raw["tables"].items()
         for name, (a, _dims) in arrays.items()])
    store_mod.StatisticsStore(str(path), str(root.attrs["store_uuid"]), root)._write_record(1, rec)


def test_set_table_step_columns_are_rebased_where_nonnegative(tmp_path):
    # two hand-built job stores with _set columns end_n [3, -1] / [-1, 5] and
    # release_n [0, 2] / [0, 0], rebase 8:
    a, _ = _hand_store(tmp_path, "a.zarr", _section(job=0, item=False, beyond_max="count"),
                       n_particles=2)
    b, _ = _hand_store(tmp_path, "b.zarr", _section(job=1, item=False, beyond_max="count"),
                       n_particles=2, t_g0=8 * 3600.0)
    _add_set_columns(a, {"end_n": [3, -1], "release_n": [0, 2]})
    _add_set_columns(b, {"end_n": [-1, 5], "release_n": [0, 0]})
    t = _tables(_merge([b, a], tmp_path / "m.zarr", "jobs"))["_set"]
    np.testing.assert_array_equal(t["end_n"][0], [3, -1, -1, 13])
    np.testing.assert_array_equal(t["release_n"][0], [0, 2, 8, 8])
    assert t["end_n"][0].dtype == I64 and t["release_n"][0].dtype == I64
    assert t["job"][0].tolist() == [0, 0, 1, 1]
    assert t["last_covered_step"][0].tolist() == [3, 3, 11, 11]


class _DynamicRuleProbe(_TableProbe):
    """A probe item with no static ``table_step_rules`` or ``step_columns``:
    only ``table_step_rule`` declares that every ``*_n`` column uses ``nonneg``."""

    table_step_rules = None
    step_columns = ()

    @classmethod
    def table_step_rule(cls, column: str):
        return "nonneg" if column.endswith("_n") else None


def test_table_step_rule_classmethod_is_what_the_merge_asks(tmp_path):
    from kelp.statistics.items import Crossings
    from kelp.statistics.regions import Regions

    # Existing classes keep their declared rules through table_step_rule
    for col in ("open_entry_n", "first_entry_n", "first_exit_n", "last_entry_n", "last_exit_n"):
        assert Regions.table_step_rule(col) == "nonneg"
    assert Regions.table_step_rule("open_region") is None
    assert Crossings.table_step_rule("first_g") == "count"
    assert Crossings.table_step_rule("last_g") == "count"
    assert Crossings.table_step_rule("count") is None

    register_item("_dynamic_rule_probe")(_DynamicRuleProbe)
    try:
        def _dyn_store(name, table, *, job=0, t_g0=0.0):
            cfg = parse_statistics(dict(HAND, job=job, beyond_max="count"), Path("."))
            cfg = dataclasses.replace(
                cfg, items=(ItemSpec(name="probe", type="_dynamic_rule_probe"),))
            _DynamicRuleProbe.next_table = table
            path, _ = _hand_store(tmp_path, name, cfg, t_g0=t_g0)
            return path

        a = _dyn_store("a.zarr", {"min_n": ([2, -1, 0], P1), "val": ([10, 20, 30], P1)}, job=0)
        b = _dyn_store("b.zarr", {"min_n": ([-1, 4, 1], P1), "val": ([40, 50, 60], P1)},
                       job=1, t_g0=8 * 3600.0)
        t = _tables(_merge([b, a], tmp_path / "m.zarr", "jobs"))["probe"]
        np.testing.assert_array_equal(t["min_n"][0], [2, -1, 0, -1, 12, 9])
        np.testing.assert_array_equal(t["val"][0], [10, 20, 30, 40, 50, 60])
    finally:
        ITEM_TYPES.pop("_dynamic_rule_probe", None)
        _DynamicRuleProbe.next_table = None

