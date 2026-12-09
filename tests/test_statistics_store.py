"""In-run statistics: the store — layout, row parts, generations, the commit order.

The runs use ``tests/_stats_synth.case_2d`` (a constant ``u = 0.3`` m/s east,
hourly Euler steps: a particle at latitude ``lat`` moves ``3600 * 0.3 /
(cos(lat) * 111120)`` degrees per step), so the crossings of meridian lines
are known in advance.  The tests of the parts, the record, the retirement and
the canonical order drive :class:`~kelp.statistics.store.StatisticsStore`
directly with hand-made rows and arrays.
"""
from __future__ import annotations

import dataclasses
import json
import os
import uuid
from pathlib import Path

import numpy as np
import pytest

import kelp
import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import make_state
from kelp.statistics import store as store_mod
from kelp.statistics.base import (Accumulator, DenseArray, StateArray, Statistic,
                                  register_item)
from kelp.statistics.config import ItemSpec, parse_statistics
from kelp.statistics.store import (StatisticsStore, complete_generations, iter_canonical_rows,
                                   read_generation, read_record)
from tests import _stats_synth as synth

#: Columns of the hand-made row streams.
COLS = {"particle": np.dtype(np.int64), "line": np.dtype(np.int32), "g": np.dtype(np.int64),
        "frac": np.dtype(np.float64), "ordinal": np.dtype(np.int32)}


class _Kill(Exception):
    """A simulated kill of the process."""


def _euler(**kw):
    return NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, **kw)


def _state(lon, lat, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64), None)
    return st.replace(**kw) if kw else st


def _delta(lat, dt=3600.0, u=0.3):
    """Degrees of longitude a particle at ``lat`` moves in one step."""
    return dt * u / (np.cos(np.deg2rad(lat)) * 111120.0)


def _meridian(name, lon, lat0=3.0, lat1=7.0):
    return {"name": name, "coords": [[lon, lat0], [lon, lat1]]}


def _grid():
    return {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}}


def _layout_section(**sec_kw):
    """A ``counts`` item by cell and 3-hour window, a logged ``crossings`` item."""
    return {"grids": _grid(), "windows": {"w": {"every_days": 0.125}},
            "items": [{"name": "c", "type": "counts", "by": ["cell", "window"], "grid": "g",
                       "window": "w"},
                      {"name": "sec", "type": "crossings", "by": ["line"],
                       "lines": {"inline": [_meridian("m", 5.0)]}, "log": True,
                       "per_particle": True, **sec_kw}]}


def _stats(case, tmp_path, section, *, n_particles, planned_steps, numerics, store="s.zarr",
           **kw):
    return synth.stats_for(section, case, tmp_path, n_particles=n_particles,
                           planned_steps=planned_steps, numerics=numerics,
                           output_path=str(Path(tmp_path) / store), **kw)


def _layout_run(tmp_path, *, n_steps=6, numerics=None, store="s.zarr", **run_kw):
    """6 steps, 3 particles; two of them cross the meridian at 5 E."""
    case = synth.case_2d(n_time=10)
    numerics = numerics or _euler()
    init = _state([4.995, 4.991, 4.0], [5.0, 4.5, 6.0])
    stats = _stats(case, tmp_path, _layout_section(), n_particles=3, planned_steps=n_steps,
                   numerics=numerics, store=store)
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats, **run_kw)
    return stats, str(Path(tmp_path) / store)


def _gen_kwargs(values=(1, 2, 3)):
    """Dense, coordinates, attributes, tables and coverage of a tiny generation."""
    return dict(dense={"c": {"count": DenseArray(np.asarray(values, dtype=np.int64),
                                                 ("window",)),
                             "outside": DenseArray(np.zeros((), dtype=np.int64), ())}},
                coords={"c": {"window": np.arange(len(values), dtype=np.int64),
                              "window_start": np.arange(len(values), dtype=np.float64)}},
                coord_dims={"c": {"window": "window", "window_start": "window"}},
                item_attrs={"c": {"measure": "particle-steps", "last_counted_g": None}},
                tables={"_set": {"particle": StateArray(np.arange(4, dtype=np.int64),
                                                     ("particle",))}},
                coverage={"c": {"g_first": 0, "g_last": 3, "every_steps": 1, "phase": 0,
                                "last_counted_g": None, "rebase": 0}})


def _rows(particle, line, g, ordinal):
    n = len(particle)
    return {"particle": np.asarray(particle, dtype=np.int64),
            "line": np.asarray(line, dtype=np.int32), "g": np.asarray(g, dtype=np.int64),
            "frac": np.linspace(0.1, 0.9, n), "ordinal": np.asarray(ordinal, dtype=np.int32)}


def _concat(blocks):
    blocks = list(blocks)
    keys = blocks[0].keys() if blocks else COLS.keys()
    return {k: np.concatenate([b[k] for b in blocks]) if blocks else np.zeros(0)
            for k in keys}


def _canonical(rows):
    order = np.lexsort((rows["ordinal"], rows["g"], rows["line"], rows["particle"]))
    return {k: v[order] for k, v in rows.items()}


def _files(root):
    out = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, root)] = Path(p).read_bytes()
    return out


# ---------------------------------------------------------------------------
# Layout and root attributes
# ---------------------------------------------------------------------------

def test_layout_and_root_attrs(tmp_path):
    import xarray as xr
    import zarr

    stats, path = _layout_run(tmp_path)
    attrs = dict(zarr.open_group(path, mode="r").attrs)
    assert attrs["kelp_statistics_format"] == 1
    assert uuid.UUID(attrs["store_uuid"]).version == 4
    assert attrs["store_uuid"] == stats.store.uuid
    assert attrs["statistics_config"] == stats.cfg.text
    assert json.loads(attrs["input_provenance"]) == {
        k: dict(v) for k, v in stats.inputs.provenance.items()}
    assert attrs["t_g0"] == 0.0 and attrs["t_g0_hex"] == float.hex(0.0)
    assert attrs["dt"] == 3600.0 and attrs["direction"] == 1
    assert "time_units" not in attrs and "time_calendar" not in attrs   # no calendar axis
    assert (attrs["job"], attrs["realization"], attrs["particle_offset"],
            attrs["n_particles"]) == (0, 0, 0, 3)
    assert attrs["particle_range"] == [0, 3]
    assert attrs["leg_first_step"] == 0 and attrs["planned_steps"] == 6
    assert attrs["headroom_scope"] == [3, 6]
    assert attrs["kelp_version"] == kelp.__version__
    for later in ("resumed_from",):
        assert later not in attrs
    assert complete_generations(path) == [1]
    assert sorted(os.listdir(path)) == ["gen_000001", "rows", "zarr.json"]
    assert sorted(os.listdir(os.path.join(path, "gen_000001"))) == ["dense", "record", "tables",
                                                                     "zarr.json"]

    ds = xr.open_zarr(path, group="gen_000001/dense/c", consolidated=False)
    count = ds["count"]
    assert count.dims == ("cell", "window")
    assert {"cell_lon", "cell_lat", "window", "window_start", "window_end"} <= set(count.coords)
    assert ds["window"].values.tolist() == [0, 1, 2]           # step ends at 1 ... 6 h
    assert int(count.sum()) == 3 * 6                           # every particle alive
    assert count.dtype == np.int64

    rec = read_record(path, 1)
    assert rec["kelp_statistics_generation"] == 1
    assert rec["covered_steps"] == [0, 5]
    assert rec["streams"]["sec"]["subkey"] == "line"
    assert sum(e[1] for e in rec["rows"]["sec"]) == 2
    assert rec["coverage"]["c"] == {"g_first": 0, "g_last": 5, "every_steps": 1, "phase": 0,
                                    "last_counted_g": None, "rebase": 0}
    gen = read_generation(path)
    assert sorted(gen["tables"]) == ["_set", "sec"]
    assert gen["tables"]["_set"]["particle"][0].tolist() == [0, 1, 2]
    assert gen["tables"]["sec"]["count"][1] == ("particle", "line")
    assert gen["coords"]["sec"]["line"][0].tolist() == ["m"]
    assert gen["item_attrs"]["c"]["measure"] == "particle-steps"
    assert gen["item_attrs"]["c"]["window_definition"] == {
        "name": "w", "kind": "fixed", "origin": 0.0, "every_days": 0.125}


def test_commit_order(tmp_path, monkeypatch):
    seen = []
    path = str(Path(tmp_path) / "s.zarr")
    monkeypatch.setattr(store_mod, "_fault",
                        lambda point: seen.append((point, complete_generations(path))))
    _layout_run(tmp_path)
    # the kill points in this order, and the record (the commit marker) written
    # last: generation 1 is complete only at the last kill point
    assert seen == [("rows", []), ("snapshot", []), ("tables", []), ("record", [1])]


def test_record_is_written_last(tmp_path, monkeypatch):
    def fault(point):
        if point == "tables":
            raise _Kill(point)
    monkeypatch.setattr(store_mod, "_fault", fault)
    with pytest.raises(_Kill):
        _layout_run(tmp_path)
    path = Path(tmp_path) / "s.zarr"
    assert (path / "gen_000001" / "dense" / "c" / "count" / "zarr.json").is_file()
    assert (path / "gen_000001" / "dense" / "c" / "count" / "c").is_dir()
    assert not (path / "gen_000001" / "record" / "zarr.json").exists()
    assert complete_generations(str(path)) == []


# ---------------------------------------------------------------------------
# Row parts, records, retirement, checksums
# ---------------------------------------------------------------------------

def test_parts_are_immutable_and_listed(tmp_path):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {"note": "test"})
    s = st.stream("ev", COLS, "line")
    a = _rows([3, 1, 2, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0])
    b = _rows([0, 2, 3, 1, 3], [1, 0, 0, 1, 1], [2, 2, 3, 3, 3], [0, 0, 0, 0, 1])
    s.append(a)
    rec1 = st.commit_generation(1, covered=(0, 1), **_gen_kwargs())
    first = _files(os.path.join(path, "rows", "ev", "p00000001"))
    assert first and rec1["rows"]["ev"] == [["p00000001", 5, 0, 1]]
    s.append(b)
    rec2 = st.commit_generation(2, covered=(0, 3), **_gen_kwargs())
    assert rec2["rows"]["ev"] == [["p00000001", 5, 0, 1], ["p00000002", 5, 2, 3]]
    assert read_record(path, 2)["rows"] == rec2["rows"]
    assert _files(os.path.join(path, "rows", "ev", "p00000001")) == first
    got = _concat(iter_canonical_rows(path, "ev", 2))
    want = _canonical(_concat([a, b]))
    for k in COLS:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)


def test_uncommitted_rows_are_ignored(tmp_path):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {})
    s = st.stream("ev", COLS, "line")
    a = _rows([2, 0, 1], [0, 0, 0], [0, 0, 1], [0, 0, 0])
    s.append(a)
    st.commit_generation(1, covered=(0, 1), **_gen_kwargs())
    s.append(_rows([0, 1], [0, 0], [2, 2], [0, 0]))
    s.flush()                                          # a part no record lists
    assert os.path.isdir(os.path.join(path, "rows", "ev", "p00000002"))
    got = _concat(iter_canonical_rows(path, "ev"))
    want = _canonical(a)
    assert got["particle"].tolist() == want["particle"].tolist() == [0, 1, 2]
    assert got["g"].tolist() == want["g"].tolist()


def test_retire_removes_the_record_first(tmp_path, monkeypatch):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {})
    st.commit_generation(1, covered=(0, 1), **_gen_kwargs())
    st.commit_generation(2, covered=(0, 3), **_gen_kwargs((4, 5, 6)))
    assert complete_generations(path) == [1, 2]
    real = os.remove
    calls = []

    def remove(p, *a, **kw):
        calls.append(str(p))
        if len(calls) == 2:
            raise _Kill("killed while the tree is removed")
        return real(p, *a, **kw)
    monkeypatch.setattr(os, "remove", remove)
    with pytest.raises(_Kill):
        st.retire_generation(1)
    monkeypatch.undo()
    assert calls[0] == os.path.join(path, "gen_000001", "record", "zarr.json")
    assert os.path.isdir(os.path.join(path, "gen_000001"))     # the tree is half removed
    assert complete_generations(path) == [2]
    assert read_generation(path)["record"]["kelp_statistics_generation"] == 2


def test_snapshot_checksum(tmp_path):
    import zarr

    def committed(name):
        path = str(tmp_path / name)
        st = StatisticsStore.create(path, {})
        kw = _gen_kwargs()
        kw["dense"]["c"]["count"] = DenseArray(np.arange(1, 2001, dtype=np.int64) * 7919,
                                               ("window",))
        kw["coords"]["c"] = {"window": np.arange(2000, dtype=np.int64)}
        kw["coord_dims"]["c"] = {"window": "window"}
        st.commit_generation(1, covered=(0, 3), **kw)
        assert read_generation(path, verify=True)["dense"]["c"]["count"][0][-1] == 2000 * 7919
        return path

    # a value changed in a chunk that still decodes: only the checksum sees it
    path = committed("a.zarr")
    zarr.open_array(os.path.join(path, "gen_000001", "dense", "c", "count"), mode="r+")[5] += 1
    with pytest.raises(ValueError, match="generation 1: the dense snapshot differs"):
        read_generation(path, verify=True)
    assert read_generation(path, verify=False)["dense"]["c"]["count"][0][5] == 6 * 7919 + 1
    # one byte of the stored chunk changed
    path = committed("b.zarr")
    chunk_dir = Path(path) / "gen_000001" / "dense" / "c" / "count" / "c"
    chunk = next(p for p in chunk_dir.rglob("*") if p.is_file())
    data = bytearray(chunk.read_bytes())
    data[len(data) // 2] ^= 0x5A
    chunk.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="generation 1"):
        read_generation(path, verify=True)
    # a value of a table changed: only the tables checksum sees it
    path = committed("c.zarr")
    zarr.open_array(os.path.join(path, "gen_000001", "tables", "_set", "particle"),
                    mode="r+")[0] += 10
    with pytest.raises(ValueError, match="generation 1: the tables differ"):
        read_generation(path, verify=True)
    assert read_generation(path, verify=False)["tables"]["_set"]["particle"][0][0] == 10


def test_read_generation_keeps_only_the_selected_tables(tmp_path):
    """``keep_table`` returns only the table arrays it selects, while every
    table array is still read and hashed: an intact generation verifies, a
    changed value in an array that is not kept is refused."""
    import zarr

    def committed(name):
        path = str(tmp_path / name)
        st = StatisticsStore.create(path, {})
        kw = _gen_kwargs()
        kw["tables"] = {
            "_set": {"particle": StateArray(np.arange(4, dtype=np.int64), ("particle",)),
                     "release_step": StateArray(np.array([0, 2], dtype=np.int64),
                                                ("cohort",))},
            "at_age": {"lon": StateArray(np.linspace(1.0, 2.0, 12).reshape(4, 3),
                                         ("particle", "snapshot_age"))}}
        st.commit_generation(1, covered=(0, 3), **kw)
        return path

    def keep(item, _name, dims):
        return item == "_set" and tuple(dims) == ("cohort",)

    path = committed("a.zarr")
    full = read_generation(path, verify=True)
    got = read_generation(path, verify=True, keep_table=keep)
    assert sorted(full["tables"]) == ["_set", "at_age"]
    assert list(got["tables"]) == ["_set"] and list(got["tables"]["_set"]) == ["release_step"]
    np.testing.assert_array_equal(got["tables"]["_set"]["release_step"][0], [0, 2])
    assert got["tables"]["_set"]["release_step"][1] == ("cohort",)
    for item, arrays in full["dense"].items():
        for name, (a, dims) in arrays.items():
            np.testing.assert_array_equal(got["dense"][item][name][0], a)
    # a value of a table that is not kept changed: still refused
    zarr.open_array(os.path.join(path, "gen_000001", "tables", "at_age", "lon"),
                    mode="r+")[0, 0] += 1.0
    with pytest.raises(ValueError, match="generation 1: the tables differ"):
        read_generation(path, verify=True, keep_table=keep)
    assert list(read_generation(path, verify=False, keep_table=keep)["tables"]) == ["_set"]


def test_non_native_byte_order_is_stored_native(tmp_path):
    """Numeric arrays in the other byte order are converted once, before the
    checksums and the write: the verified read passes and the checksums equal
    those of the same values in native order."""
    other = ">" if np.little_endian else "<"

    def committed(name, order):
        path = str(tmp_path / name)
        kw = _gen_kwargs()
        kw["dense"]["c"]["count"] = DenseArray(np.array([1, -2, 2**62], dtype=order + "i8"),
                                               ("window",))
        kw["coords"]["c"]["window_start"] = np.array([1.5, 2.5, -0.0], dtype=order + "f8")
        kw["tables"]["_set"]["particle"] = StateArray(np.array([1, 2, 3, 4], dtype=order + "i8"),
                                                      ("particle",))
        rec = StatisticsStore.create(path, {}).commit_generation(1, covered=(0, 3), **kw)
        return path, rec

    path, rec = committed("other.zarr", other)
    gen = read_generation(path, verify=True)
    _, rec_native = committed("native.zarr", "=")
    assert rec["snapshot_sha256"] == rec_native["snapshot_sha256"]
    assert rec["tables_sha256"] == rec_native["tables_sha256"]
    count = gen["dense"]["c"]["count"][0]
    start = gen["coords"]["c"]["window_start"][0]
    particle = gen["tables"]["_set"]["particle"][0]
    assert count.dtype == np.dtype(np.int64) and count.tolist() == [1, -2, 2**62]
    assert start.dtype == np.dtype(np.float64) and start.tobytes() == \
        np.array([1.5, 2.5, -0.0]).tobytes()
    assert particle.dtype == np.dtype(np.int64) and particle.tolist() == [1, 2, 3, 4]


def test_canonical_rows(tmp_path):
    path = str(tmp_path / "s.zarr")
    st = StatisticsStore.create(path, {})
    s = st.stream("ev", COLS, "line")
    rng = np.random.default_rng(11)
    parts = []
    for g0 in (0, 2, 4):                               # three parts, interleaved particles
        rows = []
        for g in (g0, g0 + 1):
            for p in rng.permutation(9)[:6]:
                for line in rng.permutation(3)[:2]:
                    rows.append((p, line, g, 0))
                    if rng.random() < 0.3:
                        rows.append((p, line, g, 1))
        arr = np.array(rows)
        part = _rows(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
        parts.append(part)
        s.append(part)
        s.flush()
    rec = st.commit_generation(1, covered=(0, 5), **_gen_kwargs())
    assert len(rec["rows"]["ev"]) == 3
    want = _canonical(_concat(parts))
    for chunk_rows in (store_mod.EVENT_FLUSH_ROWS, 7):
        blocks = list(iter_canonical_rows(path, "ev", chunk_rows=chunk_rows))
        if chunk_rows == 7:
            assert len(blocks) > 3
        got = _concat(blocks)
        for k in COLS:
            np.testing.assert_array_equal(got[k], want[k], err_msg=f"{k}, chunk_rows {chunk_rows}")
            assert got[k].dtype == COLS[k]


def test_parts_cover_increasing_step_ranges(tmp_path, monkeypatch):
    import zarr

    monkeypatch.setattr(store_mod, "EVENT_FLUSH_ROWS", 10)
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    lats = [3.6, 4.2, 4.8, 5.4, 6.0, 6.6]
    init = _state([4.0] * 6, lats)
    lines = [_meridian(f"l{k}", 4.005 + 0.01 * k) for k in range(6)]
    section = {"items": [{"name": "sec", "type": "crossings", "by": ["line"],
                          "lines": {"inline": lines}, "log": True}]}
    stats = _stats(case, tmp_path, section, n_particles=6, planned_steps=6, numerics=numerics)
    synth.run(case, init, numerics, n_steps=6, stats=stats)
    path = str(tmp_path / "s.zarr")
    entries = read_record(path, 1)["rows"]["sec"]
    assert sum(e[1] for e in entries) == 36
    assert len(entries) >= 4 and all(e[1] <= 10 for e in entries)
    spans = [(e[2], e[3]) for e in entries]
    assert spans == sorted(spans)
    for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
        assert a0 <= a1 and a1 <= b0, spans                   # shared step at most
    for name, nrows, _g0, _g1 in entries:
        grp = zarr.open_group(os.path.join(path, "rows", "sec", name), mode="r")
        cols = {c: np.asarray(grp[c][...]) for c in ("particle", "line", "g", "ordinal")}
        assert cols["particle"].size == nrows
        order = np.lexsort((cols["ordinal"], cols["g"], cols["line"], cols["particle"]))
        assert order.tolist() == list(range(nrows)), name


def test_set_table_holds_the_cohort_table(tmp_path):
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    init = _state([4.0, 4.5, 5.0], [5.0, 5.0, 5.0],
                  release_step=np.array([0, 0, 2], dtype=np.int32))
    section = {"cohorts": {"by": ["release_time"]},
               "items": [{"name": "c", "type": "counts", "by": []}]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=4, numerics=numerics)
    synth.run(case, init, numerics, n_steps=4, stats=stats)
    t = read_generation(str(tmp_path / "s.zarr"))["tables"]
    assert sorted(t) == ["_set"]
    s = t["_set"]
    assert sorted(s) == ["cohort", "particle", "release_step", "release_time"]
    assert s["particle"][0].tolist() == [0, 1, 2] and s["particle"][1] == ("particle",)
    assert s["cohort"][0].dtype == np.int32 and s["cohort"][0].tolist() == [0, 0, 1]
    assert s["cohort"][1] == ("particle",)
    assert s["release_step"][0].tolist() == [0, 2] and s["release_step"][1] == ("cohort",)
    assert s["release_time"][0].tolist() == [0.0, 7200.0]
    assert s["release_time"][1] == ("cohort",)


def test_window_axis_is_trimmed_to_the_coverage(tmp_path):
    numerics = _euler()
    # daily windows for 72 planned steps from midnight; the forcing ends after 12 steps
    case = synth.case_2d(n_time=12, calendar="noleap")
    init = _state([4.0, 4.5], [5.0, 5.5])
    section = {"windows": {"day": {"every": "1D"}},
               "items": [{"name": "c", "type": "counts", "by": ["window"], "window": "day"},
                         {"name": "c24", "type": "counts", "by": ["window"], "window": "day",
                          "every_steps": 24}]}
    stats = _stats(case, tmp_path / "a", section, n_particles=2, planned_steps=72,
                   numerics=numerics)
    synth.run(case, init, numerics, n_steps=72, stats=stats)
    assert stats.plan.windows["day"].keys.size >= 3           # the leg asked for 3+ days
    g = read_generation(str(tmp_path / "a" / "s.zarr"))
    assert g["record"]["covered_steps"] == [0, 11]
    assert g["coords"]["c"]["window"][0].tolist() == [20010131]
    assert g["coords"]["c"]["window_start"][0].tolist() == [0.0]
    assert g["dense"]["c"]["count"][0].tolist() == [2 * 12]
    assert g["dense"]["c24"]["count"][0].shape == (0,)       # no sampled step end
    assert g["coords"]["c24"]["window"][0].shape == (0,)

    # a leg that starts at 23:00 with one crossing at frac = 0.5 of its first step
    case = synth.case_2d(n_time=30, calendar="noleap")
    start = 23 * 3600.0
    init = _state([4.5], [5.0])
    line_lon = 4.5 + 0.5 * _delta(5.0)
    section = {"windows": {"day": {"every": "1D"}},
               "items": [{"name": "sec", "type": "crossings", "by": ["window"], "window": "day",
                          "lines": {"inline": [_meridian("m", line_lon)]}, "log": True},
                         {"name": "c", "type": "counts", "by": ["window"], "window": "day"}]}
    stats = _stats(case, tmp_path / "b", section, n_particles=1, planned_steps=3,
                   numerics=numerics)
    synth.run(case, init, numerics, n_steps=3, stats=stats, sim_time_start=start)
    path = str(tmp_path / "b" / "s.zarr")
    g = read_generation(path)
    assert g["root_attrs"]["t_g0"] == start
    rows = _concat(iter_canonical_rows(path, "sec"))
    assert rows["g"].tolist() == [0] and abs(rows["frac"][0] - 0.5) < 1e-6   # at 23:30
    assert g["coords"]["sec"]["window"][0].tolist() == [20010131, 20010201]
    assert g["dense"]["sec"]["count"][0].tolist() == [1, 0]
    assert g["coords"]["c"]["window"][0].tolist() == [20010201]   # step ends 0, 1, 2 h


def test_create_replaces_an_existing_store(tmp_path):
    path = str(tmp_path / "s.zarr")
    old = StatisticsStore.create(path, {})
    for n in (1, 2, 3):
        old.commit_generation(n, covered=(0, n), **_gen_kwargs())
    assert complete_generations(path) == [1, 2, 3]
    stats, _ = _layout_run(tmp_path)
    assert complete_generations(path) == [1]
    assert not os.path.exists(os.path.join(path, "gen_000002"))
    assert read_generation(path)["root_attrs"]["store_uuid"] not in (old.uuid, None)
    assert read_generation(path)["root_attrs"]["store_uuid"] == stats.store.uuid


@pytest.mark.parametrize("with_writer", [False, True])
def test_final_generation_without_checkpointing(with_writer, tmp_path):
    path = tmp_path / "t.nc" if with_writer else None
    _stats_set, store = _layout_run(tmp_path, n_steps=5, path=path, checkpoint_freq=0)
    assert complete_generations(store) == [1]
    assert read_record(store, 1)["covered_steps"] == [0, 4]


def test_empty_leg_commits(tmp_path):
    case = synth.case_2d(n_time=4)
    numerics = _euler()
    init = _state([4.995, 4.0], [5.0, 5.0])
    stats = _stats(case, tmp_path, _layout_section(), n_particles=2, planned_steps=4,
                   numerics=numerics)
    # the run starts after the last record: the forcing is exhausted before step 0
    synth.run(case, init, numerics, n_steps=4, stats=stats, sim_time_start=4 * 3600.0)
    path = str(tmp_path / "s.zarr")
    assert complete_generations(path) == [1]
    g = read_generation(path)
    s = stats.plan.start_step
    assert g["record"]["covered_steps"] == [s, s - 1]
    assert g["record"]["rows"] == {"sec": []}
    assert g["dense"]["c"]["count"][0].shape[1] == 0           # no window covered
    assert g["dense"]["sec"]["count"][0].tolist() == [0]
    assert int(g["dense"]["c"]["outside"][0]) == 0
    assert g["tables"]["_set"]["particle"][0].tolist() == [0, 1]
    assert list(iter_canonical_rows(path, "sec")) == []


def test_store_independent_of_output_freq(tmp_path):
    gens = []
    for freq in (1, 24):
        _stats_set, path = _layout_run(tmp_path, numerics=_euler(output_freq=freq),
                                       store=f"s{freq}.zarr", path=tmp_path / f"t{freq}.nc")
        gens.append(read_generation(path))
    a, b = gens
    assert a["root_attrs"]["store_uuid"] != b["root_attrs"]["store_uuid"]
    for g in gens:
        g["root_attrs"].pop("store_uuid")
    assert a["record"] == b["record"]
    assert a["root_attrs"] == b["root_attrs"]
    assert a["item_attrs"] == b["item_attrs"]
    for key in ("dense", "coords", "tables"):
        assert a[key].keys() == b[key].keys()
        for item in a[key]:
            assert a[key][item].keys() == b[key][item].keys()
            for name, (arr, dims) in a[key][item].items():
                other, odims = b[key][item][name]
                assert dims == odims and arr.dtype == other.dtype
                np.testing.assert_array_equal(arr, other, err_msg=f"{key}/{item}/{name}")
    rows = [_concat(iter_canonical_rows(str(tmp_path / f"s{f}.zarr"), "sec")) for f in (1, 24)]
    for k in rows[0]:
        np.testing.assert_array_equal(rows[0][k], rows[1][k])


@register_item("test_store_raiser")
class _Raiser(Statistic):
    """Counts its calls and raises at global step 3."""

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"calls": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("calls", 1, 1)]

    def start(self, ctx, state_in):
        self._n = np.zeros((), dtype=np.int64)

    def update(self, view):
        if view.g == 3:
            raise _Kill("probe item raised at g = 3")
        self._n += 1

    def commit(self):
        return {"calls": DenseArray(self._n.copy(), ())}


def test_killed_run_has_no_final_generation(tmp_path):
    case = synth.case_2d(n_time=10)
    numerics = _euler()
    parsed = parse_statistics({"items": [{"name": "r", "type": "failures", "by": []}]},
                              tmp_path)
    cfg = dataclasses.replace(parsed, items=(ItemSpec(name="r", type="test_store_raiser"),))
    stats = _stats(case, tmp_path, cfg, n_particles=2, planned_steps=6, numerics=numerics)
    with pytest.raises(_Kill):
        synth.run(case, _state([4.0, 4.5], [5.0, 5.0]), numerics, n_steps=6, stats=stats)
    path = str(tmp_path / "s.zarr")
    assert os.path.isdir(path)                                 # created at begin
    assert complete_generations(path) == []
