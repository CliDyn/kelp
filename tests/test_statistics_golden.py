"""The golden statistics stores: a section of the five original item types
gives the same stores, byte for byte, whatever else the statistics gain.

``tests/_gen_statistics_golden.py`` builds three stores of one 3-D run (the
uncut run, two legs merged with ``--kind legs``, two shards merged with
``--kind shards``) and describes each at the level of its content: every
group's attributes and every array's dtype, shape, dims, attributes and
SHA-256, the generation record included.  The format-1 description must equal
``tests/data/statistics_golden/manifest.json``; the printed "Statistics:"
block of the run must equal ``summary.txt``; the shared-fields tag of a run
without statistics variables must equal the pinned value.  A second golden
manifest (``manifest_sampled.json``) freezes a format-2 configuration with
sampled scalars, fields, references, groups, ``sums``, ``field_events``,
``regions`` and ``age_moments``.  A third (``manifest_tables.json``) freezes a
format-2 section of the items with per-particle state, hash classes, the end
record and groups: ``crossings`` and ``horizon_crossings`` by ``class`` (and
``group``), ``counts`` by ``class``, ``snapshots`` with ``per_particle``,
``budget`` and ``along_path``.  A fourth (``manifest_events.json``) freezes a
``field_events`` + ``sums`` section of 2500 particles over 40 steps with
``time.max_age_days`` (expiry closures), a three-entry field with one label
layer per entry, three holds with the row log and two logged properties:
``field_events`` takes its fast path in the steps without a release and its
general path in the release steps.

Bits are reproducible only in the environment that wrote them
(``tests/_bitwise.env_fingerprint``): elsewhere the arrays' SHA-256 and the
record's checksums are not compared, everything else is.
"""
from __future__ import annotations

import copy
import json

import pytest

from tests import _gen_statistics_golden as gen
from tests._bitwise import env_fingerprint

DATA = gen.DATA
#: The record keys that hold checksums of the arrays.
_CHECKSUMS = ("snapshot_sha256", "tables_sha256")


def _golden() -> dict:
    return json.loads((DATA / "manifest.json").read_text())


def _same_env(want: dict) -> bool:
    return json.loads(json.dumps(env_fingerprint())) == want.get("env")


def _without_bits(entry: dict) -> dict:
    """An entry without what only the generating environment reproduces."""
    out = copy.deepcopy(entry)
    out.pop("sha256", None)
    attrs = out.get("attrs")
    if isinstance(attrs, dict):
        for key in _CHECKSUMS:
            attrs.pop(key, None)
    return out


def test_format1_store_is_the_golden_store(tmp_path):
    got = gen.build(tmp_path)
    want = _golden()
    assert sorted(got) == sorted(want)          # run, legs, shards, shared_fields_tag, env
    bitwise = _same_env(want)
    for store in ("run", "legs", "shards"):
        assert sorted(got[store]) == sorted(want[store]), store     # the same groups and arrays
        for path in want[store]:
            g, w = got[store][path], want[store][path]
            if bitwise:
                assert g == w, f"{store}: {path}"
            else:
                assert _without_bits(g) == _without_bits(w), f"{store}: {path}"
    if not bitwise:
        pytest.skip("array checksums not compared: this environment differs from the golden "
                    "one (tests/_bitwise.env_fingerprint); groups, layout and attributes matched")


def test_format1_summary_is_the_golden_summary(tmp_path):
    # the "Statistics:" block of the run, the store path replaced by <store>
    assert gen.summary(tmp_path) == (DATA / "summary.txt").read_text()


def test_shared_fields_tag_without_statistics_variables_is_pinned(monkeypatch):
    # a fixed configuration, the engine version and the run generation pinned
    assert gen.pinned_tag(monkeypatch) == _golden()["shared_fields_tag"]


def test_store_format_is_1():
    want = _golden()
    for store in ("run", "legs", "shards"):
        assert want[store]["/"]["attrs"]["kelp_statistics_format"] == 1, store


def _golden_sampled() -> dict:
    return json.loads((DATA / "manifest_sampled.json").read_text())


@pytest.mark.chain
def test_sampled_store_is_the_golden_store(tmp_path):
    got = gen.build_sampled(tmp_path)
    want = _golden_sampled()
    assert sorted(got) == sorted(want)          # run, legs, shards, env
    bitwise = _same_env(want)
    for store in ("run", "legs", "shards"):
        assert sorted(got[store]) == sorted(want[store]), store
        for path in want[store]:
            g, w = got[store][path], want[store][path]
            if bitwise:
                assert g == w, f"{store}: {path}"
            else:
                assert _without_bits(g) == _without_bits(w), f"{store}: {path}"
    if not bitwise:
        pytest.skip("array checksums not compared: this environment differs from the golden "
                    "one (tests/_bitwise.env_fingerprint); groups, layout and attributes matched")


def test_sampled_store_format_is_2():
    want = _golden_sampled()
    for store in ("run", "legs", "shards"):
        assert want[store]["/"]["attrs"]["kelp_statistics_format"] == 2, store


def _golden_tables() -> dict:
    return json.loads((DATA / "manifest_tables.json").read_text())


def test_table_store_is_the_golden_store(tmp_path):
    got = gen.build_tables(tmp_path)
    want = _golden_tables()
    assert sorted(got) == sorted(want)          # run, legs, shards, env
    bitwise = _same_env(want)
    for store in ("run", "legs", "shards"):
        assert sorted(got[store]) == sorted(want[store]), store
        for path in want[store]:
            g, w = got[store][path], want[store][path]
            if bitwise:
                assert g == w, f"{store}: {path}"
            else:
                assert _without_bits(g) == _without_bits(w), f"{store}: {path}"
    if not bitwise:
        pytest.skip("array checksums not compared: this environment differs from the golden "
                    "one (tests/_bitwise.env_fingerprint); groups, layout and attributes matched")


def test_table_store_format_is_2():
    want = _golden_tables()
    for store in ("run", "legs", "shards"):
        assert want[store]["/"]["attrs"]["kelp_statistics_format"] == 2, store


def _golden_events() -> dict:
    return json.loads((DATA / "manifest_events.json").read_text())


def test_events_store_is_the_golden_store(tmp_path, monkeypatch):
    # The case reaches both code paths of field_events: the fast path's
    # all-entry scan in steps without a release, and the general path's
    # changed-band kernel in a release step on more than 2048 particles.
    from kelp.statistics import field_events as fe_mod

    calls = {"fast": 0, "general_release": 0}
    scan, changed = fe_mod._fe_scan_all_entries_count, fe_mod._changed_mask_kernel

    def counting_scan(*args):
        calls["fast"] += 1
        return scan(*args)

    def counting_changed(*args):
        if args[3].any():                       # is_release
            calls["general_release"] += 1
        return changed(*args)

    monkeypatch.setattr(fe_mod, "_fe_scan_all_entries_count", counting_scan)
    monkeypatch.setattr(fe_mod, "_changed_mask_kernel", counting_changed)
    got = gen.build_events(tmp_path)
    if fe_mod.HAS_NUMBA:
        assert calls["fast"] > 0 and calls["general_release"] > 0, calls
    want = _golden_events()
    assert sorted(got) == sorted(want)          # run, legs, shards, env
    bitwise = _same_env(want)
    for store in ("run", "legs", "shards"):
        assert sorted(got[store]) == sorted(want[store]), store
        for path in want[store]:
            g, w = got[store][path], want[store][path]
            if bitwise:
                assert g == w, f"{store}: {path}"
            else:
                assert _without_bits(g) == _without_bits(w), f"{store}: {path}"
    if not bitwise:
        pytest.skip("array checksums not compared: this environment differs from the golden "
                    "one (tests/_bitwise.env_fingerprint); groups, layout and attributes matched")


def test_events_store_format_is_2():
    want = _golden_events()
    for store in ("run", "legs", "shards"):
        assert want[store]["/"]["attrs"]["kelp_statistics_format"] == 2, store
