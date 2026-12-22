"""The coded columns of the statistics tables say what their codes mean.

``flag_values`` / ``flag_meanings`` of ``_set`` (``end_status``, ``end_reason``), of the
positions of a ``snapshots`` item (``state``), of ``regions`` (``first_cause``) and
``pair_separation`` (``cause``): on the arrays of the store after a run and a merge, on the
variables of ``StatisticsResult.table``, and on the reader's side only for a store that was
written without them.  The numbers stay as they are.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import zarr

from kelp.core.particles import ParticleStatus as S, StatusReason, failure_reason_to_string
from kelp.statistics import open_statistics
from kelp.statistics.flags import table_flags
from kelp.statistics.merge import concat_statistics
from tests import _shelf_case as shelf

REASONS = [failure_reason_to_string(int(r)) for r in StatusReason]
ITEMS = [{"name": "after", "type": "snapshots", "by": ["cell"], "grid": "g",
          "ages_days": [0.125], "per_particle": True},
         {"name": "ends", "type": "failures", "by": ["cell"], "grid": "g"}]
GRIDS = {"g": {"lonlat": {"lon": [0.0, 2.0, 0.5], "lat": [60.0, 60.4, 0.4]}}}


def _run(folder, ocean, seeds, offset=0):
    cfg = shelf.config(
        ocean, folder, seeds, n_steps=4,
        modules={"buoyancy": {"w_sink": {"source": "constant", "value": 0.005},
                              "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}},
        data={"particle_offset": offset}, time={"max_age_days": 1.0},
        statistics={"output_path": "s.zarr", "end_record": True,
                    "headroom": {"particles": 4, "steps": 4}, "grids": GRIDS, "items": ITEMS})
    assert shelf.kelp("run", cfg).code == 0
    return folder / "s.zarr"


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """A run of four particles (two settle), the same as two shards, and the merge."""
    tmp = tmp_path_factory.mktemp("flags")
    ocean = shelf.build(tmp / "ocean")
    seeds = [[0.5, 60.2, 380.0], [0.5, 60.2, 0.0], [50.0, 60.2, 0.0], [0.6, 60.2, 390.0]]
    whole = _run(tmp / "whole", ocean, seeds)
    parts = [_run(tmp / "a", ocean, seeds[:2]), _run(tmp / "b", ocean, seeds[2:], offset=2)]
    concat_statistics([str(p) for p in parts], str(tmp / "merged.zarr"), kind="shards", expected_particles=4)
    return {"run": whole, "merge": tmp / "merged.zarr"}


def _array(store, item, name):
    root = zarr.open_group(str(store), mode="r")
    gen = sorted(k for k in root.group_keys() if k.startswith("gen_"))[-1]
    return root[gen]["tables"][item][name]


@pytest.mark.parametrize("which", ["run", "merge"])
def test_store_and_reader_carry_the_flags(stores, which):
    want = {("_set", "end_status"): ["none", "beached", "outside", "expired", "settled"],
            ("_set", "end_reason"): REASONS,
            ("after", "state"): ["not_reached", "alive", "beached", "outside", "expired",
                                 "settled"]}
    res = open_statistics(str(stores[which]))
    for (item, column), names in want.items():
        stored = _array(stores[which], item, column)
        assert stored.attrs["flag_values"] == list(range(len(names)))
        assert stored.attrs["flag_meanings"].split() == names
        read = res.table(item)[column]
        assert read.attrs["flag_meanings"].split() == names
        assert read.attrs["flag_values"].dtype == read.dtype == np.int8
        np.testing.assert_array_equal(read.values, stored[...])
    assert not _array(stores[which], "_set", "end_n").attrs
    codes = dict(zip(want["_set", "end_status"], range(9)))
    end = res.table("_set")["end_status"].values
    assert end.tolist() == [codes["settled"], 0, codes["outside"], codes["settled"]]
    assert codes["settled"] != int(S.SETTLED)       # not the codes of the trajectory file
    reason = res.items["ends"]["reason"]
    assert reason.attrs["flag_meanings"].split() == [REASONS[c] for c in reason.values]


def _forget(store, folder):
    """A copy of the store as it was written before the flags existed."""
    old = folder / "old.zarr"
    shutil.copytree(store, old)
    for meta in old.glob("gen_*/tables/*/*/zarr.json"):
        doc = json.loads(meta.read_text())
        doc["attributes"] = {}
        meta.write_text(json.dumps(doc))
    return old


def test_a_store_written_before_gets_what_it_records(stores, tmp_path):
    old = _forget(stores["run"], tmp_path)
    assert not _array(old, "_set", "end_status").attrs
    res = open_statistics(str(old))
    names = res.table("_set")["end_status"].attrs["flag_meanings"].split()
    assert names == res.attrs["end_status_codes"]
    # and nothing where the store does not say which code is which
    root = old / "zarr.json"
    doc = json.loads(root.read_text())
    del doc["attributes"]["end_status_codes"]
    root.write_text(json.dumps(doc))
    assert open_statistics(str(old)).table("_set")["end_status"].attrs == {}


def test_fixed_codes_follow_the_items():
    from kelp.statistics import pair_separation, regions
    for kind, column, names, none in (
            ("regions", "first_cause", regions.CAUSES_EXPIRY, "none"),
            ("pair_separation", "cause", pair_separation.CLOSE_CAUSES_EXPIRY, "open")):
        got = table_flags("x", column, kind, root_attrs={}, item_attrs={})
        assert got["flag_values"] == list(range(-1, len(names)))
        assert got["flag_meanings"].split() == [none, *names]
    assert table_flags("x", "count", "crossings", root_attrs={}, item_attrs={}) == {}
