"""A statistics store continued by the jobs of one run (``continue_store``).

A resumed job built with ``build_statistics_set(..., continue_store=True,
restart=load_restart(path)["statistics"])`` reopens the store its restart
names (``StatisticsStore.reopen``: the named generation G is kept, every other
generation and every row part G does not list is removed), and each of its
commits folds G with the job's own counts by the exact rule of a ``legs``
merge (``merge.fold_legs``).  G stays on disk for the whole job
(``retire_previous`` never removes it) and goes with ``retire_base`` after
the job's last restart.  The continued store equals the store of the uncut
run: content, record coverage, item and root attributes.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests import _gen_statistics_golden as golden
from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests.test_statistics_format2_chain import assert_content_equal

#: Steps of the run, the cut steps (a job starts there) and the checkpoint
#: frequency (two commits per job).
N_STEPS = 12
CUTS = (4, 8)
FREQ = 2
#: Counts by cell, depth, month window and cohort; counts by a window of
#: three steps (windows across both cuts); failures; positions at three ages
#: with the per-particle table; crossings with rows; the end record.
SECTION = {
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {"fine": {"lonlat": {"lon": [4.0, 6.0, 0.1], "lat": [4.0, 6.0, 0.1]}},
              "lab": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
    "depth_bins": {"layers": [0.0, 10.0, 25.0, 50.0, 100.0]},
    "windows": {"month": {"every": "1M"},
                "q": {"every_days": 0.0625, "origin": "2001-01-31T00:00"}},
    "cohorts": {"by": ["release_time"]},
    "end_record": True,
    "items": [
        {"name": "presence", "type": "counts", "grid": "fine", "depth_bins": "layers",
         "window": "month", "by": ["cell", "depth", "window", "cohort"]},
        {"name": "slices", "type": "counts", "grid": "lab", "window": "q",
         "by": ["cell", "window"]},
        {"name": "lost", "type": "failures", "grid": "lab", "by": ["cell"]},
        {"name": "at_age", "type": "snapshots", "grid": "lab", "by": ["cell"],
         "ages_days": [0.0625, 0.125, 0.1875], "per_particle": True},
        {"name": "sections", "type": "crossings", "by": ["line", "direction"],
         "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "m491", "coords": [[4.91, 4.75], [4.91, 5.25]]},
                              {"name": "m497", "coords": [[4.97, 5.25], [4.97, 4.75]]}]}},
    ],
}


class _Killed(Exception):
    """A simulated kill of the process at a commit point."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set(case, numerics, tmp, store, *, start=0, restart=None, cont=False, section=None,
         max_memory_gb=None):
    from kelp.core.config import AppConfig, MeshConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    stats = parse_statistics(copy.deepcopy(SECTION if section is None else section), Path(tmp))
    if max_memory_gb is not None:
        stats = dataclasses.replace(stats, max_memory_gb=float(max_memory_gb))
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    statistics=stats)
    kw = {"continue_store": True} if cont else {}
    return build_statistics_set(cfg, case.mesh, case.ds, n_particles=10, particle_offset=0,
                                planned_steps=N_STEPS, start_step_i=start,
                                output_path=str(store), restart=restart, **kw)


def _job(case, init, numerics, tmp, store, restart, *, start, stop, cont=True):
    """One job: steps ``[start, stop)``; a resumed job (``start > 0``) starts
    from ``restart``, with a continued set when ``cont``.  The base generation
    is retired after the job's last restart.  Returns the set."""
    from kelp.writers import load_restart
    dt = float(numerics.dt)
    state, R, wet = init, None, None
    if start > 0:
        r = load_restart(str(restart))
        assert r["step_i"] == start - 1
        state, R, wet = r["state"], r["statistics"], r["wet_streak"]
    s = _set(case, numerics, tmp, store, start=start, restart=R, cont=cont and start > 0)
    synth.run(case, state, numerics, n_steps=stop - start, start_step_i=start,
              sim_time_start=start * dt if start else None, wet_streak=wet,
              checkpoint_freq=FREQ, restart_path=str(restart), stats=s)
    s.retire_base()
    return s


def _uncut(case, init, numerics, tmp):
    store = tmp / "uncut.zarr"
    s = _set(case, numerics, tmp, store)
    synth.run(case, init, numerics, n_steps=N_STEPS, checkpoint_freq=FREQ,
              restart_path=str(tmp / "uncut_r.nc"), stats=s)
    return store


def _gen_dirs(store):
    return sorted(p for p in os.listdir(store) if p.startswith("gen_"))


def _latest(store):
    from kelp.statistics.store import read_generation
    return read_generation(str(store))


def _root(store):
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)


def _parts_on_disk(store):
    rows = Path(store) / "rows"
    return {sid.name: sorted(p.name for p in sid.iterdir() if p.is_dir())
            for sid in rows.iterdir() if sid.is_dir()}


def _tree(store):
    """Every file below ``store`` with its bytes (a refusal leaves it unchanged)."""
    out = {}
    for dirpath, _d, files in os.walk(store):
        for f in files:
            p = os.path.join(dirpath, f)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, store)] = fh.read()
    return out


def _assert_equal_stores(cont, uncut, label):
    assert_content_equal(cont, uncut, label=label)
    a, b = _latest(cont), _latest(uncut)
    assert a["record"]["covered_steps"] == b["record"]["covered_steps"], label
    assert a["record"]["coverage"] == b["record"]["coverage"], label
    assert a["item_attrs"] == b["item_attrs"], label
    ra, rb = _root(cont), _root(uncut)
    ra.pop("store_uuid"), rb.pop("store_uuid")
    assert ra == rb, label


def _kill_at(monkeypatch, point, nth):
    from kelp.statistics import store as sstore
    seen = {}

    def fault(p):
        seen[p] = seen.get(p, 0) + 1
        if p == point and seen[p] == nth:
            raise _Killed(p)
    monkeypatch.setattr(sstore, "_fault", fault)


# ---------------------------------------------------------------------------
# The continued store equals the uncut store
# ---------------------------------------------------------------------------

def test_continued_equals_uncut(tmp_path):
    """Cut at steps 3 and 7 of 12 (both inside the month window and inside
    windows of ``q``), two commits per job.  Mutants that fail it: the fold
    skipped (counts of the last job only: the dense content differs); the
    base retired by ``retire_previous`` (the second commit of a job cannot
    read generation G); the coverage built from the job's first step (the
    record coverage differs)."""
    case, init, numerics = golden._case()
    uncut = _uncut(case, init, numerics, tmp_path)
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    bounds = (0,) + CUTS + (N_STEPS,)
    for a, b in zip(bounds, bounds[1:]):
        _job(case, init, numerics, tmp_path, cont, restart, start=a, stop=b)
        assert len(_gen_dirs(cont)) == 1
    windows = _latest(uncut)["coords"]["slices"]["window"][0]
    assert windows.size == 5                     # step ends 0.5 h to 6 h in windows of 1.5 h
    assert _latest(uncut)["dense"]["lost"]["count"][0].sum() > 0
    assert sum(e[1] for e in _latest(uncut)["record"]["rows"]["sections"]) > 0
    _assert_equal_stores(cont, uncut, "cut at 3 and 7")
    assert _gen_dirs(cont) == _gen_dirs(uncut)   # generation 6 in both


def test_continued_pairs_and_holds(tmp_path, monkeypatch):
    """``pair_separation`` with open intervals across the cut, and
    ``field_events`` with pending holds across the cut: the chain of jobs of
    the leg driver, every chunk a continued set on ONE store, equals the
    uncut run.  Mutant: the fold skipped (the second chunk's counts only)."""
    import kelp.statistics as kstats
    from tests import test_statistics_format2_chain as f2
    from tests import test_statistics_pair_chain as pc

    orig = kstats.build_statistics_set

    def continued(store):
        def build(cfg, mesh, ds, *, output_path, restart=None, **kw):
            return orig(cfg, mesh, ds, output_path=str(store), restart=restart,
                        continue_store=restart is not None, **kw)
        return build

    for name, mod in (("pairs", pc), ("holds", f2)):
        base = tmp_path / name
        cfg = mod._load(mod._make_case(base / "case"))
        whole = mod._run_cfg(mod._variant(cfg, base / "whole.nc"))
        store = base / "cont_stats.zarr"
        monkeypatch.setattr(kstats, "build_statistics_set", continued(store))
        out = chain.run_legs(cfg, base / "work", every=mod.LEG_CUT)
        monkeypatch.undo()
        assert len(out["jobs"]) == 1 and {str(store)} == set(out["stores"])
        assert_content_equal(store, whole, label=name)
        assert _latest(store)["record"]["covered_steps"] == [0, mod.N_STEPS - 1]
        if name == "holds":
            want = _latest(whole)["item_attrs"]["fronts"]
            got = _latest(store)["item_attrs"]["fronts"]
            for key in ("pending_now", "pending_capacity_records"):
                assert got[key] == want[key], key


_KILLS = {
    # point: (nth call in the second job, the generation the restart names after it)
    "rows": (2, 3), "snapshot": (2, 3), "tables": (2, 3), "record": (2, 3),
    "restart": (2, 3), "retire": (1, 4),
}


@pytest.mark.parametrize("point", sorted(_KILLS))
def test_reopen_after_kill_points(point, tmp_path, monkeypatch):
    """The second job (steps 4 to 11, commits at 5, 7, 9, 11 as generations
    3, 4, 5, 6) is killed at ``point`` of generation 4 (``retire``: when
    generation 3 is removed after 4).  ``reopen`` with the generation the
    restart names keeps that generation alone and the row parts it lists; the
    run continued from there equals the uncut store.  Mutant: ``reopen``
    without the removals (a later generation stays: the commit of its number
    refuses, or more than one generation remains)."""
    from kelp.statistics.store import StatisticsStore, complete_generations, read_record
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    uncut = _uncut(case, init, numerics, tmp_path)
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    nth, named = _KILLS[point]
    _kill_at(monkeypatch, point, nth)
    with pytest.raises(_Killed):
        _job(case, init, numerics, tmp_path, cont, restart, start=4, stop=N_STEPS)
    monkeypatch.undo()
    meta = load_restart(str(restart))["statistics"]["meta"]
    assert meta["generation"] == named
    assert len(_gen_dirs(cont)) > 1                    # the killed job left more on disk
    st = StatisticsStore.reopen(str(cont), store_uuid=meta["store_uuid"],
                                generation=meta["generation"])
    assert st.first_step == 0
    assert complete_generations(str(cont)) == [named]
    assert _gen_dirs(cont) == [f"gen_{named:06d}"]
    listed = {sid: sorted(e[0] for e in entries)
              for sid, entries in read_record(str(cont), named)["rows"].items()}
    assert {k: v for k, v in _parts_on_disk(cont).items() if v} == \
        {k: v for k, v in listed.items() if v}
    _job(case, init, numerics, tmp_path, cont, restart, start=meta["step"] + 1, stop=N_STEPS)
    _assert_equal_stores(cont, uncut, f"kill {point}")
    assert len(_gen_dirs(cont)) == 1


def test_reopen_refusals(tmp_path):
    """Another ``store_uuid`` is refused, so is a generation whose record is
    gone; a refusal leaves the store unchanged."""
    from kelp.statistics.store import StatisticsStore
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    meta = load_restart(str(restart))["statistics"]["meta"]
    G = int(meta["generation"])
    os.makedirs(cont / "gen_000009" / "dense")          # a later, incomplete generation
    before = _tree(cont)
    with pytest.raises(ValueError, match="not the store of this checkpoint"):
        StatisticsStore.reopen(str(cont), store_uuid="0" * 32, generation=G)
    assert _tree(cont) == before and os.path.isdir(cont / "gen_000009")
    os.remove(cont / f"gen_{G:06d}" / "record" / "zarr.json")
    before = _tree(cont)
    with pytest.raises(ValueError, match=f"generation {G} is not complete"):
        StatisticsStore.reopen(str(cont), store_uuid=meta["store_uuid"], generation=G)
    assert _tree(cont) == before and os.path.isdir(cont / "gen_000009")
    # the job refuses before its step loop, in begin, without touching the store
    with pytest.raises(ValueError, match=f"generation {G} is not complete"):
        _job(case, init, numerics, tmp_path, cont, restart, start=4, stop=8)
    assert _tree(cont) == before


def test_fold_legs_matches_concat_legs(tmp_path):
    """Two leg stores of the legs path, merged by ``concat_statistics(kind=
    "legs")``, equal ``fold_legs`` of their generations array for array, the
    cohort table and the item attributes included."""
    from kelp.statistics.clock import StatsClock
    from kelp.statistics.merge import concat_statistics, fold_legs
    from kelp.statistics.store import read_generation
    case, init, numerics = golden._case()
    a, b = tmp_path / "a.zarr", tmp_path / "b.zarr"
    restart = tmp_path / "r.nc"
    _job(case, init, numerics, tmp_path, a, restart, start=0, stop=6)
    _job(case, init, numerics, tmp_path, b, restart, start=6, stop=N_STEPS, cont=False)
    merged = concat_statistics([str(b), str(a)], str(tmp_path / "m.zarr"), kind="legs")
    ga, gb, gm = (read_generation(str(p)) for p in (a, b, merged))
    clock = StatsClock.from_attrs(ga["root_attrs"])
    got = fold_legs(ga, gb, clock)
    assert sorted(got["dense"]) == sorted(gm["dense"])
    for item, arrays in gm["dense"].items():
        assert sorted(got["dense"][item]) == sorted(arrays), item
        for name, (want, dims) in arrays.items():
            arr, gdims = got["dense"][item][name]
            assert tuple(gdims) == tuple(dims) and arr.dtype == want.dtype, (item, name)
            np.testing.assert_array_equal(arr, want, err_msg=f"{item}.{name}")
        for name, (want, dims) in gm["coords"][item].items():
            arr, gdims = got["coords"][item][name]
            assert tuple(gdims) == tuple(dims), (item, name)
            np.testing.assert_array_equal(arr, want, err_msg=f"{item}.{name}")
            assert got["coord_dims"][item][name] == dims[0]
    assert got["item_attrs"] == gm["item_attrs"]
    for col, (want, dims) in gm["tables"]["_set"].items():
        if dims == ("cohort",):
            np.testing.assert_array_equal(got["cohort"][col], want, err_msg=col)
    assert np.asarray(gm["tables"]["_set"]["release_step"][0]).size >= 2


def test_preflight_counts_base(tmp_path):
    """A continued set adds twice the bytes of the base generation's dense
    arrays to its memory estimate: with a cap between the estimate without
    and with that part, the continued set is refused (the message lists
    "base generation"), the same resume into a new store passes.  Mutant:
    the part left out (no refusal)."""
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    r = load_restart(str(restart))

    def preflight(s):
        mode = case.mode
        s.preflight(state=r["state"], mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
                    sim_time_start=4 * float(numerics.dt), start_time_idx=0,
                    file_times=case.file_times, n_time_total=int(case.ds.sizes["time"]),
                    on_exhausted="stop", temporal_interp=True, dt=float(numerics.dt),
                    direction=1, start_step_i=4, n_steps=8, particle_offset=0,
                    realization_id=0)
    s = _set(case, numerics, tmp_path, cont, start=4, restart=r["statistics"], cont=True)
    preflight(s)
    base = dict(s.memory)["base generation"]
    want = 0
    import zarr
    grp = zarr.open_group(str(cont), mode="r")[f"gen_{r['statistics']['meta']['generation']:06d}"]
    for _item, g in grp["dense"].groups():
        for _n, arr in g.arrays():
            if arr.attrs.get("kelp_role") != "coordinate":
                want += int(np.prod(arr.shape)) * arr.dtype.itemsize
    assert base == 2 * want > 0
    need = int(s.inputs.nbytes) + s.plan.nbytes_working + s.plan.nbytes_plan
    cap_gb = (need - base // 2) / 2 ** 30
    s = _set(case, numerics, tmp_path, cont, start=4, restart=r["statistics"], cont=True,
             max_memory_gb=cap_gb)
    with pytest.raises(ValueError, match="base generation"):
        preflight(s)
    fresh = _set(case, numerics, tmp_path, tmp_path / "other.zarr", start=4,
                 restart=r["statistics"], max_memory_gb=cap_gb)
    preflight(fresh)
    assert "base generation" not in dict(fresh.memory)
    # the base generation unreadable: refused with the generation named
    g = r["statistics"]["meta"]["generation"]
    import shutil
    shutil.rmtree(cont / f"gen_{g:06d}" / "dense")
    s = _set(case, numerics, tmp_path, cont, start=4, restart=r["statistics"], cont=True)
    with pytest.raises(ValueError, match=f"base generation {g}"):
        preflight(s)


def test_legs_path_unchanged(tmp_path):
    """``continue_store=False`` (the default) keeps the legs path: a resumed
    set writes a new store with ``resumed_from``; ``continue_store=True``
    without a restart is refused (a fresh set creates its store)."""
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    a, b, restart = tmp_path / "a.zarr", tmp_path / "b.zarr", tmp_path / "r.nc"
    _job(case, init, numerics, tmp_path, a, restart, start=0, stop=4)
    meta = load_restart(str(restart))["statistics"]["meta"]
    _job(case, init, numerics, tmp_path, b, restart, start=4, stop=8, cont=False)
    rb = _root(b)
    assert rb["leg_first_step"] == 4
    assert rb["resumed_from"] == {"store_uuid": _root(a)["store_uuid"],
                                  "generation": meta["generation"], "step": 3}
    assert _latest(a)["record"]["covered_steps"] == [0, 3]
    with pytest.raises(ValueError, match="continue_store"):
        _set(case, numerics, tmp_path, tmp_path / "c.zarr", cont=True)
    assert not (tmp_path / "c.zarr").exists()


def test_preflight_takes_the_stored_origin(tmp_path):
    """``preflight(record_t_g0=)`` makes the stored origin the call's origin
    bit for bit; without it the origin is recomputed from the call's start
    (here 1e-7 s off, inside the resume tolerance).  Mutant: ``record_t_g0``
    ignored (the call's origin is the recomputed one)."""
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    r = load_restart(str(restart))
    stored = float.fromhex(r["statistics"]["meta"]["clock"]["t_g0_hex"])
    dt = float(numerics.dt)
    got = {}
    for key, kw in (("recomputed", {}), ("stored", {"record_t_g0": stored})):
        s = _set(case, numerics, tmp_path, cont, start=4, restart=r["statistics"], cont=True)
        s.preflight(state=r["state"], mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=4 * dt + 1e-7, start_time_idx=0,
                    file_times=case.file_times, n_time_total=int(case.ds.sizes["time"]),
                    on_exhausted="stop", temporal_interp=True, dt=dt, direction=1,
                    start_step_i=4, n_steps=8, particle_offset=0, realization_id=0, **kw)
        got[key] = s._call_t_g0
        assert float.hex(s.plan.clock.t_g0) == float.hex(stored)
    assert float.hex(got["stored"]) == float.hex(stored)
    assert got["recomputed"] != stored
