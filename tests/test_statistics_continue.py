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


@pytest.mark.chain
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
            for key in ("pending_now", "pending_capacity_records", "pending_high_water"):
                assert got[key] == want[key], key


_KILLS = {
    # point: (nth call in the second job, the generation the restart names after it)
    "rows": (2, 3), "snapshot": (2, 3), "tables": (2, 3), "record": (2, 3),
    "restart": (2, 3), "retire": (1, 4),
}


@pytest.mark.chain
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
    """A continued set adds the bytes of the base generation's dense arrays
    to its memory estimate, and for the arrays with a window dim (which grow
    by the call's windows into new arrays) their bytes in the base and in the
    call again (here more than the largest table array): with a cap between the estimate without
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
    want, want_windowed = _dense_bytes(cont, r["statistics"]["meta"]["generation"])
    call_windowed = sum(int(np.prod(shape)) * 8 for arrays in s.plan.shapes.values()
                        for dims, shape in arrays.values() if "window" in dims)
    table_max = _table_max(cont, r["statistics"]["meta"]["generation"])
    assert want_windowed > 0 and call_windowed > 0
    assert want_windowed + call_windowed > table_max > 0
    assert base == want + want_windowed + call_windowed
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


def test_summary_lines_lists_base_generation(tmp_path):
    """``summary_lines`` lists ``base generation`` in its ``shared:`` line
    for a continued set (matching the part added to ``peak``) and omits it
    for a fresh set or a non-continued resumed set.  Mutant: ``summary_lines``
    built only from ``memory_estimate`` without reading ``base generation``
    from ``self.memory`` (the continued set's ``shared:`` line lacks it)."""
    from kelp.statistics.config import format_bytes
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    fresh = _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    fresh_shared = [ln for ln in fresh.summary_lines(checkpoint_freq=FREQ) if "shared:" in ln][0]
    assert "base generation" not in fresh_shared

    r = load_restart(str(restart))
    dt = float(numerics.dt)

    def _pf(s):
        s.preflight(state=r["state"], mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=4 * dt, start_time_idx=0,
                    file_times=case.file_times, n_time_total=int(case.ds.sizes["time"]),
                    on_exhausted="stop", temporal_interp=True, dt=dt, direction=1,
                    start_step_i=4, n_steps=8, particle_offset=0, realization_id=0)

    s_cont = _set(case, numerics, tmp_path, cont, start=4, restart=r["statistics"], cont=True)
    _pf(s_cont)
    base = dict(s_cont.memory)["base generation"]
    cont_shared = [ln for ln in s_cont.summary_lines(checkpoint_freq=FREQ) if "shared:" in ln][0]
    assert f"base generation {format_bytes(base)}" in cont_shared

    s_leg = _set(case, numerics, tmp_path, tmp_path / "leg.zarr", start=4,
                 restart=r["statistics"], cont=False)
    _pf(s_leg)
    leg_shared = [ln for ln in s_leg.summary_lines(checkpoint_freq=FREQ) if "shared:" in ln][0]
    assert "base generation" not in leg_shared


@pytest.mark.chain
def test_retire_base_kill_and_zero_commit(tmp_path):
    """Kills before and mid ``retire_base`` leave the base generation on disk
    beside the new one; the next job's ``reopen`` cleans it up and finishes
    equal to the uncut store.  Calling ``retire_base`` after a zero-commit
    call keeps the base generation complete.  Mutants: ``retire_base`` using
    ``>=`` instead of ``>`` refuses on the zero-commit call (last complete
    generation); ``reopen`` keeping older generations leaves two generation
    directories on disk after recovery."""
    from kelp.statistics.store import complete_generations
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    dt = float(numerics.dt)
    uncut = _uncut(case, init, numerics, tmp_path)

    for mode in ("before_retire_base", "mid_retire_base"):
        cont, restart = tmp_path / f"{mode}.zarr", tmp_path / f"{mode}_r.nc"
        _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
        r = load_restart(str(restart))
        s2 = _set(case, numerics, tmp_path, cont, start=4, restart=r["statistics"], cont=True)
        synth.run(case, r["state"], numerics, n_steps=4, start_step_i=4, sim_time_start=4 * dt,
                  wet_streak=r["wet_streak"], checkpoint_freq=FREQ, restart_path=str(restart),
                  stats=s2)
        assert _gen_dirs(cont) == ["gen_000002", "gen_000004"]
        if mode == "mid_retire_base":
            os.remove(cont / "gen_000002" / "record" / "zarr.json")
        _job(case, init, numerics, tmp_path, cont, restart, start=8, stop=N_STEPS)
        assert _gen_dirs(cont) == ["gen_000006"]
        _assert_equal_stores(cont, uncut, mode)

    cont0, restart0 = tmp_path / "zero.zarr", tmp_path / "zero_r.nc"
    _job(case, init, numerics, tmp_path, cont0, restart0, start=0, stop=4)
    r0 = load_restart(str(restart0))
    s0 = _set(case, numerics, tmp_path, cont0, start=4, restart=r0["statistics"], cont=True)
    s0.preflight(state=r0["state"], mesh=case.mesh, mode=case.mode, numerics=numerics,
                 ds=case.ds, sim_time_start=4 * dt, start_time_idx=0,
                 file_times=case.file_times, n_time_total=int(case.ds.sizes["time"]),
                 on_exhausted="stop", temporal_interp=True, dt=dt, direction=1,
                 start_step_i=4, n_steps=8, particle_offset=0, realization_id=0)
    s0.begin(mesh=case.mesh, state=r0["state"], mode=case.mode, numerics=numerics,
             t_g0=s0.plan.clock.t_g0, on_axis=True,
             epoch=(s0.plan.clock.units, s0.plan.clock.calendar),
             dt=dt, direction=1, start_step_i=4, n_steps=8, particle_offset=0,
             realization_id=0)
    s0.retire_base()
    assert complete_generations(str(cont0)) == [2]
    _job(case, init, numerics, tmp_path, cont0, restart0, start=4, stop=N_STEPS)
    _assert_equal_stores(cont0, uncut, "after zero-commit retire_base")


@pytest.mark.chain
def test_mid_job_row_flush_kill_cleaned_by_reopen(tmp_path, monkeypatch):
    """A job killed mid-step after ``EventStream.append`` flushed a row part
    (before any commit) leaves an unlisted part on disk; the next job's
    ``reopen`` removes it and finishes equal to the uncut store.  Mutant:
    ``reopen`` skipping unlisted-part removal leaves the part on disk so the
    resumed job fails when creating that part number."""
    from kelp.statistics import store as sstore
    from kelp.statistics.store import read_record
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    uncut = _uncut(case, init, numerics, tmp_path)
    cont, restart = tmp_path / "flush_kill.zarr", tmp_path / "flush_kill_r.nc"
    monkeypatch.setattr(sstore, "EVENT_FLUSH_ROWS", 1)
    _job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)

    orig_write = sstore.EventStream._write_part

    def write_then_die(self, cols, on_first_array=None):
        orig_write(self, cols, on_first_array)
        raise _Killed("mid-job row flush")

    monkeypatch.setattr(sstore.EventStream, "_write_part", write_then_die)
    with pytest.raises(_Killed):
        _job(case, init, numerics, tmp_path, cont, restart, start=4, stop=N_STEPS)
    monkeypatch.setattr(sstore.EventStream, "_write_part", orig_write)
    meta = load_restart(str(restart))["statistics"]["meta"]
    listed = {e[0] for e in read_record(str(cont), meta["generation"])["rows"]["sections"]}
    on_disk = set(_parts_on_disk(cont).get("sections", []))
    assert on_disk > listed
    _job(case, init, numerics, tmp_path, cont, restart, start=meta["step"] + 1, stop=N_STEPS)
    _assert_equal_stores(cont, uncut, "mid-job row flush kill")


@pytest.mark.chain
def test_continued_shards_and_legs_merge_equals_uncut(tmp_path):
    """Shards continued with unequal cut schedules (different per-job starts
    and final generation numbers) merge via ``concat_statistics(kind="shards")``
    equal to the uncut unsharded store; a continued store merged with a later
    leg store via ``kind="legs"`` also equals uncut.  Mutant: ``commit``
    recording ``covered`` from ``g_first`` instead of ``store.first_step``
    makes the shards advertise unequal step spans so ``kind="shards"`` refuses."""
    from kelp.core.config import AppConfig, DataConfig, MeshConfig
    from kelp.core.particles import ParticleState
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics
    from kelp.statistics.merge import concat_statistics
    from kelp.statistics.store import complete_generations
    from kelp.writers import load_restart

    case, init, numerics = golden._case()
    dt = float(numerics.dt)
    uncut = _uncut(case, init, numerics, tmp_path)

    def _slice_state(st, lo, hi):
        return ParticleState(
            lon=st.lon[lo:hi].copy(), lat=st.lat[lo:hi].copy(), z=st.z[lo:hi].copy(),
            nearest_node=st.nearest_node[lo:hi].copy(),
            status=st.status[lo:hi].copy(),
            failure_reason=None if st.failure_reason is None else st.failure_reason[lo:hi].copy(),
            release_step=None if st.release_step is None else st.release_step[lo:hi].copy(),
            release_lon=None if st.release_lon is None else st.release_lon[lo:hi].copy(),
            release_lat=None if st.release_lat is None else st.release_lat[lo:hi].copy(),
            release_z=None if st.release_z is None else st.release_z[lo:hi].copy(),
        )

    def _run_shard(lo, hi, cuts, freq, tag):
        st0 = _slice_state(init, lo, hi)
        store, restart = tmp_path / f"{tag}.zarr", tmp_path / f"{tag}_r.nc"
        bounds = (0,) + cuts + (N_STEPS,)
        for a, b in zip(bounds, bounds[1:]):
            state, R, wet = st0, None, None
            if a > 0:
                r = load_restart(str(restart))
                assert r["step_i"] == a - 1
                state, R, wet = r["state"], r["statistics"], r["wet_streak"]
            cfg = AppConfig(
                mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                data=DataConfig(particle_offset=lo),
                statistics=parse_statistics(copy.deepcopy(SECTION), Path(tmp_path)),
            )
            s = build_statistics_set(
                cfg, case.mesh, case.ds, n_particles=hi - lo, particle_offset=lo,
                planned_steps=N_STEPS, start_step_i=a, output_path=str(store),
                restart=R, continue_store=a > 0,
            )
            synth.run(case, state, numerics, n_steps=b - a, start_step_i=a,
                      sim_time_start=a * dt if a else None, wet_streak=wet,
                      checkpoint_freq=freq, restart_path=str(restart), stats=s,
                      particle_offset=lo)
            s.retire_base()
        return store

    sh0 = _run_shard(0, 5, cuts=(4, 8), freq=2, tag="sh0")
    sh1 = _run_shard(5, 10, cuts=(2, 5, 7, 9), freq=3, tag="sh1")
    assert complete_generations(str(sh0)) != complete_generations(str(sh1))
    merged_shards = concat_statistics([str(sh1), str(sh0)], str(tmp_path / "m_shards.zarr"),
                                      kind="shards", expected_particles=10)
    assert_content_equal(merged_shards, uncut, label="continued shards merge")

    c_leg0, c_leg1, leg_r = tmp_path / "c_leg0.zarr", tmp_path / "c_leg1.zarr", tmp_path / "c_leg_r.nc"
    for a, b in [(0, 4), (4, 8)]:
        _job(case, init, numerics, tmp_path, c_leg0, leg_r, start=a, stop=b, cont=True)
    _job(case, init, numerics, tmp_path, c_leg1, leg_r, start=8, stop=N_STEPS, cont=False)
    merged_legs = concat_statistics([str(c_leg1), str(c_leg0)], str(tmp_path / "m_legs.zarr"),
                                    kind="legs")
    assert_content_equal(merged_legs, uncut, label="continued + leg merge")


# ---------------------------------------------------------------------------
# The memory of a continued call: the base generation once
# ---------------------------------------------------------------------------

#: Counts and sums by cell of a fine grid, no window: nine dense arrays of
#: 160 000 cells (1.28 MB each) whose index stays the same in every fold.
PLAIN = {
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {"fine": {"lonlat": {"lon": [4.0, 6.0, 0.005], "lat": [4.0, 6.0, 0.005]}}},
    "items": [
        {"name": "presence", "type": "counts", "grid": "fine", "by": ["cell"]},
        {"name": "flow", "type": "sums", "grid": "fine", "by": ["cell"],
         "quantities": ["u", "v"], "products": [["u", "u"], ["v", "v"], ["u", "v"]]},
    ],
}


def _dense_bytes(store, gen):
    """Bytes of the dense arrays of generation ``gen`` (``(all, with a window dim)``)."""
    import zarr
    total = windowed = 0
    grp = zarr.open_group(str(store), mode="r")[f"gen_{gen:06d}"]
    for _item, g in grp["dense"].groups():
        for _n, arr in g.arrays():
            if arr.attrs.get("kelp_role") != "coordinate":
                b = int(np.prod(arr.shape)) * arr.dtype.itemsize
                total += b
                if "window" in (arr.metadata.dimension_names or ()):
                    windowed += b
    return total, windowed


def _table_max(store, gen):
    """Bytes of the largest table array of generation ``gen``."""
    import zarr
    grp = zarr.open_group(str(store), mode="r")[f"gen_{gen:06d}"]
    return max((int(np.prod(arr.shape)) * arr.dtype.itemsize
                for _item, g in grp["tables"].groups() for _n, arr in g.arrays()), default=0)


def _plain_job(case, init, numerics, tmp, store, restart, *, start, stop, restart_in=None,
               cont=True):
    from kelp.writers import load_restart
    dt = float(numerics.dt)
    state, R, wet = init, None, None
    if start > 0:
        r = load_restart(str(restart_in or restart))
        state, R, wet = r["state"], r["statistics"], r["wet_streak"]
    s = _set(case, numerics, tmp, store, start=start, restart=R, cont=cont and start > 0,
             section=PLAIN)
    synth.run(case, state, numerics, n_steps=stop - start, start_step_i=start,
              sim_time_start=start * dt if start else None, wet_streak=wet,
              checkpoint_freq=FREQ, restart_path=str(restart), stats=s)
    s.retire_base()
    return s


def test_continued_estimate_is_the_fresh_one_plus_the_base_once(tmp_path):
    """The estimate of a resumed call that continues its store equals the
    estimate of the same call into a new store plus the bytes of the base
    generation's dense arrays once (no window dim: the fold adds into them in
    place) and its largest table array (read and hashed one at a time), in
    the parts and in the working set of the plan."""
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    _plain_job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    r = load_restart(str(restart))
    dt = float(numerics.dt)

    def preflighted(store, continued):
        s = _set(case, numerics, tmp_path, store, start=4, restart=r["statistics"],
                 cont=continued, section=PLAIN)
        s.preflight(state=r["state"], mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=4 * dt, start_time_idx=0,
                    file_times=case.file_times, n_time_total=int(case.ds.sizes["time"]),
                    on_exhausted="stop", temporal_interp=True, dt=dt, direction=1,
                    start_step_i=4, n_steps=8, particle_offset=0, realization_id=0)
        return s

    fresh = preflighted(tmp_path / "fresh.zarr", False)
    resumed = preflighted(cont, True)
    base, windowed = _dense_bytes(cont, r["statistics"]["meta"]["generation"])
    base += _table_max(cont, r["statistics"]["meta"]["generation"])
    assert windowed == 0 and base > 9 * 1_000_000
    mf, mr = dict(fresh.memory), dict(resumed.memory)
    assert mr["base generation"] == base
    assert mr["total"] - mf["total"] == base
    assert {k: v for k, v in mr.items() if k not in ("base generation", "total")} == \
        {k: v for k, v in mf.items() if k != "total"}
    assert resumed.plan.nbytes_working - fresh.plan.nbytes_working == base


def test_continued_commit_holds_the_base_once(tmp_path, monkeypatch):
    """A commit of a continued call reads the base generation and folds the
    call's counts into its arrays in place: the fold allocates (traced by
    ``tracemalloc`` from the call of ``merge.fold_legs``) less than a quarter
    of the base generation's dense bytes, where a fold into new arrays needs
    them all again.  The folded store equals the uncut run's."""
    import tracemalloc

    from kelp.statistics import merge
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    _plain_job(case, init, numerics, tmp_path, cont, restart, start=0, stop=4)
    gen = load_restart(str(restart))["statistics"]["meta"]["generation"]
    base, _w = _dense_bytes(cont, gen)

    allocated = []
    fold = merge.fold_legs

    def traced(*a, **k):
        tracemalloc.start()
        try:
            out = fold(*a, **k)
            allocated.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        return out

    monkeypatch.setattr(merge, "fold_legs", traced)
    _plain_job(case, init, numerics, tmp_path, cont, restart, start=4, stop=8)
    assert len(allocated) == 2, allocated
    for b in allocated:
        assert b < 0.25 * base, (b, base)
    # the folded store equals the uncut run's
    uncut = tmp_path / "uncut.zarr"
    s = _set(case, numerics, tmp_path, uncut, section=PLAIN)
    synth.run(case, init, numerics, n_steps=8, checkpoint_freq=FREQ,
              restart_path=str(tmp_path / "uncut_r.nc"), stats=s)
    got, want = _latest(cont), _latest(uncut)
    assert sorted(got["dense"]) == sorted(want["dense"])
    for item, arrays in want["dense"].items():
        assert sorted(got["dense"][item]) == sorted(arrays)
        for name, (a, _dims) in arrays.items():
            np.testing.assert_array_equal(got["dense"][item][name][0], a, err_msg=name)


#: Counts by an hourly window on a 400 x 250 grid: one window is 0.8 MB, a
#: step of one hour opens a new window.
HOURLY = {
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {"fine": {"lonlat": {"lon": [4.0, 6.0, 0.005], "lat": [4.0, 6.0, 0.008]}}},
    "windows": {"h": {"every_days": 1.0 / 24.0}},
    "items": [{"name": "c", "type": "counts", "grid": "fine", "by": ["window", "cell"],
               "window": "h"}],
}


@pytest.mark.parametrize("first,second", [(1, 20), (20, 1)])
def test_continued_fold_of_growing_windows_within_estimate(first, second, tmp_path,
                                                           monkeypatch):
    """A resumed call whose windows differ from the base generation's (one
    base window and twenty new ones, or twenty and one) folds within the
    estimate of its base generation: the base arrays held when the fold
    starts plus the fold's allocations (traced by ``tracemalloc``) stay below
    ``base generation`` (the base's dense bytes, its windowed bytes again and
    the call's windowed bytes) up to 1 MiB of bookkeeping.  An index gathered
    into a copy costs a window array more.  The folded counts equal the
    uncut run's."""
    import tracemalloc

    from kelp.core.config import AppConfig, MeshConfig, NumericsConfig
    from kelp.core.particles import ParticleState
    from kelp.statistics import merge
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics
    from kelp.writers import load_restart

    total = first + second
    case = synth.case_2d(n_time=total + 3)
    dt = 3600.0
    numerics = NumericsConfig(dt=dt, integrator="euler", temporal_interp=True)
    init = ParticleState(lon=np.array([4.5, 5.0]), lat=np.array([4.5, 5.0]), z=np.zeros(2),
                         nearest_node=np.zeros(2, dtype=np.int32),
                         status=np.zeros(2, dtype=np.int8))
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    statistics=parse_statistics(copy.deepcopy(HOURLY), tmp_path))

    def leg(store, restart, start, n, restart_in=None):
        kw, state, wet = {}, init, None
        if start:
            r = load_restart(str(restart_in))
            kw = {"restart": r["statistics"], "continue_store": True}
            state, wet = r["state"], r["wet_streak"]
        s = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, particle_offset=0,
                                 planned_steps=total, start_step_i=start,
                                 output_path=str(store), temporal_interp=True, **kw)
        synth.run(case, state, numerics, n_steps=n, start_step_i=start,
                  sim_time_start=start * dt if start else None, wet_streak=wet,
                  checkpoint_freq=n, restart_path=str(restart), stats=s)
        return s

    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"
    leg(cont, restart, 0, first)
    seen = []
    fold = merge.fold_legs

    def traced(base, *a, **k):
        held = sum(np.asarray(x).nbytes for arrays in base["dense"].values()
                   for x, _d in arrays.values())
        tracemalloc.start()
        try:
            out = fold(base, *a, **k)
            seen.append((held, tracemalloc.get_traced_memory()[1]))
        finally:
            tracemalloc.stop()
        return out

    monkeypatch.setattr(merge, "fold_legs", traced)
    s = leg(cont, tmp_path / "cont_r2.nc", first, second, restart_in=restart)
    s.retire_base()
    monkeypatch.setattr(merge, "fold_legs", fold)
    assert seen
    window = 400 * 250 * 8
    estimate = dict(s.memory)["base generation"]
    for held, peak in seen:
        assert held >= first * window
        assert held + peak <= estimate + 2**20, (held, peak, estimate)

    uncut = tmp_path / "uncut.zarr"
    leg(uncut, tmp_path / "uncut_r.nc", 0, total)
    got, want = _latest(cont), _latest(uncut)
    for name, (a, _dims) in want["dense"]["c"].items():
        np.testing.assert_array_equal(got["dense"]["c"][name][0], a, err_msg=name)


#: Positions at twenty ages with the per-particle table, the end record and
#: cohorts; no window: the tables outweigh the dense arrays.
TABLES = {
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {"lab": {"lonlat": {"lon": [4.0, 6.0, 1.0], "lat": [4.0, 6.0, 1.0]}}},
    "cohorts": {"by": ["release_time"]},
    "end_record": True,
    "items": [{"name": "at_age", "type": "snapshots", "grid": "lab", "by": ["cell"],
               "ages_days": [k / 48.0 for k in range(1, 21)], "per_particle": True}],
}


def test_continued_commit_keeps_only_the_cohort_table_of_the_base(tmp_path, monkeypatch):
    """A commit of a continued call reads every table array of the base
    generation (hashed against the record) but keeps only the cohort table
    the fold needs; preflight counts the largest table array, which is held
    while it is read, in the part ``base generation`` (here above the dense
    arrays).  The folded store equals the uncut run's."""
    from kelp.statistics import merge
    from kelp.writers import load_restart
    case, init, numerics = golden._case()
    cont, restart = tmp_path / "cont.zarr", tmp_path / "cont_r.nc"

    def job(store, rst, start, stop, restart_in=None):
        state, R, wet = init, None, None
        if start:
            r = load_restart(str(restart_in))
            state, R, wet = r["state"], r["statistics"], r["wet_streak"]
        s = _set(case, numerics, tmp_path, store, start=start, restart=R, cont=bool(start),
                 section=TABLES)
        synth.run(case, state, numerics, n_steps=stop - start, start_step_i=start,
                  sim_time_start=start * float(numerics.dt) if start else None,
                  wet_streak=wet, checkpoint_freq=FREQ, restart_path=str(rst), stats=s)
        s.retire_base()
        return s

    job(cont, restart, 0, 4)
    gen = load_restart(str(restart))["statistics"]["meta"]["generation"]
    dense, windowed = _dense_bytes(cont, gen)
    table_max = _table_max(cont, gen)
    assert windowed == 0 and table_max >= 10 * 20 * 8 > dense
    kept = []
    fold = merge.fold_legs

    def traced(base, *a, **k):
        kept.append({item: {name: tuple(dims) for name, (_a, dims) in arrays.items()}
                     for item, arrays in base["tables"].items()})
        return fold(base, *a, **k)

    monkeypatch.setattr(merge, "fold_legs", traced)
    s = job(cont, tmp_path / "cont_r2.nc", 4, 8, restart_in=restart)
    monkeypatch.setattr(merge, "fold_legs", fold)
    assert dict(s.memory)["base generation"] == dense + table_max
    assert kept and all(list(k) == ["_set"] and k["_set"]
                        and set(k["_set"].values()) == {("cohort",)} for k in kept), kept
    uncut = tmp_path / "uncut.zarr"
    job(uncut, tmp_path / "uncut_r.nc", 0, 8)
    got, want = _latest(cont), _latest(uncut)
    for item, arrays in want["dense"].items():
        for name, (a, _dims) in arrays.items():
            np.testing.assert_array_equal(got["dense"][item][name][0], a, err_msg=name)
