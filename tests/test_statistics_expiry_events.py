"""In-run statistics with ``time.max_age_days``: the expired status in the event items.

A particle released at step ``r`` with a maximum age of ``N`` steps moves in
the steps ``r ... r + N - 1``; it becomes EXPIRED (status 5) at the start of
step ``e = r + N``: the pre-step status of that step is ALIVE (or BEACHED),
the post status EXPIRED, and the pre and post positions are equal.  The tests
drive sets by hand (``hand_set`` of ``tests/_stats_synth.py``, ``drive`` of
``tests/_stats_tracks.py``) with statuses that follow this rule, so every
expected number follows from the item rules alone:

- ``regions``: an ALIVE -> EXPIRED particle inside a region exits with cause
  ``expired`` (code 3);
- ``field_events``: holds pending at expiry close as unresolved ``expired``
  (hold row kind 4), the step writes a status row ``expired`` (kind 6) at the
  post position, a crossing in a step whose post status is EXPIRED counts;
- ``pair_separation``: a pair closes with cause ``expired`` (code 2), with
  the precedence outside > expired > beached;
- ``age_moments``: an EXPIRED particle at an age goes to ``ended`` "expired";
- ``along_path``: the expiry step adds no path;
- the analysis helpers decode the expired status and cause.

Every kernel with a Python path is run both ways (the module's Numba switch,
or the kernel's ``py_func``).  Without the key every shape, coordinate and
attribute is the one of a run without it.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.particles import ParticleStatus
from kelp.statistics import age_moments as am_mod
from kelp.statistics import field_events as fe_mod
from kelp.statistics import pair_separation as ps_mod
from kelp.statistics import regions as reg_mod
from kelp.statistics.analysis import (connectivity, dt_crossings, excursions,
                                      field_intervals, first_stay_survival)
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks
from tests.test_statistics_field_events import (_collect_rows, _exact_grid_section,
                                                _write_lat_field)

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
EXPIRED = int(ParticleStatus.EXPIRED)

DT = 3600.0


# ---------------------------------------------------------------------------
# regions
# ---------------------------------------------------------------------------

def _regions_run(tmp_path, *, max_age_steps, store_name="reg.zarr"):
    """Three particles released inside region A (lon 4..5) at step 0:
    p0 stays and is ALIVE -> EXPIRED in step 2 (``N = 2``), p1 stays inside A,
    p2 moves to B (lon 5..6) in step 1 and stays there."""
    store = tmp_path / store_name
    section = tracks.REGIONS_SECTION(per_particle=True, log=True)
    stats, init = synth.hand_set(tmp_path, section, [4.5] * 3, [5.0] * 3, [0, 0, 0],
                                 n_steps=4, max_age_steps=max_age_steps,
                                 output_path=str(store))
    exp = EXPIRED if max_age_steps is not None else ALIVE
    tracks.drive(stats, init, [
        ([4.5, 4.5, 4.5], [5.0] * 3, [ALIVE, ALIVE, ALIVE]),
        ([4.5, 4.5, 5.5], [5.0] * 3, [ALIVE, ALIVE, ALIVE]),
        ([4.5, 4.5, 5.5], [5.0] * 3, [exp, ALIVE, ALIVE]),
        ([4.5, 4.5, 5.5], [5.0] * 3, [exp, ALIVE, ALIVE]),
    ])
    stats.commit(3)
    return open_statistics(str(store))


@pytest.mark.parametrize("numba_path", [True, False], ids=["numba", "python"])
def test_regions_exit_cause_expired(tmp_path, monkeypatch, numba_path):
    """p0 exits A with cause ``expired`` in its expiry step 2 (``first_exit_n
    = 3``, ``first_cause = 3``, a row of kind exit with code 3).

    Red on the source without the expired cause (``cause`` keeps three
    entries; the fill kernel and the Python path give the exit code 2
    ``outside``) and on the mutant that drops the ``EXPIRED`` branch of either
    path (``exits[A, "outside"] == 1``)."""
    monkeypatch.setattr(reg_mod, "_HAVE_NUMBA", numba_path and reg_mod._HAVE_NUMBA)
    res = _regions_run(tmp_path, max_age_steps=2)
    ds = res.items["meander"]
    assert ds.coords["cause"].values.tolist() == ["left", "beached", "outside", "expired"]
    exits = ds["exits"]
    assert exits.dims[:2] == ("region", "cause")
    assert int(exits.sel(cause="expired").values[0]) == 1          # region A
    assert int(exits.sel(cause="outside").sum()) == 0
    assert int(exits.sel(cause="left").values[0]) == 1             # p2 left A
    t = res.table("meander")
    assert int(t["first_cause"].values[0, 0]) == 3
    assert int(t["first_exit_n"].values[0, 0]) == 3
    rows = _collect_rows(res, "meander", None)
    ex = (rows["particle"] == 0) & (rows["kind"] == reg_mod.KIND_EXIT)
    assert rows["code"][ex].tolist() == [3]
    assert rows["g"][ex].tolist() == [2]
    # closure: entries == exits over the four causes + open stays at the end
    n_entries = int(ds["entries"].sum()) + int(ds["entries_outside"].sum())
    n_exits = int(exits.sum()) + int(ds["exits_outside"].sum())
    n_open = int((np.asarray(t["open_region"].values) >= 0).sum())
    assert n_entries == 4
    assert n_open == 2
    assert n_entries == n_exits + n_open


def test_regions_without_the_key_keep_three_causes(tmp_path):
    res = _regions_run(tmp_path, max_age_steps=None)
    ds = res.items["meander"]
    assert ds.coords["cause"].values.tolist() == ["left", "beached", "outside"]
    assert ds["exits"].shape[1] == 3


def test_regions_step_events_parity_with_expired_statuses():
    """``step_events`` with the compiled kernels and with the Python path
    agree on random statuses that include EXPIRED; every exit into EXPIRED
    carries code 3.  Red on a mutant of either path's ``EXPIRED`` branch."""
    rng = np.random.default_rng(7)
    n, nl = 600, 3
    s0 = rng.choice([ALIVE, BEACHED, ALIVE, ALIVE], n).astype(np.int8)
    s1 = rng.choice([ALIVE, BEACHED, OUTSIDE, EXPIRED], n).astype(np.int8)
    lab0 = rng.integers(-1, nl, (2, n)).astype(np.int32)
    lab1 = np.where(rng.random((2, n)) < 0.5, lab0, rng.integers(-1, nl, (2, n))).astype(np.int32)
    src0 = rng.integers(-1, 2, n).astype(np.int32)
    rel = rng.random(n) < 0.1
    args = (s0, s1, lab0, lab1, src0, rel, nl, 2)
    got = {}
    for flag in (True, False):
        saved = reg_mod._HAVE_NUMBA
        try:
            reg_mod._HAVE_NUMBA = flag and saved
            got[flag] = reg_mod.step_events(*args)
        finally:
            reg_mod._HAVE_NUMBA = saved
    for key in got[True]:
        np.testing.assert_array_equal(got[True][key], got[False][key])
    ev = got[False]
    is_exit = ev["kind"] == reg_mod.KIND_EXIT
    to_exp = is_exit & (s1[ev["particle"]] == EXPIRED)
    assert to_exp.any()
    assert set(ev["code"][to_exp].tolist()) == {reg_mod.CAUSE_EXPIRED}


# ---------------------------------------------------------------------------
# field_events
# ---------------------------------------------------------------------------

_N_PAD = 2048          # P >= 2048 takes the compiled step-mask branch


def _fe_run(tmp_path, *, holds=True, stream=True, max_age_steps=2, n_steps=6,
            p1_pass_step=2):
    """``field_events`` on the latitude field, level 5.0, padded to ``_N_PAD``
    particles (static, ALIVE, at lat 4.0).

    Both released at lat 4.75 cross the level 5.0 in step 0.  p0 passes the
    offset value 5.5 in step 1 (pass at (1, 0.5)) and is ALIVE -> EXPIRED in
    step 2 (``N = 2``), then stays EXPIRED.  p1 passes 5.5 in step 2, whose
    post status is EXPIRED (a hand-made step: a run moves no particle in its
    expiry step), pass at (2, 0.5).  Hold: side, offset 0.5, 2.5 steps.
    Without the expired closure p0's pass would be confirmed at the end of
    step 3.  ``p1_pass_step=1``: p1 passes 5.5 in step 1 like p0, so no
    particle moves in the expiry step 2 and the expiry alone asks for the
    field at the post positions."""
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    item = {"name": "fe", "type": "field_events", "field": "lat", "levels": [5.0],
            "stream": bool(stream) if holds else {"offsets": [0.5]}}
    if holds:
        item.update({"holds": [{"offset": 0.5, "days": 2.5 / 24.0, "hold": "side",
                                "candidate": "first", "log": True}],
                     "by": ["hold", "level", "direction"], "log": True})
    sec = _exact_grid_section(fpath, item)
    store = tmp_path / "fe.zarr"
    n = _N_PAD
    lon0 = np.full(n, 5.0)
    lat0 = np.full(n, 4.0)
    lat0[0] = lat0[1] = 4.75
    stats, init = synth.hand_set(tmp_path, sec, lon0, lat0, np.zeros(n, dtype=int),
                                 n_steps=n_steps, max_age_steps=max_age_steps,
                                 output_path=str(store))
    exp = EXPIRED if max_age_steps is not None else ALIVE
    track = []
    for g in range(n_steps):
        lat = lat0.copy()
        st = np.full(n, ALIVE)
        lat[0] = 5.25 if g == 0 else 5.75
        lat[1] = 5.25 if g < p1_pass_step else 5.75
        if g >= 2:
            st[0] = exp
            st[1] = exp
        track.append((lon0, lat, st))
    tracks.drive(stats, init, track)
    stats.commit(n_steps - 1)
    return open_statistics(str(store))


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "no_stream"])
@pytest.mark.parametrize("numba_path", [True, False], ids=["numba", "python"])
def test_field_events_hold_closed_by_expiry(tmp_path, monkeypatch, numba_path, stream):
    """Both passes close as unresolved ``expired`` in step 2 (hold rows kind
    4, ``at_g = 2``); nothing is confirmed later; with the stream the step
    writes status rows ``expired`` (kind 6) whose value is the field at the
    post position (5.75, finite), and p1's crossing in the expiry step is a
    values row.

    Red on the source without the expired closure (p0 confirmed at the end of
    step 3: ``count == 1``), on the mutant that masks the closure by the
    stream sample (``stream: false``: p0 confirmed), on the mutant that does
    not add the expired rows to ``need_f1`` on the compiled branch (status
    values NaN), and on the base eligibility (p1's crossing missing)."""
    monkeypatch.setattr(fe_mod, "HAS_NUMBA", numba_path and fe_mod.HAS_NUMBA)
    res = _fe_run(tmp_path, stream=stream)
    ds = res.items["fe"]
    assert ds.coords["cause"].values.tolist() == ["gap", "beached", "outside", "expired"]
    assert ds.attrs["status_kinds"][-1] == "expired"
    assert len(ds.attrs["status_kinds"]) == 7
    assert int(ds["count"].sum()) == 0
    assert int(ds["failed"].sum()) == 0
    assert int(ds["unresolved"].sel(cause="expired").sum()) == 2
    assert int(ds["unresolved"].sum()) == 2
    n_pending = int(res.table("fe").sizes["pending"])
    assert n_pending == 0
    # closure: holds opened == confirmed + failed + unresolved (all causes) + pending
    n_out = sum(int(ds[f"{k}_outside"].sum()) for k in ("count", "failed", "unresolved"))
    assert 2 == (int(ds["count"].sum()) + int(ds["failed"].sum())
                 + int(ds["unresolved"].sum()) + n_out + n_pending)
    hrows = _collect_rows(res, "fe", "holds")
    order = np.argsort(hrows["particle"])
    assert hrows["particle"][order].tolist() == [0, 1]
    assert hrows["kind"][order].tolist() == [fe_mod.HOLD_KIND_EXPIRED] * 2
    assert hrows["at_g"][order].tolist() == [2, 2]
    assert hrows["g"][order].tolist() == [1, 2]
    if stream:
        srows = _collect_rows(res, "fe", "status")
        ex = srows["kind"] == fe_mod.STATUS_EXPIRED
        assert sorted(srows["particle"][ex].tolist()) == [0, 1]
        assert srows["g"][ex].tolist() == [2, 2]
        assert srows["frac"][ex].tolist() == [1.0, 1.0]
        np.testing.assert_allclose(srows["value"][ex], [5.75, 5.75])
        vrows = _collect_rows(res, "fe", "values")
        assert sorted(zip(vrows["particle"].tolist(), vrows["g"].tolist())) == [
            (0, 0), (0, 1), (1, 0), (1, 2)]


@pytest.mark.parametrize("numba_path", [True, False], ids=["numba", "python"])
def test_field_events_expiry_alone_samples_the_endpoint(tmp_path, monkeypatch, numba_path):
    """No particle moves in the expiry step 2 (both pass 5.5 in step 1), so
    the expiry is the only reason to evaluate the field at the post
    positions: both holds close as unresolved ``expired`` (kind 4, ``g = 1``,
    ``at_g = 2``) and the status rows ``expired`` (kind 6) carry the finite
    value 5.75.

    Red on the mutant that drops ``has_f1 = True`` from the expiry branch of
    the held update (status values NaN on both paths)."""
    monkeypatch.setattr(fe_mod, "HAS_NUMBA", numba_path and fe_mod.HAS_NUMBA)
    res = _fe_run(tmp_path, p1_pass_step=1)
    ds = res.items["fe"]
    assert int(ds["count"].sum()) == 0
    assert int(ds["unresolved"].sel(cause="expired").sum()) == 2
    hrows = _collect_rows(res, "fe", "holds")
    order = np.argsort(hrows["particle"])
    assert hrows["particle"][order].tolist() == [0, 1]
    assert hrows["kind"][order].tolist() == [fe_mod.HOLD_KIND_EXPIRED] * 2
    assert hrows["at_g"][order].tolist() == [2, 2]
    assert hrows["g"][order].tolist() == [1, 1]
    srows = _collect_rows(res, "fe", "status")
    ex = srows["kind"] == fe_mod.STATUS_EXPIRED
    assert sorted(srows["particle"][ex].tolist()) == [0, 1]
    assert srows["g"][ex].tolist() == [2, 2]
    assert np.isfinite(srows["value"][ex]).all()
    np.testing.assert_allclose(srows["value"][ex], [5.75, 5.75])
    vrows = _collect_rows(res, "fe", "values")
    assert sorted(zip(vrows["particle"].tolist(), vrows["g"].tolist())) == [
        (0, 0), (0, 1), (1, 0), (1, 1)]


def test_field_events_without_the_key_keep_their_codes(tmp_path):
    res = _fe_run(tmp_path, max_age_steps=None)
    ds = res.items["fe"]
    assert ds.attrs["status_kinds"] == list(fe_mod.STATUS_KINDS)
    assert len(ds.attrs["status_kinds"]) == 6
    assert ds.coords["cause"].values.tolist() == ["gap", "beached", "outside"]
    assert ds["unresolved"].shape[-1] == 3


@pytest.mark.parametrize("numba_path", [True, False], ids=["numba", "python"])
def test_field_events_stream_only_expired_rows(tmp_path, monkeypatch, numba_path):
    """Without holds (the stream-only update): status rows ``expired`` at the
    post position and the crossing in the expiry step.  Red on the source
    without the expired status row."""
    monkeypatch.setattr(fe_mod, "HAS_NUMBA", numba_path and fe_mod.HAS_NUMBA)
    res = _fe_run(tmp_path, holds=False)
    srows = _collect_rows(res, "fe", "status")
    ex = srows["kind"] == fe_mod.STATUS_EXPIRED
    assert sorted(srows["particle"][ex].tolist()) == [0, 1]
    np.testing.assert_allclose(srows["value"][ex], [5.75, 5.75])
    vrows = _collect_rows(res, "fe", "values")
    assert sorted(zip(vrows["particle"].tolist(), vrows["g"].tolist())) == [
        (0, 0), (0, 1), (1, 0), (1, 2)]


def test_field_events_step_masks_kernel_with_expired_statuses():
    """``_classify_step_masks_kernel`` and its ``py_func`` agree and treat a
    post status EXPIRED as crossing-eligible like BEACHED (moved particles
    only), as the Python ``_crossing_eligible`` does."""
    rng = np.random.default_rng(3)
    n = 500
    s0 = rng.choice([ALIVE, BEACHED, NOT_RELEASED], n).astype(np.int8)
    s1 = rng.choice([ALIVE, BEACHED, OUTSIDE, EXPIRED], n).astype(np.int8)
    lon0 = rng.uniform(4, 6, n)
    lat0 = rng.uniform(4, 6, n)
    moved = rng.random(n) < 0.7
    lon1 = np.where(moved, lon0 + 0.1, lon0)
    lat1 = lat0.copy()
    z = np.zeros(n)
    rs = rng.integers(0, 3, n).astype(np.int32)
    sampled = rng.random(n) < 0.5
    outs = {}
    for name, fn in (("jit", fe_mod._classify_step_masks_kernel),
                     ("py", fe_mod._classify_step_masks_kernel.py_func)):
        arrs = [np.empty(n, dtype=np.bool_) for _ in range(6)]
        flags = np.zeros((2, 4), dtype=np.int8)
        fn(1, rs, s0, s1, lon0, lat0, z, lon1, lat1, z, True, sampled, *arrs, flags)
        outs[name] = arrs
    for a, b in zip(outs["jit"], outs["py"]):
        np.testing.assert_array_equal(a, b)
    eligible = outs["jit"][1]
    want = (s0 == ALIVE) & ((s1 == ALIVE) | (s1 == BEACHED) | (s1 == EXPIRED)) & moved
    np.testing.assert_array_equal(eligible, want)
    assert (eligible & (s1 == EXPIRED)).any()


# ---------------------------------------------------------------------------
# pair_separation
# ---------------------------------------------------------------------------

def _pair_run(tmp_path, *, max_age_steps, store_name="ps.zarr"):
    """Four pairs released at step 0, listed age 5 steps.  In step 3:
    pair 1 (p0, p1): p0 ALIVE -> EXPIRED, p1 ALIVE;
    pair 2 (p2, p3): p2 EXPIRED, p3 OUTSIDE;
    pair 3 (p4, p5): p4 EXPIRED, p5 BEACHED;
    pair 4 (p6, p7): both ALIVE to the end."""
    store = tmp_path / store_name
    section = {"pairs": {"max_cluster": 2},
               "items": [{"name": "ps", "type": "pair_separation",
                          "ages_days": [5.0 / 24.0], "moments": True}]}
    lon = [4.0, 4.01, 4.5, 4.51, 5.0, 5.01, 5.5, 5.51]
    lat = [5.0] * 8
    stats, init = synth.hand_set(tmp_path, section, lon, lat, [0] * 8, n_steps=5,
                                 max_age_steps=max_age_steps, output_path=str(store),
                                 particle_pairs=np.repeat(np.arange(1, 5), 2))
    exp = EXPIRED if max_age_steps is not None else ALIVE
    a = [ALIVE] * 8
    ended = [exp, ALIVE, exp, OUTSIDE, exp, BEACHED, ALIVE, ALIVE]
    tracks.drive(stats, init, [(lon, lat, a)] * 3 + [(lon, lat, ended)] * 2)
    state = {k: v.data.copy() for k, v in stats.item("ps").state_out().items()}
    stats.commit(4)
    return open_statistics(str(store)), state


@pytest.mark.parametrize("kernel", ["jit", "py_func"])
def test_pair_close_causes(tmp_path, monkeypatch, kernel):
    """Pair 1 closes ``expired`` (code 2, ``closed_n == 4``), pair 2
    ``outside`` (outside wins over expired), pair 3 ``expired`` (expired wins
    over beached); at age 5 ``closed == [0, 1, 2]`` and ``n == 1``.

    Red on the source without the expired cause (``cause`` keeps two entries,
    pairs 1 and 3 close ``beached``) and on the mutant that ranks beached
    over expired (pair 3 ``beached``: ``closed == [1, 1, 1]``)."""
    if kernel == "py_func":
        monkeypatch.setattr(ps_mod, "_step_pairs_kernel", ps_mod._step_pairs_kernel.py_func)
    res, state = _pair_run(tmp_path, max_age_steps=3)
    ds = res.items["ps"]
    assert ds.coords["cause"].values.tolist() == ["beached", "outside", "expired"]
    assert ds["closed"].values.tolist() == [[0, 1, 2]]
    assert state["cause"].tolist() == [2, 1, 2, -1]
    assert state["closed_n"].tolist() == [4, 4, 4, -1]
    # closure: started pairs == closed (three causes) + open at the age
    assert 4 == int(ds["closed"].sum()) + int(ds["n"].sum()) + int(ds["invalid"].sum())


def test_pair_without_the_key_keeps_two_causes(tmp_path):
    res, _state = _pair_run(tmp_path, max_age_steps=None)
    ds = res.items["ps"]
    assert ds.coords["cause"].values.tolist() == ["beached", "outside"]
    assert ds["closed"].values.tolist() == [[1, 1]]


def test_pair_kernel_parity_with_expired_statuses():
    """``_step_pairs_kernel`` and its ``py_func`` give the same closures on
    random statuses that include EXPIRED."""
    rng = np.random.default_rng(11)
    n_p, n_pairs = 400, 200
    a = np.arange(0, n_p, 2, dtype=np.int64)
    b = a + 1
    rs = rng.integers(0, 3, n_pairs).astype(np.int32)
    s0 = rng.choice([ALIVE, ALIVE, BEACHED, EXPIRED], n_p).astype(np.int8)
    s1 = rng.choice([ALIVE, BEACHED, OUTSIDE, EXPIRED], n_p).astype(np.int8)
    lon0 = rng.uniform(0, 1, n_p)
    lat0 = rng.uniform(0, 1, n_p)
    lon1, lat1 = lon0 + 0.01, lat0 + 0.01
    scales = np.array([1000.0, 5000.0])
    outs = {}
    for name, fn in (("jit", ps_mod._step_pairs_kernel),
                     ("py", ps_mod._step_pairs_kernel.py_func)):
        k = np.zeros(n_pairs, dtype=np.int16)
        started = np.zeros(n_pairs, dtype=np.uint8)
        closed_n = np.full(n_pairs, -1, dtype=np.int64)
        cause = np.full(n_pairs, -1, dtype=np.int8)
        d0 = np.zeros(n_pairs)
        d1 = np.zeros(n_pairs)
        code = np.zeros(n_pairs, dtype=np.int8)
        for g in range(3):
            fn(a, b, rs, g, s0, s1, lon0, lat0, lon1, lat1, scales,
               k, started, closed_n, cause, d0, d1, code)
        outs[name] = (k, started, closed_n, cause, code)
    for x, y in zip(outs["jit"], outs["py"]):
        np.testing.assert_array_equal(x, y)
    cause = outs["jit"][3]
    assert (cause == 2).any()
    ex = (s1[a] == EXPIRED) | (s1[b] == EXPIRED)
    out = (s1[a] == OUTSIDE) | (s1[b] == OUTSIDE)
    late = outs["jit"][2] > rs                                  # closed in a step after release
    assert set(cause[late & out].tolist()) <= {1}
    assert set(cause[late & ex & ~out].tolist()) <= {2}


# ---------------------------------------------------------------------------
# age_moments
# ---------------------------------------------------------------------------

def _am_run(tmp_path, *, max_age_steps, store_name="am.zarr"):
    """Listed age 3 steps; three particles released at step 0 moving east:
    p0 moves in steps 0, 1 and is EXPIRED from step 2 (``N = 2``); p1 is
    BEACHED from step 1; p2 ALIVE throughout.  A fourth particle released at
    step 5 does not reach the age."""
    store = tmp_path / store_name
    section = {"items": [{"name": "m", "type": "age_moments", "ages_days": [3.0 / 24.0],
                          "displacement": True}]}
    stats, init = synth.hand_set(tmp_path, section, [4.0] * 4, [5.0] * 4, [0, 0, 0, 5],
                                 n_steps=4, max_age_steps=max_age_steps,
                                 output_path=str(store))
    exp = EXPIRED if max_age_steps is not None else ALIVE
    tracks.drive(stats, init, [
        ([4.1, 4.0, 4.1, 4.0], [5.0] * 4, [ALIVE, ALIVE, ALIVE, NOT_RELEASED]),
        ([4.2, 4.0, 4.2, 4.0], [5.0] * 4, [ALIVE, BEACHED, ALIVE, NOT_RELEASED]),
        ([4.2, 4.0, 4.3, 4.0], [5.0] * 4, [exp, BEACHED, ALIVE, NOT_RELEASED]),
        ([4.2, 4.0, 4.4, 4.0], [5.0] * 4, [exp, BEACHED, ALIVE, NOT_RELEASED]),
    ])
    stats.commit(3)
    return open_statistics(str(store))


@pytest.mark.parametrize("numba_path", [True, False], ids=["numba", "python"])
def test_age_moments_ended_expired(tmp_path, monkeypatch, numba_path):
    """``ended[0] == [1, 0, 1]`` (beached, outside, expired), ``n_disp == 1``.

    Red on the source without the expired end state (``ended`` keeps two
    entries; p0 matches no branch and leaves the closure) and on the mutant
    that drops ``end[not_alive & (s1 == EXPIRED)] = 2``."""
    monkeypatch.setattr(am_mod, "_HAVE_NUMBA", numba_path and am_mod._HAVE_NUMBA)
    res = _am_run(tmp_path, max_age_steps=2)
    ds = res.items["m"]
    assert ds.coords["end_state"].values.tolist() == ["beached", "outside", "expired"]
    assert ds["ended"].values.tolist() == [[1, 0, 1]]
    # closure: moments count + invalid + beyond + ended (three) + not reached == particles
    n = (int(ds["n_disp"].sum()) + int(ds["invalid_disp"].sum())
         + int(ds["beyond_disp"].sum()) + int(ds["ended"].sum()))
    assert int(ds["n_disp"].sum()) == 1
    assert n + 1 == 4


def test_age_moments_at_the_max_age_count_the_particle(tmp_path):
    """``N = 3`` and the age 3 steps: the particle is ALIVE at the end of its
    last step of motion and counted in the moments."""
    store = tmp_path / "am3.zarr"
    section = {"items": [{"name": "m", "type": "age_moments", "ages_days": [3.0 / 24.0],
                          "displacement": True}]}
    stats, init = synth.hand_set(tmp_path, section, [4.0], [5.0], [0], n_steps=4,
                                 max_age_steps=3, output_path=str(store))
    tracks.drive(stats, init, [([4.1], [5.0], [ALIVE]), ([4.2], [5.0], [ALIVE]),
                               ([4.3], [5.0], [ALIVE]), ([4.3], [5.0], [EXPIRED])])
    stats.commit(3)
    ds = open_statistics(str(store)).items["m"]
    assert int(ds["n_disp"].sum()) == 1
    assert ds["ended"].values.tolist() == [[0, 0, 0]]


def test_age_moments_without_the_key_keep_two_end_states(tmp_path):
    ds = _am_run(tmp_path, max_age_steps=None).items["m"]
    assert ds.coords["end_state"].values.tolist() == ["beached", "outside"]
    assert ds["ended"].values.tolist() == [[1, 0]]


# ---------------------------------------------------------------------------
# along_path
# ---------------------------------------------------------------------------

def test_along_path_expiry_step_counts(tmp_path):
    """``N = 3``: the particle moves in steps 0, 1, 2 and is EXPIRED at its
    position from the start of step 3; its ``path_m`` equals, bit for bit,
    the path of the run without the key after step 2."""
    section = {"items": [{"name": "path", "type": "along_path", "path_length": True}]}
    moves = [([4.1], [5.0], [ALIVE]), ([4.25], [5.05], [ALIVE]), ([4.4], [5.0], [ALIVE])]
    paths = {}
    for key, n_age, extra in (("with", 3, [([4.4], [5.0], [EXPIRED])] * 2),
                              ("without", None, [])):
        sub = tmp_path / key
        sub.mkdir()
        store = sub / "p.zarr"
        n = len(moves) + len(extra)
        stats, init = synth.hand_set(sub, section, [4.0], [5.0], [0], n_steps=n,
                                     max_age_steps=n_age, output_path=str(store))
        tracks.drive(stats, init, moves + extra)
        stats.commit(n - 1)
        paths[key] = float(open_statistics(str(store)).table("path")["path_m"].values[0])
    assert paths["with"] > 0.0
    assert np.float64(paths["with"]).tobytes() == np.float64(paths["without"]).tobytes()


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def _stream_store(tmp_path, *, max_age_steps):
    """A stream-only ``field_events`` store: p0 released at lat 4.75, crosses
    5.0 in step 0 (pass at (0, 0.5)), ALIVE -> EXPIRED in step 2 (``N = 2``)."""
    fpath = _write_lat_field(tmp_path / "lat.nc",
                             lon_edges=(2.875, 7.125, 0.25), lat_edges=(2.875, 7.125, 0.25))
    sec = _exact_grid_section(fpath, {"name": "fe", "type": "field_events", "field": "lat",
                                      "levels": [5.0], "stream": True})
    store = tmp_path / "fes.zarr"
    stats, init = synth.hand_set(tmp_path, sec, [5.0], [4.75], [0], n_steps=4,
                                 max_age_steps=max_age_steps, output_path=str(store))
    exp = EXPIRED if max_age_steps is not None else ALIVE
    tracks.drive(stats, init, [([5.0], [5.25], [ALIVE]), ([5.0], [5.25], [ALIVE]),
                               ([5.0], [5.25], [exp]), ([5.0], [5.25], [exp])])
    stats.commit(3)
    return open_statistics(str(store))


def test_analysis_expired(tmp_path):
    """``field_intervals``: the interval begun by the crossing ends ``expired``
    at (2, 1.0); ``dt_crossings`` (5 steps): the pass is unresolved with cause
    ``expired``; ``excursions``: censored, ``end_kind == "expired"``;
    ``first_stay_survival``: ``censored_expired == 1``.

    Red on the source that does not decode the expired status row (the
    interval stays ``open``, the pass ``pending``) and without the
    ``censored_expired`` count."""
    (tmp_path / "fe").mkdir()
    res = _stream_store(tmp_path / "fe", max_age_steps=2)
    iv = field_intervals(res, "fe", 0)
    assert iv["end_kind"].tolist() == ["crossing", "expired"]
    assert iv["end_g"].tolist()[-1] == 2
    assert iv["end_frac"].tolist()[-1] == 1.0
    dc = dt_crossings(res, "fe", 0.0, 5.0 / 24.0)
    assert dc["unresolved"]["cause"].tolist() == ["expired"]
    assert dc["pending"]["particle"].size == 0
    assert dc["confirmed"]["particle"].size == 0
    exc = excursions(res, "fe", 0)
    assert exc["end_kind"].tolist() == ["expired"]
    assert exc["censored"].tolist() == [True]
    np.testing.assert_allclose(exc["duration_s"], [2.5 * DT])

    (tmp_path / "rg").mkdir()
    reg = _regions_run(tmp_path / "rg", max_age_steps=2)
    km = first_stay_survival(reg, "meander", 0, by=None)
    assert km["censored_expired"] == 1
    assert km["censored_outside"] == 0
    assert km["n"] == 3
    # p0 expired (censored), p1 open (censored), p2 left (the one event)
    assert int(np.sum(km["events"])) == 1


def test_analysis_stores_without_the_key_keep_their_keys(tmp_path):
    (tmp_path / "rg").mkdir()
    reg = _regions_run(tmp_path / "rg", max_age_steps=None)
    km = first_stay_survival(reg, "meander", 0, by=None)
    assert "censored_expired" not in km
    assert {"censored_open", "censored_beached", "censored_outside"} <= set(km)


def test_connectivity_at_age_counts_expired(tmp_path):
    """The positions-table form of ``connectivity(kind="at_age")`` puts an
    EXPIRED particle (state 4) into ``ended[source, "expired"]``, so every
    particle is classified once.  Red on the source that knows the states
    0 ... 3 only (the expired particle is in no array)."""
    store = tmp_path / "pos.zarr"
    section = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
               "items": [{"name": "s", "type": "snapshots", "by": ["cell"], "grid": "g",
                          "ages_days": [3.0 / 24.0], "per_particle": True}]}
    stats, init = synth.hand_set(tmp_path, section, [4.2, 4.3, 4.4], [5.0] * 3, [0, 0, 0],
                                 n_steps=3, max_age_steps=2, output_path=str(store))
    tracks.drive(stats, init, [
        ([4.2, 4.3, 4.4], [5.0] * 3, [ALIVE, ALIVE, ALIVE]),
        ([4.2, 4.3, 4.4], [5.0] * 3, [ALIVE, BEACHED, ALIVE]),
        ([4.2, 4.3, 4.4], [5.0] * 3, [EXPIRED, BEACHED, ALIVE]),
    ])
    stats.commit(2)
    res = open_statistics(str(store))
    out = connectivity(res, "s", kind="at_age", age_days=3.0 / 24.0,
                       sources={"S": [4.0, 5.0, 4.0, 6.0]},
                       destinations={"D": [4.0, 5.0, 4.0, 6.0]})
    assert out.coords["end_state"].values.tolist() == ["beached", "outside", "expired"]
    assert out["ended"].values.tolist() == [[1, 0, 1], [0, 0, 0]]
    assert out["count"].values.tolist() == [[1, 0], [0, 0]]
    assert int(out["count"].sum() + out["ended"].sum() + out["not_reached"].sum()) == 3
