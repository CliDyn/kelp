"""Two-state sea ice through configured runs: switches, conservation, rules, other modules.

Every case is a full run (mesh, ocean file, ice stream, YAML, ``run_tracking``) on the
equatorial strip of ``tests/_ice_strip.py`` and is read back from the trajectory store: the
statuses of every step end, the positions, the bookings and the counts.  Step ``n`` is the
record ``n - 1``.

The expected numbers are those of an independent reference model of the switch rules on an
exact plane world (NumPy only), and where noted follow by hand from the uniform velocities.
Step indices and counts are exact, positions agree within 1 mm.  The strip reproduces the
reference's concentration to rounding around the thresholds (it is linear in ``x`` there), and
under the moving and the zig-zag edge no threshold is met closer than 0.0009 at a step end, so
no expected step differs from the reference's.  Each test names the changes of the source that
turn it red.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests._ice_strip import (ALIVE, BEACHED, DAY, EXPIRED, FROZEN_IN, HOUR, ICE, KM, LANDFAST, M,
                              NONE, NOT_RELEASED, OTHER, OUTSIDE, SURFACED, WATER, daily,
                              edge_a, edge_b, ramp, reference, run, strip_case, to_geographic,
                              to_rotated, world_a, world_b, world_g)

#: 1 mm in km
MM = 1.0e-6


@pytest.fixture(scope="module")
def _drivers(tmp_path_factory):
    return tmp_path_factory.mktemp("generated")


@pytest.fixture(autouse=True)
def _shared_drivers(_drivers, monkeypatch):
    """The generated drivers of the file's runs in one folder, so equal ones compile once."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(_drivers))


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).view(np.int64)


def _same_tracks(a, b, records=slice(None)):
    for name in ("lon", "lat", "vel_u", "vel_v"):
        np.testing.assert_array_equal(_bits(a.t[name][:, records]), _bits(b.t[name][:, records]),
                                      err_msg=name)


def _first(r, status, reason, after=0, p=0):
    """The first step past ``after`` whose record holds the pair; None if none does."""
    hit = np.flatnonzero((r.status[p, after:] == status) & (r.reason[p, after:] == reason))
    return after + int(hit[0]) + 1 if hit.size else None


def _km(r, step, p=0):
    return float(r.x_km[p, step - 1])


def _booked(r, events):
    """The bookings agree with ``events``: the counts, and the last entry and exit with the
    step and the written position of their record."""
    for word, count, name in (("in", "ice_entries", "ice_entry"),
                              ("out", "ice_releases", "ice_exit")):
        steps = [n for w, n in events if w == word]
        assert r.total(count) == len(steps)
        assert int(r.t[f"{name}_n"][0]) == (steps[-1] if steps else -1)
        for axis in ("lon", "lat"):
            got = float(r.t[f"{name}_{axis}"][0])
            if steps:
                assert abs(got - r.t[axis][0, steps[-1] - 1]) * M <= 1e-3
            else:
                assert np.isnan(got)


# ---------------------------------------------------------------------------
# the switch sequence under a moving ice edge
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_res_ice, step_out, km_out, km_end, deferred",
                         [(1, 207, 92.20, 127.84, 0), (168, 211, 83.56, 114.88, 4)],
                         ids=["defaults", "residence"])
def test_moving_edge(tmp_path, n_res_ice, step_out, km_out, km_end, deferred):
    """An ice edge that advances to day 30 and then retreats passes a particle released in the
    water at 400 km: it freezes in at step 43 (day 10.75) at 446.44 km and is released at step
    207 (day 51.75) at 92.20 km, or, with ``N_res_ice = 168``, four deferred steps later at
    step 211 at 83.56 km.  Between the switches it moves with the ice (-0.10 m/s), before and
    after with the ocean (+0.05 m/s): the end is at 127.84 km (114.88 km).  Every step end
    has the state and the position of the reference, and the record of a switch step already
    carries the new pair.

    Red when: a release proposes ``RETIRED``; ``res > N_res_ice`` replaces ``>=``; the
    residence is not reset at a switch or not tested at a release; the lock follows the
    concentration of a stage or never locks; a release is not booked."""
    r = run(strip_case(tmp_path, **world_a(module={"counts": True, "N_res_ice": n_res_ice})))
    events = [("in", 43), ("out", step_out)]
    assert r.events() == events
    np.testing.assert_allclose([_km(r, 43), _km(r, step_out), _km(r, 240)],
                               [446.44, km_out, km_end], rtol=0, atol=MM)
    assert (r.status[0, 42], r.reason[0, 42]) == (SURFACED, FROZEN_IN)
    assert (r.status[0, step_out - 1], r.reason[0, step_out - 1]) == (ALIVE, NONE)
    _booked(r, events)
    assert r.total("ice_deferred_releases") == deferred
    assert (r.total("ice_deferred_entries"), r.total("ice_forced_releases")) == (0, 0)
    ref = reference(ramp(edge_a), x0=400.0 * KM, u_ocean=0.05, u_ice=-0.10, n_steps=240,
                    res_ice=n_res_ice)
    assert ref.events == events and ref.deferred_out == deferred
    np.testing.assert_array_equal(r.state[0], ref.state)
    np.testing.assert_allclose(r.x_km[0], ref.x / KM, rtol=0, atol=MM)


#: the first switches, the numbers of entries, releases, deferred entries and releases
ZIGZAG = {
    "chatter": ({"A_in": 0.40, "A_out": 0.40}, (1, 2, 7, 10, 15, 18), (31, 30, 0, 0)),
    "residence": ({"A_in": 0.40, "A_out": 0.40, "N_res_water": 8, "N_res_ice": 8},
                  (8, 18, 31, 42, 55, 66), (10, 10, 31, 50)),
    "hysteresis": ({"A_in": 0.40, "A_out": 0.15}, (1,), (1, 0, 0, 0)),
    "streaks": ({"A_in": 0.40, "A_out": 0.40, "n_in": 3, "N_out": 4}, (9, 13, 17, 21, 25, 29),
                (29, 29, 0, 0)),
}


@pytest.mark.parametrize("case", list(ZIGZAG))
def test_zigzag_edge(tmp_path, case):
    """An edge that swings by 30 km a day over a particle at rest: at the eight step ends of
    every two days the concentration is ``Y N N N N N Y Y`` (``Y``: at least 0.40).  With one
    shared threshold the particle switches 61 times; a residence of 8 steps leaves 10 entries
    and 10 releases and defers 31 and 50; thresholds 0.40 / 0.15 leave the one entry at step
    1; streaks of 3 and 4 give 29 and 29.  All switches are the reference's.

    Red when: ``n_in`` or ``N_out`` is ignored; the ice-free streak runs on in the water;
    ``res > N_res_water`` replaces ``>=``; the residence is not reset at a switch."""
    module, first, (n_in, n_out, defer_in, defer_out) = ZIGZAG[case]
    r = run(strip_case(tmp_path, **world_b(module={"counts": True, **module})))
    events = r.events()
    assert [n for _w, n in events[:6]] == list(first)
    assert [w for w, _n in events] == ["in", "out"] * n_out + ["in"] * (n_in - n_out)
    _booked(r, events)
    assert (r.total("ice_entries"), r.total("ice_releases")) == (n_in, n_out)
    assert (r.total("ice_deferred_entries"), r.total("ice_deferred_releases")) == (defer_in,
                                                                                  defer_out)
    names = {"A_in": "a_in", "A_out": "a_out", "n_in": "n_in", "N_out": "n_out",
             "N_res_water": "res_water", "N_res_ice": "res_ice"}
    ref = reference(ramp(edge_b), x0=541.0 * KM, u_ocean=0.0, u_ice=0.0, n_steps=240,
                    **{names[k]: v for k, v in module.items()})
    assert events == ref.events
    assert (defer_in, defer_out) == (ref.deferred_in, ref.deferred_out)


def test_shared_threshold_warns(tmp_path):
    """``A_in = A_out`` is accepted with a warning when the configuration is resolved.

    Red when: the warning is dropped."""
    from contextlib import redirect_stdout
    import io
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = strip_case(tmp_path, **world_b(module={"A_in": 0.40, "A_out": 0.40}, n_steps=1))
    with pytest.warns(UserWarning, match=r"A_in equals A_out \(0\.4\)"), \
            redirect_stdout(io.StringIO()):
        run_tracking(load_config(str(cfg)))


def test_switch_in_last_step(tmp_path):
    """The run of :func:`test_moving_edge` stopped after 43 steps: the entry of its last step
    is in the last record and booked (one entry, ``ice_entry_n = 43``, 446.44 km).

    Red when: a switch is booked at the step it began in (42)."""
    r = run(strip_case(tmp_path, **world_a(module={"counts": True}, n_steps=43)))
    assert r.events() == [("in", 43)]
    assert (r.status[0, -1], r.reason[0, -1]) == (SURFACED, FROZEN_IN)
    assert r.total("ice_entries") == 1 and int(r.t["ice_entry_n"][0]) == 43
    assert abs(float(r.t["ice_entry_lon"][0]) * M / KM - 446.44) <= MM


# ---------------------------------------------------------------------------
# conservation: every switch and every loss is booked once
# ---------------------------------------------------------------------------

#: a wide strip (x 0-1200 km, y -200-200 km) for particles with horizontal diffusion
WIDE = {"rows_km": tuple(range(-200, 201, 20))}
FAILURES = {"statistics": {
    "grids": {"g": {"lonlat": {"lon": [-1.0, 12.0, 1.0], "lat": [-3.0, 3.0, 1.0]}}},
    "items": [{"name": "f", "type": "failures", "by": ["cell"], "grid": "g"}]}}


def _cloud(n=300):
    """``n`` seeds in 350-450 km, -50-50 km (rows ``(x km, y km)``)."""
    rng = np.random.default_rng(20261221)
    return np.column_stack([rng.uniform(350.0, 450.0, n), rng.uniform(-50.0, 50.0, n)])


def _conserving(tmp, seeds, kh, *, max_age_days=None, sections=None, **module):
    more = {"time": {"max_age_days": max_age_days}} if max_age_days else {}
    return run(strip_case(tmp, **world_a(
        x0=seeds, ice_u=-0.05, kh=kh, mesh=WIDE, module={"counts": True, **module},
        sections={**(FAILURES if sections is None else sections), **more})))


def _mixed_seeds():
    """The cloud, one particle that leaves through the east edge, and two released at steps 50
    and 60, the second lost in its first step."""
    late = lambda x, step: (x, 0.0, 0.0, step * 6 * HOUR)
    return [(x, y, 0.0, 0.0) for x, y in _cloud()] + [late(1195.0, 0), late(380.0, 50),
                                                       late(1199.5, 60)]


def _transitions(r):
    """The nonzero transition counts of the ``failures`` item."""
    f = r.statistics().items["f"]
    assert int(np.asarray(f["outside"].values).sum()) == 0
    count = np.asarray(f["count"].values)
    names = [str(s) for s in f["transition"].values]
    per = count.sum(axis=tuple(i for i, d in enumerate(f["count"].dims) if d != "transition"))
    return {nm: int(c) for nm, c in zip(names, per) if c}


def _balance(r, initial):
    """After every step the numbers of particles in ice, in the water and in ``LANDFAST``
    (from the written statuses) equal the balance of the module's bookings: the released
    particles in their initial state, the entry and exit steps, and the losses at the step the
    particle's status ended.  Needs at most one entry and one exit per particle."""
    n_rec = r.status.shape[1]
    assert (r.t["ice_entries"] <= 1).all() and (r.t["ice_releases"] <= 1).all()
    steps = np.arange(1, n_rec + 1)
    done = lambda s: (np.where(s > 0, s, n_rec + 1)[:, None] <= steps).sum(axis=0)
    entered, left = done(r.t["ice_entry_n"]), done(r.t["ice_exit_n"])
    active = r.status != NOT_RELEASED
    # an exit or expiry in the release step has no active record before it
    gone = active & (r.state == OTHER)
    end = np.where(gone.any(axis=1), gone.argmax(axis=1) + 1, 0)
    from_ice, from_water = r.t["ice_to_other"], r.t["water_to_other"]
    np.testing.assert_array_equal(from_ice + from_water, (end > 0).astype(np.int32))
    lost = lambda which: done(np.where(which > 0, end, 0))
    released = active.sum(axis=0)
    start_ice = released if initial == ICE else 0 * released
    np.testing.assert_array_equal((r.state == ICE).sum(axis=0),
                                  start_ice + entered - left - lost(from_ice))
    np.testing.assert_array_equal((active & (r.state == WATER)).sum(axis=0),
                                  released - start_ice + left - entered - lost(from_water))
    np.testing.assert_array_equal(((r.status == BEACHED) & (r.reason == LANDFAST)).sum(axis=0), 0)
    assert r.total("other_to_water") == 0


@pytest.mark.parametrize("kh", [50.0, 0.0], ids=["diffusion", "no_diffusion"])
def test_conservation_released_in_water(tmp_path, kh):
    """303 particles released in the water, one of them at step 50 and one at step 60, over a
    full advance and retreat of the ice (ice -0.05 m/s): 301 freeze in and 301 are released
    again, two leave through the east edge from the water; ``failures`` counts the same two
    (``alive_to_outside``) and the same 301 changes in and out.
    The number of particles in each state is the balance of the bookings after every step.

    Red when: ``Kh`` moves particles in ice; a loss or a release is not booked; an activation is
    booked as a return to the water; ``res > N_res_water`` replaces ``>=`` (the particle that
    freezes in within its first step)."""
    r = _conserving(tmp_path, _mixed_seeds(), kh)
    assert r.status.shape == (303, 240)
    # the particle released at step 50 freezes in within its first step
    assert (r.status[301, :50] == NOT_RELEASED).all() and r.state[301, 50] == ICE
    assert (r.status[302, :60] == NOT_RELEASED).all() and r.status[302, 60] == OUTSIDE
    assert [r.total(n) for n in ("ice_entries", "ice_releases", "water_to_other",
                                 "ice_to_other", "ice_forced_releases")] == [301, 301, 2, 0, 0]
    assert ((r.state[:, -1] == WATER).sum(), (r.state[:, -1] == OTHER).sum()) == (301, 2)
    _balance(r, WATER)
    assert _transitions(r) == {"alive_to_outside": 2, "alive_to_surfaced": 301,
                               "surfaced_to_alive": 301}
    # in ice the particles move with the ice alone, with and without diffusion
    ice = (r.state[:, 1:-1] == ICE) & (r.state[:, :-2] == ICE)
    moved = np.diff(r.t["lon"][:, :-1], axis=1) * np.cos(np.deg2rad(r.t["lat"][:, :-2])) * M
    np.testing.assert_allclose(moved[ice], -0.05 * 6 * HOUR, rtol=0, atol=1e-3)
    np.testing.assert_array_equal(np.diff(r.t["lat"][:, :-1], axis=1)[ice], 0.0)


@pytest.mark.parametrize("kh", [50.0, 0.0], ids=["diffusion", "no_diffusion"])
def test_conservation_maximum_age(tmp_path, kh):
    """``max_age_days: 25`` (100 steps of 6 h).  One particle released in the water at 1000 km
    expires from the water.  Released in ice (``initial_state: ice``), one at 15.3 km drifts
    through the west edge in step 15 and one at 250 km expires from the ice; ``failures``
    counts them from ``SURFACED`` and nothing from ``ALIVE``.  An expiry is in the record of
    the step after the hundredth.

    Red when: a loss is not booked; a ``SURFACED`` particle never expires; the bookings are
    compared with the state after the expiry."""
    r = _conserving(tmp_path / "water", [(1000.0, 0.0)], kh, max_age_days=25)
    assert _first(r, EXPIRED, NONE) == 101
    assert [r.total(n) for n in ("ice_entries", "ice_releases", "water_to_other",
                                 "ice_to_other")] == [0, 0, 1, 0]
    _balance(r, WATER)
    assert _transitions(r) == {"alive_to_expired": 1}

    r = _conserving(tmp_path / "ice", [(15.3, 0.0), (250.0, 0.0)], kh, max_age_days=25,
                    initial_state="ice")
    assert (r.state[0, :14] == ICE).all() and r.status[0, 14] == OUTSIDE
    assert (r.state[1, :100] == ICE).all() and r.status[1, 100] == EXPIRED
    assert [r.total(n) for n in ("ice_entries", "ice_releases", "water_to_other",
                                 "ice_to_other")] == [0, 0, 0, 2]
    _balance(r, ICE)
    assert _transitions(r) == {"surfaced_to_outside": 1, "surfaced_to_expired": 1}


def test_leg_summary_line(tmp_path):
    """With ``counts: true`` the run log ends with the sums of the switch counts; without it no
    such line is printed.

    Red when: the line is dropped, or printed for a run without counts."""
    lines = lambda r: [ln for ln in r.log.splitlines() if ln.startswith("sea_ice: entries")]
    r = _conserving(tmp_path / "on", _mixed_seeds(), 50.0, sections={})
    assert lines(r) == ["sea_ice: entries 301, releases 301, forced 0, deferred in 0, "
                        "deferred out 0"]
    r = _conserving(tmp_path / "off", _mixed_seeds(), 50.0, sections={}, counts=False)
    assert lines(r) == [] and "ice_entries" not in r.t


# ---------------------------------------------------------------------------
# LANDFAST inside the ice state
# ---------------------------------------------------------------------------

DAYS = range(41)
#: ice speed 0.05 m/s, slow (0.005) on days 11-20, or slow from day 11 on
BREAKS_OUT = [0.05 if d <= 10 or d > 20 else 0.005 for d in DAYS]
STAYS_SLOW = [0.05 if d <= 10 else 0.005 for d in DAYS]
PACKED = [0.95 if d <= 30 else 0.10 for d in DAYS]
MELTS = [0.95 if d <= 30 else 0.0 for d in DAYS]
#: automatic resuspension beside the module: it must leave LANDFAST alone
RESUSPENDS = {"numerics": {"beaching": {"enabled": True, "criteria": ["on_failure"],
                                        "resuspension": "auto"}}}


def _landfast(tmp, ice_u, conc=PACKED, *, gate="none", mesh=None, **kw):
    module = {"landfast": True, "landfast_gate": gate, "n_fast": 3, "release_steps": 1,
              **kw.pop("module", {})}
    return run(strip_case(tmp, **world_g(ice_u, conc, module=module,
                                         mesh={"x_km": (0.0, 300.0), **(mesh or {})}, **kw)))


def _landfast_steps(r):
    """The step of the first ``LANDFAST`` record, of the return to ``FROZEN_IN`` after it and
    of the release to the water."""
    held = _first(r, BEACHED, LANDFAST)
    back = _first(r, SURFACED, FROZEN_IN, after=held) if held else None
    return held, back, _first(r, ALIVE, NONE)


def test_landfast_breaks_out_to_ice(tmp_path):
    """Slow, packed ice on days 11-20: held at step 13, back to ``SURFACED`` / ``FROZEN_IN``
    (not to the water) at step 21 when the ice moves again, released to the water at step 31
    at 189.64 km; automatic resuspension beside it does not touch the held particle.  One
    entry and one exit of ``LANDFAST``, one release, no entry from the water.

    Red when: the break-out goes to the water; resuspension releases ``LANDFAST``."""
    r = _landfast(tmp_path, BREAKS_OUT, sections=RESUSPENDS)
    assert _landfast_steps(r) == (13, 21, 31)
    assert (r.status[0, 12:20] == BEACHED).all() and (r.reason[0, 12:20] == LANDFAST).all()
    assert np.ptp(r.t["lon"][0, 12:20]) == 0.0
    assert abs(_km(r, 31) - 189.64) <= MM
    assert [r.total(n) for n in ("landfast_entries", "landfast_exits", "ice_entries",
                                 "ice_releases", "ice_forced_releases")] == [1, 1, 0, 1, 0]
    assert int(r.t["landfast_first_n"][0]) == 13


@pytest.mark.parametrize("sudden", [False, True], ids=["thresholds", "forced"])
def test_landfast_released_at_anchor(tmp_path, sudden):
    """Ice that stays slow holds the particle from step 13 at 146.44 km; it is released there
    at step 31, by the concentration (0.10 from day 31), or, when the ice is gone at once and
    ``N_res_ice = 100`` forbids a release, because its anchor has no ice node left (one forced
    release, none deferred).

    Red when: a forced release waits for the residence, is not proposed for a held particle,
    or is not booked."""
    r = (_landfast(tmp_path, STAYS_SLOW, MELTS, module={"N_res_ice": 100}) if sudden
         else _landfast(tmp_path, STAYS_SLOW))
    assert _landfast_steps(r) == (13, None, 31)
    np.testing.assert_allclose(r.x_km[0, 12:31], 146.44, rtol=0, atol=MM)
    assert [r.total(n) for n in ("landfast_entries", "landfast_exits", "ice_releases",
                                 "ice_forced_releases", "ice_deferred_releases")] == [
        1, 1, 1, int(sudden), 0]


@pytest.mark.parametrize("gate, mesh, held", [
    ("depth", {"bed": 20.0}, True), ("depth", {"bed": 40.0}, False),
    ("coastal_element", {"rows_km": (-1.0, 1.0)}, True), ("coastal_element", {}, False)],
    ids=["depth_20m", "depth_40m", "every_element_coastal", "no_coastal_element"])
def test_landfast_gate(tmp_path, gate, mesh, held):
    """The gate: over a bed of 20 m (``depth_max`` 25 m), or on a strip one cell wide where
    every element is coastal, the particle is held at step 13; over 40 m, or in the inner row
    of a wider strip, never, and it is released while drifting at step 31 at 154.216 km.

    Red when: the gate is ignored."""
    r = _landfast(tmp_path, STAYS_SLOW, gate=gate, mesh=mesh)
    assert _landfast_steps(r) == ((13, None, 31) if held else (None, None, 31))
    assert abs(_km(r, 31) - (146.44 if held else 154.216)) <= MM
    assert r.total("landfast_entries") == r.total("landfast_exits") == int(held)


# ---------------------------------------------------------------------------
# no ice left to ride
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator, layout, n_res_ice, step, km, forced, deferred", [
    ("euler", "node", 100, 7, 125.92, 1, 1), ("euler", "node", 1, 6, 125.92, 0, 0),
    ("rk4", "node", 100, 6, 121.6, 1, 0), ("rk4", "elem", 100, 6, 121.6, 1, 0)],
    ids=["euler_forced", "euler_threshold", "rk4_fused", "rk4_unfused"])
def test_release_without_ice(tmp_path, integrator, layout, n_res_ice, step, km, forced, deferred):
    """Ice at 0.05 m/s that is gone from day 6 on (daily steps).  Euler with ``N_res_ice =
    100``: the release wanted at step 6 is deferred, step 7 finds no ice node and releases the
    particle where it was, at 125.92 km; with ``N_res_ice = 1`` it is released at step 6 by
    the concentration.  RK4: the last stage of step 6 finds none, so the step is taken back and
    the particle released at its start, 121.6 km (not 125.2 km), through the fused and the
    unfused step alike.

    Red when: a forced release waits for the residence; the step with a stage without ice is
    not taken back."""
    conc = [1.0 if d <= 5 else 0.0 for d in range(12)]
    r = run(strip_case(tmp_path, **world_g([0.05] * 12, conc, integrator=integrator,
                                           layout=layout, module={"N_res_ice": n_res_ice})))
    assert r.events(first=ICE) == [("out", step)]
    np.testing.assert_allclose(r.x_km[0, step - 1:], km, rtol=0, atol=MM)
    assert abs(_km(r, step - 1) - (100.0 + 4.32 * (step - 1))) <= MM
    assert [r.total(n) for n in ("ice_releases", "ice_forced_releases",
                                 "ice_deferred_releases")] == [1, forced, deferred]
    fused = [ln for ln in r.log.splitlines() if "steps per family" in ln]
    assert len(fused) == 1 and ("unfused" in fused[0]) == (layout == "elem" or
                                                            integrator == "euler"), fused


# ---------------------------------------------------------------------------
# depth
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("z_release, z", [(None, (0.0, 0.0, 0.0, 0.0, 8.64, 17.28)),
                                          (5.0, (0.0, 0.0, 0.0, 5.0, 13.64, 22.28))],
                         ids=["surface", "z_release"])
def test_release_depth(tmp_path, z_release, z):
    """A 3-D run with a downward ocean velocity of 1e-4 m/s (8.64 m a day): the particle in ice
    stays at the surface, is released at step 4 at ``z = 0`` (or ``z_release = 5`` m) and then
    sinks 8.64 m per step.

    Red when: ``z_release`` is ignored; the column moves a particle in ice."""
    conc = [0.9 if d <= 3 else 0.05 for d in range(8)]
    module = {} if z_release is None else {"z_release": z_release}
    r = run(strip_case(tmp_path, **world_g(
        [0.0] * 8, conc, x0=[(100.0, 0.0, 0.0)], n_steps=6, ocean_w=1.0e-4, module=module,
        mesh={"x_km": (0.0, 300.0), "levels": (0.0, 10.0, 20.0, 50.0, 100.0)})))
    assert r.events(first=ICE) == [("out", 4)]
    np.testing.assert_allclose(r.t["z"][0], z, rtol=0, atol=1e-9)
    assert (r.t["z"][0, :3] == 0.0).all()
    assert r.attrs["sea_ice_z_entrain"] == 10.0


# ---------------------------------------------------------------------------
# the rotated sphere
# ---------------------------------------------------------------------------

#: 0-4 degrees by 1 S - 1 N in the rotated frame, elements of 0.25 degrees
DEG = M / KM
ROTATED = {"rotated": True, "x_km": (0.0, 4.0 * DEG), "dx_km": 0.25 * DEG,
           "rows_km": tuple((-1.0 + 0.25 * k) * DEG for k in range(9))}


def _rotated(tmp, lon, lat, **kw):
    """Ten daily RK2 steps from the rotated ``(lon, lat)``: ocean 0.2 m/s, ice 0.1 m/s along the
    rotated parallels; ice (0.9) east of 1.5 degrees, for ``south=False`` only north of
    0.25 S."""
    south = kw.pop("south", True)

    def conc(t, x, y):
        return np.where((x >= 1.5 * M - 1.0) & (south | (y >= -0.25 * M - 1.0)), 0.9, 0.0)

    args = dict(x0=[(lon * DEG, lat * DEG)], n_steps=10, dt=DAY, ocean_u=0.2, ice_u=0.1,
                conc=conc, mesh=ROTATED)
    args.update(kw)
    return run(strip_case(tmp, **args))


def test_rotated_entry_is_geographic(tmp_path):
    """On a mesh rotated as FESOM2's, a particle at the rotated (1, 0) moves 0.155508 degrees a
    day with the ocean, freezes in at step 3 at the rotated longitude 1.466523 and then moves
    0.077754 degrees a day: 2.010799 after ten steps.  The entry is booked in geographic
    coordinates, (-38.481768, -14.994971).

    Red when: the booking takes the position in the rotated frame."""
    r = _rotated(tmp_path, 1.0, 0.0)
    assert r.events() == [("in", 3)]
    lon_r, lat_r = to_rotated(r.t["lon"][0], r.t["lat"][0])
    np.testing.assert_allclose(np.diff(lon_r), [0.155508] * 2 + [0.077754] * 7, rtol=0, atol=1e-6)
    np.testing.assert_allclose(lon_r[[2, 9]], [1.466523, 2.010799], rtol=0, atol=1e-6)
    np.testing.assert_allclose(lon_r[9], 1.0 + (3 * 0.2 + 7 * 0.1) * DAY / M, rtol=0, atol=1e-8)
    np.testing.assert_allclose(lat_r, 0.0, atol=1e-8)
    entry = (float(r.t["ice_entry_lon"][0]), float(r.t["ice_entry_lat"][0]))
    np.testing.assert_allclose(entry, (-38.481768, -14.994971), rtol=0, atol=1e-6)
    np.testing.assert_allclose(entry, to_geographic(1.0 + 0.6 * DAY / M, 0.0), rtol=0, atol=1e-8)


def test_rotated_diffusion_in_water_only(tmp_path):
    """``Kh = 100`` m2/s on the rotated sphere: a particle released in ice keeps the bits of the
    run without diffusion; one in the water has those of the run without the module, and is
    moved by the diffusion.

    Red when: the kick acts on particles in ice, or is not undone completely."""
    ice = {"initial_state": "ice"}
    a = _rotated(tmp_path / "ice0", 2.0, 0.5, south=False, module=ice)
    b = _rotated(tmp_path / "ice100", 2.0, 0.5, south=False, module=ice, kh=100.0)
    assert (b.state == ICE).all()
    _same_tracks(a, b)
    a = _rotated(tmp_path / "off", 0.25, -0.75, south=False, sea_ice=False, kh=100.0)
    b = _rotated(tmp_path / "on", 0.25, -0.75, south=False, kh=100.0)
    assert (b.state == WATER).all()
    _same_tracks(a, b)
    still = _rotated(tmp_path / "still", 0.25, -0.75, south=False)
    assert abs(still.t["lat"][0, -1] - b.t["lat"][0, -1]) * M > 100.0


# ---------------------------------------------------------------------------
# beside windage and statistics
# ---------------------------------------------------------------------------

def test_windage_moves_water_particles_only(tmp_path):
    """``windage`` (3 % of a 10 m/s wind) beside two-state ice is accepted.  Particles in ice
    have the bits of the run without windage; a particle in the water has those of the windage
    run without sea ice up to its entry at step 6 (0.45 at day 1.5) and then moves with the
    ice alone, -0.10 m/s.

    Red when: the pair is refused as it is for pure ice; the term reaches a particle in ice."""
    from tests._surface_drift_synth import WIND_ROLES, stream, wind_file
    tmp_path.mkdir(parents=True, exist_ok=True)
    wind = wind_file(tmp_path / "wind.nc", np.arange(17) * 6 * HOUR, 10.0, 0.0, lon=np.arange(-1.0, 13.0),
                     lat=np.arange(-1.0, 2.0))
    windy = {"streams": {"atmos": stream(wind, WIND_ROLES)},
             "modules": {"windage": {"stream": "atmos", "wind_factor": 0.03}}}

    def go(name, **kw):
        return run(strip_case(tmp_path / name, **world_a(**{
            "times": daily(5), "n_steps": 16, "mesh": {"x_km": (0.0, 600.0)}, "conc": 0.9, **kw})))

    frozen = {"module": {"initial_state": "ice"}}
    a, b = go("ice_calm", **frozen), go("ice_wind", **frozen, **windy)
    assert (b.state == ICE).all()
    _same_tracks(a, b)

    late = lambda t, x, y: 0.0 if t < 1.5 * DAY else 0.9
    w, only = go("water_wind", conc=late, **windy), go("wind_only", sea_ice=False, **windy)
    assert w.events() == [("in", 6)]
    _same_tracks(w, only, slice(0, 6))
    np.testing.assert_allclose(np.diff(w.x_km[0, :6]), 0.35 * 6 * HOUR / KM, rtol=0, atol=MM)
    np.testing.assert_allclose(np.diff(w.x_km[0, 5:]), -0.10 * 6 * HOUR / KM, rtol=0, atol=MM)


def test_statistics_of_landfast(tmp_path):
    """The run of :func:`test_landfast_breaks_out_to_ice` with statistics.  ``failures`` counts
    its break-out as ``beached_to_surfaced`` once.  The end record holds ``beached`` with the
    reason ``LANDFAST`` at step 13 in a run stopped after step 15, and is cleared by the
    break-out at step 21 in a run of 25 steps; a particle that freezes in from the water never
    sets it.

    Red when: the transition is missing; the break-out goes to the water."""
    stats = {"statistics": {**FAILURES["statistics"], "end_record": True}}
    rows = {}
    for n in (15, 25, 40):
        r = _landfast(tmp_path / f"n{n}", BREAKS_OUT, n_steps=n, sections=stats)
        s = r.statistics()
        t = s.table("_set")
        code = int(t["end_status"].values[0])
        rows[n] = (int(t["end_n"].values[0]), list(s.attrs["end_status_codes"])[code] if code
                   else None, int(t["end_reason"].values[0]), int(t["resuspensions"].values[0]))
        got = _transitions(r)
        assert got.get("beached_to_surfaced", 0) == (0 if n == 15 else 1), got
        assert got.get("beached_to_alive", 0) == 0
    assert rows == {15: (13, "beached", LANDFAST, 0), 25: (-1, None, NONE, 1),
                    40: (-1, None, NONE, 1)}

    r = run(strip_case(tmp_path / "freeze", **world_a(n_steps=60, sections=stats)))
    assert r.events() == [("in", 43)]
    t = r.statistics().table("_set")
    assert (int(t["end_n"].values[0]), int(t["end_status"].values[0]),
            int(t["resuspensions"].values[0])) == (-1, 0, 0)
    assert _transitions(r) == {"alive_to_surfaced": 1}


# ---------------------------------------------------------------------------
# two clocks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shift_days, ice_clock, step", [
    (0, {"time_stamp": "start", "time_window": "calendar_day"}, 22),
    (1, {"time_stamp": "start", "time_window": "calendar_day"}, 26),
    (0, {"time_averaging": "instant"}, 20)], ids=["placed", "one_day_later", "stamps_as_instants"])
def test_ice_stream_own_clock(tmp_path, shift_days, ice_clock, step):
    """Daily means of the ocean stamped at the end of their day and of the ice stamped at its
    start (``time_stamp: start``, ``time_window: calendar_day``): both sit at noon.  The
    concentration of the day centred at ``d`` is ``0.105 + 0.05 (d - 10)``, so 0.40 is reached
    at day 15.9; from noon of day 10 the entry is at step 22 (day 16), at 423.76 km, as in the
    reference on the placed times.  Ice stamped one day later moves it by 4 steps of 6 h, and
    the stamps read as instants would give it two steps early.

    Red when: the stream is read at its raw stamps."""
    ice_times = daily(18, first=8 + shift_days)

    def conc(t, x, y):
        return 0.105 + 0.05 * (t / DAY + 0.5 - 10.0 - shift_days)

    r = run(strip_case(tmp_path, **world_a(
        n_steps=36, times=daily(14, first=11), clock={"time_averaging": "mean"}, conc=conc,
        ice_times=ice_times, ice_clock=ice_clock, mesh={"x_km": (0.0, 600.0)})))
    assert r.events() == [("in", step)]
    assert int(r.t["ice_entry_n"][0]) == step
    assert abs(_km(r, step) - (400.0 + 1.08 * step)) <= MM
    assert abs(_km(r, 36) - (400.0 + 1.08 * step - 2.16 * (36 - step))) <= MM
