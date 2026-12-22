"""Counters and summaries of a step in which two things happen to one particle.

A particle can meet a rule of the sea-ice module in the same step in which something else takes
it: its mortality (``modules.bgc_traits``) or the coast (``numerics.beaching``); and a particle
frozen in passes over a wave product that has no values under the ice.  The counters and the
summaries then hold what happened, not what a kernel proposed.  Full runs on the equatorial strip
of ``tests/_ice_strip.py`` (100 km, daily steps, fields given by place and day) and of the oil box
of ``tests/_oil_case.py``; every expected number follows by hand from the fields.
"""
from __future__ import annotations

import numpy as np
import pytest
import yaml

from tests import _oil_case as oc
from tests import _resume_helpers as rh
from tests import _surface_drift_synth as sd
from tests._ice_strip import (ALIVE, BEACHED, DAY, FROZEN_IN, KM, LANDFAST, M, NONE, SURFACED, Run,
                              daily, pure_case, run, strip_case)

RETIRED, ICE_ABSENT, MORTALITY = 8, 5, 7
STRIP = {"x_km": (0.0, 100.0)}


@pytest.fixture(scope="module", autouse=True)
def _shared_drivers(tmp_path_factory):
    """The generated drivers of the file's runs in one folder, so equal ones compile once."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _mortality(step):
    """``modules.bgc_traits`` with a weight of 1 that falls below 0.5 at the end of ``step``."""
    return {"m0": float(np.log(2.0) / ((step - 0.5) * DAY)), "n0": 1.0, "retire_below": 0.5}


def _cut_and_resumed(cfg, tmp, cuts) -> Run:
    """The run of ``cfg`` again in ``tmp``, stopped after the global steps ``cuts`` and resumed."""
    tmp.mkdir()
    doc = yaml.safe_load(cfg.read_text())
    doc["data"]["output_path"] = str(tmp / "out.nc")
    (tmp / "config.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    assert rh.jobs(tmp / "config.yaml", cuts) == [75] * len(cuts) + [0]
    return Run(tmp)


def _uncut(cfg) -> Run:
    """The run of ``cfg`` in one job of the resume mode (it leaves a checkpoint)."""
    assert rh.jobs(cfg, ()) == [0]
    return Run(cfg.parent)


def _restart_names(folder):
    (path,) = folder.glob("*_restart.nc")
    return {n[len("restart_extra_"):] for n in rh.read_store(path)[1]
            if n.startswith("restart_extra_")}


# ---------------------------------------------------------------------------
# steps without a Stokes drift sample
# ---------------------------------------------------------------------------

def test_missing_waves_not_counted_in_ice(tmp_path):
    """Six daily steps at rest.  East of 50 km the wave product has no values, and there the ice
    covers 90 % until day 3 and 5 % from day 4 on.  The particle at 70 km starts step 1 in the
    water (counted), is frozen in from the end of step 1 to that of step 4 (the steps 2, 3 and 4
    move it with the ice: not counted) and starts the steps 5 and 6 in the water again (counted):
    3.  The one at 20 km always has waves: 0.

    Changes of the source that turn it red: a frozen-in particle counted (6); the reason of the
    step end, or none, handed to the kernel (4 or 6)."""
    lon = np.arange(-20.0, 121.0, 5.0) * KM / M
    waves = sd.wave_file(
        tmp_path / "waves.nc", daily(7), 0.0, 0.0, lon=lon, lat=np.arange(-0.5, 0.51, 0.1),
        masks={name: lambda t, x, y: x >= 50.0 * KM / M for name in ("ust0", "vst0")})
    r = run(strip_case(
        tmp_path, x0=[(70.0, 0.0), (20.0, 0.0)], n_steps=6, dt=DAY, mesh=STRIP,
        conc=lambda t, x, y: np.where(x > 45.0 * KM, 0.9 if t < 3.5 * DAY else 0.05, 0.0),
        streams={"waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})},
        modules={"stokes": {"stream": "waves", "max_forcing_interval_h": 24}}))
    pairs = list(zip(r.status[0].tolist(), r.reason[0].tolist()))
    assert pairs == [(SURFACED, FROZEN_IN)] * 3 + [(ALIVE, NONE)] * 3
    assert (r.status[1] == ALIVE).all()
    assert r.t["stokes_missing_steps"].tolist() == [3, 0]


def test_missing_waves_counted_on_a_slick(tmp_path):
    """An oil slick (``SURFACED`` / ``SURFACE_HIT``) under 90 % of ice, which moves it with the ice
    alone (``ice_ramp``), over a wave product without values: each of the four steps is counted.

    Change of the source that turns it red: every ``SURFACED`` particle left out."""
    files = oc.box(tmp_path / "files", hours=1, three_d=False)
    sd.wave_file(files.waves, sd.hourly(2), 0.08, 0.06, 1.2, 5.0, period_name="tp", **oc.GRID,
                 masks={"ust0": lambda t, x, y: x > 0.0, "vst0": lambda t, x, y: x > 0.0})
    oil = {"temp_var": "temp", "salt_var": "salt", "f_max": 0.6, "seed": 7, "rho_kgm3": 890.0,
           "mu_pas": 0.08, "sigma_ow": 0.025, "pct_d": 18.0, "atmos_stream": "atmos",
           "ice_ramp": True, "ice_stream": "ice", "stokes_attribution": "fitted_without_stokes"}
    cfg = oc.spill_config(
        tmp_path / "run", files, [(4.5, 4.5)], oil, n_steps=4,
        others={"stokes": {"stream": "waves"}},
        aux={**oc.streams(files, "atmos"), "ice": oc.add_ice(tmp_path, files, 0.9, 0.2, hours=1),
             "waves": sd.stream(files.waves, {"ust0": "ust0", "vst0": "vst0"})})
    oc.tracked(cfg)
    t = oc.arrays(cfg.parent / "out.nc")
    assert (t["status"] == SURFACED).all() and (t["failure_reason"] == 3).all()
    assert t["stokes_missing_steps"].tolist() == [4]


# ---------------------------------------------------------------------------
# mode: pure, an ice end or a LANDFAST entry and the mortality in one step
# ---------------------------------------------------------------------------

#: the concentration by day at the five particles (10, 30, 50, 70 and 90 km)
PLACES = ((0.95, 0.5, 0.95, 0.95, 0.95, 0.95),       # packed for the third time at step 4
          (0.95, 0.95, 0.95, 0.95, 0.95, 0.95),      # ... at step 3 (n_fast = 3)
          (0.5, 0.5, 0.5, 0.10, 0.10, 0.10),         # ice-free for the second time at step 4
          (0.5, 0.5, 0.10, 0.12, 0.12, 0.12),        # ... at step 3 (min_ice_free_steps = 2)
          (0.5, 0.5, 0.5, 0.0, 0.0, 0.0))            # no ice node left during step 4


def _places(t, x, y):
    day = int(round(t / DAY))
    return np.choose(np.clip((x // (20.0 * KM)).astype(int), 0, 4), [p[day] for p in PLACES])


def _pure(tmp, diagnostics, retire, **kw):
    module = {"landfast": True, "landfast_gate": "none", "n_fast": 3, "min_ice_free_steps": 2,
              "diagnostics": diagnostics}
    return pure_case(tmp, u=0.0, conc=_places, thickness=1.5 if diagnostics else None,
                     module=module, x0=[(x, 0.0) for x in (10.0, 30.0, 50.0, 70.0, 90.0)],
                     n_steps=5, dt=DAY, mesh=STRIP, integrator="euler",
                     sections={"modules": {"bgc_traits": _mortality(4)}} if retire else None, **kw)


@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize("retire", [True, False], ids=["mortality", "alone"])
def test_pure_end_and_entry_are_the_outcome(tmp_path, diagnostics, retire):
    """Five particles at rest whose mortality comes at the end of step 4.  In that step the first
    completes the slow, packed steps of ``LANDFAST``, the third the ice-free ones of an ice end, and
    the fifth finds no ice node: all three are ``RETIRED`` / ``MORTALITY``, without an entry and
    without an ice end.  The second became ``LANDFAST`` and the fourth lost its ice at step 3, which
    stays recorded: the entry is one entry, though the particle then holds the status.  Without the
    mortality the same five are recorded at the steps 4, 3, 4, 3 and 3 (the start of step 4).

    Changes of the source that turn it red: the end or the entry booked from the proposal; an end
    booked for every retirement; an entry counted in every ``LANDFAST`` step; an all-masked end
    stamped at the step end."""
    r = run(_pure(tmp_path, diagnostics, retire))
    held, gone = (BEACHED, LANDFAST), (RETIRED, ICE_ABSENT)
    end = ([(RETIRED, MORTALITY), held, (RETIRED, MORTALITY), gone, (RETIRED, MORTALITY)] if retire
           else [held, held, gone, gone, gone])
    assert list(zip(r.status[:, 3].tolist(), r.reason[:, 3].tolist())) == end
    assert list(zip(r.status[1:4:2, 2].tolist(), r.reason[1:4:2, 2].tolist())) == [
        held, gone]
    none = retire
    assert r.t["landfast_entries"].tolist() == [0 if none else 1, 1, 0, 0, 0]
    assert r.t["landfast_first_n"].tolist() == [-1 if none else 4, 3, -1, -1, -1]
    lon = np.array([10.0, 30.0]) * KM / M
    np.testing.assert_allclose(r.t["landfast_first_lon"], [np.nan if none else lon[0], lon[1],
                                                           np.nan, np.nan, np.nan], atol=1e-12)
    np.testing.assert_allclose(r.t["landfast_first_lat"], [np.nan if none else 0.0, 0.0, np.nan,
                                                           np.nan, np.nan], atol=1e-12)
    assert r.t["ice_end_n"].tolist() == [-1, -1, -1 if none else 4, 3, -1 if none else 3]
    assert r.t["ice_end_kind"].tolist() == [0, 0, 0 if none else 1, 1, 0 if none else 2]
    np.testing.assert_allclose(r.t["ice_end_conc"], [np.nan, np.nan, np.nan if none else 0.10, 0.12,
                                                     np.nan if none else 0.0], atol=1e-12)
    if diagnostics:                 # the thickness at the end stands where the end does
        np.testing.assert_array_equal(np.isfinite(r.t["ice_thick_end"]), r.t["ice_end_n"] >= 0)


def test_pure_end_and_entry_resumed(tmp_path):
    """The run above stopped after the steps 3 and 4 (a ``LANDFAST`` particle in the first
    checkpoint, the outcomes of step 4 in the second) and resumed equals the uncut one bit for bit.

    Change of the source that turns it red: the entry judged by the first step of a job."""
    whole = _uncut(_pure(tmp_path / "whole", True, True))
    _cut_and_resumed(whole.folder / "config.yaml", tmp_path / "cut", (2, 3))
    rh.assert_runs_equal(tmp_path / "cut", whole.folder, label="cut")


# ---------------------------------------------------------------------------
# mode: two_state, a switch that waits and another outcome in one step
# ---------------------------------------------------------------------------

COUNTS = ("ice_deferred_entries", "ice_deferred_releases", "ice_entries", "ice_releases",
          "water_to_other", "ice_to_other")


def _waiting(tmp, start, event):
    """A particle in the state ``start`` whose switch waits for a residence of 5 steps."""
    criterion = {"shallow": "depth", "boundary": "on_failure"}.get(event)
    more = {"modules": {"bgc_traits": _mortality(3)}} if event == "mortality" else {}
    if criterion:
        more = {"numerics": {"beaching": {"enabled": True, "criteria": [criterion],
                                          "depth_min": 10.0, "resuspension": "never"}}}
    return strip_case(
        tmp, x0=70.0 if event == "boundary" else 20.0, n_steps=6, dt=DAY, integrator="euler", ocean_u=0.15, ice_u=0.15,
        conc=0.9 if start == "water" else 0.05, sections=more,
        mesh={**STRIP, "bed": lambda x, y: np.where(x > 50.0 * KM, 5.0, 100.0)},
        module={"counts": True, "N_res_water": 5, "N_res_ice": 5, "initial_state": start})


@pytest.mark.parametrize("start, event, last, deferred", [
    ("water", "mortality", (RETIRED, MORTALITY), 2), ("water", "shallow", (BEACHED, NONE), 2),
    ("water", "boundary", (BEACHED, NONE), 2), ("ice", "boundary", (BEACHED, NONE), 2),
    ("water", "alone", None, 4), ("ice", "alone", None, 4)])
def test_waiting_switch_counts_while_it_waits(tmp_path, start, event, last, deferred):
    """A particle in the water under 90 % of ice, or frozen in under 5 %, drifts 12.96 km a day
    and waits for the fifth step in its state to switch.  Step 3 retires it, or takes it into
    shallow water or over the edge of the mesh at 100 km, where it strands: it has waited 2 steps,
    and the third is one change from the water (or the ice) to another state.  With none of these
    it waits 4 steps and switches at step 5.

    Changes of the source that turn it red: the waiting counted from the state at the step start
    (3); a waiting release counted for a particle in the water."""
    r = run(_waiting(tmp_path, start, event))
    other = event != "alone"
    if other:
        assert (r.status[0, 2], r.reason[0, 2]) == last
    want = dict.fromkeys(COUNTS, 0)
    enters = start == "water"
    want["ice_deferred_entries" if enters else "ice_deferred_releases"] = deferred
    want[("water_to_other" if enters else "ice_to_other") if other else
         ("ice_entries" if enters else "ice_releases")] = 1
    assert {name: r.total(name) for name in COUNTS} == want
    assert (f"deferred in {want['ice_deferred_entries']}, deferred out "
            f"{want['ice_deferred_releases']}") in r.log


@pytest.mark.parametrize("start", ["water", "ice"])
def test_waiting_switch_resumed(tmp_path, start):
    """The run that strands at the edge of the mesh, stopped after the steps 2 and 3 and
    resumed, equals the uncut one bit for bit; the flag of the waiting switch, a value of one step, is in no checkpoint and in no output.

    Change of the source that turns it red: the flag kept in the checkpoint."""
    whole = _uncut(_waiting(tmp_path / "whole", start, "boundary"))
    _cut_and_resumed(whole.folder / "config.yaml", tmp_path / "cut", (1, 2))
    rh.assert_runs_equal(tmp_path / "cut", whole.folder, label="cut")
    names = _restart_names(whole.folder)
    assert {"ice_deferred_entries", "ice_deferred_releases"} <= names
    assert not {"ice_deferred", "ice_forced"} & (names | set(whole.t))
