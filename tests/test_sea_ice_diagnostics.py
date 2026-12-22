"""The sampled sea-ice diagnostics (``diagnostics: true``) through configured runs, both modes.

Time in ice, smallest concentration and largest thickness along the track, and in ``mode: pure``
the samples at the release and at the ice end.  The ice fields are uniform in space, so every
expected value is the value of the field at a known step end; the thickness comes from its own
variable or from the volume per area divided by the concentration.  Full runs on the equatorial
strip of ``tests/_ice_strip.py`` (in pure mode the ice is the run's primary field).
"""
from __future__ import annotations

import numpy as np
import pytest

from tests._ice_strip import (ALIVE, BEACHED, DAY, FROZEN_IN, ICE, KM, NONE, OUTSIDE, SURFACED,
                              WATER, by_day, pure_case, run, strip_case)

RETIRED, ICE_ABSENT = 8, 5
MODES = ("pure", "two_state")
STRIP = {"x_km": (0.0, 100.0)}


@pytest.fixture(scope="module", autouse=True)
def _shared_drivers(tmp_path_factory):
    """The generated drivers of the file's runs in one folder, so equal ones compile once."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


def _in_ice(tmp, mode, *, u, conc, source="thickness", thick, module=None, **kw):
    """A run that starts in ice in ``mode``, moving with ``u``; ``thick`` is the thickness or,
    with ``source='volume'``, the volume per area."""
    kw = {"integrator": "euler", "mesh": STRIP, "x0": 40.0, source: thick, **kw}
    module = {"diagnostics": True, **dict(module or {})}
    if mode == "pure":
        return run(pure_case(tmp, u=u, conc=conc, module=module, **kw))
    return run(strip_case(tmp, ice_u=u, conc=conc, module={
        "initial_state": "ice", "backward": "symmetric", "thickness_source": source, **module},
        **kw))


def _conc(t, x, y):
    return 0.9 - 0.01 * t / DAY


def _thick(t, x, y):
    return 1.0 + 0.1 * t / DAY


def _volume(t, x, y):
    return _thick(t, x, y) * _conc(t, x, y)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("source", ["thickness", "volume"])
@pytest.mark.parametrize("time_dir", [1, -1], ids=["forward", "backward"])
def test_uniform_fields(tmp_path, mode, source, time_dir):
    """Daily records ``h = 1 + 0.1 d`` m and ``A = 0.9 - 0.01 d``, 20 Euler steps of 6 h in ice:
    432 000 s in ice, forward to day 5 the largest thickness 1.5 m and the smallest
    concentration 0.85, the same from the volume ``h A``.  Backward from day 5 the step ends are
    the days 4.75 ... 0: 0.8525 and 1.475 m; from the volume 1.25725 / 0.8525 m, because the
    volume is linear between the records and its ratio to the concentration is not.  In pure mode
    the samples at the release are those of the first step's start.

    Red when: the time counts steps of ``-dt`` backward; the volume is not divided by the
    concentration, or divided before the blend in time; the sample at the release is missing for
    a particle released at step 0."""
    r = _in_ice(tmp_path, mode, u=0.05, conc=_conc, source=source, n_steps=20, time_dir=time_dir,
                thick=_thick if source == "thickness" else _volume)
    assert r.status[0, -1] == (ALIVE if mode == "pure" else SURFACED)
    assert float(r.t["ice_time_in"][0]) == 432000.0
    a_min, h_max = (0.85, 1.5) if time_dir > 0 else (
        0.8525, 1.475 if source == "thickness" else 1.4747800586510265)
    np.testing.assert_allclose([r.t["ice_conc_min"][0], r.t["ice_thick_max"][0]], [a_min, h_max],
                               rtol=1e-12)
    if mode == "pure":
        first = (0.9, 1.0) if time_dir > 0 else (0.85, 1.5)
        np.testing.assert_allclose([r.t["ice_conc_release"][0], r.t["ice_thick_release"][0]],
                                   first, rtol=1e-12)
        assert np.isnan(r.t["ice_thick_end"][0])


#: how a pure-ice track ends in step 2: ``(u, x0, concentration by day, the last pair)``
ENDS = {"ice": (0.0, 40.0, [0.9, 0.8, 0.1, 0.05], (RETIRED, ICE_ABSENT)),
        "boundary": (0.2, 80.0, [0.9, 0.8, 0.7, 0.6], (OUTSIDE, None)),
        "shallow": (0.15, 40.0, [0.9, 0.8, 0.7, 0.6], (BEACHED, NONE))}


@pytest.mark.parametrize("ends", list(ENDS))
def test_thickness_at_the_ice_end(tmp_path, ends):
    """Pure mode: ``ice_thick_end`` is the thickness where the ice ended (``RETIRED`` /
    ``ICE_ABSENT``, here the concentration 0.1 on day 2), and stays empty for a particle that
    leaves through the open boundary at 100 km and for one that strands in shallow water, though
    the ice is sampled there.  The last sample in ice is that of day 1.  The time holds the
    whole step that ended the ice or stranded the particle, not the one through the boundary.

    Red when: the thickness is written at every end of a track, or at none; the time counts a
    step that ended outside the mesh."""
    u, x0, conc, last = ENDS[ends]
    beaching = {"enabled": True, "criteria": ["depth"], "depth_min": 10.0, "resuspension": "never"}
    r = _in_ice(tmp_path, "pure", u=u, x0=x0, dt=DAY, n_steps=3, conc=by_day(conc),
                thick=by_day([1.0, 1.2, 0.4, 0.2]),
                mesh={**STRIP, "bed": lambda x, y: np.where(x > 60.0 * KM, 5.0, 100.0)},
                sections={"numerics": {"beaching": beaching}} if ends == "shallow" else None)
    assert r.status[0, 0] == ALIVE and r.status[0, 1] == last[0]
    assert last[1] is None or r.reason[0, 1] == last[1]
    np.testing.assert_allclose(r.t["ice_thick_end"], [0.4 if ends == "ice" else np.nan],
                               rtol=1e-12)
    np.testing.assert_allclose([r.t["ice_conc_min"][0], r.t["ice_thick_max"][0]], [0.8, 1.2],
                               rtol=1e-12)
    assert float(r.t["ice_time_in"][0]) == (DAY if ends == "boundary" else 2 * DAY)


@pytest.mark.parametrize("masked", [False, True], ids=["thresholds", "all_masked"])
def test_release_step(tmp_path, masked):
    """Two-state mode, daily Euler steps.  A particle released at the end of step 2 keeps its
    largest thickness (1.2 m), though the ice is 5 m thick there: the sample needs a step that
    ends in ice.  The time counts both steps.  With no ice from day 1 on, the residence time
    defers the release at the end of step 1; step 2 then finds no ice to ride: the particle does
    not move, is released at once, and the step adds no time.

    Red when: the thickness is sampled where the step only started in ice; a step without ice to
    ride adds time."""
    conc = [0.9, 0.0, 0.0, 0.0] if masked else [0.9, 0.8, 0.1, 0.0]
    r = _in_ice(tmp_path, "two_state", u=0.05, dt=DAY, n_steps=3, conc=by_day(conc),
                thick=by_day([1.0, 1.2, 5.0, 5.0]), module={"N_res_ice": 100 if masked else 1})
    assert list(r.state[0]) == [ICE, WATER, WATER]
    if masked:
        assert float(r.t["ice_time_in"][0]) == DAY
        assert r.x_km[0, 1] == r.x_km[0, 0]
    else:
        assert float(r.t["ice_time_in"][0]) == 2 * DAY
        np.testing.assert_allclose(r.t["ice_conc_min"][0], 0.8, rtol=1e-12)
    np.testing.assert_allclose(r.t["ice_thick_max"][0], 1.2, rtol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_stranded_step_adds_no_time(tmp_path, mode):
    """A particle in ice (0.2 m/s from 80 km, daily steps of 17.28 km) steps over the edge of the
    mesh at 100 km in step 2; ``on_failure`` strands it there (``BEACHED``, no reason).  The
    step was not made in ice: one day in ice, not two.

    Red when: the time counts a step by its start only, or by the outcome after the stranding."""
    r = _in_ice(tmp_path, mode, u=0.2, x0=80.0, dt=DAY, n_steps=3, conc=0.9, thick=1.0,
                sections={"numerics": {"beaching": {"enabled": True, "criteria": ["on_failure"],
                                                    "resuspension": "never",
                                                    "zone_depth": 5000.0}}})
    first = (ALIVE, NONE) if mode == "pure" else (SURFACED, FROZEN_IN)
    assert (r.status[0, 0], r.reason[0, 0]) == first
    assert (r.status[0, 1:] == BEACHED).all() and (r.reason[0, 1:] == NONE).all()
    assert float(r.t["ice_time_in"][0]) == DAY
