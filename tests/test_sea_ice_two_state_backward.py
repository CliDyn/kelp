"""Two-state sea ice in backward time: refused unless asked for, and the symmetric rules.

The switch rules have a memory (two thresholds, streaks, residence times), so a backward run does
not retrace a forward one.  A backward run is refused unless ``backward: symmetric`` asks for the
same rules applied to the steps in backward order; an entry is then a place where the particle may
have melted out, an exit the formation.  Full runs on the equatorial strip of
``tests/_ice_strip.py``; the expected steps and positions are those of an independent reference
model (NumPy only), and also follow from the straight tracks by hand.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests._ice_strip import (ALIVE, FROZEN_IN, KM, M, NONE, SURFACED, edge_a, ramp, reference,
                              run, strip_case, world_a)

#: 1 mm in km
MM = 1.0e-6


@pytest.fixture(scope="module", autouse=True)
def _shared_drivers(tmp_path_factory):
    """The generated drivers of the file's runs in one folder, so equal ones compile once."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


@pytest.mark.parametrize("module, message", [
    ({}, "two-state switching is not time-reversible; valid: backward: symmetric (the same "
         "thresholds applied in backward time), or a forward run"),
    ({"backward": "refuse"}, "two-state switching is not time-reversible"),
    ({"backward": "freeze_state"}, "backward: 'freeze_state'; valid: refuse, symmetric (a frozen "
                                   "state is an ocean-only or pure-ice run)")],
    ids=["default", "refuse", "freeze_state"])
def test_backward_refused(tmp_path, module, message):
    """A backward run is refused before any output, by default and with ``backward: refuse``;
    ``freeze_state`` is no setting at all.

    Red when: the default changes; the refusal is dropped."""
    with pytest.raises(ValueError) as err:
        run(strip_case(tmp_path, **world_a(n_steps=2, time_dir=-1, module=module)))
    assert message in str(err.value)
    assert not (tmp_path / "out.nc").exists()


@pytest.mark.parametrize("time_dir, module, meanings", [
    (1, {}, ("freeze-in", "release")),
    (1, {"backward": "symmetric"}, ("freeze-in", "release")),
    (-1, {"backward": "symmetric"}, ("possible melt-out site", "formation"))],
    ids=["forward", "forward_symmetric", "backward_symmetric"])
def test_accepted_and_labelled(tmp_path, time_dir, module, meanings):
    """A forward run needs no setting, a backward one ``symmetric``; the store says what an entry
    and an exit mean in the run's direction.

    Red when: the forward run is refused; the meanings ignore the direction."""
    r = run(strip_case(tmp_path, **world_a(n_steps=2, time_dir=time_dir,
                                           module={"counts": True, **module})))
    assert r.status.shape == (1, 2)
    assert (r.attrs["sea_ice_entry_meaning"], r.attrs["sea_ice_exit_meaning"]) == meanings
    assert r.attrs["sea_ice_backward"] == module.get("backward", "refuse")


def test_backward_from_the_forward_end(tmp_path):
    """From the end of the forward run under the moving edge (127.84 km, day 60) back to day 0:
    the particle enters the ice at step 46 (day 48.5) at 78.16 km, leaves it at step 228 (day
    3.0) at 471.28 km and is at 458.32 km on day 0, 58.32 km from the start of the forward run
    (400 km).  Every step end has the state and the position of the reference.

    Red when: the lock follows the concentration of a stage or never locks; the ice velocity
    keeps its sign backward; a release proposes ``RETIRED``."""
    r = run(strip_case(tmp_path, **world_a(x0=127.84, time_dir=-1,
                                           module={"backward": "symmetric", "counts": True})))
    assert r.events() == [("in", 46), ("out", 228)]
    np.testing.assert_allclose(r.x_km[0, [45, 227, 239]], [78.16, 471.28, 458.32], rtol=0,
                               atol=MM)
    assert (r.status[0, 45], r.reason[0, 45]) == (SURFACED, FROZEN_IN)
    assert (r.status[0, 227], r.reason[0, 227]) == (ALIVE, NONE)
    assert (int(r.t["ice_entry_n"][0]), int(r.t["ice_exit_n"][0])) == (46, 228)
    np.testing.assert_allclose([r.t["ice_entry_lon"][0] * M / KM, r.t["ice_exit_lon"][0] * M / KM],
                               [78.16, 471.28], rtol=0, atol=MM)
    assert (r.total("ice_entries"), r.total("ice_releases")) == (1, 1)
    ref = reference(ramp(edge_a), x0=127.84 * KM, u_ocean=0.05, u_ice=-0.10, n_steps=240,
                    t0=60 * 86400.0, time_dir=-1)
    assert ref.events == r.events()
    np.testing.assert_array_equal(r.state[0], ref.state)
    np.testing.assert_allclose(r.x_km[0], ref.x / KM, rtol=0, atol=MM)
