"""Unit tests for EXPIRED status, max-age step resolution, expiry and record hiding."""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.particles import (
    ParticleState,
    ParticleStatus,
    count_by_status,
    make_state,
    status_to_string,
)
from kelp.core.release import (
    STEP_GRID_REL_BAND,
    expire_aged,
    expired_hidden,
    mask_dormant_for_record,
    resolve_max_age_steps,
)


def test_expired_status_code():
    """ParticleStatus.EXPIRED has code 5, string 'expired', and count_by_status
    includes 'expired' only when its count is non-zero (omitted otherwise for
    bit-for-bit parity without expiry)."""
    assert int(ParticleStatus.EXPIRED) == 5
    assert status_to_string(5) == "expired"
    assert status_to_string(ParticleStatus.EXPIRED) == "expired"

    counts = count_by_status(np.array([1, 5, 5], dtype=np.int8))
    assert counts == {
        "alive": 1,
        "beached": 0,
        "outside": 0,
        "total": 3,
        "expired": 2,
    }
    no_exp = count_by_status(np.array([1, 2, 3], dtype=np.int8))
    assert "expired" not in no_exp

    state = make_state(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    state = state.replace(status=np.array([1, 5], dtype=np.int32))
    np.testing.assert_array_equal(state.alive_mask, [True, False])


def test_resolve_max_age_steps():
    """resolve_max_age_steps resolves days to whole steps within STEP_GRID_REL_BAND,
    handles signed dt, and refuses sub-step or off-grid values with nearest valid
    candidates.  Mutating STEP_GRID_REL_BAND or relaxing the band check breaks the
    0.03 s accept vs 0.05 s refuse boundary."""
    assert STEP_GRID_REL_BAND == 1e-5
    assert resolve_max_age_steps(None, 3600.0) is None
    assert resolve_max_age_steps(1.0, 3600.0) == 24
    assert type(resolve_max_age_steps(1.0, 3600.0)) is int
    assert resolve_max_age_steps(1.0, -3600.0) == 24
    # Within band: 1e-5 * 3600 = 0.036 s > 0.03 s
    assert resolve_max_age_steps((86400.0 + 0.03) / 86400.0, 3600.0) == 24

    # Outside band: 0.05 s > 0.036 s
    with pytest.raises(ValueError, match="whole number of steps") as exc_grid:
        resolve_max_age_steps((86400.0 + 0.05) / 86400.0, 3600.0)
    msg_grid = str(exc_grid.value)
    assert "time.max_age_days" in msg_grid
    assert "3600" in msg_grid
    assert "24" in msg_grid and "25" in msg_grid

    with pytest.raises(ValueError, match="at least one step") as exc_small:
        resolve_max_age_steps(0.01, 3600.0)
    assert "time.max_age_days" in str(exc_small.value)


def test_expire_aged_rule():
    """expire_aged expires particles with g - max(r, 0) >= N: ALIVE always,
    BEACHED only when include_beached is True, never OUTSIDE or NOT_RELEASED,
    returning the same object when nothing changes.  Mutating >= to > or using
    (g + 1) - r or ignoring max(r, 0) fails on g=2, g=3 and r=-2."""
    lon = np.array([1.0, 2.0, 3.0, 4.0])
    lat = np.array([0.0, 0.0, 0.0, 0.0])
    rs = np.array([0, 2, 5, 0], dtype=np.int32)
    base = make_state(lon, lat).replace(
        release_step=rs,
        status=np.array(
            [
                ParticleStatus.ALIVE,
                ParticleStatus.ALIVE,
                ParticleStatus.NOT_RELEASED,
                ParticleStatus.BEACHED,
            ],
            dtype=np.int32,
        ),
    )

    assert expire_aged(base, 2, 3, include_beached=False) is base
    assert expire_aged(base, 2, 3, include_beached=True) is base
    assert expire_aged(base, 3, None, include_beached=True) is base

    s3_no_beach = expire_aged(base, 3, 3, include_beached=False)
    np.testing.assert_array_equal(s3_no_beach.status, [5, 1, 4, 2])
    # Input state stays immutable
    np.testing.assert_array_equal(base.status, [1, 1, 4, 2])

    s3_with_beach = expire_aged(base, 3, 3, include_beached=True)
    np.testing.assert_array_equal(s3_with_beach.status, [5, 1, 4, 5])

    s5 = expire_aged(s3_no_beach, 5, 3, include_beached=False)
    np.testing.assert_array_equal(s5.status, [5, 5, 4, 2])

    # OUTSIDE stays 3 even past max age
    out_state = make_state(np.array([1.0]), np.array([0.0])).replace(
        release_step=np.array([0], dtype=np.int32),
        status=np.array([ParticleStatus.OUTSIDE], dtype=np.int32),
    )
    assert expire_aged(out_state, 3, 3, include_beached=True) is out_state
    assert out_state.status[0] == ParticleStatus.OUTSIDE

    # Negative release_step counts as 0: expires at g=3, not earlier
    neg_state = make_state(np.array([1.0]), np.array([0.0])).replace(
        release_step=np.array([-2], dtype=np.int32),
        status=np.array([ParticleStatus.ALIVE], dtype=np.int32),
    )
    assert expire_aged(neg_state, 2, 3, include_beached=False) is neg_state
    neg_exp = expire_aged(neg_state, 3, 3, include_beached=False)
    assert neg_exp.status[0] == ParticleStatus.EXPIRED


def test_expire_aged_without_schedule():
    """When release_step is None, all particles have r=0: g=2 returns the same
    object and g=3 expires every ALIVE particle."""
    base = make_state(np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0])).replace(
        status=np.array(
            [ParticleStatus.ALIVE, ParticleStatus.ALIVE, ParticleStatus.OUTSIDE],
            dtype=np.int32,
        )
    )
    assert base.release_step is None
    assert expire_aged(base, 2, 3, include_beached=False) is base
    s3 = expire_aged(base, 3, 3, include_beached=False)
    np.testing.assert_array_equal(s3.status, [5, 5, 3])


def test_expired_hidden():
    """expired_hidden hides expired rows only when g - e >= output_freq (e = r + N),
    so the first record at or after the retirement step keeps the final position and
    later records are hidden.  Mutating the threshold to g - e >= 0 fails on g=3."""
    st = make_state(np.array([1.0, 2.0]), np.array([0.0, 0.0])).replace(
        release_step=np.array([0, 0], dtype=np.int32),
        status=np.array([ParticleStatus.EXPIRED, ParticleStatus.ALIVE], dtype=np.int32),
    )
    assert expired_hidden(st, 3, None, 1) is None

    # N=3, r=0 -> e=3, output_freq=1
    assert expired_hidden(st, 3, 3, 1) is None
    m4 = expired_hidden(st, 4, 3, 1)
    assert m4 is not None
    np.testing.assert_array_equal(m4, [True, False])

    # output_freq=2: g=3 has g - e = 0 < 2 -> kept; g=5 has g - e = 2 >= 2 -> hidden
    assert expired_hidden(st, 3, 3, 2) is None
    m5 = expired_hidden(st, 5, 3, 2)
    assert m5 is not None
    np.testing.assert_array_equal(m5, [True, False])

    # release_step=None counts as r=0
    st_none = st.replace(release_step=None)
    assert expired_hidden(st_none, 3, 3, 1) is None
    np.testing.assert_array_equal(expired_hidden(st_none, 4, 3, 1), [True, False])

    # output_freq=0 behaves as 1 (first record kept at e, hidden at e+1)
    assert expired_hidden(st, 3, 3, 0) is None
    np.testing.assert_array_equal(expired_hidden(st, 4, 3, 0), [True, False])
    assert expired_hidden(st_none, 3, 3, 0) is None
    np.testing.assert_array_equal(expired_hidden(st_none, 4, 3, 0), [True, False])


def test_mask_dormant_hidden():
    """mask_dormant_for_record NaN-masks hidden rows in positions, velocities and
    sampled scalars while preserving status, and returns the exact same objects
    when hidden is None and nothing is dormant."""
    st = make_state(
        np.array([1.0, 2.0, 3.0]),
        np.array([4.0, 5.0, 6.0]),
        np.array([7.0, 8.0, 9.0]),
    ).replace(
        status=np.array(
            [ParticleStatus.ALIVE, ParticleStatus.EXPIRED, ParticleStatus.NOT_RELEASED],
            dtype=np.int32,
        ),
        u=np.array([0.1, 0.2, 0.3]),
        v=np.array([0.4, 0.5, 0.6]),
    )
    sampled = {"temp": np.array([10.0, 11.0, 12.0])}
    hidden = np.array([False, True, False])

    rec, out_sampled = mask_dormant_for_record(st, sampled, hidden=hidden)
    assert np.isfinite(rec.lon[0]) and rec.lon[0] == 1.0
    for arr in (rec.lon, rec.lat, rec.z, rec.u, rec.v, out_sampled["temp"]):
        assert np.isnan(arr[1]) and np.isnan(arr[2])
        assert not np.isnan(arr[0])
    np.testing.assert_array_equal(rec.status, [1, 5, 4])
    # Originals remain untouched
    assert not np.isnan(st.lon).any()
    assert not np.isnan(sampled["temp"]).any()

    # Identity path when nothing is dormant and hidden is None
    alive = make_state(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    samp_alive = {"temp": np.array([10.0, 11.0])}
    rec_same, samp_same = mask_dormant_for_record(alive, samp_alive, hidden=None)
    assert rec_same is alive and samp_same is samp_alive


def _printed_values(msg):
    """The rejected value and the two suggested values of a refusal, as printed."""
    import re
    rejected = re.search(r"time\.max_age_days = (\S+) d", msg).group(1)
    suggested = re.findall(r"\((\S+) d\)", msg)
    return rejected, suggested


@pytest.mark.parametrize("days", [(86400.0 + 0.05) / 86400.0, 2000.0 / 86400.0])
def test_resolve_max_age_steps_message_tells_values_apart(days):
    """The refusal prints the rejected value and both suggestions so that they
    differ as printed (a 6-digit format prints 1 d for 1.0000005787 d and
    suggests 1 d), and says "1 step" in the singular."""
    with pytest.raises(ValueError, match="whole number of steps") as exc:
        resolve_max_age_steps(days, 3600.0)
    msg = str(exc.value)
    rejected, suggested = _printed_values(msg)
    assert len(suggested) == 2
    assert rejected not in suggested
    assert float(rejected) == pytest.approx(days, rel=1e-11)
    assert "1 steps" not in msg
    if days < 1.0 / 24.0 * 2:
        assert "1 step (" in msg and "2 steps (" in msg


def test_resolve_max_age_steps_message_below_one_step():
    """The sub-step refusal names "1 step" in the singular and keeps the
    rejected value apart from the suggestions."""
    with pytest.raises(ValueError, match="at least one step") as exc:
        resolve_max_age_steps(0.01, 3600.0)
    msg = str(exc.value)
    rejected, suggested = _printed_values(msg)
    assert rejected not in suggested and len(suggested) == 2
    assert "1 step (" in msg and "1 steps" not in msg


def test_resolve_max_age_steps_too_many_steps():
    """A ratio that is not finite or reaches 2**62 steps is refused with a
    ValueError naming the key, the value and |dt| (instead of an
    OverflowError, or a step count no int64 holds); 2**61 steps still pass."""
    with pytest.raises(ValueError, match="time.max_age_days") as exc_inf:
        resolve_max_age_steps(1e308, 3600.0)
    assert "1e+308" in str(exc_inf.value) and "|dt| = 3600 s" in str(exc_inf.value)
    with pytest.raises(ValueError, match="time.max_age_days") as exc_big:
        resolve_max_age_steps(1e15, 1.0)
    assert "1e+15" in str(exc_big.value) and "|dt| = 1 s" in str(exc_big.value)
    # the limit: 2**62 steps of one day refused, 2**61 accepted
    with pytest.raises(ValueError, match="too large"):
        resolve_max_age_steps(float(2 ** 62), 86400.0)
    assert resolve_max_age_steps(float(2 ** 61), 86400.0) == 2 ** 61


def test_expiry_past_int32_retirement_step():
    """release_step (int32) + max_age_steps beyond 2**31 - 1: the retirement
    step is computed in int64, so expiry and hiding happen at the exact step.
    Computing r + N in int32 instead wraps or overflows and fails here."""
    r0 = 2 ** 31 - 10
    n_max = 100
    e = r0 + n_max                                   # 2**31 + 90 > int32 max
    st = make_state(np.array([1.0, 2.0]), np.array([0.0, 0.0])).replace(
        release_step=np.array([r0, 0], dtype=np.int32),
        status=np.array([ParticleStatus.ALIVE, ParticleStatus.ALIVE], dtype=np.int32),
    )
    s_before = expire_aged(st, e - 1, n_max, include_beached=False)
    np.testing.assert_array_equal(s_before.status, [1, 5])
    s_at = expire_aged(st, e, n_max, include_beached=False)
    np.testing.assert_array_equal(s_at.status, [5, 5])

    only_first = st.replace(
        status=np.array([ParticleStatus.EXPIRED, ParticleStatus.ALIVE], dtype=np.int32))
    assert expired_hidden(only_first, e, n_max, 1) is None
    np.testing.assert_array_equal(expired_hidden(only_first, e + 1, n_max, 1), [True, False])
