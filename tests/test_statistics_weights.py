"""Particle weights in fixed point (``statistics.weights``, ``weighted: true``).

The integer weight of particle p is ``q_p = rint(w_p / quantum)`` (int64,
half to even), formed once; ``kelp.statistics.weights.resolve_weights``
refuses before any output what fixed point cannot hold, and keeps the exact
sum ``sum_q`` (a Python integer) and a SHA-256 of the ``q_p`` bytes for the
compatibility record.  Synthetic weights only.
"""
import hashlib
import json

import numpy as np
import pytest

from kelp.statistics.config import WeightsSpec
from kelp.statistics.weights import record_section, resolve_weights


def test_resolve_rounds_half_to_even():
    pw = resolve_weights(WeightsSpec(0.5, "Sv"), np.array([0.75, 1.25, 1.75, -1.25, 2.0, 0.0]),
                         n_particles=6)
    assert pw.q.dtype == np.int64 and pw.q.tolist() == [2, 2, 4, -2, 4, 0]
    #                       truncation gives [1, 2, 3, -2, 4, 0], half up [2, 3, 4, -2, 4, 0]
    assert not pw.q.flags.writeable
    assert (pw.max_abs_q, pw.max_term, pw.sum_q, pw.n) == (4, 4, 10, 6) and type(pw.sum_q) is int
    assert pw.max_rel_error == 0.25 / 0.75                              # the weight 0.75 became 1.0
    assert pw.sha256 == hashlib.sha256(np.array([2, 2, 4, -2, 4, 0], dtype="<i8").tobytes()).hexdigest()
    assert pw.record() == {"quantum": 0.5, "units": "Sv", "particles": 6, "sum_q": 10,
                           "sha256": pw.sha256}


def test_resolve_zero_weights():                                         # spec review A, F5
    pw = resolve_weights(WeightsSpec(1.0), np.zeros(3), n_particles=3)
    assert (pw.q.tolist(), pw.max_abs_q, pw.max_term, pw.max_rel_error, pw.sum_q) == ([0, 0, 0], 0, 1, 0.0, 0)


@pytest.mark.parametrize("weights, n, pat", [
    ([1.0, float("nan")],  2, r"statistics\.weights:.*particle 1.*not finite"),
    ([float("inf"), 1.0],  2, r"particle 0.*not finite"),
    ([1.0, 2.0 ** 53],     2, r"particle 1.*2\*\*53"),
    ([1e-4, 3.0, 2e-4],    3, r"2 non-zero weights round to 0.*0\.0001.*quantum <= 0\.0001"),
    ([0.5, 3.0],           2, r"1 non-zero weight.* round"),      # the tie 0.5 rounds to 0, half to even
    ([1.0, 2.0, 3.0],      2, r"3 weights.*2 particles"),
])
def test_resolve_refusals(weights, n, pat):
    with pytest.raises(ValueError, match=pat) as exc:
        resolve_weights(WeightsSpec(1.0), np.array(weights), n_particles=n)
    msg = str(exc.value)
    assert msg.startswith("statistics.weights:") and "valid:" in msg, msg


def test_largest_admissible_weight_and_the_exact_sum():
    pw = resolve_weights(WeightsSpec(1.0), np.full(100_003, 2.0 ** 53 - 1), n_particles=100_003)
    assert pw.max_abs_q == 2 ** 53 - 1
    assert pw.sum_q == 100_003 * (2 ** 53 - 1) > 2 ** 63        # an int64 sum would wrap


def test_record_section_is_canonical_json():
    """The text of the record is canonical JSON (keys sorted, compact); a sum of
    any size stays an exact JSON integer; the digest is that of the text."""
    record = {"sum_q": 3 * 2 ** 63 + 1, "units": None, "quantum": 0.5, "particles": 7,
              "sha256": "ab"}
    sec = record_section(record)
    assert sec["text"] == ('{"particles":7,"quantum":0.5,"sha256":"ab",'
                           f'"sum_q":{3 * 2 ** 63 + 1},"units":null}}')
    assert json.loads(sec["text"]) == record
    assert sec["sha256"] == hashlib.sha256(sec["text"].encode("utf-8")).hexdigest()
