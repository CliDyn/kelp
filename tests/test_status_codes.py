"""Status and reason codes: the reserved codes, the string and count helpers,
and the declared code sets of a run.

The reserved codes (statuses 6-8, reasons 5-10) exist so that later physics
modules can set them; no part of this version sets them, so every helper must
give exactly the result of a run without them.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.particles import (
    FailureReason,
    ParticleStatus,
    StatusReason,
    count_by_status,
    count_failure_reasons,
    failure_reason_to_string,
    status_to_string,
)
from kelp.engine.status import DeclaredCodes, declared_codes


def test_status_and_reason_values():
    """The reserved codes keep their numbers and the old reason name is the
    same class.  Red on a source without the reserved members."""
    assert int(ParticleStatus.SURFACED) == 6
    assert int(ParticleStatus.SETTLED) == 7
    assert int(ParticleStatus.RETIRED) == 8
    assert [int(s) for s in ParticleStatus] == [1, 2, 3, 4, 5, 6, 7, 8]
    want = {"NONE": 0, "INTERPOLATION_FAILED": 1, "OUT_OF_BOUNDS": 2, "SURFACE_HIT": 3,
            "BOTTOM_HIT": 4, "ICE_ABSENT": 5, "MELTED": 6, "MORTALITY": 7, "TRAPPED": 8,
            "LANDFAST": 9, "GROUNDED": 10, "FROZEN_IN": 11,
            "ICEBERG": 12}
    assert {r.name: int(r) for r in StatusReason} == want
    assert FailureReason is StatusReason
    assert FailureReason.OUT_OF_BOUNDS is StatusReason.OUT_OF_BOUNDS
    info = np.iinfo(np.int8)
    assert all(info.min <= int(r) <= info.max for r in StatusReason)
    assert np.array([int(r) for r in StatusReason], dtype=np.int8).tolist() == list(range(13))


def test_strings():
    """The nine new names; an unknown code keeps the ``unknown(...)`` form.
    Red on a source without the new names."""
    assert [status_to_string(c) for c in (6, 7, 8)] == ["surfaced", "settled", "retired"]
    assert status_to_string(ParticleStatus.RETIRED) == "retired"
    assert [failure_reason_to_string(c) for c in range(5, 11)] == [
        "ice_absent", "melted", "mortality", "trapped", "landfast", "grounded"]
    assert failure_reason_to_string(StatusReason.LANDFAST) == "landfast"
    assert [status_to_string(c) for c in (1, 2, 3, 4, 5)] == [
        "alive", "beached", "outside", "not_released", "expired"]
    assert [failure_reason_to_string(c) for c in range(5)] == [
        "none", "interpolation_failed", "out_of_bounds", "surface_hit", "bottom_hit"]
    assert status_to_string(99) == "unknown(99)"
    assert failure_reason_to_string(99) == "unknown(99)"


def test_count_by_status_unchanged_for_1_3_0_codes():
    """For the codes 1-5 the dict is exactly the one of a run without the
    reserved codes (keys, order, values); a reserved code adds its key after
    ``expired`` only when it occurs.  Mutant: a reserved key always present
    (``"surfaced": 0``) -> red."""
    counts = count_by_status(np.array([1, 5, 5], dtype=np.int8))
    assert counts == {"alive": 1, "beached": 0, "outside": 0, "total": 3, "expired": 2}
    assert list(counts) == ["alive", "beached", "outside", "total", "expired"]
    plain = count_by_status(np.array([1, 2, 3, 4], dtype=np.int8))
    assert list(plain) == ["alive", "beached", "outside", "total", "not_released"]
    assert plain == {"alive": 1, "beached": 1, "outside": 1, "total": 4, "not_released": 1}
    grown = count_by_status(np.array([1, 4, 5, 6, 6, 7, 8, 8, 8], dtype=np.int8))
    assert list(grown) == ["alive", "beached", "outside", "total", "not_released", "expired",
                           "surfaced", "settled", "retired"]
    assert grown == {"alive": 1, "beached": 0, "outside": 0, "total": 9, "not_released": 1,
                     "expired": 1, "surfaced": 2, "settled": 1, "retired": 3}
    only8 = count_by_status(np.array([1, 8], dtype=np.int8))
    assert list(only8) == ["alive", "beached", "outside", "total", "retired"]


def test_count_failure_reasons_unchanged_for_1_3_0_codes():
    """For the codes 0-4 the keys and values are those of a run without the
    reserved reasons; a reserved reason adds its key after ``total`` only when
    it occurs.  Mutant: the keys of 5-10 always present -> red."""
    assert count_failure_reasons(None) == {}
    c = count_failure_reasons(np.array([0, 0, 1, 2, 2, 2, 4], dtype=np.int8))
    assert list(c) == ["none", "interpolation_failed", "out_of_bounds", "surface_hit",
                       "bottom_hit", "total"]
    assert list(c.values()) == [2, 1, 3, 0, 1, 7]
    g = count_failure_reasons(np.array([0, 2, 9, 9, 5], dtype=np.int8))
    assert list(g) == ["none", "interpolation_failed", "out_of_bounds", "surface_hit",
                       "bottom_hit", "total", "ice_absent", "landfast"]
    assert g["landfast"] == 2 and g["ice_absent"] == 1 and g["total"] == 5


def test_declared_codes():
    """The declared sets of this version: statuses 1-4 (5 with a maximum age),
    reasons 0-4; extras land sorted and unique; an unknown code is refused.
    Mutant: the statuses built from every enum member -> red."""
    assert declared_codes(False) == DeclaredCodes((1, 2, 3, 4), (0, 1, 2, 3, 4))
    assert declared_codes(max_age=True).statuses == (1, 2, 3, 4, 5)
    assert declared_codes(max_age=True).reasons == (0, 1, 2, 3, 4)
    grown = declared_codes(False, extra_statuses=[6, 2, 6], extra_reasons=(9,))
    assert grown.statuses == (1, 2, 3, 4, 6)
    assert grown.reasons == (0, 1, 2, 3, 4, 9)
    assert declared_codes(False, extra_statuses=(np.int64(8),)).statuses == (1, 2, 3, 4, 8)
    with pytest.raises(ValueError, match="extra_statuses.*99"):
        declared_codes(False, extra_statuses=(99,))
    with pytest.raises(ValueError, match="extra_reasons.*13"):
        declared_codes(False, extra_reasons=(13,))
    with pytest.raises(ValueError, match="extra_statuses.*0"):
        declared_codes(False, extra_statuses=(0,))


@pytest.mark.parametrize("arg, value", [
    ("extra_statuses", True),
    ("extra_statuses", np.bool_(True)),
    ("extra_statuses", 6.0),
    ("extra_reasons", False),
    ("extra_reasons", 9.0),
])
def test_declared_codes_refuse_non_integers(arg, value):
    """A bool or a float is refused, not converted, even when it equals a
    member.  Mutant: the membership check alone (``True == 1`` and
    ``6.0 == 6`` pass it) -> red."""
    with pytest.raises(ValueError, match=arg):
        declared_codes(False, **{arg: (value,)})


def test_declared_codes_match_the_writer_flags():
    """The declared sets equal the flag tables the writer puts on the output,
    and the flag meanings are the names of the declared codes.  Mutant:
    ``RETIRED`` added to the declared statuses -> red."""
    from kelp import writers

    plain, expiry = declared_codes(False), declared_codes(True)
    assert plain.statuses == writers._STATUS_FLAGS
    assert expiry.statuses == writers._STATUS_FLAGS_EXPIRY
    assert plain.reasons == writers._failure_flag_values()
    assert expiry.reasons == writers._failure_flag_values()
    assert writers._STATUS_ATTRS["flag_meanings"].split() == [
        status_to_string(c) for c in plain.statuses]
    assert writers._STATUS_MEANINGS_EXPIRY.split() == [
        status_to_string(c) for c in expiry.statuses]
    assert writers._FAILURE_ATTRS["flag_meanings"].split() == [
        failure_reason_to_string(c) for c in plain.reasons]
