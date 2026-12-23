"""An iceberg aground: (``SETTLED``, ``GROUNDED``) rests at the sea surface.

A particle that settles lies on the bed, at the lower bound ``z_bot`` of its column.  An iceberg
that touches the bed with its keel does not sink: its status is ``SETTLED`` with the reason
``GROUNDED``, its depth the upper bound ``z_top``.  It may float again, melt out or reach the
maximum age, and the ``failures`` item counts these ends.

The configured runs use the cases of ``tests/test_post_step_runs.py`` (3-D, a 40 m bed) and
``tests/_surface_drift_synth.py`` (2-D).  Each test names in its docstring the change of the
source (mutant) that turns it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kelp.api import KernelSpec, ops
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import (StatusReason as R, count_failure_reasons, describe_statuses,
                                 failure_reason_to_string)
from kelp.core.release import expire_aged
from kelp.engine import registry
from kelp.statistics.items import TRANSITIONS, TRANSITIONS_EXPIRY, failure_transitions
from tests import _column_mesh as cm
from tests import _surface_drift_synth as sd
from tests._module_post2d import make_post2d
from tests.test_post_step_runs import _case, _config, _records, _run
from tests.test_sea_ice_reasons import _aged_state
from tests.test_two_state_core_rules import _facts

GROUNDED = (int(S.SETTLED), int(R.GROUNDED))
ON_THE_BED = (int(S.SETTLED), int(R.BOTTOM_HIT))
ICEBERG = (int(S.SURFACED), int(R.ICEBERG))
MODULE_ID = 178


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


def settle_at(status0, bound, reason):
    """``SETTLED`` (7) at the depth ``bound`` for a particle ``ALIVE`` at the step start."""
    return ops.select(status0 == 1, 7, 0), reason, bound + 0.0


def ground_at_top(status0, z_top):
    return settle_at(status0, z_top, 10)


def ground_at_bed(status0, z_bot):
    return settle_at(status0, z_bot, 10)


def bottom_at_top(status0, z_top):
    return settle_at(status0, z_top, 4)


def bottom_at_bed(status0, z_bot):
    return settle_at(status0, z_bot, 4)


def ground_and_float(status0):
    """(7, 10) for a particle that moves, (6, 12) for one at rest; no depth."""
    f_rest = status0 == 7
    return ops.select(f_rest, 6, 7), ops.select(f_rest, 12, 10)


def bottom_bare(status0):
    return ops.select(status0 == 1, 7, 0), 4


def _register(function, bound, proposals):
    inputs = ("status0",) if bound is None else ("status0", bound)
    outputs = ("status", "reason") if bound is None else ("status", "reason", "z")
    registry.register_module(make_post2d(name="berg", module_id=MODULE_ID, function=function,
                                         inputs=inputs, outputs=outputs, proposals=proposals))


# ---------------------------------------------------------------------------
# the depth of a proposal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("function, bound, pair, depth", [
    (ground_at_top, "z_top", GROUNDED, 0.0), (bottom_at_bed, "z_bot", ON_THE_BED, 40.0),
], ids=["grounded at z_top", "bottom_hit at z_bot"])
def test_settled_at_its_bound(function, bound, pair, depth, sandbox, tmp_path):
    """3-D: (7, 10) with the depth ``z_top`` and (7, 4) with ``z_bot`` are accepted, and the
    particle, released at 7 m, rests there.

    Red on the old source: (7, 10) at ``z_top`` refused, "not at the bed z_bot".
    Mutant: the depth chosen by the status alone -> red (one of the two)."""
    _register(function, bound, (pair,))
    mesh, data = _case(tmp_path / "data", u=0.1)
    _run(_config(tmp_path / "run", mesh, data, cm.seed_rows([7.0]), n_steps=3,
                 modules={"berg": {}}))
    t = _records(tmp_path / "run" / "out.nc")
    assert (t["status"] == pair[0]).all() and (t["failure_reason"] == pair[1]).all()
    assert (t["z"] == depth).all(), t["z"]
    assert (np.diff(t["lon"], axis=1) == 0.0).all()


@pytest.mark.parametrize("function, bound, pair, text", [
    (ground_at_bed, "z_bot", GROUNDED,
     "proposed settled (grounded) at the depth 40.0 m, not at the sea surface z_top = 0.0 m; "
     "valid: a grounded proposal returns the input z_top as its depth"),
    (bottom_at_top, "z_top", ON_THE_BED,
     "proposed settled at the depth 0.0 m, not at the bed z_bot = 40.0 m of the particle; "
     "valid: a settled proposal returns the input z_bot as its depth"),
], ids=["grounded at z_bot", "bottom_hit at z_top"])
def test_settled_at_the_other_bound_refused(function, bound, pair, text, sandbox, tmp_path):
    """3-D: the same two pairs with the depths exchanged stop the run in its first step.

    Mutant: the depth chosen by the status alone -> red (one of the two)."""
    _register(function, bound, (pair,))
    mesh, data = _case(tmp_path / "data")
    with pytest.raises(ValueError) as exc:
        _run(_config(tmp_path / "run", mesh, data, cm.seed_rows([7.0]), n_steps=2,
                     modules={"berg": {}}))
    assert str(exc.value) == f"modules.berg: kernel {function.__name__} {text}"


def test_2d_grounded_needs_no_depth(sandbox, tmp_path):
    """2-D: a kernel without a depth output may propose (7, 10), and the particle alternates
    between aground and drifting (6, 12) at z 0; the store names both reasons.  In 3-D the same
    module is refused.  One that proposes (7, 4), alone or beside (7, 10), is refused in 2-D.

    Red on the old source: the 2-D resolution refused for the missing depth output.
    Mutants: ``_BOUND_STATUSES`` without ``SETTLED`` -> red ((7, 4) resolves); one ``GROUNDED``
    pair enough -> red ((7, 4) beside it resolves); the 2-D check of the depth asked for
    ``GROUNDED`` -> red ("without a depth")."""
    text = ("modules.berg: kernel {}: a post_step kernel of a module that proposes {} has the "
            "outputs (status, reason, z), got ('status', 'reason'); valid: the depth output z, "
            "z_top for surfaced and grounded, z_bot for other settled")
    for proposals in ((ON_THE_BED,), (GROUNDED, ON_THE_BED)):
        _register(bottom_bare, None, proposals)
        with pytest.raises(ValueError) as exc:
            registry.resolve_modules({"berg": {}}, _facts("2d"))
        assert str(exc.value) == text.format("bottom_bare", "settled")
        registry._RUNTIME_MODULES.clear()

    _register(ground_and_float, None, (GROUNDED, ICEBERG))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"berg": {}}, _facts("z_level"))
    assert str(exc.value) == text.format("ground_and_float", "surfaced and settled")
    mesh = sd.fesom2_mesh(tmp_path, lon0=-2.0, lat0=-2.0, nx=9, ny=9, step=0.5)
    flow = sd.fesom2_flow(tmp_path / "flow.nc", mesh, sd.hourly(6), 0.1, 0.0)
    cfg = sd.config(tmp_path / "run", mesh, flow, modules={"berg": {}}, streams=None,
                    integrator="rk4", dt=3600.0, n_steps=4, seeds=[(0.0, 0.0)])
    t = sd.traj(sd.run(cfg)["traj"])
    assert t["status"].tolist() == [[7, 6, 7, 6]]
    assert t["failure_reason"].tolist() == [[10, 12, 10, 12]]
    moved = np.diff(t["lon"][0]) > 0.0
    assert moved.tolist() == [False, True, False]        # at rest while aground
    import xarray as xr
    with xr.open_dataset(tmp_path / "run" / "out.nc", decode_times=False) as ds:
        assert ds["failure_reason"].attrs["flag_meanings"].split()[-2:] == ["grounded", "iceberg"]


# ---------------------------------------------------------------------------
# the ends of an iceberg aground
# ---------------------------------------------------------------------------

def test_grounded_expires():
    """At the maximum age (3 steps, step 5) an iceberg aground expires with the reason 0, with
    and without ``include_beached``; a particle on the bed (7, 4) does not, nor an iceberg
    aground released at step 4.  An iceberg adrift expires as every surfaced particle.

    Red on the old source: (7, 10) stays.  Mutants: every ``SETTLED`` particle eligible -> red
    ((7, 4) expires); the reason not cleared -> red (10)."""
    pairs = [GROUNDED, ON_THE_BED, GROUNDED, ICEBERG]
    status, reason = zip(*pairs)
    for include in (False, True):
        out = expire_aged(_aged_state(status, reason, [0, 0, 4, 0]), 5, 3, include_beached=include)
        assert out.status.tolist() == [S.EXPIRED, S.SETTLED, S.SETTLED, S.EXPIRED]
        assert out.failure_reason.tolist() == [0, int(R.BOTTOM_HIT), int(R.GROUNDED), 0]
        out = expire_aged(_aged_state(status, reason), 5, 3, include_beached=include)
        assert out.status.tolist() == [S.EXPIRED, S.SETTLED, S.EXPIRED, S.EXPIRED]


def test_failure_transitions_of_grounded():
    """With the reasons 6, 10 and 12 the list ends with the ends of an iceberg aground:
    ``settled_to_surfaced`` and ``settled_to_retired`` where these statuses are declared, and
    ``settled_to_expired`` with a maximum age.  Without ``GROUNDED``, or without ``SETTLED``,
    the list is that of earlier versions.

    Red on the old source: the three are missing.
    Mutant: ``GROUNDED`` not asked for -> red (a run with (7, 4) alone gains bins)."""
    settled, surfaced, retired = int(S.SETTLED), int(S.SURFACED), int(S.RETIRED)
    held = (0, 1, 2, 3, 4, 6, 10, 12)
    now = failure_transitions(True, (6, 7, 8), held)
    assert now[-3:] == (("settled_to_surfaced", settled, surfaced),
                        ("settled_to_retired", settled, retired),
                        ("settled_to_expired", settled, int(S.EXPIRED)))
    before = failure_transitions(True, (6, 7, 8), (0, 1, 2, 3, 4, 6, 12))
    assert now[:-3] == before
    assert [n for n, _a, _b in before[len(TRANSITIONS_EXPIRY):]] == [
        "alive_to_surfaced", "surfaced_to_alive", "surfaced_to_beached", "surfaced_to_outside",
        "surfaced_to_expired", "alive_to_settled", "surfaced_to_settled", "alive_to_retired",
        "surfaced_to_retired"]
    names = lambda *a: [n for n, _a, _b in failure_transitions(*a)][len(TRANSITIONS):]
    assert names(False, (7,), held) == ["alive_to_settled"]
    assert names(False, (7, 8), held)[-1:] == ["settled_to_retired"]
    assert not any(n.startswith("settled") for n in names(False, (6, 8), held))
    # after the other late transitions
    assert names(False, (6, 7, 8), (5, 9, 10, 11))[-4:] == [
        "beached_to_retired", "beached_to_surfaced", "settled_to_surfaced", "settled_to_retired"]


# ---------------------------------------------------------------------------
# the reason ICEBERG
# ---------------------------------------------------------------------------

def test_iceberg_reason():
    """The code 12 is ``iceberg`` in the flags, the counts (only when it occurs) and the status
    line.  Red on the old source: no such code."""
    assert int(R.ICEBERG) == 12 and failure_reason_to_string(12) == "iceberg"
    assert "iceberg" not in count_failure_reasons(np.array([0, 3, 10], np.int8))
    counts = count_failure_reasons(np.array([0, 12, 10, 12], np.int8))
    assert list(counts)[-2:] == ["grounded", "iceberg"] and counts["iceberg"] == 2
    status = np.array([6, 6, 7, 8], np.int32)
    assert describe_statuses(status, np.array([12, 12, 10, 6], np.int8)) == (
        "alive 0, surfaced (iceberg) 2, settled (grounded) 1, retired (melted) 1")


def test_walk_refused_with_icebergs(sandbox):
    """``numerics.elem_search: walk`` is refused for a module that gives the reason ``ICEBERG``,
    naming it; ``local``, or modules with other reasons only, pass.

    Mutants: the check not called by the resolution -> red (the module resolves); the reason not
    tested -> red (the module ``other`` refused); the search not tested
    -> red (``local`` refused)."""
    parts = {"other": {"reasons": [int(R.FROZEN_IN), int(R.GROUNDED)]},
             "berg": {"reasons": [int(R.GROUNDED), int(R.ICEBERG)]}}
    walk, local = SimpleNamespace(elem_search="walk"), SimpleNamespace(elem_search="local")
    with pytest.raises(ValueError) as exc:
        registry._check_coast_hold(["other", "berg"], parts, walk)
    assert str(exc.value) == (
        "modules.berg: numerics.elem_search: walk keeps the element of a particle, which goes "
        "stale when it is held at a coast; valid: numerics.elem_search: local")
    registry._check_coast_hold(["other"], parts, walk)
    registry._check_coast_hold(["other", "berg"], parts, local)

    _register(ground_and_float, None, (GROUNDED, ICEBERG))
    with pytest.raises(ValueError, match="elem_search: walk keeps the element"):
        registry.resolve_modules({"berg": {}}, _facts("2d", elem_search="walk"))
    assert registry.resolve_modules({"berg": {}}, _facts("2d", elem_search="local"))
