"""The status resolver: every status change after the start of the step is
settled by one function with fixed rules.

The rules, in words:

* a proposal of ``NO_CHANGE`` requests nothing; with no requests the inputs
  come back as they are (the same objects);
* among the requested statuses the highest rank wins (``OUTSIDE`` above
  ``EXPIRED`` above ``RETIRED`` above ``BEACHED`` above ``SETTLED`` above
  ``SURFACED`` above ``ALIVE``); a tie on the status goes to the larger
  reason;
* a particle whose status changed in this step (after release and expiry)
  stays at least one step: proposals ranked below its current status are
  dropped, proposals of an equal or higher rank stay allowed;
* a depth override is applied only from a winning proposal; two winners
  with different overrides give the largest finite one;
* a proposal of the status the particle already has can only raise its
  reason, and its depth override applies only when its reason is at least
  the current one;
* the result does not depend on the order of the proposals;
* particles that are ``OUTSIDE``, ``EXPIRED``, ``RETIRED`` or
  ``NOT_RELEASED`` after the beaching hook ignore every proposal.

The loop tests pin the call in the step loop: once per step, after the
beaching hook, with each particle's status at the start of the step after
release and expiry.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine.status import (IGNORE_PROPOSALS, NO_CHANGE, RANK, StatusProposal,
                                resolve, resolve_state)

#: Every status a proposal may request, in rank order (lowest first).
PROPOSABLE = (S.ALIVE, S.SURFACED, S.SETTLED, S.BEACHED, S.RETIRED, S.EXPIRED, S.OUTSIDE)


def _arr(values, dtype):
    return np.asarray(values, dtype=dtype)


def _prop(status, reason, z=None):
    """A proposal; scalars are broadcast to one particle."""
    status = np.atleast_1d(_arr(status, np.int32))
    reason = np.atleast_1d(_arr(reason, np.int8))
    zo = None if z is None else np.atleast_1d(_arr(z, np.float64))
    return StatusProposal(status=status, reason=reason, z_override=zo)


def _one(after, now, reason_now, *proposals, z_now=0.0):
    """``resolve`` for one particle; returns ``(status, reason, z)`` as
    Python scalars (``reason`` ``None`` when untracked)."""
    st, rs, z = resolve(_arr([after], np.int32), _arr([now], np.int32),
                        None if reason_now is None else _arr([reason_now], np.int8),
                        _arr([z_now], np.float64), proposals)
    return int(st[0]), (None if rs is None else int(rs[0])), float(z[0])


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

def test_constants():
    """The rank order and the ignored set are the documented ones.
    Mutant: ``NOT_RELEASED`` missing from the ignored set: red."""
    assert NO_CHANGE == 0
    order = sorted(RANK, key=RANK.get)
    assert order == [int(s) for s in PROPOSABLE]
    assert int(S.NOT_RELEASED) not in RANK
    assert IGNORE_PROPOSALS == frozenset({int(S.OUTSIDE), int(S.EXPIRED), int(S.RETIRED),
                                          int(S.NOT_RELEASED)})


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------

def test_no_proposals_is_identity():
    """With no proposals the three inputs come back as the same objects;
    with proposals that all request nothing, the same values.
    Mutant: ``NO_CHANGE`` not filtered (code 0 taken as a request): the
    status 0 is refused or written: red."""
    after = _arr([1, 2, 1, 3], np.int32)
    now = _arr([1, 2, 2, 3], np.int32)
    reason = _arr([0, 0, 0, 2], np.int8)
    z = _arr([1.0, 2.0, 3.0, 4.0], np.float64)
    out = resolve(after, now, reason, z, ())
    assert out[0] is now and out[1] is reason and out[2] is z
    none = StatusProposal(status=np.zeros(4, np.int32), reason=np.zeros(4, np.int8),
                          z_override=np.full(4, 7.0))
    st, rs, zz = resolve(after, now, reason, z, (none, none))
    np.testing.assert_array_equal(st, now)
    np.testing.assert_array_equal(rs, reason)
    np.testing.assert_array_equal(zz, z)
    assert st.dtype == now.dtype and rs.dtype == reason.dtype and zz.dtype == z.dtype


# ---------------------------------------------------------------------------
# rank and ties
# ---------------------------------------------------------------------------

def test_rank_decides():
    """For every ordered pair of distinct proposable statuses on an ``ALIVE``
    particle that did not change in this step, the higher rank wins.
    Mutant: the larger status code wins (``SURFACED`` 6 above ``OUTSIDE`` 3): red."""
    for a, b in itertools.permutations(PROPOSABLE, 2):
        st, rs, _ = _one(S.ALIVE, S.ALIVE, 0, _prop(a, 1), _prop(b, 2))
        win = a if RANK[int(a)] > RANK[int(b)] else b
        assert st == int(win), (a, b, st)
        assert rs == (1 if win == a else 2)


def test_tie_takes_the_larger_reason():
    """The same status requested with reasons 3 and 8 gives reason 8, in
    both orders.  Mutant: the smaller reason wins: red."""
    for order in ((3, 8), (8, 3)):
        st, rs, _ = _one(S.ALIVE, S.ALIVE, 0, *(_prop(S.SETTLED, r) for r in order))
        assert (st, rs) == (int(S.SETTLED), 8)


# ---------------------------------------------------------------------------
# minimum residence
# ---------------------------------------------------------------------------

def test_minimum_residence():
    """A particle that became ``BEACHED`` in this step (``ALIVE`` at the
    start) drops ``ALIVE`` and ``SETTLED`` proposals; ``RETIRED`` wins;
    ``BEACHED`` with reason 9 sets the reason.  A particle ``BEACHED`` since
    before the step takes ``ALIVE``.
    Mutants: no residence rule: ``ALIVE`` wins on the entered particle: red;
    the rule also dropping higher ranks: ``RETIRED`` dropped: red; the rule
    comparing with the rank of the status at the start of the step
    (``SETTLED`` above ``ALIVE`` would pass): red."""
    A, B = int(S.ALIVE), int(S.BEACHED)
    assert _one(A, B, 0, _prop(S.ALIVE, 0)) == (B, 0, 0.0)
    assert _one(A, B, 0, _prop(S.SETTLED, 0)) == (B, 0, 0.0)
    assert _one(A, B, 0, _prop(S.ALIVE, 0), _prop(S.SETTLED, 0)) == (B, 0, 0.0)
    assert _one(A, B, 0, _prop(S.RETIRED, 6), _prop(S.ALIVE, 0)) == (int(S.RETIRED), 6, 0.0)
    assert _one(A, B, 0, _prop(S.BEACHED, 9)) == (B, 9, 0.0)
    # beached since before the step: leaving is allowed
    assert _one(B, B, 0, _prop(S.ALIVE, 0)) == (A, 0, 0.0)
    assert _one(B, B, 0, _prop(S.SETTLED, 0)) == (int(S.SETTLED), 0, 0.0)


# ---------------------------------------------------------------------------
# depth override
# ---------------------------------------------------------------------------

def test_depth_override_only_for_the_winner():
    """A loser's override is never applied; a winner's is; two winners with
    3.0 and 5.0 give 5.0 in both orders; a proposal of the winning status
    with a smaller reason (a loser) and a finite override leaves ``z``.
    Mutants: any finite override applied: red; the first winner's override
    taken: red in one order; overrides matched by the winning status instead
    of the winning status and reason: red on the last case."""
    A = int(S.ALIVE)
    # the winner (RETIRED) has no override, the loser (SETTLED) has one
    assert _one(A, A, 0, _prop(S.RETIRED, 0), _prop(S.SETTLED, 0, 4.0), z_now=1.0)[2] == 1.0
    # the winner carries one
    assert _one(A, A, 0, _prop(S.RETIRED, 0, 4.0), _prop(S.SETTLED, 0), z_now=1.0)[2] == 4.0
    # a NaN override is none
    assert _one(A, A, 0, _prop(S.SETTLED, 0, np.nan), z_now=1.0)[2] == 1.0
    for order in ((3.0, 5.0), (5.0, 3.0)):
        out = _one(A, A, 0, *(_prop(S.SETTLED, 2, z) for z in order), z_now=1.0)
        assert out == (int(S.SETTLED), 2, 5.0), order
    # same status, reasons 4 and 8: only the reason-4 loser carries an override
    for props in ((_prop(S.SETTLED, 4, 2.5), _prop(S.SETTLED, 8)),
                  (_prop(S.SETTLED, 8), _prop(S.SETTLED, 4, 2.5))):
        assert _one(A, A, 0, *props, z_now=1.0) == (int(S.SETTLED), 8, 1.0)


# ---------------------------------------------------------------------------
# same-status proposals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entered", [True, False])
def test_same_status_proposal_never_lowers_the_reason(entered):
    """``BEACHED`` with reason 9: a ``BEACHED`` proposal with reason 0 and an
    override keeps reason 9 and ``z``; with reason 9 the override applies;
    an ``ALIVE`` + ``BEACHED`` pair keeps ``BEACHED`` 9 (not entered);
    ``RETIRED`` 6 replaces the reason by 6; ``SETTLED`` 10 met by
    ``SETTLED`` 0 keeps 10.
    Mutants: the winner's reason applied unconditionally: red; the larger
    reason kept also when the status changes (``RETIRED`` keeps 9): red; the
    override applied whatever the reason (``z`` becomes 2.0): red."""
    B = int(S.BEACHED)
    after = int(S.ALIVE) if entered else B
    assert _one(after, B, 9, _prop(S.BEACHED, 0, 2.0), z_now=1.0) == (B, 9, 1.0)
    assert _one(after, B, 9, _prop(S.BEACHED, 9, 2.0), z_now=1.0) == (B, 9, 2.0)
    assert _one(after, B, 9, _prop(S.ALIVE, 0), _prop(S.BEACHED, 0), z_now=1.0) == (B, 9, 1.0)
    assert _one(after, B, 9, _prop(S.RETIRED, 6), z_now=1.0) == (int(S.RETIRED), 6, 1.0)
    T = int(S.SETTLED)
    after_t = int(S.ALIVE) if entered else T
    assert _one(after_t, T, 10, _prop(S.SETTLED, 0, 2.0), z_now=1.0) == (T, 10, 1.0)
    assert _one(after_t, T, 10, _prop(S.SETTLED, 10, 2.0), z_now=1.0) == (T, 10, 2.0)


# ---------------------------------------------------------------------------
# order independence (against a per-particle oracle)
# ---------------------------------------------------------------------------

def _oracle(after, now, reason_now, z_now, proposals):
    """The rules written per particle in plain Python."""
    P = len(now)
    st_out = list(int(s) for s in now)
    rs_out = None if reason_now is None else [int(r) for r in reason_now]
    z_out = [float(z) for z in z_now]
    for p in range(P):
        if int(now[p]) in IGNORE_PROPOSALS:
            continue
        entered = int(now[p]) != int(after[p])
        cands = []
        for pr in proposals:
            s = int(pr.status[p])
            if s == NO_CHANGE:
                continue
            if entered and RANK[s] < RANK[int(now[p])]:
                continue
            zo = None if pr.z_override is None else float(pr.z_override[p])
            cands.append((RANK[s], int(pr.reason[p]), s, zo))
        if not cands:
            continue
        best = max((c[0], c[1]) for c in cands)
        win_s = [c[2] for c in cands if (c[0], c[1]) == best][0]
        win_r = best[1]
        zs = [c[3] for c in cands if (c[0], c[1]) == best
              and c[3] is not None and not np.isnan(c[3])]
        win_z = max(zs) if zs else None
        same = win_s == int(now[p])
        st_out[p] = win_s
        apply_z = True
        if rs_out is not None:
            if same:
                apply_z = win_r >= rs_out[p]
                rs_out[p] = max(rs_out[p], win_r)
            else:
                rs_out[p] = win_r
        if apply_z and win_z is not None:
            z_out[p] = win_z
    return (np.asarray(st_out, np.int32),
            None if rs_out is None else np.asarray(rs_out, np.int8),
            np.asarray(z_out, np.float64))


def _random_case(seed, P=64):
    rng = np.random.default_rng(seed)
    pool_s = (int(S.SURFACED), int(S.BEACHED), int(S.RETIRED))
    pool_r = (3, 9)
    now_pool = np.array([int(S.ALIVE), int(S.SURFACED), int(S.BEACHED), int(S.SETTLED),
                         int(S.OUTSIDE), int(S.NOT_RELEASED)], np.int32)
    now = rng.choice(now_pool, P).astype(np.int32)
    entered = rng.random(P) < 0.5
    after = np.where(entered, np.int32(S.ALIVE), now).astype(np.int32)
    after[(now == S.ALIVE) & entered] = int(S.BEACHED)
    reason_now = rng.choice(np.array([0, 3, 9], np.int8), P).astype(np.int8)
    z_now = rng.uniform(0.0, 10.0, P)
    props = []
    for _ in range(4):
        st = np.where(rng.random(P) < 0.2, NO_CHANGE, rng.choice(pool_s, P)).astype(np.int32)
        rs = rng.choice(np.array(pool_r, np.int8), P).astype(np.int8)
        zo = np.where(rng.random(P) < 0.4, np.nan, rng.uniform(0.0, 50.0, P))
        props.append([st, rs, zo])
    # planted: two proposals share the winning key with distinct finite overrides
    for p, (s, r) in zip(range(8), itertools.cycle([(int(S.RETIRED), 9), (int(S.BEACHED), 9)])):
        now[p], after[p] = int(S.ALIVE), int(S.ALIVE)
        props[0][0][p], props[0][1][p], props[0][2][p] = s, r, 11.0 + p
        props[1][0][p], props[1][1][p], props[1][2][p] = s, r, 31.0 + p
        props[2][0][p], props[3][0][p] = NO_CHANGE, NO_CHANGE
    # planted: a same-status winner below the current reason
    for p in range(8, 12):
        now[p], after[p], reason_now[p] = int(S.BEACHED), int(S.BEACHED), 9
        for k in range(4):
            props[k][0][p] = NO_CHANGE
        props[0][0][p], props[0][1][p], props[0][2][p] = int(S.BEACHED), 3, 44.0
    proposals = [StatusProposal(status=s, reason=r, z_override=z) for s, r, z in props]
    return after, now, reason_now, z_now, proposals


def test_order_independence():
    """Four proposals on 64 particles from a pool of 3 statuses x 2 reasons,
    NaN-sprinkled overrides, random current statuses and changes in this
    step, plus planted particles with two tied winners carrying distinct
    finite overrides and with a same-status winner below the current reason:
    all 24 orders give the same result, equal to a per-particle oracle.
    Mutant: the last of the tied winners gives the override: red."""
    after, now, reason_now, z_now, proposals = _random_case(20261214)
    # the planted cases exist
    tied = 0
    for p in range(len(now)):
        keys = [(RANK.get(int(pr.status[p]), -1), int(pr.reason[p]), float(pr.z_override[p]))
                for pr in proposals if int(pr.status[p]) != NO_CHANGE]
        if not keys:
            continue
        top = max(k[:2] for k in keys)
        zs = {k[2] for k in keys if k[:2] == top and np.isfinite(k[2])}
        tied += len(zs) >= 2
    assert tied >= 1
    below = np.flatnonzero((now == S.BEACHED) & (after == S.BEACHED) & (reason_now == 9)
                           & (proposals[0].status == S.BEACHED) & (proposals[0].reason == 3))
    assert below.size >= 1
    expected = _oracle(after, now, reason_now, z_now, proposals)
    assert np.any(expected[2] != z_now) and np.any(expected[0] != now)
    for perm in itertools.permutations(proposals):
        got = resolve(after, now, reason_now, z_now, perm)
        for g, e in zip(got, expected):
            np.testing.assert_array_equal(g, e)
    # untracked reasons: the same statuses and depths by the oracle
    expected_u = _oracle(after, now, None, z_now, proposals)
    for perm in itertools.permutations(proposals):
        got = resolve(after, now, None, z_now, perm)
        assert got[1] is None
        np.testing.assert_array_equal(got[0], expected_u[0])
        np.testing.assert_array_equal(got[2], expected_u[2])


# ---------------------------------------------------------------------------
# terminal and dormant particles
# ---------------------------------------------------------------------------

def test_terminal_and_dormant_ignore_proposals():
    """``OUTSIDE``, ``EXPIRED``, ``RETIRED`` and ``NOT_RELEASED`` particles
    keep status, reason and depth under a proposal of every rank (and an
    ``OUTSIDE`` proposal with a larger reason), also a particle that became
    ``OUTSIDE`` in this step.
    Mutants: ``NOT_RELEASED`` missing from the ignored set: red; the set
    judged on the status at the start of the step: the fresh ``OUTSIDE``
    particle takes the larger reason: red."""
    for now in (S.OUTSIDE, S.EXPIRED, S.RETIRED, S.NOT_RELEASED):
        for s in PROPOSABLE:
            out = _one(now, now, 1, _prop(s, 10, 9.0), z_now=1.0)
            assert out == (int(now), 1, 1.0), (now, s, out)
    # became OUTSIDE in this step (ALIVE at its start)
    for s in PROPOSABLE:
        out = _one(S.ALIVE, S.OUTSIDE, 2, _prop(s, 10, 9.0), z_now=1.0)
        assert out == (int(S.OUTSIDE), 2, 1.0), (s, out)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _base(P=4):
    return (np.ones(P, np.int32), np.ones(P, np.int32), np.zeros(P, np.int8),
            np.zeros(P, np.float64))


def _good(P=4):
    return dict(status=np.full(P, int(S.SETTLED), np.int32), reason=np.zeros(P, np.int8),
                z_override=np.full(P, np.nan))


_BAD = {
    "status length": ("status", lambda P: np.ones(P + 1, np.int32)),
    "reason length": ("reason", lambda P: np.zeros(P - 1, np.int8)),
    "z_override length": ("z_override", lambda P: np.zeros(P + 1)),
    "status (P, 1)": ("status", lambda P: np.ones((P, 1), np.int32)),
    "reason (P, 1)": ("reason", lambda P: np.zeros((P, 1), np.int8)),
    "z_override (P, 1)": ("z_override", lambda P: np.zeros((P, 1))),
    "status float": ("status", lambda P: np.ones(P, np.float64)),
    "status bool": ("status", lambda P: np.ones(P, np.bool_)),
    "reason float": ("reason", lambda P: np.zeros(P, np.float32)),
    "reason bool": ("reason", lambda P: np.zeros(P, np.bool_)),
    "z_override int": ("z_override", lambda P: np.zeros(P, np.int64)),
    "z_override +inf": ("z_override", lambda P: np.array([np.inf] + [np.nan] * (P - 1))),
    "z_override -inf": ("z_override", lambda P: np.array([np.nan] * (P - 1) + [-np.inf])),
    "status 4": ("status", lambda P: np.full(P, int(S.NOT_RELEASED), np.int32)),
    "status 99": ("status", lambda P: np.array([1] * (P - 1) + [99], np.int32)),
    "status -1": ("status", lambda P: np.array([-1] + [1] * (P - 1), np.int32)),
    "reason -1": ("reason", lambda P: np.array([-1] + [0] * (P - 1), np.int8)),
    "reason 12": ("reason", lambda P: np.array([0] * (P - 1) + [12], np.int8)),
}


@pytest.mark.parametrize("case", sorted(_BAD))
def test_invalid_proposals_are_refused(case):
    """Each broken contract is a ``ValueError`` naming the proposal's index
    and the field.  Mutant: any one check removed: its case red."""
    field, make = _BAD[case]
    P = 4
    kw = _good(P)
    kw[field] = make(P)
    good = StatusProposal(**_good(P))
    with pytest.raises(ValueError, match=rf"proposal 1\b.*\b{field}\b"):
        resolve(*_base(P), (good, StatusProposal(**kw)))


def test_valid_edge_proposals_are_accepted():
    """A NaN override, no override, an all-``NO_CHANGE`` proposal, unsigned
    and narrow integer kinds are accepted."""
    P = 4
    props = (StatusProposal(**_good(P)),
             StatusProposal(status=np.zeros(P, np.uint8), reason=np.full(P, 10, np.int64)),
             StatusProposal(status=np.full(P, int(S.ALIVE), np.int16),
                            reason=np.zeros(P, np.uint8), z_override=np.full(P, 3.0, np.float32)))
    st, rs, z = resolve(*_base(P), props)
    np.testing.assert_array_equal(st, np.full(P, int(S.SETTLED)))
    np.testing.assert_array_equal(rs, np.zeros(P))
    np.testing.assert_array_equal(z, np.zeros(P))


# ---------------------------------------------------------------------------
# untracked reasons and the state helper
# ---------------------------------------------------------------------------

def test_untracked_reason():
    """Without reasons (``None``) the statuses are resolved, ties still by
    the proposals' reasons, overrides from the winner, ``None`` returned."""
    A = int(S.ALIVE)
    assert _one(A, A, None, _prop(S.SETTLED, 3, 1.0), _prop(S.SETTLED, 8, 2.0),
                z_now=0.5) == (int(S.SETTLED), None, 2.0)
    # the same status as now: the winner's override applies (no reason to compare)
    assert _one(A, int(S.BEACHED), None, _prop(S.BEACHED, 0, 2.0)) == (int(S.BEACHED), None, 2.0)


def test_resolve_state():
    """No proposals: the same state object.  A winning proposal: a new state
    with the new arrays and every other field and property carried; the
    input state unchanged."""
    from kelp.core.particles import make_state
    st0 = make_state(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]),
                     np.array([1.0, 2.0, 3.0]))
    st0 = st0.replace(failure_reason=np.zeros(3, np.int8),
                      release_step=np.array([0, 0, 1], np.int64),
                      elem=np.array([3, 4, -1], np.int32))
    st0 = st0.replace(extras={"wet_streak": np.array([0, 1, 2], np.int32)})
    after = st0.status
    assert resolve_state(st0, after, ()) is st0
    assert resolve_state(st0, after) is st0
    nothing = StatusProposal(status=np.zeros(3, np.int32), reason=np.zeros(3, np.int8))
    assert resolve_state(st0, after, (nothing,)) is st0
    snap = {k: np.copy(getattr(st0, k)) for k in ("status", "failure_reason", "z")}
    prop = StatusProposal(status=np.array([0, int(S.SETTLED), 0], np.int32),
                          reason=np.array([0, 7, 0], np.int8),
                          z_override=np.array([np.nan, 9.0, 8.0]))
    st1 = resolve_state(st0, after, [prop])
    assert st1 is not st0
    np.testing.assert_array_equal(st1.status, [1, int(S.SETTLED), 1])
    np.testing.assert_array_equal(st1.failure_reason, [0, 7, 0])
    np.testing.assert_array_equal(st1.z, [1.0, 9.0, 3.0])
    assert st1.status.dtype == st0.status.dtype
    assert st1.failure_reason.dtype == st0.failure_reason.dtype
    for name in ("lon", "lat", "nearest_node", "release_step", "elem"):
        assert getattr(st1, name) is getattr(st0, name)
    assert st1.extras["wet_streak"] is st0.extras["wet_streak"]
    for k, v in snap.items():
        np.testing.assert_array_equal(getattr(st0, k), v)


# ---------------------------------------------------------------------------
# the call in the step loop
# ---------------------------------------------------------------------------

def _spy(monkeypatch):
    """Replace the loop's resolver by a recorder around the real one."""
    import kelp.tracking as tracking
    from kelp.engine import status as status_mod
    calls = []

    def spy(state, status_after_activation, proposals=()):
        calls.append((np.array(status_after_activation, copy=True),
                      np.array(state.status, copy=True), tuple(proposals)))
        return status_mod.resolve_state(state, status_after_activation, proposals)

    monkeypatch.setattr(tracking, "resolve_state", spy)
    return calls


def test_loop_resolves_after_the_beaching_hook(tmp_path, monkeypatch):
    """Depth beaching on the 5x5 beaching mesh (``use_eta``, ``resuspension:
    auto``, ``min_wet_steps: 2``): particles 1-3 strand at step 1, particle 0
    in deep water never does.  The resolver is called once per step, with no
    proposals; at step 1 it sees the status at the start of the step
    ``ALIVE`` and the post-hook status ``BEACHED`` for particles 1-3.
    Mutants: the call removed: red; the call before the beaching hook: the
    resolver sees ``ALIVE`` at step 1: red."""
    from tests._gen_golden_stores import _beach, _ds, _init, _mesh, _run_direct
    calls = _spy(monkeypatch)
    mesh = _mesh(lambda lon, lat: np.where(lon == 0.0, 50.0, 1.0))
    eta = [0.0, -0.9, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    init = _init([0.1, 1.45, 2.55, 3.05], [2.05, 1.55, 2.45, 1.2], reasons=True)
    n_steps = 8
    _run_direct(tmp_path / "traj.nc", mesh, _ds(mesh, eta, u=0.05), init,
                _beach(criteria=["depth"], use_eta=True, resuspension="auto",
                       min_wet_steps=2),
                n_steps=n_steps)
    assert len(calls) == n_steps
    assert all(c[2] == () for c in calls)
    A, B = int(S.ALIVE), int(S.BEACHED)
    after0, now0, _ = calls[0]
    assert list(after0) == [A] * 4 and list(now0) == [A] * 4
    after1, now1, _ = calls[1]
    assert list(after1) == [A] * 4
    assert list(now1) == [A, B, B, B]
    # the status at the start of a later step is the outcome of the previous one
    assert list(calls[2][0]) == [A, B, B, B]


def test_loop_takes_the_status_after_expiry(monkeypatch):
    """A 2-D run with a maximum age of 2 steps and a particle that stays
    inside: the resolver is called once per step, and from the expiry step
    (step 2) on the status at the start of the step it receives is
    ``EXPIRED``.  Mutant: the status taken before expiry passed: ``ALIVE``
    at step 2: red."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    from tests import _stats_synth as synth
    calls = _spy(monkeypatch)
    case = synth.case_2d(n_time=8, u=0.01)
    num = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    st = make_state(np.array([5.0]), np.array([5.0]))
    n_steps = 4
    synth.run(case, st, num, n_steps=n_steps, max_age_steps=2)
    assert len(calls) == n_steps
    E, A = int(S.EXPIRED), int(S.ALIVE)
    assert [int(c[0][0]) for c in calls] == [A, A, E, E]
    assert [int(c[1][0]) for c in calls] == [A, A, E, E]


def test_loop_resolved_state_reaches_the_writer(tmp_path, monkeypatch):
    """The 2-D case with a trajectory file: particle 0 leaves the domain
    inside the integrator at step 0, particle 1 stays inside.  At step 2 the
    resolver gets a proposal (particle 1 -> ``OUTSIDE``) and resolves it with
    the real rules.  At step 0 the resolver receives the status at the start
    of the step ``ALIVE`` for particle 0 next to its post-step ``OUTSIDE``;
    the record written at step 2 already carries the resolved ``OUTSIDE`` of
    particle 1, and the next step starts from it.  Mutants: the status at the
    start of the step taken after the integrator: ``OUTSIDE`` at step 0: red;
    the resolved state not assigned back: particle 1 never ``OUTSIDE``: red;
    the call after the writer: the step-2 record shows ``ALIVE``: red."""
    import kelp.tracking as tracking
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    from kelp.engine import status as status_mod
    from kelp.writers import load_trajectories
    from tests import _stats_synth as synth
    O, A = int(S.OUTSIDE), int(S.ALIVE)
    calls = []

    def spy(state, status_after_activation, proposals=()):
        calls.append((np.array(status_after_activation, copy=True),
                      np.array(state.status, copy=True)))
        if len(calls) == 3:
            proposals = (StatusProposal(
                status=np.array([NO_CHANGE, O], dtype=np.int32),
                reason=np.array([0, int(R.OUT_OF_BOUNDS)], dtype=np.int8)),)
        return status_mod.resolve_state(state, status_after_activation, proposals)

    monkeypatch.setattr(tracking, "resolve_state", spy)
    case = synth.case_2d(n_time=8, u=0.3)
    num = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True)
    st = make_state(np.array([6.995, 4.0]), np.array([5.0, 5.0]))
    n_steps = 4
    path = tmp_path / "traj.nc"
    synth.run(case, st, num, n_steps=n_steps, path=path)
    assert len(calls) == n_steps
    # step 0: particle 0 left inside the integrator
    assert list(calls[0][0]) == [A, A] and list(calls[0][1]) == [O, A]
    # the step after the proposal starts from the resolved status
    assert list(calls[3][0]) == [O, O]
    status = np.asarray(load_trajectories(str(path))["status"])
    first = status.shape[1] - n_steps          # records before step 0
    assert list(status[1, :first + 2]) == [A] * (first + 2)
    assert int(status[1, first + 2]) == O      # the record of step 2


def test_signed_zero_overrides_do_not_depend_on_the_order():
    """Two tied winning proposals with the depth overrides ``-0.0`` and
    ``+0.0`` give the same bits in either order (``+0.0``).  Mutant: the
    zero not normalised: ``-0.0`` in one order: red."""
    A, B = int(S.ALIVE), int(S.SETTLED)
    p1 = _prop([B], [int(R.MORTALITY)], z=[-0.0])
    p2 = _prop([B], [int(R.MORTALITY)], z=[0.0])
    zs = []
    for props in ((p1, p2), (p2, p1)):
        _, _, z = resolve(np.array([A], np.int32), np.array([A], np.int32),
                          np.array([0], np.int8), np.array([5.0]), props)
        zs.append(z)
    assert zs[0].tobytes() == zs[1].tobytes()
    assert not np.signbit(zs[0][0]) and zs[0][0] == 0.0
