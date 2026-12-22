"""The compiled beaching draws and the landfast rule of the resuspension.

The stochastic stranding and resuspension decisions are drawn by one
compiled kernel, ``_bernoulli_draws``.  Its oracle here is a private copy
of the per-particle Python loop it replaced, built on ``_u01``: the kernel
must equal it bit for bit, at every thread count, for every key (seeds at
and above ``2**63`` included), and its draws are ORed into the decisions of
the deterministic criteria, never written over them.

A ``BEACHED`` particle whose reason is ``LANDFAST`` is left out of the whole
resuspension block: it never resuspends and its wet-step counter is 0.
"""
import numpy as np
import pytest

from kelp.core.particles import ParticleStatus, StatusReason
from kelp.numerics import beaching
from kelp.numerics.beaching import (
    COMP_BEACH, COMP_RESUSP, RESUSP_AUTO, RESUSP_BOTH, RESUSP_STOCH,
    _u01, evaluate_beaching,
)

from tests._bitwise import _numba_disable_jit
from tests.test_beaching import _args, _grid_mesh, _state_at, _vel

try:
    import numba
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

THREAD_COUNTS = (1, 2, 3)


def _kernel():
    # Looked up at call time so that every test of the kernel fails on a
    # source without it, while the tests through evaluate_beaching still run.
    return beaching._bernoulli_draws


def _call(mask, p, seed, real_id, pid_offset, step_i, comp, fn=None):
    fn = _kernel() if fn is None else fn
    return fn(mask, float(p), np.uint64(seed), np.uint64(real_id),
              np.uint64(pid_offset), np.uint64(step_i), np.uint64(comp))


def _oracle(mask, p, seed, real_id, pid_offset, step_i, comp, order=None):
    """The per-particle loop of KELP 1.3.0 (the draws the kernel replaces)."""
    out = np.zeros(mask.shape[0], dtype=np.bool_)
    idx = np.nonzero(mask)[0]
    if order is not None:
        idx = idx[order]
    for i in idx:
        if _u01(seed, real_id, int(i) + int(pid_offset), step_i, comp) < p:
            out[i] = True
    return out


def _run_at_threads(n_threads, fn):
    """Run ``fn()`` with Numba set to ``n_threads`` (skip where impossible)."""
    if not HAS_NUMBA or _numba_disable_jit():
        if n_threads != 1:
            pytest.skip("no compiled threads without the JIT")
        return fn()
    if n_threads > numba.config.NUMBA_NUM_THREADS:
        pytest.skip(f"n_threads={n_threads} exceeds NUMBA_NUM_THREADS="
                    f"{numba.config.NUMBA_NUM_THREADS}")
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(n_threads)
        return fn()
    finally:
        numba.set_num_threads(before)


# ---------------------------------------------------------------------------
# The kernel against the loop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 5, 2**63 + 7, 2**64 - 1])
def test_draws_equal_the_1_3_0_loop(seed):
    """Bit for bit the loop, over seeds, realizations, offsets, steps,
    components and probabilities.  Red on a key without ``pid_offset``, on
    ``step_i`` and the component swapped, and on the component ignored."""
    rng = np.random.default_rng(seed % 1000)
    P = 2000
    mask = rng.random(P) < 0.3
    for real_id in (0, 3):
        for pid_offset in (0, 1000, 2**40):
            for step_i in (0, 17, 10**6):
                for comp in (COMP_BEACH, COMP_RESUSP):
                    for p in (0.0, 0.3, 0.999999, 1.0):
                        got = _call(mask, p, seed, real_id, pid_offset,
                                    step_i, comp)
                        want = _oracle(mask, p, seed, real_id, pid_offset,
                                       step_i, comp)
                        assert got.dtype == np.bool_
                        assert np.array_equal(got, want), (
                            real_id, pid_offset, step_i, comp, p)
    # the two components draw differently (a component ignored is red)
    a = _call(mask, 0.5, seed, 0, 0, 17, COMP_BEACH)
    b = _call(mask, 0.5, seed, 0, 0, 17, COMP_RESUSP)
    assert not np.array_equal(a, b)


def test_draws_are_strict_at_the_boundary():
    """``u < p``: a draw with ``p == u`` is False, with the next double True.
    Red on ``<=`` and on the naive ``float(h) * 2**-64``."""
    P = 64
    mask = np.ones(P, dtype=np.bool_)
    seed, real_id, pid_offset, step_i, comp = 2**63 + 11, 2, 7, 123, COMP_BEACH
    for i in range(P):
        u_i = _u01(seed, real_id, i + pid_offset, step_i, comp)
        at = _call(mask, u_i, seed, real_id, pid_offset, step_i, comp)
        above = _call(mask, np.nextafter(u_i, 2.0), seed, real_id,
                      pid_offset, step_i, comp)
        assert not at[i], i
        assert above[i], i


@pytest.mark.parametrize("n_threads", THREAD_COUNTS)
def test_draws_independent_of_thread_count(n_threads):
    """Equal to the loop at every thread count.  Red on a compacted key (the
    number of masked particles before ``i``)."""
    rng = np.random.default_rng(20000)
    P = 20000
    mask = rng.random(P) < 0.4
    args = (0.37, 2**64 - 3, 1, 500, 4321, COMP_RESUSP)
    got = _run_at_threads(n_threads, lambda: _call(mask, *args))
    assert np.array_equal(got, _oracle(mask, *args))


def test_draw_depends_only_on_its_own_key():
    """Two masks that agree on a set S give the same draws on S.  Red on a
    compacted key."""
    rng = np.random.default_rng(3)
    P = 3000
    m1 = rng.random(P) < 0.5
    m2 = rng.random(P) < 0.5
    S = rng.random(P) < 0.5
    m2[S] = m1[S]
    args = (0.5, 99, 0, 0, 8, COMP_BEACH)
    r1 = _call(m1, *args)
    r2 = _call(m2, *args)
    assert np.array_equal(r1[S], r2[S])
    assert (m1 != m2).any()           # the masks differ outside S


def test_draws_do_not_depend_on_evaluation_order():
    """The loop evaluated over a random permutation of the masked particles
    gives the kernel's result: a particle's key is its own index plus the
    shard offset, not its place in the evaluation.  Red on a compacted key."""
    rng = np.random.default_rng(11)
    P = 4000
    mask = rng.random(P) < 0.3
    args = (0.45, 31, 2, 3, 77, COMP_RESUSP)
    order = rng.permutation(int(mask.sum()))
    assert np.array_equal(_call(mask, *args),
                          _oracle(mask, *args, order=order))


def test_shard_slice_equals_whole():
    """The draws of a slice ``[a:b]`` with ``pid_offset = a`` equal the
    draws of the whole set sliced.  Red with ``pid_offset`` dropped."""
    rng = np.random.default_rng(5)
    P = 2500
    mask = rng.random(P) < 0.5
    whole = _call(mask, 0.5, 5, 0, 0, 12, COMP_BEACH)
    for a, b in ((0, 700), (700, 1900), (1900, P), (3, 4)):
        part = _call(mask[a:b].copy(), 0.5, 5, 0, a, 12, COMP_BEACH)
        assert np.array_equal(part, whole[a:b]), (a, b)


def test_python_body_equals_jit():
    """The kernel's Python body gives the compiled result."""
    fn = _kernel()
    if not hasattr(fn, "py_func"):
        pytest.skip("no compiled body to compare")
    rng = np.random.default_rng(8)
    P = 600
    mask = rng.random(P) < 0.5
    for seed in (0, 2**63 + 7, 2**64 - 1):
        for p in (0.0, 0.3, 1.0):
            args = (p, seed, 3, 2**40, 10**6, COMP_RESUSP)
            jit = _call(mask, *args)
            py = _call(mask, *args, fn=fn.py_func)
            assert np.array_equal(py, jit), (seed, p)
            assert np.array_equal(py, _oracle(mask, *args)), (seed, p)


def test_draws_fresh_buffer():
    """A new array, False wherever the mask is False even with ``p = 1``."""
    rng = np.random.default_rng(9)
    mask = rng.random(500) < 0.5
    keep = mask.copy()
    out = _call(mask, 1.0, 1, 0, 0, 0, COMP_BEACH)
    assert out is not mask
    assert not np.shares_memory(out, mask)
    assert np.array_equal(mask, keep)
    assert np.array_equal(out, mask)
    assert not out[~mask].any()


# ---------------------------------------------------------------------------
# Through evaluate_beaching: the draws are ORed into the decisions
# ---------------------------------------------------------------------------

def test_stochastic_stranding_keeps_the_depth_decision():
    """A dry particle in the zone strands by depth although its draw cannot
    fire (``p == 0``).  Red when the draws are written over the decisions."""
    assert 1.0 - np.exp(-abs(3600.0) / 1e30) == 0.0
    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
    mesh.depth[12] = 0.1                          # dry and inside the zone
    st = _state_at(mesh, 2.0, 2.0)
    args = _args(use_depth=True, use_stochastic=True, t_beach=1e30,
                 dt=3600.0)
    to_beach, _, _ = evaluate_beaching(st, mesh, _vel(mesh), args)
    assert to_beach[0]


def test_stochastic_release_keeps_the_auto_decision():
    """With ``auto_or_stochastic`` a particle released by the wet-step rule
    stays released although its draw cannot fire (``p_r == 0``).  Red when
    the draws are written over the decisions."""
    assert 1.0 - np.exp(-abs(3600.0) / 1e30) == 0.0
    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))  # wet
    st = _state_at(mesh, 2.0, 2.0, status=ParticleStatus.BEACHED)
    args = _args(resuspension=RESUSP_BOTH, t_resuspend=1e30,
                 min_wet_steps=1, dt=3600.0)
    _, to_release, streak = evaluate_beaching(st, mesh, _vel(mesh), args)
    assert to_release[0]
    assert streak[0] == 0


# ---------------------------------------------------------------------------
# LANDFAST
# ---------------------------------------------------------------------------

def _two_beached(mesh, reasons):
    n = 2 if reasons is None else len(reasons)
    st = _state_at(mesh, np.full(n, 2.0), np.full(n, 2.0))
    st = st.replace(status=np.full(n, ParticleStatus.BEACHED, dtype=np.int32))
    if reasons is not None:
        st = st.replace(failure_reason=np.asarray(reasons, dtype=np.int8))
    return st


@pytest.mark.parametrize("mode", ["auto", "stochastic"])
def test_landfast_never_resuspends(mode):
    """The landfast particle is never released and its counter is 0; the
    others, one without a reason and one with another reason, are released.
    Red without the skip, red when the final reset leaves the landfast
    counter at its incoming value, and red when every non-zero reason is
    taken for landfast."""
    assert int(StatusReason.LANDFAST) == 9
    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))  # wet
    st = _two_beached(mesh, [StatusReason.LANDFAST, StatusReason.NONE,
                             StatusReason.TRAPPED])
    incoming = np.array([1, 1, 1], dtype=np.int32)
    if mode == "auto":
        args = _args(resuspension=RESUSP_AUTO, min_wet_steps=2)
    else:
        assert 1.0 - np.exp(-abs(3600.0) / 1.0) == 1.0
        args = _args(resuspension=RESUSP_STOCH, t_resuspend=1.0)
    _, to_release, streak = evaluate_beaching(
        st, mesh, _vel(mesh), args, wet_streak=incoming)
    assert to_release.tolist() == [False, True, True]
    assert streak.tolist() == [0, 0, 0]
    assert incoming.tolist() == [1, 1, 1]         # the input is not changed


@pytest.mark.parametrize("mode", ["auto", "stochastic"])
def test_landfast_needs_tracked_reasons(mode):
    """Without tracked reasons both particles behave as in KELP 1.3.0."""
    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
    if mode == "auto":
        args = _args(resuspension=RESUSP_AUTO, min_wet_steps=2)
    else:
        args = _args(resuspension=RESUSP_STOCH, t_resuspend=1.0)
    incoming = np.array([1, 1], dtype=np.int32)
    got = evaluate_beaching(_two_beached(mesh, None), mesh, _vel(mesh), args,
                            wet_streak=incoming)
    ref = evaluate_beaching(_two_beached(mesh, [0, 0]), mesh, _vel(mesh),
                            args, wet_streak=incoming)
    for g, r in zip(got, ref):
        assert np.array_equal(g, r)
    assert got[1].tolist() == [True, True]


def test_landfast_leaves_other_draws_alone():
    """Marking some particles landfast changes no other particle's decision
    or counter."""
    mesh = _grid_mesh(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
    P = 50
    rng = np.random.default_rng(50)
    lon = rng.uniform(0.5, 3.5, P)
    lat = rng.uniform(0.5, 3.5, P)
    st = _state_at(mesh, lon, lat)
    st = st.replace(status=np.full(P, ParticleStatus.BEACHED, dtype=np.int32),
                    failure_reason=np.zeros(P, dtype=np.int8))
    args = _args(resuspension=RESUSP_BOTH, t_resuspend=3600.0 / np.log(2.0),
                 min_wet_steps=3, seed=2**63 + 1, step_i=40, pid_offset=17)
    incoming = rng.integers(0, 3, P).astype(np.int32)
    _, rel0, s0 = evaluate_beaching(st, mesh, _vel(mesh), args,
                                    wet_streak=incoming)
    landfast = rng.random(P) < 0.4
    reasons = np.zeros(P, dtype=np.int8)
    reasons[landfast] = StatusReason.LANDFAST
    _, rel1, s1 = evaluate_beaching(st.replace(failure_reason=reasons), mesh,
                                    _vel(mesh), args, wet_streak=incoming)
    assert landfast.any() and (~landfast).any()
    assert rel0[landfast].any()                   # some would have released
    assert (~rel0[~landfast]).any() and rel0[~landfast].any()
    assert np.array_equal(rel1[~landfast], rel0[~landfast])
    assert np.array_equal(s1[~landfast], s0[~landfast])
    assert not rel1[landfast].any()
    assert not s1[landfast].any()


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.longdouble])
def test_other_float_probability_keeps_the_1_3_0_comparison(dtype):
    """A probability of a NumPy float type other than float64 (a timescale
    given as such in a config built in Python) is compared as KELP 1.3.0
    compares it, ``_u01(...) < p`` under NumPy's promotion rules: in float32
    or float16 for those, in long double for that.  The test puts ``p`` on
    the rounding boundary of one particle's draw.  Mutant: ``p`` widened to
    float64: that particle's decision flips: red."""
    args = _args(seed=0)
    P = 4096
    u = np.array([_u01(args.seed, args.real_id, i + int(args.pid_offset),
                       args.step_i, COMP_BEACH) for i in range(P)])
    if dtype is np.longdouble:
        if np.finfo(np.longdouble).nmant <= 52:
            pytest.skip("long double is binary64 on this platform")
        i0 = 0
        p = np.nextafter(np.longdouble(u[i0]), np.longdouble(2.0))
    else:
        i0 = next(i for i in range(P) if float(dtype(u[i])) > u[i])
        p = dtype(u[i0])
    assert p.dtype == np.dtype(dtype)
    ref = np.array([_u01(args.seed, args.real_id, i + int(args.pid_offset),
                         args.step_i, COMP_BEACH) < p for i in range(P)])
    assert bool(ref[i0]) == (dtype is np.longdouble)
    assert bool(ref[i0]) != bool(u[i0] < float(p))   # the boundary case
    got = beaching._draws(np.ones(P, dtype=np.bool_), p, args, COMP_BEACH)
    assert np.array_equal(got, ref)
