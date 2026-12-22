"""Entrainment of an oil slick by breaking waves, the droplet it becomes, and the bookkeeping.

After a step a particle that was in the slick at the step start is mixed into the water where
``u1 < 1 - exp(-Q (1 - A) dt)``, with the entrainment rate ``Q`` of the step start and the ice
concentration ``A`` at the step end, at a depth uniform in 1.15 to 1.85 wave heights.  Where that
proposal wins the status resolution, the droplet gets a log-normal diameter and the step is
counted.  The three random numbers come from KELP's counter, keyed by the particle and the step.

The kernels are taken from the declaration of the configured module and run through the generated
drivers.  Expected values come from ``tests/_oil_reference.py`` (draws of its own) or are written
out here.  Each test names the changes of the source that turn it red; before the feature the
module declares no kernel of these hooks.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import kelp.modules.oil as oil_mod
from kelp.api import RunShape, ops
from kelp.engine.status import StatusProposal, resolve
from kelp.modules.oil import MODULE_ID, Oil
from tests import _oil_reference as ref
from tests import _surface_drift_synth as sd
from tests import test_oil_config as cfg_mod

REPO = Path(__file__).resolve().parents[1]
ALIVE, BEACHED, OUTSIDE, NOT_RELEASED, SURFACED = 1, 2, 3, 4, 6
NONE, OUT_OF_BOUNDS, SURFACE_HIT, FROZEN_IN = 0, 2, 3, 11
COUNTERS = ("oil_n_entrained", "oil_n_surfaced", "oil_n_beached", "oil_n_sea_state_invalid",
            "oil_n_ice_invalid")
SEED, STEP, DT = 12345, 100, 600.0
#: weathered Troll crude under 9 m/s with a fetch of 170 km: wave height (m), entrainment rate
#: (s-1), volume median and largest stable droplet diameter (m)
HS, RATE = 1.895625093580702, 0.0005384612497343462
D50, D_O = 0.0008936040796731673, 0.025347795451554626
SIGMA_LN = 0.4 * math.log(10.0)
ICE = {"ice_ramp": True, "ice_stream": "ice"}
#: (entrainment, ice): the four forms of the bookkeeping kernel
FORMS = [(False, False), (False, True), (True, False), (True, True)]
NAMES = {(False, False): "oil_book_surface", (False, True): "oil_book_surface_ice",
         (True, False): "oil_book_column", (True, True): "oil_book_column_ice"}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """One folder of generated drivers for the whole file."""
    return tmp_path_factory.mktemp("generated")


@pytest.fixture(autouse=True)
def _generated(folder, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))


# ---------------------------------------------------------------------------
# the drivers of the declared kernels
# ---------------------------------------------------------------------------

def _oil(entrainment=True, ice=False) -> Oil:
    return cfg_mod.shaped(entrainment=entrainment, **(ICE if ice else {}))


def _driver(module, hook, folder):
    """The generated driver of the module's one kernel of ``hook``, its layout and its spec."""
    from kelp.backends.numba import hook_drivers as hd
    from kelp.backends.numba.driver_gen import bind_kernel
    (spec,) = [k for k in module.kernels() if k.hook == hook]
    kernel = bind_kernel(spec, MODULE_ID)
    layout = hd.layout_of((kernel,), hook, properties=module.properties())
    cls = {"post_step": hd.PostDriver, "post_resolve": hd.ResolveDriver}[hook]
    return cls((kernel,), layout, folder=folder), layout, spec


def _full(value, n, dtype=np.float64):
    return np.ascontiguousarray(np.broadcast_to(np.asarray(value, dtype=dtype), (n,)))


def entrain(folder, n, *, status0=SURFACED, reason0=SURFACE_HIT, status=None, reason=None,
            g=STEP, release_g=0, rate=RATE, hs=HS, z_bot=50.0, dt=DT, seed=SEED, real_id=0,
            pid_offset=0, mask=True, conc0=0.0, **ice):
    """The proposal ``(status, reason, z)`` of the entrainment kernel for ``n`` particles;
    ``conc``, ``conc_ok`` select the kernel of a run with ice."""
    driver, layout, _spec = _driver(_oil(ice=bool(ice)), "post_step", folder)
    known = {"oil_q_ent": rate, "oil_hs": hs, "ice_conc": ice.get("conc", 0.0),
             "ice_conc_ok": ice.get("conc_ok", 1.0), "ice_conc0": conc0, "ice_conc0_ok": 1.0}
    now = status0 if status is None else status
    why = reason0 if reason is None else reason
    (out,) = driver(_full(mask, n, np.bool_), status0=_full(status0, n, np.int8),
                    reason0=_full(reason0, n, np.int8), status=_full(now, n, np.int8),
                    reason=_full(why, n, np.int8), z_top=0.0, z_bot=_full(z_bot, n),
                    release_g=_full(release_g, n, np.uint64), pid_offset=pid_offset,
                    seeds=[seed], g=g, real_id=real_id, t=0.0, dt=dt, time_dir=1.0,
                    particle={name: _full(known[name], n) for name in layout.particle})
    return out


def book(folder, status0, reason0, status, reason, *, form=(True, False), base=None, sea_ok=1.0,
         old_d=0.0, d50=D50, d_o=D_O, conc=0.0, conc_ok=1.0, end_masked=0.0, stage_masked=0.0,
         start=0, g=STEP, seed=SEED, real_id=0, pid_offset=0, sigma_ln=SIGMA_LN):
    """The increments of the five counters and ``oil_d`` after the bookkeeping kernel of a form
    ``(entrainment, ice)``; ``base`` is the status before release (default ``status0``)."""
    n = max(np.size(x) for x in (status0, status, sea_ok, conc, old_d, d50))
    driver, layout, spec = _driver(_oil(*form), "post_resolve", folder)
    assert spec.function.__name__ == NAMES[form]
    known = {"oil_sea_ok": sea_ok, "oil_d": old_d, "oil_d50": d50, "oil_d_o": d_o,
             "ice_conc": conc, "ice_conc_ok": conc_ok, "ice_end_all_masked": end_masked,
             "ice_all_masked": stage_masked, **dict.fromkeys(COUNTERS, start)}
    given = {name: _full(known[name], n) for name in layout.particle}
    stored = {name: np.array(_full(known[name], n), dtype=dtype) for name, dtype in driver.written}
    driver(np.ones(n, np.bool_), status_base=_full(status0 if base is None else base, n, np.int8),
           reason_base=_full(reason0, n, np.int8), status0=_full(status0, n, np.int8),
           reason0=_full(reason0, n, np.int8), status=_full(status, n, np.int8),
           reason=_full(reason, n, np.int8), t=0.0, g=g, dt=DT, time_dir=1.0,
           release_g=np.zeros(n, np.uint64), pid_offset=pid_offset,
           seeds=[seed] if form[0] else None, real_id=real_id,
           consts=np.array([{f"{MODULE_ID}:sigma_ln": sigma_ln}[c] for c in layout.constants])
           if layout.constants else None, particle=given, written=stored)
    assert set(stored) == set(COUNTERS) | ({"oil_d"} if form[0] else set())
    counts = {name: stored[name].astype(np.int64) - start for name in COUNTERS}
    return counts, stored.get("oil_d")


def _five(counts, i=slice(None)):
    return tuple(int(np.sum(counts[name][i])) for name in COUNTERS)


# ---------------------------------------------------------------------------
# 1. the draws
# ---------------------------------------------------------------------------

def test_draw_statistics(folder):
    """200 000 slicks for one step of 600 s: the entrained fraction, the depths in a deep and in
    two shallow columns, the quantiles of the droplet diameter, and no correlation between the
    number that decides and the one that gives the size.

    Mutants: depths in 0 to 1.5 wave heights -> red; one stream for both draws -> red (the
    decision fixes the radius of the normal number, so its square correlates)."""
    n = 200_000
    pid = np.arange(n)
    p = float(ref.entrain_probability(RATE, DT))
    assert round(p, 6) == 0.276082
    status, reason, z = entrain(folder, n)
    go = status == ALIVE
    assert set(status) == {0, ALIVE} and not reason.any()
    assert round(float(go.mean()), 6) == 0.275475 and abs(go.mean() - p) < 0.004
    assert np.isnan(z[~go]).all()
    assert (round(z[go].min(), 2), round(z[go].max(), 4), round(z[go].mean(), 4)) == (
        2.18, 3.5069, 2.8432)
    want_go, want_z = ref.entrain_draw(SEED, 0, pid, STEP, p, HS, 0.0, 50.0)
    assert np.array_equal(go, want_go)
    np.testing.assert_allclose(z[go], want_z[go], rtol=1e-15)

    _s, _r, shallow = entrain(folder, 1000, rate=1e6, z_bot=2.5)
    assert (round(shallow.min(), 4), round(shallow.max(), 4)) == (2.1801, 2.4997)
    assert (entrain(folder, 1000, rate=1e6, z_bot=2.0)[2] == 2.0).all()

    d = book(folder, _full(SURFACED, n), SURFACE_HIT, ALIVE, NONE)[1]
    want = (1.95976e-4, 4.77837e-4, 8.88534e-4, 1.659992e-3)
    got = np.exp(np.quantile(np.log(d), (0.05, 0.25, 0.5, 0.75)))
    np.testing.assert_allclose(got, want, rtol=0, atol=6e-10)
    np.testing.assert_allclose(d, ref.droplet_draw(SEED, 0, pid, STEP, D50, SIGMA_LN, D_O),
                               rtol=1e-13)

    # the deciding number of the kernel is u1, to 1e-9: every rate just above it entrains, no
    # rate just below it
    u1, _u2 = ref.two_uniforms(SEED, 0, pid, STEP, ref.STREAM_ENTRAIN)
    for shift, fires in ((1e-9, True), (-1e-9, False)):
        rate = -np.log1p(-np.clip(u1 + shift, 0.0, 1.0 - 1e-15)) / DT
        inner = (u1 > 1e-6) & (u1 < 1.0 - 1e-6)
        assert ((entrain(folder, n, rate=rate)[0] == ALIVE)[inner] == fires).all()
    # the normal number, from diameters no limit cuts
    free = book(folder, _full(SURFACED, n), SURFACE_HIT, ALIVE, NONE, d50=0.1, d_o=1e9)[1]
    normal = np.log(free / 0.1) / SIGMA_LN
    assert round(float(np.corrcoef(u1, normal)[0, 1]), 5) == 0.00299
    square = float(np.corrcoef(u1, normal * normal)[0, 1])
    assert abs(square) < 0.00894 and round(square, 5) == -0.00031


def test_equal_does_not_fire(folder):
    """A probability equal to ``u1`` does not entrain, the next larger one does.

    Mutant: ``u1 <= p`` -> red."""
    u1, _u2 = ref.two_uniforms(SEED, 0, np.arange(4000), STEP, ref.STREAM_ENTRAIN)
    rate = -np.log(1.0 - u1)
    # near 1 the rounding of 1 - exp(-rate) gives u1 back exactly
    at = np.flatnonzero((u1 > 0.95) & (1.0 - np.exp(-rate) == u1))
    assert at.size > 100
    above = -np.log(1.0 - np.nextafter(u1, 1.0))
    assert not (entrain(folder, u1.size, rate=rate, dt=1.0)[0][at] == ALIVE).any()
    assert (entrain(folder, u1.size, rate=above, dt=1.0)[0][at] == ALIVE).all()


def test_keys_of_the_draws(folder):
    """The draws depend on the seed, the realization, the particle's id over all shards and the
    global step, not on the split into shards or on the number of threads; their codes are those
    of the streams 1 and 2 of the module, apart from every code of the core.

    Mutant: the depth or the size keyed by the release step -> red."""
    import numba
    module = _oil()
    assert module.rng_streams() == {"entrain": 1, "droplet_d": 2}
    assert _oil(entrainment=False).rng_streams() == {}
    codes = [ops.comp_code(0, s, MODULE_ID) for s in (1, 2)]
    assert codes == [65573, 131109] and all(c & 0xFFFF == MODULE_ID for c in codes)

    n, offset = 3000, 2 ** 40
    pid = np.arange(n) + offset
    slick = _full(SURFACED, n)
    p = float(ref.entrain_probability(RATE, DT))
    seen = []
    for seed, real_id, g in ((SEED, 0, 7), (SEED + 1, 0, 7), (SEED, 1, 7), (SEED, 0, 8)):
        keys = dict(seed=seed, real_id=real_id, g=g)
        status, _reason, z = entrain(folder, n, pid_offset=offset, **keys)
        d = book(folder, slick, SURFACE_HIT, ALIVE, NONE, pid_offset=offset, **keys)[1]
        go, depth = ref.entrain_draw(seed, real_id, pid, g, p, HS, 0.0, 50.0)
        assert np.array_equal(status == ALIVE, go)
        np.testing.assert_allclose(z[go], depth[go], rtol=1e-15)
        np.testing.assert_allclose(d, ref.droplet_draw(seed, real_id, pid, g, D50, SIGMA_LN, D_O),
                                   rtol=1e-13)
        seen.append(d)
        part = [entrain(folder, n // 3, pid_offset=offset + k * (n // 3), **keys)[2]
                for k in range(3)]
        assert np.concatenate(part).tobytes() == z.tobytes()
        part = [book(folder, slick[:n // 3], SURFACE_HIT, ALIVE, NONE,
                     pid_offset=offset + k * (n // 3), **keys)[1] for k in range(3)]
        assert np.concatenate(part).tobytes() == d.tobytes()
        threads = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            assert entrain(folder, n, pid_offset=offset, **keys)[2].tobytes() == z.tobytes()
            assert book(folder, slick, SURFACE_HIT, ALIVE, NONE, pid_offset=offset,
                        **keys)[1].tobytes() == d.tobytes()
        finally:
            numba.set_num_threads(threads)
    assert all(not np.array_equal(seen[0], other) for other in seen[1:])


# ---------------------------------------------------------------------------
# 2. the ice at the end of the step
# ---------------------------------------------------------------------------

def test_ice_end_factor(folder):
    """100 000 slicks over which the ice grows from 20 % to 60 % within the step: the rate is
    multiplied by the open water at the step end, inside the exponent.  Without a usable ice
    sample the full rate acts, under full ice none.

    Mutants: the ice of the step start -> red (22698 entrained); the open water on the
    probability -> red (10839)."""
    n = 100_000
    p = float(ref.entrain_probability(RATE, DT, 0.6))
    assert p == 0.12122879030344758
    status, _reason, z = entrain(folder, n, conc=0.6, conc0=0.2)
    go = status == ALIVE
    assert int(go.sum()) == 11969 and abs(go.mean() - p) < 0.004128580786759737
    np.testing.assert_allclose(z[go].mean(), 2.8412288860620643, rtol=1e-12)
    assert 2.179968857617807 <= z[go].min() and z[go].max() <= 3.506906423124299

    def same(a, b):
        return all(x.tobytes() == y.tobytes() for x, y in zip(a, b))
    open_sea = entrain(folder, n)
    assert same(entrain(folder, n, conc=0.0), open_sea)
    assert same(entrain(folder, n, conc=0.6, conc_ok=0.0), open_sea)
    assert not entrain(folder, n, conc=1.0, rate=1e6)[0].any()


# ---------------------------------------------------------------------------
# 3. who may be entrained
# ---------------------------------------------------------------------------

def test_release_step_not_entrained(folder):
    """A slick released at step 5 is not entrained in step 5, whatever the rate, and is in step 6.

    Mutant: the release step not tested -> red."""
    for g, want in ((5, 0), (6, ALIVE), (7, ALIVE)):
        assert set(entrain(folder, 50, g=g, release_g=5, rate=1e6)[0]) == {want}, g
    assert set(entrain(folder, 50, g=0, release_g=0, rate=1e6)[0]) == {0}
    assert set(entrain(folder, 50, g=6, release_g=5, rate=0.0)[0]) == {0}


#: (status0, reason0, status and reason after the step, other proposals, resolved pair, depth,
#: (entrained, surfaced, stranded)); every slick proposes ``(ALIVE, NONE)`` at 2 m
RESOLVED = {
    "entrainment alone": ((6, 3), (6, 3), (), (1, 0), 2.0, (1, 0, 0)),
    "stranded in the step": ((6, 3), (2, 0), (), (2, 0), 0.0, (0, 0, 1)),
    "a stranding proposed": ((6, 3), (6, 3), ((2, 0),), (2, 0), 0.0, (0, 0, 1)),
    "surfaced in the step": ((1, 0), (6, 3), ((1, 0),), (6, 3), 0.0, (0, 1, 0)),
    "surfaced, then stranded": ((1, 0), (6, 3), ((1, 0), (2, 0)), (2, 0), 0.0, (0, 0, 1)),
    "lost in the step": ((6, 3), (3, 2), ((2, 0),), (3, 2), 0.0, (0, 0, 0)),
    "a loss proposed": ((6, 3), (6, 3), ((3, 2), (2, 0)), (3, 2), 0.0, (0, 0, 0)),
    "two reasons at the surface": ((1, 0), (1, 0), ((6, 3), (6, 11)), (6, 11), 0.0, (0, 0, 0)),
    "surfaced and frozen in": ((1, 0), (6, 3), ((6, 11),), (6, 11), 0.0, (0, 0, 0)),
    "frozen in": ((6, 11), (6, 11), (), (6, 11), 0.0, (0, 0, 0)),
    "at the surface without a reason": ((6, 0), (6, 0), (), (6, 0), 0.0, (0, 0, 0)),
    "in the water": ((1, 0), (1, 0), (), (1, 0), 0.0, (0, 0, 0)),
    "stranded before": ((2, 0), (2, 0), (), (2, 0), 0.0, (0, 0, 0)),
    "stranded before, with its old reason": ((2, 3), (2, 3), (), (2, 3), 0.0, (0, 0, 0)),
}


def test_resolver_rows(folder):
    """The proposal against the other changes of a step, through the resolver of the core, and
    what is then counted.  Entrainment wins only against nothing; a stranding and a loss outrank
    it and it is then neither applied nor counted; a particle that surfaced in the step stays.
    Only the slick itself is entrained, not a particle frozen in the ice.

    Mutants: ``reason0 == 3`` left out -> red (the frozen particle); ``status0 == 6`` left out ->
    red (a stranded particle that kept its reason)."""
    rows = list(RESOLVED.values())
    status0, reason0 = np.array([r[0] for r in rows], np.int8).T
    now, why = np.array([r[1] for r in rows], np.int8).T
    n = len(rows)
    own = entrain(folder, n, status0=status0, reason0=reason0, status=now, reason=why, rate=1e6,
                  z_bot=2.0)
    assert [int(s) for s in own[0]] == [1 if r[0] == (6, 3) else 0 for r in rows]
    proposals = [StatusProposal(*own)]
    for k in range(2):
        others = [r[2][k] if len(r[2]) > k else (0, 0) for r in rows]
        # a re-entry another source proposes for a particle that surfaced in this step
        depth = np.array([9.0 if o == (1, 0) else np.nan for o in others])
        proposals.append(StatusProposal(*np.array(others, np.int8).T.copy(), depth))
    status, reason, z = resolve(status0, now, why, np.zeros(n), proposals)
    counts, d = book(folder, status0, reason0, status, reason, old_d=5e-4)
    for i, (name, row) in enumerate(RESOLVED.items()):
        assert ((int(status[i]), int(reason[i])), float(z[i])) == row[3:5], name
        assert _five(counts, i) == row[5] + (0, 0), name
        assert (d[i] > 0.0) == (row[3][0] == ALIVE), name


def test_coastal_beaching_of_slicks():
    """The slick strands like a drifting particle; a particle frozen in the ice does not."""
    from kelp.numerics.beaching import coastal_set
    pairs = np.array([(6, 3), (6, 11), (1, 0), (2, 0)], np.int8)
    assert coastal_set(pairs[:, 0], pairs[:, 1]).tolist() == [True, False, True, False]


# ---------------------------------------------------------------------------
# 4. the droplet and the counters
# ---------------------------------------------------------------------------

def test_droplet_after_the_step(folder):
    """``oil_d`` is drawn where the slick was entrained, kept in the water, and 0 in every other
    status; for every pair of a step start with every resolved pair, the counters too, as in the
    reference.

    Mutants: a particle that left the ice counted as entrained -> red; the old diameter kept in a stranded droplet -> red."""
    d = book(folder, [6, 1, 6, 1, 6], [3, 0, 3, 0, 3], [1, 1, 2, 6, 6], [0, 0, 0, 3, 3],
             old_d=3e-4)[1]
    fresh = float(ref.droplet_draw(SEED, 0, np.array([0]), STEP, D50, SIGMA_LN, D_O)[0])
    assert d[0] == pytest.approx(fresh, rel=1e-13) and d[0] != 3e-4
    assert d[1:].tolist() == [3e-4, 0.0, 0.0, 0.0]
    assert book(folder, [1], [0], [2], [0], old_d=3e-4)[1][0] == 0.0

    codes = np.array([(s, r) for s in (1, 2, 3, 6) for r in (0, 2, 3, 11)], np.int8)
    a, b = (x.ravel() for x in np.meshgrid(np.arange(16), np.arange(16)))
    (s0, r0), (s1, r1) = codes[a].T, codes[b].T
    fresh = ref.droplet_draw(SEED, 0, np.arange(a.size), STEP, D50, SIGMA_LN, D_O)
    counts, got = book(folder, s0, r0, s1, r1, old_d=3e-4)
    for name, want in zip(COUNTERS, ref.step_counts(s0, r0, s1, r1, np.ones(a.size, bool))):
        assert np.array_equal(counts[name], want), name
    np.testing.assert_allclose(got, ref.droplet_after(s0, r0, s1, 3e-4, fresh), rtol=1e-13)


def test_droplet_clips(folder):
    """A droplet is never smaller than 1 um nor larger than the largest stable diameter.

    Mutant: an upper limit of 3 mm -> red."""
    slick = _full(SURFACED, 200)
    assert (book(folder, slick, SURFACE_HIT, ALIVE, NONE, d50=1e-9, d_o=1e-3)[1] == 1e-6).all()
    for largest in (1e-3, D_O):
        d = book(folder, slick, SURFACE_HIT, ALIVE, NONE, d50=10.0, d_o=largest)[1]
        assert (d == largest).all()


def test_not_entered_slot_python():
    """A particle that never was in the slick at a step start holds 0 for the median and the
    largest diameter: without the compiler, where the logarithm of 0 is an error, the kernels
    still run, and ``oil_d`` is kept in the water and 0 elsewhere.

    Mutant: the logarithm of the raw median -> red (``math domain error``)."""
    code = ("import kelp.modules.oil as m\n"
            "from numba.core import config\n"
            "assert config.DISABLE_JIT\n"
            "keys, n = (7, 0, 3, 100, 37, 0.9), (0.0,) * 5\n"
            "for status, want in ((1, 3e-4), (2, 0.0), (6, 0.0)):\n"
            "    state = (1, 0, status, 0, 1.0, 3e-4, 0.0, 0.0)\n"
            "    assert m._droplet(False, status, 3e-4, 0.0, 0.0, 0.9, 7, 0, 3, 100, 37) == want\n"
            "    assert m.oil_book_column(*state, *keys, *n)[0] == want\n"
            "    assert m.oil_book_column_ice(*state, *keys, 0.0, 0.0, 0.0, *n)[0] == want\n"
            "print('kept')\n")
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1", "PYTHONPATH": str(REPO / "src")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "kept", out.stderr[-2000:]


def test_counted_once(folder):
    """A surfacing is counted in the step it happens and not again; a particle released into the
    slick and stranded in the same step is counted as stranded; the counters go on from their
    values.

    Mutant: the status before the release in place of the one at the step start -> red."""
    assert _five(book(folder, [1], [0], [6], [3])[0]) == (0, 1, 0, 0, 0)
    assert _five(book(folder, [6], [3], [6], [3])[0]) == (0, 0, 0, 0, 0)
    for form in FORMS:
        assert _five(book(folder, [6], [3], [2], [0], form=form, base=NOT_RELEASED)[0]) == (
            0, 0, 1, 0, 0), form
        assert _five(book(folder, [2], [0], [2], [0], form=form)[0]) == (0,) * 5
    counts, _d = book(folder, [6, 1, 6, 1, 6, 2], [3, 0, 3, 0, 3, 0], [1, 6, 2, 2, 6, 2],
                      [0, 3, 0, 0, 3, 0], start=41)
    assert _five(counts) == (1, 1, 2, 0, 0)


#: a slick or another status, the sea state, and the ice at the step end:
#: (status0, status, sea_ok, conc, conc_ok, no ice velocity at the step end, at a stage) and the
#: counts (sea state, ice) with an ice stream
SAMPLES = {
    "all usable": ((6, 6, 1, 0.0, 1, 0, 0), (0, 0)),
    "no waves in open water": ((6, 6, 0, 0.0, 1, 0, 0), (1, 0)),
    "no waves under ice": ((6, 6, 0, 0.5, 1, 0, 0), (0, 0)),
    "no waves, no ice sample": ((6, 6, 0, 0.0, 0, 0, 0), (1, 1)),
    "no waves, a concentration without a sample": ((6, 6, 0, 0.6, 0, 0, 0), (1, 1)),
    "no ice sample": ((6, 6, 1, 0.0, 0, 0, 0), (0, 1)),
    "ice without a velocity": ((6, 6, 1, 0.6, 1, 1, 0), (0, 1)),
    "thin ice without a velocity": ((6, 6, 1, 0.3, 1, 1, 0), (0, 0)),
    "ice with a velocity again": ((6, 6, 1, 0.6, 1, 0, 1), (0, 0)),
    "entrained": ((6, 1, 0, 0.0, 0, 0, 0), (1, 1)),
    "stranded": ((6, 2, 0, 0.0, 0, 0, 0), (1, 1)),
    "left the domain": ((6, 3, 0, 0.0, 0, 1, 1), (0, 0)),
    "left the domain over ice": ((6, 3, 0, 0.6, 1, 1, 1), (0, 0)),
    "a droplet": ((1, 1, 0, 0.6, 0, 1, 1), (0, 0)),
    "a droplet that surfaced": ((1, 6, 0, 0.0, 0, 1, 1), (0, 0)),
    "stranded before": ((2, 2, 0, 0.0, 0, 1, 1), (0, 0)),
}


def _samples():
    cols = np.array([v[0] for v in SAMPLES.values()], np.float64).T
    status0, status, sea, conc, ok, end, stage = cols
    reason = {ALIVE: NONE, BEACHED: NONE, OUTSIDE: OUT_OF_BOUNDS, SURFACED: SURFACE_HIT}
    return (status0, [reason[int(s)] for s in status0], status, [reason[int(s)] for s in status],
            dict(sea_ok=sea, conc=conc, conc_ok=ok, end_masked=end, stage_masked=stage))


def test_counters_resolve(folder):
    """The unusable samples of the slick, by the ice at the end of the step: waves missing under
    ice are not counted; ice on the ramp is counted where no velocity is found around the end
    position, whatever a stage found.  Droplets and stranded particles count nothing, and the
    weathering at the step start runs for the slick and the droplets alone.

    Mutants: the flag of the stages in place of the step end -> red; a particle that left the
    domain counted -> red; other statuses counted -> red."""
    *pairs, samples = _samples()
    counts, _d = book(folder, *pairs, form=(True, True), **samples)
    want = np.array([v[1] for v in SAMPLES.values()])
    for name, row, sea, ice in zip(SAMPLES, want, *(counts[c] for c in COUNTERS[3:])):
        assert (sea, ice) == tuple(row), name
    flags = {k: np.asarray(v) != 0.0 for k, v in samples.items()}
    full = ref.step_counts(*map(np.asarray, pairs), flags["sea_ok"], samples["conc"],
                           flags["conc_ok"], flags["end_masked"])
    assert all(np.array_equal(counts[c], w) for c, w in zip(COUNTERS, full))

    # without entrainment there is no sea state; without an ice stream none of the ice
    counts, d = book(folder, *pairs, form=(False, True), **samples)
    assert d is None and not counts[COUNTERS[3]].any()
    assert np.array_equal(counts[COUNTERS[4]], want[:, 1])
    counts, _d = book(folder, *pairs, form=(True, False), **samples)
    assert not counts[COUNTERS[4]].any()
    assert np.array_equal(counts[COUNTERS[3]], ref.step_counts(
        *map(np.asarray, pairs), flags["sea_ok"])[3])
    counts, _d = book(folder, *pairs, form=(False, False), **samples)
    assert not counts[COUNTERS[3]].any() and not counts[COUNTERS[4]].any()
    for entrainment, ice in FORMS:
        (stage2,) = [k for k in _oil(entrainment, ice).kernels() if k.hook == "update_state"]
        assert stage2.statuses == ("ALIVE", "SURFACED")


def test_outside_not_counted(folder):
    """A slick that leaves the domain within a step while over ice has no position to sample the
    ice at: neither its ice nor its sea state is counted, with every flag of the step end unset.

    Mutant: the lost particle counted -> red."""
    for form in ((False, True), (True, True)):
        counts, _d = book(folder, [6, 6], [3, 3], [3, 6], [2, 3], form=form, conc_ok=0.0,
                          sea_ok=0.0)
        assert _five(counts, 0) == (0,) * 5
        assert _five(counts, 1) == (0, 0, 0, int(form[0]), 1)


# ---------------------------------------------------------------------------
# 5. the declaration
# ---------------------------------------------------------------------------

def test_w_term_with_entrainment(tmp_path):
    """The rise of the droplets and the proposal exist with entrainment alone.  With ``vertical``
    and without entrainment the module resolves with the surface boundary and no column kernel.

    Mutant: the rise declared with ``vertical`` -> red (``oil_w`` is not declared)."""
    assert oil_mod.oil_w_term(-0.02, 1.0) == -0.02
    assert oil_mod.oil_w_term(-0.02, -1.0) == 0.02
    column = {"vertical_velocity", "post_step"}
    resources = {"velocity.vertical", "status.proposal"}
    raw = cfg_mod.section(vertical=True, entrainment=False)
    got = cfg_mod.resolve(raw).modules[0]
    assert not column & {k.hook for k in got.kernels} and not resources & set(got.writes)
    assert "boundary.surface" in got.writes
    for ice in (False, True):
        for entrainment in (False, True):
            m = _oil(entrainment, ice)
            hooks = {k.hook: k for k in m.kernels()}
            assert bool(column & set(hooks)) is entrainment
            assert resources <= set(m.resources().writes) if entrainment else (
                not resources & set(m.resources().writes))
            assert m.proposals() == (((ALIVE, NONE),) if entrainment else ())
            assert hooks["post_resolve"].function.__name__ == NAMES[entrainment, ice]
            if entrainment:
                rise = hooks["vertical_velocity"]
                assert (rise.inputs, rise.outputs) == (("oil_w", "time_dir"), ("dw",))
                assert hooks["post_step"].function.__name__ == (
                    "oil_entrain_ice" if ice else "oil_entrain")
    got = cfg_mod.resolve(cfg_mod.section(**ICE)).modules[0]
    assert resources <= set(got.writes)
    assert dict(got.rng_streams) == {"entrain": 1, "droplet_d": 2}


# ---------------------------------------------------------------------------
# 6. a run
# ---------------------------------------------------------------------------

N_RUN, RUN_STEPS, RUN_SEED = 24, 12, 7
#: waves of 2 m and 6 s under a wind of 10 m/s: a viscous oil of about 0.3 per step
RUN_OIL = dict(mu_pas=0.3, evaporation="none", pct_d=None, f_max=None, windage=0, seed=RUN_SEED)
KICKS = {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 1.0,
                       "kh_meridional": 1.0, "seed": RUN_SEED}}


def _spill(tmp_path, *, seeds=None, **oil):
    rows = [(5.0 + 0.002 * i, 5.0, 0.0, 1200.0 * (i % 3)) for i in range(N_RUN)]
    return cfg_mod._run_config(tmp_path, cfg_mod.section(**{**RUN_OIL, **oil}), three_d=True,
                               seeds=rows if seeds is None else seeds, n_steps=RUN_STEPS,
                               numerics=KICKS)


def _rates():
    """``(rate, median diameter, largest diameter)`` of the slick of a run (:data:`RUN_OIL`)."""
    _ok, _t, rho_w, _nu = ref.water_state(np.array(10.0), np.array(35.0), np.array(0.0), "eos80",
                                          0.0)
    rate, d_o, d50 = ref.entrainment_rate(
        np.array(SURFACED), True, rho_w, 880.0, 0.3, 0.022, np.array(2.0), np.array(6.0),
        np.array(10.0))
    return float(rate), float(d50), float(d_o)


def test_run_replays_the_draws(tmp_path):
    """A 3-D run of 24 slicks released at the steps 0, 2 and 4, twelve steps of 600 s, with a
    horizontal diffusion of the same seed: every record follows from the reference's draws (who is entrained, at
    which depth, with which diameter), the counters from the records.  The second half of the
    seeds as a shard and a run cut at two steps give the same bits, and the horizontal positions
    are those of a run without entrainment: its draws leave the diffusion's unchanged.

    Mutants: the code of the horizontal kick of the core used for the decision, the draw keyed
    without the shard's offset -> red."""
    from tests import _resume_helpers as rh
    cfg = _spill(tmp_path / "whole")
    out = sd.run(cfg)["traj"]
    t = sd.traj(out)
    rate, d50, d_o = _rates()
    p = float(ref.entrain_probability(rate, DT))
    assert 0.2 < p < 0.5
    pid, status = np.arange(N_RUN), t["status"]
    release = 2 * (pid % 3)
    entrained, surfaced = np.zeros(N_RUN, int), np.zeros(N_RUN, int)
    for g in range(RUN_STEPS):
        go, depth = ref.entrain_draw(RUN_SEED, 0, pid, g, p, 2.0, 0.0, 20.0)
        size = ref.droplet_draw(RUN_SEED, 0, pid, g, d50, SIGMA_LN, d_o)
        for i in pid[g >= release]:
            before = SURFACED if g == release[i] else status[i, g - 1]
            if before == SURFACED:
                enters = bool(go[i]) and g > release[i]
                assert status[i, g] == (ALIVE if enters else SURFACED), (i, g)
                entrained[i] += enters
                assert t["z"][i, g] == pytest.approx(depth[i] if enters else 0.0, rel=1e-6)
                assert t["oil_d"][i, g] == pytest.approx(size[i] if enters else 0.0, rel=1e-6)
            elif status[i, g] == ALIVE:
                assert t["oil_d"][i, g] == t["oil_d"][i, g - 1]
                assert t["z"][i, g] < t["z"][i, g - 1]                       # the droplet rises
            else:
                assert (status[i, g], t["z"][i, g], t["oil_d"][i, g]) == (SURFACED, 0.0, 0.0)
                surfaced[i] += 1
    assert entrained.sum() > 20 and surfaced.sum() > 5
    assert np.array_equal(t["oil_n_entrained"].ravel(), entrained)
    assert np.array_equal(t["oil_n_surfaced"].ravel(), surfaced)

    calm = _spill(tmp_path / "still", entrainment=False)
    doc = yaml.safe_load(calm.read_text())
    del doc["data"]["aux_streams"]                             # no process reads them any more
    calm.write_text(yaml.safe_dump(doc, sort_keys=False))
    still = sd.traj(sd.run(calm)["traj"])
    assert set(still["status"].ravel()) == {NOT_RELEASED, SURFACED}
    for name in ("lon", "lat"):
        assert t[name].tobytes() == still[name].tobytes(), name

    seeds = (tmp_path / "whole" / "seeds.dat").read_text().splitlines(keepends=True)
    half = tmp_path / "half.dat"
    half.write_text(f"# kelp particle_offset {N_RUN // 2}\n" + "".join(seeds[N_RUN // 2:]))
    part = sd.traj(sd.run(_spill(tmp_path / "shard", seeds=half))["traj"])
    for name in ("lon", "lat", "z", "status", "oil_d", "oil_n_entrained", "oil_n_surfaced"):
        assert part[name].tobytes() == t[name][N_RUN // 2:].tobytes(), name

    legs = _spill(tmp_path / "legs")
    assert rh.jobs(legs, (4, 9)) == [75, 75, 0]
    rh.assert_stores_bitwise(tmp_path / "legs" / "out.nc", out, skip_attrs=("kelp_run_record",),
                             label="legs")


def test_run_under_growing_ice(tmp_path):
    """A 3-D run in which the ice at rest grows by 4 % of the sea surface per step, from 10 %: a
    slick is entrained by the open water left at the end of the step, at every step of the run.

    Mutants: the ice of the step start, or a run with ice that does not read it -> red."""
    import xarray as xr
    cfg = _spill(tmp_path, seeds=[(4.8 + 0.002 * i, 5.0) for i in range(200)], ice_ramp=True,
                 ice_stream="ice")
    doc = yaml.safe_load(cfg.read_text())
    lon, _lat, _levels = sd.mesh_points(Path(doc["mesh"]["meshpath"]))
    times = sd.hourly(4)
    grown = 0.1 + 0.04 * np.asarray(times)[:, None] / DT * np.ones(lon.size)
    still = np.zeros_like(grown)
    xr.Dataset({"u": (("time", "nod2"), still), "v": (("time", "nod2"), still),
                "a_ice": (("time", "nod2"), grown)}, coords=sd._time(times)).to_netcdf(
        tmp_path / "ice.nc")
    doc["data"]["aux_streams"]["ice"] = {
        "reader": "fesom2", "path": str(tmp_path / "ice.nc"), "time_averaging": "instant",
        "variables": {"u": "u", "v": "v", "conc": "a_ice"}}
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    t = sd.traj(sd.run(cfg)["traj"])
    status, pid, rate = t["status"], np.arange(200), _rates()[0]
    entrained = np.zeros(200, int)
    at_start = 0
    for g in range(1, RUN_STEPS):
        slick = status[:, g - 1] == SURFACED
        def goes(ice):
            p = ref.entrain_probability(rate, DT, ice)
            return slick & ref.entrain_draw(RUN_SEED, 0, pid, g, p, 2.0, 0.0, 20.0)[0]
        go = goes(0.1 + 0.04 * (g + 1))
        assert np.array_equal((status[:, g] == ALIVE)[slick], go[slick]), g
        entrained += go
        at_start += int(goes(0.1 + 0.04 * g).sum())
    assert at_start != entrained.sum() > 100
    assert np.array_equal(t["oil_n_entrained"].ravel(), entrained)
    assert not t["oil_n_ice_invalid"].any() and not t["oil_n_sea_state_invalid"].any()
