"""The vertical kick in a field ``A_z`` (``numerics/diffusion.py:az_field_kick``): a
Metropolis-adjusted Langevin step (Hastings 1970; Roberts and Tweedie 1996; Bou-Rabee, Donev and
Vanden-Eijnden 2014) in ``s = int dz / sqrt(2 A_z)`` that keeps an even column even.

Even columns stay even, a cloud spreads as the diffusion equation says, walls and layers without
mixing do what they should, and every number equals the plain reference of
``tests/_az_reference.py``.  Runs: ``tests/test_az_substeps.py``.  Synthetic columns only.
"""
import math

import numba
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve_banded

from kelp.numerics import diffusion as dif
from tests import _az_reference as ref
from tests import test_side_diffusion as side
from tests.test_side_reader_contract import two_names  # noqa: F401  (registers the reader)

#: 60 m in layers of 5 m: a hump of 2e-2 m2/s; a mixed layer over calm water, joined in 5 m
EDGES = np.arange(0.0, 61.0, 5.0)
SMOOTH = 1e-3 + 2e-2 * np.exp(-((EDGES - 20.0) / 12.0) ** 2)
SHARP = np.where(EDGES <= 20.0, 5e-2, 1e-5)
#: from 1 to 1e-5 m2/s inside one layer
STEEP = np.where(EDGES <= 20.0, 1.0, 1e-5)


def _kicks(z, edges, values, h, n=1, *, bed=None, seed=0, step=0, first=0):
    """``n`` sub-steps of ``h`` seconds of the core loop in one column."""
    edges = np.asarray(edges, dtype=float)
    bed = float(edges[-1] if bed is None else bed)
    z, out = np.array(z, dtype=float), np.empty(len(z))
    dif._loop_az_kick_sub_steps(
        z, np.ones(z.size, bool), np.full(z.size, bed), float(edges[0]),
        np.zeros(z.size, np.int32), True, np.array(values, dtype=float)[:, None].copy(), 0.0, edges,
        float(h), n, np.uint64(seed), np.uint64(0), np.uint64(step), out, np.uint64(first))
    return out


def _even(n, top, bed):
    return top + (np.arange(n) + 0.5) / n * (bed - top)


# ---------------------------------------------------------------------------
# an even column
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("h", [3600.0, 300.0])
def test_an_even_column_stays_even_on_nodes(h):
    """48 h in ``STEEP``, one kick in each step of an hour or twelve: every layer keeps its
    share.  Red before: the upper 20 m hold less than 1 % of theirs.
    Mutants, each red: no accept step; the density ``sqrt(2 A)`` left out of the ratio; the
    acceptance drawn with the key of the normal; at 300 s the density of one direction for both."""
    from kelp.numerics.integrators import _apply_split_az_kick
    from tests.test_3d_analytical import _make_mesh, _make_vel_3d
    from tests.test_az_diffusion import _az_args, _state_at
    mesh = _make_mesh(5.0, 5.0, z_levels=EDGES, bottom_depth=60.0)
    vel = _make_vel_3d(mesh)
    vel.az = np.repeat(STEEP[:, None], mesh.n_nodes, axis=1)
    P = 48_000
    state = _state_at(mesh, P, 0.0).replace(z=_even(P, 0.0, 60.0))
    for g in range(48):
        state = _apply_split_az_kick(state, state, mesh, 3600.0, _az_args(step_i=g)._replace(
            az_n_sub=int(3600 / h)), vel)
    count = np.histogram(state.z, EDGES)[0]
    np.testing.assert_allclose(count, P / 12, atol=5.0 * math.sqrt(P / 12))


@pytest.mark.parametrize("n_sub", [1, 12])
def test_an_even_cloud_stays_even_over_partial_cells(tmp_path, monkeypatch, n_sub):
    """The same in the cells of a basin whose floor lies between two interfaces, from 1 to 1e-5
    m2/s below 10 m and to 0 at the floor.  Red before, as on the nodes."""
    dz = np.array([5.0, 5.0, 5.0, 20.0, 20.0])
    rng = np.random.default_rng(11)
    lev, bottom = side._basin(rng, dz, 3, 5)
    mesh, vel, lev, floor = side._mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom, dz=dz)
    vel = side._with(vel, side._az(mesh, [1.0, 1.0, 1.0, 1e-5, 1e-5]))
    end = side._steps(side._cloud(rng, floor, 40_000), vel, mesh, 3600.0, 48, az_n_sub=n_sub,
                      **side.FIELD)
    zw = np.r_[0.0, dz.cumsum()]
    count, share = (a.sum(axis=(0, 1)) for a in side._layers(end, lev, floor, zw))
    np.testing.assert_allclose(count, share * 40_000, atol=5.0 * math.sqrt(40_000 / 4))
    assert 0.8 < side._chi2(*side._layers(end, lev, floor, zw)) < 1.2


def test_walls_and_calm_layers_keep_the_column_even():
    """``A_z`` = 0 at the surface, at the bed, at one interface and over a whole layer.
    Mutants, each red: no accept step; the density of one direction for both; no barrier."""
    values = np.array([0.0, 1e-2, 5e-2, 2e-2, 0.0, 3e-2, 1e-2, 0.0, 0.0, 1e-3, 1e-2, 1e-2, 0.0])
    z = _kicks(_even(48_000, 0.0, 60.0), EDGES, values, 600.0, 200)
    np.testing.assert_allclose(np.histogram(z, np.arange(0.0, 60.1, 1.0))[0], 800,
                               atol=5.0 * math.sqrt(800))


# ---------------------------------------------------------------------------
# the transient
# ---------------------------------------------------------------------------

def _diffuse(edges, values, lo, hi, seconds, dz=0.05, steps=4000):
    """The share in each layer of water that starts evenly between ``lo`` and ``hi``: ``dc/dt =
    d/dz(A dc/dz)`` in cells of ``dz``, implicit in time."""
    faces = np.linspace(0.0, edges[-1], round(edges[-1] / dz) + 1)
    r = np.interp(faces, edges, values) * seconds / steps / dz ** 2
    r[[0, -1]] = 0.0
    band = np.zeros((3, faces.size - 1))
    band[1] = 1.0 + r[:-1] + r[1:]
    band[0, 1:] = band[2, :-1] = -r[1:-1]
    c = ((faces[1:] > lo + 1e-9) & (faces[:-1] < hi - 1e-9)).astype(float)
    c /= c.sum()
    for _ in range(steps):
        c = solve_banded((1, 1), band, c)
    return np.diff(np.interp(edges, faces, np.r_[0.0, c.cumsum()]))


@pytest.mark.parametrize("values, lo, hi", [(SMOOTH, 0.0, 10.0), (SMOOTH, 20.0, 40.0),
                                            (SHARP, 0.0, 10.0), (SHARP, 20.0, 40.0)])
def test_a_cloud_spreads_as_the_diffusion_equation_says(values, lo, hi):
    """Six hours from the upper 10 m or from 20 to 40 m: the total variation distance over the
    layers to the implicit solution (its own error < 0.001) is below 0.0075 at sub-steps of 1200,
    300 and 75 s; the counting noise of the 200,000 particles is 0.002 to 0.003 of it.
    Red before on ``SHARP`` (0.7 from above, 0.2 from below at every sub-step) and, at 1200 s,
    on ``SMOOTH`` (0.02).  Mutants, each red on ``SMOOTH``: no drift; the drift with the wrong
    sign; the ends of the column looked for within 2 ``sqrt(h)``."""
    want = _diffuse(EDGES, values, lo, hi, 21600.0)
    P = 200_000
    noise = 0.5 * np.sqrt(2.0 * want * (1.0 - want) / math.pi / P).sum()
    assert 0.001 < noise < 0.003
    far = [0.5 * np.abs(np.histogram(_kicks(_even(P, lo, hi), EDGES, values, h, round(21600 / h)),
                                     EDGES)[0] / P - want).sum() for h in (1200.0, 300.0, 75.0)]
    assert max(far) < 0.0075, far


def test_a_thin_quiet_layer_holds_the_water_back():
    """Half a metre of 1e-5 m2/s between water of 1e-2, 300 s: after 24 h 7.0 % of a cloud from
    above it are below.  A kick is far longer than the layer is thick, but the layer is wide in
    ``s``; what is left of the error (6.2 %) falls with the sub-step.
    Red before: 60 %."""
    edges = np.array([0.0, 10.0, 19.5, 20.0, 20.5, 21.0, 40.0, 60.0])
    values = np.array([1e-2, 1e-2, 1e-2, 1e-5, 1e-5, 1e-2, 1e-2, 1e-2])
    want = _diffuse(edges, values, 0.0, 20.0, 86400.0, dz=0.025)[4:].sum()
    P = 100_000
    got = [(_kicks(_even(P, 0.0, 20.0), edges, values, h, round(86400 / h)) > 20.5).mean()
           for h in (300.0, 75.0)]
    assert want == pytest.approx(0.0698, abs=2e-4)
    assert 0.85 * want < got[0] < got[1] < 1.03 * want, (got, want)


# ---------------------------------------------------------------------------
# walls: A_z = 0
# ---------------------------------------------------------------------------

def test_a_release_on_the_surface_without_mixing_there():
    """``A = a z``, released exactly at 0: the depth after ``h`` is exponential with the mean
    ``a h`` and the second moment ``2 (a h)^2``.  In one kick every particle leaves with the
    limited drift ``c sqrt(h)``: ``(1 + c^2) / 2`` = 0.56 and ``(3 + 6 c^2 + c^4) / 8`` = 0.47
    times these; forty kicks of a fortieth are within 3 %.
    Mutants, each red: the drift without its limit; no drift; the drift with the wrong sign."""
    a, h, P, c = 1e-4, 600.0, 200_000, ref.DRIFT_MAX
    m = a * h
    edges, values = np.array([0.0, 50.0, 100.0]), a * np.array([0.0, 50.0, 100.0])
    z = _kicks(np.zeros(P), edges, values, h) / m
    assert (z > 0.0).all()
    np.testing.assert_allclose([z.mean(), (z ** 2).mean() / 2.0],
                               [(1.0 + c ** 2) / 2.0, (3.0 + 6.0 * c ** 2 + c ** 4) / 8.0],
                               atol=0.012)
    z = _kicks(np.zeros(P), edges, values, h / 40.0, 40) / m
    np.testing.assert_allclose([z.mean(), (z ** 2).mean() / 2.0], [1.0, 1.0], atol=0.03)


@pytest.mark.parametrize("values", [[5e-2, 5e-2, 0.0, 0.0, 5e-2, 5e-2],
                                    [5e-2, 5e-2, 5e-2, 0.0, 5e-2, 5e-2]], ids=["layer", "face"])
def test_nobody_crosses_a_layer_without_mixing(values):
    """``A_z`` = 0 between 5 and 5.5 m, or at 5.5 m alone, strong mixing on both sides: nobody
    comes to the other side in 200 kicks of 600 s, and inside the layer nobody moves.
    Red before.  Mutant: no barrier -> red."""
    edges = np.array([0.0, 4.5, 5.0, 5.5, 6.0, 12.0])
    z0 = _even(4800, 0.0, 12.0)
    z = _kicks(z0, edges, values, 600.0, 200)
    np.testing.assert_array_equal(z < 5.5, z0 < 5.5)
    calm = (z0 > 5.0) & (z0 < 5.5) & (values[2] == 0.0)
    np.testing.assert_array_equal(z[calm], z0[calm])
    assert (z[~calm] != z0[~calm]).all()


# ---------------------------------------------------------------------------
# the density of the proposal, and the plain reference
# ---------------------------------------------------------------------------

def test_the_density_of_the_folded_normal():
    """Its integral is 1; the images and the cosine series agree with the sum of all images
    where either is used and across the change at ``v = L^2 / 2``; the same number both ways.
    Mutants, each red: one image less; one cosine less; the old cut ``1 / L`` for a large v."""
    from kelp.numerics.diffusion import _folded_normal
    x, w = leggauss(200)
    for L in (0.5, 80.0):
        for t in (0.01, 0.1, 0.3, 0.499999, 0.5, 1.0, 4.0, 50.0):       # v / L^2
            for a in (0.0, 0.2, 0.5, 1.0):
                q = [_folded_normal(a * L, 0.5 * (s + 1.0) * L, L, t * L * L) for s in x]
                assert 0.5 * L * (w @ q) == pytest.approx(1.0, abs=2e-13), (L, t, a)
    rng = np.random.default_rng(1)
    for _ in range(3000):
        L = 10.0 ** rng.uniform(-1, 3)
        a, b, v = *rng.uniform(0.0, L, 2), L * L * 10.0 ** rng.uniform(-3, 1)
        q = _folded_normal(a, b, L, v)
        assert q == pytest.approx(ref.density(a, b, L, v), rel=1e-13, abs=1e-290)
        assert q == _folded_normal(b, a, L, v)


def test_the_kick_is_the_plain_reference():
    """150 random columns, some with a surface that is not at 0, a floor between two
    interfaces, ``A_z`` = 0 or below 0 at some; two sub-steps from a step and a particle
    offset; particles on interfaces and at both ends.
    Mutants, each red: each of the above; the key of the first sub-step in all."""
    rng = np.random.default_rng(2)
    moved = stayed = 0
    for c in range(150):
        edges = rng.choice([0.0, 1.3]) + np.r_[0.0, rng.choice([0.5, 3.0, 20.0], 6).cumsum()]
        values = 10.0 ** rng.uniform(-5, 0, 7) * rng.choice([0.0, 1.0, 1.0, 1.0], 7)
        bed = edges[-1]
        if c % 3 == 0:                                      # the line to 0 at a floor at bed + 1e-3
            bed = edges[-2] + rng.uniform(0.2, 0.9) * (edges[-1] - edges[-2])
            values[-1] = values[-2] * (bed + 1e-3 - edges[-1]) / (bed + 1e-3 - edges[-2])
        z = np.r_[edges[0], bed, edges[1:-1], rng.uniform(edges[0], bed, 40)]
        h, step = float(rng.choice([20.0, 300.0, 3600.0])), int(rng.integers(100))
        got = _kicks(z, edges, values, h, 2, bed=bed, step=step, first=1000 * c, seed=7)
        want = ref.kicks(z, edges, values, bed, h, n=2, step=step, first=1000 * c, seed=7)
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-6, err_msg=str(c))
        moved, stayed = moved + (got != z).sum(), stayed + (got == z).sum()
    assert moved > 2000 and stayed > 500


def test_outside_the_column():
    """A step may leave a particle outside its new column: it is folded in, also where it does
    not mix; an empty column gives its surface.  Mutant: the particle left where it is -> red."""
    for values in (np.full(3, 1e-9), np.zeros(3)):
        z = _kicks([-1.0, 12.0, 5.0], [0.0, 5.0, 10.0], values, 1.0)
        np.testing.assert_allclose(z, [1.0, 8.0, 5.0], atol=1e-3)
    assert _kicks([3.0], [2.0, 5.0], [1.0, 1.0], 1.0, bed=1.0)[0] == 2.0


# ---------------------------------------------------------------------------
# the draws, a constant A_z, and what must not change a bit
# ---------------------------------------------------------------------------

def test_the_two_draws_are_independent():
    """Component 2 for the acceptance, no other draw of the core has it; over 100,000 particles
    it is even in [0, 1] and tells nothing of the size or the sign of the normal."""
    from kelp.numerics.rng import CORE_COMPONENTS
    assert CORE_COMPONENTS["vertical_accept"] == dif.COMP_VERTICAL_ACCEPT == 2
    assert len(set(CORE_COMPONENTS.values())) == len(CORE_COMPONENTS)
    P = 100_000
    xi, u = np.array([ref.draws(i, step=3, sub=1) for i in range(P)]).T
    assert abs(u.mean() - 0.5) < 5.0 / math.sqrt(12 * P) and 0.0 < u.min() and u.max() < 1.0
    for of in (xi, xi ** 2):
        assert abs(np.corrcoef(u, of)[0, 1]) < 5.0 / math.sqrt(P)


def test_a_constant_a_z_is_the_plain_random_walk_bit_for_bit():
    """``fold(z + (0 dt + sqrt(2 A |dt|) xi))``, the arithmetic of the versions before the field
    kick, in all three loops, for both signs of the step.  An even field gives the same depths
    but for the rounding of its interpolation: no kick is refused."""
    P, az, bed = 3000, 3e-2, 40.0
    z = np.random.default_rng(4).uniform(0.0, bed, P)
    xi = np.array([[ref.draws(i + 9, step=5, sub=k)[0] for k in range(2)] for i in range(P)])
    amplitude = math.sqrt(2.0 * az * 600.0)
    want = [z]
    for k in range(2):
        want.append(np.array([dif.reflect_depth(a + (0.0 * 600.0 + amplitude * x), 0.0, bed)
                              for a, x in zip(want[-1], xi[:, k])]))
    everyone, zero = np.ones(P, bool), np.zeros(P, np.int32)
    key = np.uint64(0), np.uint64(0), np.uint64(5)
    levels, floor, out = np.array([0.0, 20.0, 40.0]), np.array([bed]), np.empty(P)
    for dt in (600.0, -600.0):
        dif._loop_az_kick_zlevel(z, everyone, zero, False, np.zeros((1, 1)), az, levels, floor, dt,
                                 *key, out, np.uint64(9))
        np.testing.assert_array_equal(out, want[1])
        dif._loop_az_kick_sigma(z, everyone, np.full(P, bed), az, 0.0, 0.0, dt, *key, out,
                                np.uint64(9))
        np.testing.assert_array_equal(out, want[1])
    dif._loop_az_kick_sub_steps(z, everyone, np.full(P, bed), 0.0, zero, False, np.zeros((1, 1)),
                                az, levels, 600.0, 2, *key, out, np.uint64(9))
    np.testing.assert_array_equal(out, want[2])
    np.testing.assert_allclose(_kicks(z, levels, np.full(3, az), 600.0, 2, step=5, first=9),
                               want[2], atol=1e-11)


def test_one_step_two_directions_shards_and_threads():
    """A backward step is the forward step; a shard with its offset and one thread give the
    bytes of the whole on all threads; the single-kick loop is the first sub-step."""
    P = 5000
    z = _even(P, 0.0, 60.0)
    whole = _kicks(z, EDGES, STEEP, 300.0, 3)
    part = _kicks(z[1700:], EDGES, STEEP, 300.0, 3, first=1700)
    np.testing.assert_array_equal(part, whole[1700:])
    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        np.testing.assert_array_equal(_kicks(z, EDGES, STEEP, 300.0, 3), whole)
    finally:
        numba.set_num_threads(threads)
    one = _kicks(z, EDGES, STEEP, 300.0)
    for dt in (300.0, -300.0):
        out = np.empty(P)
        dif._loop_az_kick_zlevel(z, np.ones(P, bool), np.zeros(P, np.int32), True,
                                 STEEP[:, None].copy(), 0.0, EDGES, np.array([60.0]), dt,
                                 np.uint64(0), np.uint64(0), np.uint64(0), out)
        np.testing.assert_array_equal(out, one)
