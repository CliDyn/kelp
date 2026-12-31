"""The random kicks of a step with ``bed=`` stop at the bed of the cell.

A horizontal kick is made at constant depth.  One that ends below the bed of the element at its
end is refused as a whole; the vertical kick folds at the bed of the element.  Both rules are the
same from either side of a step of the bed, so water that fills a closed basin evenly stays even.
``bed.end_elem`` holds the element of every particle, or -1 where it has to be searched.

The bed of the basin changes from cell to cell and a node ends with its deepest element, so at most
steps the nearest node of a particle is deeper than its element.  :class:`_Bed` stands for the
object that a run hands to the step functions.  Each docstring names changes of the source that
turn the test red.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine.velocity_terms import VelocityTerms
from kelp.numerics.bed import bed_of, beds_at
from kelp.numerics.diffusion import DiffusionStepArgs, _fill_uniform_kicks, sphere_displace_arrays
from kelp.numerics.ice_drift import IceStreamRecords, LockTerms
from kelp.numerics.integrators import (_apply_split_az_kick, euler_step, rk2_step, rk4_step,
                                       split_kicks)
from kelp.readers._kh import kh_columns
from tests import test_kick_at_bed
from tests._bed_case import stair

STEPS = {"euler": euler_step, "rk2": rk2_step, "rk4": rk4_step}
STAGES = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
ALIVE = ParticleStatus.ALIVE
KM = 1000.0 / METERS_PER_DEG_LAT
LEVELS = np.array([0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 150.0, 200.0])
BEDS = np.array([20.0, 40.0, 80.0, 130.0, 200.0])       # 130 m lies within a layer
COLUMNS, ROWS = 20, 10
FIELDS = ("lon", "lat", "z", "status", "nearest_node", "u", "v", "w", "failure_reason", "elem")
both_schemes = pytest.mark.parametrize("scheme", ["uniform", "hastings1970"])


class _Bed:
    """Stands for ``bed``; its rule only puts a particle on the bed of the cell in which its step
    ended."""

    def __init__(self, mesh, n):
        self.mesh, self.bed = mesh, bed_of(mesh)
        self.end_elem = np.full(n, -1, dtype=np.int32)

    def room(self, n):
        assert n == self.end_elem.size
        self.end_elem.fill(-1)
        return self.end_elem

    def beds(self, state, mask, *, elem=None):
        return beds_at(self.mesh, self.bed, state.lon, state.lat, state.nearest_node, mask,
                       z=state.z, elem=elem)[0]

    def keep(self, _before, after):
        return after.replace(z=np.minimum(after.z, self.beds(after, after.alive_mask,
                                                             elem=self.end_elem)))


@lru_cache(maxsize=None)
def _basin(u=0.0, v=0.0):
    """Cells 1 km wide at the equator, each with its own bed, closed at the rim."""
    depths = np.random.default_rng(6).choice(BEDS, (ROWS, COLUMNS))
    return stair(depths, layout="element", spacing=KM, lat0=-0.5 * ROWS * KM, levels=LEVELS, u=u, v=v)


def _fields(case, kh, az):
    """The current of ``case`` with a field ``Kh`` on nodes and layers, 0.3 to 2 times 100 m2/s, and
    a field ``A_z`` that falls to 0 at the surface and at the bed of each node."""
    mesh = case.mesh
    vel = case.vel
    if kh:
        rng = np.random.default_rng(12)
        vel = dataclasses.replace(vel, scalars={
            "Kh": 100.0 * rng.uniform(0.3, 2.0, (LEVELS.size - 1, mesh.n_nodes))})
    if az:
        share = np.clip(LEVELS[:, None] / mesh.depth, 0.0, 1.0)
        vel = dataclasses.replace(vel, az=0.08 * share * (1.0 - share))
    return vel


def _args(mesh, scheme, step_i=0, *, field=False, **mix):
    """100 m2/s, or with ``field`` that of the velocity record."""
    if field:
        mix = dict(mix, var_kh="Kh", kh_columns=kh_columns(mesh))
    kh = 0.0 if field else 100.0
    return DiffusionStepArgs(scheme, kh, kh, 7, 0, step_i, **mix)


def _with_place(mesh, lon, lat, z, walk=False):
    """Particles with their nearest nodes, reasons and, with ``walk``, elements."""
    nn = find_nearest_nodes(mesh, lon, lat)
    elem = find_containing_elements(mesh, lon, lat, nn)[0]
    return make_state(lon, lat, z).replace(
        nearest_node=nn, failure_reason=np.zeros(lon.size, dtype=np.int8),
        elem=elem.astype(np.int32) if walk else None)


def _even(case, n, seed, walk=False, rim=0.0):
    """``n`` particles evenly in the water above the beds of the elements, ``rim`` km or more
    inside the basin."""
    mesh, rng = case.mesh, np.random.default_rng(seed)
    lon = rng.uniform(rim * KM, (COLUMNS - rim) * KM, 6 * n)
    lat = rng.uniform((rim - 0.5 * ROWS) * KM, (0.5 * ROWS - rim) * KM, 6 * n)
    z = rng.uniform(0.0, LEVELS[-1], 6 * n)
    elem = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))[0]
    i = np.flatnonzero(z < case.bed[elem])[:n]
    assert i.size == n
    return _with_place(mesh, lon[i], lat[i], z[i], walk)


def _same(got, want, on=slice(None)):
    for name in FIELDS:
        a, b = getattr(got, name), getattr(want, name)
        assert (a is None) == (b is None), name
        if a is not None:
            np.testing.assert_array_equal(a[on], b[on], err_msg=name)


# ---------------------------------------------------------------------------
# even water
# ---------------------------------------------------------------------------

def _excess(count, volume):
    """How far chi-square per degree of freedom lies above 1, in standard deviations; and the
    number of bins, all with 20 particles or more."""
    want = volume / volume.sum() * count.sum()
    use = want > 20.0
    assert count[~use].sum() <= 40 + 2 * want[~use].sum()
    chi2, bins = ((count - want)[use] ** 2 / want[use]).sum() / (use.sum() - 1), int(use.sum())
    return (chi2 - 1.0) / np.sqrt(2.0 / bins), bins


def _unevenness(case, state):
    """:func:`_excess` over strips two cells wide and depth classes, and over the beds and the
    heights above them; then the particles within 1 m and within 50 m of the bed of their element
    against those of even water, in standard deviations."""
    mesh = case.mesh
    elem = find_containing_elements(mesh, state.lon, state.lat, state.nearest_node)[0]
    cell = case.bed.reshape(ROWS, COLUMNS, 2)[..., 0]
    zs = np.linspace(0.0, LEVELS[-1], 11)
    strips = np.arange(0, COLUMNS + 1, 2)
    water = np.array([np.clip(cell - a, 0.0, b - a).sum(axis=0) for a, b in zip(zs, zs[1:])])
    count = np.histogram2d(state.z, state.lon / KM, (zs, strips))[0]
    by_depth, bins = _excess(count, water[:, ::2] + water[:, 1::2])
    assert bins > 60

    up = np.array([0.0, 1.0, 5.0, 20.0, 50.0, LEVELS[-1]])
    kind = np.searchsorted(BEDS, case.bed)
    height = case.bed[elem] - state.z
    count = np.array([np.histogram(height[kind[elem] == k], up)[0] for k in range(BEDS.size)])
    water = np.array([[(kind == k).sum() * np.clip(bed - a, 0.0, b - a) for a, b in zip(up, up[1:])]
                      for k, bed in enumerate(BEDS)])
    by_height, _ = _excess(count, water)
    near = []
    for m in (1, 4):                    # the classes up to 1 m and up to 50 m
        p = water[:, :m].sum() / water.sum()
        near.append((count[:, :m].sum() - p * state.n_particles)
                    / np.sqrt(state.n_particles * p * (1.0 - p)))
    return dict(by_depth=by_depth, by_height=by_height, within_1_m=near[0], within_50_m=near[1])


@pytest.mark.parametrize("az", ["constant", "field"])
@both_schemes
def test_even_water_stays_even_on_a_stair(scheme, az):
    """80 steps of 3 h without a current in a closed basin whose bed changes from cell to cell, with
    ``K_h`` (kicks of 1.5 km; ``hastings1970`` with a field) and ``A_z``: the particles stay even,
    against the volume above the beds of the elements, over the depths, over the heights above the
    bed and right at the bed.
    Mutants, each far above: the kick refused at the bed of the nearest node; the vertical fold
    there, or at the bed of the element where the kick began; the particle put on the shallower
    bed."""
    case = _basin()
    mesh, field = case.mesh, scheme == "hastings1970"
    vel = _fields(case, field, az == "field")
    state = _even(case, 20_000, 2)
    before = _unevenness(case, state)
    bed = _Bed(mesh, state.n_particles)
    for k in range(80):
        args = _args(mesh, scheme, k, field=field, az_enabled=True, az_const=0.01,
                     az_n_sub=4 if az == "field" else 1)
        state = euler_step(state, vel, mesh, 10800.0, 1.0, diffusion=args, bed=bed)
        # the basin is closed: a kick off the mesh, which ends a particle, was not made
        state = state.replace(status=np.full_like(state.status, ALIVE))
    after = _unevenness(case, state)
    print(scheme, az, {k: (round(float(before[k]), 1), round(float(after[k]), 1)) for k in after})
    for name in after:
        assert abs(before[name]) < 4.0, f"{name}: the start"
        assert abs(after[name]) < 4.0, f"{name}: {after[name]:.1f} standard deviations"


def test_no_corner_of_a_pit_is_emptied():
    """Every third element is 200 m deep, the others 20 m, and the particles lie at 140 m, so each
    step of the bed is a wall with corners of 45 and 90 degrees.  40 kicks of 400 m: the particles
    stay even over 16 parts of equal area of the triangles.
    Mutants: a refused kick that keeps its part along the step of the bed, which thins the corners;
    the kick refused at the bed of the nearest node."""
    case, n, parts = stair(np.full((ROWS, COLUMNS), 200.0), layout="element", spacing=KM,
                           lat0=-0.5 * ROWS * KM, levels=LEVELS, u=0.0), 100_000, 4
    mesh, rng = case.mesh, np.random.default_rng(2)
    beds = np.where(rng.random(mesh.n_elements) < 0.35, 200.0, 20.0)
    mesh.metadata = {"elem_bed": beds}
    nodes = mesh.elem_nodes[rng.choice(np.flatnonzero(beds == 200.0), n)].T
    cut = np.sort(rng.random((2, n)), axis=0)
    share = np.stack([cut[0], cut[1] - cut[0], 1.0 - cut[1]])
    state = _with_place(mesh, (mesh.nodes_lon[nodes] * share).sum(axis=0),
                        (mesh.nodes_lat[nodes] * share).sum(axis=0), np.full(n, 140.0))

    def unevenness():
        x, y = state.lon / KM % 1.0, (state.lat / KM + 0.5 * ROWS) % 1.0
        upper = x + y > 1.0             # the right angle of both triangles of a cell at 0, 0
        x, y = (parts * np.where(upper, 1.0 - a, a) for a in (x, y))
        part = (x.astype(int) * parts + y.astype(int)) * 2 + (x % 1.0 + y % 1.0 > 1.0)
        count = np.bincount(part, minlength=2 * parts ** 2)
        count = count[count > 20]
        assert count.size == parts ** 2
        return _excess(count, np.ones(count.size))[0]

    before, bed = unevenness(), _Bed(mesh, n)
    for k in range(40):
        state = euler_step(state, case.vel, mesh, 800.0, 1.0, bed=bed,
                           diffusion=_args(mesh, "uniform", k))
        state = state.replace(status=np.full_like(state.status, ALIVE))
    after = unevenness()
    print(f"corners {before:.1f} -> {after:.1f}")
    elem = find_containing_elements(mesh, state.lon, state.lat, state.nearest_node)[0]
    assert (beds[elem] == 200.0).all()
    assert abs(before) < 4.0
    assert abs(after) < 4.0, f"{after:.1f} standard deviations"


# ---------------------------------------------------------------------------
# one kick
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
@both_schemes
def test_a_refused_kick_leaves_the_end_of_the_flow(scheme, walk):
    """One step in a current: a particle whose draw ends below the bed of the element there has every
    array of the step without diffusion and its element in ``end_elem``, bit for bit; any other is
    where its draw puts it, at the same depth, with the element of that place.
    Mutants: the bed of the nearest node; that of the element where the kick began; the part of a
    refused kick along the step of the bed kept; the element of a refused kick written; that of a
    kick that is made not written."""
    case = _basin(0.2, 0.1)
    mesh, vel, dt = case.mesh, case.vel, 3600.0
    start = _even(case, 6000, 3, walk, rim=4.0)
    n = start.n_particles
    held, bed = _Bed(mesh, n), _Bed(mesh, n)
    flow = euler_step(start, vel, mesh, dt, 1.0, bed=held)
    end = euler_step(start, vel, mesh, dt, 1.0, bed=bed, diffusion=_args(mesh, scheme, 3))
    every = np.ones(n, dtype=bool)
    dx, dy = _fill_uniform_kicks(100.0, 100.0, dt, np.uint64(7), np.uint64(0), np.uint64(3), every,
                                 n, np.uint64(0))
    lon, lat = sphere_displace_arrays(flow.lon, flow.lat, dx, dy, every)
    nn = find_nearest_nodes(mesh, lon, lat)
    elem, inside = find_containing_elements(mesh, lon, lat, nn)
    assert inside.all() and (flow.status == ALIVE).all()
    done = flow.z < case.bed[elem]
    assert done.sum() > 1000 and (~done).sum() > 1000
    assert (~done & (flow.z < mesh.depth[nn])).sum() > 500      # the nearest node lets it pass
    _same(end, flow, ~done)
    want = flow.replace(lon=lon, lat=lat, nearest_node=nn, elem=elem if walk else None)
    _same(end, want, done)
    np.testing.assert_array_equal(bed.end_elem, np.where(done, elem, held.end_elem))


@both_schemes
def test_a_kick_off_the_mesh(scheme):
    """``uniform`` ends the particle at the start of its step: no element.  ``hastings1970`` refuses the
    kick: the element of the flow.  Mutant: the element of the flow left where a particle ended."""
    case = _basin(0.2, 0.1)
    start = _even(case, 6000, 3)
    held, bed = (_Bed(case.mesh, start.n_particles) for _ in range(2))
    euler_step(start, case.vel, case.mesh, 900.0, 1.0, bed=held)
    end = euler_step(start, case.vel, case.mesh, 900.0, 1.0, bed=bed,
                     diffusion=_args(case.mesh, scheme))
    left = (held.end_elem >= 0) & (end.status == ParticleStatus.OUTSIDE)
    assert left.sum() > 100 if scheme == "uniform" else not left.any()
    np.testing.assert_array_equal(bed.end_elem[left], -1)
    on = end.status == ALIVE
    np.testing.assert_array_equal(bed.end_elem[on], find_containing_elements(
        case.mesh, end.lon[on], end.lat[on], end.nearest_node[on])[0])


@pytest.mark.parametrize("bed_m", [40.0, 47.3])
@both_schemes
def test_a_particle_on_the_bed_is_kicked_over_flat_ground(scheme, bed_m):
    """On the bed is not below it: every kick over even ground is made, at the same depth.
    Mutant: ``>=`` in place of ``>``."""
    case = stair(np.full(COLUMNS, bed_m), layout="element", spacing=KM, levels=LEVELS, u=0.0)
    rng, n = np.random.default_rng(4), 1000
    lon, lat = rng.uniform(8.0 * KM, 12.0 * KM, n), rng.uniform(1.8 * KM, 2.2 * KM, n)
    bed = _Bed(case.mesh, n)
    start = _with_place(case.mesh, lon, lat, np.full(n, bed.bed.depth[0]))
    end = euler_step(start, case.vel, case.mesh, 100.0, 1.0, bed=bed,
                     diffusion=_args(case.mesh, scheme))
    assert (end.status == ALIVE).all()
    assert (np.hypot(end.lon - start.lon, end.lat - start.lat) > 1e-9).all(), "a kick was refused"
    np.testing.assert_array_equal(end.z, start.z)


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize("mix", ["one kick", "five kicks", "field"])
@both_schemes
def test_deep_water_has_the_same_bits(scheme, mix, step):
    """A current, ``K_h`` and ``A_z`` 60 to 150 m deep over a stair of 3000 and 4000 m: with ``bed``
    every array is that of the step without it.  (A kick of a constant ``A_z`` that is folded at the
    surface has the rounding error of the depth of its column, 1e-12 m, and that is another one.)
    Mutants: one vertical kick in place of five; another random number for a step with ``bed``."""
    levels = np.r_[LEVELS, 1000.0, 3000.0, 4000.0]
    layout = "element" if step == "euler" else "node"
    case = stair(np.tile([3000.0, 4000.0], (10, 10)), layout=layout, spacing=KM, levels=levels,
                 u=0.1, v=0.05, w=1e-3)
    mesh, vel, n = case.mesh, case.vel, 2000
    if mix == "field":
        az = np.interp(levels, [0.0, 50.0, 200.0], [1e-3, 2e-2, 1e-3])
        vel = dataclasses.replace(vel, az=np.repeat(az[:, None], mesh.n_nodes, axis=1))
    rng = np.random.default_rng(5)
    start = _with_place(mesh, rng.uniform(0.0, 20.0 * KM, n), rng.uniform(0.0, 10.0 * KM, n),
                        rng.uniform(60.0, 150.0, n))
    kw = dict(uv_interp="leastsq" if step == "euler" else "barycentric", diffusion=_args(
        mesh, scheme, 2, az_enabled=True, az_const=0.01, az_n_sub=5 if mix == "five kicks" else 1))
    want = STEPS[step](start, vel, mesh, 3600.0, 1.0, **kw)
    got = STEPS[step](start, vel, mesh, 3600.0, 1.0, bed=_Bed(mesh, n), **kw)
    on = want.status == ALIVE
    assert on.sum() > 1500 and (want.z[on] != start.z[on]).all() and (want.lon[on] != start.lon[on]).all()
    _same(got, want)


@both_schemes
def test_on_pixels_the_same_bits(scheme):
    """Where the node is the cell the bed is that of the nearest node, with ``bed`` as without.
    Mutant: the nearest node of the place where the kick began."""
    mesh = test_kick_at_bed._healpix()
    rng, n = np.random.default_rng(9), 4000
    lon, lat = rng.uniform(-20.0, 20.0, n), rng.uniform(-8.0, 8.0, n)
    start = _with_place(mesh, lon, lat, np.zeros(n))
    start = start.replace(z=mesh.depth[start.nearest_node] * (1.0 - 0.3 * rng.random(n)))
    vel = test_kick_at_bed._velocity(mesh)
    args = _args(mesh, scheme, az_enabled=True, az_const=0.01)._replace(kh_x=8e4, kh_y=8e4)
    want = euler_step(start, vel, mesh, 86400.0, 1.0, diffusion=args)
    got = euler_step(start, vel, mesh, 86400.0, 1.0, diffusion=args, bed=_Bed(mesh, n))
    refused = np.hypot(want.lon - start.lon, want.lat - start.lat) < 1e-9
    assert 200 < refused.sum() < 3000
    _same(got, want)


# ---------------------------------------------------------------------------
# a kick taken back, ice above
# ---------------------------------------------------------------------------

def _lock(mesh, kh_scale):
    """A velocity lock that leaves the flow alone and takes the kick back where ``kh_scale`` is 0."""
    none = np.zeros((2, mesh.n_nodes))
    ice = IceStreamRecords(times=np.array([-1e5, 1e5]), u=none, v=none, conc=none, thick=None,
                           thick_is_volume=False, scale=1.0, floor=0.15, band=1e-6)
    return LockTerms(alpha=np.zeros(kh_scale.size), kh_scale=kh_scale, records=ice, time_dir=1.0,
                     all_masked=np.zeros(kh_scale.size, dtype=np.uint8))


@pytest.mark.parametrize("where,walk", [("after", False), ("after", True), ("euler", False),
                                        ("rk2", False), ("rk4", False)])
@both_schemes
def test_a_lock_takes_the_kick_back_with_its_element(scheme, where, walk):
    """Every second particle has its horizontal kick taken back, inside the step functions and
    after them (``split_kicks``): its vertical kick folds at the bed where it is, bit for bit as
    without ``K_h``, and not at that of the kick; the others have the numbers without a lock.
    Mutant, for each of the four: ``end_elem`` left at the element of the kick."""
    case = _basin(0.2, 0.1)
    mesh, vel, dt = case.mesh, case.vel, 3600.0
    start = _even(case, 6000, 3, walk, rim=4.0)
    n = start.n_particles
    free = (np.arange(n) % 2).astype(float)

    def run(kh_scale, kh=100.0):
        bed = _Bed(mesh, n)
        args = _args(mesh, scheme, az_enabled=True, az_const=0.1)._replace(kh_x=kh, kh_y=kh)
        lock = _lock(mesh, kh_scale)
        if where != "after":
            kw = dict(diffusion=args, bed=bed, terms=VelocityTerms(adds=(), c=STAGES[where], lock=lock))
            return STEPS[where](start, vel, mesh, dt, 1.0, **kw), bed
        flow = euler_step(start, vel, mesh, dt, 1.0, bed=bed)
        return split_kicks(flow, start, mesh, dt, vel, time_dir=1.0, diffusion=args, bed=bed,
                           terms=SimpleNamespace(lock=lock)), bed

    (got, bed), (moved, _), (still, _) = run(free), run(np.ones(n)), run(np.ones(n), kh=0.0)
    back = free == 0.0
    assert (moved.lon != still.lon)[back].mean() > 0.4
    _same(got, still, back)
    _same(got, moved, ~back)
    elem = find_containing_elements(mesh, got.lon, got.lat, got.nearest_node)[0]
    known = bed.end_elem >= 0
    assert known[~back].all()
    np.testing.assert_array_equal(bed.end_elem[known], elem[known])


@pytest.mark.parametrize("field", [False, True], ids=["constant", "field"])
def test_between_the_ice_and_the_bed(field):
    """The vertical kick with ``tops`` stays between the ice and the bed of the element; where that
    bed lies above the ice it ends on the ice.  A particle outside the mesh gets no kick.
    Mutants: the bed of the nearest node; ``tops`` not read; a fold without a bed off the mesh."""
    case = _basin()
    mesh = case.mesh
    start = _even(case, 6000, 3)
    tops = np.full(start.n_particles, 40.0)
    lon = start.lon.copy()
    lon[:50] = -5.0 * KM
    start = start.replace(lon=lon, z=np.maximum(start.z, 40.0))
    bed = _Bed(mesh, start.n_particles)
    args = _args(mesh, "uniform", az_enabled=True, az_const=0.1, az_n_sub=3)
    end = _apply_split_az_kick(start, start, mesh, 3600.0, args, _fields(case, False, field),
                               tops=tops, bed=bed)
    np.testing.assert_array_equal(end.z[:50], start.z[:50])
    at = case.bed[find_containing_elements(mesh, start.lon, start.lat, start.nearest_node)[0]][50:]
    z = end.z[50:]
    assert (z[at > 40.0] < at[at > 40.0]).all() and (z >= 40.0).all()
    assert (z[at > 40.0] != start.z[50:][at > 40.0]).mean() > 0.6
    assert (at <= 40.0).sum() > 100
    np.testing.assert_array_equal(z[at <= 40.0], 40.0)
