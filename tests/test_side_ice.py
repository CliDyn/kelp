"""Sea ice on meshes with velocities on the cell sides: the ice at a particle, the step of pure
ice, the velocity locks of the state and of the field, the end of the step.

The ice speeds sit on the sides of the cells, as the ocean's do.  The cell that contains the
particle decides: it has an ice velocity where its concentration reaches the floor and its four
side speeds are numbers; a closed side has the speed 0.  The mesh is the one of
``tests/test_side_reader_contract.py`` (four tiles); the ice records are built by hand from
speeds of the same files.  Positions are in cells of ``H`` degrees around the point where the
tiles meet.  Each test names the change of the source that turns it red.
"""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.io import LazyLerpField
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine.primary_ice import post_eval, stream_ice_inputs
from kelp.engine.velocity_terms import VelocityTerms
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.ice_drift import FieldLockTerms, IceStepArgs, IceStreamRecords, LockTerms
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.numerics.side_velocity import interp_side_velocity_3d
from kelp.tracking import _step_mobile
from tests import test_side_reader_contract as contract
from tests._side_reader import SideReader
from tests.test_side_reader_contract import Flow, H, M, N, _write

ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
SURFACED = int(ParticleStatus.SURFACED)
STEP = {1: euler_step, 2: rk2_step, 4: rk4_step}
C = {1: (0.0,), 2: (0.0, 0.5), 4: (0.0, 0.5, 0.5, 1.0)}
ORDERS = sorted(C)
P = 4000
DT, GAP = 3600.0, 7200.0        # the step, the time between two records (s)
METRE = 1.0 / 111120.0          # degrees of latitude


# ---------------------------------------------------------------------------
# meshes, records, terms
# ---------------------------------------------------------------------------

def _load(folder, flow, *, three_d=False, **kw):
    """The mesh and the velocity fields of all records of ``flow``."""
    _write(folder, flow, three_d=three_d, **kw)
    mesh = SideReader.load_mesh(SimpleNamespace(rotation=None, crop_bbox=None,
                                                meshpath=folder / "grid.nc"))
    mode = SimpleNamespace(Fdrift3D=three_d)
    with SideReader.open_dataset(folder / "data.nc") as ds:
        return mesh, [SideReader.read_velocities(ds, t, mesh, mode)
                      for t in range(ds.sizes["time"])]


def _cells(mesh, lon, lat):
    e, ok = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))
    assert ok.all()
    return e


def _on_water(mesh, value):
    """A cell field: ``value`` in the wet cells, NaN on land."""
    return np.where(mesh.sides.cell_levels > 0, value, np.nan)


def _records(u, conc, times=(0.0,), *, thick=None, volume=False, scale=1.0, floor=0.01,
             band=1e-6):
    """Ice records of the side speeds ``u`` and the cell fields ``conc``, ``thick``."""
    u = np.stack(u)
    return IceStreamRecords(
        times=np.asarray(times, dtype=float), u=u, v=np.empty((len(u), 0)), conc=np.stack(conc),
        thick=None if thick is None else np.stack(thick), thick_is_volume=volume, scale=scale,
        floor=floor, band=band)


def _with_ice(vel, conc, **more):
    """The field ``vel`` as the field of a run in pure ice."""
    return dataclasses.replace(vel, scalars={"conc": conc, **more})


def _cloud(rng, n=P, edge=22.0):
    return rng.uniform(-edge, edge, (2, n)) * H


def _lock(alpha, records, *, time_dir=1.0, kh_scale=None, field=None):
    return LockTerms(alpha=np.asarray(alpha, dtype=float), kh_scale=kh_scale, records=records,
                     all_masked=np.zeros(len(alpha), dtype=np.uint8), time_dir=time_dir,
                     field=field)


def _step(order, state, vel, mesh, *, dt=DT, time_dir=1.0, **kw):
    return STEP[order](state, vel, mesh, dt, time_dir, 0, uv_interp="side", **kw)


def _close(a, b, where):
    """Positions equal to 1e-9 m."""
    assert where.any()
    np.testing.assert_allclose(a.lon[where], b.lon[where], rtol=0, atol=1e-9 * METRE)
    np.testing.assert_allclose(a.lat[where], b.lat[where], rtol=0, atol=1e-9 * METRE)


def _same(a, b, where, names=("lon", "lat", "z", "status", "nearest_node", "u", "v", "w")):
    for name in names:
        if getattr(a, name) is not None:
            np.testing.assert_array_equal(getattr(a, name)[where], getattr(b, name)[where],
                                          err_msg=name)


# ---------------------------------------------------------------------------
# the step of pure ice
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("time_dir", [1.0, -1.0])
@pytest.mark.parametrize("start", ["one", "record", "between", "discrete"])
@pytest.mark.parametrize("order", ORDERS)
def test_the_ice_step_is_the_ocean_step(tmp_path, order, start, time_dir):
    """Ice everywhere, another speed on every side: each particle goes where the ocean step takes
    it in the same field, also with a stage on land, with one record, with two, with a start
    between two and in discrete mode; one that leaves the mesh ends as there.
    Mutants, each red: the records at 0 and ``dt``; ``v`` with the wrong sign; the first record
    alone; a stage on land as one without ice."""
    rng = np.random.default_rng(5)
    mesh, vels = _load(tmp_path, Flow.noise(rng, 0.4), amp=(1.0, -0.5))
    a, b = (_with_ice(v, _on_water(mesh, 1.0)) for v in vels)
    lazy = LazyLerpField(a, b, 0.4)
    vel, kw = {"one": (a, {}), "record": (a, dict(vel_next=b, dt_to_next=GAP)),
               "between": (lazy, dict(vel_next=b if time_dir > 0 else a, dt_to_next=0.6 * GAP)),
               "discrete": (a, dict(vel_next=b, dt_to_next=DT))}[start]
    ocean, ocean_kw = (b, {}) if start == "discrete" else (vel, kw)
    lon, lat = _cloud(rng, edge=23.95)
    state = make_state(lon, lat, np.zeros(P))
    ice = IceStepArgs.make(P, "conc", 0.01, 1.0, start == "discrete")
    got = _step(order, state, vel, mesh, time_dir=time_dir, ice=ice, **kw)
    want = _step(order, state, ocean, mesh, time_dir=time_dir, **ocean_kw)

    wet = mesh.sides.cell_levels[_cells(mesh, lon, lat)] > 0
    np.testing.assert_array_equal(ice.conc0_ok, wet)
    np.testing.assert_array_equal(ice.conc0, wet)
    assert (~wet).sum() > 50 and not ice.all_masked.any()
    _close(got, want, np.ones(P, dtype=bool))
    np.testing.assert_allclose(got.u[wet], want.u[wet], rtol=0, atol=1e-14)
    np.testing.assert_allclose(got.v[wet], want.v[wet], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(got.status, want.status)
    np.testing.assert_array_equal(ice.outside == 1, got.status == OUTSIDE)
    assert 0 < ice.outside.sum() < 60


def _edge_of_ice(mesh, vel):
    """Ice of 0.8 west of ``x = 0``, water without ice east of it; a side has a speed where a
    cell beside it has ice, as the models write it."""
    conc = _on_water(mesh, np.where(mesh.elem_center_lon < 0, 0.8, 0.0))
    wet = mesh.sides.n_wet
    beside = np.zeros(vel.u.size, dtype=bool)
    beside[mesh.sides.cell_sides[:wet][conc[:wet] > 0]] = True
    return np.where(beside, vel.u, np.nan), conc


def test_the_ice_edge(tmp_path):
    """The cells at the ice edge have their ice velocity up to the edge, those beyond it none.
    Mutant: a side counts only with ice in both of its cells -> red at the edge cells."""
    from kelp.numerics.side_ice import side_ice
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.1, 0.05), amp=(1.0,))
    u, conc = _edge_of_ice(mesh, vel)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-1.0, 1.0, P), rng.uniform(-20.0, 20.0, P)
    got = side_ice(mesh, _records([u], [conc]), 0.0, 1.0, x * H, y * H, np.ones(P, dtype=bool))
    west = x < 0
    assert got.found.all() and got.conc_ok.all()
    np.testing.assert_array_equal(got.uv_ok, west)
    np.testing.assert_array_equal(got.conc, np.where(west, 0.8, 0.0))
    np.testing.assert_allclose(got.u[west], 0.1, rtol=0, atol=1e-12)
    # the file has the flux per degree of longitude, so v grows with the meridians' distance
    np.testing.assert_allclose(got.v[west], 0.05 / np.cos(np.deg2rad(y[west] * H)), rtol=0,
                               atol=1e-12)
    assert (got.u[~west] == 0.0).all() and (got.v[~west] == 0.0).all()

    ice = IceStepArgs.make(P, "conc", 0.01, 1.0, False)
    state = make_state(x * H, y * H, np.zeros(P))
    end = _step(4, state, _with_ice(dataclasses.replace(vel, u=u), conc), mesh, ice=ice)
    inside = x < -0.1                                   # 0.1 m/s goes 0.081 cells
    np.testing.assert_array_equal(ice.all_masked[inside | ~west], ~west[inside | ~west])
    _same(end, state, ~west, ("lon", "lat", "status"))
    np.testing.assert_allclose((end.lat - state.lat)[inside] / METRE, 180.0, rtol=2e-4)


def test_a_missing_side(tmp_path):
    """An open side without a number takes the ice velocity from its two cells and from no
    other; missing in the second record only it does so between the records, not on the first.
    Mutants, each red: a missing speed read as 0; the finite record taken for both."""
    from kelp.numerics.side_ice import side_ice
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.1, 0.05), amp=(1.0,), flat=True)
    x, y = (g.ravel() + 0.4 for g in np.mgrid[-3:4, -3:4].astype(float))
    cell = _cells(mesh, x * H, y * H)
    middle, east = (int(cell[(np.floor(x) == i) & (np.floor(y) == 0)][0]) for i in (0, 1))
    side, = np.intersect1d(mesh.sides.cell_sides[middle], mesh.sides.cell_sides[east])
    gap = vel.u.copy()
    gap[side] = np.nan
    conc, everyone = _on_water(mesh, 0.5), np.ones(x.size, dtype=bool)
    beside = np.isin(cell, [middle, east])

    def valid(records, s):
        got = side_ice(mesh, records, s, 1.0, x * H, y * H, everyone)
        assert got.conc_ok.all() and (got.u[~got.uv_ok] == 0.0).all()
        return got.uv_ok
    np.testing.assert_array_equal(valid(_records([gap], [conc]), 0.0), ~beside)
    two = _records([vel.u, gap], [conc, conc], (0.0, GAP))
    assert valid(two, 0.0).all()
    np.testing.assert_array_equal(valid(two, 0.5 * GAP), ~beside)
    np.testing.assert_array_equal(valid(two, GAP), ~beside)


def test_ice_that_comes_or_goes_between_two_records(tmp_path):
    """A cell with ice in one of the two records alone has the speed of that record, whatever stands in the
    other: a number, 0 or none.  Mutants, each red: the two records blended (half the speed, or no speed at
    all); the record with ice taken where both have ice."""
    from kelp.numerics.side_ice import side_ice
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.1, 0.05), amp=(1.0,), flat=True)
    lon, lat = ((g.ravel() + 0.4) * H for g in np.mgrid[-3:4, -3:4].astype(float))
    on = np.ones(lon.size, dtype=bool)
    full, gone = _on_water(mesh, 0.8), _on_water(mesh, 0.0)
    a, b = vel.u, 3.0 * vel.u
    one = side_ice(mesh, _records([a], [full]), 0.0, 1.0, lon, lat, on)
    for other in (b, 0.0 * b, np.where(b == 0, 0.0, np.nan)):
        for u, conc, s in (([a, other], [full, gone], 0.5 * GAP), ([other, a], [gone, full], 0.5 * GAP)):
            got = side_ice(mesh, _records(u, conc, (0.0, GAP)), s, 1.0, lon, lat, on)
            assert got.uv_ok.all()
            np.testing.assert_allclose([got.u, got.v], [one.u, one.v], rtol=1e-12)
            np.testing.assert_allclose(got.conc, 0.4)
    both = side_ice(mesh, _records([a, b], [full, full], (0.0, GAP)), 0.5 * GAP, 1.0, lon, lat, on)
    np.testing.assert_allclose(both.u, 2.0 * one.u, rtol=1e-12)


@pytest.mark.parametrize("order", (1, 2, 4))
@pytest.mark.parametrize("time_dir", (1.0, -1.0))
def test_the_step_between_two_records_reads_both(tmp_path, order, time_dir):
    """A run hands the step the field of its start, blended from the two records around it.  Where the ice goes
    from one of them to the other, the step and the inputs of its end have the speed of the record with ice.
    Mutant: the blended field taken as a record of its own (half the speed, or none)."""
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.1, 0.05), amp=(1.0,), flat=True)
    lon, lat = ((g.ravel() + 0.4) * H for g in np.mgrid[-3:4, -3:4].astype(float))
    n = lon.size
    state = make_state(lon, lat, np.zeros(n))
    iced = _with_ice(vel, _on_water(mesh, 0.8))

    def ran(start, ahead, left):
        ice = IceStepArgs.make(n, "conc", 0.01, 1.0, False)
        out = _step(order, state, start, mesh, time_dir=time_dir, ice=ice, vel_next=ahead, dt_to_next=left)
        end = post_eval(out, mesh, start, ahead, left, DT, time_dir, ice, np.ones(n, dtype=bool))
        return out, ice, end
    want, _, end = ran(iced, None, None)
    for gap in (0.0, np.nan):
        u = np.where(vel.u == 0, 0.0, gap) if np.isnan(gap) else 0.0 * vel.u
        gone = _with_ice(dataclasses.replace(vel, u=u), _on_water(mesh, 0.0))
        for a, b in ((iced, gone), (gone, iced)):
            out, ice, late = ran(LazyLerpField(a, b, 0.5), b if time_dir > 0 else a, GAP)
            assert not ice.all_masked.any()
            np.testing.assert_allclose([out.lon, out.lat], [want.lon, want.lat], rtol=1e-12)
            np.testing.assert_allclose(ice.conc0, 0.4, rtol=1e-12)
            np.testing.assert_allclose(late["ice_speed"], end["ice_speed"], rtol=1e-9)
            later = 0.5 + time_dir * 0.5 * DT / GAP                      # the share of b at the end of the step
            np.testing.assert_allclose(late["ice_conc"], 0.8 * (1 - later if a is iced else later), rtol=1e-9)


def test_along_the_coast(tmp_path, monkeypatch):
    """A channel one cell wide between two coasts: the ice goes along it with its full speed and
    not across, and after 100 steps no particle is on land.
    Mutant: a side counts only with ice in both of its cells -> red, no ice velocity at all."""
    lev = np.zeros((2 * N, 2 * N), dtype=int)
    lev[1:-1, N] = 1
    monkeypatch.setattr(contract, "_bathymetry",
                        lambda rng, *, flat=False: (lev, np.full(lev.shape, 6.0)))
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.3, 0.2), amp=(1.0,))
    field = _with_ice(vel, _on_water(mesh, 0.9))
    x, y = np.random.default_rng(2).uniform([[-22.0], [0.0]], [[-4.0], [1.0]], (2, 500))
    state = start = make_state(x * H, y * H, np.zeros(500))
    ice = IceStepArgs.make(500, "conc", 0.01, 1.0, False)
    for _ in range(100):
        state = _step(4, state, field, mesh, ice=ice)
        assert not ice.all_masked.any()
    assert (state.status == ALIVE).all()
    np.testing.assert_allclose(state.lat, start.lat, rtol=0, atol=1e-9 * METRE)
    way = (state.lon - start.lon) / METRE * np.cos(np.deg2rad(start.lat))
    np.testing.assert_allclose(way, 0.3 * DT * 100, rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# the locks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("time_dir", [1.0, -1.0])
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("dim", [2, 3])
def test_state_lock_2d_3d(tmp_path, dim, order, time_dir):
    """Every second particle is locked.  The locked half moves as a 2-D step in the ice field and
    stays at the surface to the last bit, without a kick; the others hold the bytes of a run with
    terms and without a lock, their kicks included.
    Mutants, each red: ``W`` kept under the lock; the kick not taken back; the stage times
    counted from 0 and not from the start of the step."""
    rng = np.random.default_rng(8)
    mesh, (vel, other) = _load(tmp_path, Flow.noise(rng, 0.4), three_d=dim == 3, amp=(1.0, -0.5))
    surface = [v.u[0] if dim == 3 else v.u for v in (vel, other)]
    u = [-0.5 * surface[0], 0.7 * surface[1]]
    t0 = 86400.0
    times = [t0, t0 + time_dir * GAP]
    back = -1 if time_dir < 0 else 1                    # the records rise in time
    conc = _on_water(mesh, 1.0)
    records = _records(u[::back], [conc, conc], times[::back])
    lon, lat = _cloud(rng)
    locked = np.arange(P) % 2 == 1
    state = make_state(lon, lat, np.where(locked, 0.0, rng.uniform(0.0, 40.0, P)))

    def step(lock, **kw):
        terms = VelocityTerms(c=C[order], t_start=t0, lock=lock)
        return _step(order, state, vel, mesh, time_dir=time_dir, terms=terms, **kw)
    kicks = DiffusionStepArgs("uniform", 100.0, 100.0, 0, 0, 3, az_enabled=dim == 3,
                              az_const=1e-3)
    ice_fields = [dataclasses.replace(vel, u=x, w=None) for x in u]
    want = _step(order, state, ice_fields[0], mesh, time_dir=time_dir, vel_next=ice_fields[1],
                 dt_to_next=GAP)
    for diffusion in (None, kicks):
        lock = _lock(locked, records, time_dir=time_dir, kh_scale=1.0 - locked)
        kw = {} if diffusion is None else {"diffusion": diffusion}
        got, free = step(lock, **kw), step(None, **kw)
        assert not lock.all_masked.any()                # nor with a stage on land
        _close(got, want, locked)
        assert (got.z[locked] == 0.0).all()
        _same(got, free, ~locked)
        if dim == 3:
            assert (got.w[locked] == 0.0).all() and (np.abs(free.w[locked]) > 0).sum() > 1000
    assert (np.abs(got.lon - step(None).lon)[~locked] / METRE > 1.0).sum() > 1500   # the kicks


class _FieldLock:
    """In place of a lock kernel: a constant ``alpha``; keeps what every stage hands it."""

    def __init__(self, alpha):
        self.alpha, self.seen = alpha, []

    def stage(self, sel, k, t, c_stage, **kw):
        self.seen.append((sel.copy(), k, t, kw))
        return np.where(sel & (kw["lock_uv_ok"] != 0), self.alpha, 0.0)


def _field_terms(lock, mesh, records, chosen, order, t0=0.0, time_dir=1.0):
    n = chosen.size
    field = FieldLockTerms(
        lock=lock, mesh=mesh, records=records, in_statuses=chosen.astype(np.uint8),
        status=np.ones(n), reason=np.zeros(n), properties=(),
        release_g=np.zeros(n, dtype=np.uint64), pid_offset=0, real_id=0, g=0, t_start=t0,
        c=C[order])
    return VelocityTerms(c=C[order], t_start=t0,
                         lock=_lock(np.zeros(n), records, time_dir=time_dir, field=field))


@pytest.mark.parametrize("order", ORDERS)
def test_field_lock(tmp_path, order):
    """A lock of one half: the particles in its statuses go as in the mean of the two fields, at
    every stage, the others as without a lock.  The kernel gets the concentration, the thickness
    and their flags of the cell that contains the particle.
    Mutant: the statuses not looked at -> red."""
    rng = np.random.default_rng(3)
    mesh, (vel, other) = _load(tmp_path, Flow.noise(rng, 0.4))
    conc = _on_water(mesh, rng.uniform(0.02, 1.0, mesh.n_elements))
    thick = np.where(rng.random(mesh.n_elements) < 0.2, np.nan, rng.uniform(0.1, 3.0, conc.size))
    lon, lat = _cloud(rng)
    state, chosen = make_state(lon, lat, np.zeros(P)), np.arange(P) % 2 == 0
    lock = _FieldLock(0.5)
    terms = _field_terms(lock, mesh, _records([other.u], [conc], thick=[thick], band=np.inf),
                         chosen, order)
    got = _step(order, state, vel, mesh, terms=terms)
    mean = _step(order, state, dataclasses.replace(vel, u=0.5 * (vel.u + other.u)), mesh)
    free = _step(order, state, vel, mesh)
    iced = np.all([kw["lock_uv_ok"][chosen] == 1 for _sel, _k, _t, kw in lock.seen], axis=0)
    whole = chosen.copy()
    whole[chosen] = iced
    assert whole.sum() > 1700
    _close(got, mean, whole)
    _same(got, free, ~chosen)

    sel, k, t, kw = lock.seen[0]
    assert [s[1] for s in lock.seen] == list(range(len(C[order]))) and (k, t) == (0, 0.0)
    np.testing.assert_array_equal(sel, chosen)
    cell = _cells(mesh, lon, lat)
    for name, field in (("lock_conc", conc), ("lock_thick", thick)):
        have = chosen & (mesh.sides.cell_levels[cell] > 0) & np.isfinite(field[cell])
        np.testing.assert_array_equal(kw[f"{name}_ok"], have)
        np.testing.assert_array_equal(kw[name], np.where(have, field[cell], 0.0))


def test_field_lock_in_3d(tmp_path):
    """At depth 5 m the lock of one half gives the mean of the water's velocity there and the ice
    velocity, and the vertical motion of the water.  Mutant: the branch for cell sides taken out
    of the field lock -> red."""
    rng = np.random.default_rng(4)
    mesh, (vel, _) = _load(tmp_path, Flow.noise(rng, 0.4), three_d=True)
    u = -0.5 * vel.u[0]
    lon, lat = _cloud(rng)
    state = make_state(lon, lat, np.full(P, 5.0))
    terms = _field_terms(_FieldLock(0.5), mesh, _records([u], [_on_water(mesh, 1.0)]),
                         np.ones(P, dtype=bool), 1)
    got, free = _step(1, state, vel, mesh, terms=terms), _step(1, state, vel, mesh)
    drift = _step(1, state, dataclasses.replace(vel, u=u, w=None), mesh)
    wet = mesh.sides.cell_levels[_cells(mesh, lon, lat)] > 0
    np.testing.assert_allclose(got.u[wet], 0.5 * (free.u + drift.u)[wet], rtol=0, atol=1e-15)
    np.testing.assert_allclose(got.v[wet], 0.5 * (free.v + drift.v)[wet], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(got.w, free.w)
    assert np.abs(drift.u - free.u)[wet].max() > 0.1


@pytest.mark.parametrize("status", [ALIVE, SURFACED])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("order", [2, 4])
def test_the_hold(tmp_path, order, dim, status):
    """The second stage of the first particle lies in water without ice: it stays where it was
    with its status, and the step says so; the second particle goes on.
    Mutant: the hold left out of the 3-D step -> red."""
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.3, 0.0), three_d=dim == 3, flat=True,
                         amp=(1.0,))
    flat = dataclasses.replace(vel, u=vel.u[0] if dim == 3 else vel.u)
    u, conc = _edge_of_ice(mesh, flat)
    lon, lat = np.array([-0.05, -3.0]) * H, np.array([0.5, 0.5]) * H
    state = make_state(lon, lat, np.zeros(2))
    state = state.replace(status=np.full(2, status, dtype=state.status.dtype))
    lock = _lock(np.ones(2), _records([u], [conc], band=np.inf))
    outs = [(lock, _step_mobile(STEP[order], state, vel, mesh, DT, 1.0, 0, uv_interp="side",
                                terms=VelocityTerms(c=C[order], lock=lock)))]
    if dim == 2 and status == ALIVE:
        ice = IceStepArgs.make(2, "conc", 0.01, 1.0, False)
        outs.append((ice, _step(order, state, _with_ice(dataclasses.replace(vel, u=u), conc),
                                mesh, ice=ice)))
    for flags, end in outs:
        np.testing.assert_array_equal(flags.all_masked, [1, 0])
        assert (end.lon[0], end.lat[0]) == (lon[0], lat[0])
        np.testing.assert_array_equal(end.status, status)
        np.testing.assert_array_equal(end.z, 0.0)
        np.testing.assert_allclose((end.lon[1] - lon[1]) / METRE * math.cos(math.radians(lat[1])),
                                   0.3 * DT, rtol=1e-9)


# ---------------------------------------------------------------------------
# concentration, thickness and the end of the step
# ---------------------------------------------------------------------------

def test_thickness(tmp_path):
    """A volume per area is divided by the concentration, not by less than 0.001, and needs one;
    a thickness is taken as it is.  The concentration comes in percent.
    Mutants, each red: no floor under the divisor; the volume divided by the percent."""
    from kelp.numerics.side_ice import side_ice
    mesh, (vel,) = _load(tmp_path, Flow.uniform(0.1, 0.0), amp=(1.0,), flat=True)
    x, y = np.arange(5) + 0.5, np.full(5, 0.5)
    cell = _cells(mesh, x * H, y * H)
    conc, h = np.zeros(mesh.n_elements), np.zeros(mesh.n_elements)
    conc[cell] = [50.0, 0.05, np.nan, 20.0, 0.0]
    h[cell] = [1.0, 0.002, 1.0, np.nan, 0.5]
    want = {True: ([2.0, 2.0, 0.0, 0.0, 500.0], [1, 1, 0, 0, 1]),
            False: ([1.0, 0.002, 1.0, 0.0, 0.5], [1, 1, 1, 0, 1])}
    for volume, (value, ok) in want.items():
        got = side_ice(mesh, _records([vel.u], [conc], thick=[h], volume=volume, scale=0.01), 0.0,
                       1.0, x * H, y * H, np.ones(5, dtype=bool))
        np.testing.assert_allclose(got.thick, value, rtol=1e-15)
        np.testing.assert_array_equal(got.thick_ok, ok)
        np.testing.assert_allclose(got.conc, [0.5, 0.0005, 0.0, 0.2, 0.0], rtol=1e-15)
        np.testing.assert_array_equal(got.uv_ok, [1, 0, 0, 1, 0])
    ice = IceStepArgs.make(5, "conc", 0.01, 0.01, False, thick_name="vol", thick_is_volume=True)
    _step(1, make_state(x * H, y * H, np.zeros(5)), _with_ice(vel, conc, vol=h), mesh, ice=ice)
    np.testing.assert_allclose(ice.thick0, want[True][0], rtol=1e-15)
    np.testing.assert_array_equal(ice.thick0_ok, want[True][1])


def test_a_missing_concentration_is_no_ice(tmp_path):
    """Water without a concentration has none: between a record with 40 % and one without a
    number the ice fades like towards a 0, in a stream and in a run in pure ice; the thickness
    beside it stays unknown.  Mutant: the missing number kept -> red (no ice from the start)."""
    from kelp.numerics.side_ice import side_ice, side_step_records
    mesh, vels = _load(tmp_path, Flow.uniform(0.1, 0.0), amp=(1.0, 1.0), flat=True)
    x, y = np.arange(4) + 0.5, np.full(4, 0.5)
    lon, lat, on = x * H, y * H, np.ones(4, dtype=bool)
    full = _on_water(mesh, 0.4)
    gone, thin = np.full(mesh.n_elements, np.nan), np.full(mesh.n_elements, 2.0)
    a, b = _with_ice(vels[0], full, h=thin), _with_ice(vels[1], gone, h=gone)
    ice = IceStepArgs.make(4, "conc", 0.01, 1.0, False, thick_name="h")
    for records in (_records([v.u for v in vels], [full, gone], [0.0, 4 * DT], thick=[thin, gone]),
                    side_step_records(ice, a, b, 4 * DT, DT, 1.0)):
        got = side_ice(mesh, records, DT, 1.0, lon, lat, on)
        np.testing.assert_allclose(got.conc, 0.3, rtol=1e-14)
        assert got.conc_ok.all() and got.uv_ok.all() and not got.thick_ok.any()
        end = side_ice(mesh, records, 4 * DT, 1.0, lon, lat, on)
        assert not end.conc.any() and end.conc_ok.all() and not end.uv_ok.any()


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_the_end_of_the_step(tmp_path, time_dir):
    """What the modules see at the end of a step, a quarter of the way between two records: the
    concentration and the thickness of the cell blended in time, the speed of the ice there, the
    coastal flag of the cell and the flag of a cell without an ice velocity.  A run in pure ice
    and one with an ice stream give the same numbers.
    Mutant: the values at the start of the step -> red."""
    rng = np.random.default_rng(6)
    mesh, vels = _load(tmp_path, Flow.noise(rng, 0.4), amp=(1.0, -0.5))
    conc = [_on_water(mesh, rng.uniform(0.0, 0.03, mesh.n_elements)) for _ in vels]
    thick = [rng.uniform(0.1, 3.0, mesh.n_elements) for _ in vels]
    a, b = (_with_ice(v, c, thick=h) for v, c, h in zip(vels, conc, thick))
    lon, lat = _cloud(rng, edge=23.95)
    state, run = make_state(lon, lat, np.zeros(P)), rng.random(P) < 0.9
    ice = IceStepArgs.make(P, "conc", 0.01, 1.0, False, thick_name="thick")
    got = post_eval(state, mesh, a, b, 4 * DT, DT, time_dir, ice, run)

    cell = _cells(mesh, lon, lat)
    wet = run & (mesh.sides.cell_levels[cell] > 0)
    c = np.where(wet, (0.75 * conc[0] + 0.25 * conc[1])[cell], 0.0)
    moves = wet & (c >= 0.01)
    # a record in which the cell has no ice has no part in the speed
    iced = np.array([x[cell] >= 0.01 for x in conc]) * np.array([[0.75], [0.25]])
    share = iced / np.where(moves, iced.sum(0), 1.0)
    speeds = [interp_side_velocity_3d(lon, lat, lon, wet, mesh, f, find_nearest_nodes(mesh, lon, lat))[:2]
              for f in (a, b)]
    U, V = (share[0] * speeds[0][k] + share[1] * speeds[1][k] for k in (0, 1))
    assert set(got) == {"ice_conc", "ice_conc_ok", "ice_speed", "coastal", "ice_end_all_masked",
                        "ice_thick", "ice_thick_ok"}
    assert all(x.dtype == np.float64 for x in got.values())
    np.testing.assert_allclose(got["ice_conc"], c, rtol=0, atol=1e-16)
    np.testing.assert_array_equal(got["ice_conc_ok"], wet)
    np.testing.assert_allclose(got["ice_speed"], np.where(moves, np.hypot(U, V), 0.0), rtol=0,
                               atol=1e-14)
    np.testing.assert_array_equal(got["ice_end_all_masked"], run & ~moves)
    np.testing.assert_array_equal(got["coastal"], run & mesh._elem_is_coastal[cell])
    assert 0 < got["coastal"].sum() < run.sum() and 1000 < moves.sum() < 3000
    np.testing.assert_allclose(got["ice_thick"], np.where(
        wet, (0.75 * thick[0] + 0.25 * thick[1])[cell], 0.0), rtol=1e-14)

    order = slice(None, None, -1 if time_dir < 0 else 1)
    t0 = 86400.0
    records = _records([v.u for v in (a, b)][order], conc[order],
                       [t0, t0 + time_dir * 4 * DT][order], thick=thick[order])
    masked = (rng.random(P) < 0.5).astype(np.uint8)
    stream = stream_ice_inputs(state, mesh, records, t0 + time_dir * DT, time_dir, run, masked)
    np.testing.assert_array_equal(stream.pop("ice_all_masked"), masked)
    assert set(stream) == set(got)
    for name in got:
        np.testing.assert_allclose(stream[name], got[name], rtol=0, atol=1e-14, err_msg=name)
