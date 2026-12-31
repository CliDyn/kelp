"""Moving layers on C-grids: the 3-D step.  The three rates of a stage are divided by the stretch
``J`` its field has in the cell of the stage, the depth of the start is measured with the ``J`` of
the start of the step and that of the end with the ``J`` of its end.

Each test names in its docstring the change of the source (mutant) that turns it red."""
import dataclasses
from types import SimpleNamespace

import numpy as np

import kelp.numerics.side_velocity as sv
from kelp.core.config import ModeConfig, NumericsConfig
from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.io import VelocityField
from kelp.core.particles import ParticleStatus, make_state
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.side_velocity import BED_GAP, cell_floor, locate_cells, side_step_3d
from kelp.readers._sides import w_from_side_fluxes
from kelp.tracking import run_single_realization
from tests._moving_layers import D, DZ, K, NX, NY, ZW, _box, flow
from tests.test_moving_layers_core import _uneven
from tests.test_nemo_cgrid import _field, _ji

ORDER = {"euler": 1, "rk2": 2, "rk4": 4}
STAGES = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
HOUR = 3600.0


def _march(mesh, first, second, state, scheme, n, *, time_dir=1.0, seconds=HOUR, **kw):
    """``n`` steps from the record ``first`` to ``second``, as the loop makes them."""
    at = [first, *(first.lerp(second, i / n) for i in range(1, n)), second]
    for i in range(n):
        state = side_step_3d(state, at[i], mesh, seconds / n, time_dir, scheme, {
            "vel_next": second, "dt_to_next": seconds * (1 - i / n),
            "stretch_end": at[i + 1].stretch, **kw})
    return state


def _with(vel, **new):
    return dataclasses.replace(vel, **new)


def _gyre(mesh, e2u, e1v, speed):
    """(K, S) speeds of a steady gyre, the same at all depths of the plain box: no W."""
    j, i = np.mgrid[:NY, :NX]
    psi = np.sin(np.pi * j / (NY - 2)) * np.sin(np.pi * i / (NX - 2))
    psi[[0, NY - 2, NY - 1]] = psi[:, [0, NX - 2, NX - 1]] = 0.0
    u, v = np.zeros((2, K, NY, NX))
    u[:, 1:], v[:, :, 1:] = -np.diff(psi, axis=0) / e2u[1:], np.diff(psi, axis=1) / e1v[:, 1:]
    out = _field(mesh, u, v).u
    out *= speed / np.abs(out).max()
    assert np.abs(w_from_side_fluxes(out, mesh.sides)).max() < 1e-14
    return out


def _still(mesh, stretch):
    return VelocityField(u=np.zeros((K, mesh.sides.n_sides)), v=np.empty(0),
                         eta=np.zeros(mesh.n_nodes), w=np.zeros((K + 1, mesh.n_elements)),
                         uv_layout="side", stretch=stretch)


def _cells(mesh, state):
    e, found, _ = locate_cells(mesh, state.lon, state.lat)
    assert found.all()
    return e


# ---------------------------------------------------------------------------
# drifting particles
# ---------------------------------------------------------------------------

def test_tide_keeps_the_level():
    """Water that comes in evenly over the depth lifts every layer by its share: ``z / J`` stays.
    Mutant: ``J`` of the start of the step used at its end.  Without the stretch the particle slips
    through the layers by the tide."""
    mesh = _box()[0]
    up = flow(mesh, 0.3 / HOUR)
    down = flow(mesh, -0.5 / HOUR, start=up.second.stretch)
    z0 = np.array([0.5, 7.0, 23.0, 38.0, 49.5])
    west = int(np.flatnonzero(_ji(mesh)[:, 1] == 1)[0])
    seed = make_state(np.full(5, 0.2), np.full(5, 0.25), z0)
    for scheme in ORDER:
        s, J = seed, 1.0
        for pair, end in ((up, 1.3), (down, 0.8)):
            for part, (a, b) in enumerate(((0.0, 0.5), (0.5, 1.0))):
                half = [pair.first.lerp(pair.second, x) for x in (a, b)]
                s = _march(mesh, *half, s, scheme, 4, seconds=HOUR / 2)
                now = J + (end - J) * b
                assert abs(half[1].stretch[west] - now) < 1e-15
                np.testing.assert_allclose(s.z / now, z0, rtol=1e-12)
            J = end
        assert (s.status == ParticleStatus.ALIVE).all() and np.abs(s.lon - 0.2).max() > 0.03

        # 1.5.0: layers at rest, W with its rest at the surface
        rest = [_with(f, stretch=None, w=w_from_side_fluxes(f.u, mesh.sides)) for f in up[:2]]
        s = _march(mesh, *rest, seed, scheme, 8, stretch_end=None)
        assert (np.abs(s.z - 1.3 * z0)[1] > 0.5 * 0.3 * ZW[-1]) and s.z[1] < 0.5


def test_volume_is_kept():
    """Water that comes in through one layer: a small body of water keeps its volume
    ``J det d(x, y, s)``.  Mutant: the division by ``J`` missing for one of the three rates, or for
    all."""
    mesh, e2u, e1v, _ = _box()
    pair = flow(mesh, 0.1 / HOUR, 2, start=0.7)
    u = pair.first.u + _gyre(mesh, e2u, e1v, 0.5)
    first, second = (_with(f, u=u) for f in pair[:2])
    centre = np.array([[0.04, 0.05, s] for s in (0.5, 1.6, 2.3, 2.6, 3.5, 4.4)]
                      + [[0.35, 0.04, 1.4]])
    d = 1e-3 * np.array([D, D, 1.0])
    star = np.concatenate([centre + sign * d * np.eye(3)[c] for c in range(3) for sign in (1, -1)])

    def volume(state, J):
        x = np.stack([state.lon, state.lat, state.z / (J * DZ)], axis=1).reshape(3, 2, -1, 3)
        jac = (x[:, 0] - x[:, 1]) / (2 * d[:, None, None])
        return J * np.cos(np.deg2rad(x[0, :, :, 1].mean(axis=0))) * np.linalg.det(jac.transpose(1, 0, 2))
    seed = make_state(star[:, 0], star[:, 1], star[:, 2] * 0.7 * DZ)
    out = _march(mesh, first, second, seed, "rk4", 24)
    moved = np.stack([out.lon - seed.lon, out.lat - seed.lat, out.z / 0.8 - seed.z / 0.7], axis=1)
    assert (np.abs(moved).max(axis=0) > (0.02, 0.004, 1.0)).all()
    assert (_cells(mesh, out) == _cells(mesh, seed)).all()          # one smooth flow
    assert (np.floor(out.z / 8.0) == np.floor(star[:, 2])).all()
    np.testing.assert_allclose(volume(out, 0.8), volume(seed, 0.7), rtol=1e-6)


def test_surface_is_closed(monkeypatch):
    """Nothing flows through the moving surface: a particle on it stays on it, one below it stays
    below.  Mutant: the surface part of W not taken out (made here in the field)."""
    mesh = _box()[0]
    lon = np.tile(np.array([0.05, 0.23, 0.36, 0.45, 0.62, 0.77]), 2)
    seed = make_state(lon, np.full(12, 0.21), np.repeat([0.0, 1e-3], 6))
    seen = []
    kernel = sv.interp_side_velocity_3d
    monkeypatch.setattr(sv, "interp_side_velocity_3d", lambda lo, la, s, m, me, vel, *a, **k: (
        seen.append(np.abs(vel.w[0]).max()), kernel(lo, la, s, m, me, vel, *a, **k))[1])
    for rate in (0.2 / HOUR, -0.2 / HOUR):
        pair = flow(mesh, rate, 2, seconds=2 * HOUR)
        for scheme in ORDER:
            s = _march(mesh, *pair[:2], seed, scheme, 8, seconds=2 * HOUR)
            assert (s.status == ParticleStatus.ALIVE).all()
            assert (s.z[:6] == 0).all() and (s.z[6:] > 0).all() and (s.z[6:] < 1e-2).all()
        assert max(seen) == 0.0 and len(seen) >= 56
        open_ = (1 - ZW / ZW[-1])[:, None] * -ZW[-1] * pair.rate
        s = _march(mesh, *(_with(f, w=f.w + open_) for f in pair[:2]), seed, "rk4", 8,
                   seconds=2 * HOUR)
        west, east = (slice(0, 3), slice(3, 6))
        rises, falls = (west, east) if rate > 0 else (east, west)
        assert (s.z[:6][falls] > 1.0).all() and (s.z[6:][rises] == 0).all()
        seen.clear()


def test_forward_and_back():
    """There over two records and back: the error falls with the order of the scheme at least (the
    even terms of a one-step scheme cancel on the way back: 1, 3, 5), and so does that of the way
    there.  Mutants: ``J`` of the start of the step in every stage; ``J`` of the end in every one."""
    mesh, e2u, e1v, _ = _box()
    gyre = _gyre(mesh, e2u, e1v, 0.5)
    up = flow(mesh, 0.15 / HOUR, 2)
    down = flow(mesh, -0.25 / HOUR, 2, start=up.second.stretch)
    legs = [[_with(f, u=f.u + gyre) for f in pair[:2]] for pair in (up, down)]
    seed = make_state(np.array([0.02, 0.03]), np.array([0.05, 0.06]), np.array([23.0, 26.0]))

    def there(scheme, n):
        s = seed
        for leg in legs:
            s = _march(mesh, *leg, s, scheme, n)
        return s

    def back(s, scheme, n):
        for leg in legs[::-1]:
            s = _march(mesh, *leg[::-1], s, scheme, n, time_dir=-1.0)
        return s

    def off(a, b):
        return max(np.abs(a.lon - b.lon).max() / D, np.abs(a.lat - b.lat).max() / D,
                   np.abs(a.z - b.z).max() / DZ)
    exact = there("rk4", 96)
    assert off(exact, seed) > 0.1
    for scheme, returned in (("euler", 1), ("rk2", 3), ("rk4", 5)):
        ends = [there(scheme, n) for n in (8, 16)]
        ways = [off(e, exact) for e in ends]
        turns = [off(back(e, scheme, n), seed) for e, n in zip(ends, (8, 16))]
        assert abs(np.log2(ways[0] / ways[1]) - ORDER[scheme]) < 0.2, (scheme, ways)
        assert np.log2(turns[0] / turns[1]) > returned - 0.2, (scheme, turns)
        assert (_cells(mesh, ends[1]) == _cells(mesh, seed)).all()


def test_still_water_over_a_moving_floor():
    """Without any flow the particle keeps its level, not its metres; where ``J`` does not change
    either, it keeps the bits of its depth.  Mutant: the rule of layers at rest, that an unchanged
    level keeps ``z``."""
    mesh = _box(*_uneven())[0]
    n, rng = mesh.sides.n_wet, np.random.default_rng(1)
    J0, J1 = np.ones((2, mesh.n_elements))
    J0[:n], J1[:n] = rng.uniform(0.5, 1.4, (2, n))
    J1[:n:5] = J0[:n:5]
    e = np.repeat(np.arange(n), 4)
    ji = _ji(mesh)[e]
    floor = cell_floor(mesh, e, np.ones(e.size, bool), stretch=J0)
    z = np.tile([0.013, 0.31, 0.9, 1.1], n) * floor               # the last lies below the floor
    seed = make_state((ji[:, 1] - 0.4) * D, (ji[:, 0] - 0.7) * D, z)
    seed.status[1::8] = ParticleStatus.BEACHED
    for scheme in ORDER:
        out = _march(mesh, _still(mesh, J0), _still(mesh, J1), seed, scheme, 1)
        moves = seed.status == ParticleStatus.ALIVE
        np.testing.assert_allclose(out.z[moves], (z * J1[e] / J0[e])[moves], rtol=1e-14)
        kept = ~moves | (e % 5 == 0)
        np.testing.assert_array_equal(out.z[kept], z[kept])
        np.testing.assert_allclose(out.lon, seed.lon, rtol=0, atol=1e-13)
        under = cell_floor(mesh, e, np.ones(e.size, bool), stretch=J1)
        assert (out.z[3::4] > under[3::4]).all() and (np.abs(out.z - z)[moves & (e % 5 > 0)] > 0).all()
    # a dry cell has no layers: nothing changes there
    land = make_state(np.array([8.5 * D]), np.array([0.5 * D]), np.array([12.3]))
    assert _march(mesh, _still(mesh, J0), _still(mesh, J1), land, "rk2", 1).z[0] == 12.3


def test_the_cell_of_a_stage():
    """A stage takes ``J`` of the cell it lies in, from the field of its own time; with the edge
    walk the same bits.  Mutants: ``J`` of the start cell; ``J`` of the start of the step."""
    mesh = _box()[0]
    u = np.zeros((K, NY, NX))
    u[:, 1:-1, 1:-2] = 0.1
    side = _field(mesh, u, np.zeros_like(u)).u
    col = _ji(mesh)[:, 1]
    J0, J1 = np.where(col <= 4, 1.0, 0.5), np.where(col <= 4, 1.2, 0.8)
    first, second = (_with(_still(mesh, J), u=side) for J in (J0, J1))
    dt = 1000.0
    lon0 = 0.4 - 30.0 / METERS_PER_DEG_LAT                          # 30 m before the next cell
    s = side_step_3d(make_state([lon0], [0.25], [12.0]), first, mesh, dt, 1.0, "rk2", {
        "vel_next": second, "dt_to_next": 2 * dt, "stretch_end": 0.5 * (J0 + J1)})
    # the middle of the step: 50 m on, in the cell with J = 0.5 + 0.25 * 0.3
    np.testing.assert_allclose((s.lon[0] - lon0) * METERS_PER_DEG_LAT, 0.1 / 0.575 * dt, rtol=1e-4)
    np.testing.assert_allclose(s.z, 12.0 * 0.65, rtol=1e-14)
    np.testing.assert_allclose(s.u, 0.1, rtol=1e-4)

    rng = np.random.default_rng(2)
    J0, J1 = np.ones((2, mesh.n_elements))
    n = mesh.sides.n_wet
    J0[:n], J1[:n] = rng.uniform(0.5, 1.4, (2, n))
    speeds = rng.normal(0, 2.0, first.u.shape) * ~mesh.sides.closed_sides
    w = np.zeros((K + 1, mesh.n_elements))
    w[1:-1, :n] = rng.normal(0, 1e-3, (K - 1, n))
    first, second = (_with(_still(mesh, J), u=speeds, w=w) for J in (J0, J1))
    seed = make_state(rng.uniform(0.1, 0.7, 300), rng.uniform(0.05, 0.35, 300), rng.uniform(1, 24, 300))
    for scheme in ORDER:
        a = _march(mesh, first, second, seed, scheme, 3)
        b = _march(mesh, first, second, seed.replace(elem=_cells(mesh, seed)), scheme, 3)
        for name in ("lon", "lat", "z", "u", "v", "w", "status"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        assert np.count_nonzero(_cells(mesh, a) != _cells(mesh, seed)) > 50


def test_a_hooked_speed_is_not_divided():
    """What a velocity term adds is a speed in m/s, and the depth it is asked for is that below the
    surface of the stage.  Mutants: the terms added before the division; the depth of the stage
    measured at rest, or with the ``J`` of the start."""
    mesh = _box()[0]
    u = np.zeros((K, NY, NX))
    u[:, 1:-1, 1:-2] = 0.1
    side = _field(mesh, u, np.zeros_like(u)).u
    J0 = np.full(mesh.n_elements, 0.5)
    lon, dt = np.array([0.45, 0.75]), 900.0
    seed = make_state(lon, [0.25, 0.25], [12.0, 12.0])
    for end in (0.5, 0.7):
        first, second = (_with(_still(mesh, J), u=side) for J in (J0, np.full_like(J0, end)))
        for scheme, c in STAGES.items():
            asked = []

            def push(n, lon, lat, z, U, V, ok, mask):
                asked.append(z[0])
                return U + np.array([0.1, 1e3]), V, ok
            s = _march(mesh, first, second, seed, scheme, 1, seconds=dt, stage_hook=push)
            np.testing.assert_allclose(asked, [24.0 * (0.5 + x * (end - 0.5)) for x in c], rtol=1e-14)
            if end == 0.5:
                np.testing.assert_allclose((s.lon[0] - lon[0]) * METERS_PER_DEG_LAT, 0.3 * dt, rtol=1e-4)
                assert asked == [12.0] * len(c) and s.z[0] == 12.0
            np.testing.assert_allclose(s.u[0], 0.3, rtol=1e-4)
            np.testing.assert_allclose(s.z[0], 24.0 * end, rtol=1e-14)
            # the second is pushed out of the mesh: it stays where it was, in metres too
            assert s.status.tolist() == [ParticleStatus.ALIVE, ParticleStatus.OUTSIDE]
            assert (s.lon[1], s.z[1]) == (lon[1], 12.0)


def test_a_push_ends_on_the_bed_of_the_end():
    """A step with terms puts a particle below the floor of its cell on the bed that cell has at the
    end of the step.  Mutant: that bed at rest, or with the ``J`` of the start.  The one that comes to
    the closed side of that cell from deeper water stays there, on its level."""
    mesh = _box(*_uneven())[0]                 # T(2, 3): 3 levels, the lowest 4 m thick: 24 m
    J0, J1 = np.full(mesh.n_elements, 1.1), np.full(mesh.n_elements, 0.9)
    seed = make_state([0.21, 0.19], [0.15, 0.15], [40.0, 40.0])
    s = _march(mesh, _still(mesh, J0), _still(mesh, J1), seed, "rk2", 1,
               stage_hook=lambda n, lon, lat, z, U, V, ok, mask: (U + 0.5, V, ok))
    assert s.lon[0] > 0.22 and s.z[0] == 0.9 * 24.0 - BED_GAP
    assert s.lon[1] == 0.19
    np.testing.assert_allclose(s.z[1], 40.0 / 1.1 * 0.9, rtol=1e-12)


def test_the_written_w():
    """``w`` of the state is the flow through the moving layers in m/s, whatever ``J``.  Mutant:
    ``ds/dt`` times the thickness at rest."""
    mesh = _box()[0]
    pair = flow(mesh, 1e-4, 2, start=0.6)
    e = int(np.flatnonzero((_ji(mesh) == (2, 3)).all(axis=1))[0])
    s = side_step_3d(make_state([0.25], [0.15], [0.6 * 13.0]), pair.first, mesh, 1.0, 1.0, "euler", {})
    want = 0.7 * pair.first.w[1, e] + 0.3 * pair.first.w[2, e]
    assert abs(want) > 1e-3
    np.testing.assert_allclose(s.w, want, rtol=1e-4)
    # without an end the step ends with the layers of its start
    np.testing.assert_allclose(s.z, 0.6 * 13.0 + want, rtol=1e-4)


# ---------------------------------------------------------------------------
# kicks
# ---------------------------------------------------------------------------

def test_kicks_in_the_column_of_the_end():
    """Both kicks work in the columns as they are at the end of the step.  Mutants: the bed at rest
    or of the start for the column of the particle, or for the end of the horizontal kick."""
    mesh = _box()[0]
    n, rng = mesh.sides.n_wet, np.random.default_rng(3)
    J1 = np.ones(mesh.n_elements)
    J1[:n] = np.where(np.arange(n) % 2, 0.6, 1.3)
    J0 = np.ones(mesh.n_elements)
    P = 3000
    seed = make_state(rng.uniform(0.05, 0.75, P), rng.uniform(0.05, 0.35, P), rng.uniform(0, 49.9, P))
    where = _cells(mesh, seed)
    for kh, az in ((50.0, 0.0), (0.0, 0.005), (50.0, 0.005)):
        kick = DiffusionStepArgs("uniform", kh, kh, 1, 0, 0, az_enabled=az > 0, az_const=az)
        out = _march(mesh, _still(mesh, J0), _still(mesh, J1), seed, "rk4", 1, diffusion=kick)
        cell = _cells(mesh, out)
        assert (out.status == ParticleStatus.ALIVE).all()
        assert (out.z >= 0).all() and (out.z <= J1[cell] * ZW[-1] - BED_GAP).all()
        assert (out.z > ZW[-1]).any()                               # the deep columns are filled
        if kh:
            assert np.count_nonzero(cell != where) > 100
            stayed = np.isclose(out.lon, seed.lon, rtol=0, atol=1e-10)
            assert (stayed & (J1[where] == 1.3)).any()              # a kick below a floor: not done
        else:
            # metres, not levels: the spread of one kick far from the ends of the column
            mid = (np.abs(seed.z - 25) < 5) & (J1[where] == 1.3)
            spread = np.std(out.z[mid] - 1.3 * seed.z[mid])
            assert mid.sum() > 200 and abs(spread / np.sqrt(2 * az * HOUR) - 1) < 0.15


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------

def _tide(mesh, west):
    """Records of an even tide: ``J`` of the west at each, one speed on all levels of a side."""
    unit = flow(mesh, 1e-5)
    west = np.asarray(west, float)
    rates = np.gradient(west) / HOUR
    return [_with(unit.first, u=unit.first.u * (r / 1e-5), w=0.0 * unit.first.w,
                  stretch=1.0 + (J - 1.0) * unit.rate / 1e-5) for J, r in zip(west, rates)]


def _run(monkeypatch, mesh, records, state, *, dt, steps, direction=1, start=0, **kw):
    """A run over ``records``, one an hour.  Every step: ``J`` at its start and at its end, and
    the state after it."""
    seen, step = [], sv.side_step_3d

    def spy(state, vel, mesh, dt, time_dir, scheme, kwargs):
        out = step(state, vel, mesh, dt, time_dir, scheme, kwargs)
        seen.append(SimpleNamespace(start=vel.stretch, end=kwargs.get("stretch_end"), state=out))
        return out
    monkeypatch.setattr(sv, "side_step_3d", spy)
    reader = SimpleNamespace(read_velocities=lambda ds, i, *a, **k: records[i])
    kw = {"temporal_interp": True, "file_times": HOUR * np.arange(len(records)), **kw}
    run_single_realization(
        mesh, None, reader, state, ModeConfig(Fdrift2D=False, Fdrift3D=True, time_dir=direction),
        NumericsConfig(dt=dt, integrator=kw.pop("integrator", "rk4"), uv_interp="side"),
        start_time_idx=start, n_steps=steps, n_time_total=len(records), **kw)
    monkeypatch.setattr(sv, "side_step_3d", step)
    assert len(seen) == steps
    return seen


TIDE = [1.0, 1.2, 1.1, 0.8, 0.95]


def test_the_end_of_a_step_is_the_next_start(monkeypatch):
    """One array at the end of a step and at the start of the next, on a record, between two and
    at a seam, forward and backward, and where a run is cut.  Mutants: the end from the record
    ahead, from a blend of its own, or from the start of the step."""
    mesh = _box()[0]
    records = _tide(mesh, TIDE)
    seed = make_state([0.2, 0.1], [0.25, 0.15], [7.0, 33.0])
    for direction, start, dt, steps, kw in (
            (1, 0, 700.0, 20, {"integrator": "euler"}),              # steps across records
            (1, 0, 900.0, 16, {}), (-1, 4, 900.0, 16, {}),
            (1, 3, 1200.0, 12, {"on_exhausted": "cycle"}),
            (-1, 1, 1200.0, 12, {"on_exhausted": "cycle"})):
        seen = _run(monkeypatch, mesh, records, seed, dt=dt, steps=steps, direction=direction,
                    start=start, **kw)
        for a, b in zip(seen, seen[1:]):
            np.testing.assert_array_equal(a.end, b.start)
            assert not np.array_equal(a.start, a.end)
        hours = (start + direction * np.arange(1, steps + 1) * dt / HOUR) % 5
        at = np.interp(hours, np.arange(6), [*TIDE, TIDE[0]])
        one = int(np.flatnonzero(_ji(mesh)[:, 1] == 1)[0])
        np.testing.assert_allclose([s.end[one] for s in seen], at, rtol=1e-12)
        for s, J in zip(seen, at):
            np.testing.assert_allclose(s.state.z, np.array([7.0, 33.0]) * J / TIDE[start], rtol=1e-12)
    # cut between two records and gone on from there
    whole = _run(monkeypatch, mesh, records, seed, dt=HOUR / 17, steps=24)
    first = _run(monkeypatch, mesh, records, seed, dt=HOUR / 17, steps=7)
    t = 0.0
    for _ in range(7):
        t += HOUR / 17
    rest = _run(monkeypatch, mesh, records, first[-1].state, dt=HOUR / 17, steps=17, sim_time_start=t,
                start_step_i=7)
    np.testing.assert_array_equal(first[-1].end, rest[0].start)
    for name in ("lon", "lat", "z"):
        np.testing.assert_array_equal(getattr(rest[-1].state, name), getattr(whole[-1].state, name))


def test_discrete_and_last_step(monkeypatch):
    """Without time interpolation a step ends with the ``J`` of the next record, over the seam of a
    cycle with that of the first; where no record is left, with the ``J`` it began with.  Mutants:
    the index not wrapped; the last step without an end."""
    mesh = _box()[0]
    records = _tide(mesh, TIDE)
    seed = make_state([0.2], [0.25], [7.0])
    for direction, start, exhausted, ends in (
            (1, 2, "stop", (3, 4, 4)), (-1, 1, "stop", (0, 0)),
            (1, 3, "cycle", (4, 0, 1)), (-1, 1, "cycle", (0, 4, 3))):
        seen = _run(monkeypatch, mesh, records, seed, dt=HOUR, steps=len(ends), direction=direction,
                    start=start, temporal_interp=False, on_exhausted=exhausted)
        for s, k in zip(seen, ends):
            np.testing.assert_array_equal(s.end, records[k].stretch)
            np.testing.assert_allclose(s.state.z, 7.0 * TIDE[k] / TIDE[start], rtol=1e-12)
    # with time interpolation: a last step past the records
    seen = _run(monkeypatch, mesh, records, seed, dt=1000.0, steps=15, integrator="euler")
    np.testing.assert_array_equal(seen[-1].end, seen[-1].start)
    assert not np.array_equal(seen[-2].end, seen[-2].start)
    # layers at rest: the step is not told of any stretch
    rest = [_with(r, stretch=None) for r in records]
    seen = _run(monkeypatch, mesh, rest, seed, dt=900.0, steps=3)
    assert all(s.start is None and s.end is None for s in seen)
