"""Particles below the base of an ice shelf, step by step: the face of the ice is a wall, under the
ice a step of one layer or less is followed, a rising particle rests on the base, seeds in the ice
are put on it (``kelp.engine.ceiling`` and its place in the step loop).  The way along the wall and
the wall of a random walk are in ``test_ceiling_wall.py``.

A current of 0.1 m/s moves a particle 180 m in a step of 1800 s, 0.0032 degrees; the elements are
0.1 degree wide.  60.2 N is a grid line of the mesh, so the seeds lie beside it.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.core.particles import make_state
from kelp.readers import _apply_max_levels, get_reader
from tests import _cavity_case as cavity
from tests import _shelf_case as case
from tests._cavity_case import FRONT, RAMP, STEP1

LAT = 60.23
FACE = [5.0, 15.0, 40.0]            # more than the 50 m of the first wet layer above 100 m
DEEP = [120.0, 250.0]
RISE = {"buoyancy": {"w_sink": {"source": "constant", "value": -1e-3},
                     "surface_outcome": "to_surfaced", "bed_outcome": "clamp_alive"}}


def _run(c, folder, seeds, n_steps, *args, **sections):
    """``(records, printed text)`` of a run in steps of 1800 s with a record after each."""
    cfg = case.config(c.shelf, folder, seeds, dt=1800.0, n_steps=n_steps, **sections)
    ran = case.kelp("run", cfg, *args)
    assert ran.code == 0, ran.err
    with xr.open_dataset(folder / "tracks.nc", decode_times=False) as ds:
        got = {k: ds[k].values for k in ds.variables}
    return SimpleNamespace(**{k: got[k] for k in ("lon", "lat", "z", "status", "release_z",
                                                  "release_lon")}), ran.out


def _below(t, c):
    """No record lies above the base of the ice in its element."""
    seen = np.isfinite(t.z)
    assert seen.any()
    top = c.top_at(t.lon[seen], t.lat[seen])
    assert (t.z[seen] >= top - 1e-9).all(), (t.z[seen] - top).min()


def _ice_line(text):
    found = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("ice shelf:")]
    assert len(found) <= 1
    return found[0] if found else None


def _seeds(lon, depths):
    return [[lon, LAT, z] for z in depths]


# ---------------------------------------------------------------------------
# the rule on one state
# ---------------------------------------------------------------------------

def _mesh(c, max_levels=None):
    mesh = get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(c.shelf.mesh)))
    _apply_max_levels(mesh, SimpleNamespace(Fdrift3D=True, max_levels=max_levels))
    return mesh


def _step(mesh, start, end, *, status=S.ALIVE, reason=R.NONE, walk=False):
    """``(before, after)`` of particles that a step led from ``start`` to ``end`` (rows lon, lat,
    z).  As in the step of release, ``before`` knows no nearest node."""
    start, end = np.atleast_2d(start), np.atleast_2d(end)
    n = len(start)
    before = make_state(*start.T).replace(status=np.full(n, status, np.int32),
                                          failure_reason=np.full(n, reason, np.int8))
    near = find_nearest_nodes(mesh, end[:, 0], end[:, 1])
    after = before.replace(lon=end[:, 0].copy(), lat=end[:, 1].copy(), z=end[:, 2].copy(),
                           nearest_node=near)
    if walk:
        at = [find_containing_elements(mesh, p[:, 0], p[:, 1],
                                       find_nearest_nodes(mesh, p[:, 0], p[:, 1]))[0]
              for p in (start, end)]
        before, after = before.replace(elem=at[0]), after.replace(elem=at[1])
    return before, after


def _bed(mesh, after):
    """The rule of the bed of a run, after a step function that ended in ``after``."""
    from kelp.engine.bed import bed_rule_of
    bed = bed_rule_of(mesh, SimpleNamespace(Fdrift3D=True), after.n_particles)
    if after.elem is not None:
        bed.end_elem[:] = after.elem
    return bed


def _rule(mesh, *args, **kw):
    from kelp.engine.ceiling import keep_below
    from kelp.numerics.ceiling import ceiling_of
    before, after = _step(mesh, *args, **kw)
    kept = {k: getattr(after, k).copy() for k in ("lon", "lat", "z", "status", "nearest_node")}
    out = keep_below(before, after, mesh, ceiling_of(mesh), _bed(mesh, after))
    for k, a in kept.items():
        np.testing.assert_array_equal(getattr(after, k), a)     # the state given is not written to
    state, tops, what = out
    assert tops.dtype == np.float64 and what.dtype == np.int8
    assert tops.shape == what.shape == state.lon.shape
    return before, after, state, tops, what


@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
def test_held_particle_is_back_where_the_step_began(tmp_path, walk):
    """Its way goes straight at the wall.  With the element and the nearest node of that place,
    although the state before the step knew no node, and at the depth of the end of the step.

    Mutants: the element of the end kept; the nearest node of the state before taken (-1)."""
    from kelp.engine.ceiling import WALL
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    start = [[0.999, LAT, 5.0], [0.95, LAT, 5.0]]
    before, _after, state, tops, what = _rule(
        mesh, start, [[1.002, LAT, 6.0], [1.05, LAT, 7.0]], walk=walk)
    np.testing.assert_array_equal(what, WALL)
    np.testing.assert_array_equal(np.c_[state.lon, state.lat, state.z],
                                  [[0.999, LAT, 6.0], [0.95, LAT, 7.0]])
    np.testing.assert_array_equal(tops, 0.0)
    np.testing.assert_array_equal(state.nearest_node,
                                  find_nearest_nodes(mesh, before.lon, before.lat))
    if walk:
        np.testing.assert_array_equal(state.elem, before.elem)
        assert state.elem.dtype == np.int32


def test_held_particle_stays_in_the_column_of_its_start(tmp_path):
    """From an element whose base lies at 5 m to one with 100 m: the depth of the end of the step,
    3 m, lies in the ice of the start too, so the particle stands on the base there.  Over an
    element with its bed at 20 m, 30 m becomes 20 m, however deep the nearest node; where the bed
    lies above the base, the base holds.

    Mutants: the top of the start left out (3 m); ``tops`` of the end kept (100 m); the bed left
    out or that of the nearest node (30 m); the bed after the top (4 m)."""
    from kelp.engine.ceiling import WALL
    mesh = _mesh(cavity.build(tmp_path, lambda x: np.where(x > 1.0, 100.0, 5.0)))
    _b, _a, state, tops, what = _rule(mesh, [0.999, LAT, 5.0], [1.002, LAT, 3.0])
    assert (what[0], state.z[0], tops[0], state.lon[0]) == (WALL, 5.0, 5.0, 0.999)
    for bed, end, z in ((20.0, 30.0, 20.0), (4.0, 3.0, 5.0)):
        mesh.metadata["elem_bed"] = np.full(mesh.n_elements, bed)
        got = _rule(mesh, [0.999, LAT, 5.0], [1.002, LAT, end])[2].z[0]
        assert got == (np.nextafter(z, 0.0) if z == bed else z)


def test_vertical_only_is_no_wall(tmp_path):
    """80 m above the top, more than the first wet layer of 50 m, in the element where the step
    began: the particle is put on the base and keeps its way.  The other one stays as it is.

    Mutant: the element before the step not looked at."""
    from kelp.engine.ceiling import BASE
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    _b, after, state, tops, what = _rule(mesh, [[1.75, LAT, 130.0], [1.75, LAT, 130.0]],
                                         [[1.752, LAT, 20.0], [1.752, LAT, 100.0]])
    np.testing.assert_array_equal(what, [BASE, 0])
    np.testing.assert_array_equal(state.z, [100.0, 100.0])
    np.testing.assert_array_equal(state.lon, after.lon)
    np.testing.assert_array_equal(tops, 100.0)


def test_tops_of_every_status(tmp_path):
    """The top is given to the particles in the water, also at rest, and to no other; one at rest
    is not moved.

    Mutant: the mobile particles only."""
    from kelp.engine.ceiling import keep_below
    from kelp.numerics.ceiling import ceiling_of
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    n = len(S)
    end = np.tile([1.75, LAT, 60.0], (n, 1))
    before, after = _step(mesh, end, end)          # all in one element
    status = np.array([int(s) for s in S], np.int32)
    before, after = before.replace(status=status), after.replace(status=status)
    state, tops, what = keep_below(before, after, mesh, ceiling_of(mesh), _bed(mesh, after))
    has = np.isin(status, [S.ALIVE, S.SURFACED, S.SETTLED, S.BEACHED])
    np.testing.assert_array_equal(tops, np.where(has, 100.0, 0.0))
    np.testing.assert_array_equal(what != 0, np.isin(status, [S.ALIVE, S.SURFACED]))
    np.testing.assert_array_equal(state.z, np.where(status == S.ALIVE, 100.0, 60.0))


def test_an_iceberg_is_not_touched(tmp_path):
    """``hold_at_coast`` has done it; the same step holds any other floating particle.

    Mutant: the reason not asked."""
    from kelp.engine.ceiling import WALL
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    way = [0.999, LAT, 0.0], [1.002, LAT, 0.0]
    _b, after, state, _tops, what = _rule(mesh, *way, status=S.SURFACED, reason=R.ICEBERG)
    assert what[0] == 0 and state.lon[0] == 1.002
    _b, after, state, _tops, what = _rule(mesh, *way, status=S.SURFACED, reason=R.SURFACE_HIT)
    assert what[0] == WALL and state.lon[0] == 0.999 and state.status[0] == S.SURFACED


def test_nothing_to_do_gives_the_same_state(tmp_path):
    """Mutant: the arrays copied in every step."""
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    _b, after, state, tops, what = _rule(mesh, [[0.5, LAT, 5.0], [1.75, LAT, 130.0]],
                                         [[0.502, LAT, 5.0], [1.752, LAT, 130.0]])
    assert state is after and not what.any()
    np.testing.assert_array_equal(tops, [0.0, 100.0])


def test_under_ice(tmp_path):
    """At the start of a step, where a particle released in it knows no nearest node.

    Mutant: the node -1 used."""
    from kelp.engine.ceiling import under_ice
    from kelp.numerics.ceiling import ceiling_of
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    state = make_state([0.5, 1.75, 1.75, 0.999], [LAT] * 4, [5.0, 120.0, 120.0, 5.0])
    state = state.replace(status=np.array([1, 1, S.NOT_RELEASED, 1], np.int32))
    near = find_nearest_nodes(mesh, state.lon, state.lat)
    for nodes in (state.nearest_node, near, np.where([1, 0, 0, 1], near, -1)):
        under = under_ice(state.replace(nearest_node=nodes), mesh, ceiling_of(mesh))
        assert under.dtype == bool
        np.testing.assert_array_equal(under, [False, True, False, False])


# ---------------------------------------------------------------------------
# the face of the ice, the base
# ---------------------------------------------------------------------------

def _at_the_face(t, c):
    """The run of FACE and DEEP seeds at 0.9 E: the first three stopped, the others passed."""
    _below(t, c)
    assert (t.status == S.ALIVE).all()
    assert (np.abs(t.z - np.array(FACE + DEEP)[:, None]) < 1e-9).all()
    n = len(FACE)
    assert (c.top_at(t.lon[:n], t.lat[:n]) == 0.0).all()
    assert (t.lon[:n, -1] > 0.99).all() and (t.lon[:n] <= 1.0).all()
    assert (t.lon[n:, -1] > 1.15).all()


@pytest.mark.parametrize("integrator", ["rk2", "rk4", "euler"])
def test_the_face_of_the_ice_is_a_wall(tmp_path, integrator):
    """The ice begins at 1 E with 100 m at once.  Water at 5, 15 and 40 m stops before it and stays
    at its depth, water at 120 and 250 m goes on below.  The end line counts particles and steps.

    Old source: the first three go into the ice.  Mutants: put on the base; the steps counted once
    per particle."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    t, text = _run(c, tmp_path / "r", _seeds(0.9, FACE + DEEP), 100,
                   numerics={"integrator": integrator})
    _at_the_face(t, c)
    held = int((np.diff(t.lon[:3], axis=1) == 0.0).sum())
    assert held > 3
    assert _ice_line(text) == f"ice shelf: 3 particles stopped at its face ({held} steps)"


def test_the_front_is_a_wall_for_the_last_layer_too(tmp_path):
    """60 and 99 m are 40 and 1 m above the base, less than the first wet layer of 50 m; the first
    layer of a base at 5 m is one layer high.  None goes under.

    Old source: all are put on the base behind the front.  Mutant: the element before the step not
    asked for ice."""
    for draft, depths in ((FRONT, [60.0, 99.0]), (STEP1, [0.0, 2.0])):
        c = cavity.build(tmp_path / draft.__name__, draft, u=0.1)
        t, text = _run(c, tmp_path / draft.__name__ / "r", _seeds(0.9, depths), 100)
        _below(t, c)
        assert (t.lon[:, -1] > 0.99).all() and (t.lon <= 1.0).all()
        assert (t.status == S.ALIVE).all()
        np.testing.assert_allclose(t.z, np.repeat([depths], t.z.shape[1], axis=0).T, atol=1e-9)
        assert _ice_line(text).startswith("ice shelf: 2 particles stopped at its face (")


def test_a_base_that_falls_step_by_step(tmp_path):
    """Under the ice its steps are one layer high: the particles near it are led down, the one
    at 250 m passes.

    Old source: records in the ice.  Mutant: every step of the base a wall."""
    c = cavity.build(tmp_path, RAMP, u=0.1)
    t, text = _run(c, tmp_path / "r", _seeds(1.07, [45.0, 150.0, 250.0]), 200)
    _below(t, c)
    assert (t.lon[:, -1] > 1.5).all() and (t.status == S.ALIVE).all()
    np.testing.assert_array_equal(t.z[:, -1], [200.0, 200.0, 250.0])
    assert (np.abs(t.z[2] - 250.0) < 1e-9).all()
    assert _ice_line(text).startswith("ice shelf: 2 particles came onto its base (")


def test_upwelling_stops_on_the_base(tmp_path):
    """Under the sloping base one corner of an element has water above the base of the element,
    so ``w`` is not 0 there.  Old source: records in the ice at 1.33 E."""
    c = cavity.build(tmp_path, RAMP, w=1e-3)
    t, _text = _run(c, tmp_path / "r", [[1.7, LAT, 350.0], [1.33, LAT, 300.0]], 300)
    _below(t, c)
    assert (np.diff(t.z, axis=1) <= 0).all()
    assert t.z[0, -1] < 210.0 and t.z[1, -1] == c.top_at(1.33, LAT)


def test_particle_beside_a_step_euler_and_rk2(tmp_path):
    """On the base just behind the face, carried along it and out.  In the first row of elements
    the corners in the open sea have a ``w`` at 100 m, so the inner stage of rk2 lies above the
    base: it reads water there, and under the ice the two schemes agree to 1 m.

    Mutant: the layers above the base not filled (task 1)."""
    c = cavity.build(tmp_path, FRONT, u=-0.05, v=0.05, w=1e-3, above=0.0)
    seeds = [[x, 60.13, 100.0] for x in (1.05, 1.1, 1.2, 1.3)]
    got = {}
    for name in ("euler", "rk2"):
        got[name], _text = _run(c, tmp_path / name, seeds, 100, numerics={"integrator": name})
        _below(got[name], c)
    a, b = got["euler"], got["rk2"]
    under = (a.lon > 1.0) & (b.lon > 1.0)
    assert under[:, 0].all() and not under[0, -1]
    east = (a.lon - b.lon) * 111120.0 * np.cos(np.radians(LAT))
    north = (a.lat - b.lat) * 111120.0
    assert (np.hypot(east, north)[under] < 1.0).all()


def test_backward_run(tmp_path):
    """As forward, with the current turned round.

    Mutant: the time direction asked in the rule."""
    c = cavity.build(tmp_path, FRONT, u=-0.1)
    t, _text = _run(c, tmp_path / "r", _seeds(0.9, FACE + DEEP), 100, mode={"time_dir": -1.0},
                    time={"start_time_idx": 7})
    _at_the_face(t, c)


@pytest.mark.parametrize("draft", [STEP1, FRONT], ids=["one layer", "several"])
def test_floating_particles_stop_at_the_ice(tmp_path, draft):
    """A particle that has come up in the open sea floats: it never goes under the ice, not even
    under a base one layer deep.

    Mutant: put on the base."""
    c = cavity.build(tmp_path, draft, u=0.1)
    t, text = _run(c, tmp_path / "r", _seeds(0.9, [3.0]), 100, modules=RISE)
    _below(t, c)
    assert t.status[0, -1] == S.SURFACED and t.z[0, -1] == 0.0
    assert 0.99 < t.lon[0, -1] <= 1.0
    assert _ice_line(text).startswith("ice shelf: 1 particles stopped at its face (")


@pytest.mark.parametrize("diffusion", [{}, {"enabled": True, "scheme": "uniform", "kh_zonal": 50.0,
                                             "kh_meridional": 50.0, "seed": 3}],
                         ids=["current", "kick"])
def test_walk_and_local_agree(tmp_path, diffusion):
    """The two searches give the same tracks bit for bit, with the horizontal kick too, which finds
    its element by itself.

    Mutant: with ``walk`` the element at the start of the step taken for that of its end."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    got = {}
    for name in ("walk", "local"):
        numerics = {"elem_search": name, **({"diffusion": diffusion} if diffusion else {})}
        got[name], text = _run(c, tmp_path / name, _seeds(0.95, FACE + DEEP), 100,
                               numerics=numerics)
        _below(got[name], c)
        assert "3 particles stopped at its face" in _ice_line(text)
    for k in ("lon", "lat", "z", "status"):
        np.testing.assert_array_equal(getattr(got["walk"], k), getattr(got["local"], k))


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------

def test_seed_in_the_ice(tmp_path):
    """It is on the base from its first record on, ``release_z`` keeps the depth of the seed file.
    The seed in the water below and the one in the open sea are not counted.

    Old source: 50 m.  Mutant: the release depth taken after."""
    c = cavity.build(tmp_path, RAMP)
    t, text = _run(c, tmp_path / "r", [[1.75, LAT, 50.0], [1.75, LAT, 250.0], [0.5, LAT, 50.0]], 5)
    np.testing.assert_array_equal(t.z, np.broadcast_to([[200.0], [250.0], [50.0]], t.z.shape))
    np.testing.assert_array_equal(t.release_z, [50.0, 250.0, 50.0])
    assert _ice_line(text) == "ice shelf: 1 seeds inside the ice were put on its base"


def test_seeds_released_later(tmp_path):
    """One at the start, one after five steps: both on the base from their first record on.

    Mutant: the start pass only."""
    c = cavity.build(tmp_path, RAMP)
    t, text = _run(c, tmp_path / "r", [[1.75, LAT, 50.0, 0.0], [1.75, LAT, 60.0, 9000.0]], 10)
    np.testing.assert_array_equal(t.z[0], 200.0)
    assert np.isnan(t.z[1, :5]).all()
    np.testing.assert_array_equal(t.z[1, 5:], 200.0)
    np.testing.assert_array_equal(t.release_z, [50.0, 60.0])
    assert _ice_line(text) == "ice shelf: 2 seeds inside the ice were put on its base"


def test_first_step_from_a_released_seed(tmp_path):
    """100 m before the face, released after five steps: held in its first step already.

    Old source: in the ice after one step."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    lon = 1.0 - 100.0 / (111120.0 * np.cos(np.radians(LAT)))
    t, text = _run(c, tmp_path / "r", [[lon, LAT, 5.0, 9000.0]], 10)
    np.testing.assert_allclose(t.lon[0, 5:], lon, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(t.z[0, 5:], 5.0)
    assert _ice_line(text) == "ice shelf: 1 particles stopped at its face (5 steps)"


def test_seed_where_no_wet_layer_is_kept(tmp_path):
    """``mode.max_levels: 5`` cuts the levels at 40 m, above the base at 100 m: a seed there has no
    water and is OUTSIDE at its release; the one in the open sea goes to the face.

    Mutant: put on the base like the others, where it stands ALIVE."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    t, text = _run(c, tmp_path / "r", [[1.75, LAT, 20.0], [1.75, LAT, 150.0], [0.99, LAT, 20.0]],
                   20, mode={"max_levels": 5, "track_failure_reason": True})
    np.testing.assert_array_equal(t.status[:, -1], [S.OUTSIDE, S.OUTSIDE, S.ALIVE])
    assert "outside (out_of_bounds) 2" in case.line(text, "Particles at end:")
    assert t.z[2, -1] == 20.0 and t.lon[2, -1] <= 1.0
    assert "seeds" not in _ice_line(text)


def test_a_resumed_run_counts_its_own_part(tmp_path):
    """The seeds are put on the base in the first part only; the second says that its counts are
    those of the call.  The seed 552 m before the face makes three steps of 180 m; the first part
    ends after 11 steps.

    Mutant: the second part speaks like a whole run."""
    c = cavity.build(tmp_path, FRONT, u=0.1)
    cfg = case.config(c.shelf, tmp_path / "r", [[1.75, LAT, 50.0], [0.99, LAT, 5.0]], dt=1800.0,
                      n_steps=20)
    first = case.kelp("run", cfg, "--resume", "--stop-every", "10")
    second = case.kelp("run", cfg, "--resume")
    assert (first.code, second.code) == (75, 0), (first.err, second.err)
    assert _ice_line(first.out) == ("ice shelf: 1 seeds inside the ice were put on its base; "
                                    "1 particles stopped at its face (8 steps)")
    assert _ice_line(second.out) == "ice shelf: 1 particles stopped at its face (9 steps) in this call"


# ---------------------------------------------------------------------------
# runs without the rule
# ---------------------------------------------------------------------------

def test_no_cavities_no_call(tmp_path, monkeypatch):
    """Nor in 2-D: the rule is not even asked.  With cavities in 3-D it is.

    Mutant: a ceiling for every mesh with the key ``ulevels``."""
    import kelp.engine.ceiling as rule

    def asked(*_args, **_kw):
        raise AssertionError("asked")

    for name in ("keep_below", "place_released"):
        monkeypatch.setattr(rule, name, asked)
    seeds = _seeds(0.9, [5.0])
    plain = SimpleNamespace(shelf=case.build(tmp_path / "plain"))
    ice = cavity.build(tmp_path / "ice", FRONT, u=0.1)
    for c, three_d in ((plain, True), (ice, False)):
        _t, text = _run(c, tmp_path / f"r{three_d}", seeds, 3, three_d=three_d)
        assert _ice_line(text) is None
    with pytest.raises(AssertionError, match="asked"):
        _run(ice, tmp_path / "asked", seeds, 3)


def test_icebergs_alone_have_no_ceiling(tmp_path):
    """They stop at the front by themselves; the run is in
    ``test_iceberg_runs.py::test_released_on_land_or_under_a_shelf``.

    Mutant: the modules not looked at."""
    from kelp.side_checks import particle_ceiling
    mesh = _mesh(cavity.build(tmp_path, FRONT))
    flat = SimpleNamespace(Fdrift3D=False)
    mode = SimpleNamespace(Fdrift3D=True)
    assert particle_ceiling(mode, ["iceberg"], mesh) is None
    assert particle_ceiling(flat, None, mesh) is None
    for names in (None, (), ["buoyancy"], ["iceberg", "windage"]):
        assert particle_ceiling(mode, names, mesh).n_under == 80
