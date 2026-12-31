"""The bed that a physics module gets on z-levels is that of the element of the particle, and beside
or on a closed side of a C-grid that of the cell in which the step has it (``kelp.engine.column``).

The runs go through ``kelp run`` on the mesh of ``tests/_bed_case.py``: 0-2 E, 60-60.4 N, in cells of
0.1 degree, the bed in steps from west to east.  A node is as deep as the deepest of its elements, so
beside a step the nearest node can be deeper than the water at the particle.  The cell sides are the
closed box of ``tests/test_nemo_cgrid3d.py``, turned by 30 degrees.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import make_state
from kelp.engine import column
from kelp.numerics import bed as bed_module
from kelp.numerics import side_velocity as sv
from tests import _resume_helpers as rh
from tests import test_nemo_cgrid3d as box
from tests._bed_case import bed_at, case_config, run_case, stair, write_case
from tests._stage2_modules import BedProbe
from tests.test_moving_layers_column import _args, _column_step
from tests.test_nemo_cgrid import _grid
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY
from tests.test_side_bed_wall import _still

STAIR = [100.0, 60.0, 20.0, 20.0]           # steps up at 0.5 and 1.0 E
DT = 1800.0


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    """One folder of generated drivers for the module."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


class RestProbe(BedProbe):
    """``bed_probe``, also for the particles at rest on the bed."""

    def kernels(self):
        return tuple(dataclasses.replace(k, statuses=("ALIVE", "SETTLED")) for k in super().kernels())


@pytest.fixture
def probe(monkeypatch):
    """The test module that records the input ``on_bed`` as ``bp_on_bed``."""
    from kelp.engine import registry
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(RestProbe)


def _grain(outcome="to_settled", w=1e-3, **more):
    """``buoyancy`` with one speed (m/s), 1.8 m a step at 1 mm/s."""
    return {"buoyancy": {"w_sink": {"source": "constant", "value": w}, "surface_outcome": "clamp_alive",
                         "bed_outcome": outcome, **more}}


def _bed(depths, lon):
    """The number a particle on the bed lies at."""
    return np.nextafter(bed_at(depths, lon), 0.0)


# ---------------------------------------------------------------------------
# elements
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["node", "element"])
def test_a_grain_settles_on_the_bed_of_its_element(tmp_path, layout):
    """Still water and grains 1 m above the bed of their element, 1 to 7 km beside the steps up at
    0.5 and 1.0 E, where the nearest node is 40 m deeper: all settle in the first step, exactly on that
    bed, and stay there.

    Mutant: the bed of the nearest node -> alive and pushed back to the bed in every step."""
    lon = np.array([0.42, 0.52, 0.54, 0.96, 1.02, 1.04, 1.3])
    seeds = np.c_[lon, np.full(7, 60.13), bed_at(STAIR, lon) - 1.0]
    t = run_case(tmp_path, STAIR, seeds, u=0.0, layout=layout, n_steps=4, modules=_grain())
    assert (t.status == S.SETTLED).all(), t.status
    np.testing.assert_array_equal(t.z, np.repeat(_bed(STAIR, lon)[:, None], 4, axis=1))


@pytest.mark.parametrize("integrator", ["euler", "rk2"])
def test_a_sinking_grain_does_not_climb(tmp_path, integrator):
    """Grains that sink 1.8 m a step and are carried against the stair, held at the bed alive: no depth
    is ever smaller than the one before, and none lies below the bed of the element.

    Mutant: the bed of the nearest node -> up to 1.8 m below the bed after every step."""
    lon = np.array([0.48, 0.49, 0.52, 0.97, 0.98, 1.02])
    seeds = np.c_[lon, np.full(6, 60.13), bed_at(STAIR, lon) - [30.0, 5.0, 5.0, 45.0, 5.0, 5.0]]
    t = run_case(tmp_path, STAIR, seeds, u=0.1, v=0.03, n_steps=40, modules=_grain("clamp_alive"),
                 numerics={"integrator": integrator})
    bed = _bed(STAIR, t.lon)
    assert (t.status == S.ALIVE).all()
    assert (t.z <= bed).all(), f"{(t.z - bed).max()} m below the bed"
    z = np.c_[seeds[:, 2], t.z]
    assert (np.diff(z, axis=1) >= 0.0).all(), f"climbs {-np.diff(z, axis=1).min()} m"
    assert (t.z == bed).any(axis=1).all() and (t.lon[:, -1] > lon).all()


def test_a_settled_grain_is_lifted_again(tmp_path, probe):
    """Grains exactly on the lines between 100 and 60 m of water, the deep side once west and once east,
    released above both beds: which element the search finds there depends on the numbers.  A grain
    settles on one of the two beds, ``on_bed`` is 1 from the next step on, and it is lifted from the
    bed it lay on, by at most 5 m.

    Mutant: on the edge the deepest bed also for a grain on the bed of the element found -> ``on_bed``
    0, and the lift begins at 100 m."""
    depths = [100.0, 60.0, 100.0, 60.0]
    lon = np.repeat([0.5, 1.0, 1.5], 8)
    seeds = np.c_[lon, np.tile(np.linspace(60.11, 60.29, 8), 3), np.full(24, 58.5)]
    lift = {"critical_stress": 1e-6, "rate": 0.1, "height": 5.0}
    shelf = write_case(tmp_path / "files", depths, u=0.0, v=0.0)
    rest = run_case(tmp_path / "rest", depths, seeds, shelf=shelf, n_steps=30,
                    modules={**_grain(), "bed_probe": {}})
    where = rest.z[:, -1]
    assert (rest.status[:, -1] == S.SETTLED).all()
    assert set(where) == set(np.nextafter([60.0, 100.0], 0.0)), "no edge with the shallow element first"
    down = rest.status == S.SETTLED
    np.testing.assert_array_equal(rest.bp_on_bed[:, 1:], down[:, :-1])

    # a current along the lines, too weak to leave them, lifts the grains
    shelf = write_case(tmp_path / "moving", depths, u=1e-12, v=0.02)
    t = run_case(tmp_path / "lift", depths, seeds, shelf=shelf, n_steps=30,
                 modules=_grain(resuspend=lift))
    down = t.status == S.SETTLED
    up = down[:, :-1] & (t.status[:, 1:] == S.ALIVE)
    on_60 = t.z[:, :-1] == np.nextafter(60.0, 0.0)
    assert (up & on_60).sum() > 5, "nothing lifted off the shallow bed"
    height = (t.z[:, :-1] - t.z[:, 1:])[up]
    assert (height > 0.0).all() and (height <= 5.0).all(), (height.min(), height.max())


def test_a_grain_on_the_bed_moves(tmp_path):
    """Grains held at the bed of 20 m, beside a step down in the east where the nearest node ends at
    60 m: they move with the 0.1 m/s of the lowest layer of water in every step.

    Mutants: the bed of the nearest node, or the bed itself in place of the last number above it -> the
    speed of the layer below, which is rock in the element."""
    depths = [20.0, 20.0, 60.0, 60.0]
    seeds = np.array([[0.92, 60.13, 19.5], [0.96, 60.13, 19.5], [0.97, 60.17, 5.0]])
    t = run_case(tmp_path, depths, seeds, layout="element", n_steps=8, modules=_grain("clamp_alive", 3e-3))
    way = np.diff(np.c_[seeds[:, 0], t.lon], axis=1) * 111120.0 * np.cos(np.deg2rad(seeds[:, 1:2])) / DT
    np.testing.assert_allclose(way[:2], 0.1, rtol=0.02, err_msg="m/s on the bed")
    np.testing.assert_array_equal(t.z[:2], np.nextafter(20.0, 0.0))
    assert t.z[2, -1] == np.nextafter(20.0, 0.0)


def test_an_old_settled_grain_stays(tmp_path, probe):
    """A restart file with settled grains at the bed of the nearest node, 40 m below the bed of their
    element, as an older version left them: they stay where they are, on the bed for the modules.  With
    ``resuspend`` they are lifted from the bed of their element.

    Mutant: ``on_bed`` as ``z == z_bot``."""
    import netCDF4
    import kelp.resume
    from kelp.cli.main import main
    shelf = write_case(tmp_path / "files", STAIR, u=0.01)
    for name, more in (("rest", {}), ("lift", {"resuspend": {"critical_stress": 1e-4, "rate": 2e-4,
                                                             "height": 5.0}})):
        cfg = case_config(tmp_path / name, shelf, [[1.02, 60.13, 19.9]] * 20, n_steps=6,
                          data={"output_path": "out.nc"}, modules={**_grain(**more), "bed_probe": {}})
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(kelp.resume.WallBudget, "should_stop", lambda self, g: int(g) == 1)
            assert main(["run", str(cfg), "--resume", "--max-wall", "600m"]) == 75
        with netCDF4.Dataset(tmp_path / name / "out_restart.nc", "a") as f:
            old = f["restart_status"][:] == S.SETTLED
            f["restart_z"][:] = np.where(old, 60.0, f["restart_z"][:])
        assert old.sum() > 5 and rh.jobs(cfg, ()) == [0]
        with xr.open_dataset(tmp_path / name / "out.nc", decode_times=False) as ds:
            z, status, on = (ds[k].values[old, 2:] for k in ("z", "status", "bp_on_bed"))
        assert (on[:, 0] == 1.0).all(), name
        if not more:
            assert (z == 60.0).all() and (status == S.SETTLED).all() and (on == 1.0).all()
            continue
        first = np.argmax(status == S.ALIVE, axis=1)
        up = np.flatnonzero((status == S.ALIVE).any(axis=1))
        height = 20.0 - z[up, first[up]]
        assert up.size > 5 and ((height > 0.0) & (height <= 5.0)).all(), height


def test_one_search_less(tmp_path, monkeypatch):
    """The column step and the ``post_step`` kernels take the elements that the step handed over: no
    search for a particle that drifts.  The kernels search for the settled ones.

    Mutant: the elements not handed to one of the two."""
    seen, inside = [], []
    search = bed_module.find_containing_elements

    def count(mesh, lon, lat, nearest):
        if inside:
            seen.append((inside[-1], len(lon)))
        return search(mesh, lon, lat, nearest)

    monkeypatch.setattr(bed_module, "find_containing_elements", count)
    for cls in (column.ColumnStep, column.PostStep):
        def step(self, *args, _cls=cls, _step=cls.step, **kw):
            inside.append(_cls.__name__)
            try:
                return _step(self, *args, **kw)
            finally:
                inside.pop()
        monkeypatch.setattr(cls, "step", step)
    rng = np.random.default_rng(3)
    lon = rng.uniform(0.2, 1.2, 40)
    seeds = np.c_[lon, rng.uniform(60.11, 60.29, 40), rng.uniform(0.0, 1.0, 40) * bed_at(STAIR, lon)]
    seeds[0, 2] = bed_at(STAIR, lon[:1])[0] - 0.1
    lift = {"critical_stress": 1e3, "rate": 1.0, "height": 5.0}
    t = run_case(tmp_path, STAIR, seeds, v=0.03, n_steps=10, modules=_grain(resuspend=lift))
    settled = (t.status == S.SETTLED).sum(axis=0)
    assert 0 < settled[0] and settled[-1] < 40
    # a grain that settles in a step still has its element from it
    assert seen == [("PostStep", int(n)) for n in settled[:-1]]


def test_the_folded_place_has_its_own_bed(tmp_path):
    """Rising particles leave the window 0.3-1.7 E in the east, over 20 m, and come in again over 100 m in
    the west: one that is mixed down from the surface in that step goes to 70-80 m.

    Mutant: the element of the place before the fold kept -> to the bed of 20 m."""
    n = 40
    lon = 1.7 - np.arange(1, n + 1) * 0.0001
    mix = {"surface_outcome": "to_surfaced", "reentrain": {"tau": 1e-3, "depth": [70.0, 80.0]}}
    t = run_case(tmp_path, STAIR, np.c_[lon, np.full(n, 60.13), np.full(n, 1.0)], n_steps=4,
                 modules=_grain("clamp_alive", -1.0, **mix), numerics={"periodic_lon": [0.3, 1.7]})
    mixed, west = (t.status == S.ALIVE), t.lon < 1.0
    fresh = mixed & west & ~np.c_[np.zeros(n, bool), west[:, :-1]]
    assert fresh.sum() > 5
    assert (t.z[fresh] >= 70.0).all(), t.z[fresh].min()
    assert (t.z[mixed & ~west] <= 20.0).all()


def test_who_is_searched_for_on_bed():
    """``shallowest_around``: on a rough bed of triangles and of quads no particle above it lies on the
    bed of its element, also where the nearest node does not belong to the element, and it is the
    shallowest of the elements around the node and of those that touch these, no more.

    Mutants: the elements that touch the node alone; the padding of a triangle read as a node."""
    from tests.test_integrators_diffusion import _build_grid_mesh
    rng = np.random.default_rng(5)
    mesh = _build_grid_mesh(0.1 * np.arange(21), 0.1 * np.arange(21))
    e, n = mesh.n_elements, 20_000
    # -1 in the fourth column, as in a mesh of triangles among quads
    mesh.elem_nodes = np.c_[mesh.elem_nodes, np.full(e, -1, mesh.elem_nodes.dtype)]
    bed = bed_module.CellBed(depth=rng.uniform(10.0, 100.0, e), of_node=False)
    lon, lat = rng.uniform(0.0, 2.0, (2, n))
    near = find_nearest_nodes(mesh, lon, lat)
    # a neighbour of the nearest node, as on an uneven mesh
    far = mesh.elem_nodes[mesh.node_to_elems[near, 0], 1]
    bounds = bed_module.shallowest_around(mesh, bed)
    ring = np.full(mesh.n_nodes, np.inf)
    for k in range(3):
        np.minimum.at(ring, mesh.elem_nodes[:, k], bed.depth)
    missed = 0
    for node in (near, far):
        elem, found = find_containing_elements(mesh, lon, lat, node)
        assert found.all()
        assert (bounds[node] <= bed.depth[elem]).all()
        missed += (ring[node] > bed.depth[elem]).sum()
    assert missed > 10                                  # the first ring is not enough
    corners = [set(nodes[:3]) for nodes in mesh.elem_nodes.tolist()]
    for node in range(0, mesh.n_nodes, 7):
        near_it = set().union(*(c for c in corners if node in c))
        assert bounds[node] == min(b for b, c in zip(bed.depth, corners) if c & near_it)


def test_the_bed_outside_the_mesh():
    """A particle in no element, as a stranded one can be: the depth of its nearest node, as before; not
    asked for: the surface.  Mutant: the infinite bed of no element."""
    s = stair([60.0, 20.0], layout="node")
    state = s.seeds([-0.03, 0.15], 0.15, 5.0)
    state = state.replace(nearest_node=find_nearest_nodes(s.mesh, state.lon, state.lat))
    got = column._zlevel_bed(s.mesh, state, state.nearest_node, np.array([True, True]), 0.0,
                             bed=bed_module.bed_of(s.mesh))
    np.testing.assert_array_equal(got, [60.0, np.nextafter(20.0, 0.0)])
    got = column._zlevel_bed(s.mesh, state, state.nearest_node, np.array([False, True]), 0.0,
                             bed=bed_module.bed_of(s.mesh))
    assert got[0] == 0.0


# ---------------------------------------------------------------------------
# cell sides
# ---------------------------------------------------------------------------

@pytest.fixture(params=["east", "west"])
def side(request, monkeypatch):
    """Two layers beside five along a line that is turned by 30 degrees, five in the east or in the west:
    in one of the two the search finds the shallow cell for the particles on the line, less than the
    tolerance of the search inside the deep one."""
    monkeypatch.setattr(box, "_grid", lambda ny, nx: _grid(ny, nx, 30.0))
    west = np.arange(NX) <= 3
    mesh = box._box(np.where(west if request.param == "east" else ~west, 2, K) * np.ones((NY, 1), int))[0]
    a = np.deg2rad(30.0)
    x = np.full(40, (3.0 + (1e-8 if request.param == "east" else -1e-8)) * D)
    y = np.linspace(0.1, 3.9, 40) * D
    lon, lat = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    near = find_nearest_nodes(mesh, lon, lat)
    found = mesh.sides.cell_levels[find_containing_elements(mesh, lon, lat, near)[0]]
    return SimpleNamespace(mesh=mesh, lon=lon, lat=lat, near=near, found=found, deep=request.param)


def test_the_search_finds_the_shallow_cell(monkeypatch):
    """The premise of the tests below."""
    counts = []
    for deep in ("east", "west"):
        s = side.__wrapped__(SimpleNamespace(param=deep), monkeypatch)
        counts.append((s.found == 2).sum())
    assert max(counts) > 10, counts


@pytest.mark.parametrize("J", [None, 1.1])
def test_the_column_at_a_closed_side(side, J):
    """In the third layer the particle is in the deep cell: its bed, its layer and that layer's thickness,
    the lowest layer, and the scalars at the particle, those of a module and those of the output, are
    those of this cell.

    Mutants, one for each: the cell of the search -> the bed at 20 m less 1 mm, the layer 1, no value."""
    mesh, j = side.mesh, 1.0 if J is None else J
    stretch = None if J is None else np.full(mesh.n_elements, J)
    n, mask = side.lon.size, np.ones(side.lon.size, bool)
    at = (mesh, side.lon, side.lat, side.near, mask)
    z = np.full(n, 25.0 * j)
    np.testing.assert_allclose(sv.module_bed(*at, 0.0, stretch, z), 50.0 * j - sv.BED_GAP, rtol=1e-14)
    layer, dz = sv.module_layer(mesh, side.lon, side.lat, z, side.near, mask, stretch)
    np.testing.assert_array_equal(layer, 2.0, err_msg="the layer")
    np.testing.assert_allclose(dz, DZ * j, rtol=1e-14)
    number = np.arange(K, dtype=float)[:, None] * np.ones(mesh.n_elements)
    levels = mesh.sides.cell_levels.astype(float)
    for hold in (False, True):
        got, there = sv.sample_side_cells([number, levels], mesh, side.lon, side.lat, z, nearest=side.near,
                                          hold_bed=hold, stretch=stretch)
        np.testing.assert_allclose(got, 2.0, rtol=1e-12)
        np.testing.assert_array_equal(there, K)
    own = mesh.sides.vertical.cell_bottom_e3
    try:
        own[levels == 2] = 4.0
        thick = sv.module_bed_layer(*at, stretch, z)
    finally:
        own[levels == 2] = DZ
    np.testing.assert_allclose(thick, DZ * j, rtol=1e-14)


def test_other_particles_keep_the_cell_of_the_search(side):
    """Particles all over the box, some below the floor: every answer is that without the depths, to the
    last bit.  On the line, above both floors, too.  Mutant: always the deepest cell that meets."""
    mesh, rng = side.mesh, np.random.default_rng(1)
    a = np.deg2rad(30.0)
    x, y = rng.uniform(0.1, NX - 2.1, 3000) * D, rng.uniform(0.1, NY - 2.1, 3000) * D
    lon = np.r_[x * np.cos(a) - y * np.sin(a), side.lon]
    lat = np.r_[x * np.sin(a) + y * np.cos(a), side.lat]
    z = np.r_[rng.uniform(0.0, 60.0, 3000), np.full(side.lon.size, 12.0)]
    near, mask = find_nearest_nodes(mesh, lon, lat), np.ones(lon.size, bool)
    bare = sv.side_column_at(mesh, lon, lat, near, mask, 0.0)
    here = sv.side_column_at(mesh, lon, lat, near, mask, 0.0, z=z)
    for name in ("cell", "wet", "bed"):
        np.testing.assert_array_equal(getattr(here, name), getattr(bare, name), err_msg=name)


@pytest.mark.parametrize("moving", [False, True])
def test_the_column_step_at_a_closed_side(side, moving, tmp_path):
    """The kick of the column step, of no strength to speak of, leaves a particle at 25 m where it is.
    With layers that move, here by a quarter in the step, a grain settled at the bed of the deep cell is
    on its bed at the end of the step, and one settled in the shallow cell stays with that one.

    Mutants: the depths not handed over -> 20 m less 1 mm; the depth of a settled grain measured with
    the layers of the end of the step -> from the shallow bed to the deep one."""
    mesh, n = side.mesh, side.lon.size
    J0, J1 = (1.25, 1.0) if moving else (1.0, 1.0)
    first, last = (np.full(mesh.n_elements, j) if moving else None for j in (J0, J1))
    vel, args = _still(mesh, first), _args(const=1e-16)
    step = _column_step(mesh, 600.0, field=False, folder=tmp_path)

    def after(z, status):
        state = make_state(side.lon, side.lat, np.full(n, z)).replace(nearest_node=side.near)
        state = state.replace(status=np.full(n, int(status), state.status.dtype))
        return step.step(state, state, vel=vel, vel_next=None, dt_to_next=None, recon=None, step_len=600.0,
                         sigma_eta_start=None, sigma_eta_end=None, diff_args=args, t_n=0.0, g=0,
                         time_dir=1.0, real_id=0, particle_offset=0, stretch_end=last)[0].z

    np.testing.assert_allclose(after(25.0 * J1, S.ALIVE), 25.0 * J1, atol=1e-3)
    if moving:
        np.testing.assert_allclose(after(50.0 * J0 - sv.BED_GAP, S.SETTLED), 50.0 - sv.BED_GAP, rtol=1e-14)
        want = np.where(side.found == 2, 20.0, 50.0) - sv.BED_GAP
        np.testing.assert_allclose(after(20.0 * J0 - sv.BED_GAP, S.SETTLED), want, rtol=1e-14)
