"""Moving layers on C-grids: the stretch ``J`` of a cell in the velocity record, in the three host
functions that turn depth into levels, and at an instant between two records; and what the helpers
of the later tests (``tests/_moving_layers.py``) promise."""
import dataclasses
import warnings

import numpy as np
import pytest

from kelp.core.config import MeshConfig, ModeConfig
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.mesh import find_nearest_nodes
from kelp.core.side_grid import MovingLayers
from kelp.numerics.side_velocity import (BED_GAP, cell_floor, cell_thickness, level_coord, module_bed,
                                         module_layer, sample_side_cells, side_column)
from kelp.readers.nemo import NemoReader
from kelp.tracking import (_assemble_vel, _build_vel_payload, _eta_at_time, _flatten_vel,
                           _resolve_time_bracket, _VelCache)
from tests._moving_layers import D, DZ, K, NX, NY, WEST, ZW, _box, flow, nemo_files
from tests.test_nemo_cgrid import _ji
from tests.test_nemo_cgrid3d import _on_raster


def _uneven():
    """Levels and bottom thicknesses with shallow columns and partial cells."""
    nl = np.full((NY, NX), K); nl[2:4, 3:6] = 3; nl[1, 7] = 4
    e3b = np.full((NY, NX), DZ); e3b[2:4, 3:6] = 4.0; e3b[3, 7:9] = 7.0; e3b[1, 7] = 2.5
    return nl, e3b


def _record(seed, stretch=True):
    rng = np.random.default_rng(seed)
    return VelocityField(u=rng.normal(size=(K, 40)), v=np.empty(0), eta=np.zeros(30),
                         w=rng.normal(size=(K + 1, 24)), uv_layout="side",
                         stretch=rng.uniform(0.5, 1.4, 24) if stretch else None)


def _in_every_cell(mesh, stretch, per_cell):
    """``per_cell`` points at the middle of every wet cell: cell, lon, lat, nearest node, J."""
    e = np.repeat(np.arange(mesh.sides.n_wet), per_cell)
    ji = _ji(mesh)[e]
    lon, lat = (ji[:, 1] - 0.5) * D, (ji[:, 0] - 0.5) * D
    return e, lon, lat, find_nearest_nodes(mesh, lon, lat), stretch[e]


# ---------------------------------------------------------------------------
# the field
# ---------------------------------------------------------------------------

def test_blend_of_stretch():
    """One array whichever way a field between two records is made.  Mutants: ``stretch`` missing in
    ``_LAZY_FIELDS``, in ``materialize``, in ``lerp``, in ``_flatten_vel`` or in ``_assemble_vel``."""
    a, b = _record(1), _record(2)
    want = (1.0 - 0.3) * a.stretch + 0.3 * b.stretch
    lazy = LazyLerpField(a, b, 0.3)
    for got in (a.lerp(b, 0.3), lazy, LazyLerpField(a, b, 0.3).materialize()):
        np.testing.assert_array_equal(got.stretch, want)
    back = _assemble_vel(*_flatten_vel(lazy.materialize()))
    np.testing.assert_array_equal(back.stretch, want)
    # layers at rest: no array anywhere, and none is published
    a, b = _record(1, False), _record(2, False)
    arrays, meta = _flatten_vel(a)
    assert "stretch" not in arrays
    for got in (a.lerp(b, 0.3), LazyLerpField(a, b, 0.3), LazyLerpField(a, b, 0.3).materialize(),
                _assemble_vel(arrays, meta)):
        assert got.stretch is None


def test_stretch_of_two_meshes_is_refused():
    a, b = _record(1), _record(2)
    b.stretch = b.stretch[:-1]
    for blend in (lambda: a.lerp(b, 0.5), lambda: LazyLerpField(a, b, 0.5)):
        with pytest.raises(ValueError, match="stretch shape mismatch"):
            blend()


def test_a_mesh_is_at_rest_until_a_reader_says_so():
    sides = _box()[0].sides
    assert sides.moving is None
    moving = dataclasses.replace(sides, moving=MovingLayers("files", 0.8, 1.3)).moving
    assert (moving.side_thickness, moving.least, moving.most) == ("files", 0.8, 1.3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        moving.least = 0.5


# ---------------------------------------------------------------------------
# metres and levels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("partial", ["shrunk", "porous"])
def test_levels_of_a_stretched_cell(partial):
    """The depth ``J d0`` of a stretched cell lies at the level of ``d0`` at rest, in the whole
    column.  Mutant: J not applied to the bottom cell in ``cell_thickness``."""
    mesh = _box(*_uneven(), partial)[0]
    J = np.random.default_rng(3).uniform(0.5, 1.4, mesh.n_elements)
    e = np.repeat(np.arange(mesh.sides.n_wet), 21)
    ok = np.ones(e.size, dtype=bool)
    rest = cell_floor(mesh, e, ok)
    d0 = np.tile(np.linspace(0.0, 0.999, 21), mesh.sides.n_wet) * rest
    s = level_coord(mesh, e, ok, z=J[e] * d0, stretch=J)
    np.testing.assert_allclose(s, level_coord(mesh, e, ok, z=d0), rtol=0, atol=4e-15)
    assert (s < mesh.sides.cell_levels[e]).all()
    # and back: a few units in the last place of the deepest interface
    np.testing.assert_allclose(level_coord(mesh, e, ok, s=s, stretch=J), J[e] * d0,
                               rtol=0, atol=2 * np.spacing(ZW[-1]))
    np.testing.assert_array_equal(cell_floor(mesh, e, ok, stretch=J), J[e] * rest)

    cells = np.arange(mesh.sides.n_wet)
    found = np.ones(cells.size, dtype=bool)
    layers = np.stack([cell_thickness(mesh, cells, found, np.full(cells.size, k), stretch=J)[1]
                       * (k < mesh.sides.cell_levels[cells]) for k in range(K)])
    np.testing.assert_allclose(layers.sum(axis=0), cell_floor(mesh, cells, found, stretch=J), rtol=1e-15)

    # no cell found: the reference layer, whatever J the first cell has
    none = np.zeros(2, dtype=bool)
    k, e3 = cell_thickness(mesh, np.array([-1, -1]), none, np.array([0, 9]), stretch=J)
    assert k.tolist() == [0, K - 1] and e3.tolist() == [DZ, DZ]
    assert np.isnan(cell_floor(mesh, np.array([-1, -1]), none, stretch=J)).all()


def test_a_bottom_cell_thicker_than_its_layer():
    """The water below the reference layer of a thicker lowest cell is stretched with it."""
    mesh = _box(None, np.full((NY, NX), 14.0))[0]
    J = np.full(mesh.n_elements, 0.5)
    e, ok = np.zeros(3, dtype=int), np.ones(3, dtype=bool)
    z = 0.5 * np.array([41.0, 53.0, 54.0])
    s = level_coord(mesh, e, ok, z=z, stretch=J)
    np.testing.assert_allclose(s, [4 + 1 / 14, 4 + 13 / 14, 5.0], rtol=1e-15)
    np.testing.assert_allclose(level_coord(mesh, e, ok, s=s, stretch=J), z, rtol=1e-15)


def test_stretch_of_one_is_rest():
    """J = 1 gives the bits of layers at rest: the two paths measure alike."""
    mesh = _box(*_uneven())[0]
    one = np.ones(mesh.n_elements)
    e = np.repeat(np.arange(mesh.sides.n_wet), 50)
    ok = np.ones(e.size, dtype=bool)
    z = np.random.default_rng(4).uniform(-1.0, 55.0, e.size)
    s = level_coord(mesh, e, ok, z=z)
    for got, want in ((level_coord(mesh, e, ok, z=z, stretch=one), s),
                      (level_coord(mesh, e, ok, s=s, stretch=one), level_coord(mesh, e, ok, s=s)),
                      (cell_floor(mesh, e, ok, stretch=one), cell_floor(mesh, e, ok))):
        np.testing.assert_array_equal(got, want)


def test_bed_gap_in_metres():
    """The bed is 1 mm above the floor of the moment.  Mutant: the gap multiplied by J."""
    mesh = _box(*_uneven())[0]
    J = np.random.default_rng(5).uniform(0.5, 1.4, mesh.n_elements)
    e, lon, lat, nn, j = _in_every_cell(mesh, J, 1)
    ok = np.ones(e.size, dtype=bool)
    want = j * cell_floor(mesh, e, ok) - 1e-3
    assert BED_GAP == 1e-3
    np.testing.assert_array_equal(module_bed(mesh, lon, lat, nn, ok, 0.0, stretch=J), want)
    np.testing.assert_array_equal(side_column(mesh, e, ok, 0.0, stretch=J).bed, want)
    # above the bed a particle is in the water of the stretched column
    assert (level_coord(mesh, e, ok, z=want, stretch=J) < mesh.sides.cell_levels[e]).all()


def test_layer_and_scalar_of_a_stretched_cell():
    """The layer a module is told, its thickness, and the value of a scalar follow the layers.
    Mutant: ``stretch`` not passed on by ``module_layer`` or ``sample_side_cells``."""
    mesh = _box(*_uneven())[0]
    J = np.random.default_rng(6).uniform(0.5, 1.4, mesh.n_elements)
    e, lon, lat, nn, j = _in_every_cell(mesh, J, 9)
    share = np.tile(np.linspace(0.05, 1.05, 9), mesh.sides.n_wet)      # the last: below the floor
    levels = mesh.sides.cell_levels[e]
    d0 = share * cell_floor(mesh, e, np.ones(e.size, bool))
    k = np.minimum(np.searchsorted(ZW, d0, side="right") - 1, levels - 1)
    h0 = np.where(k == levels - 1, mesh.sides.vertical.cell_bottom_e3[e], DZ)
    layer, dz = module_layer(mesh, lon, lat, j * d0, nn, np.ones(e.size, bool), stretch=J)
    np.testing.assert_array_equal(layer, k)
    np.testing.assert_array_equal(dz, j * h0)
    number = np.broadcast_to(np.arange(float(K))[:, None], (K, mesh.n_elements))
    np.testing.assert_array_equal(
        sample_side_cells(number, mesh, lon, lat, j * d0, nearest=nn, stretch=J, method="nearest"),
        np.where(share < 1, k, np.nan))
    np.testing.assert_array_equal(
        sample_side_cells(number, mesh, lon, lat, j * d0, nearest=nn, hold_bed=True, stretch=J,
                          method="nearest"), k)


# ---------------------------------------------------------------------------
# J at an instant
# ---------------------------------------------------------------------------

class _Records:
    """A reader of the records ``_record(0), _record(1), ...``."""

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None, sample_vars=None):
        return _record(timestep)


def test_instant_equals_next_start():
    """J at the end of a step has the bits of the field the next step starts with.  Mutants: the
    weights of the two records exchanged; the instant rounded to a record."""
    times, n = np.array([0.0, 3600.0, 7200.0, 10800.0]), 4
    seam = (14400.0 + 300.0, 3600.0 + 300.0)
    seen = 0
    for direction, exhausted, cycle, instants in (
            (1, "stop", None, (0.0, 1234.5, 3600.0, 3600.1 / 3, 9999.9, 10800.0)),
            (-1, "stop", None, (10800.0, 7300.7, 7200.0, 3600.0 - 1e-3, 0.0)),
            (1, "cycle", None, (11000.3, 14400.0, 14400.0 + 700.7)),
            (-1, "cycle", None, (11000.3, 14400.0, -500.5)),
            (1, "cycle", seam, (11000.3, 14700.0, 14700.0 + 700.7))):
        for t in instants:
            args = t, times, n, exhausted
            bracket = _resolve_time_bracket(*args, direction=direction, cycle=cycle)
            start = _build_vel_payload(bracket, _VelCache(), _Records, None, None, None,
                                       direction=direction)[0].stretch
            end = _eta_at_time(*args, direction, _VelCache(), _Records, None, None, None, None, None,
                               cycle=cycle, field="stretch")
            np.testing.assert_array_equal(end, start, err_msg=f"{t} {direction} {exhausted}")
            seen += not any(np.array_equal(end, _record(k).stretch) for k in range(n))
    assert seen == 11                                       # between two records, truly blended
    assert _eta_at_time(1.0, times, n, "stop", 1, _VelCache(), _Records, None, None, None, None, None,
                        cycle=None).shape == (30,)         # eta stays what it returns unasked


# ---------------------------------------------------------------------------
# the helpers of the later tests
# ---------------------------------------------------------------------------

def _column(mesh, stretch=None):
    n = mesh.sides.n_wet
    return cell_floor(mesh, np.arange(n), np.ones(n, dtype=bool), stretch=stretch)


def _outflow(mesh, u):
    """The water (m^3/s) that leaves every layer of every wet cell, (K, n_wet), side by side."""
    sides, zl = mesh.sides, mesh.sides.vertical
    out = np.zeros((K, sides.n_wet))
    for e in range(sides.n_wet):
        for side, sign, away in zip(sides.cell_sides[e], sides.cell_side_sign[e], (-1, 1, -1, 1)):
            for k in range(sides.cell_levels[e]):
                h = zl.side_e3[side] if k == zl.side_kb[side] else DZ
                out[k, e] += away * sign * u[k, side] * sides.side_width[side] * h
    return out


def test_flow_keeps_its_promises():
    """What the docstring of ``flow`` guarantees, on equal and on uneven columns."""
    rate, seconds = 5e-5, 1800.0
    for equal, box in ((True, _box()), (False, _box(*_uneven())), (False, _box(*_uneven(), "porous"))):
        mesh, sides = box[0], box[0].sides
        n = sides.n_wet
        true = ZW[sides.cell_levels[:n] - 1] + sides.vertical.cell_bottom_e3[:n]
        for layer in (None, 0, 2):
            up = flow(mesh, rate, layer, seconds=seconds)
            down = flow(mesh, -2 * rate, layer, start=up.second.stretch, seconds=seconds)
            for f in (up, down):
                a, b = f.first, f.second
                assert (a.u.shape, a.w.shape, a.stretch.shape) == (
                    (K, sides.n_sides), (K + 1, mesh.n_elements), (mesh.n_elements,))
                assert a.uv_layout == "side" and a.u.dtype == a.w.dtype == a.stretch.dtype == np.float64
                # J linear in time: one rate at every instant
                np.testing.assert_array_equal(a.u, b.u)
                np.testing.assert_array_equal(a.w, b.w)
                np.testing.assert_allclose((b.stretch - a.stretch) / seconds, f.rate, atol=1e-18)
                assert (a.stretch[n:] == 1).all() and (b.stretch[n:] == 1).all()
                # the surface and the floor are closed
                assert (a.w[0] == 0).all()
                assert (a.w[np.arange(K + 1)[:, None] >= sides.cell_levels] == 0).all()
                # the budget of every layer
                h0 = np.where(np.arange(K)[:, None] == sides.cell_levels[:n] - 1,
                              sides.vertical.cell_bottom_e3[:n], DZ)
                h0 *= np.arange(K)[:, None] < sides.cell_levels[:n]
                gain = sides.cell_area[:n] * h0 * f.rate[:n]
                came = -_outflow(mesh, a.u) + sides.cell_area[:n] * (a.w[:-1, :n] - a.w[1:, :n])
                np.testing.assert_allclose(came, gain, rtol=0, atol=1e-12 * np.abs(gain).max())
            west = _ji(mesh)[:n, 1] <= WEST
            assert (up.rate[:n][west] == rate).all() and (up.rate[:n][~west] < 0).all()
            assert np.unique(down.second.stretch[:n][west]).size == 1
            np.testing.assert_allclose((sides.cell_area[:n] * true * up.rate[:n]).sum(), 0,
                                       atol=1e-12 * sides.cell_area.max() * 50 * rate)
            if layer is None and equal:                 # the layers of a column keep their water
                assert np.abs(up.first.w).max() < 1e-13 * rate * ZW[-1]
            else:
                assert np.abs(up.first.w).max() > 0.01 * rate * ZW[-1]


@pytest.mark.parametrize("side", ["files", None])
def test_nemo_files_keep_their_promises(tmp_path, side):
    """What the docstring of ``nemo_files`` guarantees; the reader of the files opens them."""
    import xarray as xr
    west = [1.0, 1.2, 1.05, 0.8]
    f = nemo_files(tmp_path, stretch=west, side=side, records=4, nlev=_uneven()[0], e3b=_uneven()[1])
    mesh = NemoReader.load_mesh(MeshConfig(type="nemo", meshpath=f.mesh, options={"nemo_grid": "cgrid"}))
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True, sample_vars=["thetao"])
    ds = NemoReader.open_dataset(f.data, mode_cfg=mode)
    with pytest.warns(RuntimeWarning, match="z\\*/vvl"):
        NemoReader.prepare(mesh, ds)
    files = {g: xr.load_dataset(tmp_path / f"E_grid_{g}.nc") for g in "TUV"}
    mask = xr.load_dataset(f.mesh)
    assert ("e3u" in files["U"], "e3v" in files["V"]) == (side == "files",) * 2

    n = mesh.sides.n_wet
    cells = mesh.reader_data.cells[:n]
    j, i = np.divmod(cells, NX)
    J = (files["T"]["e3t"].values.sum(axis=1) / mask["e3t_0"].values.sum(axis=0))
    np.testing.assert_allclose(J, f.stretch, rtol=1e-14)
    assert (f.stretch[:, ~(_on_raster(mesh, mesh.sides.cell_levels) > 0)] == 1).all()
    np.testing.assert_array_equal(f.stretch[:, 1, 1:WEST + 1], np.repeat(west, WEST).reshape(4, WEST))
    floor = _column(mesh)
    np.testing.assert_allclose(files["T"]["ssh"].values[:, j, i], (f.stretch[:, j, i] - 1) * floor, atol=1e-13)

    # what comes out of the reader of a file is the speed of the model; u' is that times the
    # thickness, and closes the volume of every column from record to record
    up = {"U": f.u, "V": f.v}
    if side == "files":
        for g, var, e3 in (("U", "uo", "e3u"), ("V", "vo", "e3v")):
            np.testing.assert_allclose(files[g][var] * files[g][e3] / mask[f"{e3}_0"].values, up[g], atol=1e-15)
    surface = []
    for r in range(4):
        vel = NemoReader.read_velocities(ds, r, mesh, mode, sample_vars=["thetao"])
        rd = mesh.reader_data
        stored = np.concatenate([files["U"]["uo"].values[r].reshape(K, -1)[:, rd.u_faces],
                                 files["V"]["vo"].values[r].reshape(K, -1)[:, rd.v_faces]], axis=1)
        np.testing.assert_array_equal(vel.u, stored)
        assert np.abs(vel.u).max() > 0.1 and vel.stretch is None
        assert (vel.scalars["thetao"][:, 0] == np.arange(K)).all()
        moved = np.concatenate([f.u[r].reshape(K, -1)[:, rd.u_faces], f.v[r].reshape(K, -1)[:, rd.v_faces]], axis=1)
        if side is None:                        # the layer rule, written out for one side at a time
            sides, h0 = mesh.sides, mask["e3t_0"].values[:, j, i]
            for one in range(sides.n_sides):
                near = np.flatnonzero((sides.cell_sides[:n] == one).any(axis=1))
                area = sides.cell_area[near]
                for k in range(sides.cell_levels[near].min() if near.size == 2 else 0):
                    rest = sides.vertical.side_e3[one] if k == sides.vertical.side_kb[one] else DZ
                    grown = (area * (f.stretch[r, j[near], i[near]] - 1) * h0[k, near]).sum() / area.sum()
                    assert abs(moved[k, one] - vel.u[k, one] * (1 + grown / rest)) < 1e-15
        surface.append(_outflow(mesh, moved).sum(axis=0) / mesh.sides.cell_area[:n])
    surface = np.array(surface)
    change = floor * np.diff(f.stretch[:, j, i], axis=0) / 3600.0
    np.testing.assert_allclose(-0.5 * (surface[1:] + surface[:-1]), change, rtol=0, atol=1e-12 * np.abs(change).max())


def test_nemo_files_at_rest(tmp_path):
    """One J at all records: only the gyre flows, the same water in ``u`` and ``u'``; with
    ``stretch=None`` the files hold no thickness, and nothing warns."""
    import xarray as xr
    for name, stretch in (("one", 1.0), ("none", None)):
        (tmp_path / name).mkdir()
        f = nemo_files(tmp_path / name, stretch=stretch, records=2)
        mesh = NemoReader.load_mesh(MeshConfig(type="nemo", meshpath=f.mesh, options={"nemo_grid": "cgrid"}))
        mode = ModeConfig(Fdrift2D=False, Fdrift3D=True)
        ds = NemoReader.open_dataset(f.data, mode_cfg=mode)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            NemoReader.prepare(mesh, ds)
        assert ("e3t" in xr.load_dataset(f.data)) == (stretch is not None)
        vel = NemoReader.read_velocities(ds, 1, mesh, mode)
        assert 0.19 < np.abs(vel.u).max() < 0.2 + 1e-12
        assert np.abs(vel.w).max() < 1e-15 and (f.stretch == 1).all()


@pytest.mark.parametrize("partial", ["shrunk", "porous"])
def test_the_elevation_of_the_surface_is_a_share_of_the_true_depth(partial):
    """Two full layers and 4 m of the third, 24 m, stretched by 1.1: 2.4 m, however the metres of
    the lowest cell are counted.  Mutant: the floor of ``cell_floor``, 30 m when porous."""
    from kelp.core.particles import make_state
    from kelp.engine.column import cell_elevation
    nlev, e3b = _uneven()
    mesh = _box(nlev, e3b, partial)[0]
    J = np.ones(mesh.n_elements)
    J[:mesh.sides.n_wet] = 1.1
    lon, lat = np.array([0.25, 0.25]), np.array([0.15, 0.15])
    state = make_state(lon, lat, [0.0, 0.0]).replace(nearest_node=find_nearest_nodes(mesh, lon, lat))
    np.testing.assert_allclose(cell_elevation(mesh, state, np.array([True, False]), J), [2.4, 0.0], rtol=1e-12)


@pytest.mark.parametrize("partial", ["shrunk", "porous"])
def test_the_depth_a_module_gets_is_the_true_depth(partial):
    """``depth_nn``, on which an iceberg grounds: 24 m of water, not the floor of the full layer at
    30 m where the metres of the partial cell are counted on it."""
    from types import SimpleNamespace

    from kelp.core.particles import make_state
    from kelp.engine.column import PostStep
    nlev, e3b = _uneven()
    mesh = _box(nlev, e3b, partial)[0]
    lon, lat = np.array([0.25, 0.25]), np.array([0.15, 0.15])
    state = make_state(lon, lat, [0.0, 0.0]).replace(nearest_node=find_nearest_nodes(mesh, lon, lat))
    depth = PostStep._mesh_depth(SimpleNamespace(_mesh=mesh), state, np.array([True, False]))
    np.testing.assert_allclose(depth, [24.0, 0.0], rtol=1e-12)
