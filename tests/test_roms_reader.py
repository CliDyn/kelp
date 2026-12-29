"""The ROMS reader (``mesh.type: roms``) on synthetic output files of ROMS and CROCO.

The files come from ``tests/_roms_files.py``, which knows nothing of the reader: thickness of the
layers, transports and W follow the source of the model.  Each test names in its docstring the
change of the source (mutant) that turns it red.
"""
import warnings

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig, load_config
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, load_run_mesh
from kelp.readers.roms.reader import RomsReader as Reader
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests._roms_files import Case, make

HOUR = 3600.0

#: 6 x 7 rho points, 4 x 5 of them cells: a slope to the east, land with an own depth
H = 30.0 + 25.0 * np.arange(7) + 4.0 * np.arange(6)[:, None]
MASK = np.ones((6, 7), int)
MASK[0] = MASK[:, 0] = 0                # land behind the south and west edges
MASK[2, 3] = MASK[4, 5] = 0             # land inside
#: from land [2, 3] eastward, from the land behind the west edge, from land [4, 5] southward
RIVERS = [("u", 2, 3), ("u", 3, 0), ("v", 3, 5)]


def _case(**more):
    return Case(**{"h": H, "mask": MASK, "rivers": RIVERS, **more})


def _fields(c, records=1, seed=3):
    """Random speeds and heights of the surface."""
    (ny, nx), rng = c.h.shape, np.random.default_rng(seed)
    return (0.2 * rng.normal(size=(records, c.K, ny, nx - 1)), 0.2 * rng.normal(size=(records, c.K, ny - 1, nx)),
            2.0 * rng.normal(size=(records, ny, nx)))


def _config(path, *, three_d=True, mode=None, data=None, **options):
    return AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, **(mode or {})),
                     mesh=MeshConfig(type="roms", meshpath=str(path), options=options),
                     data=DataConfig(ncinput=data or str(path), time_averaging="instant"))


def _open(path, **more):
    """``(mesh, dataset, mode)`` as a run opens them."""
    config = _config(path, **more)
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    Reader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


def _cells(mesh, c):
    """Row and column among the rho points of the wet elements, from their places."""
    n = mesh.sides.n_wet
    return (np.rint((mesh.elem_center_lat[:n] - c.south) / c.d[1] + 0.5).astype(int),
            np.rint((mesh.elem_center_lon[:n] - c.west) / c.d[0] + 0.5).astype(int))


def _on_cells(mesh, c, a_u, a_v):
    """``side -> values`` of arrays on the points of u and v at the sides of the wet cells."""
    j, i = _cells(mesh, c)
    return {W: a_u[..., j, i - 1], E: a_u[..., j, i], S: a_v[..., j - 1, i], N: a_v[..., j, i]}


# ---------------------------------------------------------------------------
# the mesh
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("form", [2, 1])
def test_thickness_of_cells_and_sides(tmp_path, form):
    """The two transforms of ``set_depth.F``, and the plain mean of ``set_massflux.F`` for the sides.
    Mutants: form 1 for 2; the layers not turned round; the side from the mean depth."""
    c = _case(form=form)
    make(tmp_path / "a.nc", c, *_fields(c))
    mesh, _, _ = _open(tmp_path / "a.nc")
    s, z, (j, i) = mesh.sides, mesh.sides.vertical, _cells(mesh, c)
    Hz = c.Hz()[::-1]
    assert mesh.vertical_coord == "terrain" and s.n_wet == 20 - 2
    np.testing.assert_allclose(z.cell_h[:, :s.n_wet], Hz[:, j, i], rtol=1e-12)
    np.testing.assert_allclose(z.cell_h.sum(0)[:s.n_wet], H[j, i], rtol=1e-12)
    for side, want in _on_cells(mesh, c, 0.5 * (Hz[:, :, 1:] + Hz[:, :, :-1]), 0.5 * (Hz[:, 1:] + Hz[:, :-1])).items():
        ids = s.cell_sides[:s.n_wet, side]
        on = ~s.closed_sides[ids]
        np.testing.assert_allclose(z.side_h[:, ids[on]], want[:, on], rtol=1e-12)


def test_the_transforms_by_hand():
    """One column of 100 m with hc = 20 m and one interface, C = -0.3 at s = -0.5.  Form 1:
    20 (-0.5 + 0.3) - 0.3 100 = -34 m; form 2: 100 (-10 - 30) / 120 = -33.33 m."""
    from kelp.readers.roms._grid import Layers
    for form, depth in ((1, 34.0), (2, 100.0 / 3.0)):
        layers = Layers(form, np.array([-1.0, -0.5, 0.0]), np.array([-1.0, -0.3, 0.0]), 20.0)
        np.testing.assert_allclose(layers.thickness(np.array([100.0]))[:, 0], [depth, 100.0 - depth])


def test_measures_and_places(tmp_path):
    """Lengths and areas from ``pm`` and ``pn``, corners from psi or from the rho points.
    Mutants: ``pm`` and ``pn`` exchanged; the outer rho points taken as cells; psi without values used."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c))
    make(tmp_path / "b.nc", c, *_fields(c), change=lambda d: d.drop_vars(["lon_psi", "lat_psi"]))
    mesh, _, _ = _open(tmp_path / "a.nc")
    s, (j, i) = mesh.sides, _cells(mesh, c)
    assert (j.min(), j.max(), i.min(), i.max()) == (1, 4, 1, 5)
    wide = _on_cells(mesh, c, 2.0 / (c.pn[:, 1:] + c.pn[:, :-1]), 2.0 / (c.pm[1:] + c.pm[:-1]))
    for side, want in wide.items():
        np.testing.assert_allclose(s.side_width[s.cell_sides[:s.n_wet, side]], want, rtol=1e-12)
    np.testing.assert_allclose(s.cell_area[:s.n_wet], (1.0 / (c.pm * c.pn))[j, i], rtol=1e-12)
    # some archives hold psi without values, 0 everywhere
    make(tmp_path / "zero.nc", c, *_fields(c), change=lambda d: d.assign(
        lon_psi=0.0 * d["lon_psi"], lat_psi=0.0 * d["lat_psi"]))
    for file in ("b.nc", "zero.nc"):
        other = load_run_mesh(Reader, _config(tmp_path / file))
        for name in ("nodes_lon", "nodes_lat"):
            np.testing.assert_allclose(getattr(other, name), getattr(mesh, name), atol=1e-12)


def test_corners_across_the_date_line(tmp_path):
    """Mutant: the plain mean of 179.99 and -179.99."""
    c = _case(west=179.95)
    lon = (c.rho[0] + 180.0) % 360.0 - 180.0
    make(tmp_path / "a.nc", c, *_fields(c), family="croco",
         change=lambda d: d.assign(lon_rho=(d.lon_rho.dims, lon)))
    mesh = load_run_mesh(Reader, _config(tmp_path / "a.nc"))
    want = (c.lon_psi[0] + 180.0) % 360.0 - 180.0
    assert set(np.round(mesh.nodes_lon, 6)) <= set(np.round(want, 6))


def test_corners_of_a_grid_around_the_earth(tmp_path):
    """Longitudes 0 to 360 in a file without psi.  Mutant: all of them turned near the first one."""
    h = np.full((5, 362), 40.0)
    c = Case(h, np.ones_like(h, int), west=0.0, d=(1.0, 0.1), K=2)
    zero = [np.zeros((1, *s)) for s in ((2, 5, 361), (2, 4, 362), (5, 362))]
    make(tmp_path / "a.nc", c, *zero, family="croco", change=lambda d: d.assign(lon_rho=d.lon_rho % 360.0))
    mesh = load_run_mesh(Reader, _config(tmp_path / "a.nc"))
    np.testing.assert_allclose(np.unique(np.round(mesh.nodes_lon % 360.0, 6)), np.unique(np.round(c.lon_psi[0] % 360.0, 6)))


def test_the_four_families_give_the_same_run(tmp_path):
    """Names, dimensions, variables or attributes, fill value or 0 on land, with and without
    ``Vtransform``: the same mesh and record.  Mutants: a name missing (``sc_w``, attributes);
    1e37 or NaN left on a closed side."""
    c = _case()
    u, v, zeta = _fields(c)
    want = None
    for family in ("rutgers", "ucla", "croco", "agrif"):
        make(tmp_path / f"{family}.nc", c, u, v, zeta, family=family)
        options = {"vertical_transform": 2} if family == "ucla" else {}
        mesh, ds, mode = _open(tmp_path / f"{family}.nc", **options)
        vel, s = Reader.read_velocities(ds, 0, mesh, mode), mesh.sides
        got = (mesh.nodes_lon, mesh.nodes_lat, mesh.elem_nodes, s.cell_sides, s.closed_sides, s.side_width,
               s.vertical.cell_h, s.vertical.side_h, vel.u, vel.w, vel.stretch)
        want = got if want is None else want
        assert np.isfinite(vel.u).all() and (vel.u[:, s.closed_sides] == 0).all() and s.closed_sides.any()
        for a, b in zip(got, want):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)


def test_a_grid_file_beside_the_history(tmp_path):
    """A grid file has no layers: they come from the first file of the speeds.
    Mutant: only ``mesh.meshpath`` read."""
    c = _case()
    fields = _fields(c)
    static = ["h", "pm", "pn", "mask_rho", "lon_rho", "lat_rho"]
    make(tmp_path / "grid.nc", c, *fields, change=lambda d: d[static].drop_vars("ocean_time", errors="ignore"))
    make(tmp_path / "run.nc", c, *fields)
    a, b = (_open(tmp_path / name, data=str(tmp_path / "run.nc"))[0] for name in ("grid.nc", "run.nc"))
    np.testing.assert_array_equal(a.sides.vertical.side_h, b.sides.vertical.side_h)
    np.testing.assert_array_equal(a.sides.closed_sides, b.sides.closed_sides)


# ---------------------------------------------------------------------------
# speeds, rivers, W
# ---------------------------------------------------------------------------

def test_speeds_on_their_sides(tmp_path):
    """Every speed is its own number: layer, row and column.  At rest (zeta = 0) the reader gives it
    unchanged.  Mutants: u shifted by one column against rho; the layers not turned round."""
    c = _case(rivers=[])
    (ny, nx), k = H.shape, np.arange(c.K)[:, None, None]
    u = 1.0 + k + 0.1 * np.arange(ny)[:, None] + 0.01 * np.arange(nx - 1)
    v = -1.0 - k - 0.1 * np.arange(ny - 1)[:, None] - 0.01 * np.arange(nx)
    make(tmp_path / "a.nc", c, u[None], v[None], np.zeros((1, ny, nx)))
    mesh, ds, mode = _open(tmp_path / "a.nc")
    got, s = Reader.read_velocities(ds, 0, mesh, mode).u, mesh.sides
    open_ = _on_cells(mesh, c, *c.open_sides)
    for side, want in _on_cells(mesh, c, u, v).items():
        ids = s.cell_sides[:s.n_wet, side]
        np.testing.assert_array_equal(s.closed_sides[ids], ~open_[side])
        np.testing.assert_allclose(got[:, ids], np.where(open_[side], want, 0.0), rtol=1e-6)


def test_w_of_the_model(tmp_path):
    """W over a slope with a moving surface, rivers and open edges, against ``omega.F``, and the
    motion of the surface before it is closed.  Mutants: J left out; the river sides closed; a side
    at the edge or at a river with the surface of its one cell alone."""
    from kelp.readers._sides import w_from_side_fluxes
    c = _case()
    u, v, zeta = _fields(c, 2)
    make(tmp_path / "a.nc", c, u, v, zeta)
    mesh, ds, mode = _open(tmp_path / "a.nc")
    n, (j, i) = mesh.sides.n_wet, _cells(mesh, c)
    for t in (0, 1):
        vel = Reader.read_velocities(ds, t, mesh, mode)
        want = c.model_w(u[t], v[t], zeta[t])[:, j - 1, i - 1]
        size = np.abs(want).max()
        np.testing.assert_allclose(vel.w[:, :n], want, atol=1e-6 * size)
        np.testing.assert_array_equal(vel.w[0], 0.0)
        np.testing.assert_allclose(vel.stretch[:n], (1.0 + zeta[t] / H)[j, i], rtol=1e-6)
        rise = c.rise(u[t], v[t], zeta[t])[j - 1, i - 1]
        np.testing.assert_allclose(-w_from_side_fluxes(vel.u, mesh.sides)[0, :n], rise, atol=1e-6 * size)


def test_rivers(tmp_path):
    """A side of land with a speed in the first record is open, with no land cell behind it; the
    others are coast.  Mutant: closed sides from the mask alone."""
    c = _case()
    u, v, zeta = _fields(c)
    make(tmp_path / "a.nc", c, u, v, zeta)
    mesh, _, _ = _open(tmp_path / "a.nc")
    s, (j, i) = mesh.sides, _cells(mesh, c)
    for cell, side in (((2, 4), W), ((3, 1), W), ((3, 5), N)):
        e = int(np.flatnonzero((j == cell[0]) & (i == cell[1]))[0])
        assert not s.closed_sides[s.cell_sides[e, side]]
    make(tmp_path / "b.nc", _case(rivers=[]), u, v, zeta)
    dry, _, _ = _open(tmp_path / "b.nc")
    assert int(dry.sides.closed_sides.sum()) == int(s.closed_sides.sum()) + 3
    assert dry.n_elements == mesh.n_elements + 2            # land [2, 3] and [4, 5]
    assert "rivers: 3 sides of land with a flow" in Reader.mesh_layout(mesh)
    assert "rivers" not in Reader.mesh_layout(dry)
    assert "open edges: east (3 sides), north (4 sides)" in Reader.mesh_layout(dry)


def test_a_river_that_begins_after_the_first_record(tmp_path):
    """A run from rest writes its first record without a flow.  Mutant: the first record alone."""
    c = _case()
    u, v, zeta = _fields(c, 3)
    u[0] = v[0] = 0.0
    make(tmp_path / "a.nc", c, u, v, zeta, family="croco")
    assert "rivers: 3 sides" in Reader.mesh_layout(load_run_mesh(Reader, _config(tmp_path / "a.nc")))


def test_a_river_that_no_record_looked_at_shows(tmp_path):
    """Records in one file or in two are looked at alike; water through a wall is refused in the record
    that is read, and a grid file with a flow opens the wall.  Mutants: record 0 of each of several
    files; the grid file not looked at; the check left out of ``read_velocities``."""
    c = _case()
    u, v, zeta = _fields(c, 9)
    river_u, river_v = (np.isin(np.arange(a[0].size), [np.ravel_multi_index((k, j, i), a.shape[1:])
                        for k in range(c.K) for d, j, i in RIVERS if d == name]).reshape(a.shape[1:])
                        for a, name in ((u, "u"), (v, "v")))
    def write(folder, flows, *parts):
        """Water in the rivers in the records ``flows`` alone."""
        folder.mkdir()
        a, b = u.copy(), v.copy()
        for k in set(range(9)) - set(flows):
            a[k][river_u], b[k][river_v] = 0.0, 0.0
        for n, at in enumerate(parts):
            make(folder / f"{n}.nc", c, a[at], b[at], zeta[at], family="croco", times=3600.0 * np.arange(9)[at])
        return str(folder / "*.nc")
    cut = write(tmp_path / "cut", [4], slice(0, 3), slice(3, 9))        # 4 = 9 // 2
    first = tmp_path / "cut" / "0.nc"
    assert "rivers: 3 sides" in Reader.mesh_layout(load_run_mesh(Reader, _config(first, data=cut)))

    late = write(tmp_path / "late", [6], slice(None))                   # 0, 1, 3, 4, 5, 8 are looked at
    mesh, ds, mode = _open(tmp_path / "late" / "0.nc")
    assert "rivers" not in Reader.mesh_layout(mesh)
    Reader.read_velocities(ds, 5, mesh, mode)
    with pytest.raises(ValueError, match="3 sides of land in the record of 2020-01-01T06.*LuvSrc.*one record is enough"):
        Reader.read_velocities(ds, 6, mesh, mode)
    write(tmp_path / "grid", range(9), slice(6, 7))
    assert "rivers: 3 sides" in Reader.mesh_layout(load_run_mesh(Reader, _config(tmp_path / "grid" / "0.nc", data=late)))


# ---------------------------------------------------------------------------
# whole runs
# ---------------------------------------------------------------------------

def _yaml(folder, seeds, *, tag="run", dt=600, n_steps=18, three_d=True, **more):
    """Seeds and configuration of a run in ``folder``; ``more`` are sections."""
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "roms", "meshpath": "a.nc"},
           "data": {"ncinput": "a.nc", "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.zarr"},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    for key, value in more.items():
        raw[key] = {**raw.get(key, {}), **value}
    raw = {s: {k: v for k, v in d.items() if v != "unset"} for s, d in raw.items()}
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _track(path):
    assert kelp(["run", str(path)]) == 0
    return dict(load_trajectories(load_config(str(path)).data.output_path))


def _channel(tmp_path, **more):
    """A flow over a slope with the same transport of every layer on its way, less what raises the
    layer with the surface: nothing passes from layer to layer (``omega.F``: W = 0)."""
    c = Case(h=np.tile(40.0 + 15.0 * np.arange(9), (4, 1)), mask=np.ones((4, 9), int), K=5, south=0.0, **more)
    c.mask[[0, -1]] = 0
    t, w = HOUR * np.arange(5), 2 * np.pi / (8 * HOUR)
    zeta = 3.0 * np.sin(w * t)[:, None, None] * np.ones(c.h.shape)
    rise = 3.0 * w * np.cos(w * t)
    dx, part = 1.0 / c.pm[0, 0], (c.Hz() / c.h)[::-1, 1, 1:-1]          # (K, 7 cells)
    u = np.zeros((5, c.K, 4, 8))
    for k in range(5):
        Hz = c.z_w(zeta[k])[:, 1]
        thick = np.diff(0.5 * (Hz[:, 1:] + Hz[:, :-1]), axis=0)[::-1]
        taken = np.concatenate([np.zeros((c.K, 1)), np.cumsum(rise[k] * dx * part, 1)], 1)
        u[k] = ((60.0 * part[:, :1] - taken) / thick)[:, None]
    make(tmp_path / "a.nc", c, u, np.zeros((5, c.K, 3, 9)), zeta,
         scalars={"temp": np.tile(np.arange(c.K)[:, None, None], (5, 1, 4, 9)).astype(float)})
    return c, t, zeta


def test_a_run_over_a_slope(tmp_path, capsys):
    """``kelp info`` and ``kelp run``: a neutral particle keeps the part of the water column above it
    only where hc = 0; with hc it keeps its layer.  So the depth is that of its layer in the cell it
    is in, with the surface of the moment.  Mutants: J left out; W from the file."""
    c, t, zeta = _channel(tmp_path)
    seeds = [[c.west + 0.01, 0.01, z] for z in (2.0, 15.0, 30.0)]
    path = _yaml(tmp_path, seeds, mode={"sample_vars": ["temp"]})
    assert kelp(["info", str(path)]) == 0
    said = capsys.readouterr().out
    assert "5 layers that follow the bottom (transform 2, hc = 20 m)" in said
    assert "w from the flow through the sides of the cells" in said
    out = _track(path)
    lon = out["lon"]
    assert (lon[:, -1] - c.west > 0.06).all()                       # over several cells
    top = np.concatenate([np.zeros((1, 9)), np.cumsum(c.Hz()[::-1][:, 1], 0)])
    column = np.floor((lon - c.west) / c.d[0]).astype(int) + 1
    level = np.array([np.interp(s[2], top[:, 1], np.arange(6)) for s in seeds])
    J = 1.0 + np.interp(600.0 * np.arange(1, 19), t, zeta[:, 0, 0])[None] / c.h[0][column]
    want = np.array([[np.interp(level[p], np.arange(6), top[:, col]) for col in column[p]]
                     for p in range(3)]) * J
    np.testing.assert_allclose(out["z"], want, rtol=1e-4)
    # linear in depth between the centres of the layers of the cell, whose values are 0 ... 4
    temp = [[np.interp(want[p, n] / J[p, n], 0.5 * (top[1:, col] + top[:-1, col]), np.arange(5))
             for n, col in enumerate(column[p])] for p in range(3)]
    np.testing.assert_allclose(out["temp"], temp, atol=1e-3)
    attrs = xr.open_zarr(tmp_path / "run.zarr", decode_times=False).attrs
    assert attrs["moving_layers"] == "yes" and attrs["side_thickness"] == "layer"


def test_read_ahead_and_the_shared_cache(tmp_path):
    """The same tracks from records read ahead and from the cache on disk."""
    c, _, _ = _channel(tmp_path)
    seeds = [[c.west + 0.01, 0.01, z] for z in (2.0, 30.0)]
    want = _track(_yaml(tmp_path, seeds))
    cache = {"shared_fields_dir": str(tmp_path / "cache"), "shared_fields_generation": "one"}
    for tag, numerics in (("ahead", {"prefetch_size": 2}), ("writes", cache), ("reads", cache)):
        got = _track(_yaml(tmp_path, seeds, tag=tag, numerics=numerics))
        for name in ("lon", "lat", "z"):
            np.testing.assert_array_equal(got[name], want[name])
    assert [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


def test_a_2d_run_takes_the_top_layer(tmp_path):
    """Without the vertical: no ``Vtransform``, no zeta, cells that fall dry.
    Mutants: the bottom layer; the vertical read in 2-D."""
    c = _case(rivers=[])
    u, v, zeta = _fields(c, 2)

    def cut(d):
        return d.drop_vars(["Vtransform", "zeta", "Cs_w"]).assign_attrs(CPP_options="WET_DRY, MASKING")
    make(tmp_path / "a.nc", c, u, v, zeta, change=cut, scalars={"temp": np.tile(
        np.arange(c.K, dtype=float)[:, None, None], (2, 1, *H.shape))})
    mesh, ds, mode = _open(tmp_path / "a.nc", three_d=False, mode={"sample_vars": ["temp"]})
    vel = Reader.read_velocities(ds, 0, mesh, mode, sample_vars=["temp"])
    n = mesh.sides.n_wet
    assert mesh.sides.vertical is None and vel.w is None and vel.stretch is None
    ids = mesh.sides.cell_sides[:n, E]
    np.testing.assert_allclose(vel.u[ids], _on_cells(mesh, c, np.where(c.open_sides[0], u[0, 0], 0), v[0, 0])[E], rtol=1e-6)
    np.testing.assert_array_equal(vel.scalars["temp"][:n], 0.0)
    out = _track(_yaml(tmp_path, [[c.west + 0.01, 50.005, 0.0]], n_steps=2, three_d=False))
    assert out["lon"].shape == (1, 2)


# ---------------------------------------------------------------------------
# the clock
# ---------------------------------------------------------------------------

def test_a_clock_without_a_date(tmp_path):
    """Seconds stay numbers; ``mesh.time_origin`` gives the date, and is refused where the files hold
    one.  Mutant: the key not handed to the opening."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c, 2), family="agrif", times=[HOUR, 2 * HOUR])
    np.testing.assert_array_equal(_open(tmp_path / "a.nc")[1]["time"], [HOUR, 2 * HOUR])
    time = _open(tmp_path / "a.nc", time_origin="2019-03-01")[1]["time"].values
    np.testing.assert_array_equal(time, np.array(["2019-03-01T01", "2019-03-01T02"], "M8[ns]"))
    make(tmp_path / "b.nc", c, *_fields(c, 2))
    with pytest.raises(ValueError, match=r"the files hold dates .*remove mesh\.time_origin"):
        _open(tmp_path / "b.nc", time_origin="2019-03-01")


@pytest.mark.parametrize("split", [((0, 1, 2), (2, 3, 4)), ((0, 1), (1,), (1, 2, 3))])
def test_a_record_at_the_end_and_again_at_the_start(tmp_path, split):
    """The last record of a file and the first of the next have one time: taken once, by the run and
    by the clocks of its variables.  Mutant: refused by ``join``."""
    c = _case()
    fields = _fields(c, 5)
    for k, records in enumerate(split):
        make(tmp_path / f"run_{k}.nc", c, *(a[list(records)] for a in fields), times=HOUR * np.array(records),
             scalars={"temp": np.ones((len(records), c.K, *H.shape))})
    config = _config(tmp_path / "run_0.nc", data=str(tmp_path / "run_*.nc"), mode={"sample_vars": ["temp"]})
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    n = max(map(max, split)) + 1
    np.testing.assert_array_equal(ds["time"].dt.hour, np.arange(n))
    assert ds["temp"].sizes["time"] == ds["eta"].sizes["time"] == n
    seen = []
    for _, opener in Reader.variable_files(config, "temp"):
        with opener() as one:
            seen += list(one["time"].dt.hour.values)
    assert seen == list(range(n))


def test_other_overlaps_are_refused(tmp_path):
    """Two records in common are two streams of output."""
    c = _case()
    for k, records in enumerate(((0, 1, 2), (1, 2, 3))):
        make(tmp_path / f"run_{k}.nc", c, *_fields(c, 3), times=HOUR * np.array(records))
    with pytest.raises(ValueError, match="do not increase"):
        _open(tmp_path / "run_0.nc", data=str(tmp_path / "run_*.nc"))


def test_stamps_of_averages_lie_at_the_centre(tmp_path, capsys):
    """``set_avg.F`` stamps a mean at the centre of its window: 'instant' is right for both kinds of
    files, 'mean' would move the records.  Mutant: the declaration without ``stamps_centred``."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c, 2))
    seeds = [[c.west + 0.01, 50.005, 1.0]]

    def told(averaging):
        path = _yaml(tmp_path, seeds, data={"time_averaging": averaging})
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            assert kelp(["info", str(path)]) == 0
        said = capsys.readouterr()
        return " ".join(str(w.message) for w in seen) + said.out + said.err
    assert "are means" not in told("instant")
    said = told("mean")
    assert "placed half a window early. Set data.time_averaging: instant" in said
    assert "time_stamp" not in said
    assert "assuming 'instant'" in told("unset")


def test_one_record_taken_as_a_mean(tmp_path, capsys):
    """A single record is not moved, but the value stays wrong for the next files.  Mutant: warned
    only of several records."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c, 1))
    path = _yaml(tmp_path, [[c.west + 0.01, 50.005, 1.0]], data={"time_averaging": "mean"})
    assert kelp(["info", str(path)]) == 0
    err = capsys.readouterr().err
    assert "stays at its stamp" in err and "Set data.time_averaging: instant" in err


def test_files_in_local_time(tmp_path, capsys):
    """The clock of the files is taken as UTC; ``data.time_offset`` turns another one into it, as
    ``docs/roms/files.md`` says."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c, 2))
    path = _yaml(tmp_path, [[c.west + 0.01, 50.005, 1.0]], data={
        "time_averaging": "unset", "time_stamp": "instant", "time_window": "1 h", "time_offset": "+7 h"})
    assert kelp(["info", str(path)]) == 0
    assert "Run:               2020-01-01 07:00:00 -> " in capsys.readouterr().out


# ---------------------------------------------------------------------------
# scalars and refusals
# ---------------------------------------------------------------------------

def test_scalars_of_the_cells(tmp_path):
    """The number of layer, row and column; NaN on land.  Mutant: the cells of the raster of corners
    taken for rho points."""
    c = _case(rivers=[])
    ny, nx = H.shape
    temp = 100.0 * np.arange(c.K)[:, None, None] + 10.0 * np.arange(ny)[:, None] + np.arange(nx)
    make(tmp_path / "a.nc", c, *_fields(c), scalars={"temp": temp[None], "Pair": temp[None, 0]})
    mesh, ds, mode = _open(tmp_path / "a.nc", mode={"sample_vars": ["temp", "Pair"]})
    got, n, (j, i) = Reader.read_scalar_fields(ds, 0, mesh, ["temp", "Pair"], mode), mesh.sides.n_wet, _cells(mesh, c)
    np.testing.assert_array_equal(got["temp"][:, :n], temp[:, j, i])
    np.testing.assert_array_equal(got["Pair"][:n], temp[0, j, i])
    assert np.isnan(got["temp"][:, n:]).all() and mesh.n_elements > n


def _refused(folder, capsys, *texts, family="rutgers", change=None, scalars=None, more=None, **sections):
    """``kelp info`` and ``kelp run`` refuse, before any output, with the texts."""
    c = _case(**(more or {}))
    make(folder / "a.nc", c, *_fields(c, 2), family=family, change=change, scalars=scalars)
    path = _yaml(folder, [[c.west + 0.01, 50.005, 1.0]], **sections)
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    with refusal(Exception) as err:
        kelp(["run", str(path)])
    for text in texts:
        assert text in said, said
        assert text in str(err.value)
    assert not (folder / "run.zarr").exists()
    return said


def test_the_transform_is_never_guessed(tmp_path, capsys):
    """Mutant: 2 taken without a word."""
    _refused(tmp_path, capsys, "the files do not say which transform", "set mesh.vertical_transform: 2",
             family="ucla")


def test_a_transform_against_the_files_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "mesh.vertical_transform is 1, the files say 2; remove the key",
             mesh={"vertical_transform": 1})


def test_the_wrong_transform_of_shallow_water(tmp_path, capsys):
    """Form 1 needs hc below the least depth."""
    _refused(tmp_path, capsys, " of them in the water) have layers without a thickness above 0", family="ucla", more={"hc": 200.0},
             mesh={"vertical_transform": 1})


def test_no_layers_in_the_files(tmp_path, capsys):
    _refused(tmp_path, capsys, "Cs_w and hc is neither a variable nor an attribute",
             change=lambda d: d.drop_vars(["Cs_w", "hc"]))


def test_a_box_in_metres_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "only x_rho in metres: such a box has no place on the Earth", family="croco",
             change=lambda d: d.rename(lon_rho="x_rho", lat_rho="y_rho"))


def test_history_files_without_coordinates_ask_for_the_grid_file(tmp_path, capsys):
    """As CROCO writes them: neither places nor depths; the text names the way out."""
    _refused(tmp_path, capsys, "give the grid file of the run as mesh.meshpath", family="croco",
             change=lambda d: d.drop_vars(["lon_rho", "lat_rho"]))


def test_cells_that_fall_dry_are_refused(tmp_path, capsys):
    """Told by the mask in the file; by the options of the model in the next test."""
    _refused(tmp_path, capsys, "cells that can fall dry (WET_DRY)",
             change=lambda d: d.assign(wetdry_mask_rho=d.zeta))


@pytest.mark.parametrize("attrs, text", [
    ({"CPP_options": "MYRUN, WET_DRY, UV_ADV"}, "cells that can fall dry (WET_DRY)"),
    ({"CPP-options": "REGIONAL MPI NBQ NBQ_MASS"}, "NBQ_MASS: the thickness of the layers holds the density")])
def test_options_of_the_model_are_refused(tmp_path, capsys, attrs, text):
    """Mutant: the options not split at commas or blanks."""
    _refused(tmp_path, capsys, text, change=lambda d: d.assign_attrs(attrs))


def test_an_option_that_was_off_is_not_refused(tmp_path):
    """``!WET_DRY`` in the list of the model means undefined."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c), change=lambda d: d.assign_attrs(CPP_options="A, !WET_DRY"))
    _open(tmp_path / "a.nc")


def test_an_ice_shelf_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "an ice shelf (zice)", change=lambda d: d.assign(zice=0 * d.h - 5.0))


def test_a_moving_bed_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "the bed moves in this run", change=lambda d: d.assign(bath=d.zeta))


def test_no_surface_height_is_refused(tmp_path, capsys):
    """Mutant: the layers at rest without a word."""
    _refused(tmp_path, capsys, "a 3-D run needs the sea surface height", "zeta is not in the files",
             change=lambda d: d.drop_vars("zeta"))


def test_the_w_of_the_file_is_refused(tmp_path, capsys):
    """``w`` holds the motion along the sloping layers; ``omega`` is computed."""
    _refused(tmp_path, capsys, "mesh.type roms does not support mode.var_w", mode={"var_w": "w"},
             scalars={"w": np.zeros((2, 5, *H.shape))})


def test_statistics_of_w_are_refused(tmp_path, capsys):
    """The layers move with the surface, and ``mesh.moving_layers`` is no option of this reader: the
    text does not send there.  Mutant: one text for every reader -> red."""
    said = _refused(tmp_path, capsys, "w is refused where the layers move", statistics={
        "quantities": {"w": {"quantum": 1e-9, "max": 0.1}},
        "items": [{"name": "up", "type": "sums", "by": [], "quantities": ["w"]}]})
    assert "moving_layers" not in said


def test_a_file_of_w_is_refused(tmp_path, capsys):
    """A key that is refused is no file that cannot be read.  Mutant: one beginning for both."""
    said = _refused(tmp_path, capsys, "data.ncinput_w is not used by mesh.type roms", data={"ncinput_w": "a.nc"})
    assert said.startswith("error: data.ncinput_w is not used")


def test_a_sample_on_the_interfaces_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "AKt ('time', 's_w', 'eta_rho', 'xi_rho') lies on the interfaces",
             mode={"sample_vars": ["AKt"]}, scalars={"AKt": np.zeros((2, 5, *H.shape))})


def test_a_layer_of_the_files_is_refused(tmp_path, capsys):
    """Layer 0 of the model lies at the bed, the run would take the top one.  Mutant: 0 accepted."""
    _refused(tmp_path, capsys, "does not support mode.sigma_layer",
             mode={"Fdrift2D": True, "Fdrift3D": False, "sigma_layer": 0})


def _many(d):
    """A file with the parameters of a model run, as ROMS writes it."""
    return d.assign({f"par{k}": ((), float(k)) for k in range(40)})


def test_a_speed_that_is_not_there(tmp_path, capsys):
    """The remedy is ``u`` of the files.  Mutant: ``given`` not told from the usual name."""
    _refused(tmp_path, capsys, "mode.var_u: u_eastward is not in the files. They hold u, the speed of the model",
             "remove mode.var_u", mode={"var_u": "u_eastward"}, change=_many)


def test_a_message_names_few_variables(tmp_path, capsys):
    """Those of the same place first, at most 15.  Mutants: all names; the order of the files."""
    c = _case()
    w = np.zeros((2, c.K + 1, *H.shape))
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(), two.mkdir()
    _refused(one, capsys, "AKt is not in the files of data.ncinput, which hold w, AKs, u, ", " more; take AKs",
             scalars={"temp": w[:, 1:], "w": w, "AKs": w}, change=_many,
             numerics={"diffusion": {**AZ["diffusion"], "var_az": "AKt"}})
    _refused(two, capsys, "u is not in the files, which hold ubar, ", " more; set mode.var_u",
             change=lambda d: _many(d.assign(ubar=d.u[:, 0])).rename(u="speed_x").drop_vars("speed_x"))


def test_the_mixing_of_momentum_is_told(tmp_path, capsys):
    """The line of ``kelp info`` names the variable, with a module too.
    Mutants: the name alone looked at; no word on what to take; the line of the column step without it."""
    c = _case()
    az = np.full((2, c.K + 1, *H.shape), 0.01)
    label = {"long_name": "time-averaged vertical viscosity coefficient"}

    def told(var_az, change=None, line="in each step, A_z = {}\n", **sections):
        folder = tmp_path / f"{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        make(folder / "a.nc", c, *_fields(c, 2), scalars={"AKs": az, "AKv": az, "Akmix": az}, change=change)
        path = _yaml(folder, [[c.west + 0.01, 50.005, 1.0]],
                     numerics={"diffusion": {**AZ["diffusion"], "var_az": var_az}}, **sections)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            assert kelp(["info", str(path)]) == 0
        assert line.format(var_az) in capsys.readouterr().out
        return [str(w.message) for w in seen if "viscosity" in str(w.message)]
    assert told("AKs") == [] == told("Akmix")
    assert told("AKs", line="the A_z kick (A_z = {}) and 1 vertical velocity term", modules={
        "buoyancy": {"w_sink": {"source": "constant", "value": 0.001}, "surface_outcome": "clamp_alive",
                     "bed_outcome": "clamp_alive"}}) == []
    text, = told("AKv")
    assert "take AKs" in text and "AKt" not in text
    assert len(told("Akmix", lambda d: d.assign(Akmix=d.Akmix.assign_attrs(label)))) == 1


def test_speeds_at_the_rho_points_are_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "do not lie between the rho points", mode={"var_u": "u_eastward"},
             scalars={"u_eastward": np.zeros((2, 4, *H.shape))})


def test_the_grid_of_another_run_is_refused(tmp_path, capsys):
    """The depths differ by 3 m.  Mutant: the depths not compared."""
    c = _case(h=H + 3.0)
    make(tmp_path / "other.nc", c, *_fields(c))
    _refused(tmp_path, capsys, "the depths h of data.ncinput", "are not the same (up to 3 m apart)",
             mesh={"meshpath": "other.nc"})


AZ = {"diffusion": {"enabled": True, "kh_zonal": 0.0, "kh_meridional": 0.0, "az_enabled": True, "var_az": "AKs"}}


@pytest.mark.parametrize("beside", [False, True], ids=["one file", "scalars"])
def test_a_diffusivity_from_the_files(tmp_path, beside):
    """AKs at the interfaces, the top one first, 0 at the floor; also from files of its own.  Where it
    is 0, at the second interface of still water, no particle passes.
    Mutants: the levels as the files have them; the cells of the raster of corners."""
    c, rng = _case(rivers=[]), np.random.default_rng(8)
    u, v, _ = _fields(c, 3)
    zeta = 4.0 * rng.normal(size=(3, 1, 1)) * np.ones(H.shape)
    az = rng.uniform(0.01, 0.05, (3, c.K + 1, *H.shape))
    az[:, 2] = 0.0
    fields = {"AKs": az}
    make(tmp_path / "a.nc", c, 0 * u, 0 * v, zeta, scalars={} if beside else fields)
    if beside:
        make(tmp_path / "b.nc", c, 0 * u, 0 * v, zeta, scalars=fields, grid=False)
    more = {"data": {"ncinput_scalars": "b.nc"}} if beside else {}
    jj, ii = np.nonzero(MASK[1:-1, 1:-1])
    place = np.repeat(np.arange(jj.size), 30)
    j, i = jj[place] + 1, ii[place] + 1
    top = np.concatenate([np.zeros((1, *H.shape)), np.cumsum(c.Hz()[::-1], 0)])
    J = 1.0 + zeta[0, 0, 0] / H[j, i]
    z = rng.random(j.size) * H[j, i] * J
    seeds = np.column_stack([c.west + (i - 0.5) * c.d[0], c.south + (j - 0.5) * c.d[1], z])
    path = _yaml(tmp_path, seeds, n_steps=12, numerics=AZ, **more)

    config = load_config(str(path))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    got = Reader.read_velocities(ds, 1, mesh, config.mode, diffusion=config.numerics.diffusion).az
    n, (cj, ci) = mesh.sides.n_wet, _cells(mesh, c)
    np.testing.assert_allclose(got[:-1, :n], az[1, :-1, cj, ci].T, rtol=1e-6)
    assert not got[-1].any() and not got[:, n:].any() and got.shape == (c.K + 1, mesh.n_elements)

    out = _track(path)
    now = 1.0 + np.interp(600.0 * np.arange(1, 13), HOUR * np.arange(3), zeta[:, 0, 0]) / H[j, i][:, None]
    part = out["z"] / now
    above = z / J < top[2, j, i]
    assert (np.abs(part[:, -1] - z / J) > 0.5).mean() > 0.8 and 50 < above.sum() < above.size - 50
    np.testing.assert_array_equal(part < top[2, j, i][:, None], np.repeat(above[:, None], 12, 1))
    assert (part > 0.0).all() and (part < H[j, i][:, None]).all()


@pytest.mark.parametrize("name, text", [
    ("temp", "temp ('time', 's_rho', 'eta_rho', 'xi_rho') (2, 4, 6, 7) does not lie on the interfaces"),
    ("AKx", "AKx is not in the files of data.ncinput, which hold")])
def test_a_diffusivity_that_is_none(tmp_path, capsys, name, text):
    _refused(tmp_path, capsys, "diffusion.var_az", text, scalars={"temp": np.ones((2, 4, *H.shape))},
             numerics={"diffusion": {**AZ["diffusion"], "var_az": name}})


def test_a_sampled_variable_is_no_diffusivity(tmp_path, capsys):
    """Red where a variable that is sampled too is taken from the middles of the layers."""
    _refused(tmp_path, capsys, "diffusion.var_az", "does not lie on the interfaces",
             scalars={"temp": np.ones((2, 4, *H.shape))}, mode={"sample_vars": ["temp"]},
             numerics={"diffusion": {**AZ["diffusion"], "var_az": "temp"}})


def test_a_periodic_model_is_told(tmp_path):
    """Its edges are open; the line on the layout says it."""
    c = _case()
    make(tmp_path / "a.nc", c, *_fields(c), change=lambda d: d.assign_attrs({"CPP-options": "EW_PERIODIC MPI"}))
    assert "periodic in the model, its edges taken as open" in Reader.mesh_layout(_open(tmp_path / "a.nc")[0])


def test_a_surface_below_the_floor_is_refused(tmp_path):
    """Named with its record and place."""
    c = _case()
    u, v, zeta = _fields(c, 2)
    zeta[1, 1, 1] = -H[1, 1] - 1.0
    make(tmp_path / "a.nc", c, u, v, zeta)
    with pytest.raises(ValueError, match=r"in 1 cells of the record of 2020-01-01T01.*at 5\.0100, 50\.0050"):
        _open(tmp_path / "a.nc")
