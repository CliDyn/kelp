"""The MOM6 reader (``mesh.type: mom6``) on synthetic output files.

The files come from ``tests/_mom6_files.py``, which knows nothing of the reader.  Each test names in its
docstring the change of the source (mutant) that turns it red.
"""
import warnings

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, averaging_warnings, load_run_mesh
from kelp.readers.mom6.reader import Mom6Reader as Reader
from kelp.writers import load_trajectories
from tests._mom6_files import LAYOUTS, R, RHO, Case, write

ZW = np.array([0.0, 10.0, 30.0, 60.0])
#: land all around, floors in every level
FLOOR = np.zeros((6, 7))
FLOOR[1:-1, 1:-1] = [[60.0, 60.0, 45.0, 28.0, 12.0], [60.0, 52.0, 45.0, 60.0, 28.0],
                     [28.0, 45.0, 60.0, 60.0, 45.0], [60.0, 60.0, 12.0, 45.0, 60.0]]


def _speeds(c, nt=1, seed=3):
    (ny, nx), K, rng = c.depth.shape, c.zw.size - 1, np.random.default_rng(seed)
    return 0.2 * rng.normal(size=(nt, K, ny, nx + 1)), 0.2 * rng.normal(size=(nt, K, ny + 1, nx))


def _eta(c, nt=1, seed=4):
    return np.where(c.depth > 0, np.random.default_rng(seed).uniform(-1.0, 1.0, (nt, *c.depth.shape)), 0.0)


def _open(static, out, *, three_d=True, rho0=RHO, mode=None, data=None, warn=False):
    """``(mesh, dataset, mode)`` as a run opens them."""
    config = AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, **(mode or {})),
                       mesh=MeshConfig(type="mom6", meshpath=str(static), options={"rho0": rho0}),
                       data=DataConfig(ncinput=str(out), time_averaging="instant", **(data or {})))
    with warnings.catch_warnings():
        if not warn:
            warnings.simplefilter("error", RuntimeWarning)
        mesh = load_run_mesh(Reader, config)
        Reader.check_run(mesh, config)
        ds = _open_run_dataset(Reader, mesh, config)
        Reader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


def _cells(mesh, c):
    n = mesh.sides.n_wet
    return (((mesh.elem_center_lat[:n] - c.south) / c.d[1]).astype(int),
            ((mesh.elem_center_lon[:n] - c.west) / c.d[0]).astype(int))


def _through(mesh, u, k, side):
    """Transport (m3/s) of level ``k`` through the ``side`` of every wet cell."""
    s, ids = mesh.sides, mesh.sides.cell_sides[:mesh.sides.n_wet, side]
    return (u[k] * s.side_width * s.vertical.side_thickness(k))[ids]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_cell_gets_the_transports_of_its_own_sides(tmp_path, layout):
    """The column of every side of every cell carries the transport of the model, in the three layouts.
    Mutants: the corners always taken as south-west; the part below the higher floor dropped; ``rho0`` left
    out; the sides of v shifted by a column."""
    c = Case(FLOOR, ZW)
    (u, v), eta = _speeds(c), _eta(c)
    mesh, ds, mode = _open(*write(tmp_path, c, u, v, layout=layout, eta=eta))
    assert ("not symmetric" in Reader.mesh_layout(mesh)) == (layout == "plain")
    j, i = _cells(mesh, c)
    assert len(j) == (FLOOR > 0).sum()
    got = Reader.read_velocities(ds, 0, mesh, mode)
    hu, hv = c.side_h(eta[0])
    mask_u, mask_v = c.masks()
    fu, fv = (u[0] * hu * c.dy_u).sum(0) * mask_u, (v[0] * hv * c.dx_v).sum(0) * mask_v
    for side, want in ((W, fu[j, i]), (E, fu[j, i + 1]), (S, fv[j, i]), (N, fv[j + 1, i])):
        np.testing.assert_allclose(sum(_through(mesh, got.u, k, side) for k in range(3)), want, atol=1e-6)
    np.testing.assert_allclose(got.stretch[:len(j)], 1.0 + eta[0][j, i] / FLOOR[j, i], rtol=1e-12)
    # W by hand: closed at the surface and at the floor, in between the flow through the moving interface
    out = np.stack([_through(mesh, got.u, k, E) - _through(mesh, got.u, k, W) + _through(mesh, got.u, k, N)
                    - _through(mesh, got.u, k, S) for k in range(3)]) / c.area[j, i]
    below = np.cumsum(out[::-1], 0)[::-1]
    floor = FLOOR[j, i]
    for k, top in enumerate(ZW[:3]):
        want = np.where(top < floor, below[k] - (1.0 - top / floor) * below[0], 0.0)
        np.testing.assert_allclose(got.w[k, :len(j)], want, atol=1e-15)


def _two(tmp_path, left, right, flow, **kw):
    """Two cells with the transports ``flow`` (m3/s per level) through the side between them."""
    c = Case(np.array([[0.0, 0, 0, 0], [0, left, right, 0], [0, 0, 0, 0]]), ZW)
    u, v = np.zeros((1, 3, 3, 5)), np.zeros((1, 3, 4, 4))
    h = c.side_h()[0][:, 1, 2]
    u[0, :, 1, 2] = np.asarray(flow) / np.where(h > 0, h, 1.0) / c.dy_u[1, 2]
    mesh, ds, mode = _open(*write(tmp_path, c, u, v, **kw))
    side = mesh.sides.cell_sides[0, E]
    assert side == mesh.sides.cell_sides[1, W]
    s = mesh.sides
    got = Reader.read_velocities(ds, 0, mesh, mode).u[:, side] * s.side_width[side]
    return got, [float(s.vertical.side_thickness(k)[side]) for k in range(s.side_levels[side])]


def test_transport_below_the_higher_floor_by_hand(tmp_path):
    """Cells of 60 and 12 m.  Level 2 is 11 m thick on the side of the model (20 and 2), 2 m on that of the
    mesh, level 3 is 15 m (30 and 0) and 0: 24 m of water are missing, more than the 12 m there are, so what
    they carry is spread over all 12 m.  Mutant: all of it put into the lowest level (49 instead of 5)."""
    speed, h = _two(tmp_path, 60.0, 12.0, [30.0, 11.0, 90.0])
    assert h == [10.0, pytest.approx(2.0)]
    up = 9.0 + 90.0                                 # of level 2 stay 2/11
    np.testing.assert_allclose(speed, [3.0 + up / 12.0, 1.0 + up / 12.0, 0.0])


def test_what_is_missing_little_passes_near_the_floor(tmp_path):
    """Cells of 60 and 45 m: 7.5 m of level 3 are missing, less than its 15 m on the side: levels 1 and 2 keep
    their speeds.  Mutant: spread over the whole column."""
    speed, h = _two(tmp_path, 60.0, 45.0, [30.0, 40.0, 45.0])
    assert h == [10.0, 20.0, 15.0]
    np.testing.assert_allclose(speed, [3.0, 2.0, 3.0])


def test_a_thin_bottom_layer_is_left_out(tmp_path):
    """32 m leave 2 m of the 30 m of level 3: less than a tenth, the cell ends at 30 m; its water keeps the
    transport.  Mutant: ``THIN = 0``."""
    speed, h = _two(tmp_path, 32.0, 32.0, [30.0, 40.0, 6.0])
    assert h == [10.0, 20.0]
    np.testing.assert_allclose(speed, [3.0, 2.0 + 6.0 / 20.0, 0.0])


def test_speeds_give_the_same_as_transports(tmp_path):
    """``uo``, ``vo`` times the thickness of the side now are ``umo / rho0``; the run warns that eddies are
    missing.  Mutant: the thickness at rest."""
    c = Case(FLOOR, ZW)
    (u, v), eta = _speeds(c), _eta(c)
    paths = write(tmp_path, c, u, v, eta=eta, speeds=True)
    a, b = _open(*paths), None
    with pytest.warns(RuntimeWarning, match="the eddy transports of the model are not in them"):
        b = _open(*paths, mode={"var_u": "uo", "var_v": "vo"}, rho0=None, warn=True)
    (one, two) = (Reader.read_velocities(ds, 0, mesh, mode).u for mesh, ds, mode in (a, b))
    assert np.abs(one).max() > 0.1
    np.testing.assert_allclose(two, one, rtol=1e-9, atol=1e-12)


def test_the_open_width_of_a_strait(tmp_path):
    """In a strait narrower than its cell the water passes through the open width of the side, ``dyCuo``, ``dxCvo``.
    Mutant: always ``dyCu``, ``dxCv``."""
    c = Case(FLOOR, ZW)
    u, v = _speeds(c)
    (tmp_path / "strait").mkdir()
    full = write(tmp_path, c, u, v, speeds=True, transports=False)
    a = _open(*full, warn=True, rho0=None)

    def strait(st):
        return st.assign(dyCuo=0.25 * st.dyCu, dxCvo=st.dxCv)
    b = _open(*write(tmp_path / "strait", c, u, v, speeds=True, transports=False, change_static=strait), warn=True, rho0=None)
    (one, two) = (Reader.read_velocities(ds, 0, mesh, mode) for mesh, ds, mode in (a, b))
    for side, share in ((E, 0.25), (N, 1.0)):
        np.testing.assert_allclose(_through(b[0], two.u, 0, side), share * _through(a[0], one.u, 0, side), rtol=1e-9)


def test_a_wrong_density_is_seen_by_the_speeds(tmp_path):
    """Files with transports and speeds tell the density.  Mutant: no comparison."""
    c = Case(FLOOR, ZW)
    paths = write(tmp_path, c, *_speeds(c), speeds=True)
    _open(*paths)
    with pytest.warns(RuntimeWarning, match=r"1\.035 times the speeds uo, vo .* check mesh.rho0 1000"):
        _open(*paths, rho0=1000.0, warn=True)


def test_a_wrong_density_is_seen_where_most_sides_are_closed(tmp_path):
    """A narrow channel along the coast, v = 0.  Mutant: closed sides and sides at rest counted in the median."""
    depth = np.zeros((4, 9))
    depth[1, 1:-1] = 60.0
    c = Case(depth, ZW)
    u, v = _speeds(c)
    paths = write(tmp_path, c, u, 0.0 * v, speeds=True)
    with pytest.warns(RuntimeWarning, match=r"1\.089 times the speeds uo, vo .* check mesh.rho0 950"):
        _open(*paths, rho0=950.0, warn=True)


def test_speeds_on_the_layers_of_the_model_say_nothing_of_the_density(tmp_path):
    """Transports on levels in metres beside speeds on as many layers of the model.  Mutant: the shapes alone
    compared."""
    c = Case(FLOOR, ZW)

    def native(ds):
        own = {n: (("time", "zl", *ds[n].dims[2:]), ds[n].values * np.where(ds[n].values > 1e19, 1.0, 3.0), ds[n].attrs)
               for n in ("uo", "vo")}
        return ds.drop_vars(["uo", "vo"]).assign(own).assign_coords(zl=("zl", [1025.0, 1026.0, 1027.0]))
    _open(*write(tmp_path, c, *_speeds(c), speeds=True, change=native))


@pytest.mark.parametrize("layout, lost", [("symmetric", 0), ("cut", 7), ("plain", 7)])
def test_wet_cells_without_all_corners_are_counted(tmp_path, layout, lost):
    """The first row and column (the last ones of a cut) lie outside the mesh, and the run says how many.
    Mutant: no word."""
    c = Case(np.full((4, 4), 60.0), ZW)
    mesh, _, _ = _open(*write(tmp_path, c, *_speeds(c), layout=layout))
    assert mesh.sides.n_wet == 16 - lost
    said = f"{lost} wet cells at the edge of the files have no side there and are left out"
    assert (said in Reader.mesh_layout(mesh)) == (lost > 0)


def test_layers_at_rest_without_ssh(tmp_path):
    c = Case(FLOOR, ZW)
    paths = write(tmp_path, c, *_speeds(c), change=lambda ds: ds.drop_vars("ssh"))
    with pytest.warns(RuntimeWarning, match="the files hold no ssh: the layers are taken at rest"):
        mesh, ds, mode = _open(*paths, warn=True)
    assert mesh.sides.moving is None and Reader.read_velocities(ds, 0, mesh, mode).stretch is None


def test_open_boundaries_and_walls(tmp_path):
    """At the edge of the grid and at a masked cell the mask of the model decides: water passes where it is 1.
    Mutant: a side of one wet cell always closed."""
    depth = np.full((3, 4), 60.0)
    depth[1, 0] = depth[0, 3] = 0.0
    c = Case(depth, ZW, open_edges=(("u", 1, 1), ("u", 0, 3), ("u", 2, 4)))
    u, v = _speeds(c)
    mesh, ds, mode = _open(*write(tmp_path, c, u, v))
    j, i = _cells(mesh, c)
    got = Reader.read_velocities(ds, 0, mesh, mode).u
    at = {(a, b): e for e, (a, b) in enumerate(zip(j, i))}
    ids, s = mesh.sides.cell_sides, mesh.sides
    np.testing.assert_allclose(got[:, ids[at[1, 1], W]], u[0, :, 1, 1])
    np.testing.assert_allclose(got[:, ids[at[2, 3], E]], u[0, :, 2, 4])
    assert s.closed_sides[ids[at[0, 0], W]] and s.closed_sides[ids[at[0, 1], S]]
    assert not s.closed_sides[ids[at[1, 1], W]] and "3 open sides at the edge" in Reader.mesh_layout(mesh)
    # no land cell stands behind the open boundaries, west and east
    n = s.n_wet
    dry = np.c_[mesh.elem_center_lon[n:], mesh.elem_center_lat[n:]]
    for behind in ([5.1, 50.15], [5.7, 50.05]):
        assert not (np.abs(dry - behind) < 1e-6).all(axis=1).any()


def test_the_open_boundary_in_the_south(tmp_path):
    """No land cell stands behind it.  Mutant: the ring of land closed there."""
    c = Case(np.full((3, 4), 60.0), ZW, open_edges=(("v", 1, 1),))
    c.depth[0] = 0.0
    mesh, _, _ = _open(*write(tmp_path, c, *_speeds(c)))
    n = mesh.sides.n_wet
    dry = np.c_[mesh.elem_center_lon[n:], mesh.elem_center_lat[n:]]
    there = [(np.abs(dry - [5.1 + 0.2 * i, 50.05]) < 1e-6).all(axis=1).any() for i in range(4)]
    assert there == [True, False, True, True]


def test_water_below_the_floor_at_an_open_boundary(tmp_path):
    """The one cell there has no water in level 3, the file has a transport: it passes above the floor.  Mutant: the
    thickness of the lowest level not used where none is missing."""
    c = Case(np.pad(np.full((1, 3), 28.0), 1), ZW, open_edges=(("u", 1, 1),))
    u, v = _speeds(c)
    c.depth[0, 0] = 60.0
    static, out = write(tmp_path, c, u, v)
    with xr.open_dataset(out, decode_cf=False) as ds:
        ds = ds.load()
    q = RHO * np.array([1.0e4, 2.0e4, 3.0e4])
    ds["umo"][0, :, 1, 1] = q
    ds.to_netcdf(tmp_path / "deep.nc")
    mesh, ds, mode = _open(static, tmp_path / "deep.nc")
    j, i = _cells(mesh, c)
    e = np.flatnonzero((j == 1) & (i == 1))[0]
    got = [_through(mesh, Reader.read_velocities(ds, 0, mesh, mode).u, k, W)[e] for k in range(3)]
    np.testing.assert_allclose(got, [1.0e4, 5.0e4, 0.0], rtol=1e-9)


def test_the_mask_of_the_static_file(tmp_path):
    """A cell with a depth and wet = 0 is land.  Mutant: the mask not read."""
    c = Case(FLOOR.copy(), ZW)
    c.depth[2, 3] = 0.0

    def deep(ds):
        ds["deptho"][2, 3] = 45.0
        return ds
    mesh, _, _ = _open(*write(tmp_path, c, *_speeds(c), change_static=deep))
    assert mesh.sides.n_wet == (c.depth > 0).sum()


def _bounds(ds):
    t = ds["time"].values
    ds["time_bnds"] = (("time", "nv"), np.c_[t - 10.0, t])
    ds["time"].attrs["bounds"] = "time_bnds"
    return ds


def test_means_stamped_at_the_end_need_no_warning(tmp_path):
    """The bounds of the files say it.  Mutants: the bounds not handed on; no files named."""
    c = Case(FLOOR, ZW)
    static, out = write(tmp_path, c, *_speeds(c, 3), times=[10.0, 20.0, 30.0], change=_bounds)
    _, _, _ = _open(static, out)
    config = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
                       mesh=MeshConfig(type="mom6", meshpath=str(static)),
                       data=DataConfig(ncinput=str(out), time_averaging="mean"))
    (_, opener), = Reader.variable_files(config, "u")
    with opener() as ds:
        assert "time_bnds" in ds and "umo" in ds
    mesh = load_run_mesh(Reader, config)
    texts = [text for text, _ in averaging_warnings(config, _open_run_dataset(Reader, mesh, config))]
    assert not any("CENTRE" in text for text in texts)


def test_without_a_time_key_the_advice_names_the_stamp(tmp_path):
    """The advice to set ``instant`` led to the next warning, that means are taken as snapshots."""
    c = Case(FLOOR, ZW)
    static, out = write(tmp_path, c, *_speeds(c, 3), times=[10.0, 20.0, 30.0])
    config = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
                       mesh=MeshConfig(type="mom6", meshpath=str(static)), data=DataConfig(ncinput=str(out)))
    mesh = load_run_mesh(Reader, config)
    first = averaging_warnings(config, _open_run_dataset(Reader, mesh, config))[0][0]
    assert "time_averaging is not set" in first and "data.time_stamp: centre and data.time_window" in first


def test_the_files_of_the_velocity_that_is_read(tmp_path):
    """``umo`` without ``vmo`` beside ``uo`` and ``vo``: the run reads ``uo``, and its files are those of ``uo``.
    Mutant: the first name that is there."""
    c = Case(FLOOR, ZW)
    static, out = write(tmp_path, c, *_speeds(c), speeds=True)
    with xr.open_dataset(out, decode_cf=False) as ds:
        ds.load()
    ds[["umo", "ssh"]].to_netcdf(tmp_path / "a.nc")
    ds[["uo", "z_i"]].to_netcdf(tmp_path / "b.nc")
    ds[["vo"]].to_netcdf(tmp_path / "v.nc")
    config = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
                       mesh=MeshConfig(type="mom6", meshpath=str(static)),
                       data=DataConfig(ncinput=[str(tmp_path / "a.nc"), str(tmp_path / "b.nc")],
                                       ncinput_v=str(tmp_path / "v.nc")))
    (path, _), = Reader.variable_files(config, "u")
    assert str(path) == str(tmp_path / "b.nc")


@pytest.mark.parametrize("own", [True, False])
def test_the_surface_in_2d(tmp_path, own):
    """``ssu``, ``ssv`` where the files have them, before the top level of ``uo``, ``vo``.  Mutants: the lowest
    level; the pairs in the other order."""
    c = Case(FLOOR, ZW)
    u, v = _speeds(c)

    def surface(ds):
        for new, old in (("ssu", "uo"), ("ssv", "vo")):
            top = ds[old][:, 0]
            ds[new] = top.where(top > 1e19, 2.0 * top).drop_vars("z_l")
            ds[new].attrs = dict(ds[old].attrs)
        return ds
    paths = write(tmp_path, c, u, v, speeds=True, transports=False, change=surface if own else None)
    mesh, ds, mode = _open(*paths, three_d=False, rho0=None)
    assert ds["u"].attrs["name_in_files"] == ("ssu" if own else "uo")
    j, i = _cells(mesh, c)
    got = Reader.read_velocities(ds, 0, mesh, mode).u[mesh.sides.cell_sides[:len(j), E]]
    np.testing.assert_allclose(got, (2.0 if own else 1.0) * (u[0, 0] * c.masks()[0])[j, i + 1])


def _run(tmp_path, static, out, seeds, name="o", *, dt=3600.0, n_steps=48, **sections):
    np.savetxt(tmp_path / "seeds.dat", np.atleast_2d(seeds), fmt="%.10f")
    cfg = {"mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1.0},
           "numerics": {"dt": dt, "integrator": "rk2", "temporal_interp": True, "output_freq": 1},
           "mesh": {"type": "mom6", "meshpath": str(static), "rho0": RHO},
           "data": {"ncinput": str(out), "inicloud": str(tmp_path / "seeds.dat"),
                    "output_path": str(tmp_path / f"{name}.nc"), "time_averaging": "instant"},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    for key, val in sections.items():
        cfg.setdefault(key, {}).update(val)
    (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
    assert kelp(["run", str(tmp_path / f"{name}.yaml")]) in (0, None)
    return load_trajectories(str(tmp_path / f"{name}.nc"))


def test_a_run_follows_the_flow(tmp_path):
    """An even current of 0.1 m/s to the east over a flat bed, on a calendar without leap days: the particle
    keeps its depth and drifts by speed times time.  With temperature along the track.  Mutant: the transport
    not divided by the width."""
    c = Case(np.pad(np.full((3, 8), 60.0), 1), ZW, open_edges=[("u", j, i) for j in (1, 2, 3) for i in (1, 9)])
    ny, nx = c.depth.shape
    u, v = np.full((2, 3, ny, nx + 1), 0.1), np.zeros((2, 3, ny + 1, nx))
    T = np.broadcast_to(np.array([12.0, 9.0, 6.0])[:, None, None], (2, 3, ny, nx))
    static, out = write(tmp_path, c, u, v, calendar="noleap", scalars={"thetao": T}, times=[0.0, 5.0])
    d = _run(tmp_path, static, out, [5.31, 50.25, 20.0], mode={"sample_vars": ["thetao"]})
    lon = np.asarray(d["lon"])[0]
    want = 5.31 + np.rad2deg(0.1 * 48 * 3600.0 / (R * np.cos(np.deg2rad(50.25))))
    assert lon[-1] == pytest.approx(want, abs=2e-3) and lon[-1] - 5.31 > 0.2
    np.testing.assert_allclose(np.asarray(d["lat"])[0], 50.25, atol=1e-9)
    np.testing.assert_allclose(np.asarray(d["z"])[0], 20.0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(d["thetao"])[0], 9.0, atol=1e-6)


def test_a_grain_is_lifted_off_the_bed(tmp_path):
    """It settles in the slack water of the first two records and is in the water again in the current.
    Mutant: the stress taken from the current of another layer."""
    c = Case(np.pad(np.full((3, 8), 60.0), 1), ZW, open_edges=[("u", j, i) for j in (1, 2, 3) for i in (1, 9)])
    ny, nx = c.depth.shape
    u, v = np.zeros((3, 3, ny, nx + 1)), np.zeros((3, 3, ny + 1, nx))
    u[2, 2] = 0.8                                           # the lowest layer alone
    static, out = write(tmp_path, c, u, v, times=[0.0, 0.25, 0.5])
    d = _run(tmp_path, static, out, [5.7, 50.25, 58.0], dt=600.0, n_steps=60, modules={"buoyancy": {
        "w_sink": {"source": "constant", "value": 1.0e-3}, "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
        "resuspend": {"rate": 1.0, "height": 1.0, "critical_stress": 0.1, "drag_coefficient": 2.5e-3}}})
    status = list(np.asarray(d["status"])[0])
    assert 7 in status and 1 in status[status.index(7):] and 1 not in status[status.index(7):30]


def test_the_layouts_give_the_same_tracks(tmp_path):
    """One basin written in three layouts, over a rough bed with a moving surface.  Mutant: u and v of the
    layout with north-east corners read a row or a column off."""
    c = Case(FLOOR, ZW)
    (u, v), eta = _speeds(c, 2), _eta(c, 2)
    seeds = [[5.3 + 0.2 * k, 50.15 + 0.1 * (k % 4), 5.0 + 4.0 * (k % 2)] for k in range(5)]
    tracks = []
    for layout in LAYOUTS:
        (tmp_path / layout).mkdir()
        paths = write(tmp_path / layout, c, u, v, layout=layout, eta=eta)
        tracks.append(_run(tmp_path / layout, *paths, seeds, dt=1800.0, n_steps=40))
    for name in ("lon", "lat", "z", "status"):
        one = np.asarray(tracks[0][name])
        for other in tracks[1:]:
            np.testing.assert_allclose(np.asarray(other[name]), one, atol=1e-9)
    assert np.ptp(np.asarray(tracks[0]["lon"]), axis=1).max() > 0.02


def _rename(**names):
    return lambda ds: ds.rename(names)


def _as_speeds(ds):
    """The transports under the names and units of speeds."""
    ds = ds.rename(umo="uo", vmo="vo")
    for name in ("uo", "vo"):
        ds[name].attrs["units"] = "m s-1"
    return ds


def _attrs(name, **attrs):
    def change(ds):
        ds[name].attrs.update(attrs)
        return ds
    return change


@pytest.mark.parametrize("change, kw, text", [
    (None, {"rho0": None}, "set mesh.rho0"),
    (_rename(z_l="zl", z_i="zi"), {}, "lies on the axis zl"),
    (_rename(z_l="rho2_l", z_i="rho2_i"), {}, "needs the output on levels in metres"),
    (lambda ds: ds.drop_vars("z_i"), {}, "without its interfaces z_i"),
    (lambda ds: ds.isel(z_l=slice(0, 2)), {}, "a 3-D run needs all levels"),
    (lambda ds: ds.isel(z_l=slice(0, 2), z_i=slice(0, 3)), {}, "the levels end at 30 m and the sea floor lies at 60 m"),
    (lambda ds: ds.assign(umo=ds["umo"].where(ds["umo"] > 1e19, 1.0).where(ds["umo"] < 1e19, 1.0)), {}, "cross [0-9]+ sides of land"),
    (lambda ds: ds.assign(umo=ds["umo"] * 0 + 1e20), {}, "have no number at any level at [0-9]+ open sides"),
    (lambda ds: ds.assign(vmo=ds["vmo"].rename(time="Time").assign_coords(Time=("Time", ds["time"].values + 1.0, ds["time"].attrs))),
     {}, "vmo"),
    (_rename(umo="uhml", vmo="vhml"), {"mode": {"var_u": "uhml", "var_v": "vhml"}}, "is a part of the transport"),
    (_attrs("umo", units="kg"), {}, "umo has the units 'kg'"),
    (_rename(xq="xh2"), {}, "does not lie on the cell sides"),
    (None, {"mode": {"var_eta": "zos"}}, "without its mean over the area"),
    (None, {"mode": {"var_u": "umo"}}, "set mode.var_u and mode.var_v together"),
    (None, {"three_d": False}, "ssu and ssv or uos and vos or uo and vo or u and v are not in the files"),
    (None, {"three_d": False, "mode": {"var_u": "umo", "var_v": "vmo"}}, "umo is a transport"),
    (_rename(umo="uo", vmo="vo", z_l="rho2_l", z_i="rho2_i"), {"three_d": False}, "whose first layer is not the surface"),
    (lambda ds: _as_speeds(ds).isel(z_l=slice(1, 3), z_i=slice(1, 4)), {"three_d": False},
     "the first level of uo begins at 10 m, not at the surface"),
    (lambda ds: _as_speeds(ds).isel(z_l=slice(1, 3)), {"three_d": False},
     "the first level of uo begins at 10 m, not at the surface"),
    (None, {"mode": {"var_w": "wo"}}, "does not support mode.var_w"),
    (lambda ds: ds.assign_coords(xh=ds["xh"] + 1.0, xq=ds["xq"] + 1.0), {}, "files of another region"),
    (lambda ds: ds.isel(yh=slice(0, 5), yq=slice(0, 6)), {}, "cut the static file and the output alike"),
])
def test_refused_with_the_way_out(tmp_path, change, kw, text):
    c = Case(FLOOR, ZW)
    paths = write(tmp_path, c, *_speeds(c), change=change)
    with pytest.raises(ValueError, match=text):
        _open(*paths, **kw)


@pytest.mark.parametrize("change, text", [
    (lambda ds: ds.drop_vars("geolon_c"), "holds no geolon_c; mesh.meshpath is the static file"),
    (lambda ds: ds.drop_vars("wet_u"), "holds no wet_u"),
    (lambda ds: ds.assign(geolon_c=ds["geolon_c"].where(ds["yq"] > 50.25)), "have a corner without a place"),
    (lambda ds: ds.isel(xq=slice(0, 6)), "one corner more than cells in each direction, or as many"),
    (lambda ds: ds.isel(xq=slice(0, 7), yq=slice(0, 6)).assign(geolon_c=lambda d: d["geolon_c"][:, ::-1].drop_vars("xq")),
     "neither south-west nor north-east"),
])
def test_a_static_file_that_does_not_fit(tmp_path, change, text):
    c = Case(FLOOR, ZW)
    paths = write(tmp_path, c, *_speeds(c), change_static=change)
    with pytest.raises(ValueError, match=text):
        _open(*paths)


def test_a_grid_around_the_earth_is_closed(tmp_path):
    """Its last column has the first one behind it; without a fold the last row ends the mesh.  Mutant: no wrap."""
    c = Case(np.full((4, 36), 60.0), ZW, west=0.0, south=0.0, d=(10.0, 1.0))
    u, v = _speeds(c)
    u[..., -1] = u[..., 0]
    mesh, ds, mode = _open(*write(tmp_path, c, u, v))
    assert "closed around the Earth" in Reader.mesh_layout(mesh) and "folded" not in Reader.mesh_layout(mesh)
    s, at = mesh.sides, np.argsort(mesh.reader_data.cells[:mesh.sides.n_wet])
    west, east = s.cell_sides[at[::36], 0], s.cell_sides[at[35::36], 1]
    np.testing.assert_array_equal(west, east)


def test_scalars_lie_at_the_cell_centres(tmp_path):
    """From files of their own too; a variable on the interfaces is refused.  Mutant: the levels not compared."""
    c = Case(FLOOR, ZW)
    T = np.arange(3 * FLOOR.size, dtype=float).reshape(1, 3, *FLOOR.shape)
    static, out = write(tmp_path, c, *_speeds(c), scalars={"thetao": T, "mlotst": T[:, 0]})
    mesh, ds, mode = _open(static, out, mode={"sample_vars": ["thetao", "mlotst"]})
    j, i = _cells(mesh, c)
    got = Reader.read_scalar_fields(ds, 0, mesh, ["thetao", "mlotst"], mode)
    np.testing.assert_array_equal(got["mlotst"][:len(j)], T[0, 0][j, i])
    np.testing.assert_array_equal(got["thetao"][:, :len(j)], np.where(ZW[:3, None] < FLOOR[j, i], T[0][:, j, i], np.nan))
    (tmp_path / "b").mkdir()
    static, out = write(tmp_path / "b", c, *_speeds(c), scalars={"thetao": T},
                        change=lambda ds: ds.assign(Kd=(("time", "z_i", "yh", "xh"), np.zeros((1, 4, *FLOOR.shape)))))
    with pytest.raises(ValueError, match="Kd lies on z_i and the velocity on z_l"):
        _open(static, out, mode={"sample_vars": ["Kd"]})


@pytest.mark.parametrize("axis, first, text", [
    ("rho2_l", 0, "thetao lies on the axis rho2_l, whose first layer is not the surface"),
    ("z_l", 1, "the first level of thetao begins at 10 m, not at the surface"),
])
def test_a_2d_run_samples_the_surface(tmp_path, axis, first, text):
    """Beside ``ssu``, ``ssv`` a variable with levels gives its top one, which must be at the surface.  Mutant:
    the first level of any axis."""
    c = Case(FLOOR, ZW)
    T = np.arange(3 * FLOOR.size, dtype=float).reshape(1, 3, *FLOOR.shape)

    def surface(ds):
        ds = ds.assign({new: ds[old][:, 0].drop_vars("z_l") for new, old in (("ssu", "uo"), ("ssv", "vo"))})
        return ds.drop_vars(["uo", "vo"])
    run = {"three_d": False, "rho0": None, "mode": {"sample_vars": ["thetao"]}}
    static, out = write(tmp_path, c, *_speeds(c), scalars={"thetao": T}, transports=False, speeds=True, change=surface)
    mesh, ds, mode = _open(static, out, **run)
    j, i = _cells(mesh, c)
    np.testing.assert_array_equal(Reader.read_scalar_fields(ds, 0, mesh, ["thetao"], mode)["thetao"][:len(j)], T[0, 0][j, i])
    with xr.open_dataset(out, decode_cf=False) as ds:
        ds = ds.load()
    ds = ds.isel(z_l=slice(first, 3), z_i=slice(first, 4)).rename(z_l=axis) if axis != "z_l" else ds.isel(z_l=slice(first, 3))
    ds.to_netcdf(tmp_path / "other.nc")
    with pytest.raises(ValueError, match=text):
        _open(static, tmp_path / "other.nc", **run)
