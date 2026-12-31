"""The Oceananigans reader on curvilinear grids: tripolar with its three folds, and a turned lon-lat grid.

The files come from ``tests/_oceananigans_shells.py``, which knows nothing of the reader.  Each test names in its
docstring the change of the source (mutant) that turns it red.
"""
import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, DiffusionConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.core.rotation import euler_matrix, rotate_lonlat
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, load_run_mesh
from kelp.readers.oceananigans.reader import OceananigansReader as Reader
from kelp.tracking import track_particles
from tests._oceananigans_shells import FOLDED, LAM, PHI, POLE_LAT, POLE_LON, R, Shell, arc, lonlat, write, xyz

KINDS = (*FOLDED, "turned")
KAPPA = "\u03bac"


def _open(path, *, three_d=True, rotation="fesom2", mode=None, **options):
    config = AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, **(mode or {})),
                       mesh=MeshConfig(type="oceananigans", meshpath=str(path), rotation=rotation, options=options),
                       data=DataConfig(ncinput=str(path), time_averaging="instant"))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    Reader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


def _away_from_the_turned_pole(p):
    """Land at the pole of the frame of the run (40 W, 75 N) and one floor inside the second layer."""
    depth = np.where(p[..., 0] > 0.3, 80.0, 120.0)
    return np.where(np.rad2deg(arc(p, xyz(-40.0, 75.0))) < 9.0, 0.0, depth)


@pytest.mark.parametrize("kind", KINDS)
def test_every_cell_gets_the_flow_through_its_own_sides(tmp_path, kind):
    """At the seam and at the fold too, for speeds that differ on all sides; no cell of the last row twice.
    Mutants: no sign at the fold; the mirror one column off; the second half of the last row kept."""
    c = Shell(kind, floor=_away_from_the_turned_pole)
    u, v = c.speeds()
    mesh, ds, mode = _open(write(tmp_path / "a.nc", c, u, v))
    n, (j, i) = mesh.sides.n_wet, divmod(mesh.reader_data.cells, c.nx)
    j, i = j[:n], i[:n]
    assert n == np.count_nonzero((c.floor > 0) & c.once) and np.unique(mesh.reader_data.cells[:n]).size == n
    want = xyz(*rotate_lonlat(*lonlat(c.centres), euler_matrix(*mesh.rotation_angles)))[j, i]
    assert np.rad2deg(arc(xyz(mesh.elem_center_lon[:n], mesh.elem_center_lat[:n]), want)).max() < 1.0
    np.testing.assert_allclose(mesh.sides.cell_area[:n], c.area[j, i], rtol=1e-9)
    got, s = Reader.read_velocities(ds, 0, mesh, mode).u, mesh.sides
    fu, fv = (f[0] for f in c.flows(u, v))
    for k in (0, 1):
        for side, flow in ((W, fu[k, j, i]), (E, fu[k, j, i + 1]), (S, fv[k, j, i]), (N, fv[k, j + 1, i])):
            ids = s.cell_sides[:n, side]
            there = s.cell_side_sign[:n, side] * got[k, ids] * s.side_width[ids] * s.vertical.side_thickness(k)[ids]
            np.testing.assert_allclose(there, flow, atol=1e-9 * np.abs(fu).max())
    text = Reader.mesh_layout(mesh)
    assert "curvilinear" in text
    assert ("folded in the north" in text) == ("periodic in x" in text) == c.folded
    assert ("half of the last row of cells is a copy" in text) == (kind in ("upivot", "tpivot"))


@pytest.mark.parametrize("kind", FOLDED)
def test_a_solid_rotation_carries_particles_over_the_fold(tmp_path, kind):
    """Against the rotation itself.  Mutant: the sign at the fold left out."""
    c = Shell(kind, shape=(45, 90), floor=_away_from_the_turned_pole)
    east = xyz(POLE_LON, 0.0)
    spin = np.deg2rad(10.0) / 86400.0 * east                # across the line from pole to pole, 10 degrees in a day
    mesh, ds, _ = _open(write(tmp_path / "a.nc", c, *c.turning(spin), times=[0.0, 864000.0]))
    wet = np.argwhere((c.floor > 0) & c.once)
    wet = wet[wet[:, 0] >= c.ny - 3]
    start = c.centres[tuple(wet.T)]
    n, rows = 24, len(start)
    out = track_particles(mesh, ds, Reader, *lonlat(start), z0=np.full(rows, 30.0), n_steps=n, dt=3600.0,
                          integrator="rk2", uv_interp="side", temporal_interp=True, file_dt=864000.0,
                          file_times=np.array([0.0, 864000.0]), output_freq=n,
                          mode=ModeConfig(Fdrift2D=False, Fdrift3D=True)).to_arrays()
    axis, angle = spin / np.linalg.norm(spin), np.linalg.norm(spin) * 86400.0
    want = (start * np.cos(angle) + np.cross(axis, start) * np.sin(angle)
            + axis * (start @ axis)[:, None] * (1 - np.cos(angle)))
    alive = out["status"][-1] == 1
    apart = R * arc(xyz(out["lon"][-1], out["lat"][-1]), want)[alive] / 1000.0
    over = np.cross(east, [0, 0, 1.0])
    crossed = (start @ over) * (want @ over) < 0
    assert alive.mean() > 0.6 and (crossed & alive).sum() > 10
    assert np.median(apart) < 20.0, (np.median(apart), apart.max())


@pytest.mark.parametrize("kind", FOLDED)
def test_the_stretch_of_a_side_at_the_fold(tmp_path, kind):
    """The mean of eta in the two cells of the side over its depth.  Mutant: one cell taken for the other
    half of the last row."""
    c = Shell(kind, floor=_away_from_the_turned_pole)
    u, v = c.speeds()
    eta = np.random.default_rng(3).uniform(-2.0, 2.0, c.floor.shape)
    if c.rows_v == c.ny:
        eta[-1] = np.where(np.arange(c.nx) > c.across, eta[-1, c.across], eta[-1])
    eta = np.where(c.floor > 0, eta, 0.0)
    mesh, ds, mode = _open(write(tmp_path / "a.nc", c, u, v, eta=eta[None], moving=True))
    got, s, n = Reader.read_velocities(ds, 0, mesh, mode).u, mesh.sides, mesh.sides.n_wet
    j, i = divmod(mesh.reader_data.cells[:n], c.nx)
    a, h = c.around(eta), c.thickness()[2].sum(0)
    factor = 1.0 + 0.5 * (a[1:, 1:-1] + a[:-1, 1:-1]) / np.where(h > 0, h, 1.0)
    there = s.cell_side_sign[:n, N] * got[0, s.cell_sides[:n, N]]
    np.testing.assert_allclose(there, (v[0, 0] * factor)[j + 1, i], atol=1e-9)
    assert (j == c.ny - 1).any()


@pytest.mark.parametrize("kind", KINDS)
def test_scalars_belong_to_their_cells(tmp_path, kind):
    """Mutant: the raster of the cells moved by one row."""
    c = Shell(kind, floor=_away_from_the_turned_pole)
    mesh, ds, mode = _open(write(tmp_path / "a.nc", c, *c.speeds()), mode={"sample_vars": ["T"]})
    n = mesh.sides.n_wet
    got = Reader.read_scalar_fields(ds, 0, mesh, ["T"], mode)["T"]
    np.testing.assert_allclose(got[0, :n], mesh.reader_data.cells[:n])


def test_tracers_and_diffusivity_of_a_file_of_their_own(tmp_path):
    """``data.ncinput_scalars`` on a folded grid.  Mutant: that file opened without the names of the other grid."""
    c = Shell("upivot", floor=_away_from_the_turned_pole)
    cells = np.arange(c.ny * c.nx, dtype=float).reshape(1, 1, c.ny, c.nx)
    both = write(tmp_path / "all.nc", c, *c.speeds(), change=lambda d: d.assign(
        {KAPPA: (("time", "z_aaf", "j_aca", "i_caa"), 1e-6 * np.repeat(1.0 + cells, 3, 1))}))
    with xr.open_dataset(both, decode_times=False) as d:
        d.drop_vars(["T", KAPPA]).to_netcdf(tmp_path / "flow.nc")
        d.drop_vars(["u", "v"]).to_netcdf(tmp_path / "tracers.nc")
    config = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, sample_vars=["T"]),
                       numerics=NumericsConfig(diffusion=DiffusionConfig(enabled=True, az_enabled=True, var_az=KAPPA)),
                       mesh=MeshConfig(type="oceananigans", meshpath=str(tmp_path / "flow.nc"), rotation="fesom2"),
                       data=DataConfig(ncinput=str(tmp_path / "flow.nc"), time_averaging="instant",
                                       ncinput_scalars=str(tmp_path / "tracers.nc")))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    n, cells = mesh.sides.n_wet, mesh.reader_data.cells
    np.testing.assert_allclose(Reader.read_scalar_fields(ds, 0, mesh, ["T"], config.mode)["T"][0, :n], cells[:n])
    Reader.prepare(mesh, ds, mode_cfg=config.mode)
    az = Reader.read_velocities(ds, 0, mesh, config.mode, diffusion=config.numerics.diffusion).az
    np.testing.assert_allclose(az[1, :n], 1e-6 * (1.0 + cells[:n]), rtol=1e-6)


def test_walls_and_open_edges_of_a_turned_grid(tmp_path):
    """Water crosses the east edge only.  Mutant: every outer side of a curvilinear grid open."""
    c = Shell("turned")
    u, v = c.speeds()
    assert not u[..., [0, -1]].any() and not v[..., [0, -1], :].any()
    u[..., -1] = 0.3
    mesh, _, _ = _open(write(tmp_path / "a.nc", c, u, v))
    assert "walls: west, south, north; open: east" in Reader.mesh_layout(mesh)
    s = mesh.sides
    assert np.count_nonzero((s.side_cells[:, 1] < 0) & ~s.closed_sides) == c.ny


@pytest.mark.parametrize("alone, edge", (("u", "east"), ("v", "south")))
def test_a_grid_file_with_one_of_the_speeds_shows_its_open_edges(tmp_path, alone, edge):
    """u and v in files of their own, ``mesh.meshpath`` is one of them.  Mutant: edges looked at only where the file
    has both."""
    c = Shell("turned")
    speeds = dict(zip("uv", c.speeds()))
    speeds["u"][..., -1] = 0.3 * (alone == "u")
    speeds["v"][..., 0, :] = 0.3 * (alone == "v")
    paths = {n: write(tmp_path / f"{n}.nc", c, *speeds.values(), change=lambda d, other=other: d.drop_vars(other))
             for n, other in ("uv", "vu")}
    config = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
                       mesh=MeshConfig(type="oceananigans", meshpath=str(paths[alone]), rotation="fesom2"),
                       data=DataConfig(ncinput=str(paths["u"]), ncinput_v=str(paths["v"]), time_averaging="instant"))
    mesh = load_run_mesh(Reader, config)
    assert f"open: {edge};" in Reader.mesh_layout(mesh)
    Reader.prepare(mesh, _open_run_dataset(Reader, mesh, config), mode_cfg=config.mode)


def test_a_2d_run_on_a_folded_grid(tmp_path):
    c = Shell("upivot", floor=_away_from_the_turned_pole)
    u, v = c.speeds()
    mesh, ds, mode = _open(write(tmp_path / "a.nc", c, u, v), three_d=False)
    got, s, n = Reader.read_velocities(ds, 0, mesh, mode).u, mesh.sides, mesh.sides.n_wet
    j, i = divmod(mesh.reader_data.cells[:n], c.nx)
    np.testing.assert_allclose(s.cell_side_sign[:n, N] * got.reshape(-1)[s.cell_sides[:n, N]], v[0, 0, j + 1, i])


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ("upivot", "tpivot"))
def test_water_at_a_pole_of_the_grid_is_refused(tmp_path, kind):
    """There the last row bends back on itself: two corners of the cell are one."""
    c = Shell(kind, floor=_away_from_the_turned_pole)
    c.floor[-1] = 120.0
    with pytest.raises(ValueError, match="2 wet cells lie at a pole of the grid"):
        _open(write(tmp_path / "a.nc", c, *c.speeds()))


def _refused(tmp_path, kind, change, text):
    c = Shell(kind, floor=_away_from_the_turned_pole)
    with pytest.raises(ValueError, match=text):
        _open(write(tmp_path / "a.nc", c, *c.speeds(), change=change))


def test_rows_cut_from_a_folded_grid_are_refused(tmp_path):
    _refused(tmp_path, "upivot", lambda d: d.isel(j_aca=slice(0, -2), j_afa=slice(0, -2)), "a part of the grid")


def test_columns_cut_from_a_folded_grid_are_refused(tmp_path):
    _refused(tmp_path, "fpivot", lambda d: d.isel(i_caa=slice(0, 20), i_faa=slice(0, 20)), "a part of the grid")


def test_two_columns_cut_beside_a_line_of_symmetry_are_refused(tmp_path):
    """Two cells of one width: the way back over the first is as long as the second.  Mutant: only the length of
    the last south side compared."""
    c = Shell("fpivot")
    a, c.floor[:] = c.nx // 2 - 1, 0.0
    c.floor[4:6] = 120.0
    path = write(tmp_path / "a.nc", c, *c.speeds(),
                 change=lambda d: d.isel(i_caa=slice(a, a + 2), i_faa=slice(a, a + 2)))
    with pytest.raises(ValueError, match="a part of the grid"):
        _open(path, rotation=None)


def test_the_last_rows_cut_before_a_fold_through_the_corners_are_refused(tmp_path):
    """Their centres lie close to the fold, not on it: no cell is there twice.  Mutant: the rule for corners, a tenth
    of the distance between neighbours, for centres too."""
    c = Shell("fpivot", shape=(96, 16))
    c.floor[:] = 0.0
    c.floor[-1, [2, 13]] = 120.0
    path = write(tmp_path / "a.nc", c, *c.speeds(),
                 change=lambda d: d.isel(j_aca=slice(-4, None), j_afa=slice(-5, -1)))
    with pytest.raises(ValueError, match="a part of the grid"):
        _open(path, rotation=None)


def test_a_file_without_its_corners_is_refused(tmp_path):
    _refused(tmp_path, "upivot", lambda d: d.drop_vars([f"{LAM}_ffa", f"{PHI}_ffa"]), f"has no {LAM}_ffa, {PHI}_ffa")


def test_files_of_another_curvilinear_grid_are_refused(tmp_path):
    """The dimensions of these files have no values: the places of the first row and column tell the grids apart.
    Mutant: the numbers of the columns taken for the axes."""
    a = Shell("turned")
    a_path = write(tmp_path / "a.nc", a, *a.speeds())
    other = write(tmp_path / "b.nc", a, *a.speeds(), change=lambda d: d.assign_coords(
        {n: d[n] + 1.0 for n in d.coords if str(n).startswith(LAM)}))
    config = AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True),
                       mesh=MeshConfig(type="oceananigans", meshpath=str(a_path), rotation="fesom2"),
                       data=DataConfig(ncinput=str(other), time_averaging="instant"))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    with pytest.raises(ValueError, match="files of another grid"):
        Reader.prepare(mesh, ds, mode_cfg=config.mode)
