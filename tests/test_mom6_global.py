"""The MOM6 reader on grids that close around the Earth and are folded in the north.

The grid is regular up to 60 N and bipolar beyond: the disc north of 60 N is mapped to a strip whose ends are the
two poles of the grid, on land (``w = 2 artanh z``).  Its last row of corners runs from one pole to the other and
back.  The files come from ``tests/_mom6_files.py``, which knows nothing of the reader.
"""
import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig, ModeConfig
from kelp.core.rotation import euler_matrix, rotate_lonlat
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, load_run_mesh
from kelp.readers.mom6._grid import _joints
from kelp.readers.mom6.reader import Mom6Reader as Reader
from kelp.tracking import track_particles
from tests._mom6_files import LAYOUTS, Case, write

#: the sphere of KELP, 111 120 m per degree
R = np.rad2deg(111120.0)
ZW = np.array([0.0, 50.0, 100.0])
CAP, WEST = 60.0, -150.0


def xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def arc(a, b):
    return 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(a - b, axis=-1), 0.0, 1.0))


class Globe(Case):
    """``nx`` columns, ``below`` rows of 2 degrees south of 60 N and ``cap`` rows up to the fold."""

    def __init__(self, nx=90, below=4, cap=16, land=9.0):
        self.nx, self.below, self.cap = nx, below, cap
        lon, lat = self.lon_q, self.lat_q
        centre = xyz(lon, lat)
        centre = centre[1:, 1:] + centre[1:, :-1] + centre[:-1, 1:] + centre[:-1, :-1]
        centre /= np.linalg.norm(centre, axis=-1, keepdims=True)
        depth = np.full(centre.shape[:2], 100.0)
        # land at the poles of the grid, at the pole of the turned frame and in the first row
        for at in ((WEST, CAP), (WEST + 180.0, CAP), (-40.0, 75.0)):
            depth[np.rad2deg(arc(centre, xyz(*at))) < land] = 0.0
        depth[0] = 0.0
        super().__init__(depth, ZW)
        self.static = {name: (("yh", "xh"), a) for name, a in (
            ("geolon", np.rad2deg(np.arctan2(centre[..., 1], centre[..., 0]))),
            ("geolat", np.rad2deg(np.arcsin(centre[..., 2]))))}
        self.centre = centre

    @property
    def _z(self):
        """The corners of the cap in the plane, in radii of its rim."""
        angle = np.linspace(0.0, 2.0 * np.pi, self.nx + 1)
        up = np.where(angle < np.pi * (1 + 1e-9), 1.0, -1.0)
        with np.errstate(divide="ignore"):
            along = np.log(np.abs(1.0 / np.tan(0.5 * angle)))
        along = np.clip(along, -40.0, 40.0)
        across = 0.5 * np.pi * (1.0 - np.linspace(0.0, 1.0, self.cap + 1))[:, None]
        return np.tanh(0.5 * (along + 1j * up * across))

    @property
    def lon_q(self):
        low = np.tile(WEST + np.linspace(0.0, 360.0, self.nx + 1), (self.below, 1))
        return np.concatenate([low, WEST + np.rad2deg(np.angle(self._z))])

    @property
    def lat_q(self):
        low = np.tile((CAP - 2.0 * np.arange(self.below, 0, -1.0))[:, None], (1, self.nx + 1))
        return np.concatenate([low, 90.0 - 2.0 * np.rad2deg(
            np.arctan(np.abs(self._z) * np.tan(np.deg2rad(0.5 * (90.0 - CAP)))))])

    @property
    def corners(self):
        return xyz(self.lon_q, self.lat_q)

    @property
    def dy_u(self):
        return np.maximum(R * arc(self.corners[1:], self.corners[:-1]), 1.0)

    @property
    def dx_v(self):
        return np.maximum(R * arc(self.corners[:, 1:], self.corners[:, :-1]), 1.0)

    @property
    def area(self):
        q = self.corners
        a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]

        def triangle(a, b, c):
            up = np.abs(np.einsum("...i,...i", a, np.cross(b, c)))
            return 2.0 * np.arctan2(up, 1 + sum(np.einsum("...i,...i", p, r) for p, r in ((a, b), (b, c), (c, a))))
        return np.maximum(R ** 2 * (triangle(a, b, c) + triangle(a, c, d)), 1.0)

    def masks(self):
        wet = self.depth > 0
        round_ = np.concatenate([wet[:, -1:], wet, wet[:, :1]], axis=1)
        up = np.concatenate([np.zeros((1, self.nx), bool), wet, wet[-1:, ::-1]])
        return round_[:, 1:] & round_[:, :-1], up[1:] & up[:-1]

    def side_h(self, eta=0.0):
        h = np.diff(self.zw)[:, None, None]
        return [h * m for m in self.masks()]

    def turning(self, spin):
        """Speeds (m/s) on the sides of a solid rotation ``spin`` (1/s): exact flows through all sides."""
        q = self.corners @ np.asarray(spin)
        u, v = R ** 2 * np.diff(q, axis=0) / self.dy_u, -R ** 2 * np.diff(q, axis=1) / self.dx_v
        return tuple(np.tile((a * m)[None, None], (2, 2, 1, 1)) for a, m in zip((u, v), self.masks()))


def _open(static, out, three_d=True, rotation="fesom2"):
    config = AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d),
                       mesh=MeshConfig(type="mom6", meshpath=str(static), rotation=rotation, options={"rho0": 1035.0}),
                       data=DataConfig(ncinput=str(out), time_averaging="instant"))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    Reader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_cell_gets_the_flow_through_its_own_sides(tmp_path, layout):
    """At the seam and at the fold too, for speeds that differ on all sides.  Mutants: no sign at the fold; the mirror
    one column off; no joint of the last and the first column."""
    c = Globe()
    rng = np.random.default_rng(1)
    u, v = rng.normal(size=(1, 2, *c.dy_u.shape)), rng.normal(size=(1, 2, *c.dx_v.shape))
    u[..., -1] = u[..., 0]                                  # one side, twice in the files
    v[..., -1, :] = 0.5 * (v[..., -1, :] - v[..., -1, ::-1])
    mesh, ds, mode = _open(*write(tmp_path, c, u, v, layout=layout))
    n, (ny, nx) = mesh.sides.n_wet, c.depth.shape
    j, i = divmod(mesh.reader_data.cells[:n], nx)
    want = xyz(*rotate_lonlat(np.rad2deg(np.arctan2(c.centre[..., 1], c.centre[..., 0])), np.rad2deg(
        np.arcsin(c.centre[..., 2])), euler_matrix(*mesh.rotation_angles)))[j, i]
    assert np.rad2deg(arc(xyz(mesh.elem_center_lon[:n], mesh.elem_center_lat[:n]), want)).max() < 1.0
    # a file cut at [0:-1] has no corners north of its last row
    whole = c.depth[:-1] if layout == "cut" else c.depth
    assert n == (whole > 0).sum()
    got, s = Reader.read_velocities(ds, 0, mesh, mode).u, mesh.sides
    (hu, hv), k = c.side_h(), 1
    fu, fv = u[0, k] * hu[k] * c.dy_u, v[0, k] * hv[k] * c.dx_v
    for side, flow in ((W, fu[j, i]), (E, fu[j, i + 1]), (S, fv[j, i]), (N, fv[j + 1, i])):
        ids = s.cell_sides[:n, side]
        there = s.cell_side_sign[:n, side] * got[k, ids] * s.side_width[ids] * s.vertical.side_thickness(k)[ids]
        rows = j < ny - 2 if layout == "cut" and side == N else slice(None)
        np.testing.assert_allclose(there[rows], flow[rows], atol=1e-6 * np.abs(flow).max())
    text = Reader.mesh_layout(mesh)
    assert "closed around the Earth" in text and ("folded in the north" in text) == (layout != "cut")


@pytest.mark.parametrize("layout", ("symmetric", "plain"))
def test_a_solid_rotation_carries_particles_over_the_fold_and_the_seam(tmp_path, layout):
    """Against the rotation itself.  Mutant: the sign at the fold left out."""
    c = Globe()
    spin = np.deg2rad(10.0) / 86400.0 * np.array([0.6, 0.8, 0.0])       # over the pole, 10 degrees in a day
    u, v = c.turning(spin)
    mesh, ds, _ = _open(*write(tmp_path, c, u, v, layout=layout))
    rng = np.random.default_rng(2)
    row = c.below + c.cap - 1
    wet = np.argwhere(c.depth > 0)
    wet = wet[(wet[:, 0] >= row - 1) | (wet[:, 1] == 0) & (wet[:, 0] < c.below)]
    start = c.centre[tuple(wet[rng.permutation(len(wet))].T)]
    lon, lat = np.rad2deg(np.arctan2(start[:, 1], start[:, 0])), np.rad2deg(np.arcsin(start[:, 2]))
    n = 24
    out = track_particles(mesh, ds, Reader, lon, lat, z0=np.full(lon.size, 75.0), n_steps=n, dt=3600.0, integrator="rk2",
                          uv_interp="side", temporal_interp=True, file_times=np.array([0.0, 864000.0]), file_dt=864000.0,
                          output_freq=n, mode=ModeConfig(Fdrift2D=False, Fdrift3D=True)).to_arrays()
    axis, angle = spin / np.linalg.norm(spin), np.linalg.norm(spin) * 86400.0
    want = (start * np.cos(angle) + np.cross(axis, start) * np.sin(angle)
            + axis * (start @ axis)[:, None] * (1 - np.cos(angle)))
    alive = out["status"][-1] == 1
    apart = R * arc(xyz(out["lon"][-1], out["lat"][-1]), want)[alive] / 1000.0
    crossed = (start @ np.cross([0, 0, 1.0], xyz(WEST, 0.0))) * (want @ np.cross([0, 0, 1.0], xyz(WEST, 0.0))) < 0
    assert alive.mean() > 0.6 and (crossed & alive).sum() > 10
    assert np.median(apart) < 15.0, (np.median(apart), apart.max())


def test_ice_speeds_at_the_centres_turn_at_the_fold(tmp_path):
    """v of the ice points to the fold on both of its sides, so the two cells there have speeds of opposite sign for one
    drift.  Mutant: the mean without the sign, 0 in place of 0.3."""
    c = Globe()
    u, v = np.zeros((1, 2, *c.dy_u.shape)), np.zeros((1, 2, *c.dx_v.shape))
    static, _ = write(tmp_path, c, u, v)
    ice = np.zeros((1, *c.depth.shape))
    ice[:, :, :c.nx // 2], ice[:, :, c.nx // 2:] = 0.3, -0.3
    ice[:, c.depth == 0] = np.nan
    dims = ("time", "yT", "xT")
    xr.Dataset({"siu": (dims, 0.0 * ice, {"units": "m s-1"}), "siv": (dims, ice, {"units": "m s-1"}),
                "time": ("time", [0.0], {"units": "days since 2000-01-01", "calendar": "gregorian"})}
               ).to_netcdf(tmp_path / "ice.nc")
    config = AppConfig(mode=ModeConfig(Fdrift2D=True, var_u="siu", var_v="siv"),
                       mesh=MeshConfig(type="mom6", meshpath=str(static), rotation="fesom2"),
                       data=DataConfig(ncinput=str(tmp_path / "ice.nc"), time_averaging="instant"))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    got = Reader.read_velocities(ds, 0, mesh, config.mode, keep_gaps=True).u
    n = mesh.sides.n_wet
    j, i = divmod(mesh.reader_data.cells[:n], c.nx)
    top = (j == c.depth.shape[0] - 1) & (mesh.sides.side_levels[mesh.sides.cell_sides[:n, N]] > 0
                                         if hasattr(mesh.sides, "side_levels") else True)
    across = c.depth[-1, c.nx - 1 - i] > 0
    ids = mesh.sides.cell_sides[:n, N]
    speed = (mesh.sides.cell_side_sign[:n, N] * got.reshape(-1)[ids])[top & across]
    np.testing.assert_allclose(speed, np.where(i[top & across] < c.nx // 2, 0.3, -0.3), atol=1e-6)


def _archive(folder, c, static, out):
    """The files of the model, not symmetric, as a CMIP6 archive holds them: all variables on ``(y, x)``, the corners as
    bounds of the cells, no static file."""
    q = np.stack([c.lon_q, c.lat_q])
    corners = np.stack([q[:, 1:, 1:], q[:, 1:, :-1], q[:, :-1, :-1], q[:, :-1, 1:]], -1)      # NE, NW, SW, SE
    place = {"lon": (("y", "x"), c.static["geolon"][1]), "lat": (("y", "x"), c.static["geolat"][1]),
             "lon_bnds": (("y", "x", "vertex"), corners[0]), "lat_bnds": (("y", "x", "vertex"), corners[1])}
    ny, nx = c.depth.shape
    axes = {"y": np.arange(ny) + 0.5, "x": np.arange(nx) + 0.5}
    xr.Dataset({"deptho": (("y", "x"), np.where(c.depth > 0, c.depth, np.nan)), **place}, coords=axes
               ).to_netcdf(folder / "deptho.nc", encoding={"deptho": {"_FillValue": 1e20}})
    with xr.open_dataset(out, decode_cf=False) as raw:
        lev = {"lev": ("lev", raw.z_l.values, {"units": "m", "bounds": "lev_bnds"}),
               "lev_bnds": (("lev", "bnds"), np.stack([raw.z_i.values[:-1], raw.z_i.values[1:]], -1))}
        xr.Dataset({n: (("time", "lev", "y", "x"), raw[n].values, raw[n].attrs) for n in ("uo", "vo")} | place | lev,
                   coords={**axes, "time": raw.time}).to_netcdf(folder / "cmip.nc")
    return folder / "deptho.nc", folder / "cmip.nc"


def test_files_of_a_cmip6_archive(tmp_path):
    """The same speeds on the same sides as from the files of the model.  Mutants: the speeds taken at the centres
    (refused); the corners of the bounds in another order; no fold in the mask of the sides."""
    c = Globe()
    u, v = c.turning(np.deg2rad(10.0) / 86400.0 * np.array([0.6, 0.8, 0.3]))
    own = write(tmp_path, c, u, v, layout="plain", speeds=True, transports=False)
    with pytest.warns(RuntimeWarning, match="eddy transports"):
        (a, da, mode), (b, db, _) = _open(*own), _open(*_archive(tmp_path, c, *own))
    assert Reader.mesh_layout(a) == Reader.mesh_layout(b)
    np.testing.assert_array_equal(a.reader_data.cells, b.reader_data.cells)
    x, y = (Reader.read_velocities(d, 0, m, mode) for d, m in ((da, a), (db, b)))
    np.testing.assert_allclose(y.u, x.u, atol=1e-12)
    # lengths and areas from the corners on the sphere of the model, 6378 km
    ratio = 6.378e6 / R
    np.testing.assert_allclose(b.sides.side_width, ratio * a.sides.side_width, rtol=1e-9)
    n = a.sides.n_wet
    np.testing.assert_allclose(b.sides.cell_area[:n], ratio ** 2 * a.sides.cell_area[:n], rtol=1e-9)


def test_speeds_of_an_archive_at_the_cell_centres(tmp_path):
    """Speeds without a number on land beside water lie at the centres, not on the sides.  Mutant: gaps read as 0."""
    c = Globe()
    own = write(tmp_path, c, *c.turning(np.deg2rad(1e-4) * np.array([0.6, 0.8, 0.3])), layout="plain", speeds=True,
                transports=False)
    static, out = _archive(tmp_path, c, *own)
    with xr.open_dataset(out, decode_cf=False) as raw:
        full = raw.load()
    full["uo"] = full.uo.where(c.depth > 0, 1e20).where(np.roll(c.depth > 0, 5, axis=1), 1e20)
    full.to_netcdf(tmp_path / "centres.nc")
    with pytest.raises(ValueError, match="have no number at any level"):
        _open(static, tmp_path / "centres.nc")


@pytest.mark.parametrize("shift", [0, 1])
def test_the_seam_is_told_by_the_cells_beside_it(shift):
    """Columns of unequal width: a closed grid whose widest columns lie at the seam is closed, a grid with narrow
    columns there that lacks one of them is not.  Mutant: the gap at the seam against the usual step."""
    def closed(width, drop):
        q = np.concatenate([[0.0], np.cumsum(width)])
        lon_q, lat_q = np.meshgrid(q[1:] if shift else q, np.arange(-10.0, 11.0, 2.0)[shift:])
        lon, lat = np.meshgrid(0.5 * (q[1:] + q[:-1]), np.arange(-9.0, 10.0, 2.0))
        last = lon_q.shape[1] - drop
        return _joints(lon[:, :lon.shape[1] - drop], lon_q[:, :last], lat[:, :lon.shape[1] - drop], lat_q[:, :last], shift)
    wide_at_the_seam = np.r_[20.0, np.full(40, 8.0), 20.0]
    narrow_at_the_seam = np.r_[np.full(5, 3.0), np.full(33, 10.0), np.full(5, 3.0)]
    assert wide_at_the_seam.sum() == narrow_at_the_seam.sum() == 360.0
    assert [closed(wide_at_the_seam, 0)[0], closed(narrow_at_the_seam, 0)[0]] == [True, True]
    assert closed(narrow_at_the_seam, 1) == (False, None)
