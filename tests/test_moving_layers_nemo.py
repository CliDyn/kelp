"""NEMO files whose layers move with the sea surface (``e3t`` with a time axis): what the reader makes
of them.  The stretch J of the cells, the speeds ``u'`` (speed times thickness now over thickness at
rest), W through the moving interfaces, the two rules for the thickness of the sides, and when the
layers of a run move.  All numbers are worked out here from the rasters of the files."""
import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig,
                              TimeConfig, load_config)
from kelp.readers import _open_run_dataset, _prepare_dataset
from kelp.readers._sides import cell_stretch, close_surface, side_stretch
from kelp.readers.nemo import NemoReader
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from tests._moving_layers import D, DZ, K, NX, NY, ZW, _box, nemo_files
from tests.test_nemo_cgrid import _grid, _ji, _widths
from tests.test_nemo_cgrid3d import _elem, _face_levels, _on_raster, _write_case, _zps

LEVEL = np.arange(K)[:, None, None]


def _bumps():
    """Levels and thickness of the lowest cells: shallow columns, partial cells."""
    nl = np.full((NY, NX), K); nl[2:4, 3:6] = 3; nl[1, 7] = 4
    e3b = np.full((NY, NX), DZ); e3b[2:4, 3:6] = 4.0; e3b[3, 7:9] = 7.0; e3b[1, 7] = 2.5
    nl[[0, -1]] = nl[:, [0, -1]] = 0
    return nl, e3b


def _config(data, mesh, three_d=True, sample=(), **options):
    return AppConfig(
        mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, sample_vars=list(sample)),
        mesh=MeshConfig(type="nemo", meshpath=str(mesh), options={"nemo_grid": "cgrid", **options}),
        data=DataConfig(ncinput=str(data), time_averaging="instant"),
        numerics=NumericsConfig(dt=60.0), time=TimeConfig(start_time_idx=0, n_steps=1))


def _open(data, mesh_file, **kw):
    """``mesh, dataset, config``, opened and checked as a run does."""
    config = _config(data, mesh_file, **kw)
    mesh = NemoReader.load_mesh(config.mesh)
    ds = _open_run_dataset(NemoReader, mesh, config)
    _prepare_dataset(NemoReader, mesh, ds, config.mode)
    return mesh, ds, config


def _quiet(*args, **kw):
    """:func:`_open`, no warning allowed."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return _open(*args, **kw)


def _put(folder, name, **fields):
    """The files of ``_write_case`` with other fields: raster arrays ``(records, K, ny, nx)``."""
    path = folder / f"E_grid_{name}.nc"
    ds = xr.load_dataset(path)
    for var, a in fields.items():
        if a is None:
            ds = ds.drop_vars(var)
        else:
            ds[var] = ("time_counter", f"depth{name.lower()}", "y", "x"), a
    ds.to_netcdf(path)


# ---------------------------------------------------------------------------
# W, u' and J
# ---------------------------------------------------------------------------

def test_w_against_a_budget_by_hand(tmp_path):
    """Random speeds, side thicknesses and J.  Every layer of every cell keeps its water:
    area dh/dt = inflow through the sides + inflow through the moving interfaces, with
    h = J h0, dJ/dt from the whole column, and nothing through the surface."""
    nl, e3b = _bumps()
    rng = np.random.default_rng(3)
    u, v = rng.normal(size=(2, 2, K, NY, NX))
    data, mask = _write_case(tmp_path, nl, e3b, u[0], v[0])
    e3t0, e3u0, e3v0 = _zps(nl, e3b)
    open_ = _face_levels(nl)
    u, v = u * (LEVEL < open_["U"]), v * (LEVEL < open_["V"])
    J = rng.uniform(0.6, 1.4, (2, NY, NX))
    ru, rv = rng.uniform(0.5, 1.5, (2, 2, K, NY, NX))
    _put(tmp_path, "T", e3t=np.where(LEVEL < nl, J[:, None] * e3t0, np.nan))
    _put(tmp_path, "U", uo=u, e3u=np.where(LEVEL < open_["U"], ru * e3u0, np.nan))   # masked on land
    _put(tmp_path, "V", vo=v, e3v=np.where(LEVEL < open_["V"], rv * e3v0, 0.0))
    mesh, ds, config = _quiet(data, mask)
    (flon, flat), _ = _grid(NY, NX)
    e2u, e1v = _widths(flon, flat)
    area = e1v * e2u                                    # e1t, e2t of the mesh file
    for r in range(2):
        vel = NemoReader.read_velocities(ds, r, mesh, config.mode)
        w = _on_raster(mesh, vel.w)
        got_J = _on_raster(mesh, vel.stretch)
        sides, sign = mesh.sides.cell_sides, mesh.sides.cell_side_sign
        for e in range(mesh.sides.n_wet):
            j, i = _ji(mesh)[e]
            np.testing.assert_allclose(vel.u[:, sides[e]] * sign[e], np.stack([
                u[r, :, j, i - 1] * ru[r, :, j, i - 1], u[r, :, j, i] * ru[r, :, j, i],
                v[r, :, j - 1, i] * rv[r, :, j - 1, i], v[r, :, j, i] * rv[r, :, j, i]], -1), rtol=1e-14)
            inflow = [u[r, k, j, i - 1] * e2u[j, i - 1] * ru[r, k, j, i - 1] * e3u0[k, j, i - 1]
                      - u[r, k, j, i] * e2u[j, i] * ru[r, k, j, i] * e3u0[k, j, i]
                      + v[r, k, j - 1, i] * e1v[j - 1, i] * rv[r, k, j - 1, i] * e3v0[k, j - 1, i]
                      - v[r, k, j, i] * e1v[j, i] * rv[r, k, j, i] * e3v0[k, j, i]
                      for k in range(nl[j, i])]
            H0 = sum(e3t0[k, j, i] for k in range(nl[j, i]))
            dJdt = sum(inflow) / (area[j, i] * H0)
            want = np.zeros(K + 1)
            for k in range(nl[j, i] - 1, -1, -1):       # up from the floor, where nothing passes
                want[k] = want[k + 1] + e3t0[k, j, i] * dJdt - inflow[k] / area[j, i]
            scale = max(np.abs(inflow)) / area[j, i]
            assert abs(want[0]) < 1e-12 * scale
            np.testing.assert_allclose(w[:, j, i], want, rtol=0, atol=1e-12 * scale)
            assert got_J[j, i] == pytest.approx(J[r, j, i], rel=1e-14)
        assert (vel.w[0] == 0).all() and (vel.w[:, mesh.sides.n_wet:] == 0).all()
        assert vel.stretch.dtype == np.float64 and (vel.stretch[mesh.sides.n_wet:] == 1).all()
    f4 = NemoReader.read_velocities(ds, 1, mesh, config.mode, velocity_float32=True)
    assert f4.u.dtype == f4.w.dtype == np.float32 and (f4.w[0] == 0).all()
    np.testing.assert_allclose(f4.u, vel.u, rtol=1e-6)
    np.testing.assert_array_equal(f4.stretch, vel.stretch)


@pytest.mark.parametrize("partial", ["shrunk", "porous"])
def test_stretch_of_a_column(partial):
    """J is the sum of the wet levels over the true depth at rest, however the metres of a
    partial cell are counted; ``uneven`` is the layer farthest from that one factor."""
    nl, e3b = _bumps()
    mesh = _box(nl, e3b, partial)[0]
    n, e = mesh.sides.n_wet, _elem(mesh, 2, 3)          # 3 levels: 10, 10, 4 m
    e3 = np.where(np.arange(K)[:, None] < mesh.sides.cell_levels[:n], 1.0, np.nan) * 5.0
    e3[:, e] = [11.0, 11.0, 4.4, np.nan, 1e20]          # below the floor: not read
    J, uneven = cell_stretch(e3, mesh.sides, "record 0")
    assert J.shape == (mesh.n_elements,) and J[e] == pytest.approx(1.1, rel=1e-15) and uneven[e] < 1e-15
    e3[:, e] = [13.0, 10.0, 4.0, 0.0, 0.0]              # J = 27 / 24
    J, uneven = cell_stretch(e3, mesh.sides, "record 0")
    assert J[e] == pytest.approx(1.125, rel=1e-15)
    assert uneven[e] == pytest.approx(1.3 / 1.125 - 1.0, rel=1e-13)
    for bad in (np.nan, -40.0):
        e3[1, e] = bad
        with pytest.raises(ValueError, match="1 wet cells.*in record 7"):
            cell_stretch(e3, mesh.sides, "record 7")


# ---------------------------------------------------------------------------
# the thickness of the sides
# ---------------------------------------------------------------------------

def test_side_rules_by_hand():
    """A cell ``a`` (area 1, five levels of 10 m, J = 1.2) and its eastern neighbour ``b`` (area 3,
    levels of 10, 10, 4 m, J = 0.9).  Their side has the levels 10, 10, 4 m."""
    ny, nx = 4, 6
    (flon, flat), _ = _grid(ny, nx)
    e2u, e1v = _widths(flon, flat)
    nl = np.full((ny, nx), K); nl[2, 3] = 3; nl[2, 5] = 3; nl[1, 2] = 0
    e3b = np.full((ny, nx), DZ); e3b[2, 3] = e3b[2, 5] = 4.0
    k = LEVEL
    e3t = np.where(k == nl - 1, e3b, DZ)
    e3u, e3v = e3t.copy(), e3t.copy()
    e3u[..., :-1] = np.minimum(e3t[..., :-1], e3t[..., 1:])
    e3v[:, :-1] = np.minimum(e3t[:, :-1], e3t[:, 1:])
    area = np.ones((ny, nx)); area[2, 3] = 3.0
    mesh = build_nemo_cgrid_mesh(flon, flat, nl > 0, e2u=e2u, e1v=e1v, nlev2d=nl, zw=ZW, e3b=e3b,
                                 e3u0=e3u, e3v0=e3v, area=area)
    a, b, rim, coast = _elem(mesh, 2, 2), _elem(mesh, 2, 3), _elem(mesh, 2, 5), _elem(mesh, 1, 3)
    sides = mesh.sides
    J = np.ones(mesh.n_elements)
    J[a], J[b], J[rim], J[coast] = 1.2, 0.9, 0.9, 1.3
    at = {"inner": sides.cell_sides[a, 1], "rim": sides.cell_sides[rim, 1],
          "closed": sides.cell_sides[coast, 0], "coast": sides.cell_sides[coast, 1]}
    assert at["inner"] == sides.cell_sides[b, 0] and sides.closed_sides[at["closed"]]
    np.testing.assert_array_equal(sides.side_cells[at["inner"]], sorted((a, b)))
    np.testing.assert_array_equal(sides.side_cells[at["rim"]], [rim, -1])
    assert sides.side_cells.dtype == np.int32 and sides.side_cells.shape == (sides.n_sides, 2)

    # level by level: (1 x 0.2 x 10 - 3 x 0.1 x 10) / 4 = -0.25 m on 10 m; in the bottom level
    # (1 x 0.2 x 10 - 3 x 0.1 x 4) / 4 = 0.2 m on 4 m
    layer = side_stretch(J, sides, "layer")
    assert layer.shape == (K, sides.n_sides)
    np.testing.assert_allclose(layer[:, at["inner"]], [0.975, 0.975, 1.05, 1.0, 1.0], rtol=1e-15)
    # one factor: (1 x 0.2 x 50 - 3 x 0.1 x 24) / 4 = 0.7 m on 24 m
    column = side_stretch(J, sides, "column")
    np.testing.assert_allclose(column[:, at["inner"]], [1 + 0.7 / 24] * 3 + [1.0, 1.0], rtol=1e-15)
    for rule in (layer, column):
        # the edge of a crop: the one cell there is; land: nothing to average
        np.testing.assert_allclose(rule[:, at["rim"]], [0.9, 0.9, 0.9, 1.0, 1.0], rtol=1e-15)
        np.testing.assert_array_equal(rule[:, at["closed"]], 1.0)
        np.testing.assert_allclose(rule[:, at["coast"]], 1.15, rtol=1e-15)
    with pytest.raises(ValueError, match="'layer' or 'column', got 'files'"):
        side_stretch(J, sides, "files")


def _on_sides(mesh, u, v):
    """Rasters ``(K, NY, NX)`` of the U and V points on the sides."""
    rd = mesh.reader_data
    return np.concatenate([u.reshape(K, -1)[:, rd.u_faces], v.reshape(K, -1)[:, rd.v_faces]], axis=1)


def test_thickness_of_the_files_wins(tmp_path, capsys):
    """``e3u`` and ``e3v`` are read where both are there, whatever the option says; one alone is not."""
    nl, e3b = _bumps()
    f = nemo_files(tmp_path, stretch=[1.0, 1.3, 0.8], nlev=nl, e3b=e3b)
    for rule in ("layer", "column"):
        mesh, ds, config = _quiet(f.data, f.mesh, nemo_side_thickness=rule)
        assert mesh.sides.moving.side_thickness == "files"
        said = [t for t in capsys.readouterr().out.splitlines() if "moving layers" in t]
        assert len(said) == 1 and "(3 of 3 records), side thickness: files" in said[0]
        np.testing.assert_allclose((mesh.sides.moving.least, mesh.sides.moving.most),
                                   (f.stretch.min(), f.stretch.max()), rtol=1e-14)
        for r in range(3):
            vel = NemoReader.read_velocities(ds, r, mesh, config.mode)
            np.testing.assert_allclose(vel.u, _on_sides(mesh, f.u[r], f.v[r]), rtol=0, atol=1e-15)
            np.testing.assert_allclose(_on_raster(mesh, vel.stretch - 1.0), f.stretch[r] - 1.0, atol=1e-15)
    one = tmp_path / "one"
    one.mkdir()
    f = nemo_files(one, stretch=[1.0, 1.3, 0.8], nlev=nl, e3b=e3b)
    _put(one, "V", e3v=None)
    with warnings.catch_warnings():                    # these speeds belong to neither rule
        warnings.simplefilter("ignore")
        mesh, ds, config = _open(f.data, f.mesh)
    assert mesh.sides.moving.side_thickness == "layer" and not {"e3u", "e3v"} & set(ds.variables)
    vel = NemoReader.read_velocities(ds, 1, mesh, config.mode)
    uo, vo = (xr.load_dataset(one / f"E_grid_{g}.nc")[n].values[1] for g, n in (("U", "uo"), ("V", "vo")))
    np.testing.assert_allclose(vel.u, _on_sides(mesh, uo, vo) * side_stretch(vel.stretch, mesh.sides, "layer"),
                               rtol=1e-15)


@pytest.mark.parametrize("fold", "TF")
def test_fold_and_seam(tmp_path, fold):
    """Global rasters without a halo: the thickness of a side on the fold or the seam is that of its
    point, never with the sign of the velocity; the rule takes the two cells across them."""
    from kelp.readers.nemo._layout import nemo_cgrid_to_canonical
    from tests._nemo_cgrid_orca import strip
    from tests.test_nemo_cgrid import _orca_fields
    g, flon, flat, wet, e2u, e1v, *_ = _orca_fields(fold, False)
    ny, nx = g.canon.shape
    rng = np.random.default_rng(1)

    def fill(a, kind, vector=False):
        return nemo_cgrid_to_canonical(a, g.canon, kind, vector=vector)
    wet = wet > 0.5
    wu, wv = wet.copy(), wet.copy()
    wu[:, :-1] &= wet[:, 1:]; wv[:-1] &= wet[1:]
    wu, wv = fill(wu, "U") > 0, fill(wv, "V") > 0
    area = fill(rng.uniform(1.0, 2.0, (ny, nx)), "T")
    J = fill(rng.uniform(0.7, 1.3, (2, ny, nx)), "T")
    u, v = (fill(rng.uniform(0.1, 1.0, (2, 2, ny, nx)), k, True) * w for k, w in (("U", wu), ("V", wv)))
    ru, rv = (fill(rng.uniform(0.5, 1.5, (2, 2, ny, nx)), k) for k in "UV")
    time = {"time_counter": pd.date_range("2020-01-01", periods=2, freq="h")}
    ones = np.ones((2, ny, nx))
    d2, d3 = (lambda a: (("y", "x"), strip(a, False))), (lambda a: (("z", "y", "x"), strip(a, False)))
    xr.Dataset({"tmask": d3(ones * wet), "nav_lon": (("y", "x"), g.xy["T"][0]),
                "nav_lat": (("y", "x"), g.xy["T"][1]), "glamf": d2(flon), "gphif": d2(flat),
                "e2u": d2(e2u), "e1v": d2(e1v), "e1t": d2(area), "e2t": d2(ones[0]), "e3t_1d": (("z",), [DZ, DZ]),
                **{n: d3(DZ * ones) for n in ("e3t_0", "e3u_0", "e3v_0")}},
               attrs=dict(Iperio=1, Jperio=0, NFold=1, NFtype=fold)).to_netcdf(tmp_path / "mask.nc")
    for name, fields in {"T": {"e3t": DZ * J[:, None] * ones}, "U": {"uo": u, "e3u": DZ * ru},
                         "V": {"vo": v, "e3v": DZ * rv}}.items():
        xr.Dataset({n: (("time_counter", f"depth{name.lower()}", "y", "x"), strip(a, False))
                    for n, a in fields.items()}, coords=time).to_netcdf(tmp_path / f"E_grid_{name}.nc")
    mesh, ds, config = _quiet(tmp_path / "E_grid_T.nc", tmp_path / "mask.nc")
    assert mesh.sides.moving.side_thickness == "files"
    n = mesh.sides.n_wet
    j, i = _ji(mesh)[:n].T
    special = ((j == g.canon.J), (i == 1) | (i == nx - 2))
    assert special[0].any() and special[1].any()

    def seen(a, b):
        """Rasters of U and V points at the sides W, E, S, N of the cells."""
        return np.stack([a[..., j, i - 1], a[..., j, i], b[..., j - 1, i], b[..., j, i]], -1)
    sides = mesh.sides
    vel = NemoReader.read_velocities(ds, 1, mesh, config.mode)
    np.testing.assert_allclose(vel.stretch[:n], J[1, j, i], rtol=1e-15)
    np.testing.assert_allclose(sides.cell_side_sign[:n] * vel.u[:, sides.cell_sides[:n]],
                               seen(u[1] * ru[1], v[1] * rv[1]), rtol=1e-14)
    # the rule by hand, with the neighbour of the raster across seam and fold
    dJ = area * (J[1] - 1.0)
    hu, hv = np.ones((ny, nx)), np.ones((ny, nx))
    hu[:, :-1] += (dJ[:, :-1] + dJ[:, 1:]) / (area[:, :-1] + area[:, 1:])
    hv[:-1] += (dJ[:-1] + dJ[1:]) / (area[:-1] + area[1:])
    want = np.where(seen(wu, wv), seen(fill(hu, "U"), fill(hv, "V")), 1.0)
    raster_edge = np.stack([0 * j, 0 * j, j == 1, 0 * j], -1) > 0      # an open edge: its one cell
    want[raster_edge] = J[1, j, i][j == 1]
    np.testing.assert_allclose(side_stretch(vel.stretch, sides, "layer")[1, sides.cell_sides[:n]], want, rtol=1e-14)


# ---------------------------------------------------------------------------
# when the layers move
# ---------------------------------------------------------------------------

def _told(capsys):
    return [t.strip() for t in capsys.readouterr().out.splitlines() if "moving layers" in t]


def test_what_switches_it_on(tmp_path, capsys):
    """One look at a few records decides for all of them."""
    folder = {n: tmp_path / n for n in ("middle", "rest", "none")}
    for f in folder.values():
        f.mkdir()
    f = nemo_files(folder["middle"], stretch=[1.0, 1.0, 1.2, 1.0, 1.0], records=5)
    mesh, ds, config = _quiet(f.data, f.mesh)
    assert mesh.sides.moving is not None and mesh.sides.moving.most == pytest.approx(1.2)
    assert [NemoReader.read_velocities(ds, r, mesh, config.mode).stretch is None for r in range(5)] == [False] * 5
    assert len(_told(capsys)) == 1

    plain = {}
    for name, stretch in (("rest", 1.0), ("none", None)):
        f = nemo_files(folder[name], stretch=stretch)
        mesh, ds, config = _quiet(f.data, f.mesh)
        assert mesh.sides.moving is None and "nemo_t_files" not in ds.attrs     # nothing is read twice
        assert not {"e3t", "e3u", "e3v"} & set(ds.variables)
        vel = plain[name] = NemoReader.read_velocities(ds, 1, mesh, config.mode)
        assert vel.stretch is None
        assert _told(capsys) == {"rest": [
            "moving layers: at rest (e3t of 3 of 3 records is that of the mesh file)"], "none": [
            "moving layers: no thickness (e3t) in the grid_T files; the layers are taken at rest"]}[name]
    for field in ("u", "w"):
        np.testing.assert_array_equal(getattr(plain["rest"], field), getattr(plain["none"], field))


def test_off_keeps_the_layers_at_rest(tmp_path, capsys):
    """``off``, and a 2-D run: the speeds of the files on the layers at rest, and the old warning."""
    f = nemo_files(tmp_path, stretch=[1.0, 1.3, 0.8])
    with pytest.warns(RuntimeWarning, match=r"up to 20\.0%.*z\*/vvl.*mesh\.moving_layers: auto"):
        mesh, ds, config = _open(f.data, f.mesh, moving_layers="off")
    vel = NemoReader.read_velocities(ds, 1, mesh, config.mode)
    uo, vo = (xr.load_dataset(tmp_path / f"E_grid_{g}.nc")[n].values[1] for g, n in (("U", "uo"), ("V", "vo")))
    np.testing.assert_array_equal(vel.u, _on_sides(mesh, uo, vo))
    assert vel.stretch is None and mesh.sides.moving is None and "e3t" not in ds and not _told(capsys)
    mesh, ds, config = _quiet(f.data, f.mesh, three_d=False)
    assert mesh.sides.moving is None and "e3t" not in ds and not _told(capsys)
    assert NemoReader.read_velocities(ds, 1, mesh, config.mode).stretch is None


def test_off_with_a_thickness_that_has_no_time(tmp_path):
    """``off`` and an ``e3t`` without a time axis in grid_T: nothing to compare, the run goes on.
    Mutant: the time axis not asked for -> red (KeyError)."""
    f = nemo_files(tmp_path, stretch=1.0)
    ds = xr.load_dataset(f.data)
    ds["e3t"] = ds["e3t"].isel(time_counter=0, drop=True)
    ds.to_netcdf(f.data)
    mesh, ds, config = _quiet(f.data, f.mesh, moving_layers="off")
    assert mesh.sides.moving is None and NemoReader.read_velocities(ds, 1, mesh, config.mode).stretch is None


def test_two_openings_of_one_mesh(tmp_path):
    """The decision belongs to the dataset opened last: nothing stays on the mesh."""
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    moving, rest = nemo_files(tmp_path / "a", stretch=[1.0, 1.3, 0.8]), nemo_files(tmp_path / "b", stretch=None)
    config = _config(moving.data, moving.mesh)
    mesh = NemoReader.load_mesh(config.mesh)
    for again, on in ((config, True), (_config(rest.data, moving.mesh), False), (config, True),
                      (_config(moving.data, moving.mesh, three_d=False), False)):
        _open_run_dataset(NemoReader, mesh, again)
        assert (mesh.sides.moving is not None) == on
    _open_run_dataset(NemoReader, mesh, config)
    mesh.reader_data = dataclasses.replace(mesh.reader_data, moving_layers="off")
    ds = _open_run_dataset(NemoReader, mesh, config)
    assert mesh.sides.moving is None
    assert NemoReader.read_velocities(ds, 1, mesh, config.mode).stretch is None


# ---------------------------------------------------------------------------
# what is said
# ---------------------------------------------------------------------------

def test_one_uneven_column_warns(tmp_path):
    nl, e3b = _bumps()
    f = nemo_files(tmp_path, stretch=[1.0, 1.1, 1.2], nlev=nl, e3b=e3b)
    e3t = xr.load_dataset(f.data)["e3t"].values
    e3t[2, 0, 4, 8] *= 1.02
    _put(tmp_path, "T", e3t=e3t)
    with pytest.warns(RuntimeWarning, match=r"1 column .*not stretched evenly.*1\.6%.*one factor per "
                                            "column is used") as told:
        mesh, ds, config = _open(f.data, f.mesh)
    assert len(told) == 1 and mesh.sides.moving is not None
    vel = NemoReader.read_velocities(ds, 2, mesh, config.mode)
    assert _on_raster(mesh, vel.stretch)[4, 8] == pytest.approx(e3t[2, :, 4, 8].sum() / 50.0, rel=1e-14)


def test_a_wet_cell_without_a_thickness_is_refused(tmp_path):
    """One missing level is no thinner column: the record is named, before any output."""
    f = nemo_files(tmp_path, stretch=[1.0, 1.1, 1.2])
    e3t = xr.load_dataset(f.data)["e3t"].values
    e3t[1, 2, 3, 3] = np.nan
    _put(tmp_path, "T", e3t=e3t)
    with pytest.raises(ValueError, match="1 wet cells have no thickness.*2020-01-01T01:00"):
        _open(f.data, f.mesh)


def test_the_better_side_rule_is_named(tmp_path, capsys):
    """The files hold no ``e3u``, their speeds belong to the layer rule, which closes the surface."""
    nl, e3b = _bumps()
    f = nemo_files(tmp_path, stretch=[1.0, 1.05, 1.1, 1.25, 1.2, 1.15], records=6, side=None, nlev=nl, e3b=e3b)
    mesh, _, _ = _quiet(f.data, f.mesh)
    (line,) = _told(capsys)
    assert mesh.sides.moving.side_thickness == "layer"
    assert "(6 of 6 records)" in line and "side thickness: layer rule (surface residual " in line
    assert float(line.split("residual ")[1].split()[0]) < 1e-15
    column = float(line.split("column rule ")[1].split(")")[0])
    assert column > 1e-5
    with pytest.warns(RuntimeWarning, match=r"mesh\.nemo_side_thickness: column .*valid: "
                                            r"mesh\.nemo_side_thickness: layer") as told:
        mesh, _, _ = _open(f.data, f.mesh, nemo_side_thickness="column")
    assert len(told) == 1 and mesh.sides.moving.side_thickness == "column"
    assert "side thickness: column rule (surface residual " in _told(capsys)[0]


def test_equal_side_rules_are_silent(tmp_path, capsys):
    """Columns of nearly one depth: the residual of the column rule is far below the motion of the
    surface, though many times the rounding of the other: which rule is right does not matter."""
    e3b = np.full((NY, NX), DZ); e3b[2, 4:7] = 9.9
    f = nemo_files(tmp_path, stretch=[1.0, 1.3, 0.8], side=None, e3b=e3b)
    for rule in ("layer", "column"):
        _quiet(f.data, f.mesh, nemo_side_thickness=rule)
        line = _told(capsys)[0]
        assert f"side thickness: {rule} rule (surface residual" in line
    own, other = float(line.split("residual ")[1].split()[0]), float(line.split("layer rule ")[1].split(")")[0])
    assert own > 100 * other


@pytest.mark.parametrize("why", ["one record", "no readable time"])
def test_rules_that_cannot_be_compared(tmp_path, capsys, why):
    f = nemo_files(tmp_path, stretch=[1.0, 1.3], records=2, side=None)
    for g in "TUV":
        ds = xr.load_dataset(tmp_path / f"E_grid_{g}.nc")
        ds = ds.isel(time_counter=[1]) if why == "one record" else ds.drop_vars("time_counter")
        ds.to_netcdf(tmp_path / f"E_grid_{g}.nc")
    mesh, _, _ = _quiet(f.data, f.mesh)
    assert mesh.sides.moving.side_thickness == "layer"
    assert f"side thickness: layer rule (not compared with the column rule: {why});" in _told(capsys)[0]


# ---------------------------------------------------------------------------
# the options
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("option,value", [("moving_layers", "off"), ("nemo_side_thickness", "column")])
def test_options_of_the_cgrid_path_only(tmp_path, option, value):
    f = nemo_files(tmp_path, stretch=1.0)
    with pytest.raises(ValueError, match=f"mesh.{option}: {value}.*nemo_grid: cgrid"):
        NemoReader.load_mesh(MeshConfig(type="nemo", meshpath=f.mesh, options={option: value}))
    NemoReader.load_mesh(MeshConfig(type="nemo", meshpath=f.mesh))
    with pytest.raises(ValueError, match=f"mesh.{option} must be "):
        MeshConfig(type="nemo", options={"nemo_grid": "cgrid", option: "x"})


def test_an_option_enters_the_record_off_its_default_only():
    """A run with the defaults has the record it had before there were such options."""
    from kelp.readers._declare import record_mesh_section
    at_default = record_mesh_section(MeshConfig(type="nemo", options={"nemo_grid": "cgrid"}))
    assert not {"moving_layers", "nemo_side_thickness"} & set(at_default)
    section = record_mesh_section(MeshConfig(type="nemo", options={
        "nemo_grid": "cgrid", "moving_layers": "off", "nemo_side_thickness": "column"}))
    assert section == {**at_default, "moving_layers": "off", "nemo_side_thickness": "column"}


def test_no_water_through_a_moving_surface_in_any_cell():
    """``close_surface`` alone: exact zeros at the surface, at every floor and below it."""
    nl, e3b = _bumps()
    mesh = _box(nl, e3b)[0]
    F = np.random.default_rng(0).normal(size=(K + 1, mesh.n_elements))
    W = close_surface(F, mesh.sides)
    levels = mesh.sides.cell_levels
    at = np.arange(K + 1)[:, None]
    assert (W[0] == 0).all() and (W[at.repeat(mesh.n_elements, 1) >= levels] == 0).all()
    e = _elem(mesh, 2, 3)                               # floor at 24 m, interfaces at 10 and 20 m
    np.testing.assert_allclose(W[1:3, e], [F[1, e] - 14 / 24 * F[0, e], F[2, e] - 4 / 24 * F[0, e]], rtol=1e-14)


def test_a_bare_off_is_off(tmp_path):
    """YAML reads ``moving_layers: off`` without quotes as False.  Mutant: refused as False."""
    path = tmp_path / "run.yaml"
    path.write_text("mesh: {type: nemo, meshpath: m.nc, nemo_grid: cgrid, moving_layers: off}\n"
                    "data: {ncinput: a.nc, inicloud: s.dat}\nmode: {}\nnumerics: {}\ntime: {}\n")
    assert load_config(str(path)).mesh.options["moving_layers"] == "off"


def test_a_tide_that_is_at_rest_in_the_records_looked_at_first(tmp_path, capsys):
    """Half periods of a tide between the first, the middle and the last record: all three are at
    mean water.  Mutant: only these three looked at -> layers at rest, and nothing said."""
    k = np.arange(13)
    f = nemo_files(tmp_path, stretch=1.0 + 0.1 * np.sin(np.pi * k / 6), records=k.size)
    mesh = _open(f.data, f.mesh)[0]
    assert mesh.sides.moving is not None and _told(capsys)[0].startswith("moving layers: J from 0.9")


def test_layers_at_rest_are_told(tmp_path, capsys):
    """Files with an ``e3t`` that stands still."""
    f = nemo_files(tmp_path, stretch=1.0, records=5)
    assert _open(f.data, f.mesh)[0].sides.moving is None
    assert _told(capsys) == ["moving layers: at rest (e3t of 5 of 5 records is that of the mesh file)"]
