"""``diffusion.var_az`` in the readers of MITgcm, MOM6, ICON-O, Oceananigans and currents at cell centres:
where the field must lie, which rows go to which interfaces, what is refused and what gives a warning.

The files come from the generators of the readers' own tests; a diffusivity is written into them as the
model writes it, another number in every cell, record and interface.  Water columns are compared with
:func:`_columns`, which takes the floor from the case and not from the mesh.
"""
import warnings

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.core.config import load_config
from kelp.readers import _open_run_dataset, get_reader, load_run_mesh
from tests import _mitgcm_files as mit
from tests._icon_files import Patch
from tests._icon_files import write as icon_files
from tests._info_refusal import info_error, refusal
from tests._mom6_files import FILL
from tests._mom6_files import Case as Mom6Case
from tests._mom6_files import write as mom6_files
from tests.test_centre_and_oceananigans_runs import ZW as ZC
from tests.test_centre_and_oceananigans_runs import _files as centre_files
from tests.test_mitgcm_reader import _track, kelp

ZM = np.array([0.0, 10.0, 30.0, 60.0])
#: m, 0 = land; the cell [1, 1] has its floor inside the second layer of both ZM and ZC
FLOOR = np.pad(np.array([[16.0, 60.0, 35.0, 8.0], [60.0, 0.0, 60.0, 18.0], [28.0, 45.0, 60.0, 60.0]]), 1)
KAPPA_C, KAPPA_U = "\u03bac", "\u03bau"
AZ = {"enabled": True, "az_enabled": True, "az_dt_sub_max": 120.0}


def _numbers(*shape, seed=5):
    return np.random.default_rng(seed).uniform(0.01, 0.05, shape)


def _columns(a, floor, zw):
    """``A_z`` on the interfaces ``zw`` ``(K+1, cells)``: the rows ``a`` above the floor, from the lowest
    of them on the line to 0 at the floor."""
    out = np.zeros((zw.size, floor.size))
    for c, b in enumerate(floor):
        n = np.searchsorted(zw, b)                      # the interfaces above the floor
        out[:n, c] = a[:n, c]
        out[n:, c] = a[n - 1, c] * (b - zw[n:]) / (b - zw[n - 1])
    return out


def _yaml(folder, reader, grid, files, name, *, seeds=((0.0, 0.0, 5.0),), tag="run", n_steps=1, dt=600.0, **more):
    """The configuration of a 3-D run on the files; ``more``: sections."""
    stamp = ({"time_stamp": "instant", "time_window": "1 d"} if reader == "lonlat_centre" else
             {"time_averaging": "instant"})
    raw = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": dt, "integrator": "rk2", "temporal_interp": True, "diffusion": {**AZ, "var_az": name}},
           "mesh": {"type": reader, "meshpath": str(grid), **({"rho0": 1035.0} if reader == "mom6" else {})},
           "data": {"ncinput": files if isinstance(files, list) else str(files), **stamp,
                    "inicloud": str(folder / f"{tag}.dat"), "output_path": str(folder / f"{tag}.zarr")},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    for key, value in more.items():
        raw[key] = {**raw.get(key, {}), **value}
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _read(path, record=0):
    """``(mesh, A_z of one record, the cells of the raster that its columns belong to)``."""
    config = load_config(str(path))
    reader = get_reader(config.mesh.type)
    mesh = load_run_mesh(reader, config)
    ds = _open_run_dataset(reader, mesh, config)
    reader.prepare(mesh, ds, mode_cfg=config.mode)
    vel = reader.read_velocities(ds, record, mesh, config.mode, diffusion=config.numerics.diffusion)
    n = mesh.sides.n_wet
    assert vel.az.shape[1] == mesh.n_elements and not vel.az[:, n:].any()
    return mesh, vel.az[:, :n], mesh.reader_data.cells[:n]


def _refused(path):
    """The one text of ``kelp run`` and ``kelp info``; no output exists."""
    said = info_error(path)
    with refusal() as err:
        kelp(["run", str(path)])
    assert str(err.value) == said and not path.with_suffix(".zarr").exists()
    return said


# ---------------------------------------------------------------------------
# the files of each model
# ---------------------------------------------------------------------------

def _mitgcm(folder, form="xmitgcm", add=None, **more):
    """``add(data, (time, row, column))`` puts a field into the data."""
    b = mit.box(4.4, 0.1, 6, -0.5, 0.5, 5, lowest=1)
    grid, data = mit.make(form, mit.uniform(0.0, 0.0), b, **more)
    d = mit.DIMS[form]
    if add is not None:
        data = add(data, (d[0], d[4], d[6]))
    mit.save(folder, grid, data)
    n = b.levels
    return b, np.where(n > 0, mit.ZW[n - 1] + b.share * mit.DZ[n - 1], 0.0).ravel()


def _mom6(folder, add, *, floor=FLOOR, layout="symmetric", eta=0.0):
    c, (ny, nx) = Mom6Case(floor, ZM), floor.shape
    return mom6_files(folder, c, np.zeros((2, 3, ny, nx + 1)), np.zeros((2, 3, ny + 1, nx)), layout=layout,
                      eta=eta, times=[0.0, 1.0], change=add)


def _icon(folder, style="model"):
    p = Patch(zw=ZM)
    still = np.zeros((2, 3, p.size))
    grid, out = icon_files(folder, p, still, still, times=[0.0, 1.0], style=style)
    return p, np.where(p.levels > 0, ZM[p.levels], 0.0), grid, out


def _centre(kind, folder, add, *, floor=FLOOR, **more):
    """``add(ds)`` gives the dataset with the field."""
    ny, nx = floor.shape
    centre_files(kind, folder, 10.0 + 0.1 * np.arange(nx + 1), 40.0 + 0.1 * np.arange(ny + 1), floor,
                 lambda x, y: 0.0 * x, lambda x, y: 0.0 * x, amp=(1.0, 1.0), **more)
    name = "cur.nc" if kind == "lonlat_centre" else "a.nc"
    with xr.open_dataset(folder / name, decode_times=False) as ds:
        ds = ds.load()
    add(ds).to_netcdf(folder / name)
    return folder / ("static.nc" if kind == "lonlat_centre" else name), folder / name


def _faces_of_boxes(a, floor):
    """The field of Oceananigans on ``z_aaf``, the bottom first: 0 at the surface and at the first face at
    or below the floor, no number inside the ground."""
    zw = ZC[:, None, None]
    lower = np.r_[0.0, ZC[:-1]][:, None, None]          # the interface above
    a = np.where(zw < floor, a, np.where(lower < floor, 0.0, np.nan))
    return a[:, ::-1]


def _oceananigans(folder, a, name=KAPPA_C, floor=FLOOR, **more):
    lat, lon = "\u03c6_aca", "\u03bb_caa"
    z = "r" if "eta" in more else "z"
    return _centre("oceananigans", folder, lambda ds: ds.assign(
        {name: (("time", f"{z}_aaf", lat, lon), _faces_of_boxes(a, floor))}), floor=floor, **more)


# ---------------------------------------------------------------------------
# the values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("form,axis", [("xmitgcm", "k_l"), ("gluemnc", "Zld000004")])
def test_mitgcm_the_upper_faces(tmp_path, form, axis):
    """K rows, the upper faces of the layers, the last part of the column down to the floor of the partial
    cell; the diagnostics of the model name the axis and give no depths.  Mutants: the rows upside down;
    the thickness of the whole layer taken for the partial cell."""
    a = _numbers(2, 4, 5, 6)

    def add(ds, d):
        ds["KPPdiffT"] = (d[0], axis, *d[1:]), a
        return ds.assign_coords(Zl=("k_l", -mit.ZW[:-1]), k_l=np.arange(4)) if axis == "k_l" else ds
    _, floor = _mitgcm(tmp_path, form, add)
    path = _yaml(tmp_path, "mitgcm", tmp_path / "grid.nc", tmp_path / "data.nc", "KPPdiffT")
    mesh, got, cells = _read(path, 1)
    want = _columns(a[1].reshape(4, -1), floor, mit.ZW)[:, cells]
    np.testing.assert_allclose(got, want, rtol=1e-6)
    assert mesh.sides.n_wet > 5 and (got[-1] < 0).any()             # a floor above the lowest interface


@pytest.mark.parametrize("layout", ["symmetric", "plain"])
def test_mom6_all_interfaces(tmp_path, layout):
    """K+1 rows on ``z_i``; the cells of a file are the same in both layouts.  By hand: in the cell with
    its floor at 16 m the line from A at 10 m through 0 at 16 m is at 30 m -14/6 A.
    Mutant: the rows of the file taken at the lower faces."""
    a = _numbers(2, 4, *FLOOR.shape)

    def add(ds):
        there = np.concatenate([FLOOR[None] > 0, FLOOR > ZM[:-1, None, None]])
        return ds.assign(Kd_heat=(("time", "z_i", "yh", "xh"), np.where(there, a, FILL),
                                  {"_FillValue": FILL, "missing_value": FILL}))
    static, out = _mom6(tmp_path, add, layout=layout)
    _, got, cells = _read(_yaml(tmp_path, "mom6", static, out, "Kd_heat"), 1)
    np.testing.assert_allclose(got, _columns(a[1].reshape(4, -1), FLOOR.ravel(), ZM)[:, cells], rtol=1e-6)
    column = got[:, np.flatnonzero(cells == FLOOR.shape[1] + 1)[0]]
    np.testing.assert_allclose(column[:3], [a[1, 0, 1, 1], a[1, 1, 1, 1], -14.0 / 6.0 * a[1, 1, 1, 1]], rtol=1e-6)


def test_icon_the_model_output(tmp_path):
    """Beside u in one file on the axis ``depth_2``, with the units the model writes by mistake.
    Mutant: the diffusivity taken for a variable in the layers."""
    p, floor, grid, out = _icon(tmp_path)
    a = _numbers(2, 4, p.size)
    with xr.open_dataset(out, decode_times=False) as ds:
        ds = ds.load()
    ds["A_tracer_v_to"] = ("time", "depth_2", "ncells"), a, {"units": "kg/kg"}
    ds.assign_coords(depth_2=("depth_2", ZM)).to_netcdf(out)
    _, got, cells = _read(_yaml(tmp_path, "icon", grid, out, "A_tracer_v_to"), 1)
    np.testing.assert_allclose(got, _columns(a[1], floor, ZM)[:, cells], rtol=1e-6)


def test_icon_a_file_of_its_own_comes_first(tmp_path):
    """CMIP6 calls the levels of u and the interfaces ``lev``, each in its own file.  Mutant: the levels of
    the mesh from the first file with that name (0, 10, 30, 60 m)."""
    p, floor, grid, out = _icon(tmp_path, "cmip6")
    a = _numbers(2, 4, p.size)
    with xr.open_dataset(tmp_path / "uo.nc", decode_times=False) as ds:
        ds = ds.load().isel(lev=0, drop=True)
    ds["difvho"] = ("time", "lev", "i"), a
    ds.drop_vars("uo").assign_coords(lev=("lev", ZM)).to_netcdf(tmp_path / "difvho.nc")
    path = _yaml(tmp_path, "icon", grid, [str(tmp_path / "difvho.nc"), *out], "difvho")
    mesh, got, cells = _read(path)
    np.testing.assert_allclose(mesh.sides.vertical.zw, ZM)
    np.testing.assert_allclose(got, _columns(a[0], floor, ZM)[:, cells], rtol=1e-6)


def test_oceananigans_the_bottom_first(tmp_path):
    """The rows begin at the bottom, 0 at the surface and at the floor, no number in the ground.
    Mutants: the rows as the files have them; a gap in the ground refused."""
    a = _numbers(2, 5, *FLOOR.shape)
    a[:, 0] = 0.0
    mesh, data = _oceananigans(tmp_path, a)
    _, got, cells = _read(_yaml(tmp_path, "oceananigans", mesh, data, KAPPA_C), 1)
    np.testing.assert_allclose(got, _columns(a[1].reshape(5, -1), FLOOR.ravel(), ZC)[:, cells], rtol=1e-6)


def test_lonlat_centre_a_field_of_another_file(tmp_path):
    """On the interfaces half way between the levels of the currents, one row for the top of each layer, in
    ``data.ncinput_scalars``.  Mutant: only the files of the currents looked at."""
    a, found = _numbers(2, 4, *FLOOR.shape), {}

    def add(ds):
        found["ds"] = ds
        return ds
    mesh, data = _centre("lonlat_centre", tmp_path, add)
    d = found["ds"].uo.dims
    own = found["ds"][["time", "latitude", "longitude"]].assign(
        kz=((d[0], "depth_w", *d[2:]), np.where(FLOOR > ZC[:-1, None, None], a, np.nan)))
    own.assign_coords(depth_w=("depth_w", ZC[:-1], {"units": "m", "positive": "down"})).to_netcdf(tmp_path / "kz.nc")
    path = _yaml(tmp_path, "lonlat_centre", mesh, data, "kz", data={"ncinput_scalars": str(tmp_path / "kz.nc")},
                 mode={"w_source": "zero"})
    _, got, cells = _read(path, 1)
    np.testing.assert_allclose(got, _columns(a[1].reshape(4, -1), FLOOR.ravel(), ZC)[:, cells], rtol=1e-6)


# ---------------------------------------------------------------------------
# moving layers, several tiles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reader", ["mitgcm", "oceananigans"])
def test_layers_that_move_keep_the_rows(tmp_path, reader):
    """The field stays on the interfaces at rest, the kick stretches them.  Mutant: the depths of the
    interfaces of the moment."""
    if reader == "mitgcm":
        a = _numbers(2, 4, 5, 6)

        def add(ds, d):
            ds["GGL90Kr"] = (d[0], "Zl", *d[1:]), a
            ds["ETAN"] = ds.ETAN.dims, np.ones(ds.ETAN.shape)
            return ds.assign_coords(Zl=("Zl", -mit.ZW[:-1]))
        _, floor = _mitgcm(tmp_path, add=add)
        path = _yaml(tmp_path, reader, tmp_path / "grid.nc", tmp_path / "data.nc", "GGL90Kr",
                     mesh={"moving_layers": "rstar"})
        zw = mit.ZW
    else:
        a, floor, zw = _numbers(2, 5, *FLOOR.shape), FLOOR.ravel(), ZC
        a[:, 0] = 0.0
        path = _yaml(tmp_path, reader, *_oceananigans(tmp_path, a, eta=(1.0, -1.0)), KAPPA_C)
    mesh, got, cells = _read(path)
    assert mesh.sides.moving is not None
    np.testing.assert_allclose(got, _columns(a[0].reshape(a.shape[1], -1), floor, zw)[:, cells], rtol=1e-6)


@pytest.mark.parametrize("layout", ["llc", "cs"])
def test_mitgcm_tiles(tmp_path, layout):
    """The tiles of ``cs`` stand between the rows and the columns.  Mutant: the field not brought to
    the order of the cells of u."""
    from tests.test_mitgcm_tiles import TILES
    b = mit.box(3.0, 0.1, 26, -1.3, 1.3, 26)
    grid, data = mit.in_tiles(*mit.make("xmitgcm", mit.uniform(0.0, 0.0), b), b.corners, TILES, 6, layout)
    a = _numbers(*data.THETA.shape)
    data["KPPdiffS"] = tuple("k_l" if d == "k" else d for d in data.THETA.dims), a
    mit.save(tmp_path, grid, data.assign_coords(Zl=("k_l", -mit.ZW[:-1])))
    path = _yaml(tmp_path, "mitgcm", tmp_path / "grid.nc", tmp_path / "data.nc", "KPPdiffS")
    mesh, got, cells = _read(path, 1)
    a = a[1] if layout == "llc" else np.moveaxis(a[1], 2, 1)
    top = a.reshape(4, -1)[:, cells]
    wet = np.arange(4)[:, None] < mesh.sides.cell_levels[:mesh.sides.n_wet]
    np.testing.assert_allclose(got[:4][wet], top[wet], rtol=1e-6)


# ---------------------------------------------------------------------------
# what is refused, what is told
# ---------------------------------------------------------------------------

ADVICE = ("; A_z must be given at the cell centres, at the interfaces of the layers. Values inside the layers are "
          "not averaged to them: a thin layer without mixing would be lost. Take ")


def test_mitgcm_layer_centres_are_refused(tmp_path):
    """The field that fits is named.  Mutant: the number of rows alone looked at (K rows fit)."""
    def add(ds, d):
        ds["mine"] = ds.THETA.dims, np.ones(ds.THETA.shape)
        ds["KPPdiffT"] = (d[0], "Zl", *d[1:]), np.ones((2, 4, 5, 6))
        return ds.assign_coords(Zl=("Zl", -mit.ZW[:-1]))
    _mitgcm(tmp_path, add=add)
    said = _refused(_yaml(tmp_path, "mitgcm", tmp_path / "grid.nc", tmp_path / "data.nc", "mine"))
    assert said == f"MITgcm reader: diffusion.var_az: mine lies on the layer centres (Z){ADVICE}KPPdiffT"


def test_mom6_layer_centres_are_refused(tmp_path):
    static, out = _mom6(tmp_path, lambda ds: ds.assign(
        Kd_layer=(("time", "z_l", "yh", "xh"), np.ones((2, 3, *FLOOR.shape)))))
    said = _refused(_yaml(tmp_path, "mom6", static, out, "Kd_layer"))
    assert f"Kd_layer lies on the layer centres (z_l){ADVICE}Kd_interface or Kd_heat or" in said
    assert said.endswith("of the model, or the constant az_const")


def test_mom6_the_layers_of_the_model_are_refused(tmp_path):
    """``zi``: the module ocean_model of the diag_table; its layers are not the levels of the run."""
    static, out = _mom6(tmp_path, lambda ds: ds.assign(
        Kd_heat=(("time", "zi", "yh", "xh"), np.ones((2, 4, *FLOOR.shape)))))
    said = _refused(_yaml(tmp_path, "mom6", static, out, "Kd_heat"))
    assert "Kd_heat lies on zi, the layers of the model itself" in said and "ocean_model_z" in said


def test_icon_layer_centres_are_refused(tmp_path):
    p, _, grid, out = _icon(tmp_path)
    with xr.open_dataset(out, decode_times=False) as ds:
        ds = ds.load()
    ds["kz"] = ds.u.dims, np.ones(ds.u.shape)
    ds.to_netcdf(out)
    said = _refused(_yaml(tmp_path, "icon", grid, out, "kz"))
    assert f"kz lies on the layer centres (depth){ADVICE}A_tracer_v_to or" in said


def test_oceananigans_layer_centres_are_refused(tmp_path):
    mesh, data = _centre("oceananigans", tmp_path, lambda ds: ds.assign({KAPPA_C: 0.0 * ds["T"] + 1.0}))
    said = _refused(_yaml(tmp_path, "oceananigans", mesh, data, KAPPA_C))
    assert f"{KAPPA_C} lies on the layer centres (z_aac){ADVICE}" in said


@pytest.mark.parametrize("sampled", [False, True])
def test_lonlat_centre_layer_centres_are_refused(tmp_path, sampled):
    """What a product with a diffusivity at the levels of the currents gets, also when the run samples it.
    Mutant: a sampled variable not looked at -> the values of the centres mix the particles."""
    mesh, data = _centre("lonlat_centre", tmp_path, lambda ds: ds.assign(difvho=0.0 * ds.uo + 1.0))
    mode = {"w_source": "zero", **({"sample_vars": ["difvho"]} if sampled else {})}
    said = _refused(_yaml(tmp_path, "lonlat_centre", mesh, data, "difvho", mode=mode))
    assert said.endswith(f"diffusion.var_az: difvho lies on the layer centres (depth){ADVICE}the constant az_const")


def test_a_field_on_the_sides_is_refused(tmp_path):
    def add(ds, d):
        ds["mine"] = (d[0], "Zl", d[1], ds.UVEL.dims[-1]), np.ones((2, 4, 5, 6))
        return ds.assign_coords(Zl=("Zl", -mit.ZW[:-1]))
    _mitgcm(tmp_path, add=add)
    said = _refused(_yaml(tmp_path, "mitgcm", tmp_path / "grid.nc", tmp_path / "data.nc", "mine"))
    assert "does not lie at the cell centres" in said


def test_a_missing_name_gets_the_ones_that_fit(tmp_path):
    static, out = _mom6(tmp_path, lambda ds: ds.assign(
        Kd_salt=(("time", "z_i", "yh", "xh"), np.ones((2, 4, *FLOOR.shape)))))
    said = _refused(_yaml(tmp_path, "mom6", static, out, "Kd"))
    assert "diffusion.var_az: Kd is not in the files of data.ncinput, which hold " in said
    assert said.endswith("; take Kd_salt")


def test_a_gap_in_the_water_is_refused(tmp_path):
    a = np.ones((2, 4, *FLOOR.shape))
    a[0, 1, 1, 2] = np.nan
    static, out = _mom6(tmp_path, lambda ds: ds.assign(Kd_heat=(("time", "z_i", "yh", "xh"), a)))
    said = _refused(_yaml(tmp_path, "mom6", static, out, "Kd_heat"))
    assert "'Kd_heat': 1 wet cells have no value at an interface above their sea floor in the record of 2000-" in said


@pytest.mark.parametrize("fit", [True, False])
def test_a_viscosity_gives_a_warning(tmp_path, fit):
    """The run goes on; the diffusivity of the files is named."""
    a = _numbers(2, 5, *FLOOR.shape)
    mesh, data = _oceananigans(tmp_path, a, KAPPA_U)
    if fit:
        with xr.open_dataset(data, decode_times=False) as ds:
            ds = ds.load()
        ds.assign({KAPPA_C: ds[KAPPA_U]}).to_netcdf(data)
    with pytest.warns(RuntimeWarning, match=f"{KAPPA_U} is a viscosity.*" + (
            f"take {KAPPA_C}$" if fit else "which these files do not hold$")):
        _read(_yaml(tmp_path, "oceananigans", mesh, data, KAPPA_U))


def test_a_diffusivity_gives_no_warning(tmp_path):
    mesh, data = _oceananigans(tmp_path, _numbers(2, 5, *FLOOR.shape))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _read(_yaml(tmp_path, "oceananigans", mesh, data, KAPPA_C))


@pytest.mark.parametrize("depth,text", [
    ([0.0, 9.5, 31.0], None), ([10.0, 30.0, 60.0], "lies at other depths than the interfaces of the mesh (z)")])
def test_the_depths_of_the_rows(depth, text):
    """Within a tenth of a layer; the lower faces of the layers do not fit."""
    from kelp.readers._az import off_interfaces
    assert off_interfaces(np.array(depth), ZM, "z") == text


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reader", ["mom6", "oceananigans"])
def test_particles_stay_evenly_spread(tmp_path, reader):
    """A closed column of still water, 60 m deep, ``A_z`` up to 0.05 m2/s and 0 at one interface inside:
    particles that begin evenly spread move and stay evenly spread, and none passes that interface.
    Mutant: the rows upside down -> another interface stops them."""
    floor = np.pad(np.full((2, 2), 60.0), 1)
    if reader == "mom6":
        stop, rows = 10.0, np.array([0.03, 0.0, 0.05, 0.0])
        place = 5.3, 50.15
        path = _mom6(tmp_path, lambda ds: ds.assign(Kd_interface=(
            ("time", "z_i", "yh", "xh"), rows[:, None, None] * np.ones((2, 1, *floor.shape)))), floor=floor)
        name = "Kd_interface"
    else:
        stop, rows = 40.0, np.array([0.0, 0.03, 0.05, 0.0, 0.0])
        place = 10.15, 40.15
        path = _oceananigans(tmp_path, rows[:, None, None] * np.ones((2, 1, *floor.shape)), floor=floor)
        name = KAPPA_C
    n = 1200
    z = 60.0 * (np.arange(n) + 0.5) / n
    out, *_ = _track(_yaml(tmp_path, reader, *path, name, seeds=[(*place, d) for d in z], dt=1200.0, n_steps=18))
    now = out["z"][:, -1]
    count = np.histogram(now, 6, (0.0, 60.0))[0]
    np.testing.assert_array_equal(now < stop, z < stop)
    assert np.sqrt(np.mean((now - z) ** 2)) > 10.0
    assert np.abs(count - n / 6).max() < 4.0 * np.sqrt(n / 6 * 5 / 6), count
