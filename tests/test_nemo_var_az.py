"""The field of ``A_z`` (``diffusion.var_az``) of the NEMO C-grid reader: from the W points of
the files to ``VelocityField.az``, and what is refused before a run starts.

Synthetic files of ``test_nemo_cgrid3d._write_case`` with the field in grid_T; the reader and
``readers.check_az_source`` are called as a run calls them.
"""
import numpy as np
import pytest
import xarray as xr

from kelp.core.config import (AppConfig, DataConfig, DiffusionConfig, MeshConfig, ModeConfig,
                              NumericsConfig, TimeConfig)
from kelp.core.io import LazyLerpField
from kelp.numerics.diffusion import az_column_value_gradient
from kelp.readers import _open_run_dataset, _prepare_dataset, check_az_source
from kelp.readers._sides import az_at_interfaces
from kelp.readers.nemo import NemoReader
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, ZW, _write_case

MID = ZW[:-1] + DZ / 2
W_POINTS = "A_z must be given at the layer interfaces (the W points: votkeavt, avt, difvho)"
NT = 3


def _columns():
    """Wet levels 0 to K and the thickness of the lowest one: the coast, partial cells, full ones."""
    rng = np.random.default_rng(3)
    nl = rng.integers(2, K + 1, (NY, NX))
    nl[0], nl[-1], nl[:, 0], nl[:, -1] = 0, 0, 0, 0
    e3b = np.where(rng.random((NY, NX)) < 0.5, DZ, rng.uniform(3.0, 9.0, (NY, NX)))
    return nl, e3b


def _values(rows, seed=8):
    """Another number at every record, level and point (m2/s)."""
    return np.random.default_rng(seed).uniform(1e-4, 1e-2, (NT, rows, NY, NX))


def _files(tmp_path, a, *, nl=None, e3b=None, dim="depthw", depths=None, fill=None):
    """The files of a run with ``avt`` = ``a`` (records, [levels,] y, x) in grid_T."""
    tmp_path.mkdir(exist_ok=True)
    own = _columns()
    nl, e3b = own[0] if nl is None else nl, own[1] if e3b is None else e3b
    still = np.zeros((K, NY, NX))
    grid_t, mask = _write_case(tmp_path, nl, e3b, still, still, n_time=NT)
    with xr.open_dataset(grid_t) as ds:
        ds = ds.load()
    ds["avt"] = ("time_counter", *((dim,) if a.ndim == 4 else ()), "y", "x"), a
    if depths is not None:
        ds = ds.assign_coords({dim: (dim, np.asarray(depths, np.float32), {"units": "m"})})
    ds.to_netcdf(tmp_path / "with_grid_T.nc", encoding={"avt": {"_FillValue": fill}})
    for g in "UV":
        (tmp_path / f"E_grid_{g}.nc").rename(tmp_path / f"with_grid_{g}.nc")
    return str(tmp_path / "with_grid_T.nc"), mask


def _config(files, *, dt=600.0, three_d=True, diffusion=None, **time_):
    grid_t, mask = files
    return AppConfig(
        mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d),
        mesh=MeshConfig(type="nemo", meshpath=mask, options={"nemo_grid": "cgrid"}),
        data=DataConfig(ncinput=grid_t, time_averaging="instant"),
        numerics=NumericsConfig(dt=dt, diffusion=diffusion or DiffusionConfig(
            enabled=True, az_enabled=True, var_az="avt")),
        time=TimeConfig(**{"start_time_idx": 0, "n_steps": 2, **time_}))


def _open(config):
    """Mesh and dataset as a run opens them, after the check of the source."""
    mesh = NemoReader.load_mesh(config.mesh)
    ds = _open_run_dataset(NemoReader, mesh, config)
    _prepare_dataset(NemoReader, mesh, ds, config.mode)
    check_az_source(config, NemoReader, mesh, ds)
    return mesh, ds


def _refusal(config):
    with pytest.raises(ValueError) as err:
        _open(config)
    return str(err.value)


def _read(config, mesh, ds, record=0, **more):
    return NemoReader.read_velocities(ds, record, mesh, config.mode,
                                      diffusion=config.numerics.diffusion, **more)


def _raster_index(mesh):
    """Row and column of every wet cell, from its longitude and latitude alone."""
    n = mesh.sides.n_wet
    return (np.rint(mesh.elem_center_lat[:n] / D + 0.5).astype(int),
            np.rint(mesh.elem_center_lon[:n] / D + 0.5).astype(int))


# -- the values ---------------------------------------------------------------------------------

@pytest.mark.parametrize("rows", [K, K + 1])
def test_the_field_at_the_interfaces(tmp_path, rows):
    """Every wet cell holds the numbers of its own row and column down to its lowest layer, and
    below the line to 0 at its floor; the tops of the layers or all interfaces are one field.
    Mutant: the raster not laid out flat before the cells are taken -> red."""
    a = _values(K + 1)
    nl, e3b = _columns()
    config = _config(_files(tmp_path, a[:, :rows], depths=ZW[:rows]))
    mesh, ds = _open(config)
    j, i = _raster_index(mesh)
    assert np.unique(j).size >= 3 and np.unique(i).size >= 3
    n, e = nl[j, i], np.arange(mesh.sides.n_wet)
    np.testing.assert_array_equal(n, mesh.sides.cell_levels[e])
    top = ZW[n - 1]
    for record in range(NT):
        for float32 in (False, True):
            az = _read(config, mesh, ds, record, velocity_float32=float32).az
            assert az.shape == (K + 1, mesh.n_elements) and az.dtype == np.float64
            assert az.flags.c_contiguous
            for k in range(K + 1):
                line = a[record, n - 1, j, i] * (1.0 - (ZW[k] - top) / e3b[j, i])
                wet = k < n
                np.testing.assert_array_equal(az[k, e][wet], a[record, k, j, i][wet])
                np.testing.assert_allclose(az[k, e][~wet], line[~wet], rtol=1e-12, atol=1e-15)
            assert (az[:, mesh.sides.n_wet:] == 0).all()


def test_a_last_level_thicker_than_the_table(tmp_path):
    """The lowest layer of one cell reaches 5 m below the last interface: one more row, which the
    file does not hold."""
    nl, e3b = _columns()
    nl[3, 4], e3b[3, 4] = K, 1.5 * DZ
    a = _values(K + 1)
    config = _config(_files(tmp_path, a, nl=nl, e3b=e3b, depths=ZW))
    mesh, ds = _open(config)
    az = _read(config, mesh, ds).az
    assert az.shape == (K + 2, mesh.n_elements)
    np.testing.assert_array_equal(mesh.sides.az_columns[0], np.append(ZW, ZW[-1] + 0.5 * DZ))
    j, i = _raster_index(mesh)
    e = int(np.flatnonzero((j == 3) & (i == 4))[0])
    lowest = a[0, K - 1, 3, 4]
    np.testing.assert_allclose(az[K - 1:, e], [lowest, lowest / 3.0, 0.0], rtol=1e-12)


def test_the_blend_of_two_records(tmp_path):
    """A field between two records is the blend of the two encoded ones, and in a partial cell
    that is the line encoded from the blended numbers of the file."""
    a = _values(K)
    config = _config(_files(tmp_path, a))
    mesh, ds = _open(config)
    one, two = (_read(config, mesh, ds, r) for r in (0, 1))
    alpha = 0.3
    blend = one.lerp(two, alpha).az
    np.testing.assert_array_equal(blend, (1.0 - alpha) * one.az + alpha * two.az)
    np.testing.assert_array_equal(LazyLerpField(one, two, alpha).az, blend)
    j, i = _raster_index(mesh)
    file = ((1.0 - alpha) * a[0] + alpha * a[1])[:, j, i]
    line = az_at_interfaces(file, mesh.sides, "avt", "")
    z, floor = mesh.sides.az_columns
    n = mesh.sides.cell_levels
    partial = [e for e in range(mesh.sides.n_wet) if ZW[n[e]] - floor[e] > 1.0]
    assert len(partial) > 5
    for e in partial:
        depth = 0.4 * ZW[n[e] - 1] + 0.6 * floor[e]
        np.testing.assert_allclose(az_column_value_gradient(blend, z, e, depth, floor[e]),
                                   az_column_value_gradient(line, z, e, depth, floor[e]), rtol=1e-12)


# -- what is refused ----------------------------------------------------------------------------

#: a field that is not on the W points: levels, dimension and depths in the file, the text
LAYOUTS = [
    ("centres", K, "deptht", MID, "lies on the layer centres (deptht); "),
    ("centres without depths", K, "deptht", None, "lies on the layer centres (deptht); "),
    ("the name alone", K, "depthw", MID, "lies on the layer centres (depthw); "),
    ("U points", K, "depthu", MID, "lies on the U points (depthu); "),
    ("other levels", K, "depthw", 1.5 * ZW[:K],
     "lies at other depths than the interfaces of the mesh (depthw); "),
    ("a surface field", 0, None, None, "has no levels; "),
    ("too few", K - 1, "depthw", ZW[:K - 1], f"has {K - 1} levels (depthw), the mesh has {K} layers; "),
]


@pytest.mark.parametrize("case,rows,dim,depths,text", LAYOUTS)
def test_what_is_not_on_the_w_axis_is_refused(tmp_path, monkeypatch, case, rows, dim, depths, text):
    """Before any value is read."""
    a = _values(rows) if rows else _values(1)[:, 0]
    config = _config(_files(tmp_path, a, dim=dim, depths=depths))
    monkeypatch.setattr(NemoReader, "_az_field", staticmethod(
        lambda *args: pytest.fail("the values were read")))
    assert _refusal(config) == f"diffusion.var_az='avt' {text}{W_POINTS}"


def test_a_missing_name(tmp_path):
    config = _config(_files(tmp_path, _values(K)))
    config.numerics.diffusion.var_az = "avs"
    assert _refusal(config).startswith("diffusion.var_az='avs' not found in the dataset (variables: [")


def test_a_name_without_depths(tmp_path):
    """The dimension ``depthw`` alone says where the field lies, for either number of rows."""
    for rows in (K, K + 1):
        mesh, ds = _open(_config(_files(tmp_path / str(rows), _values(rows))))
        assert "z_az" not in ds.coords and ds.sizes["z_az"] == rows


def test_depths_of_the_file_may_differ_a_little(tmp_path):
    """The depths of a file are within a percent of a layer of the sum of the thicknesses."""
    _open(_config(_files(tmp_path, _values(K), depths=ZW[:K] + 0.006 * DZ)))


@pytest.mark.parametrize("dt", [600.0, None])
def test_missing_values_of_the_starting_records(tmp_path, dt):
    """Two wet interfaces of record 1 hold no number: a run that starts there is refused, and so
    is one whose second realization does; the read says the same."""
    nl, _ = _columns()
    a = _values(K)
    wet = np.argwhere(nl >= 2)
    for j, i in wet[[2, -3]]:
        a[1, 1, j, i] = np.nan
    files = _files(tmp_path, a)
    text = ("diffusion.var_az='avt': 2 wet cells have no value at an interface above their sea "
            "floor in the record of 2020-01-01T01:00:00")
    config = _config(files, dt=dt)
    mesh, ds = _open(config)
    with pytest.raises(ValueError) as err:
        _read(config, mesh, ds, 1)
    assert str(err.value).startswith(text)
    _read(config, mesh, ds, 2)
    for time_ in (dict(start_time_idx=1), dict(num_runs=2, run_interval=1)):
        assert _refusal(_config(files, dt=dt, **time_)) == str(err.value)


def test_land_and_small_negative_numbers(tmp_path):
    """The fill value on land and below the floor is not looked at; a negative number in the
    water counts as 0."""
    nl, _ = _columns()
    a = np.where(np.arange(K)[:, None, None] < nl, _values(K), np.nan)
    j, i = np.argwhere(nl >= 2)[4]
    a[0, 1, j, i] = -1e-6
    config = _config(_files(tmp_path, a, fill=1e20))
    mesh, ds = _open(config)
    az = _read(config, mesh, ds).az
    jj, ii = _raster_index(mesh)
    e = int(np.flatnonzero((jj == j) & (ii == i))[0])
    assert np.isfinite(az).all() and az[1, e] == 0.0 and az[0, e] == a[0, 0, j, i]


# -- the kick off -------------------------------------------------------------------------------

@pytest.mark.parametrize("off", [dict(enabled=True, az_enabled=False, var_az="avt"),
                                 dict(enabled=False, var_az="avt"),
                                 dict(enabled=True, az_enabled=True, az_const=1e-3)])
def test_kick_off_reads_nothing(tmp_path, monkeypatch, off):
    """Without the kick, or with a constant, the field is neither joined nor read."""
    config = _config(_files(tmp_path, _values(K)), diffusion=DiffusionConfig(**off))
    monkeypatch.setattr(NemoReader, "_az_field", staticmethod(
        lambda *args: pytest.fail("the field was read")))
    mesh, ds = _open(config)
    assert sorted(ds.variables) == ["ssh", "time", "u", "v"]
    assert _read(config, mesh, ds).az is None
    assert NemoReader.read_velocities(ds, 0, mesh, config.mode).az is None


def test_a_2d_run_does_not_join_the_field(tmp_path):
    config = _config(_files(tmp_path, _values(K)), three_d=False)
    ds = _open_run_dataset(NemoReader, NemoReader.load_mesh(config.mesh), config)
    assert "avt" not in ds
    assert "requires 3-D tracking" in _refusal(config)
