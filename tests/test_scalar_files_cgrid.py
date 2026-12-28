"""``data.ncinput_scalars`` for the readers of C-grid output: scalars, and the field of ``A_z``,
from files of their own.

One run is written twice, with everything in the main files and with one file per variable;
both must be the same run.  ``A_z`` is compared at the reader, ``read_velocities(...).az``.
"""
import numpy as np
import pytest
import xarray as xr

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.readers import (_open_run_dataset, _prepare_dataset, check_az_source, get_reader,
                          scalar_sources)
from tests._info_refusal import refusal
from tests import _mitgcm_files as mit
from tests.test_mitgcm_reader import _same, _track, _uneven_flow, _yaml
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, ZW, _write_case

NT = 4
FIELD = {"enabled": True, "az_enabled": True, "var_az": "avt"}
MODELS = ("nemo", *mit.FORMS)


# ---------------------------------------------------------------------------
# one run, all in the main files
# ---------------------------------------------------------------------------

class Case:
    """A run of one model: its configuration, and its scalars as datasets to be written.
    ``bottom`` (NEMO): the thickness of the lowest cells (m), by default that of the layer."""

    def __init__(self, folder, model, bottom=DZ):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.model, self.nemo = folder, model, model == "nemo"
        if self.nemo:
            self._nemo(np.broadcast_to(bottom, (NY, NX)))
        else:
            self._mitgcm()

    def _nemo(self, bottom):
        rng = np.random.default_rng(5)
        nl = rng.integers(3, K + 1, (NY, NX))
        nl[0], nl[-1], nl[:, 0], nl[:, -1] = 0, 0, 0, 0
        deep = np.arange(K)[:, None, None]
        u = np.where(deep < np.minimum(nl, np.roll(nl, -1, axis=1)), 0.3, 0.0)
        _write_case(self.folder, nl, bottom, u, 0.0 * u, n_time=NT)
        self.floor = np.where(nl > 0, ZW[nl - 1] + bottom, 0.0)
        with xr.open_dataset(self.folder / "E_grid_T.nc") as ds:
            self.main = ds.load()
        self.time, self.scalars, layer = "time_counter", ("thetao", "so"), rng.uniform
        dims = ("time_counter", "deptht", "y", "x")
        self.full = self.main.assign(
            thetao=(dims, layer(0.0, 20.0, (NT, K, NY, NX))), so=(dims, layer(30.0, 35.0, (NT, K, NY, NX))),
            avt=(("time_counter", "depthw", "y", "x"), layer(1e-4, 1e-2, (NT, K, NY, NX)))
        ).assign_coords(depthw=("depthw", ZW[:K].astype(np.float32)))
        self.full.to_netcdf(self.folder / "all_grid_T.nc")
        for g in "UV":
            (self.folder / f"all_grid_{g}.nc").symlink_to(self.folder / f"E_grid_{g}.nc")
        self.files = {"all": "all_grid_T.nc", "main": "E_grid_T.nc"}
        self.mesh = {"type": "nemo", "meshpath": "mesh_mask.nc", "nemo_grid": "cgrid"}
        self.seeds = [[3.4 * D, 2.4 * D, 5.0], [5.5 * D, 3.3 * D, 12.0]]

    def _mitgcm(self):
        b = mit.box(4.4, 0.1, 12, -0.5, 0.5, 10, islands=((3, 4),))
        self.box = b
        grid, self.full = mit.make(self.model, _uneven_flow, b, amp=(1.0, -0.4, 1.3, 0.8),
                                   dt_file=3600)
        names = mit.NAMES[self.model]
        self.time, self.scalars = mit.DIMS[self.model][0], names[3:5]
        for r, n in enumerate(self.scalars):            # another number at every record
            self.full[n] = self.full[n] + 0.25 * (r + 1) * xr.DataArray(np.arange(NT), dims=self.time)
        self.u = names[0]
        self.main = self.full.drop_vars(self.scalars)
        mit.save(self.folder, grid, self.full, data_name="all.nc")
        mit.save(self.folder, grid, self.main, data_name="main.nc")
        self.files = {"all": "all.nc", "main": "main.nc"}
        self.mesh = {"type": "mitgcm", "meshpath": "grid.nc"}
        self.seeds = [[4.93, 0.03, 5.0], [5.12, -0.12, 15.0], [5.2, 0.22, 25.0]]

    def every(self, days):
        """The records ``days`` days apart, in all files."""
        names = [f"E_grid_{g}.nc" for g in "TUV"] if self.nemo else [self.files["main"]]
        for name in names:
            with xr.open_dataset(self.folder / name, decode_times=False) as ds:
                ds = ds.load()
            t = ds[self.time]
            ds = ds.assign_coords({self.time: (self.time, t.values * 24 * days, t.attrs)})
            (self.folder / name).unlink()
            ds.to_netcdf(self.folder / name)
        t = self.full[self.time]
        new = t.values[0] + (t.values - t.values[0]) * 24 * days
        self.full = self.full.assign_coords({self.time: (self.time, new, t.attrs)})

    def write(self, name, variables, records=slice(None), *, epoch=None, change=None):
        """The ``variables`` in a file of their own, the times counted from ``epoch``."""
        ds = self.full[list(variables)].isel({self.time: records})
        if change is not None:
            ds = change(ds)
        encoding = {}
        if self.nemo:
            encoding = {"time_counter": {"units": f"hours since {epoch or '2020-01-01'}"}}
        elif epoch is not None:
            back = (np.datetime64("2020-01-01") - np.datetime64(epoch)) / np.timedelta64(1, "s")
            ds = ds.assign_coords({self.time: (self.time, ds[self.time].values + back, {
                "units": f"seconds since {epoch}", "calendar": "standard"})})
        ds.to_netcdf(self.folder / name, encoding=encoding)
        return name

    def split(self):
        """Each scalar in two files, split at other records, the later ones with their own epoch."""
        for stem, name, at in zip("TS", self.scalars, (1, 3)):
            self.write(f"{stem}_1.nc", [name], slice(0, at))
            self.write(f"{stem}_2.nc", [name], slice(at, None), epoch="2019-12-25")
        return ["T_1.nc", "T_2.nc", "S_1.nc", "S_2.nc"]

    def config(self, tag, main="main", scalars=None, **more):
        data = {"ncinput": self.files[main], **({"ncinput_scalars": scalars} if scalars else {})}
        mode = {"sample_vars": list(self.scalars)}
        sections = {"mesh": self.mesh, "data": data, "mode": mode, **more}
        return _yaml(self.folder, self.seeds, tag=tag, dt=900, n_steps=8, three_d=True, **sections)

    def info(self, path, capsys):
        """The lines of ``kelp info`` on the run: no file names, no list of the separate files."""
        capsys.readouterr()
        assert kelp(["info", str(path)]) == 0
        return [line for line in capsys.readouterr().out.splitlines()
                if ".nc" not in line and ".yaml" not in line and "Separate files" not in line]


@pytest.fixture(params=MODELS)
def case(tmp_path, request):
    return Case(tmp_path / "run", request.param)


def _refused(case, path, capsys):
    """The text of the run's refusal, which is in that of ``kelp info``; no output exists."""
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    with refusal((ValueError, FileNotFoundError)) as err:
        kelp(["run", str(path)])
    assert str(err.value) in said
    assert not path.with_suffix(".zarr").exists()
    return str(err.value)


# ---------------------------------------------------------------------------
# the same run
# ---------------------------------------------------------------------------

def test_one_file_per_variable_is_one_joined_file(case, capsys):
    """One file, a glob or a list; split in time in different ways, with epochs of their own.
    Mutant: the size compared with that of U -> red for the form with one more column in U."""
    one = case.config("one", "all")
    whole, lines = _track(one)[0], case.info(one, capsys)
    assert all(np.unique(whole[n][np.isfinite(whole[n])]).size > 3 for n in case.scalars)
    case.split()
    case.write("both.nc", case.scalars)
    for tag, key in (("file", "both.nc"), ("glob", "[TS]_*.nc"),
                     ("list", ["S_1.nc", "S_2.nc", "T_1.nc", "T_2.nc"])):
        path = case.config(tag, scalars=key)
        _same(_track(path)[0], whole)
        assert [ln.replace(f"{tag}.zarr", "one.zarr") for ln in case.info(path, capsys)] == lines


def _az(path):
    """``A_z`` of every record as a run reads it."""
    config, reader = load_config(str(path)), get_reader("nemo")
    mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    _prepare_dataset(reader, mesh, ds, config.mode)
    check_az_source(config, reader, mesh, ds)
    return ds, [reader.read_velocities(ds, r, mesh, config.mode, sample_vars=config.mode.sample_vars,
                                       diffusion=config.numerics.diffusion) for r in range(NT)]


def test_the_field_of_a_z_from_its_own_files(tmp_path):
    """Two grid_W files with W in them, beside those of the scalars: the field of the joined
    file at every record, and nothing of W is opened."""
    case = Case(tmp_path / "run", "nemo")
    _, whole = _az(case.config("one", "all", numerics={"diffusion": FIELD}))
    case.full["vovecrtz"] = 0.0 * case.full["avt"]
    case.write("x_1_grid_W.nc", ["avt", "vovecrtz"], slice(0, 2))
    case.write("x_2_grid_W.nc", ["avt", "vovecrtz"], slice(2, None), epoch="2019-12-25")
    scalars = [*case.split(), "x_*_grid_W.nc"]
    ds, own = _az(case.config("own", scalars=scalars, numerics={"diffusion": FIELD}))
    for a, b in zip(own, whole):
        np.testing.assert_array_equal(a.az, b.az)
        _same(a.scalars, b.scalars)
    assert np.ptp([a.az.max() for a in own]) > 0
    assert "vovecrtz" not in ds and ds["avt"].attrs["nemo_point"] == "W"
    held = {k: [f.rsplit("/", 1)[1] for f in v] for k, v in scalar_sources(ds).items()}
    assert held == {"thetao": ["T_1.nc", "T_2.nc"], "so": ["S_1.nc", "S_2.nc"],
                    "avt": ["x_1_grid_W.nc", "x_2_grid_W.nc"]}


def test_globs_inside_a_list(case, capsys):
    whole = _track(case.config("one", "all"))[0]
    case.split()
    _same(_track(case.config("list", scalars=["T_*.nc", "S_*.nc"]))[0], whole)
    text = _refused(case, case.config("none", scalars=["T_*.nc", "Q_*.nc"]), capsys)
    assert "no file matches" in text and "Q_*.nc" in text and "T_*.nc" not in text


def test_the_main_file_wins(case):
    """A variable of the main files is taken from there, whatever another file holds."""
    whole = _track(case.config("one", "all"))[0]
    case.write("other.nc", case.scalars, change=lambda ds: ds.assign(
        {n: ds[n] + 100.0 for n in case.scalars}))
    _same(_track(case.config("both", "all", scalars="other.nc"))[0], whole)


# ---------------------------------------------------------------------------
# what is refused
# ---------------------------------------------------------------------------

def _later(case, ds, hours):
    t = ds[case.time]
    step = np.timedelta64(hours, "h") if case.nemo else 3600.0 * hours
    return ds.assign_coords({case.time: (case.time, t.values + step, t.attrs)})


def test_times_that_differ_are_refused(case, capsys):
    """One record less, and as many records one day later.  Mutant: the numbers of records alone
    are compared -> red."""
    name, last = case.scalars[0], NT - 1
    main = case.files["main"] if not case.nemo else "E_grid_U.nc"
    for tag, change, counts, k in (
            ("less", lambda ds: ds.isel({case.time: slice(0, last)}), (last, NT), last),
            ("later", lambda ds: _later(case, ds, 24), (NT, NT), 0)):
        case.write(f"{tag}.nc", case.scalars, change=change)
        text = _refused(case, case.config(tag, scalars=f"{tag}.nc"), capsys)
        assert f"{name} ({case.folder / tag}.nc) has {counts[0]} records and " in text
        assert f"({case.folder / main}) {counts[1]}; the first difference is record {k}: " in text
        assert ("missing" in text) == (tag == "less")


def test_sizes_that_differ_are_refused(case, capsys):
    """The size of the cells counts, not that of U: a scalar with the extra column of U is one
    of another grid."""
    name = case.scalars[0]
    x = case.full[name].dims[-1]
    ny, nx = case.full[name].shape[-2:]
    main = case.files["main"] if not case.nemo else "E_grid_U.nc"
    for tag, change, n in (("narrow", lambda ds: ds.isel({x: slice(0, -1)}), nx - 1),
                           ("wide", lambda ds: ds.pad({x: (0, 1)}, mode="edge"), nx + 1)):
        case.write(f"{tag}.nc", case.scalars, change=change)
        text = _refused(case, case.config(tag, scalars=f"{tag}.nc"), capsys)
        assert f"{name} ({case.folder / tag}.nc) has {ny} x {n} points" in text
        assert str(case.folder / main) in text and f"{ny} x {nx}" in text


def test_a_name_in_no_file(case, capsys):
    case.write("one.nc", case.scalars[:1])
    text = _refused(case, case.config("no", scalars="one.nc"), capsys)
    assert repr(case.scalars[1]) in text
    assert "data.ncinput " in text.replace(",", " ") and "data.ncinput_scalars" in text


def test_other_levels_and_points_are_refused(tmp_path, capsys):
    """The rules of a sampled variable of grid_T hold for one of a file of its own."""
    case = Case(tmp_path / "run", "nemo")
    case.write("top.nc", case.scalars, change=lambda ds: ds.isel(deptht=slice(0, 2)))
    assert "has 2 levels, uo (" in _refused(case, case.config("top", scalars="top.nc"), capsys)
    case.write("w.nc", ["avt"])
    text = _refused(case, case.config("w", scalars="w.nc", mode={"sample_vars": ["avt"]}), capsys)
    assert "'avt'" in text and "lives on the W-points" in text


def test_t_point_path_refuses_scalar_files(tmp_path, capsys):
    case = Case(tmp_path / "run", "nemo")
    case.mesh = {**case.mesh, "nemo_grid": "tpoint"}
    path = case.config("t", scalars="none.nc", mode={"Fdrift2D": True, "Fdrift3D": False},
                       numerics={"uv_interp": "barycentric"})
    assert _refused(case, path, capsys) == (
        "data.ncinput_scalars: the reader of mesh.type 'nemo' with nemo_grid 'tpoint' takes no "
        "separate files for scalars")


def test_mitgcm_opens_with_var_az_refused(tmp_path):
    """The reader's sentence on ``var_az``, not a search for the name in the files."""
    case = Case(tmp_path / "run", "xmitgcm")
    case.write("both.nc", case.scalars)
    path = case.config("az", scalars="both.nc", numerics={"diffusion": FIELD})
    config, reader = load_config(str(path)), get_reader("mitgcm")
    mesh = reader.load_mesh(config.mesh)
    with _open_run_dataset(reader, mesh, config) as ds:
        assert sorted(scalar_sources(ds)) == sorted(case.scalars)
        with pytest.raises(ValueError, match="^diffusion.var_az: mesh.type 'mitgcm' runs support"):
            check_az_source(config, reader, mesh, ds)


# ---------------------------------------------------------------------------
# kelp info
# ---------------------------------------------------------------------------

def test_info_names_the_scalar_files(case, capsys):
    """One line per variable: its file, or the first and the last of several."""
    t, s = case.scalars
    case.split()
    case.write("S.nc", [s])
    assert kelp(["info", str(case.config("own", scalars=["T_2.nc", "S.nc", "T_1.nc"]
                                         if not case.nemo else ["T_*.nc", "S.nc"]))]) == 0
    lines = capsys.readouterr().out.splitlines()
    at = lines.index("  Separate files:")
    d = case.folder
    assert lines[at + 1:at + 3] == [f"    {t}: {d}/T_1.nc … {d}/T_2.nc (2 files)", f"    {s}: {d}/S.nc"]
    assert kelp(["info", str(case.config("one", "all"))]) == 0
    assert "Separate files" not in capsys.readouterr().out
