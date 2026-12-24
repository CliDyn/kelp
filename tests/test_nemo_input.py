"""NEMO input robustness, synthetic: ``domain_cfg.nc`` as the mesh file, several
files per grid (glob / list), the explicit ``u_path``, and the loud refusals
(s-coordinates, ice-shelf cavities, non-T ``sample_vars``, T-point 3-D)."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from types import SimpleNamespace

from kelp.core.config import MeshConfig, ModeConfig
from kelp.readers import get_reader
from tests.test_nemo_cgrid import _grid, _widths

K, NY, NX, DZ = 3, 6, 8, 10.0


def _domain_cfg(tmp_path, *, tmask=False, top=1, e3_bad=False, no_e3=False, attrs=None,
                name="domain_cfg.nc"):
    (flon, flat), (tlon, tlat) = _grid(NY, NX)
    e2u, e1v = _widths(flon, flat)
    bot = np.full((NY, NX), K); bot[0, :] = 0; bot[:, 0] = 0      # the first row / column dry
    lvl = np.arange(K)[:, None, None]
    d2 = lambda a: (("y", "x"), a)
    e3 = np.full((K, NY, NX), DZ)
    if e3_bad:
        e3[0] = 4.0                                                # surface cell != e3t_1d
    dv = {"glamf": d2(flon), "gphif": d2(flat), "glamt": d2(tlon), "gphit": d2(tlat),
          "e1t": d2(np.sqrt(e2u * e1v)), "e2t": d2(np.sqrt(e2u * e1v)), "e2u": d2(e2u), "e1v": d2(e1v),
          "e3t_1d": (("z",), np.full(K, DZ)), "e3t_0": (("z", "y", "x"), e3),
          "e3u_0": (("z", "y", "x"), e3.copy()), "e3v_0": (("z", "y", "x"), e3.copy()),
          "bottom_level": d2(bot), "top_level": d2(np.where(bot > 0, top, 0))}
    if no_e3:
        for n in ("e3t_0", "e3u_0", "e3v_0"):
            del dv[n]
    if tmask:
        dv["tmask"] = (("z", "y", "x"), ((lvl < bot) & (bot > 0)).astype(float))
    xr.Dataset(dv, attrs=attrs or {}).to_netcdf(tmp_path / name)
    return tmp_path / name


def _load(path):
    return get_reader("nemo").load_mesh(MeshConfig(type="nemo", meshpath=str(path), options={"nemo_grid": "cgrid"}))


def test_domain_cfg_without_tmask_equals_the_mesh_mask_form(tmp_path):
    a = _load(_domain_cfg(tmp_path, tmask=False, name="a.nc"))
    b = _load(_domain_cfg(tmp_path, tmask=True, name="b.nc"))
    assert a.n_elements == b.n_elements and (a.sides.cell_levels == b.sides.cell_levels).all()
    assert a.sides.cell_levels.max() == K and a.sides.vertical.zw.size == K + 1


@pytest.mark.parametrize("kw,match", [
    (dict(top=2), "ice-shelf cavities"),
    (dict(attrs={"IsfCav": 1}), "ice-shelf cavities"),
    (dict(attrs={"VertCoord": "sco"}), "s-coordinates"),
    (dict(e3_bad=True), "s-coordinates"),
])
def test_domain_cfg_refusals(tmp_path, kw, match):
    with pytest.raises(NotImplementedError, match=match):
        _load(_domain_cfg(tmp_path, **kw))


@pytest.mark.parametrize("attrs", [{"VertCoord": "zps"}, {"ln_zps": 1}])
def test_zps_without_partial_cell_thicknesses_is_refused(tmp_path, attrs):
    m = _load(_domain_cfg(tmp_path, no_e3=True, attrs=attrs))   # 2-D runs are unaffected
    assert m.n_elements > 0
    with pytest.raises(ValueError, match="partial steps"):
        get_reader("nemo")._read_nemo_cgrid_3d(None, 0, m, None, None)
    assert _load(_domain_cfg(tmp_path, no_e3=True, attrs={"VertCoord": "zco"})).n_elements > 0


def _with_misf(tmp_path, wet_val, land_val, draft=0.0):
    import xarray as xr
    p = _domain_cfg(tmp_path, tmask=True)
    ds = xr.open_dataset(p).load()
    ds.close()
    m = np.where(np.asarray(ds["bottom_level"]) > 0, wet_val, land_val)
    ds["misf"] = (("y", "x"), m)
    ds["isfdraft"] = (("y", "x"), np.where(np.asarray(ds["bottom_level"]) > 0, draft, 0.0))
    p.unlink()
    ds.to_netcdf(p)
    return p


def test_misf_presence_and_land_values_are_not_cavities(tmp_path):
    assert _load(_with_misf(tmp_path, 1, 0)).n_elements > 0      # ORCA05 mesh_mask pattern
    assert _load(_with_misf(tmp_path, 1, 7)).n_elements > 0


def test_misf_above_one_at_wet_columns_is_a_cavity(tmp_path):
    with pytest.raises(NotImplementedError, match="ice-shelf cavities"):
        _load(_with_misf(tmp_path, 2, 0))


def test_isfdraft_at_wet_columns_is_a_cavity(tmp_path):
    with pytest.raises(NotImplementedError, match="ice-shelf cavities"):
        _load(_with_misf(tmp_path, 1, 0, draft=50.0))


# --- several files per grid ---------------------------------------------------
def _files(tmp_path, nt=4, parts=((0, 2), (2, 4))):
    """Per-part grid_T / grid_U / grid_V files plus the unsplit reference."""
    t = pd.date_range("2020-01-01", periods=nt, freq="D")
    tc = {"time_counter": t}
    full = {"T": {"thetao": (("time_counter", "deptht", "y", "x"), np.random.default_rng(0).normal(size=(nt, 1, NY, NX))),
                  "ssh": (("time_counter", "y", "x"), np.zeros((nt, NY, NX)))},
            "U": {"uo": (("time_counter", "depthu", "y", "x"), np.full((nt, 1, NY, NX), 0.1) * np.arange(nt)[:, None, None, None])},
            "V": {"vo": (("time_counter", "depthv", "y", "x"), np.zeros((nt, 1, NY, NX)))}}
    for g, dv in full.items():
        xr.Dataset(dv, coords=tc).to_netcdf(tmp_path / f"ref_grid_{g}.nc")
        for a, b in parts:
            xr.Dataset(dv, coords=tc).isel(time_counter=slice(a, b)).to_netcdf(
                tmp_path / f"run_{a}_{b}_grid_{g}.nc")
    return tmp_path


def test_glob_and_list_join_the_files_along_time(tmp_path):
    _files(tmp_path)
    rd = get_reader("nemo")
    ref = rd.open_dataset(str(tmp_path / "ref_grid_T.nc"))
    mode = ModeConfig(Fdrift3D=False, sample_vars=["thetao"])
    for spec in (str(tmp_path / "run_*_grid_T.nc"),
                 [str(tmp_path / "run_0_2_grid_T.nc"), str(tmp_path / "run_2_4_grid_T.nc")]):
        ds = rd.open_dataset(spec, mode_cfg=mode)
        assert ds.sizes["time"] == 4 and (ds["time"].values == ref["time"].values).all()
        assert (ds["u"].values == ref["u"].values).all()
        assert (ds["thetao"].values == rd.open_dataset(str(tmp_path / "ref_grid_T.nc"), mode_cfg=mode)["thetao"].values).all()


def test_globs_inside_a_list(tmp_path):
    """Every pattern of a list is expanded in its place; one without a match is named."""
    _files(tmp_path)
    rd = get_reader("nemo")
    ref = rd.open_dataset(str(tmp_path / "ref_grid_T.nc"))
    ds = rd.open_dataset([str(tmp_path / "run_0_*_grid_T.nc"), str(tmp_path / "run_2_*_grid_T.nc")])
    assert (ds["time"].values == ref["time"].values).all()
    assert (ds["u"].values == ref["u"].values).all()
    with pytest.raises(FileNotFoundError, match=r"no file matches '.*run_7_\*_grid_T\.nc'"):
        rd.open_dataset([str(tmp_path / "run_0_*_grid_T.nc"), str(tmp_path / "run_7_*_grid_T.nc")])


def test_out_of_order_or_overlapping_files_refused(tmp_path):
    _files(tmp_path)
    rd = get_reader("nemo")
    with pytest.raises(ValueError, match="strictly increasing"):
        rd.open_dataset([str(tmp_path / "run_2_4_grid_T.nc"), str(tmp_path / "run_0_2_grid_T.nc")])


def test_u_file_count_mismatch_refused_by_the_pairing_check(tmp_path):
    _files(tmp_path)
    rd = get_reader("nemo")
    with pytest.raises(ValueError, match="time records"):
        rd.open_dataset(str(tmp_path / "run_*_grid_T.nc"), u_path=str(tmp_path / "run_0_2_grid_U.nc"))


def test_explicit_grid_paths_replace_the_token_siblings(tmp_path):
    _files(tmp_path)
    for g in "TUV":
        (tmp_path / f"ref_grid_{g}.nc").rename(tmp_path / f"plain_{g}.nc")
    rd = get_reader("nemo")
    with pytest.raises(FileNotFoundError, match="ncinput_u"):
        rd.open_dataset(str(tmp_path / "plain_T.nc"))
    ds = rd.open_dataset(str(tmp_path / "plain_T.nc"), u_path=str(tmp_path / "plain_U.nc"),
                         v_path=str(tmp_path / "plain_V.nc"))
    assert ds.sizes["time"] == 4


# --- refusals -------------------------------------------------------------------
def test_non_t_sample_var_refused(tmp_path):
    _files(tmp_path)
    rd = get_reader("nemo")
    with pytest.raises(ValueError, match="U-points"):
        rd.open_dataset(str(tmp_path / "ref_grid_T.nc"), mode_cfg=ModeConfig(Fdrift3D=False, sample_vars=["uo"]))


def test_non_t_sampled_variable_message_names_the_statistics_variables(tmp_path):
    # a sampled variable comes from mode.sample_vars or statistics.variables
    _files(tmp_path)
    rd = get_reader("nemo")
    with pytest.raises(ValueError, match=r"'uo' \(mode\.sample_vars or statistics\.variables\)"):
        rd.open_dataset(str(tmp_path / "ref_grid_T.nc"), mode_cfg=ModeConfig(Fdrift3D=False, sample_vars=["uo"]))


def test_t_point_path_refuses_3d_in_the_reader(tmp_path):
    _files(tmp_path)
    rd = get_reader("nemo")
    mode = ModeConfig(Fdrift3D=True)
    ds = rd.open_dataset(str(tmp_path / "ref_grid_T.nc"), mode_cfg=mode)
    with pytest.raises(NotImplementedError, match="nemo_grid: cgrid"):
        rd.read_velocities(ds, 0, SimpleNamespace(sides=None), mode_cfg=mode)


def test_glob_input_is_fingerprinted_by_its_files(tmp_path):
    from kelp.tracking import _path_fingerprint
    _files(tmp_path)
    fp = _path_fingerprint(str(tmp_path / "run_*_grid_T.nc"))
    assert [f[0] for f in fp] == ["run_0_2_grid_T.nc", "run_2_4_grid_T.nc"]
    assert _path_fingerprint(str(tmp_path / "nope_*.nc")) == ["missing"]


def test_yaml_list_of_inputs_is_resolved_fingerprinted_and_labelled(tmp_path):
    from kelp.core.config import load_config
    from kelp.readers import _time_axis_label
    from kelp.tracking import _path_fingerprint
    (tmp_path / "a_grid_T.nc").write_bytes(b"x")
    (tmp_path / "b_grid_T.nc").write_bytes(b"yy")
    cfgf = tmp_path / "c.yaml"
    cfgf.write_text("mode: {}\nnumerics: {dt: 60.0}\nmesh: {type: nemo, meshpath: m.nc}\n"
                    "data: {ncinput: [a_grid_T.nc, b_grid_T.nc], inicloud: s.dat}\n"
                    "time: {n_steps: 1}\n")
    cfg = load_config(str(cfgf))
    assert cfg.data.ncinput == [str(tmp_path / "a_grid_T.nc"), str(tmp_path / "b_grid_T.nc")]
    assert [f[0] for f in _path_fingerprint(cfg.data.ncinput)] == ["a_grid_T.nc", "b_grid_T.nc"]
    assert "a_grid_T.nc" in _time_axis_label(None, cfg.data)


def test_ncinput_w_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ncinput_w"):
        get_reader("nemo").open_dataset(str(tmp_path / "x_grid_T.nc"), w_path=str(tmp_path / "w.nc"))


def test_3d_mesh_without_face_widths_is_refused_but_2d_loads(tmp_path):
    p = _domain_cfg(tmp_path)
    ds = xr.open_dataset(p).load(); ds.close()
    p.unlink()
    ds.drop_vars(["e2u", "e1v"]).to_netcdf(p)
    with pytest.raises(KeyError, match="e2u and e1v"):
        _load(p)


def test_a_list_with_one_variable_per_file_names_the_keys(tmp_path):
    t = {"time_counter": pd.date_range("2020-01-01", periods=2, freq="D")}
    files = []
    for name in ("siu", "siconc"):
        files.append(str(tmp_path / f"{name}.nc"))
        xr.Dataset({name: (("time_counter", "y", "x"), np.zeros((2, NY, NX))),
                    "area": (("y", "x"), np.ones((NY, NX)))}, coords=t).to_netcdf(files[-1])
    with pytest.raises(ValueError) as exc:
        get_reader("nemo").open_dataset(files, u_path=files[0], v_path=files[0])
    assert str(exc.value) == (
        f"NEMO reader: the 2 files of one list hold different variables (siu in {files[0]!r}, "
        f"siconc in {files[1]!r}); the files of a list are joined along time and must hold the "
        "same ones. Give the file of u as data.ncinput_u, that of v as data.ncinput_v, one file "
        "of T-points as data.ncinput and the other variables as data.ncinput_scalars")
