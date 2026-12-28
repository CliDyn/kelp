"""What a run refuses about its options, the mesh and the layout of the currents, ``kelp info``
refuses with the same text and exit status 1, before any output."""
from __future__ import annotations

import dataclasses

import netCDF4 as nc
import pytest
import xarray as xr
import yaml

from tests import _kh_cases as cases
from tests import _shelf_case as shelf
from tests._shelf_case import kelp


def _both(cfg, *frags, output="tracks.nc"):
    info = kelp("info", cfg)
    assert info.code == 1, ("kelp info", info.err)
    run = kelp("run", cfg)
    assert run.code == 1
    assert info.err.splitlines()[-1] == run.err.splitlines()[-1]
    for frag in frags:
        assert frag in info.err, info.err
    assert not (cfg.parent / output).exists()


def _shelf(tmp_path, **sections):
    return shelf.config(shelf.build(tmp_path), tmp_path / "run", [[0.5, 60.2, 5.0]], n_steps=2, **sections)


def test_node_currents_with_the_default_interpolation(tmp_path):
    _both(_shelf(tmp_path, numerics={"uv_interp": "leastsq"}), "uv_interp", "barycentric")


def test_uv_vertical_that_the_mesh_does_not_have(tmp_path):
    _both(_shelf(tmp_path, three_d=False, mode={"uv_vertical": "linear"}), "uv_vertical")


def test_periodic_fold_on_a_rotated_mesh(tmp_path):
    _both(_shelf(tmp_path, mesh={"rotation": "fesom2"}, numerics={"periodic_lon": [0.0, 2.0]}),
          "numerics.periodic_lon", "mesh.rotation")


def test_rk45_in_3d(tmp_path):
    _both(_shelf(tmp_path, numerics={"integrator": "rk45"}), "'rk45' is 2-D only")


def test_record_by_record_with_another_step(tmp_path):
    _both(_shelf(tmp_path, numerics={"temporal_interp": False}), "dt")


def test_vertical_diffusion_in_2d(tmp_path):
    _both(_shelf(tmp_path, three_d=False,
                 numerics={"diffusion": {"enabled": True, "scheme": "uniform", "kh": 1.0,
                                         "az_enabled": True, "az_const": 1e-3}}), "az_enabled")


@pytest.fixture
def pixels(tmp_path):
    """A 2-D run with ``rk45`` on HEALPix pixels of 7 degrees with a search grid of 3 degrees, so
    that cells of it lie empty; ``exact`` is ``mesh.exact_nearest``."""
    pytest.importorskip("healpy")
    from tests.test_healpix_separate_stores import SEEDS_2D
    from tests.test_healpix_vertical_axes import _cfg, _vstore, _yaml

    def make(exact):
        cfg = _cfg(tmp_path, _vstore(tmp_path / "C.nc"), "P", levels=None, seeds=SEEDS_2D, sample=(),
                   Fdrift2D=True, Fdrift3D=False, integrator="rk45", uv_interp="leastsq")
        cfg = dataclasses.replace(cfg, mesh=dataclasses.replace(
            cfg.mesh, healpix_geometry="pixel", exact_nearest=exact, grid_hash_cell_size=3.0))
        return _yaml(tmp_path, cfg)
    return make


def test_rk45_on_pixels_without_the_exact_search(pixels):
    _both(pixels(False), "'rk45'", "mesh.exact_nearest", output="traj_P.nc")


def test_rk45_on_pixels_with_the_exact_search(pixels):
    cfg = pixels(True)
    assert kelp("info", cfg).code == 0
    done = kelp("run", cfg)
    assert done.code == 0, done.err


# ---------------------------------------------------------------------------
# the sampled variables
# ---------------------------------------------------------------------------

STILL = {"enabled": False, "scheme": "uniform", "var_kh": None}


def _fesomc(folder, **sections):
    from tests.test_cli import _make_fesomc_minimal
    data, seeds = _make_fesomc_minimal(folder), folder / "seeds.dat"
    seeds.write_text("5.0 5.0 1.0\n")
    return _written(folder, {"mode": {"Fdrift2D": True, "Fdrift3D": False},
                             "numerics": {"dt": 100.0, "integrator": "euler"},
                             "mesh": {"type": "fesomc", "meshpath": str(data)},
                             "data": {"ncinput": str(data), "inicloud": str(seeds), "time_averaging": "instant",
                                      "output_path": "run.nc"},
                             "time": {"start_time_idx": 0, "n_steps": 2}}, sections)


def _fvcom(folder, **sections):
    from tests import _fvcom_files as fv
    data, seeds = fv.write(folder / "a.nc", fv.Case()), folder / "seeds.dat"
    seeds.write_text("0.021 0.022 4.0\n")
    return _written(folder, {"mode": {"Fdrift2D": False, "Fdrift3D": True},
                             "numerics": {"dt": 600.0, "integrator": "rk2", "temporal_interp": True,
                                          "w_interp": "barycentric"},
                             "mesh": {"type": "fvcom", "meshpath": str(data)},
                             "data": {"ncinput": str(data), "inicloud": str(seeds), "time_averaging": "instant",
                                      "output_path": "run.nc"},
                             "time": {"start_time_idx": 0, "n_steps": 2}}, sections)


def _written(folder, doc, sections):
    """``run.yaml`` of ``doc`` with ``sections`` merged in; a value None takes the key away."""
    for name, block in sections.items():
        doc[name] = {k: v for k, v in {**doc.get(name, {}), **block}.items() if v is not None}
    cfg = folder / "run.yaml"
    cfg.write_text(yaml.safe_dump(doc))
    return cfg


def _case(folder, reader, **sections):
    """A small run in 3-D (FESOM-C: 2-D) of ``reader`` on synthetic files."""
    if reader == "healpix":
        pytest.importorskip("healpy")
    if reader in ("fesomc", "fvcom"):
        return {"fesomc": _fesomc, "fvcom": _fvcom}[reader](folder, **sections)
    return cases.write(folder, reader, diffusion=STILL, **sections)[0]


@pytest.mark.parametrize("reader", [*cases.READERS, "fesomc", "fvcom"])
def test_mistyped_sampled_variable(tmp_path, reader):
    _both(_case(tmp_path, reader, mode={"sample_vars": ["thteao"]}), "thteao", output="run.nc")


@pytest.mark.parametrize("reader", ["fesom2", "nemo"])
def test_mistyped_statistics_variable(tmp_path, reader):
    """The other readers refuse the name where they open the files (or by the same check)."""
    _both(_case(tmp_path, reader, statistics={
        "windows": {"all": {"every": "1D"}}, "variables": ["thteao"],
        "items": [{"name": "mass", "type": "budget", "by": ["window"], "window": "all"}]}),
          "statistics.variables: 'thteao' cannot be read", output="run.nc")


def test_every_reader_has_a_case():
    from kelp.readers import _READERS, get_reader, stream_reader_names
    get_reader("fesom2")
    assert set(_READERS) - set(stream_reader_names()) <= {*cases.READERS, "fesomc", "fvcom"}


@pytest.mark.parametrize("reader", ["fesom2", "fesomc", "healpix", "fesom14"])
def test_mistyped_dry_mask(tmp_path, reader):
    _both(_case(tmp_path, reader, numerics={"beaching": {"enabled": True, "criteria": ["depth"],
                                                         "dry_mask_var": "wet_nods"}}),
          "'wet_nods'", output="run.nc")


@pytest.mark.parametrize("dims,shape", [(("time", "nz1", "elem"), "(4, "), (("time", "elem", "nz1"), "(4, "),
                                        (("time", "elem"), "(")], ids=["layers", "layers_last", "surface"])
@pytest.mark.parametrize("three_d", [True, False], ids=["3d", "2d"])
def test_fesom2_variable_on_elements(tmp_path, dims, shape, three_d):
    cfg = _case(tmp_path, "fesom2", mode={"sample_vars": ["at_elem"], "Fdrift3D": three_d, "Fdrift2D": not three_d})
    _add(yaml.safe_load(cfg.read_text())["data"]["ncinput"], dims)
    _both(cfg, "sample variable 'at_elem' is not node-based: shape "
          + (shape if three_d else "("), output="run.nc")


@pytest.mark.parametrize("dims", [("time", "nele"), ("time", "sigma_lay", "nele"), ("time", "nele", "sigma")])
def test_fesomc_variable_on_elements(tmp_path, dims):
    cfg = _case(tmp_path, "fesomc", mode={"sample_vars": ["at_elem"]})
    _add(tmp_path / "fesomc.nc", dims, sigma_lay=2)
    _both(cfg, "sample variable 'at_elem' is not node-based: it has time 3, ", "expected 121 nodes",
          output="run.nc")


def _add(path, dims, **sizes):
    """The variable ``at_elem`` with ``dims`` in the file ``path``."""
    with nc.Dataset(path, "a") as f:
        if "elem" in dims and "elem" not in f.dimensions:
            f.createDimension("elem", f.dimensions["nod2"].size + 7)
        for name, size in sizes.items():
            if name in dims:
                f.createDimension(name, size)
        f.createVariable("at_elem", "f8", dims)[:] = 1.0


@pytest.mark.parametrize("name,said", [("avg_wo", "is the vertical velocity"), ("cut", "entries on its level axis")])
def test_healpix_variable_that_cannot_be_sampled(tmp_path, name, said):
    pytest.importorskip("healpy")
    from tests.test_healpix_vertical_axes import _cfg, _vstore, _yaml

    def cut(ds):
        ds["cut"] = ("time", "level_c", "value"), ds["avg_thetao"].values[:, :3]
    _both(_yaml(tmp_path, _cfg(tmp_path, _vstore(tmp_path / "C.nc", edit=cut), "V", sample=(name,))),
          f"'{name}'", said, output="traj_V.nc")


def test_healpix_pixels_have_no_node_values(pixels):
    """Scalars lie at the pixel centres there."""
    cfg = pixels(True)
    doc = yaml.safe_load(cfg.read_text())
    doc["mode"]["sample_vars"] = ["avg_thetao"]
    cfg.write_text(yaml.safe_dump(doc))
    _both(cfg, "healpix pixel geometry v1 does not support node-based scalar reads", output="traj_P.nc")


def test_info_reads_no_record_of_a_sampled_variable(tmp_path, monkeypatch):
    """A record in 3-D may be gigabytes: ``kelp info`` looks at names and dimensions."""
    from kelp.readers.fesom2 import Fesom2Reader
    cfg = _case(tmp_path, "fesom2", mode={"sample_vars": ["Kh"]})

    def read(*_, **__):
        raise AssertionError("a record was read")
    monkeypatch.setattr(Fesom2Reader, "read_scalar_fields", read)
    done = kelp("info", cfg)
    assert done.code == 0, done.err


# ---------------------------------------------------------------------------
# the sea surface height of beaching, the clock
# ---------------------------------------------------------------------------

def test_use_eta_without_a_sea_surface_height(tmp_path):
    cfg = _case(tmp_path, "fesomc", numerics={"beaching": {"enabled": True, "criteria": ["depth"], "use_eta": True}})
    with xr.open_dataset(tmp_path / "fesomc.nc") as ds:
        ds = ds.drop_vars("eta").load()
    ds.to_netcdf(tmp_path / "fesomc.nc")
    _both(cfg, "beaching.use_eta=true requires", output="run.nc")


def test_use_eta_with_a_sea_surface_height(tmp_path):
    cfg = _case(tmp_path, "fesomc", numerics={"beaching": {"enabled": True, "criteria": ["depth"], "use_eta": True}})
    assert [kelp(command, cfg).code for command in ("info", "run")] == [0, 0]


def test_between_records_of_unknown_times(tmp_path):
    """The file has no time coordinate."""
    _both(_case(tmp_path, "fesomc", numerics={"temporal_interp": True}),
          "temporal_interp: true needs a physical time axis", output="run.nc")


def test_no_step_without_times(tmp_path):
    _both(_case(tmp_path, "fesomc", numerics={"dt": None}), "Cannot auto-detect dt", output="run.nc")


@pytest.mark.parametrize("numerics", [{"dt": None}, {"temporal_interp": True}])
def test_file_dt_gives_the_times(tmp_path, numerics):
    cfg = _case(tmp_path, "fesomc", numerics={**numerics, "file_dt": 100.0})
    assert [kelp(command, cfg).code for command in ("info", "run")] == [0, 0]
