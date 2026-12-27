"""The paths of ``data.ncinput*``: a separate v file of FESOM2 whose variable ``mode.var_v`` names, and
the refusal of a list by the readers that take one path."""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
import yaml

from tests import _shelf_case as shelf
from tests._shelf_case import kelp
from tests.test_cli import _make_fesomc_minimal, _write_config


def _refused(cfg, said, output):
    for command in ("info", "run"):
        done = kelp(command, cfg)
        assert (done.code, done.err.splitlines()[-1:]) == (1, [f"error: {said}"]), (command, done)
    assert not output.exists()


# ---------------------------------------------------------------------------
# FESOM2: u and v in files of their own
# ---------------------------------------------------------------------------

def _files(tmp_path):
    """The shelf with a v that is not zero, and the files of u and v."""
    files = shelf.build(tmp_path)
    path = files.data / "vnod.fesom.2010.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds["vnod"] = ds["vnod"] + 0.05
    ds.to_netcdf(path)
    return files, files.data / "unod.fesom.2010.nc", path


def _separate(files, u, v, folder, **sections):
    return shelf.config(files, folder, [[0.5, 60.2, 5.0]], three_d=False, n_steps=3,
                        data={"ncinput": str(u), "ncinput_v": str(v)}, **sections)


def _track(cfg):
    done = kelp("run", cfg)
    assert done.code == 0, done.err
    with xr.open_dataset(cfg.parent / "tracks.nc", decode_times=False) as ds:
        return ds["lon"].values, ds["lat"].values


def test_v_of_a_file_of_its_own(tmp_path):
    """The track of the run on the directory with the same two files."""
    files, u, v = _files(tmp_path)
    want = _track(shelf.config(files, tmp_path / "all", [[0.5, 60.2, 5.0]], three_d=False, n_steps=3))
    cfg = _separate(files, u, v, tmp_path / "two")
    assert kelp("info", cfg).code == 0
    got = _track(cfg)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    assert (got[1][0, -1] > 60.2)


def test_the_variable_var_v_names_among_several(tmp_path):
    """The file holds another variable before that of ``mode.var_v``."""
    files, u, v = _files(tmp_path)
    with xr.open_dataset(v) as ds:
        two = xr.Dataset({"a_other": ds["vnod"] * 0.0, "vnod": ds["vnod"]}).load()
    two.to_netcdf(tmp_path / "two.nc")
    want = _track(_separate(files, u, v, tmp_path / "one"))
    got = _track(_separate(files, u, tmp_path / "two.nc", tmp_path / "several"))
    np.testing.assert_array_equal(got[1], want[1])


def test_v_file_without_the_variable(tmp_path):
    files, u, v = _files(tmp_path)
    cfg = _separate(files, u, v, tmp_path / "run", mode={"var_v": "vfoo"})
    _refused(cfg, f"data.ncinput_v {v} has no variable vfoo; variables present: ['vnod']",
             tmp_path / "run" / "tracks.nc")


@pytest.fixture(params=["vnod", None], ids=["named", "v"])
def both(request, tmp_path):
    """A file with u and v and another file with v, 0.05 m/s more, under the name of ``mode.var_v``
    or as ``v``: ``(files, u and v, v, name, mode)``."""
    files, u, v = _files(tmp_path)
    name = request.param or "v"
    with xr.open_dataset(u) as a, xr.open_dataset(v) as b:
        one = xr.Dataset({"unod": a["unod"], name: 0.0 * b["vnod"]}).load()
        other = b.rename(vnod=name).load()
    one.to_netcdf(tmp_path / "uv.nc")
    other.to_netcdf(tmp_path / "v.nc")
    return files, tmp_path / "uv.nc", tmp_path / "v.nc", name, {"mode": {"var_v": request.param}}


_TWICE = ("the variable {name} stands in data.ncinput ({uv}), so data.ncinput_v ({v}) would not be read; "
          "valid: remove data.ncinput_v, name its variable in mode.var_v, or give a data.ncinput without {name}")


def test_v_in_both_files(both, tmp_path):
    files, uv, v, name, mode = both
    _refused(_separate(files, uv, v, tmp_path / "run", **mode),
             _TWICE.format(name=name, uv=uv, v=v), tmp_path / "run" / "tracks.nc")


def test_v_file_with_another_name(tmp_path):
    """The file of ``data.ncinput`` holds ``v``, the other one ``vnod``, which no key names."""
    files, u, v = _files(tmp_path)
    with xr.open_dataset(u) as a, xr.open_dataset(v) as b:
        xr.Dataset({"unod": a["unod"], "v": 0.0 * b["vnod"]}).to_netcdf(tmp_path / "uv.nc")
    _refused(_separate(files, tmp_path / "uv.nc", v, tmp_path / "run", mode={"var_v": None}),
             _TWICE.format(name="v", uv=tmp_path / "uv.nc", v=v), tmp_path / "run" / "tracks.nc")


def test_v_in_the_same_file(both, tmp_path):
    """``data.ncinput_v`` names the file of ``data.ncinput``: the run without the key."""
    files, uv, _, _, mode = both
    want = _track(shelf.config(files, tmp_path / "one", [[0.5, 60.2, 5.0]], three_d=False, n_steps=3,
                               data={"ncinput": str(uv)}, **mode))
    got = _track(_separate(files, uv, uv, tmp_path / "twice", **mode))
    np.testing.assert_array_equal(got, want)


def test_v_file_that_is_not_there(both, tmp_path):
    files, uv, v, _, mode = both
    cfg = _separate(files, uv, tmp_path / "none.nc", tmp_path / "run", **mode)
    said = f"data.ncinput_v: there is no file or store {tmp_path / 'none.nc'}"
    done = kelp("info", cfg)
    assert (done.code, done.err.splitlines()[-1:]) == (1, [f"error: {said}"]), done
    with pytest.raises(FileNotFoundError) as exc:
        kelp("run", cfg)
    assert str(exc.value) == said


# ---------------------------------------------------------------------------
# lists
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["ncinput", "ncinput_v", "ncinput_w"])
def test_list_for_fesom2(tmp_path, key):
    files, u, _ = _files(tmp_path)
    cfg = shelf.config(files, tmp_path / "run", [[0.5, 60.2, 5.0]],
                       data={"ncinput": str(u), key: [str(u), str(u)]})
    _refused(cfg, f"data.{key} takes one file or Zarr store, or as data.ncinput a directory with u*.nc "
                  "and v*.nc or with <variable>.fesom.<year>.nc (mesh.type 'fesom2'), got a list "
                  f"({[str(u), str(u)]!r})", tmp_path / "run" / "tracks.nc")


@pytest.mark.parametrize("n", [0, 1])
def test_short_list_for_fesom2(tmp_path, n):
    """An empty list and a list of one path are lists too."""
    files, u, _ = _files(tmp_path)
    cfg = shelf.config(files, tmp_path / "run", [[0.5, 60.2, 5.0]], data={"ncinput": [str(u)] * n})
    _refused(cfg, "data.ncinput takes one file or Zarr store, or as data.ncinput a directory with u*.nc "
                  "and v*.nc or with <variable>.fesom.<year>.nc (mesh.type 'fesom2'), got a list "
                  f"({[str(u)] * n!r})", tmp_path / "run" / "tracks.nc")


@pytest.mark.parametrize("given", [["/a.nc", "/b.nc"], []], ids=["list", "empty"])
def test_list_in_a_key_the_reader_does_not_have(tmp_path, given):
    """The key is the mistake, not the list in it."""
    cfg = shelf.config(shelf.build(tmp_path), tmp_path / "run", [[0.5, 60.2, 5.0]],
                       data={"ncinput_eta": given})
    _refused(cfg, "data.ncinput_eta: the reader of mesh.type 'fesom2' takes no separate file for the sea "
                  "surface height; remove the key", tmp_path / "run" / "tracks.nc")


def test_list_for_fesomc(tmp_path):
    nc = _make_fesomc_minimal(tmp_path)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("5.0 5.0 1.0\n")
    cfg = _write_config(tmp_path / "run.yaml", nc, seeds, tmp_path / "out.nc")
    cfg.write_text(cfg.read_text().replace(f"ncinput: {nc}", f"ncinput: [{nc}, {nc}]"))
    _refused(cfg, "data.ncinput takes one file or Zarr store (mesh.type 'fesomc'), got a list "
                  f"({[str(nc), str(nc)]!r})", tmp_path / "out.nc")


@pytest.mark.parametrize("key", ["ncinput", "ncinput_v", "ncinput_w", "ncinput_eta"])
def test_list_for_healpix(tmp_path, key):
    pytest.importorskip("healpy")
    from tests.test_healpix_vertical_axes import _cfg, _vstore, _yaml
    store = str(_vstore(tmp_path / "C.nc"))
    cfg = _cfg(tmp_path, store, "L", **{key: [store, store]})
    _refused(_yaml(tmp_path, cfg), f"data.{key} takes one store (mesh.type 'healpix'), got a list "
                                   f"({[store, store]!r})", tmp_path / "traj_L.nc")


def test_list_for_fesom14(tmp_path):
    from tests.test_fesom14_tracking import _data, _info_cfg, _seeds
    data = str(_data(tmp_path / "data"))
    doc = _info_cfg(data, data, inicloud=str(_seeds(tmp_path / "seeds.dat")),
                    output_path=str(tmp_path / "out.nc"))
    doc["data"]["ncinput"] = [data, data]
    doc["numerics"].update(dt=86400.0, w_interp="barycentric", temporal_interp=True)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(doc))
    _refused(cfg, "data.ncinput takes one file, a directory with the files, or a pattern such as "
                  f"output/*.nc (mesh.type 'fesom14'), got a list ({[data, data]!r})", tmp_path / "out.nc")
