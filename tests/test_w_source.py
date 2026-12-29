"""``mode.w_source``: ``zero`` gives a 3-D run water without vertical motion, on every reader;
``file`` says that w comes from the files; without the key nothing changes, not even a record.

Each test names in its docstring the change of the source (mutant) that turns it red."""
import dataclasses
import json

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import resume, tracking
from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig, NumericsConfig, TimeConfig,
                              load_config)
from kelp.readers import get_reader
from kelp.statistics import FlowSampler, open_statistics
from kelp.writers import load_trajectories
from tests._info_refusal import refusal
from tests import test_mitgcm_reader as mit
from tests import test_uv_vertical_elements_run as fesom2
from tests._mitgcm_files import make, save
from tests._moving_layers import nemo_files
from tests._resume_helpers import jobs, read_store
from tests._shelf_case import kelp
from tests.test_moving_layers_core import _uneven
from tests.test_moving_layers_runs import TIDE
from tests.test_moving_layers_runs import _yaml as moving
from tests.test_moving_layers_sampling import W_SUM
from tests.test_side_modules import _sinking

flat = mit.flat
ZERO = {"w_source": "zero"}
LINE = "vertical velocity of the water: none (mode.w_source: zero)"


# ---------------------------------------------------------------------------
# runs on files without w
# ---------------------------------------------------------------------------

def _yaml(folder, kind, path, seeds, *, tag="run", mode=None, n_steps=3, dt=3600.0, mesh=None, **more):
    """The configuration ``<tag>.yaml`` of a 3-D run; ``path``: the data, and the mesh without
    ``mesh``; ``more`` are sections."""
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    doc = {"mode": {"Fdrift2D": False, "Fdrift3D": True, **(mode or {})},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True,
                        "uv_interp": "barycentric", "w_interp": "barycentric"},
           "mesh": {"type": kind, "meshpath": str(path), **(mesh or {})},
           "data": {"ncinput": str(path), "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.zarr"},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    for name, block in more.items():
        doc[name] = {**doc.get(name, {}), **block}
    out = folder / f"{tag}.yaml"
    out.write_text(yaml.safe_dump(doc))
    return out


def _track(path):
    assert kelp("run", path).code == 0
    return dict(load_trajectories(str(path.with_suffix(".zarr"))))


def _keeps_its_depth(path, z, rtol=0.0):
    """The run goes to the end, the particles move, and no depth changes: in no bit, or within
    the rounding ``rtol`` of a step that keeps a fraction of the column."""
    out = _track(path)
    assert np.isfinite(out["lon"]).all() and (out["lon"][:, -1] != out["release_lon"]).all()
    np.testing.assert_allclose(out["z"], np.broadcast_to(np.reshape(z, (-1, 1)), out["z"].shape),
                               rtol=rtol, atol=0.0)
    np.testing.assert_array_equal(out["vel_w"], 0.0)


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    """FESOM2 files of one variable each, without one of w: ``(mesh file, folder)``."""
    mesh, data = fesom2._env(tmp_path_factory.mktemp("shelf"))
    (data / "w.fesom.1958.nc").unlink()
    return mesh, data


@pytest.fixture(scope="module")
def full_shelf(tmp_path_factory):
    """The same with files of w."""
    return fesom2._env(tmp_path_factory.mktemp("full"))


def _shelf_yaml(folder, shelf, **kw):
    seeds = [s for s in fesom2.SEEDS]
    return _yaml(folder, "fesom2", shelf[1], seeds, mesh={"meshpath": str(shelf[0])}, **kw), \
        [s[2] for s in seeds]


@pytest.mark.parametrize("kind", ["fesom2", "healpix"])
def test_zero_opens_a_store_without_w(tmp_path, shelf, kind):
    """Refused without the key, with the hint; goes to the end with it.
    Mutants: w is still searched for by its names (at the opening, in ``prepare``, at the read)."""
    if kind == "fesom2":
        make_yaml = lambda **kw: _shelf_yaml(tmp_path, shelf, **kw)                     # noqa: E731
    else:
        pytest.importorskip("healpy")
        from tests.test_healpix_reader import LEVELS_M, _make_uv_store
        store = _make_uv_store(tmp_path / "3D.nc", nside=8, u_value=0.4, with_eta=True)
        seeds = [[10.0, 5.0, 15.0], [-40.0, -20.0, 5.0]]
        make_yaml = lambda **kw: (_yaml(tmp_path, "healpix", store, seeds,              # noqa: E731
                                        mesh={"levels": list(LEVELS_M)}, **kw), [15.0, 5.0])
    said = kelp("info", make_yaml(tag="without")[0])
    assert said.code == 1
    assert ("or set mode.w_source: zero (the water has no vertical motion; particles keep their "
            "layer)") in said.err
    path, z = make_yaml(mode=ZERO)
    assert kelp("info", path).code == 0
    _keeps_its_depth(path, z)


def test_zero_opens_a_store_without_w_fesomc(tmp_path):
    """The sea surface at rest, so that a constant fraction of the column is a constant depth.
    Mutants as above."""
    from tests.test_fesomc_w_contract import SIG_U, _grid, _write
    lon, lat, tris, _ = _grid()
    times, K = [0.0, 3600.0, 7200.0, 10800.0], SIG_U.size
    u = np.full((len(times), len(tris), K - 1), 0.1)
    full = _write(tmp_path / "full.nc", times, np.zeros((len(times), lon.size)),
                  np.zeros((len(times), K, lon.size)), u_elem=u)
    xr.load_dataset(full).drop_vars("w").to_netcdf(tmp_path / "data.nc")
    seeds = [[float(lon.mean()), float(lat.mean()), z] for z in (2.5, 5.0)]
    more = {"numerics": {"uv_interp": "leastsq"}}
    said = kelp("info", _yaml(tmp_path, "fesomc", tmp_path / "data.nc", seeds, tag="without", **more))
    assert said.code == 1 and "or set mode.w_source: zero (" in said.err
    _keeps_its_depth(_yaml(tmp_path, "fesomc", tmp_path / "data.nc", seeds, mode=ZERO, **more),
                     [2.5, 5.0], rtol=1e-14)


def test_zero_opens_a_store_without_w_fesom14(tmp_path):
    """Mutants as above."""
    from tests import test_fesom14_tracking as f14
    data = f14._data(tmp_path / "data", {"uo": f14._u, "vo": f14._zero})
    more = {"data": {"time_averaging": None}, "dt": f14.DAY}
    assert kelp("info", _yaml(tmp_path, "fesom14", data, f14.SEEDS, tag="without", **more)).code == 1
    _keeps_its_depth(_yaml(tmp_path, "fesom14", data, f14.SEEDS, mode=ZERO, **more), [5.0, 40.0])


def test_a_w_file_of_other_times_is_left_alone(tmp_path):
    """A folder whose ``w.nc`` has other records: refused with w of the files, skipped with a
    warning under ``zero``, as in a 2-D run.  Mutant: w counted as needed."""
    from tests._fesom2_synth import write_meshdiag
    from tests.test_fesom2_w_required import _split_directory
    from tests.test_w_file_time_axis import _days, _write_w
    folder = _split_directory(tmp_path, _days(3))
    _write_w(folder / "w.nc", _days(3, start="2015-01-01"))
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(write_meshdiag(tmp_path / "m.nc", "comp"))))
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True)
    with pytest.raises(ValueError, match="w.nc"):
        reader.open_dataset(str(folder), mode_cfg=mode)
    mode = dataclasses.replace(mode, **ZERO)
    with pytest.warns(RuntimeWarning, match="skipping 'w'"):
        ds = reader.open_dataset(str(folder), mode_cfg=mode)
    with ds:
        w = reader.read_velocities(ds, 0, mesh, mode, velocity_float32=True).w
    assert w.shape == (mesh.sigma.size, mesh.n_nodes) and w.dtype == np.float32 and not w.any()


# ---------------------------------------------------------------------------
# readers that compute w
# ---------------------------------------------------------------------------

def _record_of(path, **change):
    config = load_config(str(path))
    mode = dataclasses.replace(config.mode, **change)
    reader = get_reader(config.mesh.type)
    mesh = reader.load_mesh(config.mesh)
    more = {"mesh": mesh} if config.mesh.type == "nemo" else {}
    with reader.open_dataset(config.data.ncinput, mode_cfg=mode, **more) as ds:
        return reader.read_velocities(ds, 1, mesh, mode)


def _spreading(folder, flat, **kw):
    """Water that spreads from 5 E over a flat floor at 48 m, and sinks therefore."""
    save(folder, *make("xmitgcm", mit._spreading(2e-6), flat, true_speed=True, amp=(1.0, 1.0)))
    seeds = np.array([[4.37, -0.03, 12.0], [4.37, 0.03, 40.0], [5.63, 0.03, 31.0]])
    return mit._yaml(folder, seeds, three_d=True, **kw)


@pytest.mark.parametrize("kind", ["nemo", "mitgcm"])
def test_zero_on_a_computing_reader(tmp_path, flat, kind):
    """The speeds on the sides keep their bits; w is 0 and so is the change of the depth over a flat
    floor, where the same run without the key sinks or rises.  Mutant: w still computed."""
    def yaml_of(tag, mode):
        folder = tmp_path / tag
        folder.mkdir()
        if kind == "mitgcm":
            return _spreading(folder, flat, tag=tag, n_steps=6, mode=mode)
        files = nemo_files(folder, stretch=TIDE, records=len(TIDE))
        seeds = [[0.12, 0.17, 25.0], [0.24, 0.22, 33.0]]                # where the water rises
        return moving(folder, files, tag, steps=3, seeds=seeds, mode=mode, mesh={"moving_layers": "off"})
    paths = {tag: yaml_of(tag, mode) for tag, mode in (("own", {}), ("zero", ZERO))}
    own, zero = _record_of(paths["own"]), _record_of(paths["zero"])
    np.testing.assert_array_equal(own.u, zero.u)
    assert own.w.any() and not zero.w.any()
    assert (own.w.shape, own.w.dtype) == (zero.w.shape, zero.w.dtype)
    outputs = {}
    for tag, path in paths.items():
        assert kelp("run", path).code == 0
        outputs[tag] = dict(load_trajectories(load_config(str(path)).data.output_path))
    out = outputs["zero"]
    assert (out["lon"][:, -1] != out["release_lon"]).all()
    np.testing.assert_allclose(out["z"], np.broadcast_to(out["release_z"][:, None], out["z"].shape),
                               rtol=1e-14)
    assert (np.abs(outputs["own"]["z"][:, -1] - out["release_z"]) > 1e-3).all()


def test_zero_with_moving_layers(tmp_path):
    """The speeds and the thickness of the layers stay those of the record; only w is 0.
    Mutant: ``stretch`` lost with w."""
    nl, e3b = _uneven()
    files = nemo_files(tmp_path, stretch=TIDE, records=len(TIDE), nlev=nl, e3b=e3b)
    path = moving(tmp_path / "run", files)
    own, zero = _record_of(path), _record_of(path, **ZERO)
    np.testing.assert_array_equal(own.u, zero.u)
    np.testing.assert_array_equal(own.stretch, zero.stretch)
    assert (zero.stretch != 1.0).any() and own.w.any() and not zero.w.any()


def test_a_sinking_grain_under_zero(tmp_path, flat):
    """The depth is the start plus the grain's own speed times the time, in water that would sink.
    Mutant: w still computed."""
    path = _spreading(tmp_path, flat, n_steps=6, mode=ZERO, modules=_sinking(2e-4))
    out, *_ = mit._track(path)
    t = 3600.0 * np.arange(1, 7)
    np.testing.assert_allclose(out["z"], out["release_z"][:, None] + 2e-4 * t, rtol=1e-12)


# ---------------------------------------------------------------------------
# records, attributes, texts
# ---------------------------------------------------------------------------

def _config(**mode):
    return AppConfig(mode=ModeConfig(Fdrift2D=False, Fdrift3D=True, **mode), mesh=MeshConfig(type="fesom2"),
                     data=DataConfig(ncinput="d.nc"), time=TimeConfig(n_steps=1),
                     numerics=NumericsConfig(dt=60.0, shared_fields_generation="g"))


def test_unset_is_in_no_record(monkeypatch):
    """The run record, the record of the statistics and the identity of the shared fields hold
    the key only where it is set.  Mutants: ``null`` left in one of the three."""
    from kelp.statistics.collection import _COMPAT_DROP_IF_NONE, _COMPAT_SKIP
    seen, real = [], json.dumps
    monkeypatch.setattr(json, "dumps", lambda o, **k: seen.append(o) or real(o, **k))
    tags = []
    for mode, want in (({}, {}), (ZERO, ZERO)):
        config = _config(**mode)
        run = json.loads(resume.run_record(config, None, selection={}, outputs={}))["run"]["mode"]
        compat = resume.run_sections(config, None, temporal_interp=False, composition=None,
                                     time_averaging=None, skip=_COMPAT_SKIP,
                                     drop_if_none=_COMPAT_DROP_IF_NONE)["run"]["mode"]
        tags.append(tracking._shared_fields_tag(config))
        for section in (run, compat, seen[-1]["mode"]):
            assert {k: v for k, v in section.items() if k == "w_source"} == want
    assert tags[0] != tags[1]


def test_the_key_says_where_w_comes_from(tmp_path, full_shelf):
    """``file`` on files with w: the numbers of the run without the key, one attribute more, no
    line.  Mutant: the attribute written also while the key is unset, or not at all."""
    stores, printed = [], []
    for tag, mode in (("unset", {}), ("file", {"w_source": "File"})):
        path = _shelf_yaml(tmp_path, full_shelf, tag=tag, mode=mode)[0]
        printed.append(kelp("run", path).out + kelp("info", path).out)
        stores.append(read_store(path.with_suffix(".zarr")))
    (attrs, unset), (attrs_file, file) = stores
    assert "w_source" not in attrs and attrs_file["w_source"] == "file"
    assert set(attrs_file) - set(attrs) == {"w_source"}
    for name in ("lon", "lat", "z", "vel_u", "vel_v", "vel_w"):
        np.testing.assert_array_equal(unset[name][1], file[name][1])
    assert not any("mode.w_source" in text for text in printed)


def test_output_says_it(tmp_path, flat):
    """The attribute, the line of the run and of ``kelp info``, and the sum of w in the statistics,
    on a reader whose runs carry no other word about w.
    Mutant: the attribute inside the branch of the runs that read w."""
    path = _spreading(tmp_path, flat, n_steps=3, mode=ZERO, **W_SUM)
    for command in ("info", "run"):
        said = kelp(command, path)
        assert said.code == 0 and said.out.count(LINE) == 1, command
    attrs, _ = read_store(tmp_path / "run.zarr")
    assert attrs["w_source"] == "zero" and attrs["uv_interp"] == "side"
    item = open_statistics(str(tmp_path / "run_stats.zarr")).items["up"]
    assert int(item["n"].values.sum()) == 9 and not item["sum_w"].values.any()
    from kelp.engine.preflight import CORE_ATTRIBUTES
    assert "w_source" in CORE_ATTRIBUTES


def test_a_stream_is_read_in_2d():
    """The surface view of the mode, with which the fields of another file are read.
    Mutant: the key kept, which a 2-D mode refuses."""
    from kelp.readers.streams import surface_view
    view = surface_view(_config(**ZERO).mode)
    assert (view.Fdrift3D, view.w_source) == (False, None)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

REFUSED = [
    ({"w_source": "model"}, "mode.w_source must be 'file', 'zero' or 'continuity' (or null), got 'model'"),
    ({**ZERO, "Fdrift3D": False}, "needs 3-D tracking (mode.Fdrift3D: true)"),
    ({"w_source": "file", "Fdrift3D": False}, "needs 3-D tracking (mode.Fdrift3D: true)"),
    ({**ZERO, "var_w": "w"}, "mode.w_source: zero reads no vertical velocity; remove mode.var_w"),
    ({**ZERO, "w_positive": "up"},
     "mode.w_source: zero reads no vertical velocity; remove mode.w_positive")]


def test_refused_by_the_mode():
    """Mutant: any of the checks left out of ``ModeConfig``."""
    for keys, text in REFUSED:
        with pytest.raises(ValueError) as err:
            ModeConfig(**{"Fdrift2D": False, "Fdrift3D": True, **keys})
        assert text in str(err.value)


def _refused_alike(path, text):
    """``kelp run``, ``kelp info`` and ``FlowSampler``, before any output."""
    with refusal() as run:
        kelp("run", path)
    with pytest.raises(ValueError) as sampler:
        FlowSampler(str(path))
    said = [str(run.value), str(sampler.value)]
    info = kelp("info", path)
    assert info.code == 1 and info.err.strip().splitlines()[-1] == f"error: {text}"
    assert said == [text] * 2
    assert not list(path.parent.glob("*.zarr"))


def test_zero_with_a_file_of_w(tmp_path, shelf):
    """Mutant: the check not called."""
    path, _ = _shelf_yaml(tmp_path, shelf, mode=ZERO, data={"ncinput_w": "w.nc"},
                          time={"start_date": "1958-01-02"})
    _refused_alike(path, "mode.w_source: zero reads no vertical velocity; remove data.ncinput_w")


@pytest.mark.parametrize("kind", ["nemo", "mitgcm"])
def test_file_on_a_computing_reader(tmp_path, flat, kind):
    """Mutant: ``computes_w`` missing in the declaration."""
    more = {"mode": {"w_source": "file"}, "time": {"start_date": "2020-01-01"}}
    if kind == "mitgcm":
        path = _spreading(tmp_path, flat, **more)
    else:
        path = moving(tmp_path, nemo_files(tmp_path, stretch=None), **more)
    _refused_alike(path, f"mode.w_source: file: mesh.type '{kind}' reads no vertical velocity, it "
                         "computes it from the flow through the sides of the cells; remove the key")


def test_resume_with_another_value(tmp_path, full_shelf):
    """A cut run does not go on with the w of the files.  Mutant: the key in no record."""
    path, _ = _shelf_yaml(tmp_path, full_shelf, mode=ZERO, n_steps=4)
    text = path.read_text()
    from kelp.resume import WallBudget
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(WallBudget, "should_stop", lambda self, g: int(g) == 2)
        assert kelp("run", path, "--resume", "--max-wall", "600m").code == 75
    path.write_text(text.replace("w_source: zero", "w_source: null"))
    with refusal(ValueError, match="at run.mode.w_source: 'zero' in the checkpoint"):
        kelp("run", path, "--resume")
    path.write_text(text)
    assert jobs(path, ()) == [0]
