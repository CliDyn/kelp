"""The read set of a run with ``statistics.variables``.

The scalars of ``statistics.variables`` that the run does not read already
(``kelp.statistics.config.added_read_vars``) are opened with the dataset — a
shallow copy of the mode whose ``sample_vars`` carries them, the mode object
itself when no name is added — probed before any output, read with every
snapshot and never written to the trajectories.  They name the shared-fields
cache apart (only when a name is added), join the separate HEALPix scalar
stores, and the leg driver of the campaign templates reads them too.

New names of the source are imported inside the tests, so this file can be
collected on a source without them.  All data is synthetic.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests import _stats_synth as synth

#: A lon-lat grid of 0.5-degree cells on the synthetic 2-D mesh.
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}


def _section(grid=None, **top):
    """A ``counts`` section on ``grid`` (default :data:`GRID`), plus ``top`` keys."""
    out = {"grids": GRID if grid is None else grid,
           "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    out.update(top)
    return out


def _with_stats(cfg, section, config_dir):
    from kelp.statistics.config import parse_statistics
    return dataclasses.replace(cfg, statistics=parse_statistics(section, Path(config_dir)))


def _quiet(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


def _load_mesh(reader, cfg):
    if "mode_cfg" in inspect.signature(reader.load_mesh).parameters:
        return reader.load_mesh(cfg.mesh, mode_cfg=cfg.mode)
    return reader.load_mesh(cfg.mesh)


def _opened(cfg):
    """``(mode_cfg handed to open_dataset, variable names of the opened dataset)``
    of ``readers._open_run_dataset`` on ``cfg``."""
    from kelp.readers import _open_run_dataset, get_reader

    reader = get_reader(cfg.mesh.type)
    seen = {}

    class Spy:
        @staticmethod
        def open_dataset(path, **kw):
            seen.update(kw)
            return reader.open_dataset(path, **kw)

    ds = _open_run_dataset(Spy, _load_mesh(reader, cfg), cfg)
    try:
        names = set(ds.variables)
    finally:
        ds.close()
    return seen["mode_cfg"], names


def _trajectory_names(path):
    import netCDF4
    with netCDF4.Dataset(str(path)) as nc:
        return set(nc.variables)


def _spy_reads(monkeypatch, reader_cls):
    """Record ``(sample_vars, scalar names returned)`` of every ``read_velocities``."""
    reads = []
    real = reader_cls.read_velocities

    def spy(*args, **kw):
        vel = real(*args, **kw)
        reads.append((list(kw.get("sample_vars") or []), sorted(vel.scalars or {})))
        return vel

    monkeypatch.setattr(reader_cls, "read_velocities", staticmethod(spy))
    return reads


# ---------------------------------------------------------------------------
# The open: the mode object, its copy, the scalar names
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["no_section", "format1_section", "names_already_read"])
def test_mode_object_is_untouched_without_added_names(variant, tmp_path):
    kw = {"no_section": {},
          "format1_section": {"statistics": _section()},
          "names_already_read": {"statistics": _section(variables=["thetao"]),
                                 "sample_vars": ["thetao"]}}[variant]
    cfg = synth.case_2d_config(tmp_path, scalars=True, **kw)
    mode, _ = _opened(cfg)
    assert mode is cfg.mode


def test_mode_copy_carries_the_added_names(tmp_path):
    cfg = synth.case_2d_config(tmp_path, scalars=True, sample_vars=["so"],
                               statistics=_section(variables=["thetao", "so"]))
    mode, names = _opened(cfg)
    assert mode is not cfg.mode
    assert mode.sample_vars == ["so", "thetao"]
    assert cfg.mode.sample_vars == ["so"]                   # config.mode is never changed
    assert dataclasses.replace(mode, sample_vars=["so"]) == cfg.mode     # a copy of every other field
    assert {"thetao", "so"} <= names


def test_read_set_without_a_section_imports_no_statistics(tmp_path):
    # a configuration without a statistics section never loads the section's parser
    import subprocess
    import sys

    import kelp
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys\n"
        "from kelp.core.config import AppConfig, ModeConfig, NumericsConfig\n"
        "from kelp import tracking\n"
        "from kelp.readers import _open_mode, _scalar_names\n"
        "cfg = AppConfig(mode=ModeConfig(sample_vars=['so']),\n"
        "                numerics=NumericsConfig(shared_fields_generation='g'))\n"
        "assert _open_mode(cfg) is cfg.mode and _scalar_names(cfg) == ['so']\n"
        "tracking._shared_fields_tag(cfg)\n"
        "print(','.join(m for m in sys.modules if m.startswith('kelp.statistics')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True, cwd=str(tmp_path)).stdout.splitlines()
    assert out == [""], out


def test_scalar_names_follow_the_read_set(tmp_path):
    from kelp.core.config import BeachingConfig
    from kelp.readers import _scalar_names

    beach = BeachingConfig(enabled=True, criteria=["depth"], dry_mask_var="so")
    plain = synth.case_2d_config(tmp_path, scalars=True, sample_vars=["thetao"], beaching=beach)
    assert _scalar_names(plain) == ["thetao", "so"]
    cfg = _with_stats(plain, _section(variables=["so", "extra", "thetao"]), tmp_path)
    assert _scalar_names(cfg) == ["thetao", "so", "extra"]  # each name once, after the dry mask


# ---------------------------------------------------------------------------
# Readers that open their scalars from mode.sample_vars
# ---------------------------------------------------------------------------

def _fesom14_levelwise(tmp_path):
    from kelp.readers.fesom14 import Fesom14Reader
    from tests import test_fesom14_tracking as f14

    def thetao(t, z, lon, lat):
        return 10.0 + 0.5 * (lat - 42.0) - 0.01 * z + 0.1 * t

    data = f14._data(tmp_path / "data", {**f14.FIELDS, "thetao": thetao})
    cfg = f14._cfg(tmp_path, data=data)
    grid = {"g": {"lonlat": {"lon": [10, 14, 0.5], "lat": [40, 44, 0.5]}}}
    return cfg, grid, Fesom14Reader


def _nemo(tmp_path):
    from kelp.readers import get_reader
    from tests import test_nemo_reader as nr

    gt, mm = nr._make_nemo(tmp_path, ny=8, nx=9, u0=0.5)     # grid_T holds thetao
    cfg, _ = nr._cfg(tmp_path, gt, mm, n_steps=3, lon0=3.0, lat0=2.5)
    grid = {"g": {"lonlat": {"lon": [0, 6, 1], "lat": [0, 5, 1]}}}
    return cfg, grid, get_reader("nemo")


def _fesom2_multiyear(tmp_path):
    from kelp.readers.fesom2 import Fesom2Reader
    from tests._fesom2_synth import write_multiyear
    from tests._gen_golden_3d import _multiyear_config

    cfg = _multiyear_config(tmp_path)                       # <var>.fesom.<year>.nc, temp sampled
    write_multiyear(tmp_path / "data", "thetao", {1958: 365, 1959: 2}, node_layout=True,
                    vertical="nz1", values=lambda year, k: 10.0 - 2.0 * k)
    grid = {"g": {"lonlat": {"lon": [0, 1, 0.25], "lat": [0, 1, 0.25]}}}
    return cfg, grid, Fesom2Reader


_LAYOUTS = {"fesom14_levelwise": _fesom14_levelwise, "nemo": _nemo,
            "fesom2_multiyear": _fesom2_multiyear}


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_readers_open_a_statistics_only_variable(layout, tmp_path, monkeypatch):
    from kelp.tracking import run_tracking

    cfg, grid, reader_cls = _LAYOUTS[layout](tmp_path)
    assert "thetao" not in (cfg.mode.sample_vars or [])
    cfg = _with_stats(cfg, _section(grid, variables=["thetao"]), tmp_path)
    reads = _spy_reads(monkeypatch, reader_cls)
    _quiet(run_tracking, cfg)
    # every snapshot of the run read thetao, which the dataset was opened with
    assert reads
    for sample_vars, scalars in reads:
        assert "thetao" in sample_vars and "thetao" in scalars, (sample_vars, scalars)
    names = _trajectory_names(cfg.data.output_path)
    assert "thetao" not in names
    assert set(cfg.mode.sample_vars or []) <= names
    assert os.path.isdir(os.path.splitext(cfg.data.output_path)[0] + "_stats.zarr")


def test_scalar_store_is_joined_for_a_statistics_variable(tmp_path, monkeypatch):
    pytest.importorskip("healpy")
    import kelp.readers.healpix as hx
    from kelp.readers import _open_run_dataset, _scalar_names, get_reader
    from kelp.tracking import run_tracking
    from tests.test_healpix_separate_stores import _split, _split_kw
    from tests.test_healpix_vertical_axes import _cfg, _vstore

    hx._WARNED.clear()
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"))        # avg_thetao, avg_so in the store sst
    cfg = _cfg(tmp_path, s["main"], "S", sample=(), **_split_kw(s))
    grid = {"g": {"lonlat": {"lon": [-30, 30, 5], "lat": [-20, 20, 5]}}}
    cfg = _with_stats(cfg, _section(grid, variables=["avg_thetao"]), tmp_path)
    reader = get_reader("healpix")
    mesh = _load_mesh(reader, cfg)
    ds = _open_run_dataset(reader, mesh, cfg)
    try:
        assert "avg_thetao" in ds.variables and "avg_so" not in ds.variables
        assert json.loads(ds.attrs["healpix_variable_sources"])["avg_thetao"] == s["sst"]
        # kelp info names its store
        assert f"    avg_thetao: {s['sst']}" in hx.describe_stores(
            ds, mesh, cfg.mode, cfg.data.ncinput, _scalar_names(cfg))
    finally:
        ds.close()
    reads = _spy_reads(monkeypatch, reader)
    _quiet(run_tracking, cfg)
    assert reads and all("avg_thetao" in scalars for _, scalars in reads)
    assert "avg_thetao" not in _trajectory_names(cfg.data.output_path)


# ---------------------------------------------------------------------------
# The startup probe
# ---------------------------------------------------------------------------

def test_missing_statistics_variable_is_refused_before_any_output(tmp_path):
    from kelp.tracking import run_tracking

    cfg = synth.case_2d_config(tmp_path, scalars=True,
                               statistics=_section(variables=["thetao", "nope"]))
    with pytest.raises(ValueError, match=r"^statistics\.variables: .*'nope'"):
        _quiet(run_tracking, cfg)
    assert not os.path.exists(cfg.data.output_path)
    assert not [p.name for p in Path(tmp_path).iterdir() if p.name.endswith("_stats.zarr")]


def test_probed_bytes_reach_the_statistics_set(tmp_path, monkeypatch):
    from kelp.statistics import collection
    from kelp.tracking import run_tracking

    built = []
    real = collection.build_statistics_set

    def spy(*args, **kw):
        s = real(*args, **kw)
        built.append(s)
        return s

    monkeypatch.setattr(collection, "build_statistics_set", spy)
    cfg = synth.case_2d_config(tmp_path, scalars=True, sample_vars=["so"],
                               statistics=_section(variables=["thetao", "so"]))
    _quiet(run_tracking, cfg)
    assert len(built) == 1
    n_nodes = synth.GRID_AXIS.size ** 2
    assert built[0].read_vars() == ["thetao"]
    assert dict(built[0].variable_bytes) == {"thetao": 8 * n_nodes}     # one snapshot, float64


# ---------------------------------------------------------------------------
# The shared-fields cache
# ---------------------------------------------------------------------------

def _tag(cfg, monkeypatch):
    from kelp import tracking
    monkeypatch.setattr(tracking, "_kelp_version", lambda: "0.0.0+golden")
    monkeypatch.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)
    return tracking._shared_fields_tag(cfg)


def test_cache_tag_separates_runs_with_and_without_variables(monkeypatch):
    from kelp.statistics.config import parse_statistics
    from tests import _gen_statistics_golden as gen

    golden_tag = json.loads((gen.DATA / "manifest.json").read_text())["shared_fields_tag"]
    base = gen._tag_config()

    def variant(names, sample=None):
        raw = copy.deepcopy(gen.SECTION)
        if names:
            raw["variables"] = list(names)
        mode = (base.mode if sample is None
                else dataclasses.replace(base.mode, sample_vars=list(sample)))
        return dataclasses.replace(base, mode=mode,
                                   statistics=parse_statistics(raw, Path(".")))

    without = _tag(variant([]), monkeypatch)
    assert without == golden_tag
    assert _tag(dataclasses.replace(base, statistics=None), monkeypatch) == without
    with_one = _tag(variant(["thetao"]), monkeypatch)
    assert with_one != without
    # the sorted distinct names: the order of the list does not matter
    both = _tag(variant(["thetao", "so"]), monkeypatch)
    assert both == _tag(variant(["so", "thetao"]), monkeypatch)
    assert both not in (with_one, without)
    # a name the run reads already adds nothing
    assert (_tag(variant(["thetao"], sample=["thetao"]), monkeypatch)
            == _tag(variant([], sample=["thetao"]), monkeypatch))


def test_shared_cache_serves_both_runs(tmp_path, monkeypatch):
    from kelp import tracking
    from kelp.core.shared_fields import SharedFieldCache

    shm = tmp_path / "shm"
    cfg_a = synth.case_2d_config(tmp_path, scalars=True, n_steps=4, shared_fields_dir=str(shm),
                                 shared_fields_generation="readset")
    cfg_b = _with_stats(
        dataclasses.replace(cfg_a, data=dataclasses.replace(
            cfg_a.data, output_path=str(tmp_path / "out_b.nc"))),
        _section(variables=["thetao"]), tmp_path)
    tag_a = tracking._shared_fields_tag(cfg_a)
    tag_b = tracking._shared_fields_tag(cfg_b)
    # a sibling process of run A that is still running keeps A's snapshots alive
    holder = SharedFieldCache(str(shm), tag_a)
    try:
        _quiet(tracking.run_tracking, cfg_a)
        assert [d for d in (shm / tag_a).iterdir() if d.name.startswith("t")]
        got = []
        real = tracking._VelCache.get

        def spy(self, *args, **kw):
            vel = real(self, *args, **kw)
            got.append(sorted(vel.scalars or {}))
            return vel

        monkeypatch.setattr(tracking._VelCache, "get", spy)
        _quiet(tracking.run_tracking, cfg_b)
    finally:
        holder.close()
    # run B took no snapshot of run A (published without thetao)
    assert got and all("thetao" in names for names in got), got
    assert tag_b != tag_a
    published = [d for d in (shm / tag_b).iterdir() if d.name.startswith("t")]
    assert published and all((d / "scalar__thetao.npy").exists() for d in published)


# ---------------------------------------------------------------------------
# Trajectories and the leg driver
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sample", [[], ["so"]], ids=["no_sample_vars", "so_sampled"])
@pytest.mark.parametrize("ext", [".nc", ".zarr"])
def test_trajectories_do_not_change_with_statistics_variables(ext, sample, tmp_path):
    from kelp.tracking import run_tracking
    from tests import _gen_statistics_dormant_baseline as gen
    from tests._bitwise import assert_bitwise

    plain = synth.case_2d_config(tmp_path, ext=ext, scalars=True, sample_vars=list(sample))
    with_vars = _with_stats(
        dataclasses.replace(plain, data=dataclasses.replace(
            plain.data, output_path=str(tmp_path / f"vars{ext}"))),
        _section(variables=["thetao", "so"]), tmp_path)
    _quiet(run_tracking, plain)
    _quiet(run_tracking, with_vars)
    a, b = gen.read_file(with_vars.data.output_path), gen.read_file(plain.data.output_path)
    assert "thetao" not in a["vars"] and ("so" in a["vars"]) == bool(sample)
    assert sorted(a["vars"]) == sorted(b["vars"])
    assert json.dumps(a["attrs"], sort_keys=True) == json.dumps(b["attrs"], sort_keys=True)
    assert (json.dumps(a["var_attrs"], sort_keys=True)
            == json.dumps(b["var_attrs"], sort_keys=True))
    for name in b["vars"]:
        assert a["vars"][name]["dims"] == b["vars"][name]["dims"], name
        assert_bitwise(a["vars"][name]["data"], b["vars"][name]["data"], name)


@pytest.mark.parametrize("driver", ["template", "chain_helper"])
def test_leg_driver_reads_the_added_names(driver, tmp_path, monkeypatch):
    from kelp import tracking
    from kelp.core.config import load_config
    from tests import _stats_chain as chain

    y = synth.case_2d_yaml(tmp_path, statistics=_section(variables=["thetao", "so"]),
                           scalars=True, n_steps=4, sample_vars=["so"])
    calls = []
    real = tracking.run_single_realization

    def spy(*args, **kw):
        calls.append((list(kw.get("sample_vars") or []),
                      list(kw.get("output_sample_vars") or [])))
        return real(*args, **kw)

    monkeypatch.setattr(tracking, "run_single_realization", spy)
    if driver == "template":
        _quiet(chain.exec_driver, y, tmp_path / "seg", tmp_path / "rst", every=2)
    else:
        _quiet(chain.run_legs, load_config(str(y)), tmp_path / "legs", every=2)
    assert len(calls) == 2
    assert all(sv == ["so", "thetao"] and out == ["so"] for sv, out in calls), calls


# ---------------------------------------------------------------------------
# The synthetic cases with scalars and node velocities
# ---------------------------------------------------------------------------

def test_synthetic_cases_carry_the_linear_fields(tmp_path):
    from kelp.tracking import run_tracking
    from kelp.writers import load_trajectories
    from tests._gen_golden_3d import _fesom2_node_ds

    # defaults: the cases as they were
    assert list(synth.case_2d().ds.data_vars) == ["u", "v", "ssh"]
    c3 = synth.case_3d()
    assert list(c3.ds.data_vars) == ["unod", "vnod", "w", "ssh"]
    np.testing.assert_array_equal(c3.ds["unod"].values,
                                  _fesom2_node_ds(c3.mesh, 8, np.zeros(8))["unod"].values)
    # 2-D: the fields on the nodes at depth 0, t from the first record
    c2 = synth.case_2d(scalars=True, node_velocity=True)
    assert list(c2.ds.data_vars) == ["unod", "vnod", "ssh", "thetao", "so"]
    assert (c2.mode.var_u, c2.mode.var_v) == ("unod", "vnod")
    lon, lat = c2.mesh.nodes_lon, c2.mesh.nodes_lat
    t = 3 * synth.FILE_DT
    np.testing.assert_array_equal(c2.ds["thetao"].values[3], 10.0 + 0.5 * (lat - 5.0) + 2e-5 * t)
    np.testing.assert_array_equal(c2.ds["so"].values[3], 35.0 + 0.1 * (lon - 5.0) + 1e-5 * t)
    assert c2.ds["thetao"].attrs["units"] == "degC"
    np.testing.assert_array_equal(c2.ds["unod"].values[3],
                                  synth.linear_value("unod", lon, lat, 0.0, t))
    # 3-D: on the mid-layers
    c3 = synth.case_3d(scalars=True, node_velocity=True)
    mid = 0.5 * (c3.mesh.sigma[:-1] + c3.mesh.sigma[1:])
    assert c3.ds["thetao"].dims == ("time", "nz1", "nod2")
    np.testing.assert_array_equal(
        c3.ds["thetao"].values[2],
        synth.linear_value("thetao", c3.mesh.nodes_lon[None, :], c3.mesh.nodes_lat[None, :],
                           mid[:, None], 2 * synth.FILE_DT))
    np.testing.assert_array_equal(c3.ds["w"].values, synth.case_3d().ds["w"].values)
    # the configured case runs on its node velocities and samples its scalars
    cfg = synth.case_2d_config(tmp_path, scalars=True, node_velocity=True, n_steps=3,
                               sample_vars=["thetao", "so"])
    assert cfg.numerics.uv_interp == "barycentric"
    _quiet(run_tracking, cfg)
    tr = load_trajectories(cfg.data.output_path)
    assert (tr["lon"][:, -1] > tr["lon"][:, 0]).all()
    assert np.isfinite(tr["thetao"]).all() and np.isfinite(tr["so"]).all()
