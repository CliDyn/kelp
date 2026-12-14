"""A FESOM2 3-D run without a vertical velocity is refused.

A 3-D run (``mode.Fdrift3D: true``) on FESOM2 output whose W is not found
under ``mode.var_w`` (or, when that is unset, under the default names ``w``,
``wo``, ``wvel``) used to run on without vertical motion: the reader
returned ``w = None`` and the integrators took the 2-D step, so every
particle kept its depth without a word.  The reader now refuses such a run
in three places with one message that names the names tried and the fix:
the check-only ``prepare`` hook (before any output, and in ``kelp info``),
the read of a record (the last guard), and the multi-year open.  A W
attached separately (``data.ncinput_w``, a directory's ``w*.nc``) is joined
as ``w`` before the hook looks, so it passes.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import xarray as xr
import yaml

from kelp.core.config import ModeConfig
from kelp.readers import _prepare_dataset, get_reader
from kelp.readers.fesom2 import Fesom2Reader
from tests import test_uv_vertical_elements_run as elem_run
from tests._fesom2_synth import write_meshdiag, write_multiyear
from tests.test_fesom2_multiyear import _mode as _mode_multiyear
from tests.test_w_file_time_axis import _days, _mode3d, _write_uv_ssh, _write_w

MSG = "FESOM2 3-D run without a vertical velocity"


# ---------------------------------------------------------------------------
# Reader level: the hook and the read of a record
# ---------------------------------------------------------------------------

def _mesh(tmp_path):
    reader = get_reader("fesom2")
    mesh_nc = write_meshdiag(tmp_path / "m.nc", "comp")
    return reader, reader.load_mesh(SimpleNamespace(meshpath=str(mesh_nc)))


@pytest.mark.parametrize("var_w", [None, "wvelo"], ids=["defaults", "misspelled"])
def test_prepare_refuses_without_w(tmp_path, var_w):
    reader, mesh = _mesh(tmp_path)
    uv = _write_uv_ssh(tmp_path / "uvssh.nc", _days(3))
    mode = _mode3d(var_w=var_w)
    ds = reader.open_dataset(str(uv), mode_cfg=mode)
    try:
        with pytest.raises(ValueError) as exc:
            _prepare_dataset(reader, mesh, ds, mode)
    finally:
        ds.close()
    msg = str(exc.value)
    assert msg.startswith(MSG)
    assert "utils/reconstruct_w.py" in msg
    assert "data.ncinput_w" in msg
    assert "(variables: ssh, u, v)" in msg
    if var_w is None:
        assert "'w', 'wo', 'wvel'" in msg
    else:
        assert "mode.var_w 'wvelo' not found" in msg
        assert "'wo'" not in msg


def test_prepare_hint_for_attached_w_under_another_name(tmp_path):
    reader, mesh = _mesh(tmp_path)
    times = _days(3)
    uv = _write_uv_ssh(tmp_path / "uvssh.nc", times)
    wf = _write_w(tmp_path / "w_attached.nc", times)
    mode = _mode3d(var_w="wo")
    ds = reader.open_dataset(str(uv), w_path=str(wf), mode_cfg=mode)
    try:
        assert "w" in ds
        with pytest.raises(ValueError, match=MSG) as exc:
            _prepare_dataset(reader, mesh, ds, mode)
    finally:
        ds.close()
    assert "set mode.var_w: w, or leave it unset" in str(exc.value)


@pytest.mark.parametrize("mode", [ModeConfig(Fdrift2D=True, Fdrift3D=False), None],
                         ids=["2d", "no-mode"])
def test_prepare_checks_nothing_in_2d_or_without_mode(tmp_path, mode):
    reader, mesh = _mesh(tmp_path)
    uv = _write_uv_ssh(tmp_path / "uvssh.nc", _days(3))
    ds = reader.open_dataset(str(uv))
    try:
        assert "w" not in ds
        _prepare_dataset(reader, mesh, ds, mode)
    finally:
        ds.close()


def _split_directory(tmp_path, times):
    """A directory of u.nc, v.nc, ssh.nc and w.nc (one variable each)."""
    d = tmp_path / "split"
    d.mkdir()
    uv = _write_uv_ssh(tmp_path / "uvssh.nc", times)
    with xr.open_dataset(uv) as src:
        src = src.load()
    for name in ("u", "v", "ssh"):
        src[[name]].to_netcdf(d / f"{name}.nc")
    _write_w(d / "w.nc", times)
    return d


@pytest.mark.parametrize("case", ["ncinput_w-unset", "ncinput_w-w", "directory"])
def test_prepare_passes_attached_w(tmp_path, case):
    reader, mesh = _mesh(tmp_path)
    times = _days(3)
    if case == "directory":
        mode = _mode3d()
        ds = reader.open_dataset(str(_split_directory(tmp_path, times)),
                                 mode_cfg=mode)
    else:
        mode = _mode3d() if case == "ncinput_w-unset" else _mode3d(var_w="w")
        uv = _write_uv_ssh(tmp_path / "uvssh.nc", times)
        wf = _write_w(tmp_path / "w_attached.nc", times)
        ds = reader.open_dataset(str(uv), w_path=str(wf), mode_cfg=mode)
    try:
        _prepare_dataset(reader, mesh, ds, mode)
        assert "w" in ds
    finally:
        ds.close()


def test_read_velocities_refuses_3d_without_w(tmp_path):
    reader, mesh = _mesh(tmp_path)
    uv = _write_uv_ssh(tmp_path / "uvssh.nc", _days(3))
    mode = _mode3d()
    ds = reader.open_dataset(str(uv), mode_cfg=mode)
    try:
        with pytest.raises(ValueError, match=MSG) as exc:
            Fesom2Reader.read_velocities(ds, 0, mesh, mode)
    finally:
        ds.close()
    assert "at record 0" in str(exc.value)


# ---------------------------------------------------------------------------
# Run level: run_tracking and kelp info
# ---------------------------------------------------------------------------

def _uv_only_env(tmp_path):
    """The element-run fixture with u, v and ssh merged into one file
    (the single-file path), and its W file kept apart."""
    mesh_path, data = elem_run._env(tmp_path / "env")
    parts = [xr.open_dataset(data / f"{v}.fesom.1958.nc") for v in ("u", "v", "ssh")]
    try:
        merged = xr.merge([p.load() for p in parts])
    finally:
        for p in parts:
            p.close()
    uv_only = Path(data).parent / "uv_only.nc"
    merged.to_netcdf(uv_only)
    return mesh_path, uv_only, data / "w.fesom.1958.nc"


def test_run_refused_before_any_output(tmp_path):
    mesh_path, uv_only, _ = _uv_only_env(tmp_path)
    cfg = elem_run._cfg((mesh_path, uv_only), uv_vertical="layer", var_w=None)
    with pytest.raises(ValueError, match=MSG):
        elem_run._run(cfg)
    assert not Path(cfg.data.output_path).exists()


def test_run_with_attached_w_runs(tmp_path):
    mesh_path, uv_only, w_file = _uv_only_env(tmp_path)
    cfg = elem_run._cfg((mesh_path, uv_only), uv_vertical="layer", var_w=None)
    cfg = dataclasses.replace(
        cfg, data=dataclasses.replace(cfg.data, ncinput_w=str(w_file)))
    elem_run._run(cfg)
    assert Path(cfg.data.output_path).exists()


def test_kelp_info_refuses_3d_without_w(tmp_path, capsys):
    from kelp.cli.main import main
    mesh_path, uv_only, _ = _uv_only_env(tmp_path)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("".join(f"{lo} {la} {z}\n" for lo, la, z in elem_run.SEEDS))
    doc = {
        "mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
        "data": {"ncinput": str(uv_only), "inicloud": str(seeds),
                 "output_path": str(tmp_path / "traj.nc"),
                 "time_averaging": "instant"},
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "var_u": "u",
                 "var_v": "v", "var_eta": "ssh"},
        "numerics": {"dt": float(elem_run.DT), "w_interp": "barycentric"},
        "time": {"start_time_idx": 0, "n_steps": 2},
    }
    path = tmp_path / "info.yaml"
    path.write_text(yaml.safe_dump(doc))
    rc = main(["info", str(path)])
    err = capsys.readouterr().err
    assert rc == 1
    assert MSG in err
    assert "utils/reconstruct_w.py" in err


# ---------------------------------------------------------------------------
# The multi-year open
# ---------------------------------------------------------------------------

def test_multiyear_missing_w_names_the_defaults_and_the_fix(tmp_path):
    yl = {1958: 3}
    for v in ("unod", "vnod"):
        write_multiyear(tmp_path, v, yl, node_layout=True, vertical="nz1")
    write_multiyear(tmp_path, "ssh", yl, node_layout=True, vertical=None)
    mode = _mode_multiyear(var_w=None, sample_vars=None)
    with pytest.raises(ValueError, match=MSG) as exc:
        Fesom2Reader.open_dataset(str(tmp_path), mode_cfg=mode)
    msg = str(exc.value)
    assert "'w', 'wo', 'wvel'" in msg
    assert "w.fesom.*.nc / wo.fesom.*.nc / wvel.fesom.*.nc" in msg
    assert "utils/reconstruct_w.py" in msg
