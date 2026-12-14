"""A FESOM-C 3-D run without a vertical velocity is refused before any output.

A 3-D run (``mode.Fdrift3D: true``) on FESOM-C output whose vertical
velocity is not found under ``mode.var_w`` (or, when that is unset, under
the default name ``w``) used to fail only at the first read of a record,
with a ``KeyError`` raised after ``run_tracking`` had opened the trajectory
writer, and ``kelp info`` did not see it.  The reader now has the
check-only ``prepare`` hook (as FESOM2, HEALPix and FESOM 1.4), so the run
and ``kelp info`` refuse such a dataset before any output, with a message
that names the name looked for and the fix; the read of a record gives the
same message as the last guard.  The ``w_cart`` refusal (FESOM-C's
Cartesian diagnostic lacks the dia-sigma part) comes from the hook too.
A W attached with ``data.ncinput_w`` is merged into the dataset before the
hook looks, so it passes.

Data: the synthetic 3 x 3 FESOM-C file of ``tests/test_fesomc_w_contract.py``
(``_write``: u, v on the layers, ``w`` = Wvel on the sigma interfaces,
``eta``), with ``w`` dropped, renamed or moved to a separate file.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.readers import _prepare_dataset, get_reader
from kelp.readers.fesomc import FesomCReader
from tests.test_fesomc_w_contract import SIG_U, _mode, _write

MSG = "FESOM-C 3-D run without a vertical velocity"
TIMES = [0.0, 100.0, 200.0, 300.0]
DT = 100.0


def _full(tmp_path, name="full.nc", with_w_cart=False):
    """A FESOM-C file with every variable (W = 0 on the interfaces)."""
    T = len(TIMES)
    return _write(tmp_path / name, TIMES, np.zeros((T, 9)),
                  np.zeros((T, SIG_U.size, 9)), with_w_cart=with_w_cart)


def _variant(tmp_path, name, *, drop=(), rename=None, with_w_cart=False):
    """The full file with ``drop`` removed and ``rename`` applied."""
    src = _full(tmp_path, f"src_{name}", with_w_cart=with_w_cart)
    ds = xr.load_dataset(src)
    if drop:
        ds = ds.drop_vars(list(drop))
    if rename:
        ds = ds.rename(rename)
    out = tmp_path / name
    ds.to_netcdf(out)
    return out


def _no_w(tmp_path):
    return _variant(tmp_path, "no_w.nc", drop=("w",))


def _split_w(tmp_path):
    """A file without W and a separate file that holds only W."""
    src = _full(tmp_path, "src_split.nc")
    ds = xr.load_dataset(src)
    base = tmp_path / "uv_eta.nc"
    wfile = tmp_path / "w_only.nc"
    ds.drop_vars(["w"]).to_netcdf(base)
    ds[["w"]].to_netcdf(wfile)
    return base, wfile


def _open(path, w_path=None):
    reader = get_reader("fesomc")
    mesh = reader.load_mesh(SimpleNamespace(meshpath=str(path)))
    ds = reader.open_dataset(str(path), w_path=(None if w_path is None
                                                else str(w_path)))
    return reader, mesh, ds


# ---------------------------------------------------------------------------
# The hook
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("var_w", [None, "wvel"], ids=["defaults", "misspelled"])
def test_prepare_refuses_without_w(tmp_path, var_w):
    reader, mesh, ds = _open(_no_w(tmp_path))
    try:
        with pytest.raises(ValueError) as exc:
            _prepare_dataset(reader, mesh, ds, _mode(var_w=var_w))
    finally:
        ds.close()
    msg = str(exc.value)
    assert msg.startswith(MSG)
    if var_w is None:
        assert "the default name 'w' not found (mode.var_w is not set)" in msg
    else:
        assert "mode.var_w 'wvel' not found" in msg
    assert ("in the dataset (variables: depth, eta, lat, lat_elem, lon, "
            "lon_elem, nv, sigma_lev, u, v).") in msg
    assert "data.ncinput_w" in msg
    assert "(mode.Fdrift3D: false)" in msg
    assert "reconstruct_w" not in msg


@pytest.mark.parametrize("case", ["w-present", "var_w-named", "attached",
                                  "2d", "no-mode"])
def test_prepare_passes(tmp_path, case):
    """Controls: W present (by the default name, or under the name of
    ``mode.var_w``), W attached through ``w_path``, a 2-D mode and no mode."""
    w_path = None
    mode = _mode()
    if case == "var_w-named":
        path = _variant(tmp_path, "wsig.nc", rename={"w": "wsig"})
        mode = _mode(var_w="wsig")
    elif case == "attached":
        path, w_path = _split_w(tmp_path)
    elif case in ("2d", "no-mode"):
        path = _no_w(tmp_path)
        mode = (_mode(Fdrift2D=True, Fdrift3D=False) if case == "2d"
                else None)
    else:
        path = _full(tmp_path)
    reader, mesh, ds = _open(path, w_path)
    try:
        _prepare_dataset(reader, mesh, ds, mode)
        if case == "attached":
            assert "w" in ds
    finally:
        ds.close()


@pytest.mark.parametrize("case", ["var_w-w_cart", "only-w_cart"])
def test_prepare_refuses_w_cart(tmp_path, case):
    """The ``w_cart`` refusal comes from the hook, before any output: with
    ``mode.var_w: w_cart`` (W present too), and with ``w_cart`` the only
    vertical velocity in the file (``mode.var_w`` unset)."""
    if case == "var_w-w_cart":
        path, mode = _full(tmp_path, with_w_cart=True), _mode(var_w="w_cart")
    else:
        path = _variant(tmp_path, "cart.nc", drop=("w",), with_w_cart=True)
        mode = _mode()
    reader, mesh, ds = _open(path)
    try:
        with pytest.raises(ValueError, match="'w_cart' cannot drive the tracker"):
            _prepare_dataset(reader, mesh, ds, mode)
    finally:
        ds.close()


def test_prepare_names_a_misspelled_var_w_next_to_w_and_w_cart(tmp_path):
    """With ``w`` and ``w_cart`` in the file, a misspelled ``mode.var_w`` is
    named, with the hint to select ``w``; the ``w_cart`` explanation is kept
    for a run that asks for ``w_cart`` or whose file has nothing else."""
    path, mode = _full(tmp_path, with_w_cart=True), _mode(var_w="wvel_typo")
    reader, mesh, ds = _open(path)
    try:
        with pytest.raises(ValueError) as err:
            _prepare_dataset(reader, mesh, ds, mode)
    finally:
        ds.close()
    msg = str(err.value)
    assert msg.startswith(MSG)
    assert "mode.var_w 'wvel_typo' not found" in msg
    assert "set mode.var_w: w, or leave it unset" in msg
    assert "cannot drive the tracker" not in msg


# ---------------------------------------------------------------------------
# The read of a record (the last guard)
# ---------------------------------------------------------------------------

def test_read_velocities_refuses_without_w(tmp_path):
    reader, mesh, ds = _open(_no_w(tmp_path))
    try:
        with pytest.raises(ValueError, match=MSG) as exc:
            FesomCReader.read_velocities(ds, 0, mesh, _mode())
    finally:
        ds.close()
    assert "in the dataset at record 0 (variables:" in str(exc.value)


# ---------------------------------------------------------------------------
# A configured run and kelp info
# ---------------------------------------------------------------------------

def _yaml(tmp_path, data_path, *, ncinput_w=None, output="traj.nc"):
    seeds = tmp_path / "seeds.dat"
    seeds.write_text("5.0 0.0 3.0\n5.2 0.1 6.0\n")
    data = {"ncinput": str(data_path), "inicloud": str(seeds),
            "output_path": str(tmp_path / output),
            "time_averaging": "instant"}
    if ncinput_w is not None:
        data["ncinput_w"] = str(ncinput_w)
    doc = {
        "mesh": {"type": "fesomc", "meshpath": str(data_path)},
        "data": data,
        "mode": {"Fdrift2D": False, "Fdrift3D": True},
        "numerics": {"dt": DT, "integrator": "euler", "output_freq": 1},
        "time": {"start_time_idx": 0, "n_steps": 2},
    }
    path = tmp_path / f"{Path(output).stem}.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_run_refused_before_any_output(tmp_path):
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = load_config(str(_yaml(tmp_path, _no_w(tmp_path))))
    with pytest.raises(Exception) as exc:
        run_tracking(cfg)
    # the refusal comes before the writer exists
    assert not Path(cfg.data.output_path).exists()
    assert isinstance(exc.value, ValueError)
    assert str(exc.value).startswith(MSG)


@pytest.mark.parametrize("case", ["in-file", "ncinput_w"])
def test_run_with_w_runs(tmp_path, case):
    """Controls: the same run with W in the file, or attached with
    ``data.ncinput_w``, completes and writes its output."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    if case == "in-file":
        cfg_path = _yaml(tmp_path, _full(tmp_path))
    else:
        base, wfile = _split_w(tmp_path)
        cfg_path = _yaml(tmp_path, base, ncinput_w=wfile)
    cfg = load_config(str(cfg_path))
    run_tracking(cfg)
    assert Path(cfg.data.output_path).exists()


def test_kelp_info_refuses_3d_without_w(tmp_path, capsys):
    from kelp.cli.main import main
    rc = main(["info", str(_yaml(tmp_path, _no_w(tmp_path)))])
    err = capsys.readouterr().err
    assert rc == 1
    assert MSG in err
    assert "data.ncinput_w" in err
