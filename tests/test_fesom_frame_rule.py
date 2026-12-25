"""The FESOM2 vector-frame rule: output whose vectors are in the model's
rotated frame is refused.

FESOM2 writes two global attributes on every output file:
``FESOM_autorotate_back_to_geo`` (the vectors were rotated back to
geographic east/north before writing) and ``FESOM_force_rotation`` (the
model ran on a rotated grid).  Fortran ``.true.`` is stored as -1 by older
versions and as 1 by newer ones, so both flags are compared with ``!= 0``.
Only ``autorotate = 0`` with ``force_rotation != 0`` means rotated-frame
vectors; the Euler angles are not in the output, so the run is refused.
Every other pair, and a file without the attributes, is accepted exactly as
before.

The rule reads the attributes of each opened source file of ``u`` and ``v``
before the variables are taken out of it (the assembled datasets keep no
global attributes): the single file or store and a separate ``v`` file, every
yearly file of ``u`` and ``v`` in the multi-year layout, the two files of the
``u*``/``v*`` directory fallback, and on HEALPix the main store and a separate
``v`` store when they carry the attributes (a FESOM2 remap keeps them).
Scalar files and the NEMO reader are not read by the rule.

Only synthetic files in ``tmp_path``.  New names are imported inside the
tests, so each test is collected on a source without them.
"""
from __future__ import annotations

import io
import re
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest
import xarray as xr

from tests._fesom2_synth import write_multiyear

AUTO = "FESOM_autorotate_back_to_geo"
FORCE = "FESOM_force_rotation"


def _set_frame(path, auto, force):
    """Write the two FESOM attributes into the NetCDF file ``path`` (a value
    of ``None`` leaves that attribute out)."""
    with netCDF4.Dataset(str(path), "a") as nc:
        if auto is not None:
            nc.setncattr(AUTO, auto)
        if force is not None:
            nc.setncattr(FORCE, force)
    return path


def _refusal(where, force):
    """The exact refusal message for the file ``where``."""
    return (f"{where}: {AUTO} = 0 and {FORCE} = {force}: the vectors are in "
            "the model's rotated frame, which KELP cannot rotate back (the "
            "Euler angles are not in the output); write the output with "
            "autorotate on")


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------

_TABLE = [
    # (autorotate, force_rotation, refused, returned text)
    (-1, -1, False, f"geographic ({AUTO} = -1, {FORCE} = -1)"),
    (1, 1, False, f"geographic ({AUTO} = 1, {FORCE} = 1)"),
    (0, 0, False, f"geographic ({AUTO} = 0, {FORCE} = 0)"),
    (0, -1, True, None),
    (0, 1, True, None),
    (None, None, False, "no FESOM attributes"),
    (0.0, -1.0, True, None),
    (np.int32(-1), np.int32(-1), False, f"geographic ({AUTO} = -1, {FORCE} = -1)"),
    (np.int32(0), np.int32(1), True, None),
    (1, None, False, f"geographic ({AUTO} = 1)"),
    (0, None, False, f"geographic ({AUTO} = 0)"),
    (None, -1, False, f"geographic ({FORCE} = -1)"),
]


@pytest.mark.parametrize("auto,force,refused,text", _TABLE,
                         ids=[f"{a!r}-{f!r}" for a, f, *_ in _TABLE])
def test_check_fesom_frame_table(auto, force, refused, text):
    """Each attribute pair: CORE2 (-1, -1) and newer FESOM2 (1, 1) are
    geographic, (0, 0) is an unrotated mesh, (0, -1) and (0, 1) are vectors in
    the rotated frame and refused, no attribute is accepted, floats and numpy
    integers are compared the same way; only autorotate present follows its
    own rule, only force_rotation present is accepted.

    Mutant: compare with ``== -1`` instead of ``!= 0`` -> red on (1, 1),
    refused as rotated, and on (0, 1), accepted."""
    from kelp.readers import check_fesom_frame
    attrs = {"title": "x"}
    if auto is not None:
        attrs[AUTO] = auto
    if force is not None:
        attrs[FORCE] = force
    if refused:
        with pytest.raises(ValueError) as exc:
            check_fesom_frame(attrs, "data/file.nc")
        assert str(exc.value) == _refusal("data/file.nc", force)
    else:
        assert check_fesom_frame(attrs, "data/file.nc") == text


# ---------------------------------------------------------------------------
# FESOM2: a single file, a separate v file
# ---------------------------------------------------------------------------

def _mode_2d(**kw):
    from kelp.core.config import ModeConfig
    return ModeConfig(Fdrift2D=True, Fdrift3D=False, **kw)


def _single_file(tmp_path):
    """The 2-D case on disk (u = 0.3 m/s east on 128 elements, ten hourly
    records): ``vel.nc`` with u, v and ssh."""
    from tests._stats_synth import case_2d_config
    cfg = case_2d_config(tmp_path)
    return Path(cfg.data.ncinput)


def test_fesom2_single_file_frame(tmp_path):
    """A single FESOM2 file with (0, -1) is refused at open with the exact
    message naming the file; (-1, -1) opens with u and v as before; a
    separate v file (``data.ncinput_v``) with (0, -1) next to a geographic u
    file is refused naming the v file.

    Mutant: the rule only in the multi-year branch -> red (the single file
    opens)."""
    from kelp.readers.fesom2 import Fesom2Reader
    nc = _single_file(tmp_path / "a")
    _set_frame(nc, 0, -1)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(nc), mode_cfg=_mode_2d())
    assert str(exc.value) == _refusal(str(nc), -1)

    nc = _set_frame(_single_file(tmp_path / "b"), -1, -1)
    ds = Fesom2Reader.open_dataset(str(nc), mode_cfg=_mode_2d())
    assert {"u", "v"} <= set(ds.data_vars)
    np.testing.assert_array_equal(ds["u"].values, 0.3)
    ds.close()

    # u alone in one file, v in another (data.ncinput_v)
    with xr.open_dataset(nc) as both:
        both = both.load()
    up, vp = tmp_path / "u_only.nc", tmp_path / "v_only.nc"
    both.drop_vars("v").to_netcdf(up)
    both[["v"]].to_netcdf(vp)
    _set_frame(up, -1, -1)
    _set_frame(vp, 0, -1)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(up), v_path=str(vp), mode_cfg=_mode_2d())
    assert str(exc.value) == _refusal(str(vp), -1)


# ---------------------------------------------------------------------------
# FESOM2: the multi-year layout
# ---------------------------------------------------------------------------

def _yearly_mode(**kw):
    base = dict(Fdrift3D=False, var_u="u", var_v="v", var_w=None,
                var_eta=None, sample_vars=None, max_levels=None,
                sigma_layer=None)
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("var", ["u", "v"])
def test_fesom2_yearly_one_rotated_file_refused(tmp_path, var):
    """Yearly ``u.fesom.2005.nc``, ``u.fesom.2006.nc`` and the same for v, all
    (-1, -1) but the 2006 file of ``var`` with (0, -1): refused naming that
    file.  All four (-1, -1): the merged dataset opens with 2 x 3 daily
    records.

    Mutant: the header read of each yearly file left out, so the rule
    could only see the extracted variable of ``open_mfdataset`` -> red (its
    global attributes are gone, the run is accepted)."""
    from kelp.readers.fesom2 import Fesom2Reader

    def _family(d, rotated):
        d.mkdir()
        for v in ("u", "v"):
            write_multiyear(d, v, {2005: 3, 2006: 3}, node_layout=False,
                            vertical=None)
            for year in (2005, 2006):
                _set_frame(d / f"{v}.fesom.{year}.nc", -1, -1)
        if rotated:
            _set_frame(d / f"{var}.fesom.2006.nc", 0, -1)
        return d

    d = _family(tmp_path / "geo", False)
    ds = Fesom2Reader.open_dataset(str(d), mode_cfg=_yearly_mode())
    assert ds.sizes["time"] == 6 and {"u", "v"} <= set(ds.data_vars)
    ds.close()

    d = _family(tmp_path / "rot", True)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(d), mode_cfg=_yearly_mode())
    assert str(exc.value) == _refusal(str(d / f"{var}.fesom.2006.nc"), -1)


def test_fesom2_rotated_scalar_file_ignored(tmp_path):
    """A ``temp`` yearly file with (0, -1) next to geographic u and v (a
    sampled scalar): accepted, temperature is not a vector.

    Mutant: the rule on every variable of the assembled family -> red (the
    temperature file is refused)."""
    from kelp.readers.fesom2 import Fesom2Reader
    for v in ("u", "v", "temp"):
        write_multiyear(tmp_path, v, {2005: 3}, node_layout=False,
                        vertical=None)
    _set_frame(tmp_path / "u.fesom.2005.nc", -1, -1)
    _set_frame(tmp_path / "v.fesom.2005.nc", -1, -1)
    _set_frame(tmp_path / "temp.fesom.2005.nc", 0, -1)
    ds = Fesom2Reader.open_dataset(
        str(tmp_path), mode_cfg=_yearly_mode(sample_vars=["temp"]))
    assert {"u", "v", "temp"} <= set(ds.data_vars)
    ds.close()


# ---------------------------------------------------------------------------
# FESOM2: the u*/v* directory fallback
# ---------------------------------------------------------------------------

def _pair_dir(tmp_path, auto_u, force_u, auto_v, force_v):
    """A directory outside the yearly layout: ``u_2005.nc`` and ``v_2005.nc``
    (one variable each, three daily records on two elements)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    t = xr.Variable("time", np.arange(3) * 86400.0,
                    {"units": "seconds since 2005-01-01", "calendar": "standard"})
    for name, value, a, f in (("u", 0.2, auto_u, force_u),
                              ("v", 0.0, auto_v, force_v)):
        p = tmp_path / f"{name}_2005.nc"
        xr.Dataset({name: (("time", "elem"), np.full((3, 2), value))},
                   coords={"time": t}).to_netcdf(p)
        _set_frame(p, a, f)
    return tmp_path


def test_broad_directory_fallback_frame(tmp_path):
    """The ``u*``/``v*`` globs of a directory outside the yearly layout: a u
    file with (0, -1) is refused naming it, a v file with (0, 1) is refused
    naming it, both (-1, -1) open with u and v as before.

    Mutant: the rule only in the yearly and single-file branches -> red (the
    fallback opens the rotated files)."""
    from kelp.readers.fesom2 import Fesom2Reader
    d = _pair_dir(tmp_path / "ok", -1, -1, -1, -1)
    ds = Fesom2Reader.open_dataset(str(d), mode_cfg=_mode_2d())
    assert set(ds.data_vars) == {"u", "v"}
    np.testing.assert_array_equal(ds["u"].values, 0.2)
    ds.close()

    d = _pair_dir(tmp_path / "u_rot", 0, -1, -1, -1)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(d), mode_cfg=_mode_2d())
    assert str(exc.value) == _refusal(str(d / "u_2005.nc"), -1)

    d = _pair_dir(tmp_path / "v_rot", -1, -1, 0, 1)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(d), mode_cfg=_mode_2d())
    assert str(exc.value) == _refusal(str(d / "v_2005.nc"), 1)


# ---------------------------------------------------------------------------
# HEALPix: the main store and a separate v store
# ---------------------------------------------------------------------------

def _healpix_stores(tmp_path, main_frame, v_frame=None):
    """A 2-D HEALPix run's stores (nside 4, u = 0.4 m/s east, v = 0, land
    north of 60 N): ``main.nc`` with u and v, or, when ``v_frame`` is given,
    ``main.nc`` with u alone and ``vst.nc`` with v.  ``*_frame`` is the
    (autorotate, force_rotation) pair written as global attributes, or
    ``None`` for no attribute."""
    pytest.importorskip("healpy")
    from tests.test_healpix_reader import _make_uv_store
    tmp_path.mkdir(parents=True, exist_ok=True)
    full = _make_uv_store(tmp_path / "full.nc")
    with xr.open_dataset(full) as src:
        ds = src.load()
    main = tmp_path / "main.nc"
    if v_frame is None:
        ds.to_netcdf(main)
    else:
        ds.drop_vars("avg_von").to_netcdf(main)
        vst = tmp_path / "vst.nc"
        ds[["avg_von", "crs"]].to_netcdf(vst)
        if v_frame != (None, None):
            _set_frame(vst, *v_frame)
    if main_frame != (None, None):
        _set_frame(main, *main_frame)
    return main, (tmp_path / "vst.nc" if v_frame is not None else None)


def _healpix_open_and_prepare(main, vst=None):
    """Open the stores as a 2-D run does (``_open_run_dataset``) and run the
    reader hook with the run's mode (``_prepare_dataset``)."""
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig,
                                  ModeConfig, NumericsConfig, TimeConfig)
    from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=True, Fdrift3D=False, sigma_layer=0),
        numerics=NumericsConfig(dt=3600.0, uv_interp="barycentric"),
        mesh=MeshConfig(type="healpix", meshpath=str(main)),
        data=DataConfig(ncinput=str(main), ncinput_v=str(vst) if vst else "",
                        inicloud="", output_path="", time_averaging="instant"),
        time=TimeConfig(start_time_idx=0, n_steps=1))
    reader = get_reader("healpix")
    mesh = reader.load_mesh(cfg.mesh)
    ds = _open_run_dataset(reader, mesh, cfg)
    try:
        _prepare_dataset(reader, mesh, ds, cfg.mode)
    finally:
        ds.close()


def test_healpix_frame_main_and_v_store(tmp_path):
    """A HEALPix store remapped from FESOM2 keeps the FESOM attributes: the
    main store with (-1, -1) is accepted, with (0, -1) refused by the reader
    hook naming the store; a separate v store with (0, -1) next to a
    geographic main store is refused naming the v store; stores without
    FESOM attributes (DestinE) are accepted.

    Mutant: the rule only in the fesom2 reader -> red (the HEALPix stores
    are accepted)."""
    import kelp.readers.healpix as hx
    hx._WARNED.clear()
    main, _ = _healpix_stores(tmp_path / "geo", (-1, -1))
    _healpix_open_and_prepare(main)

    main, _ = _healpix_stores(tmp_path / "none", (None, None))
    _healpix_open_and_prepare(main)

    main, _ = _healpix_stores(tmp_path / "rot", (0, -1))
    with pytest.raises(ValueError) as exc:
        _healpix_open_and_prepare(main)
    assert str(exc.value) == _refusal(str(main), -1)

    main, vst = _healpix_stores(tmp_path / "vrot", (-1, -1), (0, -1))
    with pytest.raises(ValueError) as exc:
        _healpix_open_and_prepare(main, vst)
    assert str(exc.value) == _refusal(str(vst), -1)

    main, vst = _healpix_stores(tmp_path / "vnone", (None, None), (None, None))
    _healpix_open_and_prepare(main, vst)


# ---------------------------------------------------------------------------
# kelp info
# ---------------------------------------------------------------------------

#: ``kelp info`` on the 2-D FESOM2 case with (-1, -1); the folder is
#: ``<TMP>`` and every timing ``(Xs)``.  The rule only reads the attributes,
#: so the text is the one printed before the rule existed.
_INFO_TEXT = """\
Config: <TMP>/config.yaml
  Mesh type: fesom2
  Mesh path: <TMP>/fesom.mesh.diag.nc
  Data path: <TMP>/vel.nc
  Reading mesh from fesom.mesh.diag.nc ...
    81 nodes  (Xs)
    128 elements  (Xs)
    node_to_elems precomputed (max_conn=6)  (Xs)
    element areas: from file (elem_area)
    element bottoms: not declared (no nlevels or zbar_e_bottom in the file, or no levels)
    Computing element centres ...
    done  (Xs)
    Building spatial index for 81 nodes ...
    Spatial index ready  (Xs)
  Mesh stats:
    nodes:    81
    elements: 128
    sigma:    3 interfaces (zlevel)
    grid hash: cell 0.8889 deg by occupancy/exact (legacy 0.8889): window median 24 / p95 36 nodes (legacy 24 / 36), empty 0.0 %, widening 0.0 % (legacy 0.0 %), scan cost 53 vs 53 nodes/query, far_rows 4, 128 centres — keep the legacy cell: the cheapest eligible candidate 0.3143 deg predicts only 1.62x (< 2.75x) on the scan cost (32.8 vs 53.1 nodes/query)
  Velocity:          u = u, v = v (vel.nc)
  Time range: 10 steps
    2001-01-31T00:00:00.000000000  →  2001-01-31T09:00:00.000000000
  Seeds:             6, of them 0 outside the mesh
  Run:               2001-01-31 00:00:00 -> 2001-01-31 08:00:00, 8 steps; records at their stamps (instant)
"""


def test_ocean_run_kelp_info_unchanged(tmp_path, capsys):
    """``kelp info`` on an ocean run (2-D FESOM2 case) whose file carries
    (-1, -1) prints exactly the text it printed before the rule (and, since, the
    ``Seeds:`` and ``Run:`` lines); with
    (0, -1) it exits with status 1 and one ``error:`` line naming the file.

    Mutant: a frame summary line printed for every run -> red (the text
    differs); the rule not run -> red (exit 0 on the rotated file)."""
    from kelp.cli.main import main
    from tests._stats_synth import case_2d_yaml
    tmp = tmp_path / "geo"
    cfg = case_2d_yaml(tmp)
    _set_frame(tmp / "vel.nc", -1, -1)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg)])
    assert rc == 0
    text = re.sub(r"\(\d+\.\d+s\)", "(Xs)", buf.getvalue().replace(str(tmp), "<TMP>"))
    assert text == _INFO_TEXT

    tmp = tmp_path / "rot"
    cfg = case_2d_yaml(tmp)
    _set_frame(tmp / "vel.nc", 0, -1)
    capsys.readouterr()
    assert main(["info", str(cfg)]) == 1
    err = capsys.readouterr().err
    assert err == (f"error: could not open dataset {str(tmp / 'vel.nc')!r}: "
                   f"{_refusal(str(tmp / 'vel.nc'), -1)}\n")


# ---------------------------------------------------------------------------
# NEMO
# ---------------------------------------------------------------------------

def test_nemo_not_checked(tmp_path):
    """NEMO output has no FESOM vector frame: a NEMO C-grid case (9 x 9 F
    points, uniform eastward faces) whose grid files carry (0, -1) opens and
    passes the reader hook as a run opens it.

    Mutant: the rule run on every file the NEMO reader opens (in
    ``readers/nemo/reader.py:_open_nemo``) -> red (the grid files are
    refused)."""
    from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader
    from tests.test_nemo_cgrid import _cfg, _write
    ny = nx = 9
    tmask = np.zeros((ny, nx))
    tmask[1:ny - 1, 1:nx - 1] = 1.0
    u = np.full((ny, nx), 0.1)
    v = np.zeros((ny, nx))
    gt, mm = _write(tmp_path, ny, nx, 0.0, tmask, u, v)
    for name in ("EXP_grid_T.nc", "EXP_grid_U.nc", "EXP_grid_V.nc"):
        _set_frame(tmp_path / name, 0, -1)
    cfg, _ = _cfg(tmp_path, gt, mm, [(0.4, 0.4)], 1)
    reader = get_reader("nemo")
    mesh = reader.load_mesh(cfg.mesh)
    ds = _open_run_dataset(reader, mesh, cfg)
    try:
        _prepare_dataset(reader, mesh, ds, cfg.mode)
        assert "time" in ds.dims
    finally:
        ds.close()
