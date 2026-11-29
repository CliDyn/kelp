"""Tests of ``utils/reconstruct_w_healpix.py`` on synthetic HEALPix stores.

The driver of the HEALPix w reconstruction: it reads layer u, v and the
sea-surface height of a store in the DestinE layout
(``tests/_healpix_w_synth.py``) and writes ``avg_wo (time, level_w, cell)``
positive up, with the source's time axis, record by record, resumable.

- the output layout the KELP reader relies on (int32 ``level_w``, the
  exact source time axis, ``crs``, the flags, the attributes);
- d(zos)/dt centred inside the store and one-sided at its two ends;
- ``time_range``, resume by the flags, a record killed between its two
  writes, a re-run with other settings refused;
- source flags (0 and NaN = not filled) in the store that holds the
  variable; the refused inputs and config values;
- the same w from a padded store, a noleap calendar and split stores.

Synthetic data only.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys

import numpy as np
import pytest
import yaml

healpy = pytest.importorskip("healpy")
pytest.importorskip("zarr")
import xarray as xr  # noqa: E402

from kelp import __version__ as KELP_VERSION  # noqa: E402
from kelp.readers.healpix import (_find_crs,  # noqa: E402
                                  _open_healpix_store,
                                  _validate_time_axes_match)
from kelp.w_reconstruct_healpix import (build_geometry,  # noqa: E402
                                        coast_ring, pixel_km)
from tests._healpix_w_synth import LEV_W, write_store  # noqa: E402

K = len(LEV_W)
_REPO = pathlib.Path(__file__).resolve().parents[1]


def _load_cli():
    script = _REPO / "utils" / "reconstruct_w_healpix.py"
    spec = importlib.util.spec_from_file_location(
        "reconstruct_w_healpix_cli_u", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cli():
    return _load_cli()


def _cfg(cli, src, out, *, levels=LEV_W, v_path=None, eta_path=None,
         **kw):
    return cli.ReconstructConfig(
        source=cli.SourceConfig(
            path=str(src), v_path=None if v_path is None else str(v_path),
            eta_path=None if eta_path is None else str(eta_path),
            levels=None if levels is None else list(levels)),
        output=cli.OutputConfig(path=str(out)), **kw)


def _yaml(tmp_path, src, out, name="cfg.yaml", **extra):
    raw = {"source": {"path": str(src), "levels": list(LEV_W)},
           "output": {"path": str(out)}}
    for k, v in extra.items():
        if k in ("levels", "v_path", "eta_path", "var_u", "var_v", "var_eta"):
            raw["source"][k] = v
        else:
            raw[k] = v
    p = tmp_path / name
    p.write_text(yaml.safe_dump(raw))
    return p


def _w(out, var="avg_wo"):
    with xr.open_zarr(str(out)) as ds:
        return np.asarray(ds[var].values)


def _flags(out, var="avg_wo"):
    with xr.open_zarr(str(out)) as ds:
        return np.asarray(ds["filled_" + var].values)


def _split_stores(tmp_path, nside=8, v_edit=None):
    """The plain store split in three: u (main), v, zos."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    main = write_store(tmp_path / "main.zarr", nside=nside, edit=lambda ds:
                       ds.drop_vars(["avg_von", "filled_avg_von",
                                     "avg_zos", "filled_avg_zos"]))

    def _v(ds):
        ds = ds[["avg_von", "filled_avg_von", "crs"]]
        if v_edit is not None:
            ds = v_edit(ds) or ds
        return ds
    vst = write_store(tmp_path / "v.zarr", nside=nside, edit=_v)
    est = write_store(tmp_path / "eta.zarr", nside=nside,
                      edit=lambda ds: ds[["avg_zos", "filled_avg_zos",
                                          "crs"]])
    return main, vst, est


def _assert_same_units(a, b):
    """CF time units equal in meaning: the same unit, the same reference
    instant (xarray writes ``days since 2013-04-14`` for ``... 00:00:00``)."""
    import pandas as pd
    ua, ra = a.split(" since ")
    ub, rb = b.split(" since ")
    assert ua.strip() == ub.strip() and pd.Timestamp(ra) == pd.Timestamp(rb), \
        (a, b)


def _ocean_columns(src, record):
    """(wet surface pixels, deepest wet layer, surface pixels with zos at
    the records of the centred difference) of the synthetic store."""
    with xr.open_zarr(str(src)) as ds:
        u = ds["avg_uoe"].isel(time=record).values[:K - 1]
        v = ds["avg_von"].isel(time=record).values[:K - 1]
        zm = ds["avg_zos"].isel(time=record - 1).values
        zp = ds["avg_zos"].isel(time=record + 1).values
    wet = np.isfinite(u) & np.isfinite(v)
    kb = np.where(wet.any(0), (K - 2) - np.argmax(wet[::-1], axis=0), -1)
    surf = wet[0] & np.isfinite(zm) & np.isfinite(zp)
    return wet[0], kb, surf


# ---------------------------------------------------------------------------
# the builder
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nside", [8, 16])
def test_synth_store_has_gap_columns(tmp_path, nside):
    src = write_store(tmp_path / "s.zarr", nside=nside)
    wet0, kb, surf = _ocean_columns(src, 1)
    gap = wet0 & ~surf
    assert gap.sum() >= 3
    assert kb[wet0].min() >= 1 and kb[wet0].max() <= K - 2
    with xr.open_zarr(str(src)) as ds:
        assert ds["avg_uoe"].dims == ("time", "level", "cell")
        assert ds.sizes["level"] == K - 1 and ds["level"].dtype == np.int32
        assert _find_crs(ds) == (nside, "nest")


# ---------------------------------------------------------------------------
# output layout
# ---------------------------------------------------------------------------

def test_output_layout(tmp_path, cli):
    src = write_store(tmp_path / "src.zarr", nside=8)
    out = tmp_path / "w.zarr"
    rep = cli.run(_cfg(cli, src, out))
    assert rep.written == [0, 1, 2] and rep.skipped == []
    assert pathlib.Path(rep.output) == out.resolve()

    with xr.open_zarr(str(out)) as o:
        w = o["avg_wo"]
        assert w.dims == ("time", "level_w", "cell")
        assert w.dtype == np.float32 and w.shape == (3, K, 768)
        assert w.encoding["chunks"] == (1, 1, 64)
        assert o["level_w"].dtype == np.int32
        assert o["level_w"].values.tolist() == list(range(1, K + 1))
        assert "level_w_depth" in o.coords
        assert o["level_w_depth"].values.tolist() == LEV_W
        assert o["level_w_depth"].dims == ("level_w",)
        assert w.attrs["units"] == "m s-1"
        assert w.attrs["positive"] == "up"
        assert w.attrs["standard_name"] == "upward_sea_water_velocity"
        assert w.attrs["long_name"] == ("vertical velocity from continuity "
                                        "(offline reconstruction)")
        f = o["filled_avg_wo"]
        assert f.dtype == np.float32 and f.values.tolist() == [1, 1, 1]
        a = o.attrs
        assert a["tool"] == "reconstruct_w_healpix 1.0"
        assert a["kelp_version"] == KELP_VERSION
        assert "top-down continuity" in a["method"]
        assert "least-squares" in a["method"]
        assert a["filter"] == "none" and a["filter_passes"] == 0
        assert a["filter_sigma_km"] == "none"
        assert a["coastal_fill"] is True
        assert "w = 0" in a["bed"]
        assert a["ssh_tendency"] == (
            "centred over the neighbouring records; one-sided at the first "
            "and last record of the store")
        assert a["earth_radius_m"] == 6371000.0
        assert a["source"] == str(src.resolve())
        assert a["source_v"] == "" and a["source_eta"] == ""
        assert "source.levels" in a["interfaces_source"]
        assert len(a["caveats"]) > 200
        wv = w.values
        crs_out = dict(o["crs"].attrs)
    with xr.open_zarr(str(src)) as s:
        assert crs_out == dict(s["crs"].attrs)

    # the reader's exact-axis check, through the reader's own open
    s, o = _open_healpix_store(str(src)), _open_healpix_store(str(out))
    try:
        _validate_time_axes_match(s, o, "w store")
        assert _find_crs(o) == _find_crs(s) == (8, "nest")
    finally:
        s.close()
        o.close()
    # ... and the axis on disk is the source's: values, units, calendar
    s = xr.open_zarr(str(src), decode_times=False)
    o = xr.open_zarr(str(out), decode_times=False)
    try:
        assert np.array_equal(o["time"].values, s["time"].values)
        assert o["time"].dtype == s["time"].dtype
        assert o["time"].attrs.get("calendar") == s["time"].attrs.get(
            "calendar")
        _assert_same_units(o["time"].attrs["units"], s["time"].attrs["units"])
    finally:
        s.close()
        o.close()

    # every column a finite prefix (the reader's gate), values somewhere
    fin = np.isfinite(wv)
    nfin = fin.sum(1)
    prefix = np.arange(K)[None, :, None] < nfin[:, None, :]
    assert np.array_equal(fin, prefix)
    assert fin.any() and np.nanmax(np.abs(wv)) > 0


def test_end_records_one_sided(tmp_path, cli):
    # zos = 0.01 t x: d(zos)/dt the same at every record, centred or not
    src = write_store(tmp_path / "src.zarr", nside=8)
    out = tmp_path / "w.zarr"
    cli.run(_cfg(cli, src, out))
    w = _w(out)
    wet0, kb, surf = _ocean_columns(src, 1)
    x = healpy.pix2vec(8, np.arange(768), nest=True)[0]
    assert np.isfinite(w[:, 0, surf]).all()
    for t in (0, 2):
        assert np.array_equal(w[t, 0], w[1, 0], equal_nan=True), t
    # open sea away from the coast: the surface value is d(zos)/dt itself
    with xr.open_zarr(str(src)) as ds:
        z1 = ds["avg_zos"].isel(time=1).values.astype(np.float64)
    ring = coast_ring(wet0, build_geometry(8))
    sea = surf & ~ring
    assert sea.sum() > 100
    np.testing.assert_array_equal(
        w[1, 0, sea], (z1[sea] / 86400.0).astype(np.float32))
    assert np.allclose(w[1, 0, sea], 0.01 * x[sea] / 86400.0, rtol=1e-6)


# ---------------------------------------------------------------------------
# time range, resume, crash, settings
# ---------------------------------------------------------------------------

def _counting(cli, monkeypatch):
    calls = []
    orig = cli.reconstruct_w_record

    def counted(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(cli, "reconstruct_w_record", counted)
    return calls


def test_time_range_and_resume(tmp_path, cli, monkeypatch):
    src = write_store(tmp_path / "src.zarr", nside=8)
    out = tmp_path / "w.zarr"
    rep = cli.run(_cfg(cli, src, out, time_range=[0, 2]))
    assert rep.written == [0, 1]
    assert _flags(out).tolist() == [1, 1, 0]
    assert np.isnan(_w(out)[2]).all()

    calls = _counting(cli, monkeypatch)
    rep = cli.run(_cfg(cli, src, out))
    assert len(calls) == 1 and rep.written == [2]
    assert _flags(out).tolist() == [1, 1, 1]
    # a re-run with everything done computes nothing
    rep = cli.run(_cfg(cli, src, out))
    assert len(calls) == 1 and rep.written == []

    full = tmp_path / "full.zarr"
    cli.run(_cfg(cli, src, full))
    assert np.array_equal(_w(out), _w(full), equal_nan=True)


def test_time_range_stop_clipped_and_start_beyond_refused(tmp_path, cli):
    src = write_store(tmp_path / "src.zarr", nside=8)
    out = tmp_path / "w.zarr"
    rep = cli.run(_cfg(cli, src, out, time_range=[1, 99]))
    assert rep.written == [1, 2]
    with pytest.raises(ValueError, match="time_range"):
        cli.run(_cfg(cli, src, tmp_path / "w2.zarr", time_range=[3, 5]))


def test_crash_mid_record_is_recomputed(tmp_path, cli, monkeypatch):
    # the process dies between the two writes of record 1 (data, flag)
    src = write_store(tmp_path / "src.zarr", nside=8)
    out = tmp_path / "w.zarr"
    orig = cli._write_region
    seen = []

    def dying(path, name, dims, values, t):
        if t == 1:
            seen.append(name)
            if len(seen) == 2:
                raise RuntimeError("killed")
        return orig(path, name, dims, values, t)
    monkeypatch.setattr(cli, "_write_region", dying)
    with pytest.raises(RuntimeError, match="killed"):
        cli.run(_cfg(cli, src, out))
    assert seen == ["avg_wo", "filled_avg_wo"]     # data first, then flag
    assert _flags(out).tolist() == [1, 0, 0]
    assert np.isfinite(_w(out)[1]).any()            # the data write landed

    monkeypatch.setattr(cli, "_write_region", orig)
    calls = _counting(cli, monkeypatch)
    rep = cli.run(_cfg(cli, src, out))
    assert rep.written == [1, 2] and len(calls) == 2
    assert _flags(out).tolist() == [1, 1, 1]
    full = tmp_path / "full.zarr"
    cli.run(_cfg(cli, src, full))
    assert np.array_equal(_w(out), _w(full), equal_nan=True)


def test_existing_output_with_other_settings_refused(tmp_path, cli):
    src = write_store(tmp_path / "src.zarr", nside=8)
    out = tmp_path / "w.zarr"
    cli.run(_cfg(cli, src, out, time_range=[0, 1]))
    before = _w(out)
    other = list(LEV_W[:-1]) + [800.0]
    copy = tmp_path / "copy.zarr"
    shutil.copytree(src, copy)
    cases = [(dict(filter_sigma_km=2.0 * pixel_km(8)), "filter"),
             (dict(bed_zero=False), "bed"),
             (dict(coastal_fill=False), "coastal_fill"),
             (dict(levels=other), "level_w_depth")]
    for kw, match in cases:
        with pytest.raises(ValueError, match=match):
            cli.run(_cfg(cli, src, out, **kw))
    with pytest.raises(ValueError, match=r"\bsource = "):
        cli.run(_cfg(cli, copy, out))
    with pytest.raises(ValueError, match="avg_wo2|var_w"):
        cli.run(cli.ReconstructConfig(
            source=cli.SourceConfig(path=str(src), levels=list(LEV_W)),
            output=cli.OutputConfig(path=str(out), var_w="avg_wo2")))
    assert _flags(out).tolist() == [1, 0, 0]
    assert np.array_equal(_w(out), before, equal_nan=True)


# ---------------------------------------------------------------------------
# source flags
# ---------------------------------------------------------------------------

def _set_flag(name, record, value):
    def edit(ds):
        f = ds["filled_" + name].values.copy()
        f[record] = value
        ds["filled_" + name] = ("time", f)
    return edit


@pytest.mark.parametrize("case, edit, skipped, var", [
    ("u_zero", _set_flag("avg_uoe", 1, 0.0), [1], "avg_uoe"),
    ("u_nan", _set_flag("avg_uoe", 1, np.nan), [1], "avg_uoe"),
    ("v_nan", _set_flag("avg_von", 0, np.nan), [0], "avg_von"),
    ("zos_last", _set_flag("avg_zos", 2, 0.0), [1, 2], "avg_zos"),
])
def test_unfilled_input_record_skipped(tmp_path, cli, case, edit, skipped,
                                       var):
    src = write_store(tmp_path / "src.zarr", nside=8, edit=edit)
    out = tmp_path / "w.zarr"
    with pytest.warns(RuntimeWarning, match="skipped"):
        rep = cli.run(_cfg(cli, src, out))
    assert [t for t, _ in rep.skipped] == skipped
    assert all(var in why for _, why in rep.skipped)
    assert rep.written == [t for t in range(3) if t not in skipped]
    assert _flags(out).tolist() == [0 if t in skipped else 1
                                    for t in range(3)]
    w = _w(out)
    assert all(np.isnan(w[t]).all() for t in skipped)

    cfg_path = _yaml(tmp_path, src, tmp_path / "w_main.zarr")
    with pytest.warns(RuntimeWarning, match="skipped"):
        assert cli.main([str(cfg_path)]) == 2


def test_flags_read_from_the_store_of_each_variable(tmp_path, cli):
    main, vst, est = _split_stores(tmp_path)
    # the main store carries an unfilled v flag that is not the v used
    m2 = write_store(tmp_path / "main2.zarr", nside=8, edit=lambda ds: (
        _set_flag("avg_von", 1, 0.0)(ds),
        ds.drop_vars(["avg_zos", "filled_avg_zos"]))[1])
    rep = cli.run(_cfg(cli, m2, tmp_path / "a.zarr", v_path=vst,
                       eta_path=est))
    assert rep.written == [0, 1, 2] and rep.skipped == []
    # the v store's own flag counts
    _, vst2, _ = _split_stores(tmp_path / "b", v_edit=lambda ds: (
        _set_flag("avg_von", 1, np.nan)(ds), ds)[1])
    with pytest.warns(RuntimeWarning, match="skipped"):
        rep = cli.run(_cfg(cli, main, tmp_path / "b.zarr", v_path=vst2,
                           eta_path=est))
    assert [t for t, _ in rep.skipped] == [1]


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _add(name, dims, values_fn):
    def edit(ds):
        ds[name] = (dims, values_fn(ds))
    return edit


def _ring(ds):
    ds["crs"].attrs["healpix_order"] = "ring"


def _last_plane_data(ds):
    u = ds["avg_uoe"].values.copy()
    u[1, -1, 5] = 0.1
    ds["avg_uoe"] = (ds["avg_uoe"].dims, u)


_REFUSALS = {
    "extract": (dict(edit=_add("healpix_index", ("cell",),
                               lambda ds: np.arange(ds.sizes["cell"]))),
                {}, "extract"),
    "ring": (dict(edit=_ring), {}, "(?i)ring"),
    "table_not_at_surface": ({}, dict(levels=[5.0] + LEV_W[1:]),
                             "sea surface"),
    "table_conflict": (dict(edit=_add("level_interfaces_m",
                                      ("level_interface",),
                                      lambda ds: np.array(LEV_W[:-1]
                                                          + [800.0]))),
                       {}, "level_interfaces_m"),
    "u_axis_K_plus_1": ({}, dict(levels=LEV_W[:-2]), "entries"),
    "u_last_plane_with_data": (dict(pad=True, edit=_last_plane_data), {},
                               "last level"),
    "unknown_key": ({}, dict(filter_sigma=13), "filter_sigma"),
    "one_record": (dict(n_records=1), {}, "record"),
    "width_below_one_pass": ({}, dict(filter_sigma_km=0.4 * pixel_km(8)),
                             "pass"),
}


@pytest.mark.parametrize("case", list(_REFUSALS))
def test_refusals(tmp_path, cli, case):
    store_kw, cfg_kw, match = _REFUSALS[case]
    src = write_store(tmp_path / "src.zarr", nside=8, **store_kw)
    out = tmp_path / "w.zarr"
    cfg_path = _yaml(tmp_path, src, out, **cfg_kw)
    with pytest.raises(ValueError, match=match):
        cli.run(cli.load_config(cfg_path))
    if case != "u_last_plane_with_data":    # refused at its record's read
        assert not out.exists()
    assert cli.main([str(cfg_path)]) == 1


def _shift_time(ds):
    return ds.assign_coords(time=ds["time"].values + np.timedelta64(1, "D"))


@pytest.mark.parametrize("which, edit, match", [
    ("v", _ring, "(?i)ring"),
    ("v", _add("healpix_index", ("cell",),
               lambda ds: np.arange(ds.sizes["cell"])), "extract"),
    ("eta", _shift_time, "timestamps differ"),
])
def test_split_store_refusals(tmp_path, cli, monkeypatch, which, edit,
                              match):
    main, vst, est = _split_stores(tmp_path)
    bad = write_store(tmp_path / "bad.zarr", nside=8, edit=edit)
    if which == "v":
        vst = bad
    else:
        est = bad
    opened = []
    orig = cli._open_healpix_store

    def recording(path):
        ds = orig(path)
        opened.append(ds)
        return ds
    monkeypatch.setattr(cli, "_open_healpix_store", recording)
    with pytest.raises(ValueError, match=match):
        cli.run(_cfg(cli, main, tmp_path / "w.zarr", v_path=vst,
                     eta_path=est))
    assert len(opened) >= 2
    assert all(ds._close is None for ds in opened)   # every store closed


def test_split_store_other_nside_refused(tmp_path, cli):
    main, vst, est = _split_stores(tmp_path)
    est16 = write_store(tmp_path / "eta16.zarr", nside=16,
                        edit=lambda ds: ds[["avg_zos", "filled_avg_zos",
                                            "crs"]])
    with pytest.raises(ValueError, match="nside"):
        cli.run(_cfg(cli, main, tmp_path / "w.zarr", v_path=vst,
                     eta_path=est16))


@pytest.mark.parametrize("key, value", [
    ("filter_sigma_km", True), ("filter_sigma_km", float("nan")),
    ("filter_sigma_km", float("inf")), ("filter_sigma_km", 0.0),
    ("filter_sigma_km", -13.0), ("filter_sigma_km", "13"),
    ("time_range", [2, 1]), ("time_range", [1, 1]), ("time_range", [-1, 2]),
    ("time_range", [0]), ("time_range", [0, 1.5]), ("time_range", [0, True]),
    ("time_range", "0:2"),
    ("coastal_fill", "yes"), ("bed_zero", 1),
])
def test_load_config_refuses_bad_values(tmp_path, cli, key, value):
    cfg_path = _yaml(tmp_path, "src.zarr", "w.zarr", **{key: value})
    with pytest.raises(ValueError, match=key):
        cli.load_config(cfg_path)


def test_load_config_unknown_nested_keys(tmp_path, cli):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"source": {"path": "s.zarr", "lvls": [0]},
                                 "output": {"path": "w.zarr", "fmt": "x"}}))
    with pytest.raises(ValueError, match="lvls"):
        cli.load_config(p)
    p.write_text(yaml.safe_dump({"source": {"path": "s.zarr"},
                                 "output": {"path": "w.zarr", "fmt": "x"}}))
    with pytest.raises(ValueError, match="fmt"):
        cli.load_config(p)


def test_example_config_loads(cli):
    cfg = cli.load_config(_REPO / "utils"
                          / "reconstruct_w_healpix.example.yaml")
    assert cfg.filter_sigma_km is None and cfg.time_range is None
    assert cfg.coastal_fill is True and cfg.bed_zero is True
    assert cfg.output.var_w == "avg_wo"
    assert not pathlib.Path(cfg.source.path).is_absolute()
    assert not pathlib.Path(cfg.output.path).is_absolute()


# ---------------------------------------------------------------------------
# layouts (Review Focus 4, 5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["padded", "noleap", "split"])
def test_layouts(tmp_path, cli, layout):
    plain = write_store(tmp_path / "plain.zarr", nside=8)
    cli.run(_cfg(cli, plain, tmp_path / "plain_w.zarr"))
    ref = _w(tmp_path / "plain_w.zarr")
    out = tmp_path / "w.zarr"
    if layout == "padded":
        src = write_store(tmp_path / "src.zarr", nside=8, pad=True)
        with xr.open_zarr(str(src)) as ds:
            assert ds.sizes["level"] == K
        cli.run(_cfg(cli, src, out))
    elif layout == "noleap":
        src = write_store(tmp_path / "src.zarr", nside=8, calendar="noleap")
        cli.run(_cfg(cli, src, out))
        s, o = _open_healpix_store(str(src)), _open_healpix_store(str(out))
        try:
            assert o["time"].values[0].calendar == "noleap"
            _validate_time_axes_match(s, o, "w store")
        finally:
            s.close()
            o.close()
        s = xr.open_zarr(str(src), decode_times=False)
        o = xr.open_zarr(str(out), decode_times=False)
        try:
            assert np.array_equal(o["time"].values, s["time"].values)
            assert o["time"].dtype == s["time"].dtype
            assert o["time"].attrs["calendar"] == "noleap"
            _assert_same_units(o["time"].attrs["units"],
                               "days since 2013-01-01")
        finally:
            s.close()
            o.close()
    else:
        src, vst, est = _split_stores(tmp_path)
        rep = cli.run(_cfg(cli, src, out, v_path=vst, eta_path=est))
        with xr.open_zarr(str(out)) as o:
            assert o.attrs["source_v"] == str(vst.resolve())
            assert o.attrs["source_eta"] == str(est.resolve())
        assert rep.written == [0, 1, 2]
    assert np.array_equal(_w(out), ref, equal_nan=True)


# ---------------------------------------------------------------------------
# the frozen reference (Task 4)
# ---------------------------------------------------------------------------

#: w of record 1 of ``write_store(nside=16, ssh_gap=True)``, computed by the
#: reference implementation the tool was ported from (2026-11), unfiltered
#: and with sigma 2 px (10 passes); the recipe sets w = 0 at the bed
#: interface of every ocean column
_REFERENCE = _REPO / "tests" / "data" / "healpix_w_reference.npz"


@pytest.mark.parametrize("key, sigma_px", [("w_nofilter", None),
                                           ("w_sigma2", 2.0)])
def test_matches_reference_implementation(tmp_path, cli, key, sigma_px):
    ref_file = np.load(_REFERENCE)
    assert int(ref_file["nside"]) == 16 and int(ref_file["record"]) == 1
    assert ref_file["levels"].tolist() == LEV_W
    ref = ref_file[key]
    assert ref.shape == (K, 3072) and ref.dtype == np.float32

    src = write_store(tmp_path / "src.zarr", nside=16, ssh_gap=True)
    out = tmp_path / "w.zarr"
    km = None if sigma_px is None else sigma_px * pixel_km(16)
    cli.run(_cfg(cli, src, out, time_range=[1, 2], filter_sigma_km=km,
                 coastal_fill=True, bed_zero=True))
    with xr.open_zarr(str(out)) as o:
        tool = np.asarray(o["avg_wo"].isel(time=1).values)
        passes = o.attrs["filter_passes"]
    assert passes == (0 if sigma_px is None else int(ref_file["n_passes"]))

    # 1) where both are finite: the same w to 1e-5 of its maximum (the port
    #    keeps the divergence in float64, the reference rounds it to float32)
    both = np.isfinite(tool) & np.isfinite(ref)
    scale = np.nanmax(np.abs(ref))
    assert both.sum() > 1000 and scale > 0
    err = np.max(np.abs(tool[both].astype(np.float64)
                        - ref[both].astype(np.float64)))
    assert err <= 1e-5 * scale, (err, scale)
    # 2) NaN in the tool, finite in the reference: exactly the bed
    #    interfaces of the wet columns without zos, where the reference
    #    has 0 under an empty column (the port leaves the column empty)
    wet0, kb, surf = _ocean_columns(src, 1)
    gap = np.flatnonzero(wet0 & ~surf)
    assert gap.size >= 3
    expect = np.zeros((K, 3072), dtype=bool)
    expect[kb[gap] + 1, gap] = True
    only_ref = np.isnan(tool) & np.isfinite(ref)
    assert np.array_equal(only_ref, expect)
    assert (ref[expect] == 0.0).all()
    # 3) no other difference in finiteness
    assert not (np.isfinite(tool) & np.isnan(ref)).any()


# ---------------------------------------------------------------------------
# round trip: the tool's store runs in KELP (Task 6)
# ---------------------------------------------------------------------------

#: seeds (lon, lat, depth in m) of the round trip: open sea, above the
#: shallowest bed of the synthetic store (60 m); the last one near the wet
#: columns without zos
_RT_SEEDS = [(-30.0, 0.0, 5.0), (-30.0, 0.0, 40.0), (-150.0, 30.0, 15.0),
             (100.0, -40.0, 25.0), (10.0, 50.0, 8.0)]


def test_written_store_runs_in_kelp(tmp_path, cli, capsys):
    """The tool's w store, given to a 3-D run through ``data.ncinput_w``
    (u, v and zos in the main store): the run tracks with w, the reader
    returns the tool's w at the mesh nodes (positive up turned into the
    tracker's positive down, NaN to 0), ``kelp info`` passes.  The store
    has wet columns without zos (``ssh_gap``) among the mesh nodes; the
    tool leaves them all NaN, so the reader's finite-prefix gate (cleared
    first: it runs once per variable per process) passes."""
    import json

    import kelp.readers.healpix as hx
    from kelp.cli.main import main
    from kelp.core.config import MeshConfig, ModeConfig
    from kelp.core.particles import ParticleStatus
    from kelp.readers.healpix import HealpixReader
    from kelp.tracking import run_tracking
    from kelp.writers import load_trajectories
    from tests.test_healpix_vertical_axes import _cfg as run_cfg
    from tests.test_healpix_vertical_axes import _yaml as cfg_yaml

    hx._WARNED.clear()
    src = write_store(tmp_path / "src.zarr", nside=8, ssh_gap=True)
    wst = tmp_path / "w.zarr"
    rep = cli.run(_cfg(cli, src, wst))
    assert rep.written == [0, 1, 2] and rep.skipped == []

    # the configured run: mesh.meshpath = data.ncinput = the source store,
    # data.ncinput_w = the tool's store, barycentric, rk2, two steps
    cfg = run_cfg(tmp_path, src, "RT", levels=LEV_W, sample=(),
                  seeds=_RT_SEEDS, ncinput_w=str(wst))
    assert cfg.mesh.meshpath == cfg.data.ncinput == str(src)
    run_tracking(cfg)
    tr = load_trajectories(str(tmp_path / "traj_RT.nc"))
    assert tr["status"].shape[0] == len(_RT_SEEDS)
    assert (tr["status"] == int(ParticleStatus.ALIVE)).all()
    vw = tr["vel_w"]
    assert np.isfinite(vw).any() and (vw[np.isfinite(vw)] != 0.0).any()
    assert (tr["z"][:, -1] != tr["z"][:, 0]).any()

    # the reader's w = the tool's avg_wo at the mesh nodes, sign turned
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True)
    mesh = HealpixReader.load_mesh(
        MeshConfig(type="healpix", meshpath=str(src), levels=LEV_W),
        mode_cfg=mode)
    ds = HealpixReader.open_dataset(str(src), w_path=str(wst),
                                    mode_cfg=mode)
    try:
        assert json.loads(ds.attrs["healpix_variable_sources"]) == {
            "avg_wo": str(wst)}
        w = HealpixReader.read_velocities(ds, 1, mesh, mode).w
    finally:
        ds.close()
    with xr.open_zarr(str(wst)) as o:
        raw = np.asarray(o["avg_wo"].values)
    nodes = mesh._healpix_data_idx
    expect = -np.nan_to_num(raw[1][:, nodes])
    assert w.shape == expect.shape == (K, nodes.size)
    assert np.array_equal(w.astype(np.float32), expect)
    # not vacuous: w nonzero on most nodes and different from record 0,
    # and wet columns without zos (all NaN in the store, 0 in the read)
    # are tracked nodes
    assert (expect[0] != 0.0).mean() > 0.9
    assert not np.array_equal(raw[0][:, nodes], raw[1][:, nodes],
                              equal_nan=True)
    wet0, _, surf = _ocean_columns(src, 1)
    gap = np.isin(nodes, np.flatnonzero(wet0 & ~surf))
    assert gap.sum() >= 3
    assert np.isnan(raw[1][:, nodes[gap]]).all()
    assert (w[:, gap] == 0.0).all()

    # kelp info on the same config
    path = cfg_yaml(tmp_path, cfg)
    capsys.readouterr()
    assert main(["info", str(path)]) == 0
    out = capsys.readouterr().out
    assert f"    avg_wo: {wst}" in out, out
