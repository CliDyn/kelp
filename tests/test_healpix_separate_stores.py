"""HEALPix reader: v, w and the sampled scalars from separate stores.

``data.ncinput`` is u's store (the main store: the reference time axis and
cell axis); ``data.ncinput_v`` / ``data.ncinput_w`` point at the stores of v
and w, ``data.ncinput_scalars`` at one or more stores searched for the
variables the run reads as scalars (``mode.sample_vars``, the beaching dry
mask).  Every separate store is checked against the main store (time axis,
cells, crs, ``healpix_index``) and its variable is joined as a bare
``xarray.Variable`` (no index alignment); the level-axis rule of the reader
then checks the joined variables like any other.  Without the keys nothing
changes.

The fixture is the one of ``tests/test_healpix_vertical_axes.py`` (nside 8,
K = 6 interfaces, three daily records); ``_split`` writes it as four stores:
``main`` (u, ssh), ``vst`` (v), ``wst`` (w) and ``sst`` (T, S).

New names of the reader are imported inside the tests, so this file can be
collected on a source without them.
"""
import json
import os
import re
import time
import warnings

import numpy as np
import pytest

healpy = pytest.importorskip("healpy")
xr = pytest.importorskip("xarray")

from kelp.core.config import (AppConfig, DataConfig, MeshConfig,  # noqa: E402
                              ModeConfig)
import kelp.readers.healpix as hx  # noqa: E402
from kelp.readers.healpix import HealpixReader  # noqa: E402
from tests.test_healpix_vertical_axes import (  # noqa: E402
    FRAG_W, K, LEV, MODE_3D, NPIX, SEEDS, _cfg, _mesh, _put, _run, _same, _vstore,
    _yaml)

#: the variables of each store ``_split`` writes (``crs`` goes into every one)
_PARTS = {"main": ("avg_uoe", "avg_zos"), "vst": ("avg_von",),
          "wst": ("avg_wo",), "sst": ("avg_thetao", "avg_so")}

#: the seeds of a 2-D run (one per horizontal position)
SEEDS_2D = list(dict.fromkeys((lo, la) for lo, la, _ in SEEDS))
TWO_D = dict(seeds=SEEDS_2D, sample=("avg_thetao",), Fdrift2D=True,
             Fdrift3D=False, sigma_layer=1)


def _split(tmp_path, combined, *, fmt=".nc", parts=None, edits=None):
    """Write the variables of the store ``combined`` as separate stores
    tmp_path/<part><fmt> (``_PARTS``, updated by ``parts``); ``crs`` and
    ``time`` go into each.  ``edits[part](ds)`` changes a part's in-memory
    dataset before the write (returns a new one or None).  Encodings are
    dropped.  Returns ``{part: path}``."""
    with xr.open_dataset(combined) as src:
        ds = src.load()
    layout = {**_PARTS, **(parts or {})}
    paths = {}
    for part, names in layout.items():
        sub = ds[[*names, "crs"]].copy(deep=True)
        for var in sub.variables.values():
            var.encoding = {}
        if edits and part in edits:
            out = edits[part](sub)
            sub = sub if out is None else out
        p = tmp_path / f"{part}{fmt}"
        if fmt == ".zarr":
            sub.to_zarr(p, mode="w")
        else:
            sub.to_netcdf(p)
        paths[part] = str(p)
    return paths


def _split_kw(s, **over):
    """The ``_run`` keywords of a run on the split stores ``s``."""
    kw = dict(ncinput_v=s["vst"], ncinput_w=s["wst"],
              ncinput_scalars=[s["sst"]])
    kw.update(over)
    return kw


def _w_varies(ds):
    """An ``edit`` of the combined store: w varies from cell to cell (so a
    shift along the cell axis changes the run)."""
    ds["avg_wo"] = ds["avg_wo"] * xr.DataArray(
        1.0 + np.arange(NPIX) / NPIX, dims="value")


# ---------------------------------------------------------------------------
# configured runs on separate stores
# ---------------------------------------------------------------------------

_LEGS = {"plain": {}, "prefetch": dict(prefetch_size=3),
         "stamps": dict(time_stamp="start", time_window="calendar_day")}


@pytest.mark.parametrize("leg", list(_LEGS))
def test_split_stores_run_equals_combined(tmp_path, leg):
    """u (+ ssh), v, w and T/S in four stores: the run equals the run on
    the combined store bit for bit (w and the sampled T/S included), with
    the prefetch window and with the stamp options."""
    hx._WARNED.clear()
    combined = _vstore(tmp_path / "C.nc")
    s = _split(tmp_path, combined,
               fmt=".zarr" if leg == "prefetch" else ".nc")
    a = _run(tmp_path, combined, "C", **_LEGS[leg])
    b = _run(tmp_path, s["main"], "S", **_split_kw(s), **_LEGS[leg])
    _same(a, b)
    # not vacuous: every particle moved, w and the depth-varying T arrived
    assert np.isfinite(b["vel_w"]).any()
    assert (b["lon"][:, -1] != b["lon"][:, 0]).all()
    assert np.isfinite(b["avg_thetao"]).all()
    assert np.ptp(b["avg_thetao"][:3, 0]) > 1.0


@pytest.mark.parametrize("var", ["w", "v_padded"])
def test_vertical_dim_of_another_size_is_renamed(tmp_path, var):
    """A w store on ``level`` with K entries next to u on ``level`` with K-1
    (or a v store on ``level`` with K entries, the last one empty): the
    joined variable's vertical dim is renamed to an unused ``level*`` name,
    the run equals the combined run."""
    hx._WARNED.clear()
    combined = _vstore(tmp_path / "C.nc")
    if var == "w":
        edits = dict(wst=lambda ds: ds.rename({"level_w": "level"}))
        name, new = "avg_wo", "level_w"
    else:
        edits = dict(vst=_put("avg_von", K, dim="level"))
        name, new = "avg_von", "level_level"
    s = _split(tmp_path, combined, edits=edits)
    a = _run(tmp_path, combined, "C")
    b = _run(tmp_path, s["main"], "S", **_split_kw(s))
    _same(a, b)
    ds = HealpixReader.open_dataset(s["main"], v_path=s["vst"],
                                    w_path=s["wst"], mode_cfg=MODE_3D)
    try:
        assert ds[name].dims == ("time", new, "value")
        assert ds["avg_uoe"].dims == ("time", "level", "value")
        assert ds.sizes["level"] == K - 1 and ds.sizes[new] == K
    finally:
        ds.close()


def test_scalars_split_between_main_and_scalar_store(tmp_path):
    """``ncinput_scalars`` as one string; ``avg_so`` only in the main store
    (kept), ``avg_thetao`` in both (the scalar store's replaces the main
    store's), v in both (the v store's replaces the main store's)."""
    hx._WARNED.clear()
    combined = _vstore(tmp_path / "C.nc")

    def wrong(ds):
        ds["avg_thetao"] = ds["avg_thetao"] + 100.0
        ds["avg_von"] = ds["avg_von"] * 3.0

    s = _split(tmp_path, combined,
               parts={"main": ("avg_uoe", "avg_von", "avg_zos", "avg_thetao",
                               "avg_so"),
                      "sst": ("avg_thetao",)},
               edits=dict(main=wrong))
    a = _run(tmp_path, combined, "C")
    b = _run(tmp_path, s["main"], "S",
             **_split_kw(s, ncinput_scalars=s["sst"]))
    _same(a, b)
    ds = HealpixReader.open_dataset(
        s["main"], v_path=s["vst"], mode_cfg=MODE_3D, scalar_paths=s["sst"],
        scalar_names=["avg_thetao", "avg_so", "avg_thetao"])
    try:
        assert json.loads(ds.attrs["healpix_variable_sources"]) == {
            "avg_von": s["vst"], "avg_thetao": s["sst"]}
    finally:
        ds.close()


def test_info_names_each_store(tmp_path, capsys):
    """``kelp info`` on a split config names the store of every variable
    the run reads and says that the wet mask comes from u alone."""
    from kelp.cli.main import main

    combined = _vstore(tmp_path / "C.nc")
    s = _split(tmp_path, combined)
    path = _yaml(tmp_path, _cfg(tmp_path, s["main"], "I", **_split_kw(s)))
    capsys.readouterr()
    assert main(["info", str(path)]) == 0
    out = capsys.readouterr().out
    assert "  Separate stores:" in out, out
    for line in (f"    avg_uoe: {s['main']}", f"    avg_von: {s['vst']}",
                 f"    avg_wo: {s['wst']}", f"    avg_zos: {s['main']}",
                 f"    avg_thetao: {s['sst']}", f"    avg_so: {s['sst']}",
                 "    wet mask: finite u (mesh.meshpath holds no v)"):
        assert line in out, out


# ---------------------------------------------------------------------------
# refusals (before any output) and the bare-Variable join
# ---------------------------------------------------------------------------

def _shift_time(ds):
    return ds.assign_coords(time=ds["time"].values + np.timedelta64(1, "D"))


def _drop_cell(ds):
    return ds.isel(value=slice(0, NPIX - 1))


def _ring(ds):
    ds["crs"] = ((), np.int32(0), {**ds["crs"].attrs,
                                   "healpix_order": "ring"})


def _with_index(ds):
    ds["healpix_index"] = (("value",), np.arange(NPIX, dtype=np.int64))


def _rename(old, new):
    def edit(ds):
        return ds.rename({old: new})
    return edit


def _member_conflict_main(ds):
    ds["ens"] = (("member",), np.arange(3.0))


def _member_conflict_sst(ds):
    ds["avg_thetao"] = (("time", "member", "value"),
                        np.zeros((ds.sizes["time"], 2, NPIX)))


def _shadow_main(ds, combined):
    with xr.open_dataset(combined) as src:
        ds["avg_von"] = src["avg_von"].load().variable


def _value_coord(shift):
    def edit(ds):
        return ds.assign_coords(value=np.arange(NPIX) + shift)
    return edit


#: case: (edits, ``_run`` keywords (a key "w_list": ncinput_w as a list),
#: exception, fragments — a part name stands for that store's path)
_REFUSALS = {
    "time_shifted": (dict(vst=_shift_time), {}, ValueError,
                     ["vst", "timestamps differ"]),
    "cells": (dict(vst=_drop_cell), {}, ValueError,
              ["vst", f"has {NPIX - 1} cells", f"has {NPIX}"]),
    "crs_order": (dict(vst=_ring), {}, ValueError,
                  ["vst", "ring", "nest"]),
    "index_one_sided": (dict(vst=_with_index), {}, ValueError,
                        ["vst", "healpix_index"]),
    "w_axis_K_plus_1": (dict(wst=_put("avg_wo", K + 1)), {}, ValueError,
                        ["wst", FRAG_W, "'avg_wo' comes from"]),
    "w_as_list": ({}, {"w_list": True}, ValueError,
                  ["wst", "data.ncinput_w takes one store"]),
    "var_w_absent": (dict(wst=_rename("avg_wo", "wfoo")), {}, KeyError,
                     ["wst", "set mode.var_w"]),
    "dim_size_conflict": (dict(main=_member_conflict_main,
                               sst=_member_conflict_sst), {}, ValueError,
                          ["sst", "'avg_thetao'", "'member' of size 2",
                           "'member' of size 3"]),
    "alias_shadowed": (dict(main="shadow", vst=_rename("avg_von", "vo")), {},
                       ValueError, ["vst", "'vo'", "set mode.var_v"]),
    "scalar_nowhere": ({}, dict(sample=("avg_thetao", "avg_foo")),
                       ValueError, ["main", "sst", "'avg_foo'"]),
    # not a refusal: a cell index coordinate shifted by one in the w store
    # does not move w along the cells (the join takes the bare Variable;
    # xarray's alignment of a DataArray would pad and shift it)
    "cell_coordinate_shifted": (dict(main=_value_coord(0),
                                     wst=_value_coord(1)), {}, None, []),
}


@pytest.mark.parametrize("case", list(_REFUSALS))
def test_separate_store_refusals(tmp_path, case):
    """A separate store that does not fit the main store is refused in
    ``open_dataset`` or ``prepare``, naming the store and the mismatch,
    before any output file exists."""
    hx._WARNED.clear()
    edits, over, exc, frags = _REFUSALS[case]
    combined = _vstore(tmp_path / "C.nc", edit=_w_varies)
    edits = dict(edits)
    if edits.get("main") == "shadow":
        edits["main"] = lambda ds: _shadow_main(ds, combined)
    s = _split(tmp_path, combined, edits=edits)
    over = dict(over)
    kw = _split_kw(s)
    if over.pop("w_list", False):
        kw["ncinput_w"] = [s["wst"]]
    if exc is None:
        a = _run(tmp_path, combined, "C")
        b = _run(tmp_path, s["main"], "S", **kw, **over)
        _same(a, b)
        return
    with pytest.raises(exc) as ei:
        _run(tmp_path, s["main"], case, **kw, **over)
    msg = str(ei.value)
    for frag in frags:
        assert (s[frag] if frag in s else frag) in msg, msg
    assert not list(tmp_path.glob(f"traj_{case}*"))


def test_record_without_data_refused(tmp_path):
    """A w store with no data at record 1 (written for part of the
    period): record 0 reads, record 1 is refused naming the store and the
    record, and a run that reaches record 1 is refused."""
    hx._WARNED.clear()
    combined = _vstore(tmp_path / "C.nc")

    def empty_record_1(ds):
        a = ds["avg_wo"].values.copy()
        a[1] = np.nan
        ds["avg_wo"] = (ds["avg_wo"].dims, a)

    s = _split(tmp_path, combined, edits=dict(wst=empty_record_1))
    mesh = _mesh(s["main"], MODE_3D)
    ds = HealpixReader.open_dataset(s["main"], v_path=s["vst"],
                                    w_path=s["wst"], mode_cfg=MODE_3D)
    try:
        vf = HealpixReader.read_velocities(ds, 0, mesh, MODE_3D)
        assert (vf.w != 0.0).any()
        with pytest.raises(ValueError, match="no finite value") as ei:
            HealpixReader.read_velocities(ds, 1, mesh, MODE_3D)
        msg = str(ei.value)
        assert s["wst"] in msg, msg
        assert "time index 1 of the dataset read (time 2020-01-03" in msg, msg
    finally:
        ds.close()
    hx._WARNED.clear()
    with pytest.raises(ValueError, match="no finite value"):
        _run(tmp_path, s["main"], "R", **_split_kw(s))


def test_2d_run_does_not_open_the_w_store(tmp_path):
    """A 2-D run with ``data.ncinput_w`` at a store that does not exist:
    the store is not opened (one RuntimeWarning); v from its own store and
    T from a scalar store given as one string; the run equals the 2-D run
    on the combined store."""
    hx._WARNED.clear()
    combined = _vstore(tmp_path / "C.nc")
    s = _split(tmp_path, combined)
    absent = tmp_path / "absent.zarr"
    a = _run(tmp_path, combined, "C2", **TWO_D)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        b = _run(tmp_path, s["main"], "S2",
                 **_split_kw(s, ncinput_w=str(absent),
                             ncinput_scalars=s["sst"]), **TWO_D)
    unused = [w for w in rec if issubclass(w.category, RuntimeWarning)
              and "not used in a 2-D run" in str(w.message)]
    assert len(unused) == 1, [str(w.message) for w in rec]
    assert not absent.exists()
    _same(a, b)
    assert np.isfinite(b["avg_thetao"]).all()


def test_mesh_store_without_v(tmp_path):
    """``mesh.meshpath`` at u's store without v: the wet mask is finite u
    alone (the same mesh here, where u and v share their mask); a 2-D
    config whose v resolves nowhere is refused by prepare, before any
    output."""
    combined = _vstore(tmp_path / "C.nc")
    s = _split(tmp_path, combined)
    m_main = _mesh(s["main"], MODE_3D)
    m_comb = _mesh(combined, MODE_3D)
    for attr in ("nodes_lon", "nodes_lat", "depth", "elem_nodes"):
        assert np.array_equal(getattr(m_main, attr), getattr(m_comb, attr))
    assert m_main.metadata["healpix_wet_mask"] == "u"
    assert "healpix_wet_mask" not in m_comb.metadata
    with pytest.raises(KeyError, match="no u/v"):
        _run(tmp_path, s["main"], "NV", **{**TWO_D, "sample": ()})
    assert not list(tmp_path.glob("traj_NV*"))


def test_closing_the_joined_dataset_closes_every_store(tmp_path,
                                                        monkeypatch):
    """The joined dataset's ``close()`` closes the main, eta, v, w and
    scalar stores; a refusal closes every store opened so far."""
    combined = _vstore(tmp_path / "C.nc")
    s = _split(tmp_path, combined,
               parts={"main": ("avg_uoe",), "est": ("avg_zos",)})
    closed = []
    orig = hx._open_healpix_store

    def spy(path):
        ds = orig(path)
        inner = ds._close

        def close():
            closed.append(str(path))
            if inner is not None:
                inner()
        ds.set_close(close)
        return ds

    monkeypatch.setattr(hx, "_open_healpix_store", spy)
    kw = dict(v_path=s["vst"], w_path=s["wst"], mode_cfg=MODE_3D,
              eta_path=s["est"], scalar_paths=[s["sst"]])
    ds = HealpixReader.open_dataset(s["main"], scalar_names=["avg_thetao"],
                                    **kw)
    assert closed == []
    assert json.loads(ds.attrs["healpix_variable_sources"]) == {
        "avg_zos": s["est"], "avg_von": s["vst"], "avg_wo": s["wst"],
        "avg_thetao": s["sst"]}
    ds.close()
    assert sorted(closed) == sorted(s[p] for p in
                                    ("main", "est", "vst", "wst", "sst"))
    closed.clear()
    with pytest.raises(ValueError, match="avg_foo"):
        HealpixReader.open_dataset(s["main"], scalar_names=["avg_foo"], **kw)
    assert sorted(closed) == sorted(s[p] for p in
                                    ("main", "est", "vst", "wst", "sst"))


def test_without_separate_stores_nothing_is_joined(tmp_path):
    """No separate store: the dataset carries no source map, and a 2-D open
    with a w path or scalar paths without names joins nothing."""
    hx._WARNED.clear()
    combined = _vstore(tmp_path / "C.nc")
    mode_2d = ModeConfig(Fdrift2D=True, Fdrift3D=False)
    for kw in ({}, dict(mode_cfg=MODE_3D),
               dict(mode_cfg=mode_2d, w_path=str(tmp_path / "absent.nc")),
               dict(mode_cfg=MODE_3D, scalar_paths=[str(tmp_path / "x.nc")],
                    scalar_names=[])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = HealpixReader.open_dataset(combined, **kw)
        try:
            assert "healpix_variable_sources" not in ds.attrs
        finally:
            ds.close()


def test_scalars_key_refused_for_other_readers():
    """``data.ncinput_scalars`` for a reader that takes no such files is
    refused before anything is opened."""
    from types import SimpleNamespace

    from kelp.readers import _open_run_dataset

    class Never:
        @staticmethod
        def open_dataset(*args, **kwargs):
            raise AssertionError("open_dataset must not be called")

    cfg = AppConfig(mesh=MeshConfig(type="fesom2", meshpath="mesh.nc"),
                    data=DataConfig(ncinput="data.nc",
                                    ncinput_scalars=["scalars.nc"]))
    mesh = SimpleNamespace(sigma=np.array([0.0]), metadata={})
    with pytest.raises(ValueError, match=re.escape(
            "data.ncinput_scalars: the reader of mesh.type 'fesom2' takes no "
            "separate files for scalars")):
        _open_run_dataset(Never, mesh, cfg)


def test_shared_fields_tag_sees_scalar_stores(tmp_path, monkeypatch):
    """The shared snapshot cache namespace sees the scalar stores: their
    paths (two stores that do not exist) and their content (one store
    rewritten at the same path)."""
    from kelp.tracking import _shared_fields_tag

    monkeypatch.setenv("KELP_SHARED_FIELDS_GENERATION", "one-run")

    def cfg(scalars):
        return AppConfig(
            mesh=MeshConfig(type="healpix", meshpath=str(tmp_path / "m.nc")),
            data=DataConfig(ncinput=str(tmp_path / "d.nc"),
                            ncinput_scalars=scalars))

    assert (_shared_fields_tag(cfg([str(tmp_path / "s1.nc")]))
            != _shared_fields_tag(cfg([str(tmp_path / "s2.nc")])))
    store = tmp_path / "s.nc"
    store.write_bytes(b"1")
    before = _shared_fields_tag(cfg([str(store)]))
    assert _shared_fields_tag(cfg([str(store)])) == before
    store.write_bytes(b"22")
    later = time.time_ns() + 10**9
    os.utime(store, ns=(later, later))
    assert _shared_fields_tag(cfg([str(store)])) != before


def test_shared_fields_tag_unchanged_without_scalar_stores(tmp_path, monkeypatch):
    """A config without ``data.ncinput_scalars`` keeps the tag the engine
    gave it before the key existed (the key enters the identity only when
    set), so an existing shared snapshot cache stays valid."""
    from kelp.tracking import _shared_fields_tag

    monkeypatch.setenv("KELP_SHARED_FIELDS_GENERATION", "one-run")
    cfg = AppConfig(
        mesh=MeshConfig(type="healpix", meshpath=str(tmp_path / "m.nc")),
        data=DataConfig(ncinput=str(tmp_path / "d.nc")))
    new = _shared_fields_tag(cfg)

    class _OldData:                 # the DataConfig of 1.2.0: no such field
        pass
    old_data = _OldData()
    for k, val in vars(cfg.data).items():
        if k != "ncinput_scalars":
            setattr(old_data, k, val)
    cfg.data = old_data
    assert _shared_fields_tag(cfg) == new


def _scalar_store_kw(tmp_path):
    hx._WARNED.clear()
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"))
    return s, dict(v_path=s["vst"], w_path=s["wst"], mode_cfg=MODE_3D,
                   scalar_paths=[s["sst"]])


def test_scalar_in_no_store_names_the_statistics_variables(tmp_path):
    """The run reads as scalars ``mode.sample_vars`` with the names
    ``statistics.variables`` adds: a scalar no store holds is refused naming
    both keys."""
    s, kw = _scalar_store_kw(tmp_path)
    with pytest.raises(ValueError) as info:
        HealpixReader.open_dataset(s["main"], scalar_names=["avg_foo"], **kw)
    msg = str(info.value)
    assert "'avg_foo'" in msg and "statistics.variables" in msg, msg


def test_unused_scalar_stores_warning_names_the_statistics_variables(tmp_path):
    """Scalar stores without a scalar to read: the warning names every key
    that would give one, ``statistics.variables`` included."""
    s, kw = _scalar_store_kw(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = HealpixReader.open_dataset(s["main"], scalar_names=[], **kw)
    ds.close()
    text = [str(w.message) for w in caught if "reads no scalar" in str(w.message)]
    assert len(text) == 1 and "statistics.variables" in text[0], text


# ---------------------------------------------------------------------------
# the depths a separate store carries
# ---------------------------------------------------------------------------

def _table(shift=0.0, name="level_interfaces_m", dtype=np.float64, n=K, sign=1.0):
    """An edit that gives a store its own ``n`` interface depths, the third one ``shift`` m deeper;
    ``level_w_depth`` as ``utils/reconstruct_w_healpix.py`` writes it.  ``sign`` -1: heights."""
    depths = np.asarray([*LEV, 500.0], dtype=dtype)[:n]
    depths[2] += shift
    depths *= sign

    def edit(ds):
        if name == "level_w_depth":
            return ds.assign_coords(level_w_depth=("level_w", depths))
        ds[name] = (("level_interface",), depths)
        return ds
    return edit


def _run_info_refused(tmp_path, s, frags, **over):
    """``kelp info`` and a run refuse the split stores ``s`` before any output."""
    from tests._info_refusal import info_error
    hx._WARNED.clear()
    cfg = _cfg(tmp_path, s["main"], "T", **{**_split_kw(s), **over})
    said = info_error(_yaml(tmp_path, cfg))
    with pytest.raises(ValueError) as exc:
        _run(tmp_path, s["main"], "T", **{**_split_kw(s), **over})
    assert str(exc.value) in said
    for frag in frags:
        assert frag in said, said
    assert not list(tmp_path.glob("traj_T*.nc"))


@pytest.mark.parametrize("name", ["level_interfaces_m", "level_w_depth"])
def test_w_on_other_depths_refused(tmp_path, name):
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"),
               edits=dict(main=_table(), wst=_table(7.0, name)))
    _run_info_refused(tmp_path, s, [s["wst"], "'avg_wo'", f"other depths ({name})",
                                    "the store's level_interfaces_m",
                                    f"interface 3 is at {LEV[2] + 7.0:g} m there and at {LEV[2]:g} m"])


def test_w_on_other_depths_than_mesh_levels_refused(tmp_path):
    """The main store carries no table: that of ``mesh.levels`` counts."""
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"), edits=dict(wst=_table(7.0, "level_w_depth")))
    _run_info_refused(tmp_path, s, [s["wst"], "than the run (mesh.levels)"])


def test_scalars_on_other_depths_refused(tmp_path):
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"), edits=dict(main=_table(), sst=_table(7.0)))
    _run_info_refused(tmp_path, s, [s["sst"], "'avg_thetao'"])


def test_v_on_other_depths_refused_in_2d(tmp_path):
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"), edits=dict(main=_table(), vst=_table(7.0)))
    _run_info_refused(tmp_path, s, [s["vst"], "'avg_von'"], **TWO_D)


def test_v_on_other_depths_refused_in_2d_with_one_level(tmp_path):
    """``mode.max_levels: 1`` leaves one interface of the table; the store is compared with all."""
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"), edits=dict(main=_table(), vst=_table(7.0)))
    _run_info_refused(tmp_path, s, [s["vst"], "'avg_von'", "interface 3 is at 37 m there and at 30 m"],
                      **{**TWO_D, "sigma_layer": None}, max_levels=1)


@pytest.mark.parametrize("n", [K - 1, K + 1])
def test_table_of_another_length_refused(tmp_path, n):
    s = _split(tmp_path, _vstore(tmp_path / "C.nc"), edits=dict(main=_table(), wst=_table(n=n)))
    _run_info_refused(tmp_path, s, [s["wst"], f"it has {n} interfaces, the run {K}"])


def test_heights_are_depths(tmp_path):
    """A table that counts upwards (0, -10, ...) names the same interfaces."""
    combined = _vstore(tmp_path / "C.nc")
    s = _split(tmp_path, combined, edits=dict(main=_table(), sst=_table(sign=-1.0),
                                              wst=_table(name="level_w_depth", sign=-1.0)))
    out = _run(tmp_path, s["main"], "S", levels=None, **_split_kw(s))
    assert np.isfinite(out["vel_w"]).any()


def test_table_beside_a_scalar_without_levels(tmp_path):
    """The depths of a store say nothing about its variable at the surface."""
    def ice(ds):
        ds["a_ice"] = ("time", "value"), np.full((3, NPIX), 0.5)
    combined = _vstore(tmp_path / "C.nc", edit=ice)
    s = _split(tmp_path, combined, parts={"sst": ("a_ice",)}, edits=dict(main=_table(), sst=_table(7.0)))
    out = _run(tmp_path, s["main"], "S", levels=None, sample=("a_ice",), **_split_kw(s))
    np.testing.assert_allclose(out["a_ice"], 0.5, rtol=1e-12)


def test_the_same_depths_in_float32_run(tmp_path):
    """Tables that differ by the rounding of float32, and a run cut by ``mode.max_levels``."""
    combined = _vstore(tmp_path / "C.nc")
    third = 1.0 / 3.0
    s = _split(tmp_path, combined, edits=dict(
        main=_table(third), wst=_table(third, "level_w_depth", np.float32),
        sst=_table(third, dtype=np.float32)))
    out = _run(tmp_path, s["main"], "S", levels=None, max_levels=K - 1, **_split_kw(s))
    assert np.isfinite(out["vel_w"]).any()
