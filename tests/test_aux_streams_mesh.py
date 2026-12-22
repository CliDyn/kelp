"""Auxiliary streams on the run's own mesh: the ``fesom2`` and ``healpix``
stream readers.

A FESOM2 stream holds node fields of the run's FESOM2 mesh: the yearly files
``<var>.fesom.<YYYY>.nc`` of a folder (or the files named), each file's time
decoded with its own epoch and calendar and the files combined by position
(never by ``xarray.open_mfdataset``); every variable must hold the instants of
the first one.  A HEALPix stream holds cell fields at the run's nside and
ordering, full sphere or a regional extract that keeps every pixel of the
run's mesh nodes; each variable comes from one store.

The vertical layout of a 3-D variable is found on the SOURCE axis and, in a
3-D run, checked against the FULL interface table (the one before
``mode.max_levels``, ``K = 47`` here); the record is then read by the
reader's own ``read_scalar_fields`` with the run's mode, so it is cut to the
interfaces the run keeps (``max_levels: 20``) exactly as a sampled scalar of
the same file.  ``level: top`` reads source index 0, whatever
``mode.sigma_layer`` says; a field without it in a 2-D run reads index
``mode.sigma_layer``.  HEALPix stream values are kept as read: no zeroing of
non-finite values, 3-D columns forward-filled downwards.

Only synthetic files in ``tmp_path``.  Expected values are slices of the
arrays the tests write.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AuxStreamConfig, AuxVariable, MeshConfig, ModeConfig
from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import (NPIX, NSIDE, OCEAN_PIX, pixel_field, write_fesom2_mesh,
                                  write_fesom2_yearly, write_healpix_store)
from tests.test_fesom_frame_rule import _TABLE as FRAME_TABLE
from tests.test_fesom_frame_rule import _refusal, _set_frame

#: the full interface table of the 3-D cases: K = 47 interfaces (0 .. 460 m)
SIGMA47 = np.arange(47, dtype=np.float64) * 10.0
K = 47
#: the interfaces a 3-D run keeps (``mode.max_levels: 20``)
KEEP = 20


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


@pytest.fixture
def fresh_warnings(monkeypatch):
    import kelp.readers.healpix as hpx
    monkeypatch.setattr(hpx, "_WARNED", set())


def _spec(name, reader, path, variables, **kw):
    """A stream: ``variables`` ``{role: name or [names]}``; ``time_averaging:
    mean`` unless another clock is given."""
    paths = tuple(str(p) for p in (path if isinstance(path, (list, tuple)) else [path]))
    roles = tuple(AuxVariable(role=r, names=(n,) if isinstance(n, str) else tuple(n))
                  for r, n in variables.items())
    if "time_stamp" not in kw:
        kw.setdefault("time_averaging", "mean")
    return AuxStreamConfig(name=name, reader=reader, path=paths, variables=roles, **kw)


def _mode2d(**kw):
    return ModeConfig(**kw)


def _mode3d(**kw):
    kw.setdefault("max_levels", KEEP)
    return ModeConfig(Fdrift3D=True, **kw)


# ---------------------------------------------------------------------------
# FESOM2: mesh and files
# ---------------------------------------------------------------------------

def _fesom2_mesh(tmp_path, *, full_table=False, mode=None):
    """The 25-node FESOM2 mesh (a 5 x 5 patch at 70-72 N) as the reader loads
    it; with ``full_table`` its interfaces are :data:`SIGMA47`, cut to
    ``mode.max_levels`` as a run cuts them."""
    from kelp.readers import _apply_max_levels
    from kelp.readers.fesom2 import Fesom2Reader
    path = write_fesom2_mesh(tmp_path / "mesh", lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5))
    mesh = Fesom2Reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(path)))
    if full_table:
        mesh.sigma = SIGMA47.copy()
        _apply_max_levels(mesh, mode)
    return mesh


def _node_file(path, fields, *, n_records=3, first_day=0, epoch="2005-01-01 00:00:00",
               calendar="standard", attrs=None):
    """One NetCDF file of FESOM2 node fields: ``fields`` ``{name: (dims,
    (T, ...) array)}``, daily records stamped at 23:15 from ``first_day``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    secs = (np.arange(n_records, dtype=np.float64) + first_day) * 86400.0 + 83700.0
    ds = xr.Dataset({nm: (dims, np.asarray(a)) for nm, (dims, a) in fields.items()},
                    coords={"time": ("time", secs, {"units": f"seconds since {epoch}",
                                                   "calendar": calendar})})
    ds.attrs.update(dict(attrs or {}))
    ds.to_netcdf(p)
    return p


def _rng_field(seed, shape):
    return np.random.default_rng(seed).uniform(0.0, 2.0, shape).astype(np.float32)


def _open_fesom2(spec, mesh, mode, **kw):
    from kelp.readers.fesom2 import Fesom2Reader
    ds = Fesom2Reader.open_stream(spec, mesh, mode, **kw)
    return ds, Fesom2Reader.stream_grid(ds, spec, mesh, mode)


def _read_fesom2(ds, index, grid, names, level, mode):
    from kelp.readers.fesom2 import Fesom2Reader
    return Fesom2Reader.read_stream_record(ds, index, grid, names, level, mode)


# ---------------------------------------------------------------------------
# FESOM2
# ---------------------------------------------------------------------------

def test_fesom2_yearly_stream_across_year(tmp_path, monkeypatch):
    """``PhyChl.fesom.2005.nc`` and ``PhyChl.fesom.2006.nc``, 365 daily records
    each, every file counting from its own 1 January (the FESOM2 writer's
    epoch), record ``k`` holding ``0.001 k`` at every node: one axis of 730
    records, strictly increasing; record 400 reads ``float32(0.4)``.  The
    files are combined by ``combine_source_variables`` (called once) and never
    by ``_open_var_mf`` (patched to raise).

    Mutant: ``_open_var_mf`` used for the files -> red (the patched helper
    raises)."""
    import kelp.readers.fesom2 as f2
    import kelp.readers.streams as streams
    calls = []
    real = streams.combine_source_variables

    def spy(*a, **kw):
        calls.append(kw.get("files"))
        return real(*a, **kw)

    def never(*a, **kw):
        raise AssertionError("_open_var_mf used for a stream")

    monkeypatch.setattr(streams, "combine_source_variables", spy)
    monkeypatch.setattr(f2, "_open_var_mf", never)
    mesh = _fesom2_mesh(tmp_path)
    data = tmp_path / "bgc"
    write_fesom2_yearly(data, "PhyChl", {2005: 365, 2006: 365}, lambda k: 0.001 * k,
                        n_nodes=mesh.n_nodes)
    spec = _spec("bgc", "fesom2", data, {"chl": "PhyChl"})
    ds, grid = _open_fesom2(spec, mesh, _mode2d())
    assert len(calls) == 1
    assert [Path(f).name for f in calls[0]] == ["PhyChl.fesom.2005.nc", "PhyChl.fesom.2006.nc"]
    sv = streams.source_vars(ds)
    assert len(sv[0].instants) == 730 and ds.sizes["time"] == 730
    assert sv[0].source_labels[364] == "2005-12-31T23:15:00"
    assert sv[0].source_labels[365] == "2006-01-01T23:15:00"
    t = sv[0].instants
    assert all(b > a for a, b in zip(t[:-1], t[1:]))
    assert grid.kind == "fesom2" and grid.layouts == {"PhyChl": "2d"}
    rec = _read_fesom2(ds, 400, grid, {"chl": ["PhyChl"]}, None, _mode2d())
    assert rec["chl"].dtype == np.float64 and rec["chl"].shape == (mesh.n_nodes,)
    assert np.array_equal(rec["chl"], np.full(mesh.n_nodes, np.float32(0.4), dtype=np.float64))


@pytest.mark.parametrize("year", [2005, 2300])
def test_fesom2_yearly_stream_calendar_label_change(tmp_path, year):
    """A yearly stream whose first year is labelled ``standard`` and whose
    second year ``proleptic_gregorian`` (a restart that rewrote the
    attribute), each file from its own 1 January: one regular axis of
    367 daily records, the interval across the two files 86 400 s; the same
    in the year 2300.

    Mutant: the files' times decoded by xarray at the open -> red (the raw
    numbers and their units are gone, the stream is refused)."""
    from kelp.readers import streams
    mesh = _fesom2_mesh(tmp_path)
    data = tmp_path / "bgc"
    write_fesom2_yearly(data, "PhyChl", {year: 365}, 1.0, n_nodes=mesh.n_nodes,
                        calendar="standard")
    write_fesom2_yearly(data, "PhyChl", {year + 1: 2}, 2.0, n_nodes=mesh.n_nodes,
                        calendar="proleptic_gregorian")
    spec = _spec("bgc", "fesom2", data, {"chl": "PhyChl"})
    ds, _ = _open_fesom2(spec, mesh, _mode2d())
    sv = streams.source_vars(ds)[0]
    assert len(sv.instants) == 367
    gaps = [(b - a).total_seconds() for a, b in zip(sv.instants[:-1], sv.instants[1:])]
    assert set(gaps) == {86400.0}
    assert (sv.instants[365] - sv.instants[364]).total_seconds() == 86400.0
    assert sv.source_labels[365] == f"{year + 1}-01-01T23:15:00"


def test_missing_member_year_refused(tmp_path):
    """``PhyChl`` for 2005 and 2006, ``DiaChl`` for 2005 only (three daily
    records a year) summed into one role: refused, naming ``DiaChl`` and the
    first instant it lacks, ``2006-01-01T23:15:00``.

    Mutant: only the first variable's yearly files taken -> red (``DiaChl``
    is then in no file: another message)."""
    mesh = _fesom2_mesh(tmp_path)
    data = tmp_path / "bgc"
    write_fesom2_yearly(data, "PhyChl", {2005: 3, 2006: 3}, 1.0, n_nodes=mesh.n_nodes)
    write_fesom2_yearly(data, "DiaChl", {2005: 3}, 1.0, n_nodes=mesh.n_nodes)
    spec = _spec("bgc", "fesom2", data, {"chl": ["PhyChl", "DiaChl"]})
    with pytest.raises(ValueError) as exc:
        _open_fesom2(spec, mesh, _mode2d())
    msg = str(exc.value)
    assert msg.startswith("data.aux_streams.bgc: ")
    assert "variable 'DiaChl' lacks 2006-01-01T23:15:00" in msg


def test_full_depth_under_max_levels(tmp_path):
    """``PhyChl`` and ``DiaChl`` on all ``K - 1 = 46`` layers (``nz1``), summed
    into ``chl``, in a 3-D run with ``mode.max_levels: 20``: accepted as layer
    fields; the record is the first 19 layers of ``PhyChl + DiaChl`` and equals
    ``read_scalar_fields`` of the same files.  A file cut by hand to 19
    layers is refused against the full table, naming the variable, ``19``
    and ``K = 47``.

    Mutant: the layout checked against the cut table (20 interfaces) -> red
    (19 layers accepted)."""
    from kelp.readers.fesom2 import Fesom2Reader
    mode = _mode3d()
    mesh = _fesom2_mesh(tmp_path, full_table=True, mode=mode)
    assert mesh.sigma.size == KEEP and mesh.metadata["sigma_full"].size == K
    phy = _rng_field(1, (3, K - 1, mesh.n_nodes))
    dia = _rng_field(2, (3, K - 1, mesh.n_nodes))
    data = tmp_path / "bgc"
    fp = _node_file(data / "PhyChl.fesom.2005.nc", {"PhyChl": (("time", "nz1", "nod2"), phy)})
    fd = _node_file(data / "DiaChl.fesom.2005.nc", {"DiaChl": (("time", "nz1", "nod2"), dia)})
    spec = _spec("bgc", "fesom2", data, {"chl": ["PhyChl", "DiaChl"]})
    ds, grid = _open_fesom2(spec, mesh, mode)
    assert grid.layouts == {"PhyChl": "layer", "DiaChl": "layer"}
    rec = _read_fesom2(ds, 1, grid, {"chl": ["PhyChl", "DiaChl"]}, None, mode)["chl"]
    want = phy[1, :KEEP - 1].astype(np.float64) + dia[1, :KEEP - 1].astype(np.float64)
    assert rec.shape == (KEEP - 1, mesh.n_nodes)
    assert np.array_equal(rec, want)
    with xr.open_dataset(fp) as a, xr.open_dataset(fd) as b:
        ref = (Fesom2Reader.read_scalar_fields(a, 1, mesh, ["PhyChl"], mode)["PhyChl"]
               + Fesom2Reader.read_scalar_fields(b, 1, mesh, ["DiaChl"], mode)["DiaChl"])
    assert np.array_equal(rec, ref)

    cut = tmp_path / "cut"
    _node_file(cut / "PhyChl.fesom.2005.nc",
               {"PhyChl": (("time", "nz1", "nod2"), phy[:, :19])})
    with pytest.raises(ValueError) as exc:
        _open_fesom2(_spec("bgc", "fesom2", cut, {"chl": "PhyChl"}), mesh, mode)
    msg = str(exc.value)
    assert msg.startswith("data.aux_streams.bgc: PhyChl: ")
    assert "'nz1' has 19 entries" in msg and "K = 47" in msg and "K-1 = 46" in msg


def test_level_top_and_sigma_layer(tmp_path):
    """A 3-D ``PAR`` file (46 layers, ``nz1``) and a 2-D file: ``level: top``
    reads source index 0 in a 3-D run with ``max_levels: 20`` and in a 2-D run
    with ``mode.sigma_layer: 3``; in that 2-D run ``PAR`` without ``level``
    reads index 3; a 2-D variable with ``level: top`` is read as it is.

    Mutant: ``level: top`` read with the run's mode turned 2-D only (keeping
    ``sigma_layer``) -> red (index 3 in the 2-D run)."""
    par = _rng_field(3, (2, K - 1, 25))
    flat = _rng_field(4, (2, 25))
    for case, mode in (("3d", _mode3d()), ("2d", _mode2d(sigma_layer=3))):
        mesh = _fesom2_mesh(tmp_path / case, full_table=(case == "3d"), mode=mode)
        data = tmp_path / case / "light"
        _node_file(data / "PAR.fesom.2005.nc", {"PAR": (("time", "nz1", "nod2"), par)},
                   n_records=2)
        _node_file(data / "SST.fesom.2005.nc", {"SST": (("time", "nod2"), flat)}, n_records=2)
        spec = _spec("light", "fesom2", data, {"par0": "PAR", "sst": "SST"})
        ds, grid = _open_fesom2(spec, mesh, mode)
        top = _read_fesom2(ds, 1, grid, {"par0": ["PAR"], "sst": ["SST"]}, "top", mode)
        assert np.array_equal(top["par0"], par[1, 0].astype(np.float64))
        assert np.array_equal(top["sst"], flat[1].astype(np.float64))
        if case == "2d":
            plain = _read_fesom2(ds, 1, grid, {"par": ["PAR"]}, None, mode)["par"]
            assert np.array_equal(plain, par[1, 3].astype(np.float64))


def test_fesom2_stream_refusals(tmp_path):
    """Refused before any record, each naming the file: a file of another node
    count (26 against 25); an element field (``elem``: node fields only); a
    folder without the yearly layout.  The FESOM2 frame rule on the file of a
    vector role (``u: uice``, ``v: vice``), for every attribute pair of the
    primary's table: refused or accepted exactly as for the primary, the
    refusal naming the file; the same file read as two scalar roles is
    accepted whatever the pair.

    Mutants: the node count not checked -> red; the frame rule not run on
    vector roles -> red; the element dimension not recognised -> red (the
    node-count message instead of node fields only)."""
    mesh = _fesom2_mesh(tmp_path)
    n = mesh.n_nodes
    other = _node_file(tmp_path / "other" / "x.nc",
                       {"PhyChl": (("time", "nod2"), np.ones((3, n + 1), np.float32))})
    with pytest.raises(ValueError) as exc:
        _open_fesom2(_spec("bgc", "fesom2", other, {"chl": "PhyChl"}), mesh, _mode2d())
    msg = str(exc.value)
    assert str(other) in msg and "26 nodes" in msg and "25" in msg and "own mesh" in msg

    n_elem = int(mesh.elem_nodes.shape[0])
    el = _node_file(tmp_path / "elem" / "x.nc",
                    {"PhyChl": (("time", "elem"), np.ones((3, n_elem), np.float32))})
    with pytest.raises(ValueError) as exc:
        _open_fesom2(_spec("bgc", "fesom2", el, {"chl": "PhyChl"}), mesh, _mode2d())
    assert str(el) in str(exc.value) and "node fields only" in str(exc.value)

    loose = tmp_path / "loose"
    _node_file(loose / "PhyChl.nc", {"PhyChl": (("time", "nod2"), np.ones((3, n), np.float32))})
    with pytest.raises(ValueError) as exc:
        _open_fesom2(_spec("bgc", "fesom2", loose, {"chl": "PhyChl"}), mesh, _mode2d())
    assert "yearly layout" in str(exc.value) and "PhyChl.nc" in str(exc.value)

    for i, (auto, force, refused, _) in enumerate(FRAME_TABLE):
        f = _node_file(tmp_path / "frame" / f"ice_{i}.nc",
                       {"uice": (("time", "nod2"), np.full((3, n), 0.1, np.float32)),
                        "vice": (("time", "nod2"), np.zeros((3, n), np.float32))})
        _set_frame(f, auto, force)
        vec = _spec("ice", "fesom2", f, {"u": "uice", "v": "vice"})
        if refused:
            with pytest.raises(ValueError) as exc:
                _open_fesom2(vec, mesh, _mode2d(), vector_roles=("u", "v"))
            assert str(exc.value) == "data.aux_streams.ice: " + _refusal(str(f), force)
        else:
            _open_fesom2(vec, mesh, _mode2d(), vector_roles=("u", "v"))
        _open_fesom2(vec, mesh, _mode2d())


def test_depth_named_layer_field_under_max_levels(tmp_path):
    """A stream ``PhyChl`` on a ``depth`` dimension of ``K - 1 = 46`` entries,
    no ``nz`` dimension, ``mode.max_levels: 20``: a layer field, the record
    the first 19 source layers; a ``depth`` field of 47 entries is an interface
    field of 20 rows.  ``read_scalar_fields`` without the keyword on the
    46-entry file still gives 20 rows (the rule of the run's sampled
    scalars, unchanged).

    Mutant: the ``layer_names`` keyword ignored -> red (20 rows)."""
    from kelp.readers.fesom2 import Fesom2Reader
    mode = _mode3d()
    mesh = _fesom2_mesh(tmp_path, full_table=True, mode=mode)
    a46 = _rng_field(5, (2, K - 1, mesh.n_nodes))
    a47 = _rng_field(6, (2, K, mesh.n_nodes))
    f46 = _node_file(tmp_path / "d46" / "chl.nc", {"PhyChl": (("time", "depth", "nod2"), a46)},
                     n_records=2)
    f47 = _node_file(tmp_path / "d47" / "chl.nc", {"PhyChl": (("time", "depth", "nod2"), a47)},
                     n_records=2)
    ds, grid = _open_fesom2(_spec("bgc", "fesom2", f46, {"chl": "PhyChl"}), mesh, mode)
    assert grid.layouts == {"PhyChl": "layer"}
    rec = _read_fesom2(ds, 1, grid, ["PhyChl"], None, mode)["PhyChl"]
    assert np.array_equal(rec, a46[1, :KEEP - 1].astype(np.float64))
    ds, grid = _open_fesom2(_spec("bgc", "fesom2", f47, {"chl": "PhyChl"}), mesh, mode)
    assert grid.layouts == {"PhyChl": "interface"}
    rec = _read_fesom2(ds, 1, grid, ["PhyChl"], None, mode)["PhyChl"]
    assert np.array_equal(rec, a47[1, :KEEP].astype(np.float64))
    with xr.open_dataset(f46) as plain:
        old = Fesom2Reader.read_scalar_fields(plain, 1, mesh, ["PhyChl"], mode)["PhyChl"]
    assert old.shape == (KEEP, mesh.n_nodes)


# ---------------------------------------------------------------------------
# HEALPix: mesh and stores
# ---------------------------------------------------------------------------

def _hp_mesh(tmp_path, mode=None, *, levels=None):
    """The 105-node dual mesh of the ocean block at nside 16 (``uo``, ``vo``
    finite on :data:`OCEAN_PIX`), with ``levels`` as ``mesh.levels`` and cut
    to ``mode.max_levels`` as a run cuts it."""
    from kelp.readers import _apply_max_levels
    from kelp.readers.healpix import HealpixReader
    ocean = write_healpix_store(tmp_path / "ocean.nc",
                                {"uo": pixel_field({"ocean": 0.1}),
                                 "vo": pixel_field({"ocean": 0.0})})
    cfg = MeshConfig(type="healpix", meshpath=str(ocean),
                     levels=None if levels is None else [float(x) for x in levels])
    mesh = HealpixReader.load_mesh(cfg, mode_cfg=mode or _mode2d())
    _apply_max_levels(mesh, mode or _mode2d())
    return mesh


def _hp_store(path, fields, *, n_records=3, nside=NSIDE, cells=None, crs=True,
              epoch="2005-01-01 00:00:00", first_day=0, order="nest", attrs=None):
    """A HEALPix stream store: ``fields`` ``{name: (T, npix) or (T, L, npix)}``
    on the full sphere (in the cell order ``order``), or only the NEST pixels
    ``cells`` (an extract with ``healpix_index``); daily records at 23:15 as
    seconds since ``epoch``; ``attrs`` as global attributes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    secs = (np.arange(n_records, dtype=np.float64) + first_day) * 86400.0 + 83700.0
    data = {}
    for nm, a in fields.items():
        a = np.asarray(a, dtype=np.float64)
        if cells is not None:
            a = a[..., cells]
        dims = ("time", "value") if a.ndim == 2 else ("time", "level", "value")
        data[nm] = (dims, a)
    ds = xr.Dataset(data, coords={"time": ("time", secs,
                                           {"units": f"seconds since {epoch}",
                                            "calendar": "standard"})})
    if cells is not None:
        ds["healpix_index"] = (("value",), np.asarray(cells, dtype=np.int64))
    if crs:
        ds["crs"] = ((), np.int32(0), {"grid_mapping_name": "healpix",
                                       "healpix_nside": nside, "healpix_order": order})
    ds.attrs.update(dict(attrs or {}))
    ds.to_netcdf(p)
    return p


def _open_hp(spec, mesh, mode, **kw):
    from kelp.readers.healpix import HealpixReader
    ds = HealpixReader.open_stream(spec, mesh, mode, **kw)
    return ds, HealpixReader.stream_grid(ds, spec, mesh, mode)


def _read_hp(ds, index, grid, names, level, mode):
    from kelp.readers.healpix import HealpixReader
    return HealpixReader.read_stream_record(ds, index, grid, names, level, mode)


def _sphere(seed, shape):
    return np.random.default_rng(seed).uniform(0.0, 5.0, shape)


# ---------------------------------------------------------------------------
# HEALPix
# ---------------------------------------------------------------------------

def test_healpix_stream_same_nside(tmp_path):
    """At the run's nside 16: a full-sphere store and a regional extract (the
    node pixels and 40 more, with ``healpix_index``) give the store's values
    at the node pixels; a store at nside 8 is refused naming both nsides; an
    extract without one node pixel is refused; two stores of different time
    axes (3 and 4 records) are refused; one variable in two stores is
    refused.  Vertical, against ``K = 47``: a 46-level variable under
    ``max_levels: 20`` gives the first 19 levels at the node pixels, equal to
    ``read_scalar_fields`` of the store as a run's sampled scalar; a 19-level
    variable is refused against the full table; ``level: top`` reads level 0
    in that 3-D run and in a 2-D run with ``sigma_layer: 3``, where the same
    variable without it reads level 3.

    Mutants: the node pixels missing from an extract not checked -> red; the
    nside not compared -> red; the run mesh's own store index used for the
    extract -> red (values of other pixels); the level axis not checked at
    the open -> red (accepted until the first read)."""
    from kelp.readers.healpix import HealpixReader, _open_healpix_store
    mesh = _hp_mesh(tmp_path)
    pix = np.asarray(mesh._healpix_node_pix)
    assert mesh.n_nodes == 105 and set(pix) == set(OCEAN_PIX)
    field = _sphere(7, (3, NPIX))
    full = _hp_store(tmp_path / "full.nc", {"chl": field})
    ds, grid = _open_hp(_spec("bgc", "healpix", full, {"chl": "chl"}), mesh, _mode2d())
    assert grid.kind == "healpix" and grid.ncells == NPIX and grid.layouts == {"chl": "2d"}
    assert np.array_equal(_read_hp(ds, 2, grid, ["chl"], None, _mode2d())["chl"], field[2, pix])

    extra = np.setdiff1d(np.arange(NPIX), OCEAN_PIX)[::50][:40]
    cells = np.union1d(OCEAN_PIX, extra)
    ext = _hp_store(tmp_path / "ext.nc", {"chl": field}, cells=cells)
    ds, grid = _open_hp(_spec("bgc", "healpix", ext, {"chl": "chl"}), mesh, _mode2d())
    assert grid.ncells == cells.size
    for k in range(3):
        assert np.array_equal(_read_hp(ds, k, grid, ["chl"], None, _mode2d())["chl"],
                              field[k, pix])

    n8 = _hp_store(tmp_path / "n8.nc", {"chl": _sphere(8, (3, 12 * 8 * 8))}, nside=8)
    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", n8, {"chl": "chl"}), mesh, _mode2d())
    msg = str(exc.value)
    assert str(n8) in msg and "nside 8" in msg and "nside 16" in msg

    holed = _hp_store(tmp_path / "holed.nc", {"chl": field},
                      cells=np.setdiff1d(cells, [OCEAN_PIX[3]]))
    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", holed, {"chl": "chl"}), mesh, _mode2d())
    msg = str(exc.value)
    assert str(holed) in msg and "lacks 1 of the 105" in msg and f"{int(OCEAN_PIX[3])}" in msg

    a = _hp_store(tmp_path / "a.nc", {"chl": field})
    b = _hp_store(tmp_path / "b.nc", {"par": _sphere(9, (4, NPIX))}, n_records=4)
    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", [a, b], {"chl": "chl", "par": "par"}), mesh, _mode2d())
    assert "variables at different cadences or with different records" in str(exc.value)

    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", [a, full], {"chl": "chl"}), mesh, _mode2d())
    assert "chl is in two stores" in str(exc.value)

    # vertical: the full table K = 47 under max_levels 20
    mode = _mode3d()
    mesh3 = _hp_mesh(tmp_path / "m3", mode, levels=SIGMA47)
    assert mesh3.sigma.size == KEEP and mesh3.metadata["sigma_full"].size == K
    deep = _sphere(10, (3, K - 1, NPIX))
    st = _hp_store(tmp_path / "deep.nc", {"chl3": deep})
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"chl": "chl3"}), mesh3, mode)
    assert grid.layouts == {"chl3": "layer"}
    rec = _read_hp(ds, 1, grid, ["chl3"], None, mode)["chl3"]
    assert np.array_equal(rec, deep[1, :KEEP - 1][:, pix])
    plain = _open_healpix_store(st)
    try:
        ref = HealpixReader.read_scalar_fields(plain, 1, mesh3, ["chl3"], mode)["chl3"]
    finally:
        plain.close()
    assert np.array_equal(rec, ref)
    top = _read_hp(ds, 1, grid, {"par0": "chl3"}, "top", mode)["par0"]
    assert np.array_equal(top, deep[1, 0, pix])

    short = _hp_store(tmp_path / "short.nc", {"chl3": deep[:, :19]})
    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", short, {"chl": "chl3"}), mesh3, mode)
    msg = str(exc.value)
    assert msg.startswith("data.aux_streams.bgc: ")
    assert "19 entries" in msg and "K = 47" in msg

    mode2 = _mode2d(sigma_layer=3)
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"chl": "chl3"}), mesh, mode2)
    assert grid.layouts == {"chl3": "level"}
    assert np.array_equal(_read_hp(ds, 1, grid, ["chl3"], "top", mode2)["chl3"],
                          deep[1, 0, pix])
    assert np.array_equal(_read_hp(ds, 1, grid, ["chl3"], None, mode2)["chl3"],
                          deep[1, 3, pix])


def test_healpix_stream_nonfinite_kept(tmp_path, fresh_warnings):
    """Values as read: a record with NaN at one node pixel keeps NaN at that
    node (not zero), the other nodes their values; an all-NaN record is read
    (not refused) as NaN everywhere.  In a 3-D run a column ``NaN, 1, 2, NaN,
    ...`` reads ``NaN, 1, 2, 2, ...`` (forward-filled down the column, the
    surface NaN kept).

    Mutant: ``_zero_nonfinite_inplace`` applied to the record -> red (0 in
    place of NaN)."""
    mesh = _hp_mesh(tmp_path)
    pix = np.asarray(mesh._healpix_node_pix)
    j = 5
    field = _sphere(11, (2, NPIX))
    field[0, pix[j]] = np.nan
    field[1, :] = np.nan
    st = _hp_store(tmp_path / "chl.nc", {"chl": field}, n_records=2)
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"chl": "chl"}), mesh, _mode2d())
    rec0 = _read_hp(ds, 0, grid, ["chl"], None, _mode2d())["chl"]
    assert np.isnan(rec0[j]) and np.isfinite(np.delete(rec0, j)).all()
    assert np.array_equal(np.delete(rec0, j), np.delete(field[0, pix], j))
    rec1 = _read_hp(ds, 1, grid, ["chl"], None, _mode2d())["chl"]
    assert rec1.shape == (mesh.n_nodes,) and np.isnan(rec1).all()

    mode = _mode3d()
    mesh3 = _hp_mesh(tmp_path / "m3", mode, levels=SIGMA47)
    deep = _sphere(12, (1, K - 1, NPIX))
    col = np.full(K - 1, np.nan)
    col[1], col[2] = 1.0, 2.0
    deep[0, :, pix[j]] = col
    st3 = _hp_store(tmp_path / "deep.nc", {"chl3": deep}, n_records=1)
    ds, grid = _open_hp(_spec("bgc", "healpix", st3, {"chl": "chl3"}), mesh3, mode)
    rec = _read_hp(ds, 0, grid, ["chl3"], None, mode)["chl3"]
    want = np.full(KEEP - 1, 2.0)
    want[0], want[1] = np.nan, 1.0
    assert np.array_equal(rec[:, j], want, equal_nan=True)
    other = np.delete(np.arange(mesh3.n_nodes), j)
    assert np.array_equal(rec[:, other], deep[0, :KEEP - 1][:, pix[other]])


def test_healpix_stream_needs_the_dual_mesh(tmp_path):
    """A HEALPix stream on a FESOM2 run's mesh is refused (a HEALPix run's
    mesh only), and a FESOM2 stream on a HEALPix mesh likewise."""
    fmesh = _fesom2_mesh(tmp_path / "f")
    hmesh = _hp_mesh(tmp_path / "h")
    st = _hp_store(tmp_path / "chl.nc", {"chl": _sphere(13, (3, NPIX))})
    with pytest.raises(ValueError, match="HEALPix run"):
        _open_hp(_spec("bgc", "healpix", st, {"chl": "chl"}), fmesh, _mode2d())
    nodes = _node_file(tmp_path / "n.nc", {"PhyChl": (("time", "nod2"),
                                                      np.ones((3, hmesh.n_nodes), np.float32))})
    with pytest.raises(ValueError, match="FESOM2 run"):
        _open_fesom2(_spec("bgc", "fesom2", nodes, {"chl": "PhyChl"}), hmesh, _mode2d())


def test_mesh_grid_records_the_run_mesh(tmp_path):
    """The grid carries the run's mesh (read at every record: a later
    ``max_levels`` cut is seen) and, for HEALPix, its own gather tables, so
    the run's mesh gets no stream index and no cache entry."""
    mode = _mode3d(max_levels=None)
    mesh = _hp_mesh(tmp_path, mode, levels=SIGMA47)
    deep = _sphere(14, (1, K - 1, NPIX))
    st = _hp_store(tmp_path / "deep.nc", {"chl3": deep}, n_records=1)
    before = dict(vars(mesh))
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"chl": "chl3"}), mesh, mode)
    assert grid.mesh is mesh
    assert _read_hp(ds, 0, grid, ["chl3"], None, mode)["chl3"].shape == (K - 1, mesh.n_nodes)
    from kelp.readers import _apply_max_levels
    cut = dataclasses.replace(mode, max_levels=KEEP)
    _apply_max_levels(mesh, cut)
    assert _read_hp(ds, 0, grid, ["chl3"], None, cut)["chl3"].shape == (KEEP - 1, mesh.n_nodes)
    assert mesh._healpix_data_idx is before["_healpix_data_idx"]
    assert getattr(mesh, "_healpix_chunk_tables", None) is before.get("_healpix_chunk_tables")


# ---------------------------------------------------------------------------
# HEALPix: ordering, frame rule, geometry, K-level layers, zoom, w names;
# FESOM2: the mesh checked first
# ---------------------------------------------------------------------------

def _to_ring(a):
    """A NEST-ordered field (cells last) in RING order."""
    import healpy as hp
    out = np.empty_like(a)
    out[..., hp.nest2ring(NSIDE, np.arange(NPIX))] = a
    return out


def test_healpix_stream_ring_ordering(tmp_path):
    """A RING primary store gives a mesh whose own store ordering is RING;
    a RING stream on it reads the stream's values at the node pixels
    (``nest2ring``), equal to the NEST stream of the same values on the NEST
    run.  A NEST stream on the RING run and a RING stream on the NEST run
    are refused naming both orderings.

    Mutants: the run's ordering taken from ``metadata["healpix_order"]``
    (always ``nest``) -> red (the RING stream refused on the RING run); the
    RING branch using the NEST pixels as the store index -> red (values of
    other cells)."""
    from kelp.readers import _apply_max_levels
    from kelp.readers.healpix import HealpixReader
    ocean = write_healpix_store(tmp_path / "ocean_ring.nc",
                                {"uo": _to_ring(pixel_field({"ocean": 0.1})),
                                 "vo": _to_ring(pixel_field({"ocean": 0.0}))},
                                order="ring")
    ring_mesh = HealpixReader.load_mesh(MeshConfig(type="healpix", meshpath=str(ocean)),
                                        mode_cfg=_mode2d())
    _apply_max_levels(ring_mesh, _mode2d())
    assert ring_mesh._healpix_data_order == "ring"
    assert ring_mesh.metadata["healpix_order"] == "nest"
    pix = np.asarray(ring_mesh._healpix_node_pix)
    assert set(pix) == set(OCEAN_PIX)

    field = _sphere(21, (3, NPIX))                       # NEST order
    ring_st = _hp_store(tmp_path / "chl_ring.nc", {"chl": _to_ring(field)}, order="ring")
    nest_st = _hp_store(tmp_path / "chl_nest.nc", {"chl": field})
    ds, grid = _open_hp(_spec("bgc", "healpix", ring_st, {"chl": "chl"}), ring_mesh, _mode2d())
    assert grid.order == "ring"
    for k in range(3):
        assert np.array_equal(_read_hp(ds, k, grid, ["chl"], None, _mode2d())["chl"],
                              field[k, pix])

    nest_mesh = _hp_mesh(tmp_path / "nest")
    nds, ngrid = _open_hp(_spec("bgc", "healpix", nest_st, {"chl": "chl"}), nest_mesh,
                          _mode2d())
    assert np.array_equal(_read_hp(nds, 1, ngrid, ["chl"], None, _mode2d())["chl"],
                          _read_hp(ds, 1, grid, ["chl"], None, _mode2d())["chl"])

    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", nest_st, {"chl": "chl"}), ring_mesh, _mode2d())
    msg = str(exc.value)
    assert str(nest_st) in msg and "nest ordering" in msg and "ring ordering" in msg
    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", ring_st, {"chl": "chl"}), nest_mesh, _mode2d())
    msg = str(exc.value)
    assert str(ring_st) in msg and "is at nside 16, ring ordering" in msg
    assert "nside 16, nest ordering" in msg


def test_healpix_stream_frame_rule_on_vector_roles(tmp_path):
    """A store written in FESOM2's rotated frame (autorotate 0, force
    rotation 1) is refused for the roles named in ``vector_roles`` with the
    frame rule's own message after the stream prefix; the same store is
    read when its roles are scalars, and a rotated store holding only a
    scalar role is read beside a geographic vector store.

    Mutant: the frame rule skipped -> red; run on every store -> red."""
    mesh = _hp_mesh(tmp_path)
    pix = np.asarray(mesh._healpix_node_pix)
    u = _sphere(31, (3, NPIX))
    v = _sphere(32, (3, NPIX))
    rot = _hp_store(tmp_path / "uv_rot.nc", {"uice": u, "vice": v})
    _set_frame(rot, 0, 1)
    spec = _spec("ice", "healpix", rot, {"u": "uice", "v": "vice"})
    with pytest.raises(ValueError) as exc:
        _open_hp(spec, mesh, _mode2d(), vector_roles=("u", "v"))
    assert str(exc.value) == "data.aux_streams.ice: " + _refusal(str(rot), 1)

    ds, grid = _open_hp(spec, mesh, _mode2d())
    rec = _read_hp(ds, 2, grid, {"u": "uice", "v": "vice"}, None, _mode2d())
    assert np.array_equal(rec["u"], u[2, pix]) and np.array_equal(rec["v"], v[2, pix])

    geo = _hp_store(tmp_path / "uv_geo.nc", {"uice": u, "vice": v})
    _set_frame(geo, 1, 1)
    conc = _hp_store(tmp_path / "conc_rot.nc", {"aice": _sphere(33, (3, NPIX))})
    _set_frame(conc, 0, 1)
    both = _spec("ice", "healpix", [geo, conc],
                 {"u": "uice", "v": "vice", "concentration": "aice"})
    ds, grid = _open_hp(both, mesh, _mode2d(), vector_roles=("u", "v"))
    assert set(grid.layouts) == {"uice", "vice", "aice"}


@pytest.mark.filterwarnings("ignore:healpix pixel mesh:RuntimeWarning")
def test_healpix_stream_refused_on_pixel_geometry(tmp_path):
    """A HEALPix run in the pixel geometry has no node fields: a stream on
    its mesh is refused naming ``mesh.healpix_geometry: dual``.

    Mutant: the pixel-geometry check removed -> red (another message)."""
    from kelp.readers.healpix import HealpixReader
    ocean = write_healpix_store(tmp_path / "ocean.nc",
                                {"uo": pixel_field({"ocean": 0.1}),
                                 "vo": pixel_field({"ocean": 0.0})})
    mesh = HealpixReader.load_mesh(MeshConfig(type="healpix", meshpath=str(ocean),
                                              healpix_geometry="pixel"),
                                   mode_cfg=_mode2d())
    assert mesh.metadata["healpix_geometry"] == "pixel"
    st = _hp_store(tmp_path / "chl.nc", {"chl": _sphere(41, (3, NPIX))})
    with pytest.raises(ValueError) as exc:
        _open_hp(_spec("bgc", "healpix", st, {"chl": "chl"}), mesh, _mode2d())
    msg = str(exc.value)
    assert msg.startswith("data.aux_streams.bgc: ") and "mesh.healpix_geometry: dual" in msg


def test_healpix_stream_k_entries_last_level(tmp_path):
    """Against ``K = 47`` under ``max_levels: 20``: a variable on K entries
    whose last level is empty at the node columns (data at other cells only)
    is a layer field and reads the first 19 levels at the node pixels; with
    data in the last level at one node column the open passes and the read
    is refused (1 of the 105 columns), while ``level: top`` reads level 0.

    Mutant: the last-plane count not checked -> red (the read passes)."""
    mode = _mode3d()
    mesh = _hp_mesh(tmp_path, mode, levels=SIGMA47)
    pix = np.asarray(mesh._healpix_node_pix)
    deep = _sphere(51, (2, K, NPIX))
    deep[:, K - 1, pix] = np.nan                          # empty at the nodes
    st = _hp_store(tmp_path / "k_empty.nc", {"chl3": deep}, n_records=2)
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"chl": "chl3"}), mesh, mode)
    assert grid.layouts == {"chl3": "layer"}
    rec = _read_hp(ds, 1, grid, ["chl3"], None, mode)["chl3"]
    assert np.array_equal(rec, deep[1, :KEEP - 1][:, pix])

    full = deep.copy()
    full[1, K - 1, pix[7]] = 3.0
    st2 = _hp_store(tmp_path / "k_data.nc", {"chl3": full}, n_records=2)
    ds, grid = _open_hp(_spec("bgc", "healpix", st2, {"chl": "chl3"}), mesh, mode)
    assert np.array_equal(_read_hp(ds, 0, grid, ["chl3"], None, mode)["chl3"],
                          full[0, :KEEP - 1][:, pix])
    with pytest.raises(ValueError) as exc:
        _read_hp(ds, 1, grid, ["chl3"], None, mode)
    msg = str(exc.value)
    assert "K = 47 entries" in msg and "last level carries data at 1 of the 105" in msg
    assert np.array_equal(_read_hp(ds, 1, grid, {"par0": "chl3"}, "top", mode)["par0"],
                          full[1, 0, pix])


def test_healpix_stream_zoom_without_crs(tmp_path):
    """A store without a healpix ``crs`` is read at nside ``2**healpix_zoom``
    in NEST order (zoom 4 = nside 16: the store's values at the node
    pixels); zoom 3 is refused as nside 8, and no zoom is refused naming
    ``healpix_zoom``.

    Mutant: the zoom read as ``2**(zoom + 1)`` -> red."""
    mesh = _hp_mesh(tmp_path)
    pix = np.asarray(mesh._healpix_node_pix)
    field = _sphere(61, (3, NPIX))
    st = _hp_store(tmp_path / "nocrs.nc", {"chl": field}, crs=False)
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"chl": "chl"}, healpix_zoom=4),
                        mesh, _mode2d())
    assert np.array_equal(_read_hp(ds, 2, grid, ["chl"], None, _mode2d())["chl"],
                          field[2, pix])
    with pytest.raises(ValueError, match="nside 8"):
        _open_hp(_spec("bgc", "healpix", st, {"chl": "chl"}, healpix_zoom=3), mesh, _mode2d())
    with pytest.raises(ValueError, match="set healpix_zoom"):
        _open_hp(_spec("bgc", "healpix", st, {"chl": "chl"}), mesh, _mode2d())


def test_healpix_stream_w_named_variable(tmp_path):
    """A stream's variable named like a vertical-velocity alias (``wo``) or
    like ``mode.var_w`` is a field of the stream, not the run's W: it is
    read as any other (2-D, ``level: top`` in a 3-D run).  The primary
    scalar read keeps refusing those names.

    Mutant: the stream read refusing the W names -> red."""
    from kelp.readers.healpix import HealpixReader, _open_healpix_store
    mesh = _hp_mesh(tmp_path)
    pix = np.asarray(mesh._healpix_node_pix)
    wo = _sphere(71, (3, NPIX))
    sink = _sphere(72, (3, NPIX))
    st = _hp_store(tmp_path / "w.nc", {"wo": wo, "wsink": sink})
    mode = _mode2d(var_w="wsink")
    ds, grid = _open_hp(_spec("bgc", "healpix", st, {"a": "wo", "b": "wsink"}), mesh, mode)
    rec = _read_hp(ds, 1, grid, {"a": "wo", "b": "wsink"}, None, mode)
    assert np.array_equal(rec["a"], wo[1, pix]) and np.array_equal(rec["b"], sink[1, pix])

    mode3 = _mode3d()
    mesh3 = _hp_mesh(tmp_path / "m3", mode3, levels=SIGMA47)
    deep = _sphere(73, (3, K - 1, NPIX))
    st3 = _hp_store(tmp_path / "w3.nc", {"w": deep})
    ds, grid = _open_hp(_spec("bgc", "healpix", st3, {"a": "w"}), mesh3, mode3)
    assert np.array_equal(_read_hp(ds, 2, grid, {"a": "w"}, "top", mode3)["a"],
                          deep[2, 0, pix])

    plain = _open_healpix_store(st)
    try:
        for nm in ("wo", "wsink"):
            with pytest.raises(ValueError, match="is the vertical velocity"):
                HealpixReader.read_scalar_fields(plain, 1, mesh, [nm], mode)
    finally:
        plain.close()


def test_fesom2_stream_mesh_checked_first(tmp_path):
    """A FESOM2 stream on another run's mesh is refused naming the FESOM2
    mesh before any file is opened: a FESOM2 file of another node count, and
    a path that does not exist, both give that refusal.

    Mutant: the mesh checked only after the files -> red (the node count or
    the missing file named)."""
    hmesh = _hp_mesh(tmp_path / "h")
    nodes = _node_file(tmp_path / "n25.nc", {"PhyChl": (("time", "nod2"),
                                                        np.ones((3, 25), np.float32))})
    for path in (nodes, tmp_path / "nowhere.nc"):
        with pytest.raises(ValueError) as exc:
            _open_fesom2(_spec("bgc", "fesom2", path, {"chl": "PhyChl"}), hmesh, _mode2d())
        msg = str(exc.value)
        assert msg.startswith("data.aux_streams.bgc: ")
        assert "mesh of a FESOM2 run (mesh.type: fesom2)" in msg
