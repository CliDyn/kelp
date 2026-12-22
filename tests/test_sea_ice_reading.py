"""Reading the fields of a pure-ice run (the primary velocity masked by a
concentration).

- ``mesh.wet_mask_vars``: the HEALPix wet mask from named variables of
  ``mesh.meshpath`` (an ocean-velocity store), the data store's grid checked
  against it in ``prepare``; dropped from the run record, the statistics
  compatibility record and the shared-fields tag while unset.
- FESOM2: the concentration assembled like ``mode.sample_vars`` in the
  yearly layout ``<var>.fesom.<YYYY>.nc`` (``extra_vars``); in a pure-ice
  run a directory that is not in that layout, or whose years have a gap, is
  refused before the broad ``u*``/``v*`` glob; a separate ``v`` file is
  attached under ``mode.var_v``.
- HEALPix reads with ``ice``: the 5 % non-finite guard counts the wet nodes
  whose concentration reaches the floor, a record without a finite ``v`` or
  concentration is open water (one warning) instead of the joined-store
  refusal, and non-finite ``u``, ``v`` are not zeroed; the startup probes
  take the same open-water rule for the concentration.
- The concentration stays in the step's payload when statistics also sample
  it; ``kelp info`` and ``run_tracking`` open it.

The HEALPix stores (nside 16): an ocean block of 105 dual-mesh nodes and an
ice block of 25 nodes at its western end (``tests/_sea_ice_synth.py``).  Only
synthetic files in ``tmp_path``.  New names are imported inside the tests.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr

from kelp.engine import registry
from tests._module_masked import Masked
from tests._sea_ice_meshes import lonlat_mesh
from tests._sea_ice_synth import (ICE_PIX, NPIX, OCEAN_PIX, fesom2_ice_case,
                                  healpix_ice_seeds, healpix_ice_set, pixel_field,
                                  sea_ice_yaml, write_fesom2_single, write_fesom2_yearly,
                                  write_healpix_store, write_seeds)

#: the masked-primary requirement of a pure-ice run, as the registry records it
PRIMARY_MASK = ("masked", "a_ice", 0.01)


@pytest.fixture
def masked(monkeypatch):
    """The test module ``masked`` (one ``masked_uv`` requirement on
    ``a_ice``) registered for the test only."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Masked)
    return monkeypatch


@pytest.fixture
def fresh_warnings(monkeypatch):
    """The HEALPix reader's once-per-process warnings, emptied for the test."""
    import kelp.readers.healpix as hpx
    monkeypatch.setattr(hpx, "_WARNED", set())


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


def _mode(**kw):
    from kelp.core.config import ModeConfig
    base = dict(Fdrift2D=True, Fdrift3D=False, var_u="uice", var_v="vice")
    base.update(kw)
    return ModeConfig(**base)


def _ice(conc_var="a_ice", floor=0.01, scale=1.0):
    from kelp.readers.healpix import IceReadArgs
    return IceReadArgs(conc_var=conc_var, floor=floor, scale=scale)


def _small_mesh():
    """A 5 x 5 node lon/lat patch at 70-72 N (25 nodes)."""
    return lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)


# ---------------------------------------------------------------------------
# mesh.wet_mask_vars and the records
# ---------------------------------------------------------------------------

#: sha256 of the run record and of the compatibility record's run section, and
#: the shared-fields tag, of the configuration of :func:`_record_config` on the
#: source before ``mesh.wet_mask_vars`` existed (kelp version patched to "x",
#: every path missing)
_BASE = {
    "healpix": ("975aabc6c550ab19295ecff5494e1faa7f3dcb53d0afa9d168a9f3df7bcb929a",
                "a3c5bf5778b7de500f69691d446f31e45690e952adb9465b8507533195cb235a",
                "ccf5755746eb0efb"),
    "fesom2": ("c4a20da6637bb0c8b02601daf60e202b310f9a383c3c179fc83fc91336142e09",
               "d894bfcfd1bb050295188905d5294705746b05584b5a54d0bd1e5b1baedd985b",
               "96543c1aaeeab01f"),
}


def _record_config(mesh_type, **mesh_kw):
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, NumericsConfig,
                                  TimeConfig)
    return AppConfig(mesh=MeshConfig(type=mesh_type, meshpath="no_such_mesh_store.nc",
                                     **mesh_kw),
                     data=DataConfig(ncinput="no_such_data_store.nc",
                                     inicloud="no_such_seeds.dat"),
                     mode=_mode(),
                     numerics=NumericsConfig(dt=86400.0, shared_fields_generation="g1"),
                     time=TimeConfig(n_steps=2))


def _records(cfg, primary_mask=None):
    from kelp import resume, tracking
    from kelp.statistics import collection
    rr = resume.run_record(cfg, None, selection={}, outputs={})
    run = resume.run_sections(cfg, None, temporal_interp=True, composition=None,
                              time_averaging=None, skip=collection._COMPAT_SKIP,
                              drop_if_none=collection._COMPAT_DROP_IF_NONE)["run"]
    compat = collection._canonical_json(run)
    kw = {} if primary_mask is None else {"primary_mask": primary_mask}
    return rr, compat, tracking._shared_fields_tag(cfg, **kw)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("bad", ["uo", [], ["a", "b", "c"], [""], ["uo", 1], [None], 5,
                                 ["uo", "  "]])
def test_wet_mask_vars_values_refused(bad):
    """``mesh.wet_mask_vars`` is a list of one or two non-empty names; every
    other value is refused naming the key.

    Mutant: accept a bare string (``"uo"`` as four names) -> red."""
    from kelp.core.config import MeshConfig
    with pytest.raises(ValueError, match="mesh.wet_mask_vars"):
        MeshConfig(type="healpix", wet_mask_vars=bad)


def test_wet_mask_vars_parse_and_records(tmp_path, monkeypatch):
    """One or two names are kept as a list of str; the key on another mesh
    type is refused; unset, the run record, the compatibility record's run
    section and the shared-fields tag of a HEALPix and a FESOM2 configuration
    are those of the source before the key existed (committed hashes); set,
    the run record and the compatibility record carry it and the tag
    changes.

    Mutant: ``wet_mask_vars`` not in ``RUN_RECORD_DROP_IF_NONE`` -> red (the
    run record of every run gains ``"wet_mask_vars":null``)."""
    from kelp import tracking
    from kelp.core.config import MeshConfig
    assert MeshConfig(type="healpix", wet_mask_vars=["uo", "vo"]).wet_mask_vars == ["uo", "vo"]
    assert MeshConfig(type="healpix", wet_mask_vars=("uo",)).wet_mask_vars == ["uo"]
    assert MeshConfig(type="healpix").wet_mask_vars is None
    with pytest.raises(ValueError) as exc:
        MeshConfig(type="fesom2", wet_mask_vars=["uo"])
    assert str(exc.value) == "mesh.wet_mask_vars applies to mesh.type healpix only"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tracking, "_kelp_version", lambda: "x")
    for mesh_type, (rr_sha, compat_sha, tag) in _BASE.items():
        rr, compat, got_tag = _records(_record_config(mesh_type))
        assert (_sha(rr), _sha(compat), got_tag) == (rr_sha, compat_sha, tag), mesh_type
        assert "wet_mask_vars" not in rr and "wet_mask_vars" not in compat
    rr, compat, got_tag = _records(_record_config("healpix", wet_mask_vars=["uo", "vo"]))
    assert '"wet_mask_vars":["uo","vo"]' in rr
    assert '"wet_mask_vars":["uo","vo"]' in compat
    assert got_tag != _BASE["healpix"][2]


# ---------------------------------------------------------------------------
# FESOM2: the concentration in the yearly layout; the layouts pure ice reads
# ---------------------------------------------------------------------------

def test_fesom2_extra_vars_yearly(tmp_path):
    """Yearly ``uice``, ``vice``, ``a_ice`` for 2005 and 2006, three daily
    records each, every file counting from its own 1 January: with
    ``extra_vars=("a_ice",)`` the merged dataset holds ``a_ice`` on the merged
    six-record axis (values 0.5 + 0.01 k of record k); without it, as before,
    no ``a_ice``; with ``a_ice.fesom.2006.nc`` missing the run is refused
    naming ``a_ice`` as a required variable.

    Mutant: ``extra`` not added to ``_wanted_var_names`` -> red (no
    ``a_ice``)."""
    from kelp.readers.fesom2 import Fesom2Reader
    mesh = _small_mesh()
    case = fesom2_ice_case(tmp_path, mesh, values={"a_ice": lambda k: 0.5 + 0.01 * k})
    ds = Fesom2Reader.open_dataset(str(case.data_dir), mode_cfg=_mode(),
                                   extra_vars=("a_ice",))
    try:
        assert {"uice", "vice", "a_ice"} <= set(ds.data_vars)
        assert ds["a_ice"].sizes["time"] == 6
        assert np.array_equal(ds["a_ice"]["time"].values, ds["uice"]["time"].values)
        t = ds["time"].values
        assert np.all(t[1:] > t[:-1])
        got = np.asarray(ds["a_ice"].values, dtype=np.float64)[:, 0]
        np.testing.assert_allclose(got, 0.5 + 0.01 * np.arange(6), rtol=0, atol=1e-6)
    finally:
        ds.close()
    ds = Fesom2Reader.open_dataset(str(case.data_dir), mode_cfg=_mode())
    try:
        assert "a_ice" not in ds.data_vars
    finally:
        ds.close()
    (case.data_dir / "a_ice.fesom.2006.nc").unlink()
    with pytest.raises(ValueError, match="required variable 'a_ice'") as exc:
        Fesom2Reader.open_dataset(str(case.data_dir), mode_cfg=_mode(),
                                  extra_vars=("a_ice",))
    assert "2006" in str(exc.value)


_LAYOUT = ("pure ice reads a FESOM2 directory only in the yearly layout "
           "<var>.fesom.<YYYY>.nc with consecutive years; ")


def test_pure_ice_layout_refused_before_glob(tmp_path):
    """A directory with ``uice.nc``, ``vice.nc``, ``a_ice.nc`` (no year
    tokens) and one with the years 2005 and 2007: a pure-ice open
    (``extra_vars``) refuses both with the layout message naming the variable
    and what was found; the same directories in an ocean open behave as
    before (the first through the broad ``u*``/``v*`` glob, the second merged
    with the year-gap warning).

    Mutant: the gap check placed after ``_multifile_open`` returns -> red
    (2005/2007 accepted: ``_multifile_open`` returns the merged set with a
    warning)."""
    from kelp.readers.fesom2 import Fesom2Reader
    n = _small_mesh().n_nodes
    flat = tmp_path / "flat"
    for nm, val in (("uice", 0.1), ("vice", 0.0), ("a_ice", 0.9)):
        write_fesom2_single(flat / f"{nm}.nc", {nm: val}, n_nodes=n, n_records=3)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(flat), mode_cfg=_mode(), extra_vars=("a_ice",))
    assert str(exc.value).startswith(_LAYOUT + "uice: no file uice.fesom.<YYYY>.nc")
    ds = Fesom2Reader.open_dataset(str(flat), mode_cfg=_mode())
    try:
        assert {"u", "v"} <= set(ds.data_vars)
    finally:
        ds.close()

    gap = tmp_path / "gap"
    for nm in ("uice", "vice", "a_ice"):
        write_fesom2_yearly(gap, nm, {2005: 2, 2007: 2}, 0.1, n_nodes=n)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(gap), mode_cfg=_mode(), extra_vars=("a_ice",))
    assert str(exc.value) == _LAYOUT + "uice: years 2005, 2007 (missing 2006)"
    with pytest.warns(RuntimeWarning, match="non-consecutive years"):
        ds = Fesom2Reader.open_dataset(str(gap), mode_cfg=_mode())
    try:
        assert ds.sizes["time"] == 4
    finally:
        ds.close()


def test_separate_v_file_attached_as_var_v(tmp_path):
    """A single FESOM2 file with ``uice``, ``a_ice`` (and, in a second case, an
    ocean ``v`` too) and ``data.ncinput_v`` holding ``vice`` = 0.07: a
    pure-ice open (``extra_vars=("a_ice",)``) attaches ``vice`` with the
    values of the v file in both cases; a v file in the model's rotated frame
    is refused by the frame rule; a v file without ``vice`` is refused naming
    it and its variables; an ocean open (``extra_vars=()``) gives ``v`` as
    before (the v file's variable when the u file has no ``v``, else the u
    file's own ``v``) and no ``vice``.

    Mutant: the separate file attached as ``v`` in the pure-ice branch ->
    red (``vice`` missing)."""
    from kelp.readers.fesom2 import Fesom2Reader
    n = _small_mesh().n_nodes
    u1 = write_fesom2_single(tmp_path / "ice.nc", {"uice": 0.1, "a_ice": 0.9},
                             n_nodes=n, n_records=3)
    u2 = write_fesom2_single(tmp_path / "ice_v.nc", {"uice": 0.1, "a_ice": 0.9, "v": -0.3},
                             n_nodes=n, n_records=3)
    vf = write_fesom2_single(tmp_path / "vice.nc", {"vice": 0.07}, n_nodes=n, n_records=3)
    for uf in (u1, u2):
        ds = Fesom2Reader.open_dataset(str(uf), v_path=str(vf), mode_cfg=_mode(),
                                       extra_vars=("a_ice",))
        try:
            np.testing.assert_allclose(np.asarray(ds["vice"].values, float), 0.07, atol=1e-7)
            assert ds["vice"].dims == ("time", "nod2")
        finally:
            ds.close()
    ds = Fesom2Reader.open_dataset(str(u1), v_path=str(vf), mode_cfg=_mode())
    try:
        assert "vice" not in ds.data_vars
        np.testing.assert_allclose(np.asarray(ds["v"].values, float), 0.07, atol=1e-7)
    finally:
        ds.close()
    ds = Fesom2Reader.open_dataset(str(u2), v_path=str(vf), mode_cfg=_mode())
    try:
        assert "vice" not in ds.data_vars
        np.testing.assert_allclose(np.asarray(ds["v"].values, float), -0.3, atol=1e-7)
    finally:
        ds.close()

    rot = write_fesom2_single(tmp_path / "vice_rot.nc", {"vice": 0.07}, n_nodes=n,
                              n_records=3, attrs={"FESOM_autorotate_back_to_geo": 0,
                                                  "FESOM_force_rotation": -1})
    with pytest.raises(ValueError, match="rotated frame") as exc:
        Fesom2Reader.open_dataset(str(u1), v_path=str(rot), mode_cfg=_mode(),
                                  extra_vars=("a_ice",))
    assert str(exc.value).startswith(str(rot))
    other = write_fesom2_single(tmp_path / "vfoo.nc", {"vfoo": 0.07}, n_nodes=n, n_records=3)
    with pytest.raises(ValueError) as exc:
        Fesom2Reader.open_dataset(str(u1), v_path=str(other), mode_cfg=_mode(),
                                  extra_vars=("a_ice",))
    assert str(exc.value) == (f"data.ncinput_v {other} has no variable vice; "
                              "variables present: ['vfoo']")


# ---------------------------------------------------------------------------
# the concentration in the step payload
# ---------------------------------------------------------------------------

def test_concentration_kept_in_payload(tmp_path, masked):
    """A FESOM2 pure-ice run (yearly ``uice`` 0.1 m/s, ``vice`` 0, ``a_ice``
    0.9 on a 25-node patch, two daily RK2 steps) whose ``statistics.variables``
    lists ``a_ice`` and whose ``mode.sample_vars`` does not: every step
    function call gets ``a_ice`` in the scalars of its field pair (the ice
    kernel reads it there), and the trajectory store has no ``a_ice``
    variable.

    Mutant: ``conc_var`` left in the statistics-only set -> red (the step's
    fields carry no ``a_ice``)."""
    import kelp.tracking as tracking
    from kelp.core.config import load_config
    mesh = _small_mesh()
    case = fesom2_ice_case(tmp_path, mesh, seeds=[(1.0, 71.0), (0.7, 70.6)])
    stats = {
        "grids": {"ll": {"lonlat": {"lon": [0.0, 2.0, 0.5], "lat": [70.0, 72.0, 0.5]}}},
        "variables": ["a_ice"],
        "quantities": {"a_ice": {"quantum": 0.001, "max": 1.0}},
        "items": [{"name": "conc", "type": "sums", "grid": "ll", "by": ["cell"],
                   "quantities": ["a_ice"]}],
    }
    cfg_path = sea_ice_yaml(tmp_path, mesh={"type": "fesom2", "meshpath": str(case.mesh_path)},
                            data={"ncinput": str(case.data_dir), "inicloud": str(case.seeds)},
                            modules={"masked": {"conc_var": "a_ice"}}, statistics=stats)
    config = load_config(str(cfg_path))
    seen = []
    real = tracking._step_direct

    def spy(step_fn, state, vel, *args, **kwargs):
        seen.append((set((vel.scalars or {}).keys()),
                     set((getattr(kwargs.get("vel_next"), "scalars", None) or {}).keys())))
        return real(step_fn, state, vel, *args, **kwargs)

    masked.setattr(tracking, "_step_direct", spy)
    tracking.run_tracking(config)
    assert len(seen) == 2
    for now, nxt in seen:
        assert "a_ice" in now and "a_ice" in nxt
    with xr.open_dataset(tmp_path / "out.nc") as out:
        assert "a_ice" not in out.variables


def test_concentration_read_without_sampling_or_statistics(tmp_path, masked):
    """The standard pure-ice run: the FESOM2 case of
    :func:`test_concentration_kept_in_payload` with no ``statistics`` section
    and no ``mode.sample_vars`` — nothing but the module asks for ``a_ice``.
    Every step function call still gets ``a_ice`` in the scalars of both
    fields of its pair, and the trajectory store has no ``a_ice``.

    Mutant: the concentration not added to the per-step reads in
    ``run_tracking`` (the ``for name in conc_vars`` loop) -> red (no
    ``a_ice`` in the step's fields)."""
    import kelp.tracking as tracking
    from kelp.core.config import load_config
    mesh = _small_mesh()
    case = fesom2_ice_case(tmp_path, mesh, seeds=[(1.0, 71.0), (0.7, 70.6)])
    cfg_path = sea_ice_yaml(tmp_path, mesh={"type": "fesom2", "meshpath": str(case.mesh_path)},
                            data={"ncinput": str(case.data_dir), "inicloud": str(case.seeds)},
                            modules={"masked": {"conc_var": "a_ice"}})
    config = load_config(str(cfg_path))
    assert config.statistics is None and not config.mode.sample_vars
    seen = []
    real = tracking._step_direct

    def spy(step_fn, state, vel, *args, **kwargs):
        seen.append((set((vel.scalars or {}).keys()),
                     set((getattr(kwargs.get("vel_next"), "scalars", None) or {}).keys())))
        return real(step_fn, state, vel, *args, **kwargs)

    masked.setattr(tracking, "_step_direct", spy)
    tracking.run_tracking(config)
    assert len(seen) == 2
    for now, nxt in seen:
        assert "a_ice" in now and "a_ice" in nxt
    with xr.open_dataset(tmp_path / "out.nc") as out:
        assert "a_ice" not in out.variables


# ---------------------------------------------------------------------------
# HEALPix: the wet mask from the ocean store, the grid check
# ---------------------------------------------------------------------------

def _hp_mesh_cfg(path, **kw):
    from kelp.core.config import MeshConfig
    return MeshConfig(type="healpix", meshpath=str(path), **kw)


def _hp_open(st, mode=None, scalars=("a_ice",), extra_scalar_paths=()):
    from kelp.readers.healpix import HealpixReader
    return HealpixReader.open_dataset(str(st.uice), v_path=str(st.vice),
                                      mode_cfg=mode or _mode(),
                                      scalar_paths=[str(st.a_ice), *map(str, extra_scalar_paths)],
                                      scalar_names=list(scalars))


def test_healpix_wet_mask_from_ocean_store(tmp_path):
    """Ice store NaN in open water, ocean store finite (``uo``, ``vo``, no
    ``uice``): with ``wet_mask_vars: [uo, vo]`` (or ``[uo]``) the mesh is the
    ocean store's (105 nodes), it records the wet-mask store and names and
    carries no ``healpix_wet_mask = "u"`` stamp; built from the ice store it
    has the 25 ice nodes and the stamp; a name the store does not hold is
    refused naming the store.  ``prepare`` accepts the ice stores on that
    mesh and refuses, in a 2-D run and without a mode, a data store of
    another nside, naming both stores; it refuses as well a RING store of the
    same nside and cell count (the ordering) and, with stores without a
    ``crs`` (the ocean store at ``healpix_zoom: 4``), a data store of 768
    cells against 3072 (the cell count).

    Mutants: the grid check after the 2-D early return of ``prepare`` -> red
    (the nside-8 store accepted in 2-D); the ordering left out of the
    comparison -> red (the ring store accepted); the cell count left out ->
    red (the 768-cell store without a ``crs`` accepted)."""
    from kelp.readers.healpix import HealpixReader
    st = healpix_ice_set(tmp_path)
    for names in (["uo", "vo"], ["uo"]):
        mesh = HealpixReader.load_mesh(_hp_mesh_cfg(st.ocean, wet_mask_vars=names),
                                       mode_cfg=_mode())
        assert mesh.n_nodes == 105
        assert mesh.metadata["healpix_meshpath"] == str(st.ocean)
        assert mesh.metadata["healpix_wet_mask_vars"] == names
        assert "healpix_wet_mask" not in mesh.metadata
    ice_mesh = HealpixReader.load_mesh(_hp_mesh_cfg(st.uice), mode_cfg=_mode())
    assert ice_mesh.n_nodes == 25
    assert ice_mesh.metadata["healpix_wet_mask"] == "u"
    assert "healpix_wet_mask_vars" not in ice_mesh.metadata
    with pytest.raises(ValueError) as exc:
        HealpixReader.load_mesh(_hp_mesh_cfg(st.ocean, wet_mask_vars=["uo", "nope"]),
                                mode_cfg=_mode())
    assert str(st.ocean) in str(exc.value) and "'nope'" in str(exc.value)

    mesh = HealpixReader.load_mesh(_hp_mesh_cfg(st.ocean, wet_mask_vars=["uo", "vo"]),
                                   mode_cfg=_mode())
    ds = _hp_open(st)
    try:
        HealpixReader.prepare(mesh, ds, mode_cfg=_mode())
    finally:
        ds.close()
    n8 = 12 * 8 * 8
    u8 = write_healpix_store(tmp_path / "n8" / "uice.nc", {"uice": np.full(n8, 0.05)}, nside=8)
    v8 = write_healpix_store(tmp_path / "n8" / "vice.nc", {"vice": np.zeros(n8)}, nside=8)
    ds8 = HealpixReader.open_dataset(str(u8), v_path=str(v8), mode_cfg=_mode())
    try:
        for mode in (_mode(), None):
            with pytest.raises(ValueError) as exc:
                HealpixReader.prepare(mesh, ds8, mode_cfg=mode)
            msg = str(exc.value)
            assert str(u8) in msg and str(st.ocean) in msg
            assert "nside 8" in msg and "nside 16" in msg
    finally:
        ds8.close()

    # the ordering: a RING store of the same nside and cell count
    ur = write_healpix_store(tmp_path / "ring" / "uice.nc", {"uice": np.full(NPIX, 0.05)},
                             order="ring")
    vr = write_healpix_store(tmp_path / "ring" / "vice.nc", {"vice": np.zeros(NPIX)},
                             order="ring")
    dsr = HealpixReader.open_dataset(str(ur), v_path=str(vr), mode_cfg=_mode())
    try:
        for mode in (_mode(), None):
            with pytest.raises(ValueError) as exc:
                HealpixReader.prepare(mesh, dsr, mode_cfg=mode)
            msg = str(exc.value)
            assert str(ur) in msg and str(st.ocean) in msg
            assert "nside 16, ring ordering" in msg and "nside 16, nest ordering" in msg
    finally:
        dsr.close()

    # the cell count: stores without a crs (taken at the mesh's nside in
    # NEST), the ocean store at healpix_zoom 4 (nside 16), the data at nside 8
    ocean_nc = write_healpix_store(tmp_path / "nocrs" / "ocean.nc",
                                   {"uo": pixel_field({"ocean": 0.1}),
                                    "vo": pixel_field({"ocean": 0.0})}, crs=False)
    mesh_nc = HealpixReader.load_mesh(_hp_mesh_cfg(ocean_nc, wet_mask_vars=["uo", "vo"],
                                                   healpix_zoom=4), mode_cfg=_mode())
    assert mesh_nc.n_nodes == 105
    u8n = write_healpix_store(tmp_path / "nocrs" / "uice.nc", {"uice": np.full(n8, 0.05)},
                              nside=8, crs=False)
    v8n = write_healpix_store(tmp_path / "nocrs" / "vice.nc", {"vice": np.zeros(n8)},
                              nside=8, crs=False)
    ds8n = HealpixReader.open_dataset(str(u8n), v_path=str(v8n), mode_cfg=_mode())
    try:
        with pytest.raises(ValueError) as exc:
            HealpixReader.prepare(mesh_nc, ds8n, mode_cfg=_mode())
        msg = str(exc.value)
        assert str(u8n) in msg and str(ocean_nc) in msg
        assert f"{n8} cells" in msg and f"{NPIX} cells" in msg
    finally:
        ds8n.close()


# ---------------------------------------------------------------------------
# HEALPix: the guard, the joined stores, no zeroing
# ---------------------------------------------------------------------------

def _ocean_mesh(st):
    from kelp.readers.healpix import HealpixReader
    return HealpixReader.load_mesh(_hp_mesh_cfg(st.ocean, wet_mask_vars=["uo", "vo"]),
                                   mode_cfg=_mode())


def _node_index(mesh, pixels):
    """Mesh node indices of the NEST ``pixels``."""
    pos = {int(p): i for i, p in enumerate(mesh._healpix_node_pix)}
    return np.array([pos[int(p)] for p in pixels])


def test_healpix_ice_aware_guard(tmp_path, fresh_warnings):
    """The 105-node ocean mesh and the ice store (``uice`` NaN in open water):
    the ocean-mode guard refuses (80 of 105 wet nodes non-finite, 76.2 %);
    with ``ice`` (floor 0.01) the fraction is over the 25 ice nodes: 0 of 25
    accepts, 2 of 25 (8.0 %) refuses; a percent store (``a_ice`` 90, scale
    0.01) counts the same nodes; with no node at the floor (floor 0.95 on
    ``a_ice`` 0.9) the set is empty and the read is accepted; with the floor
    equal to the concentration (floor 0.9 on ``a_ice`` 0.9) the nodes count
    (``A * scale >= floor``) and 2 of 25 refuse.

    Mutants: the guard over all wet nodes in ice mode -> red (76.2 % refused
    with ``ice``); ``>`` for ``>=`` at the floor -> red (floor 0.9 accepted)."""
    from kelp.readers.healpix import HealpixReader
    st = healpix_ice_set(tmp_path / "a")
    mesh = _ocean_mesh(st)
    ds = _hp_open(st)
    try:
        with pytest.raises(ValueError, match=r"76\.2% of wet nodes"):
            HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"])
        vel = HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"],
                                            ice=_ice())
        assert set(vel.scalars) == {"a_ice"}
    finally:
        ds.close()

    two_nan = pixel_field({"ice": 0.05})
    two_nan[ICE_PIX[:2]] = np.nan
    st2 = healpix_ice_set(tmp_path / "b", fields={"uice": two_nan})
    ds = _hp_open(st2)
    try:
        with pytest.raises(ValueError, match=r"8\.0% of wet nodes"):
            HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"],
                                          ice=_ice())
        HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"],
                                      ice=_ice(floor=0.95))
        # the floor is inclusive: A * scale == floor counts the node
        with pytest.raises(ValueError, match=r"8\.0% of wet nodes"):
            HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"],
                                          ice=_ice(floor=0.9))
    finally:
        ds.close()

    st3 = healpix_ice_set(tmp_path / "c", fields={
        "uice": two_nan, "a_ice": pixel_field({"ocean": 0.0, "ice": 90.0})})
    ds = _hp_open(st3)
    try:
        with pytest.raises(ValueError, match=r"8\.0% of wet nodes"):
            HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"],
                                          ice=_ice(scale=0.01))
    finally:
        ds.close()


def test_healpix_joined_stores_open_water(tmp_path, fresh_warnings):
    """Record 1 of the ice stores holds no finite ``uice``, ``vice`` or
    ``a_ice`` in the whole store (an ice-free record): with ``ice`` it is
    read (u, v and the concentration all NaN) with one warning naming the
    concentration's store and the record, and a second read warns no more;
    the same stores in an ocean read keep the joined-store refusal of
    ``vice``.

    Mutant: the joined-store check applied to ``v`` in ice mode -> red
    (refused)."""
    from kelp.readers.healpix import HealpixReader
    nan = np.full(NPIX, np.nan)

    def per_record(field):
        return lambda k: nan if k == 1 else field

    st = healpix_ice_set(tmp_path, fields={
        "uice": per_record(pixel_field({"ice": 0.05})),
        "vice": per_record(pixel_field({"ice": 0.0})),
        "a_ice": per_record(pixel_field({"ocean": 0.0, "ice": 0.9}))})
    mesh = _ocean_mesh(st)
    ds = _hp_open(st)
    try:
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            vel = HealpixReader.read_velocities(ds, 1, mesh, _mode(), sample_vars=["a_ice"],
                                                ice=_ice())
            HealpixReader.read_velocities(ds, 1, mesh, _mode(), sample_vars=["a_ice"],
                                          ice=_ice())
        open_water = [w for w in got if "treated as open water" in str(w.message)]
        assert len(open_water) == 1
        msg = str(open_water[0].message)
        assert msg.startswith(f"healpix reader: 'a_ice' from {st.a_ice} has no finite value at ")
        assert "2005-01-02" in msg
        assert np.isnan(vel.u).all() and np.isnan(vel.v).all()
        assert np.isnan(vel.scalars["a_ice"]).all()
        with pytest.raises(ValueError, match="'vice' from .* has no finite value"):
            HealpixReader.read_velocities(ds, 1, mesh, _mode(), sample_vars=["a_ice"])
    finally:
        ds.close()


def test_healpix_no_zeroing_in_ice_mode(tmp_path, fresh_warnings):
    """An ice store with 0 m/s in open water (finite everywhere on the ocean)
    and a NaN ``uice`` at one ice node (1 of 105 wet nodes): with ``ice`` the
    node's u reaches the payload as NaN (v stays 0: no rotation mixes the
    pair); without it u is zeroed (the ocean-mode drift warning).

    Mutant: zeroing kept in ice mode -> red (0.0 at the node)."""
    from kelp.readers.healpix import HealpixReader
    u = pixel_field({"ocean": 0.0, "ice": 0.05})
    u[ICE_PIX[7]] = np.nan
    st = healpix_ice_set(tmp_path, fields={"uice": u,
                                           "vice": pixel_field({"ocean": 0.0, "ice": 0.0})})
    mesh = _ocean_mesh(st)
    node = _node_index(mesh, [ICE_PIX[7]])[0]
    ds = _hp_open(st)
    try:
        vel = HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"],
                                            ice=_ice())
        assert np.isnan(vel.u[node]) and vel.v[node] == 0.0
        assert np.isfinite(np.delete(vel.u, node)).all()
        with pytest.warns(RuntimeWarning, match="zeroed"):
            vel0 = HealpixReader.read_velocities(ds, 0, mesh, _mode(), sample_vars=["a_ice"])
        assert vel0.u[node] == 0.0
    finally:
        ds.close()


def test_healpix_ice_read_refused_in_3d(tmp_path, fresh_warnings):
    """A read with ``ice`` in a 3-D mode is refused (the pure-ice read is
    2-D only) before anything is read.

    Mutant: the 3-D refusal of ``read_velocities(..., ice=)`` dropped -> red
    (no refusal, or another error than the 2-D-only one)."""
    from kelp.readers.healpix import HealpixReader
    st = healpix_ice_set(tmp_path)
    mesh = _ocean_mesh(st)
    ds = _hp_open(st)
    try:
        with pytest.raises(ValueError) as exc:
            HealpixReader.read_velocities(ds, 0, mesh, _mode(Fdrift2D=False, Fdrift3D=True),
                                          sample_vars=["a_ice"], ice=_ice())
        assert str(exc.value) == "healpix reader: the pure-ice read (ice=...) is 2-D only"
    finally:
        ds.close()


# ---------------------------------------------------------------------------
# the startup probes and the open-water keyword
# ---------------------------------------------------------------------------

def test_scalar_probes_open_water(tmp_path):
    """A HEALPix scalar store whose ``a_ice`` is NaN at every node of record
    0, and a second scalar ``hi`` likewise: ``read_scalar_fields(...,
    ["a_ice"])`` is refused (the joined-store check), with
    ``open_water_ok=("a_ice",)`` accepted (all NaN); ``hi`` in the same call
    is still refused; ``_probe_scalars`` and ``_statistics_variable_bytes``
    with the keyword of a pure-ice HEALPix run accept the record, with that
    of an ocean run refuse it.

    Mutant: the probes ignoring the keyword -> red (refused)."""
    from kelp.readers import open_water_kwargs
    from kelp.readers.healpix import HealpixReader
    from kelp.tracking import _probe_scalars, _statistics_variable_bytes
    nan = np.full(NPIX, np.nan)
    st = healpix_ice_set(tmp_path, fields={"a_ice": lambda k: nan if k == 0
                                           else pixel_field({"ocean": 0.0, "ice": 0.9})})
    hi = write_healpix_store(tmp_path / "hi.nc", {"hi": nan})
    mesh = _ocean_mesh(st)
    ds = _hp_open(st, scalars=("a_ice", "hi"), extra_scalar_paths=(hi,))
    mode = _mode()
    ice_kw = open_water_kwargs("healpix", PRIMARY_MASK)
    try:
        with pytest.raises(ValueError, match="'a_ice' from .* has no finite value"):
            HealpixReader.read_scalar_fields(ds, 0, mesh, ["a_ice"], mode)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = HealpixReader.read_scalar_fields(ds, 0, mesh, ["a_ice"], mode,
                                                   open_water_ok=("a_ice",))
            assert np.isnan(got["a_ice"]).all() and got["a_ice"].shape == (105,)
            with pytest.raises(ValueError, match="'hi' from .* has no finite value"):
                HealpixReader.read_scalar_fields(ds, 0, mesh, ["a_ice", "hi"], mode,
                                                 open_water_ok=("a_ice",))
            _probe_scalars(HealpixReader, ds, mesh, mode, 0, 3, ["a_ice"], **ice_kw)
            sizes = _statistics_variable_bytes(HealpixReader, ds, mesh, mode, 0, ["a_ice"],
                                               None, open_water=ice_kw)
            assert sizes == {"a_ice": 105 * 8}
        ocean_kw = open_water_kwargs("healpix", None)
        with pytest.raises(ValueError, match="has no finite value"):
            _probe_scalars(HealpixReader, ds, mesh, mode, 0, 3, ["a_ice"], **ocean_kw)
        with pytest.raises(ValueError, match="statistics.variables"):
            _statistics_variable_bytes(HealpixReader, ds, mesh, mode, 0, ["a_ice"], None,
                                       open_water=ocean_kw)
    finally:
        ds.close()


def test_open_water_kwargs_only_healpix_pure_ice():
    """The keyword only for a pure-ice run on HEALPix: ``{}`` for an ocean
    run (no primary mask) and for a FESOM2 pure-ice run, whose reader's
    ``read_scalar_fields`` takes no such keyword.

    Mutant: the keyword for every pure-ice run -> red (FESOM2 gets it)."""
    from kelp.readers import open_water_kwargs
    assert open_water_kwargs("healpix", PRIMARY_MASK) == {"open_water_ok": ("a_ice",)}
    assert open_water_kwargs("healpix", None) == {}
    assert open_water_kwargs("fesom2", PRIMARY_MASK) == {}
    assert open_water_kwargs("fesom2", None) == {}


# ---------------------------------------------------------------------------
# kelp info and run_tracking open the concentration
# ---------------------------------------------------------------------------

def _healpix_yaml(tmp_path, st, **sections):
    seeds = write_seeds(tmp_path / "seeds.dat", healpix_ice_seeds())
    base = {
        "mesh": {"type": "healpix", "meshpath": str(st.ocean), "wet_mask_vars": ["uo", "vo"]},
        "data": {"ncinput": str(st.uice), "ncinput_v": str(st.vice),
                 "ncinput_scalars": [str(st.a_ice)], "inicloud": str(seeds)},
        "modules": {"masked": {"conc_var": "a_ice"}},
    }
    base.update(sections)
    return sea_ice_yaml(tmp_path, **base)


def _info(cfg_path):
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["info", str(cfg_path)])
    return rc, out.getvalue(), err.getvalue()


class _Opened(Exception):
    pass


def test_kelp_info_opens_concentration(tmp_path, masked):
    """``kelp info`` on a yearly FESOM2 pure-ice directory and on a HEALPix
    pure-ice configuration with ``a_ice`` in ``data.ncinput_scalars`` (and in
    neither ``mode.sample_vars``): exit 0, the dataset opened holds
    ``a_ice``, and the HEALPix "Separate stores" lines name ``a_ice`` with its
    store; ``run_tracking`` opens the same dataset (its open is intercepted).

    Mutant: ``extra_vars`` not passed in ``kelp info`` -> red (``a_ice``
    missing from the opened dataset)."""
    import kelp.readers as readers
    import kelp.tracking as tracking
    from kelp.core.config import load_config
    mesh = _small_mesh()
    case = fesom2_ice_case(tmp_path / "f", mesh)
    fes = sea_ice_yaml(tmp_path / "f",
                       mesh={"type": "fesom2", "meshpath": str(case.mesh_path)},
                       data={"ncinput": str(case.data_dir), "inicloud": str(case.seeds)},
                       modules={"masked": {"conc_var": "a_ice"}})
    (tmp_path / "h").mkdir()
    st = healpix_ice_set(tmp_path / "h")
    hpx = _healpix_yaml(tmp_path / "h", st)

    real = readers._open_run_dataset
    opened = []

    def spy(*args, **kwargs):
        ds = real(*args, **kwargs)
        opened.append(set(ds.data_vars))
        return ds

    masked.setattr(readers, "_open_run_dataset", spy)
    rc, out, err = _info(fes)
    assert rc == 0, err
    assert "a_ice" in opened[-1]
    rc, out, err = _info(hpx)
    assert rc == 0, err
    assert "a_ice" in opened[-1]
    assert f"    a_ice: {st.a_ice}" in out.splitlines()

    def stop(*args, **kwargs):
        ds = real(*args, **kwargs)
        opened.append(set(ds.data_vars))
        ds.close()
        raise _Opened

    masked.setattr(tracking, "_open_run_dataset", stop)
    for path in (fes, hpx):
        with pytest.raises(_Opened):
            tracking.run_tracking(load_config(str(path)))
        assert "a_ice" in opened[-1]


@pytest.mark.parametrize("case", ["sample_vars", "statistics"])
def test_run_tracking_probes_open_water(tmp_path, masked, case):
    """A HEALPix pure-ice run whose ``a_ice`` is NaN at every node of the
    start record (an ice-free day), with ``a_ice`` in ``mode.sample_vars``
    or in ``statistics.variables``: ``run_tracking``'s startup probes (the
    sampled scalars, the statistics variables' sizes) take the open-water
    rule and pass, and the snapshot cache is opened with the run's primary
    mask; the run is stopped where the statistics are built.

    Mutants in ``run_tracking``: the open-water keyword dropped from the
    ``mode.sample_vars`` probe -> red (``sample_vars``: "has no finite
    value"); dropped from ``_statistics_variable_bytes`` -> red
    (``statistics``: "statistics.variables: 'a_ice' cannot be read");
    ``primary_mask`` not passed to ``_open_shared_cache`` -> red (None
    recorded)."""
    import kelp.tracking as tracking
    from kelp.core.config import load_config
    nan = np.full(NPIX, np.nan)
    st = healpix_ice_set(tmp_path, fields={"a_ice": lambda k: nan if k == 0
                                           else pixel_field({"ocean": 0.0, "ice": 0.9})})
    stats = {"grids": {"ll": {"lonlat": {"lon": [60.0, 120.0, 10.0],
                                         "lat": [-30.0, 30.0, 10.0]}}}}
    if case == "sample_vars":
        mode = {"sample_vars": ["a_ice"]}
        stats["items"] = [{"name": "n", "type": "counts", "grid": "ll", "by": ["cell"]}]
    else:
        mode = {}
        stats.update({"variables": ["a_ice"],
                      "quantities": {"a_ice": {"quantum": 0.001, "max": 1.0}},
                      "items": [{"name": "conc", "type": "sums", "grid": "ll",
                                 "by": ["cell"], "quantities": ["a_ice"]}]})
    cfg_path = _healpix_yaml(tmp_path, st, mode=mode, statistics=stats)
    config = load_config(str(cfg_path))
    masks = []
    real_cache = tracking._open_shared_cache

    def cache_spy(config, primary_mask=None):
        masks.append(primary_mask)
        return real_cache(config, primary_mask)

    def stop(*args, **kwargs):
        raise _Opened

    masked.setattr(tracking, "_open_shared_cache", cache_spy)
    masked.setattr(tracking, "_build_run_statistics", stop)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_Opened):
            tracking.run_tracking(config)
    assert masks == [PRIMARY_MASK]


# ---------------------------------------------------------------------------
# the shared-fields tag and the read keywords of the snapshot cache
# ---------------------------------------------------------------------------

def test_cache_tag_and_prefetch(tmp_path, monkeypatch):
    """The tag of an ocean run (no primary mask) is the committed string of
    the source before; a pure-ice run's tag carries ``ice_conc`` (and
    ``ice_no_zero = 1`` on HEALPix, whose reads with ``ice`` keep non-finite
    velocities).  The snapshot cache passes its ``read_kwargs`` to every
    ``read_velocities`` call: a record read on a miss, a prefetch window and
    a background read ahead.

    Mutant: ``read_kwargs`` dropped from the window reads -> red (the call
    sees no ``ice``)."""
    from kelp import tracking
    from kelp.core.io import VelocityField
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tracking, "_kelp_version", lambda: "x")
    idents = []
    real_dumps = json.dumps

    def spy(obj, *a, **kw):
        if isinstance(obj, dict) and "generation" in obj:
            idents.append(obj)
        return real_dumps(obj, *a, **kw)

    monkeypatch.setattr(json, "dumps", spy)
    for mesh_type in ("healpix", "fesom2"):
        cfg = _record_config(mesh_type, **({"wet_mask_vars": ["uo", "vo"]}
                                           if mesh_type == "healpix" else {}))
        plain = _record_config(mesh_type)
        assert tracking._shared_fields_tag(plain) == _BASE[mesh_type][2]
        assert tracking._shared_fields_tag(plain, primary_mask=None) == _BASE[mesh_type][2]
        assert "ice_conc" not in idents[-1]
        ice_tag = tracking._shared_fields_tag(cfg, primary_mask=PRIMARY_MASK)
        assert ice_tag != _BASE[mesh_type][2]
        assert idents[-1]["ice_conc"] == "a_ice"
        if mesh_type == "healpix":
            assert idents[-1]["ice_no_zero"] == 1
        else:
            assert "ice_no_zero" not in idents[-1]

    calls = []
    n = 4

    class Reader:
        @staticmethod
        def read_velocities(ds, idx, mesh, mode, **kw):
            calls.append(kw.get("ice"))
            return VelocityField(u=np.full(3, float(idx)), v=np.zeros(3), eta=np.zeros(3),
                                 uv_layout="node")

    ds = xr.Dataset({"x": (("time",), np.arange(n, dtype=float))})
    mode = _mode()
    token = object()
    for opts in ({}, {"prefetch_size": 2}, {"background": 1}):
        calls.clear()
        cache = tracking._VelCache(n_time=n, read_kwargs={"ice": token}, **opts)
        try:
            for i in range(n):
                cache.get(i, Reader, ds, None, mode)
        finally:
            cache.close()
        assert calls and all(c is token for c in calls), opts
