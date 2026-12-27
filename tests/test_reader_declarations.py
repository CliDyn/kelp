"""What a reader declares about its model (``kelp.readers._declare``): the options
of the ``mesh:`` section, older spellings, the layout of its velocities, its
refusals; and what the core makes of it: the configuration, the records, the
facts of the engine, the checks of a run.
"""
import dataclasses
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

import kelp
from kelp import readers
from kelp.core.config import (AppConfig, MeshConfig, ModeConfig, NumericsConfig, load_config,
                              unknown_keys)

SRC = Path(kelp.__file__).resolve().parents[1]


def _doc(mesh, *, three_d=False, **numerics):
    return {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
            "numerics": {"dt": 600.0, **numerics}, "mesh": {"meshpath": "m.nc", **mesh},
            "data": {"ncinput": "d.nc"}, "time": {"n_steps": 1}}


def _load(tmp_path, mesh, **kw):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(_doc(mesh, **kw)))
    return load_config(str(path))


CGRID = {"type": "nemo", "nemo_grid": "cgrid"}


# -- the configuration --------------------------------------------------------------------------

#: the options of the NEMO reader at their defaults
_NEMO = {"nemo_grid": "tpoint", "nemo_partial_cells": "shrunk", "moving_layers": "auto",
         "nemo_side_thickness": "layer"}


@pytest.mark.parametrize("named", [None, "nemo_cgrid", "side"])
def test_a_cgrid_configuration(tmp_path, named):
    """The option stays a key of the YAML's mesh section; the interpolator is
    ``side``, also under its older name."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")                              # no unknown key
        cfg = _load(tmp_path, CGRID, **({"uv_interp": named} if named else {}))
    assert cfg.mesh.options == {**_NEMO, "nemo_grid": "cgrid"}
    assert cfg.numerics.uv_interp == "side"


@pytest.mark.parametrize("named", ["leastsq", "barycentric", "edge_leastsq"])
def test_another_interpolator_is_refused(tmp_path, named):
    text = ("mesh.type 'nemo' with velocities on the cell sides uses numerics.uv_interp: side "
            f"(set automatically); got '{named}'")
    with pytest.raises(ValueError) as err:
        _load(tmp_path, CGRID, uv_interp=named)
    assert str(err.value) == text
    if named != "leastsq":                              # the default of the dataclass
        with pytest.raises(ValueError) as err:
            AppConfig(mesh=MeshConfig(type="nemo", options={"nemo_grid": "cgrid"}),
                      numerics=NumericsConfig(uv_interp=named))
        assert str(err.value) == text


def test_python_spelling():
    cfg = AppConfig(mesh=MeshConfig(type="nemo", options={"nemo_grid": "cgrid"}))
    assert cfg.numerics.uv_interp == "side"
    assert AppConfig(mesh=MeshConfig(type="nemo")).numerics.uv_interp == "leastsq"
    assert MeshConfig(type="nemo").options == _NEMO
    assert MeshConfig(type="fesom2").options == {} == MeshConfig(type="no_such_model").options
    again = dataclasses.replace(cfg.mesh, meshpath="other")
    assert again.options == cfg.mesh.options and again.options is not cfg.mesh.options
    with pytest.raises(TypeError, match="nemo_grid"):
        MeshConfig(type="nemo", nemo_grid="cgrid")
    with pytest.raises(ValueError, match="numerics.uv_interp must be one of .*'side'.*'nemo_cgrid'"):
        NumericsConfig(uv_interp="nemo_cgrid")
    with pytest.raises(ValueError, match="mesh.options: 'nemo_gird' is an option of no reader; "
                                         "valid: nemo_grid, nemo_partial_cells, moving_layers, "
                                         "nemo_side_thickness"):
        MeshConfig(type="nemo", options={"nemo_gird": "cgrid"})


@pytest.mark.parametrize("stray", [{"nemo_grid": "tpoint"}, {"nemo_partial_cells": "shrunk"},
                                   {"zzz_top": 3}, {"options": {"nemo_grid": "cgrid"}}])
def test_a_stray_mesh_key_changes_nothing(tmp_path, stray):
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        cfg = _load(tmp_path, {"type": "fesom2", **stray})
    assert cfg == _load(tmp_path, {"type": "fesom2"})
    unknown = [w for w in told if "unknown key" in str(w.message)]
    assert len(unknown) == (0 if "nemo" in next(iter(stray)) else 1)


@pytest.mark.parametrize("mesh_type,key,value,text", [
    ("fesom2", "nemo_grid", "cgrid", "mesh.nemo_grid applies to mesh.type 'nemo' only"),
    ("healpix", "nemo_partial_cells", "porous",
     "mesh.nemo_partial_cells applies to mesh.type 'nemo' only"),
    ("nemo", "nemo_grid", "x", "mesh.nemo_grid must be 'tpoint' or 'cgrid', got 'x'"),
    ("nemo", "nemo_partial_cells", None,
     "mesh.nemo_partial_cells must be 'shrunk' or 'porous', got None"),
    ("fesom2", "nemo_grid", "x", "mesh.nemo_grid must be 'tpoint' or 'cgrid', got 'x'"),
    ("fesom2", "moving_layers", "off",
     "mesh.moving_layers applies to mesh.type 'nemo' or 'mitgcm' or 'oceananigans' only"),
    ("nemo", "time_origin", "2024-01-01", "mesh.time_origin applies to mesh.type 'oceananigans' or 'roms' only"),
])
def test_option_refusals(tmp_path, mesh_type, key, value, text):
    for call in (lambda: _load(tmp_path, {"type": mesh_type, key: value}),
                 lambda: MeshConfig(type=mesh_type, options={key: value})):
        with pytest.raises(ValueError) as err:
            call()
        assert str(err.value) == text


def test_unknown_keys_know_the_declared_options():
    assert unknown_keys(_doc({**CGRID, "nemo_partial_cells": "porous"})) == []
    assert unknown_keys(_doc({"type": "fesom2", "nemo_grid": "tpoint"})) == []
    found = dict(unknown_keys({**_doc({"type": "nemo", "nemo_gird": "cgrid", "options": {}}),
                               "nemo_grid": "cgrid"}))
    assert found["mesh.nemo_gird"] == "did you mean nemo_grid?"
    assert found["nemo_grid"] == "it belongs at mesh.nemo_grid"
    assert "mesh.options" in found                      # the readers' options are keys of mesh


# -- the records --------------------------------------------------------------------------------

#: The mesh section every run and statistics record holds, spelled out: a record
#: that differs refuses the resumption of a run and the merge of its shards.
_SECTION = {"meshpath": "", "r_earth": None, "grid_hash_cell_size": None, "exact_nearest": True,
            "grid_hash_cell_rule": "occupancy", "rotation": None, "healpix_zoom": None,
            "crop_bbox": None, "levels": None, "healpix_geometry": "dual", "wet_mask_vars": None,
            "nemo_grid": "tpoint", "nemo_partial_cells": "shrunk", "input_rotation": None}


@pytest.mark.parametrize("mesh_type", ["fesom2", "healpix", "fesomc", "fesom14", "nemo"])
def test_mesh_section_of_the_records(mesh_type):
    from kelp.readers._declare import record_mesh_section
    from kelp.resume import run_sections
    cfg = AppConfig(mesh=MeshConfig(type=mesh_type))
    want = {"type": mesh_type, **_SECTION}
    assert record_mesh_section(cfg.mesh) == want
    assert run_sections(cfg, skip={})["run"]["mesh"] == want


def test_mesh_section_of_a_cgrid_run():
    from kelp.readers._declare import record_mesh_section
    mesh = MeshConfig(type="nemo", options={"nemo_grid": "cgrid", "nemo_partial_cells": "porous"})
    assert record_mesh_section(mesh) == {"type": "nemo", **_SECTION, "nemo_grid": "cgrid",
                                         "nemo_partial_cells": "porous"}


def test_what_the_oceananigans_reader_declares():
    """One option has the name of another reader's and stays its own; both are recorded only off
    their defaults."""
    from kelp.core.config import var_az_refusal
    from kelp.readers import default_time_averaging
    from kelp.readers._declare import declaration, record_mesh_section
    cfg = AppConfig(mesh=MeshConfig(type="oceananigans"))
    assert cfg.numerics.uv_interp == "side"
    assert cfg.mesh.options == {"moving_layers": "auto", "time_origin": None}
    assert record_mesh_section(cfg.mesh) == {"type": "oceananigans", **_SECTION}
    set_ = MeshConfig(type="oceananigans", options={"moving_layers": "off", "time_origin": "2024-01-01"})
    assert record_mesh_section(set_) == {"type": "oceananigans", **_SECTION, "moving_layers": "off",
                                         "time_origin": "2024-01-01"}
    assert default_time_averaging("oceananigans") == "instant"
    assert declaration("oceananigans").scalar_files(cfg.mesh.options)
    assert "constant az_const only" in var_az_refusal("oceananigans", cfg.mesh.options)


def test_what_the_roms_reader_declares():
    """Layers that follow the bottom; its options are recorded only where they are set."""
    from datetime import date

    from kelp.core.config import var_az_refusal
    from kelp.readers import default_time_averaging
    from kelp.readers._declare import declaration, record_mesh_section, vertical_form
    cfg = AppConfig(mesh=MeshConfig(type="roms"))
    assert cfg.numerics.uv_interp == "side" and vertical_form(cfg.mesh) == "terrain"
    assert cfg.mesh.options == {"vertical_transform": None, "time_origin": None}
    assert record_mesh_section(cfg.mesh) == {"type": "roms", **_SECTION}
    set_ = MeshConfig(type="roms", options={"vertical_transform": 1})
    assert record_mesh_section(set_) == {"type": "roms", **_SECTION, "vertical_transform": 1}
    with pytest.raises(ValueError, match="mesh.vertical_transform must be None or 1 or 2, got 3"):
        MeshConfig(type="roms", options={"vertical_transform": 3})
    assert default_time_averaging("roms") == "instant" and declaration("roms").stamps_centred
    assert var_az_refusal("roms", cfg.mesh.options) is None
    raw = {"mesh": {"type": "roms", "time_origin": date(2020, 1, 2)}}
    assert declaration("roms").normalise_yaml(raw)["mesh"]["time_origin"] == "2020-01-02"


def test_what_the_mom6_reader_declares():
    """Levels in metres; the density is recorded only where it is set."""
    from kelp.core.config import var_az_refusal
    from kelp.readers import default_time_averaging
    from kelp.readers._declare import declaration, record_mesh_section, vertical_form
    cfg = AppConfig(mesh=MeshConfig(type="mom6"))
    assert cfg.numerics.uv_interp == "side" and vertical_form(cfg.mesh) == "z_level"
    assert cfg.mesh.options == {"rho0": None}
    assert record_mesh_section(cfg.mesh) == {"type": "mom6", **_SECTION}
    assert record_mesh_section(MeshConfig(type="mom6", options={"rho0": 1025.0})) == {
        "type": "mom6", **_SECTION, "rho0": 1025.0}
    assert default_time_averaging("mom6") == "instant" and declaration("mom6").stamps_centred
    assert "constant az_const" in var_az_refusal("mom6", cfg.mesh.options)


def test_what_the_icon_reader_declares():
    """No options; a mean is stamped at the end of its interval."""
    from kelp.core.config import var_az_refusal
    from kelp.readers import default_time_averaging
    from kelp.readers._declare import declaration, record_mesh_section, vertical_form
    cfg = AppConfig(mesh=MeshConfig(type="icon"))
    assert cfg.numerics.uv_interp == "side" and vertical_form(cfg.mesh) == "z_level"
    assert cfg.mesh.options == {} and record_mesh_section(cfg.mesh) == {"type": "icon", **_SECTION}
    assert default_time_averaging("icon") == "mean" and not declaration("icon").stamps_centred
    assert "constant az_const" in var_az_refusal("icon", cfg.mesh.options)


@pytest.mark.parametrize("options", [{"moving_layers": "rstar"}, {"nemo_grid": "cgrid"}])
def test_an_unknown_type_is_named_before_its_options(options):
    with pytest.raises(ValueError, match="unknown mesh type 'ecco': No reader registered for 'ecco'. "
                                         "Available: .*mitgcm"):
        MeshConfig(type="ecco", options=options)


def test_an_option_of_one_reader_stays_in_its_records(monkeypatch):
    """Without ``in_every_record`` an option enters the records of its own reader only."""
    from kelp.readers._declare import MeshOption, ReaderDeclaration, record_mesh_section
    monkeypatch.setattr(readers, "_READERS", dict(readers._READERS))
    monkeypatch.setattr(readers, "_DECLARATIONS", dict(readers._DECLARATIONS))
    readers.register("probe_model", ReaderDeclaration(mesh_options=(
        MeshOption("probe_tiles", 6),)))(type("Probe", (), {}))
    assert record_mesh_section(MeshConfig(type="fesom2")) == {"type": "fesom2", **_SECTION}
    assert record_mesh_section(MeshConfig(type="probe_model", options={"probe_tiles": 13})) == {
        "type": "probe_model", **_SECTION, "probe_tiles": 13}
    with pytest.raises(ValueError, match="mesh.probe_tiles applies to mesh.type 'probe_model' only"):
        MeshConfig(type="fesom2", options={"probe_tiles": 13})


def test_the_cache_tag_holds_the_same_mesh_section(monkeypatch):
    """The tag of a run is that of its mesh section, whatever wrote it."""
    import json

    from kelp import tracking
    seen = []
    real = json.dumps
    monkeypatch.setattr(json, "dumps", lambda o, **k: seen.append(o) or real(o, **k))
    cfg = AppConfig(mesh=MeshConfig(type="fesom2"),
                    numerics=NumericsConfig(shared_fields_generation="g"))
    tracking._shared_fields_tag(cfg)
    want = {"type": "fesom2", **_SECTION}
    del want["wet_mask_vars"]
    assert seen[-1]["mesh"] == want


# -- imports ------------------------------------------------------------------------------------

def _fresh(code):
    done = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SRC)!r})\n"
                           + code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_configuration_imports_no_reader(tmp_path):
    for mesh in ({"type": "fesom2"}, CGRID):
        path = tmp_path / f"{mesh['type']}.yaml"
        path.write_text(yaml.safe_dump(_doc(mesh)))
        out = _fresh(f"from kelp.core.config import load_config\nload_config({str(path)!r})\n"
                     "print([m for m in ('xarray', 'numba', 'kelp.readers.nemo.reader', "
                     "'kelp.tracking') if m in sys.modules])\n"
                     "print('kelp.readers.nemo._declare' in sys.modules)")
        assert out.split() == ["[]", "True"], out


def test_the_reader_is_found_after_its_declaration():
    out = _fresh("from kelp.readers import get_reader\nfrom kelp.readers._declare import declaration\n"
                 "d = declaration('nemo')\nprint([o.name for o in d.mesh_options])\n"
                 "r = get_reader('nemo')\nfrom kelp.readers.nemo import NemoReader\n"
                 "print(r is NemoReader)")
    assert out.splitlines() == [str(list(_NEMO)), "True"]


def test_the_reader_answers_for_var_az():
    """Whether a run may name an ``A_z`` field is the reader's answer, asked without the reader."""
    from kelp.core.config import var_az_refusal
    assert var_az_refusal("fesom2") is None and var_az_refusal("fesomc") is None
    for name in ("healpix", "fesom14", "no_such_model"):
        assert var_az_refusal(name, MeshConfig(type=name).options) == (
            f"diffusion.var_az: the reader of mesh.type {name!r} reads no field of the vertical "
            "diffusivity; valid: the constant az_const")
    assert var_az_refusal("mitgcm") == (
        "diffusion.var_az: mesh.type 'mitgcm' runs support the constant az_const only "
        "(the value of its diagnostics at the sea floor is not established)")
    assert var_az_refusal("nemo", {"nemo_grid": "cgrid"}) is None
    assert var_az_refusal("nemo", MeshConfig(type="nemo").options) == (
        "diffusion.var_az: mesh.type 'nemo' reads A_z with nemo_grid: cgrid only; use the "
        "constant az_const")
    out = _fresh("from kelp.core.config import var_az_refusal\n"
                 "told = [var_az_refusal(n) is None for n in ('fesom2', 'healpix', 'mitgcm', 'nemo')]\n"
                 "print(told)\nprint([m for m in sys.modules if m in ('xarray', 'numba') or "
                 "m.startswith('kelp.readers.') and not m.endswith('_declare')])")
    # the packages of the declarations, not their readers
    assert out.splitlines()[0] == "[True, False, False, False]"
    assert set(yaml.safe_load(out.splitlines()[1])) <= {"kelp.readers.nemo", "kelp.readers.mitgcm"}


def test_a_reader_answers_with_its_options(monkeypatch):
    """The sentence of the reader gets the head of the key; the options reach it."""
    from kelp.core.config import var_az_refusal
    from kelp.readers._declare import ReaderDeclaration
    monkeypatch.setitem(readers._DECLARATIONS, "probe_model", ReaderDeclaration(
        var_az=lambda options: None if options.get("fine") else "only with fine cells"))
    assert var_az_refusal("probe_model", {"fine": True}) is None
    assert var_az_refusal("probe_model") == "diffusion.var_az: only with fine cells"


@pytest.mark.parametrize("takes_files", [False, True])
def test_side_reader_with_scalar_files(monkeypatch, takes_files):
    """``data.ncinput_scalars`` reaches a reader that declares ``scalar_files``; any other
    refuses it before ``open_dataset`` is called."""
    import xarray as xr
    from types import SimpleNamespace

    from kelp.core.config import DataConfig
    from kelp.readers import _open_run_dataset
    from kelp.readers._declare import ReaderDeclaration
    calls = []

    class Probe:
        @staticmethod
        def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, **kw):
            calls.append(kw)
            return xr.Dataset()

    monkeypatch.setitem(readers._READERS, "probe_model", Probe)
    monkeypatch.setitem(readers._DECLARATIONS, "probe_model", ReaderDeclaration(
        velocity_layout=lambda options: "side",
        **({"scalar_files": lambda options: True} if takes_files else {})))
    cfg = AppConfig(mesh=MeshConfig(type="probe_model"),
                    data=DataConfig(ncinput="d.nc", ncinput_scalars="t.nc"),
                    mode=ModeConfig(sample_vars=["temp"]))
    mesh = SimpleNamespace(sigma=np.array([0.0]), metadata={})
    if takes_files:
        _open_run_dataset(Probe, mesh, cfg)
        assert calls == [{"scalar_paths": "t.nc", "scalar_names": ["temp"]}]
        return
    with pytest.raises(ValueError) as err:
        _open_run_dataset(Probe, mesh, cfg)
    assert str(err.value) == ("data.ncinput_scalars: the reader of mesh.type 'probe_model' takes "
                              "no separate files for scalars")
    assert calls == []


def test_the_diffusion_block_goes_to_a_reader_that_takes_it(monkeypatch):
    """``open_dataset`` gets ``diffusion`` when its signature names it and the kick reads a field."""
    import xarray as xr
    from types import SimpleNamespace

    from kelp.core.config import DataConfig, DiffusionConfig
    from kelp.readers import _open_run_dataset
    calls = []

    class Takes:
        @staticmethod
        def open_dataset(path, v_path=None, w_path=None, mode_cfg=None, diffusion=None):
            calls.append(diffusion)
            return xr.Dataset()

    class Plain:
        @staticmethod
        def open_dataset(path, v_path=None, w_path=None, mode_cfg=None):
            calls.append("plain")
            return xr.Dataset()

    mesh = SimpleNamespace(sigma=np.array([0.0]), metadata={})
    for reader, az_enabled in ((Takes, True), (Takes, False), (Plain, True)):
        monkeypatch.setitem(readers._READERS, "probe_model", reader)
        diffusion = DiffusionConfig(enabled=True, az_enabled=az_enabled, var_az="avt")
        cfg = AppConfig(mesh=MeshConfig(type="probe_model"), data=DataConfig(ncinput="d.nc"),
                        numerics=NumericsConfig(diffusion=diffusion))
        _open_run_dataset(reader, mesh, cfg)
    assert [getattr(c, "var_az", c) for c in calls] == ["avt", None, "plain"]


# -- the engine ---------------------------------------------------------------------------------

@pytest.mark.parametrize("mesh_type", ["fesomc", "roms"])
def test_a_file_of_the_sea_surface_for_a_reader_that_takes_none(mesh_type):
    """Refused by its key.  Old source: ``unexpected keyword argument 'eta_path'``."""
    from types import SimpleNamespace
    mesh = SimpleNamespace(sigma=np.array([0.0]), sides=None, metadata={})
    cfg = AppConfig()
    cfg.mesh.type, cfg.data.ncinput, cfg.data.ncinput_eta = mesh_type, "d.nc", "eta.nc"
    with pytest.raises(ValueError, match=f"data.ncinput_eta: the reader of mesh.type '{mesh_type}' takes no"):
        readers._open_run_dataset(readers.get_reader(mesh_type), mesh, cfg)


def test_the_engine_reads_the_layout_from_the_declaration():
    from kelp.engine.capabilities import check_capabilities, run_facts
    mesh = MeshConfig(type="nemo", options={"nemo_grid": "cgrid"})
    facts = run_facts(AppConfig(mesh=mesh, mode=ModeConfig(Fdrift3D=True)))
    assert (facts.mesh, facts.vertical) == ("side", "z_level")
    check_capabilities(facts, ["buoyancy"])
    for name in ("sea_ice/pure", "a_module_of_the_user"):
        with pytest.raises(ValueError, match="row 'side_3d': with velocities on the cell sides"):
            check_capabilities(facts, [name])
    assert run_facts(AppConfig(mesh=mesh)).mesh == "side"
    for name in ("nemo", "fesom2", "healpix"):
        assert run_facts(AppConfig(mesh=MeshConfig(type=name))).mesh == name


def test_the_preflight_names_the_mesh_type(tmp_path):
    """The modules' context holds ``mesh.type``, not the fact ``side``."""
    from tests.test_module_preflight import _context
    context = _context(AppConfig(mesh=MeshConfig(type="nemo", options={"nemo_grid": "cgrid"})))
    assert context.mesh_type == "nemo"


# -- the checks of a run ------------------------------------------------------------------------

def _case(tmp_path, *, grid="cgrid", uv_interp="side"):
    from tests.test_nemo_cgrid import D, _cfg, _faces, _grid, _write
    (flon, flat), _ = _grid(6, 6)
    wet = np.ones((6, 6))
    gt, mm = _write(tmp_path, 6, 6, 0.0, wet, *_faces(flon, flat, wet, vx=0.1, vy=0.0))
    return _cfg(tmp_path, gt, mm, [(2.5 * D, 2.5 * D)], 1, nemo_grid=grid,
                uv_interp=uv_interp)


@pytest.mark.parametrize("broken,text", [
    ("undeclared", "no by the reader's declaration, yes in the loaded mesh, yes in the records"),
    ("no sides", "yes by the reader's declaration, no in the loaded mesh, no in the records"),
    ("mesh", "yes by the reader's declaration, no in the loaded mesh, yes in the records"),
    ("records", "yes by the reader's declaration, yes in the loaded mesh, no in the records")])
def test_declaration_mesh_and_records_must_agree(tmp_path, monkeypatch, broken, text):
    """A reader whose declaration, mesh and records differ about the layout is
    refused before any output: the engine has decided on the declaration."""
    from kelp.readers._declare import declaration
    from kelp.tracking import run_tracking

    def declare(layout):
        monkeypatch.setitem(readers._DECLARATIONS, "nemo", dataclasses.replace(
            declaration("nemo"), velocity_layout=lambda options: layout))
    if broken == "undeclared":
        declare(None)
    elif broken in ("no sides", "mesh"):
        declare("side")
    if broken in ("mesh", "records"):
        found = "side" if broken == "mesh" else "node"
        monkeypatch.setattr(readers.get_reader("nemo"), "probe_uv_layout",
                            staticmethod(lambda ds, mode_cfg=None, mesh=None: found))
    cfg, out = _case(tmp_path, grid="tpoint" if broken in ("no sides", "mesh") else "cgrid")
    with pytest.raises(ValueError, match="mesh.type 'nemo': velocities on the cell sides: "
                                         + text):
        run_tracking(cfg, temporal_interp=False)
    assert not out.exists()


def test_a_run_with_a_sound_declaration(tmp_path):
    import netCDF4
    from kelp.tracking import run_tracking
    cfg, out = _case(tmp_path)
    run_tracking(cfg, temporal_interp=False)
    with netCDF4.Dataset(out) as nc:
        assert nc.uv_interp == "side" and nc.mesh_layout.startswith("no fold")
        assert not [a for a in nc.ncattrs() if "nemo" in a or a == "partial_cells"]


def test_three_d_off_the_cgrid_is_the_readers_refusal(tmp_path):
    from kelp.tracking import run_tracking
    cfg, out = _case(tmp_path, grid="tpoint", uv_interp="barycentric")
    cfg.mode = ModeConfig(Fdrift2D=False, Fdrift3D=True)
    text = "the NEMO reader is 3-D only with mesh.nemo_grid: cgrid; set mode.Fdrift3D: false"
    with pytest.raises(NotImplementedError, match=text):
        run_tracking(cfg, temporal_interp=False)
    assert not out.exists()
