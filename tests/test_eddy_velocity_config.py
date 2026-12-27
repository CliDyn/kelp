"""``data.eddy_velocity``: the block of the configuration, the runs that refuse it, the records.

The eddy-induced velocity of the ocean model (Gent and McWilliams 1990) is added to the current of
a run.  Here: how the block is read, what is refused with it before anything is opened, and that a
run without it keeps every record and the name of its shared fields.  Only synthetic data.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from kelp.core.config import AppConfig, DataConfig, MeshConfig, load_config
from tests._info_refusal import refusal
from tests import _shelf_case as shelf_case
from tests._iceberg_case import SIZE_COLUMNS

HEAD = "data.eddy_velocity: "
FESOM2 = {"axes": "fesom2"}
SEED = [[0.4, 60.2, 30.0]]
#: a mesh as ``refuse_run`` needs one: no cells with sides, no cavities
MESH = SimpleNamespace(sides=None, metadata={})
WIND = {"reader": "cf_latlon", "path": "wind.nc", "variables": {"u10": "u10", "v10": "v10"},
        "time_averaging": "instant"}
WAVES = {"reader": "cf_latlon", "path": "waves.nc", "time_averaging": "instant",
         "variables": {k: k for k in ("ust0", "vst0", "hs", "tm01", "tp")}}


def _sinking(**more):
    return {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-4},
                         "surface_outcome": "clamp_alive", "bed_outcome": "to_settled", **more}}


RESUSPEND = _sinking(resuspend={"critical_stress": 0.12, "rate": 1e-3, "height": 1.0})
ICEBERG = {"iceberg": {**SIZE_COLUMNS, "temp_var": "temp", "salt_var": "salt",
                       "atmos_stream": "atmos", "boundaries_as_coast": True, "lock": False}}
OIL = {"oil": {"rho_kgm3": 880.0, "mu_pas": 0.05, "sigma_ow": 0.02, "temp_var": "temp",
               "salt_var": "salt", "pct_d": 20.0, "f_max": 0.4, "particle_mass_kg": 1.0,
               "atmos_stream": "atmos", "waves_stream": "waves"}}
DVM = {"dvm": {"rule": "fixed_band", "band": [50.0, 80.0], "w_down": 0.02, "w_up": 0.02}}
WINDAGE = {"windage": {"stream": "atmos", "wind_factor": 0.03,
                       "stokes_attribution": "fitted_without_stokes"}}
STOKES = {"stokes": {"stream": "waves"}}


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    return shelf_case.build(tmp_path_factory.mktemp("shelf"), n_records=3,
                            extra={"temp": 5.0, "salt": 35.0})


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))


def _yaml(shelf, folder, block=FESOM2, *, streams=None, data=None, **sections) -> Path:
    """The YAML of a run on the shelf with the block (None: without it)."""
    data = {**(data or {}), **({} if block is None else {"eddy_velocity": block}),
            **({"aux_streams": streams} if streams else {})}
    return shelf_case.config(shelf, folder, SEED, data=data, **sections)


def _load(*args, **kw) -> AppConfig:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_config(str(_yaml(*args, **kw)))


def _refused(call, *args, **kw) -> str:
    with pytest.raises(ValueError) as said:
        call(*args, **kw)
    return str(said.value)


# ---------------------------------------------------------------------------
# the block
# ---------------------------------------------------------------------------

def test_defaults_and_named_axes(shelf, tmp_path):
    """Only ``axes: fesom2``: the names of the reader, its angles, means, the files of the
    currents; the same settings as with the three angles written out.  A mapping set in code is
    read the same way.
    Old source: DataConfig has no eddy_velocity.  Mutant: the name of the axes kept as a text."""
    from kelp.core.config import eddy_velocity_paths
    config = _load(shelf, tmp_path / "a")
    got = config.data.eddy_velocity
    assert (got.var_u, got.var_v, got.var_w) == ("bolus_u", "bolus_v", "bolus_w")
    assert got.axes == (50.0, 15.0, -90.0)
    assert (got.path, got.time_averaging) == ((), "mean")
    assert (got.time_stamp, got.time_window, got.time_offset) == (None, None, None)
    assert eddy_velocity_paths(config.data) == (str(shelf.data),)
    assert _load(shelf, tmp_path / "b", {"axes": [50, 15, -90]}).data.eddy_velocity == got
    in_code = AppConfig(mesh=MeshConfig(type="fesom2"),
                        data=DataConfig(ncinput=["a.nc", "b.nc"], eddy_velocity=FESOM2))
    assert in_code.data.eddy_velocity == got
    assert eddy_velocity_paths(in_code.data) == ("a.nc", "b.nc")
    assert got.canonical() == {
        "path": [], "var_u": "bolus_u", "var_v": "bolus_v", "var_w": "bolus_w",
        "axes": [50.0, 15.0, -90.0], "time_averaging": "mean", "time_stamp": None,
        "time_window": None, "time_offset": None}


def test_every_key(shelf, tmp_path):
    """A list of paths, other names, geographic axes, the clock by stamp and window; an empty key
    ``eddy_velocity:`` is no block."""
    got = _load(shelf, tmp_path / "a", {
        "path": ["/a.nc", "/b.nc"], "var_u": "ue", "var_v": "ve", "var_w": "we",
        "axes": "geographic", "time_stamp": "start", "time_window": "calendar_year",
        "time_offset": "-30 min"}).data.eddy_velocity
    assert got.canonical() == {
        "path": ["/a.nc", "/b.nc"], "var_u": "ue", "var_v": "ve", "var_w": "we",
        "axes": "geographic", "time_averaging": None, "time_stamp": "start",
        "time_window": "calendar_year", "time_offset": "-30 min"}
    assert _load(shelf, tmp_path / "b", None,
                 data={"eddy_velocity": None}).data.eddy_velocity is None


AXES = ("valid: geographic, fesom2 (= 50, 15, -90) or the three angles [alpha, beta, gamma] of the "
        "model's namelist, in degrees")


@pytest.mark.parametrize("block, texts", [
    ({}, ("axes is required", AXES)),
    ({"axes": None}, ("axes is required", AXES)),
    ({"axes": "rotated"}, ("axes 'rotated'", AXES)),
    ({"axes": [50, 15]}, ("axes [50, 15]", AXES)),
    ({"axes": [50, 15, float("nan")]}, ("axes [50, 15, nan]", AXES)),
    ({"axes": [50, 15, True]}, ("axes [50, 15, True]", AXES)),
    ({**FESOM2, "var_w": None}, ("without the vertical part the water is pushed through bed and "
                                 "surface", "bolus_w")),
    ({**FESOM2, "var_u": ["a", "b"]}, ("var_u ['a', 'b']", "valid: the name of one variable")),
    ({**FESOM2, "uv": "x"}, ("unknown key 'uv'", "valid: path, var_u, var_v, var_w, axes, "
                             "time_averaging, time_stamp, time_window, time_offset")),
    ({**FESOM2, "time_averaging": "mean", "time_stamp": "end", "time_window": "1 d"},
     ("time_averaging and time_stamp / time_window are two ways",)),
    ({**FESOM2, "time_averaging": "yearly"}, ("time_averaging must be 'mean' or 'instant'",)),
    ({**FESOM2, "time_stamp": "end"}, ("time_window",)),
    ({**FESOM2, "time_offset": "1 h"}, ("no clock", "time_averaging: mean")),
    ({**FESOM2, "path": []}, ("path must be a non-empty string or a non-empty list",)),
    ({**FESOM2, "path": "a.grib"}, ("is a GRIB file",)),
    ("fesom2", ("must be a mapping", "'fesom2'")),
], ids=["empty", "null", "name", "two", "nan", "bool", "no-w", "two-names", "unknown", "two-clocks",
        "averaging", "no-window", "offset", "no-path", "grib", "text"])
def test_refused_blocks(shelf, tmp_path, block, texts):
    """Each text starts with the name of the block and says what is valid.
    Old source: only the warning that the key is unknown."""
    said = _refused(_load, shelf, tmp_path, block)
    assert said.startswith("data.eddy_velocity"), said
    for text in texts:
        assert text in said


def test_relative_path(shelf, tmp_path, monkeypatch):
    """Paths are taken from the folder of the configuration, not the working directory; those of a
    block read without the folder too.
    Mutants: the paths taken from the working directory; the step in ``_resolve_paths`` left out."""
    from kelp.core.config import _resolve_paths
    elsewhere = tmp_path / "else" / "where"
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    config = _load(shelf, tmp_path / "run", {**FESOM2, "path": ["../x", "/y_*.nc"]})
    assert config.data.eddy_velocity.path == (str(tmp_path / "x"), "/y_*.nc")
    in_code = AppConfig(mesh=MeshConfig(type="fesom2"),
                        data=DataConfig(eddy_velocity={**FESOM2, "path": "../x"}))
    assert in_code.data.eddy_velocity.path == ("../x",)
    _resolve_paths(in_code, tmp_path / "run")
    assert in_code.data.eddy_velocity.path == (str(tmp_path / "x"),)


@pytest.mark.parametrize("mesh_type", ["healpix", "fesomc", "fesom14", "nemo", "mitgcm"])
def test_a_reader_without_it(mesh_type):
    """Mutant: a declaration given to one of them."""
    said = _refused(lambda: AppConfig(mesh=MeshConfig(type=mesh_type),
                                      data=DataConfig(eddy_velocity=dict(FESOM2))))
    assert said == (f"{HEAD}the reader of mesh.type '{mesh_type}' adds no eddy-induced velocity; "
                    "valid: mesh.type fesom2")


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

FLAT = {"three_d": False}
ATMOS, SEA = {"atmos": WIND}, {"atmos": WIND, "waves": WAVES}


def _refuse_run(config):
    from kelp.side_checks import refuse_run
    refuse_run(config, None, MESH)


@pytest.mark.parametrize("change, text", [
    (FLAT, "a 2-D run"),
    ({**FLAT, "modules": {"sea_ice": {"mode": "pure", "conc_var": "a_ice"}},
      "mode": {"var_u": "uice", "var_v": "vice"}}, "a 2-D run"),
    ({"mode": {"w_source": "zero", "var_w": None}}, "mode.w_source: zero"),
    ({"modules": ICEBERG, "streams": ATMOS, "numerics": {"sample_interp": "barycentric"}},
     "modules.iceberg"),
    ({"modules": RESUSPEND}, "modules.buoyancy.resuspend"),
], ids=["2d", "pure-ice", "no-w", "iceberg", "resuspend"])
def test_refused_runs(shelf, tmp_path, change, text):
    """Mutants: one of the rules left out; ``buoyancy`` with ``resuspend`` looked for by the name
    of the module."""
    said = _refused(_refuse_run, _load(shelf, tmp_path / "with", **change))
    assert said.startswith(HEAD + text), said
    assert "; valid: " in said
    _refuse_run(_load(shelf, tmp_path / "without", None, **change))


@pytest.mark.parametrize("change, named", [
    ({}, None), ({"modules": _sinking()}, None), ({"modules": DVM}, None),
    ({"modules": OIL, "streams": SEA}, "modules.oil"),
    ({"modules": {**WINDAGE, **STOKES}, "streams": SEA}, "modules.stokes, modules.windage"),
], ids=["plain", "sinking", "dvm", "oil", "windage-stokes"])
def test_accepted_runs(shelf, tmp_path, change, named):
    """Sinking particles go on; bodies at the surface with one warning.
    Mutants: every ``buoyancy`` refused; ``oil`` left out of the warned modules."""
    from kelp.readers._eddy import eddy_velocity_warnings
    config = _load(shelf, tmp_path, **change)
    _refuse_run(config)
    said = eddy_velocity_warnings(config)
    assert len(said) == (named is not None)
    for text in said:
        assert text.startswith(HEAD) and named in text


def _run_and_info(path):
    """The refusals of ``kelp run`` and ``kelp info``, and what both warn of; no output file."""
    ran = {}
    with refusal(ValueError) as said, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from kelp.cli.main import main
        main(["run", str(path)])
    ran["run"] = str(said.value), [str(w.message) for w in caught if HEAD in str(w.message)]
    info = shelf_case.kelp("info", path)
    assert info.code == 1
    lines = info.err.splitlines()
    ran["info"] = (lines[-1].removeprefix("error: "),
                   [ln.removeprefix("warning: ") for ln in lines[:-1] if HEAD in ln])
    assert sorted(p.name for p in path.parent.iterdir()) == ["run.yaml", "seeds.dat"]
    return ran


def test_run_and_info_refuse_alike(shelf, tmp_path):
    """Mutant: the call missing in ``refuse_run``."""
    ran = _run_and_info(_yaml(shelf, tmp_path / "flat", three_d=False))
    assert ran["run"] == ran["info"]
    assert ran["run"][0].startswith(HEAD + "a 2-D run")


def test_run_and_info_warn_alike_and_stop(shelf, tmp_path):
    """The warning about bodies at the surface, once each; then a folder of the currents without
    the files of the eddy-induced velocity stops both.  Mutant: the warning missing in one of the
    two."""
    path = _yaml(shelf, tmp_path / "wind", modules=WINDAGE | STOKES, streams=SEA)
    ran = _run_and_info(path)
    assert ran["run"] == ran["info"]
    text, warned = ran["run"]
    assert text.startswith(HEAD) and "holds no such file of bolus_u, bolus_v, bolus_w" in text
    assert len(warned) == 1 and "modules.windage" in warned[0]


# ---------------------------------------------------------------------------
# the records
# ---------------------------------------------------------------------------

def _record(config) -> str:
    from kelp.resume import run_record
    return run_record(config, None, selection={}, outputs={})


def _compat(config) -> dict:
    from kelp.resume import run_sections
    from kelp.statistics.collection import _COMPAT_DROP_IF_NONE, _COMPAT_SKIP
    return run_sections(config, None, skip=_COMPAT_SKIP, drop_if_none=_COMPAT_DROP_IF_NONE)


def test_records_without_the_block(shelf, tmp_path, monkeypatch):
    """No record of a run without the block names it, and neither the run nor ``kelp info``
    imports the module of the block.
    Mutants: the key missing in either list of the keys dropped while None; the import outside
    the condition in one of the three places."""
    config = _load(shelf, tmp_path / "a", None)
    assert '"eddy' not in _record(config)
    assert '"eddy' not in json.dumps(_compat(config))

    from kelp import readers, tracking
    monkeypatch.delitem(sys.modules, "kelp.readers._eddy", raising=False)
    monkeypatch.delattr(readers, "_eddy", raising=False)
    path = _yaml(shelf, tmp_path / "b", None)
    assert shelf_case.kelp("info", path).code == 0

    class Opened(Exception):
        pass

    def stop(*args, **kw):
        raise Opened
    monkeypatch.setattr(tracking, "_open_run_dataset", stop)
    with pytest.raises(Opened):
        shelf_case.kelp("run", path)
    assert "kelp.readers._eddy" not in sys.modules


def test_records_and_cache_name(shelf, tmp_path):
    """Other axes, another name and files written again are another run and other shared fields;
    the axes by name or by their angles are the same.
    Old source: one name for all.  Mutants: the settings, or the state of the files, left out of
    the name of the shared fields or of the record."""
    from kelp.resume import first_difference
    from kelp.tracking import _shared_fields_tag
    files = tmp_path / "eddy"
    files.mkdir()
    (files / "bolus_u.fesom.2010.nc").write_bytes(b"CDF\x01" + bytes(20))

    path = _yaml(shelf, tmp_path / "run", {}, numerics={"shared_fields_generation": "g"})
    text = path.read_text()

    def config(**block):                # the other files of the run stay as they are
        doc = yaml.safe_load(text)
        doc["data"]["eddy_velocity"] = {**FESOM2, "path": str(files), **block}
        path.write_text(yaml.safe_dump(doc))
        return load_config(str(path))

    base = config()
    record, tag = _record(base), _shared_fields_tag(base)
    assert json.loads(record)["run"]["data"]["eddy_velocity"] == \
        base.data.eddy_velocity.canonical()
    same = config(axes=[50, 15, -90])
    assert first_difference(record, _record(same)) is None and _shared_fields_tag(same) == tag

    seen = {tag}
    for block, key in (({"axes": "geographic"}, "axes"), ({"var_u": "ue"}, "var_u")):
        other = config(**block)
        assert json.loads(_record(other))["run"]["data"]["eddy_velocity"] == \
            other.data.eddy_velocity.canonical()
        assert first_difference(record, _record(other))[0] == f"run.data.eddy_velocity.{key}"
        assert first_difference(json.dumps(_compat(base)), json.dumps(_compat(other)))[0] == \
            f"run.data.eddy_velocity.{key}"
        seen.add(_shared_fields_tag(other))
    (files / "bolus_u.fesom.2010.nc").write_bytes(b"CDF\x01" + bytes(40))
    assert first_difference(record, _record(base))[0] == "data_stat.eddy_velocity"
    seen.add(_shared_fields_tag(base))
    assert len(seen) == 4

    # without a path the files are those of the currents
    plain = _load(shelf, tmp_path / "plain")
    stat = json.loads(_record(plain))["data_stat"]
    assert stat["eddy_velocity"] == stat["data.ncinput"] != ["missing"]
