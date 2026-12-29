"""The ``data.aux_streams`` section: its strict parser, the run and
compatibility records, and the refusal of a stream no module reads.

A stream is a second data source with its own files and clock (fields such as
a shortwave flux or a chlorophyll field for the physics modules). Without the
key every record keeps its bytes; with it the run record carries each
stream's canonical settings and the fingerprint of every stream file.
"""
from __future__ import annotations

import io
import json
import os
from contextlib import redirect_stderr
from pathlib import Path

import pytest
import yaml

from kelp.core.config import (AppConfig, AuxStreamConfig, AuxVariable, DataConfig,
                              NumericsConfig, load_config, parse_aux_streams)
from tests._info_refusal import refusal

VALID_KEYS = ("reader, path, variables, time_averaging, time_stamp, time_window, time_offset, "
              "vector_frame, lon_name, lat_name, time_name, healpix_zoom")
NO_CLOCK = (
    "no clock: say how the records are placed in time, e.g. time_averaging: mean (model "
    "means stamped at the end of their window), time_stamp: start with its time_window (a "
    "product stamped at the window start, as stores written from GRIB), or time_stamp: "
    "end + time_window: 1 h (hourly means stamped at the end of their hour)")
UNREAD = "data.aux_streams.atmos is read by no module; remove it"


def _stream(path, **kw):
    """A valid raw stream: one hourly-mean role on a latitude-longitude file."""
    raw = {"reader": "cf_latlon", "path": str(path), "variables": {"swr": "avg_snswrf"},
           "time_stamp": "end", "time_window": "1 h"}
    raw.update(kw)
    return raw


def _forcing(tmp_path):
    """Two stream files (their bytes are never opened by the parser) and the glob naming them."""
    folder = tmp_path / "forcing"
    folder.mkdir()
    for month in ("01", "02"):
        (folder / f"ssr_2005_{month}.nc").write_bytes(b"CDF\x01" + bytes(60))
    return folder, str(folder / "ssr_2005_*.nc")


def _config(tmp_path, streams=None, **numerics):
    data = DataConfig(ncinput=str(tmp_path / "ocean.nc"), time_averaging="instant",
                      aux_streams=streams)
    return AppConfig(numerics=NumericsConfig(dt=3600.0, **numerics), data=data)


def _record(config):
    from kelp.resume import run_record
    return json.loads(run_record(config, None, selection={"n_particles": 1}, outputs={}))


def _compat_sections(config):
    from kelp.resume import run_sections
    from kelp.statistics.collection import _COMPAT_DROP_IF_NONE, _COMPAT_SKIP
    return run_sections(config, None, skip=_COMPAT_SKIP, drop_if_none=_COMPAT_DROP_IF_NONE)


# ---------------------------------------------------------------------------
# no stream: nothing changes
# ---------------------------------------------------------------------------

def test_no_streams_records_unchanged(tmp_path):
    """Without the key the run and compatibility records carry no
    ``aux_streams`` entry anywhere, and the shared-fields tag is the same with
    and without a stream (the tag is built from an explicit key list).

    Mutant: the ``data`` entry of either drop list missing -> red (the record
    gains ``"aux_streams": null``).
    """
    from kelp.tracking import _shared_fields_tag
    plain = _config(tmp_path, shared_fields_generation="g1")
    assert plain.data.aux_streams is None
    rec = _record(plain)
    assert "aux_streams" not in rec["run"]["data"]
    assert not any(k.startswith("aux_streams") for k in rec["data_stat"])
    compat = _compat_sections(plain)
    assert "aux_streams" not in compat["run"]["data"]
    assert not any(k.startswith("aux_streams") for k in compat["data_stat"])
    _, pattern = _forcing(tmp_path)
    with_stream = _config(tmp_path, {"atmos": _stream(pattern)}, shared_fields_generation="g1")
    assert _shared_fields_tag(with_stream) == _shared_fields_tag(plain)


# ---------------------------------------------------------------------------
# the parser
# ---------------------------------------------------------------------------

def test_variable_forms(tmp_path):
    """The three forms of a role: a name, a list (summed, in config order),
    ``{name, units}`` with a name or a list; a 32-character stream name and
    every stream key are accepted."""
    path = str(tmp_path / "a.nc")
    got = parse_aux_streams({"atmos": _stream(path, variables={
        "swr": "avg_snswrf",
        "chl": ["PhyChl", "DiaChl"],
        "ssr": {"name": "ssr", "units": "W m-2"},
        "sum": {"name": ["a", "b"], "units": "mg m-3"},
    })}, None)
    assert got["atmos"].variables == (
        AuxVariable("swr", ("avg_snswrf",), None),
        AuxVariable("chl", ("PhyChl", "DiaChl"), None),
        AuxVariable("ssr", ("ssr",), "W m-2"),
        AuxVariable("sum", ("a", "b"), "mg m-3"),
    )
    name = "a" * 32
    spec = parse_aux_streams({name: _stream(path, lon_name="longitude", lat_name="latitude",
                                            time_name="valid_time",
                                            time_offset="-30 min")}, None)[name]
    assert spec == AuxStreamConfig(
        name=name, reader="cf_latlon", path=(path,),
        variables=(AuxVariable("swr", ("avg_snswrf",), None),), time_averaging=None,
        time_stamp="end", time_window="1 h", time_offset="-30 min",
        vector_frame="geographic", lon_name="longitude", lat_name="latitude",
        time_name="valid_time", healpix_zoom=None)
    hp = parse_aux_streams({"ocean": {"reader": "healpix", "path": [path, path + "2"],
                                      "variables": {"u10": "u"}, "time_averaging": "instant",
                                      "healpix_zoom": 7}}, None)["ocean"]
    assert (hp.reader, hp.path, hp.time_averaging, hp.healpix_zoom) == (
        "healpix", (path, path + "2"), "instant", 7)
    assert parse_aux_streams(None, None) is None
    assert parse_aux_streams({}, None) is None


def _grib_file(tmp_path):
    p = tmp_path / "looks_like_netcdf.nc"
    p.write_bytes(b"GRIB" + bytes(20))
    return p


def _registry_message(name):
    from kelp.readers import get_reader
    with pytest.raises(KeyError) as exc:
        get_reader(name)
    return exc.value.args[0]


def _time_options_message(**kw):
    from kelp.readers.fesom14._timeaxis import TimeOptions
    with pytest.raises(ValueError) as exc:
        TimeOptions(**kw).validate()
    return str(exc.value)


# (label, stream name, raw settings (tmp_path -> dict), expected message after the prefix)
_REFUSALS = [
    ("unknown_key", "atmos", lambda t: _stream(t / "a.nc", block_size=4),
     f"unknown key 'block_size'; valid: {VALID_KEYS}"),
    ("name_primary", "primary", lambda t: _stream(t / "a.nc"),
     "the name 'primary' is reserved for the run's own velocity data; choose another name"),
    ("name_upper", "Atmos", lambda t: _stream(t / "a.nc"),
     "a stream name is a lower-case letter followed by at most 31 lower-case letters, "
     "digits or underscores"),
    ("name_dash", "a-b", lambda t: _stream(t / "a.nc"),
     "a stream name is a lower-case letter followed by at most 31 lower-case letters, "
     "digits or underscores"),
    ("name_33", "a" * 33, lambda t: _stream(t / "a.nc"),
     "a stream name is a lower-case letter followed by at most 31 lower-case letters, "
     "digits or underscores"),
    ("reader_fesomc", "atmos", lambda t: _stream(t / "a.nc", reader="fesomc"),
     "reader 'fesomc' is not a stream reader in this version; valid: cf_latlon, fesom14, fesom2, "
     "fvcom, healpix, icon, lonlat_centre, mitgcm, mom6, nemo, roms"),
    ("reader_unknown", "atmos", lambda t: _stream(t / "a.nc", reader="foo"),
     None),   # the registry's own message
    ("grib_suffix", "atmos", lambda t: _stream("x.grib"),
     "path 'x.grib' is a GRIB file; convert to NetCDF or Zarr first"),
    ("grb_suffix", "atmos", lambda t: _stream("x.grb"),
     "path 'x.grb' is a GRIB file; convert to NetCDF or Zarr first"),
    ("grib2_suffix", "atmos", lambda t: _stream("x.grib2"),
     "path 'x.grib2' is a GRIB file; convert to NetCDF or Zarr first"),
    ("grib_bytes", "atmos", lambda t: _stream(_grib_file(t)),
     "path '{grib}' is a GRIB file; convert to NetCDF or Zarr first"),
    ("variables_empty", "atmos", lambda t: _stream(t / "a.nc", variables={}),
     "variables is empty; name at least one role, e.g. swr: <variable name>"),
    ("list_empty", "atmos", lambda t: _stream(t / "a.nc", variables={"chl": []}),
     "variables.chl: the list of variable names is empty"),
    ("name_not_string", "atmos", lambda t: _stream(t / "a.nc", variables={"swr": 3}),
     "variables.swr must be a variable name, a non-empty list of variable names (summed) or "
     "{name: <variable name or list>, units: <units>}, got 3"),
    ("no_clock", "atmos",
     lambda t: {k: v for k, v in _stream(t / "a.nc").items()
                if k not in ("time_stamp", "time_window")},
     NO_CLOCK),
    ("offset_alone", "atmos",
     lambda t: {**{k: v for k, v in _stream(t / "a.nc").items()
                   if k not in ("time_stamp", "time_window")}, "time_offset": "+45 min"},
     NO_CLOCK),
    ("averaging_and_stamp", "atmos", lambda t: _stream(t / "a.nc", time_averaging="mean"),
     "time_averaging and time_stamp / time_window are two ways to place the records in time; "
     "give one of them"),
    ("averaging_none", "atmos",
     lambda t: {**{k: v for k, v in _stream(t / "a.nc").items()
                   if k not in ("time_stamp", "time_window")}, "time_averaging": "none"},
     "time_averaging must be 'mean' or 'instant', got 'none'"),
    ("vector_frame_grid", "atmos", lambda t: _stream(t / "a.nc", vector_frame="grid"),
     "vector_frame: grid-relative vectors are not rotated in this version; valid: "
     "geographic"),
    ("lon_name_fesom2", "atmos",
     lambda t: _stream(t / "a.nc", reader="fesom2", lon_name="lon"),
     "lon_name is a key of reader cf_latlon; this stream's reader is fesom2"),
    ("zoom_cf_latlon", "atmos", lambda t: _stream(t / "a.nc", healpix_zoom=7),
     "healpix_zoom is a key of reader healpix; this stream's reader is cf_latlon"),
    ("zoom_negative", "atmos",
     lambda t: _stream(t / "a.nc", reader="healpix", healpix_zoom=-1),
     "healpix_zoom must be an integer >= 0, got -1"),
    ("centre_without_window", "atmos",
     lambda t: {**{k: v for k, v in _stream(t / "a.nc").items() if k != "time_window"},
                "time_stamp": "centre"},
     None),   # the record-time options' own message
]


@pytest.mark.parametrize("label,name,make,expected", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_stream_refusals(tmp_path, label, name, make, expected):
    """Each refused setting gives one message beginning
    ``data.aux_streams.<name>: ``; the unknown reader quotes the reader
    registry, the incomplete record-time options quote their own check."""
    if label == "reader_unknown":
        expected = _registry_message("foo")
    elif label == "centre_without_window":
        expected = _time_options_message(stamp="centre", window=None, offset=None)
    elif label == "grib_bytes":
        expected = expected.format(grib=tmp_path / "looks_like_netcdf.nc")
    with pytest.raises(ValueError) as exc:
        parse_aux_streams({name: make(tmp_path)}, None)
    assert str(exc.value) == f"data.aux_streams.{name}: {expected}"


@pytest.mark.parametrize("order", [("cue", "cue_time"), ("cue_time", "cue")])
def test_colliding_stream_names_refused(tmp_path, order):
    """Two streams ``x`` and ``x_time`` would write one trajectory attribute
    (``aux_stream_x_time`` is the settings of ``x_time`` and the clock of ``x``): refused
    at parsing in either order, naming both streams.  ``x`` and ``x_times`` pass.
    Mutant: the check dropped -> red (both parse)."""
    raw = {name: _stream(tmp_path / f"{name}.nc") for name in order}
    with pytest.raises(ValueError) as exc:
        parse_aux_streams(raw, None)
    assert str(exc.value) == (
        "data.aux_streams.cue_time: the stream names cue and cue_time collide: the "
        "trajectory attribute aux_stream_cue_time would hold both the settings of cue_time "
        "and the clock of cue; rename one of them")
    ok = parse_aux_streams({"cue": _stream(tmp_path / "a.nc"),
                            "cue_times": _stream(tmp_path / "b.nc")}, None)
    assert list(ok) == ["cue", "cue_times"]


# ---------------------------------------------------------------------------
# the records
# ---------------------------------------------------------------------------

def test_stream_records(tmp_path):
    """With a stream the run record holds its canonical settings (every key,
    ``None`` included) under ``run.data.aux_streams`` and the fingerprint of
    each matched file under ``data_stat["aux_streams.atmos"]``; touching a
    stream file changes the record, an operational key does not. The
    compatibility record carries the same two entries.

    Mutant: ``run_sections`` keeps the ``asdict`` form -> red (variables a
    list of dicts); no ``data_stat`` entry -> red.
    """
    folder, pattern = _forcing(tmp_path)
    raw = _stream(pattern, variables={"swr": {"name": "avg_snswrf", "units": "W m-2"},
                                      "chl": ["PhyChl", "DiaChl"]})
    config = _config(tmp_path, {"atmos": raw})
    expected = {
        "name": "atmos", "reader": "cf_latlon", "path": [pattern],
        "variables": {"swr": {"names": ["avg_snswrf"], "units": "W m-2"},
                      "chl": {"names": ["PhyChl", "DiaChl"], "units": None}},
        "time_averaging": None, "time_stamp": "end", "time_window": "1 h",
        "time_offset": None, "vector_frame": "geographic", "lon_name": None,
        "lat_name": None, "time_name": None, "healpix_zoom": None,
    }
    assert config.data.aux_streams["atmos"].canonical() == expected
    rec = _record(config)
    assert rec["run"]["data"]["aux_streams"] == {"atmos": expected}
    stat = rec["data_stat"]["aux_streams.atmos"]
    assert [entry[0] for entry in stat] == ["ssr_2005_01.nc", "ssr_2005_02.nc"]
    compat = _compat_sections(config)
    assert compat["run"]["data"]["aux_streams"] == {"atmos": expected}
    assert compat["data_stat"]["aux_streams.atmos"] == stat
    # an operational key leaves the record as it was
    other = _config(tmp_path, {"atmos": raw}, prefetch_background=1)
    assert _record(other) == rec
    # a touched stream file changes it
    f = folder / "ssr_2005_02.nc"
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert _record(config)["data_stat"] != rec["data_stat"]


# ---------------------------------------------------------------------------
# paths from a YAML file
# ---------------------------------------------------------------------------

def _yaml(tmp_path, streams, modules=None, *, name="cfg.yaml"):
    doc = {
        "mode": {"Fdrift2D": True, "time_dir": 1.0},
        "numerics": {"dt": 3600.0, "integrator": "euler"},
        "mesh": {"type": "fesom2", "meshpath": "mesh"},
        "data": {"ncinput": "ocean", "inicloud": "seeds.txt",
                 "output_path": str(tmp_path / "out" / "traj.nc"),
                 "time_averaging": "instant", "aux_streams": streams},
        "time": {"start_time_idx": 0, "n_steps": 2},
    }
    if modules is not None:
        doc["modules"] = modules
    path = tmp_path / "conf" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "out").mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_relative_paths_resolved(tmp_path, monkeypatch):
    """A relative glob resolves against the configuration folder, not the
    working directory; a relative ``x.nc`` beside the configuration whose
    first four bytes are ``GRIB`` is refused although the working directory
    holds no such file. (The stream-use refusal is switched off: this test is
    about the paths.)

    Mutant: the section parsed in ``AppConfig.__post_init__`` against the
    working directory -> red (the glob stays relative, the GRIB file is not
    found).
    """
    import kelp.core.config as config_mod
    monkeypatch.setattr(config_mod, "refuse_unread_streams", lambda cfg: None)
    conf = tmp_path / "conf"
    (conf / "forcing").mkdir(parents=True)
    (conf / "forcing" / "ssr_2005_01.nc").write_bytes(b"CDF\x01" + bytes(20))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cfg = load_config(str(_yaml(tmp_path, {"atmos": _stream("forcing/ssr_2005_*.nc")})))
    assert cfg.data.aux_streams["atmos"].path == (str(conf.resolve() / "forcing"
                                                      / "ssr_2005_*.nc"),)
    (conf / "x.nc").write_bytes(b"GRIB" + bytes(20))
    path = _yaml(tmp_path, {"atmos": _stream("x.nc")}, name="grib.yaml")
    with pytest.raises(ValueError) as exc:
        load_config(str(path))
    assert str(exc.value) == (f"data.aux_streams.atmos: path '{conf.resolve() / 'x.nc'}' is a "
                              "GRIB file; convert to NetCDF or Zarr first")


def test_code_built_stream_paths_kept_then_resolved(tmp_path):
    """A raw stream set on a configuration built in code keeps its relative
    path as given; resolving the configuration's paths against a folder
    makes it absolute there and checks the file it names for GRIB bytes.

    Mutant: the stream block of the path resolution removed -> red (the path
    stays relative, the GRIB file passes).
    """
    from kelp.core.config import _resolve_paths
    config = _config(tmp_path, {"atmos": _stream("x.nc")})
    assert config.data.aux_streams["atmos"].path == ("x.nc",)
    folder = tmp_path / "conf"
    folder.mkdir()
    _resolve_paths(config, folder)
    assert config.data.aux_streams["atmos"].path == (str(folder.resolve() / "x.nc"),)
    (folder / "x.nc").write_bytes(b"GRIB" + bytes(20))
    config = _config(tmp_path, {"atmos": _stream("x.nc")})
    with pytest.raises(ValueError) as exc:
        _resolve_paths(config, folder)
    assert str(exc.value) == (f"data.aux_streams.atmos: path '{folder.resolve() / 'x.nc'}' is "
                              "a GRIB file; convert to NetCDF or Zarr first")


# ---------------------------------------------------------------------------
# a stream no module reads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("modules", [None, {}], ids=["absent", "empty"])
def test_unread_streams_without_modules(tmp_path, modules):
    """A stream in a run without modules is refused by ``load_config``,
    ``kelp info`` (exit 1, one error line), ``kelp run`` and ``run_tracking``
    on a configuration built in code, and nothing is written.

    Mutant: the check only inside ``resolve_modules`` -> red (no entry
    resolves modules when the section is absent or empty).
    """
    from kelp.cli.main import main as cli_main
    from kelp.tracking import run_tracking
    _, pattern = _forcing(tmp_path)
    path = _yaml(tmp_path, {"atmos": _stream(pattern)}, modules)
    out = tmp_path / "out"
    with pytest.raises(ValueError) as exc:
        load_config(str(path))
    assert str(exc.value) == UNREAD
    err = io.StringIO()
    with redirect_stderr(err):
        assert cli_main(["info", str(path)]) == 1
    assert err.getvalue() == f"error: {UNREAD}\n"
    with refusal(ValueError) as exc:
        cli_main(["run", str(path)])
    assert str(exc.value) == UNREAD
    config = _config(tmp_path, {"atmos": _stream(pattern)})
    config.data.output_path = str(out / "traj.nc")
    config.modules = {} if modules is None else modules
    with pytest.raises(ValueError) as exc:
        run_tracking(config)
    assert str(exc.value) == UNREAD
    assert list(out.iterdir()) == []


def test_unread_streams_entries_without_load_config(tmp_path):
    """The resolution entry refuses a stream of a configuration without
    modules, before it looks at the (empty) section.

    Mutant: ``resolve_config`` without the check -> red (it returns None).
    """
    from kelp.engine.registry import resolve_config
    _, pattern = _forcing(tmp_path)
    config = _config(tmp_path, {"atmos": _stream(pattern)})
    with pytest.raises(ValueError) as exc:
        resolve_config(config)
    assert str(exc.value) == UNREAD
