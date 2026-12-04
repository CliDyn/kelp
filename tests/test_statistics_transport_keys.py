"""Configuration keys of the face transports item and of the first line
reached on ``crossings``: the parser's options and refusals, the canonical
text, the store format and the run-level refusals.

Synthetic configurations and the synthetic cases of ``tests/_stats_synth.py``
only: the parser resolves paths, it opens no file.
"""
from __future__ import annotations

import copy
import json

import pytest
import yaml

from kelp.statistics.config import info_lines, parse_statistics, store_format
from tests.test_statistics_config import SPEC_SECTION
from tests.test_statistics_config_keys import FORMAT1_TEXT


GRIDS = {"ll": {"lonlat": {"lon": [0.0, 10.0, 0.5], "lat": [0.0, 10.0, 0.5]}},
         "ll2": {"lonlat": {"lon": [-180.0, 180.0, 1.0], "lat": [-80.0, 80.0, 1.0]}},
         "hp": {"healpix": 8}}


def _parse(section, tmp_path):
    return parse_statistics(copy.deepcopy(section), tmp_path)


def _refused(section, tmp_path, path, text):
    """Parse ``section``: a ValueError that starts with ``path``, contains
    ``text`` and names the valid choices."""
    with pytest.raises(ValueError) as exc:
        parse_statistics(copy.deepcopy(section), tmp_path)
    msg = str(exc.value)
    assert msg.startswith(path), msg
    assert text in msg, msg
    assert "valid:" in msg, msg
    return msg


def _base(items, **top):
    raw = {
        "grids": copy.deepcopy(GRIDS),
        "depth_bins": {"z": [0, 100, 500]},
        "windows": {"daily": {"every_days": 1}},
        "items": items,
    }
    raw.update(copy.deepcopy(top))
    return raw


def _ft(*, variables=None, top=None, **kw):
    """A section with one face_transports item on the grid ``ll``; ``kw``
    adds or replaces item keys (a value of None removes the key),
    ``variables`` sets ``statistics.variables``, ``top`` other top keys."""
    item = {"name": "ft", "type": "face_transports", "grid": "ll"}
    for key, value in kw.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    extra = dict(top or {})
    if variables is not None:
        extra["variables"] = variables
    return _base([item], **extra)


def _crossings(**kw):
    item = {"name": "x", "type": "crossings", "by": ["line"],
            "lines": {"inline": [{"name": "m", "coords": [[1.0, 1.0], [1.0, 9.0]]}]}}
    item.update(kw)
    return _base([item])


# ---------------------------------------------------------------------------
# the parser
# ---------------------------------------------------------------------------

def test_format1_text_and_format_unchanged(tmp_path):
    cfg = _parse(yaml.safe_load(SPEC_SECTION)["statistics"], tmp_path)
    text = cfg.text.replace(json.dumps(str(tmp_path.resolve()))[1:-1], "<dir>")
    assert text == FORMAT1_TEXT
    assert store_format(cfg) == 1
    assert "first_of_set" not in cfg.text and "face_transports" not in cfg.text
    assert all("first_of_set" not in it.options for it in cfg.items)


def test_face_transports_defaults(tmp_path):
    it = _parse(_ft(), tmp_path).items[0]
    assert it.type == "face_transports"
    assert it.by == () and it.grid == "ll" and it.depth_bins is None
    assert it.window is None and it.labels is None and it.age_bins is None
    assert it.options == {"faces": ("east", "north"), "vertical": None, "weighted": False}


def test_face_transports_by_window_and_weighted(tmp_path):
    section = _ft(by=["window", "cohort"], window="daily", weighted=True,
                  top={"cohorts": {"by": ["release_time"]}, "weights": {"quantum": 1.0}})
    it = _parse(section, tmp_path).items[0]
    assert it.by == ("window", "cohort") and it.window == "daily"
    assert it.options["weighted"] is True
    # the window reference and the window key go together
    _refused(_ft(by=["window"]), tmp_path, "statistics.items[0].window", "needs window")
    _refused(_ft(window="daily"), tmp_path, "statistics.items[0].window", "not in by")
    _refused(_ft(weighted=True), tmp_path, "statistics.items[0].weighted",
             "needs statistics.weights")


def test_faces_are_stored_in_family_order(tmp_path):
    from kelp.statistics.config import FACE_FAMILIES
    assert FACE_FAMILIES == ("east", "north", "down")
    it = _parse(_ft(faces=["down", "east"], vertical={"depth_bins": "z"}), tmp_path).items[0]
    assert it.options["faces"] == ("east", "down")
    it = _parse(_ft(faces=["north"]), tmp_path).items[0]
    assert it.options["faces"] == ("north",)
    it = _parse(_ft(faces=["north", "east"]), tmp_path).items[0]
    assert it.options["faces"] == ("east", "north")


def test_vertical_forms(tmp_path):
    assert _parse(_ft(vertical={"depth_bins": "z"}), tmp_path).items[0] \
        .options["vertical"] == {"depth_bins": "z"}
    opt = _parse(_ft(vertical={"variable": "thetao", "edges": [0, 5, 10]},
                     variables=["thetao"]), tmp_path).items[0].options["vertical"]
    assert opt == {"variable": "thetao", "edges": (0.0, 5.0, 10.0)}
    assert all(type(e) is float for e in opt["edges"])
    # a scalar axis needs no depth bins and goes with every family but down
    it = _parse(_ft(faces=["north"], vertical={"variable": "thetao", "edges": [-2, 30]},
                    variables=["thetao"]), tmp_path).items[0]
    assert it.options["vertical"]["edges"] == (-2.0, 30.0)


@pytest.mark.parametrize("section, path, text", [
    (_ft(grid="hp"), "statistics.items[0].grid", "lon-lat grid"),
    (_ft(grid=None), "statistics.items[0].grid", "missing"),
    (_ft(grid="nope"), "statistics.items[0].grid", "unknown grid"),
    (_ft(faces=[]), "statistics.items[0].faces", "valid: east, north, down"),
    (_ft(faces="east"), "statistics.items[0].faces", "valid: east, north, down"),
    (_ft(faces=["east", "east"]), "statistics.items[0].faces", "twice"),
    (_ft(faces=["west"]), "statistics.items[0].faces", "unknown face family"),
    (_ft(faces=["east", "down"]), "statistics.items[0].faces", "down needs vertical.depth_bins"),
    (_ft(faces=["down"], vertical={"variable": "thetao", "edges": [0, 1]},
         variables=["thetao"]), "statistics.items[0].faces", "down needs vertical.depth_bins"),
    (_ft(vertical={"depth_bins": "z", "edges": [0, 1]}), "statistics.items[0].vertical",
     "edges"),
    (_ft(vertical={"depth_bins": "z", "variable": "thetao"}, variables=["thetao"]),
     "statistics.items[0].vertical", "exactly one of depth_bins and variable"),
    (_ft(vertical={}), "statistics.items[0].vertical", "exactly one of depth_bins and variable"),
    (_ft(vertical="z"), "statistics.items[0].vertical", "depth_bins"),
    (_ft(vertical={"depth_bins": "z", "units": "m"}), "statistics.items[0].vertical.units",
     "unknown key"),
    (_ft(vertical={"depth_bins": "deep"}), "statistics.items[0].vertical.depth_bins",
     "unknown depth bins"),
    (_ft(vertical={"variable": "thetao", "edges": [0, 5]}),
     "statistics.items[0].vertical.variable", "statistics.variables"),
    (_ft(vertical={"variable": "thetao"}, variables=["thetao"]),
     "statistics.items[0].vertical.edges", "missing"),
    (_ft(vertical={"variable": "thetao", "edges": [5]}, variables=["thetao"]),
     "statistics.items[0].vertical.edges", "strictly increasing"),
    (_ft(vertical={"variable": "thetao", "edges": [0, 5, 5]}, variables=["thetao"]),
     "statistics.items[0].vertical.edges", "strictly increasing"),
    (_ft(vertical={"variable": "thetao", "edges": [0, float("nan")]}, variables=["thetao"]),
     "statistics.items[0].vertical.edges", "strictly increasing"),
    (_ft(vertical={"variable": "u", "edges": [0, 1]}),
     "statistics.items[0].vertical.variable", "statistics.variables"),
    (_ft(by=["cell"]), "statistics.items[0].by", "valid: window, cohort, class, group"),
    (_ft(by=["class"]), "statistics.items[0].by", "statistics.classes"),
    (_ft(depth_bins="z"), "statistics.items[0].depth_bins", "unknown key"),
    (_ft(lines={"inline": []}), "statistics.items[0].lines", "unknown key"),
])
def test_face_transports_refusals(section, path, text, tmp_path):
    _refused(section, tmp_path, path, text)


def test_healpix_refusal_names_the_lon_lat_grids(tmp_path):
    msg = _refused(_ft(grid="hp"), tmp_path, "statistics.items[0].grid", "lon-lat grid")
    assert msg.endswith("valid: ll, ll2"), msg
    assert "no faces along coordinate lines" in msg


def test_first_of_set_is_in_the_options_only_when_given(tmp_path):
    assert "first_of_set" not in _parse(_crossings(), tmp_path).items[0].options
    assert _parse(_crossings(first_of_set=True), tmp_path).items[0].options["first_of_set"] is True
    assert _parse(_crossings(first_of_set=False), tmp_path).items[0] \
        .options["first_of_set"] is False
    # with or without per_particle and log
    for extra in ({"per_particle": True}, {"log": True}, {"per_particle": True, "log": True}):
        it = _parse(_crossings(first_of_set=True, **extra), tmp_path).items[0]
        assert it.options["first_of_set"] is True
    _refused(_crossings(first_of_set="yes"), tmp_path, "statistics.items[0].first_of_set",
             "got 'yes'")
    # the key belongs to crossings only
    horizon = _base([{"name": "h", "type": "horizon_crossings", "by": ["direction"],
                      "depth": 100.0, "first_of_set": True}])
    _refused(horizon, tmp_path, "statistics.items[0].first_of_set", "unknown key")


def test_first_of_set_enters_the_canonical_text_only_when_given(tmp_path):
    plain = _parse(_crossings(), tmp_path)
    given = _parse(_crossings(first_of_set=False), tmp_path)
    assert '"first_of_set"' not in plain.text
    assert '"first_of_set":false' in given.text
    assert plain.text != given.text


@pytest.mark.parametrize("section", [
    _ft(),
    _ft(faces=["north"], vertical={"variable": "thetao", "edges": [0, 1]},
        variables=["thetao"]),
    _crossings(first_of_set=True),
    _crossings(first_of_set=False),
])
def test_new_keys_make_format_2(section, tmp_path):
    assert store_format(_parse(section, tmp_path)) == 2


def test_crossings_without_the_key_keep_format_1(tmp_path):
    assert store_format(_parse(_crossings(), tmp_path)) == 1


def test_model_face_key_stays_unknown(tmp_path):
    _refused(_ft(faces_on="model"), tmp_path, "statistics.items[0].faces_on", "unknown key")


# ---------------------------------------------------------------------------
# run-level refusals: through the statistics set and through kelp info
# ---------------------------------------------------------------------------

def _run_msg(section, case, tmp_path, numerics):
    from tests import _stats_synth as synth
    with pytest.raises(ValueError) as exc:
        synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                        numerics=numerics)
    return str(exc.value)


def _info_msg(section, case, tmp_path, numerics):
    from kelp.core.config import AppConfig, DataConfig, MeshConfig, TimeConfig
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    data=DataConfig(), time=TimeConfig(n_steps=4),
                    statistics=_parse(section, tmp_path))
    with pytest.raises(ValueError) as exc:
        info_lines(cfg, case.ds)
    return str(exc.value)


@pytest.mark.parametrize("section, path, text, periodic", [
    (_ft(vertical={"depth_bins": "z"}), "statistics.items[0].vertical",
     "depth_bins needs a 3-D run (mode.Fdrift3D: true)", None),
    (_ft(faces=["east", "north", "down"], vertical={"depth_bins": "z"}),
     "statistics.items[0].faces", "down needs a 3-D run (mode.Fdrift3D: true)", None),
    (_ft(), "statistics.items[0]", "numerics.periodic_lon", "periodic_lon"),
    (_ft(), "statistics.items[0]", "numerics.periodic_lat", "periodic_lat"),
])
def test_run_level_refusals(section, path, text, periodic, tmp_path):
    from kelp.core.config import NumericsConfig
    from tests import _stats_synth as synth
    c2 = synth.case_2d()
    numerics = NumericsConfig(dt=1800.0, **({periodic: (0.0, 10.0)} if periodic else {}))
    run = _run_msg(section, c2, tmp_path, numerics)
    assert run.startswith(path) and text in run and "valid:" in run, run
    assert _info_msg(section, c2, tmp_path, numerics) == run


def test_scalar_axis_is_not_refused_in_a_two_d_run(tmp_path):
    from kelp.core.config import NumericsConfig
    from kelp.statistics.collection import _config_refusals
    from tests import _stats_synth as synth
    c2, c3 = synth.case_2d(), synth.case_3d()
    numerics = NumericsConfig(dt=1800.0)
    scalar = _parse(_ft(vertical={"variable": "thetao", "edges": [0, 1]},
                        variables=["thetao"]), tmp_path)
    _config_refusals(scalar, c2.mode, numerics, c2.ds, mesh_type="fesom2")
    _config_refusals(_parse(_ft(), tmp_path), c2.mode, numerics, c2.ds, mesh_type="fesom2")
    deep = _parse(_ft(faces=["east", "north", "down"], vertical={"depth_bins": "z"}), tmp_path)
    _config_refusals(deep, c3.mode, numerics, c3.ds, mesh_type="fesom2")
