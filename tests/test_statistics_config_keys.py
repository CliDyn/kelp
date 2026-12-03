"""The statistics keys that sample the flow and scalar fields: ``variables``,
``quantities``, ``beyond_max``, ``fields``, ``references``, the item types
``sums`` and ``field_events``, and ``log_properties`` on the event items; the
canonical text, the compatibility record and the store format they imply.

Synthetic configurations only: the parser resolves paths, it opens no file.
"""
import copy
import json
from types import SimpleNamespace

import pytest
import yaml

from kelp.statistics.config import added_read_vars, parse_statistics, store_format
from tests.test_statistics_config import SPEC_SECTION

#: The canonical text of the original section of tests/test_statistics_config.py
#: (its config directory written as <dir>): no key added to a section without
#: the sampled keys may change it.
FORMAT1_TEXT = (
    '{"age_bins":{"days1":{"every_days":1.0,"max_days":400.0},'
    '"days10":{"every_days":10.0,"max_days":400.0}},"cohorts":{"by":["release_time",'
    '"release_depth"],"release_depth":null,"release_label":null,'
    '"release_time":null},"depth_bins":{"layers6":[0.0,100.0,'
    '350.0,750.0,1250.0,2000.0,6000.0]},"grids":{"hp128":{"box":[-85.0,'
    '1.0,-70.0,-30.0],"file":null,"kind":"healpix","lat":null,'
    '"lon":null,"nside":128},"ll25":{"box":null,"file":null,'
    '"kind":"lonlat","lat":[-70.0,-30.0,0.025],"lon":[-85.0,'
    '1.0,0.025],"nside":null}},"headroom":{"particles":20000000,'
    '"steps":9000},"items":[{"age_bins":null,"by":["cell","depth",'
    '"window","cohort"],"depth_bins":"layers6","grid":"hp128",'
    '"labels":null,"name":"presence","options":{"every_steps":1,'
    '"every_steps_origin":null,"min_follow_up_days":null,"status":"alive",'
    '"weighted":false},"type":"counts","window":"monthly"},{"age_bins":"days1",'
    '"by":["label","cohort","age"],"depth_bins":null,"grid":null,'
    '"labels":"strips","name":"strip_counts","options":{"every_steps":1,'
    '"every_steps_origin":null,"min_follow_up_days":10.0,"status":"alive",'
    '"weighted":false},"type":"counts","window":null},{"age_bins":null,'
    '"by":["cell","depth"],"depth_bins":"layers6","grid":"hp128",'
    '"labels":null,"name":"lost","options":{"weighted":false},'
    '"type":"failures","window":null},{"age_bins":null,"by":["line",'
    '"line_segment","direction","depth","window"],"depth_bins":"layers6",'
    '"grid":null,"labels":null,"name":"sections","options":{"lines":{"file":"<dir>/sections.g'
    'eojson"},"log":false,"max_piece_km":5.0,"per_particle":true,'
    '"weighted":false},"type":"crossings","window":"daily"},'
    '{"age_bins":null,"by":["label","direction","window"],"depth_bins":null,'
    '"grid":null,"labels":null,"name":"h1000","options":{"area":{"labels":"sectors",'
    '"layer":null},"depth":1000.0,"weighted":false},"type":"horizon_crossings",'
    '"window":"monthly"}],"job":0,"labels":{"sectors":{"boxes":[["drake",'
    '[-70.0,-30.0,-70.0,-52.0]],["malvinas",[-70.0,-30.0,-52.0,'
    '-30.0]]],"file":null,"grid":"ll25","polygons":null,"var":null},'
    '"strips":{"boxes":null,"file":"<dir>/strips.nc","grid":"ll25",'
    '"polygons":null,"var":"label"}},"max_memory_gb":8.0,"output_path":"<dir>/run_stats.zarr"'
    ',"trajectories":"all","weights":null,"windows":{"daily":{"every":"1D",'
    '"every_days":null,"origin":null},"monthly":{"every":"1M",'
    '"every_days":null,"origin":null}}}'
)


GRIDS = {"ll": {"lonlat": {"lon": [0.0, 10.0, 0.5], "lat": [0.0, 10.0, 0.5]}},
         "hp": {"healpix": 8}}
FIELDS = {"ssh": {"grid": "ll", "file": "ssh_mean.nc", "var": "zos"},
          "hp_field": {"grid": "hp", "file": "ssh_hp.nc", "var": "zos"}}
REFERENCES = {"mean": {"grid": "hp", "file": "mean_uv.nc", "u": "uo", "v": "vo"}}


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


def _base(**top):
    """A small valid section of the original keys; ``top`` adds or replaces keys."""
    raw = {
        "grids": copy.deepcopy(GRIDS),
        "labels": {"halves": {"grid": "ll", "boxes": {"west": [0, 5, 0, 10],
                                                      "east": [5, 10, 0, 10]}}},
        "depth_bins": {"layers": [0, 100, 500]},
        "windows": {"daily": {"every": "1D"}},
        "age_bins": {"days": {"every_days": 1, "max_days": 10}},
        "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}],
    }
    raw.update(copy.deepcopy(top))
    return raw


def _item(raw_item, **top):
    return _base(items=[raw_item], **top)


def _fe(**kw):
    """One field_events item on the lon-lat field ``ssh`` with one hold; a
    keyword set to None removes that key of the item."""
    item = {"name": "fronts", "type": "field_events", "field": "ssh",
            "holds": [{"offset": 0.1, "days": 7}]}
    for key, value in kw.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    return _item(item, variables=["thetao", "so"], fields=FIELDS)


def _sums(*, variables=None, quantities_rules=None, references=None, **kw):
    """One sums item by cell of the grid ``ll``; ``kw`` are its keys (None
    removes the key)."""
    item = {"name": "eke", "type": "sums", "grid": "ll", "by": ["cell"]}
    for key, value in kw.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    top = {}
    if variables is not None:
        top["variables"] = variables
    if quantities_rules is not None:
        top["quantities"] = quantities_rules
    if references is not None:
        top["references"] = references
    return _item(item, **top)


def _crossings(**kw):
    item = {"name": "x", "type": "crossings", "by": ["line"], "log": True,
            "lines": {"inline": [{"name": "m", "coords": [[1.0, 1.0], [1.0, 9.0]]}]}}
    item.update(kw)
    return item


def _horizon(**kw):
    item = {"name": "h", "type": "horizon_crossings", "by": ["direction"], "depth": 100.0}
    item.update(kw)
    return item


def _with(change):
    """A section of the original keys plus the one sampled key ``change``."""
    if change == "variables":
        return _base(variables=["thetao"])
    if change == "beyond_max":
        return _base(beyond_max="count")
    if change == "fields":
        return _base(fields=FIELDS)
    if change == "sums_item":
        return _sums(quantities=["u"])
    if change == "log_properties_empty":
        return _item(_crossings(log_properties=[]))
    if change == "horizon_log":
        return _item(_horizon(log=True))
    raise AssertionError(change)


def test_format1_text_and_format_unchanged(tmp_path):
    cfg = _parse(yaml.safe_load(SPEC_SECTION)["statistics"], tmp_path)
    text = cfg.text.replace(json.dumps(str(tmp_path.resolve()))[1:-1], "<dir>")
    assert text == FORMAT1_TEXT
    assert store_format(cfg) == 1
    for key in ("variables", "quantities", "beyond_max", "fields", "references"):
        assert f'"{key}"' not in cfg.text
    assert all("log_properties" not in it.options for it in cfg.items)
    assert "log" not in cfg.items[4].options            # horizon_crossings without the key


@pytest.mark.parametrize("change", ["variables", "beyond_max", "fields", "sums_item",
                                    "log_properties_empty", "horizon_log"])
def test_a_new_key_makes_format_2(change, tmp_path):
    # log_properties: [] counts too: the key is set
    assert store_format(_parse(_with(change), tmp_path)) == 2


def test_holds_defaults_and_refusals(tmp_path):
    it = _parse(_fe(holds=[{"offset": 0.10, "days": 7}]), tmp_path).items[0]
    assert it.options["holds"] == ({"offset": 0.10, "days": 7.0, "hold": "side",
                                    "candidate": "first", "log": True},)
    assert it.options["levels"] == (0.0,) and it.options["pending_capacity"] == 1.0
    assert it.by == () and it.options["stream"] is False
    assert it.options["log"] is False and it.options["log_properties"] == ()
    _refused(_fe(holds=None, stream=None), tmp_path, "statistics.items[0]",
             "at least one of holds, stream")
    _refused(_fe(holds=[{"offset": 0.0, "days": 7, "hold": "offset"}]), tmp_path,
             "statistics.items[0].holds[0]", "hold: offset needs offset > 0")
    _refused(_fe(holds=[{"offset": 0.1, "days": 7, "candidate": "any"}]), tmp_path,
             "statistics.items[0].holds[0]", "candidate: any needs hold: offset")
    _refused(_fe(holds=[{"offset": 0.1, "days": 7}, {"offset": 0.1, "days": 7, "log": False}]),
             tmp_path, "statistics.items[0].holds[1]", "equal to holds[0]")
    _refused(_fe(holds=[{"offset": 0.1, "days": 7}]
                 + [{"offset": 0.1 + k, "days": 1} for k in range(16)]),
             tmp_path, "statistics.items[0].holds", "at most 16")
    _refused(_fe(levels=[0.1, 0.1]), tmp_path, "statistics.items[0].levels",
             "strictly increasing")
    _refused(_fe(levels=list(range(1025))), tmp_path, "statistics.items[0].levels",
             "at most 1024")
    _refused(_fe(log_properties=["thetao"], log=False), tmp_path,
             "statistics.items[0].log_properties", "needs log: true or stream")
    _refused(_fe(stream={"sample": 0.02}), tmp_path, "statistics.items[0].stream.seed",
             "sample below 1 needs seed")
    _refused(_fe(field="hp_field"), tmp_path, "statistics.items[0].field", "lon-lat grid")


def test_stream_forms(tmp_path):
    it = _parse(_fe(holds=[{"offset": 0.1, "days": 7}, {"offset": 0.05, "days": 7}],
                    stream=True), tmp_path).items[0]
    assert it.options["stream"] == {"offsets": (0.05, 0.1), "sample": 1.0, "seed": None}
    it = _parse(_fe(holds=None, stream={"offsets": [0.2], "sample": 0.5, "seed": 7}),
                tmp_path).items[0]
    assert it.options["stream"] == {"offsets": (0.2,), "sample": 0.5, "seed": 7}
    assert it.options["holds"] == ()
    it = _parse(_fe(holds=None, stream=True), tmp_path).items[0]
    assert it.options["stream"] == {"offsets": (), "sample": 1.0, "seed": None}
    _refused(_fe(stream={"seed": 7}), tmp_path, "statistics.items[0].stream.seed",
             "sample below 1")
    _refused(_fe(stream={"sample": 1.5, "seed": 1}), tmp_path,
             "statistics.items[0].stream.sample", "0 < sample <= 1")
    _refused(_fe(stream={"offsets": [0.2, 0.1]}), tmp_path,
             "statistics.items[0].stream.offsets", "strictly increasing")


def test_sums_refusals(tmp_path):
    _refused(_sums(quantities=["thetao"], variables=["thetao"]), tmp_path,
             "statistics.quantities.thetao", "quantum and max")
    _refused(_sums(quantities=["thetao"]), tmp_path, "statistics.items[0].quantities",
             "statistics.variables")
    _refused(_sums(quantities=["u_eddy"]), tmp_path, "statistics.items[0].reference",
             "u_eddy needs reference")
    _refused(_sums(quantities=["u"], products=[["u", "v"]]), tmp_path,
             "statistics.items[0].products[0]", "not in quantities")
    _refused(_sums(quantities=["u"] * 17), tmp_path, "statistics.items[0].quantities",
             "1 to 16")
    _refused(_sums(quantities=["u"], status="alive_and_beached"), tmp_path,
             "statistics.items[0]", "status")          # status is always alive: no key


def test_sums_options(tmp_path):
    it = _parse(_sums(quantities=["u", "v", "u_eddy", "v_eddy", "thetao", "age"],
                      products=[["u_eddy", "u_eddy"], ["u_eddy", "v_eddy"]], reference="mean",
                      every_steps=6, variables=["thetao"],
                      quantities_rules={"thetao": {"quantum": 0.01, "max": 50}},
                      references=REFERENCES), tmp_path).items[0]
    assert it.options == {"every_steps": 6, "every_steps_origin": None,
                          "min_follow_up_days": None,
                          "quantities": ("u", "v", "u_eddy", "v_eddy", "thetao", "age"),
                          "products": (("u_eddy", "u_eddy"), ("u_eddy", "v_eddy")),
                          "reference": "mean", "weighted": False}


def test_compat_dict_drops_pending_capacity(tmp_path):
    a, b = _parse(_fe(pending_capacity=1.0), tmp_path), _parse(_fe(pending_capacity=2.5), tmp_path)
    assert a.text != b.text and a.compat_dict() == b.compat_dict()
    assert '"pending_capacity":2.5' in b.text


def _app(stats, *, sample_vars=(), dry_mask_var=None, beaching=True):
    from kelp.core.config import AppConfig, BeachingConfig, ModeConfig, NumericsConfig
    beach = BeachingConfig(enabled=beaching, criteria=["depth"], dry_mask_var=dry_mask_var)
    return AppConfig(mode=ModeConfig(Fdrift2D=True, sample_vars=list(sample_vars)),
                     numerics=NumericsConfig(dt=3600.0, beaching=beach), statistics=stats)


def test_added_read_vars(tmp_path):
    # the run reads mode.sample_vars and the beaching dry mask already
    stats = _parse(_base(variables=["thetao", "so", "wet"]), tmp_path)
    cfg = _app(stats, sample_vars=["so"], dry_mask_var="wet")
    assert added_read_vars(cfg) == ["thetao"]
    assert added_read_vars(_app(None, sample_vars=["so"], dry_mask_var="wet")) == []
    assert added_read_vars(_app(_parse(_base(), tmp_path), sample_vars=["so"])) == []
    # a dry mask of a run without beaching is not read
    off = _app(stats, sample_vars=["so"], dry_mask_var="wet", beaching=False)
    assert added_read_vars(off) == ["thetao", "wet"]


def test_variable_names(tmp_path):
    _refused(_base(variables=["a__b"]), tmp_path, "statistics.variables[0]", "valid:")
    _refused(_base(variables=["2t"]), tmp_path, "statistics.variables[0]", "letter")
    _refused(_base(variables=["so", "so"]), tmp_path, "statistics.variables[1]", "listed twice")
    _refused(_base(variables=["thetao", "w"]), tmp_path, "statistics.variables[1]",
             "quantity")
    assert _parse(_base(variables=["sea_water_T", "so"]), tmp_path).variables == (
        "sea_water_T", "so")


@pytest.mark.parametrize("raw, path", [
    (_base(groups={"file": "fates.nc", "var": "group"}), "statistics.groups"),
    (_item({"name": "r", "type": "regions", "by": []}), "statistics.items[0].type"),
    (_item({"name": "a", "type": "age_moments", "by": []}), "statistics.items[0].type"),
    (_item({"name": "n", "type": "sums", "grid": "ll", "by": ["cell", "group"],
            "quantities": ["u"]}), "statistics.items[0].by"),
], ids=["groups", "regions", "age_moments", "by_group"])
def test_still_not_available(raw, path, tmp_path):
    _refused(raw, tmp_path, path, "not available in this version")


def test_new_key_rules(tmp_path):
    # quantities of u, v, w, z: quantum, max or both; the other keeps its default
    st = _parse(_base(quantities={"u": {"quantum": 0.002}, "w": {"max": 0.02},
                                  "z": {"quantum": 1, "max": 6000}}), tmp_path)
    assert (st.quantities["u"].quantum, st.quantities["u"].max) == (0.002, None)
    assert (st.quantities["w"].quantum, st.quantities["w"].max) == (None, 0.02)
    assert (st.quantities["z"].quantum, st.quantities["z"].max) == (1.0, 6000.0)
    assert list(json.loads(st.text)["quantities"]) == ["u", "w", "z"]
    _refused(_base(quantities={"u": {}}), tmp_path, "statistics.quantities.u", "neither")
    _refused(_base(quantities={"u": {"quantum": 0}}), tmp_path,
             "statistics.quantities.u.quantum", "> 0")
    # a variable: both keys when a sums item sums it; one is enough otherwise
    _refused(_sums(quantities=["thetao"], variables=["thetao"],
                   quantities_rules={"thetao": {"quantum": 0.01}}), tmp_path,
             "statistics.quantities.thetao", "quantum and max")
    assert _parse(_base(variables=["thetao"], quantities={"thetao": {"quantum": 0.01}}),
                  tmp_path).quantities["thetao"].max is None
    _refused(_base(quantities={"thetao": {"quantum": 0.01, "max": 50}}), tmp_path,
             "statistics.quantities.thetao", "unknown quantity")
    # u_eddy, v_eddy: max only
    _refused(_base(quantities={"u_eddy": {"quantum": 0.002}}), tmp_path,
             "statistics.quantities.u_eddy.quantum", "locked to the quantum of u")
    _refused(_base(quantities={"v_eddy": {"quantum": 0.002, "max": 3}}), tmp_path,
             "statistics.quantities.v_eddy.quantum", "locked to the quantum of v")
    assert _parse(_base(quantities={"u_eddy": {"max": 3}}),
                  tmp_path).quantities["u_eddy"].max == 3.0
    # age: no entry
    _refused(_base(quantities={"age": {"max": 100}}), tmp_path, "statistics.quantities.age",
             "age is exact")
    # sums: grid with labels, cell with label, a pair twice, a reference without eddies
    _refused(_sums(quantities=["u"], labels="halves"), tmp_path, "statistics.items[0]",
             "grid or labels")
    _refused(_sums(quantities=["u"], by=["cell", "label"], labels="halves", grid=None),
             tmp_path, "statistics.items[0].by", "cell and label")
    _refused(_sums(quantities=["u", "v"], products=[["u", "v"], ["v", "u"]]), tmp_path,
             "statistics.items[0].products[1]", "listed twice")
    _refused(_sums(quantities=["u"], reference="mean", references=REFERENCES), tmp_path,
             "statistics.items[0].reference", "u_eddy")
    _refused(_sums(quantities=["u"], beyond="x"), tmp_path, "statistics.items[0].beyond",
             "unknown key")
    # field_events: label and labels go together; without holds no bins, rows or weights
    _refused(_fe(by=["label"]), tmp_path, "statistics.items[0].labels", "by: label needs labels")
    _refused(_fe(labels="halves"), tmp_path, "statistics.items[0].labels", "'label' is not in by")
    for key, value in (("by", ["level"]), ("log", True), ("weighted", True)):
        _refused(_fe(holds=None, stream=True, **{key: value}), tmp_path,
                 f"statistics.items[0].{key}", "needs holds")
    # log_properties: names of u, v, w and variables; crossings and horizons need log
    _refused(_item(_crossings(log_properties=["z"]), variables=["thetao"]), tmp_path,
             "statistics.items[0].log_properties", "unknown property 'z'")
    _refused(_item(_crossings(log=False, log_properties=["u"])), tmp_path,
             "statistics.items[0].log_properties", "needs log: true")
    _refused(_item(_horizon(log_properties=["u"])), tmp_path,
             "statistics.items[0].log_properties", "needs log: true")
    _refused(_item(_crossings(log_properties=["u", "u"])), tmp_path,
             "statistics.items[0].log_properties", "listed twice")
    it = _parse(_item(_horizon(log=True, log_properties=["w", "so"]), variables=["so"]),
                tmp_path).items[0]
    assert it.options["log"] is True and it.options["log_properties"] == ("w", "so")
    # beyond_max
    assert _parse(_base(beyond_max="refuse"), tmp_path).beyond_max == "refuse"
    _refused(_base(beyond_max="drop"), tmp_path, "statistics.beyond_max", "refuse, count")
    # fields and references
    st = _parse(_base(fields=FIELDS, references=dict(
        REFERENCES, deep={"grid": "ll", "depth_bins": "layers", "file": "m.nc",
                          "u": "uo", "v": "vo"})), tmp_path)
    assert (st.fields["ssh"].grid, st.fields["ssh"].var) == ("ll", "zos")
    assert st.fields["ssh"].file == str((tmp_path / "ssh_mean.nc").resolve())
    assert st.references["mean"].depth_bins is None
    assert st.references["deep"].depth_bins == "layers"
    _refused(_base(fields={"f": {"grid": "nope", "file": "f.nc", "var": "x"}}), tmp_path,
             "statistics.fields.f.grid", "unknown grid")
    _refused(_base(references={"r": {"grid": "ll", "file": "r.nc", "u": "uo"}}), tmp_path,
             "statistics.references.r.v", "missing")
    _refused(_base(references={"r": {"grid": "ll", "depth_bins": "nope", "file": "r.nc",
                                     "u": "uo", "v": "vo"}}), tmp_path,
             "statistics.references.r.depth_bins", "unknown depth bins")


# ---------------------------------------------------------------------------
# Refusals that need the run: the mode, the numerics, the mesh
# ---------------------------------------------------------------------------

def _run_refused(section, case, tmp_path, path, text, *, numerics=None, mesh=None):
    from kelp.core.config import NumericsConfig
    from tests import _stats_synth as synth
    if mesh is not None:
        case = copy.copy(case)
        case.mesh = mesh
    with pytest.raises(ValueError) as exc:
        synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                        numerics=numerics or NumericsConfig(dt=1800.0))
    msg = str(exc.value)
    assert msg.startswith(path), msg
    assert text in msg, msg
    assert "valid:" in msg, msg
    return msg


def _sigma_mesh(mesh):
    out = copy.copy(mesh)
    out.vertical_coord = "sigma"
    return out


def test_run_level_refusals(tmp_path):
    from kelp.core.config import NumericsConfig
    from tests import _stats_synth as synth
    c2, c3 = synth.case_2d(), synth.case_3d()
    for q in ("w", "z"):
        _run_refused(_sums(quantities=["u", q]), c2, tmp_path,
                     "statistics.items[0].quantities", f"{q} needs a 3-D run")
    _run_refused(_item(_crossings(log_properties=["w"])), c2, tmp_path,
                 "statistics.items[0].log_properties", "w needs a 3-D run")
    _run_refused(_sums(quantities=["u"], by=["cell", "depth"], depth_bins="layers"), c2,
                 tmp_path, "statistics.items[0].by", "depth needs a 3-D run")
    sigma = _sigma_mesh(c3.mesh)
    _run_refused(_sums(quantities=["w"]), c3, tmp_path, "statistics.items[0].quantities",
                 "sigma mesh", mesh=sigma)
    _run_refused(_item(_horizon(log=True, log_properties=["u", "w"])), c3, tmp_path,
                 "statistics.items[0].log_properties", "sigma mesh", mesh=sigma)
    _run_refused(_fe(log=True, log_properties=["w"]), c3, tmp_path,
                 "statistics.items[0].log_properties", "sigma mesh", mesh=sigma)
    _run_refused(_fe(), c2, tmp_path, "statistics.items[0]", "periodic_lon",
                 numerics=NumericsConfig(dt=1800.0, periodic_lon=(0.0, 10.0)))
    _run_refused(_fe(), c2, tmp_path, "statistics.items[0]", "periodic_lat",
                 numerics=NumericsConfig(dt=1800.0, periodic_lat=(0.0, 10.0)))
    _run_refused(_base(references=REFERENCES), c3, tmp_path,
                 "statistics.references.mean.depth_bins", "3-D run")
    deep = {"mean": dict(REFERENCES["mean"], depth_bins="layers")}
    _run_refused(_base(references=deep), c2, tmp_path,
                 "statistics.references.mean.depth_bins", "this run is 2-D")


def test_kelp_info_refuses_w_on_a_sigma_mesh(tmp_path):
    from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
    from kelp.statistics.config import info_lines
    from tests import _stats_synth as synth
    c3 = synth.case_3d()
    section = _sums(quantities=["u", "w"])
    del section["windows"]                   # the case's time axis has no calendar epoch
    run_msg = _run_refused(section, c3, tmp_path, "statistics.items[0].quantities",
                           "sigma mesh", mesh=_sigma_mesh(c3.mesh))
    cfg = AppConfig(mode=c3.mode, numerics=NumericsConfig(dt=1800.0),
                    mesh=MeshConfig(type="fesomc"), data=DataConfig(),
                    time=TimeConfig(n_steps=4), statistics=_parse(section, tmp_path))
    with pytest.raises(ValueError) as exc:
        info_lines(cfg, c3.ds)
    assert str(exc.value) == run_msg
    # the same configuration on a z-level reader passes this check
    from kelp.statistics.collection import _config_refusals
    _config_refusals(cfg.statistics, cfg.mode, cfg.numerics, c3.ds, mesh_type="fesom2")
    _config_refusals(cfg.statistics, cfg.mode, cfg.numerics, c3.ds)      # no mesh: skipped
    _config_refusals(cfg.statistics, cfg.mode, cfg.numerics, c3.ds,
                     mesh=SimpleNamespace(vertical_coord="zlevel"))
