"""The configuration of the in-run statistics additions: ``log_instants`` and
``change_sums`` of a ``field_events`` item, ``hold: home``, the section
``statistics.derived``, the bounds ``change_<p>`` and ``delta_<name>`` of
``statistics.quantities``, ``delta_<name>`` quantities of a ``sums`` item and
the item type ``field_excursions``: their canonical text, their refusals (in
the parser and in the run-level refusals), the quantities they resolve and the
build-time guard that refuses a key whose item code is not part of the build.

Synthetic configurations only: the parser resolves paths, it opens no file.
"""
import copy
import json
from types import SimpleNamespace

import pytest

from kelp.statistics import collection
from kelp.statistics.base import Accumulator, _quantum_advice
from kelp.statistics.config import parse_statistics, store_format
from kelp.statistics.quantities import quantum_parent, resolve_quantities

#: The guard with every key it was written for, so that the tests of the
#: refusal order do not depend on which keys the build already runs.
ALL_UNBUILT = {
    "change_sums": "change_sums",
    "delta": "delta_<name> quantities",
    "derived": "statistics.derived",
    "field_excursions": "the item type field_excursions",
    "hold_home": "hold: home",
    "log_instants": "log_instants",
}

#: The canonical text of :func:`_section` without any of the added keys (its
#: config directory written as <dir>): a section that sets none of them keeps
#: the text it always had.
BASE_TEXT = (
    '{"age_bins":{},"cohorts":null,"depth_bins":{},"fields":{"ssh":{"file":"<dir>/ssh_mean.nc",'
    '"grid":"ll","var":"zos"}},"grids":{"ll":{"box":null,"file":null,"kind":"lonlat","lat":'
    '[0.0,10.0,0.5],"lon":[0.0,10.0,0.5],"nside":null}},"headroom":null,"items":[{"age_bins":'
    'null,"by":["hold","level","direction"],"depth_bins":null,"grid":null,"labels":null,"name":'
    '"fronts","options":{"field":"ssh","holds":[{"candidate":"first","days":7.0,"hold":"side",'
    '"log":true,"offset":0.1},{"candidate":"first","days":3.0,"hold":"offset","log":true,'
    '"offset":0.2}],"label_per_entry":false,"levels":[0.0,0.5],"log":true,"log_properties":'
    '["thetao","so"],"pending_capacity":1.0,"stream":false,"weighted":false},"type":'
    '"field_events","window":null},{"age_bins":null,"by":["cell"],"depth_bins":null,"grid":'
    '"ll","labels":null,"name":"drift","options":{"every_steps":1,"every_steps_origin":null,'
    '"min_follow_up_days":null,"products":[["thetao","so"]],"quantities":["thetao","so"],'
    '"reference":null,"weighted":false},"type":"sums","window":null}],"job":0,"labels":{},'
    '"max_memory_gb":8.0,"output_path":null,"quantities":{"so":{"max":45.0,"quantum":0.001},'
    '"thetao":{"max":40.0,"quantum":0.001}},"trajectories":"all","variables":["thetao","so"],'
    '"weights":null,"windows":{}}'
)

DERIVED = {"sigma2": {"formula": "sigma2_teos10", "theta": "thetao", "salinity": "so"}}


def _fe(**kw):
    """The ``field_events`` item of :func:`_section`; a keyword set to None
    removes that key."""
    item = {"name": "fronts", "type": "field_events", "field": "ssh", "levels": [0.0, 0.5],
            "holds": [{"offset": 0.1, "days": 7}, {"offset": 0.2, "days": 3, "hold": "offset"}],
            "by": ["hold", "level", "direction"], "log": True, "log_properties": ["thetao", "so"]}
    for key, value in kw.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    return item


def _sums(**kw):
    """The ``sums`` item of :func:`_section`; a keyword set to None removes that key."""
    item = {"name": "drift", "type": "sums", "grid": "ll", "by": ["cell"],
            "quantities": ["thetao", "so"], "products": [["thetao", "so"]]}
    for key, value in kw.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    return item


def _fx(**kw):
    """One ``field_excursions`` item on the field ``ssh``; a keyword set to
    None removes that key."""
    item = {"name": "exc", "type": "field_excursions", "field": "ssh",
            "offsets": [0.1, 0.2, 0.4], "duration_edges_days": [0, 1, 2, 4, 8]}
    for key, value in kw.items():
        if value is None:
            item.pop(key, None)
        else:
            item[key] = value
    return item


def _section(items=None, **top):
    """A section with a lon-lat field, two scalars with quantum and max, and
    by default the items ``fronts`` (field_events) and ``drift`` (sums);
    ``top`` adds or replaces section keys (None removes one)."""
    raw = {
        "grids": {"ll": {"lonlat": {"lon": [0.0, 10.0, 0.5], "lat": [0.0, 10.0, 0.5]}}},
        "fields": {"ssh": {"grid": "ll", "file": "ssh_mean.nc", "var": "zos"}},
        "variables": ["thetao", "so"],
        "quantities": {"thetao": {"quantum": 0.001, "max": 40.0},
                       "so": {"quantum": 0.001, "max": 45.0}},
        "items": [_fe(), _sums()] if items is None else items,
    }
    for key, value in copy.deepcopy(top).items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def _parse(raw, tmp_path):
    return parse_statistics(copy.deepcopy(raw), tmp_path)


def _text(stats, tmp_path):
    return stats.text.replace(json.dumps(str(tmp_path.resolve()))[1:-1], "<dir>")


def _refused(raw, tmp_path, path, text):
    """Parse ``raw``: a ValueError that starts with ``path: text`` and names
    the valid choices."""
    with pytest.raises(ValueError) as exc:
        parse_statistics(copy.deepcopy(raw), tmp_path)
    msg = str(exc.value)
    assert msg.startswith(f"{path}: {text}"), msg
    assert "valid:" in msg, msg
    return msg


def _refusals(stats, *, three_d=True, periodic_lon=None, periodic_lat=None):
    """The run-level refusals of ``stats`` (no input is read)."""
    collection._config_refusals(
        stats, SimpleNamespace(Fdrift3D=three_d),
        SimpleNamespace(periodic_lon=periodic_lon, periodic_lat=periodic_lat), None)


def _run_refused(stats, path, text, **kw):
    with pytest.raises(ValueError) as exc:
        _refusals(stats, **kw)
    msg = str(exc.value)
    assert msg.startswith(f"{path}: {text}"), msg
    assert "valid:" in msg, msg
    return msg


# ---------------------------------------------------------------------------
# Canonical text
# ---------------------------------------------------------------------------

def test_new_keys_enter_the_text_only_when_set(tmp_path):
    base = _parse(_section(), tmp_path)
    assert _text(base, tmp_path) == BASE_TEXT
    assert base.derived == {}
    # false is the default: the text stays that of the section without the key
    for key in ("log_instants", "change_sums"):
        off = _parse(_section(items=[_fe(**{key: False}), _sums()]), tmp_path)
        assert _text(off, tmp_path) == BASE_TEXT, key

    def options_of(raw):
        stats = _parse(raw, tmp_path)
        canon = json.loads(stats.text)
        return stats, canon, canon["items"][0]["options"]

    stats, canon, opts = options_of(_section(items=[_fe(log_instants=True), _sums()]))
    assert opts["log_instants"] is True
    del opts["log_instants"]
    assert json.loads(BASE_TEXT.replace("<dir>", str(tmp_path.resolve()))) == canon

    stats, canon, opts = options_of(_section(items=[_fe(change_sums=True), _sums()]))
    assert opts["change_sums"] == {"by": ["hold", "level", "direction"], "products": None}
    assert "change_sums" in stats.compat_dict()["items"][0]["options"]

    holds = [{"offset": 0.1, "days": 7}, {"offset": 0.1, "days": 7, "hold": "home"}]
    stats, canon, opts = options_of(_section(items=[_fe(holds=holds), _sums()]))
    assert [h["hold"] for h in opts["holds"]] == ["side", "home"]

    stats = _parse(_section(derived=DERIVED), tmp_path)
    canon = json.loads(stats.text)
    assert canon["derived"] == {"sigma2": {"formula": "sigma2_teos10", "salinity": "so",
                                           "theta": "thetao"}}
    assert stats.compat_dict()["derived"] == canon["derived"]
    assert "derived" not in json.loads(base.text) and "derived" not in base.compat_dict()

    # derived and field_excursions make the store format 2
    counts = {"name": "n", "type": "counts", "by": ["cell"], "grid": "ll"}
    plain = _parse(_section(items=[counts], variables=None, quantities=None,
                            fields=None), tmp_path)
    assert store_format(plain) == 1
    assert store_format(_parse(_section(items=[counts], quantities=None, fields=None,
                                        derived=DERIVED), tmp_path)) == 2
    assert store_format(_parse(_section(items=[_fx()], variables=None, quantities=None),
                               tmp_path)) == 2


# ---------------------------------------------------------------------------
# change_sums
# ---------------------------------------------------------------------------

def test_change_sums_normalised_by_and_products(tmp_path):
    def cs(value, **kw):
        stats = _parse(_section(items=[_fe(change_sums=value, **kw)]), tmp_path)
        return stats.items[0].options

    opts = cs(True)
    assert opts["change_sums"] == {"by": ("hold", "level", "direction"), "products": None}
    assert cs({})["change_sums"] == {"by": ("hold", "level", "direction"), "products": None}
    # by in the order of the item's by
    assert cs({"by": ["level", "hold"]})["change_sums"] == {"by": ("hold", "level"),
                                                          "products": None}
    assert cs({"by": []})["change_sums"]["by"] == ()
    assert cs({"products": [["thetao", "so"], ["z", "z"], ["so", "so"]]})["change_sums"] == {
        "by": ("hold", "level", "direction"),
        "products": (("thetao", "so"), ("z", "z"), ("so", "so"))}
    assert cs({"products": []})["change_sums"]["products"] == ()
    # log_properties with change_sums alone (no log, no stream)
    opts = cs(True, log=None)
    assert opts["log"] is False and opts["log_properties"] == ("thetao", "so")
    # u, v, w are quantities of their own
    assert cs(True, log_properties=["u", "thetao"])["log_properties"] == ("u", "thetao")

    p = "statistics.items[0]"
    _refused(_section(items=[_fe(change_sums={"by": ["window"]})]), tmp_path,
             f"{p}.change_sums.by", "change_sums.by key window is not in the item's by")
    _refused(_section(items=[_fe(change_sums={"by": ["hold", "hold"]})]), tmp_path,
             f"{p}.change_sums.by", "a key is listed twice")
    _refused(_section(items=[_fe(change_sums={"products": [["thetao", "w"]]})]), tmp_path,
             f"{p}.change_sums.products[0]", "'w' is not a property")
    _refused(_section(items=[_fe(change_sums={"products": [["thetao", "so"], ["so", "thetao"]]})]),
             tmp_path, f"{p}.change_sums.products[1]", "the pair")
    _refused(_section(items=[_fe(change_sums={"products": [["so"]]})]), tmp_path,
             f"{p}.change_sums.products[0]", "got")
    _refused(_section(items=[_fe(change_sums={"bogus": 1})]), tmp_path,
             f"{p}.change_sums.bogus", "unknown key")
    _refused(_section(items=[_fe(change_sums="yes")]), tmp_path, f"{p}.change_sums", "got")
    stream_only = _fe(holds=None, by=None, log=None, log_properties=None, stream=True,
                      change_sums=True)
    _refused(_section(items=[stream_only]), tmp_path, f"{p}.change_sums",
             "change_sums needs holds")
    no_bound = _section(items=[_fe(change_sums=True)],
                        quantities={"thetao": {"quantum": 0.001, "max": 40.0},
                                    "so": {"quantum": 0.001}})
    _refused(no_bound, tmp_path, f"{p}.change_sums",
             "change_sums property so is not a quantity with quantum and max")


# ---------------------------------------------------------------------------
# hold: home and log_instants
# ---------------------------------------------------------------------------

def test_hold_home_parsed_and_candidate_any_refused(tmp_path):
    holds = [{"offset": 0.1, "days": 7, "hold": "home"},
             {"offset": 0.1, "days": 7, "hold": "side"},
             {"offset": 0.0, "days": 0, "hold": "home", "log": False}]
    stats = _parse(_section(items=[_fe(holds=holds)]), tmp_path)
    got = stats.items[0].options["holds"]
    assert [(h["hold"], h["candidate"], h["log"]) for h in got] == [
        ("home", "first", True), ("side", "first", True), ("home", "first", False)]
    p = "statistics.items[0].holds[0]"
    _refused(_section(items=[_fe(holds=[{"offset": 0.1, "days": 7, "hold": "home",
                                         "candidate": "any"}])]), tmp_path,
             p, "hold home does not take candidate: any")
    _refused(_section(items=[_fe(holds=[holds[0], holds[0]])]), tmp_path,
             "statistics.items[0].holds[1]", "the hold is equal to holds[0]")


def test_log_instants_needs_a_logged_hold(tmp_path):
    p = "statistics.items[0].log_instants"
    msg = "log_instants needs log: true and a logged hold"
    _refused(_section(items=[_fe(log_instants=True, log=False, log_properties=None)]),
             tmp_path, p, msg)
    unlogged = [{"offset": 0.1, "days": 7, "log": False}]
    _refused(_section(items=[_fe(log_instants=True, holds=unlogged)]), tmp_path, p, msg)
    _refused(_section(items=[_fe(log_instants="yes")]), tmp_path, p, "got")
    one_logged = [{"offset": 0.1, "days": 7, "log": False}, {"offset": 0.2, "days": 7}]
    stats = _parse(_section(items=[_fe(log_instants=True, holds=one_logged)]), tmp_path)
    assert stats.items[0].options["log_instants"] is True


# ---------------------------------------------------------------------------
# statistics.derived
# ---------------------------------------------------------------------------

def test_derived_parsed_and_refusals(tmp_path):
    q = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0},
         "sigma2": {"quantum": 1e-5, "max": 50.0}}
    fe = _fe(log_properties=["thetao", "sigma2"])
    sums = _sums(quantities=["sigma2", "thetao"], products=[["sigma2", "sigma2"]])
    stats = _parse(_section(items=[fe, sums], derived=DERIVED, quantities=q), tmp_path)
    assert stats.derived == DERIVED
    assert stats.variables == ("thetao", "so")        # the read set stays the variables
    assert stats.items[0].options["log_properties"] == ("thetao", "sigma2")
    assert stats.items[1].options["quantities"] == ("sigma2", "thetao")
    assert stats.quantities["sigma2"].quantum == 1e-5
    # a derived name summed without its quantum and max is refused as a scalar is
    _refused(_section(items=[sums], derived=DERIVED,
                      quantities={"thetao": q["thetao"], "so": q["so"]}),
             tmp_path, "statistics.quantities.sigma2", "sigma2 enters the fixed-point sums")

    d = "statistics.derived"
    for taken in ("thetao", "u", "ssh", "dx"):
        _refused(_section(derived={taken: DERIVED["sigma2"]}), tmp_path, f"{d}.{taken}",
                 f"derived name {taken} is taken")
    _refused(_section(derived={"sigma2": dict(DERIVED["sigma2"], formula="sigma0")}),
             tmp_path, f"{d}.sigma2.formula", "derived formula sigma0 is not known")
    _refused(_section(derived={"sigma2": dict(DERIVED["sigma2"], theta="tos")}),
             tmp_path, f"{d}.sigma2.theta", "derived.sigma2.theta tos is not in statistics.variables")
    _refused(_section(derived={"sigma2": dict(DERIVED["sigma2"], salinity="sos")}),
             tmp_path, f"{d}.sigma2.salinity",
             "derived.sigma2.salinity sos is not in statistics.variables")
    _refused(_section(derived={"sigma2": dict(DERIVED["sigma2"], salinity="thetao")}),
             tmp_path, f"{d}.sigma2.salinity", "derived.sigma2.salinity must differ from theta")
    missing = dict(DERIVED["sigma2"])
    del missing["theta"]
    _refused(_section(derived={"sigma2": missing}), tmp_path, f"{d}.sigma2.theta", "missing")
    _refused(_section(derived={"sigma2": dict(DERIVED["sigma2"], units="kg m-3")}),
             tmp_path, f"{d}.sigma2.units", "unknown key")
    many = {f"s{k}": DERIVED["sigma2"] for k in range(17)}
    _refused(_section(derived=many), tmp_path, d, "got 17 derived scalars")
    _refused(_section(derived=["sigma2"]), tmp_path, d, "got")


# ---------------------------------------------------------------------------
# change_<p> and delta_<name> bounds; delta_<name> quantities of sums
# ---------------------------------------------------------------------------

def test_change_and_delta_bounds_take_max_only(tmp_path):
    base_q = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0}}

    def with_q(extra, **top):
        return _section(quantities=dict(base_q, **extra), **top)

    stats = _parse(with_q({"change_thetao": {"max": 2.0}, "change_u": {"max": 1.0},
                           "change_z": {"max": 500.0}, "delta_so": {"max": 0.5},
                           "delta_z": {"max": 10.0}}), tmp_path)
    assert stats.quantities["change_thetao"].max == 2.0
    assert stats.quantities["change_thetao"].quantum is None
    assert stats.quantities["delta_so"].max == 0.5
    q = "statistics.quantities"
    _refused(with_q({"change_thetao": {"quantum": 0.01, "max": 2.0}}), tmp_path,
             f"{q}.change_thetao.quantum", "quantum of change_thetao follows thetao")
    _refused(with_q({"delta_sigma2": {"quantum": 1e-5}}, derived=DERIVED), tmp_path,
             f"{q}.delta_sigma2.quantum", "quantum of delta_sigma2 follows sigma2")
    # the parent must be a quantity with quantum and max
    _refused(with_q({"delta_sigma2": {"max": 0.04}}, derived=DERIVED), tmp_path,
             f"{q}.delta_sigma2", "delta_sigma2 follows sigma2")
    _refused(with_q({"change_so": {"max": 1.0}, "so": {"quantum": 0.001}}), tmp_path,
             f"{q}.change_so", "change_so follows so")
    # delta_ takes scalars and z; change_ takes the properties and z
    _refused(with_q({"delta_u": {"max": 1.0}}), tmp_path, f"{q}.delta_u", "unknown quantity")
    _refused(with_q({"change_age": {"max": 1.0}}), tmp_path, f"{q}.change_age",
             "unknown quantity")
    _refused(with_q({"change_tos": {"max": 1.0}}), tmp_path, f"{q}.change_tos",
             "unknown quantity")
    # with the parent's quantum and max set, a derived parent is accepted
    stats = _parse(with_q({"sigma2": {"quantum": 1e-5, "max": 50.0},
                           "delta_sigma2": {"max": 0.04}}, derived=DERIVED), tmp_path)
    assert stats.quantities["delta_sigma2"].max == 0.04


def test_delta_quantities_refusals(tmp_path):
    p = "statistics.items[1].quantities"
    stats = _parse(_section(items=[_fe(), _sums(quantities=["delta_thetao", "delta_so", "delta_z"],
                                                products=[["delta_thetao", "delta_so"]])]),
                   tmp_path)
    assert stats.items[1].options["quantities"] == ("delta_thetao", "delta_so", "delta_z")
    assert stats.items[1].options["products"] == (("delta_thetao", "delta_so"),)
    _refused(_section(items=[_fe(), _sums(quantities=["delta_thetao", "thetao"], products=[])]),
             tmp_path, p, "delta and plain quantities in one sums item")
    _refused(_section(items=[_fe(), _sums(quantities=["u", "delta_z"], products=[])]),
             tmp_path, p, "delta and plain quantities in one sums item")
    _refused(_section(items=[_fe(), _sums(quantities=["delta_tos"], products=[])]),
             tmp_path, p, "unknown quantity 'delta_tos'")
    _refused(_section(items=[_fe(), _sums(quantities=["delta_u"], products=[])]),
             tmp_path, p, "unknown quantity 'delta_u'")
    no_bound = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"max": 45.0}}
    _refused(_section(items=[_fe(log_properties=["thetao"]),
                             _sums(quantities=["delta_so"], products=[])],
                      quantities=no_bound),
             tmp_path, "statistics.quantities.so", "delta_so enters the fixed-point sums")
    # a reference goes with u_eddy or v_eddy only
    refs = {"mean": {"grid": "ll", "file": "mean_uv.nc", "u": "uo", "v": "vo"}}
    _refused(_section(items=[_fe(), _sums(quantities=["delta_so"], products=[],
                                          reference="mean")], references=refs),
             tmp_path, "statistics.items[1].reference", "reference is given")
    # a derived name and its delta
    q = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0},
         "sigma2": {"quantum": 1e-5, "max": 50.0}}
    stats = _parse(_section(items=[_sums(quantities=["delta_sigma2"],
                                         products=[["delta_sigma2", "delta_sigma2"]])],
                            derived=DERIVED, quantities=q), tmp_path)
    assert stats.items[0].options["quantities"] == ("delta_sigma2",)


# ---------------------------------------------------------------------------
# field_excursions
# ---------------------------------------------------------------------------

def test_field_excursions_keys_and_refusals(tmp_path):
    labels = {"zones": {"grid": "ll", "file": "zones.nc", "var": "zone"}}
    item = _fx(levels=[-0.5, 0.0], by=["field", "level", "side", "release_side", "label"],
               labels="zones", label_per_entry=True, weighted=False)
    stats = _parse(_section(items=[item], labels=labels, variables=None, quantities=None),
                   tmp_path)
    it = stats.items[0]
    assert (it.type, it.by, it.labels) == (
        "field_excursions", ("field", "level", "side", "release_side", "label"), "zones")
    assert it.options == {"field": "ssh", "levels": (-0.5, 0.0), "offsets": (0.1, 0.2, 0.4),
                          "duration_edges_days": (0.0, 1.0, 2.0, 4.0, 8.0),
                          "label_per_entry": True, "weighted": False}
    plain = _parse(_section(items=[_fx()], variables=None, quantities=None), tmp_path)
    assert plain.items[0].by == () and plain.items[0].options["levels"] == (0.0,)
    windows = {"monthly": {"every": "1M"}}
    depth_bins = {"layers": [0, 100, 500]}
    age_bins = {"days": {"every_days": 1, "max_days": 10}}
    full = _fx(by=["depth", "window", "age"], depth_bins="layers", window="monthly",
               age_bins="days")
    stats = _parse(_section(items=[full], windows=windows, depth_bins=depth_bins,
                            age_bins=age_bins, variables=None, quantities=None), tmp_path)
    assert (stats.items[0].depth_bins, stats.items[0].window, stats.items[0].age_bins) == (
        "layers", "monthly", "days")

    def refused(item, path, text, **top):
        return _refused(_section(items=[item], variables=None, quantities=None, **top),
                        tmp_path, path, text)

    p = "statistics.items[0]"
    off = "offsets must be increasing numbers > 0"
    for bad in ([], [0.0, 0.1], [0.2, 0.1], [0.1, 0.1], [0.1, float("nan")], "0.1",
                [0.01 * (k + 1) for k in range(65)]):
        refused(_fx(offsets=bad), f"{p}.offsets", off)
    refused(_fx(offsets=None), f"{p}.offsets", "missing")
    dur = "duration_edges_days must be at least two increasing numbers >= 0"
    for bad in ([], [1.0], [-1.0, 1.0], [2.0, 1.0], [0.0, float("inf")],
                list(range(258))):
        refused(_fx(duration_edges_days=bad), f"{p}.duration_edges_days", dur)
    refused(_fx(duration_edges_days=None), f"{p}.duration_edges_days", "missing")
    refused(_fx(levels=[0.5, 0.0]), f"{p}.levels", "levels not strictly increasing")
    refused(_fx(field=None), f"{p}.field", "missing")
    refused(_fx(field="nope"), f"{p}.field", "unknown field")
    hp = {"ll": {"lonlat": {"lon": [0.0, 10.0, 0.5], "lat": [0.0, 10.0, 0.5]}},
          "hp": {"healpix": 8}}
    refused(_fx(field="hpf"), f"{p}.field", "field 'hpf' is on the healpix grid",
            grids=hp, fields={"hpf": {"grid": "hp", "file": "f.nc", "var": "zos"}})
    refused(_fx(holds=[{"offset": 0.1, "days": 1}]), f"{p}.holds", "unknown key")
    refused(_fx(by=["hold"]), f"{p}.by", "unknown by key")
    refused(_fx(by=["label"]), f"{p}.labels", "by: label needs labels", labels=labels)
    refused(_fx(labels="zones"), f"{p}.labels", "labels is given but 'label' is not in by",
            labels=labels)
    refused(_fx(label_per_entry=True), f"{p}.label_per_entry",
            "label_per_entry: true needs 'label' in by")
    refused(_fx(weighted=True), f"{p}.weighted", "weighted: true needs statistics.weights")


def test_field_excursions_periodic_and_derived_labels_refused(tmp_path, monkeypatch):
    labels = {"band": {"derived": {"field": "ssh", "band_km": 0.5, "combine": "side"}}}
    _refused(_section(items=[_fx(by=["label"], labels="band")], labels=labels,
                      variables=None, quantities=None),
             tmp_path, "statistics.items[0].labels",
             "field_excursions does not support derived labels")
    monkeypatch.setattr(collection, "_UNBUILT_KEYS", dict(ALL_UNBUILT))
    stats = _parse(_section(items=[_fx()], variables=None, quantities=None), tmp_path)
    for key in ("periodic_lon", "periodic_lat"):
        _run_refused(stats, "statistics.items[0]",
                     f"a field_excursions item cannot run with numerics.{key}",
                     **{key: (0.0, 10.0)})


# ---------------------------------------------------------------------------
# Run-level refusals and the build-time guard
# ---------------------------------------------------------------------------

def test_two_d_refusals_of_change_sums_and_delta_z(tmp_path, monkeypatch):
    p = "statistics.items[0]"
    no_props = _parse(_section(items=[_fe(log=None, log_properties=None, change_sums=True)]),
                      tmp_path)
    z_product = _parse(_section(items=[_fe(change_sums={"products": [["thetao", "z"]]})]),
                       tmp_path)
    delta_z = _parse(_section(items=[_sums(quantities=["delta_z", "delta_so"], products=[])]),
                     tmp_path)
    cases = ((no_props, f"{p}.change_sums",
              "change_sums needs at least one property: a 2-D run has no z", "change_sums"),
             (z_product, f"{p}.change_sums.products", "z is not a property of a 2-D run",
              "change_sums"),
             (delta_z, f"{p}.quantities", "delta_z needs a 3-D run", "delta"))
    monkeypatch.setattr(collection, "_UNBUILT_KEYS", dict(ALL_UNBUILT))
    for stats, path, text, key in cases:
        # 2-D: the refusal of the mode, before the guard
        _run_refused(stats, path, text, three_d=False)
        # 3-D: the guard while the key is not built
        _run_refused(stats, path.split(".products")[0] if key == "change_sums" else path,
                     f"{ALL_UNBUILT[key]} is not available in this build")
    monkeypatch.setattr(collection, "_UNBUILT_KEYS", {})
    for stats, path, text, key in cases:
        _refusals(stats, three_d=True)
        _run_refused(stats, path, text, three_d=False)


def _guarded_sections():
    """``(guard key, section, path of the refusal)`` for every guarded key."""
    q = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0},
         "sigma2": {"quantum": 1e-5, "max": 50.0}}
    home = [{"offset": 0.1, "days": 7}, {"offset": 0.1, "days": 7, "hold": "home"}]
    p = "statistics.items[0]"
    return [
        ("change_sums", _section(items=[_fe(change_sums=True)]), f"{p}.change_sums"),
        ("delta", _section(items=[_sums(quantities=["delta_so"], products=[])]),
         f"{p}.quantities"),
        ("derived", _section(items=[_sums()], derived=DERIVED, quantities=q),
         "statistics.derived"),
        ("field_excursions", _section(items=[_fx()], variables=None, quantities=None),
         f"{p}.type"),
        ("hold_home", _section(items=[_fe(holds=home)]), f"{p}.holds[1].hold"),
        ("log_instants", _section(items=[_fe(log_instants=True)]), f"{p}.log_instants"),
    ]


def test_new_keys_refused_until_built(tmp_path, monkeypatch):
    # the guard of the module lists its keys in order, one each, from the known set
    keys = list(getattr(collection, "_UNBUILT_KEYS", {}))
    assert keys == sorted(keys) and set(keys) <= set(ALL_UNBUILT), keys
    sections = _guarded_sections()
    assert [k for k, _, _ in sections] == list(ALL_UNBUILT)
    # a section without any added key passes
    monkeypatch.setattr(collection, "_UNBUILT_KEYS", dict(ALL_UNBUILT))
    _refusals(_parse(_section(), tmp_path))
    for key, raw, path in sections:
        stats = _parse(raw, tmp_path)
        monkeypatch.setattr(collection, "_UNBUILT_KEYS", dict(ALL_UNBUILT))
        _run_refused(stats, path, f"{ALL_UNBUILT[key]} is not available in this build")
        # every other key unbuilt: this section is still refused
        monkeypatch.setattr(collection, "_UNBUILT_KEYS", {key: ALL_UNBUILT[key]})
        _run_refused(stats, path, f"{ALL_UNBUILT[key]} is not available in this build")
        # only this key built: the section passes
        monkeypatch.setattr(collection, "_UNBUILT_KEYS",
                            {k: v for k, v in ALL_UNBUILT.items() if k != key})
        _refusals(stats)
    # a delta bound or change bound alone is a key of its feature
    q = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0}}
    for key, name in (("change_sums", "change_thetao"), ("delta", "delta_so")):
        stats = _parse(_section(quantities=dict(q, **{name: {"max": 1.0}})), tmp_path)
        monkeypatch.setattr(collection, "_UNBUILT_KEYS", {key: ALL_UNBUILT[key]})
        _run_refused(stats, f"statistics.quantities.{name}",
                     f"{ALL_UNBUILT[key]} is not available in this build")
        monkeypatch.setattr(collection, "_UNBUILT_KEYS", {})
        _refusals(stats)


def test_unbuilt_keys_are_checked_last(tmp_path, monkeypatch):
    monkeypatch.setattr(collection, "_UNBUILT_KEYS", dict(ALL_UNBUILT))
    stats = _parse(_section(items=[_fe(log_instants=True, change_sums=True)]), tmp_path)
    _run_refused(stats, "statistics.items[0]",
                 "a field_events item cannot run with numerics.periodic_lon",
                 periodic_lon=(0.0, 10.0))
    # a section with a refusal of the mode and an unbuilt key: the refusal of the mode
    stats = _parse(_section(items=[_fe(log_instants=True, depth_bins="layers",
                                       by=["hold", "depth"])],
                            depth_bins={"layers": [0, 100, 500]}), tmp_path)
    _run_refused(stats, "statistics.items[0].by", "depth needs a 3-D run", three_d=False)


# ---------------------------------------------------------------------------
# Quantities of the additions
# ---------------------------------------------------------------------------

def test_quantum_parent():
    assert [quantum_parent(n) for n in ("u_eddy", "v_eddy", "change_thetao", "change_z",
                                        "delta_sigma2", "delta_z", "thetao", "u", "age")] == [
        "u", "v", "thetao", "z", "sigma2", "z", "thetao", "u", "age"]


def test_change_and_delta_quantities_resolved(tmp_path):
    q = {"thetao": {"quantum": 0.001, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0},
         "sigma2": {"quantum": 1e-5, "max": 50.0}, "change_so": {"max": 3.0},
         "delta_sigma2": {"max": 0.04}}
    items = [_fe(change_sums=True, log_properties=["thetao", "so", "sigma2"]),
             _sums(quantities=["delta_sigma2", "delta_thetao", "delta_z"], products=[])]
    stats = _parse(_section(items=items, derived=DERIVED, quantities=q), tmp_path)
    r3 = resolve_quantities(stats, scope_steps=10, three_d=True,
                            var_units={"thetao": "degC", "so": "1e-3"})

    def rule(name):
        return (r3[name].quantum, r3[name].max, r3[name].i_max, r3[name].units)

    assert rule("sigma2") == (1e-5, 50.0, 5_000_000, "kg m-3")
    assert rule("change_thetao") == (0.001, 80.0, 80_000, "degC")
    assert rule("change_so") == (0.001, 3.0, 3_000, "1e-3")
    assert rule("change_sigma2") == (1e-5, 100.0, 10_000_000, "kg m-3")
    assert rule("change_z") == (2.0, 24000.0, 12_000, "m")
    assert rule("delta_sigma2") == (1e-5, 0.04, 4_000, "kg m-3")
    assert rule("delta_thetao") == (0.001, 80.0, 80_000, "degC")
    assert rule("delta_z") == (2.0, 24000.0, 12_000, "m")
    # the quantities of a section without the additions are those they were
    plain = _parse(_section(), tmp_path)
    assert list(resolve_quantities(plain, scope_steps=10, three_d=True)) == [
        "u", "v", "w", "z", "dx", "dy", "separation", "age", "u_eddy", "v_eddy",
        "thetao", "so"]
    # 2-D: no z, so neither change_z nor delta_z
    r2 = resolve_quantities(stats, scope_steps=10, three_d=False)
    assert "change_z" not in r2 and "delta_z" not in r2 and "z" not in r2
    assert r2["change_thetao"] == r3["change_thetao"].__class__(
        "change_thetao", None, 0.001, 80.0, 80_000)


def test_headroom_advice_names_the_parent_quantum(tmp_path):
    items = [_fe(change_sums=True)]
    stats = _parse(_section(items=items), tmp_path)
    quants = resolve_quantities(stats, scope_steps=10, three_d=False)
    i_max = quants["change_thetao"].i_max
    acc = Accumulator("change_sum_thetao__thetao", multiplicity=1, max_term=i_max * i_max,
                      quantities=("change_thetao", "change_thetao"))
    advice = _quantum_advice(acc, 2 ** 40, quants)
    assert advice is not None and advice.startswith("statistics.quantities.thetao.quantum >= "), \
        advice
    # the advised key is one the parser accepts, and with it the term passes
    value = float(advice.rsplit(">= ", 1)[1])
    q = {"thetao": {"quantum": value, "max": 40.0}, "so": {"quantum": 0.001, "max": 45.0}}
    again = _parse(_section(items=items, quantities=q), tmp_path)
    qa = resolve_quantities(again, scope_steps=10, three_d=False)
    assert 2 ** 40 * qa["change_thetao"].i_max ** 2 < 2 ** 63
