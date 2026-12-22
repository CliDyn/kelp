"""The status sets of ``counts`` and ``snapshots`` and the status check.

``counts.status`` and ``snapshots.status`` take the strings ``alive`` and
``alive_and_beached`` as before, or a list of distinct names from ``alive``,
``beached``, ``expired``, ``surfaced``, ``settled`` and ``retired``.  The
parser puts a list in code order and stores ``[alive]`` as ``"alive"`` and
``[alive, beached]`` as ``"alive_and_beached"``, so these two lists give the
canonical text of the two strings byte for byte.  Whether ``expired`` and the
module statuses are statuses of the run is decided by
``kelp.statistics.config.check_statuses`` once the modules are resolved; the
same function refuses the item types that read the statuses 1-5 only next to
modules that declare a module status.

Each test names in its docstring the faulty implementation (mutant) that turns
it red.
"""
from __future__ import annotations

import pytest

from kelp.core.particles import ParticleStatus as S
from kelp.engine.status import DeclaredCodes
from kelp.statistics.config import (STATUS_LIST_NAMES, UNHANDLED_MODULE_STATUS_ITEMS,
                                    check_statuses, module_statuses, parse_statistics,
                                    status_codes, status_names)
from tests._status_stats import GRID


def _section(status=None, typ="counts", **extra):
    item = {"name": "n", "type": typ, "by": ["cell"], "grid": "g"}
    if typ == "snapshots":
        item = {"name": "n", "type": "snapshots", "by": ["cell"], "grid": "g",
                "ages_days": [1.0]}
    if status is not None:
        item["status"] = status
    sec = {"grids": GRID, "items": [item]}
    sec.update(extra)
    return sec


def _option(tmp_path, status=None, typ="counts"):
    return parse_statistics(_section(status, typ), tmp_path).items[0].options["status"]


def _declared(*codes):
    """A ``DeclaredCodes`` of the codes 1-5 and the given module statuses."""
    return DeclaredCodes(statuses=tuple(sorted({1, 2, 3, 4, 5, *codes})), reasons=(0,))


@pytest.mark.parametrize("typ", ["counts", "snapshots"])
def test_status_strings_unchanged(tmp_path, typ):
    """``"alive"``, ``"alive_and_beached"`` and no key parse to the strings
    of earlier versions.

    Mutant: every value canonicalised to a tuple of names: red."""
    assert _option(tmp_path, None, typ) == "alive"
    assert _option(tmp_path, "alive", typ) == "alive"
    assert _option(tmp_path, "alive_and_beached", typ) == "alive_and_beached"
    assert isinstance(_option(tmp_path, "alive_and_beached", typ), str)


@pytest.mark.parametrize("raw, stored", [
    (["alive"], "alive"),
    (["beached", "alive"], "alive_and_beached"),
    (["alive", "beached"], "alive_and_beached"),
    (["surfaced", "alive"], ("alive", "surfaced")),
    (["retired", "beached"], ("beached", "retired")),
    (["settled"], ("settled",)),
    (["retired", "settled", "surfaced", "expired", "beached", "alive"], STATUS_LIST_NAMES),
], ids=["alive", "beached_alive", "alive_beached", "surfaced_alive", "retired_beached",
        "settled", "all"])
def test_status_lists_canonical(tmp_path, raw, stored):
    """A list is stored in code order (alive 1, beached 2, expired 5,
    surfaced 6, settled 7, retired 8); ``[alive]`` and ``[alive, beached]``
    as the strings, any other list as a tuple of names.

    Red on the source before status lists (every list refused)."""
    got = _option(tmp_path, raw)
    assert got == stored and type(got) is type(stored)


@pytest.mark.parametrize("raw, typ, reason", [
    ([], "counts", "an empty list"),
    (["alive", "alive"], "counts", "'alive' is listed twice"),
    (["alive", 3], "counts", "entry 3 is not a status name"),
    (["alive", "outside"], "counts", "'outside' is not a status a counted particle holds"),
    (["not_released"], "counts", "'not_released' is not a status a counted particle holds"),
    (["alive", "dead"], "counts", "'dead' is not a status name"),
    ("surfaced", "counts", "got 'surfaced' \\(the strings are alive, alive_and_beached"),
    (3, "counts", "got 3"),
    (["surfaced"], "snapshots", "a snapshots list without alive"),
], ids=["empty", "twice", "non_string", "outside", "not_released", "unknown", "string",
        "integer", "snapshots_no_alive"])
def test_status_lists_refused_at_parse(tmp_path, raw, typ, reason):
    """Each refused value names the path ``statistics.items[0].status`` and
    the reason, and lists the valid choices.

    Mutant: the duplicate check removed (``[alive, alive]`` stored as
    ``"alive"``): red."""
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.status: " + reason) as e:
        _option(tmp_path, raw, typ)
    assert "valid: alive, alive_and_beached, or a list of distinct names from alive, beached, " \
           "expired, surfaced, settled, retired" in str(e.value)


def test_snapshots_list_with_alive_accepted(tmp_path):
    """A ``snapshots`` list that names ``alive`` is stored like a ``counts`` one."""
    assert _option(tmp_path, ["surfaced", "alive"], "snapshots") == ("alive", "surfaced")
    assert _option(tmp_path, ["alive", "beached"], "snapshots") == "alive_and_beached"


@pytest.mark.parametrize("typ", ["counts", "snapshots"])
@pytest.mark.parametrize("spelled, plain", [(["alive"], "alive"),
                                            (["beached", "alive"], "alive_and_beached")],
                         ids=["alive", "alive_and_beached"])
def test_canonical_text_of_spellings(tmp_path, typ, spelled, plain):
    """The canonical statistics text (``StatisticsConfig.text``, the store
    attribute ``statistics_config``) and the compatibility record's
    ``statistics`` section of ``[alive]`` / ``[beached, alive]`` equals that
    of ``alive`` / ``alive_and_beached`` byte for byte.

    Mutant: the tuple stored for the two sets of earlier versions: red."""
    a = parse_statistics(_section(spelled, typ), tmp_path)
    b = parse_statistics(_section(plain, typ), tmp_path)
    assert a.text == b.text
    assert a.compat_dict() == b.compat_dict()


def test_canonical_text_of_a_list(tmp_path):
    """Another set enters the canonical text as a list of names in code order."""
    text = parse_statistics(_section(["surfaced", "alive"]), tmp_path).text
    assert '"status":["alive","surfaced"]' in text.replace(" ", "")


def _check(tmp_path, status, *, declared=None, expiry=False, typ="counts"):
    check_statuses(parse_statistics(_section(status, typ), tmp_path),
                   declared=declared, expiry=expiry)


@pytest.mark.parametrize("typ", ["counts", "snapshots"])
def test_check_statuses_lists(tmp_path, typ):
    """``[alive, expired]`` needs ``expiry``; ``[alive, surfaced]`` needs
    modules that declare SURFACED; the message names the offending names,
    lists the valid ones in code order and gives the reason.

    Mutant: ``expiry`` unread (``expired`` never allowed, or always): red."""
    _check(tmp_path, ["alive", "expired"], expiry=True, typ=typ)
    with pytest.raises(ValueError) as e:
        _check(tmp_path, ["alive", "expired"], expiry=False, typ=typ)
    assert str(e.value) == ("statistics.items[0].status: 'expired' is not a status of this "
                            "run; valid: alive, beached (expired needs time.max_age_days)")

    _check(tmp_path, ["alive", "surfaced"], declared=_declared(6), typ=typ)
    _check(tmp_path, ["alive", "surfaced"], declared=_declared(6, 7, 8), expiry=True, typ=typ)
    with pytest.raises(ValueError) as e:
        _check(tmp_path, ["alive", "surfaced"], declared=None, typ=typ)
    assert str(e.value) == (
        "statistics.items[0].status: 'surfaced' is not a status of this run; valid: alive, "
        "beached (surfaced, settled and retired need modules that declare them)")
    with pytest.raises(ValueError) as e:
        _check(tmp_path, ["alive", "surfaced"], declared=_declared(7), expiry=True, typ=typ)
    assert str(e.value) == (
        "statistics.items[0].status: 'surfaced' is not a status of this run; valid: alive, "
        "beached, expired, settled (surfaced, settled and retired need modules that declare "
        "them)")
    with pytest.raises(ValueError) as e:
        _check(tmp_path, ["alive", "expired", "surfaced", "retired"], declared=_declared(7),
               typ=typ)
    assert str(e.value) == (
        "statistics.items[0].status: 'expired', 'surfaced', 'retired' are not a status of "
        "this run; valid: alive, beached, settled (expired needs time.max_age_days) "
        "(surfaced, settled and retired need modules that declare them)")


def test_check_statuses_lists_without_alive(tmp_path):
    """A ``counts`` list without ``alive`` is checked like any other."""
    _check(tmp_path, ["settled"], declared=_declared(7))
    with pytest.raises(ValueError, match=r"'settled' is not a status of this run"):
        _check(tmp_path, ["settled"], declared=_declared(6, 8))


def _unhandled_section(typ, tmp_path):
    """One minimal valid section per item type of UNHANDLED_MODULE_STATUS_ITEMS
    (the item's form in its own tests); the field files are only named."""
    grid = {"g": {"lonlat": {"lon": [2.875, 7.125, 0.25], "lat": [2.875, 7.125, 0.25]}}}
    field = {"lat": {"grid": "g", "file": str(tmp_path / "lat.nc"), "var": "f"}}
    if typ == "field_events":
        return {"grids": grid, "fields": field,
                "items": [{"name": "x", "type": "field_events", "field": "lat",
                           "levels": [5.0], "stream": True}]}
    if typ == "field_excursions":
        return {"grids": grid, "fields": field,
                "items": [{"name": "x", "type": "field_excursions", "field": "lat",
                           "levels": [5.0], "offsets": [0.1],
                           "duration_edges_days": [0.0, 0.25, 0.5, 1.0]}]}
    if typ == "regions":
        from tests._stats_tracks import REGIONS_SECTION
        return REGIONS_SECTION()
    if typ == "age_moments":
        return {"items": [{"name": "x", "type": "age_moments",
                           "ages_days": [4.0 / 24.0, 8.0 / 24.0], "displacement": True}]}
    if typ == "along_path":
        return {"items": [{"name": "x", "type": "along_path", "path_length": True}]}
    if typ == "pair_separation":
        return {"pairs": {"max_cluster": 3},
                "items": [{"name": "x", "type": "pair_separation",
                           "ages_days": [0.125, 0.25], "separation_bins_km": [0.0, 2.0, 5.0]}]}
    raise AssertionError(typ)


_HANDLED = {
    "grids": GRID,
    "windows": {"day": {"every_days": 1}},
    "end_record": True,
    "items": [
        {"name": "b", "type": "budget", "by": ["window"], "window": "day"},
        {"name": "c", "type": "counts", "by": ["cell"], "grid": "g",
         "status": ["alive", "surfaced", "settled", "retired"]},
        {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"},
        {"name": "s", "type": "snapshots", "by": ["cell"], "grid": "g", "ages_days": [1.0],
         "status": ["alive", "surfaced"]},
        {"name": "x", "type": "crossings", "by": ["line"], "lines": {"inline": [
            {"name": "m", "coords": [[5.0, 3.0], [5.0, 7.0]]}]}},
        {"name": "h", "type": "horizon_crossings", "depth": 20.0, "by": ["direction"]},
        {"name": "t", "type": "face_transports", "grid": "g", "faces": ["east", "north"]},
        {"name": "q", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["u"]},
    ],
}


@pytest.mark.parametrize("typ", UNHANDLED_MODULE_STATUS_ITEMS)
def test_check_statuses_items(tmp_path, typ):
    """Each item type that reads the statuses 1-5 only is refused next to
    modules that declare SURFACED and RETIRED, with a message that names the
    declared module statuses only; it is accepted without modules and with
    modules that declare the statuses 1-5 only.

    Mutant: the body that refused every section next to a module status
    (``test_check_statuses_handled_items`` red), or the declared statuses
    named together with 1-5: red."""
    stats = parse_statistics(_unhandled_section(typ, tmp_path), tmp_path)
    assert stats.items[0].type == typ
    with pytest.raises(ValueError) as e:
        check_statuses(stats, declared=_declared(6, 8), expiry=False)
    assert str(e.value) == (
        f"statistics.items[0]: item type {typ} does not handle the statuses surfaced, retired "
        "of this run's modules in this version; valid: a run whose modules declare none of "
        "these statuses, or the section without this item")
    check_statuses(stats, declared=None, expiry=False)
    check_statuses(stats, declared=_declared(), expiry=True)


def test_check_statuses_first_offending_item(tmp_path):
    """Two offending items: the first one in the order of the section is named."""
    sec = _unhandled_section("along_path", tmp_path)
    sec["grids"] = dict(GRID)
    sec["items"] = [{"name": "c", "type": "counts", "by": ["cell"], "grid": "g",
                     "status": ["alive", "retired"]},
                    *sec["items"]]
    stats = parse_statistics(sec, tmp_path)
    with pytest.raises(ValueError, match=r"^statistics\.items\[0\]\.status: 'retired'"):
        check_statuses(stats, declared=_declared(6), expiry=False)
    with pytest.raises(ValueError, match=r"^statistics\.items\[1\]: item type along_path"):
        check_statuses(stats, declared=_declared(6, 8), expiry=False)


def test_check_statuses_handled_items(tmp_path):
    """``budget``, ``counts``, ``failures``, ``snapshots``, ``crossings``,
    ``horizon_crossings``, ``face_transports``, ``sums`` and the end record
    are accepted next to modules that declare SURFACED, SETTLED and RETIRED.

    Mutant: the body that refused every section next to a module status: red."""
    stats = parse_statistics(_HANDLED, tmp_path)
    assert {it.type for it in stats.items} == {
        "budget", "counts", "failures", "snapshots", "crossings", "horizon_crossings",
        "face_transports", "sums"}
    check_statuses(stats, declared=_declared(6, 7, 8), expiry=True)
    check_statuses(stats, declared=_declared(6, 7, 8), expiry=False)


def test_check_statuses_sections_of_earlier_versions(tmp_path):
    """A section of earlier versions passes with and without modules."""
    for status in ("alive", "alive_and_beached"):
        stats = parse_statistics(_section(status), tmp_path)
        for declared in (None, _declared(), _declared(6, 7, 8)):
            check_statuses(stats, declared=declared, expiry=False)


def test_status_codes_and_module_statuses():
    """``status_names`` / ``status_codes`` of the stored options, and
    ``module_statuses`` of a ``DeclaredCodes`` (``()`` for None)."""
    assert status_names("alive") == ("alive",)
    assert status_names("alive_and_beached") == ("alive", "beached")
    assert status_names(("alive", "surfaced")) == ("alive", "surfaced")
    assert status_names(["beached", "retired"]) == ("beached", "retired")
    assert status_codes("alive") == (int(S.ALIVE),)
    assert status_codes("alive_and_beached") == (1, 2)
    assert status_codes(STATUS_LIST_NAMES) == (1, 2, 5, 6, 7, 8)
    assert status_codes(("settled",)) == (int(S.SETTLED),)
    with pytest.raises(ValueError, match="status 'alive_only'"):
        status_names("alive_only")
    assert module_statuses(None) == ()
    assert module_statuses(_declared()) == ()
    assert module_statuses(_declared(8, 6)) == (6, 8)
    assert module_statuses(_declared(6, 7, 8)) == (6, 7, 8)
    assert all(type(c) is int for c in module_statuses(_declared(7)))
