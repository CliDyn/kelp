"""Units of auxiliary stream fields: the classes, the spellings, the check.

A module's field requirement may name a units class; the units of the role
(its ``units:`` entry, else the variable's ``units`` attribute) must be one of
the spellings of that class.  KELP converts no units.  The variables of a list
role (summed at load) must carry one units text whatever the requirement.
Each test names the mutant of ``engine/units.py`` that turns it red.
"""
from __future__ import annotations

import ast
import warnings
from pathlib import Path

import pytest

from kelp.engine.units import UNIT_CLASSES, check_units, units_class

WHERE = "data.aux_streams.ocean"

#: the table of the design, typed here independently of the module
SPELLINGS = {
    "W m-2": ("W m-2", "W m**-2", "W m^-2", "W/m2", "W/m^2", "W.m-2", "watt m-2"),
    "umol m-2 s-1": ("umol m-2 s-1", "µmol m-2 s-1", "umol/m2/s", "micromol m-2 s-1",
                     "uE m-2 s-1", "µE m-2 s-1", "umol photons m-2 s-1"),
    "mg m-3": ("mg m-3", "mg/m3", "mg m**-3", "mg m^-3", "mg Chl m-3", "mg chl m-3",
               "mg Chl/m3"),
    "m s-1": ("m s-1", "m/s", "m s**-1", "m s^-1", "m.s-1", "meters s-1", "metres s-1",
              "meter s-1", "metre s-1"),
    "m": ("m", "meter", "metre", "meters", "metres"),
    "s": ("s", "second", "seconds", "sec"),
}


def test_every_spelling():
    """Each spelling maps to its class (also with spaces around it); ``W``/``w`` is
    case-insensitive in the ``W m-2`` class only; nothing else is accepted.
    Mutants: one spelling dropped from the table, or the match made case-insensitive
    everywhere (``MG M-3`` accepted) -> red."""
    assert set(UNIT_CLASSES) == set(SPELLINGS)
    for cls, spellings in SPELLINGS.items():
        assert tuple(UNIT_CLASSES[cls]) == spellings
        for text in spellings:
            assert units_class(text) == cls, text
            assert units_class(f"  {text} ") == cls, text
    assert units_class("w m-2") == "W m-2"
    assert units_class("w/m2") == "W m-2"
    assert units_class("Watt m-2") == "W m-2"
    for text in ("MG M-3", "Mg m-3", "M/S", "UMOL M-2 S-1", "mmol m-3", "kg m-2 s-1", "",
                 "W m-3", "J m-2"):
        assert units_class(text) is None, text
    assert units_class(None) is None


def test_units_module_is_standard_library_only():
    """``engine/units.py`` imports the standard library alone (a table, no unit library).
    Mutant: ``import numpy`` added -> red."""
    import sys

    import kelp.engine.units as mod
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            tops = [(node.module or "").split(".")[0]] if node.level == 0 else ["<relative>"]
        else:
            continue
        for top in tops:
            assert top in sys.stdlib_module_names, top


def test_override_wins_with_warning():
    """The role's ``units:`` entry wins over a different attribute, with one warning
    naming both; the entry in effect is returned.  An attribute that agrees draws no
    warning.  Mutant: the override ignored (the attribute checked) -> red (refused:
    ``mmol m-3`` is not in the class)."""
    with pytest.warns(UserWarning) as rec:
        got = check_units("mg m-3", [("PhyChl", "mmol m-3")], "mg m-3", WHERE, role="chl")
    assert got == "mg m-3"
    texts = [str(w.message) for w in rec]
    assert len(texts) == 1
    assert "'mg m-3'" in texts[0] and "'mmol m-3'" in texts[0] and "PhyChl" in texts[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_units("W m-2", [("avg_snswrf", "W m**-2")], None, WHERE,
                           role="swr") == "W m**-2"
        assert check_units("W m-2", [("ssr", "W m-2")], "W m-2", WHERE, role="swr") == "W m-2"
        # an override without a required class is returned as given
        assert check_units(None, [("x", None)], "degC", WHERE, role="t") == "degC"
        assert check_units(None, [("x", None)], None, WHERE, role="t") is None


def test_the_same_unit_written_otherwise():
    """``W m**-2``, the spelling of GRIB-derived files, beside an entry ``W m-2`` is the same unit:
    no warning; two variables of a list role may differ so; exponents with ``**`` or ``^`` and
    either micro sign are known in every class; an accumulated energy stays refused.

    Red before: a warning that the entry wins over the attribute.  Mutant: ``**`` dropped
    without its class check (``W m**-3`` accepted) -> red."""
    from kelp.engine.units import plain_units
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_units("W m-2", [("ssr", "W m**-2")], "W m-2", WHERE, role="swr") == "W m-2"
        assert check_units("m s-1", [("u10", "m s**-1")], "m s-1", WHERE, role="u10") == "m s-1"
        assert check_units("mg m-3", [("a", "mg m**-3"), ("b", "mg m-3")], None, WHERE,
                           role="chl") == "mg m**-3"
        assert check_units(None, [("rho", "kg m**-3")], "kg m-3", WHERE, role="rho") == "kg m-3"
    assert units_class("umol m**-2 s**-1") == units_class("\u03bcmol m-2 s-1") == "umol m-2 s-1"
    assert units_class("W/m**2") == "W m-2" and units_class("W m**-3") is None
    assert plain_units(" W  m^-2 ") == "W m-2" and plain_units("m/s") != plain_units("m s-1")
    with pytest.raises(ValueError, match="accumulated energy"):
        check_units("W m-2", [("ssr", "J/m**2")], None, WHERE, role="swr")
    for text in ("Pa", "N m**-2"):
        with pytest.raises(ValueError, match="uwind_stress is a stress or a pressure"):
            check_units("m s-1", [("uwind_stress", text)], None, WHERE, role="u10")


def test_units_refusals():
    """Refused: an unknown spelling (``set variables.<role>.units``), no units with a
    class, another class (no conversion), an accumulated energy (``J m**-2``: divide by
    the accumulation period).  Mutant: the override ignored -> red (the last case:
    ``W m-2`` on the role passes although the attribute is ``J m-2``)."""
    with pytest.raises(ValueError) as exc:
        check_units("W m-2", [("ssr", "Watts per square metre")], None, WHERE, role="swr")
    msg = str(exc.value)
    assert msg.startswith(WHERE + ": variables.swr")
    assert "'Watts per square metre'" in msg and "set variables.swr.units" in msg
    with pytest.raises(ValueError) as exc:
        check_units("mg m-3", [("chl", None)], None, WHERE, role="chl")
    assert "no units attribute" in str(exc.value)
    assert "set variables.chl.units" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        check_units("umol m-2 s-1", [("ssr", "W m-2")], None, WHERE, role="par0")
    assert "the class W m-2" in str(exc.value)
    assert "needs umol m-2 s-1" in str(exc.value)
    assert "converts no units" in str(exc.value)
    for text in ("J m**-2", "J m-2"):
        with pytest.raises(ValueError) as exc:
            check_units("W m-2", [("ssr", text)], None, WHERE, role="swr")
        assert "divide by the accumulation period before use, or use the mean-rate parameter" \
            in str(exc.value)
    # the override of another class is refused as the override
    with pytest.raises(ValueError) as exc, pytest.warns(UserWarning):
        check_units("W m-2", [("ssr", "W m-2")], "umol m-2 s-1", WHERE, role="swr")
    assert "its units: entry" in str(exc.value)
    # the override wins: an attribute in J m-2 under a W m-2 entry is accepted with a warning
    with pytest.warns(UserWarning):
        assert check_units("W m-2", [("ssr", "J m-2")], "W m-2", WHERE, role="swr") == "W m-2"


def test_list_role_members_agree():
    """The members of a list role must carry one units text (after ``strip()``) unless the
    role has a ``units:`` entry, also when the requirement names no class; with the entry
    the role is accepted with a warning for each member that disagrees.  Mutant: the
    agreement checked only when a class is required -> red (the classless case passes)."""
    members = [("PhyChl", "mg m-3"), ("DiaChl", "mmol m-3")]
    for required in ("mg m-3", None):
        with pytest.raises(ValueError) as exc:
            check_units(required, members, None, WHERE, role="chl")
        assert str(exc.value) == (
            f"{WHERE}: the variables of role chl carry different units — PhyChl (mg m-3) and "
            "DiaChl (mmol m-3); give the role one units: entry or split it")
    with pytest.raises(ValueError) as exc:
        check_units(None, [("PhyChl", "mg m-3"), ("DiaChl", None)], None, WHERE, role="chl")
    assert "DiaChl (no units)" in str(exc.value)
    with pytest.warns(UserWarning) as rec:
        assert check_units("mg m-3", members, "mg m-3", WHERE, role="chl") == "mg m-3"
    texts = [str(w.message) for w in rec]
    assert len(texts) == 1 and "DiaChl" in texts[0] and "PhyChl" not in texts[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_units("mg m-3", [("PhyChl", "mg m-3"), ("DiaChl", "mg m-3 ")], None, WHERE,
                           role="chl") == "mg m-3"
        assert check_units(None, [("PhyChl", "mg m-3"), ("DiaChl", "mg m-3 ")], None, WHERE,
                           role="chl") == "mg m-3"
