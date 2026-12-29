"""Units of auxiliary stream fields: classes, accepted spellings, the check.

A module's field requirement may name a units class
(``FieldRequirement.units``); the stream variable's units must belong to it.
KELP converts no units: a field in another class is refused, so is an
accumulated energy (``J m-2``, ERA5's accumulated radiation), which must be
divided by its accumulation period first.

The units of a role are its ``units:`` entry (``data.aux_streams.<s>.
variables.<role>.units``) when set, else the ``units`` attribute of its
variable; the variables of a list role (summed at load) must carry one
units text, whether or not a class is required.  An entry that disagrees
with an attribute wins and draws a warning naming both; ``W m-2`` for
``W m**-2`` is the same unit and draws none.

Standard library only (a table, no unit library).
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

__all__ = ["ACCUMULATED_SPELLINGS", "UNIT_CLASSES", "check_units", "plain_units", "units_class"]

#: the units classes and the spellings accepted for each (compared by :func:`units_class`)
UNIT_CLASSES: Dict[str, Tuple[str, ...]] = {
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

#: spellings of an accumulated energy per area (refused with the hint to divide by the
#: accumulation period)
ACCUMULATED_SPELLINGS: Tuple[str, ...] = ("J m-2", "J m**-2", "J m^-2", "J/m2", "J/m^2",
                                          "J.m-2")

#: spellings of a stress (refused where the wind is asked for)
STRESS_SPELLINGS: Tuple[str, ...] = ("Pa", "Pascal", "N m-2", "N m**-2", "N/m2", "N/m^2")

_WATT_CLASS = "W m-2"


def _watt(text: str) -> str:
    """``text`` with a leading ``w`` written ``W`` (the case rule of the ``W m-2`` class)."""
    return "W" + text[1:] if text[:1] in ("w", "W") else text


def units_class(text: Optional[str]) -> Optional[str]:
    """The class of a units text, or None when the spelling is not in :data:`UNIT_CLASSES`.

    The match is that of :func:`plain_units`: exponents with ``**`` or ``^``, either
    micro sign and repeated blanks count as the plain spelling, and the letter
    ``W``/``w`` that starts a spelling of the ``W m-2`` class is compared without
    case (``w m-2``, ``Watt m-2``).
    """
    if text is None:
        return None
    t = str(text).strip()
    for cls, spellings in UNIT_CLASSES.items():
        if t in spellings:
            return cls
    w = _watt(t)
    if any(w == _watt(s) for s in UNIT_CLASSES[_WATT_CLASS]):
        return _WATT_CLASS
    plain = plain_units(t)
    for cls, spellings in UNIT_CLASSES.items():
        if any(plain == plain_units(s) for s in spellings):
            return cls
    return None


def plain_units(text: str) -> str:
    """``text`` without what only its writing changes: ``W m**-2``, ``W m^-2`` and ``W  m-2``
    are ``W m-2``, and either micro sign is ``u``.  Units written differently in any other way
    stay apart."""
    t = " ".join(str(text).replace("**", "").replace("^", "").split())
    return _watt(t.replace("\u00b5", "u").replace("\u03bc", "u"))


def _shown(units: Optional[str]) -> str:
    return "no units" if units is None else units


def _class_of(head: str, name: str, text: str, required: str, role: Optional[str],
              source: str) -> None:
    """Refuse ``text`` (the units of ``name``, from ``source``) unless it is in ``required``."""
    fix = f"variables.{role}.units" if role else "the role's units: entry"
    if plain_units(text) in {plain_units(s) for s in ACCUMULATED_SPELLINGS}:
        raise ValueError(f"{head}: {name} is an accumulated energy ({text!r}, {source}); the "
                         f"module needs {required}: divide by the accumulation period before "
                         "use, or use the mean-rate parameter")
    cls = units_class(text)
    if cls is None and plain_units(text) in {plain_units(s) for s in STRESS_SPELLINGS}:
        raise ValueError(f"{head}: {name} is a stress or a pressure ({text!r}, {source}), no wind and no "
                         f"current; the module needs {required}, and KELP makes none from it")
    if cls is None:
        raise ValueError(f"{head}: {name} has the units {text!r} ({source}), not a spelling "
                         f"KELP knows; the module needs {required} (valid: "
                         f"{', '.join(UNIT_CLASSES[required])}); set {fix} when the field is "
                         f"in {required}")
    if cls != required:
        raise ValueError(f"{head}: {name} is in {text!r} ({source}, the class {cls}); the module "
                         f"needs {required}, and KELP converts no units")


def check_units(required: Optional[str], members: Sequence[Tuple[str, Optional[str]]],
                override: Optional[str], where: str, *, role: Optional[str] = None
                ) -> Optional[str]:
    """Check the units of one role of a stream; return the units text in effect.

    Parameters
    ----------
    required : str or None
        The units class the module needs (a key of :data:`UNIT_CLASSES`), or
        None when it names none.
    members : sequence of (str, str or None)
        ``(source name, units attribute)`` of every variable of the role (one
        for a plain role, the summed variables of a list role).
    override : str or None
        The role's ``units:`` entry.
    where : str
        The head of every message (``data.aux_streams.<name>``).
    role : str, optional
        The role, named in the messages.

    Returns
    -------
    str or None
        The override when set, else the members' common attribute (stripped);
        None when neither exists.

    Raises
    ------
    ValueError
        Without an override: members whose attributes differ (by more than
        their writing, :func:`plain_units`), whatever ``required`` is.  With ``required``: no units
        at all, a spelling outside the table, another class, an accumulated
        energy (``J m-2``).

    Warns
    -----
    UserWarning
        An override that differs from a member's attribute (it wins).
    """
    head = f"{where}: variables.{role}" if role else where
    texts = [(str(n), None if u is None else str(u).strip()) for n, u in members]
    if override is None:
        if texts:
            a, ua = texts[0]
            for b, ub in texts[1:]:
                if ub != ua and (ua is None or ub is None
                                 or plain_units(ub) != plain_units(ua)):
                    raise ValueError(
                        f"{where}: the variables of role {role} carry different units — {a} "
                        f"({_shown(ua)}) and {b} ({_shown(ub)}); give the role one units: "
                        "entry or split it")
        in_effect = texts[0][1] if texts else None
    else:
        in_effect = str(override).strip()
        for n, u in texts:
            if u is not None and plain_units(u) != plain_units(in_effect):
                warnings.warn(f"{head}: the units: entry {in_effect!r} wins over the units "
                              f"attribute {u!r} of {n}", UserWarning, stacklevel=2)
    if required is None:
        return in_effect
    if required not in UNIT_CLASSES:
        raise ValueError(f"{head}: the units class {required!r} is not known; valid: "
                         f"{', '.join(UNIT_CLASSES)}")
    if override is not None:
        _class_of(head, "the role", in_effect, required, role, "its units: entry")
        return in_effect
    if in_effect is None:
        fix = f"variables.{role}.units" if role else "the role's units: entry"
        name = texts[0][0] if texts else "the variable"
        raise ValueError(f"{head}: {name} has no units attribute and the module needs "
                         f"{required}; set {fix}")
    _class_of(head, texts[0][0], in_effect, required, role, "its units attribute")
    return in_effect
