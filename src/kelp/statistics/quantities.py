"""The fixed-point rule of the sampled quantities.

A quantity ``x`` enters an integer sum as ``I(x) = rint(x / quantum)``
(half to even, in float64).  Its integer bound is ``i_max = int(rint(max /
quantum))``, and a sample is within its bound when ``|I(x)| <= i_max``.  The
bound is tested in float64 BEFORE the cast to int64, so a sample whose
``x / quantum`` does not fit int64 (or overflows to infinity) is beyond its
bound and never wraps; ``i_max`` must stay below ``2**53``, so that this
float64 test is exact.

The built-in quantities and their defaults:

=====================  =========  ==============  ==================  ==========
quantity               units      quantum         max                 runs
=====================  =========  ==============  ==================  ==========
``u``, ``v``           m s-1      1e-3            6                   all
``w`` (positive down)  m s-1      2e-6            1e-2                3-D
``z``                  m          2               12000               3-D
``dx``, ``dy``         m          100             5.0e7               all
``separation``         m          100             2.1e7               all
``age``                steps      1               the scope's steps   all
``u_eddy``, ``v_eddy`` m s-1      that of u, v    twice that of u, v  all
=====================  =========  ==============  ==================  ==========

``statistics.quantities`` may set the quantum and the max of ``u``, ``v``,
``w``, ``z``, ``dx``, ``dy``, ``separation`` and the max of ``u_eddy``,
``v_eddy`` (whose quantum is the one of ``u``, ``v``: the eddy velocity
``I(u) - I(u_ref)`` is then exact); a scalar of ``statistics.variables``, a
derived scalar of ``statistics.derived`` or a field of ``statistics.fields``
used by ``age_moments`` is a quantity when its entry sets both.

The bound of a change of a quantity ``p`` -- ``change_<p>`` of a
``field_events`` item's ``change_sums`` and ``delta_<name>`` of a ``sums``
item -- takes the quantum of ``p`` (a difference of two rounded samples is
then exact) and the max of its own entry, by default twice the max of ``p``;
:func:`quantum_parent` names the quantity whose quantum it follows.

The module imports NumPy alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

__all__ = ["Quantity", "I_MAX_LIMIT", "EDDY_COMPONENT", "quantum_parent", "resolve_quantities",
           "i_max_of", "rounded", "integer_samples"]

#: ``i_max`` must stay below this, so every bound test in float64 is exact.
I_MAX_LIMIT = 2 ** 53
#: The component whose quantum an eddy velocity takes (and whose key sets it).
EDDY_COMPONENT: Mapping[str, str] = {"u_eddy": "u", "v_eddy": "v"}
#: ``(quantum, max, units)`` of the built-in quantities with a configurable quantum.
_DEFAULTS: Mapping[str, Tuple[float, float, str]] = {
    "u": (1e-3, 6.0, "m s-1"),
    "v": (1e-3, 6.0, "m s-1"),
    "w": (2e-6, 1e-2, "m s-1"),
    "z": (2.0, 12000.0, "m"),
    "dx": (100.0, 5.0e7, "m"),
    "dy": (100.0, 5.0e7, "m"),
    "separation": (100.0, 2.1e7, "m"),
}
_THREE_D_ONLY = ("w", "z")
#: The units of the derived scalars of ``statistics.derived``, by formula.
DERIVED_UNITS: Mapping[str, str] = {"sigma2_teos10": "kg m-3"}
#: The prefixes of the bounds of a change of a quantity.
CHANGE_PREFIXES: Tuple[str, ...] = ("change_", "delta_")


def quantum_parent(name: str) -> str:
    """The quantity whose quantum ``name`` takes.

    ``u_eddy`` -> ``u``, ``v_eddy`` -> ``v``, ``change_<p>`` -> ``<p>``,
    ``delta_<n>`` -> ``<n>``; every other name -> itself.

    Parameters
    ----------
    name : str
        A quantity name.

    Returns
    -------
    str
    """
    if name in EDDY_COMPONENT:
        return EDDY_COMPONENT[name]
    for prefix in CHANGE_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):]
    return name


def change_properties(item, three_d: bool) -> Tuple[str, ...]:
    """The properties of a ``field_events`` item's ``change_sums``: its
    ``log_properties`` and, in a 3-D run, ``z`` (``()`` without
    ``change_sums``)."""
    opts = getattr(item, "options", None) or {}
    if getattr(item, "type", None) != "field_events" or not opts.get("change_sums"):
        return ()
    props = tuple(opts.get("log_properties", ()) or ())
    return props + (("z",) if three_d else ())


@dataclass(frozen=True)
class Quantity:
    """The fixed-point rule of one quantity.

    Attributes
    ----------
    name : str
    units : str or None
        ``None``: a scalar whose dataset variable has no ``units`` attribute.
    quantum : float
        The integer sample is ``rint(x / quantum)``.
    max : float
        The largest absolute value within the bound.
    i_max : int
        ``int(rint(max / quantum))``, ``1 <= i_max < 2**53``.
    """
    name: str
    units: Optional[str]
    quantum: float
    max: float
    i_max: int


def i_max_of(bound: float, quantum: float, key: str) -> int:
    """``int(rint(bound / quantum))``, refused outside ``1 <= i_max < 2**53``.

    Parameters
    ----------
    bound, quantum : float
        The max and the quantum of a quantity.
    key : str
        The dotted key the message starts with (``statistics.quantities.<q>``).

    Raises
    ------
    ValueError
        ``bound / quantum`` rounds to ``2**53`` or more (or is not finite),
        or rounds to 0.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = float(np.rint(float(bound) / float(quantum)))
    if not r < I_MAX_LIMIT:
        raise ValueError(
            f"{key}: max / quantum = {bound!r} / {quantum!r} rounds to {r:.17g}; max / quantum "
            "must stay below 2**53, so that every bound test is exact in float64; valid: a "
            "larger quantum or a smaller max, with max / quantum < 2**53")
    if r < 1.0:
        raise ValueError(
            f"{key}: max / quantum = {bound!r} / {quantum!r} rounds to 0, so no sample other "
            "than 0 would be within the bound; valid: max >= quantum")
    return int(r)


def resolve_quantities(stats, *, scope_steps: int, three_d: bool,
                       var_units: Optional[Mapping[str, str]] = None) -> Dict[str, Quantity]:
    """The quantities of a section with their quanta and bounds.

    In this order: ``u``, ``v``, ``w`` and ``z`` (3-D runs only), ``dx``,
    ``dy``, ``separation``, ``age`` (quantum 1, max ``scope_steps``), ``u_eddy``,
    ``v_eddy``
    (the quantum of ``u``, ``v``; max twice the max of ``u``, ``v`` unless the
    section sets it; left out when the section does not set it, no item lists
    it in its ``quantities`` and its default bound would reach ``2**53``),
    then every scalar of ``statistics.variables`` whose entry in
    ``statistics.quantities`` sets both its quantum and its max, in the
    listed order (units from ``var_units``), then every derived scalar of
    ``statistics.derived`` whose entry sets both (units of its formula),
    then every field of ``statistics.fields`` whose entry sets both (units
    ``None``), then ``change_<p>`` for every property ``p`` of every
    ``field_events`` item with ``change_sums`` (its ``log_properties``, and
    ``z`` in a 3-D run), then ``delta_<n>`` for every such quantity listed
    by a ``sums`` item, each in the order first met: the quantum and units
    of ``p`` (``n``), the max of its entry, by default twice the max of
    ``p``; one whose ``p`` is not a resolved quantity (``z`` of a 2-D run)
    is left out.

    Parameters
    ----------
    stats : StatisticsConfig
        The parsed section.
    scope_steps : int
        The steps of the headroom scope (the bound of ``age``).
    three_d : bool
        Whether the run is 3-D (``w`` and ``z`` exist).
    var_units : mapping, optional
        Scalar name -> the ``units`` attribute of its dataset variable.

    Returns
    -------
    dict
        Name -> :class:`Quantity`.

    Raises
    ------
    ValueError
        A quantity whose ``max / quantum`` rounds to ``2**53`` or more or to
        0 (the message starts with ``statistics.quantities.<q>``), or a
        scope of ``2**53`` steps or more (``statistics.headroom.steps``).
    """
    entries = dict(getattr(stats, "quantities", None) or {})
    units = dict(var_units or {})
    out: Dict[str, Quantity] = {}

    def put(name: str, quantum: float, bound: float, unit: Optional[str]) -> None:
        quantum, bound = float(quantum), float(bound)
        out[name] = Quantity(name, unit, quantum, bound,
                             i_max_of(bound, quantum, f"statistics.quantities.{name}"))

    for name, (q0, m0, unit) in _DEFAULTS.items():
        if name in _THREE_D_ONLY and not three_d:
            continue
        e = entries.get(name)
        put(name, q0 if e is None or e.quantum is None else e.quantum,
            m0 if e is None or e.max is None else e.max, unit)
    steps = int(scope_steps)
    if steps >= I_MAX_LIMIT:
        raise ValueError(
            f"statistics.headroom.steps: a scope of {steps} steps; the bound of age (the "
            "scope's steps) must stay below 2**53; valid: headroom.steps < 2**53")
    out["age"] = Quantity("age", "steps", 1.0, float(steps), steps)
    used = {str(q) for it in (getattr(stats, "items", ()) or ())
            for q in (getattr(it, "options", None) or {}).get("quantities", ()) or ()}
    for it in getattr(stats, "items", ()) or ():
        if getattr(it, "type", None) == "age_moments" and (
                getattr(it, "options", None) or {}).get("reference") is not None:
            used.update(EDDY_COMPONENT)
    for name, comp in EDDY_COMPONENT.items():
        c = out[comp]
        e = entries.get(name)
        bound = 2.0 * c.max if e is None or e.max is None else e.max
        if e is None and name not in used:
            with np.errstate(over="ignore", invalid="ignore"):
                r = float(np.rint(np.float64(bound) / np.float64(c.quantum)))
            if not r < I_MAX_LIMIT:
                continue                # unset and unused: left out, not refused for its bound
        put(name, c.quantum, bound, c.units)
    for name in getattr(stats, "variables", ()) or ():
        e = entries.get(name)
        if e is None or e.quantum is None or e.max is None:
            continue
        unit = units.get(name)
        put(name, e.quantum, e.max, None if unit is None else str(unit))
    for name, spec in (getattr(stats, "derived", None) or {}).items():
        e = entries.get(name)
        if e is None or e.quantum is None or e.max is None:
            continue
        put(name, e.quantum, e.max, DERIVED_UNITS.get(str(spec.get("formula"))))
    for name in getattr(stats, "fields", None) or ():
        if name in out:
            continue
        e = entries.get(name)
        if e is None or e.quantum is None or e.max is None:
            continue
        put(name, e.quantum, e.max, None)
    bounded = [f"change_{p}" for it in getattr(stats, "items", ()) or ()
               for p in change_properties(it, three_d)]
    bounded += [q for it in getattr(stats, "items", ()) or ()
                if getattr(it, "type", None) == "sums"
                for q in (getattr(it, "options", None) or {}).get("quantities", ()) or ()
                if str(q).startswith("delta_")]
    for name in dict.fromkeys(bounded):
        if name in out:
            continue
        parent = out.get(quantum_parent(name))
        if parent is None:
            continue
        e = entries.get(name)
        bound = 2.0 * parent.max if e is None or e.max is None else e.max
        put(name, parent.quantum, bound, parent.units)
    return out


def rounded(x: np.ndarray, q: Quantity) -> np.ndarray:
    """``rint(x / q.quantum)`` in float64 (half to even); NaN and infinity stay.

    Parameters
    ----------
    x : array_like
        Samples.
    q : Quantity

    Returns
    -------
    numpy.ndarray
        float64, the shape of ``x``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return np.rint(np.asarray(x, dtype=np.float64) / q.quantum)


def integer_samples(x: np.ndarray, q: Quantity) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The integer samples of ``x`` and their validity.

    ``r = rounded(x, q)``; ``finite = isfinite(x)``; ``beyond = finite and
    not |r| <= q.i_max``, tested in float64 before any cast (so also where
    ``x / quantum`` overflowed to infinity); ``I = r`` where finite and not
    beyond, else 0.

    Parameters
    ----------
    x : array_like
        Samples.
    q : Quantity

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, numpy.ndarray)
        ``I`` (int64), ``finite`` (bool) and ``beyond`` (bool), each the
        shape of ``x``.
    """
    xa = np.asarray(x, dtype=np.float64)
    r = rounded(xa, q)
    finite = np.isfinite(xa)
    with np.errstate(invalid="ignore"):
        beyond = finite & ~(np.abs(r) <= q.i_max)
    within = finite & ~beyond
    return np.where(within, r, 0.0).astype(np.int64), finite, beyond


def _eddy_samples(x: np.ndarray, ref: np.ndarray, ref_ok: np.ndarray, q: Quantity,
                  q_eddy: Quantity) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """:func:`integer_samples` of a velocity component less its reference.

    Parameters
    ----------
    x : numpy.ndarray
        Samples of the component (float64).
    ref, ref_ok : numpy.ndarray
        Integer reference value of each sample, in quanta of ``q``, and
        whether there is one.
    q, q_eddy : Quantity
        The component, whose quantum rounds ``x``, and the eddy quantity,
        whose ``i_max`` bounds the difference.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray)
        ``I``, ``finite`` and ``beyond`` as :func:`integer_samples`, and the
        eddy velocity itself (float64, for a refusal's text).
    """
    ref_f = ref.astype(np.float64)
    with np.errstate(invalid="ignore"):
        r = rounded(x, q) - ref_f
        finite = np.isfinite(x) & ref_ok
        beyond = finite & ~(np.abs(r) <= q_eddy.i_max)
    return (np.where(finite & ~beyond, r, 0.0).astype(np.int64), finite, beyond,
            x - ref_f * q.quantum)
