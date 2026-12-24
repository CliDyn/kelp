"""An oil record: one JSON file in the schema of the ``adios_db`` package (NOAA), and the numbers
the oil module derives from it.

:func:`read_record` reads the file, :func:`derive` applies the rules of ``adios_db`` 1.2.7 to its
content.  Temperatures ``T`` are in K below, a 15 at a symbol means 15 degC (288.15 K):

- density ``rho(T) = a + b T``, the least-squares line of the densities (9a); with densities at
  one temperature only, the line through them with the slope ``adios_db`` takes there
  (:func:`default_density_slope`);
- viscosity ``nu(T) = A exp(k/T)``, the least-squares line of ``ln nu`` over ``1/T`` (9b), from the
  kinematic viscosities, or from the dynamic ones divided by (9a) where the record lists more of
  those; their mean per temperature has to fall with temperature; with viscosities at one
  temperature only, ``k`` from the density and the product type (:data:`KVIS_SLOPES`);
- ``rho15``, interpolated between the densities, and ``mu15 = rho15 nu(288.15 K)`` (9c);
- ``y_max``, the largest water content of an emulsion: the largest measured one of a stable,
  mesostable or entrained emulsion, else for crude oil and bitumen a correlation with ``mu15``,
  else 0 (9d);
- ``f_bull``, the evaporated fraction at which an emulsion can form: the smallest one of a
  measured stable or mesostable emulsion, else for crude oil and bitumen correlations with the
  metals, the asphaltenes and the API gravity, else 1 (9e);
- ``sigma_ow``, the oil-seawater tension nearest to 15 degC (at a tie that of the lower
  temperature), else the oil-water one, else a correlation with the API gravity (9f);
- ``pct_d``, the percentage of the mass distilled at 180 degC, interpolated between the cuts (9g);
- ``fractions``, seven volatile fractions of equal width in the boiling point and the residue that
  does not evaporate, from the cuts by mass or by volume (:func:`record_fractions`).

Two rules differ from ``adios_db``: ``y_max`` is never below 0, and the boiling fractions have edges
of their own.  Every refusal is a
``ValueError`` that names the record and the field.  A measurement without a value is left out, as
in ``adios_db``; a record without a pour point has ``pour_c = nan``.

The record is read as measured: a value in a unit that is not in :data:`UNIT_FACTORS` is refused,
not guessed.  The spellings are those of the ADIOS Oil Database.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["Fractions", "OilRecord", "UNIT_FACTORS", "derive", "read_record", "record_fractions"]

#: quantity -> unit in the record -> factor to the unit used here: kg m-3, m2 s-1, Pa s, N m-1, a
#: fraction, mg kg-1
UNIT_FACTORS: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "density": MappingProxyType({"kg/m^3": 1.0, "g/cm^3": 1000.0, "g/cm\u00b3": 1000.0,
                                 "g/mL": 1000.0}),
    "kinematic viscosity": MappingProxyType({"cSt": 1e-6, "mm^2/s": 1e-6, "m^2/s": 1.0}),
    "dynamic viscosity": MappingProxyType({"cP": 1e-3, "mPa.s": 1e-3, "mPa s": 1e-3, "mPas": 1e-3,
                                           "Pa.s": 1.0, "Pa s": 1.0, "kg/(m s)": 1.0}),
    "tension": MappingProxyType({"N/m": 1.0, "mN/m": 1e-3, "dyne/cm": 1e-3}),
    "fraction": MappingProxyType({"fraction": 1.0, "1": 1.0, "%": 0.01}),
    "metal": MappingProxyType({"ppm": 1.0, "mg/kg": 1.0, "\u00b5g/g": 1.0, "\u03bcg/g": 1.0}),
})
ZERO_CELSIUS = 273.15       # K
#: the units of a temperature -> degC
_TO_CELSIUS = MappingProxyType({
    "C": lambda t: t,
    "K": lambda t: t - ZERO_CELSIUS,
    "F": lambda t: (t - 32.0) / 1.8,
})
T15_K = 288.15
#: degC: the temperature of the distilled mass in the evaporation law of Fingas
T_CUT = 180.0
#: K: the lowest edge of the boiling fractions, the highest place of the first edge, and the highest
#: edge; oil that boils above it does not evaporate
TB_LOW, TB_LOW_MAX, TB_HIGH = 266.0, 640.0, 650.0
#: K, the least width of the seven fractions together
TB_SPAN_MIN = 10.0
N_FRACTIONS = 7
#: the product types with the correlations of crude oil
CRUDE_TYPES = ("Crude Oil NOS", "Bitumen Blend")

#: product type -> ``(slope, intercept, least value)`` of ``k = slope rho15 + intercept`` in K, the
#: temperature coefficient of a viscosity measured at one temperature: the fits of ``adios_db`` to
#: the oils of the database (``computation/physical_properties.py``, 2025-09-19), as given there
KVIS_SLOPES: Mapping[str, Tuple[float, float, float]] = MappingProxyType({
    "Bio-fuel Oil": (-35.38083731539273, 33221.861943825446, 1864.6319412651287),
    "Bitumen Blend": (57.0098013105482, -46883.25794309046, 4975.3797142363555),
    "Condensate": (113.85627373625817, -80982.84503070948, 578.8245147092716),
    "Crude Oil NOS": (23.991510744131457, -15357.265090333929, 148.70771832267968),
    "Dielectric Oil": (14.291295675366111, -8598.1815248434, 3287.232879657373),
    "Distillate Fuel Oil": (46.447713038535895, -35221.68741027304, 19.364150795627832),
    "Lube Oil": (0.0, 4806.966168072863, 4806.966168072863),
    "Residual Fuel Oil": (73.48177044619234, -59654.198920653376, 7963.306900940253),
    "Solvent": (0.0, 2389.0485403857015, 2389.0485403857015),
    "Tight Oil": (23.991510744131457, -15357.265090333929, 148.70771832267968),
})

#: ``(value, degC)`` of one measurement
Point = Tuple[float, float]


class Fractions(NamedTuple):
    """The oil by boiling point: seven volatile fractions and the residue."""
    tb_0: float                 # K, the boiling point of the first fraction (the middle of its bin)
    tb_step: float              # K, from one fraction to the next: tb_i = tb_0 + i tb_step
    w: Tuple[float, ...]        # the mass of the seven fractions over that of the oil
    w_res: float                # the same of the residue, 1 - sum(w)
    last_c: float               # degC of the last distillation cut
    complete: bool              # the last cut is 100 %

    @property
    def high_c(self) -> float:
        """degC of the upper edge of the last fraction."""
        return self.tb_0 + (N_FRACTIONS - 0.5) * self.tb_step - ZERO_CELSIUS


@dataclass(frozen=True)
class OilRecord:
    """The numbers of an oil record (SI units; temperatures of the fits in K)."""
    name: str                   # the file name
    sha256: str                 # of the bytes of the file
    product_type: str
    api: float                  # API gravity, degrees
    rho_a: float                # rho(T) = rho_a + rho_b T, kg m-3
    rho_b: float
    nu_a: float                 # nu(T) = nu_a exp(nu_k / T), m2 s-1
    nu_k: float
    rho15: float                # kg m-3
    mu15: float                 # Pa s
    sigma_ow: float             # N m-1
    sigma_ow_source: str        # oil-seawater | oil-water | correlation
    y_max: float
    y_max_source: str           # emulsion | correlation | product_type
    f_bull: Optional[float]     # None where it was not asked for
    f_bull_source: Optional[str]    # emulsion | correlation | product_type
    pour_c: float               # degC, nan where the record gives none
    pct_d: Optional[float]      # %, None where it was not asked for
    cuts_type: Optional[str]    # as the record writes it
    rho_b_source: str = "densities"     # densities | default (measured at one temperature)
    nu_k_source: str = "viscosities"    # viscosities | default (measured at one temperature)
    fractions: Optional[Fractions] = None   # None where it was not asked for


# --- the fields of the file -------------------------------------------------------------------

def _object(node, path: str) -> Mapping[str, Any]:
    """The JSON object at ``path``; an empty one where the record has none."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{path} is no JSON object")
    return node


def _items(node, path: str) -> List[Mapping[str, Any]]:
    """The objects of the JSON list at ``path``; none where the record has no such list."""
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{path} is no JSON list")
    return [_object(item, f"{path}[{i}]") for i, item in enumerate(node)]


def _finite(value, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"{path} {value!r}; valid: a finite number")
    return float(value)


def _unit(node: Mapping[str, Any], path: str, valid) -> Any:
    """The entry of ``valid`` for the unit of the measurement ``node``."""
    unit = node.get("unit")
    if unit not in tuple(valid):
        raise ValueError(f"{path}.unit {unit!r}; valid: {', '.join(valid)}")
    return valid[unit]


def _measured(node, path: str, quantity: str) -> float:
    """The measurement ``{"value": ..., "unit": ...}`` at ``path`` in the unit used here."""
    node = _object(node, path)
    value = _finite(node.get("value"), f"{path}.value")
    return value * _unit(node, path, UNIT_FACTORS[quantity])


def _celsius(node, path: str, key: str = "value") -> float:
    """The temperature at ``path`` in degC."""
    node = _object(node, path)
    value = _finite(node.get(key), f"{path}.{key}")
    celsius = _unit(node, path, _TO_CELSIUS)(value)
    if celsius <= -ZERO_CELSIUS:
        raise ValueError(f"{path}.{key} {value:g} {node['unit']}; valid: a temperature above "
                         "absolute zero")
    return celsius


def _points(properties: Mapping[str, Any], block: str, item: str, quantity: str) -> List[Point]:
    """The measurements of the list ``block`` with their reference temperatures; an entry whose
    measurement has no value is left out."""
    return [(_measured(row.get(item), f"{block}[{i}].{item}", quantity),
             _celsius(row.get("ref_temp"), f"{block}[{i}].ref_temp"))
            for i, row in enumerate(_items(properties.get(block), block))
            if _object(row.get(item), f"{block}[{i}].{item}").get("value") is not None]


def _pour_point(properties: Mapping[str, Any]) -> float:
    """degC; the upper bound where the record gives the pour point as a range, the lower one where it
    gives that alone, nan where it gives none (the pour point is only counted, never used in a
    rate)."""
    path = "pour_point.measurement"
    node = _object(_object(properties.get("pour_point"), "pour_point").get("measurement"), path)
    for key in ("value", "max_value", "min_value"):
        if node.get(key) is not None:
            return _celsius(node, path, key)
    return math.nan


def _metal(sample: Mapping[str, Any], name: str) -> float:
    """mg kg-1 of the metal ``name`` (in any case of letters), 0 where the record has none."""
    for i, row in enumerate(_items(sample.get("bulk_composition"), "bulk_composition")):
        given = _object(row.get("measurement"), f"bulk_composition[{i}].measurement")
        if str(row.get("name")).lower() == name and given.get("value") is not None:
            return _measured(row.get("measurement"), f"bulk_composition[{i}].measurement", "metal")
    return 0.0


#: ``(fraction evaporated, visual stability, water content)``, None where the record has no value
Emulsion = Tuple[Optional[float], str, Optional[float]]


def _emulsions(samples: Sequence[Mapping[str, Any]]) -> List[Emulsion]:
    """The emulsions of a known stability in every sub-sample.  The first sub-sample is the fresh
    oil: nothing has evaporated where it gives no fraction."""
    out: List[Emulsion] = []
    for k, sample in enumerate(samples):
        at = f"sub_samples[{k}]"
        behaviour = _object(sample.get("environmental_behavior"), f"{at}.environmental_behavior")
        for i, row in enumerate(_items(behaviour.get("emulsions"), f"{at}.emulsions")):
            stability = row.get("visual_stability")
            if stability not in ("Stable", "Mesostable", "Entrained"):
                continue
            gone = _object(sample.get("metadata"), f"{at}.metadata").get("fraction_evaporated")
            fraction = 0.0 if k == 0 else None
            if gone is not None:
                fraction = _measured(gone, f"{at}.metadata.fraction_evaporated", "fraction")
            water = row.get("water_content")
            if water is not None:
                water = _measured(water, f"{at}.emulsions[{i}].water_content", "fraction")
            out.append((fraction, stability, water))
    return out


# --- the rules ----------------------------------------------------------------------------------

_NO_RECORD = "rho_kgm3, mu_pas and sigma_ow without a record"


def _temperatures(points: Sequence[Point], what: str) -> int:
    """The number of distinct temperatures of ``points``, at least one."""
    n = len({t for _value, t in points})
    if n == 0:
        raise ValueError(f"no {what}; valid: a record with a {what}, or {_NO_RECORD}")
    return n


def default_density_slope(rho: float, temp_c: float) -> float:
    """``d rho / d T`` in kg m-3 K-1 of an oil measured at one temperature, by the rule of
    ``adios_db``: -0.9 for a light oil (below 875 kg m-3) and -0.8 for a heavier one measured within
    5 K of 15 degC, -0.85 at another temperature.  (``adios_db`` writes 0.0009, 0.0008 and 0.00085,
    the values in g cm-3 K-1, and adds them to densities in kg m-3.)"""
    if abs(temp_c + ZERO_CELSIUS - T15_K) < 5.0:
        return -0.9 if rho < 875.0 else -0.8
    return -0.85


def _line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """``(intercept, slope)`` of the least-squares line."""
    (a, b), *_ = np.linalg.lstsq(np.c_[np.ones_like(x), x], y, rcond=None)
    return float(a), float(b)


def _means(points: Sequence[Point]) -> List[Point]:
    """The mean of the measurements of each temperature, by temperature."""
    out = []
    for t, group in itertools.groupby(sorted(points, key=lambda p: p[1]), key=lambda p: p[1]):
        values = [value for value, _t in group]
        out.append((math.fsum(values) / len(values), t))
    return out


def record_density_fit(densities: Sequence[Point]) -> Tuple[float, float]:
    """``(a, b)`` of ``rho = a + b T`` (Eq. 9a); from densities at one temperature with
    :func:`default_density_slope`."""
    if _temperatures(densities, "density") == 1:
        rho, t = _means(densities)[0]
        slope = default_density_slope(rho, t)
        return rho - slope * (t + ZERO_CELSIUS), slope
    return _line(np.array([t + ZERO_CELSIUS for _rho, t in densities]),
                 np.array([rho for rho, _t in densities]))


def record_density_at(densities: Sequence[Point], temp_k: float, slope: float) -> float:
    """The density at ``temp_k``: interpolated between the measurements, with ``slope`` outside
    them (Eq. 9c); several measurements at one temperature count with their mean."""
    ordered = _means(densities)
    t = np.array([p[1] + ZERO_CELSIUS for p in ordered])
    rho = np.array([p[0] for p in ordered])
    nearest = 0 if temp_k < t[0] else -1
    if t[0] <= temp_k <= t[-1]:
        return float(np.interp(temp_k, t, rho))
    return float(rho[nearest] + slope * (temp_k - t[nearest]))


def default_kvis_slope(rho15: float, product_type: str) -> float:
    """``k`` in K of ``nu = A exp(k/T)`` of an oil measured at one temperature (:data:`KVIS_SLOPES`)."""
    if product_type not in KVIS_SLOPES:
        raise ValueError(f"viscosities at one temperature only, and no usual fall with temperature is "
                         f"known for the product type {product_type!r}; valid: a record with "
                         f"viscosities at two temperatures, or {_NO_RECORD}")
    slope, intercept, least = KVIS_SLOPES[product_type]
    return max(slope * rho15 + intercept, least)


def record_kvis_fit(viscosities: Sequence[Point], rho15: float,
                    product_type: str) -> Tuple[float, float]:
    """``(A, k)`` of ``nu = A exp(k/T)`` (Eq. 9b) from kinematic viscosities in m2 s-1.  The line
    is fitted through every measurement; the mean of the measurements of a temperature has to fall
    from each temperature to the next.  From viscosities at one temperature: their mean, with
    :func:`default_kvis_slope`."""
    if _temperatures(viscosities, "viscosity") == 1:
        nu, t = _means(viscosities)[0]
        k = default_kvis_slope(rho15, product_type)
        return nu * math.exp(-k / (t + ZERO_CELSIUS)), k
    # by temperature, and at one temperature by value: the order of the file does not count
    ordered = sorted(viscosities, key=lambda p: (p[1], -p[0]))
    means = _means(ordered)
    for (nu, t), (nu_next, t_next) in zip(means, means[1:]):
        if nu_next >= nu:
            raise ValueError(f"the viscosity does not decrease from {t:g} to {t_next:g} degC; "
                             "valid: a record whose viscosities decrease with temperature, or "
                             "rho_kgm3, mu_pas and sigma_ow without a record")
    ln_a, k = _line(np.array([1.0 / (t + ZERO_CELSIUS) for _nu, t in ordered]),
                    np.log([nu for nu, _t in ordered]))
    return math.exp(ln_a), k


def record_sigma_ow(seawater: Sequence[Point], water: Sequence[Point],
                    api: float) -> Tuple[float, str]:
    """The interfacial tension and where it comes from (Eq. 9f)."""
    for points, source in ((seawater, "oil-seawater"), (water, "oil-water")):
        if points:
            # rounded: two temperatures as far from 15 degC differ by rounding errors alone
            return min(points, key=lambda p: (round(abs(p[1] - 15.0), 9), p[1]))[0], source
    return 0.001 * (39.0 - 0.2571 * api), "correlation"


def record_y_max(product_type: str, emulsions: Sequence[Emulsion],
                 mu15: float) -> Tuple[float, str]:
    """The largest water content and where it comes from (Eq. 9d)."""
    measured = [water for _f, _stability, water in emulsions if water is not None]
    if measured:
        return max(measured), "emulsion"
    if product_type not in CRUDE_TYPES:
        return 0.0, "product_type"
    if mu15 <= 0.05:
        return 0.9, "correlation"
    return max(0.9 - 0.0952 * math.log(mu15 / 0.05), 0.0), "correlation"


def _clip(x: float, low: float, high: float) -> float:
    return min(max(x, low), high)


def record_f_bull(product_type: str, api: float, asphaltenes: float, nickel: float,
                  vanadium: float, emulsions: Sequence[Emulsion]) -> Tuple[float, str]:
    """The evaporated fraction at the onset of an emulsion and where it comes from (Eq. 9e)."""
    measured = [f for f, stability, _water in emulsions
                if stability in ("Stable", "Mesostable") and f is not None]
    if measured:
        return min(measured), "emulsion"
    if product_type not in CRUDE_TYPES:
        return 1.0, "product_type"
    if api <= 0.0:
        raise ValueError(f"metadata.API {api:g}; the correlation for the onset of an emulsion needs "
                         "an API gravity above 0; valid: set oil.f_bull, or a record with a "
                         "measured emulsion")
    if nickel > 0.0 and vanadium > 0.0 and nickel + vanadium > 15.0:
        b0 = 0.0
    elif asphaltenes > 0.0:
        b0 = _clip(0.20219 - 0.168 * math.log10(asphaltenes), 0.0, 0.303)
    elif api < 26.0:
        b0 = 0.08
    elif api > 50.0:
        b0 = 0.303
    else:
        b0 = -1.038 - 0.78935 * math.log10(1.0 / api)
    boiling = 532.98 - 3.1295 * api
    b1 = _clip((483.0 - boiling) / (1356.7 - 247.36 * math.log(api)), 0.0, 0.4)
    return 0.5 * (b0 + b1), "correlation"


def _curve(cuts: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """``(degC, distilled fraction)`` of the cuts, by temperature."""
    points = sorted((_celsius(cut.get("vapor_temp"), f"distillation_data.cuts[{i}].vapor_temp"),
                     _measured(cut.get("fraction"), f"distillation_data.cuts[{i}].fraction",
                               "fraction")) for i, cut in enumerate(cuts))
    t, fraction = (np.array(column) for column in zip(*points))
    return t, fraction


def record_pct_d(distillation: Mapping[str, Any]) -> float:
    """The percentage of the mass distilled at 180 degC (Eq. 9g).  Outside the cuts it is known
    only where nothing has distilled at the first cut or everything at the last one."""
    fix = "valid: set oil.pct_d"
    kind = distillation.get("type")
    cuts = _items(distillation.get("cuts"), "distillation_data.cuts")
    if not cuts:
        raise ValueError(f"no distillation cuts; {fix}")
    if str(kind).lower() == "volume fraction":
        raise ValueError("the distillation cuts are by volume; Fingas's %D is by mass; " + fix)
    if str(kind).lower() != "mass fraction":
        raise ValueError(f"distillation_data.type {kind!r}; valid: mass fraction, or set "
                         "oil.pct_d")
    t, fraction = _curve(cuts)
    if T_CUT < t[0]:
        if fraction[0] == 0.0:
            return 0.0
        raise ValueError(f"180 degC lies below the first distillation cut ({t[0]:g} degC); {fix}")
    if T_CUT > t[-1]:
        if fraction[-1] == 1.0:
            return 100.0
        raise ValueError(f"180 degC lies above the last distillation cut ({t[-1]:g} degC); {fix}")
    return float(100.0 * np.interp(T_CUT, t, fraction))


def record_fractions(distillation: Mapping[str, Any]) -> Fractions:
    """The seven boiling fractions and the residue of a distillation curve.

    The curve starts on the line through its first two cuts, where nothing has distilled (at the
    first cut where its fraction is 0 or that of the second).  The seven bins have equal widths
    between that start, within 266 to 640 K, and the last cut, at least 10 K above and at most
    650 K; the boiling point of a fraction is the middle of its bin.  The first bin also takes what
    boils below it.  The residue is everything above the last bin, with what the record did not
    distil.
    Cuts by volume become masses with the densities of the fractions
    (:func:`kelp.modules.oil.fraction_density`)."""
    # the functions of a kernel lie in the module of the kernel, which imports this one
    from kelp.modules.oil import RESIDUE_DENSITY, fraction_density
    fix = "valid: another oil.evaporation, or a record with "
    kind = str(distillation.get("type")).lower()
    cuts = _items(distillation.get("cuts"), "distillation_data.cuts")
    if len(cuts) < 2:
        raise ValueError(("one distillation cut" if cuts else "no distillation cuts")
                         + f"; {fix}at least two")
    if kind not in ("mass fraction", "volume fraction"):
        raise ValueError(f"distillation_data.type {distillation.get('type')!r}; {fix}a mass "
                         "fraction or a volume fraction")
    t, fraction = _curve(cuts)
    outside = np.flatnonzero((fraction < 0.0) | (fraction > 1.0))
    if outside.size:
        i = int(outside[0])
        raise ValueError(f"distillation_data.cuts: the fraction {fraction[i]:g} at {t[i]:g} degC; "
                         f"{fix}fractions from 0 to 1")
    falls = np.flatnonzero(np.diff(fraction) < 0.0)
    if falls.size:
        i = int(falls[0])
        raise ValueError(f"distillation_data.cuts: the distilled fraction falls from "
                         f"{fraction[i]:g} at {t[i]:g} degC to {fraction[i + 1]:g} at "
                         f"{t[i + 1]:g} degC; {fix}fractions that grow with temperature")
    tb, last = t + ZERO_CELSIUS, float(fraction[-1])
    start = float(tb[0])
    if fraction[0] > 0.0:
        if fraction[1] > fraction[0]:
            start -= float(fraction[0] * (tb[1] - tb[0]) / (fraction[1] - fraction[0]))
        tb, fraction = np.r_[start, tb], np.r_[0.0, fraction]
    low = _clip(start, TB_LOW, TB_LOW_MAX)
    high = _clip(float(tb[-1]), low + TB_SPAN_MIN, TB_HIGH)
    step = (high - low) / N_FRACTIONS
    upper = np.array([low + i * step for i in range(1, N_FRACTIONS)] + [high])
    parts = np.diff(np.r_[0.0, np.interp(upper, tb, fraction, left=0.0, right=last), 1.0])
    if kind == "volume fraction":
        parts = parts * ([fraction_density(low + (i + 0.5) * step) for i in range(N_FRACTIONS)]
                         + [RESIDUE_DENSITY])
        parts = parts / math.fsum(parts)
    return Fractions(tb_0=low + 0.5 * step, tb_step=step,
                     w=tuple(float(x) for x in parts[:-1]), w_res=float(parts[-1]),
                     last_c=float(t[-1]), complete=last == 1.0)


def _viscosities(properties: Mapping[str, Any], rho_a: float, rho_b: float) -> List[Point]:
    """The kinematic viscosities, or the dynamic ones over the density of Eq. 9a where the record
    has more of those (the choice of ``adios_db``); the list not chosen is not read."""
    n = {kind: sum(_object(row.get("viscosity"), f"{kind}_viscosities[{i}].viscosity").get("value")
                   is not None for i, row in enumerate(_items(properties.get(f"{kind}_viscosities"),
                                                              f"{kind}_viscosities")))
         for kind in ("kinematic", "dynamic")}
    kind = "kinematic" if n["kinematic"] >= n["dynamic"] else "dynamic"
    block = f"{kind}_viscosities"
    points = _points(properties, block, "viscosity", f"{kind} viscosity")
    for i, (value, _t) in enumerate(points):
        if value <= 0.0:
            raise ValueError(f"{block}[{i}].viscosity {value:g}; valid: a viscosity above 0")
    if kind == "kinematic":
        return points
    out = []
    for i, (mu, t) in enumerate(points):
        rho = rho_a + rho_b * (t + ZERO_CELSIUS)
        if rho <= 0.0:
            raise ValueError(f"{block}[{i}].ref_temp: the fitted density at {t:g} degC is "
                             f"{rho:g} kg m-3; valid: densities whose line is above 0 there")
        out.append((mu / rho, t))
    return out


def derive(raw: Mapping[str, Any], *, name: str = "", sha256: str = "",
           with_pct_d: bool = True, with_f_bull: bool = True,
           with_fractions: bool = False) -> OilRecord:
    """The numbers of the record ``raw`` (the parsed JSON).

    ``with_pct_d=False`` leaves the distillation cuts unread: a run with its own ``pct_d``, or with
    another evaporation law, takes a record whatever its cuts are.  ``with_f_bull=False`` leaves
    ``f_bull`` out: a run with its own ``f_bull`` takes a record that gives no onset.
    ``with_fractions=True`` reads the boiling fractions from the cuts."""
    try:
        return _derive(_object(raw, "the file"), name, sha256, with_pct_d, with_f_bull,
                       with_fractions)
    except ValueError as exc:
        raise ValueError(f"record {name}: {exc}") from None


def _derive(raw: Mapping[str, Any], name: str, sha256: str, with_pct_d: bool,
            with_f_bull: bool, with_fractions: bool) -> OilRecord:
    metadata = _object(raw.get("metadata"), "metadata")
    product_type = metadata.get("product_type")
    if not isinstance(product_type, str) or not product_type:
        raise ValueError(f"metadata.product_type {product_type!r}; valid: the product type of "
                         "the oil, e.g. Crude Oil NOS")
    api = _finite(metadata.get("API"), "metadata.API")
    samples = _items(raw.get("sub_samples"), "sub_samples")
    fresh = samples[0] if samples else {}
    properties = _object(fresh.get("physical_properties"), "physical_properties")

    densities = _points(properties, "densities", "density", "density")
    rho_a, rho_b = record_density_fit(densities)
    rho15 = record_density_at(densities, T15_K, rho_b)
    viscosities = _viscosities(properties, rho_a, rho_b)
    nu_a, nu_k = record_kvis_fit(viscosities, rho15, product_type)
    mu15 = rho15 * nu_a * math.exp(nu_k / T15_K)
    sigma_ow, sigma_ow_source = record_sigma_ow(
        *(_points(properties, f"interfacial_tension_{water}", "tension", "tension")
          for water in ("seawater", "water")), api)
    emulsions = _emulsions(samples)
    y_max, y_max_source = record_y_max(product_type, emulsions, mu15)
    f_bull = f_bull_source = None
    if with_f_bull:
        asphaltenes = _object(fresh.get("SARA"), "SARA").get("asphaltenes")
        if _object(asphaltenes, "SARA.asphaltenes").get("value") is None:
            asphaltenes = None
        f_bull, f_bull_source = record_f_bull(
            product_type, api,
            0.0 if asphaltenes is None else _measured(asphaltenes, "SARA.asphaltenes",
                                                      "fraction"),
            _metal(fresh, "nickel"), _metal(fresh, "vanadium"), emulsions)
    distillation = _object(fresh.get("distillation_data"), "distillation_data")
    return OilRecord(
        name=name, sha256=sha256, product_type=product_type, api=api, rho_a=rho_a, rho_b=rho_b,
        nu_a=nu_a, nu_k=nu_k, rho15=rho15, mu15=mu15, sigma_ow=sigma_ow,
        sigma_ow_source=sigma_ow_source, y_max=y_max, y_max_source=y_max_source, f_bull=f_bull,
        f_bull_source=f_bull_source, pour_c=_pour_point(properties),
        pct_d=record_pct_d(distillation) if with_pct_d else None,
        cuts_type=distillation.get("type"),
        rho_b_source="default" if len({t for _v, t in densities}) == 1 else "densities",
        nu_k_source="default" if len({t for _v, t in viscosities}) == 1 else "viscosities",
        fractions=record_fractions(distillation) if with_fractions else None)


def read_record(path: Union[str, Path], *, with_pct_d: bool = True,
                with_f_bull: bool = True, with_fractions: bool = False) -> OilRecord:
    """The numbers of the record file at ``path`` (``~`` expanded; a relative path is taken from
    the working folder), with the file's name and the SHA-256 of its bytes; ``with_pct_d``,
    ``with_f_bull`` and ``with_fractions`` as in :func:`derive`."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"record {path}: no such file")
    data = path.read_bytes()
    try:
        raw = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"record {path.name}: no JSON file ({exc})") from None
    return derive(raw, name=path.name, sha256=hashlib.sha256(data).hexdigest(),
                  with_pct_d=with_pct_d, with_f_bull=with_f_bull, with_fractions=with_fractions)
