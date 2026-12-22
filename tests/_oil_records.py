"""Oil records for tests, in the JSON schema of the ``adios_db`` package (not collected).

Every oil here is invented: the names and the numbers describe no measured oil and come from no
record.  Between them they use every unit the reader takes and every rule it applies.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path


def _q(value, unit):
    return {"value": value, "unit": unit}


def _table(item, unit, rows, t_unit="C"):
    """``[(value, temperature), ...]`` as the list of measurements of ``item``."""
    return [{item: _q(value, unit), "ref_temp": _q(t, t_unit)} for value, t in rows]


def record(product_type="Crude Oil NOS", api=30.0, *, pour=(-10.0, "C"), densities, kinematic=(),
           dynamic=(), seawater=(), water=(), cuts=None, asphaltenes=None, metals=(),
           emulsions=()):
    """The JSON of a record.  ``emulsions``: ``(fraction evaporated, stability, water content)``,
    each with a sub-sample of its own after the fresh oil; ``cuts``: ``(type, unit of the
    fraction, unit of the temperature, [(fraction, temperature), ...])``."""
    physical = {"pour_point": {"measurement": _q(*pour)}, "densities": list(densities)}
    for name, rows in (("kinematic_viscosities", kinematic), ("dynamic_viscosities", dynamic),
                       ("interfacial_tension_seawater", seawater),
                       ("interfacial_tension_water", water)):
        if rows:
            physical[name] = list(rows)
    fresh = {"metadata": {"name": "Fresh Oil Sample"}, "physical_properties": physical}
    if cuts is not None:
        kind, f_unit, t_unit, rows = cuts
        fresh["distillation_data"] = {"type": kind, "cuts": [
            {"fraction": _q(f, f_unit), "vapor_temp": _q(t, t_unit)} for f, t in rows]}
    if asphaltenes is not None:
        fresh["SARA"] = {"method": "invented", "asphaltenes": _q(*asphaltenes)}
    if metals:
        fresh["bulk_composition"] = [{"name": "sulfur", "measurement": _q(1.0, "%")}] + [
            {"name": name, "measurement": _q(value, unit)} for name, value, unit in metals]
    weathered = [
        {"metadata": {"name": f"weathered {k}", "fraction_evaporated": _q(gone, "fraction")},
         "environmental_behavior": {"emulsions": [
             {"visual_stability": stability, "water_content": _q(100.0 * w, "%")}]}}
        for k, (gone, stability, w) in enumerate(emulsions)]
    return {"oil_id": "XX00000", "metadata": {"name": "invented", "API": api,
                                              "product_type": product_type},
            "sub_samples": [fresh] + weathered}


#: the invented oils
OILS = {
    "medium.json": record(
        api=27.4, pour=(-11.5, "C"),
        densities=_table("density", "kg/m^3", [(894.2, 2.0), (886.0, 14.0), (877.1, 27.0)]),
        kinematic=_table("viscosity", "cSt", [(131.0, 2.0), (52.5, 14.0), (24.8, 27.0)]),
        seawater=_table("tension", "N/m", [(0.0215, 18.0), (0.0255, 4.0), (0.0235, 12.0)]),
        water=_table("tension", "N/m", [(0.0305, 15.0)]),
        asphaltenes=(0.022, "fraction"), emulsions=[(0.15, "Unknown stability", 0.7)],
        cuts=("mass fraction", "fraction", "C",
              [(0.0, 35.0), (0.06, 110.0), (0.165, 172.0), (0.27, 228.0), (0.5, 380.0),
               (1.0, 690.0)])),
    "bitumen.json": record(
        "Bitumen Blend", 11.9, pour=(281.65, "K"),
        densities=_table("density", "g/cm^3", [(0.9934, 275.15), (0.9861, 288.15),
                                               (0.9789, 301.15)], "K"),
        kinematic=_table("viscosity", "m^2/s", [(4.1e-2, 275.15), (9.2e-3, 288.15),
                                                (2.5e-3, 301.15)], "K"),
        water=_table("tension", "mN/m", [(31.0, 278.15), (28.5, 293.15)], "K"),
        cuts=("Mass Fraction", "%", "K", [(0.0, 313.15), (3.0, 433.15), (9.0, 493.15),
                                          (60.0, 773.15)])),
    "light.json": record(
        api=38.6, pour=(-21.0, "C"),
        densities=_table("density", "kg/m^3", [(836.1, 1.0), (829.4, 11.0), (822.0, 21.0)]),
        kinematic=_table("viscosity", "mm^2/s", [(14.2, 1.0), (8.9, 11.0), (6.1, 21.0)]),
        asphaltenes=(1.3, "%"),
        emulsions=[(0.28, "Stable", 0.72), (0.19, "Mesostable", 0.55), (0.08, "Entrained", 0.81),
                   (0.02, "Unknown stability", 0.95)],
        cuts=("mass fraction", "fraction", "C", [(0.0, 60.0), (0.31, 180.0), (0.8, 400.0)])),
    "diesel.json": record(
        "Distillate Fuel Oil", 35.6, pour=(10.4, "F"),
        densities=_table("density", "kg/m^3", [(858.3, 32.0), (848.9, 59.0), (838.2, 86.0)], "F"),
        kinematic=_table("viscosity", "cSt", [(99.0, 32.0), (88.0, 59.0)], "F"),
        dynamic=_table("viscosity", "cP", [(9.6, 32.0), (5.3, 59.0), (3.2, 86.0)], "F"),
        seawater=_table("tension", "dyne/cm", [(17.5, 68.0)], "F"),
        cuts=("mass fraction", "fraction", "F", [(0.0, 401.0), (0.5, 500.0), (1.0, 700.0)])),
    "residual.json": record(
        "Residual Fuel Oil", 14.6, pour=(3.0, "C"),
        densities=_table("density", "kg/m^3", [(971.0, 20.0), (951.5, 50.0)]),
        dynamic=_table("viscosity", "Pa.s", [(3.7, 20.0), (0.295, 50.0)]),
        cuts=("mass fraction", "fraction", "C", [(0.01, 150.0), (0.07, 250.0), (0.7, 600.0)])),
    "condensate.json": record(
        "Condensate", 58.2, pour=(-62.0, "C"),
        densities=_table("density", "kg/m^3", [(748.6, 0.0), (735.2, 15.0), (721.9, 30.0)]),
        dynamic=_table("viscosity", "mPa.s", [(1.01, 0.0), (0.79, 15.0), (0.64, 30.0)]),
        cuts=("mass fraction", "%", "C", [(0.0, 20.0), (55.0, 90.0), (100.0, 171.0)])),
    "metals.json": record(
        api=52.5, pour=(-30.0, "C"),
        densities=_table("density", "kg/m^3", [(775.5, 5.0), (767.0, 15.0), (759.5, 25.0)]),
        kinematic=_table("viscosity", "cSt", [(2.9, 5.0), (2.3, 15.0), (1.9, 25.0)]),
        asphaltenes=(0.004, "fraction"),
        metals=[("nickel", 9.0, "ppm"), ("vanadium", 8.0, "mg/kg")],
        cuts=("mass fraction", "fraction", "C", [(0.0, 10.0), (0.6, 200.0), (1.0, 480.0)])),
}


def changed(name="medium.json", **parts):
    """A copy of the oil ``name`` with entries of its fresh sample replaced: a key of
    ``physical_properties`` or of the sample, ``product_type`` or ``API``; None removes it."""
    raw = copy.deepcopy(OILS[name])
    fresh = raw["sub_samples"][0]
    for key, value in parts.items():
        where = (raw["metadata"] if key in ("product_type", "API") else
                 fresh if key in ("SARA", "bulk_composition", "distillation_data",
                                  "environmental_behavior") else
                 raw if key == "sub_samples" else fresh["physical_properties"])
        if value is None:
            where.pop(key, None)
        else:
            where[key] = value
    return raw


def write(folder, raw=None, name="medium.json") -> Path:
    """The file ``name`` in ``folder`` with the record ``raw`` (default: the oil ``name``)."""
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(OILS[name] if raw is None else raw))
    return path
