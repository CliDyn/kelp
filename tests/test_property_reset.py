"""``PropertySpec(reset=True)``: a property that holds the amount of one step.

It is set to its initial value at the start of every step (``kelp.core.properties.reset_values``
gives the values), so a particle that no kernel writes in a step does not keep the amount of an
earlier one.  Tested here: the rules of the declaration, the values, and the refusal of a weighted
statistics item that samples only some steps with such a property as the weight.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.properties import PropertySpec, check_property_specs, reset_values
from kelp.statistics.config import check_weights_property, parse_statistics
from tests.test_statistics_dynamic_weights import COUNTS, DYNAMIC, _section

NEEDS = ("property 'melt': reset=True needs scope 'record', restart=True and no initial_from (the "
         "value of one step, set to initial at the start of every step)")


def _melt(dtype="float64", **kw):
    return PropertySpec("melt", dtype, **{"reset": True, **kw})


def test_declaration():
    """``reset`` is False unless declared, a bool (NumPy's too), and stands on any dtype.
    Mutant: the default True -> red."""
    assert PropertySpec("melt", "float64").reset is False
    for spec in (_melt(), _melt(reset=np.bool_(True)), _melt("int32", initial=3),
                 _melt(to_write=False)):
        assert check_property_specs([spec]) == (spec,)


@pytest.mark.parametrize("kw, message", [
    ({"reset": 1}, "property 'melt': reset 1; valid: True or False"),
    ({"reset": None}, "property 'melt': reset None; valid: True or False"),
    ({"scope": "trajectory"}, NEEDS),
    ({"restart": False}, NEEDS),
    ({"initial_from": "seed_weight"}, NEEDS),
], ids=["int", "none", "trajectory", "no_restart", "initial_from"])
def test_refused_declarations(kw, message):
    """Mutant: the rule about ``restart`` dropped -> red (accepted)."""
    with pytest.raises(ValueError) as exc:
        check_property_specs([_melt(**kw)])
    assert str(exc.value) == message
    if "reset" not in kw:
        check_property_specs([_melt(**{**kw, "reset": False})])


def test_reset_values():
    """One fresh array per property with ``reset``, at its initial value and in its dtype; nothing
    without such a property.  Mutants: the array of one call given again by the next -> red; every
    property reset -> red."""
    specs = (PropertySpec("mass", "float64", initial=7.0), _melt(initial=0.25),
             PropertySpec("events", "int32", initial=3, reset=True))
    got = reset_values(specs, 4)
    assert sorted(got) == ["events", "melt"]
    assert (got["melt"].dtype, got["events"].dtype) == (np.dtype("float64"), np.dtype("int32"))
    np.testing.assert_array_equal(got["melt"], [0.25] * 4)
    np.testing.assert_array_equal(got["events"], [3] * 4)
    got["melt"][:] = 9.0
    np.testing.assert_array_equal(reset_values(specs, 4)["melt"], [0.25] * 4)
    assert reset_values(specs[:1], 4) == {} and reset_values((), 4) == {}


def _stats(folder, *items, prop="melt"):
    """The parsed ``statistics:`` section of ``items`` with the weight ``prop``."""
    return parse_statistics(_section(list(items), {**DYNAMIC, "property": prop}), folder)


def _item(name, every_steps, weighted=True):
    return {**COUNTS, "name": name, "every_steps": every_steps, "weighted": weighted}


def test_weight_of_one_step_needs_every_step(tmp_path):
    """The amount of one step as a weight: an item that samples every fourth step would leave out
    the steps between, so it is refused by its name; every step and an unweighted item beside it
    pass, and so does a property that is not reset.

    Mutants: the item's ``weighted`` not read -> red; the rule for every weight -> red."""
    plain = PropertySpec("mass", "float64")
    specs = (_melt(), plain)
    fine = (_item("all", 1), _item("bare", 4, weighted=False))
    check_weights_property(_stats(tmp_path, *fine), specs)
    with pytest.raises(ValueError) as exc:
        check_weights_property(_stats(tmp_path, *fine, _item("map", 4)), specs)
    assert str(exc.value) == (
        "statistics.items.map: every_steps: 4 with the weight 'melt', the amount of one step, "
        "would leave out the steps between; valid: every_steps: 1")
    check_weights_property(_stats(tmp_path, _item("map", 4), prop="mass"), specs)
