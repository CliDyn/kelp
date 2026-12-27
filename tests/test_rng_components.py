"""The component code of a random draw (``kelp.numerics.rng``).

The fifth key of every counter-based draw is a 64-bit component code laid
out as ``(sub_step << 32) | (stream_id << 16) | module_id``.  A built-in
draw (diffusion, beaching) has stream 0 and sub-step 0, so its code is its
id and every existing draw keeps its value; module ids start above them.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.numerics import beaching, diffusion
from kelp.numerics.rng import CORE_COMPONENTS, MODULE_ID_MIN, comp_code, comp_code_py


def test_core_components_keep_their_ids():
    """A built-in draw's code equals its id, jitted and through the checked
    wrapper.  Mutant: the module id shifted into the stream field
    (``comp_code(0, 0, 1) == 65536``) -> red."""
    for m in (0, 1, 2, 3, 10, 11):
        assert int(comp_code(0, 0, m)) == m
        assert comp_code_py(0, 0, m) == m
    assert CORE_COMPONENTS == {"horizontal": diffusion.COMP_HORIZONTAL,
                               "vertical": diffusion.COMP_VERTICAL,
                               "vertical_accept": diffusion.COMP_VERTICAL_ACCEPT,
                               "horizontal_accept": diffusion.COMP_HORIZONTAL_ACCEPT,
                               "beach": beaching.COMP_BEACH,
                               "resuspend": beaching.COMP_RESUSP}
    assert MODULE_ID_MIN > max(CORE_COMPONENTS.values())


@pytest.mark.parametrize("fn", [lambda a, b, c: int(comp_code(a, b, c)), comp_code_py],
                         ids=["comp_code", "comp_code_py"])
def test_field_layout(fn):
    """The sub-step in bits 32-63, the stream in 16-31, the module in 0-15.
    Mutant: sub-step and stream swapped -> red here, invisible on the core
    ids."""
    assert fn(1, 0, 0) == 2**32
    assert fn(0, 1, 0) == 2**16
    assert fn(2, 3, 33) == (2 << 32) | (3 << 16) | 33
    assert fn(2**32 - 1, 2**16 - 1, 2**16 - 1) == 2**64 - 1
    assert fn(0, 0, 2**16 - 1) == 2**16 - 1
    assert fn(0, 2**16 - 1, 0) == (2**16 - 1) << 16


def test_cast_before_shift_on_the_python_body():
    """Every operand is cast to 64 bits before its shift, so a 32-bit
    sub-step is not shifted out.  Tested on the Python body: the compiled
    function promotes 32-bit integers before the shift on its own, so only
    the Python body can show the rule; without the JIT (or without Numba)
    ``comp_code`` is that body itself.  Mutant: ``np.uint64(sub_step << 32)``
    -> NumPy shifts the 32-bit value to 0 -> red."""
    body = getattr(comp_code, "py_func", comp_code)
    assert int(body(np.int32(1), np.int32(0), np.int32(0))) == 2**32
    assert int(body(np.uint32(1), np.uint32(0), np.uint32(0))) == 2**32
    assert int(body(np.int32(5), np.int32(7), np.int32(40))) == (5 << 32) | (7 << 16) | 40
    assert int(body(np.uint32(2**32 - 1), np.uint16(2**16 - 1), np.uint16(2**16 - 1))) \
        == 2**64 - 1


@pytest.mark.parametrize("args, name", [
    ((-1, 0, 0), "sub_step"),
    ((2**32, 0, 0), "sub_step"),
    ((0, -1, 0), "stream_id"),
    ((0, 2**16, 0), "stream_id"),
    ((0, 0, -1), "module_id"),
    ((0, 0, 2**16), "module_id"),
])
def test_comp_code_py_bounds(args, name):
    """Each field must fit its width; the message names the argument.
    Mutant: ``<=`` at a bound -> red."""
    with pytest.raises(ValueError, match=name):
        comp_code_py(*args)


def test_comp_code_py_largest_legal_values_pass():
    """The largest legal values are accepted (the other side of each bound)."""
    assert comp_code_py(2**32 - 1, 0, 0) == (2**32 - 1) << 32
    assert comp_code_py(0, 2**16 - 1, 0) == (2**16 - 1) << 16
    assert comp_code_py(0, 0, 2**16 - 1) == 2**16 - 1


@pytest.mark.parametrize("pos, name", [(0, "sub_step"), (1, "stream_id"), (2, "module_id")])
@pytest.mark.parametrize("bad", [True, np.bool_(False), 1.0, 1.5])
def test_comp_code_py_refuses_non_integers(pos, name, bad):
    """A bool or a float is refused, not converted, in every position; numpy
    integers are accepted.  Mutant: the range check alone (``0 <= True <
    2**16`` passes it) -> red."""
    args = [0, 0, 0]
    args[pos] = bad
    with pytest.raises(ValueError, match=name):
        comp_code_py(*args)
    args[pos] = np.int64(3)
    assert comp_code_py(*args) == 3 << (32, 16, 0)[pos]
    args[pos] = np.uint16(3)
    assert comp_code_py(*args) == 3 << (32, 16, 0)[pos]
