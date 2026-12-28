"""Component codes of the counter-based random draws.

Every random draw of a run is a pure function of the key ``(seed,
realization, particle, step, component)`` (``numerics/diffusion.py``).  The
component is a 64-bit code with three fields::

    bits 32-63   sub_step    the sub-step of a draw within one step
    bits 16-31   stream_id   one stream of a source of draws
    bits  0-15   module_id   the source of the draws

:func:`comp_code` forms it, :func:`comp_code_py` is the checked Python
entry.  A built-in draw (the horizontal and vertical diffusion kicks, the
beaching and resuspension decisions) has stream 0 and, but for the sub-steps
of the vertical kick, sub-step 0, so its component equals its id (:data:`CORE_COMPONENTS`) and every built-in draw
keeps its value.  The ids of physics modules start at
:data:`MODULE_ID_MIN`, above every built-in id.

This module imports only numpy and, when present, numba.
"""
from __future__ import annotations

import numbers

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

__all__ = ["CORE_COMPONENTS", "MODULE_ID_MIN", "comp_code", "comp_code_py"]

#: The ids of the built-in draws (stream 0, sub-step 0): the values of
#: ``diffusion.COMP_HORIZONTAL``, ``diffusion.COMP_VERTICAL``,
#: ``diffusion.COMP_VERTICAL_ACCEPT``, ``beaching.COMP_BEACH`` and
#: ``beaching.COMP_RESUSP``.
CORE_COMPONENTS = {"horizontal": 0, "vertical": 1, "vertical_accept": 2, "horizontal_accept": 3, "beach": 10,
                   "resuspend": 11}
#: The smallest module id a physics module may use.
MODULE_ID_MIN = 32

#: The width in bits of each field, by argument name.
_FIELD_BITS = (("sub_step", 32), ("stream_id", 16), ("module_id", 16))


@njit(cache=True)
def comp_code(sub_step, stream_id, module_id):
    """The component code ``(sub_step << 32) | (stream_id << 16) | module_id``.

    Every operand is cast to ``uint64`` before its shift, so a 32-bit
    argument is never shifted out.  No range check (callable from compiled
    code); :func:`comp_code_py` checks the arguments.

    Parameters
    ----------
    sub_step : int
        The sub-step, ``0 <= sub_step < 2**32``.
    stream_id : int
        The stream, ``0 <= stream_id < 2**16``.
    module_id : int
        The source id, ``0 <= module_id < 2**16``.

    Returns
    -------
    numpy.uint64
        The component code: a uint64 in compiled code; called from Python,
        the compiled function returns a Python ``int`` (``numpy.uint64``
        with the JIT off), of the same value.
    """
    return ((np.uint64(sub_step) << np.uint64(32)) | (np.uint64(stream_id) << np.uint64(16))
            | np.uint64(module_id))


def comp_code_py(sub_step: int, stream_id: int, module_id: int) -> int:
    """The component code of :func:`comp_code`, with its arguments checked.

    Parameters
    ----------
    sub_step, stream_id, module_id : int
        As in :func:`comp_code`.

    Returns
    -------
    int
        The component code.

    Raises
    ------
    ValueError
        An argument is not an integer (a ``bool`` or a float is refused, not
        converted) or lies outside its field (``0 <= sub_step < 2**32``,
        ``0 <= stream_id < 2**16``, ``0 <= module_id < 2**16``); the message
        names the argument.
    """
    values = (sub_step, stream_id, module_id)
    for (name, bits), v in zip(_FIELD_BITS, values):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral):
            raise ValueError(f"comp_code: {name} must be an integer, got {v!r}")
        if not 0 <= int(v) < 2**bits:
            raise ValueError(f"comp_code: {name} must satisfy 0 <= {name} < 2**{bits}, "
                             f"got {int(v)}")
    return int(comp_code(int(sub_step), int(stream_id), int(module_id)))
