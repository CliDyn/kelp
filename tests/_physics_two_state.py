"""Test physics kernels for the core rules of two-state sea ice.

``post_freeze`` proposes ``SURFACED`` (6) with the reason ``FROZEN_IN`` (11)
for a particle ``ALIVE`` (1) at the step start, without a depth output: the
``post_step`` kernel of a 2-D run, where a particle frozen into the ice stays
at z 0.  ``lock_none`` is a ``velocity_lock`` kernel of the kind ``state``
that locks no particle (``alpha`` 0).
"""
from kelp.api import ops


def post_freeze(status0):
    """``(SURFACED, FROZEN_IN)`` for a particle ALIVE at the step start, else no change."""
    return (ops.select(status0 == 1, 6, 0), 11)


def lock_none(time_dir):
    """``alpha`` 0: no particle moves with the ice."""
    return time_dir * 0.0
