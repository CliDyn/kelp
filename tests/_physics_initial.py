"""Test physics kernels of the initial status (``status.initial``), for tests (not collected).

- ``init_frozen(g)``: the initial state ``(SURFACED, FROZEN_IN)``;
- ``init_frozen_mark(g)``: the same and ``1.0`` for a float64 property (the count of
  particles started in that state);
- ``init_by_column(c)``: ``(SURFACED, FROZEN_IN)`` where the seed column value is
  above 0.5, else ``(ALIVE, NONE)``;
- ``init_landfast(g)``: ``(SURFACED, LANDFAST)`` (a pair a test module leaves out of its
  ``initial_pairs()``);
- ``probe_start(g, release_g, status, z)``: an ``update_state`` kernel that copies the
  status and the depth a particle has at the start of a step, and the step, under the
  mask "first step of the particle" (``g == release_g``);
- ``release_after(g, status0)``: a ``post_step`` kernel that proposes ``(ALIVE, NONE)``
  in step 2 for a particle that started the step ``SURFACED``, else no change.
"""
from kelp.api import ops


def init_frozen(g):
    """``(SURFACED, FROZEN_IN)``."""
    return (6, 11)


def init_frozen_mark(g):
    """``(SURFACED, FROZEN_IN)`` and 1.0."""
    return (6, 11, 1.0)


def init_by_column(c):
    """``(SURFACED, FROZEN_IN)`` where ``c > 0.5``, else ``(ALIVE, NONE)``."""
    frozen = c > 0.5
    return (ops.select(frozen, 6.0, 1.0), ops.select(frozen, 11.0, 0.0))


def init_landfast(g):
    """``(SURFACED, LANDFAST)``."""
    return (6, 9)


def probe_start(g, release_g, status, z):
    """The step-start status, depth and step, under the mask ``g == release_g``."""
    return (status + 0.0, z + 0.0, g + 0.0, ops.select(g == release_g, 1.0, 0.0))


def release_after(g, status0):
    """``(ALIVE, NONE)`` in step 2 for a particle that started the step SURFACED."""
    go = ops.select(g == 2, ops.select(status0 == 6, 1.0, 0.0), 0.0)
    return (go, 0.0)


KERNEL_FUNCTIONS = (init_frozen, init_frozen_mark, init_by_column, init_landfast, probe_start,
                    release_after)
