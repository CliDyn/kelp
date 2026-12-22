"""What a physics module states before a run: the outcomes at the sea surface and the bed.

A module returns a :class:`Boundaries` from its optional ``boundaries()``
method: for each of the two boundaries an :class:`Outcome`, the status a
particle takes when the module's motion carries it there.  Both default to
:attr:`Outcome.CLAMP_ALIVE`, the behaviour of a run without modules.

This module imports only the standard library.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass

__all__ = ["Boundaries", "Outcome"]


class Outcome(enum.IntEnum):
    """What the core does with a particle that reaches the sea surface or the bed by a module's motion.

    * ``CLAMP_ALIVE`` (0) — the particle is held at the boundary and stays ``ALIVE``.
    * ``TO_SURFACED`` (1) — at the surface: the particle becomes ``SURFACED``.
    * ``TO_SETTLED`` (2) — at the bed: the particle becomes ``SETTLED``.
    * ``TO_RETIRED`` (3) — at either boundary: the particle becomes ``RETIRED``.
    """
    CLAMP_ALIVE = 0
    TO_SURFACED = 1
    TO_SETTLED = 2
    TO_RETIRED = 3


@dataclass(frozen=True)
class Boundaries:
    """A module's outcome at the sea surface and at the bed (both CLAMP_ALIVE by default)."""
    surface: Outcome = Outcome.CLAMP_ALIVE
    bottom: Outcome = Outcome.CLAMP_ALIVE
