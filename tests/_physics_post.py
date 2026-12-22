"""Test physics kernels for the ``post_step`` hook.

A ``post_step`` kernel returns a status proposal ``(status, reason, z)`` or
``(status, reason)``: status 0 means no change, and ``z`` is the depth the
particle takes when the proposal wins.

``post_echo`` proposes ``ALIVE`` (1) for a particle that was ``SURFACED`` (6)
at the step start, with that particle's step-start reason, at the depth
``x``.  ``post_input`` always proposes status 1 and returns one integer
input as the reason and one input as the depth, so a driver that binds it
to each input can be checked input by input (``x + 0.0`` turns an unsigned
64-bit input into a float, because a kernel calls no builtin).  ``post_draw``
draws a uniform pair of the stream 1 of its module, keyed by the particle and
the step, and proposes status 1 where the first draw is below one half, at a
depth that carries both draws.  ``post_two`` has the two outputs only.

The kernels of the test modules of ``tests/_module_post.py``:
``post_reenter`` proposes ``ALIVE`` for a particle that was ``SURFACED`` at
the step start with the reason ``owner_reason``, at the depth ``depth``
clipped to the end-of-step column; ``post_reenter_g`` adds ``1e-3·g`` m to
that depth, so the depth tells the global step; ``post_reenter_fixed`` is
``post_reenter`` with the depth 2.5 m and the reason ``SURFACE_HIT`` (3) as
literals; ``post_undeclared`` proposes ``SETTLED`` (7) with ``BOTTOM_HIT`` (4)
for every particle that was ``ALIVE`` at the step start; ``post_surface``
proposes ``SURFACED`` (6) with ``SURFACE_HIT`` (3) at the sea surface for a
particle ``ALIVE`` at the step start; ``post_surface_bare`` is ``post_surface``
without the depth output; ``post_surface_deep`` is ``post_surface`` at
``z_top + 1`` m, below the surface; ``post_settle`` proposes ``SETTLED`` (7)
with ``BOTTOM_HIT`` (4) at ``z_bot`` for a particle ``ALIVE`` at the step
start, ``post_settle_bare`` without the depth output, ``post_settle_high``
at ``z_bot - 1`` m, above the bed; ``post_retire`` proposes ``RETIRED`` (8)
with ``SURFACE_HIT`` for a particle that was ``SURFACED`` with ``SURFACE_HIT``
at the step start; ``post_negative_reason`` and ``post_negative_both``
propose the pairs ``(1, -1)`` and ``(-1, -128)``, with negative codes, for a
particle ``ALIVE`` at the step start.
"""
from kelp.api import ops


def post_echo(status0, reason0, x):
    """``ALIVE`` where the step-start status is ``SURFACED``, the step-start reason, the depth ``x``."""
    return (ops.select(status0 == 6, 1, 0), reason0, x + 0.0)


def post_input(code, x):
    """Status 1, the integer input ``code`` as the reason, the input ``x`` as the depth."""
    return (1, code, x + 0.0)


def post_draw(seed, real_id, pid, g, module_id):
    """Status 1 where the first uniform of the stream 1 is below one half; the depth carries both."""
    u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, ops.comp_code(0, 1, module_id))
    return (ops.select(u1 < 0.5, 1, 0), 0, u1 + 1000.0 * u2)


def post_two(status0):
    """Two outputs: ``ALIVE`` where the step-start status is ``SURFACED``, reason 3."""
    return (ops.select(status0 == 6, 1, 0), 3)


def post_reenter(status0, reason0, z_top, z_bot, depth, owner_reason):
    """``ALIVE`` (reason 0) for a ``SURFACED`` particle with the reason ``owner_reason``, at
    ``depth`` clipped to ``[z_top, z_bot]``."""
    fire = (status0 == 6) & (reason0 == owner_reason)
    return (ops.select(fire, 1, 0), 0, ops.clip(depth, z_top, z_bot))


def post_reenter_g(status0, reason0, z_top, z_bot, depth, owner_reason, g):
    """As ``post_reenter``, at ``depth + 1e-3·g`` clipped to ``[z_top, z_bot]``."""
    fire = (status0 == 6) & (reason0 == owner_reason)
    return (ops.select(fire, 1, 0), 0, ops.clip(depth + 1.0e-3 * g, z_top, z_bot))


def post_reenter_fixed(status0, reason0, z_top, z_bot):
    """As ``post_reenter`` with the depth 2.5 m and the reason ``SURFACE_HIT`` (3)."""
    fire = (status0 == 6) & (reason0 == 3)
    return (ops.select(fire, 1, 0), 0, ops.clip(2.5, z_top, z_bot))


def post_undeclared(status0):
    """``SETTLED`` (7) with ``BOTTOM_HIT`` (4) for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, 7, 0), 4)


def post_surface(status0, z_top):
    """``SURFACED`` (6) with ``SURFACE_HIT`` (3) at ``z_top`` for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, 6, 0), 3, z_top + 0.0)


def post_surface_bare(status0):
    """``SURFACED`` (6) with ``SURFACE_HIT`` (3), no depth, for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, 6, 0), 3)


def post_surface_deep(status0, z_top):
    """``SURFACED`` (6) with ``SURFACE_HIT`` (3) at ``z_top + 1`` m for a particle ``ALIVE`` at
    the step start."""
    return (ops.select(status0 == 1, 6, 0), 3, z_top + 1.0)


def post_settle(status0, z_bot):
    """``SETTLED`` (7) with ``BOTTOM_HIT`` (4) at ``z_bot`` for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, 7, 0), 4, z_bot + 0.0)


def post_settle_bare(status0):
    """``SETTLED`` (7) with ``BOTTOM_HIT`` (4), no depth, for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, 7, 0), 4)


def post_settle_high(status0, z_bot):
    """``SETTLED`` (7) with ``BOTTOM_HIT`` (4) at ``z_bot - 1`` m for a particle ``ALIVE`` at the
    step start."""
    return (ops.select(status0 == 1, 7, 0), 4, z_bot - 1.0)


def post_retire(status0, reason0):
    """``RETIRED`` (8) with ``SURFACE_HIT`` (3) for a particle ``SURFACED`` with ``SURFACE_HIT`` at
    the step start."""
    return (ops.select((status0 == 6) & (reason0 == 3), 8, 0), 3)


def post_negative_reason(status0):
    """The pair ``(1, -1)`` for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, 1, 0), -1)


def post_negative_both(status0):
    """The pair ``(-1, -128)`` for a particle ``ALIVE`` at the step start."""
    return (ops.select(status0 == 1, -1, 0), -128)


KERNEL_FUNCTIONS = (post_echo, post_input, post_draw, post_two, post_reenter, post_reenter_g,
                    post_reenter_fixed, post_undeclared, post_surface, post_surface_bare,
                    post_surface_deep, post_settle, post_settle_bare, post_settle_high,
                    post_retire, post_negative_reason, post_negative_both)
