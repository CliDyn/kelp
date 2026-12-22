"""A physics module for tests of the ``post_step`` contract in 2-D and 3-D.

:func:`make_post2d` gives a fresh module class (default name ``post2d``, id
62) with one kernel whose hook, inputs, outputs, ``write_when`` and
``needs_geo_pos`` are arguments, with the given properties, proposals and,
when given, ``backward_proposals()``.  The kernel function defaults to
:func:`post2d_kernel`, a stand-in that resolution never calls; a test that
runs the kernel passes its own ``function``.  :data:`Post2d` is the class with
every default (a ``post_step`` kernel reading ``status0`` that proposes
``ALIVE`` with the reason ``NONE``).
"""
from __future__ import annotations

from kelp.api import (BackwardPolicy, KernelSpec, ParticleStatus, PropertySpec, Resources,
                      StatusReason)

#: the default proposal: ALIVE with the reason NONE
ALIVE_NONE = ((int(ParticleStatus.ALIVE), int(StatusReason.NONE)),)


def post2d_kernel(status0):
    """A stand-in kernel (resolution never calls a kernel)."""
    return status0, 0.0


def _spec(prop):
    if isinstance(prop, PropertySpec):
        return prop
    return PropertySpec(prop, "float64", initial=0.0, to_write=False)


def make_post2d(*, hook="post_step", inputs=("status0",), outputs=("status", "reason"),
                write_when=(), needs_geo_pos=False, props=(), proposals=ALIVE_NONE,
                backward_proposals=None, writes=None, function=post2d_kernel, name="post2d",
                module_id=62, extra_kernels=()):
    """A fresh module class with one kernel of ``hook`` (plus ``extra_kernels``).

    ``props`` holds property names (float64, initial 0.0, not written) or
    ``PropertySpec`` objects; ``proposals`` is returned by ``proposals()``
    (``None``: the method left out); ``backward_proposals`` by
    ``backward_proposals()`` (``None``: the method left out); ``writes``
    defaults to ``("status.proposal",)`` for a ``post_step`` kernel and to
    ``("velocity.vertical",)`` otherwise."""
    specs = tuple(_spec(p) for p in props)
    if writes is None:
        writes = ("status.proposal",) if hook == "post_step" else ("velocity.vertical",)
    kernel = KernelSpec(hook, function, tuple(inputs), tuple(outputs),
                        needs_geo_pos=needs_geo_pos, write_when=tuple(write_when))
    kernels = (kernel,) + tuple(extra_kernels)
    members = {
        "name": name,
        "version": "1.0",
        "module_id": module_id,
        "parse_config": classmethod(lambda cls, raw: cls()),
        "canonical_config": lambda self: {},
        "properties": lambda self: specs,
        "required_fields": lambda self: (),
        "resources": lambda self: Resources(writes=tuple(writes)),
        "backward_policy": lambda self: BackwardPolicy.ALLOW,
        "rng_streams": lambda self: {},
        "kernels": lambda self: kernels,
    }
    if proposals is not None:
        members["proposals"] = lambda self: tuple(proposals)
    if backward_proposals is not None:
        members["backward_proposals"] = lambda self: tuple(backward_proposals)
    return type(f"Post2d_{name}", (), members)


#: the module with every default
Post2d = make_post2d()
