"""``data.eddy_velocity``: the eddy-induced velocity of the ocean model, added to the current.

A model too coarse for eddies adds their effect as an extra velocity to the transport of heat and
salt (Gent and McWilliams 1990; Ferrari et al. 2010) and writes it apart from the current.  Here:
which runs refuse it and what they warn of.  Imported only by a run with the block.
"""
from __future__ import annotations

from typing import List

from ..core.config import EddyVelocityConfig
from ._w_source import no_water_w

_HEAD = EddyVelocityConfig.prefix

#: name of a module in the capability table -> (how the configuration names it, why it is refused)
_REFUSED_MODULES = {
    "iceberg": ("modules.iceberg", "an iceberg does not follow the eddy-induced velocity, which "
                "the model adds for the properties of the water"),
    "buoyancy/resuspend": ("modules.buoyancy.resuspend", "the stress on the bed is computed from "
                           "the velocity of the run, and the bed feels the current alone"),
}
#: modules that move bodies at the surface with the velocity of the run
_WARNED_MODULES = ("oil", "stokes", "windage")


def refuse_eddy_velocity(config) -> None:
    """Refuse a run with the block ``data.eddy_velocity`` that cannot use it.  Its keys, and a
    reader that adds no such velocity, are refused where the block is parsed
    (:func:`kelp.core.config.parse_eddy_velocity`).

    Raises
    ------
    ValueError
        A 2-D run; ``mode.w_source: zero``; icebergs; grains lifted off the bed.
    """
    if not config.mode.Fdrift3D:
        raise ValueError(f"{_HEAD}a 2-D run stays in one layer of a flow that closes only over "
                         "the whole depth; valid: mode.Fdrift3D: true, or remove the block")
    if no_water_w(config.mode):
        raise ValueError(f"{_HEAD}mode.w_source: zero leaves out the vertical part, without which "
                         "the flow does not close; valid: the vertical velocity of the files, or "
                         "remove the block")
    if not config.modules:
        return
    from ..engine.registry import resolve_config
    for module in resolve_config(config).modules:
        row = _REFUSED_MODULES.get(module.optional["capability_name"])
        if row is not None:
            raise ValueError(f"{_HEAD}{row[0]}: {row[1]}; valid: a run without it, or remove the "
                             "block")


def eddy_velocity_warnings(config) -> List[str]:
    """What a run and ``kelp info`` warn of: modules that move bodies at the surface."""
    named = [f"modules.{name}" for name in _WARNED_MODULES if name in (config.modules or ())]
    if not named:
        return []
    return [f"{_HEAD}the eddy-induced velocity moves the properties of the water, not bodies at "
            f"the surface, but the particles of {', '.join(named)} get it too; remove the block "
            "unless this is wanted"]
