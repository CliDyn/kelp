"""``mode.w_source``: where the vertical velocity of the water comes from.

``zero``: the water has no vertical motion relative to the layers; a reader then neither looks for
w in the files nor computes it, and returns an array of zeros of the usual shape and type.
``file``: w of the files.  ``continuity``: computed from u and v so that the volume of the water is
kept, on a reader that can do it.  ``None`` (the default): the reader's own way, the files or the
continuity of the flow.
"""
from __future__ import annotations

from typing import Optional

#: how the refusal of a file without w ends
ZERO_HINT = ("or set mode.w_source: zero (the water has no vertical motion; particles keep their "
             "layer)")


def no_water_w(mode_cfg) -> bool:
    """The water of this run has no vertical motion (``mode.w_source: zero``)."""
    return getattr(mode_cfg, "w_source", None) == "zero"


def w_from_flow(mode_cfg) -> bool:
    """The run asks for w from the continuity of the flow (``mode.w_source: continuity``)."""
    return getattr(mode_cfg, "w_source", None) == "continuity"


def refuse_w_source(config, declared) -> None:
    """Refuse a ``mode.w_source`` that the files or the reader contradict.

    Parameters
    ----------
    config : AppConfig
    declared : ReaderDeclaration
        What the reader says of its w (``computes_w``, ``w_from_continuity``).

    Raises
    ------
    ValueError
        ``zero`` or ``continuity`` with a file of w, ``file`` on a reader that reads none, or
        ``continuity`` on one that does not compute it.
    """
    source, computes_w = config.mode.w_source, declared.computes_w(config.mesh.options)
    if source in ("zero", "continuity") and config.data.ncinput_w:
        raise ValueError(f"mode.w_source: {source} reads no vertical velocity; remove data.ncinput_w")
    if source == "continuity" and not (computes_w or declared.w_from_continuity):
        raise ValueError(f"mode.w_source: continuity: the reader of mesh.type {config.mesh.type!r} does not compute "
                         "the vertical velocity from u and v; valid: mode.w_source: file, zero, or no key")
    if source == "file" and computes_w:
        raise ValueError(f"mode.w_source: file: mesh.type {config.mesh.type!r} reads no vertical "
                         "velocity, it computes it from the flow through the sides of the cells; "
                         "remove the key")


def w_source_line(mode_cfg) -> Optional[str]:
    """What a run and ``kelp info`` say about it; None for the files and the reader's own way."""
    if no_water_w(mode_cfg):
        return "vertical velocity of the water: none (mode.w_source: zero)"
    if w_from_flow(mode_cfg):
        return "vertical velocity of the water: from the continuity of u and v (mode.w_source: continuity)"
    return None
