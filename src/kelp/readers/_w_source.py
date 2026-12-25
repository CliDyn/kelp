"""``mode.w_source``: where the vertical velocity of the water comes from.

``zero``: the water has no vertical motion relative to the layers; a reader then neither looks for
w in the files nor computes it, and returns an array of zeros of the usual shape and type.
``file``: w of the files.  ``None`` (the default): the reader's own way, the files or the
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


def refuse_w_source(config, computes_w: bool) -> None:
    """Refuse a ``mode.w_source`` that the files or the reader contradict.

    Parameters
    ----------
    config : AppConfig
    computes_w : bool
        The reader takes w from the continuity of the flow, not from the files
        (``ReaderDeclaration.computes_w``).

    Raises
    ------
    ValueError
        ``zero`` with a file of w, or ``file`` on a reader that reads none.
    """
    source = config.mode.w_source
    if source == "zero" and config.data.ncinput_w:
        raise ValueError("mode.w_source: zero reads no vertical velocity; remove data.ncinput_w")
    if source == "file" and computes_w:
        raise ValueError(f"mode.w_source: file: mesh.type {config.mesh.type!r} reads no vertical "
                         "velocity, it computes it from the flow through the sides of the cells; "
                         "remove the key")


def w_source_line(mode_cfg) -> Optional[str]:
    """What a run and ``kelp info`` say about it; None without ``zero``."""
    if no_water_w(mode_cfg):
        return "vertical velocity of the water: none (mode.w_source: zero)"
    return None
