"""Harmonic constants of tidal currents from the files of an atlas.

One file per format gives the constants on the atlas' own nodes; here is what they share: the
table of the formats and :func:`read_atlas`.  KELP holds no atlas and no part of one: the files are the user's.
"""
from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ...numerics.tides import CONSTITUENTS
from ..maps import Box
from . import fes2014, tpxo9_atlas, tpxo10
from ._grid import HEAD, Found, HarmonicGrid

__all__ = ["ATLASES", "AtlasInfo", "HarmonicAtlas", "HarmonicGrid", "atlas_files", "read_atlas"]


class AtlasInfo(NamedTuple):
    """What a run says about an atlas."""
    title: str
    citation: str


#: name in the configuration -> title and source
ATLASES: Mapping[str, AtlasInfo] = MappingProxyType({
    "fes2014": AtlasInfo(fes2014.TITLE, fes2014.CITATION),
    "tpxo9_atlas": AtlasInfo(tpxo9_atlas.TITLE, tpxo9_atlas.CITATION),
    "tpxo10": AtlasInfo(tpxo10.TITLE, tpxo10.CITATION),
})
_READERS = {"fes2014": fes2014.find, "tpxo9_atlas": tpxo9_atlas.find, "tpxo10": tpxo10.find}


class HarmonicAtlas(NamedTuple):
    """The constants a run holds: the east and the north component, each on its own nodes, for
    ``constituents`` in this order, and the files they come from.  ``unknown``: what the folder has and
    KELP cannot compute."""
    name: str
    constituents: Tuple[str, ...]
    east: HarmonicGrid
    north: HarmonicGrid
    files: Tuple[str, ...]
    unknown: Tuple[str, ...] = ()


def _find(name: str, path, constituents: Optional[Sequence[str]]
          ) -> Tuple[Found, Tuple[str, ...], Tuple[str, ...]]:
    """What the folder holds, the constituents to read (None: all KELP knows) and their files."""
    folder = Path(path)
    if not folder.is_dir():
        raise ValueError(f"{HEAD}path: the folder {folder} does not exist")
    found: Found = _READERS[name](folder)
    known = tuple(c for c in CONSTITUENTS if c in found.files)
    constituents = known if constituents is None else tuple(constituents)
    missing = [c for c in constituents if c not in found.files]
    if missing or not constituents:
        there = ", ".join(sorted(known))
        missing = missing or ["any constituent KELP knows"]
        raise ValueError(f"{HEAD}constituents: no file for {', '.join(missing)} in {folder}; valid here: "
                         f"{there or 'none'}")
    files = dict.fromkeys(str(f) for c in constituents for f in found.files[c])
    return found, constituents, tuple(files) + tuple(map(str, found.shared))


def atlas_files(name: str, path, constituents: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """The files :func:`read_atlas` reads, with its refusals but those of the values."""
    return _find(name, path, constituents)[2]


def read_atlas(name: str, path, constituents: Optional[Sequence[str]], box: Box, over: Box) -> HarmonicAtlas:
    """Read the constants of some constituents over a box.

    Parameters
    ----------
    name : str
        A key of :data:`ATLASES`.
    path : path-like
        The folder of the atlas.
    constituents : sequence of str or None
        None: every constituent of the folder that is in :data:`kelp.numerics.tides.CONSTITUENTS`.
    box : Box
        The part that is read.
    over : Box
        The atlas must have a value somewhere over this box (that of the mesh).

    Raises
    ------
    ValueError
        ``modules.tides: ...``: no such folder, no files of this atlas in it, a constituent
        without a file, units that are not those of the atlas, no value over the mesh.
    """
    every = constituents is None
    found, constituents, files = _find(name, path, constituents)
    east, north = found.read(constituents, box, over)
    if any(np.isnan(g.z[..., 0]).all() for g in (east, north)):
        raise ValueError(f"{HEAD}path: {path} has only land over the mesh ({over})")
    unknown = tuple(sorted(set(found.files) - set(CONSTITUENTS))) if every else ()
    return HarmonicAtlas(name, constituents, east, north, files, unknown)
