"""Tidal currents of FES2014 (Lyard et al. 2021): amplitude and phase lag on a grid of 1/16 degree.

The folder holds ``eastward_velocity/<constituent>.nc`` (``Ua`` in cm/s, ``Ug`` in degrees) and
``northward_velocity/<constituent>.nc`` (``Va``, ``Vg``).  The phase is the Greenwich lag, so ``Z = A exp(-i G)``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from ..maps import Box
from ._grid import HEAD, Found, HarmonicGrid, check_units, empty, one_land, store, window_of

TITLE = "FES2014"
CITATION = ("Lyard, F. H., Allain, D. J., Cancet, M., Carrere, L., Picot, N. (2021): FES2014 global ocean tide "
            "atlas: design and performance. Ocean Science 17, 615-649, doi:10.5194/os-17-615-2021")
_PARTS = (("eastward_velocity", "U"), ("northward_velocity", "V"))


def find(folder: Path) -> Found:
    """The files of the atlas in ``folder``."""
    there = [{p.stem.lower(): p for p in sorted((folder / sub).glob("*.nc"))} for sub, _letter in _PARTS]
    both = {c: (there[0][c], there[1][c]) for c in there[0] if c in there[1]}
    if not both:
        raise ValueError(f"{HEAD}path: {folder} holds no currents of {TITLE}; valid: the folder with "
                         "eastward_velocity/<constituent>.nc and northward_velocity/<constituent>.nc")

    def read(constituents: Tuple[str, ...], box: Box, over: Box):
        return tuple(_component([both[c][i] for c in constituents], letter, box, over)
                     for i, (_sub, letter) in enumerate(_PARTS))
    return Found(both, (), read)


def _component(paths, letter: str, box: Box, over: Box) -> HarmonicGrid:
    import netCDF4
    z = w = None
    for k, path in enumerate(paths):
        with netCDF4.Dataset(path) as d:
            amplitude, phase = d[f"{letter}a"], d[f"{letter}g"]
            check_units(amplitude, f"{letter}a", "cm/s", path)
            check_units(phase, f"{letter}g", "degrees", path)
            if w is None:
                w = window_of(np.asarray(d["lon"][:], dtype=np.float64),
                              np.asarray(d["lat"][:], dtype=np.float64), box, over, path)
                z = empty(w, len(paths))
            a, g = 0.01 * w.read(amplitude), np.radians(w.read(phase))
        store(z, k, a * np.cos(g), -a * np.sin(g))
    one_land(z)
    return HarmonicGrid(w.lon, w.lat, w.periodic, z)
