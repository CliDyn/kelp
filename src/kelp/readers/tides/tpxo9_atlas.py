"""Tidal currents of the TPXO9 atlas (Egbert and Erofeeva 2002): transports on a grid of 1/30 degree.

The folder holds ``u_<constituent>_tpxo9_atlas_30*.nc``, the complex transports ``uRe, uIm, vRe, vIm`` in cm2/s on
``(nx, ny)``, and ``grid_tpxo9_atlas_30*.nc``, the depths ``hu, hv`` of the same nodes in m (0 = land).  Those of ``u``
lie half a cell west of those of the depth, those of ``v`` half a cell south.  By the files the amplitude is ``|Re + i Im|`` and
the Greenwich phase lag ``atan2(-Im, Re)``, so ``Z = Re + i Im``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import numpy as np

from ..maps import Box
from ._grid import HEAD, Found, HarmonicGrid, check_units, empty, one_land, store, window_of

TITLE = "TPXO9-atlas"
CITATION = ("Egbert, G. D., Erofeeva, S. Y. (2002): Efficient inverse modeling of barotropic ocean tides. Journal of "
            "Atmospheric and Oceanic Technology 19, 183-204, doi:10.1175/1520-0426(2002)019<0183:EIMOBO>2.0.CO;2")
_NAME = re.compile(r"u_([a-z0-9]+)_tpxo9_atlas_30(.*)\.nc", re.IGNORECASE)


def find(folder: Path) -> Found:
    """The files of the atlas in ``folder``; two versions side by side are refused."""
    named = [(m, p) for p in sorted(folder.glob("*.nc")) if (m := _NAME.fullmatch(p.name))]
    versions = sorted({m.group(2) for m, _p in named})
    if not named:
        raise ValueError(f"{HEAD}path: {folder} holds no currents of {TITLE}; valid: the folder with "
                         "u_<constituent>_tpxo9_atlas_30*.nc and grid_tpxo9_atlas_30*.nc")
    if len(versions) > 1:
        raise ValueError(f"{HEAD}path: {folder} holds several versions of the atlas "
                         f"({', '.join('30' + v for v in versions)}); valid: a folder with one")
    grid = folder / f"grid_tpxo9_atlas_30{versions[0]}.nc"
    if not grid.is_file():
        raise ValueError(f"{HEAD}path: {folder} has no {grid.name}, whose depths turn the transports of the "
                         "atlas into currents")
    files = {m.group(1).lower(): (p,) for m, p in named}

    def read(constituents: Tuple[str, ...], box: Box, over: Box):
        return tuple(_component([files[c][0] for c in constituents], grid, letter, box, over)
                     for letter in "uv")
    return Found(files, (grid,), read)


def _component(paths, grid: Path, letter: str, box: Box, over: Box) -> HarmonicGrid:
    import netCDF4
    with netCDF4.Dataset(grid) as d:
        depth = d[f"h{letter}"]
        check_units(depth, f"h{letter}", "meter", grid)
        w = window_of(np.asarray(d[f"lon_{letter}"][:]), np.asarray(d[f"lat_{letter}"][:]), box, over, grid)
        h = w.read(depth, lon_first=True)
    per_depth = 1e-4 / np.where(h > 0.0, h, np.nan)
    z = empty(w, len(paths))
    for k, path in enumerate(paths):
        with netCDF4.Dataset(path) as d:
            real, imag = d[f"{letter}Re"], d[f"{letter}Im"]
            for name, var in ((f"{letter}Re", real), (f"{letter}Im", imag)):
                check_units(var, name, "centimeter^2/sec", path)
            store(z, k, per_depth * w.read(real, lon_first=True), per_depth * w.read(imag, lon_first=True))
    one_land(z)
    return HarmonicGrid(w.lon, w.lat, w.periodic, z)
