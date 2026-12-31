"""Tidal currents of the global TPXO10 (Egbert and Erofeeva 2002) on a grid of 1/6 degree: all constituents in one file.

The folder holds ``u_tpxo10*.nc`` with the names of the constituents (``con``), the amplitudes ``ua, va`` in cm/s and the
Greenwich phase lags ``up, vp`` in degrees on ``(nc, nx, ny)``, so ``Z = A exp(-i G)``, and ``grid_tpxo10*.nc`` with the masks
``mu, mv`` of the same nodes (0 = land).  The nodes of ``u`` lie half a cell west of those of the depth, those of ``v`` half a
cell south.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from ..maps import Box
from ._grid import HEAD, Found, HarmonicGrid, check_units, empty, one_land, store, window_of
from .tpxo9_atlas import CITATION

__all__ = ["CITATION", "TITLE", "find"]

TITLE = "TPXO10"


def find(folder: Path) -> Found:
    """The files of the atlas in ``folder``; two versions side by side are refused."""
    import netCDF4
    currents, grids = (sorted(folder.glob(f"{kind}_tpxo10*.nc")) for kind in ("u", "grid"))
    valid = "valid: the folder with one u_tpxo10*.nc and its grid_tpxo10*.nc"
    if not currents:
        raise ValueError(f"{HEAD}path: {folder} holds no currents of {TITLE}; {valid}")
    if len(currents) > 1 or len(grids) != 1:
        raise ValueError(f"{HEAD}path: {folder} holds {len(currents)} files of currents and {len(grids)} grids of "
                         f"{TITLE}; {valid}")
    path, grid = currents[0], grids[0]
    with netCDF4.Dataset(path) as d:
        names = [b"".join(np.ma.getdata(row).tolist()).decode().strip("\0 ").lower() for row in d["con"][:]]

    def read(constituents: Tuple[str, ...], box: Box, over: Box):
        return tuple(_component(path, [names.index(c) for c in constituents], grid, letter, box, over)
                     for letter in "uv")
    return Found({c: (path,) for c in names}, (grid,), read)


def _component(path: Path, rows, grid: Path, letter: str, box: Box, over: Box) -> HarmonicGrid:
    import netCDF4
    with netCDF4.Dataset(path) as d, netCDF4.Dataset(grid) as g:
        g.set_auto_mask(False)                      # the file declares its value of water, 1, as the fill value
        w = window_of(np.asarray(d[f"lon_{letter}"][:, 0], dtype=np.float64),
                      np.asarray(d[f"lat_{letter}"][0, :], dtype=np.float64), box, over, path)
        land = w.read(g[f"m{letter}"], lon_first=True) == 0.0
        amplitude, phase = d[f"{letter}a"], d[f"{letter}p"]
        check_units(amplitude, f"{letter}a", "cm/s", path)
        check_units(phase, f"{letter}p", "degree GMT", path)
        z = empty(w, len(rows))
        for k, row in enumerate(rows):
            a = np.where(land, np.nan, 0.01 * w.read(amplitude, lon_first=True, of=row))
            lag = np.radians(w.read(phase, lon_first=True, of=row))
            store(z, k, a * np.cos(lag), -a * np.sin(lag))
    one_land(z)
    return HarmonicGrid(w.lon, w.lat, w.periodic, z)
