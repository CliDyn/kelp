"""The part of an atlas over a box, and what the formats share."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from .._lonlat import LonLatAxes
from ..maps import Box, _around, _columns

HEAD = "modules.tides: "


class HarmonicGrid(NamedTuple):
    """One component of the current on the nodes ``lon``, ``lat`` (degrees, float64, increasing;
    ``periodic``: round the circle of longitude).  ``z``: ``(lat, lon, 2 nc)`` float32, the real
    and the imaginary part of ``Z = A exp(-i G)`` of each constituent, m/s, all NaN = no value."""
    lon: np.ndarray
    lat: np.ndarray
    periodic: bool
    z: np.ndarray


class Found(NamedTuple):
    """The files of an atlas in a folder: those of each constituent, those of all, and
    ``read(constituents, box, over) -> (east, north)``."""
    files: Mapping[str, Tuple[Path, ...]]
    shared: Tuple[Path, ...]
    read: Callable[[Tuple[str, ...], Box, Box], Tuple[HarmonicGrid, HarmonicGrid]]


class Window(NamedTuple):
    """The rows ``j0:j1`` and the runs of columns of a grid over a box."""
    rows: slice
    columns: Tuple[slice, ...]
    lon: np.ndarray
    lat: np.ndarray
    periodic: bool

    def read(self, variable, lon_first: bool = False, of: Optional[int] = None) -> np.ndarray:
        """``(lat, lon)`` values of an opened netCDF4 variable, NaN where it has none, float64; ``of``: the index
        in a dimension before the two."""
        lead = () if of is None else (of,)
        parts = []
        for cols in self.columns:
            a = variable[lead + ((cols, self.rows) if lon_first else (self.rows, cols))]
            a = np.ma.filled(np.ma.asarray(a, dtype=np.float64), np.nan)
            parts.append(a.T if lon_first else a)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


def window(lon: np.ndarray, lat: np.ndarray, box: Box) -> Optional[Window]:
    """The window of an increasing, evenly spaced grid over a box; None when they do not meet.

    A box over the seam of a global grid gives two runs of columns, with longitudes that go on
    increasing.  The spacing decides whether the grid is global: files round their longitudes.
    """
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    if box.south > lat[-1] or box.north < lat[0]:
        return None
    n, step = lon.size, (lon[-1] - lon[0]) / (lon.size - 1)
    periodic = bool(lon[0] + 360.0 - lon[-1] < 1.01 * step)
    j0, j1 = _around(lat, box.south, box.north)
    if periodic and box.width < 360.0:
        first = int(np.floor((box.west - lon[0]) / step - 1e-6))
        last = int(np.ceil((box.west + box.width - lon[0]) / step + 1e-6))
        if last - first + 1 < n:
            k = np.arange(first, last + 1)
            turn, col = k // n, k % n
            cut = int(np.count_nonzero(turn == turn[0]))
            runs = tuple(slice(int(r[0]), int(r[-1]) + 1) for r in (col[:cut], col[cut:]) if r.size)
            return Window(slice(j0, j1), runs, lon[col] + 360.0 * turn, lat[j0:j1].copy(), False)
    columns = (0, n) if periodic else _columns(LonLatAxes(lon, lat, False, False, False, False), box)
    if columns is None:
        return None
    i0, i1 = columns
    return Window(slice(j0, j1), (slice(i0, i1),), lon[i0:i1].copy(), lat[j0:j1].copy(), periodic)


def window_of(lon, lat, box: Box, over: Box, path) -> Window:
    """:func:`window`, refused when the grid does not reach the mesh (``over``)."""
    w = window(lon, lat, box) if window(lon, lat, over) is not None else None
    if w is None:
        raise ValueError(f"{HEAD}path: {path} has no value over the mesh ({over}); it covers lon "
                         f"{lon[0]:.2f} to {lon[-1]:.2f}, lat {lat[0]:.2f} to {lat[-1]:.2f}")
    return w


def check_units(variable, name: str, units: str, path) -> None:
    """Refuse a variable that is not in the units of the atlas."""
    got = str(getattr(variable, "units", "none"))
    if got != units:
        raise ValueError(f"{HEAD}{name} is in {got!r}; the files of this atlas have {units!r} ({path})")


def empty(w: Window, n: int) -> np.ndarray:
    return np.empty((w.lat.size, w.lon.size, 2 * n), dtype=np.float32)


def store(z: np.ndarray, k: int, real: np.ndarray, imag: np.ndarray) -> None:
    """Constituent ``k`` into ``z``; NaN in both parts where one is not finite."""
    dry = ~(np.isfinite(real) & np.isfinite(imag))
    z[..., 2 * k] = np.where(dry, np.nan, real)
    z[..., 2 * k + 1] = np.where(dry, np.nan, imag)


def one_land(z: np.ndarray) -> None:
    """A node without a value of one constituent has none of any: the sum needs them all, and the files of
    some constituents have land where the others have water."""
    dry = np.isnan(z[..., 0])
    for k in range(2, z.shape[2], 2):
        dry |= np.isnan(z[..., k])
    z[dry] = np.nan
