"""Static maps: one 2-D variable of a file on a longitude-latitude grid (``data.maps``).

A map belongs to no model: it is a file of the user (a relief of the sea bed) with its own
grid, finer or coarser than the mesh.  The grid rules are those of the latitude-longitude
streams (``readers/_lonlat.py``): 1-D axes in degrees, found by their CF attributes or named
by ``lon_name`` / ``lat_name``; a curvilinear grid and a rotated pole are refused.  A
variable that changes in time is refused: that is a stream (``data.aux_streams``).

Only the part of the file over a :class:`Box` is read.  The values are kept as ``float32``
with NaN where the file has none.
"""
from __future__ import annotations

import warnings
from typing import NamedTuple, Optional, Tuple

import numpy as np
import xarray as xr

from ..core.config import MapConfig
from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..engine.units import UNIT_CLASSES, units_class
from ._lonlat import TIME_DIMS, AxisNames, LonLatAxes, check_mapping, find_coord, lonlat_axes, \
    open_raw

__all__ = ["Box", "LonLatMap", "box_of", "load_bed", "load_map"]

#: The margin of a box around the points it holds (degrees).
MARGIN = 1.0
#: Beyond this latitude a box takes the full circle of longitude.
_POLAR = 85.0


class Box(NamedTuple):
    """A longitude-latitude box in degrees: from ``west`` eastward over ``width`` (360 = the
    full circle), from ``south`` to ``north``."""
    west: float
    width: float
    south: float
    north: float

    def __str__(self) -> str:
        lon = ("all longitudes" if self.width >= 360.0
               else f"lon {self.west:.2f} to {self.west + self.width:.2f}")
        return f"{lon}, lat {self.south:.2f} to {self.north:.2f}"


class LonLatMap(NamedTuple):
    """The part of a map a run holds.

    ``lon`` and ``lat`` are the increasing cell centres (degrees, float64), ``data`` the
    values ``(lat, lon)`` (float32, NaN = no value).  ``periodic``: the columns go round the
    whole circle of longitude.
    """
    name: str
    path: str
    variable: str
    lon: np.ndarray
    lat: np.ndarray
    data: np.ndarray
    periodic: bool
    box: Box


def box_of(lon: np.ndarray, lat: np.ndarray, margin: float = MARGIN, reach: float = 0.0) -> Box:
    """The box around geographic points, ``margin`` degrees wider on every side, or ``reach``
    metres where these are more.

    Points over more than half the circle of longitude, or around a pole, give the full circle.
    """
    lon = (np.asarray(lon, dtype=np.float64) + 180.0) % 360.0 - 180.0
    lat = np.asarray(lat, dtype=np.float64)
    south, north = float(np.nanmin(lat)), float(np.nanmax(lat))
    if np.nanmax(lon) - np.nanmin(lon) > 180.0:
        lon = lon % 360.0                       # the points may lie on both sides of the date line
    if reach > 0.0:
        margin = max(margin, reach / METERS_PER_DEG_LAT)
    south, north = south - margin, north + margin
    if reach > 0.0:                             # a degree of longitude is shorter
        cos = np.cos(min(max(-south, north), _POLAR) * DEG2RAD)
        margin = max(margin, reach / (METERS_PER_DEG_LAT * cos))
    west = float(np.nanmin(lon)) - margin
    width = float(np.nanmax(lon)) + margin - west
    if width > 180.0 or south < -_POLAR or north > _POLAR:
        west, width = -180.0, 360.0
    return Box(west, width, max(south, -90.0), min(north, 90.0))


def _head(spec: MapConfig) -> str:
    return f"data.maps.{spec.name}: "


def _opened(spec: MapConfig) -> xr.Dataset:
    try:
        return open_raw(spec.path)
    except Exception as exc:                    # the backend's own error, any type
        raise ValueError(f"{_head(spec)}cannot open {spec.path}: {exc}") from exc


def _is_time(ds: xr.Dataset, dim: str) -> bool:
    if dim in TIME_DIMS:
        return True
    attrs = ds[dim].attrs if dim in ds.variables else {}
    return (attrs.get("axis") == "T" or attrs.get("standard_name") == "time"
            or " since " in str(attrs.get("units", "")))


def _variable(ds: xr.Dataset, spec: MapConfig) -> Tuple[xr.DataArray, LonLatAxes]:
    """The variable on ``(lat, lon)`` as the file has it, unread, and the grid."""
    head = _head(spec)
    if spec.variable not in ds.variables:
        raise ValueError(f"{head}variable {spec.variable!r} is not in {spec.path}; valid: "
                         f"{', '.join(str(n) for n in ds.data_vars)}")
    names = AxisNames(head, "a map", spec.lon_name, spec.lat_name)
    lon_name, lon_dim = find_coord(ds, names, "longitude", spec.path)
    lat_name, lat_dim = find_coord(ds, names, "latitude", spec.path)
    check_mapping(ds, names, spec.variable, spec.path)
    da = ds[spec.variable]
    if lon_dim not in da.dims or lat_dim not in da.dims:
        raise ValueError(f"{head}{spec.variable}: in {spec.path} its dimensions {da.dims} lack "
                         f"{lat_dim!r} or {lon_dim!r}; a map is on (latitude, longitude)")
    for dim in da.dims:
        if dim in (lon_dim, lat_dim):
            continue
        if da.sizes[dim] == 1:
            da = da.isel({dim: 0})
        elif _is_time(ds, str(dim)):
            raise ValueError(f"{head}{spec.variable} has {da.sizes[dim]} records in time "
                             f"({dim!r}) in {spec.path}; a map has one: a field that changes in "
                             "time is a stream (data.aux_streams)")
        else:
            raise ValueError(f"{head}{spec.variable}: dimension {dim!r} of size "
                             f"{da.sizes[dim]} in {spec.path} is neither latitude nor "
                             "longitude; give a file with one value of it")
    axes = lonlat_axes(ds[lon_name].values, ds[lat_name].values, head)
    return da.transpose(lat_dim, lon_dim), axes


def _around(axis: np.ndarray, low: float, high: float) -> Tuple[int, int]:
    """``(first, stop)`` of the centres from the last one below ``low`` to the first one above
    ``high``, at least two."""
    first = min(max(int(np.searchsorted(axis, low, side="right")) - 1, 0), axis.size - 2)
    return first, max(min(int(np.searchsorted(axis, high, side="left")) + 1, axis.size), first + 2)


def _columns(axes: LonLatAxes, box: Box) -> Optional[Tuple[int, int]]:
    """The columns of the map over the box; None when there are none.  A box over the seam
    of the axis takes every column."""
    lon, n = axes.lon, axes.lon.size
    if box.width >= 360.0:
        return 0, n
    low = lon[0] + (box.west - lon[0]) % 360.0
    high = low + box.width
    if high <= lon[-1]:
        return _around(lon, low, high)
    if axes.periodic:
        return 0, n
    again = high - 360.0 >= lon[0]              # the box reaches the first column again
    if low <= lon[-1]:
        return (0, n) if again else _around(lon, low, high)
    return _around(lon, lon[0], high - 360.0) if again else None


def load_map(spec: MapConfig, box: Box, over: Optional[Box] = None) -> LonLatMap:
    """Read the part of a map over ``box``.

    Parameters
    ----------
    spec : MapConfig
    box : Box
    over : Box, optional
        The map must have a cell over this box (default ``box``): that of the mesh, where ``box``
        is wider.

    Returns
    -------
    LonLatMap
        The values as the file gives them (packing and fill values decoded).

    Raises
    ------
    ValueError
        ``data.maps.<name>: ...``: the file cannot be opened, it has no such variable, a
        grid or a dimension a map does not read, or no cell over the box.
    """
    with _opened(spec) as ds:
        da, axes = _variable(ds, spec)
        return _read(spec, da, axes, box, over or box)


def _read(spec: MapConfig, da: xr.DataArray, axes: LonLatAxes, box: Box, over: Box) -> LonLatMap:
    """The cells over ``box`` of an opened variable; refused without one over ``over``."""
    lon, lat = axes.lon, axes.lat
    if _columns(axes, over) is None or over.south > lat[-1] or over.north < lat[0]:
        raise ValueError(f"{_head(spec)}{spec.path} has no cell over the mesh ({over}); it covers "
                         f"lon {lon[0]:.2f} to {lon[-1]:.2f}, lat {lat[0]:.2f} to {lat[-1]:.2f}")
    (i0, i1), (j0, j1) = _columns(axes, box), _around(lat, box.south, box.north)

    def in_file(first: int, stop: int, size: int, flipped: bool) -> slice:
        return slice(size - stop, size - first) if flipped else slice(first, stop)

    # the repeated column is the last one of the axis as it increases
    n_file = lon.size + int(axes.drop_last_lon)
    values = da[in_file(j0, j1, lat.size, axes.flip_lat),
                in_file(i0, i1, n_file, axes.flip_lon)].values
    data = np.array(values[::-1 if axes.flip_lat else 1, ::-1 if axes.flip_lon else 1],
                    dtype=np.float32, order="C")
    data[~np.isfinite(data)] = np.nan
    return LonLatMap(spec.name, spec.path, spec.variable, lon[i0:i1].copy(), lat[j0:j1].copy(),
                     data, bool(axes.periodic and i1 - i0 == lon.size), box)


def _bed_units(spec: MapConfig, attr: Optional[str]) -> None:
    """Refuse a bed that is not in metres."""
    head = _head(spec)
    if spec.units is not None and attr is not None and units_class(attr) != units_class(spec.units):
        warnings.warn(f"{head}units {spec.units!r} wins over the units attribute {attr!r} of "
                      f"{spec.variable}", UserWarning, stacklevel=3)
    units = attr if spec.units is None else spec.units
    if units is None:
        raise ValueError(f"{head}{spec.variable} has no units attribute; a bed is in metres: "
                         "set units: m when it is")
    if units_class(units) != "m":
        raise ValueError(f"{head}{spec.variable} is in {units!r}; a bed is in metres (valid: "
                         f"{', '.join(UNIT_CLASSES['m'])}), and KELP converts no units")


def _bed_sign(spec: MapConfig, attr: Optional[str]) -> float:
    """The factor that makes the values depths, positive down."""
    head = _head(spec)
    given = None if attr is None else str(attr).strip().lower()
    if spec.positive is not None and given is not None and given != spec.positive:
        warnings.warn(f"{head}positive {spec.positive!r} wins over the attribute positive "
                      f"{attr!r} of {spec.variable}", UserWarning, stacklevel=3)
    positive = spec.positive or given
    if positive not in ("up", "down"):
        raise ValueError(f"{head}{spec.variable} does not say whether its values are heights or "
                         "depths" + (f" (its attribute positive is {attr!r})" if attr else "")
                         + "; set positive: up (heights, the sea bed negative) or positive: "
                         "down (depths)")
    return -1.0 if positive == "up" else 1.0


def load_bed(spec: MapConfig, box: Box, over: Optional[Box] = None) -> LonLatMap:
    """Read a map of the sea bed over ``box``: metres below mean sea level, positive down
    (land negative), NaN where the file has no value.

    The sign comes from ``positive`` of the configuration, else from the variable's
    attribute; the units from ``units``, else from the attribute.  ``over`` as in
    :func:`load_map`.

    Raises
    ------
    ValueError
        As :func:`load_map`; the units are not metres, or neither the configuration nor the
        file says which way is up.

    Warns
    -----
    UserWarning
        The configuration contradicts an attribute of the variable (it wins).
    """
    with _opened(spec) as ds:
        da, axes = _variable(ds, spec)
        attrs = da.attrs
        _bed_units(spec, None if attrs.get("units") is None else str(attrs["units"]).strip())
        sign = _bed_sign(spec, attrs.get("positive"))
        found = _read(spec, da, axes, box, over or box)
    return found if sign > 0 else found._replace(data=0.0 - found.data)
