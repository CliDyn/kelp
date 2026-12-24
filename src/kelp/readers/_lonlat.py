"""The rules of a rectilinear longitude-latitude grid in a file.

Shared by the stream reader (``readers/cf_latlon.py``) and the maps
(``readers/maps.py``): how a file is opened, how its longitude and latitude are
found (CF conventions §4.1, §4.2), what is refused, and how the two axes are put in
increasing order.  The caller names itself in the messages (:class:`AxisNames`).
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import numpy as np
import xarray as xr

from . import _detect_engine

__all__ = ["TIME_DIMS", "AxisNames", "LonLatAxes", "bounds_variables", "check_mapping",
           "find_coord", "lonlat_axes", "open_raw"]

#: CF §4.1 / §4.2 units of a longitude / latitude coordinate
_LON_UNITS = ("degrees_east", "degree_east", "degree_E", "degrees_E", "degreeE", "degreesE")
_LAT_UNITS = ("degrees_north", "degree_north", "degree_N", "degrees_N", "degreeN", "degreesN")
TIME_DIMS = ("time", "valid_time")
_REFERENCE_SUFFIXES = (".json", ".parq", ".parquet")
# the dimension of a CF bounds variable (§7.1): the two or more vertices
_BOUNDS_DIMS = ("bnds", "bounds", "nv", "nbnd", "nbnds", "nb2", "axis_nbounds",
                "vertices", "nvertex")


class AxisNames(NamedTuple):
    """The caller of these rules: the head of its messages, what it reads ("a map") and the
    coordinate variables its configuration names (None: found by their attributes)."""
    head: str
    reads: str
    lon_name: Optional[str] = None
    lat_name: Optional[str] = None


def open_raw(path: str) -> xr.Dataset:
    """Open one file or store lazily with ``decode_times=False``."""
    if Path(path).suffix.lower() in _REFERENCE_SUFFIXES:
        import fsspec
        fs = fsspec.filesystem("reference", fo=path, remote_protocol="file", lazy=True)
        return xr.open_dataset(fs.get_mapper(""), engine="zarr", consolidated=False,
                               decode_times=False)
    return xr.open_dataset(path, engine=_detect_engine(path), decode_times=False)


def bounds_variables(ds: xr.Dataset) -> set:
    """The bounds variables of ``ds`` (CF §7.1): named by a variable's
    ``bounds`` attribute, or 2-D with a bounds dimension last.  Never taken as
    a coordinate (they carry the coordinate's units)."""
    named = {str(v.attrs["bounds"]) for v in ds.variables.values()
             if isinstance(v.attrs.get("bounds"), str)}
    shaped = {str(n) for n, v in ds.variables.items()
              if v.ndim == 2 and str(v.dims[-1]).lower() in _BOUNDS_DIMS}
    return named | shaped


def find_coord(ds: xr.Dataset, spec: AxisNames, which: str, where: str) -> Tuple[str, str]:
    """``(variable name, its dimension)`` of the longitude or latitude axis."""
    given = spec.lon_name if which == "longitude" else spec.lat_name
    key = "lon_name" if which == "longitude" else "lat_name"
    units_ok = _LON_UNITS if which == "longitude" else _LAT_UNITS
    if given:
        if given not in ds.variables:
            raise ValueError(f"{spec.head}{key} {given!r} is not in {where}")
        name = given
    else:
        bounds = bounds_variables(ds)
        found = [str(n) for n, v in ds.variables.items()
                 if str(n) not in bounds
                 and (v.attrs.get("standard_name") == which
                      or str(v.attrs.get("units", "")).strip() in units_ok)]
        if not found:
            raise ValueError(
                f"{spec.head}cannot find the {which} coordinate of {where} "
                f"(standard_name {which} or units {units_ok[0]}); set {key}")
        dim_coords = [n for n in found if ds[n].dims == (n,)]
        name = (dim_coords or found)[0]
    var = ds[name]
    units = str(var.attrs.get("units", "")).strip().lower()
    if "radian" in units:
        raise ValueError(f"{spec.head}the {which} coordinate {name!r} of {where} is "
                         f"in radians; {spec.reads} needs degrees")
    if var.ndim != 1:
        raise ValueError(
            f"{spec.head}{where} has 2-D latitude or longitude coordinates ({name!r} "
            f"on {var.dims}): a curvilinear grid, which {spec.reads} does not "
            "read in this version")
    return name, str(var.dims[0])


def check_mapping(ds: xr.Dataset, spec: AxisNames, name: str, where: str) -> None:
    da = ds[name]
    gm = da.attrs.get("grid_mapping", da.encoding.get("grid_mapping"))
    if not gm:
        return
    mapping = str(gm).split()[0].rstrip(":")
    if mapping not in ds.variables:
        return
    kind = ds[mapping].attrs.get("grid_mapping_name")
    if kind is not None and kind != "latitude_longitude":
        raise ValueError(
            f"{spec.head}{name}: grid_mapping {kind!r} in {where}; "
            f"{spec.reads} reads only latitude_longitude grids (no rotated pole "
            "or projection) in this version")


def _axis(values: np.ndarray, what: str, head: str) -> Tuple[np.ndarray, bool]:
    """The axis increasing, and whether it was flipped."""
    a = np.asarray(values, dtype=np.float64)
    if a.size < 2:
        raise ValueError(f"{head}fewer than two {what}s ({a.size}): no grid cell")
    if not np.isfinite(a).all():
        raise ValueError(f"{head}the {what}s are not all finite")
    d = np.diff(a)
    if np.all(d > 0):
        return a, False
    if np.all(d < 0):
        return a[::-1].copy(), True
    raise ValueError(f"{head}the {what}s are not monotonic")


class LonLatAxes(NamedTuple):
    """Both axes increasing, and what was done to the file's."""
    lon: np.ndarray
    lat: np.ndarray
    periodic: bool
    flip_lon: bool
    flip_lat: bool
    drop_last_lon: bool


def lonlat_axes(lon_values: np.ndarray, lat_values: np.ndarray, head: str) -> LonLatAxes:
    """The axes of a file made increasing: descending ones flipped, a repeated cyclic column
    (``lon[-1] - lon[0] = 360``) dropped; periodic when the gap ``lon[0] + 360 - lon[-1]``
    is at most the largest spacing."""
    lat, flip_lat = _axis(lat_values, "latitude", head)
    lon, flip_lon = _axis(lon_values, "longitude", head)
    drop = bool(abs((lon[-1] - lon[0]) - 360.0) <= 1e-9 * 360.0)
    if drop:
        lon = lon[:-1].copy()
        if lon.size < 2:
            raise ValueError(f"{head}fewer than two longitudes after the "
                             "cyclic column: no grid cell")
    periodic = bool(lon[0] + 360.0 - lon[-1] <= (1.0 + 1e-9) * float(np.max(np.diff(lon))))
    return LonLatAxes(lon, lat, periodic, flip_lon, flip_lat, drop)
