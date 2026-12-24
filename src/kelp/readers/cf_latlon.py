"""``cf_latlon``: the generic CF rectilinear latitude-longitude stream reader.

Reads auxiliary streams only (``stream_only``; ``mesh.type: cf_latlon`` is
refused): NetCDF, Zarr or kerchunk reference stores (no GRIB) on a
rectilinear grid with 1-D coordinates (CF conventions §4.1 longitude, §4.2
latitude, §5.1 independent latitude, longitude, vertical and time axes).

- **Longitude**: the variable named by ``lon_name``, else the one with
  ``standard_name: longitude`` or ``units`` ``degrees_east`` (CF §4.1 also
  accepts ``degree_east``, ``degree_E``, ``degrees_E``, ``degreeE``,
  ``degreesE``); **latitude** likewise (``latitude``, ``degrees_north``, CF
  §4.2).  Coordinates in radians, 2-D coordinates (a curvilinear grid), a
  ``grid_mapping`` other than ``latitude_longitude`` (a rotated pole), a
  non-monotonic axis and fewer than two latitudes or longitudes are refused.
- **Time**: ``time_name``, else a dimension ``time`` or ``valid_time`` (the
  ERA5 netCDF name of the Climate Data Store), else the coordinate with
  ``axis: T`` or ``standard_name: time``; decoded from its raw numbers file by
  file (``readers/streams.py:combine_source_variables``), never by xarray.
- Fill values, ``missing_value``, ``scale_factor`` and ``add_offset`` are
  decoded by xarray (packed ``int16`` included).  Dimensions of size 1 other
  than time, latitude and longitude (ERA5's ``number``, ``expver``) are
  squeezed; another dimension of size > 1 must be the variable's vertical
  axis (``depth``, ``lev``, ``level``, ``z``, ``deptht``, ``plev``,
  ``height``, or a coordinate with ``axis: Z`` or a ``positive`` attribute).
- **Levels**: a 3-D variable is read only as its top level (``level="top"``),
  the index whose coordinate has the smallest absolute value; full 3-D
  sampling on a latitude-longitude stream is refused in this version.
- **The grid** (:class:`kelp.readers.streams.LatLonGrid`): descending axes
  flipped once (ERA5's latitudes 90 → −90), a duplicated cyclic column
  (``lon[-1] − lon[0] = 360``) dropped, periodic in longitude when the gap
  ``lon[0] + 360 − lon[-1]`` is at most the largest spacing (``1 + 1e-9``
  times it), otherwise regional.  The locator and the bilinear value are
  ``numerics/stream_sampling.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import xarray as xr

from . import register
from ._lonlat import (TIME_DIMS, AxisNames, check_mapping, find_coord, lonlat_axes,
                      open_raw)
from .streams import LatLonGrid, combine_source_variables, role_names, stream_record

__all__ = ["CfLatLonReader", "level_index"]

_VERTICAL_DIMS = ("depth", "lev", "level", "z", "deptht", "plev", "height")
def _prefix(name: str) -> str:
    return f"data.aux_streams.{name}: "


def _axes_of(spec) -> AxisNames:
    """How the shared rules (``readers/_lonlat.py``) name this stream."""
    return AxisNames(_prefix(spec.name), "a latitude-longitude stream", spec.lon_name,
                     spec.lat_name)


def _find_time(ds: xr.Dataset, spec, path: str) -> str:
    if spec.time_name:
        if spec.time_name not in ds.variables and spec.time_name not in ds.dims:
            raise ValueError(f"{_prefix(spec.name)}time_name {spec.time_name!r} is not in "
                             f"{path}")
        return spec.time_name
    for name in TIME_DIMS:
        if name in ds.dims:
            return name
    for name, var in ds.variables.items():
        if var.dims == (name,) and (var.attrs.get("axis") == "T"
                                    or var.attrs.get("standard_name") == "time"):
            return str(name)
    raise ValueError(f"{_prefix(spec.name)}cannot find the time axis of {path} (a dimension "
                     "time or valid_time, or a coordinate with axis: T or standard_name: "
                     "time); set time_name")


def _is_vertical(ds: xr.Dataset, dim: str) -> bool:
    if str(dim).lower() in _VERTICAL_DIMS:
        return True
    if dim in ds.variables:
        attrs = ds[dim].attrs
        return attrs.get("axis") == "Z" or "positive" in attrs
    return False


def _normalise(ds: xr.Dataset, spec, path: str, names: Sequence[str]) -> xr.Dataset:
    """One opened file in the form the combine reads: the time dimension named
    ``time``, the longitude and latitude as dimension coordinates, the size-1
    dimensions of the requested variables squeezed, the data unread.  A file carrying none of ``names`` (a static mask or
    orography file in the forcing folder) is returned as it is: the combine
    skips it."""
    if not any(n in ds.data_vars for n in names):
        return ds
    tname = _find_time(ds, spec, path)
    if tname != "time":
        if "time" in ds.variables or "time" in ds.dims:
            ds = ds.drop_vars([v for v in ("time",) if v in ds.variables])
        ds = ds.rename({tname: "time"})
    lon_name, lon_dim = find_coord(ds, _axes_of(spec), "longitude", path)
    lat_name, lat_dim = find_coord(ds, _axes_of(spec), "latitude", path)
    ds = ds.set_coords([n for n in (lon_name, lat_name) if n not in ds.coords])
    if lon_dim != lon_name:
        ds = ds.swap_dims({lon_dim: lon_name})
    if lat_dim != lat_name:
        ds = ds.swap_dims({lat_dim: lat_name})
    squeeze: List[str] = []
    for n in names:
        if n not in ds.data_vars:
            continue
        check_mapping(ds, _axes_of(spec), n, path)
        dims = ds[n].dims
        for need in ("time", lat_name, lon_name):
            if need not in dims:
                raise ValueError(
                    f"{_prefix(spec.name)}{n}: in {path} its dimensions {dims} lack "
                    f"{need!r}; a stream variable is on (time, latitude, longitude)")
        vertical = []
        for d in dims:
            if d in ("time", lat_name, lon_name):
                continue
            if ds.sizes[d] == 1:
                if d not in squeeze:
                    squeeze.append(str(d))
            elif _is_vertical(ds, d):
                vertical.append(d)
            else:
                raise ValueError(
                    f"{_prefix(spec.name)}{n}: dimension {d!r} of size {ds.sizes[d]} in "
                    f"{path} is neither time, latitude, longitude nor a vertical axis; give "
                    "the stream files with one value of it")
        if len(vertical) > 1:
            raise ValueError(f"{_prefix(spec.name)}{n}: more than one vertical dimension "
                             f"({tuple(vertical)}) in {path}")
    if squeeze:
        ds = ds.isel({d: 0 for d in squeeze})
        ds = ds.drop_vars([d for d in squeeze if d in ds.variables])
    return ds


def _grid_axes(ds: xr.Dataset, spec) -> Tuple[str, str]:
    lon_name, _ = find_coord(ds, _axes_of(spec), "longitude", "the stream")
    lat_name, _ = find_coord(ds, _axes_of(spec), "latitude", "the stream")
    return lon_name, lat_name


def level_index(ds: xr.Dataset, name: str, vdim: str, prefix: str = "") -> int:
    """The index of the top level of ``name``: the smallest absolute value of
    its vertical coordinate ``vdim`` (the first such index on a tie).

    Raises
    ------
    ValueError
        ``cannot tell the top level`` when ``vdim`` has no numeric coordinate.
    """
    coord = ds[vdim] if vdim in ds.variables else None
    values = None if coord is None else np.asarray(coord.values)
    if values is None or values.ndim != 1 or values.dtype.kind not in "iuf":
        raise ValueError(f"{prefix}{name}: cannot tell the top level: its vertical dimension "
                         f"{vdim!r} has no numeric coordinate")
    return int(np.argmin(np.abs(values.astype(np.float64))))


@register("cf_latlon")
class CfLatLonReader:
    """Stream reader for CF rectilinear latitude-longitude files (streams only)."""

    stream_only = True

    @staticmethod
    def open_stream(spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """Open the source variables of every role of ``spec``, each combined
        across its own files by ``combine_source_variables``, and check the
        grid (so every refusal comes before a record is read).  ``mesh``,
        ``mode_cfg`` and ``vector_roles`` are not used: the grid is the
        stream's own, and the FESOM2 frame rule reads model output on the
        model's mesh only."""
        names = list(dict.fromkeys(n for v in spec.variables for n in v.names))

        def open_file(path: str) -> xr.Dataset:
            try:
                raw = open_raw(path)
            except Exception as exc:  # the backend's own error, any type
                raise ValueError(f"{_prefix(spec.name)}cannot open {path}: {exc}") from exc
            return _normalise(raw, spec, path, names)

        ds, _ = combine_source_variables(spec, names, open_file)
        CfLatLonReader.stream_grid(ds, spec, mesh, mode_cfg)
        return ds

    @staticmethod
    def stream_grid(ds: xr.Dataset, spec, mesh, mode_cfg) -> LatLonGrid:
        """The grid of an opened stream: both axes increasing (descending ones
        flipped), a duplicated cyclic column dropped, periodicity from the
        gap; the vertical axis of each 3-D variable (``verticals``; the
        first one also as ``vertical``)."""
        lon_name, lat_name = _grid_axes(ds, spec)
        axes = lonlat_axes(ds[lon_name].values, ds[lat_name].values, _prefix(spec.name))
        verticals: Dict[str, Tuple[str, np.ndarray]] = {}
        for n in ds.data_vars:
            extra = [d for d in ds[n].dims if d not in ("time", lat_name, lon_name)]
            if extra:
                d = extra[0]
                values = np.asarray(ds[d].values) if d in ds.variables else np.empty(0)
                values = (values.astype(np.float64)
                          if values.ndim == 1 and values.dtype.kind in "iuf"
                          else np.empty(0))
                verticals[str(n)] = (str(d), values)
        vertical = next(iter(verticals.values()), None)
        return LatLonGrid(lon=axes.lon, lat=axes.lat, periodic=axes.periodic,
                          flip_lat=axes.flip_lat, flip_lon=axes.flip_lon,
                          drop_last_lon=axes.drop_last_lon, nlon=int(axes.lon.size),
                          nlat=int(axes.lat.size), vertical=vertical, lon_dim=lon_name,
                          lat_dim=lat_name, verticals=verticals)

    @staticmethod
    def read_stream_record(ds: xr.Dataset, index: int, grid: LatLonGrid,
                           names: Union[Mapping[str, Sequence[str]], Sequence[str]],
                           level: Optional[str], mode_cfg) -> Dict[str, np.ndarray]:
        """One record on the grid.

        Parameters
        ----------
        ds : xr.Dataset
            The opened stream.
        index : int
            The record (stream record number).
        grid : LatLonGrid
            :meth:`stream_grid` of ``ds``.
        names : mapping or sequence
            ``{key: source names}`` (the names of a key summed, NaN where any
            is NaN), or a sequence of source names (each its own key).
        level : str or None
            ``"top"`` reads the top level of a 3-D variable (a 2-D variable
            as it is); None refuses a 3-D variable.
        mode_cfg
            Not used (a latitude-longitude stream has its own vertical).

        Returns
        -------
        dict
            ``{key: (nlat, nlon) float64}`` after the flips and the drop.
        """
        prefix = _prefix(ds.attrs.get("kelp_stream", "?"))
        out: Dict[str, np.ndarray] = {}
        for key, members in role_names(names).items():
            acc = None
            for n in members:
                da = stream_record(ds, n, index)
                extra = [d for d in da.dims if d not in (grid.lat_dim, grid.lon_dim)]
                if extra:
                    if level != "top":
                        raise ValueError(
                            f"{prefix}{n}: full 3-D sampling on a latitude-longitude stream "
                            "is refused in this version; ask for its top level (level: top)")
                    da = da.isel({extra[0]: level_index(ds, n, extra[0], prefix)})
                a = np.asarray(da.transpose(grid.lat_dim, grid.lon_dim).values,
                               dtype=np.float64)
                if grid.flip_lat:
                    a = a[::-1, :]
                if grid.flip_lon:
                    a = a[:, ::-1]
                if grid.drop_last_lon:
                    a = a[:, :-1]
                a = np.ascontiguousarray(a)
                acc = a if acc is None else acc + a
            out[key] = acc
        return out
