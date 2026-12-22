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

from . import _detect_engine, register
from .streams import LatLonGrid, combine_source_variables, role_names

__all__ = ["CfLatLonReader", "level_index"]

#: CF §4.1 / §4.2 units of a longitude / latitude coordinate
_LON_UNITS = ("degrees_east", "degree_east", "degree_E", "degrees_E", "degreeE", "degreesE")
_LAT_UNITS = ("degrees_north", "degree_north", "degree_N", "degrees_N", "degreeN", "degreesN")
_TIME_DIMS = ("time", "valid_time")
_VERTICAL_DIMS = ("depth", "lev", "level", "z", "deptht", "plev", "height")
_REFERENCE_SUFFIXES = (".json", ".parq", ".parquet")
# the dimension of a CF bounds variable (§7.1): the two or more vertices
_BOUNDS_DIMS = ("bnds", "bounds", "nv", "nbnd", "nbnds", "nb2", "axis_nbounds",
                "vertices", "nvertex")


def _prefix(name: str) -> str:
    return f"data.aux_streams.{name}: "


def _open_raw(path: str) -> xr.Dataset:
    """Open one file or store lazily with ``decode_times=False``."""
    if Path(path).suffix.lower() in _REFERENCE_SUFFIXES:
        import fsspec
        fs = fsspec.filesystem("reference", fo=path, remote_protocol="file", lazy=True)
        return xr.open_dataset(fs.get_mapper(""), engine="zarr", consolidated=False,
                               decode_times=False)
    return xr.open_dataset(path, engine=_detect_engine(path), decode_times=False)


def _find_time(ds: xr.Dataset, spec, path: str) -> str:
    if spec.time_name:
        if spec.time_name not in ds.variables and spec.time_name not in ds.dims:
            raise ValueError(f"{_prefix(spec.name)}time_name {spec.time_name!r} is not in "
                             f"{path}")
        return spec.time_name
    for name in _TIME_DIMS:
        if name in ds.dims:
            return name
    for name, var in ds.variables.items():
        if var.dims == (name,) and (var.attrs.get("axis") == "T"
                                    or var.attrs.get("standard_name") == "time"):
            return str(name)
    raise ValueError(f"{_prefix(spec.name)}cannot find the time axis of {path} (a dimension "
                     "time or valid_time, or a coordinate with axis: T or standard_name: "
                     "time); set time_name")


def _bounds_variables(ds: xr.Dataset) -> set:
    """The bounds variables of ``ds`` (CF §7.1): named by a variable's
    ``bounds`` attribute, or 2-D with a bounds dimension last.  Never taken as
    a coordinate (they carry the coordinate's units)."""
    named = {str(v.attrs["bounds"]) for v in ds.variables.values()
             if isinstance(v.attrs.get("bounds"), str)}
    shaped = {str(n) for n, v in ds.variables.items()
              if v.ndim == 2 and str(v.dims[-1]).lower() in _BOUNDS_DIMS}
    return named | shaped


def _find_coord(ds: xr.Dataset, spec, which: str, where: str) -> Tuple[str, str]:
    """``(variable name, its dimension)`` of the longitude or latitude axis."""
    given = spec.lon_name if which == "longitude" else spec.lat_name
    key = "lon_name" if which == "longitude" else "lat_name"
    units_ok = _LON_UNITS if which == "longitude" else _LAT_UNITS
    if given:
        if given not in ds.variables:
            raise ValueError(f"{_prefix(spec.name)}{key} {given!r} is not in {where}")
        name = given
    else:
        bounds = _bounds_variables(ds)
        found = [str(n) for n, v in ds.variables.items()
                 if str(n) not in bounds
                 and (v.attrs.get("standard_name") == which
                      or str(v.attrs.get("units", "")).strip() in units_ok)]
        if not found:
            raise ValueError(
                f"{_prefix(spec.name)}cannot find the {which} coordinate of {where} "
                f"(standard_name {which} or units {units_ok[0]}); set {key}")
        dim_coords = [n for n in found if ds[n].dims == (n,)]
        name = (dim_coords or found)[0]
    var = ds[name]
    units = str(var.attrs.get("units", "")).strip().lower()
    if "radian" in units:
        raise ValueError(f"{_prefix(spec.name)}the {which} coordinate {name!r} of {where} is "
                         "in radians; a latitude-longitude stream needs degrees")
    if var.ndim != 1:
        raise ValueError(
            f"{_prefix(spec.name)}{where} has 2-D latitude or longitude coordinates ({name!r} "
            f"on {var.dims}): a curvilinear grid, which a latitude-longitude stream does not "
            "read in this version")
    return name, str(var.dims[0])


def _is_vertical(ds: xr.Dataset, dim: str) -> bool:
    if str(dim).lower() in _VERTICAL_DIMS:
        return True
    if dim in ds.variables:
        attrs = ds[dim].attrs
        return attrs.get("axis") == "Z" or "positive" in attrs
    return False


def _check_mapping(ds: xr.Dataset, spec, name: str, where: str) -> None:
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
            f"{_prefix(spec.name)}{name}: grid_mapping {kind!r} in {where}; a "
            "latitude-longitude stream reads only latitude_longitude grids (no rotated pole "
            "or projection) in this version")


def _normalise(ds: xr.Dataset, spec, path: str, names: Sequence[str]) -> xr.Dataset:
    """One opened file in the form the combine reads: the time dimension named
    ``time``, the longitude and latitude as dimension coordinates, the size-1
    dimensions of the requested variables squeezed, records chunked one by
    one (lazy).  A file carrying none of ``names`` (a static mask or
    orography file in the forcing folder) is returned as it is: the combine
    skips it."""
    if not any(n in ds.data_vars for n in names):
        return ds
    tname = _find_time(ds, spec, path)
    if tname != "time":
        if "time" in ds.variables or "time" in ds.dims:
            ds = ds.drop_vars([v for v in ("time",) if v in ds.variables])
        ds = ds.rename({tname: "time"})
    lon_name, lon_dim = _find_coord(ds, spec, "longitude", path)
    lat_name, lat_dim = _find_coord(ds, spec, "latitude", path)
    ds = ds.set_coords([n for n in (lon_name, lat_name) if n not in ds.coords])
    if lon_dim != lon_name:
        ds = ds.swap_dims({lon_dim: lon_name})
    if lat_dim != lat_name:
        ds = ds.swap_dims({lat_dim: lat_name})
    squeeze: List[str] = []
    for n in names:
        if n not in ds.data_vars:
            continue
        _check_mapping(ds, spec, n, path)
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
    return ds.chunk({"time": 1})


def _grid_axes(ds: xr.Dataset, spec) -> Tuple[str, str]:
    lon_name, _ = _find_coord(ds, spec, "longitude", "the stream")
    lat_name, _ = _find_coord(ds, spec, "latitude", "the stream")
    return lon_name, lat_name


def _axis(values: np.ndarray, what: str, spec) -> Tuple[np.ndarray, bool]:
    """The axis increasing, and whether it was flipped."""
    a = np.asarray(values, dtype=np.float64)
    if a.size < 2:
        raise ValueError(f"{_prefix(spec.name)}fewer than two {what}s ({a.size}): no grid cell")
    if not np.isfinite(a).all():
        raise ValueError(f"{_prefix(spec.name)}the {what}s are not all finite")
    d = np.diff(a)
    if np.all(d > 0):
        return a, False
    if np.all(d < 0):
        return a[::-1].copy(), True
    raise ValueError(f"{_prefix(spec.name)}the {what}s are not monotonic")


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
                raw = _open_raw(path)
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
        lat, flip_lat = _axis(ds[lat_name].values, "latitude", spec)
        lon, flip_lon = _axis(ds[lon_name].values, "longitude", spec)
        drop = bool(abs((lon[-1] - lon[0]) - 360.0) <= 1e-9 * 360.0)
        if drop:
            lon = lon[:-1].copy()
            if lon.size < 2:
                raise ValueError(f"{_prefix(spec.name)}fewer than two longitudes after the "
                                 "cyclic column: no grid cell")
        periodic = bool(lon[0] + 360.0 - lon[-1] <= (1.0 + 1e-9) * float(np.max(np.diff(lon))))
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
        return LatLonGrid(lon=lon, lat=lat, periodic=periodic, flip_lat=flip_lat,
                          flip_lon=flip_lon, drop_last_lon=drop, nlon=int(lon.size),
                          nlat=int(lat.size), vertical=vertical, lon_dim=lon_name,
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
                da = ds[n].isel(time=int(index))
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
