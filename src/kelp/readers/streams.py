"""Auxiliary streams: the stream protocol, the file combine and the grids.

An auxiliary stream (``data.aux_streams.<name>``) is a second data source of a
run with its own files, grid and clock.  A stream names a reader by its
registry name; the reader class provides three static methods:

``open_stream(spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset``
    Opens the source variables of every role of ``spec`` (a caller that reads
    only some roles passes a ``spec`` holding those), each combined across
    its own files by :func:`combine_source_variables` and checked for one
    time axis, the time dimension named ``time`` and indexed by record
    number.  The per-variable time axes travel with the dataset
    (:func:`source_vars`).  Names, dimensions and the grid are checked here,
    so a refusal comes before any record is read.  ``vector_roles`` names
    the roles that are components of a vector (the east and north roles of
    a requirement with ``north``): the mesh readers check the FESOM2
    vector-frame rule (``readers.check_fesom_frame``) on every file holding
    one of their variables; ``cf_latlon`` ignores it.
``stream_grid(ds, spec, mesh, mode_cfg) -> MeshGrid | LatLonGrid | HealpixGrid``
    Where the values sit: on the run's own mesh nodes (:class:`MeshGrid`), on
    a rectilinear latitude-longitude grid (:class:`LatLonGrid`) or on the
    pixels of a HEALPix grid that is not the run's mesh (:class:`HealpixGrid`).
``read_stream_record(ds, index, grid, names, level, mode_cfg) -> Dict[str, np.ndarray]``
    One record, float64, on the grid; ``names`` maps a key (the role) to the
    source variables summed for it (:func:`role_names`); ``level="top"``
    reads the top level of a 3-D variable.  Mesh streams return node arrays:
    ``(N,)`` for a 2-D variable, in a 2-D run and with ``level="top"``;
    ``(K_t - 1, N)`` for a layer field and ``(K_t, N)`` for an interface
    field of a 3-D run (``K_t`` the interfaces the run keeps), read by the
    reader's own ``read_scalar_fields``, so a stream field is cut exactly as
    a sampled scalar of the same file.  The other two grids give whole
    records, ``(nlat, nlon)`` or ``(ncells,)``, of 2-D variables and top levels.

A reader with ``stream_only = True`` reads streams only and is refused as
``mesh.type`` (:func:`kelp.readers.mesh_reader`).

**Files and time** (:func:`combine_source_variables`).  Every file's time is
decoded from its raw numbers by ``cftime`` with its own epoch and calendar
(``readers/fesom14/_timeaxis.py``, the resolver of the primary's FESOM 1.4
and stamp-option axes), never by xarray.  The decoded files of ALL source
variables of a stream share one calendar (``standard``/``gregorian`` dates
become ``proleptic_gregorian`` when every date lies on or after 1582-10-15,
CF conventions §4.4.1; any other mix is refused), so ordering, matching and
every difference run on dates of one type.  Each variable's files are
ordered by their first stamp and concatenated by position (no alignment, no
outer join: a missing record is never padded with NaN); a stamp shared by two
files, or files that overlap, are refused.  The stream's axis is the first
variable's; every other variable must hold exactly those instants.
"""
from __future__ import annotations

import bisect
import dataclasses
import glob as _glob
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional,
                    Sequence, Tuple, Union)

import cftime  # noqa: F401  (the dates handled here are cftime datetimes)
import numpy as np
import xarray as xr

from .fesom14 import _timeaxis as _ta

if TYPE_CHECKING:
    from ..core.config import AuxStreamConfig

__all__ = [
    "SourceVar",
    "MeshGrid",
    "LatLonGrid",
    "HealpixGrid",
    "combine_source_variables",
    "source_vars",
    "stream_paths",
    "surface_view",
    "role_names",
    "SOURCE_VARS_ATTR",
    "stream_record",
]

#: the ``ds.attrs`` key under which an opened stream carries its
#: :class:`SourceVar` tuple (read it with :func:`source_vars`)
SOURCE_VARS_ATTR = "kelp_source_vars"
#: the ``ds.attrs`` key of the variables of a stream file by file (:func:`stream_record`)
_FILE_PARTS_ATTR = "kelp_file_parts"

#: path suffixes taken from a directory that is not itself a Zarr store
_STREAM_SUFFIXES = (".nc", ".nc4", ".netcdf", ".zarr", ".json", ".parq", ".parquet")
_GRIB_SUFFIXES = (".grib", ".grb", ".grib2", ".grb2")


# ----------------------------------------------------------------------------
# data classes
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceVar:
    """The time axis of one source variable of a stream.

    Attributes
    ----------
    name : str
        The source variable (as in the files).
    files : tuple of str
        The files holding it, in time order (files without records left out).
    source_stamps : np.ndarray
        Object array of ``cftime`` datetimes: the decoded stamps as the files
        carry them, after the stream's calendar unification and
        ``time_offset``, before any placement.
    instants : np.ndarray
        Object array of ``cftime`` datetimes: ``source_stamps`` under
        ``time_averaging`` (the midpoint shift of ``mean`` is applied later,
        on the run clock), the window centres (or the snapshot stamps) under
        the stamp options.
    source_labels : tuple of str
        The ISO 8601 text of ``source_stamps``.
    windows : np.ndarray or None
        ``(T, 2)`` object array ``[start, end]`` of each averaging window
        under the stamp options with means; None otherwise.
    calendar : str
        The stream's unified calendar (canonical CF name).
    units_attr : str or None
        The variable's ``units`` attribute (of its first file), or None.
    file_counts : tuple of int
        The number of records of each file of ``files``, in that order (file
        ``j`` holds the records ``sum(file_counts[:j]) .. + file_counts[j] − 1``);
        empty when not known.
    centred : bool or None
        Under ``time_averaging: mean``, whether the time bounds of the first file put every
        stamp at the middle of its window (:func:`~kelp.readers.fesom14._timeaxis.stamps_centred`);
        None without bounds that can be read, and under every other clock.
    """

    name: str
    files: Tuple[str, ...]
    source_stamps: np.ndarray
    instants: np.ndarray
    source_labels: Tuple[str, ...]
    windows: Optional[np.ndarray]
    calendar: str
    units_attr: Optional[str]
    file_counts: Tuple[int, ...] = ()
    centred: Optional[bool] = None


@dataclass(frozen=True)
class MeshGrid:
    """Values on the run's own mesh nodes.

    Attributes
    ----------
    kind : str
        ``"fesom2"``, ``"healpix"``, ``"nodes"`` (another reader with values on
        the nodes of its own mesh), or ``"side"``: 2-D values on the cells and
        sides of a mesh with ``sides`` (``readers._sides.SideStreams``).
    layouts : Mapping[str, str]
        Per source variable, its vertical layout on the source axis:
        ``"2d"`` (no vertical dimension), ``"layer"`` (``K - 1`` layers of
        the full interface table), ``"interface"`` (``K`` interfaces), or,
        in a 2-D run, ``"level"`` for a vertical axis whose kind no read
        needs (a 2-D run takes one index of it).  HEALPix 3-D variables are
        always ``"layer"`` (the reader's scalar rule: ``K - 1`` entries, or
        ``K`` with an empty last level).
    n_nodes : int
        The number of mesh nodes; of cells with ``"side"``.
    data_idx, ncells, order
        HEALPix only: the store index of each node pixel, the store's number
        of cells and its ordering.
    mesh
        The run's mesh, read at each record (its interfaces in use, its
        full table in ``metadata["sigma_full"]``).
    chunk_tables : dict
        HEALPix only: the gather tables of ``data_idx`` (the reader's
        chunk-table cache, kept with the grid, never on the run's mesh).
    """

    kind: str
    layouts: Mapping[str, str]
    n_nodes: int
    data_idx: Optional[np.ndarray] = None
    ncells: Optional[int] = None
    order: Optional[str] = None
    mesh: Any = field(default=None, compare=False, repr=False)
    chunk_tables: Dict[Any, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class LatLonGrid:
    """A rectilinear latitude-longitude grid, both axes increasing.

    Attributes
    ----------
    lon, lat : np.ndarray
        ``(nlon,)``, ``(nlat,)`` float64, strictly increasing, after the flips
        and after dropping a duplicated cyclic column.
    periodic : bool
        True when the grid wraps in longitude (one wrap cell between the last
        column and the first plus 360 degrees).
    flip_lat, flip_lon : bool
        True when the file's axis was descending (the records are flipped
        with it).
    drop_last_lon : bool
        True when the file's last column repeats the first plus 360 degrees
        and is dropped.
    nlon, nlat : int
        The grid's sizes (after the drop).
    vertical : tuple (str, np.ndarray) or None
        The vertical dimension of the stream's first 3-D variable and its
        coordinate values (float64; empty when the dimension has no numeric
        coordinate), or None when no variable has one.
    lon_dim, lat_dim : str
        The file dimensions of the longitude and latitude axes.
    verticals : mapping
        ``{source variable: (vertical dimension, float64 coordinate
        values)}`` for every 3-D source variable of the stream (values
        empty when the dimension has no numeric coordinate, so its top
        level cannot be told); a 2-D variable has no entry.  Lets a run
        refuse a full 3-D role, or ``level: top`` without a numeric
        coordinate, before any output (the read refuses both as the last
        guard).
    """

    lon: np.ndarray
    lat: np.ndarray
    periodic: bool
    flip_lat: bool
    flip_lon: bool
    drop_last_lon: bool
    nlon: int
    nlat: int
    vertical: Optional[Tuple[str, np.ndarray]]
    lon_dim: str = "lon"
    lat_dim: str = "lat"
    verticals: Mapping[str, Tuple[str, np.ndarray]] = dataclasses.field(
        default_factory=dict)


@dataclass(frozen=True)
class HealpixGrid:
    """The pixels of a HEALPix store that is not on the run's own mesh.

    Attributes
    ----------
    nside : int
        The resolution.
    order : str
        ``"nest"`` or ``"ring"``: the order of the pixels in the store.
    ncells : int
        The pixels of a record (``12·nside²``, or those of a regional extract).
    index : np.ndarray or None
        int64, the increasing NEST numbers of the pixels of a regional extract;
        None when the store holds the whole sphere.
    verticals : mapping
        ``{source variable: (vertical dimension, its size)}`` for every source
        variable with more than one level.  The stores are surface first: the
        top level is the first one.
    """

    nside: int
    order: str
    ncells: int
    index: Optional[np.ndarray] = None
    verticals: Mapping[str, Tuple[str, int]] = dataclasses.field(default_factory=dict)


def surface_view(mode_cfg):
    """A 2-D view of ``mode_cfg`` that reads the surface row of a 3-D field.

    ``Fdrift3D`` off and ``sigma_layer`` None (a mesh reader then takes source
    index 0), ``sigma_mean`` off, ``uv_vertical`` back to ``"layer"`` and
    ``w_source`` to None (a 2-D mode cannot carry them, a 3-D run may set them).
    Every other setting is kept.
    """
    return dataclasses.replace(mode_cfg, Fdrift3D=False, sigma_layer=None,
                               sigma_mean=False, uv_vertical="layer", w_source=None)


def role_names(names: Union[Mapping[str, Union[str, Sequence[str]]], Sequence[str]]
               ) -> Dict[str, Tuple[str, ...]]:
    """The ``names`` argument of ``read_stream_record`` as ``{key: (source
    names summed for it, ...)}``: a mapping as it is (a single name made a
    one-tuple), or a plain sequence of names, each its own key."""
    if isinstance(names, Mapping):
        return {str(k): (v,) if isinstance(v, str) else tuple(v) for k, v in names.items()}
    return {str(n): (str(n),) for n in names}


def source_vars(ds: xr.Dataset) -> Tuple[SourceVar, ...]:
    """The :class:`SourceVar` tuple of a dataset opened by ``open_stream``,
    in the order of the stream's source variables (the first is the axis of
    the stream)."""
    try:
        return ds.attrs[SOURCE_VARS_ATTR]
    except KeyError:
        raise ValueError("the dataset was not opened as an auxiliary stream "
                         "(no source time axes attached)") from None


# ----------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------

def _is_zarr_dir(p: Path) -> bool:
    return p.is_dir() and (p.suffix == ".zarr" or (p / ".zattrs").exists()
                           or (p / "zarr.json").exists() or (p / ".zgroup").exists())


def _refuse_grib_file(prefix: str, f: str) -> None:
    if Path(f).suffix.lower() in _GRIB_SUFFIXES:
        raise ValueError(f"{prefix}path {f!r} is a GRIB file; convert to NetCDF or Zarr first")
    p = Path(f)
    if p.is_file():
        with open(p, "rb") as fh:
            if fh.read(4) == b"GRIB":
                raise ValueError(f"{prefix}path {f!r} is a GRIB file; convert to NetCDF or "
                                 "Zarr first")


def stream_paths(spec: "AuxStreamConfig") -> List[str]:
    """The files (and stores) a stream's ``path`` names, in order.

    Each entry is a file, a Zarr store, a kerchunk reference, a glob (its
    matches sorted) or a folder that is not a Zarr store (its entries with a
    NetCDF, Zarr or reference suffix, sorted).  A path that names nothing is
    refused, and so is a GRIB file (by suffix or by its first four bytes).
    """
    prefix = spec.prefix
    out: List[str] = []
    for entry in spec.path:
        text = str(Path(str(entry)).expanduser())
        if any(c in text for c in "*?["):
            found = sorted(_glob.glob(text))
            if not found:
                raise ValueError(f"{prefix}path {entry!r} matches no file")
        else:
            p = Path(text)
            if not p.exists():
                raise ValueError(f"{prefix}path {entry!r} does not exist")
            if p.is_dir() and not _is_zarr_dir(p):
                found = sorted(str(q) for q in p.iterdir()
                               if q.suffix.lower() in _STREAM_SUFFIXES)
                if not found:
                    raise ValueError(f"{prefix}the folder {entry!r} holds no NetCDF, Zarr or "
                                     "reference file")
            else:
                found = [text]
        for f in found:
            _refuse_grib_file(prefix, f)
            if f not in out:
                out.append(f)
    return out


# ----------------------------------------------------------------------------
# the combine
# ----------------------------------------------------------------------------

def _check_file_order(decoded, variable: str, prefix: str = "") -> None:
    """Files of one variable, in time order, must not overlap.

    The last stamp of each file must lie strictly before the first stamp of
    the next (a stamp within ``_timeaxis.TOLERANCE`` of it counts as the
    same: a duplicate).
    """
    for a, b in zip(decoded[:-1], decoded[1:]):
        last, first = a.stamps[-1], b.stamps[0]
        if _ta._same(last, first) or not last < first:
            raise ValueError(f"{prefix}{variable}: {a.path} and {b.path} overlap at "
                             f"{_ta._iso(first)}; leave one of them out")


def _grid_key(ds: xr.Dataset, name: str, time_name: str) -> Dict[str, Tuple[int, Optional[np.ndarray]]]:
    """Per non-time dimension of ``name``: its size and its coordinate values
    (None when the dimension has no coordinate variable)."""
    out = {}
    for d in ds[name].dims:
        if d == time_name:
            continue
        coord = np.asarray(ds[d].values) if d in ds.variables else None
        out[d] = (int(ds.sizes[d]), coord)
    return out


def _same_coord(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and a.dtype.kind == b.dtype.kind and bool(np.array_equal(a, b))


def _first_axis_difference(ref: _ta.ResolvedAxis, other: _ta.ResolvedAxis, ref_name: str,
                           name: str) -> Optional[str]:
    """Text naming the first instant where ``other`` differs from the stream's
    axis ``ref``, or None when they are equal (``_timeaxis.first_difference``)."""
    i = _ta.first_difference(ref, other)
    if i is None:
        return None
    n_ref, n_other = len(ref.instants), len(other.instants)
    if i < n_ref and i < n_other:
        a = ref.instants[i]
        b = _ta._recalendar(other.instants[i], a.calendar)
        if b is not None and _ta._same(a, b):
            return (f"variable {name!r} has another averaging window at {_ta._iso(a)} than "
                    f"the stream (variable {ref_name!r})")
        if b is not None and b < a:
            return (f"variable {name!r} holds {_ta._iso(other.instants[i])}, which the stream "
                    f"(variable {ref_name!r}) does not")
        return f"variable {name!r} lacks {_ta._iso(a)}"
    if i < n_ref:
        return f"variable {name!r} lacks {_ta._iso(ref.instants[i])}"
    return (f"variable {name!r} holds {_ta._iso(other.instants[i])}, which the stream "
            f"(variable {ref_name!r}) does not")


def stream_record(ds: xr.Dataset, name: str, index: int) -> xr.DataArray:
    """Record ``index`` of the variable ``name`` of an opened stream, from the file that holds it.

    The value is that of ``ds[name].isel(time=index)``.  Taken from the variable concatenated
    over all files, a record costs a pass over the task graph of all records of the stream:
    seconds for ten years of hourly wind.  A dataset without the variables file by file (not
    made by :func:`combine_source_variables`) is read in that way."""
    parts = ds.attrs.get(_FILE_PARTS_ATTR, {}).get(name)
    if parts is None:
        return ds[name].isel(time=int(index))
    ends, files, time_name = parts
    k = bisect.bisect_right(ends, int(index))
    return files[k].isel({time_name: int(index) - (ends[k - 1] if k else 0)})


def _centred(ds: xr.Dataset, time_name: str) -> Optional[bool]:
    """What the time bounds of one file, its times not decoded, say about its stamps
    (``SourceVar.centred``): the bounds are numbers in the units of the time coordinate (CF)."""
    time = ds[time_name]
    bounds = ds.variables.get(time.attrs.get("bounds"))
    if (bounds is None or bounds.shape != (time.size, 2) or not np.issubdtype(time.dtype, np.number)
            or bounds.attrs.get("units", time.attrs.get("units")) != time.attrs.get("units")):
        return None
    t, low, high = (np.asarray(a, dtype=np.float64) for a in (time.values, *bounds.values.T))
    return _ta.stamps_centred(t - low, high - low)


def combine_source_variables(spec: "AuxStreamConfig", names: Sequence[str],
                             open_file: Callable[[str], xr.Dataset], *,
                             time_name: str = "time",
                             files: Optional[Sequence[str]] = None,
                             ) -> Tuple[xr.Dataset, Tuple[SourceVar, ...]]:
    """Combine the source variables of a stream across its files.

    1. **Header pass**: every file is opened once by ``open_file`` (which
       must open it with ``decode_times=False`` and name its time dimension
       ``time_name``); each requested source variable is mapped to the files
       holding it; a file holding none of them (a static mask or orography
       file in the forcing folder) is never read further.  A variable in no file is
       refused, listing the variables present.
    2. **Decode**: one ``_timeaxis.FileAxis`` per (file, variable), its raw
       numbers with the file's own ``units`` and ``calendar`` (output schedules
       are never read, time bounds only for ``SourceVar.centred``), decoded by
       ``_timeaxis.decode_files`` with the stream's ``time_offset``.
    3. **One calendar**: ``_timeaxis._unify_calendars`` over the decoded files
       of ALL variables together, in both clock forms; the files' epochs are
       neither checked nor converted (``epochs=False``: never read after
       decoding, so ``days since 0001-01-01`` does not refuse later stamps).
    4. **Per variable**: ``_timeaxis.decoded_stamps`` (each file strictly
       increasing, files ordered by their first stamp), then no two files
       overlapping or sharing a stamp; with the stamp options the records are
       resolved by ``_timeaxis._options_records`` on that unified list (the
       windows, the convention of the stamps and the no-gap rule), otherwise
       the instants are the stamps.  The files are concatenated along time by
       position (no alignment), after the non-time coordinates of every file
       were found identical to the first file's.
    5. **One axis**: every variable must hold exactly the instants (and
       windows) of the first one, compared by ``_timeaxis.first_difference``.

    Parameters
    ----------
    spec : AuxStreamConfig or EddyVelocityConfig
        The stream (its name, path and clock, and the head of its messages).
    names : sequence of str
        The source variables in role order (each name of each role); the
        first one gives the stream's axis.
    open_file : callable
        ``open_file(path) -> xr.Dataset`` opened with ``decode_times=False``,
        its time dimension named ``time_name``; the data should be lazy (a
        record is read only when asked for).  A file carrying none of
        ``names`` is never read past this pass (a static file in the
        forcing folder), so ``open_file`` may return it unnormalised.
    time_name : str
        The time dimension name in the opened files.
    files : sequence of str, optional
        The files to read; default :func:`stream_paths` of ``spec``.

    Returns
    -------
    (ds, source_vars)
        ``ds`` holds the source variables, the time dimension named ``time``
        with the record index ``0 … n−1`` as its coordinate; the
        :class:`SourceVar` of each variable, in ``names`` order.

    Raises
    ------
    ValueError
        Every refusal begins with the head of ``spec`` (``data.aux_streams.<name>:``).
    """
    prefix = spec.prefix
    names = list(dict.fromkeys(names))
    paths = list(files) if files is not None else stream_paths(spec)
    # 1. header pass
    opened: Dict[str, xr.Dataset] = {}
    holders: Dict[str, List[str]] = {n: [] for n in names}
    present: List[str] = []
    for p in paths:
        ds = open_file(p)
        opened[p] = ds
        for v in ds.data_vars:
            if v not in present:
                present.append(str(v))
        for n in names:
            if n in ds.data_vars:
                holders[n].append(p)
    for n in names:
        if not holders[n]:
            raise ValueError(f"{prefix}variable {n!r} is in none of the files of the stream; "
                             f"present: {', '.join(sorted(present)) or 'none'}")
    # 2. decode, every (file, variable) on its own
    opts = _ta.TimeOptions(stamp=spec.time_stamp, window=spec.time_window,
                           offset=spec.time_offset, fill_gaps=spec.fill_gaps)
    opts.validate()
    offset = (_ta._parse_offset(opts.offset) if opts.offset is not None
              else timedelta(0))
    decoded: Dict[str, list] = {}
    for n in names:
        axes = []
        for p in holders[n]:
            ds = opened[p]
            if time_name not in ds[n].dims or time_name not in ds.variables:
                raise ValueError(f"{prefix}{n}: {p} has no time axis {time_name!r}")
            t = ds[time_name]
            units = t.attrs.get("units")
            if units is None:
                raise ValueError(f"{prefix}{n}: the time axis of {p} has no units "
                                 "('<unit> since <date>'); repair the file or leave it out")
            axes.append(_ta.FileAxis(values=np.asarray(t.values), units=str(units),
                                     calendar=str(t.attrs.get("calendar", "standard")),
                                     bounds=None, schedule=None, path=p))
        try:
            decoded[n] = _ta.decode_files(axes, offset, n)
        except ValueError as exc:
            raise ValueError(f"{prefix}{exc}") from None
    # 3. one calendar for the whole stream
    every = [d for n in names for d in decoded[n]]
    try:
        _ta._unify_calendars(every, prefix.removesuffix(": "), epochs=False)
    except ValueError as exc:
        raise ValueError(f"{prefix}{exc}") from None
    # 4. per variable: order, records, grid, concatenation
    grid_ref: Dict[str, Tuple[int, Optional[np.ndarray], str]] = {}
    out_vars: Dict[str, xr.Variable] = {}
    out_coords: Dict[str, xr.Variable] = {}
    file_parts: Dict[str, Tuple[Tuple[int, ...], Tuple[xr.DataArray, ...], str]] = {}
    result: List[SourceVar] = []
    axes_resolved: List[_ta.ResolvedAxis] = []
    for n in names:
        try:
            ordered, stamps = _ta.decoded_stamps(decoded[n], n)
            _check_file_order(ordered, n)
            if opts.explicit:
                recs, means = _ta._options_records(ordered, opts, n)
                axis = _ta._to_axis(recs, means, "options")
            else:
                axis = _ta.ResolvedAxis(instants=_ta._objects(stamps), windows=None,
                                        source="stamps")
        except ValueError as exc:
            raise ValueError(f"{prefix}{exc}") from None
        parts = []
        for d in ordered:
            ds = opened[d.path]
            for dim, (size, coord) in _grid_key(ds, n, time_name).items():
                if dim not in grid_ref:
                    grid_ref[dim] = (size, coord, d.path)
                    continue
                rsize, rcoord, rpath = grid_ref[dim]
                if size != rsize or not _same_coord(coord, rcoord):
                    raise ValueError(
                        f"{prefix}{n}: {d.path} is on another grid (its {dim!r} differs from "
                        f"that of {rpath}); a stream holds one grid — leave the file out or "
                        "put it into another stream")
            part = ds[[n]]
            if time_name in part.coords:
                part = part.drop_vars(time_name)
            parts.append(part)
        ends = tuple(int(e) for e in np.cumsum([p.sizes[time_name] for p in parts]))
        file_parts[n] = (ends, tuple(p[n] for p in parts), time_name)
        if len(parts) > 1:
            # one record per chunk: the concatenation stays lazy
            parts = [p.chunk({time_name: 1}) for p in parts]
        combined = (parts[0] if len(parts) == 1 else
                    xr.concat(parts, dim=time_name, join="override", coords="minimal",
                              compat="override", data_vars="all"))
        out_vars[n] = combined[n].variable
        for c, cv in combined.coords.items():
            if c not in out_coords and time_name not in cv.dims:
                out_coords[c] = cv.variable
        source = _ta._objects(stamps)
        first_file = opened[ordered[0].path]
        units_attr = first_file[n].attrs.get("units")
        result.append(SourceVar(
            name=n, files=tuple(d.path for d in ordered), source_stamps=source,
            instants=axis.instants, source_labels=tuple(_ta._iso(t) for t in source),
            windows=axis.windows, calendar=ordered[0].calendar,
            units_attr=None if units_attr is None else str(units_attr),
            file_counts=tuple(len(d.stamps) for d in ordered),
            centred=(_centred(first_file, time_name)
                     if spec.time_averaging == "mean" else None)))
        axes_resolved.append(axis)
    # 5. one axis for the stream
    for sv, axis in zip(result[1:], axes_resolved[1:]):
        why = _first_axis_difference(axes_resolved[0], axis, result[0].name, sv.name)
        if why is not None:
            raise ValueError(f"{prefix}{why}; variables at different cadences or with "
                             "different records go into separate streams")
    n_rec = len(result[0].instants)
    out = xr.Dataset({n: out_vars[n] for n in names}, coords=out_coords)
    if time_name != "time":
        out = out.rename_dims({time_name: "time"})
    out = out.assign_coords(time=xr.Variable(("time",), np.arange(n_rec, dtype=np.int64),
                                             {"long_name": "record index of the stream"}))
    out.attrs[SOURCE_VARS_ATTR] = tuple(result)
    out.attrs[_FILE_PARTS_ATTR] = file_parts
    out.attrs["kelp_stream"] = spec.name
    return out, tuple(result)
