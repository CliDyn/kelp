"""Static gridded inputs of the in-run statistics: fields and references.

**Fields** (``statistics.fields``).  A variable on a grid of the section,
dims ``(field, lat, lon)`` or ``(lat, lon)`` on a lon-lat grid, ``(field,
cell)`` or ``(cell,)`` on a HEALPix grid, ``cell`` of the full length ``12 *
nside**2`` in NEST order (also for a grid with a ``box``: the cells of the box
are taken from it).  The optional leading ``field`` dim gives the entries of
the field.  The file's ``lon`` / ``lat`` coordinates must equal the grid's
cell centres to 1e-9 relative, the rule of the label files; a file is never
reordered.  CF scale, offset and fill are applied (``mask_and_scale``); the
array keeps the decoded float type (float32 or float64; any other decoded
type becomes float64) and is read-only.

A field value is a function of position alone.  On a lon-lat grid it is the
**bilinear** interpolation between the four surrounding cell CENTRES
(:func:`bilinear`): periodic in longitude on a grid that spans 360 degrees,
NaN outside the hull of the centres, NaN when any of the four corners is NaN
(even one of weight 0), NaN at a non-finite position.  Bilinear needs at
least 2 x 2 centres; a field on a smaller grid is refused.  On a HEALPix grid
the value is the one of the pixel that holds the position (NaN outside a
``box``).

**References** (``statistics.references``).  A mean velocity, the eastward
component ``u`` and the northward component ``v`` in m s-1, with the dims of
a field where the leading dim is ``layer``: present exactly when the
reference is bound to ``depth_bins`` (3-D runs), with one layer per depth
bin.  Each component is decoded once, layer by layer, to int32 ``I(u_ref) =
rint(u_ref / quantum)`` with the quantum and bound of ``u`` (``v`` with
those of ``v``): the mask of NaN and fill values is taken first and stored as
:data:`REFERENCE_INVALID`; a finite value beyond its component's bound is
refused with the variable, layer and cell; a component whose ``i_max`` does
not stay below ``2**31 - 1`` is refused.

The module needs NumPy, Numba (with a Python fallback) and the statistics'
grids, quantities and configuration types; xarray only when a file is read.
Nothing of the tracking loop is imported.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np

from .config import FieldSpec, ReferenceSpec
from .grids import REL_TOL, _centres_of, _check_nest_ids, _coords_equal, _head, _readonly
from .quantities import Quantity, integer_samples

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = ["REFERENCE_INVALID", "FieldInput", "ReferenceInput", "bilinear", "field_shape",
           "load_field", "reference_shape", "load_reference"]

#: The stored value of a reference cell without a value (NaN or fill in the file).
REFERENCE_INVALID = -2 ** 31
#: An int32 sample must have its ``i_max`` below this.
_INT32_LIMIT = 2 ** 31 - 1


# ---------------------------------------------------------------------------
# The bilinear kernel
# ---------------------------------------------------------------------------

@njit(cache=True)
def _last_le(a: np.ndarray, x: float) -> int:
    """Index of the last element of the ascending ``a`` that is ``<= x``
    (``-1`` when none is): ``searchsorted(a, x, "right") - 1``."""
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@njit(cache=True)
def _bilinear_at(data: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
                 x: float, y: float) -> float:
    """The bilinear value of ``data`` at one position (see :func:`bilinear`)."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return np.nan
    nlon = lon_c.shape[0]
    nlat = lat_c.shape[0]
    c0 = lon_c[0]
    cl = lon_c[nlon - 1]
    k = np.floor((x - c0) / 360.0)
    ls = x - 360.0 * k
    if ls < c0:
        ls += 360.0
    if y < lat_c[0] or y > lat_c[nlat - 1]:
        return np.nan
    j = min(_last_le(lat_c, y), nlat - 2)
    ty = (y - lat_c[j]) / (lat_c[j + 1] - lat_c[j])
    if ls > cl:
        if not full_turn:
            return np.nan
        i = nlon - 1
        i1 = 0
        tx = (ls - cl) / ((c0 + 360.0) - cl)
    else:
        i = min(_last_le(lon_c, ls), nlon - 2)
        i1 = i + 1
        tx = (ls - lon_c[i]) / (lon_c[i1] - lon_c[i])
    f00 = float(data[j, i])
    f10 = float(data[j, i1])
    f01 = float(data[j + 1, i])
    f11 = float(data[j + 1, i1])
    if math.isnan(f00) or math.isnan(f10) or math.isnan(f01) or math.isnan(f11):
        return np.nan
    return (1.0 - ty) * ((1.0 - tx) * f00 + tx * f10) + ty * ((1.0 - tx) * f01 + tx * f11)


@njit(parallel=True, cache=True)
def _bilinear_kernel(data: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
                     lon: np.ndarray, lat: np.ndarray, mask: np.ndarray,
                     out: np.ndarray) -> None:
    """:func:`_bilinear_at` for every particle of ``mask``, NaN for the others."""
    for p in prange(lon.shape[0]):
        if mask[p]:
            out[p] = _bilinear_at(data, lon_c, lat_c, full_turn, lon[p], lat[p])
        else:
            out[p] = np.nan


def bilinear(data2d: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
             lon: Any, lat: Any, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Bilinear interpolation between cell centres, particle by particle.

    Parameters
    ----------
    data2d : ndarray of float32 or float64, shape (nlat, nlon)
        Values at the cell centres, ``data2d[j, i]`` at ``(lon_c[i], lat_c[j])``.
    lon_c, lat_c : ndarray of float64
        Strictly increasing cell centres, at least two each.
    full_turn : bool
        The grid spans 360 degrees of longitude: the last column and the first
        are neighbours across the seam.
    lon, lat : array_like of float, shape (P,)
        Positions in degrees; any longitude branch.
    mask : ndarray of bool, shape (P,), optional
        The particles to evaluate (default: all).

    Returns
    -------
    ndarray of float64, shape (P,)
        NaN outside ``mask``, at a non-finite position, outside the hull of
        the centres, or where any of the four corners is NaN.

    Notes
    -----
    The longitude is moved to the grid's branch, ``k = floor((lon - lon_c[0])
    / 360)``, ``ls = lon - 360 k`` (plus 360 when it rounds below
    ``lon_c[0]``), so one point gives the same bits on every branch whose
    shift is exact.  With ``j`` the last row centre ``<= lat`` (at most
    ``nlat - 2``) and ``i`` the last column centre ``<= ls`` (at most
    ``nlon - 2``), or across the seam ``i = nlon - 1``, ``i + 1 -> 0`` with
    the gap ``(lon_c[0] + 360) - lon_c[-1]``::

        F = (1 - ty) ((1 - tx) f00 + tx f10) + ty ((1 - tx) f01 + tx f11)

    One compiled kernel per particle (no fast-math), the same expressions in
    the Python fallback.
    """
    lon = np.ascontiguousarray(np.asarray(lon, dtype=np.float64).reshape(-1))
    lat = np.ascontiguousarray(np.asarray(lat, dtype=np.float64).reshape(-1))
    if lon.shape != lat.shape:
        raise ValueError(f"bilinear: lon has shape {lon.shape}, lat {lat.shape}; valid: "
                         "one position per particle in each")
    if mask is None:
        m = np.ones(lon.shape[0], dtype=np.bool_)
    else:
        m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_).reshape(-1))
        if m.shape != lon.shape:
            raise ValueError(f"bilinear: mask has shape {m.shape}, the positions "
                             f"{lon.shape}; valid: one flag per particle")
    data = np.ascontiguousarray(data2d)
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64)
    out = np.empty(lon.shape[0], dtype=np.float64)
    _bilinear_kernel(data, np.ascontiguousarray(lon_c, dtype=np.float64),
                     np.ascontiguousarray(lat_c, dtype=np.float64), bool(full_turn),
                     lon, lat, m, out)
    return out


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

class FieldInput:
    """A decoded field (read-only).

    Attributes
    ----------
    name : str
        The field's name in the configuration.
    grid : str
        The name of its grid.
    kind : str
        ``"lonlat"`` or ``"healpix"``.
    n_entries : int
        The length of the field dim (1 without it).
    data : ndarray
        ``(n_entries, nlat, nlon)`` or ``(n_entries, n_cells)``, the decoded
        float type, read-only.
    nbytes : int
        Bytes of ``data``.
    """

    def __init__(self, name: str, grid_obj: Any, data: np.ndarray) -> None:
        self.name = name
        self.grid = grid_obj.name
        self.kind = grid_obj.kind
        self.data = _readonly(np.ascontiguousarray(data))
        self.n_entries = int(self.data.shape[0])
        self.nbytes = int(self.data.nbytes)
        self._grid = grid_obj
        if self.kind == "lonlat":
            self._lon_c = _readonly(grid_obj.lon_centres())
            self._lat_c = _readonly(grid_obj.lat_centres())
            self._full_turn = bool(grid_obj._full_turn)

    def at(self, entry: int, lon: Any, lat: Any,
           mask: Optional[np.ndarray] = None) -> np.ndarray:
        """The field's value of one entry at positions.

        Parameters
        ----------
        entry : int
            ``0 ... n_entries - 1``.
        lon, lat : array_like of float, shape (P,)
            Positions in degrees, geographic; any longitude branch.
        mask : ndarray of bool, shape (P,), optional
            The particles to evaluate (default: all).

        Returns
        -------
        ndarray of float64, shape (P,)
            Bilinear on a lon-lat grid, the value of the pixel on a HEALPix
            grid; NaN outside ``mask`` and where the field has no value.
        """
        e = int(entry)
        if not 0 <= e < self.n_entries:
            raise IndexError(f"statistics.fields.{self.name}: entry {e} does not exist; "
                             f"valid: 0 ... {self.n_entries - 1}")
        if self.kind == "lonlat":
            return bilinear(self.data[e], self._lon_c, self._lat_c, self._full_turn,
                            lon, lat, mask)
        lon = np.asarray(lon, dtype=np.float64).reshape(-1)
        lat = np.asarray(lat, dtype=np.float64).reshape(-1)
        out = np.full(lon.shape[0], np.nan, dtype=np.float64)
        sel = (np.arange(lon.shape[0]) if mask is None
               else np.flatnonzero(np.asarray(mask, dtype=np.bool_).reshape(-1)))
        cell = self._grid.cell_of(lon[sel], lat[sel])
        vals = self.data[e][np.maximum(cell, 0)].astype(np.float64)
        out[sel] = np.where(cell >= 0, vals, np.nan)
        return out


class ReferenceInput:
    """A decoded reference velocity (read-only).

    Attributes
    ----------
    name : str
        The reference's name in the configuration.
    grid : str
        The name of its grid.
    depth_bins : str or None
        The name of its depth bins (one layer per bin; ``None``: one layer).
    iu, iv : ndarray of int32, shape (n_layers, n_cells)
        ``I(u_ref)`` with the quantum of ``u``, ``I(v_ref)`` with that of
        ``v``; :data:`REFERENCE_INVALID` where the file has no value.
    nbytes : int
        Bytes of ``iu`` and ``iv``.
    """

    def __init__(self, name: str, grid: str, depth_bins: Optional[str], iu: np.ndarray,
                 iv: np.ndarray) -> None:
        self.name = name
        self.grid = grid
        self.depth_bins = depth_bins
        self.iu = _readonly(np.ascontiguousarray(iu, dtype=np.int32))
        self.iv = _readonly(np.ascontiguousarray(iv, dtype=np.int32))
        self.n_layers = int(self.iu.shape[0])
        self.nbytes = int(self.iu.nbytes + self.iv.nbytes)

    def at(self, cell: Any, layer: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The integer reference at cells and layers.

        Parameters
        ----------
        cell, layer : array_like of int, shape (P,)
            Grid cell and layer of each particle; ``-1``: outside.

        Returns
        -------
        (ndarray of int64, ndarray of int64, ndarray of bool)
            ``I(u_ref)``, ``I(v_ref)`` (0 where not valid) and ``valid``:
            false where ``cell < 0``, ``layer < 0`` or either component holds
            :data:`REFERENCE_INVALID`.
        """
        cell = np.asarray(cell, dtype=np.int64).reshape(-1)
        layer = np.asarray(layer, dtype=np.int64).reshape(-1)
        valid = (cell >= 0) & (layer >= 0)
        c = np.where(valid, cell, 0)
        k = np.where(valid, layer, 0)
        a = self.iu[k, c]
        b = self.iv[k, c]
        valid &= (a != REFERENCE_INVALID) & (b != REFERENCE_INVALID)
        return (np.where(valid, a, 0).astype(np.int64), np.where(valid, b, 0).astype(np.int64),
                valid)


# ---------------------------------------------------------------------------
# File rules
# ---------------------------------------------------------------------------

def _check_grid_name(path: str, bound: str, grid: Any) -> None:
    if bound != grid.name:
        raise ValueError(f"{path}.grid: bound to {bound!r}, given grid {grid.name!r}; "
                         f"valid: {bound}")


def _check_two_by_two(path: str, grid: Any) -> None:
    if grid.kind == "lonlat" and (grid.nlon < 2 or grid.nlat < 2):
        raise ValueError(f"{path}.grid: grid {grid.name!r} has {grid.nlon} x {grid.nlat} "
                         "cells (lon x lat); bilinear needs at least 2 x 2 cell centres; "
                         "valid: a lon-lat grid of at least 2 columns and 2 rows")


def _gridded_variable(ds: Any, path: str, key: str, file: str, var: str, grid: Any,
                      lead: str, lead_rule: Optional[bool], hint: str = "") -> Tuple[Any, int]:
    """The variable ``var`` of an open dataset with its dims and coordinates checked.

    ``lead_rule``: ``None`` the leading dim ``lead`` is optional, ``True``
    required, ``False`` absent.  Returns ``(variable, length of lead)`` (1
    without it).  On a lon-lat grid the file's ``lon`` and ``lat`` must equal
    the grid's cell centres to 1e-9 relative; on a HEALPix grid ``cell`` has
    ``12 * nside**2`` entries and a ``cell`` or ``pixel`` coordinate is the
    ascending NEST sequence.
    """
    if var not in ds.variables:
        raise ValueError(f"{path}.{key}: {var!r} is not a variable of {file}; "
                         f"valid: {', '.join(sorted(map(str, ds.data_vars)))}")
    da = ds[var]
    dims = tuple(da.dims)
    base = ("lat", "lon") if grid.kind == "lonlat" else ("cell",)
    if lead_rule is None:
        forms = ((lead,) + base, base)
    elif lead_rule:
        forms = ((lead,) + base,)
    else:
        forms = (base,)
    if dims not in forms:
        raise ValueError(f"{path}: {var!r} has dims {dims}; valid on the {grid.kind} grid "
                         f"{grid.name!r}: {' or '.join(map(str, forms))}{hint}")
    n_lead = int(da.sizes[lead]) if lead in dims else 1
    if n_lead < 1:
        raise ValueError(f"{path}: {var!r} has an empty {lead} dim; valid: at least one "
                         f"entry along {lead}")
    if grid.kind == "lonlat":
        for axis, edges in (("lon", grid.lon_edges), ("lat", grid.lat_edges)):
            if axis not in ds.variables:
                raise ValueError(f"{path}: {file} has no {axis!r} coordinate; valid: the "
                                 f"cell centres of grid {grid.name!r}")
            fc = np.asarray(ds[axis].values, dtype=np.float64)
            gc = _centres_of(edges)
            if not _coords_equal(fc, gc, float(edges[1] - edges[0])):
                raise ValueError(f"{path}: the file's {axis} coordinate {_head(fc)} does not "
                                 f"equal the cell centres of grid {grid.name!r} {_head(gc)} "
                                 f"(to {REL_TOL:g} relative); valid: the grid's cell centres "
                                 "(the file is not reordered)")
    else:
        npix = 12 * int(grid.nside) ** 2
        if int(da.sizes["cell"]) != npix:
            raise ValueError(f"{path}: the cell dim of {var!r} has length "
                             f"{int(da.sizes['cell'])}; valid: {npix} (12 * nside**2 of grid "
                             f"{grid.name!r}, NEST order)")
        for cname in ("cell", "pixel"):
            if cname in ds.variables and tuple(ds[cname].dims) == ("cell",):
                _check_nest_ids(np.asarray(ds[cname].values), npix, path, cname)
    return da, n_lead


def _float_type(dtype: Any) -> np.dtype:
    """The kept type of a decoded field: float32 and float64 stay, anything else is float64."""
    dt = np.dtype(dtype)
    return dt if dt in (np.dtype(np.float32), np.dtype(np.float64)) else np.dtype(np.float64)


def _grid_shape(grid: Any) -> Tuple[int, ...]:
    return (int(grid.nlat), int(grid.nlon)) if grid.kind == "lonlat" else (int(grid.n_cells),)


def _open(file: str) -> Any:
    import xarray as xr

    return xr.open_dataset(file, decode_times=False, mask_and_scale=True)


def field_shape(spec: FieldSpec, grid: Any) -> Tuple[int, Tuple[int, ...], np.dtype]:
    """``(n_entries, grid shape, dtype)`` of a field, from the file's metadata only.

    The grid shape is ``(nlat, nlon)`` or ``(n_cells,)``; the dtype is the
    decoded float type :func:`load_field` keeps.  The dims, the coordinates
    and the grid are checked as :func:`load_field` checks them; no value of
    the variable is read.
    """
    path = f"statistics.fields.{spec.name}"
    _check_grid_name(path, spec.grid, grid)
    _check_two_by_two(path, grid)
    with _open(spec.file) as ds:
        da, n = _gridded_variable(ds, path, "var", spec.file, spec.var, grid, "field", None)
        dtype = _float_type(da.dtype)
    return n, _grid_shape(grid), dtype


def load_field(spec: FieldSpec, grid: Any) -> FieldInput:
    """The decoded field of a parsed ``statistics.fields`` entry on its built grid.

    Raises
    ------
    ValueError
        A grid of another name; a lon-lat grid with fewer than 2 columns or
        2 rows; the variable missing; dims other than ``(field, lat, lon)``
        / ``(lat, lon)`` (lon-lat) or ``(field, cell)`` / ``(cell,)``
        (HEALPix); coordinates that do not equal the grid's cell centres; a
        ``cell`` dim of another length than ``12 * nside**2`` or pixel ids
        out of the ascending NEST order.
    """
    path = f"statistics.fields.{spec.name}"
    _check_grid_name(path, spec.grid, grid)
    _check_two_by_two(path, grid)
    box = grid.kind == "healpix" and getattr(grid, "box", None) is not None
    with _open(spec.file) as ds:
        da, n = _gridded_variable(ds, path, "var", spec.file, spec.var, grid, "field", None)
        dtype = _float_type(da.dtype)
        if box:
            # entry by entry: one full-length entry in memory at a time
            vals = np.empty((n, grid.n_cells), dtype=dtype)
            for k in range(n):
                e = da.isel(field=k) if "field" in da.dims else da
                vals[k] = np.asarray(e.values).astype(dtype, copy=False).reshape(-1)[grid.pixel]
        else:
            vals = np.asarray(da.values).astype(dtype, copy=False)
    if grid.kind == "lonlat":
        vals = vals.reshape((n, int(grid.nlat), int(grid.nlon)))
    elif not box:
        vals = vals.reshape((n, 12 * int(grid.nside) ** 2))
    return FieldInput(spec.name, grid, vals)


def _check_int32(name: str, comp: str, q: Quantity) -> None:
    if q.i_max >= _INT32_LIMIT:
        raise ValueError(
            f"statistics.quantities.{comp}: max / quantum = {q.max!r} / {q.quantum!r} gives "
            f"i_max {q.i_max}, but the reference {name!r} (statistics.references.{name}) is "
            f"stored as int32, which needs i_max < 2**31 - 1; valid: a larger "
            f"statistics.quantities.{comp}.quantum or a smaller max")


def _layer_hint(depth_bins: Any) -> str:
    if depth_bins is None:
        return " (a reference without depth_bins has no layer dim)"
    return (f" (a reference bound to depth_bins {depth_bins.name!r} has a layer dim of "
            f"{depth_bins.n} entries, one per depth bin)")


def reference_shape(spec: ReferenceSpec, grid: Any,
                    depth_bins: Any = None) -> Tuple[int, Tuple[int, ...]]:
    """``(n_layers, grid shape)`` of a reference, from the file's metadata only.

    Parameters
    ----------
    spec : ReferenceSpec
    grid : grid
        The built grid the reference is bound to.
    depth_bins : DepthBins, optional
        Given exactly when ``spec.depth_bins`` is set: the layer dim is then
        required, with one entry per bin; without, refused.

    Both components are checked as :func:`load_reference` checks them; no
    value is read.
    """
    path = f"statistics.references.{spec.name}"
    _check_grid_name(path, spec.grid, grid)
    with _open(spec.file) as ds:
        n = _reference_variables(ds, spec, grid, depth_bins)
    return n, _grid_shape(grid)


def _reference_variables(ds: Any, spec: ReferenceSpec, grid: Any, depth_bins: Any) -> int:
    path = f"statistics.references.{spec.name}"
    if getattr(depth_bins, "name", None) != spec.depth_bins:
        raise ValueError(f"{path}.depth_bins: the reference is bound to "
                         f"{spec.depth_bins!r}, given depth bins "
                         f"{getattr(depth_bins, 'name', None)!r}; valid: the depth bins of "
                         "the reference")
    n_layers = 1
    for key, var in (("u", spec.u), ("v", spec.v)):
        _da, n = _gridded_variable(ds, path, key, spec.file, var, grid, "layer",
                                   depth_bins is not None, _layer_hint(depth_bins))
        if depth_bins is not None and n != depth_bins.n:
            raise ValueError(f"{path}: the layer dim of {var!r} has length {n}; valid: "
                             f"{depth_bins.n} (one layer per bin of depth_bins "
                             f"{depth_bins.name!r})")
        n_layers = n
    return n_layers


def load_reference(spec: ReferenceSpec, grid: Any, depth_bins: Any, q_u: Quantity,
                   q_v: Quantity) -> ReferenceInput:
    """The decoded reference of a parsed ``statistics.references`` entry.

    Parameters
    ----------
    spec : ReferenceSpec
    grid : grid
        The built grid the reference is bound to.
    depth_bins : DepthBins or None
        Given exactly when ``spec.depth_bins`` is set (see
        :func:`reference_shape`).
    q_u, q_v : Quantity
        The fixed-point rules of ``u`` and ``v``: ``iu`` takes the quantum and
        bound of ``q_u``, ``iv`` those of ``q_v``.

    Returns
    -------
    ReferenceInput

    Raises
    ------
    ValueError
        A component whose ``i_max`` is ``2**31 - 1`` or more; the file
        rules of :func:`reference_shape`; a finite value beyond the bound of
        its component (the message names the variable, the layer and the
        cell).
    """
    path = f"statistics.references.{spec.name}"
    _check_grid_name(path, spec.grid, grid)
    _check_int32(spec.name, "u", q_u)
    _check_int32(spec.name, "v", q_v)
    with _open(spec.file) as ds:
        n_layers = _reference_variables(ds, spec, grid, depth_bins)
        out = {}
        for key, var, q in (("u", spec.u, q_u), ("v", spec.v, q_v)):
            da = ds[var]
            if "layer" not in da.dims:
                da = da.expand_dims("layer")
            stored = np.empty((n_layers, grid.n_cells), dtype=np.int32)
            for k in range(n_layers):
                vals = np.asarray(da.isel(layer=k).values, dtype=np.float64).reshape(-1)
                if grid.kind == "healpix" and getattr(grid, "box", None) is not None:
                    vals = vals[grid.pixel]
                isamp, finite, beyond = integer_samples(vals, q)
                if beyond.any():
                    c = int(np.flatnonzero(beyond)[0])
                    where = _cell_text(grid, c)
                    raise ValueError(
                        f"{path}.{key}: {var!r} holds {float(vals[c])!r} m s-1 at layer {k}, "
                        f"cell {c}{where}, beyond the bound of {key} (|value| <= "
                        f"{q.max!r} m s-1 at quantum {q.quantum!r}); valid: values within "
                        f"the bound, or a larger statistics.quantities.{key}.max")
                stored[k] = np.where(finite, isamp, REFERENCE_INVALID)
            out[key] = stored
    return ReferenceInput(spec.name, grid.name, spec.depth_bins, out["u"], out["v"])


def _cell_text(grid: Any, c: int) -> str:
    """`` (lon .., lat ..)`` of a cell's centre, or its NEST pixel on HEALPix."""
    if grid.kind == "lonlat":
        i, j = c % grid.nlon, c // grid.nlon
        return (f" (lon {float(_centres_of(grid.lon_edges)[i])!r}, "
                f"lat {float(_centres_of(grid.lat_edges)[j])!r})")
    return f" (NEST pixel {int(grid.pixel[c])})"
