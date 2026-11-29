#!/usr/bin/env python3
"""Offline vertical velocity from continuity on HEALPix stores.

Reads the layer velocities u, v and the sea-surface height of a HEALPix
store (whole sphere, NEST order) and writes w on the interfaces of the
vertical table into a Zarr store in the DestinE layout, which the KELP
HEALPix reader takes through ``data.ncinput_w``. The method is
:func:`kelp.w_reconstruct_healpix.reconstruct_w_record` (top-down
continuity from d(zos)/dt, finite volumes on the pixels, optional
conservative filter, coastal ring-1 fill, w = 0 at the bed); this script
is the driver: inputs, d(zos)/dt, the output store, resume.

- **Inputs.** u, v and zos from ``source.path``; v from ``source.v_path``
  and zos from ``source.eta_path`` when set (each on the same time axis and
  cells). Names: ``source.var_u`` / ``var_v`` / ``var_eta``, else the HEALPix
  reader's aliases (a set but absent name raises). u and v on K-1 levels,
  or K with an empty K-th level (checked at every record read). Refused: a
  regional extract (``healpix_index``), RING order, a store without a
  HEALPix ``crs``, a single record.
- **Interface table.** The store's ``level_interfaces_m`` wins; else
  ``source.levels`` (an aux3d path or a list of K depths); both given and
  different, or neither: refused. It must start at 0 m.
- **d(zos)/dt** from the real record intervals: centred inside the store,
  one-sided (forward / backward) at its first and last record. A record
  whose inputs are not filled (a ``filled_<var>`` flag other than 1 in the
  store that holds the variable: u, v at t; zos at the records of the
  difference) is skipped with a warning; ``main`` then returns 2.
- **Output** ``output.path`` (Zarr): ``<var_w>`` float32 ``(time, level_w,
  cell)``, positive up, NaN on land, below the bed and in wet columns
  without zos; ``level_w`` int32 1..K; ``level_w_depth`` the table;
  ``time`` the source's full axis (values, units, calendar, dtype);
  ``crs`` copied; ``filled_<var_w>`` 1 per written record. Chunks
  ``(1, 1, nside**2)``. Created once (metadata, coordinates, zero flags),
  then per record one region write of the data, then its flag: a record
  killed in between keeps flag 0 and is recomputed.
- **Resume.** A re-run computes the records of ``time_range`` whose flag is
  not 1; other method settings, sources, names, table, cells or time axis
  than the store was written with are refused, naming the attribute.
  Parallel jobs on disjoint ``time_range`` are safe once the store exists.

Usage::

    python utils/reconstruct_w_healpix.py config.yaml

See ``utils/reconstruct_w_healpix.example.yaml`` for the configuration and
``docs/w_reconstruction.md`` for the method.
"""
from __future__ import annotations

import argparse
import math
import sys
import time as _time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from kelp import __version__ as _KELP_VERSION  # noqa: E402
from kelp.readers import extract_time_info  # noqa: E402
from kelp.readers.healpix import (_ETA_ALIASES, _LEVELS_VAR,  # noqa: E402
                                  _U_ALIASES, _V_ALIASES, _find_crs,
                                  _first, _open_healpix_store,
                                  _resolve_levels,
                                  _validate_time_axes_match, _vertical_dim)
from kelp.w_reconstruct import compute_ssh_tendency  # noqa: E402
from kelp.w_reconstruct_healpix import (FILTER_ALPHA, R_EARTH,  # noqa: E402
                                        build_geometry, filter_passes,
                                        pixel_km, reconstruct_w_record)

TOOL = "reconstruct_w_healpix"
TOOL_VERSION = "1.0"

_TOP_KEYS = ("source", "output", "time_range", "filter_sigma_km",
             "coastal_fill", "bed_zero")
_SOURCE_KEYS = ("path", "v_path", "eta_path", "levels", "var_u", "var_v",
                "var_eta")
_OUTPUT_KEYS = ("path", "var_w")

_SSH_TENDENCY = ("centred over the neighbouring records; one-sided at the "
                 "first and last record of the store")
_METHOD = ("top-down continuity from layer u, v and d(zos)/dt; finite "
           "volumes on the HEALPix pixels, edge velocity from a linear "
           "least-squares fit per pixel")
_BED = {True: ("w = 0 at the bed interface of each column (the bottom of "
               "its deepest wet layer), under a column that carries values"),
        False: ("the top-down value at the bed interface of each column "
                "(not set to 0)")}
_CAVEATS = (
    "Reconstructed from the layer velocities and the sea-surface height "
    "tendency, not a model output. The velocities are treated as Cartesian "
    "on the fixed reference thicknesses of the interface table (z*-type "
    "coordinates and partial cells are not represented). The top-down "
    "integral does not vanish at the bed; only the bed interface is set "
    "(see the bed attribute), and only under a column that carries values: "
    "a wet column without a sea-surface height stays empty (NaN), which the "
    "KELP reader reads as w = 0. The method was validated against the "
    "stored w of two models on HEALPix stores in the DestinE layout; there "
    "it needed a filter of about 13 km at nside 1024, which removes "
    "vertical motion on smaller scales (another nside needs its own "
    "calibration), and it matched less well below about 2000 m on steep "
    "slopes. The filter width given is the value in the equatorial zone of "
    "the grid; it is up to about 8 % wider in the polar caps and 13 % next "
    "to the 41.8 degree zone boundary. Whole sphere and NEST order only.")
_CONSOLIDATED_WARNING = "Consolidated metadata is currently not part"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _is_int(x) -> bool:
    return (isinstance(x, (int, np.integer))
            and not isinstance(x, (bool, np.bool_)))


def _opt_name(x, key: str) -> Optional[str]:
    if x is None:
        return None
    if not isinstance(x, str) or not x:
        raise ValueError(f"{key} must be a non-empty string or null, got "
                         f"{x!r}")
    return x


@dataclass(frozen=True)
class SourceConfig:
    """The input stores (``source:`` of the YAML)."""

    path: str
    v_path: Optional[str] = None
    eta_path: Optional[str] = None
    levels: Optional[Union[str, List[float]]] = None
    var_u: Optional[str] = None
    var_v: Optional[str] = None
    var_eta: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("source.path must name the source store, got "
                             f"{self.path!r}")
        for key in ("v_path", "eta_path", "var_u", "var_v", "var_eta"):
            _opt_name(getattr(self, key), f"source.{key}")
        lev = self.levels
        if lev is not None and not isinstance(lev, str):
            if (not isinstance(lev, (list, tuple))
                    or any(isinstance(v, (bool, np.bool_))
                           or not isinstance(v, (int, float, np.integer,
                                                 np.floating))
                           for v in lev)):
                raise ValueError(
                    "source.levels must be an aux3d path or a list of "
                    f"interface depths (m), got {lev!r}")
            object.__setattr__(self, "levels", [float(v) for v in lev])


@dataclass(frozen=True)
class OutputConfig:
    """The output store (``output:`` of the YAML)."""

    path: str
    var_w: str = "avg_wo"

    def __post_init__(self):
        if not isinstance(self.path, str) or not self.path:
            raise ValueError("output.path must name the output store, got "
                             f"{self.path!r}")
        if not isinstance(self.var_w, str) or not self.var_w:
            raise ValueError("output.var_w must be a non-empty string, got "
                             f"{self.var_w!r}")


@dataclass(frozen=True)
class ReconstructConfig:
    """One reconstruction (the whole YAML).

    ``time_range`` is ``[start, stop)`` in record indices (stop excluded,
    clipped to the record count; None = every record);
    ``filter_sigma_km`` the Gaussian width of the filter in km (None = no
    filter).
    """

    source: SourceConfig
    output: OutputConfig
    time_range: Optional[Tuple[int, int]] = None
    filter_sigma_km: Optional[float] = None
    coastal_fill: bool = True
    bed_zero: bool = True

    def __post_init__(self):
        tr = self.time_range
        if tr is not None:
            if (not isinstance(tr, (list, tuple)) or len(tr) != 2
                    or not all(_is_int(i) for i in tr)
                    or not 0 <= tr[0] < tr[1]):
                raise ValueError(
                    "time_range must be [start, stop] with integers 0 <= "
                    "start < stop (record indices, stop excluded), or null "
                    f"for every record; got {tr!r}")
            object.__setattr__(self, "time_range", (int(tr[0]), int(tr[1])))
        s = self.filter_sigma_km
        if s is not None:
            if (isinstance(s, (bool, np.bool_))
                    or not isinstance(s, (int, float, np.integer,
                                          np.floating))
                    or not math.isfinite(s) or s <= 0):
                raise ValueError(
                    "filter_sigma_km must be a positive finite width in km, "
                    f"or null for no filter; got {s!r}")
            object.__setattr__(self, "filter_sigma_km", float(s))
        for key in ("coastal_fill", "bed_zero"):
            if not isinstance(getattr(self, key), (bool, np.bool_)):
                raise ValueError(f"{key} must be true or false, got "
                                 f"{getattr(self, key)!r}")


def _check_keys(d, allowed: Sequence[str], where: str) -> dict:
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be a mapping, got "
                         f"{type(d).__name__}")
    unknown = sorted(str(k) for k in d if str(k) not in allowed)
    if unknown:
        raise ValueError(
            f"unknown key(s) {unknown} in {where}; the known keys are "
            f"{list(allowed)} (a misspelt key would otherwise be ignored)")
    return d


def load_config(path) -> ReconstructConfig:
    """Read a YAML configuration (``utils/reconstruct_w_healpix.example.yaml``).

    Parameters
    ----------
    path : str or Path
        The YAML file.

    Returns
    -------
    ReconstructConfig

    Raises
    ------
    ValueError
        For an unknown key at any level, a missing ``source.path`` or
        ``output.path``, or a value out of its range (see
        :class:`ReconstructConfig`).
    """
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    _check_keys(raw, _TOP_KEYS, "the configuration")
    for key in ("source", "output"):
        if key not in raw:
            raise ValueError(f"the configuration needs a '{key}:' block "
                             f"with at least '{key}.path'")
    src = dict(_check_keys(raw["source"], _SOURCE_KEYS, "source"))
    out = dict(_check_keys(raw["output"], _OUTPUT_KEYS, "output"))
    for block, d in (("source", src), ("output", out)):
        if "path" not in d:
            raise ValueError(f"{block}.path is required")
    rest = {k: raw[k] for k in _TOP_KEYS[2:] if k in raw}
    return ReconstructConfig(source=SourceConfig(**src),
                             output=OutputConfig(**out), **rest)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass
class RunReport:
    """What one :func:`run` did: the output path, the records written and
    the records skipped with the reason."""

    output: str
    written: List[int] = field(default_factory=list)
    skipped: List[Tuple[int, str]] = field(default_factory=list)


@dataclass
class _Input:
    """One input variable: its store, name, dims and (for u, v) the length
    of its level axis."""

    ds: object
    name: str
    label: str
    cell_dim: str
    lev_dim: Optional[str] = None
    n_lev: int = 0


def _abs(path: Optional[str]) -> Optional[str]:
    return None if path is None else str(Path(path).expanduser().resolve())


def _check_store(ds, label: str, *, nside: Optional[int] = None):
    """Whole-sphere NEST store: no ``healpix_index``; a HEALPix ``crs``
    in NEST order (required for the main store, ``nside is None``; for a
    separate store checked when present). Returns ``(nside, order)``."""
    if "healpix_index" in ds.variables:
        raise ValueError(
            f"{label} is a regional extract (it carries healpix_index): the "
            "divergence needs the whole sphere; run the tool on the whole "
            "store and extract afterwards.")
    ns, order = _find_crs(ds)
    if ns is None:
        if nside is None:
            raise ValueError(
                f"{label} carries no HEALPix crs (a variable with "
                "grid_mapping_name = 'healpix' and healpix_nside); the tool "
                "needs the nside and the NEST order.")
        return None, None
    if order != "nest":
        raise ValueError(
            f"{label} is in {order.upper()} order; the reconstruction works "
            "on NEST pixels (its geometry and neighbour tables are NEST).")
    if nside is not None and ns != nside:
        raise ValueError(
            f"{label} has healpix_nside {ns}, the source store {nside}.")
    return ns, order


def _layer_input(ds, name: str, label: str, npix: int, K: int,
                 table_label: str) -> _Input:
    """u or v: dims (time, level, cell) in any order, npix cells, K-1 or K
    levels."""
    da = ds[name]
    lev = _vertical_dim(da, name)
    if "time" not in da.dims or lev is None or da.ndim != 3:
        raise ValueError(
            f"{name!r} ({label}) must have the dims (time, level, cell), got "
            f"{da.dims}")
    cell = next(d for d in da.dims if d not in ("time", lev))
    if int(da.sizes[cell]) != npix:
        raise ValueError(
            f"{name!r} ({label}) has {int(da.sizes[cell])} cells on "
            f"{cell!r}, the whole sphere at this nside has {npix}.")
    n = int(da.sizes[lev])
    if n not in (K - 1, K):
        raise ValueError(
            f"{name!r} ({label}) has {n} entries on {lev!r}; with K = {K} "
            f"interfaces ({table_label}) a layer variable needs K-1 = "
            f"{K - 1} entries, or K = {K} with an empty last level.")
    return _Input(ds=ds, name=name, label=label, cell_dim=cell, lev_dim=lev,
                  n_lev=n)


def _eta_input(ds, name: str, label: str, npix: int) -> _Input:
    da = ds[name]
    if "time" not in da.dims or da.ndim != 2:
        raise ValueError(
            f"{name!r} ({label}) must have the dims (time, cell), got "
            f"{da.dims}")
    cell = next(d for d in da.dims if d != "time")
    if int(da.sizes[cell]) != npix:
        raise ValueError(
            f"{name!r} ({label}) has {int(da.sizes[cell])} cells on "
            f"{cell!r}, the whole sphere at this nside has {npix}.")
    return _Input(ds=ds, name=name, label=label, cell_dim=cell)


def _table(ds_u, src: SourceConfig, label: str):
    """(K,) interface depths and their source label."""
    cfg_tab = _resolve_levels(src.levels)
    if _LEVELS_VAR in ds_u.variables:
        emb = np.abs(np.asarray(ds_u[_LEVELS_VAR].values,
                                dtype=np.float64)).reshape(-1)
        if cfg_tab is not None and not np.array_equal(cfg_tab, emb):
            raise ValueError(
                f"source.levels ({cfg_tab.size} interfaces) conflicts with "
                f"the interface table {label} carries ({_LEVELS_VAR}, "
                f"{emb.size} interfaces); drop source.levels.")
        z, where = emb, f"{_LEVELS_VAR} of the source store"
    elif cfg_tab is not None:
        z = cfg_tab
        where = (f"source.levels ({_abs(src.levels)})"
                 if isinstance(src.levels, str)
                 else "source.levels (inline list)")
    else:
        raise ValueError(
            f"no interface table: {label} carries no {_LEVELS_VAR}; set "
            "source.levels (an aux3d path or a list of the K interface "
            "depths in m).")
    if z.size < 2 or not np.all(np.diff(z) > 0):
        raise ValueError(f"the interface table ({where}) must hold at least "
                         "two strictly increasing depths")
    if z[0] != 0.0:
        raise ValueError(
            f"the interface table ({where}) must start at the sea surface "
            f"(0 m), its first depth is {z[0]:g} m: the integral of "
            "continuity starts at the surface.")
    return z, where


def _read_layers(inp: _Input, t: int, K: int, table_label: str) -> np.ndarray:
    """One record of u or v as (K-1, npix), as read (float32 stays
    float32); a K-th level must be empty."""
    arr = np.asarray(inp.ds[inp.name].isel(time=t)
                     .transpose(inp.lev_dim, inp.cell_dim).values)
    if arr.dtype.kind != "f":
        arr = arr.astype(np.float64)
    if arr.shape[0] == K:
        m = int((~np.isnan(arr[K - 1])).sum())
        if m:
            raise ValueError(
                f"{inp.name!r} ({inp.label}) has K = {K} entries on "
                f"{inp.lev_dim!r} and its last level carries data at {m} "
                f"cells in record {t}; a layer variable on K entries must "
                f"leave the K-th level empty. The interface table "
                f"({table_label}) may be one interface short.")
        arr = arr[:K - 1]
    return arr


def _read_eta(inp: _Input, t: int) -> np.ndarray:
    return np.asarray(inp.ds[inp.name].isel(time=t).values,
                      dtype=np.float64).reshape(-1)


def _flag_reason(inp: _Input, records: Sequence[int]) -> Optional[str]:
    """Why ``inp`` is not filled at one of ``records`` (its
    ``filled_<name>`` flag in its own store not exactly 1), or None. A
    store without the flag counts as filled."""
    fname = "filled_" + inp.name
    if fname not in inp.ds.variables:
        return None
    for r in records:
        val = float(np.asarray(inp.ds[fname].isel(time=int(r)).values)
                    .reshape(-1)[0])
        if not val == 1.0:
            return f"{fname} = {val:g} at record {int(r)} ({inp.label})"
    return None


def _diff_records(t: int, n: int) -> Tuple[int, int]:
    """Records of the d(zos)/dt difference: centred inside the store,
    forward at its first record, backward at its last."""
    if t == 0:
        return 0, 1
    if t == n - 1:
        return n - 2, n - 1
    return t - 1, t + 1


def _stamp(ds, t: int) -> str:
    try:
        return str(ds["time"].values[t])[:19]
    except Exception:
        return "?"


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _write_region(path, name: str, dims, values: np.ndarray, t: int) -> None:
    """Write ``values`` (leading time axis of length 1) into record ``t``
    of the variable ``name`` of the existing store; no metadata is
    rewritten."""
    import xarray as xr
    xr.Dataset({name: (tuple(dims), values)}).to_zarr(
        str(path), region={"time": slice(int(t), int(t) + 1)},
        consolidated=False)


def _create_output(path: Path, *, var_w: str, flag: str, ds_u, cell_dim,
                   z, nside, n_t, attrs) -> None:
    """Metadata, coordinates and zero flags; no data chunks."""
    import dask.array as dsa
    import xarray as xr

    K, npix = int(z.size), 12 * nside * nside
    t_src = ds_u["time"]
    time = t_src.variable.copy(deep=True)
    time.attrs = {k: v for k, v in t_src.attrs.items() if k != "bounds"}
    time.encoding = {k: t_src.encoding[k] for k in ("units", "calendar",
                                                    "dtype")
                     if k in t_src.encoding}
    crs_name = next(nm for nm in list(ds_u.variables)
                    if str(ds_u[nm].attrs.get("grid_mapping_name",
                                              "")).lower() == "healpix")
    crs = xr.Variable((), np.asarray(ds_u[crs_name].values),
                      attrs=dict(ds_u[crs_name].attrs))
    chunks = (1, 1, nside * nside)
    # one dask chunk, never computed (compute=False writes the metadata
    # only): a dask chunk per Zarr chunk would build a graph of
    # n_t * K * 12 tasks (17 s and 0.9 GB for one daily year at nside 1024)
    data = dsa.full((n_t, K, npix), np.nan, dtype=np.float32,
                    chunks=(n_t, K, npix))
    ds = xr.Dataset(
        {var_w: (("time", "level_w", cell_dim), data, {
            "units": "m s-1", "positive": "up",
            "standard_name": "upward_sea_water_velocity",
            "long_name": "vertical velocity from continuity (offline "
                         "reconstruction)"}),
         flag: (("time",), np.zeros(n_t, dtype=np.float32), {
             "long_name": f"1 where {var_w} of the record is written, 0 "
                          "where not (yet)"}),
         "crs": crs},
        coords={"time": time,
                "level_w": ("level_w", np.arange(1, K + 1, dtype=np.int32),
                            {"long_name": "interface index (1 = sea "
                                          "surface)"}),
                "level_w_depth": ("level_w", np.asarray(z, dtype=np.float64),
                                  {"long_name": "interface depth",
                                   "units": "m", "positive": "down"})},
        attrs=attrs)
    encoding = {var_w: {"chunks": chunks, "_FillValue": np.float32(np.nan)},
                flag: {"chunks": (1,), "_FillValue": None},
                "level_w": {"_FillValue": None}}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_CONSOLIDATED_WARNING)
        ds.to_zarr(str(path), mode="w-", compute=False, encoding=encoding,
                   consolidated=True)


#: dataset attributes a resumed store must carry unchanged
_RESUME_ATTRS = ("filter_passes", "coastal_fill", "bed", "earth_radius_m",
                 "source", "source_v", "source_eta", "source_var_u",
                 "source_var_v", "source_var_eta")


def _existing_flags(path: Path, *, var_w: str, flag: str, ds_u, z, nside,
                    attrs) -> np.ndarray:
    """Check that the existing store at ``path`` was written by this tool
    with the same settings; return its flags."""
    o = _open_healpix_store(str(path))
    try:
        where = f"the existing output {str(path)!r}"
        if str(o.attrs.get("tool", "")).split(" ")[0] != TOOL:
            raise ValueError(f"{where} was not written by {TOOL} (tool "
                             f"attribute {o.attrs.get('tool')!r}).")
        for nm, what in ((var_w, "output.var_w"), (flag, "its flag")):
            if nm not in o.variables:
                raise ValueError(f"{where} has no variable {nm!r} ({what}); "
                                 "use another output.path.")
        dep = (np.asarray(o["level_w_depth"].values, dtype=np.float64)
               if "level_w_depth" in o.variables else None)
        if dep is None or dep.shape != z.shape or not np.array_equal(dep, z):
            raise ValueError(
                f"{where} has level_w_depth {None if dep is None else dep.tolist()}"
                f", this run's interface table is {z.tolist()}.")
        ncell = int(o[var_w].shape[-1])
        if ncell != 12 * nside * nside:
            raise ValueError(f"{where} has {ncell} cells, this source "
                             f"{12 * nside * nside}.")
        ns_o, _ = _find_crs(o)
        if ns_o != nside:
            raise ValueError(f"{where} has crs healpix_nside {ns_o}, this "
                             f"source {nside}.")
        try:
            _validate_time_axes_match(ds_u, o, where)
        except ValueError as exc:
            raise ValueError(f"the time axis of {where} is not the "
                             f"source's: {exc}") from None
        for key in _RESUME_ATTRS:
            old, new = o.attrs.get(key), attrs[key]
            if old != new:
                raise ValueError(
                    f"{where} was written with {key} = {old!r}; this run "
                    f"has {key} = {new!r}. Use another output.path, or "
                    "remove the store to start again.")
        return np.asarray(o[flag].values, dtype=np.float64).reshape(-1)
    finally:
        o.close()


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run(cfg: ReconstructConfig) -> RunReport:
    """Reconstruct w for the records of ``cfg.time_range`` not yet written.

    Parameters
    ----------
    cfg : ReconstructConfig

    Returns
    -------
    RunReport
        The output path, the records written by this call and the records
        skipped because an input was not filled (with the reason).

    Raises
    ------
    ValueError
        For a refused input, table or setting, or an existing output
        written with other settings (see the module docstring).
    KeyError
        For a variable that is not found.
    """
    src = cfg.source
    paths = {"source": _abs(src.path), "source_v": _abs(src.v_path),
             "source_eta": _abs(src.eta_path)}
    out_path = Path(cfg.output.path).expanduser().resolve()
    opened = []

    def _open(path):
        ds = _open_healpix_store(path)
        opened.append(ds)
        return ds

    try:
        ds_u = _open(paths["source"])
        ds_v = _open(paths["source_v"]) if src.v_path else ds_u
        ds_eta = _open(paths["source_eta"]) if src.eta_path else ds_u
        return _run(cfg, ds_u, ds_v, ds_eta, paths, out_path)
    finally:
        for ds in opened:
            ds.close()


def _run(cfg, ds_u, ds_v, ds_eta, paths, out_path) -> RunReport:
    src = cfg.source
    lab_u = f"source store {paths['source']!r}"
    lab_v = f"v store {paths['source_v']!r}" if src.v_path else lab_u
    lab_e = f"eta store {paths['source_eta']!r}" if src.eta_path else lab_u
    nside, _ = _check_store(ds_u, lab_u)
    npix = 12 * nside * nside
    for ds, lab, sep in ((ds_v, lab_v, src.v_path),
                         (ds_eta, lab_e, src.eta_path)):
        if sep:
            _check_store(ds, lab, nside=nside)
            _validate_time_axes_match(ds_u, ds, lab)

    u_name = _first(ds_u, _U_ALIASES, src.var_u)
    v_name = _first(ds_v, _V_ALIASES, src.var_v)
    e_name = _first(ds_eta, _ETA_ALIASES, src.var_eta)
    for nm, lab, key, al in ((u_name, lab_u, "var_u", _U_ALIASES),
                             (v_name, lab_v, "var_v", _V_ALIASES),
                             (e_name, lab_e, "var_eta", _ETA_ALIASES)):
        if nm is None:
            raise KeyError(f"{lab}: no variable among {list(al)}; set "
                           f"source.{key}.")

    z, table_label = _table(ds_u, src, lab_u)
    K = int(z.size)
    inp_u = _layer_input(ds_u, u_name, lab_u, npix, K, table_label)
    inp_v = _layer_input(ds_v, v_name, lab_v, npix, K, table_label)
    inp_e = _eta_input(ds_eta, e_name, lab_e, npix)

    n_t = int(ds_u.sizes.get("time", 0)) if "time" in ds_u.dims else 0
    if n_t < 2:
        raise ValueError(
            f"{lab_u} has {n_t} time record(s); d(zos)/dt needs at least two "
            "records.")
    secs, _ = extract_time_info(ds_u)
    if secs is None or not np.all(np.diff(secs) > 0):
        raise ValueError(f"the time axis of {lab_u} cannot be read as "
                         "increasing instants.")
    start, stop = (0, n_t) if cfg.time_range is None else cfg.time_range
    stop = min(stop, n_t)
    if start >= stop:
        raise ValueError(
            f"time_range {list(cfg.time_range)} starts at record {start}, "
            f"but {lab_u} has {n_t} records (0 .. {n_t - 1}).")

    px_km = pixel_km(nside, R_EARTH)
    if cfg.filter_sigma_km is None:
        n_passes, filt, sig_km = 0, "none", "none"
    else:
        sigma_px = cfg.filter_sigma_km / px_km
        try:
            n_passes, sig_px = filter_passes(sigma_px, FILTER_ALPHA)
        except ValueError as exc:
            raise ValueError(
                f"filter_sigma_km = {cfg.filter_sigma_km:g} km is "
                f"{sigma_px:.3g} px at nside {nside} ({px_km:.4g} km per "
                f"pixel): {exc} = "
                f"{math.sqrt(2.0 * FILTER_ALPHA) * px_km:.3g} km") from None
        sig_km = sig_px * px_km
        filt = (f"conservative masked diffusion of each layer's divergence "
                f"and of d(zos)/dt: alpha {FILTER_ALPHA:g}, {n_passes} "
                f"passes, Gaussian sigma {sig_px:.3f} px = {sig_km:.2f} km")

    var_w = cfg.output.var_w
    flag = "filled_" + var_w
    attrs = {
        "tool": f"{TOOL} {TOOL_VERSION}",
        "kelp_version": _KELP_VERSION,
        "method": _METHOD,
        "filter": filt,
        "filter_passes": int(n_passes),
        "filter_sigma_km": sig_km,
        "coastal_fill": bool(cfg.coastal_fill),
        "bed": _BED[bool(cfg.bed_zero)],
        "ssh_tendency": _SSH_TENDENCY,
        "earth_radius_m": float(R_EARTH),
        "source": paths["source"],
        "source_v": paths["source_v"] or "",
        "source_eta": paths["source_eta"] or "",
        "source_var_u": u_name,
        "source_var_v": v_name,
        "source_var_eta": e_name,
        "interfaces_source": table_label,
        "caveats": _CAVEATS,
    }

    print(f"{TOOL} {TOOL_VERSION}: {lab_u}: nside {nside} "
          f"({px_km:.4g} km pixels, NEST, {npix} cells), {n_t} records")
    print(f"  u = {u_name!r}, v = {v_name!r} ({lab_v}), zos = {e_name!r} "
          f"({lab_e})")
    print(f"  interfaces: K = {K} from {table_label}, {z[0]:g} .. "
          f"{z[-1]:g} m")
    print("  filter: none" if n_passes == 0 else
          f"  filter: {n_passes} passes, sigma {sig_km:.2f} km achieved "
          f"({cfg.filter_sigma_km:g} km asked)")
    print(f"  coastal fill: {'on' if cfg.coastal_fill else 'off'}; bed: "
          f"{attrs['bed']}")

    if out_path.exists():
        flags = _existing_flags(out_path, var_w=var_w, flag=flag, ds_u=ds_u,
                                z=z, nside=nside, attrs=attrs)
        state = "resumed"
    else:
        _create_output(out_path, var_w=var_w, flag=flag, ds_u=ds_u,
                       cell_dim=inp_u.cell_dim, z=z, nside=nside, n_t=n_t,
                       attrs=attrs)
        flags = np.zeros(n_t)
        state = "created"
    todo = [t for t in range(start, stop) if not flags[t] == 1.0]
    print(f"  output: {out_path} ({state}); records {start} .. {stop - 1}: "
          f"{len(todo)} to do")

    report = RunReport(output=str(out_path))
    if not todo:
        return report
    geom = build_geometry(nside)
    for t in todo:
        t0 = _time.perf_counter()
        a, b = _diff_records(t, n_t)
        why = (_flag_reason(inp_u, [t]) or _flag_reason(inp_v, [t])
               or _flag_reason(inp_e, sorted({a, b})))
        if why:
            warnings.warn(f"{TOOL}: record {t} ({_stamp(ds_u, t)}) skipped: "
                          f"{why} (not filled)", RuntimeWarning, stacklevel=2)
            report.skipped.append((t, why))
            continue
        u = _read_layers(inp_u, t, K, table_label)
        v = _read_layers(inp_v, t, K, table_label)
        detadt = compute_ssh_tendency(_read_eta(inp_e, a), _read_eta(inp_e, b),
                                      float(secs[b] - secs[a]))
        w = reconstruct_w_record(u, v, detadt, z, geom, n_passes=n_passes,
                                 coastal_fill=bool(cfg.coastal_fill),
                                 bed_zero=bool(cfg.bed_zero),
                                 radius=R_EARTH)
        del u, v
        _write_region(out_path, var_w, ("time", "level_w", inp_u.cell_dim),
                      w[None], t)
        _write_region(out_path, flag, ("time",),
                      np.ones(1, dtype=np.float32), t)
        report.written.append(t)
        print(f"  record {t} ({_stamp(ds_u, t)}): written "
              f"[{_time.perf_counter() - t0:.1f} s]")
    if report.skipped:
        print(f"  skipped (inputs not filled): "
              f"{[t for t, _ in report.skipped]}")
    return report


def main(argv=None) -> int:
    """Command line: ``reconstruct_w_healpix.py config.yaml``.

    Returns 0, 2 when records were skipped (inputs not filled), 1 on an
    error (printed).
    """
    ap = argparse.ArgumentParser(
        description="Vertical velocity from continuity on a HEALPix store, "
                    "written in the DestinE layout (docs/w_reconstruction.md).")
    ap.add_argument("config", help="YAML config path (see "
                    "utils/reconstruct_w_healpix.example.yaml)")
    args = ap.parse_args(argv)
    try:
        report = run(load_config(args.config))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if report.skipped:
        print(f"{len(report.skipped)} record(s) skipped; re-run once their "
              "inputs are filled", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
