"""Synthetic sea-ice stores for the tests (files in ``tmp_path`` only).

FESOM2 (the node layout of the sea-ice model's output):

- :func:`write_fesom2_mesh` — a UGRID mesh diagnostic ``fesom.mesh.diag.nc``
  of a :class:`~kelp.core.mesh.Mesh` built by ``tests/_sea_ice_meshes.py``
  (:func:`lonlat_mesh`, :func:`equator_strip_mesh`);
- :func:`write_fesom2_yearly` — ``<var>.fesom.<YYYY>.nc`` files of one node
  variable, daily records stamped at 23:15 (the end-of-day stamps of daily
  means), each file counting from its own 1 January or from a given year;
- :func:`write_fesom2_single` — one file holding several node variables;
- :func:`fesom2_ice_case` — a mesh folder, a data folder in the yearly layout
  with ``uice``, ``vice``, ``a_ice`` and a seed file.

HEALPix (``nside`` 16, NEST): the ocean is a block of 15 x 7 pixels of base
face 5 (:data:`OCEAN_PIX`, 105 dual-mesh nodes), the ice the 5 x 5 block at
its western end (:data:`ICE_PIX`, 25 nodes); :func:`write_healpix_store`
writes one store with a ``crs`` variable, :func:`healpix_ice_set` the four
stores of a pure-ice run: the main store ``uice`` (NaN in open water, as
SIMIP-style ice velocities), ``vice``, the concentration ``a_ice`` (0 in open
water, NaN on land) and the ocean store ``uo``, ``vo`` (the wet mask).

:func:`sea_ice_yaml` writes a run configuration from section dictionaries.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import xarray as xr

#: seconds after the day's start of the stamp of a daily mean (23:15)
STAMP_S = 83700.0

Value = Union[float, np.ndarray, Callable[[int], np.ndarray]]


def daily_stamps(n: int, first_day: int = 0) -> np.ndarray:
    """``n`` daily stamps (s) at 23:15 from day ``first_day`` of the epoch."""
    return (np.arange(n, dtype=np.float64) + first_day) * 86400.0 + STAMP_S


def _rows(value: Value, n_records: int, n_space: int, offset: int = 0) -> np.ndarray:
    """``(n_records, n_space)`` float64 rows of ``value``: a number, an array
    broadcast to every record, or ``value(k)`` for the global record ``k``
    (``offset`` + the record of the file)."""
    out = np.empty((n_records, n_space), dtype=np.float64)
    for k in range(n_records):
        row = value(offset + k) if callable(value) else value
        out[k] = np.broadcast_to(np.asarray(row, dtype=np.float64), (n_space,))
    return out


# ---------------------------------------------------------------------------
# FESOM2
# ---------------------------------------------------------------------------

def write_fesom2_mesh(dirpath, mesh) -> Path:
    """``<dirpath>/fesom.mesh.diag.nc`` (UGRID) of the triangles of ``mesh``."""
    from tests._fesom2_synth import write_meshdiag

    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    tri = np.asarray(mesh.elem_nodes)[:, :3].astype(np.int32) + 1
    return write_meshdiag(d / "fesom.mesh.diag.nc", "ugrid",
                          geometry=(np.asarray(mesh.nodes_lon), np.asarray(mesh.nodes_lat), tri))


def _time_coord(secs: np.ndarray, epoch: str, calendar: str) -> dict:
    return {"time": ("time", np.asarray(secs, dtype=np.float64),
                     {"units": f"seconds since {epoch}", "calendar": calendar})}


def write_fesom2_yearly(dirpath, var: str, years: Mapping[int, int], value: Value, *,
                        n_nodes: int, epoch: Union[str, int] = "file",
                        calendar: str = "standard",
                        attrs: Optional[Mapping[str, Any]] = None,
                        dtype=np.float32) -> list:
    """``<var>.fesom.<YYYY>.nc`` files, one per year of ``years`` (``{year:
    number of daily records}``), the node variable ``var`` on ``(time,
    nod2)``.

    ``epoch="file"``: each file counts its records from its own 1 January
    (the FESOM2 writer's ``seconds since <year>-01-01``); an integer year:
    every file counts from that year's 1 January, the records continuing
    day by day across the files.  ``value`` is a number, an ``(n_nodes,)``
    array or ``value(k)`` of the global record ``k`` (counted over all files
    in year order); ``attrs`` are global attributes of every file.
    """
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    paths, offset = [], 0
    for year in sorted(years):
        n = int(years[year])
        if epoch == "file":
            secs, ep = daily_stamps(n), f"{year}-01-01 00:00:00"
        else:
            first = sum(int(years[y]) for y in sorted(years) if y < year)
            secs, ep = daily_stamps(n, first), f"{int(epoch)}-01-01 00:00:00"
        data = _rows(value, n, n_nodes, offset).astype(dtype)
        ds = xr.Dataset({var: (("time", "nod2"), data)},
                        coords=_time_coord(secs, ep, calendar))
        ds.attrs.update(dict(attrs or {}))
        p = d / f"{var}.fesom.{year}.nc"
        ds.to_netcdf(p)
        paths.append(p)
        offset += n
    return paths


def write_fesom2_single(path, fields: Mapping[str, Value], *, n_nodes: int, n_records: int,
                        epoch: str = "2005-01-01 00:00:00", calendar: str = "standard",
                        attrs: Optional[Mapping[str, Any]] = None) -> Path:
    """One file with the node variables ``fields`` (``{name: value}``, values
    as in :func:`write_fesom2_yearly`) on ``n_records`` daily records."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({nm: (("time", "nod2"), _rows(v, n_records, n_nodes).astype(np.float32))
                     for nm, v in fields.items()},
                    coords=_time_coord(daily_stamps(n_records), epoch, calendar))
    ds.attrs.update(dict(attrs or {}))
    ds.to_netcdf(p)
    return p


def write_seeds(path, rows: Sequence[Sequence[float]]) -> Path:
    """A seed file of ``lon lat`` rows."""
    p = Path(path)
    p.write_text("".join(" ".join(f"{x:.9f}" for x in r) + "\n" for r in rows))
    return p


def fesom2_ice_case(tmp_path, mesh, *, years: Optional[Mapping[int, int]] = None,
                    values: Optional[Mapping[str, Value]] = None,
                    names: Sequence[str] = ("uice", "vice", "a_ice"),
                    epoch: Union[str, int] = "file",
                    attrs: Optional[Mapping[str, Any]] = None,
                    seeds: Optional[Sequence[Sequence[float]]] = None) -> SimpleNamespace:
    """``<tmp_path>/mesh`` (the mesh diagnostic of ``mesh``), ``<tmp_path>/data``
    (the yearly files of ``names``; default 2005 and 2006 with 3 records each,
    ``uice`` 0.1 m/s, ``vice`` 0, ``a_ice`` 0.9) and ``<tmp_path>/seeds.dat``
    (default: the mean node position).

    Returns ``SimpleNamespace(mesh_dir, mesh_path, data_dir, seeds)``
    (``mesh_path`` the mesh diagnostic file, for ``mesh.meshpath``).
    """
    tmp = Path(tmp_path)
    years = dict(years or {2005: 3, 2006: 3})
    vals = {"uice": 0.1, "vice": 0.0, "a_ice": 0.9}
    vals.update(dict(values or {}))
    mesh_dir = tmp / "mesh"
    mesh_path = write_fesom2_mesh(mesh_dir, mesh)
    data_dir = tmp / "data"
    for nm in names:
        write_fesom2_yearly(data_dir, nm, years, vals[nm], n_nodes=mesh.n_nodes, epoch=epoch,
                            attrs=attrs)
    if seeds is None:
        seeds = [(float(np.mean(mesh.nodes_lon)), float(np.mean(mesh.nodes_lat)))]
    return SimpleNamespace(mesh_dir=mesh_dir, mesh_path=mesh_path, data_dir=data_dir,
                           seeds=write_seeds(tmp / "seeds.dat", seeds))


# ---------------------------------------------------------------------------
# HEALPix
# ---------------------------------------------------------------------------

NSIDE = 16
NPIX = 12 * NSIDE * NSIDE
FACE = 5


def _block(x0: int, nx: int, y0: int, ny: int, *, nside: int = NSIDE,
           face: int = FACE) -> np.ndarray:
    import healpy
    xs, ys = np.meshgrid(np.arange(x0, x0 + nx), np.arange(y0, y0 + ny))
    return np.sort(healpy.xyf2pix(nside, xs.ravel(), ys.ravel(), face, nest=True))


#: the ocean: 15 x 7 pixels of face 5 (105 dual-mesh nodes)
OCEAN_PIX = _block(0, 15, 4, 7)
#: the ice: the 5 x 5 pixels at the ocean's western end (25 dual-mesh nodes)
ICE_PIX = _block(0, 5, 5, 5)


def pixel_field(values: Mapping[str, float], *, land=np.nan, nside: int = NSIDE) -> np.ndarray:
    """An ``(npix,)`` field: ``values["ocean"]`` on :data:`OCEAN_PIX`, then
    ``values["ice"]`` on :data:`ICE_PIX` (when given), ``land`` elsewhere."""
    out = np.full(12 * nside * nside, land, dtype=np.float64)
    if "ocean" in values:
        out[OCEAN_PIX] = values["ocean"]
    if "ice" in values:
        out[ICE_PIX] = values["ice"]
    return out


def healpix_times(n: int) -> np.ndarray:
    """``n`` daily stamps from 2005-01-01T23:15 (datetime64)."""
    t0 = np.datetime64("2005-01-01T23:15:00", "ns")
    return t0 + np.arange(n) * np.timedelta64(86400, "s")


def write_healpix_store(path, fields: Mapping[str, Value], *, n_records: int = 3,
                        nside: int = NSIDE, order: str = "nest", crs: bool = True,
                        attrs: Optional[Mapping[str, Any]] = None) -> Path:
    """One HEALPix store: the 2-D variables ``fields`` on ``(time, value)``
    (values as in :func:`write_fesom2_yearly`, ``npix`` cells), daily records
    from 2005-01-01T23:15 encoded as seconds since 2000-01-01, a ``crs``
    variable with ``nside`` and ``order``."""
    npix = 12 * nside * nside
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset({nm: (("time", "value"), _rows(v, n_records, npix))
                     for nm, v in fields.items()},
                    coords={"time": healpix_times(n_records)})
    if crs:
        ds["crs"] = ((), np.int32(0), {"grid_mapping_name": "healpix",
                                       "healpix_nside": nside, "healpix_order": order})
    ds.attrs.update(dict(attrs or {}))
    ds.to_netcdf(p, encoding={"time": {"units": "seconds since 2000-01-01 00:00:00",
                                       "dtype": "float64"}})
    return p


def healpix_ice_set(dirpath, *, n_records: int = 3,
                    fields: Optional[Mapping[str, Value]] = None,
                    nside: int = NSIDE) -> SimpleNamespace:
    """The four stores of a pure-ice HEALPix run in ``dirpath``:

    - ``ocean.nc``: ``uo`` = 0.1, ``vo`` = 0 on the ocean (NaN on land) — the
      wet mask (``mesh.wet_mask_vars: [uo, vo]``);
    - ``uice.nc`` (the main store): ``uice`` = 0.05 on the ice, NaN in open
      water and on land;
    - ``vice.nc``: ``vice`` = 0 on the ice, NaN elsewhere;
    - ``a_ice.nc``: ``a_ice`` = 0.9 on the ice, 0 in open water, NaN on land.

    ``fields`` replaces a variable's value (a number, an ``(npix,)`` array or
    ``value(k)`` per record).  Returns ``SimpleNamespace(ocean, uice, vice,
    a_ice)`` (paths).
    """
    d = Path(dirpath)
    vals: Dict[str, Value] = {
        "uo": pixel_field({"ocean": 0.1}, nside=nside),
        "vo": pixel_field({"ocean": 0.0}, nside=nside),
        "uice": pixel_field({"ice": 0.05}, nside=nside),
        "vice": pixel_field({"ice": 0.0}, nside=nside),
        "a_ice": pixel_field({"ocean": 0.0, "ice": 0.9}, nside=nside),
    }
    vals.update(dict(fields or {}))
    kw = dict(n_records=n_records, nside=nside)
    return SimpleNamespace(
        ocean=write_healpix_store(d / "ocean.nc", {"uo": vals["uo"], "vo": vals["vo"]}, **kw),
        uice=write_healpix_store(d / "uice.nc", {"uice": vals["uice"]}, **kw),
        vice=write_healpix_store(d / "vice.nc", {"vice": vals["vice"]}, **kw),
        a_ice=write_healpix_store(d / "a_ice.nc", {"a_ice": vals["a_ice"]}, **kw),
    )


def healpix_ice_seeds() -> list:
    """One seed at the centre of the ice block (lon, lat)."""
    import healpy
    lon, lat = healpy.pix2ang(NSIDE, ICE_PIX, nest=True, lonlat=True)
    return [(float(np.mean(lon)), float(np.mean(lat)))]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def sea_ice_yaml(tmp_path, *, name: str = "config.yaml", **sections: Mapping[str, Any]) -> Path:
    """A YAML run configuration of a 2-D pure-ice run.

    Defaults: ``mode`` 2-D with ``var_u: uice``, ``var_v: vice``;
    ``numerics`` RK2, ``dt`` 86400 s, barycentric, temporal interpolation;
    ``data.time_averaging: mean``; ``time`` from record 0 for 2 steps;
    ``modules: {sea_ice: {mode: pure, conc_var: a_ice}}``.  Each keyword
    section updates its defaults key by key (a value None removes the key);
    ``modules`` replaces the default section whole.  ``mesh`` and ``data``
    must name the stores (``meshpath``, ``ncinput``, ``inicloud``);
    ``data.output_path`` defaults to ``<tmp_path>/out.nc``.
    """
    import yaml

    tmp = Path(tmp_path)
    doc: Dict[str, Dict[str, Any]] = {
        "mesh": {},
        "data": {"output_path": str(tmp / "out.nc"), "time_averaging": "mean"},
        "mode": {"Fdrift2D": True, "Fdrift3D": False, "var_u": "uice", "var_v": "vice",
                 "time_dir": 1.0},
        "numerics": {"integrator": "rk2", "dt": 86400.0, "uv_interp": "barycentric",
                     "temporal_interp": True},
        "time": {"start_time_idx": 0, "n_steps": 2},
        "modules": {"sea_ice": {"mode": "pure", "conc_var": "a_ice"}},
    }
    for sec, upd in sections.items():
        if sec == "modules":
            doc["modules"] = dict(upd)
            continue
        cur = doc.setdefault(sec, {})
        for key, value in dict(upd).items():
            if value is None:
                cur.pop(key, None)
            else:
                cur[key] = value
    path = tmp / name
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(_plain(doc), fh, sort_keys=False)
    return path


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value
