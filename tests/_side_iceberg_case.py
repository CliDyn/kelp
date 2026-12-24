"""Synthetic icebergs on meshes with the velocity on the cell sides: a box around (50 W, 65 S) as
NEMO files (:func:`nemo`) or MITgcm files (:func:`mitgcm`), with wind and sea ice.

The fields, the seeds, the running and the reading are those of ``tests/_iceberg_case.py``;
:func:`config` takes the arguments of its ``berg_config``.  The files are written into the folder a
test gives; no model output is read.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from tests import _iceberg_case as ic, _mitgcm_files as mit, _surface_drift_synth as sd

#: columns and rows of :func:`nemo` and their width in degrees; 50 W and 65 S are sides
N, STEP = 18, 0.5
#: the ice in which a berg of :func:`nemo` or :func:`mitgcm` moves with it
PACK = {"conc": 0.95, "u": 0.1, "v": 0.05, "volume": 2.5}


def _at(value, *args):
    return value(*args) if callable(value) else value


def _east(a):
    return np.concatenate([a[..., 1:], a[..., -1:]], axis=-1)


def _north(a):
    return np.concatenate([a[..., 1:, :], a[..., -1:, :]], axis=-2)


def nemo(folder, *, days, u=0.0, v=0.0, temp=1.0, salt=34.0, bed=400.0, land=None, border="land",
         three_d=True, levels=True, bathymetry=True, ice=None):
    """Write ``mesh.nc``, one file per grid point type and, with ``ice``, ``ice.nc``: the ocean and
    the streams of the case.

    ``u``, ``v``, ``temp``, ``salt`` are numbers or ``f(day, z, lon, lat)``, ``bed`` a number or
    ``f(lon, lat)`` (m), ``land(lon, lat)`` is True in the cells of land.  ``border: "land"`` closes
    the outer ring of cells, ``"open"`` leaves it water.  ``levels`` False: a mesh file of the
    surface alone, with a depth variable or (``bathymetry`` False) without one.  ``ice``
    ``{"conc", "u", "v", "volume"}``: numbers or ``f(day, lon, lat)``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    zw = np.asarray(ic.LEVELS)
    dz, k = np.diff(zw), np.arange(zw.size - 1)[:, None, None]
    j, i = np.mgrid[0:N, 0:N]
    lon, lat = (c + (a - (N - 1) / 2) * STEP for c, a in ((ic.LON0, i), (ic.LAT0, j)))
    depth = np.broadcast_to(np.asarray(_at(bed, lon, lat), float), lon.shape).copy()
    if land is not None:
        depth[land(lon, lat)] = 0.0
    if border == "land":
        depth[[0, -1]] = depth[:, [0, -1]] = 0.0
    wet = np.where(depth > 0, np.searchsorted(zw, depth - 1e-6), 0)
    e3 = np.where(k == wet - 1, depth - zw[k], dz[:, None, None])
    to_east, to_north = np.minimum(wet, _east(wet)), np.minimum(wet, _north(wet))

    flat = {"nav_lon": lon, "nav_lat": lat, "glamt": lon, "gphit": lat, "glamf": lon + STEP / 2,
            "gphif": lat + STEP / 2, "e1t": STEP * ic.M * np.cos(np.deg2rad(lat)),
            "e2t": np.full(lon.shape, STEP * ic.M), "e2u": np.full(lon.shape, STEP * ic.M),
            "e1v": STEP * ic.M * np.cos(np.deg2rad(lat + STEP / 2))}
    mesh = xr.Dataset({name: (("y", "x"), a) for name, a in flat.items()})
    if levels:
        deep = {"tmask": (k < wet).astype(float), "e3t_0": e3, "e3u_0": np.minimum(e3, _east(e3)),
                "e3v_0": np.minimum(e3, _north(e3))}
        mesh = mesh.assign({"e3t_1d": ("z", dz),
                            **{name: (("z", "y", "x"), a) for name, a in deep.items()}})
    else:
        mesh["tmask"] = ("y", "x"), (wet > 0).astype(float)
        if bathymetry:
            mesh["bathy_metry"] = ("y", "x"), depth
    mesh.to_netcdf(folder / "mesh.nc")

    clock = {"time_counter": ("time_counter", *ic._time(days)["time"][1:])}
    layers = ic.MIDS if three_d else ic.MIDS[:1]
    points = {"U": (lon + STEP / 2, lat, to_east), "V": (lon, lat + STEP / 2, to_north),
              "T": (lon, lat, wet)}

    def var(value, point, units, closed):
        x, y, n = points[point]
        a = ic._rows(value, days, layers, x.ravel(), y.ravel()).reshape(-1, layers.size, N, N)
        a = np.where(k[:layers.size] < n, a, closed)
        dims = (f"depth{point.lower()}",) if three_d else ()
        return ("time_counter", *dims, "y", "x"), a if three_d else a[:, 0], {"units": units}
    for point, data in (("U", {"u": var(u, "U", "m/s", 0.0)}), ("V", {"v": var(v, "V", "m/s", 0.0)}),
                        ("T", {"temp": var(temp, "T", "degC", np.nan),
                               "salt": var(salt, "T", "psu", np.nan),
                               "ssh": (("time_counter", "y", "x"), np.zeros((len(days), N, N)))})):
        xr.Dataset(data, coords=clock).to_netcdf(folder / f"ocean_{point}.nc")
    sea = ic.Ocean("nemo", folder / "mesh.nc", folder / "ocean_T.nc", three_d, lon.ravel(),
                   lat.ravel(), depth.ravel(), None)
    if ice is None:
        return sea, {}
    masks = {"u": to_east > 0, "v": to_north > 0, "conc": wet > 0, "volume": wet > 0}
    names = {"u": "siu", "v": "siv", "conc": "siconc", "volume": "sivol"}
    data = {names[key]: (("time_counter", "y", "x"), np.stack([_at(
        value, day, *points[key.upper() if key in "uv" else "T"][:2]) * masks[key] for day in days]))
        for key, value in ice.items()}
    xr.Dataset(data, coords=clock).to_netcdf(folder / "ice.nc")
    return sea, {"ice": sd.stream(folder / "ice.nc", {**names, "conc": {"name": "siconc", "units": "1"}},
                                  reader="nemo")}


def mitgcm(folder, *, days, u=0.0, v=0.0, temp=1.0, salt=34.0, names=("UVEL", "VVEL"), islands=(),
           three_d=True, ice=None):
    """Write ``grid.nc``, ``ocean.nc`` and, with ``ice`` (numbers; ``conc`` and ``volume`` also
    ``f(lon, lat)``), ``ice.nc`` in the form of xmitgcm: 12 x 10 cells of 0.5 degrees from (52 W,
    67 S), three or four of the layers :data:`tests._mitgcm_files.DZ` (100 m), the lowest one partly
    open, the western column land and the other borders open.  The current is uniform; ``names`` are
    those of its components.  A 2-D run (``three_d`` False) reads the top layer of the same files.
    """
    folder = Path(folder)
    b = mit.box(-52.0, 0.5, 12, -67.0, -62.0, 10, islands=islands)
    b.levels[:, 0] = 0
    grid, data = mit.make("xmitgcm", mit.uniform(u, v), b, amp=(1.0,) * len(days),
                          dt_file=ic.DAY * (days[1] - days[0]), units=sd.EPOCH)
    data = data.rename(dict(zip(("UVEL", "VVEL"), names)))
    for name, value, units in (("THETA", temp, "degC"), ("SALT", salt, "psu")):
        data[name] = data[name].dims, np.full(data[name].shape, value), {"units": units}
    mit.save(folder, grid, data, data_name="ocean.nc")
    sea = ic.Ocean("mitgcm", folder / "grid.nc", folder / "ocean.nc", three_d, *(
        a[:-1, :-1].ravel() for a in b.corners), b.levels.ravel(), None)
    if ice is None:
        return sea, {}
    _, drift = mit.make("xmitgcm", mit.uniform(ice["u"], ice["v"]), b, amp=(1.0,) * len(days),
                        dt_file=ic.DAY * (days[1] - days[0]), units=sd.EPOCH)
    drift = drift[["UVEL", "VVEL", "THETA", "SALT"]].isel(Z=0, drop=True)
    wet, centre = b.levels > 0, [0.5 * (a[:-1, :-1] + a[1:, 1:]) for a in b.corners]
    for name, value in (("THETA", ice["conc"]), ("SALT", ice["volume"])):
        drift[name] = drift[name].dims, np.broadcast_to(_at(value, *centre) * wet,
                                                         drift[name].shape)
    roles = {"u": "SIuice", "v": "SIvice", "conc": "SIarea", "volume": "SIheff"}
    drift.rename(dict(zip(("UVEL", "VVEL", "THETA", "SALT"), roles.values()))).to_netcdf(
        folder / "ice.nc")
    return sea, {"ice": sd.stream(folder / "ice.nc", {**roles, "conc": {"name": "SIarea",
                                                                        "units": "1"}},
                                  reader="mitgcm")}


def config(folder, sea, seeds, streams, *, change=None, **kw) -> Path:
    """``berg_config`` for the files of :func:`nemo` and :func:`mitgcm`, without the keys that a
    mesh with velocities on the cell sides does not take."""
    def on_sides(doc):
        doc["mesh"] = {"type": sea.layout, "meshpath": str(sea.mesh)}
        for key in ("var_u", "var_v", "var_w", "var_eta"):
            doc["mode"].pop(key, None)
        for key in ("uv_interp", "sample_interp", "w_interp"):
            doc["numerics"].pop(key, None)
        doc["modules"]["iceberg"].pop("boundaries_as_coast", None)
        if sea.layout == "nemo":
            doc["mesh"]["nemo_grid"] = "cgrid"
            doc["data"].update({f"ncinput_{c}": str(sea.data.with_name(f"ocean_{c.upper()}.nc"))
                                for c in "uv"})
        else:
            doc["modules"]["iceberg"].update(temp_var="THETA", salt_var="SALT")
        if change is not None:
            change(doc)
    return ic.berg_config(folder, sea, seeds, streams, change=on_sides, **kw)
