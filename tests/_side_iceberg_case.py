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


def on_sides(sea, change=None):
    """The edit of the document of ``berg_config`` for the files of :func:`nemo`, :func:`fold` and
    :func:`mitgcm`; ``change(doc)`` is applied after it."""
    def edit(doc):
        doc["mesh"] = {"type": sea.layout, "meshpath": str(sea.mesh),
                       **{k: v for k, v in doc["mesh"].items() if k == "rotation"}}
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
    return edit


def config(folder, sea, seeds, streams, *, change=None, **kw) -> Path:
    """``berg_config`` for the files of :func:`nemo` and :func:`mitgcm`, without the keys that a
    mesh with velocities on the cell sides does not take."""
    return ic.berg_config(folder, sea, seeds, streams, change=on_sides(sea, change), **kw)


#: the records of :func:`fleet` (days); the run of 32 steps of 6 h takes the first eight days
FLEET_DAYS = np.arange(0.0, 11.1, 0.25)


def fleet(folder, sea=None, streams=None, *, border="land", three_d=True, seeds=ic.FLEET,
          n_steps=ic.FLEET_STEPS, change=None, **kw):
    """The case of ``tests/_iceberg_case.fleet`` as NEMO files: ``(configuration, ocean,
    streams)``.  The same current, water, wind, ice and bed of 200 m in the south-east; no tide,
    since the sea surface of these files is at 0 m.  ``sea`` and ``streams`` of an earlier call
    are used again."""
    folder = Path(folder)
    if sea is None:
        sea, streams = nemo(
            folder, days=FLEET_DAYS, border=border, three_d=three_d,
            u=lambda d, z, lon, lat: 0.25 * np.exp(-z / 200.0) + 0.02 * (lat + 65),
            v=lambda d, z, lon, lat: 0.03 * np.sin(d + lon) * np.exp(-z / 100.0),
            temp=lambda d, z, lon, lat: 1.5 - 0.004 * z + 0.05 * (lon - ic.LON0) + 0.0 * lat,
            salt=lambda d, z, lon, lat: 33.8 + 0.002 * z + 0.0 * lon,
            bed=lambda lon, lat: np.where((lon > -50.0) & (lat < -65.0), 200.0, 400.0),
            ice={"conc": lambda d, lon, lat: np.where(lon < -51.5, 0.95, 0.1),
                 "u": lambda d, lon, lat: 0.1 + 0.02 * np.sin(d) + 0.0 * lon, "v": 0.05,
                 "volume": 2.5})
        streams["atmos"] = ic.wind(
            folder, FLEET_DAYS, lambda d, lon, lat: 8.0 * np.cos(0.5 * d) + 0.1 * lat + 6.5,
            lambda d, lon, lat: 6.0 * np.sin(0.5 * d) + 0.05 * lon)
    cfg = config(folder, sea, seeds, streams, dt=ic.FLEET_DT, n_steps=n_steps, change=change, **kw)
    return cfg, sea, streams


def fold(folder, *, days, vy=0.5, temp=1.0, salt=34.0):
    """The tripolar grid with an F-pivot north fold of ``tests/_nemo_cgrid_orca.py`` (around 0 E,
    0 N; the fold is the segment of the equator between 1 W and 1 E) as files of a surface run,
    with the discrete flow of ``vy`` m/s to the north.  No bed: run it with ``grounding: false``."""
    from tests._nemo_cgrid_orca import strip
    from tests.test_nemo_cgrid import _orca_fields
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    g, flon, flat, tmask, e2u, e1v, u, v = _orca_fields("F", True, vy)
    xr.Dataset({
        "tmask": (("z", "y", "x"), strip(tmask, True)[None].astype(float)),
        "nav_lon": (("y", "x"), g.xy["T"][0]), "nav_lat": (("y", "x"), g.xy["T"][1]),
        "glamf": (("y", "x"), flon), "gphif": (("y", "x"), flat),
        "e2u": (("y", "x"), e2u), "e1v": (("y", "x"), e1v)}).to_netcdf(folder / "mesh.nc")
    clock = {"time_counter": ("time_counter", *ic._time(days)["time"][1:])}

    def var(a, units):
        return (("time_counter", "y", "x"), np.broadcast_to(a, (len(days), *flon.shape)).copy(),
                {"units": units})
    for point, data in (("U", {"u": var(u, "m/s")}), ("V", {"v": var(v, "m/s")}),
                        ("T", {"temp": var(temp, "degC"), "salt": var(salt, "psu"),
                               "ssh": var(0.0, "m")})):
        xr.Dataset(data, coords=clock).to_netcdf(folder / f"ocean_{point}.nc")
    lon, lat = g.xy["T"]
    return ic.Ocean("nemo", folder / "mesh.nc", folder / "ocean_T.nc", False, lon.ravel(),
                    lat.ravel(), np.zeros(lon.size), None)


def cell_of(lon, lat):
    """``(row, column)`` of the cell of :func:`nemo` that holds a position."""
    edge = (N / 2) * STEP
    return (np.floor((np.asarray(lat) - ic.LAT0 + edge) / STEP).astype(int),
            np.floor((np.asarray(lon) - ic.LON0 + edge) / STEP).astype(int))
