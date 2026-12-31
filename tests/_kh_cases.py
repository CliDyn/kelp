"""Files of still water with a horizontal diffusivity ``Kh``, one small case for every reader that takes
``numerics.diffusion.var_kh``: 100 m2/s in the second layer and 0 in the others, or one value for each
column.

:func:`write` gives a configuration, :data:`READERS` the names of the readers, :func:`place` a position
well inside the water with the mid-depths of its first three layers.
"""
from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import numpy as np
import xarray as xr
import yaml

NODES = ("fesom2", "healpix", "fesom14", "fvcom", "fesomc")
CELLS = ("nemo", "mitgcm", "roms", "oceananigans", "lonlat_centre", "mom6", "icon")
READERS = NODES + CELLS
#: the diffusivity (m2/s) of the first layers
IN_LAYERS = (0.0, 100.0, 0.0)
DAY = 86400.0


def profile(n: int) -> np.ndarray:
    return np.r_[IN_LAYERS, np.zeros(max(n - 3, 0))][:n]


def _raw(folder, mesh, data, **mode):
    return {"mode": {"Fdrift2D": False, "Fdrift3D": True, **mode},
            "numerics": {"dt": 600.0, "integrator": "rk2", "temporal_interp": True},
            "mesh": mesh, "data": {"time_averaging": "instant", **data},
            "time": {"start_time_idx": 0, "n_steps": 3}}


def _fesom2(folder, layers, times):
    from tests import _column_runs as cr
    mesh, data = cr.zlevel_case(folder, n_time=len(times))
    with nc.Dataset(data, "a") as f:
        for name in ("unod", "vnod", "w", "ssh"):
            f[name][:] = 0.0
        n = f.dimensions["nod2"].size
        if layers:
            f.createVariable("Kh", "f8", ("time", "nz1", "nod2"))[:] = (
                times[:, None, None] * profile(4)[:, None] * np.ones(n))
        else:
            f.createVariable("Kh", "f8", ("time", "nod2"))[:] = times[:, None] * (1.0 + np.arange(n))
    raw = _raw(folder, {"type": "fesom2", "meshpath": str(mesh)}, {"ncinput": str(data)},
               var_u="unod", var_v="vnod", var_w="w", var_eta="ssh")
    raw["numerics"].update(uv_interp="barycentric", w_interp="barycentric")
    return raw, (5.1, 4.9), (5.0, 17.5, 37.5)


def _healpix(folder, layers, times):
    from tests._healpix_w_synth import LEV_W, write_store

    def edit(ds):
        ds["avg_uoe"], ds["avg_von"], ds["avg_zos"] = (0.0 * ds[n] for n in ("avg_uoe", "avg_von", "avg_zos"))
        wet = np.isfinite(ds["avg_uoe"].values)
        if layers:
            kh = np.where(wet, times[:, None, None] * profile(wet.shape[1])[:, None], np.nan)
            ds["Kh"] = ds["avg_uoe"].dims, kh
        else:
            n = wet.shape[-1]
            ds["Kh"] = ("time", "cell"), np.where(wet[:, 0], times[:, None] * (1.0 + np.arange(n)), np.nan)
        ds["filled_Kh"] = "time", np.ones(len(times), np.float32)

    store = write_store(folder / "s.zarr", n_records=len(times), ssh_gap=False, edit=edit)
    raw = _raw(folder, {"type": "healpix", "meshpath": str(store), "levels": list(LEV_W)},
               {"ncinput": str(store)}, var_u="avg_uoe", var_v="avg_von", var_eta="avg_zos", w_source="zero")
    raw["numerics"].update(uv_interp="barycentric", w_interp="barycentric", dt=3600.0)
    return raw, (-150.0, 2.0), (5.0, 20.0, 45.0)


def _fesom14(folder, layers, times):
    from tests import test_fesom14_tracking as f14
    data = f14._data(folder / "data", {n: f14._zero for n in ("uo", "vo", "wo")}, n_time=len(times))
    if layers:
        f14._write_var(data / "Kh.nc", "Kh", lambda t, z, lon, lat: 100.0 * (z == 10.0) + 0.0 * (t + lon),
                       n_time=len(times), bounds=True, polygons=False)
    else:
        tvars, tdims = f14._time_vars(len(times), True)
        f14._write_nc(data / "Kh.nc", {"time": None, **tdims, "ncells": f14.LON.size}, tvars + [
            ("Kh", ("time", "ncells"), times[:, None] * (1.0 + np.arange(f14.LON.size)), {"_FillValue": 1e20})])
    raw = _raw(folder, {"type": "fesom14", "meshpath": str(data)}, {"ncinput": str(data)})
    del raw["data"]["time_averaging"]
    raw["numerics"].update(uv_interp="barycentric", w_interp="barycentric", dt=3600.0)
    return raw, (11.6, 41.5), (5.0, 17.0, 37.0)


def _sigma(kind):
    def make(folder, layers, times):
        from tests._fvcom_files import Case, write as fvcom, write_fesomc
        c = Case(u=lambda x, y, s, t: 0.0 * x, n_times=len(times))
        rows = profile(4)[:, None] * np.ones(c.lon.size) if layers else 1.0 + np.arange(c.lon.size)
        c.extra["Kh"] = (("time", *(("siglay" if kind == "fvcom" else "sigmam1",) if layers else ()), "node"),
                         times.reshape((-1,) + (1,) * rows.ndim) * rows)
        path = (fvcom if kind == "fvcom" else write_fesomc)(folder / "a.nc", c)
        raw = _raw(folder, {"type": kind, "meshpath": str(path)}, {"ncinput": str(path)})
        raw["numerics"]["w_interp"] = "barycentric"
        return raw, (0.041, 0.031), (1.0, 4.0, 9.0)
    return make


def _nemo(folder, layers, times):
    from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, _write_case
    nl = np.full((NY, NX), K)
    nl[0], nl[-1], nl[:, 0], nl[:, -1] = 0, 0, 0, 0
    still = np.zeros((K, NY, NX))
    grid_t, mask = _write_case(folder, nl, np.full((NY, NX), DZ), still, still, n_time=len(times))
    rows = profile(K)[:, None, None] * np.ones((NY, NX)) if layers else 1.0 + np.arange(NY * NX).reshape(NY, NX)
    with xr.open_dataset(grid_t) as ds:
        ds = ds.load()
    dims = ("time_counter", *(("deptht",) if layers else ()), "y", "x")
    ds["Kh"] = dims, times.reshape((-1,) + (1,) * rows.ndim) * rows
    ds.to_netcdf(folder / "K_grid_T.nc")
    for g in "UV":
        (folder / f"E_grid_{g}.nc").rename(folder / f"K_grid_{g}.nc")
    raw = _raw(folder, {"type": "nemo", "meshpath": mask, "nemo_grid": "cgrid"},
               {"ncinput": str(folder / "K_grid_T.nc")})
    return raw, (3.4 * D, 2.4 * D), tuple(DZ * (np.arange(3) + 0.5))


def _mitgcm(folder, layers, times):
    from tests import _mitgcm_files as mit
    form = mit.FORMS[0]
    b = mit.box(4.4, 0.1, 12, -0.5, 0.5, 10, lowest=4)
    grid, data = mit.make(form, mit.uniform(0.0, 0.0), b, amp=(1.0,) * len(times))
    t, z, _, _, y, _, x, _ = mit.DIMS[form]
    rows = profile(4)[:, None, None] * np.ones((b.ny, b.nx)) if layers else (
        1.0 + np.arange(b.ny * b.nx).reshape(b.ny, b.nx))
    data["Kh"] = (t, *((z,) if layers else ()), y, x), times.reshape((-1,) + (1,) * rows.ndim) * rows
    mit.save(folder, grid, data)
    mid = mit.ZW[:3] + 0.5 * mit.DZ[:3]
    raw = _raw(folder, {"type": "mitgcm", "meshpath": str(folder / "grid.nc")},
               {"ncinput": str(folder / "data.nc")})
    return raw, (4.93, 0.03), tuple(mid)


def _roms(folder, layers, times):
    from tests._roms_files import Case, make
    c = Case(h=np.full((6, 7), 50.0), mask=np.ones((6, 7), int), rivers=[])
    c.mask[0] = c.mask[:, 0] = 0
    ny, nx, nt = 6, 7, len(times)
    rows = profile(c.K)[:, None, None] * np.ones((ny, nx)) if layers else 1.0 + np.arange(ny * nx).reshape(ny, nx)
    make(folder / "a.nc", c, np.zeros((nt, c.K, ny, nx - 1)), np.zeros((nt, c.K, ny - 1, nx)),
         np.zeros((nt, ny, nx)), scalars={"Kh": times.reshape((-1,) + (1,) * rows.ndim) * rows})
    mid = -0.5 * (c.z_w(0.0 * c.h)[1:] + c.z_w(0.0 * c.h)[:-1])[:, 3, 3]
    raw = _raw(folder, {"type": "roms", "meshpath": str(folder / "a.nc")}, {"ncinput": str(folder / "a.nc")})
    lon, lat = c.rho
    return raw, (float(lon[3, 3]), float(lat[3, 3])), tuple(np.sort(mid)[:3])


def _mom6(folder, layers, times):
    from tests._mom6_files import Case, write as files
    c = Case(np.pad(np.full((4, 5), 60.0), 1), np.array([0.0, 10.0, 30.0, 60.0]))
    nt, (ny, nx) = len(times), c.depth.shape
    rows = profile(3)[:, None, None] * np.ones((ny, nx)) if layers else 1.0 + np.arange(ny * nx).reshape(ny, nx)
    static, out = files(folder, c, np.zeros((nt, 3, ny, nx + 1)), np.zeros((nt, 3, ny + 1, nx)),
                        times=np.arange(nt), scalars={"Kh": times.reshape((-1,) + (1,) * rows.ndim) * rows})
    raw = _raw(folder, {"type": "mom6", "meshpath": str(static), "rho0": 1035.0}, {"ncinput": str(out)})
    return raw, (5.7, 50.35), (5.0, 20.0, 45.0)


def _icon(folder, layers, times):
    from tests._icon_files import Patch, write as files
    p = Patch(island=False)
    p.levels[p.levels > 0] = 3
    still = np.zeros((len(times), 3, p.size))
    rows = profile(3)[:, None] * np.ones(p.size) if layers else 1.0 + np.arange(p.size)
    grid, out = files(folder, p, still, still, times=np.arange(len(times)),
                      scalars={"Kh": times.reshape((-1,) + (1,) * rows.ndim) * rows})
    raw = _raw(folder, {"type": "icon", "meshpath": str(grid)}, {"ncinput": str(out)})
    at = np.argmin(np.hypot(p.clon - p.clon.mean(), p.clat - p.clat.mean()))
    return raw, (float(p.clon[at]), float(p.clat[at])), (5.0, 20.0, 45.0)


def _centres(kind):
    def make(folder, layers, times):
        from tests.test_centre_and_oceananigans_runs import Z, _files
        lon_f, lat_f, floor = 10.0 + 0.1 * np.arange(9), 40.0 + 0.1 * np.arange(8), np.full((7, 8), 60.0)
        _files(kind, folder, lon_f, lat_f, floor, lambda x, y: 0.0 * x, lambda x, y: 0.0 * x,
               amp=(1.0,) * len(times), dt_file=DAY)
        name = "cur.nc" if kind == "lonlat_centre" else "a.nc"
        with xr.open_dataset(folder / name, decode_times=False) as ds:
            ds = ds.load()
        like = ds["thetao" if kind == "lonlat_centre" else "T"].dims
        if layers:                                  # Oceananigans counts them from the bed
            rows = profile(4)[::1 if kind == "lonlat_centre" else -1, None, None] * np.ones((7, 8))
        else:
            rows = 1.0 + np.arange(56.0).reshape(7, 8)
        ds["Kh"] = like if layers else (like[0], *like[2:]), times.reshape((-1,) + (1,) * rows.ndim) * rows
        ds.to_netcdf(folder / name)
        mesh = folder / ("static.nc" if kind == "lonlat_centre" else name)
        data = {"ncinput": str(folder / name)}
        raw = _raw(folder, {"type": kind, "meshpath": str(mesh)}, data)
        if kind == "lonlat_centre":
            raw["data"] = {**data, "time_stamp": "instant", "time_window": "1 d"}
        return raw, (10.34, 40.36), tuple(Z[:3])
    return make


_MAKE = {"fesom2": _fesom2, "healpix": _healpix, "fesom14": _fesom14, "nemo": _nemo, "mitgcm": _mitgcm,
         "roms": _roms, "oceananigans": _centres("oceananigans"), "lonlat_centre": _centres("lonlat_centre"),
         "mom6": _mom6, "icon": _icon, "fvcom": _sigma("fvcom"), "fesomc": _sigma("fesomc")}


def write(folder: Path, reader: str, *, layers: bool = True, times=(1.0, 1.0), seeds=None, tag="run",
          diffusion=None, **sections):
    """``(configuration, place, depths)``.

    ``times``: a factor of the diffusivity for each record.  ``seeds``: rows ``(lon, lat, z)``, by
    default one in each of the first three layers of the place.
    """
    folder.mkdir(parents=True, exist_ok=True)
    raw, place, depths = _MAKE[reader](folder, layers, np.asarray(times, float))
    raw["numerics"]["diffusion"] = {"enabled": True, "scheme": "hastings1970", "var_kh": "Kh",
                                    **(diffusion or {})}
    for key, value in sections.items():
        raw[key] = {**raw.get(key, {}), **value}
    seeds = [(*place, z) for z in depths] if seeds is None else seeds
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    raw["data"].update(inicloud=str(folder / f"{tag}.dat"), output_path=str(folder / f"{tag}.nc"))
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path, place, depths
