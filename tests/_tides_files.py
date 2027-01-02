"""Small made-up tidal atlases with the file names, dimensions, units and fill values of the real ones.

``east(con, lon, lat)`` and ``north(con, lon, lat)`` give the complex harmonic constant in m/s; ``dry(lon, lat)``
says where there is land."""
import netCDF4
import numpy as np

FILL = 1.8446744e19


def write_fes(folder, constituents, east, north, *, lon=None, lat=None, dry=None):
    lon = np.arange(0.0, 360.0, 5.0) if lon is None else np.asarray(lon)
    lat = np.arange(-90.0, 90.1, 5.0) if lat is None else np.asarray(lat)
    x, y = np.meshgrid(lon, lat)
    land = np.zeros(x.shape, dtype=bool) if dry is None else dry(x, y)
    for sub, letter, field in (("eastward_velocity", "U", east), ("northward_velocity", "V", north)):
        (folder / sub).mkdir(parents=True, exist_ok=True)
        for con in constituents:
            z = np.broadcast_to(np.asarray(field(con, x, y), dtype=complex), x.shape)
            with netCDF4.Dataset(folder / sub / f"{con}.nc", "w") as d:
                d.createDimension("lat", lat.size)
                d.createDimension("lon", lon.size)
                d.createVariable("lat", "f4", ("lat",))[:] = lat
                d.createVariable("lon", "f4", ("lon",))[:] = lon
                for name, units, values in ((f"{letter}a", "cm/s", 100.0 * np.abs(z)),
                                            (f"{letter}g", "degrees", np.degrees(-np.angle(z)) % 360.0)):
                    v = d.createVariable(name, "f4", ("lat", "lon"), fill_value=np.float32(FILL))
                    v.units = units
                    v[:] = np.where(land, FILL, values)
    return folder


def write_tpxo10(folder, constituents, east, north, *, step=5.0, dry=None):
    """All constituents in one file, longitude first; the mask of the grid file has its value of water as fill value."""
    folder.mkdir(parents=True, exist_ok=True)
    nx, ny = int(round(360.0 / step)), int(round(180.0 / step)) + 1
    lon, lat = step * np.arange(1, nx + 1), -90.0 + step * np.arange(ny)
    axes = {"u": (lon - 0.5 * step, lat), "v": (lon, lat - 0.5 * step)}
    with netCDF4.Dataset(folder / "u_tpxo10.v2a.nc", "w") as d, netCDF4.Dataset(folder / "grid_tpxo10v2a.nc", "w") as g:
        for f in (d, g):
            f.createDimension("nx", nx)
            f.createDimension("ny", ny)
        d.createDimension("nc", len(constituents))
        d.createDimension("nct", 4)
        d.createVariable("con", "S1", ("nc", "nct"))[:] = np.array([list(c.ljust(4)) for c in constituents], dtype="S1")
        for k, field in (("u", east), ("v", north)):
            x, y = np.meshgrid(*axes[k], indexing="ij")
            land = np.zeros(x.shape, dtype=bool) if dry is None else dry(x, y)
            g.createVariable(f"m{k}", "i4", ("nx", "ny"), fill_value=1)[:] = np.where(land, 0, 1)
            d.createVariable(f"lon_{k}", "f4", ("nx", "ny"))[:] = x
            d.createVariable(f"lat_{k}", "f4", ("nx", "ny"))[:] = y
            z = np.array([np.where(land, 0.0, np.broadcast_to(field(c, x, y), x.shape)) for c in constituents])
            for name, units, values in ((f"{k}a", "cm/s", 100.0 * np.abs(z)),
                                        (f"{k}p", "degree GMT", np.degrees(-np.angle(z)) % 360.0)):
                v = d.createVariable(name, "f4", ("nc", "nx", "ny"))
                v.units = units
                v[:] = values
    return folder


def write_tpxo(folder, constituents, east, north, *, step=5.0, depth=50.0, dry=None):
    """The nodes of u half a cell west of the depth point, those of v half a cell south; the longitudes
    rounded as in the real files."""
    folder.mkdir(parents=True, exist_ok=True)
    nx, ny = int(round(360.0 / step)), int(round(180.0 / step)) + 1
    axes = {"z": (step * np.arange(1, nx + 1), -90.0 + step * np.arange(ny))}
    axes["u"] = (axes["z"][0] - 0.5 * step, axes["z"][1])
    axes["v"] = (axes["z"][0], axes["z"][1] - 0.5 * step)
    axes = {k: (lon * (1.0 - 1.1e-8), lat) for k, (lon, lat) in axes.items()}

    def head(d):
        d.createDimension("nx", nx)
        d.createDimension("ny", ny)

    def axis(d, kinds):
        for k in kinds:
            d.createVariable(f"lon_{k}", "f8", ("nx",))[:] = axes[k][0]
            d.createVariable(f"lat_{k}", "f8", ("ny",))[:] = axes[k][1]

    water = {}
    with netCDF4.Dataset(folder / "grid_tpxo9_atlas_30_v5.nc", "w", format="NETCDF3_64BIT_OFFSET") as d:
        head(d)
        axis(d, "zuv")
        for k in "zuv":
            x, y = np.meshgrid(*axes[k], indexing="ij")
            h = np.broadcast_to(np.asarray(depth(x, y) if callable(depth) else depth, dtype=float), x.shape)
            water[k] = np.where(dry(x, y), 0.0, h) if dry is not None else h
            v = d.createVariable(f"h{k}", "f4", ("nx", "ny"))
            v.units = "meter"
            v[:] = water[k]
    for con in constituents:
        with netCDF4.Dataset(folder / f"u_{con}_tpxo9_atlas_30_v5.nc", "w",
                             format="NETCDF3_64BIT_OFFSET") as d:
            head(d)
            axis(d, "uv")
            for k, field in (("u", east), ("v", north)):
                x, y = np.meshgrid(*axes[k], indexing="ij")
                t = np.asarray(field(con, x, y), dtype=complex) * water[k] * 1e4
                for part, values in (("Re", t.real), ("Im", t.imag)):
                    v = d.createVariable(k + part, "i4", ("nx", "ny"))
                    v.units = "centimeter^2/sec"
                    v[:] = np.rint(values)
    return folder
