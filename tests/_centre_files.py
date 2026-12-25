"""Synthetic files of currents at the cell centres of a longitude-latitude grid
(``mesh.type: lonlat_centre``): names, labels, axes and packing as in the cut-outs of
ocean services.  A variable is an array ``(time[, level], lat, lon)``, NaN on land."""
import numpy as np
import xarray as xr

LABELS = {"uo": "eastward_sea_water_velocity", "vo": "northward_sea_water_velocity",
          "wo": "upward_sea_water_velocity", "thetao": "sea_water_potential_temperature",
          "so": "sea_water_salinity", "deptho": "sea_floor_depth_below_geoid"}


def axes(lon, lat, z=None):
    out = {"latitude": ("latitude", np.asarray(lat), {"standard_name": "latitude", "units": "degrees_north"}),
           "longitude": ("longitude", np.asarray(lon), {"standard_name": "longitude", "units": "degrees_east"})}
    if z is not None:
        out["depth"] = ("depth", np.asarray(z), {"standard_name": "depth", "units": "m", "positive": "down"})
    return out


def fields(lon, lat, z=None, *, first="2020-01-01", step=1.0, labels=LABELS, **variables):
    """The dataset of some variables; the records lie ``step`` days apart, from ``first`` on."""
    n = next(iter(variables.values())).shape[0]
    data = {}
    for name, a in variables.items():
        dims = ("time", "depth", "latitude", "longitude") if a.ndim == 4 else ("time", "latitude", "longitude")
        data[name] = (dims, a, {"standard_name": labels[name], "units": "m s-1"} if name in labels else {})
    ds = xr.Dataset(data, coords=axes(lon, lat, z))
    ds["time"] = "time", step * np.arange(float(n)), {"units": f"days since {first}", "standard_name": "time",
                                                    "calendar": "proleptic_gregorian"}
    return ds


def static(lon, lat, depth):
    """The static file: the depth of the sea floor, NaN on land."""
    return xr.Dataset({"deptho": (("latitude", "longitude"), np.asarray(depth, float),
                                  {"standard_name": LABELS["deptho"], "units": "m"})},
                      coords=axes(lon, lat))


def save(path, ds, packed=False):
    """``packed``: two-byte integers with a scale and a fill value."""
    code = ({"dtype": "i2", "scale_factor": 1e-4, "add_offset": 0.0, "_FillValue": -32767} if packed
            else {"_FillValue": -999.0})
    ds.to_netcdf(path, encoding={n: code for n in ds.data_vars})
    return ds


def layers(levels, n_z, value=0.0):
    """One field ``(n_z, ny, nx)``: ``value`` in the first ``levels`` layers of each cell, NaN below."""
    k = np.arange(n_z)[:, None, None]
    return np.where(k < np.asarray(levels), value, np.nan)
