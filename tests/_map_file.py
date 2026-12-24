"""Map files for the tests of ``data.maps``: a 2-D variable on a longitude-latitude grid."""
import numpy as np
import xarray as xr


def write(path, lon, lat, values, *, name="z", units="m", positive=None, dims=("lat", "lon"),
          fill=None, **attrs):
    """A NetCDF file (or a Zarr store, by the suffix) with ``values`` on ``(lat, lon)``; a
    callable is evaluated at the cell centres."""
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    if callable(values):
        values = values(*np.meshgrid(lon, lat))
    attrs.update({k: v for k, v in (("units", units), ("positive", positive)) if v is not None})
    ds = xr.Dataset({name: (dims, np.asarray(values), attrs)},
                    coords={"lon": ("lon", lon, {"units": "degrees_east"}),
                            "lat": ("lat", lat, {"units": "degrees_north"})})
    encoding = {} if fill is None else {name: {"_FillValue": fill}}
    if str(path).endswith(".zarr"):
        ds.to_zarr(path, zarr_format=2, encoding=encoding)
    else:
        ds.to_netcdf(path, encoding=encoding)
    return str(path)


def centres(start, stop, step):
    """Cell centres from ``start + step/2`` to ``stop - step/2``."""
    n = int(round((stop - start) / step))
    return start + step * (np.arange(n) + 0.5)
