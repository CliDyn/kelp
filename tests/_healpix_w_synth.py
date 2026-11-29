"""A small synthetic HEALPix store in the DestinE layout (tests only).

The store the w-reconstruction tool reads: layer velocities ``avg_uoe`` /
``avg_von`` on ``(time, level, cell)``, the sea-surface height ``avg_zos``
on ``(time, cell)``, ``filled_<var>`` flags per record, a ``crs`` variable
(NEST) and a daily time axis. Content:

- potential flow ``V = U0 (g - C (C.g))``, ``g = (y, x, 0)`` (``C`` the unit
  centre vector), times the depth profile ``cos(pi zc / z[-1])`` (``zc`` the
  layer mid-depths) and the factor ``1 + 0.1 t`` of record t;
- deepest wet layer ``kb = clip(floor(K - 2 - 2 (1 + sin 3 lon cos 2 lat)),
  1, K - 2)`` (``flat``: ``K - 2`` everywhere); land north of 60 N and in a
  box ``|lat| < 15``, ``20 < lon < 50``, at every depth; NaN where dry;
- ``avg_zos = 0.01 t x`` on the sea (``x`` = the first Cartesian
  component of the centre), so d(zos)/dt is the same at every record;
- ``ssh_gap``: zos NaN on the wet coastal ring-1 pixels (a dry pixel among
  the 8 neighbours) with ``45 < lat < 60`` and ``0 < lon < 40``: wet
  columns without a sea-surface height.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

#: interface depths (m) of the synthetic stores: K = 8 interfaces, 7 layers
LEV_W = [0.0, 10.0, 30.0, 60.0, 100.0, 200.0, 400.0, 700.0]
#: amplitude of the potential flow (m/s)
U0 = 0.05


def write_store(path, *, nside=16, levels=LEV_W, n_records=3, pad=False,
                calendar=None, ssh_gap=True, flat=False, edit=None) -> Path:
    """Write the synthetic store as Zarr and return its path.

    Parameters
    ----------
    path : str or Path
        Output Zarr store (overwritten).
    nside : int
        HEALPix resolution (NEST order).
    levels : sequence of float
        K interface depths (m), 0 first.
    n_records : int
        Daily records from 2013-04-14.
    pad : bool
        u and v on K levels with the last one all NaN (else K - 1).
    calendar : str, optional
        None: ``datetime64`` stamps; e.g. ``"noleap"``: cftime stamps
        encoded as ``days since 2013-01-01`` in that calendar.
    ssh_gap : bool
        Wet coastal pixels without zos (see the module docstring).
    flat : bool
        Every column wet down to layer K - 2.
    edit : callable, optional
        ``edit(ds)`` changes the dataset before the write (returning a new
        dataset or None after an in-place change).

    Returns
    -------
    Path
    """
    import healpy as hp
    import pandas as pd
    import xarray as xr

    z = np.asarray(levels, dtype=np.float64)
    K = z.size
    npix = 12 * nside * nside
    pix = np.arange(npix)
    x, y, zz = hp.pix2vec(nside, pix, nest=True)
    lon, lat = hp.pix2ang(nside, pix, nest=True, lonlat=True)
    lam, phi = np.deg2rad(lon), np.deg2rad(lat)
    EE = np.stack([-np.sin(lam), np.cos(lam), 0.0 * lam], 1)
    EN = np.stack([-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam),
                   np.cos(phi)], 1)
    gx, gy = y, x
    rg = x * gx + y * gy
    V = np.stack([gx - x * rg, gy - y * rg, -zz * rg], 1) * U0
    u0 = (V * EE).sum(1)
    v0 = (V * EN).sum(1)
    zc = 0.5 * (z[1:] + z[:-1])
    prof = np.cos(np.pi * zc / z[-1])
    if flat:
        kb = np.full(npix, K - 2, dtype=np.int64)
    else:
        kb = np.floor(K - 2 - 2.0 * (1.0 + np.sin(3.0 * lam)
                                     * np.cos(2.0 * phi))).astype(np.int64)
        kb = np.clip(kb, 1, K - 2)
    land = (lat > 60.0) | ((np.abs(lat) < 15.0) & (lon > 20.0) & (lon < 50.0))

    T = int(n_records)
    nlev = K if pad else K - 1
    U = np.full((T, nlev, npix), np.nan, dtype=np.float32)
    Vv = np.full((T, nlev, npix), np.nan, dtype=np.float32)
    for t in range(T):
        fac = 1.0 + 0.1 * t
        for k in range(K - 1):
            wetk = (k <= kb) & ~land
            U[t, k] = np.where(wetk, fac * prof[k] * u0, np.nan)
            Vv[t, k] = np.where(wetk, fac * prof[k] * v0, np.nan)
    zos = np.stack([np.where(land, np.nan, 0.01 * t * x)
                    for t in range(T)]).astype(np.float32)
    if ssh_gap:
        nb8 = np.asarray(hp.get_all_neighbours(nside, pix, nest=True))
        dry_nb = ((nb8 >= 0) & land[np.where(nb8 >= 0, nb8, 0)]).any(0)
        gap = (~land & dry_nb & (lat > 45.0) & (lat < 60.0)
               & (lon > 0.0) & (lon < 40.0))
        zos[:, gap] = np.nan

    if calendar is None:
        time = xr.Variable(("time",), pd.date_range("2013-04-14", periods=T,
                                                    freq="D").values)
    else:
        import cftime
        stamps = cftime.num2date(103 + np.arange(T), "days since 2013-01-01",
                                 calendar=calendar)
        time = xr.Variable(("time",), np.asarray(stamps))
        time.encoding = {"units": "days since 2013-01-01",
                         "calendar": calendar, "dtype": np.dtype("int64")}

    ds = xr.Dataset(
        {"avg_uoe": (("time", "level", "cell"), U),
         "avg_von": (("time", "level", "cell"), Vv),
         "avg_zos": (("time", "cell"), zos),
         "crs": ((), np.int32(0), {"grid_mapping_name": "healpix",
                                   "healpix_nside": int(nside),
                                   "healpix_order": "nest"})},
        coords={"time": time,
                "level": ("level", np.arange(1, nlev + 1, dtype=np.int32))})
    for name in ("avg_uoe", "avg_von", "avg_zos"):
        ds["filled_" + name] = ("time", np.ones(T, dtype=np.float32))
    if edit is not None:
        res = edit(ds)
        if res is not None:
            ds = res
    path = Path(path)
    with warnings.catch_warnings():
        # zarr 3 on the consolidated metadata xarray writes by default
        warnings.filterwarnings("ignore",
                                message="Consolidated metadata is currently")
        ds.to_zarr(str(path), mode="w")
    return path
