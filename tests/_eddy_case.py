"""Files of an eddy-induced velocity beside the currents of ``tests/_shelf_case.py`` or
``tests/_cavity_case.py``, as FESOM2 writes them, and the block ``data.eddy_velocity``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import xarray as xr

NAMES = ("bolus_u", "bolus_v", "bolus_w")


def add_eddy(shelf, u: Any = 0.0, v: Any = 0.0, w: Any = 0.0, *, stamps=None,
             layout: str = "element", folder: Optional[Path] = None, names: Sequence[str] = NAMES,
             missing: float = 0.0, calendar: str = "proleptic_gregorian") -> Path:
    """Write ``<name>.fesom.<year>.nc``, one file per variable and year of the stamps.

    Parameters
    ----------
    shelf : tests._shelf_case.Shelf
        Of ``_shelf_case.build`` or ``_cavity_case.build(...).shelf``.
    u, v, w
        A number, one per record, or the full array (records, layers or interfaces, elements or
        nodes).  ``w`` is positive up, on nodes and interfaces; from a number or one per record it
        is 0 on the first and the last interface of the water.
    stamps : array of datetime64
        Default: those of the currents.
    layout : str
        Where u and v are: ``"element"``, as the model writes them, or ``"node"``.
    folder : Path
        Default: that of the currents.
    missing : float
        What stands outside the water: 0.0, or NaN.
    calendar : str
        The name the time axis gives to its calendar; the numbers are those of the stamps.

    Returns
    -------
    Path
        The folder.
    """
    folder = Path(shelf.data if folder is None else folder)
    folder.mkdir(parents=True, exist_ok=True)
    if stamps is None:
        with xr.open_dataset(Path(shelf.data) / "w.fesom.2010.nc") as currents:
            stamps = currents["time"].values
    stamps = np.asarray(stamps, dtype="datetime64[s]")
    with xr.open_dataset(shelf.mesh) as mesh:
        n_layers = mesh.sizes["nz"] - 1
        ends = {"elem": mesh["nlevels"].values, "nod2": mesh["nlevels_nod2D"].values}
        tops = {dim: mesh[name].values if name in mesh else np.ones(ends[dim].size)
                for dim, name in (("elem", "ulevels"), ("nod2", "ulevels_nod2D"))}

    def field(value, dim, interfaces):
        first, last = tops[dim].astype(int) - 1, ends[dim].astype(int) - 1
        k = np.arange(n_layers + interfaces)[:, None]
        a = np.asarray(value, dtype=float)
        if a.ndim < 3:
            a = np.broadcast_to(a.reshape(-1, 1, 1), (stamps.size, k.size, first.size))
            if interfaces:
                a = np.where((k <= first) | (k == last), 0.0, a)
        return np.where((k >= first) & (k < last + interfaces), a, missing)

    place = {"element": "elem", "node": "nod2"}[layout]
    years = stamps.astype("datetime64[Y]")
    for name, value, dim, vertical in ((names[0], u, place, "nz1"), (names[1], v, place, "nz1"),
                                       (names[2], w, "nod2", "nz")):
        a = field(value, dim, vertical == "nz")
        for year in np.unique(years):
            of = years == year
            seconds = (stamps[of] - year.astype("datetime64[s]")).astype(float)
            time = xr.Variable("time", seconds, {"units": f"seconds since {year}-01-01 00:00:00",
                                                 "calendar": calendar})
            xr.Dataset({name: (("time", vertical, dim), a[of], {"units": "m/s"})},
                       coords={"time": time}).to_netcdf(folder / f"{name}.fesom.{year}.nc")
    return folder


def eddy(axes: Any = "geographic", **keys) -> Dict[str, Any]:
    """The block, for ``config(..., data={"eddy_velocity": eddy()})``."""
    return {"axes": axes, **keys}
