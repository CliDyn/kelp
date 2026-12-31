"""A small synthetic shelf for runs through ``kelp run``: a FESOM2 mesh of 0-2 E,
60-60.4 N with uneven layers, flat to 1 E and falling to 400 m at 2 E, and a
steady current, written into a temporary folder.
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, NamedTuple, Optional

import numpy as np
import xarray as xr
import yaml

from tests._fesom2_synth import grid_geometry, write_meshdiag

LEVELS = np.array([0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0, 150.0, 200.0, 300.0, 400.0])


class Shelf(NamedTuple):
    mesh: Path
    data: Path


def shelf_depth(lon, lat):
    return 60.0 + 340.0 * np.clip(lon - 1.0, 0.0, 1.0)


def flat_depth(lon, lat):
    return np.full_like(lon, 400.0)


def build(folder, *, depth: Callable = flat_depth, u: float = 0.1, n_records: int = 8,
          extra: Optional[Dict[str, float]] = None, az: Optional[np.ndarray] = None,
          at_centres: bool = False) -> Shelf:
    """Write the mesh and ``n_records`` daily means (stamped at the end of the day); ``az``
    (records, interfaces) is the vertical diffusivity ``Av``.  The bed of an element is the level
    nearest to the mean ``depth`` of its nodes, with ``at_centres`` to ``depth`` at its centre."""
    folder = Path(folder)
    (folder / "ocean").mkdir(parents=True, exist_ok=True)
    lon, lat, tri = grid_geometry(21, 5, 0.0, 60.0, 0.1)
    elem = (tri - 1).astype(int)
    under = (depth(lon[elem].mean(1), lat[elem].mean(1)) if at_centres
             else depth(lon, lat)[elem].mean(1))
    bottom = np.abs(LEVELS[None, :] - under[:, None]).argmin(1)
    bottom = np.maximum(bottom, 1)
    node = np.zeros(lon.size, dtype=int)
    for k in range(3):
        np.maximum.at(node, elem[:, k], bottom)
    mesh = write_meshdiag(
        folder / "fesom.mesh.diag.nc", "comp", geometry=(lon, lat, tri), zbar=-LEVELS,
        zbar_n_bottom=-LEVELS[node], nlevels=bottom + 1, ulevels=np.ones(len(tri)),
        zbar_e_bottom=-LEVELS[bottom], nlevels_nod2D=node + 1)
    mids = 0.5 * (LEVELS[1:] + LEVELS[:-1])
    time = np.datetime64("2010-01-01", "ns") + (np.arange(n_records) + 1) * np.timedelta64(1, "D")

    def field(name, value, vertical):
        dims = ("time", *([vertical] if vertical else []), "nod2")
        z = {"nz1": mids, "nz": LEVELS}.get(vertical)
        shape = (n_records, *([z.size] if vertical else []), lon.size)
        coords = {"time": time, **({vertical: z} if vertical else {})}
        a = np.full(shape, float(value))
        if vertical == "nz1":                      # nothing flows in the ground
            a[:, np.arange(mids.size)[:, None] >= node[None, :]] = 0.0
        xr.Dataset({name: (dims, a)}, coords=coords).to_netcdf(
            folder / "ocean" / f"{name}.fesom.2010.nc",
            encoding={"time": {"units": "seconds since 2010-01-01"}})

    field("unod", u, "nz1")
    field("vnod", 0.0, "nz1")
    field("w", 0.0, "nz")
    field("ssh", 0.0, None)
    for name, value in (extra or {}).items():
        field(name, value, "nz1")
    if az is not None:
        a = np.repeat(np.asarray(az, dtype=float)[:, :, None], lon.size, axis=2)
        xr.Dataset({"Av": (("time", "nz", "nod2"), a, {"units": "m2/s"})},
                   coords={"time": time, "nz": LEVELS}).to_netcdf(
            folder / "ocean" / "Av.fesom.2010.nc",
            encoding={"time": {"units": "seconds since 2010-01-01"}})
    return Shelf(mesh, folder / "ocean")


def config(shelf: Shelf, folder, seeds, *, three_d: bool = True, dt: float = 3600.0,
           n_steps: int = 6, top: Optional[Dict[str, Any]] = None, **sections) -> Path:
    """``run.yaml`` and ``seeds.dat`` in ``folder``; ``sections`` are merged into the
    sections of the same names, ``top`` into the top level."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "seeds.dat", np.atleast_2d(np.asarray(seeds, dtype=float)), fmt="%.10g")
    doc: Dict[str, Any] = {
        "mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "var_u": "unod",
                 "var_v": "vnod", **({"var_w": "w", "var_eta": "ssh"} if three_d else {})},
        "numerics": {"dt": dt, "integrator": "rk2", "uv_interp": "barycentric",
                     "temporal_interp": True,
                     **({"w_interp": "barycentric"} if three_d else {})},
        "mesh": {"type": "fesom2", "meshpath": str(shelf.mesh)},
        "data": {"ncinput": str(shelf.data), "inicloud": "seeds.dat", "output_path": "tracks.nc",
                 "time_averaging": "mean"},
        "time": {"start_time_idx": 0, "n_steps": n_steps},
    }
    for name, block in sections.items():
        doc[name] = {**doc.get(name, {}), **block} if isinstance(block, dict) else block
    doc.update(top or {})
    path = folder / "run.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


class Result(NamedTuple):
    code: int
    out: str
    err: str
    warned: list


def kelp(command: str, cfg: Path, *args: str) -> Result:
    """``kelp <command> <cfg>`` in this process: exit code, output and warnings."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as caught, \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        warnings.simplefilter("always")
        code = main([command, str(cfg), *args])
    return Result(code, out.getvalue(), err.getvalue(), [str(w.message) for w in caught])


def line(text: str, label: str) -> str:
    """The line of ``text`` that starts with ``label`` (blanks collapsed)."""
    found = [" ".join(ln.split()) for ln in text.splitlines() if ln.strip().startswith(label)]
    assert len(found) == 1, (label, found)
    return found[0]
