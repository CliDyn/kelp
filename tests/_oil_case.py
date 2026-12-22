"""Synthetic oil spills for configured runs: a small FESOM2 box, wind, waves, sea ice and seeds with
masses.

Everything is written into the folder a test gives (``tmp_path``); no model output is read.

- :func:`box`: 6 x 6 nodes every 0.3 degrees around (4.75, 4.75), in 3-D with layers of 10 m down to
  200 m; the current, and the temperature and salinity of the run's own output;
- a ``cf_latlon`` wind and waves (Hs, Tp and a surface Stokes drift) on a grid around the box;
- :func:`add_ice`: an ice stream on the nodes, concentration and velocity as fields;
- :func:`spill_config`: the YAML of a run with ``modules.oil``;
- :func:`transitions`, :func:`split`, :func:`kelp`: what the run tests share.

Every field argument is a number or a callable ``f(t, lon, lat)``, ``t`` in seconds since the epoch.
The temperature of the water at the surface is :func:`surface_temp`, the same everywhere.
"""
from __future__ import annotations

import contextlib
import io
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import yaml

from tests import _surface_drift_synth as sd

H, DT = 3600.0, 600.0
LON0, LAT0, STEP, NODES = 4.0, 4.0, 0.3, 6
LEVELS = tuple(float(z) for z in range(0, 201, 10))
#: the forcing grid, wider than the box
GRID = {"lon": np.arange(3.0, 6.51, 0.5), "lat": np.arange(3.0, 6.51, 0.5)}
SALT = 35.0
#: the wind (8 m/s), the waves and the surface Stokes drift of a case unless told otherwise
WIND, HS, TP, UST = (6.4, 4.8), 1.2, 5.0, (0.08, 0.06)
CURRENT = (0.04, -0.03)
ALIVE, BEACHED, OUTSIDE, NOT_RELEASED, SURFACED = 1, 2, 3, 4, 6


class Box(NamedTuple):
    """The files of a case; ``hours`` is the length of its records."""

    mesh: Path
    data: Path
    wind: Path
    waves: Path
    three_d: bool


def surface_temp(t):
    """The temperature of the uppermost layer (degC): it warms by 2 degrees in 48 hours."""
    return 10.0 + 2.0 * np.asarray(t, dtype=np.float64) / (48.0 * H)


def box(folder, *, hours: int, three_d: bool = True, current=CURRENT, wind=WIND, hs=HS, tp=TP,
        ust=UST, units: str = "degC", wind_every: float = 3.0, waves_every: float = 3.0) -> Box:
    """Write the box, its hourly ocean records over ``hours`` hours, and the wind and the waves
    every ``wind_every`` and ``waves_every`` hours; ``units`` ``degC`` or ``K``."""
    import xarray as xr
    folder = Path(folder)
    mesh = sd.fesom2_mesh(folder, lon0=LON0, lat0=LAT0, nx=NODES, ny=NODES, step=STEP,
                          z_levels=LEVELS if three_d else None)
    times = sd.hourly(int(hours) + 1)
    flow = sd.fesom2_flow(folder / "flow_uv.nc", mesh, times, *current, 0.0 if three_d else None)
    offset = {"degC": 0.0, "K": 273.15}[units]
    with xr.open_dataset(flow, decode_times=False) as ds:
        like = ds["unod" if three_d else "u"]
        at = surface_temp(times).reshape((-1,) + (1,) * (like.ndim - 1))
        if three_d:
            mids = 0.5 * (np.asarray(LEVELS[:-1]) + np.asarray(LEVELS[1:]))
            at = at - 0.03 * (mids - mids[0])[None, :, None]
        ds.load().assign(
            temp=(like.dims, np.broadcast_to(at + offset, like.shape).copy(), {"units": units}),
            salt=(like.dims, np.full(like.shape, SALT), {"units": "psu"})
        ).to_netcdf(folder / "flow.nc")

    def records(every):
        return np.arange(int(np.ceil(hours / every)) + 1) * every * H
    return Box(mesh, folder / "flow.nc",
               sd.wind_file(folder / "wind.nc", records(wind_every), *wind, **GRID),
               sd.wave_file(folder / "waves.nc", records(waves_every), *ust, hs, tp,
                            period_name="tp", **GRID), three_d)


def streams(files: Box, *names: str) -> Dict[str, dict]:
    """The ``data.aux_streams`` entries ``names`` (``atmos``, ``waves``) of a box."""
    known = {"atmos": sd.stream(files.wind, sd.WIND_ROLES),
             "waves": sd.stream(files.waves, {"hs": "hs", "tp": "tp"})}
    return {name: known[name] for name in names}


def add_ice(folder, files: Box, conc, u=0.0, v=0.0, *, hours: float, every: float = 1.0) -> dict:
    """Write ``<folder>/ice.nc`` on the nodes of the box, a record every ``every`` hours; the
    entry of the stream."""
    import xarray as xr
    lon, lat, _levels = sd.mesh_points(files.mesh)
    times = np.arange(int(np.ceil(hours / every)) + 1) * every * H
    data = {name: (("time", "nod2"), np.stack([sd._values(f, t, lon, lat) for t in times]))
            for name, f in (("uice", u), ("vice", v), ("a_ice", conc))}
    path = Path(folder) / "ice.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset(data, coords=sd._time(times)).to_netcdf(path)
    return {"reader": "fesom2", "path": str(path), "time_averaging": "instant",
            "variables": {"u": "uice", "v": "vice", "conc": "a_ice"}}


def spill_config(folder, files: Box, seeds, oil: Optional[Mapping[str, Any]], *, n_steps: int,
                 aux: Optional[Mapping[str, Any]] = None, change: Optional[Callable] = None,
                 others: Optional[Mapping[str, Any]] = None, integrator: str = "rk2",
                 output: str = "out.nc", **kw) -> Path:
    """The YAML of a run of the box in ``folder``: the section ``oil`` (None: no module), further
    modules ``others``, the streams ``aux``; ``change(doc)`` edits the document at the end."""
    modules = {**({} if oil is None else {"oil": dict(oil)}), **dict(others or {})}
    cfg = sd.config(folder, files.mesh, files.data, modules=modules or None, streams=aux, dt=DT,
                    n_steps=n_steps, seeds=seeds, three_d=files.three_d, integrator=integrator,
                    output=output, **kw)
    if change is not None:
        edit(cfg, change)
    return cfg


def edit(cfg: Path, change: Callable[[dict], None]) -> Path:
    """Rewrite the YAML ``cfg`` after ``change(doc)``."""
    doc = yaml.safe_load(Path(cfg).read_text())
    change(doc)
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))
    return Path(cfg)


# ---------------------------------------------------------------------------
# running and reading
# ---------------------------------------------------------------------------

def quietly(call: Callable[[], Any]) -> str:
    """What ``call`` prints, its warnings silenced."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call()
    return out.getvalue()


def kelp(command: str, cfg: Path, *args) -> Tuple[int, str]:
    """``(exit code, printed text)`` of ``kelp <command> <cfg> <args>``."""
    from kelp.cli.main import main
    codes: List[int] = []
    text = quietly(lambda: codes.append(main([command, str(cfg), *map(str, args)])))
    return codes[0], text


def tracked(cfg: Path) -> str:
    """Run ``cfg`` through ``run_tracking``; the run log."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    return quietly(lambda: run_tracking(load_config(str(cfg))))


def arrays(path) -> Dict[str, np.ndarray]:
    """The variables of a trajectory store (NetCDF or Zarr), as written."""
    from tests import _resume_helpers as rh
    return {name: value[1] for name, value in rh.read_store(path)[1].items()}


def transitions(status: np.ndarray, before: int, after: int) -> np.ndarray:
    """Per trajectory, how often a record ``before`` is followed by a record ``after``."""
    return ((status[:, :-1] == before) & (status[:, 1:] == after)).sum(axis=1)


def split(cfg: Path, folder: Path, n: int, change: Optional[Callable] = None) -> List[Path]:
    """The configurations of ``n`` particle shards of ``cfg`` (``utils/split_seeds.py``), each in a
    folder of its own with the output name of ``cfg``; ``change(k, doc)`` edits shard ``k``."""
    split_seeds = utils("split_seeds").split_seeds
    doc = yaml.safe_load(Path(cfg).read_text())
    files: List[Path] = []
    quietly(lambda: files.extend(split_seeds(doc["data"]["inicloud"], n, outdir=folder)))
    out = []
    for k, seeds in enumerate(files):
        part = yaml.safe_load(Path(cfg).read_text())
        here = Path(folder) / f"shard{k}"
        here.mkdir(parents=True)
        part["data"].update(inicloud=str(seeds),
                            output_path=str(here / Path(doc["data"]["output_path"]).name))
        if change is not None:
            change(k, part)
        (here / "config.yaml").write_text(yaml.safe_dump(part, sort_keys=False))
        out.append(here / "config.yaml")
    return out


def utils(name: str):
    """The module ``utils/<name>.py``."""
    import importlib
    folder = str(Path(__file__).resolve().parents[1] / "utils")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(name)


def spill_seeds(n: int, *, near_edge: int = 0, releases: Sequence[int] = (0,),
                masses: Optional[Sequence[float]] = None) -> List[Tuple[float, ...]]:
    """``n`` seed rows ``lon lat 0 release_s [mass]``: on a line in the south-west of the box, the
    last ``near_edge`` of them close to its eastern edge; released at the steps ``releases`` in
    turn."""
    rows = []
    for i in range(n):
        lon = 4.4 + 0.004 * i if i < n - near_edge else 5.17 + 0.01 * (i - n + near_edge)
        row = (lon, 4.4 + 0.003 * i, 0.0, DT * releases[i % len(releases)])
        rows.append(row if masses is None else row + (float(masses[i]),))
    return rows
