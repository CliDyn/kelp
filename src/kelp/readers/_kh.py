"""The field of the horizontal diffusivity of a run (``numerics.diffusion.var_kh``): where its values
lie, what is refused before any output, and the largest value.

One value stands for a whole column, or one for each layer; a particle takes the value of the layer it
is in.  In the water every value must be a finite number of at least 0.
"""
from __future__ import annotations

import re
import warnings
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..core.config import kh_factor, kh_field, var_kh_refusal

_KEY = "numerics.diffusion.var_kh"
_PLACES = ("; needed is one value per node (a mesh of triangles or HEALPix) or per cell (a C-grid), for "
           "the whole column or for each layer: average a field that lies elsewhere there first")


def named_error(exc: Exception, name: Optional[str]) -> Exception:
    """The refusal ``exc`` of a reader under the key of the run where it is about the variable
    ``name``, else ``exc``."""
    if name is None or not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", str(exc)):
        return exc
    return ValueError(f"{_KEY}: {exc}{_PLACES}")


def kh_columns(mesh) -> Tuple[np.ndarray, np.ndarray]:
    """The first and the last wet layer (int64) of every node, or cell where the velocities lie on
    the cell sides; ``last < first``: no water.  Below the last wet layer of a node, down to the
    sea floor, its value holds.  On sigma layers every node has all of them: one that lies above the
    datum has water when the surface is higher."""
    if mesh.sides is not None:
        last = np.asarray(mesh.sides.cell_levels, dtype=np.int64) - 1
        return np.zeros(last.size, dtype=np.int64), last
    if mesh.vertical_coord == "sigma":
        n = mesh.n_nodes
        return np.zeros(n, dtype=np.int64), np.full(n, mesh.sigma.size - 2, dtype=np.int64)
    from ..numerics.sampling import _last_wet_layer
    last = np.where(np.asarray(mesh.depth) > 0.0, _last_wet_layer(mesh), -1)
    under_ice = (mesh.metadata or {}).get("node_first_layer")
    first = (np.zeros(last.size, dtype=np.int64) if under_ice is None
             else np.asarray(under_ice, dtype=np.int64))
    return first, last


def kh_layers(values: np.ndarray, name: str, mesh) -> np.ndarray:
    """``values`` of one record as ``(layers, columns)``, one layer for one value per column.

    Raises
    ------
    ValueError
        Values on the interfaces, or on other layers than those of the run.
    """
    values = np.atleast_2d(values)
    sides = mesh.sides
    n = (mesh.sigma.size - 1) if sides is None else sides.vertical.n_layers
    if values.shape[0] in (1, n):
        return values
    if values.shape[0] == n + 1:
        raise ValueError(f"{_KEY}: {name!r} has its values at the {n + 1} interfaces of the {n} "
                         f"layers{_PLACES}")
    raise ValueError(f"{_KEY}: {name!r} has {values.shape[0]} layers, the run {n}{_PLACES}")


def _place(mesh, column: int) -> str:
    """A node or cell of the mesh in words."""
    from ..core.rotation import euler_matrix, unrotate_lonlat
    if mesh.sides is None:
        kind, lon, lat = "node", mesh.nodes_lon[column], mesh.nodes_lat[column]
    else:
        kind, lon, lat = "cell", mesh.elem_center_lon[column], mesh.elem_center_lat[column]
    if getattr(mesh, "rotation_angles", None) is not None:
        lon, lat = unrotate_lonlat(lon, lat, euler_matrix(*mesh.rotation_angles))
    return f"{kind} {column} (lon {float(lon):.4f}, lat {float(lat):.4f})"


def kh_check(name: str, mesh, ds) -> Callable[[np.ndarray, int], float]:
    """``check(values, record)``: the largest diffusivity in the water of one record of ``name``.

    It raises ``ValueError`` on a missing, infinite or negative value in the water, with its place
    and its record.
    """
    from ..numerics.diffusion import scan_kh
    first, last = kh_columns(mesh)

    def check(values: np.ndarray, record: int) -> float:
        field = kh_layers(np.asarray(values, dtype=np.float64), name, mesh)
        most, k, i = scan_kh(field, first, last)
        if i < 0:
            return float(most)
        when = f"record {record}"
        if "time" in ds.coords:
            when += f" ({ds['time'].values[record]})"
        layer = "" if field.shape[0] == 1 else f", layer {k + 1} from the top"
        raise ValueError(
            f"{_KEY}: {name!r} is {field[k, i]:g} in the water at {_place(mesh, i)}{layer}, {when}; "
            "valid: a finite number of at least 0 (m2/s) in every wet layer, 0 where there is no mixing")
    return check


def first_records(config, ds) -> List[int]:
    """The records of the velocity that the first step of every realization reads: with
    interpolation in time both ends of its interval, without it the record and the next one; with
    ``temporal_reconstruction: pchip`` one more on each side."""
    from . import _cycle_period, _realization_starts, exact_cycle, run_clock_start
    n = int(ds.sizes["time"]) if "time" in ds.dims else 1
    num, t = config.numerics, config.time
    dt = 1.0 if num.dt is None else abs(float(num.dt))
    times, start_idx, sim_time_start, _ = run_clock_start(config, ds, dt=dt)
    cycle = t.on_exhausted == "cycle"
    cyc = exact_cycle(ds, times, n) if cycle else None
    onward = -1 if config.mode.time_dir < 0 else 1
    at = None if times is None else np.asarray(times[:n], dtype=np.float64)
    if cycle and at is not None:                # the first record of the next pass after the last
        period = _cycle_period(at, n, cyc)
        at = np.append(at, at[0] + period)
    out = []
    for index, clock in _realization_starts(
            start_idx, sim_time_start, num_runs=t.num_runs, run_interval=t.run_interval,
            file_times=times, n_time_total=n, on_exhausted=t.on_exhausted, dt=dt,
            cyc=cyc):
        ends = (index, index + onward)
        if clock is not None and num.temporal_interp and at is not None:
            if cycle:
                clock = at[0] + (clock - at[0]) % period
            near = int(np.argmin(np.abs(at - clock)))
            off = clock - at[near]
            ends = (near, near + onward) if abs(off) <= 1e-6 else (near, near + (1 if off > 0 else -1))
        if num.temporal_reconstruction == "pchip":
            ends = range(min(ends) - 1, max(ends) + 2)
        out += [i % n if cycle else max(0, min(i, n - 1)) for i in ends]
    return list(dict.fromkeys(out))


def check_kh_source(config, reader, mesh, ds) -> Optional[float]:
    """Refuse a field ``numerics.diffusion.var_kh`` that the run cannot use, from the records its
    first steps read; the largest horizontal diffusivity (m2/s) in the water of these records, with
    ``var_kh_factor`` in it.

    One check for ``run_tracking``, ``kelp info`` and ``FlowSampler``, beside
    :func:`kelp.readers.check_az_source`.  With one number for all water it is that number, None
    for another scheme than ``hastings1970``.

    Raises
    ------
    ValueError
        A reader without such a field; a variable that is not in the dataset, not on nodes or cells,
        or on the interfaces of the layers; a value in the water that is missing or negative.

    Warns
    -----
    RuntimeWarning
        ``mode.max_levels`` cuts the field above the sea floor.
    """
    diffusion = config.numerics.diffusion
    if not diffusion.enabled or diffusion.scheme != "hastings1970":
        return None
    name = kh_field(diffusion)
    if name is None:
        return float(diffusion.kh_zonal)
    refusal = var_kh_refusal(config.mesh.type, config.mesh.options)
    if refusal is not None:
        raise ValueError(refusal)
    if name not in ds:
        raise ValueError(f"{_KEY}: {name!r} is not in the files (variables: "
                         f"{', '.join(sorted(map(str, ds.data_vars)))})")
    check, most, layered = kh_check(name, mesh, ds), 0.0, False
    for record in first_records(config, ds):
        try:
            values = reader.read_scalar_fields(ds, record, mesh, [name], config.mode)[name]
        except (ValueError, NotImplementedError) as exc:
            raise named_error(exc, name) from exc
        most, layered = max(most, check(values, record)), layered or kh_layers(values, name, mesh).shape[0] > 1
    from . import _levels_end
    end = _levels_end(mesh)
    if end is not None and layered:
        warnings.warn(f"mode.max_levels: {config.mode.max_levels} with diffusion.var_kh: the field ends "
                      f"at {end}; below it a particle has the value of the last layer that is kept. Keep "
                      "the levels down to the depths the particles reach", RuntimeWarning, stacklevel=2)
    return most * kh_factor(diffusion)
