"""Auxiliary streams from FESOM 1.4 files on the run's own mesh (``data.aux_streams``,
``reader: fesom14``; the protocol is in :mod:`kelp.readers.streams`).

The files are combined by :func:`kelp.readers.streams.combine_source_variables`, so a stream has
its own records and its clock is the one its keys name: the output schedule, which the reader of the
velocities uses, is not read.  A variable is ``(time, <horizontal>)`` with one value for each 2-D
node, level-wise ``(time, <depth>, <horizontal>)``, or a vector over the 3-D nodes ``(time,
nodes_3d)``; the last two lie on the levels (layout ``"interface"``).  The level-wise writer calls
the 2-D nodes ``nodes_3d`` too, so the size tells the two forms with two dimensions apart.

The mean output holds vectors to the east and north (the model turns them before it writes), and so
they are returned; the engine turns the pairs of a record into the tracking frame.  Files in the
model's rotated frame (restart files, the older branch) are refused.

What belongs to FESOM 1.4 (the kinds of files, the forms, the levels, the wet mask) is in
:func:`_check_file`, :func:`_layout` and :func:`_values`; the functions of the protocol below them
only open, combine and sum node fields and apply the rules of the ice.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict

import numpy as np
import xarray as xr

from ..fesom2 import _ice_speed, _zero_on_the_sea
from ..streams import (MeshGrid, combine_source_variables, role_names, source_vars, stream_record,
                       surface_view)
from ._layout import DEPTH_DIMS, HORIZONTAL_DIMS, TIME_DIM, is_data
from . import reader as _r

__all__ = ["open_stream", "stream_grid", "read_stream_record"]


# -- what belongs to FESOM 1.4 ------------------------------------------------------------------

@contextmanager
def _said_of(spec_name: str):
    """The refusals of the reader's checks, as those of a stream: its prefix, its path."""
    prefix, path = f"data.aux_streams.{spec_name}: ", f"data.aux_streams.{spec_name}.path"
    try:
        yield
    except ValueError as exc:
        text = str(exc).removeprefix("fesom14: ").replace("data.ncinput", path)
        raise ValueError(text if text.startswith(prefix) else prefix + text) from exc


def _facts(mesh) -> "_r._MeshFacts":
    if "fesom14_source" not in (getattr(mesh, "metadata", None) or {}):
        raise ValueError("a fesom14 stream is read on the mesh of a FESOM 1.4 run (mesh.type: "
                         "fesom14) only; its values are node fields of that mesh")
    return _r._mesh_facts(mesh)


def _layout(da: xr.DataArray, name: str, where: str, facts) -> str:
    """``"2d"``, ``"levelwise"`` or ``"nodes3d"``, from the dimensions and the size."""
    dims, n = tuple(da.dims), facts.lon.size
    if dims[:1] == (TIME_DIM,) and dims[-1] in HORIZONTAL_DIMS:
        size = da.sizes[dims[-1]]
        if len(dims) == 2 and size == n:
            return "2d"
        if dims == (TIME_DIM, "nodes_3d") and facts.idx is not None and size == facts.n3d:
            return "nodes3d"
        if len(dims) == 3 and dims[1] in DEPTH_DIMS and size == n:
            return "levelwise"
        if len(dims) == 2 or dims[1] in DEPTH_DIMS:
            three = (f" and {facts.n3d} 3-D nodes" if facts.idx is not None else
                     " (built from cell polygons, without the table of the 3-D nodes, which a "
                     "vector over them needs: the ASCII mesh has it)")
            raise ValueError(f"variable {name!r}{where} has {size} values along {dims[-1]!r}, but "
                             f"the mesh has {n} 2-D nodes{three}. {_r._SAME_RUN}")
    raise ValueError(
        f"variable {name!r}{where} has the dimensions {dims}; a stream variable is ('{TIME_DIM}', "
        f"<horizontal>), ('{TIME_DIM}', <depth>, <horizontal>) or ('{TIME_DIM}', 'nodes_3d'), with "
        f"<depth> one of {DEPTH_DIMS} and <horizontal> one of {HORIZONTAL_DIMS}")


def _check_file(raw: xr.Dataset, path: str, held, facts) -> None:
    """A file that holds variables of the stream is output KELP reads, of the run's mesh."""
    head = _r._Head(path=path, dims={str(n): tuple(raw[n].dims) for n in raw.variables},
                    schedule=raw.attrs.get("output_schedule"))
    if kind := _r._file_kind(head):
        raise _r._kind_error(head, kind, f", and the stream reads {held[0]!r} from it")
    fields = []
    for name in held:
        da = raw[name]
        layout = _layout(da, name, f" ({path})", facts)
        fields.append(_r._Field(name, layout, da.dims[-1], da.sizes[da.dims[-1]],
                                da.dims[1] if layout == "levelwise" else None, f" ({path})"))
    _r._check_level_axes(raw, fields, facts)
    _r._file_node_coords(raw, path)             # their form
    _r._check_mesh_coords(raw, fields, facts)   # their values


def _values(ds: xr.Dataset, name: str, index: int, grid: MeshGrid, mode) -> np.ndarray:
    """One record of a variable, float64: ``(N,)`` with NaN for a missing value, or on the levels
    as :meth:`Fesom14Reader.read_scalar_fields` gives them."""
    record = stream_record(ds, name, index)
    if grid.layouts[name] == "2d":
        a = np.array(record.values, dtype=np.float64)
        a[~is_data(a)] = np.nan
        return a
    label = source_vars(ds)[0].source_labels[index]
    one = xr.Dataset({name: record.expand_dims(TIME_DIM)}).assign_coords({TIME_DIM: [label]})
    return _r.Fesom14Reader.read_scalar_fields(one, 0, grid.mesh, [name], mode)[name]


# -- the protocol: node fields of any model ------------------------------------------------------

def open_stream(spec, mesh, mode_cfg) -> xr.Dataset:
    """:meth:`kelp.readers.fesom14.reader.Fesom14Reader.open_stream`."""
    with _said_of(spec.name):
        facts = _facts(mesh)                    # before any file is opened
        names = list(dict.fromkeys(n for v in spec.variables for n in v.names))

        def open_file(path: str) -> xr.Dataset:
            try:
                raw = xr.open_dataset(path, decode_times=False, decode_timedelta=False)
            except Exception as exc:            # the backend's own error, any type
                raise ValueError(f"cannot open {path}: {exc}") from exc
            held = [n for n in names if n in raw.data_vars]
            if held:
                _check_file(raw, path, held, facts)
            return raw.chunk({TIME_DIM: 1}) if TIME_DIM in raw.dims else raw

        ds, _ = combine_source_variables(spec, names, open_file)
        return ds


def stream_grid(ds: xr.Dataset, spec, mesh) -> MeshGrid:
    """:meth:`kelp.readers.fesom14.reader.Fesom14Reader.stream_grid`."""
    with _said_of(spec.name):
        facts = _facts(mesh)
        layouts = {str(n): "2d" if _layout(ds[n], str(n), "", facts) == "2d" else "interface"
                   for n in ds.data_vars}
    return MeshGrid(kind="nodes", layouts=layouts, n_nodes=int(mesh.n_nodes), mesh=mesh)


def read_stream_record(ds: xr.Dataset, index: int, grid: MeshGrid, names, level, mode_cfg, *,
                       open_water_ok=(), ice_guard=None) -> Dict[str, np.ndarray]:
    """:meth:`kelp.readers.fesom14.reader.Fesom14Reader.read_stream_record`."""
    if level not in (None, "top"):
        raise ValueError(f"level must be None or 'top', got {level!r}")
    mode = surface_view(mode_cfg) if level == "top" and mode_cfg is not None else mode_cfg
    out: Dict[str, np.ndarray] = {}
    with _said_of(ds.attrs.get("kelp_stream", "?")):
        for key, members in role_names(names).items():
            total = None
            for n in members:
                a = _values(ds, n, int(index), grid, mode)
                if key in open_water_ok and key not in ("u", "v", "thickness"):
                    a = _zero_on_the_sea(a, grid.mesh, everywhere=True)
                if total is not None and a.shape != total.shape:
                    raise ValueError(f"the variables summed for {key!r} have different shapes "
                                     f"({members[0]}: {total.shape}, {n}: {a.shape}); sum fields "
                                     "on one vertical axis")
                total = a if total is None else total + a
            out[key] = total
    if ice_guard is not None:
        conc, u, v, scale, _ = ice_guard
        out[u], out[v] = _ice_speed(out[u], out[v], out[conc], float(scale), grid.mesh)
    return out
