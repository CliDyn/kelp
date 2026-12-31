"""Auxiliary streams (:mod:`kelp.readers.streams`) of a model with fields on the nodes and the
elements of the run's own mesh.

The modules read a stream at the nodes.  A field on the elements (wind, speed of the ice) becomes one
on the nodes: the mean over the elements around a node, weighted by their area.  It is exact where the
field is constant; where it has a gradient the error is that gradient times the distance from the node
to the weighted middle of its elements.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import xarray as xr

from .streams import MeshGrid, combine_source_variables, role_names, stream_paths, stream_record

__all__ = ["NodeStreams", "element_areas", "elements_to_nodes"]


def element_areas(mesh) -> np.ndarray:
    """The areas ``(E,)`` of the triangles of ``mesh``, up to one factor for all."""
    tri = np.asarray(mesh.elem_nodes)
    lon, lat = np.asarray(mesh.nodes_lon)[tri], np.asarray(mesh.nodes_lat)[tri]
    x = ((lon - lon[:, :1] + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(lat.mean(axis=1)))[:, None]
    y = lat - lat[:, :1]
    return 0.5 * np.abs(x[:, 1] * y[:, 2] - x[:, 2] * y[:, 1])


def elements_to_nodes(a: np.ndarray, weights: np.ndarray, tri: np.ndarray, n_nodes: int) -> np.ndarray:
    """The mean of ``a`` ``(E,)`` over the elements around each node; 0 where their ``weights`` are."""
    at = tri.ravel()
    total = np.bincount(at, np.repeat(weights, tri.shape[1]), n_nodes)
    values = np.bincount(at, np.repeat(weights * a, tri.shape[1]), n_nodes)
    return np.divide(values, total, out=np.zeros(n_nodes), where=total > 0)


class NodeStreams:
    """``open_stream``, ``stream_grid`` and ``read_stream_record``: a mixin of the reader of the mesh.

    The class it is mixed into has ``read_scalar_fields`` (a field on the nodes, cut to the levels of
    the run) and

    - ``STREAM_PLACES``: ``{dimension: "node", "element", "layer" or "interface"}``;
    - ``_open_stream_files(paths) -> {path: xr.Dataset}``: the files, their times not decoded, each
      record once, their time dimension named ``time``;
    - ``_along_projection(ds) -> bool``: the speeds of the file lie along the axes of a projection;
    - ``_stream_turn(mesh) -> (4, E) array or None``: the numbers that turn such speeds at the
      elements to east and north, ``east = a[0] u + a[1] v``, ``north = a[2] u + a[3] v``;
    - ``STREAM_ICE``: variables beside the roles, opened where the files hold them, that say which
      elements have ice;
    - ``_elements_with_ice(conc, extra, u, v, mesh) -> bool (E,)``: the elements whose speed is one of
      ice, from the cover ``(N,)`` as a fraction and a mapping of the variables of ``STREAM_ICE``.
    """

    STREAM_PLACES: dict = {}
    STREAM_ICE: tuple = ()

    @staticmethod
    def _open_stream_files(paths) -> dict:
        raise NotImplementedError

    @staticmethod
    def _along_projection(ds) -> bool:
        return False

    @staticmethod
    def _stream_turn(mesh) -> Optional[np.ndarray]:
        return None

    @staticmethod
    def _elements_with_ice(conc, extra, u, v, mesh) -> np.ndarray:
        return np.ones(len(mesh.elem_nodes), dtype=bool)

    @classmethod
    def _check_place(cls, var, name: str, mesh, prefix: str, path) -> None:
        """Refuse a variable that lies on neither the nodes nor the elements of the mesh of the run."""
        places = tuple(cls.STREAM_PLACES.get(str(d)) for d in var.dims[1:])
        if var.dims[:1] != ("time",) or places not in (("node",), ("element",), ("layer", "node"),
                                                       ("interface", "node")):
            node, element, layer, interface = ({p: d for d, p in cls.STREAM_PLACES.items()}[p] for p in
                                               ("node", "element", "layer", "interface"))
            raise ValueError(f"{prefix}{name} ({path}) has the dimensions {var.dims}; valid: (time, {node}), "
                             f"(time, {element}), (time, {layer}, {node}) or (time, {interface}, {node})")
        want = {"node": mesh.n_nodes, "element": mesh.n_elements}[places[-1]]
        if var.shape[-1] != want:
            raise ValueError(f"{prefix}{name} ({path}) has {var.shape[-1]} {places[-1]}s, the run's mesh {want}")

    @classmethod
    def open_stream(cls, spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """The variables of ``spec``, combined over their files.

        Refused before a record is read: the mesh of another reader or of another size, a variable
        with other dimensions.
        """
        prefix = spec.prefix
        if mesh.name != spec.reader:
            raise ValueError(f"{prefix}reader {spec.reader} reads fields on the run's own mesh and needs "
                             f"mesh.type {spec.reader}, the run has {mesh.name}")
        names = {v.role: v.names for v in spec.variables}
        wanted = list(dict.fromkeys(n for members in names.values() for n in members))
        paths = stream_paths(spec)
        try:
            opened = cls._open_stream_files(paths)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{prefix}{exc}") from exc
        ice = "conc" in names and {"u", "v"} <= set(names)
        beside = [n for n in cls.STREAM_ICE if ice and n not in wanted
                  and any(n in ds.data_vars for ds in opened.values())]
        for path, ds in opened.items():
            for n in (n for n in wanted + beside if n in ds.data_vars):
                cls._check_place(ds[n].variable, n, mesh, prefix, path)
        pairs = list(zip(vector_roles[::2], vector_roles[1::2])) + ([("u", "v")] if ice else [])
        turned = tuple(pairs) if any(map(cls._along_projection, opened.values())) else ()
        out, _ = combine_source_variables(
            spec, wanted + beside, lambda p: opened[p][[n for n in wanted + beside if n in opened[p].data_vars]],
            files=list(opened))
        for n in (n for pair in turned for r in pair for n in names[r]):
            if cls.STREAM_PLACES[str(out[n].dims[-1])] != "element":
                raise ValueError(f"{prefix}{n} lies along the axes of the projection of the model, and at the "
                                 "nodes it cannot be turned to east and north; valid: speeds at the elements")
        if turned and cls._stream_turn(mesh) is None:
            raise ValueError(f"{prefix}the speeds lie along the axes of the projection of the model; to turn them "
                             "to east and north the mesh file must hold x and y of the nodes")
        out.attrs["turned"] = turned
        return out

    @classmethod
    def stream_grid(cls, ds, spec, mesh, mode_cfg) -> MeshGrid:
        """The nodes of the run's mesh, and on which levels each variable lies."""
        def layout(name):
            place = cls.STREAM_PLACES[str(ds[name].dims[1])]
            return place if place in ("layer", "interface") else "2d"
        layouts = {str(n): layout(n) for n in ds.data_vars}
        levels = {"layer": mesh.reader_data.n_layers, "interface": mesh.reader_data.n_layers + 1}
        for n, kind in layouts.items():
            if kind != "2d" and getattr(mode_cfg, "Fdrift3D", False) and ds[n].shape[1] != levels[kind]:
                raise ValueError(f"{spec.prefix}{n} has {ds[n].shape[1]} levels, the run's mesh {levels[kind]}")
        return MeshGrid(kind="nodes", layouts=layouts, n_nodes=int(mesh.n_nodes), mesh=mesh)

    @classmethod
    def read_stream_record(cls, ds, index, grid, names, level, mode_cfg, *, open_water_ok=(),
                           ice_guard=None) -> dict:
        """One record at the nodes, float64.

        ``(N,)``; a field with levels in a 3-D run ``(K-1, N)`` or ``(K, N)``, at ``level="top"`` its
        first level.  ``ice_guard`` ``(role of the cover, "u", "v", factor to a fraction, floor)``: the
        speeds are those of the ice, and only elements with ice enter their mean (a model holds 0 in
        the others).  ``open_water_ok`` changes nothing: a value that is missing stays so.
        """
        from .streams import surface_view
        mesh, tri = grid.mesh, np.asarray(grid.mesh.elem_nodes)
        members, index = role_names(names), int(index)
        mode = surface_view(mode_cfg) if level == "top" and mode_cfg is not None else mode_cfg

        def record(name):
            da = stream_record(ds, name, index)
            if da.ndim == 1:
                return np.asarray(da.values, dtype=np.float64)
            one = xr.Dataset({name: da.variable.set_dims(("time", *da.dims))})
            if not getattr(mode, "Fdrift3D", False) and not getattr(mode, "sigma_mean", False):
                one = one.isel({da.dims[0]: getattr(mode, "sigma_layer", None) or 0})
            return cls.read_scalar_fields(one, 0, mesh, [name], mode)[name]

        out = {key: sum(record(n) for n in own) for key, own in members.items()}
        on_elements = {key for key, own in members.items() if cls.STREAM_PLACES[str(ds[own[0]].dims[-1])] == "element"}
        if not on_elements:
            return out
        weights = element_areas(mesh)
        ice = None
        if ice_guard is not None:
            conc, u, v, scale, _ = ice_guard
            extra = {n: record(n) for n in cls.STREAM_ICE if n in ds}
            ice = cls._elements_with_ice(out[conc] * scale, extra, out[u], out[v], mesh)
        for u, v in (pair for pair in ds.attrs["turned"] if set(pair) <= on_elements):
            a = cls._stream_turn(mesh)
            out[u], out[v] = a[0] * out[u] + a[1] * out[v], a[2] * out[u] + a[3] * out[v]
        for key in on_elements:
            w = weights * ice if ice is not None and key in ice_guard[1:3] else weights
            out[key] = elements_to_nodes(out[key], w, tri, grid.n_nodes)
        return out
