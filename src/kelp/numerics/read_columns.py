"""Blend in time only the columns a stage of a 3-D step reads.

A step between two records reads the field ``(1 - alpha) a + alpha b``, a later stage a blend of that blend with ``b``
(:class:`~kelp.core.io.LazyLerpField`).  Blended whole, such a field costs by the size of the mesh, also for a hundred
particles.  The steps with a compiled kernel of their own blend per value; the others
(``integrators._euler_step_unfused``, ``_rk2_step_unfused``, ``_rk4_step_unfused``) call one interpolator after the
other, and these take a whole array.

This module gives them an array of full size in which only the columns they can read are filled:

1. :func:`_columns` lists the columns of every particle: which ones depends on the scheme (the table there).
2. :func:`_fill` blends them, with the operations and the order of :func:`kelp.core.io._blend`: the same bits.
3. After the call :func:`_empty` sets them to NaN again.

Everything outside the listed columns is NaN, so a scheme that reads a column that is not listed gives NaN and not an
old value.  With many particles on a small mesh the whole field is blended as before (:func:`_dearer`).
"""
from __future__ import annotations

import contextlib
import threading

import numpy as np

try:
    import numba
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args, **kwargs):
        return range(*args)

from ..core.io import LazyLerpField, _probe_field
from ..core.mesh import _find_containing_element_local, build_elem_neighbors
from .vertical_sigma import _bary_locate

#: The whole field is blended when the marked columns would cost more than this times as much (:func:`_dearer`).
WHOLE_ABOVE = 1.0

# Which columns a scheme reads.  C: the element that holds the particle, given by the walk or searched as the kernels do.
_RING = 0           # u, v on elements, leastsq: the elements around the nearest node, and C
_EDGES = 1          # u, v on elements, edge_leastsq: C and its edge neighbours
_VERTEX_RINGS = 2   # u, v on elements, barycentric: the elements around the vertices of C
_VERTICES = 3       # u, v on nodes, barycentric: the vertices of C
_NEAREST = 4        # w, nearest: the nearest node
_RING_NODES = 5     # w, the other schemes: the nodes of the elements around the nearest node (they look no further)
_TRIANGLE = 6       # w on sigma layers, barycentric: the vertices of the element _bary_locate finds, also one that the
                    # nearest node is no corner of; without one the nearest node
_UV = {("leastsq", "element"): _RING, ("edge_leastsq", "element"): _EDGES,
       ("barycentric", "element"): _VERTEX_RINGS, ("barycentric", "node"): _VERTICES}

_store = threading.local()


def buffers() -> list:
    """The arrays kept by this thread: NaN everywhere."""
    return list(vars(_store).values())


def release() -> None:
    """Forget the arrays kept by this thread (at the end of a run)."""
    vars(_store).clear()


def _take(name, shape):
    """The array for the field ``name``, kept from call to call; nobody else gets it before :func:`_put_back`."""
    kept = vars(_store).pop(name, None)
    if kept is not None and kept.shape == shape:
        return kept
    del kept                                # let the old one go first
    return np.full(shape, np.nan)


def _put_back(name, array):
    vars(_store)[name] = array


def _compiled() -> bool:
    return HAS_NUMBA and not numba.config.DISABLE_JIT


@njit(cache=True)
def _add_vertices(e, elem_nodes, out, n):
    for j in range(elem_nodes.shape[1]):
        if elem_nodes[e, j] >= 0:
            out[n] = elem_nodes[e, j]
            n += 1
    return n


@njit(cache=True)
def _add_ring(node, node_to_elems, node_to_elems_count, out, n):
    for j in range(node_to_elems_count[node]):
        if node_to_elems[node, j] >= 0:
            out[n] = node_to_elems[node, j]
            n += 1
    return n


@njit(parallel=True, cache=True)
def _columns(kind, lons, lats, nn, who, elems, node_to_elems, node_to_elems_count, elem_nodes, nodes_lon, nodes_lat,
             neighbors, width):
    """``cols[i, :count[i]]``: the columns read for the particle ``who[i]``, with repeats."""
    cols = np.empty((who.size, width), dtype=np.int32)
    count = np.zeros(who.size, dtype=np.int64)
    for i in prange(who.size):
        p, out, n = who[i], cols[i], 0
        node = nn[p]
        if kind == _NEAREST:
            out[0] = node
            count[i] = 1
            continue
        if kind == _RING:
            n = _add_ring(node, node_to_elems, node_to_elems_count, out, n)
        elif kind == _RING_NODES:
            out[0] = node
            n = 1
            for j in range(node_to_elems_count[node]):
                if node_to_elems[node, j] >= 0:
                    n = _add_vertices(node_to_elems[node, j], elem_nodes, out, n)
            count[i] = n
            continue
        elif kind == _TRIANGLE:
            verts, _, n = _bary_locate(lons[p], lats[p], node, nodes_lon, nodes_lat, node_to_elems,
                                       node_to_elems_count, elem_nodes)
            for j in range(n):
                out[j] = verts[j]
            if n == 0:
                out[0] = node
                n = 1
            count[i] = n
            continue
        own = elems[p] if elems.size else -1
        if own < 0:
            own, _ = _find_containing_element_local(lons[p], lats[p], node, node_to_elems, node_to_elems_count,
                                                    elem_nodes, nodes_lon, nodes_lat)
        if own >= 0:
            if kind == _RING or kind == _EDGES:
                out[n] = own
                n += 1
            if kind == _EDGES:
                for j in range(neighbors.shape[1]):
                    if neighbors[own, j] >= 0:
                        out[n] = neighbors[own, j]
                        n += 1
            elif kind == _VERTEX_RINGS:
                for j in range(elem_nodes.shape[1]):
                    if elem_nodes[own, j] >= 0:
                        n = _add_ring(elem_nodes[own, j], node_to_elems, node_to_elems_count, out, n)
            elif kind == _VERTICES:
                n = _add_vertices(own, elem_nodes, out, n)
        count[i] = n
    return cols, count


@njit(parallel=True, cache=True)
def _fill(cols, count, first, n_rows, a, b, alpha, d, c, out):
    """Blend the rows ``first[i] .. first[i] + n_rows`` of the columns of every particle into ``out``: ``a`` with ``b``
    at ``alpha``, that with ``d`` at ``c`` (an empty ``d``: no second blend).  Two threads may write the same value."""
    va, vc, twice = 1.0 - alpha, 1.0 - c, d.shape[0] > 0
    for i in prange(count.size):
        for j in range(count[i]):
            col = cols[i, j]
            if out[first[i], col] == out[first[i], col]:
                continue                                       # filled for another particle
            for k in range(first[i], first[i] + n_rows):
                x = va * float(a[k, col]) + alpha * float(b[k, col])
                if twice:
                    x = vc * x + c * float(d[k, col])
                out[k, col] = x


@njit(parallel=True, cache=True)
def _empty(cols, count, first, n_rows, out):
    for i in prange(count.size):
        for j in range(count[i]):
            for k in range(first[i], first[i] + n_rows):
                out[k, cols[i, j]] = np.nan


def _records(vel, name):
    """``(a, b, alpha, d, c)`` of :func:`_fill` for the field ``name`` of ``vel``, or None where it is no blend of
    records or is blended already."""
    vel = vars(vel).get("_base", vel)                           # a field seen with another surface
    lazy = lambda x: isinstance(x, LazyLerpField) and name not in vars(x)
    if not lazy(vel) or lazy(vel.vel_b) or _probe_field(vel, name) is None:
        return None
    first = vel.vel_a
    if lazy(first):
        if lazy(first.vel_a) or lazy(first.vel_b):
            return None
        arrays = [getattr(first.vel_a, name), getattr(first.vel_b, name), getattr(vel.vel_b, name)]
        alpha, c = first.alpha, vel.alpha
    else:
        arrays = [getattr(first, name), getattr(vel.vel_b, name)]
        alpha, c = vel.alpha, 0.0
    if any(x.ndim != 2 or not x.flags.c_contiguous for x in arrays):
        return None
    for i, x in enumerate(arrays):
        arrays[i] = x.view()
        arrays[i].flags.writeable = False                       # one type for the compiler
    a, b, d = arrays if len(arrays) == 3 else (*arrays, arrays[0][:0])
    return a, b, alpha, d, c


def _dearer(kind, particles, rows, values) -> bool:
    """Whether the columns of ``particles`` particles, ``rows`` values each, cost more than a blend of ``values``.

    Costs in ns with 16 threads, measured on meshes of 49,000 to 786,000 nodes: 90 for a particle (its element is
    searched), 8 for a value blended at a random place and emptied again, 1.2 for a value of a whole blend.  Fewer
    threads slow all three alike.  Loops that are not compiled cost more than any whole blend."""
    if not _compiled():
        return True
    read = {_RING: 7, _EDGES: 4, _VERTEX_RINGS: 18, _VERTICES: 3, _NEAREST: 1, _RING_NODES: 22,
            _TRIANGLE: 3}[kind]    # typical
    return particles * (90.0 + 8.0 * read * rows) > WHOLE_ABOVE * 1.2 * values


@contextlib.contextmanager
def _filled(mesh, vel, names, kind, lons, lats, nn, mask, elems=None, layer=None):
    """The arrays ``names`` of ``vel`` with the columns that ``kind`` reads, or None: read the field itself.

    ``layer``: the row of each particle (or one for all); None fills whole columns."""
    parts = [_records(vel, name) for name in names]
    who = np.flatnonzero(mask)
    if kind is None or any(p is None for p in parts) or not who.size:
        yield None
        return
    ring, corners = mesh.node_to_elems.shape[1], mesh.elem_nodes.shape[1]
    width = {_RING: ring + 1, _EDGES: corners + 1, _VERTEX_RINGS: corners * ring, _VERTICES: corners, _NEAREST: 1,
             _RING_NODES: ring * corners + 1, _TRIANGLE: corners}[kind]
    total, n_cols = parts[0][0].shape
    n_rows = total if layer is None else 1
    if _dearer(kind, who.size, n_rows * len(names), total * n_cols * len(names)):
        yield None
        return
    first = np.zeros(who.size, dtype=np.int64)
    if layer is not None:
        first[:] = np.asarray(layer)[who] if np.ndim(layer) else layer
        if first.min() < 0 or first.max() >= total:
            yield None
            return
    neighbors = build_elem_neighbors(mesh) if kind == _EDGES else np.empty((0, 0), dtype=np.int32)
    cols, count = _columns(kind, lons, lats, np.asarray(nn, dtype=np.int64), who,
                           np.empty(0, dtype=np.int64) if elems is None else np.asarray(elems, dtype=np.int64),
                           mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes, mesh.nodes_lon,
                           mesh.nodes_lat, neighbors, width)
    out = [_take(name, (total, n_cols)) for name in names]
    try:
        for buf, part in zip(out, parts):
            _fill(cols, count, first, n_rows, *part, buf)
        yield out
    finally:
        for name, buf in zip(names, out):
            _empty(cols, count, first, n_rows, buf)
            _put_back(name, buf)


def columns_pay(mesh, vel, particles) -> bool:
    """Whether a stage on elements with the scheme ``leastsq`` should blend only the columns it reads."""
    part = _records(vel, "u")
    if part is None or not particles:
        return False
    n_rows = 1 if vel.uv_vertical == "layer" else part[0].shape[0]
    return not _dearer(_RING, particles, 2 * n_rows, 2 * part[0].size)


class _WithArrays:
    """A velocity field seen with other arrays ``u`` and ``v``."""

    def __init__(self, base, u, v):
        self._base, self.u, self.v = base, u, v

    def __getattr__(self, name):
        return getattr(self._base, name)


def reading_columns(interp_fn, uv_interp):
    """The u/v interpolator ``interp_fn`` (the scheme ``uv_interp``) for a 3-D field: it gets the columns it reads."""
    def interp(state, mesh, vel, nn_nodes, time_dir, layer, **kw):
        kind = _UV.get((uv_interp, vel.uv_layout))
        rows = layer if vel.uv_vertical == "layer" else None
        with _filled(mesh, vel, ("u", "v"), kind, state.lon, state.lat, nn_nodes, state.alive_mask, kw.get("elems"),
                     rows) as uv:
            field = vel if uv is None else _WithArrays(vel, *uv)
            return interp_fn(state, mesh, field, nn_nodes, time_dir, layer, **kw)
    return interp


@contextlib.contextmanager
def w_columns(mesh, vel, w_interp, lons, lats, nn, mask):
    """``w`` of ``vel`` for the scheme ``w_interp``, with the columns it reads."""
    kind = _NEAREST if w_interp == "nearest" else _RING_NODES
    if w_interp == "barycentric" and mesh.vertical_coord == "sigma":
        kind = _TRIANGLE
    with _filled(mesh, vel, ("w",), kind, lons, lats, nn, mask) as w:
        yield vel.w if w is None else w[0]
