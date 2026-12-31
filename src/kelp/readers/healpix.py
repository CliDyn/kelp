"""HEALPix grid -> kelp unstructured Mesh (dual-mesh builder).

The HEALPix dual-mesh construction (docs/healpix.md §1): map the single
data location HEALPix provides (pixel centres) onto the node/element
structure the tracker uses:

- **nodes = wet pixel centres** (``healpy.pix2ang``) — u/v/eta/scalars are
  then node-based natively (``uv_layout="node"``, run with
  ``uv_interp: barycentric``);
- **elements = dual cells of the pixel-corner points**: every corner point
  of the HEALPix tessellation is shared by exactly 4 pixels (3 at the 8
  special vertices of the base tessellation); the polygon of the incident
  pixel CENTRES around one corner is one element (quad, or triangle at the
  special corners), kept only when ALL incident pixels are wet — a dry
  pixel drops the corner cell, which is exactly the coastline rule of
  ``readers/structured.py``.  Wet pixels referenced by no element (isolated
  cells) are dropped like structured.py orphans: they would be dead-end
  nodes producing false OUTSIDE verdicts.

Corner grouping is **integer-exact** — no float corner dedup, no
tangent-plane angle sort.  From ``healpy.get_all_neighbours(nside, p,
nest=True)`` (slot order SW, W, NW, N, NE, E, SE, S) the four corner cells
of the rhombic pixel ``p`` are::

    N corner: (p, NE, N, NW)      E corner: (p, SE, E, NE)
    S corner: (p, SW, S, SE)      W corner: (p, NW, W, SW)

each listed in cyclic order around the corner point.  The edge-sharing
neighbours of a HEALPix pixel are the diagonal slots SW/NW/NE/SE; the
compass slots W/N/E/S touch ``p`` only at a corner and are ``-1`` exactly
at the 8 valence-3 special vertices (healpy contract) — an absent diagonal
turns that corner cell into a triangle, a *dry* diagonal drops it.  Every
incident wet pixel generates the same cell; only the copy whose owner
(first member) is the smallest member id is kept — exact dedup, and the
final (owner, corner) sort makes the mesh independent of ``block_size``.
Seam- and pole-free by construction: healpy resolves all face-boundary
adjacency internally, so no per-face index bookkeeping exists here at all.

The builder is data-source-agnostic — plain Zarr, kerchunk reference
stores and NetCDF healpix products all reduce to ``nside + wet mask``.
The ``@register("healpix")`` reader below feeds it (whole stores and
regional extracts, 2-D and 3-D, em/m1 Kh on pixels, ``mesh.rotation``).

Known polar limitations of the GEOGRAPHIC frame (docs/healpix.md §3 —
solved by ``mesh.rotation``, shipped 2026-08-16, which moves both
pathologies onto the rotated poles / dry land; without rotation avoid
releasing or tracking within a few degrees of the poles, or crop them
out via wet_mask):

1. **Geometric containment cap**: the mesh covers the poles, but the
   lon/lat containment chart cannot accept points poleward of the first
   pixel ring (the polar cap quad's bbox tops out at its vertices'
   latitude ``arcsin(1 - 1/(3*nside^2))``) — a ~half-pixel cap: 84.15deg
   at nside 8, 89.91deg at nside 512.  Fail-safe: such points read as
   OUTSIDE, never as a wrong position.
2. **Cold-anchor search degradation**: the grid hash bins by raw lon/lat
   degrees, so near the poles (ring longitude gaps of 90deg/ring) a
   from-scratch nearest-node query can anchor far from the true nearest
   — measured at nside 512: false-OUTSIDE verdicts for ~6% of random
   points at |lat| 85deg, growing toward the cap.  Empty-window misses
   (formerly ``-1`` anchors) fall back to the exact KD-tree inside
   ``find_nearest_nodes``.  Affects SEEDING and global re-searches only:
   per-step tracking updates anchors topologically (warm anchors), so
   advected particles are unaffected until the geometric cap itself.
"""
from __future__ import annotations

import copy
import functools
import json
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from numba import get_num_threads, njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args, **kwargs):
        return range(*args)

    def get_num_threads() -> int:
        return 1

_BLOSC_LOCK = threading.Lock()

from ..core.config import az_kick_runs, kh_factor
from ..core.geometry import DEG2RAD, wrap_lon
from ..core.mesh import (Mesh, build_node_to_elems, build_search,
                         find_nonconvex_quads, validate_quad_convexity)
from . import SCALARS_HINT, register, _detect_engine, resolve_w_sign, check_fesom_frame, set_meshpath
from ._w_source import ZERO_HINT, no_water_w

if TYPE_CHECKING:
    from .streams import HealpixGrid, MeshGrid


def _require_healpy():
    """Import healpy lazily so kelp stays importable without it."""
    try:
        import healpy
    except ImportError as exc:  # pragma: no cover - env-dependent message
        raise ImportError(
            "healpy is required for HEALPix mesh support; install it into "
            "the run environment (e.g. `conda install -c conda-forge "
            "healpy`)"
        ) from exc
    return healpy


def build_healpix_dual_mesh(nside: int, *,
                            order: str = "nest",
                            wet_mask: Optional[np.ndarray] = None,
                            depth: Optional[np.ndarray] = None,
                            z_levels: Optional[np.ndarray] = None,
                            name: str = "healpix",
                            r_earth: Optional[float] = None,
                            block_size: int = 1 << 20) -> Mesh:
    """Build the dual :class:`Mesh` (centres = nodes) for a HEALPix grid.

    Parameters
    ----------
    nside : int
        HEALPix resolution parameter (power of 2); ``npix = 12 * nside**2``.
    order : str
        Index ordering of the INPUT arrays (``wet_mask``/``depth``):
        ``"nest"`` or ``"ring"``.  Internally everything is NEST; ring
        inputs are reordered on entry and all pixel ids stashed on the
        mesh are NEST ids.
    wet_mask : array_like (npix,) of bool or None
        True = ocean pixel, False = land (dropped).  None = all wet
        (water world — the synthetic-test configuration).
    depth : array_like (npix,) or None
        Bottom depth per pixel (m, sign-agnostic -> abs); 0 when None.
    z_levels : array_like or None
        Vertical interface depths (m) for 3D; empty (2D) when None.
    name : str
    r_earth : float or None
        Earth radius (m) for mesh-derived areas; ``Mesh`` default
        (``R_EARTH_STANDARD``) when None.  Enters only the spherical-
        excess element areas, which downstream are consumed as ratios.
    block_size : int
        Pixels per neighbour-query block — bounds the memory of the
        neighbour/candidate pass only (multi-GB at zoom 10+ otherwise).
        The element-centre and convexity passes are NOT chunked and
        dominate peak memory at high zoom (measured: nside 512 = 3.6 GB,
        nside 1024 = 12.8 GB peak); zoom >= 11 needs a regional wet_mask.
        The result is byte-identical for any value.

    Returns
    -------
    Mesh
        Mixed tri/quad mesh (``elem_nodes`` shape ``(E, 4)``, triangles
        padded with ``-1``); carries ``_healpix_nside`` and
        ``_healpix_node_pix`` (``(N,)`` int64 NEST pixel id per node) for
        the reader-side data compaction, plus ``metadata`` counts.
        Search structures are built; areas/adjacency stay lazy.
    """
    hp = _require_healpy()
    nside = int(nside)
    if not hp.isnsideok(nside, nest=True):
        raise ValueError(
            f"invalid HEALPix nside {nside}: must be a positive power of 2")
    npix = int(hp.nside2npix(nside))
    if npix > np.iinfo(np.int32).max:
        # Mesh connectivity (elem_nodes, node_to_elems, element ids) is
        # int32 across the whole machinery — refuse to build a mesh whose
        # node/element counts could overflow it (nside >= 16384).
        raise ValueError(
            f"nside {nside} gives npix={npix:,}, exceeding the int32 "
            "connectivity contract of the Mesh machinery")

    if order not in ("nest", "ring"):
        raise ValueError(f"order must be 'nest' or 'ring', got {order!r}")

    if wet_mask is None:
        wet = np.ones(npix, dtype=bool)
    else:
        wet = np.asarray(wet_mask, dtype=bool)
        if wet.shape != (npix,):
            raise ValueError(
                f"wet_mask shape {wet.shape} != ({npix},) for nside {nside}")
    dep = None
    if depth is not None:
        dep = np.abs(np.asarray(depth, dtype=np.float64))
        if dep.shape != (npix,):
            raise ValueError(
                f"depth shape {dep.shape} != ({npix},) for nside {nside}")
    if order == "ring":
        # value_nest[p] = value_ring[ring_index_of(p)]
        ring_of_nest = hp.nest2ring(nside, np.arange(npix, dtype=np.int64))
        wet = wet[ring_of_nest]
        if dep is not None:
            dep = dep[ring_of_nest]

    wet_pix = np.flatnonzero(wet).astype(np.int64)
    if wet_pix.size == 0:
        raise ValueError("HEALPix wet mask has no ocean pixels")

    # Sentinel slot: fancy-indexing wet_ext with a healpy -1 ("no such
    # neighbour") lands on the appended False — absent reads as dry.
    wet_ext = np.concatenate([wet, np.zeros(1, dtype=bool)])

    kept_rows = []
    kept_keys = []
    bs = max(int(block_size), 1)
    for start in range(0, wet_pix.size, bs):
        blk = wet_pix[start:start + bs]
        nb = hp.get_all_neighbours(nside, blk, nest=True).astype(np.int64)
        n_sw, n_w, n_nw, n_n, n_ne, n_e, n_se, n_s = nb
        # Four corner cells per pixel, members in cyclic order around the
        # corner point: (owner, edge-neighbour, diagonal, edge-neighbour).
        cand = np.concatenate([
            np.stack([blk, n_ne, n_n, n_nw], axis=1),   # k=0: north corner
            np.stack([blk, n_se, n_e, n_ne], axis=1),   # k=1: east corner
            np.stack([blk, n_sw, n_s, n_se], axis=1),   # k=2: south corner
            np.stack([blk, n_nw, n_w, n_sw], axis=1),   # k=3: west corner
        ], axis=0)
        k = np.repeat(np.arange(4, dtype=np.int64), blk.size)
        edge1, diag, edge2 = cand[:, 1], cand[:, 2], cand[:, 3]
        # All incident pixels wet; an ABSENT diagonal (valence-3 corner)
        # is fine (triangle), a DRY one drops the cell.
        keep = wet_ext[edge1] & wet_ext[edge2] & (wet_ext[diag] | (diag < 0))
        # Exact dedup: every incident wet pixel generates this cell once;
        # keep only the copy owned by the smallest member id.
        members = np.where(cand >= 0, cand, np.iinfo(np.int64).max)
        keep &= cand[:, 0] == members.min(axis=1)
        kept_rows.append(cand[keep])
        kept_keys.append((cand[keep, 0] << 2) | k[keep])

    rows = np.concatenate(kept_rows, axis=0)
    if rows.shape[0] == 0:
        raise ValueError(
            "HEALPix dual mesh has no elements — every wet pixel is "
            "isolated (no corner has all incident pixels wet)")
    # Canonical element order (owner pixel, corner index): the mesh is
    # byte-identical for any block_size.
    keys = np.concatenate(kept_keys)
    rows = rows[np.argsort(keys, kind="stable")]

    # Valence-3 corner: absent diagonal -> triangle (drop the -1 slot,
    # cyclic order preserved), stored FESOM-C style as [a, b, c, -1].
    tri = rows[:, 2] < 0
    rows[tri, 2] = rows[tri, 3]
    rows[tri, 3] = -1
    n_triangles = int(tri.sum())

    # Paranoia guards, O(E): a healpy adjacency inconsistency would
    # otherwise build a silently-broken mesh (the invariant tests catch
    # this too, but only for the meshes they run on).
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        dup = (rows[:, i] == rows[:, j]) & (rows[:, i] >= 0)
        if dup.any():
            raise ValueError(
                f"degenerate HEALPix corner cell at nside {nside}: pixel "
                f"repeated within element (first: members "
                f"{rows[np.flatnonzero(dup)[0]].tolist()})")
    srt = np.sort(np.where(rows >= 0, rows, np.iinfo(np.int64).max), axis=1)
    ss = srt[np.lexsort(srt.T)]
    if ss.shape[0] > 1 and bool(np.all(ss[1:] == ss[:-1], axis=1).any()):
        raise ValueError(
            f"duplicate HEALPix dual cell at nside {nside}: two corners "
            "produced the same member set")
    if wet_mask is None and rows.shape[0] != npix + 2:
        # Euler's formula fixes the all-wet element count exactly (the 8
        # valence-3 corners force E = npix + 2); a shortfall means a corner
        # cell was silently dropped (healpy adjacency inconsistency) —
        # extends the invariant the tests pin at small nside to every
        # all-wet build.
        raise ValueError(
            f"all-wet HEALPix dual mesh at nside {nside} has "
            f"{rows.shape[0]} elements, expected npix + 2 = {npix + 2}")

    # --- nodes = wet pixels referenced by >= 1 element (orphans dropped) --
    node_pix = np.unique(rows[rows >= 0])            # sorted NEST ids, int64
    n_nodes = int(node_pix.size)
    remap = np.full(npix, -1, dtype=np.int32)
    remap[node_pix] = np.arange(n_nodes, dtype=np.int32)
    elem_nodes = np.where(rows >= 0,
                          remap[np.clip(rows, 0, npix - 1)],
                          np.int32(-1)).astype(np.int32)

    lon_pix, lat_pix = hp.pix2ang(nside, node_pix, nest=True, lonlat=True)
    nodes_lon = np.ascontiguousarray(
        wrap_lon(np.asarray(lon_pix, dtype=np.float64)))
    nodes_lat = np.ascontiguousarray(np.asarray(lat_pix, dtype=np.float64))
    node_depth = (np.ascontiguousarray(dep[node_pix]) if dep is not None
                  else np.zeros(n_nodes, dtype=np.float64))

    # Element centres: normalized mean of the member unit vectors —
    # dateline- and pole-safe (the polar cap cell gets the pole itself).
    lon_r = nodes_lon * DEG2RAD
    lat_r = nodes_lat * DEG2RAD
    cos_lat = np.cos(lat_r)
    node_xyz = np.stack((cos_lat * np.cos(lon_r),
                         cos_lat * np.sin(lon_r),
                         np.sin(lat_r)), axis=1)      # (N, 3)
    valid = elem_nodes >= 0
    V = node_xyz[np.where(valid, elem_nodes, 0)] * valid[:, :, None]
    C = V.sum(axis=1)
    nrm = np.linalg.norm(C, axis=1, keepdims=True)
    if not np.all(nrm > 1e-9):
        # unreachable for compact HEALPix corner cells (members span at
        # most a couple of pixel radii) — guards the normalization against
        # ever emitting NaN centres silently
        raise ValueError("degenerate HEALPix element centre (zero mean "
                         "vector) — corner cell members are not compact")
    C /= nrm
    elem_center_lon = np.ascontiguousarray(
        wrap_lon(np.degrees(np.arctan2(C[:, 1], C[:, 0]))))
    elem_center_lat = np.ascontiguousarray(
        np.degrees(np.arcsin(np.clip(C[:, 2], -1.0, 1.0))))

    # Load-time mesh contract (guard-free Wachspress weights downstream):
    # near-corner distorted quads must stay convex — fail loud otherwise
    # (escape hatch, if a real product ever trips this: split into tris).
    validate_quad_convexity(elem_nodes, nodes_lon, nodes_lat,
                            source=f"healpix dual mesh '{name}' "
                                   f"(nside={nside})")

    n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
    sigma = (np.abs(np.asarray(z_levels, dtype=np.float64))
             if z_levels is not None else np.array([], dtype=np.float64))
    kw = {} if r_earth is None else {"r_earth": r_earth}
    mesh = Mesh(
        name=name, nodes_lon=nodes_lon, nodes_lat=nodes_lat,
        depth=node_depth, elem_nodes=elem_nodes,
        elem_center_lon=elem_center_lon, elem_center_lat=elem_center_lat,
        node_to_elems=n2e, node_to_elems_count=n2e_count,
        sigma=sigma, vertical_coord="zlevel",
        metadata={"n_triangles": n_triangles,
                  "n_quads": int(rows.shape[0]) - n_triangles,
                  "healpix_nside": nside,
                  "healpix_npix": npix,
                  "healpix_order": "nest",
                  # a pixel ends at the depth of its node (kelp.numerics.bed)
                  "node_is_cell": True,
                  # read_scalar_fields fills every 3-D scalar downward
                  "scalars_filled_down": True},
        **kw)
    # Stash the pixel mapping for the reader-side data compaction
    # (node i carries pixel _healpix_node_pix[i], NEST at _healpix_nside).
    mesh._healpix_nside = nside
    mesh._healpix_node_pix = node_pix
    build_search(mesh)
    return mesh


#: |lat| above which a corner node makes its quad chart-degenerate in the
#: geographic frame (the pole point has no single longitude; the 8
#: pole-touching pixels can only be tracked under ``mesh.rotation``).
_POLE_CORNER_LAT = 89.9


def build_healpix_pixel_mesh(nside: int, *,
                             order: str = "nest",
                             wet_mask: Optional[np.ndarray] = None,
                             depth: Optional[np.ndarray] = None,
                             z_levels: Optional[np.ndarray] = None,
                             name: str = "healpix_pixel",
                             r_earth: Optional[float] = None) -> Mesh:
    """Build the pixels-as-elements :class:`Mesh` (docs/healpix.md §1b).

    Nodes = deduplicated pixel CORNERS, elements = the wet pixels
    themselves (always 4-vertex quads), element centres = the exact pixel
    centres — so pixel-centre data (u/v) rides the ELEMENT layout and the
    fused least-squares kernels apply (``uv_interp: leastsq`` /
    ``edge_leastsq``).  Corner identity is integer-exact: a corner is the
    sorted set of its (up to 4) incident pixel ids from
    ``healpy.get_all_neighbours`` — no floating-point deduplication.
    Unlike the dual mesh, COASTAL corners survive (a corner adjacent to
    land is still a geometric vertex of its wet pixel).

    Same input conventions as :func:`build_healpix_dual_mesh`
    (``order``/``wet_mask``/``depth``/``z_levels``/``r_earth``).  In the
    geographic frame the 8 pole-touching pixels are chart-degenerate (the
    pole corner has no single longitude): they are kept, listed in
    ``mesh.metadata['healpix_polar_degenerate']`` and warned about once —
    use ``mesh.rotation`` to track near the poles (the convexity check
    projects through 3-D unit vectors and is rotation-invariant, so no
    re-validation is needed after rotation).
    """
    hp = _require_healpy()
    nside = int(nside)                    # numpy ints overflow the guard
    if not hp.isnsideok(nside, nest=True):
        raise ValueError(f"invalid HEALPix nside {nside} (power of 2 > 0)")
    npix = 12 * nside * nside
    if npix + 8 > np.iinfo(np.int32).max:
        raise ValueError(
            f"nside {nside} gives npix={npix:,}, exceeding the int32 "
            "connectivity contract of the Mesh machinery")
    if order not in ("nest", "ring"):
        raise ValueError(f"order must be 'nest' or 'ring', got {order!r}")

    if wet_mask is None:
        wet = np.ones(npix, dtype=bool)
    else:
        wet = np.asarray(wet_mask, dtype=bool)
        if wet.shape != (npix,):
            raise ValueError(
                f"wet_mask shape {wet.shape} != ({npix},) for nside {nside}")
    dep = None
    if depth is not None:
        dep = np.abs(np.asarray(depth, dtype=np.float64))
        if dep.shape != (npix,):
            raise ValueError(
                f"depth shape {dep.shape} != ({npix},) for nside {nside}")
    if order == "ring":
        ring_of_nest = hp.nest2ring(nside, np.arange(npix, dtype=np.int64))
        wet = wet[ring_of_nest]
        if dep is not None:
            dep = dep[ring_of_nest]

    wet_pix = np.flatnonzero(wet).astype(np.int64)
    if wet_pix.size == 0:
        raise ValueError("HEALPix wet mask has no ocean pixels")
    n_wet = int(wet_pix.size)

    # --- corner member sets, cyclic per pixel: N, E, S, W ----------------
    nb = hp.get_all_neighbours(nside, wet_pix, nest=True).astype(np.int64)
    n_sw, n_w, n_nw, n_n, n_ne, n_e, n_se, n_s = nb
    cand = np.concatenate([
        np.stack([wet_pix, n_ne, n_n, n_nw], axis=1),   # k=0: north
        np.stack([wet_pix, n_se, n_e, n_ne], axis=1),   # k=1: east
        np.stack([wet_pix, n_sw, n_s, n_se], axis=1),   # k=2: south
        np.stack([wet_pix, n_nw, n_w, n_sw], axis=1),   # k=3: west
    ], axis=0)                                          # (4*n_wet, 4)

    # Integer-exact identity: sorted member multiset (valence-3 corners
    # carry one -1, identically from every incident pixel).
    key = np.sort(cand, axis=1)
    uniq, first_idx, inverse = np.unique(
        key, axis=0, return_index=True, return_inverse=True)
    n_nodes = int(uniq.shape[0])
    if n_nodes + 8 > np.iinfo(np.int32).max:
        raise ValueError("HEALPix pixel mesh node count exceeds int32")
    elem_nodes = np.ascontiguousarray(
        inverse.reshape(4, n_wet).T.astype(np.int32))   # cyclic N,E,S,W

    # --- corner coordinates from healpy.boundaries -----------------------
    # boundaries() returns 4 corner vectors per pixel in a fixed intrinsic
    # order; the slot->column permutation is derived EMPIRICALLY from the
    # member-set geometry and asserted identical across a sample (a healpy
    # convention change would fail loudly here, never mis-place corners).
    bnd = np.asarray(hp.boundaries(nside, wet_pix, step=1, nest=True))
    if bnd.ndim == 2:                                    # single-pixel form
        bnd = bnd[None, :, :]
    # approximate corner direction per (row, slot) = mean of member centres.
    # Sample SPREAD over the wet set plus representatives of every base
    # face present — the first-64 window covers a single face at
    # nside >= 8 and could hide a per-face convention (2026-08 review).
    smp = np.unique(np.linspace(0, n_wet - 1, num=min(64, n_wet),
                                dtype=np.int64))
    face = wet_pix // (nside * nside)
    for f in np.unique(face):
        smp = np.union1d(smp, np.flatnonzero(face == f)[:3])
    perm = None
    for i in smp:
        row_perm = np.empty(4, dtype=np.int64)
        for k in range(4):
            mem = cand[k * n_wet + i]
            mem = mem[mem >= 0]
            vx, vy, vz = hp.pix2vec(nside, mem, nest=True)
            d = np.array([np.sum(vx), np.sum(vy), np.sum(vz)])
            d /= np.linalg.norm(d)
            row_perm[k] = int(np.argmax(d @ bnd[i]))
        if sorted(row_perm.tolist()) != [0, 1, 2, 3]:
            raise ValueError(
                "healpy.boundaries corner matching is not a bijection "
                f"for pixel {int(wet_pix[i])} — unexpected convention")
        if perm is None:
            perm = row_perm
        elif not np.array_equal(perm, row_perm):
            raise ValueError(
                "healpy.boundaries corner order is not uniform across "
                "pixels — convention changed, refusing to build")
    rep_row = first_idx % n_wet
    rep_slot = first_idx // n_wet
    node_xyz = bnd[rep_row, :, perm[rep_slot]]           # (n_nodes, 3)
    nodes_lon = np.ascontiguousarray(wrap_lon(
        np.degrees(np.arctan2(node_xyz[:, 1], node_xyz[:, 0]))))
    nodes_lat = np.ascontiguousarray(np.degrees(np.arcsin(
        np.clip(node_xyz[:, 2] / np.linalg.norm(node_xyz, axis=1),
                -1.0, 1.0))))

    # cross-owner consistency: a sampled corner's vector must also appear
    # among ANOTHER incident wet pixel's boundary corners (healpy corners
    # are shared points; a mismatch means mis-matched slots).
    wet_row_of_pix = np.full(npix, -1, dtype=np.int64)
    wet_row_of_pix[wet_pix] = np.arange(n_wet)
    rng_idx = np.linspace(0, n_nodes - 1, num=min(200, n_nodes),
                          dtype=np.int64)
    for c in rng_idx:
        members = uniq[c]
        others = members[(members >= 0)
                         & (members != wet_pix[rep_row[c]])]
        others = others[wet[others]] if others.size else others
        if others.size == 0:
            continue
        j = wet_row_of_pix[others[0]]
        chord = np.linalg.norm(bnd[j].T - node_xyz[c], axis=1).min()
        if chord > 1e-9:
            raise ValueError(
                f"HEALPix pixel-mesh corner {int(c)} disagrees between "
                f"incident pixels (chord {chord:.2e}) — boundary corner "
                "matching is broken")

    # --- per-node depth: mean over incident WET pixels --------------------
    if dep is not None:
        node_depth = np.zeros(n_nodes, dtype=np.float64)
        cnt = np.zeros(n_nodes, dtype=np.int64)
        flat = elem_nodes.ravel()
        np.add.at(node_depth, flat, np.repeat(dep[wet_pix], 4))
        np.add.at(cnt, flat, 1)
        node_depth /= np.maximum(cnt, 1)
    else:
        node_depth = np.zeros(n_nodes, dtype=np.float64)

    # --- element centres = exact pixel centres (the data points) ----------
    lon_c, lat_c = hp.pix2ang(nside, wet_pix, nest=True, lonlat=True)
    elem_center_lon = np.ascontiguousarray(
        wrap_lon(np.asarray(lon_c, dtype=np.float64)))
    elem_center_lat = np.ascontiguousarray(
        np.asarray(lat_c, dtype=np.float64))

    # --- chart-degeneracy policy at the poles -----------------------------
    polar_node = np.abs(nodes_lat) > _POLE_CORNER_LAT
    elem_polar = polar_node[elem_nodes].any(axis=1)
    bad = find_nonconvex_quads(elem_nodes, nodes_lon, nodes_lat)
    bad_nonpolar = bad[~elem_polar[bad]] if bad.size else bad
    if bad_nonpolar.size:
        head = ", ".join(str(int(b)) for b in bad_nonpolar[:10])
        raise ValueError(
            f"healpix pixel mesh '{name}' (nside={nside}): "
            f"{bad_nonpolar.size} non-convex quad(s) away from the poles "
            f"(first: {head}) — mesh contract violated")
    if elem_polar.any():
        warnings.warn(
            f"healpix pixel mesh '{name}': {int(elem_polar.sum())} "
            "pole-touching pixel(s) are chart-degenerate in the "
            "geographic frame (the pole corner has no single longitude); "
            "containment and weights are unreliable there — use "
            "mesh.rotation to track near the poles.",
            RuntimeWarning, stacklevel=2)

    n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
    # Thin-corner diagnostic (2026-08 review): a corner with < 3 incident
    # wet pixels (isolated cells, 1-2-pixel-wide channels) gives the
    # default 'leastsq' interpolation a SINGULAR plane-fit stencil; the
    # velocity there is that of the containing pixel, constant in the
    # pixel.  'edge_leastsq' stays well-posed there (mirror ghosts).
    n_thin = int((n2e_count < 3).sum())
    if n_thin:
        warnings.warn(
            f"healpix pixel mesh '{name}': {n_thin} corner node(s) have "
            "< 3 incident wet pixels (isolated cells / narrow channels) — "
            "uv_interp 'leastsq' cannot fit a plane at those corners and "
            "takes the velocity of the containing pixel there; "
            "'edge_leastsq' turns the flow along the coast and suits "
            "coastal-heavy domains.",
            RuntimeWarning, stacklevel=2)
    sigma = (np.abs(np.asarray(z_levels, dtype=np.float64))
             if z_levels is not None else np.array([], dtype=np.float64))
    kw = {} if r_earth is None else {"r_earth": r_earth}
    mesh = Mesh(
        name=name, nodes_lon=nodes_lon, nodes_lat=nodes_lat,
        depth=node_depth, elem_nodes=elem_nodes,
        elem_center_lon=elem_center_lon, elem_center_lat=elem_center_lat,
        node_to_elems=n2e, node_to_elems_count=n2e_count,
        sigma=sigma, vertical_coord="zlevel",
        metadata={"n_triangles": 0,
                  "n_quads": n_wet,
                  "healpix_nside": nside,
                  "healpix_npix": npix,
                  "healpix_order": "nest",
                  "scalars_filled_down": True,
                  "healpix_geometry": "pixel",
                  "healpix_elem_pix": wet_pix,
                  "healpix_thin_corners": n_thin,
                  "healpix_polar_degenerate":
                      np.flatnonzero(elem_polar).astype(np.int64)},
        **kw)
    mesh._healpix_nside = nside
    mesh._healpix_elem_pix = wet_pix
    build_search(mesh)
    return mesh


# ---------------------------------------------------------------------------
# Native HEALPix reader: the mesh and the fields read directly from the whole store
# ---------------------------------------------------------------------------
#
# Three store carriers (docs/healpix.md §2): plain Zarr, NetCDF, and
# kerchunk *reference* stores (``*.parq`` / ``*.parquet`` / ``*.json``) whose
# chunks may be GRIB messages (ng5-production) — opened via plain
# xarray + fsspec (+ a lazy ``import gribscan`` to register the
# ``gribscan.rawgrib`` numcodecs codec; needs ``dask``).  The ng5 recipe
# needs TWO stores per run — the 2-D store has no ocean u/v, so u/v come
# from the 3-D store (surface level) and ssh from the 2-D store: point
# ``data.ncinput`` at the 3-D store and ``data.ncinput_eta`` at the 2-D one
# (auto-derived by swapping a ``3D`` filename token to ``2D`` when unset).

_U_ALIASES = ("avg_uoe", "uo", "uos", "u")
_V_ALIASES = ("avg_von", "vo", "vos", "v")
_W_ALIASES = ("avg_wo", "wo", "w", "wvel")
_ETA_ALIASES = ("avg_zos", "zos", "ssh", "eta", "sossheig")
_DEPTH_ALIASES = ("deptho", "bathymetry", "bathy_meter")
#: extractor-written interface table (metres) — makes extracts fully
#: self-contained for 3-D (docs/healpix.md §4: mesh.levels is only needed when
#: pointing at a raw GRIB store directly)
_LEVELS_VAR = "level_interfaces_m"

#: level-block height for 3-D reads (`_compact_3d`): caps the transient
#: full-sphere float64 materialization at this many levels per read.
#: 10 divides our extractor/upsampler Zarr level chunking exactly, and
#: kerchunked GRIB stores are single-level-chunked — no read
#: amplification either way.
_LEVEL_BLOCK = 10
#: vertical dim names seen on healpix products (GRIB level axis, CMIP depth);
#: besides these, any dim whose name starts with "level" (``_vertical_dim``)
_LEVEL_DIMS = ("level", "lev", "depth", "deptht", "z", "height")


def _vertical_dim(da, name=None):
    """The vertical dim of a data variable, or None when it has none.

    A dim is vertical when its lower-cased name is one of ``_LEVEL_DIMS``
    or starts with ``level`` (e.g. w on its own ``level_w`` axis next to
    the layer variables on ``level``).  Every reader place that needs the
    vertical axis of a variable asks this helper, so each variable is
    looked at on its own.  More than one vertical dim -> ``ValueError``
    naming ``name`` (default ``da.name``).
    """
    dims = tuple(d for d in da.dims
                 if str(d).lower() in _LEVEL_DIMS
                 or str(d).lower().startswith("level"))
    if len(dims) > 1:
        raise ValueError(
            f"healpix reader: {name or da.name!r} has more than one "
            f"vertical dim ({dims}).")
    return dims[0] if dims else None


_KERCHUNK_SUFFIXES = {".parq", ".parquet", ".json"}

#: one-time-warning registry (per process), keyed by (kind, detail)
_WARNED: set = set()

_NA_SHIM_INSTALLED = False


def _warn_once(key, message):
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _install_reference_na_shim():
    """Guard fsspec's ReferenceFileSystem against null reference rows.

    fsspec 2026.6.0 + pandas 3: an ABSENT chunk (null reference row in a
    kerchunk parquet store — e.g. the all-empty deepest u/v level of the
    ng5 stores) surfaces as pandas ``NA`` and crashes ``_cat_common``.
    Correct missing-chunk semantics: raise ``FileNotFoundError`` so zarr
    fills the chunk with ``_FillValue``.  Idempotent process-wide patch;
    drop once fixed upstream (verified on the ng5 stores' absent chunks).
    """
    global _NA_SHIM_INSTALLED
    if _NA_SHIM_INSTALLED:
        return
    import fsspec.implementations.reference as _ref

    orig = _ref.ReferenceFileSystem._cat_common
    if getattr(orig, "__wrapped__", None) is not None:
        # already wrapped (module reloaded / second kelp import path)
        _NA_SHIM_INSTALLED = True
        return

    def _cat_common_safe(self, path, start=None, end=None):
        part_or_url, s, e = orig(self, path, start=start, end=end)
        if not isinstance(part_or_url, (str, bytes)):
            raise FileNotFoundError(path)
        return part_or_url, s, e

    _cat_common_safe.__wrapped__ = orig
    _ref.ReferenceFileSystem._cat_common = _cat_common_safe
    _NA_SHIM_INSTALLED = True


def _is_kerchunk_path(path) -> bool:
    return Path(str(path)).suffix.lower() in _KERCHUNK_SUFFIXES


def _open_healpix_store(path, *, decode_times: bool = True):
    """Open one healpix store: kerchunk reference | plain Zarr | NetCDF.

    ``decode_times=False`` (auxiliary streams): the time axis is left as its
    raw numbers, which the stream combine decodes file by file."""
    import xarray as xr

    p = str(path)
    if _is_kerchunk_path(p):
        _install_reference_na_shim()
        try:
            import gribscan  # noqa: F401 — registers the rawgrib codec
        except ImportError:
            _warn_once(("gribscan", None),
                       "gribscan is not installed — kerchunk stores whose "
                       "chunks are GRIB messages (e.g. ng5-production) will "
                       "fail with an unknown-codec error; plain-chunk "
                       "kerchunk stores are unaffected.")
        import fsspec
        fs = fsspec.filesystem("reference", fo=p, remote_protocol="file",
                               lazy=True)
        return xr.open_dataset(fs.get_mapper(""), engine="zarr",
                               consolidated=False, chunks={},
                               decode_times=decode_times)
    return xr.open_dataset(p, engine=_detect_engine(p), decode_times=decode_times)


def _first(ds, aliases: Sequence[str], cfg_name: Optional[str] = None):
    """Variable-name resolution: explicit override (must exist) else aliases.

    A set-but-absent override raises ``KeyError`` — a
    typoed ``var_u`` must never silently fall back to a different product.
    """
    if cfg_name:
        if cfg_name in ds.variables:
            return cfg_name
        raise KeyError(
            f"healpix reader: configured variable {cfg_name!r} not found in "
            f"the store (present: {sorted(ds.data_vars)[:12]}…)")
    for nm in aliases:
        if nm in ds.variables:
            return nm
    return None


def _first_soft(ds, aliases: Sequence[str], cfg_name: Optional[str] = None):
    """Like :func:`_first`, but a set-but-absent override returns None.

    Needed where a variable may legitimately live in ANOTHER store of the
    run (the two-store eta recipe): ``mode.var_eta`` names a variable of
    the ETA store, so its absence from the main store must mean "keep
    looking", not KeyError.  The hard enforcement happens where the
    variable is finally required.
    """
    if cfg_name:
        return cfg_name if cfg_name in ds.variables else None
    for nm in aliases:
        if nm in ds.variables:
            return nm
    return None


# The u/v, w and interface-count refusals of a 3-D read, shared by
# ``read_velocities`` and the ``prepare`` hook so the two cannot drift.
def _uv_names(ds, cfg):
    """``(u_name, v_name)``: ``mode.var_u`` / ``var_v``, else the aliases;
    ``KeyError`` when one is missing."""
    u_name = _first(ds, _U_ALIASES,
                    getattr(cfg, "var_u", None) if cfg else None)
    v_name = _first(ds, _V_ALIASES,
                    getattr(cfg, "var_v", None) if cfg else None)
    if u_name is None or v_name is None:
        raise KeyError(
            f"healpix reader: no u/v variable in the dataset (looked "
            f"for {_U_ALIASES} / {_V_ALIASES}).")
    return u_name, v_name


def _w_name(ds, cfg):
    """The vertical velocity: ``mode.var_w``, else the aliases; ``KeyError``
    when it is missing."""
    w_name = _first(ds, _W_ALIASES,
                    getattr(cfg, "var_w", None) if cfg else None)
    if w_name is None:
        raise KeyError(
            f"healpix reader: 3-D mode needs a vertical velocity "
            f"(looked for {_W_ALIASES}, or set mode.var_w); "
            "point data.ncinput at the 3-D store, or point data.ncinput_w "
            "at a store with w (utils/reconstruct_w_healpix.py writes one "
            f"from u, v and the sea-surface height), {ZERO_HINT}.")
    return w_name


#: a 3-D read on a mesh with fewer than two interfaces
_FEW_INTERFACES = (
    "healpix reader: 3-D read needs >= 2 vertical "
    "interfaces on the mesh — set mesh.levels AND load "
    "the mesh with mode_cfg (run_tracking/the CLI do; a "
    "direct load_mesh(mesh_cfg) call builds a 2-D mesh).")


def _find_crs(ds):
    """Return ``(nside, order)`` from healpix ``crs`` attrs, or (None, None)."""
    for name in list(ds.variables) + ["crs"]:
        if name not in ds.variables:
            continue
        attrs = ds[name].attrs
        if str(attrs.get("grid_mapping_name", "")).lower() != "healpix":
            continue
        nside = attrs.get("healpix_nside")
        if nside is None:
            continue
        order = str(attrs.get("healpix_order", "nest")).lower()
        return int(nside), order
    return None, None


def _pick_level(da, mode_cfg):
    """Select one vertical level of a (…, level, cell) variable (2-D mode).

    ``mode.sigma_layer`` is a 0-BASED POSITIONAL index into the level axis
    (the established FESOM-C semantics: 0 = first = surface — true for the
    ng5 GRIB axis and CF depth axes, which are surface-first).  Default =
    index 0.  Bounds-checked so a bad config fails with a clear message
    instead of an opaque IndexError deep in xarray.
    """
    d = _vertical_dim(da)
    if d is None:
        return da
    layer = getattr(mode_cfg, "sigma_layer", None) if mode_cfg else None
    k = int(layer) if layer is not None else 0
    n = int(da.sizes[d])
    if not (0 <= k < n):
        raise ValueError(
            f"mode.sigma_layer={k} is out of range for the "
            f"{d!r} axis of {da.name!r} (size {n}); it is a "
            "0-based index, 0 = surface.")
    return da.isel({d: k})


def _resolve_levels(levels: Union[None, str, List[float]]):
    """``mesh.levels`` -> (K,) positive-down interface depths, or None.

    A string is a FESOM ``aux3d.out`` path: line 1 = K, then K interface
    depths (only that table is read — the node-bathymetry tail of a full
    aux3d is ignored).  A list is inline depths in metres.  Values are
    ``abs()``-ed and must be strictly increasing.
    """
    if levels is None:
        return None
    if isinstance(levels, str):
        with open(levels) as fh:
            k = int(fh.readline().split()[0])
            vals = [float(fh.readline().split()[0]) for _ in range(k)]
    else:
        vals = [float(v) for v in levels]
    arr = np.abs(np.asarray(vals, dtype=np.float64))
    if arr.size < 2 or not np.all(np.diff(arr) > 0):
        raise ValueError(
            "mesh.levels must give >= 2 strictly increasing interface "
            f"depths after abs(); got {arr[:5]}…")
    return arr


def _derive_eta_sibling(path) -> Optional[str]:
    """Derive the 2-D store sibling by swapping a ``3D`` filename token.

    ng5 layout: ``3D_daily_healpix512_ocean.parq`` ↔
    ``2D_daily_healpix512_ocean.parq``.  Only the file name is
    changed, never a directory; returns None when nothing exists.
    """
    p = Path(str(path))
    name = p.name
    for src, tgt in (("3D", "2D"), ("3d", "2d")):
        if src in name:
            cand = p.with_name(name.replace(src, tgt, 1))
            if cand.name != name and cand.exists():
                return str(cand)
    return None


def _bbox_wet_mask(hp, nside: int, order: str, bbox) -> np.ndarray:
    """Pixel-centre test against ``[W, E, S, N]`` (W > E = dateline crop)."""
    west, east, south, north = (float(b) for b in bbox)
    npix = hp.nside2npix(nside)
    lon, lat = hp.pix2ang(nside, np.arange(npix), nest=(order == "nest"),
                          lonlat=True)
    lat_ok = (lat >= south) & (lat <= north)
    if east - west >= 360.0:
        # a latitude-band crop like [-180, 180, S, N]: the naive modulo
        # arithmetic below would collapse it to the lon == W meridian
        return lat_ok
    lon = np.mod(lon, 360.0)
    w = np.mod(west, 360.0)
    e = np.mod(east, 360.0)
    if w == e:
        raise ValueError(
            f"mesh.crop_bbox W={west} and E={east} describe a zero-width "
            "longitude window (equal after wrapping); use a span >= 360 "
            "for all longitudes.")
    if w < e:
        in_lon = (lon >= w) & (lon <= e)
    else:                                   # crosses the dateline/seam
        in_lon = (lon >= w) | (lon <= e)
    return in_lon & lat_ok


def _validate_time_axes_match(ds_a, ds_b, what: str):
    """Both stores must share one time axis (count + exact timestamps)."""
    na = ds_a.sizes.get("time")
    nb = ds_b.sizes.get("time")
    if na != nb:
        raise ValueError(
            f"healpix reader: {what} has {nb} time records but the main "
            f"store has {na}; both stores must be on the same time axis so "
            "a timestep index refers to one physical time.")
    ta = ds_a["time"].values if "time" in ds_a.variables else None
    tb = ds_b["time"].values if "time" in ds_b.variables else None
    if (ta is None) != (tb is None):
        raise ValueError(
            f"healpix reader: {what} and the main store disagree on whether "
            "a time coordinate is present — their pairing cannot be "
            "verified.")
    if ta is not None:
        # Raw NUMERIC axes are only comparable when their encodings agree:
        # equal numbers with different units/calendar/epoch would pair
        # different physical times by index.  (Decoded datetime64/cftime
        # axes compare directly.)
        num_a = np.issubdtype(np.asarray(ta).dtype, np.number)
        num_b = np.issubdtype(np.asarray(tb).dtype, np.number)
        if num_a or num_b:
            enc = []
            for d in (ds_a, ds_b):
                t = d["time"]
                enc.append((t.attrs.get("units") or t.encoding.get("units"),
                            t.attrs.get("calendar")
                            or t.encoding.get("calendar")))
            if num_a != num_b or enc[0] != enc[1]:
                raise ValueError(
                    f"healpix reader: {what} and the main store carry "
                    "numeric time axes with different encodings "
                    f"({enc[0]} vs {enc[1]}) — their pairing cannot be "
                    "verified.")
        if not np.array_equal(ta, tb):
            raise ValueError(
                f"healpix reader: {what} timestamps differ from the main "
                "store's; both stores must be written on the same time "
                "axis.")


#: ``ds.attrs`` key of a dataset with variables joined from separate stores:
#: JSON ``{name: store path}`` (``open_dataset``; read by
#: :func:`_variable_sources`, printed by ``kelp info``)
_SOURCES_ATTR = "healpix_variable_sources"


#: ``ds.attrs`` key of the same dataset: JSON ``{name: [table, depths]}`` of the joined
#: variables on levels whose store carries its own depths (:func:`_store_table`)
_TABLES_ATTR = "healpix_variable_tables"


def _store_table(ds_x, name, *, w=False) -> Optional[list]:
    """``[variable, depths]``: the interface depths (m, positive down) the separate store
    ``ds_x`` carries for its variable ``name`` -- ``level_interfaces_m``, or for w the
    ``level_w_depth`` ``utils/reconstruct_w_healpix.py`` writes.  None without either, and for
    a variable without levels."""
    if _vertical_dim(ds_x[name], name) is None:
        return None
    for table in (_LEVELS_VAR,) + (("level_w_depth",) if w else ()):
        if table in ds_x.variables:
            depths = np.abs(np.asarray(ds_x[table].values, dtype=np.float64)).reshape(-1)
            return [table, depths.tolist()]
    return None


def _check_store_tables(ds, mesh, full) -> None:
    """Refuse a joined variable whose store carries other interface depths than ``full``, the
    table of the run (:func:`_full_table`): its values would be read at wrong depths.  Depths
    that differ by the rounding of float32 are the same."""
    for name, (table, depths) in json.loads(ds.attrs.get(_TABLES_ATTR, "{}")).items():
        own = np.asarray(depths, dtype=np.float64)
        if own.size == full.size:
            off = np.flatnonzero(~np.isclose(own, full, rtol=1e-6, atol=1e-6))
            if not off.size:
                continue
            k = int(off[0])
            what = f"interface {k + 1} is at {own[k]:g} m there and at {full[k]:g} m in the run"
        else:
            what = f"it has {own.size} interfaces, the run {full.size}"
        raise ValueError(
            f"healpix reader: the store of {name!r}, {_variable_sources(ds).get(name)}, has other "
            f"depths ({table}) than the run ({_table_label(ds)}): {what}; all stores of a run must "
            "be on the same levels.")


def _variable_sources(ds) -> dict:
    """``{name: store path}`` of the variables of ``ds`` joined from
    separate stores (``data.ncinput_v`` / ``ncinput_w`` /
    ``ncinput_scalars``, and the eta store next to them); ``{}`` when none
    was joined."""
    raw = (getattr(ds, "attrs", None) or {}).get(_SOURCES_ATTR)
    return json.loads(raw) if raw else {}


def _source_text(ds, name) -> str:
    """`` ('<name>' comes from <path>)`` for a variable ``ds`` joined from
    a separate store, else empty (also without ``ds``)."""
    if ds is None:
        return ""
    path = _variable_sources(ds).get(str(name))
    return f" ({name!r} comes from {path})" if path else ""


def _refuse_empty_joined(ds, name, arr, record) -> None:
    """``ValueError`` when ``name`` was joined from a separate store and
    its compacted record ``arr`` has no finite value at the tracked node
    columns: the store has no data for that record (a w store written for
    part of the period), which the read would otherwise zero.  ``record``
    is the label, or the record index in ``ds`` (:func:`_record_label`,
    built only for the refusal).  Nothing is checked for a variable of the
    main store."""
    path = _variable_sources(ds).get(str(name))
    if path is None or np.isfinite(arr).any():
        return
    if not isinstance(record, str):
        record = _record_label(ds, record)
    raise ValueError(
        f"healpix reader: {name!r} from {path} has no finite value at the "
        f"tracked node columns at {record}; the store has no data for that "
        "record (a w store reconstructed for part of the period?) — "
        "reconstruct that record or run inside the records it covers")


def _open_water_joined(ds, name, arr, record) -> None:
    """The open-water form of :func:`_refuse_empty_joined` for a pure-ice
    run's concentration: a joined ``name`` whose compacted record ``arr`` has
    no finite value at the tracked node columns is ice-free there, not a
    store without data — one warning per process and store, naming the
    record (a store written for part of the period looks the same).
    Nothing for a variable of the main store or a record with data."""
    path = _variable_sources(ds).get(str(name))
    if path is None or np.isfinite(arr).any():
        return
    if not isinstance(record, str):
        record = _record_label(ds, record)
    _warn_once(("open-water", str(name), str(path)),
               f"healpix reader: {name!r} from {path} has no finite value at {record}; "
               "treated as open water (a store written for part of the period looks "
               "the same)")


@dataclass(frozen=True)
class IceReadArgs:
    """The reads of a pure-ice run on HEALPix (``read_velocities(..., ice=)``).

    Attributes
    ----------
    conc_var : str
        The concentration variable (``modules.sea_ice.conc_var``).
    floor : float
        The validity floor of a node (``A * scale >= floor``, inclusive; the
        mask of the masked interpolation).
    scale : float
        1.0 for a fraction, 0.01 for a percent store (the units decision of
        the run's preflight).
    thick_var : str or None
        The thickness or volume variable read with the concentration (open
        water allowed, as the concentration); None without one.
    """
    conc_var: str
    floor: float
    scale: float
    thick_var: Optional[str] = None


def _one_store(path, key):
    """``path`` as one store path (str), or None when unset; a list or a
    tuple is refused: ``key`` takes one store for the healpix reader."""
    if isinstance(path, (list, tuple)):
        raise ValueError(
            f"healpix reader: {key} takes one store, got a list ({path!r}); "
            "point it at the single store that holds the variable.")
    return str(path) if path else None


def _scalar_store_list(paths):
    """``data.ncinput_scalars`` as a list of store paths: one string is one
    store, an empty entry is refused."""
    if not paths:
        return []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    out = []
    for p in paths:
        if not p or not str(p).strip():
            raise ValueError(
                "healpix reader: data.ncinput_scalars has an empty entry "
                f"({list(paths)!r}); list the stores to search, or leave the "
                "key unset.")
        out.append(str(p))
    return out


def _check_separate_store(ds, ds_x, what: str, cells: int) -> None:
    """The store-level checks of a separate store ``ds_x`` against the main
    store ``ds`` (``what`` = ``"<key> store '<path>'"`` names it): the same
    time axis (record count, exact stamps, encodings of a numeric axis:
    :func:`_validate_time_axes_match`); the same HEALPix grid when both
    carry ``crs`` attributes (nside and order, :func:`_find_crs`); and the
    same cells of a regional extract — ``healpix_index`` in both and equal
    (``cells`` entries), or in neither.  ``ValueError`` otherwise."""
    _validate_time_axes_match(ds, ds_x, what)
    grid, grid_x = _find_crs(ds), _find_crs(ds_x)
    if grid[0] is not None and grid_x[0] is not None and grid != grid_x:
        raise ValueError(
            f"healpix reader: {what} is on a HEALPix grid of nside "
            f"{grid_x[0]}, order {grid_x[1]!r}, but the main store "
            f"(data.ncinput) on nside {grid[0]}, order {grid[1]!r}; both "
            "stores must be on the same grid.")
    has, has_x = "healpix_index" in ds.variables, "healpix_index" in ds_x.variables
    if has != has_x:
        which = "the main store (data.ncinput)" if has else what
        raise ValueError(
            f"healpix reader: only {which} carries healpix_index (a regional "
            f"extract); {what} and the main store (data.ncinput) must hold "
            "the same cells — both the whole sphere, or both the same "
            "extract.")
    if has:
        idx = np.asarray(ds["healpix_index"].values).reshape(-1)
        idx_x = np.asarray(ds_x["healpix_index"].values).reshape(-1)
        if idx_x.size != cells or not np.array_equal(idx, idx_x):
            raise ValueError(
                f"healpix reader: {what} carries another healpix_index "
                f"({idx_x.size} cells) than the main store (data.ncinput, "
                f"{idx.size} cells); both stores must hold the same cells "
                "(the same extract).")


def _unused_name(base, used):
    """``base``, else the first of ``base_1``, ``base_2``, ... not in
    ``used`` (the rule of ``utils/extract_healpix_region.py``)."""
    name, i = base, 0
    while name in used:
        i += 1
        name = f"{base}_{i}"
    return name


def _join_variable(ds, ds_x, name, what, cells, *, w=False):
    """``ds`` with the variable ``name`` of the separate store ``ds_x``
    joined as a bare ``xarray.Variable`` — no index alignment, so an index
    coordinate of either store cannot move the values along an axis — and
    replacing a same-named variable of ``ds``.  Its last dim must have the
    main store's ``cells`` entries.  A dim already in ``ds`` with another
    size: the variable's VERTICAL dim (:func:`_vertical_dim`) is renamed to
    an unused ``level*`` name (``level_w`` for w, else ``level_<dim>``), so
    the level-axis rule checks it against the table like any other; any
    other dim is refused naming the store, the variable, the dim and both
    sizes."""
    da = ds_x[name]
    var = da.variable
    if var.ndim == 0 or int(var.shape[-1]) != cells:
        n = int(var.shape[-1]) if var.ndim else 0
        last = var.dims[-1] if var.ndim else None
        raise ValueError(
            f"healpix reader: {what}: {name!r} has {n} cells on its last dim "
            f"{last!r}, but the main store (data.ncinput) has {cells}; both "
            "stores must be on the same cells (zoom level, extract).")
    rest = ds.drop_vars(name) if name in ds.variables else ds
    try:
        lev_dim = _vertical_dim(da, name)
    except ValueError as exc:
        raise ValueError(f"{exc} ({name!r} comes from {what})") from None
    used = set(map(str, rest.dims)) | set(map(str, rest.variables))
    dims = list(var.dims)
    for i, d in enumerate(dims):
        if d not in rest.dims or int(rest.sizes[d]) == int(var.shape[i]):
            continue
        if d != lev_dim:
            raise ValueError(
                f"healpix reader: {what}: {name!r} has dim {d!r} of size "
                f"{int(var.shape[i])}, but the dataset already has {d!r} of "
                f"size {int(rest.sizes[d])} (from the main store or a store "
                "joined before); a dim name must mean one axis in all "
                "stores of a run.")
        dims[i] = _unused_name("level_w" if w else f"level_{d}", used)
        used.add(dims[i])
    if tuple(dims) != tuple(var.dims):
        var = var.copy(deep=False)        # lazy data kept; the store's own
        var.dims = tuple(dims)            # variable is left as it is
    return rest.assign({name: var})


def _join_separate_stores(ds, v_path, w_path, scalar_paths, scalar_names,
                          mode_cfg, *, main_path, stores, eta_source=None):
    """``ds`` (the main store, with eta joined from its store) with v, w
    and the scalars ``scalar_names`` joined from their separate stores.

    ``stores`` are the stores opened so far (main, eta); ``eta_source`` is
    ``(eta name, eta store path)`` when an eta store was opened.  Every
    separate store is opened and checked (:func:`_check_separate_store`);
    v (``mode.var_v``, else the v aliases) from the v store, w
    (``mode.var_w``, else the w aliases) from the w store; each scalar name
    from the first scalar store that holds it, else the main store's
    variable, else refused; every scalar store is opened and checked even
    when it supplies nothing (:func:`_join_variable`).  After the join, v
    and w must resolve to the joined variables.  The result carries
    ``attrs["healpix_variable_sources"]`` and ONE close hook that closes
    every store; on any refusal every store opened so far is closed.
    """
    opened = list(stores)
    try:
        cfg = mode_cfg
        var_u = getattr(cfg, "var_u", None) if cfg else None
        u_name = _first_soft(ds, _U_ALIASES, var_u)
        if u_name is None:
            looked = (f"mode.var_u={var_u!r}" if var_u
                      else f"looked for {_U_ALIASES}")
            raise KeyError(
                f"healpix reader: the main store {str(main_path)!r} "
                f"(data.ncinput) has no u variable ({looked}); with separate "
                "stores for v, w or the scalars, data.ncinput is u's store.")
        cells = int(ds[u_name].shape[-1])
        sources, tables = {}, {}
        if eta_source is not None:
            sources[eta_source[0]] = eta_source[1]
        joined_v = joined_w = None
        for key, path, aliases, attr, label in (
                ("data.ncinput_v", v_path, _V_ALIASES, "var_v", "v"),
                ("data.ncinput_w", w_path, _W_ALIASES, "var_w",
                 "vertical velocity")):
            if not path:
                continue
            ds_x = _open_healpix_store(path)
            opened.append(ds_x)
            if attr == "var_v":
                # a FESOM2 remap keeps the FESOM frame attributes; the
                # joined bare variable keeps no global attributes
                check_fesom_frame(ds_x.attrs, str(path))
            what = f"{key} store {path!r}"
            _check_separate_store(ds, ds_x, what, cells)
            override = getattr(cfg, attr, None) if cfg else None
            name = _first_soft(ds_x, aliases, override)
            if name is None:
                looked = (f"mode.{attr}={override!r} is not in it" if override
                          else f"looked for {aliases}")
                raise KeyError(
                    f"healpix reader: {what} has no {label} variable "
                    f"({looked}; present: {sorted(ds_x.data_vars)[:12]}); "
                    f"set mode.{attr} to its name in that store.")
            ds = _join_variable(ds, ds_x, name, what, cells,
                                w=(attr == "var_w"))
            sources[name] = path
            tables[name] = _store_table(ds_x, name, w=(attr == "var_w"))
            if attr == "var_v":
                joined_v = (name, what)
            else:
                joined_w = (name, what)
        if scalar_paths:
            scalar_stores = []
            for path in scalar_paths:
                ds_x = _open_healpix_store(path)
                opened.append(ds_x)
                what = f"data.ncinput_scalars store {path!r}"
                _check_separate_store(ds, ds_x, what, cells)
                scalar_stores.append((path, ds_x, what))
            for nm in scalar_names:
                src = next(((p, d, wh) for p, d, wh in scalar_stores
                            if nm in d.variables), None)
                if src is not None:
                    ds = _join_variable(ds, src[1], nm, src[2], cells)
                    sources[nm] = src[0]
                    tables[nm] = _store_table(src[1], nm)
                elif nm not in ds.variables:
                    raise ValueError(
                        f"healpix reader: {nm!r} (mode.sample_vars / "
                        "statistics.variables / beaching.dry_mask_var / "
                        "diffusion.var_az) is in "
                        "none of the stores "
                        f"searched: data.ncinput {str(main_path)!r}, "
                        f"data.ncinput_scalars {list(scalar_paths)!r}.")
        # the joined names must be the ones the reads resolve: an alias of
        # the main store listed before the joined one would shadow it
        if joined_v is not None:
            resolved = _uv_names(ds, cfg)[1]
            if resolved != joined_v[0]:
                raise ValueError(
                    f"healpix reader: v from {joined_v[1]} is "
                    f"{joined_v[0]!r}, but the dataset resolves v to "
                    f"{resolved!r} of the main store (data.ncinput); set "
                    f"mode.var_v: {joined_v[0]}.")
        if joined_w is not None:
            resolved = _w_name(ds, cfg)
            if resolved != joined_w[0]:
                raise ValueError(
                    f"healpix reader: w from {joined_w[1]} is "
                    f"{joined_w[0]!r}, but the dataset resolves w to "
                    f"{resolved!r} of the main store (data.ncinput); set "
                    f"mode.var_w: {joined_w[0]}.")
        # a new object even when nothing was assigned: the main store's
        # dataset keeps its own attrs and close hook
        out = ds.copy(deep=False)
        out.attrs = {**ds.attrs, _SOURCES_ATTR: json.dumps(sources)}
        tables = {nm: table for nm, table in tables.items() if table is not None}
        if tables:
            out.attrs[_TABLES_ATTR] = json.dumps(tables)
    except BaseException:
        for st in opened:
            st.close()
        raise

    def _close_all():
        for st in opened:
            st.close()

    # Dataset.assign drops the close hook: one hook closes every store
    out.set_close(_close_all)
    return out


def describe_stores(ds, mesh, mode_cfg, main_path, read_names=()) -> list:
    """The ``kelp info`` lines on separate stores: with variables joined
    from separate stores, ``"  Separate stores:"`` and one line
    ``"    <name>: <store>"`` per variable the run reads (u, v, w in 3-D,
    the sea-surface height, then ``read_names``: the sampled scalars and
    the dry mask) — the joined ones from their stores, the rest from
    ``main_path`` (``data.ncinput``); and ``"    wet mask: finite u
    (mesh.meshpath holds no v)"`` when the mesh was built from u alone."""
    lines = []
    joined = _variable_sources(ds)
    if joined:
        names = []
        try:
            names.extend(_uv_names(ds, mode_cfg))
            if (mode_cfg is not None and getattr(mode_cfg, "Fdrift3D", False)
                    and not no_water_w(mode_cfg)):
                names.append(_w_name(ds, mode_cfg))
        except KeyError:
            pass                        # refused by prepare before this
        eta = _first_soft(ds, _ETA_ALIASES,
                          getattr(mode_cfg, "var_eta", None)
                          if mode_cfg else None)
        if eta is not None:
            names.append(eta)
        names.extend(str(n) for n in read_names)
        lines.append("  Separate stores:")
        for nm in dict.fromkeys(names):
            lines.append(f"    {nm}: {joined.get(nm, str(main_path))}")
    if (getattr(mesh, "metadata", None) or {}).get("healpix_wet_mask") == "u":
        lines.append("    wet mask: finite u (mesh.meshpath holds no v)")
    return lines


@njit(cache=True, nogil=True)
def _gather_1d_f64_contig(src, local_idx, out_row, p0):
    """Gather ``out_row[p0 + j] = float64(src[local_idx[j]])`` (serial, nogil)."""
    for j in range(local_idx.shape[0]):
        out_row[p0 + j] = np.float64(src[local_idx[j]])


@njit(cache=True, nogil=True)
def _gather_1d_f64_scatter(src, local_idx, out_pos, out_row):
    """Gather ``out_row[out_pos[j]] = float64(src[local_idx[j]])`` (serial, nogil)."""
    for j in range(local_idx.shape[0]):
        out_row[out_pos[j]] = np.float64(src[local_idx[j]])


@njit(parallel=True, cache=True)
def _gather_2d_f64_contig(src, local_idx, out_blk, p0):
    """Gather ``out_blk[k, p0 + j] = float64(src[k, local_idx[j]])`` in parallel."""
    n_k = out_blk.shape[0]
    n_j = local_idx.shape[0]
    for k in range(n_k):
        for j in prange(n_j):
            out_blk[k, p0 + j] = np.float64(src[k, local_idx[j]])


@njit(parallel=True, cache=True)
def _gather_2d_f64_scatter(src, local_idx, out_pos, out_blk):
    """Gather ``out_blk[k, out_pos[j]] = float64(src[k, local_idx[j]])`` in parallel."""
    n_k = out_blk.shape[0]
    n_j = local_idx.shape[0]
    for k in range(n_k):
        for j in prange(n_j):
            out_blk[k, out_pos[j]] = np.float64(src[k, local_idx[j]])


@njit(parallel=True, cache=True)
def _zero_nonfinite_1d(arr):
    """Set every non-finite element of a 1-D float array to 0.0 in parallel."""
    for i in prange(arr.shape[0]):
        if not np.isfinite(arr[i]):
            arr[i] = 0.0


def _zero_nonfinite_inplace(arr: np.ndarray) -> None:
    """Zero non-finite entries in place (parallel Numba with NumPy fallback)."""
    if (HAS_NUMBA and arr.flags.c_contiguous
            and arr.dtype in (np.float32, np.float64) and arr.size >= 4096):
        _zero_nonfinite_1d(arr.reshape(-1))
    else:
        arr[~np.isfinite(arr)] = 0.0


def _gather_1d_into(src: np.ndarray, local_idx: np.ndarray, out_row: np.ndarray,
                    is_contig: bool, out_pos) -> None:
    """Gather and cast a 1-D chunk slice into ``out_row`` (bit-equal to float64 take)."""
    if HAS_NUMBA and src.flags.c_contiguous and src.dtype in (np.float32, np.float64):
        if is_contig:
            _gather_1d_f64_contig(src, local_idx, out_row, int(out_pos))
        else:
            _gather_1d_f64_scatter(src, local_idx, out_pos, out_row)
    else:
        vals = np.take(src, local_idx, mode="clip").astype(np.float64, copy=False)
        if is_contig:
            p0 = int(out_pos)
            out_row[p0:p0 + local_idx.size] = vals
        else:
            out_row[out_pos] = vals


def _gather_2d_into(src: np.ndarray, local_idx: np.ndarray, out_blk: np.ndarray,
                    is_contig: bool, out_pos) -> None:
    """Gather and cast a 2-D ``(n_k, span)`` slice into ``out_blk``."""
    if HAS_NUMBA and src.flags.c_contiguous and src.dtype in (np.float32, np.float64):
        if is_contig:
            _gather_2d_f64_contig(src, local_idx, out_blk, int(out_pos))
        else:
            _gather_2d_f64_scatter(src, local_idx, out_pos, out_blk)
    else:
        vals = np.take(src, local_idx, axis=1, mode="clip").astype(np.float64, copy=False)
        if is_contig:
            p0 = int(out_pos)
            out_blk[:, p0:p0 + local_idx.size] = vals
        else:
            out_blk[:, out_pos] = vals


def _is_contiguous_range(pos: np.ndarray) -> bool:
    """True when ``pos`` is a non-empty contiguous ascending range ``p0..p1-1``."""
    n = int(pos.size)
    if n == 0:
        return False
    if n == 1:
        return True
    return (int(pos[-1]) - int(pos[0]) + 1 == n
            and bool(np.all(pos[1:] - pos[:-1] == 1)))


def _cell_chunk_table(mesh, ncells: int, cell_chunk: int):
    """Cached per-chunk and coalesced-run gather index tables for ``mesh._healpix_data_idx``.

    Returns ``(chunk_entries, run_entries)`` where each chunk entry is
    ``(cid, c_lo, c_hi, is_contig, p0_or_pos, local_idx)`` and each run entry is
    ``(c_lo, c_hi, is_contig, p0_or_pos, local_idx)``.
    """
    idx = mesh._healpix_data_idx
    cache = getattr(mesh, "_healpix_chunk_tables", None)
    key = (id(idx), int(ncells), int(cell_chunk))
    if cache is not None and key in cache:
        return cache[key]
    if idx.size == 0:
        res = ([], [])
    else:
        cids = np.unique(idx // cell_chunk)
        chunks = []
        for cid in cids:
            c_lo = int(cid) * cell_chunk
            c_hi = min(c_lo + cell_chunk, ncells)
            pos = np.flatnonzero((idx >= c_lo) & (idx < c_hi)).astype(np.int64)
            lidx = np.ascontiguousarray(idx[pos] - c_lo, dtype=np.int64)
            if _is_contiguous_range(pos):
                chunks.append((int(cid), c_lo, c_hi, True, int(pos[0]), lidx))
            else:
                chunks.append((int(cid), c_lo, c_hi, False,
                               np.ascontiguousarray(pos, dtype=np.int64), lidx))
        # Coalesce adjacent hit chunks into contiguous cell slices for xarray reads
        runs = []
        r0 = int(cids[0])
        r1 = r0
        for cid in cids[1:]:
            ci = int(cid)
            if ci == r1 + 1:
                r1 = ci
            else:
                runs.append((r0 * cell_chunk, min((r1 + 1) * cell_chunk, ncells)))
                r0 = r1 = ci
        runs.append((r0 * cell_chunk, min((r1 + 1) * cell_chunk, ncells)))
        run_entries = []
        for c_lo, c_hi in runs:
            pos = np.flatnonzero((idx >= c_lo) & (idx < c_hi)).astype(np.int64)
            lidx = np.ascontiguousarray(idx[pos] - c_lo, dtype=np.int64)
            if _is_contiguous_range(pos):
                run_entries.append((c_lo, c_hi, True, int(pos[0]), lidx))
            else:
                run_entries.append((c_lo, c_hi, False,
                                    np.ascontiguousarray(pos, dtype=np.int64), lidx))
        res = (chunks, run_entries)
    if cache is None:
        cache = {}
        try:
            mesh._healpix_chunk_tables = cache
        except Exception:
            return res
    cache[key] = res
    return res


def _cell_chunk_size(da, cell_dim: str, ds=None, name: Optional[str] = None) -> Optional[int]:
    """Return the storage chunk length along ``cell_dim``, or None when unknown."""
    # Prefer dask chunks if present
    if getattr(da, "chunks", None) is not None and cell_dim in da.dims:
        ch = da.chunks[da.dims.index(cell_dim)]
        if ch:
            return int(ch[0])
    # xarray encoding stores chunks in the original variable's dimension order
    src = ds[name] if (ds is not None and name is not None and name in ds.variables) else da
    enc = getattr(src, "encoding", None) or {}
    pref = enc.get("preferred_chunks")
    if isinstance(pref, dict) and cell_dim in pref:
        val = pref[cell_dim]
        if isinstance(val, (tuple, list)):
            val = val[0]
        return int(val)
    raw_ch = enc.get("chunks") or enc.get("chunksizes")
    if raw_ch is not None and cell_dim in src.dims and len(raw_ch) == len(src.dims):
        return int(raw_ch[src.dims.index(cell_dim)])
    return None


def _unwrap_direct_zarr_v2(da, lev_dim: str, cell_dim: str):
    """Unwrap a plain local Zarr-v2 array with no CF transform and 1-level chunks.

    Returns ``(za, root_dir, sep, t_axis, t_idx, lev_axis, cell_axis, cell_chunk,
    compressor, fill_val)`` when direct parallel chunk decoding is exact and safe,
    else ``None`` (the caller then uses chunk-sliced xarray reads).
    """
    var = getattr(da, "_variable", None)
    if var is None:
        return None
    obj = getattr(var, "_data", None)
    indexer = None
    while obj is not None:
        tname = type(obj).__name__
        if tname in ("MemoryCachedArray", "CopyOnWriteArray"):
            obj = getattr(obj, "array", None)
        elif tname == "LazilyIndexedArray":
            if indexer is not None:
                return None
            key = getattr(obj, "key", None)
            if type(key).__name__ != "BasicIndexer":
                return None
            indexer = key.tuple
            obj = getattr(obj, "array", None)
        elif tname == "ZarrArrayWrapper":
            if not hasattr(obj, "get_array"):
                return None
            za = obj.get_array()
            break
        else:
            # _ElementwiseFunctionArray (CF mask/scale/offset), dask, NetCDF4, numpy, etc.
            return None
    else:
        return None

    meta = getattr(za, "metadata", None)
    if meta is None or getattr(meta, "zarr_format", None) != 2:
        return None
    if type(getattr(za, "store", None)).__name__ != "LocalStore":
        return None
    if getattr(meta, "order", "C") != "C":
        return None
    if getattr(meta, "filters", None):
        return None
    if za.dtype.kind != "f" or za.dtype.itemsize not in (4, 8):
        return None

    # Map da.dims (after time isel, before transpose) to za axes via indexer
    ndim = za.ndim
    if indexer is None:
        indexer = (slice(None),) * ndim
    if len(indexer) != ndim:
        return None
    t_axis = None
    t_idx = None
    kept_axes = []
    for ax, k in enumerate(indexer):
        if isinstance(k, (int, np.integer)):
            if t_axis is not None:
                return None
            t_axis = ax
            t_idx = int(k)
            if t_idx < 0:
                t_idx += int(za.shape[ax])
            if not (0 <= t_idx < int(za.shape[ax])):
                return None
        elif isinstance(k, slice) and k == slice(None):
            kept_axes.append(ax)
        else:
            return None
    if len(kept_axes) != len(da.dims) or len(da.dims) != 2:
        return None
    lev_pos = da.dims.index(lev_dim)
    cell_pos = da.dims.index(cell_dim)
    lev_axis = kept_axes[lev_pos]
    cell_axis = kept_axes[cell_pos]
    chunks = za.chunks
    if t_axis is not None and int(chunks[t_axis]) != 1:
        return None
    if int(chunks[lev_axis]) != 1:
        return None
    cell_chunk = int(chunks[cell_axis])
    if cell_chunk <= 0:
        return None

    compressor = getattr(meta, "compressor", None)
    if compressor is not None and not hasattr(compressor, "decode"):
        return None
    sep = getattr(meta, "dimension_separator", ".") or "."
    root_dir = Path(za.store.root) / za.path
    if not root_dir.is_dir():
        return None
    fv = za.fill_value
    if fv is None or getattr(meta, "fill_value", None) is None:
        return None
    fill_val = float(fv)
    return (za, root_dir, sep, t_axis, t_idx, lev_axis, cell_axis,
            cell_chunk, compressor, fill_val)


def _read_zarr_v2_direct_3d(info, mesh, ncells: int, n_keep: int,
                            check_last: bool, k_last: int,
                            out: np.ndarray) -> Optional[int]:
    """Read hit chunks of a local Zarr-v2 3-D array in parallel directly into ``out``.

    Returns the non-NaN count on ``k_last`` when ``check_last`` is True, else None.
    """
    (za, root_dir, sep, t_axis, t_idx, lev_axis, cell_axis,
     cell_chunk, compressor, fill_val) = info
    chunk_entries, _ = _cell_chunk_table(mesh, ncells, cell_chunk)
    if not chunk_entries:
        return 0 if check_last else None

    dtype = za.dtype
    ndim = za.ndim
    is_blosc = (compressor is not None
                and type(compressor).__name__ == "Blosc")
    if is_blosc:
        import numcodecs.blosc as _blosc

    def _chunk_path(k: int, cid: int) -> Path:
        coords = [0] * ndim
        if t_axis is not None:
            coords[t_axis] = t_idx
        coords[lev_axis] = k
        coords[cell_axis] = cid
        return root_dir / sep.join(str(c) for c in coords)

    def _decode_chunk(fpath: Path, expected_min: int) -> Optional[np.ndarray]:
        try:
            with open(fpath, "rb") as fh:
                raw = fh.read()
        except FileNotFoundError:
            return None
        if compressor is None:
            buf = raw
        elif is_blosc:
            buf = _blosc.decompress(raw)
        else:
            buf = compressor.decode(raw)
        arr = np.frombuffer(buf, dtype=dtype)
        if arr.size < expected_min:
            raise ValueError(
                f"healpix reader: truncated Zarr chunk {fpath} "
                f"({arr.size} < {expected_min} elements).")
        return arr

    work_items = [
        (k, cid, c_hi - c_lo, is_contig, p0_or_pos, lidx)
        for k in range(n_keep)
        for cid, c_lo, c_hi, is_contig, p0_or_pos, lidx in chunk_entries
    ]
    last_items = (
        [(k_last, cid, c_hi - c_lo, lidx)
         for cid, c_lo, c_hi, _, _, lidx in chunk_entries]
        if check_last else []
    )

    def _do_level_chunk(item):
        k, cid, span, is_contig, p0_or_pos, lidx = item
        arr = _decode_chunk(_chunk_path(k, cid), span)
        if arr is None:
            if is_contig:
                p0 = int(p0_or_pos)
                out[k, p0:p0 + lidx.size] = fill_val
            else:
                out[k, p0_or_pos] = fill_val
            return
        _gather_1d_into(arr, lidx, out[k], is_contig, p0_or_pos)

    def _do_last_chunk(item):
        k, cid, span, lidx = item
        arr = _decode_chunk(_chunk_path(k, cid), span)
        if arr is None:
            return 0 if np.isnan(fill_val) else int(lidx.size)
        return int((~np.isnan(arr[lidx])).sum())

    n_total = len(work_items) + len(last_items)
    n_workers = min(max(1, int(get_num_threads())), 32, n_total)
    n_last: Optional[int] = None

    def _run_pool():
        nonlocal n_last
        if n_workers <= 1:
            for item in work_items:
                _do_level_chunk(item)
            if check_last:
                n_last = sum(_do_last_chunk(it) for it in last_items)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for _ in pool.map(_do_level_chunk, work_items):
                    pass
                if check_last:
                    n_last = sum(pool.map(_do_last_chunk, last_items))

    if is_blosc:
        with _BLOSC_LOCK:
            old_nt = _blosc.get_nthreads()
            _blosc.set_nthreads(1)
            try:
                _run_pool()
            finally:
                _blosc.set_nthreads(old_nt)
    else:
        _run_pool()
    return n_last


def _check_cells(da, mesh, name: str) -> int:
    """The cells of the data store of ``mesh``; refuses a field ``da`` (one
    level) with another number of them.  Metadata only."""
    ncells = getattr(mesh, "_healpix_data_ncells",
                     mesh.metadata["healpix_npix"])
    if int(da.size) != ncells:
        raise ValueError(
            f"healpix reader: variable {name!r} has {int(da.size)} cells but "
            f"the mesh was built for a {ncells}-cell store (nside "
            f"{mesh.metadata['healpix_nside']}) — the data store and "
            "mesh.meshpath disagree on the zoom level or on being the "
            "same extract.")
    return ncells


def _compact_to_nodes(da, mesh, name: str, mode_cfg=None) -> np.ndarray:
    """One (…, cell) DataArray at one timestep -> (N,) node values."""
    da = _pick_level(da, mode_cfg)
    ncells = _check_cells(da, mesh, name)
    idx = mesh._healpix_data_idx
    if idx.size == 0:
        return np.empty(0, dtype=np.float64)
    if da.ndim == 1:
        cell_dim = da.dims[0]
        c_chunk = _cell_chunk_size(da, cell_dim)
        if c_chunk is not None and 0 < c_chunk < ncells:
            _, runs = _cell_chunk_table(mesh, ncells, c_chunk)
        else:
            c_lo = int(idx.min())
            c_hi = int(idx.max()) + 1
            runs = [(c_lo, c_hi, True, 0, np.ascontiguousarray(idx - c_lo, dtype=np.int64))]
        out = np.empty(int(idx.size), dtype=np.float64)
        for c_lo, c_hi, is_contig, p0_or_pos, lidx in runs:
            raw = np.asarray(da.isel({cell_dim: slice(c_lo, c_hi)}).values).reshape(-1)
            _gather_1d_into(raw, lidx, out, is_contig, p0_or_pos)
        return out
    full = np.asarray(da.values).reshape(-1)
    return np.take(full, idx, mode="clip").astype(np.float64, copy=False)


def _compact_3d(da, mesh, name: str, n_keep: int,
                check_prefix: bool = False, *, family: str, table: str,
                record: str, last: str = "refuse", ds=None) -> np.ndarray:
    """One (level, cell) DataArray at one timestep -> (n_keep, N) values.

    Checks the variable's level axis against the FULL interface table
    (:func:`_level_rule`: ``family`` ``"interfaces"`` for w, ``"layers"``
    for u, v and the scalars; ``table`` and ``record`` name the table's
    source and the record in a refusal; ``ds`` is the dataset ``da`` comes
    from, :func:`_full_table`), slices the first ``n_keep``
    entries of the level axis, orients the level axis FIRST (the kernels'
    contract), and compacts the cell axis to nodes.  A layer variable on
    K entries must leave its K-th plane empty at the tracked node columns:
    ``last="refuse"`` reads that plane and refuses data in it (M-P);
    ``last="skip"`` does not read it (old extracts, :func:`_is_old_extract`).
    ``check_prefix=True`` validates (once per variable name per process)
    that finite values form a PREFIX down every column — an interior NaN
    stripe is store corruption, not bathymetry, and must not be silently
    zeroed into fake ground.
    """
    if last not in ("refuse", "skip"):
        raise ValueError(f"_compact_3d: last must be 'refuse' or 'skip', "
                         f"got {last!r}")
    lev_dim, cell_dim = _level_structure(da, mesh, name, ds=ds)
    has_last = _level_rule(da, lev_dim, mesh, name, family, table=table,
                           ds=ds)
    check_last = has_last and last == "refuse"
    k_last = int(da.sizes[lev_dim]) - 1      # index of the K-th plane
    ncells = getattr(mesh, "_healpix_data_ncells",
                     mesh.metadata["healpix_npix"])
    idx = mesh._healpix_data_idx
    if idx.ndim != 1 or (idx.size and
                         (int(idx.min()) < 0 or int(idx.max()) >= ncells)):
        raise ValueError(
            f"healpix reader: node->cell index map is invalid for "
            f"variable {name!r} (ncells={ncells}) — mesh/store mismatch.")
    out = np.empty((n_keep, int(idx.size)), dtype=np.float64)
    n_last: Optional[int] = None

    # Fast path for local Zarr-v2 stores with no CF transform and 1-level chunks:
    # decodes only hit chunks in parallel and gathers+casts directly into out.
    direct = _unwrap_direct_zarr_v2(da, lev_dim, cell_dim)
    if direct is not None:
        n_last = _read_zarr_v2_direct_3d(
            direct, mesh, ncells, n_keep, check_last, k_last, out)
    else:
        c_chunk = _cell_chunk_size(da, cell_dim, ds=ds, name=name)
        da = da.transpose(lev_dim, cell_dim)
        if idx.size == 0:
            runs = []
        elif c_chunk is not None and 0 < c_chunk < ncells:
            _, runs = _cell_chunk_table(mesh, ncells, c_chunk)
        else:
            c_lo = int(idx.min())
            c_hi = int(idx.max()) + 1
            runs = [(c_lo, c_hi, True, 0,
                     np.ascontiguousarray(idx - c_lo, dtype=np.int64))]
        for k0 in range(0, n_keep, _LEVEL_BLOCK):
            k1 = min(k0 + _LEVEL_BLOCK, n_keep)
            k_end = k1 + 1 if (check_last and k1 == n_keep == k_last) else k1
            for c_lo, c_hi, is_contig, p0_or_pos, lidx in runs:
                raw = np.ascontiguousarray(
                    da.isel({lev_dim: slice(k0, k_end),
                             cell_dim: slice(c_lo, c_hi)}).values)
                if k_end > k1:
                    n_last = (n_last or 0) + int(
                        (~np.isnan(raw[k1 - k0, lidx])).sum())
                    raw = raw[:k1 - k0]
                _gather_2d_into(raw, lidx, out[k0:k1], is_contig, p0_or_pos)
                del raw
        if check_last and n_last is None:
            n_last = 0
            for c_lo, c_hi, _, _, lidx in runs:
                plane_run = np.asarray(
                    da.isel({lev_dim: k_last,
                             cell_dim: slice(c_lo, c_hi)}).values).reshape(-1)
                n_last += int((~np.isnan(plane_run[lidx])).sum())

    if check_last and n_last:
        _refuse_last_plane(name, lev_dim, n_last, mesh, table=table,
                           record=record, ds=ds)
    if check_prefix and ("prefix", name) not in _WARNED:
        _WARNED.add(("prefix", name))
        fin = np.isfinite(out)
        below_gap = (~fin[:-1] & fin[1:]).any(axis=0)
        if below_gap.any():
            raise ValueError(
                f"healpix reader: variable {name!r} has "
                f"{int(below_gap.sum())} node column(s) with finite data "
                "BELOW a non-finite level — not a finite-prefix "
                "bathymetry column; the store is corrupt or on an "
                "unexpected vertical layout.")
    return out


def _finite_prefix_per_cell(da, lev_dim) -> Optional[np.ndarray]:
    """Leading finite count down every column of a ``(level, cell)``
    DataArray at one record: int64 ``(ncells,)`` in store order, or None
    when the variable has other dims too.  Read ``_LEVEL_BLOCK`` levels at
    a time (like :func:`_compact_3d`), so no whole-sphere array is held."""
    if da.ndim != 2:
        return None
    cell_dim = next(d for d in da.dims if d != lev_dim)
    n_lev = int(da.sizes[lev_dim])
    run = np.ones(int(da.sizes[cell_dim]), dtype=bool)
    count = np.zeros(run.size, dtype=np.int64)
    for k0 in range(0, n_lev, _LEVEL_BLOCK):
        k1 = min(k0 + _LEVEL_BLOCK, n_lev)
        blk = np.isfinite(np.asarray(
            da.isel({lev_dim: slice(k0, k1)}).transpose(lev_dim,
                                                         cell_dim).values))
        for row in blk:
            run &= row
            count += run
        if not run.any():
            break
    return count


def _record_label(ds, timestep) -> str:
    """Names one record of ``ds`` in a refusal: its index in ``ds`` (a
    prefetch window counts from its own start) and its time stamp."""
    label = f"time index {timestep} of the dataset read"
    try:
        t = ds["time"].values[timestep]
    except Exception:
        return label
    return f"{label} (time {str(t)[:19]})"


#: the ``tool`` attribute of the extracts written before the extractor
#: checked the vertical axes: its ``region.max_levels`` cut every level
#: axis to M entries, so a layer variable keeps one level more than the M
#: interfaces of the table bound (read as K-1 layers, with a warning)
OLD_EXTRACT_TOOL = "extract_healpix_region v1.0"


def _is_old_extract(ds) -> bool:
    """True for an extract written by ``extract_healpix_region v1.0``."""
    return ("healpix_index" in ds.variables
            and ds.attrs.get("tool") == OLD_EXTRACT_TOOL)


def _table_label(ds) -> str:
    """Names the source of the interface table in a message."""
    return ("the store's level_interfaces_m" if _LEVELS_VAR in ds.variables
            else "mesh.levels")


def _full_table(mesh, ds=None) -> np.ndarray:
    """The FULL interface table: the one before ``mode.max_levels``
    (``mesh.metadata["sigma_full"]``, kept by ``readers._apply_max_levels``
    at its first cut), else ``mesh.sigma``.

    With ``ds`` an old extract (:func:`_is_old_extract`) WITHOUT
    ``level_interfaces_m``: the v1.0 cut kept the same M entries on every
    vertical axis (an uncut extract keeps its source lengths), so M is the
    longest vertical axis of its data variables (metadata only), and the
    table the rule checks against is the first M interfaces of the full
    table when M is smaller than it.  A run that keeps more than M
    interfaces is then refused (``ValueError``).  Computed at each call.
    """
    full = (getattr(mesh, "metadata", None) or {}).get("sigma_full")
    full = np.asarray(mesh.sigma if full is None else full)
    if ds is None or _LEVELS_VAR in ds.variables or not _is_old_extract(ds):
        return full
    m = 0
    for nm, da in ds.data_vars.items():
        lev_dim = _vertical_dim(da, nm)
        if lev_dim is not None:
            m = max(m, int(da.sizes[lev_dim]))
    if m >= full.size:
        return full
    k = int(mesh.sigma.size)
    if k > m:
        path = str(ds.encoding.get("source") or "the store")
        raise ValueError(
            f"healpix reader: {path} was cut by extract_healpix_region v1.0 "
            f"to {m} levels without an interface table: its vertical axes "
            f"hold the first {m} of the {full.size} interfaces of "
            f"mesh.levels, but the run keeps {k} of them; set "
            f"mode.max_levels: {m} or less (a 3-D run needs at least 2), or "
            "extract the region again from the whole store with the current "
            "extract_healpix_region, which writes the table.")
    return full[:m]


def _cut_text(mesh, ds=None) -> str:
    """`` (mode.max_levels keeps k of them; the check uses all K)`` when the
    interfaces in use are fewer than the full table (of ``ds``:
    :func:`_full_table`), else empty."""
    big_k, k = int(_full_table(mesh, ds).size), int(mesh.sigma.size)
    if k < big_k:
        return (f" (mode.max_levels keeps {k} of them; the check uses all "
                f"{big_k})")
    return ""


def _level_structure(da, mesh, name, ds=None) -> tuple:
    """``(lev_dim, cell_dim)`` of one record of a 3-D variable; refuses a
    variable without a vertical dim, with two (M-2), or with a cell count
    other than the mesh's store.  A variable ``ds`` joined from a separate
    store is named with its store (:func:`_source_text`).  Metadata only."""
    try:
        lev_dim = _vertical_dim(da, name)
    except ValueError as exc:
        src = _source_text(ds, name)
        if not src:
            raise
        raise ValueError(f"{exc}{src}") from None
    if lev_dim is None:
        raise ValueError(
            f"healpix reader: 3-D variable {name!r} has no level dim "
            f"(dims {da.dims}; known level names {sorted(_LEVEL_DIMS)}, "
            f"or any name starting with 'level'){_source_text(ds, name)}.")
    cell_dim = next(d for d in da.dims if d != lev_dim)
    ncells = getattr(mesh, "_healpix_data_ncells",
                     mesh.metadata["healpix_npix"])
    if int(da.sizes[cell_dim]) != ncells:
        raise ValueError(
            f"healpix reader: variable {name!r} has "
            f"{int(da.sizes[cell_dim])} cells but the mesh was built "
            f"for a {ncells}-cell store{_source_text(ds, name)}.")
    return lev_dim, cell_dim


def _level_rule(da, lev_dim, mesh, name, family, *, table,
                ds=None) -> bool:
    """The length of the level axis against K, the size of the FULL
    interface table (:func:`_full_table`; of the dataset ``ds`` the
    variable comes from).  ``family="interfaces"`` (w):
    exactly K entries, else M-W.  ``family="layers"`` (u, v, scalars): K-1
    entries (False), or K (True: the K-th plane must then be empty, which
    the caller checks), else M-L.  A refusal names the store of a variable
    joined from a separate store (:func:`_source_text`).  Metadata only."""
    big_k = int(_full_table(mesh, ds).size)
    n = int(da.sizes[lev_dim])
    if family == "interfaces":
        if n != big_k:
            raise ValueError(
                f"healpix reader: the vertical velocity {name!r} has {n} "
                f"entries on its level axis {lev_dim!r}, but the interface "
                f"table ({table}) has K = {big_k} interfaces"
                f"{_cut_text(mesh, ds)}; w must sit on exactly the K "
                "interfaces. Check that the table lists the INTERFACE "
                "depths of this store (for FESOM-NG5: 70 interfaces, not "
                "the 69 layer mid-depths)."
                f"{_source_text(ds, name)}")
        return False
    if family == "layers":
        if n == big_k - 1:
            return False
        if n == big_k:
            return True
        raise ValueError(
            f"healpix reader: {name!r} has {n} entries on its level axis "
            f"{lev_dim!r}; with K = {big_k} interfaces ({table})"
            f"{_cut_text(mesh, ds)} a layer variable needs K-1 = {big_k - 1} "
            f"entries (layer mids), or K = {big_k} with an empty last "
            f"level.{_source_text(ds, name)}")
    raise ValueError(f"_level_rule: unknown family {family!r}")


#: what ``diffusion.var_az`` may be, for the refusals of :func:`_check_az_axis` and
#: :func:`_refuse_padded_az`
_AZ_VALID = ("valid: a variable on the K interfaces between the layers, from the surface to the "
             "last one, as the vertical velocity")


def _az_name(mode_cfg, diffusion) -> Optional[str]:
    """``diffusion.var_az`` where the vertical kick of a 3-D run reads it, else None."""
    if (mode_cfg is None or not getattr(mode_cfg, "Fdrift3D", False) or diffusion is None
            or not az_kick_runs(diffusion)):
        return None
    return getattr(diffusion, "var_az", None) or None


def _record(da, timestep):
    """One record of ``da``; the variable itself where it has no time."""
    return da.isel(time=timestep) if "time" in da.dims else da


def _check_az_axis(ds, mesh, name) -> str:
    """The vertical dim of the ``A_z`` field ``name``, which must have one entry for each
    interface of the FULL table (:func:`_full_table`).  Metadata only.

    Raises
    ------
    ValueError
        No vertical dim or two, or another number of cells (:func:`_level_structure`); a field on
        the layers; another number of levels.
    """
    da = _record(ds[name], 0)
    lev_dim, _ = _level_structure(da, mesh, name, ds=ds)
    n, big_k = int(da.sizes[lev_dim]), int(_full_table(mesh, ds).size)
    if n == big_k:
        return lev_dim
    table = f"K = {big_k} interfaces ({_table_label(ds)}){_cut_text(mesh, ds)}"
    if n == big_k - 1:
        raise ValueError(
            f"diffusion.var_az={name!r} is on the layers: {n} entries on its axis {lev_dim!r}, one "
            f"for each layer between the {table}; {_AZ_VALID}{_source_text(ds, name)}")
    raise ValueError(f"diffusion.var_az={name!r} has {n} entries on its axis {lev_dim!r}; "
                     f"{_AZ_VALID}; the run has {table}{_source_text(ds, name)}")


def _refuse_padded_az(ds, mesh, name, lev_dim, mode_cfg, record: int) -> None:
    """Refuse an ``A_z`` field on the layers in a store that gives every variable K levels and
    leaves the last one of a layer variable empty: the length of its axis is right, its values
    belong half a layer deeper.

    Only where u has K levels too.  A field on the interfaces has a value at the bed, below the
    last layer of u; one of the layers ends with u in every column.  Read from the deepest bed
    upwards until a bed with a value is found, as a rule two planes of u and one of the field.  A
    vertical velocity of the store that has no value at any bed either is on the interfaces with
    the bed left out, and so may be the field: it is taken, with a warning.
    """
    u_name = _uv_names(ds, mode_cfg)[0]
    big_k = int(_full_table(mesh, ds).size)

    def held(var, dim, k):
        plane = np.asarray(_record(ds[var], record).isel({dim: k}).values).reshape(-1)
        return np.isfinite(plane[mesh._healpix_data_idx])

    u_dim = _vertical_dim(ds[u_name], u_name)
    if int(ds.sizes[u_dim]) != big_k:
        return
    w_name = _first_soft(ds, _W_ALIASES, getattr(mode_cfg, "var_w", None))
    w_dim = None if w_name is None else _vertical_dim(ds[w_name], w_name)
    if w_dim is not None and int(ds.sizes[w_dim]) != big_k:
        w_dim = None
    beds, w_at_bed = 0, w_dim is None
    below = held(u_name, u_dim, big_k - 1)
    for k in range(big_k - 2, -1, -1):
        here = held(u_name, u_dim, k)
        bed = here & ~below                     # the last layer of u is k, the bed interface k + 1
        below = here
        if not bed.any():
            continue
        if held(name, lev_dim, k + 1)[bed].any():
            return
        beds += int(bed.sum())
        w_at_bed = w_at_bed or bool(held(w_name, w_dim, k + 1)[bed].any())
    if beds and w_at_bed:
        raise ValueError(
            f"diffusion.var_az={name!r} ends in every column with the last layer of {u_name!r}, at "
            f"{_record_label(ds, record)}, and has no value at the bed below it: it is on the "
            f"layers, with an empty last level. {_AZ_VALID[0].upper()}{_AZ_VALID[1:]}. If "
            f"{name!r} is on the interfaces and its values at the bed were left out, write 0 "
            f"there{_source_text(ds, name)}")
    if beds:
        _warn_once(("bed-az", name), f"diffusion.var_az={name!r} has no value at the bed of any column, like "
                   f"the vertical velocity {w_name!r}: it is taken as a variable on the interfaces between the "
                   "layers with the bed left out. A variable in the middle of the layers looks the same and "
                   "would mix half a layer too high: check in the description of the store where it lies")


def _check_az_plane(row, ds, mesh, name, record: int) -> None:
    """The ``A_z`` field at the interface below the first layer: ``row``, its values at the nodes.
    In a column of one layer it is the bed and may be missing.  Missing in more than 5 % of the others
    it is refused, as u and v are; else one warning, and nothing mixes there."""
    row = row[mesh.depth > mesh.sigma[1]]
    missing = int(np.count_nonzero(~np.isfinite(row)))
    if not missing:
        return
    what = f"diffusion.var_az={name!r} has no value at the interface below the first layer in "
    if missing > 0.05 * row.size:
        raise ValueError(
            f"{what}{missing} of the {row.size} node columns at {_record_label(ds, record)}; "
            f"valid: a variable with values wherever u and v have them{_source_text(ds, name)}")
    _warn_once(("nan-az", name), f"{what}{missing} of the {row.size} node columns: no mixing there")


def _check_az_below(az, ds, mesh, name, record: int) -> None:
    """The rule of :func:`_check_az_plane` for the interfaces further down: ``az`` ``(K, N)``, looked at above
    the bed of every column."""
    missing = points = 0
    for k in range(2, int(mesh.sigma.size)):
        row = az[k][mesh.depth > mesh.sigma[k]]
        points += row.size
        missing += int(np.count_nonzero(~np.isfinite(row)))
    if not missing:
        return
    what = f"diffusion.var_az={name!r} has no value in {missing} of the {points} points above the bed, below " \
           "the second interface, at "
    if missing > 0.05 * points:
        raise ValueError(f"{what}{_record_label(ds, record)}; valid: a variable with values wherever u and v "
                         f"have them{_source_text(ds, name)}")
    _warn_once(("nan-az-below", name), f"{what}{_record_label(ds, record)}: no mixing there")


def _last_plane_count(plane, mesh) -> int:
    """The data values (any non-NaN, 0.0 and inf too) of a ``(ncells,)``
    plane at the tracked node columns."""
    return int((~np.isnan(plane[mesh._healpix_data_idx])).sum())


def _refuse_last_plane(name, dim, m, mesh, *, table, record, ds=None):
    """Raises M-P: a layer variable on K entries with data in the K-th
    (named with its store when ``ds`` joined it from a separate store,
    :func:`_source_text`)."""
    big_k = int(_full_table(mesh).size)
    n_col = int(mesh._healpix_data_idx.size)
    raise ValueError(
        f"healpix reader: {name!r} has K = {big_k} entries on {dim!r} and "
        f"its last level carries data at {m} of the {n_col} tracked node "
        f"columns ({record}); a layer variable on K entries must leave the "
        f"last one empty. The table ({table}){_cut_text(mesh)} may be one "
        f"interface short, or {name!r} sits on the interfaces (not "
        "supported). An extract cut with region.max_levels without the "
        "interface table keeps one layer too many: extract it again from "
        "the whole store with the interface table (source.levels, or the "
        f"store's own).{_source_text(ds, name)}")


def _warn_old_extract(ds, mesh, names) -> None:
    """W-OLD, once per process per store and set of names: an old extract
    (:func:`_is_old_extract`) whose layer variables ``names`` carry data in
    their K-th plane, which is read as K-1 layers.  K is the table of
    :func:`_full_table` for ``ds``; on an extract cut without a table that
    is the first M interfaces of mesh.levels, and the bed, which load_mesh
    computed with the whole mesh.levels, is not named."""
    path = str(ds.encoding.get("source") or "the store")
    full = _full_table(mesh, ds)
    big_k, k = int(full.size), int(mesh.sigma.size)
    kept = f", of which mode.max_levels keeps {k - 1}" if k < big_k else ""
    z_last = float(full[-1])
    bed = ("" if (any(nm in ds.variables for nm in _DEPTH_ALIASES)
                  or big_k < _full_table(mesh).size)
           else f", and the bed is placed no deeper than {z_last:g} m")
    listed = ", ".join(repr(str(nm)) for nm in names)
    _warn_once(
        ("old-extract", path, tuple(names)),
        f"healpix reader: {path} was written by extract_healpix_region "
        f"v1.0 with region.max_levels: its layer variables {listed} keep "
        f"one level more than the K = {big_k} interfaces "
        f"({_table_label(ds)}) can bound. KELP reads them as the K-1 = "
        f"{big_k - 1} layers the table bounds{kept}, as earlier versions "
        f"did: the layer below {z_last:g} m is not used{bed}. To use that "
        "layer and the true bed, extract the region again from the whole "
        "store with the current extract_healpix_region (region.max_levels: "
        f"{big_k + 1} or more keeps that layer).")


# ---------------------------------------------------------------------------
# Auxiliary streams (``data.aux_streams.<name>`` with ``reader: healpix``)
# ---------------------------------------------------------------------------

#: ``ds.attrs`` key of an opened HEALPix stream: ``(nside, order, ncells,
#: healpix_index or None, store)`` of its stores (all equal)
_STREAM_CELLS_ATTR = "kelp_healpix_cells"


def _stream_prefix(spec) -> str:
    return f"data.aux_streams.{spec.name}: "


def _node_grid(mesh) -> Optional[Tuple[int, str]]:
    """``(nside, order)`` of the store behind a HEALPix dual mesh, whose nodes are pixel
    centres; None for every other mesh."""
    md = getattr(mesh, "metadata", None) or {}
    if getattr(mesh, "_healpix_node_pix", None) is None or "healpix_nside" not in md:
        return None
    return (int(md["healpix_nside"]),
            str(getattr(mesh, "_healpix_data_order", None) or md.get("healpix_order", "nest")))


def _stream_cells(raw, spec, path: str, held: Sequence[str], prefix: str) -> tuple:
    """``(nside, order, ncells, healpix_index or None)`` of one stream store,
    found as ``load_mesh`` finds the primary store's (the ``crs``, else
    ``healpix_zoom`` in NEST order; an extract's ``healpix_index`` on the cell
    dimension, NEST only), and every variable ``held`` checked to be on
    ``(time, [level,] cell)`` with that cell count."""
    nside, order = _find_crs(raw)
    if nside is None:
        if spec.healpix_zoom is None:
            raise ValueError(
                f"{prefix}{path} carries no healpix crs (grid_mapping_name 'healpix' with "
                "healpix_nside); set healpix_zoom")
        nside, order = 1 << int(spec.healpix_zoom), "nest"
    if order not in ("nest", "ring"):
        raise ValueError(f"{prefix}{path}: unsupported ordering {order!r} (nest or ring)")
    sub = None
    if "healpix_index" in raw.variables:
        hi = raw["healpix_index"]
        cell_dim = raw[held[0]].dims[-1]
        if hi.ndim != 1 or hi.dims[0] != cell_dim:
            raise ValueError(
                f"{prefix}{path}: healpix_index must be 1-D on the cell dimension "
                f"{cell_dim!r} of the variables (got dims {hi.dims})")
        if order != "nest":
            raise ValueError(
                f"{prefix}{path}: a regional extract (healpix_index) is in NEST order; "
                f"this one declares {order!r}")
        sub = np.asarray(hi.values, dtype=np.int64).reshape(-1)
    ncells = int(sub.size) if sub is not None else 12 * int(nside) * int(nside)
    for n in held:
        da = raw[n]
        try:
            vd = _vertical_dim(da, n)
        except ValueError as exc:
            raise ValueError(f"{prefix}{exc} ({path})") from None
        other = [d for d in da.dims if d not in ("time", vd)]
        if len(other) != 1:
            raise ValueError(
                f"{prefix}{n}: its dimensions {da.dims} in {path} are not (time, [level,] "
                "cell); a healpix stream reads cell fields only")
        size = int(raw.sizes[other[0]])
        if size != ncells:
            raise ValueError(
                f"{prefix}{n}: {path} has {size} cells on {other[0]!r}, expected {ncells} "
                f"(npix for nside {nside}, or the healpix_index length of an extract)")
    return int(nside), str(order), ncells, sub


def _same_cells(a: tuple, b: tuple) -> bool:
    if a[:3] != b[:3]:
        return False
    if a[3] is None or b[3] is None:
        return a[3] is None and b[3] is None
    return bool(np.array_equal(a[3], b[3]))


@njit(parallel=True, cache=True)
def _ffill_columns_inplace(arr: np.ndarray) -> None:
    """Forward-fill non-finite values downward along each column in place."""
    K = arr.shape[0]
    N = arr.shape[1]
    for j in prange(N):
        has_val = False
        last = np.nan
        for k in range(K):
            v = arr[k, j]
            if np.isfinite(v):
                last = v
                has_val = True
            elif has_val:
                arr[k, j] = last
            else:
                arr[k, j] = np.nan


def _ffill_columns(arr: np.ndarray, *, inplace: bool = False) -> np.ndarray:
    """Forward-fill NaNs DOWN each column of a (K, N) array.

    Extends the deepest finite value to the bottom — the clamp-consistent
    treatment for sampled scalars (T/S keep bottom-water properties below
    the variable's own last finite level; the u- and w-family bottoms can
    disagree per cell, so sampled columns can be shorter than the mesh
    bathymetry).  Leading (surface) non-finite values stay NaN.

    When ``inplace=True`` and *arr* is already a C-contiguous floating array,
    it is filled in place without allocating a copy; otherwise a C-contiguous
    copy is allocated and filled in place.
    """
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    if inplace and arr.flags.c_contiguous and arr.dtype == dtype:
        out = arr
    else:
        out = np.array(arr, dtype=dtype, order="C", copy=True)
    _ffill_columns_inplace(out)
    return out


def _rotate_uv_blocked(u, v, c_n, s_n):
    """Tangent rotation (u' = c·u − s·v, v' = s·u + c·v), level-blocked.

    The whole-array expression built two full-field float64 temporaries
    per component (~40 GB on a zoom-11 mesh — the read-path OOM peak
    after the blocked-read fix moved here); blocking caps the temporaries
    at ``_LEVEL_BLOCK`` rows while keeping the exact per-element
    operation order (multiply, multiply, subtract/add) — bit-identical.
    1-D (surface) fields take the plain expression: they are one row.
    """
    if u.ndim == 1:
        return c_n * u - s_n * v, s_n * u + c_n * v
    # outputs in the PROMOTED dtype, exactly like the literal expression
    # would produce — with float32 inputs np.empty_like would instead
    # round each product before the add/subtract (review 2026-08)
    dt = np.result_type(u, v, c_n, s_n)
    un = np.empty(u.shape, dtype=dt)
    vn = np.empty(v.shape, dtype=dt)
    for k0 in range(0, u.shape[0], _LEVEL_BLOCK):
        k1 = min(k0 + _LEVEL_BLOCK, u.shape[0])
        np.multiply(c_n, u[k0:k1], out=un[k0:k1])
        un[k0:k1] -= s_n * v[k0:k1]
        np.multiply(s_n, u[k0:k1], out=vn[k0:k1])
        vn[k0:k1] += c_n * v[k0:k1]
    return un, vn


def _check_wet_mask_grid(mesh, ds, mode_cfg) -> None:
    """Refuse a data store ``ds`` whose grid differs from the store the
    mesh's wet mask came from (``mesh.wet_mask_vars``): the nside and the
    ordering when ``ds`` carries a ``crs`` (a store without one is taken at
    the mesh's nside in NEST, as ``load_mesh`` takes one), and the cell count
    of u (``mode.var_u``, else the aliases; not checked when u resolves to
    nothing — the u/v check that follows refuses that)."""
    md = mesh.metadata
    mask_path = md.get("healpix_meshpath")
    data_path = str(ds.encoding.get("source") or "the main store (data.ncinput)")
    want = (int(md["healpix_nside"]), str(mesh._healpix_data_order),
            int(mesh._healpix_data_ncells))
    nside, order = _find_crs(ds)
    if nside is None:
        nside, order = want[0], "nest"
    u_name = _first_soft(ds, _U_ALIASES,
                         getattr(mode_cfg, "var_u", None) if mode_cfg else None)
    cells = int(ds[u_name].shape[-1]) if u_name is not None else want[2]
    got = (int(nside), str(order), cells)
    if got != want:
        raise ValueError(
            f"healpix reader: the data store {data_path!r} (data.ncinput) is not on "
            f"the grid of the wet-mask store {mask_path!r} (mesh.meshpath, "
            f"mesh.wet_mask_vars): nside {got[0]}, {got[1]} ordering, {got[2]} cells "
            f"against nside {want[0]}, {want[1]} ordering, {want[2]} cells")


@register("healpix")
class HealpixReader:
    """Reader for HEALPix-gridded ocean products (2-D and 3-D)."""

    one_path = "one store"

    @staticmethod
    def load_mesh(mesh_cfg, mode_cfg=None) -> Mesh:
        """Build the dual mesh from the store at ``mesh_cfg.meshpath``.

        ``mode_cfg`` (threaded in by ``run_tracking``/the CLI when the
        reader's signature accepts it) supplies the ``var_u``/``var_v``
        overrides and the ``sigma_layer`` pick, so the wet mask is built
        from the SAME variable and level the run will track on.  Direct
        callers may omit it (alias resolution, surface level).  A store
        with u but no v (v in its own store, ``data.ncinput_v``) builds the
        wet mask from finite u alone and sets
        ``mesh.metadata["healpix_wet_mask"] = "u"``.

        With ``mesh_cfg.wet_mask_vars`` (one or two names; a pure-ice run
        whose ice velocity is NaN in open water) the wet mask is finite
        values of those variables at record 0 of ``mesh.meshpath`` on the
        tracked level, in place of u and v (the store need not hold
        ``var_u`` or ``var_v``; a name it lacks is refused naming the store);
        the mesh records ``metadata["healpix_meshpath"]`` and
        ``metadata["healpix_wet_mask_vars"]`` (for the grid check of
        :meth:`prepare`) and never the ``"u"`` stamp.

        ``metadata["mesh_cut"]`` names what cut the mesh out of the globe (a
        regional extract, ``mesh.crop_bbox``; absent otherwise);
        ``metadata["bed_stepped"]`` is True where the bed of a cell is the
        interface below its deepest level with data (no depth variable).
        """
        hp = _require_healpy()
        path = set_meshpath(mesh_cfg)
        ds = _open_healpix_store(path)
        try:
            nside, order = _find_crs(ds)
            if nside is None:
                zoom = getattr(mesh_cfg, "healpix_zoom", None)
                if zoom is None:
                    raise ValueError(
                        f"healpix store {path!r} carries no healpix crs "
                        "attrs (grid_mapping_name='healpix' + "
                        "healpix_nside); set mesh.healpix_zoom explicitly.")
                nside, order = 1 << int(zoom), "nest"
            if order not in ("nest", "ring"):
                raise ValueError(
                    f"healpix store {path!r}: unsupported ordering "
                    f"{order!r} (nest or ring).")

            cfg = mode_cfg
            mask_vars = getattr(mesh_cfg, "wet_mask_vars", None)
            if mask_vars:
                # the wet mask from named variables of this store (an ocean
                # velocity next to an ice velocity that is NaN in open water)
                for nm in mask_vars:
                    if nm not in ds.variables:
                        raise ValueError(
                            f"healpix store {path!r} (mesh.meshpath): "
                            f"mesh.wet_mask_vars names {nm!r}, which it does not "
                            f"hold (present: {sorted(ds.data_vars)[:12]})")
                u_name = mask_vars[0]
                v_name = mask_vars[1] if len(mask_vars) > 1 else None
            else:
                u_name = _first(ds, _U_ALIASES,
                                getattr(cfg, "var_u", None) if cfg else None)
                # soft: v may live in its own store (data.ncinput_v), where
                # mode.var_v names it; the run's prepare hook refuses a v that
                # resolves nowhere
                v_name = _first_soft(ds, _V_ALIASES,
                                     getattr(cfg, "var_v", None) if cfg else None)
            if u_name is None:
                raise KeyError(
                    f"healpix store {path!r}: no u/v variable found "
                    f"(looked for {_U_ALIASES} / {_V_ALIASES}, plus any "
                    f"mode.var_u/var_v override; present: "
                    f"{sorted(ds.data_vars)[:12]}…).  Point mesh.meshpath "
                    "at the store that carries the velocities.")

            # wet mask = finite u AND v at t=0 on the TRACKED level
            # (mode.sigma_layer; surface by default) — masks are static in
            # time by product convention; families can differ per variable
            # (eta NaNs at u-wet coastal cells are zeroed at read).  Land
            # is assumed NaN-encoded (ng5/CMIP convention); a deptho-like
            # variable additionally refines the mask below.  Without v in
            # this store: finite u alone.
            u0 = ds[u_name]
            if "time" in u0.dims:
                u0 = u0.isel(time=0)
            u0s = np.asarray(_pick_level(u0, cfg).values,
                             dtype=np.float64).reshape(-1)
            v0s = None
            if v_name is not None:
                v0 = ds[v_name]
                if "time" in v0.dims:
                    v0 = v0.isel(time=0)
                v0s = np.asarray(_pick_level(v0, cfg).values,
                                 dtype=np.float64).reshape(-1)
            npix = int(hp.nside2npix(nside))

            # Regional EXTRACT (utils/extract_healpix_region.py): the cell
            # axis holds only a pixel subset; ``healpix_index`` carries the
            # source NEST ids (sorted).  Extracts are NEST-canonical.
            sub_idx = None
            if "healpix_index" in ds.variables:
                hi = ds["healpix_index"]
                # the cell axis is the LAST dim of the velocity variable
                # (the layout convention of every healpix product seen);
                # membership of ANY u-dim would accept healpix_index(time)
                if hi.ndim != 1 or hi.dims[0] != ds[u_name].dims[-1]:
                    raise ValueError(
                        f"healpix extract {path!r}: healpix_index must be "
                        f"1-D on the velocity CELL dim "
                        f"{ds[u_name].dims[-1]!r} (got dims {hi.dims}).")
                sub_idx = np.asarray(hi.values, dtype=np.int64).reshape(-1)
                if order != "nest":
                    raise ValueError(
                        f"healpix extract {path!r} declares ordering "
                        f"{order!r} — extracts are NEST-canonical by "
                        "construction; re-extract with the current tool.")
                if (sub_idx.size == 0
                        or sub_idx[0] < 0 or sub_idx[-1] >= npix
                        or (sub_idx.size > 1
                            and np.any(np.diff(sub_idx) <= 0))):
                    raise ValueError(
                        f"healpix extract {path!r}: healpix_index must be "
                        "non-empty, strictly increasing NEST ids within "
                        f"[0, npix={npix}).")
            ncells = int(sub_idx.size) if sub_idx is not None else npix
            if u0s.size != ncells:
                raise ValueError(
                    f"healpix store {path!r}: {u_name!r} has {u0s.size} "
                    f"cells, expected {ncells} (npix for nside {nside}, "
                    "or the healpix_index length of an extract) — the "
                    "store and the mesh zoom/extract disagree.")
            if v0s is not None:
                wet_cells = np.isfinite(u0s) & np.isfinite(v0s)
            else:
                wet_cells = np.isfinite(u0s)
            if sub_idx is not None:
                wet = np.zeros(npix, dtype=bool)
                wet[sub_idx] = wet_cells
            else:
                wet = wet_cells

            bbox = getattr(mesh_cfg, "crop_bbox", None)
            if bbox is not None:
                # composes with an extract (a further crop of the sector)
                wet &= _bbox_wet_mask(hp, nside, order, bbox)

            # u/v data prefix for depth-linear runs (mode.uv_vertical): the
            # leading finite u count of every store column at t=0, read
            # BEFORE the bathymetry choice below — a deptho deeper than the
            # u prefix would otherwise point the depth-linear table at a
            # slot the reader zeroes.  Mapped to mesh-node order once the
            # mesh exists; declared for 3-D dual-geometry meshes of
            # depth-linear runs only (a mode_cfg with Fdrift3D and
            # uv_vertical "linear": a 2-D or a layer load, or one without
            # mode_cfg, never pays this extra read of the first record, and
            # read_velocities refuses a depth-linear run on such a mesh).
            nfin_u = None
            lev_dim_u = _vertical_dim(u0, u_name)
            if (lev_dim_u is not None
                    and (getattr(mesh_cfg, "healpix_geometry", "dual")
                         or "dual") == "dual"
                    and cfg is not None and getattr(cfg, "Fdrift3D", False)
                    and getattr(cfg, "uv_vertical", "layer") == "linear"):
                nfin_u = _finite_prefix_per_cell(u0, lev_dim_u)

            # bathymetry: a depth variable if the product carries one, else
            # deepest-finite-level x mesh.levels (finite-prefix columns),
            # else zeros (fine for 2-D; beaching depth criteria need one).
            levels = _resolve_levels(getattr(mesh_cfg, "levels", None))
            if _LEVELS_VAR in ds.variables:
                # an extract carries its interface table (self-contained)
                store_lev = np.abs(np.asarray(
                    ds[_LEVELS_VAR].values, dtype=np.float64)).reshape(-1)
                if levels is not None and not np.array_equal(levels,
                                                             store_lev):
                    raise ValueError(
                        f"healpix store {path!r} carries an interface "
                        f"table ({store_lev.size} levels) that conflicts "
                        "with mesh.levels — drop the config key or "
                        "re-extract.")
                levels = store_lev
            if (cfg is not None and getattr(cfg, "Fdrift3D", False)
                    and levels is None):
                raise ValueError(
                    "healpix 3-D mode needs the vertical interface depths: "
                    "set mesh.levels (a FESOM aux3d.out path or an inline "
                    "list of metres) — GRIB level axes carry only indices.")
            dep = None
            bed_stepped = False
            d_name = _first(ds, _DEPTH_ALIASES)
            if d_name is not None:
                dd = ds[d_name]
                if "time" in dd.dims:
                    dd = dd.isel(time=0)
                extra = [d for d in dd.dims
                         if int(dd.sizes[d]) != ncells
                         and int(dd.sizes[d]) != 1]
                if extra:
                    raise ValueError(
                        f"healpix store {path!r}: depth variable "
                        f"{d_name!r} carries non-cell dims {extra} — a "
                        "bathymetry must be a per-cell 1-D field.")
                dep = np.abs(np.nan_to_num(
                    np.asarray(dd.values, dtype=np.float64),
                    nan=0.0)).reshape(-1)
                if dep.size != ncells:
                    raise ValueError(
                        f"healpix store {path!r}: depth variable "
                        f"{d_name!r} has {dep.size} cells, expected "
                        f"{ncells}.")
                if sub_idx is not None:
                    full = np.zeros(npix, dtype=np.float64)
                    full[sub_idx] = dep
                    dep = full
                # docs/healpix.md §4: a real bathymetry refines the wet mask — a
                # sentinel-filled land (non-NaN u) is still excluded
                wet &= dep > 0.0
            elif levels is not None:
                lev_dim = _vertical_dim(u0, u_name)
                if lev_dim is not None:
                    # finite-prefix column length, reduced over the NAMED
                    # level dim (axis order varies between products)
                    nfin = np.isfinite(u0).sum(dim=lev_dim).values
                    nfin = np.minimum(nfin.reshape(-1), levels.size - 1)
                    dep = levels[nfin]
                    bed_stepped = True
                    if sub_idx is not None:
                        full = np.zeros(npix, dtype=np.float64)
                        full[sub_idx] = dep
                        dep = full

            geometry = getattr(mesh_cfg, "healpix_geometry", "dual") or "dual"
            if geometry not in ("dual", "pixel"):
                raise ValueError(
                    f"mesh.healpix_geometry: unknown value {geometry!r} "
                    "(use 'dual' or 'pixel')")
            if geometry == "pixel":
                if mode_cfg is not None and getattr(mode_cfg, "Fdrift3D",
                                                    False):
                    raise NotImplementedError(
                        "mesh.healpix_geometry='pixel' is 2-D only in v1 "
                        "(w/eta/scalars live at pixel CENTRES; the "
                        "corner-node aggregation the 3-D kernels need is "
                        "staged) — use the default 'dual' geometry for "
                        "3-D runs.")
                mesh = build_healpix_pixel_mesh(
                    nside, order=order, wet_mask=wet, depth=dep,
                    z_levels=levels, name="healpix_pixel",
                    r_earth=getattr(mesh_cfg, "r_earth", None))
                carrier_pix = mesh._healpix_elem_pix
            else:
                mesh = build_healpix_dual_mesh(
                    nside, order=order, wet_mask=wet, depth=dep,
                    z_levels=levels, name="healpix",
                    r_earth=getattr(mesh_cfg, "r_earth", None))
                carrier_pix = mesh._healpix_node_pix
            # store-order index for data compaction (carrier -> position
            # on the STORE's cell axis; carrier pixels are always NEST:
            # nodes for the dual mapping, elements for the pixel mapping)
            if sub_idx is not None:
                # extract: position within the (sorted) healpix_index —
                # every carrier pixel is in the subset by construction of
                # the wet-mask scatter; VERIFY anyway (defense against a
                # store whose index disagrees with its own data ordering)
                pos = np.searchsorted(sub_idx, carrier_pix)
                if (np.any(pos >= sub_idx.size)
                        or np.any(sub_idx[np.minimum(pos, sub_idx.size - 1)]
                                  != carrier_pix)):
                    raise ValueError(
                        f"healpix extract {path!r}: mesh carrier pixels "
                        "are not all present in healpix_index — the "
                        "extract is internally inconsistent.")
                mesh._healpix_data_idx = pos
            elif order == "ring":
                mesh._healpix_data_idx = hp.nest2ring(nside, carrier_pix)
            else:
                mesh._healpix_data_idx = carrier_pix
            mesh._healpix_data_order = order
            mesh._healpix_data_ncells = ncells
            if sub_idx is not None:
                mesh.metadata["mesh_cut"] = "a regional extract (healpix_index)"
            elif bbox is not None:
                mesh.metadata["mesh_cut"] = "mesh.crop_bbox"
            if bed_stepped:
                mesh.metadata["bed_stepped"] = True
            if mask_vars:
                mesh.metadata["healpix_meshpath"] = path
                mesh.metadata["healpix_wet_mask_vars"] = list(mask_vars)
            elif v_name is None:
                mesh.metadata["healpix_wet_mask"] = "u"
            if (nfin_u is not None and geometry == "dual"
                    and nfin_u.size == ncells):
                # mesh-node order through the same store index the data
                # compaction uses; -1 = no u in the column (never on a mesh
                # node: land is dropped by the wet mask)
                mesh.metadata["uv_data_last"] = (
                    nfin_u[mesh._healpix_data_idx] - 1).astype(np.int32)
        finally:
            ds.close()
        HealpixReader._apply_rotation(mesh, mesh_cfg)
        return mesh

    @staticmethod
    def _apply_rotation(mesh, mesh_cfg):
        """Rotate the (geographic) dual mesh into a pole-safe frame.

        HEALPix is NOT a model-native rotated grid (the fesom2 case) —
        the remap carries geographic east/north components on a global
        pixel grid — so rotation here is a pure runtime transform:
        per-node tangent vector factors from the GEOGRAPHIC pixel
        centres (exact ``rotate_vectors`` machinery), then nodes and
        element centres rotated AS POINTS, then the search structures
        REBUILT on the rotated coordinates (the grid hash built during
        the mesh construction indexed the geographic chart).  Topology
        and pixel ids never change.

        The rotated frame has its own two poles, and wherever they land
        the polar pathologies move THERE — so this GUARDS the dangerous
        configurations instead of silently degrading:

        * a wet element straddling a rotated pole (wrapped-lon span
          > 180° in the rotated chart) would get a lying containment
          chart → hard ``ValueError`` (pick angles whose poles land on
          land, as the FESOM2 defaults do: Greenland / East Antarctica —
          measured on the CORE2 twin, wet nodes stay below |rotated
          lat| 85.3°);
        * wet nodes above 88° rotated latitude → one-time
          ``RuntimeWarning`` (grid-hash cold-anchor degradation zone).
        """
        rotation = getattr(mesh_cfg, "rotation", None)
        if rotation is None:
            return
        from ..core.rotation import (FESOM2_ANGLES, euler_matrix,
                                     rotate_lonlat, rotate_vectors)
        if isinstance(rotation, str):
            if rotation != "fesom2":
                raise ValueError(
                    f"mesh.rotation: unknown preset {rotation!r} "
                    "(use 'fesom2', a 3-list of Euler angles, or null).")
            angles = FESOM2_ANGLES
        else:
            try:
                angles = tuple(float(a) for a in rotation)
            except TypeError:
                raise ValueError(
                    f"mesh.rotation must be 'fesom2', a 3-list of Euler "
                    f"angles, or null — got {rotation!r}") from None
            if len(angles) != 3:
                raise ValueError(
                    f"mesh.rotation must be 3 Euler angles, got {rotation!r}")
        R = euler_matrix(*angles)

        lon_g, lat_g = mesh.nodes_lon, mesh.nodes_lat
        rlon, rlat = rotate_lonlat(lon_g, lat_g, R)

        # -- guards on the ROTATED geometry (the pathology moved there) --
        en = mesh.elem_nodes
        vmask = en >= 0
        safe = np.where(vmask, en, en[:, [0]])
        lf = rlon[safe]
        d = ((lf - lf[:, [0]] + 180.0) % 360.0) - 180.0
        span = (np.where(vmask, d, 0.0).max(axis=1)
                - np.where(vmask, d, 0.0).min(axis=1))
        if (span > 180.0).any():
            from ..core.rotation import unrotate_lonlat
            pl, pb = unrotate_lonlat(np.array([0.0, 0.0]),
                                     np.array([90.0, -90.0]), R)
            raise ValueError(
                f"mesh.rotation {angles}: {(span > 180.0).sum()} wet "
                "element(s) straddle a rotated pole — their containment "
                "chart would misbehave. These angles put the rotated "
                f"poles at geographic ({pl[0]:.1f}, {pb[0]:.1f}) and "
                f"({pl[1]:.1f}, {pb[1]:.1f}); choose angles whose poles "
                "fall on DRY land (the 'fesom2' preset: Greenland / "
                "East Antarctica).")
        hi = np.abs(rlat) > 88.0
        if hi.any():
            _warn_once(("rot-near-pole", angles),
                       f"healpix reader: {int(hi.sum())} wet node(s) sit "
                       f"above 88 deg ROTATED latitude under "
                       f"mesh.rotation {angles} — nearest-node search "
                       "degrades there (the polar caveat moved to the "
                       "rotated poles).")

        # -- vector factors FIRST (need the geographic carriers) --
        c_node, s_node = rotate_vectors(
            np.ones_like(lon_g), np.zeros_like(lon_g), lon_g, lat_g, R)
        mesh._vec_rot_factors = {"node": (c_node, s_node)}
        if mesh.metadata.get("healpix_geometry") == "pixel":
            # pixel geometry: u/v ride the ELEMENTS (pixel centres) —
            # factors from the GEOGRAPHIC element centres, before the
            # point rotation below overwrites them.
            ce_lon, ce_lat = mesh.elem_center_lon, mesh.elem_center_lat
            c_el, s_el = rotate_vectors(
                np.ones_like(ce_lon), np.zeros_like(ce_lon),
                ce_lon, ce_lat, R)
            mesh._vec_rot_factors["element"] = (c_el, s_el)

        # -- rotate stored coordinates as points, rebuild search --
        mesh.nodes_lon, mesh.nodes_lat = rlon, rlat
        mesh.elem_center_lon, mesh.elem_center_lat = rotate_lonlat(
            mesh.elem_center_lon, mesh.elem_center_lat, R)
        mesh.rotation_angles = angles
        if mesh.metadata.get("healpix_geometry") == "pixel":
            # the polar-degeneracy list was computed on the GEOGRAPHIC
            # chart; recompute it on the rotated one (with poles on land
            # it is normally empty) so the metadata never goes stale.
            pol = np.abs(mesh.nodes_lat) > _POLE_CORNER_LAT
            mesh.metadata["healpix_polar_degenerate"] = np.flatnonzero(
                pol[mesh.elem_nodes].any(axis=1)).astype(np.int64)
        build_search(mesh)          # grid hash indexed the geo chart
        mesh._node_tree = None      # lazy KD rebuilds on the new coords
        # NO convexity re-validation: find_nonconvex_quads projects via
        # 3-D unit vectors onto the tangent plane at the centroid —
        # exactly rotation-invariant (review-verified), and the pass
        # dominates build memory at high zoom (~9 s / 1.2 GB at nside
        # 1024).  The builder already validated the same geometry.
        print(f"    rotated frame: alpha/beta/gamma = {angles} "
              "(pole-safe)")

    @staticmethod
    def open_dataset(path, v_path=None, w_path=None, mode_cfg=None,
                     eta_path=None, scalar_paths=None, scalar_names=None):
        """Open the velocity store; attach ssh from a second store if needed,
        and v, w and the sampled scalars from their own stores when given.

        ``eta_path`` (config ``data.ncinput_eta``) points at the store
        carrying ssh when the velocity store lacks it (the ng5 recipe);
        unset, a ``3D``→``2D`` filename sibling is tried automatically.

        ``path`` (``data.ncinput``) is u's store, the main store.
        ``v_path`` / ``w_path`` (``data.ncinput_v`` / ``ncinput_w``, one
        store each) hold v / w; ``scalar_paths`` (``data.ncinput_scalars``:
        one store or a list) are searched for ``scalar_names``, the names
        the run reads as scalars (``mode.sample_vars`` with the names
        ``statistics.variables`` adds, the beaching dry mask).  Each separate store is checked against the main store and
        its variable joined (:func:`_join_separate_stores`).  w is not
        opened in a 2-D run (one warning); scalar stores without names are
        not opened (one warning).  Without any of them the dataset is
        exactly the one of the main store (+ eta).
        """
        v_path = _one_store(v_path, "data.ncinput_v")
        w_path = _one_store(w_path, "data.ncinput_w")
        scalar_paths = _scalar_store_list(scalar_paths)
        scalar_names = list(dict.fromkeys(str(n) for n in
                                          (scalar_names or [])))
        if (w_path and mode_cfg is not None
                and not getattr(mode_cfg, "Fdrift3D", False)):
            _warn_once(("unused-w", w_path),
                       "healpix reader: data.ncinput_w is not used in a 2-D "
                       "run")
            w_path = None
        if scalar_paths and not scalar_names:
            _warn_once(("unused-scalars", tuple(scalar_paths)),
                       "healpix reader: data.ncinput_scalars is set, but the "
                       "run reads no scalar (no mode.sample_vars, no "
                       "statistics.variables, no beaching.dry_mask_var) — the "
                       "scalar stores are not opened")
            scalar_paths = []
        ds, stores, eta_source = HealpixReader._open_main(path, mode_cfg,
                                                          eta_path)
        if not (v_path or w_path or scalar_paths):
            return ds
        return _join_separate_stores(
            ds, v_path, w_path, scalar_paths, scalar_names, mode_cfg,
            main_path=path, stores=stores, eta_source=eta_source)

    @staticmethod
    def _open_main(path, mode_cfg, eta_path):
        """The main store with ssh attached from the eta store when needed:
        ``(dataset, stores opened, (eta name, eta path) or None)``."""
        ds = _open_healpix_store(path)
        cfg = mode_cfg
        var_eta = getattr(cfg, "var_eta", None) if cfg else None
        # SOFT probe of the main store: a set-but-absent var_eta means
        # "look in the eta store" (the two-store recipe), not KeyError.
        eta_name = _first_soft(ds, _ETA_ALIASES, var_eta)
        if eta_name is not None:
            return ds, [ds], None
        eta_p = eta_path or _derive_eta_sibling(path)
        if eta_p is None:
            if var_eta:
                raise KeyError(
                    f"healpix reader: mode.var_eta={var_eta!r} is not in "
                    f"the store and no eta store was found "
                    "(data.ncinput_eta unset, no 2D filename sibling).")
            _warn_once(("no-eta", str(path)),
                       "healpix reader: no ssh variable in the store and no "
                       "eta store found (data.ncinput_eta unset, no 2D "
                       "sibling) — eta = 0 for the whole run.")
            return ds, [ds], None
        ds_eta = _open_healpix_store(eta_p)
        try:
            eta_name = _first(ds_eta, _ETA_ALIASES,
                              getattr(cfg, "var_eta", None) if cfg else None)
            if eta_name is None:
                raise KeyError(
                    f"healpix reader: eta store {eta_p!r} has no ssh "
                    f"variable (looked for {_ETA_ALIASES}; present: "
                    f"{sorted(ds_eta.data_vars)[:12]}…).")
            _validate_time_axes_match(ds, ds_eta, f"eta store {eta_p!r}")
        except Exception:
            ds_eta.close()
            ds.close()
            raise
        # On success BOTH stores stay open deliberately: the returned
        # dataset reads the assigned eta variable lazily from ds_eta's
        # backing store for the whole run (xarray's file manager owns the
        # handles; closing the returned ds releases its own store only).
        return (ds.assign({eta_name: ds_eta[eta_name]}), [ds, ds_eta],
                (eta_name, str(eta_p)))

    @staticmethod
    def velocity_variables(ds, mode_cfg) -> tuple:
        """The names of u, v and w in ``ds`` (:mod:`kelp.readers._velocities`)."""
        return tuple(_first_soft(ds, names, getattr(mode_cfg, key, None)) for names, key in (
            (_U_ALIASES, "var_u"), (_V_ALIASES, "var_v"), (_W_ALIASES, "var_w")))

    @staticmethod
    def probe_uv_layout(ds, mode_cfg=None, mesh=None) -> str:
        # Layout follows the mesh mapping: dual geometry carries pixel
        # centres as NODES (run needs uv_interp: barycentric); pixel
        # geometry carries them as ELEMENTS (the fused leastsq kernels
        # apply).  Surfacing this lets run_tracking fail fast before the
        # writer exists.
        if (mesh is not None and getattr(mesh, "metadata", None)
                and mesh.metadata.get("healpix_geometry") == "pixel"):
            return "element"
        return "node"

    @staticmethod
    def ice_read_kwargs(*, conc_var: str, floor: float, scale: float,
                        thick_var: Optional[str] = None, thick_is_volume: bool = False) -> dict:
        """The keywords of :meth:`read_velocities` in a pure-ice run."""
        return {"ice": IceReadArgs(conc_var=conc_var, floor=floor, scale=scale, thick_var=thick_var)}

    @staticmethod
    def prepare(mesh, ds, *, mode_cfg=None) -> None:
        """Check u, v and w of a 3-D run against the interface table, at
        the dataset's first record — the reader hook of
        ``readers._prepare_dataset``, which ``run_tracking`` calls before
        any output file exists, each realization at its entry and ``kelp
        info`` once, with the run's mode.

        Check only: changes neither ``mesh`` nor ``ds``.  Returns at once
        without a mode (``mode_cfg`` None: a caller that passes none checks
        nothing new).  With a mode, u and v must resolve (``_uv_names``, the
        ``KeyError`` of ``read_velocities``) — in 2-D too, so a v that is in
        no store of the run (``mesh.meshpath`` without v, no
        ``data.ncinput_v``) is refused before any output; then it returns
        in a 2-D run and on the pixel geometry (2-D only).
        Else, in this order (w left out under ``mode.w_source: zero``): a
        mesh with fewer than 2 interfaces; u, v and
        w resolved as ``read_velocities`` resolves them (the same
        ``KeyError``); record 0 of each with one vertical dim and the
        mesh's cell count (:func:`_level_structure`); the length of the
        level axis of w, then u, then v against the FULL table
        (:func:`_level_rule`, M-W / M-L; on an old extract cut without a
        table its first M interfaces, :func:`_full_table`, which refuses a
        run that keeps more); the depths a separate store carries against
        that table (:func:`_check_store_tables`, in 2-D too); for u and v on
        K entries, the
        K-th plane at the tracked node columns, which must be empty (M-P)
        — on an old extract (:func:`_is_old_extract`) data there gives
        the W-OLD warning instead (once per process, store and names): the
        reads take such a variable as K-1 layers.  Cost: at most one plane
        of u and one of v.
        Scalars are checked where they are read (the probes of a run).

        First of all, with a mode or without: the FESOM2 vector-frame rule
        (:func:`kelp.readers.check_fesom_frame`) on the main store's global
        attributes — a store remapped from FESOM2 output keeps them, so
        one whose vectors are in the model's rotated frame is refused; a
        store without them (DestinE) passes.  A separate v store is checked
        where it is joined (``open_dataset``).

        Then, with a mode or without, on a mesh whose wet mask came from
        ``mesh.wet_mask_vars`` (another store than the data): the data
        store's nside and ordering (its ``crs``) and cell count must equal
        the wet-mask store's (:func:`_check_wet_mask_grid`).
        """
        check_fesom_frame(ds.attrs, str(ds.encoding.get("source")
                                        or "the main store (data.ncinput)"))
        if (getattr(mesh, "metadata", None) or {}).get("healpix_wet_mask_vars"):
            _check_wet_mask_grid(mesh, ds, mode_cfg)
        if mode_cfg is None:
            return
        _uv_names(ds, mode_cfg)
        # the whole table, also where mode.max_levels keeps one interface of it
        full = _full_table(mesh, ds if getattr(mode_cfg, "Fdrift3D", False) else None)
        if int(full.size) >= 2:
            _check_store_tables(ds, mesh, full)
        if not getattr(mode_cfg, "Fdrift3D", False):
            return
        if (getattr(mesh, "metadata", None)
                and mesh.metadata.get("healpix_geometry") == "pixel"):
            return
        if int(mesh.sigma.size) < 2:
            raise ValueError(_FEW_INTERFACES)
        u_name, v_name = _uv_names(ds, mode_cfg)
        w_names = () if no_water_w(mode_cfg) else (_w_name(ds, mode_cfg),)
        first = {}                            # name -> (record 0, level dim)
        for nm in (u_name, v_name, *w_names):
            da = ds[nm]
            if "time" in da.dims:
                da = da.isel(time=0)
            first[nm] = (da, _level_structure(da, mesh, nm, ds=ds)[0])
        table = _table_label(ds)
        # w first: a table one interface short is reported as M-W
        for nm in w_names:
            _level_rule(*first[nm], mesh, nm, "interfaces", table=table, ds=ds)
        on_k = [nm for nm in (u_name, v_name)
                if _level_rule(*first[nm], mesh, nm, "layers", table=table,
                               ds=ds)]
        old = _is_old_extract(ds)
        with_data = []
        for nm in on_k:
            da, lev_dim = first[nm]
            plane = np.asarray(
                da.isel({lev_dim: int(da.sizes[lev_dim]) - 1}).values,
                dtype=np.float64).reshape(-1)
            m = _last_plane_count(plane, mesh)
            if not m:
                continue
            if not old:
                _refuse_last_plane(nm, lev_dim, m, mesh, table=table,
                                   record=_record_label(ds, 0), ds=ds)
            with_data.append(nm)
        if with_data:
            _warn_old_extract(ds, mesh, with_data)

    @staticmethod
    def check_var_az(mesh, ds, var_az: str, records: Sequence[int], mode_cfg=None) -> None:
        """Refuse a field of the vertical diffusivity the reader cannot take: not on the
        interfaces (:func:`_check_az_axis`, :func:`_refuse_padded_az`), or missing in the water at
        one of the starting ``records`` (:func:`_check_az_plane`, :func:`_check_az_below`), which are read.

        Warns
        -----
        RuntimeWarning
            The variable is a viscosity by its name or its attributes; a few columns without it.
        """
        lev_dim = _check_az_axis(ds, mesh, var_az)
        attrs = ds[var_az].attrs
        about = f"{var_az} {attrs.get('long_name', '')} {attrs.get('standard_name', '')}".lower()
        if "viscosity" in about or "momentum" in about:
            warnings.warn(f"numerics.diffusion.var_az: {var_az} is a viscosity, the mixing of "
                          "momentum. Particles are mixed like salt and heat: take the diffusivity "
                          "of a tracer where the store holds one", RuntimeWarning, stacklevel=2)
        for record in dict.fromkeys(records):
            az = _compact_3d(_record(ds[var_az], record), mesh, var_az, int(mesh.sigma.size), family="interfaces",
                             table=_table_label(ds), record=_record_label(ds, record), ds=ds)
            _check_az_plane(az[1], ds, mesh, var_az, record)
            _check_az_below(az, ds, mesh, var_az, record)
        _refuse_padded_az(ds, mesh, var_az, lev_dim, mode_cfg, records[0])

    @staticmethod
    def _read_az(ds, timestep, mesh, name) -> np.ndarray:
        """The vertical diffusivity ``name`` (m2/s), ``(K, N)`` float64 at the interfaces of the run
        and the nodes.  A missing value, below the bed or at the surface, is 0: no mixing."""
        _check_az_axis(ds, mesh, name)
        az = _compact_3d(_record(ds[name], timestep), mesh, name, int(mesh.sigma.size),
                         family="interfaces", table=_table_label(ds),
                         record=_record_label(ds, timestep), ds=ds)
        _check_az_plane(az[1], ds, mesh, name, timestep)
        _zero_nonfinite_inplace(az)
        return az

    @staticmethod
    def _read_kh_pixels(ds, timestep, mesh, diffusion, cfg):
        """Pixel-space Kh fields for em/m1 → compacted NODE arrays.

        The shared ``_read_kh_fields`` helper detects layout by array
        SIZE, which cannot work here: healpix stores carry variables on
        the FULL pixel space (``value``/``cell`` = npix), not the
        compacted wet-node count — so Kh takes the same compaction path
        as u/v/eta.  Returns ``(kh_x, kh_y, "node")`` or ``None`` (no
        diffusion / disabled / variables absent — absent
        mirrors fesom2: the split_rk kick then raises its own clear
        ValueError).  Non-finite Kh at wet nodes (mask drift between the
        Kh family and the t=0 u∧v mask) is zeroed with a one-time
        warning — NOTE the zero is not local: it enters the LSQ plane
        fit of every 1-ring touching that node, pulling the interpolated
        Kh down by ~1/ring_size and adding a spurious outward ∂K drift
        there (review-measured −11% on the neighbours) — acceptable for
        isolated drift cells, but a large bad fraction means the wrong
        store.  Negative Kh is rejected (same contract as the shared
        ``_read_kh_fields``: a negative diffusivity silently drops the
        noise while the Itô drift keeps acting).
        """
        from . import _resolve_kh_var_name, _DEFAULT_KH_X_NAMES, \
            _DEFAULT_KH_Y_NAMES
        if (diffusion is None or not getattr(diffusion, "enabled", False)
                or getattr(diffusion, "scheme", None) == "hastings1970"):     # its one field is var_kh
            return None
        name_x = _resolve_kh_var_name(
            ds, getattr(diffusion, "var_kh_zonal", None),
            _DEFAULT_KH_X_NAMES)
        name_y = _resolve_kh_var_name(
            ds, getattr(diffusion, "var_kh_meridional", None),
            _DEFAULT_KH_Y_NAMES)
        if name_x is None or name_y is None:
            return None
        out = []
        for nm in (name_x, name_y):
            da = ds[nm]
            if "time" in da.dims:
                da = da.isel(time=timestep)
            arr = _compact_to_nodes(da, mesh, nm, cfg)
            # NaN = mask drift (zero + warn); ±Inf is NOT drift — it is
            # a broken field and must not slip past the sign check
            # below by being zeroed first (round-2 review).
            if np.isinf(arr).any():
                raise ValueError(
                    f"healpix reader: Kh field {nm!r} contains "
                    "±Inf values — broken store, not mask drift.")
            bad = np.isnan(arr)
            if bad.any():
                _warn_once(("nan-kh", nm),
                           f"healpix reader: {int(bad.sum())} wet "
                           f"node(s) carry non-finite Kh ({nm!r}) — "
                           "zeroed (this also perturbs the Kh stencil "
                           "of the surrounding 1-rings; see docs).")
                arr = np.nan_to_num(arr, nan=0.0)
            if (arr < 0).any():
                raise ValueError(
                    f"healpix reader: Kh fields must be non-negative; "
                    f"min({nm!r}) = {float(arr.min())} (a negative "
                    "diffusivity silently drops the noise term while "
                    "the Ito drift keeps acting).")
            arr = arr.astype(np.float64, copy=False)
            out.append(arr if (factor := kh_factor(diffusion)) == 1.0 else arr * factor)
        if (getattr(mesh, "rotation_angles", None) is not None
                and not np.array_equal(out[0], out[1])):
            _warn_once(
                ("aniso-kh-rot", name_x, name_y,
                 tuple(mesh.rotation_angles)),
                f"healpix reader: ANISOTROPIC Kh ({name_x!r} != "
                f"{name_y!r}) under mesh.rotation — the pair is applied "
                "along the ROTATED axes, not geographic east/north (the "
                "diffusion ellipse turns with the frame). Use isotropic "
                "Kh (equal fields) under rotation; see "
                "docs/coordinate_frame.md §3.")
        return out[0], out[1], "node"

    @staticmethod
    def read_velocities(ds, timestep, mesh, mode_cfg=None, diffusion=None,
                        sample_vars=None, velocity_float32=False,
                        ice: Optional[IceReadArgs] = None):
        """The velocity field of record ``timestep`` on the mesh nodes (or
        elements on the pixel geometry), with eta, w in 3-D, the scalars
        ``sample_vars``, spatial Kh and, where the vertical kick of a 3-D run
        reads a field, ``diffusion.var_az`` (:meth:`_read_az`).

        ``ice`` (:class:`IceReadArgs`, a pure-ice run; 2-D dual geometry
        only): the concentration ``ice.conc_var`` of the record is read first
        (open water allowed: no joined-store refusal, one warning when it
        has no finite value) and reused for the scalars; the 5 % non-finite
        guard counts non-finite u or v only over the nodes whose
        concentration is finite with ``A * scale >= floor`` (fraction 0 when
        there are none); v is not checked by the joined-store rule (the
        guard covers it); non-finite u and v are left as they are (the
        masked interpolation drops such nodes).  Without ``ice`` every rule
        is as before.
        """
        from ..core.io import VelocityField

        cfg = mode_cfg
        is_3d = cfg is not None and getattr(cfg, "Fdrift3D", False)
        conc = None
        if ice is not None:
            if is_3d:
                raise ValueError("healpix reader: the pure-ice read (ice=...) is 2-D only")
            conc = HealpixReader._read_scalars(
                ds, timestep, mesh, [ice.conc_var], cfg, per_step=True,
                open_water_ok=(ice.conc_var,))[ice.conc_var]
        geometry = (mesh.metadata.get("healpix_geometry", "dual")
                    if getattr(mesh, "metadata", None) else "dual")
        if geometry == "pixel":
            # v1 scope guards (load_mesh already blocks 3-D; this is the
            # direct-caller backstop).
            if is_3d:
                raise NotImplementedError(
                    "healpix pixel geometry is 2-D only in v1")
            if sample_vars:
                raise NotImplementedError(
                    "healpix pixel geometry v1 does not support sampled "
                    "scalars (mode.sample_vars, statistics.variables; they "
                    "live at pixel centres; the corner-node sampling path is "
                    "staged) — use the dual geometry for T/S sampling.")
            if (diffusion is not None
                    and getattr(diffusion, "enabled", False)
                    and getattr(diffusion, "scheme", "uniform")
                    in ("em", "m1")):
                # early + variable-independent: fail before any Kh read
                # (and before run_tracking creates a writer).
                raise NotImplementedError(
                    "healpix pixel geometry v1 does not support spatial "
                    "Kh fields (em/m1 diffusion) — Kh compaction targets "
                    "pixel centres, which are elements here; use the "
                    "dual geometry or uniform Kh.")
        u_name, v_name = _uv_names(ds, cfg)

        w = None
        if is_3d:
            # mesh.sigma = K interfaces (run_tracking has already applied
            # mode.max_levels to it) => read K-1 u/v layers + K w levels.
            # ng5: the store's level axis has K entries for u/v too — the
            # deepest is all-NaN padding and is dropped by the K-1 slice.
            k_ifc = int(mesh.sigma.size)
            if k_ifc < 2:
                raise ValueError(_FEW_INTERFACES)
            # every level axis is checked against the FULL interface table
            # (mesh.metadata["sigma_full"] under a max_levels cut); w
            # FIRST, so a table one interface short is reported as such
            # and not as a layer variable with one entry too many
            table = _table_label(ds)
            record = _record_label(ds, timestep)
            # wo sits ON the K interfaces (verified on ng5: 70 data
            # levels vs u's 69, surface interface ~ 0).  Positive UP like
            # the FESOM2 w it comes from (ng5 avg_wo = "Time-mean upward
            # sea water velocity", +2e-5 m/s at 50 m in the equatorial
            # Pacific; the CORE2 twins are remapped FESOM2 w) -> negated
            # into the tracker's positive-down depth rate.
            if no_water_w(cfg):
                w = np.zeros((k_ifc, mesh.n_nodes))
            else:
                w_name = _w_name(ds, cfg)
                w = _compact_3d(ds[w_name].isel(time=timestep), mesh, w_name,
                                k_ifc, check_prefix=True, family="interfaces",
                                table=table, record=record, ds=ds)
                # a w store written for part of the period has empty records,
                # which the zeroing below would turn into w = 0
                _refuse_empty_joined(ds, w_name, w, record)
                if resolve_w_sign(ds[w_name], cfg, "up") < 0.0:
                    np.negative(w, out=w)
            # an old extract's K-th layer plane holds the real layer below
            # its deepest interface: not read (the W-OLD warning comes
            # from prepare); on every other store it must be empty
            last = "skip" if _is_old_extract(ds) else "refuse"
            u = _compact_3d(ds[u_name].isel(time=timestep), mesh, u_name,
                            k_ifc - 1, check_prefix=True, family="layers",
                            table=table, record=record, last=last, ds=ds)
            v = _compact_3d(ds[v_name].isel(time=timestep), mesh, v_name,
                            k_ifc - 1, check_prefix=True, family="layers",
                            table=table, record=record, last=last, ds=ds)
            _refuse_empty_joined(ds, v_name, v, record)
            surf_bad = ~(np.isfinite(u[0]) & np.isfinite(v[0]))
        else:
            u = _compact_to_nodes(ds[u_name].isel(time=timestep), mesh,
                                  u_name, cfg)
            v = _compact_to_nodes(ds[v_name].isel(time=timestep), mesh,
                                  v_name, cfg)
            if ice is None:
                _refuse_empty_joined(ds, v_name, v, timestep)
            surf_bad = ~(np.isfinite(u) & np.isfinite(v))

        # Rotated frame: the store carries GEOGRAPHIC east/north — apply
        # the per-node tangent map (u' = c·u − s·v, v' = s·u + c·v);
        # (N,) factors broadcast over (K−1, N) in 3-D.  A NaN in EITHER
        # component makes BOTH NaN after the mix, so the per-component
        # zeroing below zeroes the pair as a unit under rotation (in the
        # geographic frame a finite-u/NaN-v cell keeps its finite u —
        # a deliberate frame-dependent difference: mixed components are
        # meaningless once one leg is missing).  The surf_bad
        # conjunction mask is invariant under the mix.  w/eta/scalars
        # are scalars — frame-invariant, untouched.
        vd = np.float32 if velocity_float32 else np.float64
        if w is not None:
            # w skips the rotation mix — drop it to the velocity dtype
            # NOW so its float64 copy is gone before the mix temporaries
            # (values identical to casting at the return; a finite-f8
            # value beyond float32 range would become inf and be zeroed
            # below instead of returned as inf — safer, and impossible
            # for physical velocities)
            w = w.astype(vd, copy=False)
        if (is_3d and geometry == "dual"
                and getattr(cfg, "uv_vertical", "layer") == "linear"):
            # depth-linear layer u/v: validate the RAW record against the
            # depth-point table (bathymetry, kept levels, the declared u
            # prefix) before the zeroing below turns a missing value into
            # data — and before the rotation mix, which makes a NaN in one
            # component NaN in both, so the refusal names the component
            # that carries it; refused naming node, point and record.  The
            # table needs the u prefix that load_mesh declares for a
            # depth-linear mode config only
            if (mesh.metadata or {}).get("uv_data_last") is None:
                raise ValueError(
                    "healpix reader: mode.uv_vertical: linear needs the u "
                    "data prefix (mesh.metadata['uv_data_last']) that "
                    "load_mesh declares for a 3-D mode config with "
                    "uv_vertical: linear; this mesh was loaded without it "
                    "(another mode config, or none) — load the mesh with "
                    "the run's mode config")
            from types import SimpleNamespace
            from ..numerics.vertical_uv import check_depth_linear_record
            check_depth_linear_record(
                SimpleNamespace(u=u, v=v, uv_vertical="layer_linear",
                                uv_layout="node"),
                mesh, record=_record_label(ds, timestep))

        if getattr(mesh, "rotation_angles", None) is not None:
            carrier = "element" if geometry == "pixel" else "node"
            c_n, s_n = mesh._vec_rot_factors[carrier]
            u, v = _rotate_uv_blocked(u, v, c_n, s_n)
        # the mix itself stays float64; u/v drop to the velocity dtype
        # right after it (bit-equal to the historical cast-at-return)
        u = u.astype(vd, copy=False)
        v = v.astype(vd, copy=False)

        if ice is not None:
            # pure ice: open water may be NaN in an ice store, so the guard
            # counts the ice-covered nodes only; nothing is zeroed
            fin = np.isfinite(conc)
            base = fin & (np.where(fin, conc, 0.0) * ice.scale >= ice.floor)
            n_base = int(base.sum())
            n_bad = int((surf_bad & base).sum())
            frac = n_bad / n_base if n_base > 0 else 0.0
            if frac > 0.05:
                raise ValueError(
                    f"healpix reader: {frac:.1%} of wet nodes carry "
                    f"non-finite u/v at timestep {timestep} — this is not "
                    "coastal mask drift; check the store, variable names "
                    "and level selection.  (Pure ice: counted over the "
                    f"{n_base} nodes with {ice.conc_var} at or above the "
                    "floor.)")
            if n_bad:
                _warn_once(("nan-uv-ice", u_name),
                           f"healpix reader: {n_bad} ice-covered node(s) carry "
                           f"non-finite u/v at timestep {timestep} — left "
                           "non-finite (the masked interpolation drops them).")
        elif surf_bad.any():
            # masks are static by convention; a few non-finite wet nodes
            # on the TRACKED (surface) layer mean the t=0-derived mask has
            # drifted — zeroed below.  A LARGE bad fraction is not drift,
            # it is the wrong store/level/variable — fail loud instead of
            # silently tracking on zeros.
            frac = surf_bad.mean()
            if frac > 0.05:
                raise ValueError(
                    f"healpix reader: {frac:.1%} of wet nodes carry "
                    f"non-finite u/v at timestep {timestep} — this is not "
                    "coastal mask drift; check the store, variable names "
                    "and level selection.")
            _warn_once(("nan-uv", u_name),
                       f"healpix reader: {int(surf_bad.sum())} wet node(s) "
                       f"carry non-finite u/v at timestep {timestep} (mask "
                       "drift vs the t=0 wet mask) — zeroed.")
        # zero ALL non-finite velocities: below-bottom levels are NaN in
        # healpix products (finite-prefix columns), and the u- vs w-family
        # bottoms disagree per cell (ng5 remap quirk) — zero flow in the
        # ground is the correct clamped behaviour.  Pure ice: u, v are left
        # as they are (2-D: no w).
        if ice is None:
            _zero_nonfinite_inplace(u)
            _zero_nonfinite_inplace(v)
        if w is not None:
            _zero_nonfinite_inplace(w)

        eta = np.zeros(mesh.n_nodes, dtype=np.float64)
        # soft: eta is optional here — open_dataset already enforced a set
        # var_eta (merged store, or KeyError when nowhere to be found)
        eta_name = _first_soft(ds, _ETA_ALIASES,
                               getattr(cfg, "var_eta", None) if cfg else None)
        if eta_name is not None:
            eta_c = _compact_to_nodes(ds[eta_name].isel(time=timestep),
                                      mesh, eta_name, cfg)
            # eta land masks differ from the u/v family on ~2% coastal
            # cells (element- vs node-sourced remap) -> zero, never NaN.
            eta_c = np.nan_to_num(eta_c, nan=0.0, posinf=0.0, neginf=0.0)
            if geometry == "pixel":
                # ssh compacts at pixel CENTRES (= elements); the
                # VelocityField contract wants node-based eta -> mean over
                # the incident wet pixels at every corner node.
                acc = np.zeros(mesh.n_nodes, dtype=np.float64)
                cnt = np.zeros(mesh.n_nodes, dtype=np.int64)
                flat = mesh.elem_nodes.ravel()
                np.add.at(acc, flat, np.repeat(eta_c, 4))
                np.add.at(cnt, flat, 1)
                eta = acc / np.maximum(cnt, 1)
            else:
                eta = eta_c

        scalars = None
        if sample_vars and conc is not None:
            # the concentration read above, reused in its place; the
            # thickness (or volume) beside it with open water allowed
            rest = [nm for nm in sample_vars if nm != ice.conc_var]
            thick_ok = ((ice.thick_var,) if ice.thick_var is not None else ())
            got = (HealpixReader._read_scalars(
                ds, timestep, mesh, rest, mode_cfg, per_step=True,
                **({"open_water_ok": thick_ok} if thick_ok else {}))
                if rest else {})
            scalars = {nm: (conc if nm == ice.conc_var else got[nm])
                       for nm in sample_vars}
        elif sample_vars:
            scalars = HealpixReader._read_scalars(
                ds, timestep, mesh, sample_vars, mode_cfg, per_step=True)

        # Pixel geometry never reads spatial Kh: em/m1 already failed
        # fast above (variable-independent), and a uniform run must not
        # be touched by Kh-named store variables (2026-08 review; the
        # DUAL geometry keeps its pinned attach-on-uniform behaviour).
        kh = (None if geometry == "pixel"
              else HealpixReader._read_kh_pixels(ds, timestep, mesh,
                                                 diffusion, cfg))
        kh_kwargs = {}
        if kh is not None:
            kh_kwargs = dict(kh_zonal=kh[0], kh_meridional=kh[1],
                             kh_layout=kh[2])

        az_name = _az_name(cfg, diffusion)
        az = None if az_name is None else HealpixReader._read_az(ds, timestep, mesh, az_name)

        vd = np.float32 if velocity_float32 else np.float64
        return VelocityField(
            u=u.astype(vd, copy=False), v=v.astype(vd, copy=False),
            eta=eta, w=w.astype(vd, copy=False) if w is not None else None,
            uv_layout="element" if geometry == "pixel" else "node",
            scalars=scalars, az=az, **kh_kwargs)

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None, *,
                           open_water_ok: Sequence[str] = ()):
        """Node values of the scalars ``varnames`` at record ``timestep``.

        The probe-grade read (the engine's sampling and dry-mask probes call
        it before the writer exists): on an old extract
        (:func:`_is_old_extract`) a layer scalar on K entries has its K-th
        plane read and counted, and data there gives the W-OLD warning;
        the per-step reads of ``read_velocities`` skip that plane.  On
        every other store both refuse data in it (M-P).

        ``open_water_ok``: names whose record without a finite value at the
        tracked node columns is open water (a pure-ice run's concentration,
        ``readers.open_water_kwargs``) — one warning in place of the
        joined-store refusal; every other name keeps the refusal.
        """
        return HealpixReader._read_scalars(ds, timestep, mesh, varnames,
                                           mode_cfg, per_step=False,
                                           open_water_ok=open_water_ok)

    @staticmethod
    def check_scalar_fields(ds, mesh, varnames, mode_cfg=None, *,
                            w_name_ok: bool = False) -> None:
        """Refuse the names of ``varnames`` that cannot be read as scalars,
        from the names and dimensions of ``ds`` (no value is read): the
        reads call it first, ``kelp info`` alone.  ``w_name_ok``:
        :meth:`_read_scalars`."""
        if (getattr(mesh, "metadata", None)
                and mesh.metadata.get("healpix_geometry") == "pixel"):
            # scalars compact at pixel CENTRES = elements here, which
            # would violate the node-field scalar contract downstream
            # (sampling, beaching dry_mask) — fail fast (2026-08 review).
            raise NotImplementedError(
                "healpix pixel geometry v1 does not support node-based "
                "scalar reads (mode.sample_vars / statistics.variables / "
                "beaching.dry_mask_var) — scalars live at pixel centres; use "
                "the dual geometry.")
        is_3d = mode_cfg is not None and getattr(mode_cfg, "Fdrift3D",
                                                 False)
        for nm in varnames:
            if not w_name_ok and (nm in _W_ALIASES
                                  or getattr(mode_cfg, "var_w", None) == nm):
                # the generic scalar path treats a level field as K-1 layer
                # mids: W (K interfaces) would be truncated and shifted
                # (review 2026-09-23) — the vel_w output already records it
                raise ValueError(
                    f"healpix reader: {nm!r} is the vertical velocity — it "
                    "cannot be sampled as a scalar (the scalar path is for "
                    "layer fields); the trajectory output records W at the "
                    "particle as vel_w.")
            if nm not in ds.variables:
                raise ValueError(
                    f"healpix reader: sampled variable {nm!r} not in the "
                    f"store (present: {sorted(ds.data_vars)[:12]}…){SCALARS_HINT}")
            da = ds[nm].isel(time=0)
            if is_3d and _vertical_dim(da, nm) is not None:
                _level_rule(da, _level_structure(da, mesh, nm, ds=ds)[0], mesh,
                            nm, "layers", table=_table_label(ds), ds=ds)
            else:
                _check_cells(_pick_level(da, mode_cfg), mesh, nm)

    @staticmethod
    def _read_scalars(ds, timestep, mesh, varnames, mode_cfg=None, *,
                      per_step, open_water_ok: Sequence[str] = (),
                      w_name_ok: bool = False):
        """The scalar read of both paths: ``per_step=False`` for the probe
        (``read_scalar_fields``), ``per_step=True`` for the reads of
        ``read_velocities`` (an old extract's K-th plane is not read).
        A name in ``open_water_ok`` gets :func:`_open_water_joined` in place
        of :func:`_refuse_empty_joined`.  ``w_name_ok`` (auxiliary streams
        only): a name that is a vertical-velocity alias or ``mode.var_w`` is
        read as any other field, since a stream's variable is not the run's
        W; every other caller keeps the refusal."""
        HealpixReader.check_scalar_fields(ds, mesh, varnames, mode_cfg,
                                          w_name_ok=w_name_ok)
        is_3d = mode_cfg is not None and getattr(mode_cfg, "Fdrift3D",
                                                 False)
        out = {}
        old_with_data = []      # old extract: scalars with data in the K-th
        for nm in varnames:
            da = ds[nm].isel(time=timestep)
            has_lev = _vertical_dim(da, nm) is not None
            if is_3d and has_lev:
                # mid-layer scalar (K-1, N), forward-filled down each
                # column: the sampler's bottom clamp then reads bottom-
                # water properties instead of NaN where the scalar's own
                # bottom is shallower than the u-derived bathymetry.
                # (Interface-located sampled scalars — K levels with data
                # in the last — are refused: the layer rule of
                # _level_rule; every known healpix T/S product is
                # mid-layer.)
                table = _table_label(ds)
                lev_dim, _ = _level_structure(da, mesh, nm, ds=ds)
                has_last = _level_rule(da, lev_dim, mesh, nm, "layers",
                                       table=table, ds=ds)
                last = "refuse"
                if _is_old_extract(ds):
                    last = "skip"
                    if not per_step and has_last:
                        # the probe looks at the K-th plane the per-step
                        # reads skip, for the warning only
                        k_last = int(_full_table(mesh, ds).size) - 1
                        plane = np.asarray(
                            da.isel({lev_dim: k_last}).values,
                            dtype=np.float64).reshape(-1)
                        if _last_plane_count(plane, mesh):
                            old_with_data.append(nm)
                record = _record_label(ds, timestep)
                arr = _compact_3d(da, mesh, nm, int(mesh.sigma.size) - 1,
                                  family="layers", table=table,
                                  record=record, last=last, ds=ds)
                empty = (_open_water_joined if nm in open_water_ok
                         else _refuse_empty_joined)
                empty(ds, nm, arr, record)
                out[nm] = _ffill_columns(arr, inplace=True)
            else:
                out[nm] = _compact_to_nodes(da, mesh, nm, mode_cfg)
                empty = (_open_water_joined if nm in open_water_ok
                         else _refuse_empty_joined)
                empty(ds, nm, out[nm], timestep)
        if old_with_data:
            _warn_old_extract(ds, mesh, old_with_data)
        return out

    # ------------------------------------------------------------------
    # auxiliary streams (readers/streams.py: the stream protocol)
    # ------------------------------------------------------------------

    @staticmethod
    def open_stream(spec, mesh, mode_cfg, *, vector_roles=()):
        """Open a HEALPix stream, for a run on any mesh.

        Every store of ``path`` is opened as the run's stores are (kerchunk
        reference, Zarr or NetCDF), its time left raw; each source variable
        comes from ONE store (a variable in two stores is refused: stores are
        not joined in time) and the variables of all stores are combined by
        :func:`kelp.readers.streams.combine_source_variables` (each store's
        time decoded with its own epoch and calendar, one calendar, one time
        axis for the stream).  Each store holding a variable of a role in
        ``vector_roles`` passes the FESOM2 vector-frame rule when it carries
        the ``FESOM_*`` attributes.  The stores' nside, ordering and cells
        must be one grid (:func:`_stream_cells`); :meth:`stream_grid` is
        formed last, so every refusal comes before a record is read.
        """
        from .streams import combine_source_variables
        prefix = _stream_prefix(spec)
        names = list(dict.fromkeys(n for v in spec.variables for n in v.names))
        vector_names = {n for v in spec.variables if v.role in set(vector_roles)
                        for n in v.names}
        holder: Dict[str, str] = {}
        cells: List[tuple] = []

        def open_file(path: str):
            try:
                raw = _open_healpix_store(path, decode_times=False)
            except Exception as exc:  # the backend's own error, any type
                raise ValueError(f"{prefix}cannot open {path}: {exc}") from exc
            held = [n for n in names if n in raw.data_vars]
            if not held:
                return raw
            for n in held:
                if n in holder:
                    raise ValueError(
                        f"{prefix}{n} is in two stores ({holder[n]} and {path}); a healpix "
                        "stream reads each variable from one store — leave one of them out")
                holder[n] = path
            if any(n in vector_names for n in held):
                try:
                    check_fesom_frame(raw.attrs, path)
                except ValueError as exc:
                    raise ValueError(f"{prefix}{exc}") from None
            key = _stream_cells(raw, spec, path, held, prefix) + (path,)
            if cells and not _same_cells(cells[0], key):
                a, b = cells[0], key
                raise ValueError(
                    f"{prefix}{b[4]} (nside {b[0]}, {b[1]} ordering, {b[2]} cells) is not on "
                    f"the grid of {a[4]} (nside {a[0]}, {a[1]} ordering, {a[2]} cells"
                    f"{', the same healpix_index' if a[3] is not None else ''}); the stores "
                    "of one stream share one grid")
            if not cells:
                cells.append(key)
            return raw

        ds, _ = combine_source_variables(spec, names, open_file)
        ds.attrs[_STREAM_CELLS_ATTR] = cells[0]
        HealpixReader.stream_grid(ds, spec, mesh, mode_cfg)
        return ds

    @staticmethod
    def stream_grid(ds, spec, mesh, mode_cfg) -> "Union[MeshGrid, HealpixGrid]":
        """The grid of an opened HEALPix stream.

        On the dual mesh of a HEALPix run whose own store has the same nside
        and ordering the values are node fields (:class:`MeshGrid`).  In every
        other case (another nside or ordering, the pixel geometry, a mesh that
        is not HEALPix) they stay on their pixels
        (:class:`~kelp.readers.streams.HealpixGrid`) and are interpolated at the
        positions of the particles (``numerics/healpix_sampling.py``).

        The node grid: the store
        index of each mesh node pixel is built as ``load_mesh`` builds the
        primary's: the position in an extract's sorted ``healpix_index``
        (every node pixel must be there, else refused), ``nest2ring`` for a
        RING store, else the NEST pixel itself.  In a 3-D run the level axis
        of each 3-D variable is checked against the FULL interface table
        (``K - 1`` entries, or ``K`` with an empty last level, which the
        read checks), the scalar rule of the reader.
        """
        from .streams import HealpixGrid, MeshGrid
        prefix = _stream_prefix(spec)
        nside, order, ncells, sub, store = ds.attrs[_STREAM_CELLS_ATTR]
        if sub is not None and np.any(np.diff(sub) <= 0):
            raise ValueError(f"{prefix}{store}: healpix_index must be strictly increasing "
                             "NEST ids")
        if (nside, order) != _node_grid(mesh):
            dims = {str(n): _vertical_dim(ds[n], n) for n in ds.data_vars}
            return HealpixGrid(nside=nside, order=order, ncells=ncells, index=sub,
                               verticals={n: (str(d), int(ds.sizes[d])) for n, d in dims.items()
                                          if d is not None and ds.sizes[d] > 1})
        node_pix = np.asarray(mesh._healpix_node_pix, dtype=np.int64)
        if sub is not None:
            pos = np.searchsorted(sub, node_pix)
            bad = (pos >= sub.size) | (sub[np.minimum(pos, max(sub.size - 1, 0))] != node_pix)
            if bad.any():
                raise ValueError(
                    f"{prefix}{store} lacks {int(bad.sum())} of the {node_pix.size} pixels of "
                    f"the run's mesh nodes (the first: NEST pixel {int(node_pix[bad][0])}); a "
                    "healpix stream store must keep every pixel of the run's mesh")
            idx = pos.astype(np.int64)
        elif order == "ring":
            hp = _require_healpy()
            idx = np.asarray(hp.nest2ring(nside, node_pix), dtype=np.int64)
        else:
            idx = node_pix
        is_3d = mode_cfg is not None and bool(getattr(mode_cfg, "Fdrift3D", False))
        layouts = {}
        for n in ds.data_vars:
            lev_dim = _vertical_dim(ds[n], n)
            if lev_dim is None:
                layouts[str(n)] = "2d"
            elif not is_3d:
                layouts[str(n)] = "level"
            else:
                try:
                    _level_rule(ds[n], lev_dim, mesh, n, "layers",
                                table="the run's interface table", ds=ds)
                except ValueError as exc:
                    raise ValueError(f"{prefix}{exc}") from None
                layouts[str(n)] = "layer"
        return MeshGrid(kind="healpix", layouts=layouts, n_nodes=int(mesh.n_nodes),
                        data_idx=idx, ncells=int(ncells), order=str(order), mesh=mesh)

    @staticmethod
    def read_stream_record(ds, index, grid: "Union[MeshGrid, HealpixGrid]", names, level,
                           mode_cfg, *,
                           open_water_ok: Sequence[str] = (),
                           ice_guard: Optional[Tuple[str, str, str, float, float]] = None):
        """One record of a HEALPix stream, float64.

        On a :class:`~kelp.readers.streams.HealpixGrid`: every pixel of the store
        in its own order, a 3-D variable at its first level (``level="top"``;
        without it refused), non-finite values as read.  On a
        :class:`~kelp.readers.streams.MeshGrid`: node arrays.

        Read by the scalar read of :meth:`read_scalar_fields` (a name like
        a vertical-velocity alias or ``mode.var_w`` read as any other
        field: a stream's variable is not the run's W) on a shallow copy
        of the run's mesh whose store index is the stream's (``grid.data_idx``,
        ``ncells``, ``order``; every array shared, the gather tables kept
        with the grid), with the run's mode: a 3-D variable of a 3-D run is
        checked against the FULL table and cut to the run's ``K_t - 1``
        layers, then forward-filled down each column (surface NaN stay NaN);
        a 2-D run reads index ``mode.sigma_layer`` (0 by default);
        ``level="top"`` reads index 0 (HEALPix stores are surface first)
        through a 2-D view of the mode.  Non-finite values are kept as read
        (no zeroing; a record without a finite value is not refused).  The
        variables of a key are summed (NaN where any is NaN).

        The ice of a stream holding a ``masked_uv`` requirement:
        ``open_water_ok`` names keys whose record without a finite value is
        open water (one warning per stream and key, naming the record);
        ``ice_guard = (conc_key, u_key, v_key, scale, floor)`` runs the
        pure-ice 5 % guard on the keys of this call: non-finite ``u`` or ``v``
        counted over the nodes whose concentration is finite with
        ``A * scale >= floor``, refused above 5 % naming the stream and the
        record, warned once per stream otherwise (the values stay as read;
        the masked stencil drops such nodes).
        """
        from .streams import HealpixGrid, role_names, surface_view
        if level not in (None, "top"):
            raise ValueError(f"level must be None or 'top', got {level!r}")
        if isinstance(grid, HealpixGrid):
            return {key: functools.reduce(
                        np.add, (_pixel_record(ds, n, int(index), grid, level) for n in members))
                    for key, members in role_names(names).items()}
        view = copy.copy(grid.mesh)
        view._healpix_data_idx = grid.data_idx
        view._healpix_data_ncells = grid.ncells
        view._healpix_data_order = grid.order
        view._healpix_chunk_tables = grid.chunk_tables
        mode = surface_view(mode_cfg) if (level == "top" and mode_cfg is not None) else mode_cfg
        out = {}
        for key, members in role_names(names).items():
            acc = None
            for n in members:
                a = HealpixReader._read_scalars(ds, int(index), view, [n], mode,
                                                per_step=False, w_name_ok=True)[n]
                if acc is None:
                    acc = a
                elif a.shape != acc.shape:
                    raise ValueError(
                        f"data.aux_streams.{ds.attrs.get('kelp_stream', '?')}: the variables "
                        f"summed for {key!r} have different shapes ({members[0]}: "
                        f"{acc.shape}, {n}: {a.shape}); sum fields on one vertical axis")
                else:
                    acc = acc + a
            out[key] = acc
        stream = ds.attrs.get("kelp_stream", "?")
        for key in open_water_ok:
            if key in out and not np.isfinite(out[key]).any():
                _warn_once(("stream-open-water", str(stream), str(key)),
                           f"healpix reader: data.aux_streams.{stream}: {key!r} has no finite "
                           f"value at record {int(index)}; treated as open water (a store "
                           "written for part of the period looks the same)")
        if ice_guard is not None:
            _stream_ice_guard(out, stream, int(index), ice_guard)
        return out


def _pixel_record(ds, name: str, index: int, grid: "HealpixGrid", level) -> np.ndarray:
    """Record ``index`` of ``name`` on every pixel of its store."""
    from .streams import stream_record
    da = stream_record(ds, name, index)
    dim = _vertical_dim(da, name)
    if dim is not None:
        if name in grid.verticals and level != "top":
            raise ValueError(
                f"data.aux_streams.{ds.attrs.get('kelp_stream', '?')}: {name}: full 3-D sampling "
                "on a HEALPix stream is refused in this version; ask for its top level "
                "(level: top)")
        da = da.isel({dim: 0})
    return np.ascontiguousarray(da.values, dtype=np.float64)


def _stream_ice_guard(rec, stream, index: int, guard) -> None:
    """The pure-ice 5 % non-finite guard of ``read_velocities`` on one record of an ice
    stream (``rec``: key -> node array), with the same arithmetic: the fraction of the
    nodes with a finite concentration ``A * scale >= floor`` whose ``u`` or ``v`` is not
    finite (0 without such nodes); refused above 5 %, one warning per stream when any."""
    conc_key, u_key, v_key, scale, floor = guard
    for key in (conc_key, u_key, v_key):
        if key not in rec:
            raise ValueError(f"healpix reader: data.aux_streams.{stream}: the ice guard needs "
                             f"{conc_key!r}, {u_key!r} and {v_key!r} in one read; {key!r} is "
                             "not among its keys")
    conc = rec[conc_key]
    surf_bad = ~(np.isfinite(rec[u_key]) & np.isfinite(rec[v_key]))
    fin = np.isfinite(conc)
    base = fin & (np.where(fin, conc, 0.0) * scale >= floor)
    n_base = int(base.sum())
    n_bad = int((surf_bad & base).sum())
    frac = n_bad / n_base if n_base > 0 else 0.0
    if frac > 0.05:
        raise ValueError(
            f"healpix reader: data.aux_streams.{stream}: {frac:.1%} of the ice-covered nodes "
            f"carry non-finite u/v at record {index} — this is not coastal mask drift; check "
            "the store, variable names and level selection.  (Counted over the "
            f"{n_base} nodes with {conc_key} at or above the floor.)")
    if n_bad:
        _warn_once(("nan-uv-ice-stream", str(stream)),
                   f"healpix reader: data.aux_streams.{stream}: {n_bad} ice-covered node(s) "
                   f"carry non-finite u/v at record {index} — left non-finite (the masked "
                   "interpolation drops them).")


__all__ = ["build_healpix_dual_mesh", "HealpixReader"]
