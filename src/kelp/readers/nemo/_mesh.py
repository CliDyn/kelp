"""The exact C-grid quad mesh of a NEMO raster (``mesh.nemo_grid: cgrid``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ...core.mesh import (Mesh, build_node_to_elems, build_search,
                          find_nonconvex_quads, validate_quad_convexity)
from ...core.side_grid import SideGrid, ZLevelSides, check_side_grid
from .._sides import compact_sides, gather
from ._layout import (SAME_POINT_CHORD, NemoCgridLayout, _unit_xyz, nemo_cgrid_canonical,
                      nemo_fold_pivot_cells)
from ._vertical import _partial_level


@dataclass(frozen=True)
class NemoReaderData:
    """What the reader keeps on ``mesh.reader_data`` of a C-grid mesh to read
    a record: indices are flat, ``j*nx + i`` on the canonical raster."""
    layout: NemoCgridLayout
    u_faces: np.ndarray               #: the U points behind the sides ``0 .. len(u_faces) - 1``
    v_faces: np.ndarray               #: the V points behind the sides after them
    face_levels: np.ndarray           #: (S,) wet levels of each side (umask / vmask), 0 = land
    cells: np.ndarray                 #: (E,) the T point of each element, wet ones first
    zps_refusal: Optional[str] = None  #: why a 3-D run is refused, if it is
    moving_layers: str = "auto"       #: ``mesh.moving_layers``
    side_rule: str = "layer"          #: ``mesh.nemo_side_thickness``


def _side_points(j, i, layout):
    """The points that store the speeds of the sides W, E, S, N of the cells
    ``(j, i)``, numbered over the canonical raster (U points, then V points), and
    the signs of the speeds along the cells' axes, both ``(n, 4)``."""
    ny, nx = layout.shape
    ids, signs = np.empty((j.size, 4), np.int64), np.empty((j.size, 4), np.int8)
    for s, (kind, first, dj, di) in enumerate((("U", 0, 0, -1), ("U", 0, 0, 0),
                                               ("V", ny * nx, -1, 0), ("V", ny * nx, 0, 0))):
        fj, fi, signs[:, s] = nemo_cgrid_canonical(kind, j + dj, i + di, layout)
        ids[:, s] = first + fj * nx + fi
    return ids, signs


def build_nemo_cgrid_mesh(glamf, gphif, tmask2d, *, depth2d=None, e2u=None, e1v=None,
                     layout: Optional[NemoCgridLayout] = None,
                     nlev2d=None, zw=None, area=None, e3b=None, e3u0=None, e3v0=None,
                     name: str = "nemo", partial_cells: str = "shrunk",
                     r_earth: Optional[float] = None, zps_refusal: Optional[str] = None) -> Mesh:
    """Build the exact-C-grid quad :class:`Mesh`: nodes = F-points, elements =
    wet T-cells (the cell a ``numerics.uv_interp: side`` particle lives in).

    NEMO convention: ``T(j,i)`` is the cell centre, ``u(j,i)`` sits on its EAST
    face, ``v(j,i)`` on its NORTH face and ``F(j,i)`` at its NE corner.  The
    element of ``T(j,i)`` (``1 <= j < ny``, ``1 <= i < nx``, wet) has the
    corners ``SW=F(j-1,i-1)``, ``SE=F(j-1,i)``, ``NE=F(j,i)``, ``NW=F(j,i-1)``;
    nodes are the F-points referenced by at least one kept element.

    Global ORCA (``layout``): the rasters are in the CANONICAL form of
    :class:`NemoCgridLayout` (E-W halo columns, north halo row, every copy filled
    from its canonical point, vectors with the fold sign).  Only the canonical
    cells are kept (a halo column or the mirrored half of the fold row is the
    same cell as its canonical point); the corners are the canonical F points
    and the sides the canonical U and V points (with the fold sign), so the seam
    and the fold become interior edges whose side both cells share.

    Parameters
    ----------
    glamf, gphif : array_like (ny, nx)
        F-point longitude / latitude (deg) — in the frame the mesh lives in
        (the reader rotates them for ``mesh.rotation``).
    tmask2d : array_like (ny, nx)
        Surface T-point land-sea mask (truthy = wet).
    depth2d : array_like (ny, nx) or None
        T-point bottom depth (m); a node takes the max over its wet neighbours
        (the copies are filled: canonical).
    e2u, e1v : array_like (ny, nx) or None
        Model widths of the u faces (e2u) and v faces (e1v), m.  Both given:
        the interpolator forms fluxes ``u*e2u`` / ``v*e1v`` (the model's own
        continuity); otherwise it uses plane edge lengths.  Only the faces of
        wet cells must be positive and finite.
    layout : NemoCgridLayout or None
        The raster layout (:func:`._layout.detect_nemo_cgrid_layout`); the arrays
        must have ``layout.shape``.  ``None`` = a closed regional raster (its
        edges are walls or open water: nothing is merged).
    nlev2d, zw, area, e3b, e3u0, e3v0 : array_like or None
        3-D (z-level, partial bottom cells): ``nlev2d (ny, nx)`` wet levels per
        column, ``zw (K+1,)`` the reference layer interfaces (positive down),
        ``area (ny, nx)`` the T-cell area ``e1t*e2t`` and ``e3b (ny, nx)`` the
        thickness of each column's bottom wet cell (default: the reference
        layer = full cells); the floor is ``zw[nlev-1] + e3b`` (also the node
        depth when ``depth2d`` is None).  ``e3u0`` / ``e3v0 (K, ny, nx)`` are
        the model's face thicknesses (default: the reference layer); only a
        face's bottom level differs from it (zps), so the mesh keeps one level
        index and one thickness per side.  ``mesh.sigma`` becomes ``zw``; every
        level at or below a column's floor is zero-velocity land.
    partial_cells : {"shrunk", "porous"}
        ``ZLevelSides.cell_metres``.
    zps_refusal : str or None
        The message a 3-D read raises (the file lacks the partial thicknesses).

    Returns
    -------
    Mesh
        Quad mesh with ``elem_nodes`` in the order SW, SE, NE, NW,
        ``mesh.sides`` (:class:`~kelp.core.side_grid.SideGrid`: side ``W, E`` =
        the U points ``(j, i-1), (j, i)``, ``S, N`` = the V points ``(j-1, i),
        (j, i)``) and ``mesh.reader_data`` (:class:`NemoReaderData`).

    Notes
    -----
    The mesh always carries ONE ring of dry cells (8-neighbourhood of the wet
    region, across the seam and the fold) as zero-velocity elements after the
    wet ones (land = zero velocity, as in Parcels): a stage or end point in the
    ring reads zero velocity (the particle stays ALIVE); beyond the ring a
    stage still fails.  Ring cells that are non-convex or sit at a fold pivot
    are dropped.
    """
    lon2d = np.asarray(glamf, dtype=np.float64)
    lat2d = np.asarray(gphif, dtype=np.float64)
    if lon2d.ndim != 2 or lon2d.shape != lat2d.shape:
        raise ValueError(
            f"glamf/gphif must be 2-D (y, x) of equal shape, got "
            f"{lon2d.shape} and {lat2d.shape}")
    ny, nx = lon2d.shape
    if layout is None:
        layout = NemoCgridLayout((ny, nx))
    if layout.shape != (ny, nx):
        raise ValueError(f"the rasters are {(ny, nx)}, the layout's canonical shape is {layout.shape}")
    wet = np.asarray(tmask2d) > 0.5
    if wet.shape != (ny, nx):
        raise ValueError(f"tmask shape {wet.shape} != grid {(ny, nx)}")
    # a cell is a canonical T point with an F corner south and west of it
    jj, ii = np.mgrid[0:ny, 0:nx]
    cj, ci, _ = nemo_cgrid_canonical("T", jj, ii, layout)
    piv = nemo_fold_pivot_cells(layout)
    own = (cj == jj) & (ci == ii) & (jj >= 1) & (ii >= 1)
    if (wet & own & piv).any():
        raise ValueError(
            "NEMO C-grid mesh: a wet T-cell sits at a north-fold pivot "
            f"(cells {np.argwhere(wet & piv).tolist()[:4]}); the fold's grid poles "
            "must be on land")
    wet = wet & own
    if not wet.any():
        raise ValueError("NEMO C-grid mesh has no wet T-cells")
    flat_lon = lon2d.reshape(-1)
    flat_lat = lat2d.reshape(-1)

    def quads(j, i):
        """Canonical flat F indices of the corners SW, SE, NE, NW of cells (j, i)."""
        out = []
        for dj, di in ((-1, -1), (-1, 0), (0, 0), (0, -1)):
            fj, fi, _ = nemo_cgrid_canonical("F", j + dj, i + di, layout)
            out.append(fj * nx + fi)
        return np.stack(out, axis=1)

    ej, ei = np.nonzero(wet)
    quad_raster = quads(ej, ei)
    n_wet = int(ej.size)
    # a raster point is wet when its canonical cell is (the seam / fold
    # neighbourhoods are then seen without index arithmetic)
    wet_full = wet[cj, ci]
    pd_ = np.pad(wet_full, 1)
    dil = np.zeros_like(wet_full)
    for dj in range(3):
        for di in range(3):
            dil |= pd_[dj:dj + ny, di:di + nx]
    rj, ri = np.nonzero(dil & ~wet_full)
    rj, ri = cj[rj, ri], ci[rj, ri]
    keep = (rj >= 1) & (ri >= 1)
    rj, ri = np.unique(np.stack([rj[keep], ri[keep]], 1), axis=0).T
    keep = ~piv[rj, ri]
    rj, ri = rj[keep], ri[keep]
    rq = quads(rj, ri)
    bad = find_nonconvex_quads(rq, flat_lon, flat_lat)
    keep = np.ones(rq.shape[0], dtype=bool)
    keep[bad] = False
    rj, ri, rq = rj[keep], ri[keep], rq[keep]
    n_ring = int(rj.size)
    ej = np.concatenate([ej, rj]); ei = np.concatenate([ei, ri])
    quad_raster = np.concatenate([quad_raster, rq], axis=0)
    referenced = np.unique(quad_raster)
    n_nodes = int(referenced.size)
    remap = np.full(ny * nx, -1, dtype=np.int64)
    remap[referenced] = np.arange(n_nodes, dtype=np.int64)
    corners = remap[quad_raster].astype(np.int32)

    nodes_lon = np.ascontiguousarray(flat_lon[referenced])
    nodes_lat = np.ascontiguousarray(flat_lat[referenced])
    if partial_cells not in ("shrunk", "porous"):
        raise ValueError(f"partial_cells must be 'shrunk' or 'porous', got {partial_cells!r}")
    if zw is not None:
        zw = np.asarray(zw, np.float64)
        nf = np.asarray(nlev2d, np.int32)
        eb = (np.diff(zw)[np.maximum(nf - 1, 0)] if e3b is None
              else np.asarray(e3b, np.float64))
        eb = np.where(nf > 0, eb, 0.0)
        if depth2d is None:
            depth2d = np.where(nf > 0, zw[np.maximum(nf - 1, 0)] + eb, 0.0)
    depth = np.zeros(n_nodes, dtype=np.float64)
    if depth2d is not None:
        d = np.abs(np.asarray(depth2d, dtype=np.float64))
        d = np.where(np.asarray(tmask2d) > 0.5, np.nan_to_num(d), 0.0)
        dp = np.zeros((ny + 1, nx + 1))
        dp[:ny, :nx] = d                       # F(j,i): T(j,i)...T(j+1,i+1)
        dm = np.maximum.reduce([dp[:ny, :nx], dp[1:, :nx], dp[:ny, 1:], dp[1:, 1:]])
        dm = dm.reshape(-1)
        depth = np.ascontiguousarray(dm[referenced])

    elon = nodes_lon[corners]
    elat = nodes_lat[corners]
    ref = elon[:, [0]]
    elon_unw = ref + ((elon - ref + 180.0) % 360.0 - 180.0)
    elem_center_lon = ((elon_unw.mean(axis=1) + 180.0) % 360.0) - 180.0
    elem_center_lat = elat.mean(axis=1)

    pairs = cKDTree(_unit_xyz(nodes_lon, nodes_lat)).query_pairs(SAME_POINT_CHORD)
    if pairs:
        a_, b_ = min(pairs)
        why = ("the raster is full width: a north fold whose repeated points do not coincide?"
               if layout.periodic and not layout.fold else
               "a crop through the fold that is not full width?")
        raise ValueError(
            f"NEMO C-grid mesh: {len(pairs)} pairs of mesh nodes coincide (e.g. "
            f"({nodes_lon[a_]:.4f}, {nodes_lat[a_]:.4f})): the layout does not merge them "
            f"({why})")
    validate_quad_convexity(corners, nodes_lon, nodes_lat,
                            source=f"NEMO C-grid mesh '{name}'")
    n2e, n2e_count = build_node_to_elems(n_nodes, corners)
    kw = {} if r_earth is None else {"r_earth": r_earth}
    mesh = Mesh(
        name=name, nodes_lon=nodes_lon, nodes_lat=nodes_lat, depth=depth,
        elem_nodes=corners,
        elem_center_lon=np.ascontiguousarray(elem_center_lon),
        elem_center_lat=np.ascontiguousarray(elem_center_lat),
        node_to_elems=n2e, node_to_elems_count=n2e_count,
        sigma=np.array([], dtype=np.float64), vertical_coord="zlevel", **kw)
    cell_sides, cell_side_sign, used = compact_sides(
        *_side_points(ej[:n_wet], ei[:n_wet], layout), n_ring)
    n_u = int(np.searchsorted(used, ny * nx))
    faces = used[:n_u], used[n_u:] - ny * nx

    def on_sides(u_pt, v_pt):
        """The values of a U and a V raster on the sides."""
        return np.concatenate([gather(a.reshape(-1), f) for a, f in zip((u_pt, v_pt), faces)])

    # wet levels of the u / v faces (NEMO umask / vmask = tmask * tmask) from the
    # raw tmask -- the cells without an F-point quad (first row / column) are
    # still water for their faces; a raster edge is open (no outer cell)
    lev = (np.asarray(nlev2d) if nlev2d is not None else np.asarray(tmask2d) > 0.5).astype(np.int32)
    fu, fv = lev.copy(), lev.copy()
    fu[:, :-1] = np.minimum(lev[:, :-1], lev[:, 1:])
    fv[:-1] = np.minimum(lev[:-1], lev[1:])
    face_levels = on_sides(fu, fv)
    if (e2u is None) != (e1v is None):
        raise ValueError("pass both e2u and e1v, or neither")
    width = np.empty(0)
    if e2u is not None:
        e2u, e1v = np.asarray(e2u, np.float64), np.asarray(e1v, np.float64)
        for nm, a in (("nemo_cgrid_e2u", e2u), ("nemo_cgrid_e1v", e1v)):
            if a.shape != (ny, nx):
                raise ValueError(f"{nm} shape {a.shape} != grid {(ny, nx)}")
        width = on_sides(e2u, e1v)
        # only the faces of wet cells -- land-eliminated / NaN-filled widths elsewhere load
        for nm, k in (("nemo_cgrid_e2u", [0, 1]), ("nemo_cgrid_e1v", [2, 3])):
            f = width[cell_sides[:n_wet, k]]
            if not (np.isfinite(f).all() and (f > 0).all()):
                raise ValueError(
                    f"{nm} must be positive and finite on the faces of "
                    f"the wet cells ({int((~(np.isfinite(f) & (f > 0))).sum())} "
                    "are not)")

    def on_cells(a):
        """The values of a T raster on the elements, 0 in the ring."""
        out = np.zeros(ej.size, a.dtype)
        out[:n_wet] = a[ej[:n_wet], ei[:n_wet]]
        return out

    vertical = None
    if zw is not None:
        mesh.sigma = zw
        kb, th = (on_sides(*p) for p in zip(*(
            (np.full((ny, nx), -1, np.int32), np.zeros((ny, nx))) if a is None else
            _partial_level(zw, np.asarray(a, np.float64).reshape(len(a), -1))
            for a in (e3u0, e3v0))))
        vertical = ZLevelSides(zw=zw, cell_bottom_e3=on_cells(eb), side_kb=kb, side_e3=th,
                               cell_metres=partial_cells)
    mesh.sides = SideGrid(
        cell_sides=cell_sides, cell_side_sign=cell_side_sign, side_width=width,
        cell_area=np.empty(0) if area is None else on_cells(np.asarray(area, np.float64)),
        cell_levels=on_cells(lev), n_wet=n_wet, closed_sides=face_levels == 0,
        vertical=vertical)
    check_side_grid(mesh.sides, corners)
    mesh.reader_data = NemoReaderData(layout, *faces, face_levels, ej * nx + ei, zps_refusal)
    build_search(mesh)
    return mesh
