"""FESOM2 model reader.

Reads mesh from ASCII files (nod2d.out, elem2d.out), NetCDF
(fesom.mesh.diag.nc), or Zarr (fesom.mesh.diag.region.zarr).
Velocity is loaded from NetCDF or Zarr files.
"""
from __future__ import annotations

import time as _time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Collection, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import xarray as xr

from ..core.config import MeshConfig, ModeConfig
from ..core.io import VelocityField
from ..core.mesh import (Mesh, _element_edges, build_elem_areas, build_node_to_elems,
                         build_search)
from ..numerics.ceiling import fill_above, layers_to_fill
from . import (
    register,
    _detect_engine,
    _read_kh_fields,
    resolve_w_sign,
    set_meshpath,
    _detect_field_layout,
    _classify_layout_meta,
    _align_onto_time_axis,
    _ELEM_DIM_HINTS,
    check_fesom_frame,
    EDDY_POSITION,
    FESOM_FRAME_ATTRS,
)
from ._w_source import ZERO_HINT, no_water_w

if TYPE_CHECKING:
    from .streams import MeshGrid, SourceVar

#: Appended to a refused W attachment: the usual cause.
_W_FILE_HINT = ("A W written by utils/reconstruct_w.py before 2026-10-04 "
                "carries relative seconds as its time axis and must be "
                "regenerated.")

#: Mesh latitudes beyond this (degrees) trigger the near-pole warning when
#: rotation is OFF (the lon/lat step metric degenerates near the pole).
POLE_WARN_LAT = 88.0


def _resolve_rotation_angles(mesh_cfg):
    """Resolve ``mesh_cfg.rotation`` to a concrete Euler-angle tuple or None.

    ``None`` -> geographic frame (no rotation); ``"fesom2"`` -> the standard
    FESOM2 angles; an explicit 3-sequence -> a float tuple.
    """
    rotation = getattr(mesh_cfg, "rotation", None)
    if rotation is None:
        return None
    from ..core.rotation import FESOM2_ANGLES
    if rotation == "fesom2":
        return FESOM2_ANGLES
    return tuple(float(x) for x in rotation)


def _apply_mesh_rotation(nodes_lon, nodes_lat, elem_center_lon,
                         elem_center_lat, rotation_angles):
    """Rotate node + element-centre coordinates AS POINTS into the frame.

    The per-carrier vector-rotation factors are computed FIRST from the
    GEOGRAPHIC carriers (nodes / element centres) — they need the geographic
    tangent basis — then all stored coordinates are rotated as points (the
    rotated mesh is the same discrete object in another chart; centres are
    NOT recomputed from rotated nodes — the circular-mean centroid is not
    rotation-equivariant).

    Returns ``(nodes_lon_r, nodes_lat_r, elem_center_lon_r,
    elem_center_lat_r, vec_rot_factors)``.
    """
    from ..core.rotation import euler_matrix, rotate_lonlat, rotate_vectors
    R = euler_matrix(*rotation_angles)
    # vector factors FIRST (need geographic carriers): rotating unit-east
    # gives (c, s) of the local tangent-plane rotation; the full map is
    # [[c, -s], [s, c]] (unit-north -> (-s, c)).
    c_node, s_node = rotate_vectors(
        np.ones_like(nodes_lon), np.zeros_like(nodes_lon),
        nodes_lon, nodes_lat, R)
    c_elem, s_elem = rotate_vectors(
        np.ones_like(elem_center_lon), np.zeros_like(elem_center_lon),
        elem_center_lon, elem_center_lat, R)
    vec_rot_factors = {"node": (c_node, s_node),
                       "element": (c_elem, s_elem)}
    # then rotate ALL stored coordinates as points
    nodes_lon_r, nodes_lat_r = rotate_lonlat(nodes_lon, nodes_lat, R)
    elem_center_lon_r, elem_center_lat_r = rotate_lonlat(
        elem_center_lon, elem_center_lat, R)
    print(f"    rotated frame: alpha/beta/gamma = "
          f"{tuple(rotation_angles)} (pole-safe)")
    return (nodes_lon_r, nodes_lat_r, elem_center_lon_r, elem_center_lat_r,
            vec_rot_factors)


def _warn_near_pole_fesom2(lat_geo, rotation_angles):
    """Emit the near-pole warning (rotation OFF) and the exact-pole guard.

    ``lat_geo`` are the GEOGRAPHIC node latitudes (before any rotation).
    The metric-degeneracy warning fires only when rotation is OFF; the
    exact-pole guard fires (rotation ON) when a node sits at |lat| = 90,
    where the data's own u/v decomposition is ill-defined.
    """
    import warnings
    max_abs_lat = float(np.abs(lat_geo).max())
    if rotation_angles is None and max_abs_lat > POLE_WARN_LAT:
        warnings.warn(
            f"mesh reaches |lat| = {max_abs_lat:.2f} deg - lon/lat tracking "
            "degenerates near the pole; set mesh.rotation: fesom2 to track "
            "in the model's rotated frame.",
            RuntimeWarning, stacklevel=2)
    if rotation_angles is not None and (
            np.abs(np.abs(lat_geo) - 90.0) < 1e-9).any():
        warnings.warn(
            "mesh contains a node at the geographic pole - the file's own "
            "u/v decomposition is ill-defined there",
            RuntimeWarning, stacklevel=2)


def _resolve_uv_names(ds, mode_cfg):
    """Return the (u_name, v_name) FESOM2 ``read_velocities`` will read.

    Honours ``mode_cfg.var_u`` / ``var_v`` when set (so node-projected
    velocities ``unod`` / ``vnod`` can be selected), else the defaults
    ``"u"`` / ``"v"``.  Same logic in 2D and 3D mode.  Shared with
    :meth:`Fesom2Reader.probe_uv_layout` so probe and read can never
    disagree on which variables are classified.
    """
    cfg_var_u = getattr(mode_cfg, "var_u", None) if mode_cfg else None
    cfg_var_v = getattr(mode_cfg, "var_v", None) if mode_cfg else None
    return (cfg_var_u or "u"), (cfg_var_v or "v")


def _check_v_file(ds_u, src: Path, v_path: Path, var_v: str) -> None:
    """Refuse a separate v file ``v_path`` that does not exist, or that is
    another file than ``src`` (``ds_u``) while both hold the variable ``var_v``:
    the run would take one of them without a word."""
    if not v_path.exists():
        raise FileNotFoundError(
            f"data.ncinput_v: there is no file or store {v_path}")
    if var_v not in ds_u or v_path.samefile(src):
        return
    with xr.open_dataset(v_path, engine=_detect_engine(v_path)) as ds_v:
        both = any(n in ds_v for n in (("v", "va", "v_vel") if var_v == "v" else (var_v,)))
    if both:
        name = ds_u[var_v].attrs.get("name_in_files", var_v)
        raise ValueError(
            f"the variable {name} stands in data.ncinput ({src}) and in "
            f"data.ncinput_v ({v_path}); valid: remove data.ncinput_v, or give "
            f"a data.ncinput without {name}")


def _joined_as(da, name: str):
    """``da``, to be joined under ``name``, with the name it has in its file
    in the attribute ``name_in_files`` when that is another one."""
    return da if da.name == name else da.assign_attrs(name_in_files=str(da.name))


_VERT_DIMS = ("nz1", "nz", "depth", "level")


def _az_var_is_mid_layer(ds, var_az):
    """True when ``var_az`` sits on mid-layers instead of interfaces.

    Canonical FESOM2 naming: the ``nz1`` dim.  Non-canonical vertical
    dim names (``depth``/``level``) are classified by PRE-TRIM size
    against the dataset's interface dim ``nz`` when present — a
    ``max_levels`` trim would otherwise let a (K-1) variable slip past
    the trimmed-shape check half-a-layer shifted (review 2026-08-15).
    """
    dims = ds[var_az].dims
    if "nz1" in dims:
        return True
    vdim = next((d for d in ("depth", "level") if d in dims), None)
    if vdim is not None and "nz" in ds.dims:
        return ds.sizes[vdim] == ds.sizes["nz"] - 1
    return False


def _orient_vert_first(da):
    """Return ``da`` with its vertical dim as axis 0 (``(K, N)`` layout).

    A 3D node/element variable can be stored either ``(vert, spatial)`` or
    ``(spatial, vert)`` after the time slice.  The kernels assume vertical
    first, so transpose by dim NAME when the vertical dim is not already
    axis 0.  No-op for 2D (no vertical dim) arrays.
    """
    vdim = next((d for d in _VERT_DIMS if d in da.dims), None)
    if vdim is None or da.dims.index(vdim) == 0:
        return da
    spatial = next(d for d in da.dims if d != vdim)
    return da.transpose(vdim, spatial)


# ---------------------------------------------------------------------------
# ASCII mesh readers
# ---------------------------------------------------------------------------

def _read_nod2d(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read node coordinates from ``nod2d.out``.

    Format::
        <n_nodes>
        id  lon  lat  flag
        ...
    """
    lines = path.read_text().strip().split("\n")
    data = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 3:
            data.append((float(parts[1]), float(parts[2])))
    arr = np.array(data, dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def _read_elem2d(path: Path) -> np.ndarray:
    """Read triangular element connectivity from ``elem2d.out``.

    Format::
        <n_elements>
        n1  n2  n3
        ...

    Returns 0-based connectivity, shape ``(E, 3)``.
    """
    lines = path.read_text().strip().split("\n")
    data = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 3:
            data.append([int(x) for x in parts[:3]])
    return np.array(data, dtype=np.int32) - 1     # 0-based


def _compute_elem_centres(
    lon: np.ndarray,
    lat: np.ndarray,
    elem_nodes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute element centres using circular mean for longitude.

    Circular mean handles dateline crossings correctly.
    """
    tri_lon = lon[elem_nodes]         # (E, 3)
    tri_lat = lat[elem_nodes]         # (E, 3)
    # Circular mean for longitude
    lon_rad = np.deg2rad(tri_lon)
    lon_c = np.rad2deg(np.arctan2(
        np.sin(lon_rad).mean(axis=1),
        np.cos(lon_rad).mean(axis=1),
    ))
    lat_c = tri_lat.mean(axis=1)
    return lon_c, lat_c


def _read_node_depth(mesh_dir: Path, n_nodes: int) -> np.ndarray:
    """Read node depth from ``depth.out`` if available."""
    candidate = mesh_dir / "depth.out"
    if candidate.exists():
        return np.loadtxt(candidate, dtype=np.float64).ravel()[:n_nodes]
    return np.zeros(n_nodes, dtype=np.float64)


def _read_sigma_levels(mesh_dir: Path) -> np.ndarray:
    """Read vertical sigma/depth levels from aux3d.out or similar."""
    for fname in ["aux3d.out", "depth_levels.txt", "nlvls.out"]:
        candidate = mesh_dir / fname
        if candidate.exists():
            data = np.loadtxt(candidate, dtype=np.float64)
            if data.size > 0:
                return data.ravel()
    return np.array([], dtype=np.float64)


# ---------------------------------------------------------------------------
# NetCDF mesh reader (fesom.mesh.diag.nc)
# ---------------------------------------------------------------------------

def _resolve_mesh_vars(ds):
    """Return (lon_deg, lat_deg, elem_nodes_0based_Ex3, zlevels_abs, n_nodes)
    from a FESOM2 mesh-diag dataset, spanning the known naming conventions:
      - core2 (old): packed ``nodes (2,N)`` in RADIANS, ``elem (3,E)``, ``zbar``
      - .comp.nc:    ``lon``/``lat`` (deg), ``elements (3,E)``, ``nz``
      - UGRID:       ``lon``/``lat`` (deg), ``face_nodes (E,3)``, ``nz``/``zbar``
    Reads by VARIABLE NAME, never by dim name (nl/nl1 vs nz/nz1 irrelevant).
    """
    import numpy as np
    v = ds.variables
    # --- coordinates ---
    if "lon" in v and "lat" in v:
        lon = np.asarray(v["lon"][:], dtype=np.float64)
        lat = np.asarray(v["lat"][:], dtype=np.float64)
    elif "nodes" in v:
        nvar = v["nodes"]
        nodes = np.asarray(nvar[:], dtype=np.float64)         # (2, N)
        if nodes.shape[0] != 2:
            nodes = nodes.T
        lon, lat = nodes[0].copy(), nodes[1].copy()
        # Decide radians vs degrees.  Trust an explicit ``units`` attr first
        # (``radian*`` -> radians, ``degree*`` -> degrees); else require BOTH
        # |lon| <= 2*pi AND |lat| <= pi/2 (lon-only is insufficient — a small
        # degree-domain could sit under 2*pi yet be degrees).
        units = str(getattr(nvar, "units", "") or "").lower()
        if units.startswith("radian"):
            is_radians = True
        elif units.startswith("degree"):
            is_radians = False
        else:
            is_radians = (np.nanmax(np.abs(lon)) <= 2 * np.pi + 1e-6
                          and np.nanmax(np.abs(lat)) <= 0.5 * np.pi + 1e-6)
        if is_radians:
            lon = np.degrees(lon)
            lat = np.degrees(lat)
    else:
        raise ValueError(
            "mesh diag: no coordinates found (expected 'lon'/'lat' or 'nodes')")
    n_nodes = lon.shape[0]
    # --- connectivity ---
    conn_name = next((k for k in ("elements", "elem", "face_nodes") if k in v),
                     None)
    if conn_name is None:
        raise ValueError(
            "mesh diag: no connectivity found "
            "(expected 'elements', 'elem' or 'face_nodes')")
    conn_var = v[conn_name]
    conn = np.asarray(conn_var[:], dtype=np.int64)
    # orient to (E, 3): the axis of length 3 is the vertex axis
    if conn.shape[0] == 3 and conn.shape[1] != 3:
        conn = conn.T
    # Honour a UGRID ``start_index`` attr (FESOM2 writes 1, but 0 is legal);
    # default to 1 when absent (all our conventions are 1-based).
    try:
        start_index = int(getattr(conn_var, "start_index", 1))
    except (TypeError, ValueError):
        start_index = 1
    elem_nodes = (conn - start_index).astype(np.int32)        # base -> 0-based
    # --- z-levels ---
    z_name = next((k for k in ("nz", "zbar") if k in v), None)
    if z_name is not None:
        zlevels = np.abs(np.asarray(v[z_name][:], dtype=np.float64))
    else:
        zlevels = np.array([], dtype=np.float64)
    return lon, lat, elem_nodes, zlevels, n_nodes


def _nod_in_elem2d_is_degenerate(n2e: np.ndarray, n2e_count: np.ndarray) -> bool:
    """Decide whether a precomputed ``nod_in_elem2D`` table must be rebuilt.

    The table (already oriented ``(n_nodes, max_conn)`` and shifted to 0-based
    with padding ``-1``) must agree with its companion count array
    ``nod_in_elem2D_num``. Some FESOM2 mesh diags (the core2
    ``fesom.mesh.diag.nc`` among them) ship it *unpopulated* (all zeros ->
    all ``-1`` after the shift) while the count array stays valid; that
    silently breaks the containing-element search (every particle goes
    OUTSIDE, nothing advects).

    Two independent signals trip a rebuild:

    - **mostly empty** — more than half the nodes have no first incident
      element. Catches the fully-unpopulated table even when the count array
      is *also* zero (so the consistency check below cannot see it).
    - **inconsistent** — at least one node declares ``count > 0`` incident
      elements yet a slot *inside that count* is padding (``-1``), OR declares
      more incident elements than the table has columns to hold
      (``count > max_conn`` — a truncated/corrupt row). A healthy
      triangulation can never do either (the first ``count`` slots are real
      element ids and fit), so even a single occurrence — partial corruption
      well below the 50 % bar — forces a rebuild rather than trusting bad rows.

    Parameters
    ----------
    n2e : ndarray, shape (n_nodes, max_conn), int
        Node->element table, 0-based, ``-1`` padded.
    n2e_count : ndarray, shape (n_nodes,), int
        Per-node count of incident elements (``nod_in_elem2D_num``).

    Returns
    -------
    bool
        ``True`` if the table is unpopulated or inconsistent and should be
        rebuilt from the element connectivity.

    Notes
    -----
    This detects *structural* degeneracy (unpopulated rows, padding inside the
    declared count, and out-of-range counts). It deliberately does NOT
    cross-validate that every stored, non-negative element id is in range and
    actually contains the node — a table of wrong-but-plausible ids would pass.
    Full id validation against ``elem_nodes`` is out of scope here; the
    real-world failure mode is the all-zero / truncated table this catches.
    """
    if n2e.shape[0] == 0:
        return False
    max_conn = n2e.shape[1]
    if max_conn == 0:
        return True                                      # no adjacency stored at all
    mostly_empty = (n2e[:, 0] < 0).mean() > 0.5
    # Slots strictly inside each node's declared count must all be >= 0 ...
    slot_idx = np.arange(max_conn)[None, :]              # (1, max_conn)
    within_count = slot_idx < n2e_count[:, None]         # (n_nodes, max_conn)
    empty_inside_count = (within_count & (n2e < 0)).any()
    # ... and the count itself must be in [0, max_conn]. A negative count or one
    # that exceeds the table width is corrupt and, if trusted, drives
    # downstream out-of-bounds / wrong adjacency reads (node_to_elems[i, :cnt]).
    bad_count = (n2e_count < 0).any() or (n2e_count > max_conn).any()
    return bool(mostly_empty or empty_inside_count or bad_count)


def _elem_level_metadata(get_var, sigma_abs, n_elem: int, *,
                         meshpath: str = "") -> dict:
    """The element bottoms of a FESOM2 mesh diagnostic, as mesh metadata.

    FESOM2 writes per element ``nlevels`` (1-based: the element has
    ``nlevels - 1`` wet layers), ``ulevels`` (its first level, 1-based;
    > 1 under an ice-shelf cavity) and ``zbar_e_bottom`` (its bed,
    negative down).  The depth-linear element table
    (:func:`kelp.numerics.vertical_uv.depth_points` with
    ``layout="element"``) reads ``uv_data_last_elem`` and ``elem_bed``.

    Parameters
    ----------
    get_var : callable
        ``get_var(name)`` -> the diagnostic's variable ``name`` as an
        array (a masked array marks missing values), or ``None`` when
        the diagnostic has no such variable.
    sigma_abs : ndarray, shape (K,)
        The level depths (interfaces), positive down: the full table the
        loader puts in ``mesh.sigma``.
    n_elem : int
        Number of mesh elements (file order, which the loaders keep).
    meshpath : str, optional
        The mesh file, named in the refusals.

    Returns
    -------
    dict
        Empty when the diagnostic has neither ``nlevels`` nor
        ``zbar_e_bottom``, or the mesh has no level table (``K == 0``:
        nothing to place the bottoms on; nothing is read).  Otherwise:

        - ``"elem_bed"`` — float64 ``(E,)``, positive down:
          ``|zbar_e_bottom|`` when present, else ``sigma_abs[nlevels - 1]``;
        - ``"uv_data_last_elem"`` — int32 ``(E,)``, the last layer whose
          lower level is at or above the bed,
          ``searchsorted(sigma_abs[1:], elem_bed, side="right") - 1``
          (``-1``: the bed is above the first layer's lower level; a
          bottom layer the bed cuts — a partial cell — is not counted);
        - ``"elem_ulevels"`` — int32 ``(E,)``, when ``ulevels`` is present;
        - ``"elem_levels_source"`` — ``"zbar_e_bottom"`` or ``"nlevels"``;
        - ``"elem_last_layer"`` — int32 ``(E,)``, ``nlevels - 2``: the last
          wet layer (0-based), partial bottom cells included, when
          ``nlevels`` holds a level ``1..K`` at every element
          (:func:`_wet_layers`).

    Raises
    ------
    ValueError
        A variable read here is not one value per element, has a missing
        or non-finite value, or ``nlevels`` / ``ulevels`` are not integer
        levels ``1..K``; the message names the file, the variable and the
        fix (the run's full ``fesom.mesh.diag.nc``, or a region extracted
        again with ``utils/extract_fesom_region.py``).
    """
    sigma_abs = np.asarray(sigma_abs, dtype=np.float64)
    n_levels = sigma_abs.size
    if n_levels == 0:
        return {}
    where = f"mesh diagnostic {meshpath!r}" if meshpath else "mesh diagnostic"
    fix = ("; use the run's full fesom.mesh.diag.nc, or re-extract the region "
           "with utils/extract_fesom_region.py")

    def column(name):
        raw = get_var(name)
        if raw is None:
            return None
        # missing values (masked or NaN) become NaN and are refused below
        col = np.ma.filled(np.ma.asarray(raw, dtype=np.float64), np.nan)
        if col.shape != (n_elem,):
            raise ValueError(
                f"{where}: variable {name!r} has shape {col.shape}, expected "
                f"({n_elem},), one value per element{fix}")
        bad = np.flatnonzero(~np.isfinite(col))
        if bad.size:
            raise ValueError(
                f"{where}: variable {name!r} has a missing or non-finite "
                f"value at element {int(bad[0])} ({bad.size} elements in "
                f"all){fix}")
        return col

    def levels(name):
        col = column(name)
        if col is None:
            return None
        bad = np.flatnonzero((col != np.round(col)) | (col < 1)
                             | (col > n_levels))
        if bad.size:
            e = int(bad[0])
            raise ValueError(
                f"{where}: variable {name!r} must hold integer levels "
                f"1..{n_levels} (1-based, as FESOM2 writes them, on a mesh "
                f"of {n_levels} levels); element {e} has {col[e]:g}{fix}")
        return col.astype(np.int32)

    bottom = column("zbar_e_bottom")
    if bottom is not None:
        bed = np.abs(bottom)
        source = "zbar_e_bottom"
    else:
        nlevels = levels("nlevels")
        if nlevels is None:
            return {}
        bed = sigma_abs[nlevels - 1]
        source = "nlevels"
    last = np.searchsorted(sigma_abs[1:], bed, side="right") - 1
    meta = {
        "elem_bed": bed,
        "uv_data_last_elem": last.astype(np.int32),
        "elem_levels_source": source,
    }
    ulevels = levels("ulevels")
    if ulevels is not None:
        meta["elem_ulevels"] = ulevels
    counts = _level_column(get_var, "nlevels", n_elem, 1, n_levels)
    if counts is not None:
        meta["elem_last_layer"] = counts - np.int32(2)
    return meta


def _level_column(get_var, name: str, n: int, lowest: int, highest: int):
    """The variable ``name`` as int32 ``(n,)``; None when the file has none,
    or one that is not a level ``lowest..highest`` everywhere."""
    raw = get_var(name)
    if raw is None:
        return None
    levels = np.ma.filled(np.ma.asarray(raw, dtype=np.float64), np.nan)
    if levels.shape != (n,) or not np.all((levels >= lowest) & (levels <= highest)):
        return None
    return levels.astype(np.int32)


def _node_level_metadata(get_var, n_levels: int, n_nodes: int) -> dict:
    """The first and last wet layer of every node, as mesh metadata.

    FESOM2 writes per node ``nlevels_nod2D`` (1-based levels: the node has
    ``nlevels_nod2D - 1`` wet layers).  The scalars a module reads end at that
    layer (:func:`kelp.numerics.sampling._bed_columns`), and a missing
    velocity below it counts as zero (:func:`_zero_in_the_ground`).
    ``ulevels_nod2D`` is the first level of the node, 1-based, above 1 under
    an ice-shelf cavity.

    Parameters
    ----------
    get_var : callable
        As in :func:`_elem_level_metadata`.
    n_levels : int
        K, the size of the level table.
    n_nodes : int

    Returns
    -------
    dict
        ``{"node_last_layer": int32 (N,)}`` (0-based).  Empty when the file
        has no such variable, or one that is not a level ``2..K`` at every
        node (the sampler then takes the layer from the bed depth).  With
        cavities, in the nodes or in the elements (``ulevels``), also
        ``"node_first_layer"``, int32 ``(N,)`` (0-based).
    """
    if n_levels < 2:
        return {}
    meta = {}
    last = _level_column(get_var, "nlevels_nod2D", n_nodes, 2, n_levels)
    if last is not None:
        meta["node_last_layer"] = last - np.int32(2)
    first = _level_column(get_var, "ulevels_nod2D", n_nodes, 1, n_levels)
    # a node takes the highest level of its elements: under a strip of ice one element wide
    # every node starts at the surface, and only the elements tell of the cavity
    ice = get_var("ulevels")
    if first is not None and ((first > 1).any() or (
            ice is not None and np.ma.any(np.ma.asarray(ice) > 1))):
        meta["node_first_layer"] = first - np.int32(1)
    return meta


def _full_table(mesh) -> np.ndarray:
    """The mesh's FULL interface table, positive down: the one before
    ``mode.max_levels`` (``mesh.metadata["sigma_full"]``), else
    ``mesh.sigma``."""
    full = (getattr(mesh, "metadata", None) or {}).get("sigma_full")
    return np.abs(np.asarray(mesh.sigma if full is None else full, dtype=np.float64))


def _wet_layers(mesh, layout: str):
    """The first and last wet layer of every node or element.

    The levels in the mesh file decide.  A node without them is as deep as
    the deepest element around it (FESOM2 builds its levels so), or else its
    last wet layer is the deepest one whose mid-depth lies above the bed (the
    rule of :func:`kelp.numerics.sampling._bed_columns`, which also places
    FESOM2's partial bottom cells).  An element without a bed of its own ends
    at the latest with the shallowest of its nodes.

    Parameters
    ----------
    mesh : Mesh
    layout : str
        ``"node"`` or ``"element"``.

    Returns
    -------
    first : ndarray or None
        0-based; None: the surface layer everywhere (no cavities declared).
    last : ndarray or None
        0-based, counted on the full table; None: the mesh tells nothing.
    missing : str
        The variables whose absence made the result a guess (``""``: the
        file declares the levels).
    """
    from ..numerics.sampling import _FLOOR_RTOL
    md = getattr(mesh, "metadata", None) or {}
    z = _full_table(mesh)
    mids = 0.5 * (z[:-1] + z[1:])

    def above(bed):
        last = np.searchsorted(mids * (1.0 + _FLOOR_RTOL), bed, side="left") - 1
        return np.maximum(last, 0)

    if layout == "element":
        first = md.get("elem_ulevels")
        first = None if first is None else first - 1
        last = md.get("elem_last_layer")
        if last is not None:
            return first, last, ""
        if md.get("elem_levels_source") == "zbar_e_bottom":
            return first, above(md["elem_bed"]), ""
        last = _wet_layers(mesh, "node")[1]
        if last is not None:
            nodes = np.asarray(mesh.elem_nodes)
            last = np.where(nodes >= 0, last[nodes], mids.size).min(axis=1)
        return first, last, "nlevels"
    first, last = md.get("node_first_layer"), md.get("node_last_layer")
    if last is not None:
        return first, last, ""
    if md.get("elem_last_layer") is not None:
        nodes = np.asarray(mesh.elem_nodes)
        last = np.zeros(mesh.n_nodes, dtype=np.int64)
        np.maximum.at(last, nodes.ravel(), np.repeat(md["elem_last_layer"], nodes.shape[1]))
        return first, last, ""
    depth = np.asarray(mesh.depth, dtype=np.float64)
    if mids.size == 0 or not (depth > 0.0).any():
        return first, None, "nlevels_nod2D (and no zbar_n_bottom with levels)"
    return first, above(depth), "nlevels_nod2D"


def _source_layer(var, dim: str, index: int, mesh) -> int:
    """The layer of the mesh that entry ``index`` of ``var`` on ``dim`` is:
    ``index`` itself, except in a file cut to some levels whose coordinate
    names the mid-depth of a layer."""
    n = int(var.sizes[dim])
    index = int(index) % n
    z = _full_table(mesh)
    if z.size < 2 or n in (z.size - 1, z.size) or dim not in var.coords:
        return index
    mids = 0.5 * (z[:-1] + z[1:])
    try:
        depth = abs(float(var.coords[dim].values[index]))
    except (TypeError, ValueError):
        return index
    k = int(np.argmin(np.abs(mids - depth)))
    return k if abs(mids[k] - depth) <= 1e-3 * max(1.0, depth) else index


def _record_text(ds, timestep: int) -> str:
    """The record in a message: by its time, since a reader of a prefetch
    window counts from the start of the window."""
    if "time" in ds.coords:
        t = ds["time"].values[timestep]
        if np.issubdtype(np.asarray(t).dtype, np.datetime64):
            return f"the record of {np.datetime_as_string(t, unit='s')}"
        return f"the record of time {t}"
    return f"record {timestep}"


def _has_nan(a: np.ndarray) -> bool:
    """Whether the contiguous array ``a`` holds a NaN: one vectorised pass
    (``min`` hands a NaN on), in four threads for a large field, where it
    waits for the memory."""
    flat = a.reshape(-1)
    if flat.size < 1 << 22:
        return flat.size > 0 and bool(np.isnan(flat.min()))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        return bool(np.isnan(list(pool.map(np.min, np.array_split(flat, 16)))).any())


def _zero_in_the_ground(a: np.ndarray, name: str, mesh, layout: str, layers,
                        ds, timestep: int, *, interfaces: bool = False) -> np.ndarray:
    """``a`` with zero for the missing values (NaN) outside the water.

    Many stores mark the ground below the last wet layer (and the ice above
    a cavity) with a fill value, which arrives here as NaN, and so does
    FESOM2 versions of 2026 (``io_meandata.F90``: every number below 1e-30);
    before, it wrote zeros there.  Both give the same field.  A missing
    value inside the water is refused.

    Parameters
    ----------
    a : ndarray, ``(L, X)`` or ``(X,)``
        One record of a velocity component as read, returned as it is when
        it holds no NaN; never written to (it may be a view of the store).
    name : str
        The variable, for the message.
    layout : str
        ``"node"`` or ``"element"``: the carrier of ``a``.
    layers : sequence of int
        The layer of the full table each row of ``a`` holds; interfaces
        (``interfaces=True``): the interface.  The two ends of the column
        count as outside: no flow crosses the bed, and the flow through the
        sea surface is exactly zero at some nodes of an ordinary record.
    """
    if not _has_nan(a):
        return a
    first, last, missing = _wet_layers(mesh, layout)
    out = np.array(a, copy=True)
    rows = out.reshape(-1, a.shape[-1])
    hole = np.full(a.shape[-1], -1, dtype=np.int64)     # the first one per column
    for row, k in zip(rows, layers):
        gap = np.isnan(row)
        if not gap.any():
            continue
        np.copyto(row, 0.0, where=gap)
        if last is not None:
            gap &= k <= last
            if interfaces:
                gap &= k > (0 if first is None else first)
            elif first is not None:
                gap &= k >= first
        if gap.any():
            hole[gap & (hole < 0)] = k
    where = np.flatnonzero(hole >= 0)
    if where.size == 0:
        return out
    i, k = int(where[0]), int(hole[where[0]])
    noun = "node" if layout == "node" else "element"
    level = f"{'interface' if interfaces else 'layer'} {k} (both counted from 0"
    if last is not None:
        level += f"; the mesh has {int(last[i]) + 1} wet layers there"
    level += ")"
    text = (f"velocity {name!r} has no value inside the water at {where.size} "
            f"{noun}{'s' if where.size > 1 else ''} in {_record_text(ds, timestep)}, the "
            f"first at {noun} {i}, {level}. Missing values are read as zero in "
            "the ground only; fill the gap in the file, or leave this record out of the run.")
    if k == int(layers[0]) == 0 and _knows_no_ice(mesh):
        text += (f" If these {noun}s lie under an ice shelf, do not fill the gap: it is the ice, "
                 "and the mesh file does not tell where that is, because it has no ulevels and "
                 "ulevels_nod2D; use the run's full fesom.mesh.diag.nc, which has both.")
    if missing:
        text += (f" The mesh file has no {missing}, so the wet layers of the {noun}s are "
                 "not known exactly: if these values lie below the bed, use the run's full "
                 "fesom.mesh.diag.nc, or extract the region again with "
                 "utils/extract_fesom_region.py.")
    raise ValueError(text)


def _knows_no_ice(mesh) -> bool:
    """Whether the mesh file has neither of the variables that tell where ice shelves are."""
    md = getattr(mesh, "metadata", None) or {}
    return md.get("node_first_layer") is None and md.get("elem_ulevels") is None


def _warn_of_unknown_ice(u, v, w, mesh, layout: str, ds, timestep: int) -> None:
    """Warn when a record looks as if there were ice shelves that the mesh file does not name.

    Where the mesh has no levels of the ice, an output file with zeros in it is read as resting
    water.  FESOM2 has an exact zero in ``u``, ``v`` in the first layer and in ``w`` below it over
    a whole element, with ``u`` or ``v`` and ``w`` in motion further down, only there: a coast, a
    node on land and water at rest have no such column.  Asked once per mesh, at its first record
    (``mesh.metadata["ice_asked"]``, False after loading);
    one look at the first layer where there is no ice.
    """
    md = getattr(mesh, "metadata", None)
    if (md is None or md.get("ice_asked", True) or not _knows_no_ice(mesh) or u.ndim != 2
            or w.shape[0] < 3):
        return
    md["ice_asked"] = True
    nodes = np.asarray(mesh.elem_nodes)
    still = (u[0] == 0.0) & (v[0] == 0.0)
    if layout == "node":
        still = still[nodes].all(axis=1)
    e = np.flatnonzero(still)
    e = e[(w[1][nodes[e]] == 0.0).all(axis=1)]
    if not e.size:
        return
    at = nodes[e] if layout == "node" else e[:, None]
    moving = ((u[1:, at] != 0.0) | (v[1:, at] != 0.0)).any(axis=(0, 2))
    moving &= (w[2:, nodes[e]] != 0.0).any(axis=(0, 2))
    if moving.any():
        warnings.warn(
            f"{int(moving.sum())} elements have velocities of exactly zero in the first layer above "
            f"moving water in {_record_text(ds, timestep)}: this looks like the ice of ice shelves, "
            "but the mesh file does not tell where they are, because it has no ulevels and "
            "ulevels_nod2D. Particles of this run can enter the ice and stop there. Use the "
            "fesom.mesh.diag.nc of the model run, which has both variables",
            RuntimeWarning, stacklevel=2)


class IceReadArgs(NamedTuple):
    """The ice fields of a pure-ice run (``read_velocities(..., ice=)``; ``u`` and ``v`` are
    the speed of the ice)."""

    conc_var: str
    #: ice at a node: ``A * scale >= floor``, as in the masked interpolation
    floor: float
    scale: float
    #: the volume per area read with the concentration, or None
    volume_var: Optional[str] = None
    #: the thickness of the ice itself read with it, or None
    thickness_var: Optional[str] = None


def _zero_is_missing(da) -> bool:
    """Whether a missing value of a variable may stand for an exact zero: FESOM2 wrote it itself
    and named the mesh in its attributes (``io_meandata.F90``).  Versions from June 2026 on write a
    fill value for a zero, the newest write the zero again, and all give the attribute.  In a file
    without it a missing value means that there is no value."""
    return da.attrs.get("mesh") == "fesom_mesh"


def _zero_on_the_sea(a: np.ndarray, mesh, everywhere: bool = False) -> np.ndarray:
    """A surface field ``(N,)`` with zero for its missing values (NaN).

    Every surface node is water, and FESOM2 of mid-2026 writes a fill value for
    every number below 1e-30 (``io_meandata.F90``): what is missing is an exact
    zero, as the concentration in open water.  Under an ice shelf the value stays
    missing (``ssh`` has no number there), except with ``everywhere``: there is no
    sea ice there either.  ``a`` is not written to (it may be a view of the store).
    """
    if not _has_nan(a):
        return a
    gap = np.isnan(a)
    first = (getattr(mesh, "metadata", None) or {}).get("node_first_layer")
    if first is not None and not everywhere:
        gap &= first <= 0
    out = np.array(a, copy=True)
    out[gap] = 0.0
    return out


def _ice_rest_nodes(mesh) -> np.ndarray:
    """The nodes where the model holds the ice at rest, bool ``(N,)``: both ends of
    every edge of the mesh boundary, and the nodes of every element under an ice
    shelf, those of its front included (``ice_EVP.F90``, ``ice_maEVP.F90``: "sea ice
    velocity boundary condition").  Kept in ``mesh.metadata``."""
    md = mesh.metadata
    if "ice_rest_nodes" not in md:
        nodes = np.asarray(mesh.elem_nodes)
        lo, hi, _, _ = _element_edges(nodes)
        _, at, count = np.unique(lo * np.int64(mesh.n_nodes + 1) + hi, return_index=True,
                                 return_counts=True)
        rest = np.zeros(mesh.n_nodes, dtype=bool)
        rest[lo[at[count == 1]]] = True
        rest[hi[at[count == 1]]] = True
        shelf = np.zeros(len(nodes), dtype=bool)
        if md.get("elem_ulevels") is not None:
            shelf |= md["elem_ulevels"] > 1
        if md.get("node_first_layer") is not None:
            shelf |= ((nodes >= 0) & (md["node_first_layer"][nodes] > 0)).any(axis=1)
        under = nodes[shelf]
        rest[under[under >= 0]] = True
        md["ice_rest_nodes"] = rest
    return md["ice_rest_nodes"]


#: Below this concentration (a fraction) the model takes the ice as absent and sets its speed to 0:
#: ``if (a_ice(n) >= 0.01_WP) then ... else  ! Set velocities to 0 if ice is absent``
#: (``ice_EVP.F90``; the same limit in ``ice_maEVP.F90``).  A mean of 0.01 or more holds a time step
#: with a speed, so no exact zero is missing there.
_ICE_WITH_SPEED = 0.01


def _ice_speed(u, v, conc, scale: float, mesh):
    """The speed of the ice with zero for the values missing (NaN) at the nodes of
    :func:`_ice_rest_nodes` and where the record has less ice than the model moves (``conc *
    scale`` below :data:`_ICE_WITH_SPEED`, whatever the floor of the run), and for one of ``u``,
    ``v`` missing beside a value of the other, if the record holds that component at all.  Where both are missing at
    any other node they stay missing and the masked interpolation leaves the node out.  ``u`` and
    ``v`` are not written to."""
    if not (_has_nan(u) or _has_nan(v)):
        return u, v
    rest = _ice_rest_nodes(mesh) | (conc * scale < _ICE_WITH_SPEED)
    there = np.isfinite(u), np.isfinite(v)
    return tuple(np.where((rest | (other & own.any())) & ~own, a.dtype.type(0.0), a)
                 for a, own, other in ((u, *there), (v, *there[::-1])))


def _refuse_ice_without_speed(u, v, conc, ice: IceReadArgs, names, mesh, ds,
                              timestep: int) -> None:
    """Refuse a record of a pure-ice run with ice (``A * scale`` at least ``floor`` and
    :data:`_ICE_WITH_SPEED`) away from the nodes of :func:`_ice_rest_nodes` and no speed at any of
    them: the file of the speed does not hold the
    record."""
    with np.errstate(invalid="ignore"):
        there = (conc * ice.scale >= max(ice.floor, _ICE_WITH_SPEED)) & ~_ice_rest_nodes(mesh)
    if there.any() and not (there & np.isfinite(u) & np.isfinite(v)).any():
        raise ValueError(
            f"the speed of the ice ({names[0]!r}, {names[1]!r}) has no value in "
            f"{_record_text(ds, timestep)} at any of the {int(there.sum())} nodes with ice "
            f"({ice.conc_var!r}) away from the coast and from the ice shelves; check that the "
            "files of the speed hold this record, or leave it out of the run")


def _mesh_cut(extract: bool) -> dict:
    """The metadata of a mesh file the regional extraction tool wrote (its global attribute
    ``subset_tool``): what cut the mesh out of a larger one; nothing for any other file."""
    return {"mesh_cut": "a regional extract (subset_tool)"} if extract else {}


def _print_elem_levels(meta: dict) -> None:
    """The loaders' progress line on the element bottoms."""
    if meta:
        print(f"    element bottoms: from file ({meta['elem_levels_source']})")
    else:
        print("    element bottoms: not declared (no nlevels or zbar_e_bottom"
              " in the file, or no levels)")


def _load_mesh_nc(nc_path: Path, r_earth: float = 6_367_500.0,
                  rotation_angles=None) -> Mesh:
    """Load FESOM2 mesh from a NetCDF mesh diagnostic file.

    Expected variables (as produced by FESOM2):
        lon(nod2), lat(nod2)              — node coordinates (degrees)
        elements(n3, elem)                — connectivity (1-based)
        nod_in_elem2D(N, nod2)            — precomputed node→element map (1-based, 0=pad)
        nod_in_elem2D_num(nod2)           — count of elements per node
        zbar_n_bottom(nod2)               — nodal bottom depth (optional)
        nz(nz)                            — depth levels (optional)
        nlevels(elem), zbar_e_bottom(elem), ulevels(elem)
                                          — element levels and bed (optional;
                                            declared in ``mesh.metadata`` by
                                            :func:`_elem_level_metadata`)
        nlevels_nod2D(nod2), ulevels_nod2D(nod2)
                                          — node levels (optional; declared by
                                            :func:`_node_level_metadata`)

    Parameters
    ----------
    nc_path : Path
        Path to the mesh NetCDF file.

    Returns
    -------
    Mesh
    """
    import netCDF4 as nc4

    t0 = _time.perf_counter()
    print(f"  Reading mesh from {nc_path.name} ...")

    ds = nc4.Dataset(str(nc_path), "r")

    # --- Coordinates / connectivity / z-levels (convention-agnostic) ---
    lon, lat, elem_nodes, sigma, n_nodes = _resolve_mesh_vars(ds)
    print(f"    {n_nodes:,} nodes  ({_time.perf_counter() - t0:.1f}s)")
    n_elems = elem_nodes.shape[0]
    print(f"    {n_elems:,} elements  ({_time.perf_counter() - t0:.1f}s)")

    # --- Precomputed node-to-element adjacency ---
    # stored (N, nod) or (nod, N); orient to (nod, N), 1-based→0-based, 0→-1
    n2e = np.asarray(ds.variables["nod_in_elem2D"][:], dtype=np.int32)
    if n2e.shape[0] != n_nodes:           # stored (N, nod) -> (nod, N)
        n2e = n2e.T
    n2e = n2e - 1  # Fortran 1-based→0-based; padding 0→-1
    n2e_count = np.asarray(ds.variables["nod_in_elem2D_num"][:], dtype=np.int32)
    # Some mesh-diag files (e.g. this core2 fesom.mesh.diag.nc) ship an
    # *unpopulated* or partially-corrupt nod_in_elem2D while nod_in_elem2D_num
    # is valid. After the 1-based->0-based shift the bad rows become -1, which
    # silently breaks the containing-element search (every particle -> OUTSIDE,
    # nothing advects). Detect that (see _nod_in_elem2d_is_degenerate) and
    # rebuild from the (valid) element connectivity instead.
    if _nod_in_elem2d_is_degenerate(n2e, n2e_count):
        print(f"    nod_in_elem2D is empty/inconsistent — rebuilding node_to_elems from elements ...")
        n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
        print(f"    node_to_elems rebuilt (max_conn={n2e.shape[1]})  ({_time.perf_counter() - t0:.1f}s)")
    else:
        print(f"    node_to_elems precomputed (max_conn={n2e.shape[1]})  ({_time.perf_counter() - t0:.1f}s)")

    # --- Depth ---
    if "zbar_n_bottom" in ds.variables:
        depth = np.abs(np.asarray(ds.variables["zbar_n_bottom"][:], dtype=np.float64))
    else:
        depth = np.zeros(n_nodes, dtype=np.float64)

    # Model-provided element areas (FESOM2 mesh diag) take PRECEDENCE over
    # the spherical-excess fallback: bit-parity with the model build and
    # pole-correct by construction (FESOM2's elem_area is the rotated-frame
    # planar cos-formula, unreproducible without the Euler angles).  Accept
    # only when the squeezed array is exactly 1-D of length n_elems; a
    # genuine extra axis (e.g. a time dim) falls through to the fallback.
    # ``copy=True``: the cache must OWN its buffer (returned by reference).
    elem_areas = None
    if "elem_area" in ds.variables:
        cand = np.squeeze(np.asarray(ds.variables["elem_area"][:],
                                     dtype=np.float64))
        if cand.ndim == 1 and cand.shape[0] == n_elems:
            elem_areas = np.array(cand, dtype=np.float64, copy=True)

    if elem_areas is not None:
        print("    element areas: from file (elem_area)")
    else:
        print("    element areas: not in file -> spherical fallback on demand")

    # --- Element bottoms (nlevels / ulevels / zbar_e_bottom) ---
    variables = ds.variables
    try:
        elem_levels = _elem_level_metadata(
            lambda name: variables[name][:] if name in variables else None,
            sigma, n_elems, meshpath=str(nc_path))
        node_levels = _node_level_metadata(
            lambda name: variables[name][:] if name in variables else None,
            sigma.size, n_nodes)
    except ValueError:
        ds.close()
        raise
    _print_elem_levels(elem_levels)
    cut = _mesh_cut("subset_tool" in ds.ncattrs())

    ds.close()

    # --- Element centres (geographic, the rotation carriers) ---
    print(f"    Computing element centres ...")
    lon_c, lat_c = _compute_elem_centres(lon, lat, elem_nodes)
    print(f"    done  ({_time.perf_counter() - t0:.1f}s)")

    # Near-pole warning on the GEOGRAPHIC nodes, before any rotation.
    _warn_near_pole_fesom2(lat, rotation_angles)

    # Rotate into the model frame (factors from geographic carriers first,
    # then coordinates as points).  Search structures are built AFTER, on
    # the rotated coordinates.
    vec_rot_factors = None
    if rotation_angles is not None:
        (lon, lat, lon_c, lat_c, vec_rot_factors) = _apply_mesh_rotation(
            lon, lat, lon_c, lat_c, rotation_angles)

    mesh = Mesh(
        name="fesom2",
        nodes_lon=lon,
        nodes_lat=lat,
        depth=depth,
        elem_nodes=elem_nodes,
        elem_center_lon=lon_c,
        elem_center_lat=lat_c,
        node_to_elems=n2e,
        node_to_elems_count=n2e_count,
        sigma=sigma,
        vertical_coord="zlevel",
        r_earth=r_earth,
        rotation_angles=rotation_angles,
        metadata={"meshpath": str(nc_path), "source": "netcdf", "ice_asked": False,
                  **elem_levels, **node_levels, **cut},
    )
    if elem_areas is not None:
        mesh._elem_areas = elem_areas
    mesh._vec_rot_factors = vec_rot_factors

    # --- spatial index ---
    print(f"    Building spatial index for {n_nodes:,} nodes ...")
    build_search(mesh)
    print(f"    Spatial index ready  ({_time.perf_counter() - t0:.1f}s)")

    return mesh


# ---------------------------------------------------------------------------
# Zarr mesh reader
# ---------------------------------------------------------------------------

def _load_mesh_zarr(zarr_path: Path, r_earth: float = 6_367_500.0,
                    rotation_angles=None) -> Mesh:
    """Load FESOM2 mesh from a Zarr store.

    Reads the same variables as ``_load_mesh_nc`` but via xarray with the
    Zarr engine.  This is the format produced by ``extract_fesom_region.py``.

    Parameters
    ----------
    zarr_path : Path
        Path to the ``.zarr`` directory store.

    Returns
    -------
    Mesh
    """
    t0 = _time.perf_counter()
    print(f"  Reading mesh from {zarr_path.name} (Zarr) ...")

    ds = xr.open_dataset(str(zarr_path), engine="zarr")

    # --- Coordinates ---
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    n_nodes = lon.shape[0]
    print(f"    {n_nodes:,} nodes  ({_time.perf_counter() - t0:.1f}s)")

    # --- Element connectivity: (n3, E) → (E, 3), 1-based → 0-based ---
    elem_nodes = np.asarray(ds["elements"].values, dtype=np.int32).T  # (E, 3)
    elem_nodes -= 1  # 0-based
    n_elems = elem_nodes.shape[0]
    print(f"    {n_elems:,} elements  ({_time.perf_counter() - t0:.1f}s)")

    # --- Precomputed node-to-element adjacency ---
    # Some mesh-diag files (e.g. the core2 fesom.mesh.diag.nc) ship an
    # *unpopulated* or partially-corrupt nod_in_elem2D while nod_in_elem2D_num
    # is valid. After the 1-based->0-based shift the bad rows become -1, which
    # silently breaks the containing-element search (every particle -> OUTSIDE,
    # nothing advects). Detect that (see _nod_in_elem2d_is_degenerate) and
    # rebuild from the (valid) element connectivity instead.
    if "nod_in_elem2D" in ds and "nod_in_elem2D_num" in ds:
        n2e = np.asarray(ds["nod_in_elem2D"].values, dtype=np.int32).T
        n2e -= 1  # 1-based→0-based; padding 0→-1
        n2e_count = np.asarray(ds["nod_in_elem2D_num"].values, dtype=np.int32)
        if _nod_in_elem2d_is_degenerate(n2e, n2e_count):
            print(f"    nod_in_elem2D is empty/inconsistent — rebuilding node_to_elems from elements ...")
            n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
            print(f"    done  ({_time.perf_counter() - t0:.1f}s)")
        else:
            print(f"    node_to_elems precomputed (max_conn={n2e.shape[1]})  ({_time.perf_counter() - t0:.1f}s)")
    else:
        print(f"    Building node_to_elems from scratch ...")
        n2e, n2e_count = build_node_to_elems(n_nodes, elem_nodes)
        print(f"    done  ({_time.perf_counter() - t0:.1f}s)")

    # --- Depth ---
    if "zbar_n_bottom" in ds:
        depth = np.abs(np.asarray(ds["zbar_n_bottom"].values, dtype=np.float64))
    else:
        depth = np.zeros(n_nodes, dtype=np.float64)

    # --- Depth levels ---
    if "nz" in ds:
        sigma = np.abs(np.asarray(ds["nz"].values, dtype=np.float64))
    else:
        sigma = np.array([], dtype=np.float64)

    # --- Element centres ---
    if "elem_center_lon" in ds and "elem_center_lat" in ds:
        lon_c = np.asarray(ds["elem_center_lon"].values, dtype=np.float64)
        lat_c = np.asarray(ds["elem_center_lat"].values, dtype=np.float64)
    else:
        print(f"    Computing element centres ...")
        lon_c, lat_c = _compute_elem_centres(lon, lat, elem_nodes)

    # Model-provided element areas take PRECEDENCE over the spherical-
    # excess fallback (bit-parity with the model build, pole-correct).
    # Accept only when the squeezed var is exactly 1-D of length n_elems;
    # a genuine extra axis falls through to the fallback.  ``copy=True``:
    # the cache must OWN its buffer (returned by reference to consumers).
    elem_areas = None
    if "elem_area" in ds:
        cand = ds["elem_area"].squeeze()
        if cand.ndim == 1 and cand.shape[0] == n_elems:
            elem_areas = np.array(cand.values, dtype=np.float64, copy=True)

    if elem_areas is not None:
        print("    element areas: from file (elem_area)")
    else:
        print("    element areas: not in file -> spherical fallback on demand")

    # --- Element bottoms (nlevels / ulevels / zbar_e_bottom) ---
    try:
        elem_levels = _elem_level_metadata(
            lambda name: ds[name].values if name in ds.variables else None,
            sigma, n_elems, meshpath=str(zarr_path))
        node_levels = _node_level_metadata(
            lambda name: ds[name].values if name in ds.variables else None,
            sigma.size, n_nodes)
    except ValueError:
        ds.close()
        raise
    _print_elem_levels(elem_levels)
    cut = _mesh_cut("subset_tool" in ds.attrs)

    ds.close()
    print(f"    Zarr mesh loaded  ({_time.perf_counter() - t0:.1f}s)")

    # Near-pole warning on the GEOGRAPHIC nodes, before any rotation.
    _warn_near_pole_fesom2(lat, rotation_angles)

    # Rotate into the model frame (factors from geographic carriers first,
    # then coordinates as points — element centres are rotated as POINTS
    # whether they were read from the store or computed, never recomputed
    # from rotated nodes).  Search structures are built AFTER, rotated.
    vec_rot_factors = None
    if rotation_angles is not None:
        (lon, lat, lon_c, lat_c, vec_rot_factors) = _apply_mesh_rotation(
            lon, lat, lon_c, lat_c, rotation_angles)

    mesh = Mesh(
        name="fesom2",
        nodes_lon=lon,
        nodes_lat=lat,
        depth=depth,
        elem_nodes=elem_nodes,
        elem_center_lon=lon_c,
        elem_center_lat=lat_c,
        node_to_elems=n2e,
        node_to_elems_count=n2e_count,
        sigma=sigma,
        vertical_coord="zlevel",
        r_earth=r_earth,
        rotation_angles=rotation_angles,
        metadata={"meshpath": str(zarr_path), "source": "zarr", "ice_asked": False,
                  **elem_levels, **node_levels, **cut},
    )
    if elem_areas is not None:
        mesh._elem_areas = elem_areas
    mesh._vec_rot_factors = vec_rot_factors

    print(f"    Building spatial index for {n_nodes:,} nodes ...")
    build_search(mesh)
    print(f"    Spatial index ready  ({_time.perf_counter() - t0:.1f}s)")

    return mesh


# ---------------------------------------------------------------------------
# Multi-year directory helpers (one file per variable per year)
# ---------------------------------------------------------------------------

#: Eta variable names tried (in order) when ``mode.var_eta`` is NOT set, in
#: the exact multi-year layout — mirrors the read-side alias list.
_ETA_ALIASES = ("ssh", "eta", "zos")
#: W variable names tried when ``mode.var_w`` is NOT set — mirrors the
#: read-side alias list in ``read_velocities``.
_W_ALIASES = ("w", "wo", "wvel")


def _w_candidates(mode_cfg) -> Tuple[str, ...]:
    """The names under which W is looked for: ``(mode.var_w,)`` when it is
    set, else the default names ``w``, ``wo``, ``wvel`` (in that order)."""
    var_w = getattr(mode_cfg, "var_w", None) if mode_cfg is not None else None
    return (var_w,) if var_w else _W_ALIASES


def _missing_w_message(mode_cfg, *, where: str,
                       present: Optional[Sequence[str]] = None) -> str:
    """The one message of a FESOM2 3-D run whose W is not found.

    Used by the ``prepare`` hook (``where`` = the dataset), the read of a
    record (the last guard) and the multi-year open.  It names the names
    tried and the ways to supply W; ``present`` lists the dataset's
    variables, and gives the hint for a W joined as ``w`` while
    ``mode.var_w`` names another variable.
    """
    var_w = getattr(mode_cfg, "var_w", None) if mode_cfg is not None else None
    if var_w:
        names = f"mode.var_w {var_w!r} not found"
    else:
        names = ("none of the default names 'w', 'wo', 'wvel' found "
                 "(mode.var_w is not set)")
    msg = f"FESOM2 3-D run without a vertical velocity: {names} in {where}"
    if present is not None:
        msg += f" (variables: {', '.join(present)})"
    msg += "."
    if var_w and var_w != "w" and present is not None and "w" in present:
        msg += (" The dataset has 'w', the name under which the reader joins "
                "an attached W (data.ncinput_w, a w*.nc file of a directory): "
                "set mode.var_w: w, or leave it unset.")
    msg += (" Set mode.var_w to the name of the vertical velocity in the "
            "data, attach it (data.ncinput_w next to a single file or store, "
            "a w*.nc file in a directory, a <name>.fesom.<year>.nc family in "
            "a multi-year directory), or reconstruct it from u, v and ssh "
            "with utils/reconstruct_w.py; a run without vertical motion is a "
            f"2-D run (mode.Fdrift3D: false), {ZERO_HINT}.")
    return msg


def _fesom2_var_files(src, name):
    """Sorted yearly files for an EXACT variable token: <name>.fesom.<YYYY>.nc.

    Only files whose token between ``.fesom.`` and the extension parses as an
    integer year are returned (so ``u.fesom.mean.nc`` / ``u.fesom.2020.extra.nc``
    do not masquerade as yearly files and trip the exact-layout path).
    """
    files = [f for f in sorted(src.glob(f"{name}.fesom.*.nc"))
             if _parse_year(f) is not None]
    if not files:
        files = [f for f in sorted(src.glob(f"{name}.fesom.*.zarr"))
                 if _parse_year(f) is not None]
    return files


def _wanted_var_names(mode_cfg, diffusion=None, extra=()):
    """Resolve the variable SPECS to assemble from the config.

    Returns a list of ``(candidates, required, is_w)`` tuples where
    ``candidates`` is the ordered list of acceptable variable names (a
    single name, or an alias list when the name is unset), ``required``
    flags whether a zero-file match must raise, and ``is_w`` marks the W
    spec (its refusal is the message of ``_missing_w_message``):

      - ``var_u`` / ``var_v``       — always required.
      - W: explicit ``var_w``       — required in 3D; else the alias list
        ``w``/``wo``/``wvel`` (still required in 3D — at least one must exist);
        none under ``mode.w_source: zero``.
      - eta: explicit ``var_eta``   — required; else the alias list ``ssh``/
        ``eta``/``zos`` — optional (no raise if none present).
      - explicit ``sample_vars``    — each required.
      - ``extra`` (a pure-ice run's concentration) — each required, after
        ``sample_vars``.
      - ``diffusion.var_az``        — required, when the vertical Az kick
        is active (``enabled`` + ``az_enabled``) in a 3-D run.
    """
    g = lambda a, d: (getattr(mode_cfg, a, None) or d) if mode_cfg else d
    specs = [([g("var_u", "u")], True, False),
             ([g("var_v", "v")], True, False)]
    is_3d = bool(getattr(mode_cfg, "Fdrift3D", False)) if mode_cfg else False
    if is_3d and not no_water_w(mode_cfg):
        specs.append((list(_w_candidates(mode_cfg)), True, True))
    cfg_eta = getattr(mode_cfg, "var_eta", None) if mode_cfg else None
    if cfg_eta:
        specs.append(([cfg_eta], True, False))
    else:
        specs.append((list(_ETA_ALIASES), False, False))
    sv = getattr(mode_cfg, "sample_vars", None) if mode_cfg else None
    if sv:
        for name in sv:
            if name:
                specs.append(([name], True, False))
    for name in extra:
        if name:
            specs.append(([str(name)], True, False))
    az_on = (diffusion is not None
             and getattr(diffusion, "enabled", False)
             and getattr(diffusion, "az_enabled", False))
    var_az = getattr(diffusion, "var_az", None) if az_on else None
    if is_3d and var_az:
        specs.append(([var_az], True, False))
    return specs


def _parse_year(path):
    """Extract the integer year token from ``<name>.fesom.<YYYY>.<ext>``."""
    stem = Path(path).name
    parts = stem.split(".fesom.")
    if len(parts) != 2:
        return None
    tail = parts[1]
    # tail must be EXACTLY "<YYYY>.nc" or "<YYYY>.zarr" — reject
    # "<YYYY>.extra.nc", "mean.nc", "2020.20.nc", etc. so a stray file cannot
    # masquerade as a yearly file and trip the exact-layout path.
    for ext in (".nc", ".zarr"):
        if tail.endswith(ext):
            ytok = tail[: -len(ext)]
            return int(ytok) if (ytok.isdigit() and len(ytok) == 4) else None
    return None


def _warn_year_gap(name, files):
    """Warn (do NOT raise) if the year tokens for a variable are not
    consecutive — temporal interpolation would silently bridge the gap."""
    years = sorted({y for y in (_parse_year(f) for f in files) if y is not None})
    if len(years) < 2:
        return
    missing = [y for y in range(years[0], years[-1] + 1) if y not in years]
    if missing:
        warnings.warn(
            f"multi-year FESOM2: variable {name!r} has non-consecutive years "
            f"{years} (missing {missing}); temporal interpolation would bridge "
            "the gap silently.",
            RuntimeWarning, stacklevel=3)


#: the refusal of a directory pure ice does not read (``open_dataset`` with
#: ``extra_vars``)
_PURE_ICE_LAYOUT = ("pure ice reads a FESOM2 directory only in the yearly layout "
                    "<var>.fesom.<YYYY>.nc with consecutive years; {var}: {found}")


def _year_tokens(files) -> list:
    """The sorted year tokens of ``<name>.fesom.<YYYY>.<ext>`` files."""
    return sorted({y for y in (_parse_year(f) for f in files) if y is not None})


def _refuse_year_gap(name, files):
    """Pure ice: refuse a gap in the year tokens of ``name`` (in place of
    :func:`_warn_year_gap`'s warning; the records would be bridged across
    the missing year)."""
    years = _year_tokens(files)
    missing = [y for y in range(years[0], years[-1] + 1) if y not in years] if years else []
    if missing:
        raise ValueError(_PURE_ICE_LAYOUT.format(
            var=name, found=(f"years {', '.join(map(str, years))} "
                             f"(missing {', '.join(map(str, missing))})")))


def _open_var_mf(files, name, *, check_frame: bool = False):
    """Lazy open_mfdataset for one variable across its yearly files (works for
    a single-file list too — stays dask-backed).

    ``check_frame`` (u and v): the global attributes of every file are read
    header-only and checked by :func:`check_fesom_frame` before the merge —
    the returned bare variable keeps none of them."""
    import xarray as xr
    eng = _detect_engine(files[0])
    if check_frame:
        for f in files:
            with xr.open_dataset(str(f), engine=eng, decode_times=False) as hd:
                check_fesom_frame(hd.attrs, str(f))
    try:
        ds = xr.open_mfdataset(
            [str(f) for f in files], combine="by_coords", engine=eng,
        )
    except ValueError as exc:
        raise ValueError(
            f"multi-year FESOM2: variable {name!r} could not be combined "
            f"across {[Path(f).name for f in files]} on a single ordered time "
            f"axis (duplicate/overlapping timestamps?): {exc}") from exc
    return ds[name].to_dataset(name=name)


def _is_exact_layout(src, mode_cfg):
    """True when ``src`` is an exact per-variable/per-year directory: EITHER
    configured velocity var (``var_u`` or ``var_v``) has >=1 matching
    ``<name>.fesom.<YYYY>.nc`` file.

    OR (not AND): a directory carrying ``u.fesom.*`` but missing ``v.fesom.*``
    is still an exact-layout dir with a broken/missing v — it must enter exact
    mode so the required-var check raises a clear error instead of silently
    falling through to the broad ``u*``/``v*`` glob (which would grab e.g.
    ``vice``).  A ``u.nc``/``v.nc`` directory or a single combined file matches
    neither glob -> ``False`` -> broad-glob path (unchanged)."""
    g = lambda a, d: (getattr(mode_cfg, a, None) or d) if mode_cfg else d
    u_name, v_name = g("var_u", "u"), g("var_v", "v")
    return (len(_fesom2_var_files(src, u_name)) > 0
            or len(_fesom2_var_files(src, v_name)) > 0)


def _validate_merged_time(ds):
    """Validate the merged ``time`` axis: strictly increasing and unique.

    Uses an adjacent ``t[1:] > t[:-1]`` comparison so it works uniformly for
    datetime64, numeric (signed or unsigned), and cftime/object axes — a
    ``np.diff`` would yield ``timedelta``/``datetime.timedelta`` that cannot be
    compared against a scalar ``0`` for cftime, and could wrap for unsigned
    integers.
    """
    if "time" not in ds.dims:
        return
    t = ds["time"].values
    if t.size < 2:
        return
    if not bool(np.all(t[1:] > t[:-1])):
        raise ValueError(
            "multi-year FESOM2: merged time axis is not strictly increasing "
            "(duplicate, overlapping, or misordered timestamps across the "
            "yearly files).")


def _multifile_open(src, mode_cfg, diffusion=None, extra=()):
    """Lazy per-variable open_mfdataset + merge across years.

    Returns a merged xr.Dataset (dask-backed) when ``src`` is an exact
    per-variable/per-year layout (``var_u``/``var_v`` each match
    ``<name>.fesom.*.nc``), else ``None`` (fall through to the broad-glob
    path).  Required variables with zero matching files raise a clear
    ``ValueError`` naming the var + glob.  ``diffusion`` (when the Az
    kick is active) adds ``var_az`` to the assembled family: the model
    stores ``Av.fesom.<year>.nc`` per year like every other variable.

    ``extra`` (a pure-ice run: the concentration) adds required names after
    ``sample_vars``; with it, ``var_u``, ``var_v`` and each extra name must
    have consecutive year tokens (a gap is refused here, where the other
    variables get the warning of :func:`_warn_year_gap`) and the years of
    ``var_u`` (a name without a file for one of them is refused as a
    required variable).  ``extra=()`` keeps every rule as it was.
    """
    import xarray as xr
    if not _is_exact_layout(src, mode_cfg):
        return None
    g = lambda a, d: (getattr(mode_cfg, a, None) or d) if mode_cfg else d
    strict = ({g("var_u", "u"), g("var_v", "v")} | {str(n) for n in extra if n}
              if extra else set())
    years_of = {}
    parts, seen = [], set()
    for i_spec, (candidates, required, is_w) in enumerate(
            _wanted_var_names(mode_cfg, diffusion, extra)):
        opened = None
        for name in candidates:
            files = _fesom2_var_files(src, name)
            if not files:
                continue
            opened = name
            if name in seen:        # already assembled (e.g. listed twice)
                break
            seen.add(name)
            if name in strict:
                _refuse_year_gap(name, files)
                years_of[name] = _year_tokens(files)
            else:
                _warn_year_gap(name, files)
            # the first two specs are u and v: their files carry the frame
            parts.append(_open_var_mf(files, name, check_frame=i_spec < 2))
            break
        if opened is None and required:
            tried = " / ".join(f"{c}.fesom.*.nc" for c in candidates)
            if is_w:
                raise ValueError(_missing_w_message(
                    mode_cfg, where=(f"the multi-year directory {src} "
                                     f"(no file matched {tried})")))
            raise ValueError(
                f"multi-year FESOM2: required variable {candidates[0]!r} not "
                f"found (no files matched {tried} under {src}).")
    if not parts:
        return None
    u_name = g("var_u", "u")
    if strict and u_name in years_of:
        for name, years in years_of.items():
            missing = [y for y in years_of[u_name] if y not in years]
            if missing:
                for p in parts:
                    p.close()
                raise ValueError(
                    f"multi-year FESOM2: required variable {name!r} has no file for the "
                    f"years {missing} that {u_name!r} covers (no "
                    f"{name}.fesom.<YYYY>.nc for them under {src}).")
    # join="exact" makes a mixed-cadence family (monthly u vs daily w) fail
    # loudly: xarray raises AlignmentError on newer versions and a plain
    # ValueError on older ones (AlignmentError did not exist before ~2023.8).
    # Catch by the shared ValueError base (AlignmentError subclasses it) and
    # relabel with the cadence hint — independent of the class name being
    # importable from the installed xarray.
    try:
        merged = xr.merge(parts, join="exact")
    except ValueError as exc:
        raise ValueError(
            "multi-year FESOM2 open failed (mixed time cadence across the "
            f"selected variables? — they must share a time axis): {exc}"
        ) from exc
    _validate_merged_time(merged)
    return merged


# ---------------------------------------------------------------------------
# Auxiliary streams (``data.aux_streams.<name>`` with ``reader: fesom2``)
# ---------------------------------------------------------------------------

def _stream_prefix(spec) -> str:
    return spec.prefix


def _stream_files(spec, names: Sequence[str]) -> list:
    """The files of a FESOM2 stream, in ``path`` order.

    A folder (not a Zarr store) is read only in the yearly layout: for each
    source name its ``<name>.fesom.<YYYY>.nc`` (or ``.zarr``) files
    (:func:`_fesom2_var_files`); a folder without them is refused before any
    broad glob, and so is a source name without yearly files in a folder
    that has them.  Any other entry (a file, a Zarr store, a glob, a
    reference) is expanded by :func:`kelp.readers.streams.stream_paths`.
    """
    import dataclasses

    from .streams import _is_zarr_dir, stream_paths
    prefix = _stream_prefix(spec)
    out: list = []
    for entry in spec.path:
        p = Path(str(entry)).expanduser()
        if p.is_dir() and not _is_zarr_dir(p):
            found = {n: _fesom2_var_files(p, n) for n in names}
            if not any(found.values()):
                near = sorted(q.name for q in p.iterdir())[:6]
                seen = f" (found: {', '.join(near)})" if near else ""
                raise ValueError(
                    f"{prefix}a FESOM2 stream reads a folder only in the yearly layout "
                    f"<var>.fesom.<YYYY>.nc (or .zarr); {p} holds no such file of "
                    f"{', '.join(names)}{seen}; name the files (a glob for output "
                    "split by month) or the store holding the variables in path")
            for n, files in found.items():
                if not files:
                    raise ValueError(
                        f"{prefix}{n}: no file {n}.fesom.<YYYY>.nc (or .zarr) in {p}, which "
                        "holds the yearly layout; every variable of the stream needs its "
                        "yearly files there")
                for f in files:
                    if str(f) not in out:
                        out.append(str(f))
        else:
            for f in stream_paths(dataclasses.replace(spec, path=(str(entry),))):
                if f not in out:
                    out.append(f)
    return out


def _check_stream_node_var(raw, name: str, n_nodes: int, prefix: str, path: str) -> None:
    """A FESOM2 stream variable is a node field of the run's mesh:
    ``(time, [vertical,] node)`` with the node dimension of the mesh's node
    count; an element dimension is refused (node fields only)."""
    dims = tuple(raw[name].dims)
    vert = [d for d in dims if d in _VERT_DIMS]
    horiz = [d for d in dims if d != "time" and d not in _VERT_DIMS]
    elem = [d for d in horiz if d in _ELEM_DIM_HINTS]
    if elem:
        raise ValueError(
            f"{prefix}{name}: {path} holds it on the elements ({elem[0]!r}); a FESOM2 "
            "stream reads node fields only in this version")
    if len(horiz) != 1 or len(vert) > 1:
        raise ValueError(
            f"{prefix}{name}: its dimensions {dims} in {path} are not (time, [nz1 | nz | "
            "depth | level,] node); a FESOM2 stream reads node fields only")
    size = int(raw.sizes[horiz[0]])
    if size != int(n_nodes):
        raise ValueError(
            f"{prefix}{name}: {path} has {size} nodes on {horiz[0]!r}, the run's mesh "
            f"{int(n_nodes)}; a FESOM2 stream must be on the run's own mesh")


def _check_stream_fesom2_mesh(mesh, prefix: str) -> None:
    """A FESOM2 stream is read on a FESOM2 run's mesh only (checked before
    any file is opened, so another mesh is named, not a node count)."""
    if getattr(mesh, "name", None) != "fesom2":
        raise ValueError(
            f"{prefix}a fesom2 stream is read on the mesh of a FESOM2 run (mesh.type: "
            "fesom2) only; its values are node fields of that mesh")


def _full_interfaces(mesh) -> int:
    """K: the size of the mesh's FULL interface table (the one before
    ``mode.max_levels``, ``mesh.metadata["sigma_full"]``), else of
    ``mesh.sigma``."""
    return int(_full_table(mesh).size)


# ---------------------------------------------------------------------------
# Eddy-induced velocity (``data.eddy_velocity``)
#
# FESOM2 adds it to the current for the transport of heat and salt alone
# (``oce_ale_tracer.F90``: ``UV = UV + fer_UV``, ``Wvel = Wvel + fer_Wvel``, taken
# off again afterwards), so ``u``, ``v``, ``unod``, ``vnod``, ``w`` do not hold it.
# ``io_meandata.F90`` writes ``bolus_u``, ``bolus_v`` on the elements, ``bolus_w``
# on the nodes, positive up.
# ---------------------------------------------------------------------------

def _elements_to_nodes(a: np.ndarray, area: np.ndarray, elem_nodes: np.ndarray,
                       first: Optional[np.ndarray], last: np.ndarray,
                       n_nodes: int) -> np.ndarray:
    """A layer field of the elements on the nodes, as the model makes ``unod`` from ``u``.

    ``oce_dyn.F90``, ``compute_vel_nodes``: the sum of ``UV * elem_area`` over the elements
    around the node divided by that of ``elem_area``, an element left out where ``nlevels - 1 <
    nz`` or ``nz < ulevels`` (levels from 1).

    Parameters
    ----------
    a : ndarray, shape (L, E)
        The first ``L`` layers, finite.
    area : ndarray, shape (E,)
        The same in every layer.
    elem_nodes : ndarray of int, shape (E, 3)
    first, last : ndarray of int, shape (E,)
        The first and the last layer of the water of every element, from 0; ``first`` None: 0.
    n_nodes : int

    Returns
    -------
    ndarray, float64, shape (L, n_nodes)
        0 at a node without an element in the layer.
    """
    out = np.zeros((a.shape[0], n_nodes), dtype=np.float64)
    for k, row in enumerate(a):
        wet = last >= k
        if first is not None:
            wet &= first <= k
        weight = np.where(wet, area, 0.0)
        total, whole = np.zeros(n_nodes), np.zeros(n_nodes)
        for corner in elem_nodes.T:
            total += np.bincount(corner, weight * row, n_nodes)
            whole += np.bincount(corner, weight, n_nodes)
        np.divide(total, whole, out=out[k], where=whole > 0.0)
    return out


def _turn_factors(mesh, layout: str, axes) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(c, s)`` at every node or element: ``u_geo = c*u - s*v``, ``v_geo = s*u + c*v`` turns a
    vector from the axes of the model's rotated grid (Euler angles ``axes``) to east and north,
    as ``vector_r2g`` of ``gen_modules_rotate_grid.F90``.  None for geographic axes.

    A mesh with ``mesh.rotation`` holds rotated coordinates: the vector is turned to the axes of
    that frame and from there to east and north by the factors of the mesh
    (``mesh._vec_rot_factors``), with which the sum goes back into the frame.  The geographic
    longitude, unknown at the pole, is not needed again."""
    if axes is None:
        return None
    from ..core.rotation import euler_matrix, unrotate_vectors
    lon, lat = ((mesh.nodes_lon, mesh.nodes_lat) if layout == "node" else
                (mesh.elem_center_lon, mesh.elem_center_lat))
    grid = euler_matrix(*axes)
    if mesh.rotation_angles is not None:
        grid = grid @ euler_matrix(*mesh.rotation_angles).T
    c, s = unrotate_vectors(np.ones(lon.size), np.zeros(lon.size), lon, lat, grid)
    if mesh.rotation_angles is not None:
        c_mesh, s_mesh = mesh._vec_rot_factors[layout]
        c, s = c * c_mesh + s * s_mesh, s * c_mesh - c * s_mesh
    return c, s


def _check_eddy_var(raw, name: str, mesh, prefix: str, path: str, *, interfaces: bool) -> None:
    """Refuse a variable of the eddy-induced velocity that is not on the mesh of the run: layers
    on elements or nodes, or (``interfaces``) all interfaces on the nodes."""
    da, where = raw[name], f"{prefix}{name}: {Path(path).name}"
    dims = [d for d in da.dims if d != "time"]
    vert = [d for d in dims if d in _VERT_DIMS]
    if len(dims) != 2 or len(vert) != 1:
        raise ValueError(f"{where} holds it on {tuple(da.dims)}; valid: (time, nz1, elem) or "
                         "(time, nz1, nod2), the vertical part (time, nz, nod2)")
    try:
        layout = _classify_layout_meta(da, mesh)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    if interfaces and layout != "node":
        raise ValueError(f"{where} holds it on the elements; it must be on the nodes")
    levels = _full_interfaces(mesh) - (not interfaces)
    across = next(d for d in dims if d not in vert)
    for dim, need, noun in ((across, mesh.n_nodes if layout == "node" else mesh.n_elements,
                             f"{layout}s"),
                            (vert[0], levels, "interfaces" if interfaces else "layers")):
        if da.sizes[dim] != need:
            has = noun if dim == across else "entries"
            raise ValueError(f"{where} has {da.sizes[dim]} {has} on {dim!r}, the mesh of the run "
                             f"{need}{'' if dim == across else ' ' + noun}; it must be on the "
                             "mesh of the run, with all its levels")


def _eddy_of_record(ds, timestep: int, mesh, mode_cfg, layout: str, dtype, u, u_name: str):
    """``(u, v, w)`` of the eddy-induced velocity to add to the current of a record: on its layout,
    geographic, positive down.  None for a dataset without one; the arrays are not to be written
    to."""
    if EDDY_POSITION not in ds.coords:
        return None
    from ._eddy import eddy_source
    source, prefix = eddy_source(ds), "data.eddy_velocity: "
    if source is None:
        raise ValueError(f"{prefix}{_record_text(ds, timestep)} has a place between its records, "
                         "but the dataset has lost its files; open it as a run does")
    position = float(ds[EDDY_POSITION].values[timestep])
    if np.isnan(position):
        raise ValueError(f"{prefix}{_record_text(ds, timestep)} lies outside the time its records "
                         "cover")
    parts = source.at(position, mesh, mode_cfg, layout, dtype)
    if parts[0].shape != u.shape:
        raise ValueError(f"{prefix}the current {u_name!r} has the shape {u.shape}, the "
                         f"eddy-induced velocity {parts[0].shape}; valid: a current on all layers "
                         "of the mesh")
    return parts


# ---------------------------------------------------------------------------
# Reader class
# ---------------------------------------------------------------------------

@register("fesom2")
class Fesom2Reader:
    """Reader for FESOM2 meshes and velocity output."""

    one_path = ("one file or Zarr store, or as data.ncinput a directory with u*.nc and v*.nc or with "
                "<variable>.fesom.<year>.nc")

    @staticmethod
    def load_mesh(mesh_cfg) -> Mesh:
        """Load FESOM2 mesh from a directory, NetCDF, or Zarr file.

        Accepts:
          - A directory containing ``nod2d.out`` and ``elem2d.out`` (ASCII).
          - A single ``.nc`` file (``fesom.mesh.diag.nc`` or similar).
          - A ``.zarr`` directory store (as produced by ``extract_fesom_region``).

        Parameters
        ----------
        mesh_cfg : MeshConfig (or any object with a ``.meshpath`` attribute)

        Returns
        -------
        Mesh
        """
        mesh_path = Path(set_meshpath(mesh_cfg)).expanduser()

        # Earth radius: explicit config override, else the FESOM2 family
        # default (the FESOM namelist value 6_367_500 m).  Used by the
        # spherical-excess area fallback; model-provided areas ignore it.
        r_earth = (getattr(mesh_cfg, "r_earth", None) or 6_367_500.0)

        # Coordinate-frame rotation (FESOM2-only): None | "fesom2" | [a,b,g].
        rotation_angles = _resolve_rotation_angles(mesh_cfg)

        # Zarr mesh store
        if _detect_engine(mesh_path) == "zarr":
            return _load_mesh_zarr(mesh_path, r_earth=r_earth,
                                   rotation_angles=rotation_angles)

        # NetCDF mesh file
        if mesh_path.suffix.lower() == ".nc" and mesh_path.is_file():
            return _load_mesh_nc(mesh_path, r_earth=r_earth,
                                 rotation_angles=rotation_angles)

        # ASCII mesh directory (legacy)
        if not mesh_path.is_dir():
            raise FileNotFoundError(
                f"FESOM2 mesh path not found: {mesh_path}  "
                f"(expected .nc, .zarr, or directory with nod2d.out/elem2d.out)"
            )
        nod_file = mesh_path / "nod2d.out"
        elem_file = mesh_path / "elem2d.out"
        if not nod_file.exists():
            raise FileNotFoundError(f"Missing {nod_file}")
        if not elem_file.exists():
            raise FileNotFoundError(f"Missing {elem_file}")

        lon, lat = _read_nod2d(nod_file)
        elem_nodes = _read_elem2d(elem_file)
        lon_c, lat_c = _compute_elem_centres(lon, lat, elem_nodes)
        depth = _read_node_depth(mesh_path, lon.shape[0])
        sigma = _read_sigma_levels(mesh_path)

        n2e, n2e_count = build_node_to_elems(lon.shape[0], elem_nodes)

        # Near-pole warning on the GEOGRAPHIC nodes, before any rotation.
        _warn_near_pole_fesom2(lat, rotation_angles)

        # Rotate into the model frame (factors from geographic carriers
        # first, then coordinates as points).  build_search runs AFTER, on
        # the rotated coordinates.
        vec_rot_factors = None
        if rotation_angles is not None:
            (lon, lat, lon_c, lat_c, vec_rot_factors) = _apply_mesh_rotation(
                lon, lat, lon_c, lat_c, rotation_angles)

        mesh = Mesh(
            name="fesom2",
            nodes_lon=lon,
            nodes_lat=lat,
            depth=depth,
            elem_nodes=elem_nodes,
            elem_center_lon=lon_c,
            elem_center_lat=lat_c,
            node_to_elems=n2e,
            node_to_elems_count=n2e_count,
            sigma=sigma,
            vertical_coord="zlevel",
            r_earth=r_earth,
            rotation_angles=rotation_angles,
            metadata={"meshpath": str(mesh_path), "ice_asked": False},
        )
        mesh._vec_rot_factors = vec_rot_factors
        # ASCII meshes never carry model areas; spherical-excess is used.
        print("    element areas: not in file -> spherical fallback on demand")
        build_search(mesh)
        return mesh

    @staticmethod
    def open_dataset(path: str, v_path=None, w_path=None, mode_cfg=None,
                     diffusion=None, extra_vars: Sequence[str] = ()) -> xr.Dataset:
        """Open FESOM2 velocity dataset.

        Accepts:
          - A single NetCDF or Zarr file/store with u, v [, ssh] variables.
          - Separate u/v/w files via ``v_path`` and ``w_path``.
          - A multi-year directory in the ``<var>.fesom.<year>.nc`` layout
            (one file per variable per year): when ``mode_cfg`` is supplied,
            exact per-variable globs (from ``mode.var_*``/``sample_vars``) are
            opened lazily via ``xr.open_mfdataset`` and merged across years.
          - A directory containing ``u*.nc``/``v*.nc`` or ``u*.zarr``/``v*.zarr``
            (plus optional ``w*``/``ssh*``).  Any other per-variable file in
            the directory (``temp*``, ``salt*``, ...) is merged too, so
            ``mode.sample_vars`` can sample it; files with ``mesh`` in the
            name and variables on non-FESOM2 dims are skipped.

        Parameters
        ----------
        path : str
            Path to file, Zarr store, or directory.
        v_path : str or None
            Separate v-velocity file.  Refused when it is another file than
            ``path`` and both hold the variable of ``mode.var_v``, and when it
            does not exist.
        w_path : str or None
            Separate w-velocity file.
        mode_cfg : ModeConfig or None
            When given and ``path`` is a directory, enables the multi-year
            per-variable layout: the requested variable family (resolved from
            ``var_u``/``var_v``/``var_w``/``var_eta``/``sample_vars``) is
            assembled from ``<var>.fesom.<year>.nc`` files.  Single-year
            directories fall through to the broad-glob behaviour.
        diffusion : DiffusionConfig or None
            When the vertical Az kick is active (``enabled`` +
            ``az_enabled`` + ``var_az``), the multi-year exact layout also
            assembles the ``var_az`` family (e.g. ``Av.fesom.<year>.nc``).
            Ignored otherwise; single files/broad-glob dirs are unaffected
            (Az is then read from the opened dataset directly).
        extra_vars : sequence of str
            Names a pure-ice run reads besides the configured ones (the
            concentration).  Non-empty, it selects the pure-ice rules: a
            directory is read only in the yearly layout, each name assembled
            like ``mode.sample_vars``, with consecutive years for ``var_u``,
            ``var_v`` and these names (else refused before the broad glob:
            :data:`_PURE_ICE_LAYOUT`).  Empty (every other run): the rules
            above, unchanged.

        Returns
        -------
        xr.Dataset
        """
        src = Path(path).expanduser()
        engine = _detect_engine(src)
        # Without mode_cfg the reader cannot know that a run is 2-D: a W
        # that does not fit is then refused rather than skipped.
        w_needed = (mode_cfg is None or bool(getattr(mode_cfg, "Fdrift3D", False))
                    ) and not no_water_w(mode_cfg)

        if src.is_dir() and engine != "zarr" and (v_path or w_path):
            warnings.warn(
                "open_dataset: data.ncinput_v / data.ncinput_w are ignored when "
                "data.ncinput is a directory (the directory's own v*/w* files "
                "are used); point data.ncinput at the u file to attach them",
                RuntimeWarning, stacklevel=2)

        # Multi-year per-variable layout: <var>.fesom.<year>.nc, exact globs
        # from the config; lazy open_mfdataset + merge.  _multifile_open raises
        # clear ValueErrors itself (missing required var, mixed cadence,
        # non-monotonic time); returns None for a non-exact dir (broad-glob
        # fallthrough below).
        pure_ice = bool(extra_vars)
        if src.is_dir() and mode_cfg is not None:
            merged = _multifile_open(src, mode_cfg, diffusion,
                                     extra=tuple(extra_vars))
            if merged is not None:
                return merged
        if pure_ice and src.is_dir() and engine != "zarr":
            # not the yearly layout: the broad u*/v* glob below would take
            # the first pair it finds
            u_name = (getattr(mode_cfg, "var_u", None) if mode_cfg else None) or "u"
            near = sorted(p.name for p in src.iterdir()
                          if p.name.startswith(u_name))[:6]
            found = f"no file {u_name}.fesom.<YYYY>.nc or .zarr in {src}"
            if near:
                found += f" (found: {', '.join(near)})"
            raise ValueError(_PURE_ICE_LAYOUT.format(var=u_name, found=found))
        # Mixed-layout guard: per-year Az files in a directory whose
        # velocities did NOT enter the exact layout would fall to the
        # broad glob and silently use a single year of Az.
        if src.is_dir() and diffusion is not None:
            _az_on = (getattr(diffusion, "enabled", False)
                      and getattr(diffusion, "az_enabled", False))
            _va = getattr(diffusion, "var_az", None) if _az_on else None
            if _va and len(_fesom2_var_files(src, _va)) >= 1:
                # Even ONE yearly-pattern Az file here is anomalous: the
                # broad glob would outer-align it against the velocity
                # time axis and the NaN padding would silently zero the
                # kick outside that year (round-2 review).
                raise ValueError(
                    f"mixed layout: {_va}.fesom.<year> file(s) present "
                    "but the velocity variables are not in the exact "
                    "per-variable layout — use the exact layout for the "
                    "whole family or pre-concatenate the Az variable"
                )

        # Single file or Zarr store (not a directory of split files)
        if src.is_file() or engine == "zarr":
            ds_u = xr.open_dataset(src, engine=engine)
            try:
                check_fesom_frame(ds_u.attrs, str(src))
            except ValueError:
                ds_u.close()
                raise
            # Standardise names
            renames = {}
            for alias, std in [("ua", "u"), ("u_vel", "u"),
                               ("va", "v"), ("v_vel", "v")]:
                if alias in ds_u and std not in ds_u:
                    renames[alias] = std
            if renames:
                ds_u = ds_u.rename(renames)
                for alias, std in renames.items():
                    ds_u[std].attrs["name_in_files"] = alias

            # mode.var_v names the variable of the separate v file (e.g. vnod;
            # pure ice: vice), attached under its own name — the u file may
            # hold another v
            var_v = _resolve_uv_names(ds_u, mode_cfg)[1]
            named = pure_ice or var_v != "v"
            if v_path is not None:
                try:
                    _check_v_file(ds_u, src, Path(v_path).expanduser(), var_v)
                except (FileNotFoundError, ValueError):
                    ds_u.close()
                    raise
            if named and v_path is not None and var_v not in ds_u:
                vp = Path(v_path).expanduser()
                ds_v = xr.open_dataset(vp, engine=_detect_engine(vp))
                try:
                    check_fesom_frame(ds_v.attrs, str(vp))
                    if var_v not in ds_v:
                        raise ValueError(
                            f"data.ncinput_v {vp} has no variable {var_v}; "
                            f"variables present: {sorted(map(str, ds_v.data_vars))}")
                    ds_u[var_v] = _align_onto_time_axis(
                        ds_u, ds_v[var_v], f"v file {vp}", f"the u file {src}",
                        require_time=True)
                except ValueError:
                    ds_v.close()
                    ds_u.close()
                    raise
            # Merge separate v file if provided
            elif not named and v_path is not None and "v" not in ds_u:
                vp = Path(v_path).expanduser()
                ds_v = xr.open_dataset(vp, engine=_detect_engine(vp))
                try:
                    check_fesom_frame(ds_v.attrs, str(vp))
                except ValueError:
                    ds_v.close()
                    ds_u.close()
                    raise
                v_renames = {}
                for alias, std in [("va", "v"), ("v_vel", "v")]:
                    if alias in ds_v and std not in ds_v:
                        v_renames[alias] = std
                if v_renames:
                    ds_v = ds_v.rename(v_renames)
                v_key = "v" if "v" in ds_v else list(ds_v.data_vars)[0]
                try:
                    ds_u["v"] = _align_onto_time_axis(
                        ds_u, _joined_as(ds_v[v_key], "v"), f"v file {vp}", f"the u file {src}",
                        require_time=True)
                except ValueError:
                    ds_v.close()
                    ds_u.close()
                    raise

            # Merge separate w file if provided
            if w_path is not None and "w" not in ds_u:
                wp = Path(w_path).expanduser()
                ds_w = xr.open_dataset(wp, engine=_detect_engine(wp))
                w_key = "w" if "w" in ds_w else list(ds_w.data_vars)[0]
                # A W covering only part of u's records (a reconstruct_w
                # time_range sub-run) attaches with NaN elsewhere;
                # read_velocities refuses such a record when it is needed.
                try:
                    ds_u["w"] = _align_onto_time_axis(
                        ds_u, _joined_as(ds_w[w_key], "w"), f"w file {wp}", f"the u file {src}",
                        allow_missing=True, require_time=True,
                        hint=_W_FILE_HINT)
                except ValueError as exc:
                    ds_w.close()
                    if w_needed:
                        ds_u.close()
                        raise
                    # a 2-D run never reads W (e.g. ncinput_w kept from a
                    # 3-D config): skip it, as the directory layout does
                    warnings.warn(f"open_dataset: skipping the w file {wp.name}: "
                                  f"{exc}", RuntimeWarning, stacklevel=2)

            return ds_u

        if not src.is_dir():
            raise FileNotFoundError(f"Path not found: {src}")

        # Directory: look for split files (NetCDF or Zarr)
        u_files = sorted(src.glob("u*.nc")) or sorted(src.glob("u*.zarr"))
        v_files = sorted(src.glob("v*.nc")) or sorted(src.glob("v*.zarr"))
        if not u_files or not v_files:
            raise FileNotFoundError(
                f"Directory {src} must contain u*/v* files (.nc or .zarr)."
            )
        opened = []

        def _open(p):
            d = xr.open_dataset(p, engine=_detect_engine(p))
            opened.append(d)
            return d

        try:
            ds_u = _open(u_files[0])
            ds_v = _open(v_files[0])
            check_fesom_frame(ds_u.attrs, str(u_files[0]))
            check_fesom_frame(ds_v.attrs, str(v_files[0]))

            # Pick the velocity variable (may have different names)
            u_key = "u" if "u" in ds_u else list(ds_u.data_vars)[0]
            v_key = "v" if "v" in ds_v else list(ds_v.data_vars)[0]

            u_da = _joined_as(ds_u[u_key], "u")
            # Every member is attached by its time LABELS when the dataset is
            # assembled (an outer join): a file on another record axis would
            # stretch the axis and pad the velocities with NaN.  Each member is
            # re-positioned onto u's records first (_align_onto_time_axis); v
            # must cover them, W may cover part of them (refused per record at
            # read time) and is skipped with a warning in 2-D, ssh and the
            # optional extras are skipped with a warning when they do not fit.
            u_name = u_files[0].name
            datasets = {"u": u_da, "v": _align_onto_time_axis(
                u_da, _joined_as(ds_v[v_key], "v"), f"v file {v_files[0].name}",
                f"the u file {u_name}", require_time=True)}

            def _optional(name, da, fname, **kw):
                try:
                    datasets[name] = _align_onto_time_axis(
                        u_da, da, f"{fname}", f"the u file {u_name}", **kw)
                except ValueError as exc:
                    if name == "w" and w_needed:
                        raise
                    warnings.warn(f"open_dataset: skipping {name!r} from "
                                  f"{fname}: {exc}", RuntimeWarning, stacklevel=3)

            # Check for W
            w_files = sorted(src.glob("w*.nc")) or sorted(src.glob("w*.zarr"))
            if w_files:
                ds_w = _open(w_files[0])
                w_key = "w" if "w" in ds_w else list(ds_w.data_vars)[0]
                _optional("w", _joined_as(ds_w[w_key], "w"), w_files[0].name,
                          allow_missing=True, require_time=True, hint=_W_FILE_HINT)

            # Check for SSH
            ssh_files = sorted(src.glob("ssh*.nc")) or sorted(src.glob("ssh*.zarr"))
            if ssh_files:
                ds_ssh = _open(ssh_files[0])
                ssh_key = "ssh" if "ssh" in ds_ssh else list(ds_ssh.data_vars)[0]
                _optional("ssh", ds_ssh[ssh_key], ssh_files[0].name,
                          allow_missing=True, warn_missing=True)

            # Merge any remaining per-variable files (temp*, salt*, ...) so
            # trajectory sampling (``mode.sample_vars``) can reach them — raw
            # FESOM2 output and extract_fesom_region both store one variable
            # per file.  Two guards: mesh-diagnostic stores are skipped by
            # name, and variables on alien grids (dims outside the known
            # FESOM2 set) are skipped silently — they cannot be sampled and
            # would only risk dimension-alignment errors.
            matched = {f for group in (u_files, v_files, w_files, ssh_files)
                       for f in group}
            extra_files = [
                f for f in sorted(src.glob("*.nc")) + sorted(src.glob("*.zarr"))
                if f not in matched and "mesh" not in f.name.lower()
            ]
            known_dims = {"time", "nz1", "nz", "nod2", "elem",
                          "node", "sigma", "depth", "level"}
            for f in extra_files:
                try:
                    ds_x = _open(f)
                except Exception as exc:  # unreadable → skip, but say so
                    warnings.warn(f"open_dataset: skipping unreadable {f.name}: "
                                  f"{exc}", RuntimeWarning, stacklevel=2)
                    continue
                for var in ds_x.data_vars:
                    if var not in datasets and set(ds_x[var].dims) <= known_dims:
                        _optional(var, ds_x[var], f.name, allow_missing=True,
                                  warn_missing=True)

            return xr.Dataset(datasets)
        except BaseException:
            for d in opened:          # no file left open on refusal
                d.close()
            raise

    @staticmethod
    def read_scalar_fields(ds, timestep, mesh, varnames, mode_cfg=None, *,
                           layer_names: Optional[Collection[str]] = None,
                           ice_names: Collection[str] = (), as_read: Collection[str] = ()):
        """Read node-based scalar fields for trajectory sampling (TODO 2.4).

        Returns {name: (N,) | (K-1, N) | (K, N) float64}; the vertical dim
        is trimmed consistently with mesh.sigma (already max_levels-trimmed
        by run_tracking).  Raises ValueError for missing or non-node-based
        variables.  In 3-D the rows of a layer field in the ice above a cavity
        hold the value of the node's first wet layer
        (:func:`kelp.numerics.ceiling.fill_above`); an interface field stays.

        ``layer_names`` (auxiliary streams): decides the kind of a field on a
        ``depth`` / ``level`` dimension — a name in it is a layer field (the
        first ``K_t - 1`` entries kept), any other name an interface field
        (``K_t`` kept).  ``None`` (every other caller): a layer field when
        its size is below ``K_t`` or it has one entry fewer than the
        dataset's ``nz`` dimension, else an interface field.  ``nz1`` and
        ``nz`` fields are decided by the dimension name either way.

        A missing value (NaN) of a name in ``ice_names`` (concentration, ice
        volume per area) is zero (:func:`_zero_on_the_sea`).  In any other field
        without a vertical dimension it is zero at a node of the open sea where
        the model wrote the field so (:func:`_zero_is_missing`); a name in
        ``as_read`` keeps its missing values.
        """
        ice_above = layers_to_fill(mesh)
        out = {}
        for name in varnames:
            da, vdim_axis, layer, surface = Fesom2Reader._scalar_record(
                ds, timestep, mesh, name, mode_cfg, layer_names)
            arr = np.asarray(da.values, dtype=np.float64)
            if vdim_axis == 1:
                arr = np.ascontiguousarray(arr.T)        # (N, K) -> (K, N)
            if layer and ice_above is not None:
                arr = fill_above(arr, ice_above)
            if surface and (name in ice_names or (
                    name not in as_read and _zero_is_missing(ds[name]))):
                arr = _zero_on_the_sea(arr, mesh, everywhere=name in ice_names)
            out[name] = arr
        return out

    @staticmethod
    def _scalar_record(ds, timestep, mesh, name, mode_cfg=None, layer_names=None):
        """One record of the scalar ``name``, still unread: ``(DataArray, the axis
        of its levels or None, whether it is a layer field, whether the variable
        has no vertical dimension)``.  The refusals of :meth:`read_scalar_fields`,
        by name and dimensions."""
        is_3d = mode_cfg is not None and getattr(mode_cfg, "Fdrift3D", False)
        N = mesh.n_nodes
        K_t = mesh.sigma.size            # trimmed interface count (0 in 2D runs)
        # Direct/public callers (track_particles, raw reader calls) may pass an
        # untrimmed mesh.sigma with max_levels set; read_velocities trims u/v/w
        # by max_levels directly, so trim scalars the same way to keep the
        # returned VelocityField consistent.
        ml = getattr(mode_cfg, "max_levels", None) if mode_cfg is not None else None
        if is_3d and ml is not None and K_t > 0:
            K_t = min(K_t, int(ml))
        if name not in ds:
            raise ValueError(
                f"sample variable '{name}' not found in dataset")
        da = ds[name]
        if "time" in da.dims:
            da = da.isel(time=timestep)
        vdim = next((d for d in ("nz1", "nz", "depth", "level") if d in da.dims), None)
        surface = vdim is None
        if vdim is not None and not is_3d:
            depth_idx = 0
            if mode_cfg is not None and getattr(
                    mode_cfg, "sigma_layer", None) is not None:
                depth_idx = mode_cfg.sigma_layer
            da = da.isel({vdim: depth_idx})
            vdim = None
        layer = vdim == "nz1"
        if vdim is not None and K_t > 0:
            n_src = da.sizes[vdim]
            if vdim not in ("nz", "nz1"):
                # depth/level: a layer field by its PRE-trim size against
                # nz (a max_levels cut would let K-1 layers pass the
                # trimmed count as interfaces), else by the trimmed size
                if layer_names is None:
                    layer = n_src < K_t or _az_var_is_mid_layer(ds, name)
                else:
                    layer = name in layer_names
            keep = min(K_t - 1 if layer else K_t, n_src)
            da = da.isel({vdim: slice(0, keep)})
        # Orient by dim NAME (known before .values), not by shape: a square
        # field (N == n_layers) stored (nod2, nz1) would defeat a
        # shape-heuristic transpose and silently return axis-swapped data.
        vdim_axis = da.dims.index(vdim) if vdim is not None else None
        shape = da.shape[::-1] if vdim_axis == 1 else da.shape
        if shape[-1] != N:
            raise ValueError(
                f"sample variable '{name}' is not node-based: shape "
                f"{shape}, expected last axis {N} "
                "(element-based fields are not supported)")
        return da, vdim_axis, layer, surface

    @staticmethod
    def check_scalar_fields(ds, mesh, varnames, mode_cfg=None) -> None:
        """The refusals of :meth:`read_scalar_fields` that need no value, for ``kelp info``."""
        for name in varnames:
            Fesom2Reader._scalar_record(ds, 0, mesh, name, mode_cfg)

    @staticmethod
    def module_read_kwargs(names: Sequence[str]) -> dict:
        """The keywords of :meth:`read_velocities` for the scalars the physics modules read
        (a rate, a temperature): a missing value stays missing, the module counts it."""
        return {"as_read": tuple(names)}

    @staticmethod
    def ice_read_kwargs(*, conc_var: str, floor: float, scale: float,
                        thick_var: Optional[str] = None, thick_is_volume: bool = False) -> dict:
        """The keywords of :meth:`read_velocities` in a pure-ice run: its concentration with the
        mask's floor and units scale, and its ``conc_at`` variable, a volume per area or a
        thickness."""
        return {"ice": IceReadArgs(str(conc_var), float(floor), float(scale),
                                   thick_var if thick_is_volume else None,
                                   None if thick_is_volume else thick_var)}

    @staticmethod
    def prepare(mesh: Mesh, ds: xr.Dataset, *, mode_cfg=None) -> None:
        """Check-only hook: a 3-D run needs a vertical velocity.

        With a 3-D mode (``mode.Fdrift3D``) and none of the names of
        ``mode.var_w`` (or, unset, ``w``, ``wo``, ``wvel``) in the opened
        dataset, raise ``ValueError`` naming the names tried and the fix.  A
        W attached separately (``data.ncinput_w``, a directory's ``w*.nc``)
        is already joined as ``w`` here, so it passes.  ``mode_cfg=None``,
        a 2-D mode or ``mode.w_source: zero``: nothing is checked.  Nothing is stored (the
        ``_prepare_dataset`` contract).
        """
        if (mode_cfg is None or not bool(getattr(mode_cfg, "Fdrift3D", False))
                or no_water_w(mode_cfg)):
            return
        if any(name in ds for name in _w_candidates(mode_cfg)):
            return
        raise ValueError(_missing_w_message(
            mode_cfg, where="the dataset",
            present=sorted(str(v) for v in ds.data_vars)))

    @staticmethod
    def check_var_az(mesh: Mesh, ds: xr.Dataset, var_az: str, records: Sequence[int]) -> None:
        """Refuse an ``A_z`` field on the mid-layers, from its dimensions (nothing is read)."""
        if _az_var_is_mid_layer(ds, var_az):
            raise ValueError(
                f"diffusion.var_az={var_az!r} lives on the "
                "mid-layers — Az must be interface-based (dim nz, "
                "same layout as w)")

    @staticmethod
    def read_velocities(ds: xr.Dataset, timestep: int, mesh: Mesh,
                        mode_cfg=None, diffusion=None,
                        sample_vars=None, velocity_float32=False,
                        ice: Optional[IceReadArgs] = None,
                        as_read: Sequence[str] = ()) -> VelocityField:
        """Read velocity fields for one timestep.

        Parameters
        ----------
        ds : xr.Dataset
        timestep : int
            Time index.
        mesh : Mesh
        mode_cfg : ModeConfig or None
            If None, defaults to 2D mode.
        sample_vars : list of str or None
            Node-based scalar variable names to attach to the returned
            ``VelocityField.scalars`` for trajectory sampling.  ``None`` or
            an empty list leaves ``scalars=None`` (default behaviour).
        ice : IceReadArgs or None
            A pure-ice run (:meth:`ice_read_kwargs`): the rules of a missing value
            of the ice (:func:`_ice_speed`, :func:`_zero_on_the_sea`).
        as_read : sequence of str
            Names of ``sample_vars`` that keep their missing values
            (:meth:`module_read_kwargs`).

        Returns
        -------
        VelocityField
            With ``data.eddy_velocity`` the current plus the eddy-induced
            velocity.  Missing values of ``u``, ``v`` and ``w`` below the last wet layer
            are zero (:func:`_zero_in_the_ground`).  In 3-D the layers of
            node currents and scalars in the ice above a cavity hold the value of the
            first wet layer (:func:`kelp.numerics.ceiling.fill_above`).

        Raises
        ------
        ValueError
            Among others: a missing value inside the water.
        """
        u_name, v_name = _resolve_uv_names(ds, mode_cfg)
        u_var = ds[u_name].isel(time=timestep)
        v_var = ds[v_name].isel(time=timestep)

        # Classify u/v mesh location (element centres vs nodes).  u and v
        # must agree — a mismatch means a misconfigured var_u/var_v pair.
        uv_layout = _detect_field_layout(u_var, mesh)
        v_layout = _detect_field_layout(v_var, mesh)
        if uv_layout != v_layout:
            raise ValueError(
                f"u/v layout disagreement: {u_name!r} is {uv_layout} but "
                f"{v_name!r} is {v_layout}; both must be on the same mesh "
                "location (element or node)."
            )

        is_3d = mode_cfg is not None and mode_cfg.Fdrift3D
        max_levels = getattr(mode_cfg, "max_levels", None) if mode_cfg else None
        sigma_keep = None
        if is_3d and max_levels is not None:
            if max_levels < 2:
                raise ValueError(
                    f"max_levels must be >= 2 in 3D mode, got {max_levels}"
                )
            sigma_keep = int(max_levels)
            if mesh.sigma.size > 0:
                sigma_keep = min(sigma_keep, mesh.sigma.size)

        # Handle depth dimension; layers_u/v: the layer(s) read, None for a
        # field without a vertical dimension (of unknown depth: taken as is)
        layers_u = layers_v = None
        if not is_3d:
            # 2D: select a single depth level
            depth_idx = 0
            if mode_cfg is not None and mode_cfg.sigma_layer is not None:
                depth_idx = mode_cfg.sigma_layer
            for dim in ("nz1", "nz", "depth", "level"):
                if dim in u_var.dims:
                    layers_u = (_source_layer(u_var, dim, depth_idx, mesh),)
                    u_var = u_var.isel({dim: depth_idx})
                if dim in v_var.dims:
                    layers_v = (_source_layer(v_var, dim, depth_idx, mesh),)
                    v_var = v_var.isel({dim: depth_idx})
        elif sigma_keep is not None:
            # 3D with interface-count limit: keep K interfaces => K-1 layers
            n_layer_keep = max(sigma_keep - 1, 0)
            for dim in ("nz1", "nz", "depth", "level"):
                if dim in u_var.dims:
                    u_var = u_var.isel({dim: slice(0, n_layer_keep)})
                if dim in v_var.dims:
                    v_var = v_var.isel({dim: slice(0, n_layer_keep)})

        # 3D: the kernels expect (K-1, N) — vertical axis first.  A node
        # variable stored (time, nod2, nz1) survives detection but comes
        # out (N, K-1).  Orient by dim NAME (known before .values), not by
        # shape, mirroring read_scalar_fields: a square field would defeat
        # a shape heuristic and silently return axis-swapped data.
        if is_3d:
            u_var = _orient_vert_first(u_var)
            v_var = _orient_vert_first(v_var)

        # u/v/w may be kept in float32 (native FESOM2 dtype) to halve snapshot
        # memory (TODO 5.3); the per-particle kernels accumulate in float64, so
        # a non-rotated run is bit-identical to the float64 path.  Default
        # float64.
        vd = np.float32 if velocity_float32 else np.float64
        # C-order explicitly: for spatial-first storage _orient_vert_first is
        # a transpose VIEW, and asarray with a matching dtype makes no copy —
        # an F-ordered field would silently drop the parallel whole-field
        # time blends to their serial numpy fallback (2026-08 review).
        u = np.ascontiguousarray(np.asarray(u_var.values, dtype=vd))
        v = np.ascontiguousarray(np.asarray(v_var.values, dtype=vd))
        if is_3d:
            layers_u = range(u.shape[0]) if u.ndim == 2 else None
            layers_v = range(v.shape[0]) if v.ndim == 2 else None
        # Before the rotation, which would carry a NaN into the other
        # component.
        if layers_u is not None:
            u = _zero_in_the_ground(u, u_name, mesh, uv_layout, layers_u, ds, timestep)
        if layers_v is not None:
            v = _zero_in_the_ground(v, v_name, mesh, uv_layout, layers_v, ds, timestep)
        # After the gaps of the current, before the layers in the ice are
        # filled and before the turn into the frame of the mesh.  New arrays:
        # both sides may be views.
        eddy = _eddy_of_record(ds, timestep, mesh, mode_cfg, uv_layout, vd, u, u_name)
        if eddy is not None:
            u, v = u + eddy[0], v + eddy[1]
        # Under an ice shelf the layers above the first wet one of a node hold
        # its value: a stage or a member that reads at or above the base of
        # the ice reads water.  w stays: 0 at the base and above it.
        ice_above = layers_to_fill(mesh)
        if is_3d and uv_layout == "node" and ice_above is not None:
            if layers_u is not None:
                u = fill_above(u, ice_above)
            if layers_v is not None:
                v = fill_above(v, ice_above)

        gap_rules = {"as_read": tuple(as_read)}
        if ice is not None:
            gap_rules = {"ice_names": (ice.conc_var, ice.volume_var),
                         "as_read": (*as_read, ice.thickness_var)}
            if _has_nan(u) or _has_nan(v):
                conc = Fesom2Reader.read_scalar_fields(ds, timestep, mesh, [ice.conc_var],
                                                       mode_cfg, **gap_rules)[ice.conc_var]
                _refuse_ice_without_speed(u, v, conc, ice, (u_name, v_name), mesh, ds, timestep)
                u, v = _ice_speed(u, v, conc, ice.scale, mesh)

        # Rotate u/v into the mesh frame when the mesh carries a rotation.
        # The tangent-plane image of a proper rotation is a pure 2D rotation:
        # (c, s) come from rotating unit-east at the carrier (element centres
        # for element layout, nodes for node layout); unit-north maps to
        # (-s, c) (pinned by tests against rotate_vectors on random fields).
        # The carrier factors are (X,); for 3D (K-1, X) they broadcast across
        # the layer axis (spatial axis is last).  Scalars (w/eta/Kh) are
        # frame-invariant and pass through untouched.
        if getattr(mesh, "rotation_angles", None) is not None:
            c, s = mesh._vec_rot_factors[uv_layout]
            # The rotation (float64 factors) promotes u/v back to float64; cast
            # to the target dtype so float32 storage is preserved (rotated runs
            # then round at ~float32 eps — negligible, documented).
            u, v = (c * u - s * v).astype(vd, copy=False), \
                   (s * u + c * v).astype(vd, copy=False)

        # SSH / eta — honor a configured mode.var_eta first (mirrors var_w
        # below and the FESOM-C reader), then the default name list.  Keeps
        # the use_eta fail-fast guard and the actual read in agreement: a
        # custom eta name that satisfies the guard is also the one read here.
        eta = np.zeros(mesh.n_nodes, dtype=np.float64)
        cfg_var_eta = getattr(mode_cfg, "var_eta", None) if mode_cfg else None
        eta_keys = ([cfg_var_eta] if cfg_var_eta else []) + ["ssh", "eta", "zos"]
        for key in eta_keys:
            if key in ds:
                eta = np.asarray(
                    ds[key].isel(time=timestep).values, dtype=np.float64
                )
                if _zero_is_missing(ds[key]):       # before two records are mixed in time
                    eta = _zero_on_the_sea(eta, mesh)
                break

        # W velocity (3D mode only)
        w = None
        if is_3d and no_water_w(mode_cfg):
            k_w = sigma_keep if sigma_keep is not None else mesh.sigma.shape[0]
            w = np.zeros((k_w, mesh.n_nodes), dtype=vd)
        elif is_3d:
            for w_name in _w_candidates(mode_cfg):
                if w_name in ds:
                    w_var = ds[w_name].isel(time=timestep)
                    # Stagger guard (mirrors the az validator below): W is
                    # interface-based; a LAYER field (dim nz1, K-1 levels)
                    # silently accepted here becomes wrong vertical
                    # velocities everywhere downstream.
                    if "nz1" in w_var.dims:
                        raise ValueError(
                            f"vertical velocity {w_name!r} lives on the "
                            "nz1 mid-layers — W must be interface-based "
                            "(dim nz, K interfaces)")
                    # Orient by dim name like u/v/az: a spatial-first store
                    # (time, nod2, nz) otherwise returns w axis-SWAPPED
                    # (N, K) — silently corrupting every consumer that
                    # trusts w.shape[0] == K (2026-08 review).
                    w_var = _orient_vert_first(w_var)
                    if sigma_keep is not None:
                        for dim in ("nz", "depth", "level"):
                            if dim in w_var.dims:
                                w_var = w_var.isel({dim: slice(0, sigma_keep)})
                    w = np.ascontiguousarray(
                        np.asarray(w_var.values, dtype=vd))
                    # cheap first: a W record with any value is the rule;
                    # the full scan runs only when the first block is empty
                    if (w.size and not np.isfinite(w.ravel()[:4096]).any()
                            and not np.isfinite(w).any()):
                        # a W attached for part of the records only (a
                        # utils/reconstruct_w.py time_range sub-run)
                        raise ValueError(
                            f"the vertical velocity {w_name!r} has no value "
                            "at the requested record: the attached W file "
                            "does not cover it. Reconstruct the run's "
                            "records, or keep the run inside the W file's "
                            "time range with a margin: a step reads the next "
                            "record as well (PCHIP the next two)")
                    if w.ndim == 2 and w.shape[1] == mesh.n_nodes:
                        w = _zero_in_the_ground(w, w_name, mesh, "node",
                                                range(w.shape[0]), ds, timestep,
                                                interfaces=True)
                    # FESOM2 writes w positive UP (oce_ale.F90,
                    # vert_vel_ale); the tracker integrates a positive-
                    # DOWN depth.  zstar: w is the velocity through the
                    # moving interfaces; integrated on the fixed reference
                    # levels it advances the particle's zstar depth with a
                    # relative rate error eta/H; see docs/vertical.md.
                    if resolve_w_sign(w_var, mode_cfg, "up") < 0.0:
                        # a NEW array: on an in-memory dataset ``w`` may be
                        # a view of it, and an in-place flip would negate
                        # the stored field (every re-read alternates)
                        w = np.negative(w)
                    # Level-count check only when the mesh carries a
                    # vertical table (unit fixtures / direct callers may
                    # read with an empty mesh.sigma — no expectation then).
                    k_expect_w = (sigma_keep if sigma_keep is not None
                                  else mesh.sigma.shape[0])
                    if (w.ndim != 2 or w.shape[1] != mesh.n_nodes
                            or (k_expect_w > 0
                                and w.shape[0] != k_expect_w)):
                        raise ValueError(
                            f"vertical velocity {w_name!r}: expected an "
                            f"interface-based node field of shape "
                            f"({k_expect_w or 'K'}, {mesh.n_nodes}), got "
                            f"{w.shape} — W must live on the nz "
                            "interfaces (K levels), same layout as the "
                            "mesh vertical table")
                    break
            if w is None:
                # the last guard: a 3-D run never takes the 2-D step on a
                # record without W (the prepare hook refuses it earlier)
                raise ValueError(_missing_w_message(
                    mode_cfg, where=f"the dataset at record {timestep}",
                    present=sorted(str(v) for v in ds.data_vars)))
            _warn_of_unknown_ice(u, v, w, mesh, uv_layout, ds, timestep)
            if eddy is not None:
                w = w + eddy[2]             # both positive down

        # Vertical diffusivity Az (TODO 2.2b) — node-based at interfaces,
        # the same (K, N) layout as w; trimmed by max_levels like w and
        # zero-filled where the file stores fill values (below-bottom).
        # Read ONLY when the vertical kick is actually on: a var_az left
        # in a config whose diffusion / az_enabled is off must cost no
        # I/O and must not fail on a missing variable (A/B configs).
        az = None
        az_on = (diffusion is not None
                 and getattr(diffusion, "enabled", False)
                 and getattr(diffusion, "az_enabled", False))
        var_az = getattr(diffusion, "var_az", None) if az_on else None
        if is_3d and var_az:
            if var_az not in ds:
                raise ValueError(
                    f"diffusion.var_az={var_az!r} not found in the dataset "
                    f"(variables: {sorted(ds.data_vars)})"
                )
            if _az_var_is_mid_layer(ds, var_az):
                # Reject BEFORE any trimming: with max_levels set, a
                # (K-1) mid-layer variable would pass the trimmed-shape
                # check below half-a-layer shifted (review 2026-08-15).
                # Catches the canonical nz1 name and, via the pre-trim
                # size vs the file's nz dim, depth/level-named variants.
                raise ValueError(
                    f"diffusion.var_az={var_az!r} lives on the "
                    "mid-layers — Az must be interface-based (dim nz, "
                    "same layout as w)"
                )
            az_var = _orient_vert_first(ds[var_az].isel(time=timestep))
            if sigma_keep is not None:
                for dim in ("nz", "depth", "level"):
                    if dim in az_var.dims:
                        az_var = az_var.isel({dim: slice(0, sigma_keep)})
            # C-order for the parallel time blends (see u/v above).
            az = np.ascontiguousarray(
                np.asarray(az_var.values, dtype=np.float64))
            k_expect = (w.shape[0] if w is not None
                        else (sigma_keep if sigma_keep is not None
                              else mesh.sigma.shape[0]))
            if (az.ndim != 2 or az.shape[0] != k_expect
                    or az.shape[1] != mesh.n_nodes):
                raise ValueError(
                    f"diffusion.var_az={var_az!r}: expected an "
                    f"interface-based node field of shape "
                    f"({k_expect}, {mesh.n_nodes}) (same layout as w), "
                    f"got {az.shape} — Az must live on the nz interfaces, "
                    "not the nz1 mid-layers"
                )
            az = np.nan_to_num(az, nan=0.0, posinf=0.0, neginf=0.0)

        kh = _read_kh_fields(ds, timestep, mesh, diffusion)
        kh_z, kh_m, kh_layout = kh if kh is not None else (None, None, None)
        scalars = None
        if sample_vars:
            scalars = Fesom2Reader.read_scalar_fields(
                ds, timestep, mesh, sample_vars, mode_cfg, **gap_rules)
        return VelocityField(
            u=u, v=v, eta=eta, w=w,
            kh_zonal=kh_z, kh_meridional=kh_m, kh_layout=kh_layout,
            uv_layout=uv_layout,
            scalars=scalars,
            az=az,
        )

    @staticmethod
    def velocity_variables(ds, mode_cfg) -> tuple:
        """The names of u, v and w in ``ds`` (:mod:`kelp.readers._velocities`)."""
        return (*_resolve_uv_names(ds, mode_cfg),
                next((n for n in _w_candidates(mode_cfg) if n in ds), None))

    @staticmethod
    def probe_uv_layout(ds, mode_cfg, mesh) -> str:
        """Classify the u/v layout the run will actually read — node or
        element — from variable METADATA only (dims/sizes, no data load).
        Shares name resolution with read_velocities.

        Parameters
        ----------
        ds : xr.Dataset
            Open dataset (variables need not be loaded).
        mode_cfg : ModeConfig or None
            Run mode; selects the same u/v variable names that
            ``read_velocities`` will use.
        mesh : Mesh
            Mesh for node/element count disambiguation.

        Returns
        -------
        str
            ``"node"`` or ``"element"``.
        """
        u_name, _v_name = _resolve_uv_names(ds, mode_cfg)
        return _classify_layout_meta(ds[u_name], mesh)

    # ------------------------------------------------------------------
    # eddy-induced velocity (readers/_eddy.py)
    # ------------------------------------------------------------------

    @staticmethod
    def open_eddy_velocity(spec, paths: Sequence[str], mesh, mode_cfg,
                           currents: xr.Dataset) -> Tuple[xr.Dataset, "SourceVar"]:
        """Open the files of ``data.eddy_velocity`` and check them against the mesh, the current
        and the axes, before a record is read.

        Parameters
        ----------
        spec : EddyVelocityConfig
        paths : sequence of str
            As for a stream (:func:`_stream_files`).
        mesh : Mesh
        mode_cfg : ModeConfig
        currents : xarray.Dataset
            The opened currents; only where u and v are is looked at.

        Returns
        -------
        (xarray.Dataset, SourceVar)
            The three variables, lazy, and their time axis; closing the dataset closes the files.

        Raises
        ------
        ValueError
            Files of another mesh; u and v in two places, or on the nodes under currents on the
            elements; no ``nlevels`` in the mesh file for the mean at the nodes; ``axes:
            geographic`` beside a file whose vectors were left on the rotated grid.

        Warns
        -----
        RuntimeWarning
            ``axes`` that contradict ``FESOM_force_rotation`` of the files: ``geographic`` where
            it is set, angles where it is 0.  A mean at the nodes on a mesh cut out of a larger
            one: at the nodes of the cut it lacks the elements that were left out.
        """
        import dataclasses

        from .streams import combine_source_variables
        prefix = _stream_prefix(spec)
        spec = dataclasses.replace(spec, path=tuple(str(p) for p in paths))
        names = (spec.var_u, spec.var_v, spec.var_w)
        opened, not_turned, not_rotated = [], [], []

        def close() -> None:
            for raw in opened:
                raw.close()

        def open_file(path: str) -> xr.Dataset:
            try:
                raw = xr.open_dataset(path, engine=_detect_engine(path), decode_times=False)
            except Exception as exc:  # the backend's own error, any type
                raise ValueError(f"{prefix}cannot open {path}: {exc}") from exc
            opened.append(raw)
            for n in names:
                if n in raw.data_vars:
                    _check_eddy_var(raw, n, mesh, prefix, path, interfaces=n == spec.var_w)
            # The pairs io_meandata.F90 turns back to east and north (io_r2g)
            # do not name this one, whatever the attribute of the file says.
            if any(n in raw.data_vars for n in names[:2]):
                back, turned = (raw.attrs.get(k) for k in FESOM_FRAME_ATTRS)
                if spec.axes is not None:
                    if turned == 0:
                        not_rotated.append(path)
                elif turned and back == 0:
                    raise ValueError(
                        f"{prefix}axes: geographic, but {path} says that its vectors are on the "
                        f"rotated grid of the model ({FESOM_FRAME_ATTRS[0]} = 0); valid: axes: "
                        "fesom2, or the three angles of the model's namelist")
                elif turned:
                    not_turned.append(path)
            return raw.chunk({"time": 1}) if "time" in raw.dims else raw

        try:
            ds, found = combine_source_variables(spec, names, open_file,
                                                 files=_stream_files(spec, names))
            place = _classify_layout_meta(ds[spec.var_u], mesh)
            other = _classify_layout_meta(ds[spec.var_v], mesh)
            if place != other:
                raise ValueError(f"{prefix}{spec.var_u!r} is on the {place}s, {spec.var_v!r} on "
                                 f"the {other}s; both must be in the same place")
            current = Fesom2Reader.probe_uv_layout(currents, mode_cfg, mesh)
            if place == "node" and current == "element":
                raise ValueError(
                    f"{prefix}{spec.var_u!r}, {spec.var_v!r} are on the nodes, but the current of "
                    "the run is on the elements; valid: the eddy-induced velocity on the "
                    "elements, or a current on the nodes (mode.var_u: unod, mode.var_v: vnod)")
            if (place == "element" and current == "node"
                    and mesh.metadata.get("elem_last_layer") is None):
                raise ValueError(
                    f"{prefix}{spec.var_u!r}, {spec.var_v!r} are on the elements and the current "
                    "on the nodes: the mean around a node needs the number of levels of every "
                    "element, which the mesh file does not have (nlevels); valid: the run's full "
                    "fesom.mesh.diag.nc")
        except BaseException:
            close()
            raise
        if place == "element" and current == "node" and mesh.metadata.get("mesh_cut"):
            warnings.warn(
                f"{prefix}{spec.var_u!r}, {spec.var_v!r} are averaged from the elements to the "
                f"nodes, and the mesh is cut out of a larger one ({mesh.metadata['mesh_cut']}): "
                "at the nodes on the cut the mean lacks the elements outside, so in the outermost "
                "row of elements this velocity differs from that of the full mesh. Cut the region "
                "at least one element larger than the particles need",
                RuntimeWarning, stacklevel=2)
        if not_turned:
            warnings.warn(
                f"{prefix}axes: geographic, but the model ran on a rotated grid ({not_turned[0]}: "
                f"{FESOM_FRAME_ATTRS[1]} is set). FESOM2 turns u and v back to east and north "
                "before it writes them, but not this pair: use axes: fesom2, or the three angles "
                "of the model's namelist, unless the files were turned afterwards or written "
                "through XIOS",
                RuntimeWarning, stacklevel=2)
        if not_rotated:
            warnings.warn(
                f"{prefix}axes [{', '.join(f'{a:g}' for a in spec.axes)}], but the files say that "
                f"the model ran without a rotated grid ({not_rotated[0]}: {FESOM_FRAME_ATTRS[1]} "
                "= 0). Unless the mesh had been rotated before the run, the vectors are already "
                "east and north: use axes: geographic",
                RuntimeWarning, stacklevel=2)
        ds.set_close(close)
        return ds, found[0]

    @staticmethod
    def water_layers(mesh, layout: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """The first and the last layer in the water of every node or element, from 0
        (:func:`_wet_layers`); None: from the first layer, or not known."""
        return _wet_layers(mesh, layout)[:2]

    @staticmethod
    def read_eddy_record(ds: xr.Dataset, index: int, spec, mesh, mode_cfg, layout: str,
                         dtype) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One record of the eddy-induced velocity in the place, on the axes and in the signs of
        the current.

        A missing value is 0: FESOM2 of mid-2026 writes a fill value for every number below 1e-30, and this
        velocity is exactly zero at many places inside the water.  From elements to nodes first
        the mean on the axes as written (:func:`_elements_to_nodes`), then one turn at the node
        (:func:`_turn_factors`): near the pole the axes differ from one element to the next.

        Parameters
        ----------
        ds : xarray.Dataset
            Of :meth:`open_eddy_velocity`.
        index : int
        spec : EddyVelocityConfig
        mesh : Mesh
        mode_cfg : ModeConfig or None
            Only ``max_levels``; ``w_positive`` speaks of the file of the current.
        layout : str
            Where the current is: ``"node"`` or ``"element"``.
        dtype : dtype

        Returns
        -------
        (u, v, w) : ndarrays
            ``(K-1, X)`` and ``(K, N)`` for the ``K`` interfaces of the run; u and v to the east
            and north, w positive down.

        Raises
        ------
        ValueError
            A variable without any value in the record.
        """
        from .streams import source_vars, stream_record
        keep = int(np.size(mesh.sigma))
        if getattr(mode_cfg, "max_levels", None) is not None:
            keep = min(keep, int(mode_cfg.max_levels))

        def read(name: str, n: int):
            da = _orient_vert_first(stream_record(ds, name, index))
            a = np.asarray(da[:n].values, dtype=np.float64)
            gap = np.isnan(a)
            if gap.all() and np.isnan(da.values).all():     # not only the levels kept
                raise ValueError(
                    f"{_stream_prefix(spec)}{name!r} has no value in its record of "
                    f"{source_vars(ds)[0].source_labels[index]}; the record was not written, or "
                    "leave the file out")
            return np.where(gap, 0.0, a), da

        (u, da), (v, _) = read(spec.var_u, keep - 1), read(spec.var_v, keep - 1)
        if layout == "node" and _classify_layout_meta(da, mesh) == "element":
            first = mesh.metadata.get("elem_ulevels")
            u, v = (_elements_to_nodes(a, build_elem_areas(mesh), mesh.elem_nodes,
                                       None if first is None else first - 1,
                                       mesh.metadata["elem_last_layer"], mesh.n_nodes)
                    for a in (u, v))
        turn = _turn_factors(mesh, layout, spec.axes)
        if turn is not None:
            c, s = turn
            u, v = c * u - s * v, s * u + c * v
        w, da = read(spec.var_w, keep)
        # oce_ale.F90, vert_vel_ale: fer_Wvel is positive up, as Wvel
        w = w * resolve_w_sign(da, None, "up")
        return tuple(np.ascontiguousarray(a, dtype=dtype) for a in (u, v, w))

    # ------------------------------------------------------------------
    # auxiliary streams (readers/streams.py: the stream protocol)
    # ------------------------------------------------------------------

    @staticmethod
    def open_stream(spec, mesh, mode_cfg, *, vector_roles=()) -> xr.Dataset:
        """Open a FESOM2 stream on the run's own mesh.

        The files (:func:`_stream_files`: the yearly layout of a folder,
        else the files or stores named) are combined per source variable by
        :func:`kelp.readers.streams.combine_source_variables` (each file's
        time decoded with its own epoch and calendar, one calendar for the
        stream, concatenation by position, one time axis for all variables),
        never by ``xarray.open_mfdataset``.  Each opened file holding a
        variable of a role in ``vector_roles`` passes the FESOM2
        vector-frame rule (:func:`kelp.readers.check_fesom_frame`); each
        variable must be a node field of the mesh (no element dimension, the
        mesh's node count).  The grid is checked last (:meth:`stream_grid`),
        so every refusal comes before a record is read.
        """
        from .streams import combine_source_variables
        prefix = _stream_prefix(spec)
        _check_stream_fesom2_mesh(mesh, prefix)     # before any file is opened
        names = list(dict.fromkeys(n for v in spec.variables for n in v.names))
        vector_names = {n for v in spec.variables if v.role in set(vector_roles)
                        for n in v.names}
        n_nodes = int(mesh.n_nodes)

        def open_file(path: str) -> xr.Dataset:
            try:
                raw = xr.open_dataset(path, engine=_detect_engine(path), decode_times=False)
            except Exception as exc:  # the backend's own error, any type
                raise ValueError(f"{prefix}cannot open {path}: {exc}") from exc
            held = [n for n in names if n in raw.data_vars]
            if any(n in vector_names for n in held):
                try:
                    check_fesom_frame(raw.attrs, path)
                except ValueError as exc:
                    raise ValueError(f"{prefix}{exc}") from None
            for n in held:
                _check_stream_node_var(raw, n, n_nodes, prefix, path)
            # one record per chunk: the concatenation stays lazy and a
            # record read touches that record only
            return raw.chunk({"time": 1}) if "time" in raw.dims else raw

        ds, _ = combine_source_variables(spec, names, open_file,
                                         files=_stream_files(spec, names))
        Fesom2Reader.stream_grid(ds, spec, mesh, mode_cfg)
        return ds

    @staticmethod
    def stream_grid(ds: xr.Dataset, spec, mesh, mode_cfg) -> "MeshGrid":
        """The node grid of an opened FESOM2 stream and the vertical layout
        of each variable on its SOURCE axis (before any cut).

        The vertical dimension is found by the names of
        :meth:`read_scalar_fields` (``nz1``, ``nz``, ``depth``, ``level``).
        In a 3-D run its size is checked against the mesh's FULL interface
        table (``K`` entries, the table before ``mode.max_levels``): ``nz1``
        must hold ``K - 1`` layers, ``nz`` ``K`` interfaces, ``depth`` /
        ``level`` either (``K - 1``: a layer field, ``K``: an interface
        field); refused otherwise naming the variable, its size and ``K``.
        A 2-D run needs no table.
        """
        from .streams import MeshGrid
        prefix = _stream_prefix(spec)
        _check_stream_fesom2_mesh(mesh, prefix)
        is_3d = mode_cfg is not None and bool(getattr(mode_cfg, "Fdrift3D", False))
        big_k = _full_interfaces(mesh)
        k_t = int(np.asarray(mesh.sigma).size)
        ml = getattr(mode_cfg, "max_levels", None) if mode_cfg is not None else None
        if ml is not None and k_t > 0:
            k_t = min(k_t, int(ml))
        cut = (f" (mode.max_levels keeps {k_t} of them; the check uses all {big_k})"
               if is_3d and 0 < k_t < big_k else "")
        layouts = {}
        for n in ds.data_vars:
            vdim = next((d for d in _VERT_DIMS if d in ds[n].dims), None)
            if vdim is None:
                layouts[str(n)] = "2d"
                continue
            if not is_3d:
                layouts[str(n)] = {"nz1": "layer", "nz": "interface"}.get(vdim, "level")
                continue
            size = int(ds.sizes[vdim])
            if vdim == "nz1":
                ok, need, kind = size == big_k - 1, f"K-1 = {big_k - 1} layers", "layer"
            elif vdim == "nz":
                ok, need, kind = size == big_k, f"K = {big_k} interfaces", "interface"
            else:
                ok = size in (big_k - 1, big_k)
                need = f"K-1 = {big_k - 1} layers or K = {big_k} interfaces"
                kind = "layer" if size == big_k - 1 else "interface"
            if not ok:
                raise ValueError(
                    f"{prefix}{n}: its vertical axis {vdim!r} has {size} entries; with "
                    f"K = {big_k} interfaces in the mesh's full table{cut} a field on "
                    f"{vdim!r} needs {need} (a file cut to fewer levels is not read)")
            layouts[str(n)] = kind
        return MeshGrid(kind="fesom2", layouts=layouts, n_nodes=int(mesh.n_nodes), mesh=mesh)

    @staticmethod
    def read_stream_record(ds: xr.Dataset, index: int, grid: "MeshGrid", names, level,
                           mode_cfg, *, open_water_ok=(), ice_guard=None):
        """One record of a FESOM2 stream as node arrays, float64.

        ``open_water_ok`` names the ice roles of a stream holding a
        ``masked_uv`` requirement, ``ice_guard`` is ``(conc role, "u", "v",
        scale, floor)``.  Their missing values follow the rules of a pure-ice
        run (no record is refused): ``u``, ``v`` :func:`_ice_speed`, the role
        ``thickness`` stays as it is, the concentration and the volume are zero
        (:func:`_zero_on_the_sea`).  Every other role keeps its missing values.

        Each source variable is read by :meth:`read_scalar_fields` with the
        run's mode (``layer_names``: the variables whose source axis holds
        ``K - 1`` layers), so it is cut to the run's levels exactly as a
        sampled scalar of the same file; ``level="top"`` reads source index 0
        (FESOM2 writes its levels surface first) through a 2-D view of the
        mode (:func:`kelp.readers.streams.surface_view`), whatever
        ``mode.sigma_layer`` and ``mode.max_levels`` say; a 2-D run reads
        index ``mode.sigma_layer`` (0 by default).  The variables of a key
        are summed (NaN where any is NaN).
        """
        from .streams import role_names, surface_view
        if level not in (None, "top"):
            raise ValueError(f"level must be None or 'top', got {level!r}")
        mode = surface_view(mode_cfg) if (level == "top" and mode_cfg is not None) else mode_cfg
        layer_names = tuple(n for n, k in grid.layouts.items() if k == "layer")
        out = {}
        for key, members in role_names(names).items():
            acc = None
            no_ice = key in open_water_ok and key not in ("u", "v", "thickness")
            for n in members:
                a = Fesom2Reader.read_scalar_fields(
                    ds, int(index), grid.mesh, [n], mode, layer_names=layer_names,
                    **{"ice_names" if no_ice else "as_read": (n,)})[n]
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
        if ice_guard is not None:
            conc, u, v, scale, _ = ice_guard
            out[u], out[v] = _ice_speed(out[u], out[v], out[conc], float(scale), grid.mesh)
        return out
