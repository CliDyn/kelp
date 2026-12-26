"""Lines of the in-run statistics: polylines, their pieces, the spatial hash of
the pieces, and the crossing rules of a particle step against a line and a
depth horizon.

**Polylines** come from a GeoJSON ``FeatureCollection`` of ``LineString``
features (``properties.name``, optional ``properties.depth_range`` and
``properties.segment_ids``) or inline from the config.  At start every original
edge is cut into ``n = ceil(length_km / max_piece_km)`` equal pieces, linear in
``(wrap180(dlon), dlat)``, with ``length_km = 111.12 * sqrt((dlon * c)**2 +
dlat**2)`` and ``c`` the largest cosine of the latitude along the edge (1 when
the edge meets the equator, else the cosine of its end nearer the equator), so
no piece is longer than ``max_piece_km`` by that formula at its own latitude,
and a zero-length edge (a repeated vertex) gives no piece.  An edge goes the
short way round: :func:`short_way_text` tells it where the longitudes as written
say otherwise, and a line of one edge round the whole Earth is refused
(:func:`refuse_whole_turns`).  A polyline whose
last vertex is its first -- in any longitude branch, within two units in the
last place of the larger longitude, so ``152.3 ... 512.3`` closes as ``152.3
... 152.3`` does -- is closed, and it closes exactly on its first vertex.

**Coordinates.**  A longitude in the frame of a line is an exact pair ``(lon,
turn)``, the stored float64 and an integer, standing for the number ``X = lon
+ 360 * turn``; no float sum of the two decides anything.  The turns start at
0 on the first vertex of a line and are carried along it (an edge adds the
whole turns of ``wrap180(dlon) - dlon``); the end of a piece is the start pair
of the piece that follows, and a closed line ends on its first vertex plus the
ring's whole turns (0 for an ordinary ring, +-1 for a ring around a pole).  A
step is ``(lon0, K) -> (lon1, K + n)`` with ``n`` the whole turns of
``wrap180(lon1 - lon0) - (lon1 - lon0)``, for every image ``K`` of the step
that can meet the piece.

**The crossing rule.**  For a piece from A to B and a step from P0 to P1::

    D(P) = (X_B - X_A) (lat_P - lat_A) - (lat_B - lat_A) (X_P - X_A)
    E(V) = (X_1 - X_0) (lat_V - lat_0) - (lat_1 - lat_0) (X_V - X_0)

``D`` is the side of a step end against the piece's line (``+`` is the left of
A -> B) and ``E`` the side of a vertex against the step's line.  The step
crosses the piece when its two ends lie on different sides of the piece's
line and the piece's two vertices on different sides of the step's line.  Both
signs are exact for the stored coordinates: a floating-point filter decides
the clear cases and exact floating-point expansions (Dekker's split,
Shewchuk's expansions) the rest.  An exact zero is decided as if both ends of
every step stood an infinitesimal distance to the east and, where that decides
nothing, to the north (the ends moved by ``(eps, eps**2)``; symbolic
perturbation, as in Simulation of Simplicity)::

    plus(P) = D > 0, or D == 0 and (lat_B < lat_A, or lat_B == lat_A and X_B > X_A)
    left(V) = E > 0, or E == 0 and (lat_1 > lat_0, or lat_1 == lat_0 and X_0 > X_1)
    crossed = plus(P0) != plus(P1) and left(A) != left(B)

East and north are geographic: positions reach the rule in geographic degrees,
also on a rotated mesh, and the shift is the same for both ends of every step.
What follows from the one rule: a position exactly on a line counts as east of
it (north of it where the line runs exactly east-west); motion along a line is
no crossing; a step through a vertex shared by two pieces is counted once, on
the piece the displaced step meets; a step through the tip of a corner that
does not change sides counts two crossings in opposite directions or none; a
step through the end vertex of an open line counts when the displaced step
meets the line; on a closed line the net count of every step is the change of
inside/outside between its two ends; a reversed step gives the same crossings
with the directions exchanged.  The rule reads the two positions of a step and
nothing else.

**frac** is the floating-point arithmetic of the chart of the piece's start,
for the chart image ``k`` of the step's image::

    dlon = wrap180(lon1 - lon0)
    u0 = wrap180(lon0 - lon_A)          v0 = lat0 - lat_A
    ud = wrap180(lon1 - lon_A)          v1 = lat1 - lat_A
    m  = round((u0 + dlon - ud) / 360)
    ub = wrap180(lon_B - lon_A)         vb = lat_B - lat_A
    a0 = u0 - 360 * k                   a1 = ud + 360 * (m - k)
    frac = d0 / (d0 - d1),  d0 = ub * v0 - vb * a0,  d1 = ub * v1 - vb * a1

clipped to ``[0, 1]``, and 0 where ``d0 == d1`` (the exact sides can differ
where the two floats are equal).  The signs, ``frac`` and the crossings do not
change under a positive scaling of the longitude axis, so the rule is the one
of a local tangent plane.  Within about 1 degree of a pole the degree chart
distorts distances along a line while the sides stay consistent.

**Event values** come from the same lifted chart: ``lon = lon0 + frac * dlon``
normalised to ``[-180, 180)``, ``lat = lat0 + frac * (lat1 - lat0)``, ``z = z0
+ frac * (z1 - z0)``; at ``frac`` 0 and 1 the step's start or end itself (its
longitude normalised); ``step_direction`` is 0 from the ``-`` to the ``+`` side
in step order and 1 the reverse.  The events of one particle in one step are
ordered by ``frac``, then by piece index; ``ordinal`` is that rank.

**The hash** is a regular lon-lat cell grid (cells of ``360 / ceil(360 / c)``
by ``180 / ceil(180 / c)`` degrees for the cell size ``c``, at most 90).  Every
piece is registered in every cell its bounding box overlaps; a step visits every cell
that the bounding box of its lifted segment overlaps (longitudes modulo 360),
and a piece met in several cells is tested once.

**The horizon rule**: ``side(z) = +1 if z >= depth else -1``; a crossing when
the sides of ``z0`` and ``z1`` differ, at ``frac = (depth - z0) / (z1 - z0)``;
``step_direction`` 0 when z goes from above the horizon to at-or-below it.
"""
from __future__ import annotations

import json
import math
import numbers
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .grids import wrap180

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = ["load_lines", "refuse_whole_turns", "short_way_text", "LineSet",
           "build_line_set", "Events", "find_crossings",
           "find_horizon_crossings", "segment_points"]

#: Kilometres per degree of latitude (the length of an edge when densifying).
KM_PER_DEG = 111.12
#: Padding (degrees) of a piece's bounding box in the hash, wider than any
#: roundoff between two longitude branches of one point.
_HASH_PAD = 1e-9
#: Largest hash cell (degrees): a step's cells then never wrap onto themselves.
_MAX_CELL = 90.0
#: Relative error bound of the floating-point filter of ``_orient_sign`` and
#: its absolute floor (keeps products near the underflow range out of the filter).
_FILTER = 8.0 * 2.0 ** -53
_FLOOR = 1e-290
#: Names of the compiled kernels (the Python fallback swaps each for its
#: ``py_func``).
_KERNELS = ("_lower_bound", "_row", "_norm_lon", "_two_sum", "_two_prod", "_grow", "_add_prod",
            "_xsign", "_orient_exact", "_orient_sign", "_side_plus", "_vertex_left", "_frac",
            "_scan", "_less", "_sort_slice", "_count_pass", "_fill_pass", "_horizon_hits",
            "_horizon_fill", "_segment_points_kernel")

_GEOJSON_VALID = ("a GeoJSON FeatureCollection of LineString features, each with "
                  "properties.name and optionally properties.depth_range [lo, hi] and "
                  "properties.segment_ids (one integer >= 0 per vertex)")


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _as_coords(v: Any, where: str) -> np.ndarray:
    try:
        a = np.asarray(v, dtype=np.float64)
    except (TypeError, ValueError):
        a = np.empty((0, 0))
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f"{where}: the coordinates are not a list of [lon, lat] positions; "
                         f"valid: {_GEOJSON_VALID}")
    return np.ascontiguousarray(a[:, :2])


def _as_ids(v: Any, where: str) -> Optional[np.ndarray]:
    if v is None:
        return None
    if (not isinstance(v, (list, tuple, np.ndarray))
            or not all(isinstance(i, numbers.Integral) and not isinstance(i, bool) for i in v)):
        raise ValueError(f"{where}: segment_ids {v!r} are not a list of integers; "
                         f"valid: one integer >= 0 per vertex")
    return np.asarray([int(i) for i in v], dtype=np.int32)


def _as_range(v: Any, where: str) -> Optional[Tuple[float, float]]:
    if v is None:
        return None
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or not all(isinstance(x, numbers.Real) and not isinstance(x, bool) for x in v)):
        raise ValueError(f"{where}: depth_range {v!r}; valid: [lo, hi] in metres positive "
                         f"down, lo < hi")
    return (float(v[0]), float(v[1]))


def load_lines(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Polylines of a ``crossings`` item.

    Parameters
    ----------
    spec : dict
        ``{"file": path}`` (a GeoJSON ``FeatureCollection`` of ``LineString``
        features, each with ``properties.name`` and optionally
        ``properties.depth_range`` and ``properties.segment_ids``; a third
        coordinate is ignored) or ``{"inline": [...]}`` (mappings with
        ``name``, ``coords``, ``depth_range``, ``segment_ids``, as the config
        parser gives them).

    Returns
    -------
    list of dict
        One per polyline, in the given order: ``name`` (str), ``coords``
        (float64 ``(V, 2)``, lon lat), ``depth_range`` (``(lo, hi)`` or None),
        ``segment_ids`` (int32 ``(V,)`` or None).  The checks of the values
        are :func:`build_line_set`'s.
    """
    if "file" in spec:
        file = spec["file"]
        with open(file) as fh:
            gj = json.load(fh)
        feats = gj.get("features") if isinstance(gj, dict) else None
        if not (isinstance(gj, dict) and gj.get("type") == "FeatureCollection"
                and isinstance(feats, list) and feats):
            raise ValueError(f"{file} is not a FeatureCollection with features; "
                             f"valid: {_GEOJSON_VALID}")
        out = []
        for n, feat in enumerate(feats):
            where = f"{file}: feature {n}"
            geom = feat.get("geometry") if isinstance(feat, dict) else None
            props = feat.get("properties") if isinstance(feat, dict) else None
            name = props.get("name") if isinstance(props, dict) else None
            if not isinstance(name, str) or not name:
                raise ValueError(f"{where} has no properties.name; valid: {_GEOJSON_VALID}")
            if not isinstance(geom, dict) or geom.get("type") != "LineString":
                gtype = geom.get("type") if isinstance(geom, dict) else None
                raise ValueError(f"{where} ({name!r}) is a {gtype!r}; valid: {_GEOJSON_VALID}")
            where = f"{where} ({name!r})"
            out.append({"name": name,
                        "coords": _as_coords(geom.get("coordinates"), where),
                        "depth_range": _as_range(props.get("depth_range"), where),
                        "segment_ids": _as_ids(props.get("segment_ids"), where)})
        return out
    if "inline" in spec:
        out = []
        for n, line in enumerate(spec["inline"]):
            where = f"inline line {n}"
            out.append({"name": line["name"],
                        "coords": _as_coords(line["coords"], where),
                        "depth_range": _as_range(line.get("depth_range"), where),
                        "segment_ids": _as_ids(line.get("segment_ids"), where)})
        return out
    raise ValueError(f"lines {spec!r}; valid: {{'file': path}} or {{'inline': [...]}}")


def _points_text(points) -> str:
    return ", ".join(f"[{x:.10g}, {y:.10g}]" for x, y in points)


def refuse_whole_turns(name: str, coords: np.ndarray) -> None:
    """Refuse a line of one edge written round the whole Earth: its two ends lie on one meridian.

    That is an edge over a whole number of turns (within the rounding of a longitude typed as
    ``lon + 360``).  In a longer line it may be the vertex at 180 written once more as -180, as
    mapping programs do; there :func:`short_way_text` tells it.

    Parameters
    ----------
    name : str
        The line, for the message.
    coords : np.ndarray, (V, 2)

    Raises
    ------
    ValueError
        With the line, the edge, and how to write a circle of latitude.
    """
    if len(coords) != 2:
        return
    lon, lat = np.asarray(coords, dtype=np.float64).T
    d = np.diff(lon)
    rounding = 2.0 * np.spacing(np.maximum(np.maximum(np.abs(lon[1:]), np.abs(lon[:-1])), 360.0))
    whole = (np.abs(d) > 180.0) & (np.abs(wrap180(d)) <= rounding)
    if not whole[0]:
        return
    x, y, dy = float(lon[0]), float(lat[0]), float(lat[1] - lat[0])
    third = math.copysign(120.0, d[0])
    round_it = [(x + k * third, y + k * dy / 3.0) for k in range(3)] + [(x + 3 * third, y + dy)]
    raise ValueError(
        f"line {name!r}: the edge {_points_text([(x, y)])} -> {_points_text([(lon[1], lat[1])])} "
        "goes round the whole Earth, but an edge is taken the short way between its two vertices, and "
        "these lie on one meridian; valid: vertices between them, less than 180 degrees apart, as in "
        f"[{_points_text(round_it)}]")


def short_way_text(lines_of: Mapping[str, List[Dict[str, Any]]]) -> Optional[str]:
    """What to tell about edges that do not go the way their longitudes are written.

    Parameters
    ----------
    lines_of : mapping of str to list of dict
        The polylines (:func:`load_lines`) of each item, by its name; "" where there is none.

    Returns
    -------
    str or None
        How many lines have such an edge, the first one with the way it is taken, and what to
        write for either meaning; None without one.
    """
    n_lines, n_found, first = 0, 0, None
    for item, polylines in lines_of.items():
        for line in polylines:
            n_lines += 1
            lon, lat = np.asarray(line["coords"], dtype=np.float64).T
            d = np.diff(lon)
            way = wrap180(d)
            other = np.rint((way - d) / 360.0) != 0.0
            if other.any():
                n_found += 1
                if first is None:
                    first = item, line["name"], lon, lat, way, int(np.argmax(other))
    if first is None:
        return None
    item, name, lon, lat, way, e = first
    a, b = (float(lon[e]), float(lat[e])), (float(lon[e + 1]), float(lat[e + 1]))
    middle = float(wrap180(a[0] + 0.5 * way[e]))
    return (f"{n_found} of {n_lines} section lines have edges whose two longitudes are 180 degrees or more "
            "apart; such an edge is taken the short way round. The first: "
            f"line {name!r}{f' of item {item!r}' if item else ''}, {_points_text([a])} -> {_points_text([b])}, "
            f"is taken over {abs(way[e]):.6g} degrees of longitude, through longitude {middle:.6g}. If the "
            "other way is meant, put vertices between the two, less than 180 degrees apart; if this way "
            f"is meant, {_points_text([a])} -> {_points_text([(a[0] + float(way[e]), b[1])])} says so "
            "without this warning")


# ---------------------------------------------------------------------------
# The line set
# ---------------------------------------------------------------------------

class _PieceHash(NamedTuple):
    """Cells that hold pieces (CSR) and each piece's cell range."""
    keys: np.ndarray          # int64 (C,): row * n_lon + lon cell, ascending
    starts: np.ndarray        # int64 (C + 1,): pieces of cell c in pieces[starts[c]:starts[c+1]]
    pieces: np.ndarray        # int32: piece ids, ascending within a cell
    piece_i0: np.ndarray      # int64 (n_pieces,): first lon cell, in [0, n_lon)
    piece_ilen: np.ndarray    # int64: number of further lon cells
    piece_j0: np.ndarray      # int64: first row
    piece_j1: np.ndarray      # int64: last row
    n_lon: int
    n_lat: int
    c_lon: float
    c_lat: float
    j_lo: int                 # first and last row that hold a piece
    j_hi: int


@dataclass(frozen=True, eq=False)
class LineSet:
    """The pieces of an item's polylines and their spatial hash (immutable).

    Attributes
    ----------
    names : tuple of str
        Line names, in the given order (index = line id).
    n_lines, n_pieces : int
    n_segments : int
        Largest declared segment id + 1 over all lines (a line without
        ``segment_ids`` declares the indices of its original edges); a piece
        takes the id of the vertex that starts its edge.
    lon_a, lat_a, lon_b, lat_b : ndarray of float64, shape (n_pieces,)
        Piece start A and end B; consecutive pieces of a line share the vertex
        bit for bit.  The hash and the chart arithmetic of ``frac`` read them.
    piece_line, piece_segment : ndarray of int32, shape (n_pieces,)
    turn_a : ndarray of int32, shape (n_pieces,)
        Whole turns of the piece's start: ``X_A = lon_a + 360 * turn_a``
        exactly, carried along the line from 0 on its first vertex.
    lon_e : ndarray of float64, shape (n_pieces,)
    turn_e : ndarray of int32, shape (n_pieces,)
        The piece's end vertex as the exact pair the crossing rule reads: the
        start pair ``(lon_a, turn_a)`` of the piece that follows on the line;
        on the last piece of a closed line the first vertex of the line plus
        the ring's whole turns (0 for an ordinary ring, +-1 for a ring around
        a pole); at the end of an open line ``lon_b`` with its turns.
    depth_lo, depth_hi : ndarray of float64, shape (n_lines,)
        The line's depth range, ``-inf`` / ``+inf`` without one.
    max_piece_km, hash_cell_deg : float
        The densifying length and the requested hash cell size.
    """
    names: Tuple[str, ...]
    n_lines: int
    n_pieces: int
    n_segments: int
    lon_a: np.ndarray
    lat_a: np.ndarray
    lon_b: np.ndarray
    lat_b: np.ndarray
    piece_line: np.ndarray
    piece_segment: np.ndarray
    turn_a: np.ndarray
    lon_e: np.ndarray
    turn_e: np.ndarray
    depth_lo: np.ndarray
    depth_hi: np.ndarray
    max_piece_km: float
    hash_cell_deg: float
    _hash: _PieceHash = field(repr=False)


def _rows(lat: np.ndarray, c_lat: float, n_lat: int) -> np.ndarray:
    j = np.floor((lat + 90.0) / c_lat).astype(np.int64)
    return np.clip(j, 0, n_lat - 1)


def _build_hash(lon_a, lat_a, lon_b, lat_b, cell: float) -> _PieceHash:
    n_lon = int(math.ceil(360.0 / cell))
    n_lat = int(math.ceil(180.0 / cell))
    c_lon = 360.0 / n_lon
    c_lat = 180.0 / n_lat
    ub = wrap180(lon_b - lon_a)
    lo = lon_a + np.minimum(0.0, ub) - _HASH_PAD
    hi = lon_a + np.maximum(0.0, ub) + _HASH_PAD
    i_lo = np.floor(lo / c_lon).astype(np.int64)
    i_hi = np.floor(hi / c_lon).astype(np.int64)
    i0 = np.mod(i_lo, n_lon)
    ilen = i_hi - i_lo
    j0 = _rows(np.minimum(lat_a, lat_b) - _HASH_PAD, c_lat, n_lat)
    j1 = _rows(np.maximum(lat_a, lat_b) + _HASH_PAD, c_lat, n_lat)
    ni = ilen + 1
    per = (j1 - j0 + 1) * ni
    owner = np.repeat(np.arange(lon_a.size, dtype=np.int64), per)
    first = np.concatenate(([0], np.cumsum(per)[:-1]))
    local = np.arange(owner.size, dtype=np.int64) - np.repeat(first, per)
    rows = j0[owner] + local // ni[owner]
    cols = np.mod(i0[owner] + local % ni[owner], n_lon)
    keys = rows * n_lon + cols
    order = np.lexsort((owner, keys))
    keys = keys[order]
    pieces = owner[order].astype(np.int32)
    ukeys, start = np.unique(keys, return_index=True)
    starts = np.append(start, keys.size).astype(np.int64)
    return _PieceHash(_readonly(ukeys.astype(np.int64)), _readonly(starts), _readonly(pieces),
                      _readonly(i0), _readonly(ilen), _readonly(j0), _readonly(j1),
                      n_lon, n_lat, c_lon, c_lat, int(j0.min()), int(j1.max()))


def edge_piece_count(dlon: float, lat_a: float, lat_b: float, max_piece_km: float) -> int:
    """The number of equal pieces an edge is cut into.

    ``ceil(111.12 * sqrt((dlon * c)**2 + (lat_b - lat_a)**2) / max_piece_km)``
    with ``c`` the largest cosine of the latitude along the edge: 1 when the
    edge meets the equator, else the cosine of the end nearer the equator
    (the latitude is linear along the edge).  Every piece is then at most
    ``max_piece_km`` long by the same formula with the cosine at its own
    latitude.  The input-size estimate (``config._line_counts``) uses it too.

    Parameters
    ----------
    dlon : float
        ``wrap180(lon_b - lon_a)`` in degrees.
    lat_a, lat_b : float
        The latitudes of the edge's ends in degrees.
    max_piece_km : float

    Returns
    -------
    int
        0 for an edge of zero length.
    """
    if min(lat_a, lat_b) <= 0.0 <= max(lat_a, lat_b):
        c = 1.0
    else:
        c = math.cos(math.radians(min(abs(lat_a), abs(lat_b))))
    dy = lat_b - lat_a
    length = KM_PER_DEG * math.sqrt((dlon * c) ** 2 + dy * dy)
    return int(math.ceil(length / float(max_piece_km)))


def build_line_set(polylines: List[Dict[str, Any]], max_piece_km: float = 5.0,
                   hash_cell_deg: Optional[float] = None) -> LineSet:
    """Densify polylines into pieces and hash the pieces.

    Parameters
    ----------
    polylines : list of dict
        As :func:`load_lines` returns them.
    max_piece_km : float
        Longest piece; every original edge is cut into ``ceil(length_km /
        max_piece_km)`` equal pieces (:func:`edge_piece_count`: the length
        with the largest cosine of the latitude along the edge), so a
        zero-length edge (a repeated vertex) gives none.  A line is closed
        when its last vertex is its first, in any longitude branch, within
        two units in the last place of the larger longitude (a longitude
        typed as ``lon + 360`` is a rounded float); its closing vertex is
        then the first vertex plus the ring's whole turns, never the typed
        float.
    hash_cell_deg : float, optional
        Hash cell size in degrees, in ``(0, 90]``; default ``max(0.05, 2 *
        max_piece_km / 111.12)``, capped at 90 degrees (the cap changes the
        default only for ``max_piece_km`` above about 5000 km; it keeps a
        step's range of cells from wrapping onto itself).  The cell size
        changes no event, only the cost.

    Returns
    -------
    LineSet

    Raises
    ------
    ValueError
        No polyline; a line with fewer than two vertices, non-finite
        coordinates, a latitude outside [-90, 90] or no edge of nonzero
        length; a line of one edge round the whole Earth (:func:`refuse_whole_turns`); a
        duplicate name;
        ``segment_ids`` of another length or with a negative id; a depth range
        with ``lo >= hi``; a non-positive ``max_piece_km``; a hash cell outside
        ``(0, 90]``.
    """
    if not polylines:
        raise ValueError("no lines; valid: at least one polyline")
    mpk = float(max_piece_km)
    if not (math.isfinite(mpk) and mpk > 0.0):
        raise ValueError(f"max_piece_km {max_piece_km!r}; valid: a finite number > 0")
    if hash_cell_deg is None:
        cell = min(_MAX_CELL, max(0.05, 2.0 * mpk / KM_PER_DEG))
    else:
        cell = float(hash_cell_deg)
        if not (math.isfinite(cell) and 0.0 < cell <= _MAX_CELL):
            raise ValueError(f"hash_cell_deg {hash_cell_deg!r}; valid: a number in "
                             f"(0, {_MAX_CELL:g}]")
    names: List[str] = []
    depth_lo: List[float] = []
    depth_hi: List[float] = []
    lon_a: List[float] = []
    lat_a: List[float] = []
    lon_b: List[float] = []
    lat_b: List[float] = []
    p_line: List[int] = []
    p_seg: List[int] = []
    t_a: List[int] = []
    x_e: List[float] = []
    t_e: List[int] = []
    n_segments = 0
    for li, line in enumerate(polylines):
        name = line.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"line {li}: name {name!r}; valid: a non-empty text")
        where = f"line {name!r}"
        if name in names:
            raise ValueError(f"duplicate line name {name!r}; valid: a name used by one line only")
        names.append(name)
        coords = np.asarray(line["coords"], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"{where}: coords of shape {coords.shape}; valid: (V, 2) lon lat")
        nv = coords.shape[0]
        if nv < 2:
            raise ValueError(f"{where} has fewer than two vertices ({nv}); valid: at least two")
        if not np.all(np.isfinite(coords)) or np.any(np.abs(coords[:, 1]) > 90.0):
            raise ValueError(f"{where}: coordinates must be finite with -90 <= lat <= 90")
        refuse_whole_turns(name, coords)
        ids = line.get("segment_ids")
        if ids is not None:
            ids = np.asarray(ids)
            if ids.shape != (nv,):
                raise ValueError(f"{where}: {ids.size} segment_ids for {nv} vertices; valid: "
                                 f"one integer >= 0 per vertex")
            if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
                raise ValueError(f"{where}: segment_ids {ids.tolist()}; valid: integers >= 0")
        dr = line.get("depth_range")
        if dr is None:
            depth_lo.append(-np.inf)
            depth_hi.append(np.inf)
        else:
            lo, hi = float(dr[0]), float(dr[1])
            if not lo < hi:
                raise ValueError(f"{where}: depth_range [{lo:g}, {hi:g}]; valid: [lo, hi] "
                                 f"with lo < hi")
            depth_lo.append(lo)
            depth_hi.append(hi)
        # the segment axis covers every declared id (every original edge without ids)
        n_segments = max(n_segments, (int(ids.max()) if ids is not None else nv - 2) + 1)
        lon, lat = coords[:, 0], coords[:, 1]
        # closed: the last vertex is the first, in any longitude branch (a longitude typed as
        # lon + 360 is a rounded float, so the difference is compared within two units in the
        # last place of the larger number)
        closed = bool(lat[-1] == lat[0] and abs(float(wrap180(lon[-1] - lon[0])))
                      <= 2.0 * math.ulp(max(abs(float(lon[0])), abs(float(lon[-1])), 360.0)))
        first_piece = len(lon_a)
        turn = 0                                   # turns of the current vertex along the line
        end_turn = 0                               # turns of the end of the last emitted piece
        for e in range(nv - 1):
            xa, ya, xb, yb = float(lon[e]), float(lat[e]), float(lon[e + 1]), float(lat[e + 1])
            dl = float(wrap180(xb - xa))
            dy = yb - ya
            turn_b = turn + int(round((dl - (xb - xa)) / 360.0))
            n = edge_piece_count(dl, ya, yb, mpk)   # 0 for a zero-length edge: no piece
            vx = [xa] + [xa + dl * (k / n) for k in range(1, n)] + [xb]
            vy = [ya] + [ya + dy * (k / n) for k in range(1, n)] + [yb]
            seg = int(ids[e]) if ids is not None else e
            for k in range(n):
                lon_a.append(vx[k])
                lat_a.append(vy[k])
                lon_b.append(vx[k + 1])
                lat_b.append(vy[k + 1])
                t_a.append(turn)
                p_line.append(li)
                p_seg.append(seg)
            if n:
                end_turn = turn_b
            turn = turn_b
        if len(lon_a) == first_piece:
            raise ValueError(f"{where} has no edge of nonzero length; valid: at least two "
                             f"distinct vertices")
        # the end vertex of a piece is the start pair of the piece that follows
        x_e.extend(lon_a[first_piece + 1:])
        t_e.extend(t_a[first_piece + 1:])
        if closed:
            wind = int(round(((lon_b[-1] + 360.0 * end_turn)
                              - (lon_a[first_piece] + 360.0 * t_a[first_piece]))
                             / 360.0))
            x_e.append(lon_a[first_piece])
            t_e.append(t_a[first_piece] + wind)
        else:
            x_e.append(lon_b[-1])
            t_e.append(end_turn)
    la = np.asarray(lon_a, dtype=np.float64)
    pa = np.asarray(lat_a, dtype=np.float64)
    lb = np.asarray(lon_b, dtype=np.float64)
    pb = np.asarray(lat_b, dtype=np.float64)
    seg_arr = np.asarray(p_seg, dtype=np.int32)
    return LineSet(
        names=tuple(names), n_lines=len(names), n_pieces=int(la.size),
        n_segments=n_segments,
        lon_a=_readonly(la), lat_a=_readonly(pa), lon_b=_readonly(lb), lat_b=_readonly(pb),
        piece_line=_readonly(np.asarray(p_line, dtype=np.int32)),
        piece_segment=_readonly(seg_arr),
        turn_a=_readonly(np.asarray(t_a, dtype=np.int32)),
        lon_e=_readonly(np.asarray(x_e, dtype=np.float64)),
        turn_e=_readonly(np.asarray(t_e, dtype=np.int32)),
        depth_lo=_readonly(np.asarray(depth_lo, dtype=np.float64)),
        depth_hi=_readonly(np.asarray(depth_hi, dtype=np.float64)),
        max_piece_km=mpk, hash_cell_deg=cell,
        _hash=_build_hash(la, pa, lb, pb, cell))


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Events:
    """Crossings found in one step, ordered by particle, then ordinal.

    Attributes
    ----------
    particle : ndarray of int64
        Local particle index, ascending.
    piece : ndarray of int32
        Piece index (0 for a horizon).
    frac : ndarray of float64
        Position of the crossing in the step, in ``[0, 1]``.
    step_direction : ndarray of int8
        0 from the ``-`` side to the ``+`` side in step order, 1 the reverse
        (horizon: 0 from above the horizon to at-or-below it).
    lon, lat, z : ndarray of float64
        The crossing point; ``lon`` in ``[-180, 180)``.
    ordinal : ndarray of int32
        Rank among the particle's events of this step (by ``frac``, then piece).
    """
    particle: np.ndarray
    piece: np.ndarray
    frac: np.ndarray
    step_direction: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    z: np.ndarray
    ordinal: np.ndarray


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _lower_bound(a, x):
    """First index of the ascending array ``a`` with ``a[i] >= x``."""
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _row(lat, c_lat, n_lat):
    j = int(math.floor((lat + 90.0) / c_lat))
    if j < 0:
        j = 0
    if j > n_lat - 1:
        j = n_lat - 1
    return j


@njit(cache=True)
def _norm_lon(x):
    """Longitude in ``[-180, 180)``."""
    r = x - 360.0 * math.floor((x + 180.0) / 360.0)
    if r >= 180.0:
        r -= 360.0
    elif r < -180.0:
        r += 360.0
    return r


@njit(cache=True)
def _two_sum(a, b):
    """``a + b`` as a rounded sum and its exact error."""
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


@njit(cache=True)
def _two_prod(a, b):
    """``a * b`` as a rounded product and its exact error (Dekker's split)."""
    p = a * b
    c = 134217729.0 * a
    ah = c - (c - a)
    al = a - ah
    c = 134217729.0 * b
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@njit(cache=True)
def _grow(h, n, b):
    """Add ``b`` to the expansion ``h[:n]`` (exact); the new length."""
    q = b
    m = 0
    for i in range(n):
        q, e = _two_sum(q, h[i])
        if e != 0.0:
            h[m] = e
            m += 1
    if q != 0.0:
        h[m] = q
        m += 1
    return m


@njit(cache=True)
def _add_prod(h, n, a, b):
    """Add the exact product ``a * b`` to the expansion ``h[:n]``; the new length."""
    if a == 0.0 or b == 0.0:
        return n
    p, e = _two_prod(a, b)
    if e != 0.0:
        n = _grow(h, n, e)
    return _grow(h, n, p)


@njit(cache=True)
def _xsign(x1, t1, x2, t2):
    """Sign of ``(x1 + 360 t1) - (x2 + 360 t2)``, exact."""
    if t1 == t2:
        return 1 if x1 > x2 else (-1 if x1 < x2 else 0)
    h = np.empty(4, dtype=np.float64)
    n = _grow(h, 0, x1)
    n = _grow(h, n, -x2)
    n = _grow(h, n, 360.0 * (t1 - t2))
    if n == 0:
        return 0
    return 1 if h[n - 1] > 0.0 else -1


@njit(cache=True)
def _orient_exact(xa, ta, ya, xb, tb, yb, xp, tp, yp):
    """Sign of the determinant of ``_orient_sign`` from its ten products of two
    floats, summed exactly into an expansion (the sign of its last component)."""
    cb = 360.0 * (tb - ta)
    cp = 360.0 * (tp - ta)
    h = np.empty(24, dtype=np.float64)
    n = 0
    n = _add_prod(h, n, xb, yp)
    n = _add_prod(h, n, -xb, ya)
    n = _add_prod(h, n, cb, yp)
    n = _add_prod(h, n, -cb, ya)
    n = _add_prod(h, n, -xa, yp)
    n = _add_prod(h, n, -yb, xp)
    n = _add_prod(h, n, -yb, cp)
    n = _add_prod(h, n, yb, xa)
    n = _add_prod(h, n, ya, xp)
    n = _add_prod(h, n, ya, cp)
    if n == 0:
        return 0
    return 1 if h[n - 1] > 0.0 else -1


@njit(cache=True)
def _orient_sign(xa, ta, ya, xb, tb, yb, xp, tp, yp):
    """Exact sign of ``(XB - XA)(yp - ya) - (yb - ya)(XP - XA)``, ``X = x + 360 t``.

    The float determinant decides when it lies outside its error bound; the
    exact expansion of ``_orient_exact`` decides the rest."""
    lb = xb - xa
    bx = lb + 360.0 * (tb - ta)
    by = yb - ya
    lp = xp - xa
    px = lp + 360.0 * (tp - ta)
    py = yp - ya
    det = bx * py - by * px
    bound = _FILTER * (abs(py) * (abs(bx) + abs(lb)) + abs(by) * (abs(px) + abs(lp))) + _FLOOR
    if det > bound:
        return 1
    if det < -bound:
        return -1
    return _orient_exact(xa, ta, ya, xb, tb, yb, xp, tp, yp)


@njit(cache=True)
def _side_plus(xa, ta, ya, xb, tb, yb, xp, tp, yp):
    """True when the point P lies on the ``+`` side (the left) of the piece
    A -> B; a point on the line is taken as moved east, then north: ``+`` when
    the piece runs southward, or exactly eastward."""
    s = _orient_sign(xa, ta, ya, xb, tb, yb, xp, tp, yp)
    if s != 0:
        return s > 0
    if yb != ya:
        return yb < ya
    return _xsign(xb, tb, xa, ta) > 0


@njit(cache=True)
def _vertex_left(x0, k0, y0, x1, k1, y1, xv, tv, yv):
    """True when the vertex V lies left of the step P0 -> P1; a vertex on the
    step's line is decided with both step ends moved east, then north: left
    when the step runs northward, or exactly westward."""
    s = _orient_sign(x0, k0, y0, x1, k1, y1, xv, tv, yv)
    if s != 0:
        return s > 0
    if y1 != y0:
        return y1 > y0
    return _xsign(x0, k0, x1, k1) > 0


@njit(cache=True)
def _frac(d0, d1):
    """``d0 / (d0 - d1)`` clipped to ``[0, 1]``: 0 when the two are equal (the
    exact sides can differ where the floats are equal), when the quotient is
    not above 0, and 1 above 1."""
    den = d0 - d1
    if den == 0.0:
        return 0.0
    f = d0 / den
    if not f > 0.0:
        return 0.0
    if f > 1.0:
        return 1.0
    return f


@njit(cache=True)
def _scan(i, lon0, lat0, z0, lon1, lat1, z1, lon_a, lat_a, lon_b, lat_b, turn_a, lon_e, turn_e,
          keys, starts, cpieces, pi0, pilen, pj0, n_lon, n_lat, c_lon, c_lat,
          j_occ_lo, j_occ_hi, write, base, o_piece, o_frac, o_dir, o_img, o_lon, o_lat, o_z):
    """Events of particle ``i``: their number, written from ``base`` on when
    ``write`` (unsorted)."""
    x0 = lon0[i]
    y0 = lat0[i]
    x1 = lon1[i]
    y1 = lat1[i]
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1)
            and math.isfinite(y1)):
        return 0
    dlon = wrap180(x1 - x0)
    nstep = int(np.rint((dlon - (x1 - x0)) / 360.0))
    xe = x0 + dlon
    slo = min(x0, xe)
    shi = max(x0, xe)
    i_lo = int(math.floor(slo / c_lon))
    i_hi = int(math.floor(shi / c_lon))
    span = i_hi - i_lo
    j_lo = max(_row(min(y0, y1), c_lat, n_lat), j_occ_lo)
    j_hi = min(_row(max(y0, y1), c_lat, n_lat), j_occ_hi)
    if j_lo > j_hi:
        return 0
    c_first = i_lo % n_lon
    nkeys = keys.shape[0]
    cnt = 0
    for j in range(j_lo, j_hi + 1):
        rowbase = j * n_lon
        for part in range(2):
            if part == 0:
                ca = c_first
                cb = min(c_first + span, n_lon - 1)
            else:
                if c_first + span < n_lon:
                    break
                ca = 0
                cb = c_first + span - n_lon
            kp = _lower_bound(keys, rowbase + ca)
            while kp < nkeys and keys[kp] <= rowbase + cb:
                col = keys[kp] - rowbase
                lifted = i_lo + (col - c_first) % n_lon
                for t in range(starts[kp], starts[kp + 1]):
                    q = cpieces[t]
                    # test the piece once: in the first visited cell of both
                    if j != max(j_lo, pj0[q]):
                        continue
                    ln = pilen[q]
                    qq = (i_lo - ln) + (pi0[q] - (i_lo - ln)) % n_lon
                    if qq <= i_hi:
                        first = max(qq, i_lo)
                    else:
                        first = qq + n_lon
                    if lifted != first:
                        continue
                    xa = lon_a[q]
                    ya = lat_a[q]
                    ta = turn_a[q]
                    xv = lon_e[q]
                    tv = turn_e[q]
                    yb = lat_b[q]
                    # the images of the step that can meet the piece
                    pa = xa + 360.0 * ta
                    pb = xv + 360.0 * tv
                    k_lo = int(math.ceil((min(pa, pb) - _HASH_PAD - shi) / 360.0))
                    k_hi = int(math.floor((max(pa, pb) + _HASH_PAD - slo) / 360.0))
                    for kk in range(k_lo, k_hi + 1):
                        k1 = kk + nstep
                        plus0 = _side_plus(xa, ta, ya, xv, tv, yb, x0, kk, y0)
                        if plus0 == _side_plus(xa, ta, ya, xv, tv, yb, x1, k1, y1):
                            continue
                        if (_vertex_left(x0, kk, y0, x1, k1, y1, xa, ta, ya)
                                == _vertex_left(x0, kk, y0, x1, k1, y1, xv, tv, yb)):
                            continue
                        if write:
                            # frac: the chart of the piece's start
                            lp = x0 - xa
                            u0 = wrap180(lp)
                            v0 = y0 - ya
                            ud = wrap180(x1 - xa)
                            m = math.floor((u0 + dlon - ud) / 360.0 + 0.5)
                            v1 = y1 - ya
                            ub = wrap180(lon_b[q] - xa)
                            vb = lat_b[q] - ya
                            k = ta + int(np.rint((u0 - lp) / 360.0)) - kk
                            if k == 0:
                                a0 = u0
                                a1 = ud + 360.0 * m
                            else:
                                a0 = u0 - 360.0 * k
                                a1 = ud + 360.0 * (m - k)
                            frac = _frac(ub * v0 - vb * a0, ub * v1 - vb * a1)
                            pos = base + cnt
                            o_piece[pos] = q
                            o_frac[pos] = frac
                            o_dir[pos] = 1 if plus0 else 0
                            o_img[pos] = k
                            if frac == 0.0:              # the endpoints themselves
                                o_lon[pos] = _norm_lon(x0)
                                o_lat[pos] = y0
                                o_z[pos] = z0[i]
                            elif frac == 1.0:
                                o_lon[pos] = _norm_lon(x1)
                                o_lat[pos] = y1
                                o_z[pos] = z1[i]
                            else:
                                o_lon[pos] = _norm_lon(x0 + frac * dlon)
                                o_lat[pos] = y0 + frac * (y1 - y0)
                                o_z[pos] = z0[i] + frac * (z1[i] - z0[i])
                        cnt += 1
                kp += 1
    return cnt


@njit(cache=True)
def _less(fa, pa, ka, fb, pb, kb):
    if fa != fb:
        return fa < fb
    if pa != pb:
        return pa < pb
    return ka < kb


@njit(cache=True)
def _sort_slice(base, n, o_piece, o_frac, o_dir, o_img, o_lon, o_lat, o_z):
    """Insertion sort of one particle's events by (frac, piece, image)."""
    for a in range(base + 1, base + n):
        fp = o_frac[a]
        pp = o_piece[a]
        kp = o_img[a]
        dp = o_dir[a]
        xp = o_lon[a]
        yp = o_lat[a]
        zp = o_z[a]
        b = a - 1
        while b >= base and _less(fp, pp, kp, o_frac[b], o_piece[b], o_img[b]):
            o_frac[b + 1] = o_frac[b]
            o_piece[b + 1] = o_piece[b]
            o_img[b + 1] = o_img[b]
            o_dir[b + 1] = o_dir[b]
            o_lon[b + 1] = o_lon[b]
            o_lat[b + 1] = o_lat[b]
            o_z[b + 1] = o_z[b]
            b -= 1
        o_frac[b + 1] = fp
        o_piece[b + 1] = pp
        o_img[b + 1] = kp
        o_dir[b + 1] = dp
        o_lon[b + 1] = xp
        o_lat[b + 1] = yp
        o_z[b + 1] = zp


@njit(parallel=True, cache=True)
def _count_pass(lon0, lat0, z0, lon1, lat1, z1, eligible, lon_a, lat_a, lon_b, lat_b, turn_a,
                lon_e, turn_e, keys, starts, cpieces, pi0, pilen, pj0, n_lon, n_lat, c_lon, c_lat,
                j_occ_lo, j_occ_hi, counts):
    n = lon0.shape[0]
    e_i32 = np.empty(0, dtype=np.int32)
    e_f64 = np.empty(0, dtype=np.float64)
    e_i8 = np.empty(0, dtype=np.int8)
    for i in prange(n):
        if eligible[i]:
            counts[i] = _scan(i, lon0, lat0, z0, lon1, lat1, z1, lon_a, lat_a, lon_b, lat_b,
                              turn_a, lon_e, turn_e, keys, starts, cpieces, pi0, pilen, pj0,
                              n_lon, n_lat, c_lon, c_lat, j_occ_lo, j_occ_hi, False, 0, e_i32,
                              e_f64, e_i8, e_i8, e_f64, e_f64, e_f64)
        else:
            counts[i] = 0


@njit(parallel=True, cache=True)
def _fill_pass(lon0, lat0, z0, lon1, lat1, z1, lon_a, lat_a, lon_b, lat_b, turn_a, lon_e, turn_e,
               keys, starts, cpieces, pi0, pilen, pj0, n_lon, n_lat, c_lon, c_lat,
               j_occ_lo, j_occ_hi, offsets, o_particle, o_piece, o_frac, o_dir, o_img,
               o_lon, o_lat, o_z, o_ord):
    n = lon0.shape[0]
    for i in prange(n):
        base = offsets[i]
        c = offsets[i + 1] - base
        if c == 0:
            continue
        _scan(i, lon0, lat0, z0, lon1, lat1, z1, lon_a, lat_a, lon_b, lat_b, turn_a, lon_e, turn_e,
              keys, starts, cpieces, pi0, pilen, pj0, n_lon, n_lat, c_lon, c_lat,
              j_occ_lo, j_occ_hi, True, base, o_piece, o_frac, o_dir, o_img, o_lon, o_lat, o_z)
        _sort_slice(base, c, o_piece, o_frac, o_dir, o_img, o_lon, o_lat, o_z)
        for r in range(c):
            o_particle[base + r] = i
            o_ord[base + r] = r


@njit(parallel=True, cache=True)
def _horizon_hits(depth, z0, z1, eligible, hit):
    n = z0.shape[0]
    for i in prange(n):
        hit[i] = eligible[i] and ((z0[i] >= depth) != (z1[i] >= depth))


@njit(parallel=True, cache=True)
def _horizon_fill(depth, idx, lon0, lat0, z0, lon1, lat1, z1, o_frac, o_dir, o_lon, o_lat,
                  o_z):
    for r in prange(idx.shape[0]):
        i = idx[r]
        a = z0[i]
        b = z1[i]
        frac = (depth - a) / (b - a)
        if frac == 0.0:
            frac = 0.0                               # no negative zero
        o_frac[r] = frac
        o_dir[r] = 0 if a < depth else 1
        if frac == 0.0:                              # the endpoints themselves
            o_lon[r] = _norm_lon(lon0[i])
            o_lat[r] = lat0[i]
            o_z[r] = a
        elif frac == 1.0:
            o_lon[r] = _norm_lon(lon1[i])
            o_lat[r] = lat1[i]
            o_z[r] = b
        else:
            o_lon[r] = _norm_lon(lon0[i] + frac * wrap180(lon1[i] - lon0[i]))
            o_lat[r] = lat0[i] + frac * (lat1[i] - lat0[i])
            o_z[r] = a + frac * (b - a)


@njit(parallel=True, cache=True)
def _segment_points_kernel(lon0, lat0, z0, lon1, lat1, z1, idx, frac, o_lon, o_lat, o_z):
    for r in prange(idx.shape[0]):
        i = idx[r]
        f = frac[r]
        if f == 0.0:
            o_lon[r] = _norm_lon(lon0[i])
            o_lat[r] = lat0[i]
            o_z[r] = z0[i]
        elif f == 1.0:
            o_lon[r] = _norm_lon(lon1[i])
            o_lat[r] = lat1[i]
            o_z[r] = z1[i]
        else:
            o_lon[r] = _norm_lon(lon0[i] + f * wrap180(lon1[i] - lon0[i]))
            o_lat[r] = lat0[i] + f * (lat1[i] - lat0[i])
            o_z[r] = z0[i] + f * (z1[i] - z0[i])


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def _inputs(lon0, lat0, z0, lon1, lat1, z1, eligible):
    arrs = [np.ascontiguousarray(a, dtype=np.float64) for a in (lon0, lat0, z0, lon1, lat1, z1)]
    ok = np.ascontiguousarray(eligible, dtype=np.bool_)
    n = arrs[0].shape
    if len(n) != 1 or any(a.shape != n for a in arrs) or ok.shape != n:
        raise ValueError("lon0, lat0, z0, lon1, lat1, z1 and eligible must be 1-D arrays of "
                         "one length")
    return arrs, ok


def find_crossings(ls: LineSet, lon0: ArrayLike, lat0: ArrayLike, z0: ArrayLike,
                   lon1: ArrayLike, lat1: ArrayLike, z1: ArrayLike,
                   eligible: ArrayLike) -> Events:
    """Crossings of the line set's pieces by the particle steps P0 -> P1.

    Parameters
    ----------
    ls : LineSet
        The pieces and their hash.
    lon0, lat0, z0 : array_like of float, shape (P,)
        Step start: geographic degrees (any longitude branch) and depth.
    lon1, lat1, z1 : array_like of float, shape (P,)
        Step end, likewise.
    eligible : array_like of bool, shape (P,)
        Particles whose steps are tested; the others give no event.

    Returns
    -------
    Events
        Ordered by particle, then ``ordinal`` (``frac``, then piece index).
        An event at ``frac`` 0 or 1 carries the step's start or end itself
        (longitude normalised); an interior one the point at ``frac`` of the
        lifted chart.  The result does not depend on the thread count.

    Raises
    ------
    ValueError
        The arrays are not 1-D of one length.
    """
    (x0, y0, zz0, x1, y1, zz1), ok = _inputs(lon0, lat0, z0, lon1, lat1, z1, eligible)
    n = x0.shape[0]
    h = ls._hash
    geo = (ls.lon_a, ls.lat_a, ls.lon_b, ls.lat_b, ls.turn_a, ls.lon_e, ls.turn_e, h.keys, h.starts,
           h.pieces, h.piece_i0, h.piece_ilen, h.piece_j0, h.n_lon, h.n_lat,
           h.c_lon, h.c_lat, h.j_lo, h.j_hi)
    counts = np.zeros(n, dtype=np.int64)
    _count_pass(x0, y0, zz0, x1, y1, zz1, ok, *geo, counts)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    out = Events(particle=np.empty(total, dtype=np.int64),
                 piece=np.empty(total, dtype=np.int32),
                 frac=np.empty(total, dtype=np.float64),
                 step_direction=np.empty(total, dtype=np.int8),
                 lon=np.empty(total, dtype=np.float64),
                 lat=np.empty(total, dtype=np.float64),
                 z=np.empty(total, dtype=np.float64),
                 ordinal=np.empty(total, dtype=np.int32))
    if total:
        img = np.empty(total, dtype=np.int8)
        _fill_pass(x0, y0, zz0, x1, y1, zz1, *geo, offsets, out.particle, out.piece,
                   out.frac, out.step_direction, img, out.lon, out.lat, out.z, out.ordinal)
    return out


def find_horizon_crossings(depth: float, lon0: ArrayLike, lat0: ArrayLike, z0: ArrayLike,
                           lon1: ArrayLike, lat1: ArrayLike, z1: ArrayLike,
                           eligible: ArrayLike) -> Events:
    """Crossings of the depth horizon ``depth`` by the particle steps.

    ``side(z) = +1 if z >= depth else -1``; a crossing when the sides of ``z0``
    and ``z1`` differ, at ``frac = (depth - z0) / (z1 - z0)``.

    Parameters
    ----------
    depth : float
        The horizon, metres positive down.
    lon0, lat0, z0 : array_like of float, shape (P,)
        Step start: geographic degrees (any longitude branch) and depth.
    lon1, lat1, z1 : array_like of float, shape (P,)
        Step end, likewise.
    eligible : array_like of bool, shape (P,)
        Particles whose steps are tested; the others give no event.

    Returns
    -------
    Events
        At most one event per particle, ordered by particle; ``piece`` and
        ``ordinal`` are 0; ``step_direction`` is 0 from above the horizon
        (``z < depth``) to at-or-below it, 1 the reverse.  An event at
        ``frac`` 0 or 1 carries the step's start or end itself (longitude
        normalised); an interior one the point at ``frac`` of the lifted
        chart.

    Raises
    ------
    ValueError
        The arrays are not 1-D of one length.
    """
    (x0, y0, zz0, x1, y1, zz1), ok = _inputs(lon0, lat0, z0, lon1, lat1, z1, eligible)
    hit = np.empty(x0.shape[0], dtype=np.bool_)
    _horizon_hits(float(depth), zz0, zz1, ok, hit)
    idx = np.flatnonzero(hit).astype(np.int64)
    total = idx.size
    out = Events(particle=idx,
                 piece=np.zeros(total, dtype=np.int32),
                 frac=np.empty(total, dtype=np.float64),
                 step_direction=np.empty(total, dtype=np.int8),
                 lon=np.empty(total, dtype=np.float64),
                 lat=np.empty(total, dtype=np.float64),
                 z=np.empty(total, dtype=np.float64),
                 ordinal=np.zeros(total, dtype=np.int32))
    if total:
        _horizon_fill(float(depth), idx, x0, y0, zz0, x1, y1, zz1, out.frac,
                      out.step_direction, out.lon, out.lat, out.z)
    return out


def segment_points(lon0: ArrayLike, lat0: ArrayLike, z0: ArrayLike,
                   lon1: ArrayLike, lat1: ArrayLike, z1: ArrayLike,
                   idx: ArrayLike, frac: ArrayLike
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions and depths on step segments ``P0[idx] -> P1[idx]`` at ``frac``.

    At ``frac`` 0.0 or 1.0 the step's own start or end is returned (with its
    longitude normalised to ``[-180, 180)``); otherwise
    ``_norm_lon(lon0 + frac * wrap180(lon1 - lon0))``,
    ``lat0 + frac * (lat1 - lat0)`` and ``z0 + frac * (z1 - z0)`` — the exact
    arithmetic of :func:`find_horizon_crossings`.

    Parameters
    ----------
    lon0, lat0, z0, lon1, lat1, z1 : array_like of float, shape (P,)
        Step start and end in geographic degrees and depth.
    idx : array_like of int, shape (M,)
        Particle index of each point.
    frac : array_like of float, shape (M,)
        Fraction along the step in ``[0, 1]``.

    Returns
    -------
    (ndarray, ndarray, ndarray)
        ``(lon, lat, z)`` of float64, shape ``(M,)``.
    """
    x0, y0, zz0, x1, y1, zz1 = (
        np.ascontiguousarray(a, dtype=np.float64) for a in (lon0, lat0, z0, lon1, lat1, z1))
    ii = np.ascontiguousarray(idx, dtype=np.int64)
    ff = np.ascontiguousarray(frac, dtype=np.float64)
    if ii.ndim != 1 or ff.shape != ii.shape:
        raise ValueError(f"segment_points: idx has shape {ii.shape}, frac {ff.shape}; "
                         "valid: 1-D arrays of one length")
    total = int(ii.shape[0])
    o_lon = np.empty(total, dtype=np.float64)
    o_lat = np.empty(total, dtype=np.float64)
    o_z = np.empty(total, dtype=np.float64)
    if total:
        _segment_points_kernel(x0, y0, zz0, x1, y1, zz1, ii, ff, o_lon, o_lat, o_z)
    return o_lon, o_lat, o_z
