"""Seeds weighted by their share of the volume transport through a section.

The quadrature behind ``utils/seed_by_transport.py``.  A section is cut into
pieces (:func:`kelp.statistics.lines.build_line_set`, the pieces and the
"+" side of a ``crossings`` item on the same polyline); every piece ``A ->
B``, depth cell ``[z_lo, z_hi)`` and release instant is one cell of the
quadrature.  With ``M = METERS_PER_DEG_LAT`` and the cosine at the piece's
mean latitude (the piece on its local tangent plane)::

    c  = cos(radians(0.5 * (lat_A + lat_B)))
    dx = wrap180(lon_B - lon_A) * c * M          dy = (lat_B - lat_A) * M
    point(fs, fz): lon = lon_A + fs * wrap180(lon_B - lon_A)   (then into [-180, 180))
                   lat = lat_A + fs * (lat_B - lat_A)
                   z   = z_lo + fz * (z_hi - z_lo)
    T(fs, fz) = (v * dx - u * dy) * (z_hi - z_lo)

``T`` is the volume transport (m3 s-1) the velocity ``(u, v)`` at the point
carries through the whole cell: positive toward the "+" side of the section,
the left of its vertex order ``A -> B``.  The velocity at the cell centre
fixes the split ``N = n_split(T(0.5, 0.5), max_transport)``, the smallest
integer >= 1 with ``|T| / N**2 <= max_transport``; the velocity is then taken
again at the centre of each of the ``N x N`` sub-cells, and sub-cell ``(i,
j)`` (``i`` along the piece, ``j`` down) gives one seed at ``point((i + 0.5)
/ N, (j + 0.5) / N)`` with its own transport ``T_ij = T((i + 0.5) / N, (j +
0.5) / N) / N**2``.  The seed's **weight is ``|T_ij|``**, never negative: the
volume flux it carries; the sense in which a particle crosses a line gives
the sign of its transport there.  In a 2-D run (a layer of ``thickness``)
the depth is 0 and the split is along the piece only: ``N`` the smallest
integer with ``|T| / N <= max_transport``, ``T_i = T((i + 0.5) / N) / N``.

A sub-cell gives no seed when its velocity is NaN (dry, outside the mesh),
when ``T_ij`` is exactly 0, or when its sign is not asked for
(``direction``: ``positive`` keeps the sub-cells whose transport goes toward
the "+" side, ``negative`` the others, ``both`` every one).  The direction is
read from the physical flow (the velocity is that of the flow, also for a
backward run).  A cell whose centre velocity is NaN or zero is not split.

The weights are a quadrature of the velocity the caller hands in (for the
tool: the run's own interpolated velocity), not the model's face transports:
their signed sum converges to the transport of that velocity field through
the section as the sub-cells shrink (smaller ``max_transport``).  A cell
whose centre velocity is small is not split even where the flow inside it
is not small, so the part of one sign alone converges more slowly than the
net transport where the flow changes sign along the section.

The module imports numpy, ``kelp.core.geometry`` and
``kelp.statistics.lines`` only.
"""
from __future__ import annotations

import math
import os
import tempfile
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import METERS_PER_DEG_LAT
from .grids import wrap180

__all__ = ["n_split", "seeds_by_transport", "write_seed_file", "SEED_COLUMNS",
           "DIRECTIONS"]

#: The columns of a seed file, in file order.
SEED_COLUMNS = ("lon", "lat", "depth", "release_sec", "weight")
#: The values of ``direction``.
DIRECTIONS = ("positive", "negative", "both")


def n_split(transport: float, max_transport: float, power: int = 2) -> int:
    """The smallest ``N >= 1`` with ``|transport| / N**power <= max_transport``.

    Parameters
    ----------
    transport : float
        The transport of a cell (any sign), finite.
    max_transport : float
        The largest transport of one seed, a finite number above 0.
    power : int
        2 for a cell split into ``N x N`` sub-cells, 1 for a split along the
        piece only.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        ``transport`` not finite; ``max_transport`` not a finite number above
        0; ``power`` not 1 or 2; a ratio ``|transport| / max_transport`` that
        is not finite.
    """
    try:
        t = abs(float(transport))
        mt = float(max_transport)
    except (TypeError, ValueError):
        raise ValueError(f"n_split: transport {transport!r}, max_transport {max_transport!r}; "
                         "valid: finite numbers, max_transport above 0") from None
    if not math.isfinite(t):
        raise ValueError(f"n_split: transport {transport!r} is not finite; valid: a finite "
                         "number")
    if not (math.isfinite(mt) and mt > 0.0):
        raise ValueError(f"max_transport: {max_transport!r}; valid: a finite number above 0")
    if power not in (1, 2) or isinstance(power, bool):
        raise ValueError(f"n_split: power {power!r}; valid: 1 or 2")
    ratio = t / mt
    if not math.isfinite(ratio):
        raise ValueError(f"n_split: |transport| / max_transport = {transport!r} / "
                         f"{max_transport!r} is not finite; valid: a larger max_transport")
    n = max(1, int(math.ceil(ratio ** (1.0 / power))))
    # the two loops make n the smallest by construction, whatever the rounding
    # of the root
    while t / float(n) ** power > mt:
        n += 1
    while n > 1 and t / float(n - 1) ** power <= mt:
        n -= 1
    return n


def _norm_lon(x: np.ndarray) -> np.ndarray:
    """Longitudes in ``[-180, 180)``."""
    r = x - 360.0 * np.floor((x + 180.0) / 360.0)
    r = np.where(r >= 180.0, r - 360.0, r)
    return np.where(r < -180.0, r + 360.0, r)


def _piece_arrays(lon_a, lat_a, lon_b, lat_b) -> Tuple[np.ndarray, ...]:
    arrs = [np.asarray(a, dtype=np.float64) for a in (lon_a, lat_a, lon_b, lat_b)]
    shape = arrs[0].shape
    if (len(shape) != 1 or shape[0] == 0
            or any(a.shape != shape for a in arrs)):
        raise ValueError("lon_a, lat_a, lon_b, lat_b: shapes "
                         + ", ".join(str(a.shape) for a in arrs)
                         + "; valid: four 1-D arrays of one length >= 1 (the pieces)")
    if not all(np.all(np.isfinite(a)) for a in arrs):
        raise ValueError("lon_a, lat_a, lon_b, lat_b: not finite; valid: finite degrees")
    return tuple(arrs)


def _depth_cells(depth_edges, thickness) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Top and thickness of every depth cell, and whether the cells are 3-D."""
    if (depth_edges is None) == (thickness is None):
        raise ValueError("depth_edges, thickness: give exactly one; valid: depth_edges "
                         "(the depth cells of a 3-D run) or thickness (the layer of a 2-D "
                         "run)")
    if depth_edges is not None:
        try:
            e = np.asarray(depth_edges, dtype=np.float64)
        except (TypeError, ValueError):
            e = np.empty(0)
        if (e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e))
                or not np.all(np.diff(e) > 0.0)):
            raise ValueError(f"depth_edges: {depth_edges!r}; valid: at least two finite, "
                             "strictly increasing depths (m, positive down)")
        return e[:-1].copy(), np.diff(e), True
    try:
        h = float(thickness)
    except (TypeError, ValueError):
        h = math.nan
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError(f"thickness: {thickness!r}; valid: a finite number above 0 (m)")
    return np.zeros(1), np.array([h]), False


def seeds_by_transport(
        velocity: Callable[[np.ndarray, np.ndarray, Optional[np.ndarray], float],
                           Tuple[np.ndarray, np.ndarray]],
        *, lon_a, lat_a, lon_b, lat_b,
        depth_edges: Optional[Sequence[float]] = None,
        thickness: Optional[float] = None,
        release_sec: Sequence[float],
        max_transport: float,
        direction: str = "both") -> Dict[str, np.ndarray]:
    """Seeds along a section with weights equal to their share of the transport.

    The quadrature of the module docstring, for every release instant, piece
    and depth cell.

    Parameters
    ----------
    velocity : callable
        ``velocity(lon, lat, z, release_sec) -> (u, v)``, four positional
        arguments: 1-D arrays of geographic positions (degrees, longitudes in
        ``[-180, 180)``), depths (m, positive down; ``None`` for a 2-D layer)
        and the release offset (s); eastward and northward velocity (m/s),
        NaN where there is none.  It is called twice per release instant:
        once with every cell centre, once with every sub-cell centre.
    lon_a, lat_a, lon_b, lat_b : array_like
        The pieces ``A -> B`` of the section in order (degrees), e.g. the
        arrays of a :class:`kelp.statistics.lines.LineSet`.
    depth_edges : sequence of float, optional
        The depth cells of a 3-D run (m, positive down): at least two finite,
        strictly increasing numbers.
    thickness : float, optional
        The layer of a 2-D run (m): exactly one of ``depth_edges`` and
        ``thickness`` is given.
    release_sec : sequence of float
        Release offsets from the run start (s), finite and >= 0, at least one.
        Each is written as given; the caller's ``velocity`` decides the
        instant it stands for.
    max_transport : float
        The largest ``|T|`` of one seed at the cell centre (m3 s-1), a finite
        number above 0.
    direction : {"positive", "negative", "both"}
        Which sub-cells give seeds, by the sign of their transport.

    Returns
    -------
    dict
        Per seed (rows in the order release instant, piece, depth cell,
        ``i``, ``j``): ``lon``, ``lat``, ``depth``, ``release_sec``,
        ``weight`` (float64; the weight ``|T_ij|`` >= 0), ``sign`` (int8: +1
        toward the "+" side, -1 the reverse), ``n`` (int64: the cell's
        ``N``), ``instant`` (int64: index into ``release_sec``).  Per release
        instant (in the given order): ``instant_transport`` (float64: the
        signed sum ``sum(sign * weight)``, the transport toward the "+" side
        by this quadrature), ``instant_weight`` (float64: the sum of the
        weights), ``instant_rows``, ``instant_cells`` (sub-cells evaluated),
        ``instant_nan``, ``instant_zero``, ``instant_filtered`` (sub-cells
        without a seed because the velocity was NaN, the transport exactly
        0, or the sign not asked for), all int64, and ``instant_max_n`` (the
        largest ``N`` of the instant's cells).

    Raises
    ------
    ValueError
        Both or neither of ``depth_edges`` and ``thickness``, or a bad value
        of either; pieces that are not four finite 1-D arrays of one length;
        an empty ``release_sec`` or an entry that is negative or not finite;
        a bad ``max_transport`` or ``direction``; a cell transport that is
        not finite (:func:`n_split`).
    """
    la, pa, lb, pb = _piece_arrays(lon_a, lat_a, lon_b, lat_b)
    z_top, z_h, three_d = _depth_cells(depth_edges, thickness)
    try:
        mt = float(max_transport)
    except (TypeError, ValueError):
        mt = math.nan
    if not (math.isfinite(mt) and mt > 0.0):
        raise ValueError(f"max_transport: {max_transport!r}; valid: a finite number above 0 "
                         "(m3 s-1)")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction: {direction!r}; valid: one of {', '.join(DIRECTIONS)}")
    try:
        instants = [float(r) for r in release_sec]
    except (TypeError, ValueError):
        raise ValueError(f"release_sec: {release_sec!r}; valid: a list of offsets (s), "
                         "finite and >= 0") from None
    if not instants:
        raise ValueError("release_sec: empty; valid: at least one offset (s)")
    for r in instants:
        if not (math.isfinite(r) and r >= 0.0):
            raise ValueError(f"release_sec: {r!r}; valid: finite offsets >= 0 (s)")
    power = 2 if three_d else 1

    # the pieces on their tangent planes
    dl = wrap180(lb - la)
    c = np.cos(np.radians(0.5 * (pa + pb)))
    dx = dl * c * METERS_PER_DEG_LAT
    dy = (pb - pa) * METERS_PER_DEG_LAT
    n_k = z_top.size
    cell_p = np.repeat(np.arange(la.size, dtype=np.int64), n_k)      # piece, then depth cell
    cell_k = np.tile(np.arange(n_k, dtype=np.int64), la.size)

    def points(p, k, fs, fz):
        lon = _norm_lon(la[p] + fs * dl[p])
        lat = pa[p] + fs * (pb[p] - pa[p])
        z = z_top[k] + fz * z_h[k] if three_d else None
        return lon, lat, z

    def transport(p, k, u, v):
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        return (v * dx[p] - u * dy[p]) * z_h[k]

    cols = {name: [] for name in ("lon", "lat", "depth", "release_sec", "weight", "sign",
                                  "n", "instant")}
    per = {name: [] for name in ("instant_transport", "instant_weight", "instant_rows",
                                 "instant_cells", "instant_nan", "instant_zero",
                                 "instant_filtered", "instant_max_n")}
    half = np.full(cell_p.size, 0.5)
    for q, rs in enumerate(instants):
        # 1. the cell centres in one call: N per cell
        lon, lat, z = points(cell_p, cell_k, half, half)
        u, v = velocity(lon, lat, z, rs)
        t_c = transport(cell_p, cell_k, u, v)
        n = np.ones(cell_p.size, dtype=np.int64)
        for e in np.flatnonzero(np.isfinite(t_c)):
            n[e] = n_split(float(t_c[e]), mt, power)
        # 2. every sub-cell centre in a second call
        per_cell = n ** power
        sub_cell = np.repeat(np.arange(cell_p.size, dtype=np.int64), per_cell)
        first = np.concatenate(([0], np.cumsum(per_cell)[:-1]))
        local = np.arange(sub_cell.size, dtype=np.int64) - first[sub_cell]
        ns = n[sub_cell]
        if three_d:
            i, j = local // ns, local % ns
        else:
            i, j = local, np.zeros_like(local)
        fs = (i + 0.5) / ns
        fz = (j + 0.5) / ns
        p, k = cell_p[sub_cell], cell_k[sub_cell]
        lon, lat, z = points(p, k, fs, fz)
        u, v = velocity(lon, lat, z, rs)
        t = transport(p, k, u, v) / ns.astype(np.float64) ** power
        finite = np.isfinite(t)
        nonzero = finite & (t != 0.0)
        if direction == "positive":
            keep = nonzero & (t > 0.0)
        elif direction == "negative":
            keep = nonzero & (t < 0.0)
        else:
            keep = nonzero
        w = np.abs(t[keep])
        sign = np.where(t[keep] > 0.0, 1, -1).astype(np.int8)
        cols["lon"].append(lon[keep])
        cols["lat"].append(lat[keep])
        cols["depth"].append(z[keep] if three_d else np.zeros(int(keep.sum())))
        cols["release_sec"].append(np.full(int(keep.sum()), rs))
        cols["weight"].append(w)
        cols["sign"].append(sign)
        cols["n"].append(ns[keep])
        cols["instant"].append(np.full(int(keep.sum()), q, dtype=np.int64))
        per["instant_transport"].append(float(np.sum(sign * w)))
        per["instant_weight"].append(float(np.sum(w)))
        per["instant_rows"].append(int(keep.sum()))
        per["instant_cells"].append(int(t.size))
        per["instant_nan"].append(int((~finite).sum()))
        per["instant_zero"].append(int((finite & ~nonzero).sum()))
        per["instant_filtered"].append(int((nonzero & ~keep).sum()))
        per["instant_max_n"].append(int(n.max()))
    out: Dict[str, np.ndarray] = {}
    for name, dtype in (("lon", np.float64), ("lat", np.float64), ("depth", np.float64),
                        ("release_sec", np.float64), ("weight", np.float64),
                        ("sign", np.int8), ("n", np.int64), ("instant", np.int64)):
        out[name] = np.concatenate(cols[name]).astype(dtype, copy=False)
    for name, values in per.items():
        out[name] = np.asarray(values, dtype=np.float64 if name in (
            "instant_transport", "instant_weight") else np.int64)
    return out


def _seed_header_candidate(line: str) -> bool:
    """Whether the seed header parser of ``kelp.core.release`` would read the
    comment ``line`` as a particle-offset header."""
    from ..core.release import _header_tokens
    return _header_tokens(line) is not None


def write_seed_file(path, rows: Mapping[str, np.ndarray], header: Sequence[str]) -> None:
    """Write seeds as a five-column seed file ``lon lat depth release_sec weight``.

    Comment lines first (each line of ``header``, prefixed with ``# `` where
    it does not start with ``#``), then one row per seed with every number
    written with 17 significant digits, so a run reads back the floats that
    were computed.  The file is written next to its final name and moved
    there at the end, so an interrupted write leaves no partial seed file.

    Parameters
    ----------
    path : path-like
        The seed file (replaced when it exists).
    rows : mapping
        ``lon``, ``lat``, ``depth``, ``release_sec``, ``weight``: 1-D arrays of
        one length (other keys are ignored).
    header : sequence of str
        Comment lines, without line ends.

    Raises
    ------
    ValueError
        Columns of different lengths, a value that is not finite, a header
        line with a line end, or one the seed header parser would read as a
        particle-offset header (the run would refuse the file).
    """
    cols = [np.asarray(rows[name], dtype=np.float64) for name in SEED_COLUMNS]
    n = cols[0].shape
    if any(c.ndim != 1 or c.shape != n for c in cols):
        raise ValueError("rows: the columns " + ", ".join(
            f"{name} {c.shape}" for name, c in zip(SEED_COLUMNS, cols))
            + "; valid: 1-D arrays of one length")
    if not all(np.all(np.isfinite(c)) for c in cols):
        raise ValueError("rows: a value is not finite; valid: finite numbers in every column")
    lines = []
    for text in header:
        text = str(text)
        if "\n" in text or "\r" in text:
            raise ValueError(f"header line {text!r} holds a line end; valid: one line each")
        line = text if text.startswith("#") else "# " + text
        if _seed_header_candidate(line):
            raise ValueError(f"header line {line!r} would be read as the seed file's "
                             "particle-offset header; valid: a comment without those words")
        lines.append(line + "\n")
    data = np.column_stack(cols)
    path = os.fspath(path)
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix=".seeds_", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
            for row in data:
                fh.write(" ".join(f"{x:.17g}" for x in row) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
