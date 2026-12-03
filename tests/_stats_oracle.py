"""An every-step NumPy oracle of the in-run statistics (tests only).

The oracle recomputes every phase-1 item from the trajectory records of a run
written at ``output_freq: 1`` from global step 0, with plain loops over the
steps and particles and the formulas of the design written out again here:

* the record clock with the integer part first,
  ``time(g, frac) = (t_g0 + (g * direction) * dt) + (frac * dt) * direction``,
  and the age ``(g - r) * dt + frac * dt``;
* lon-lat cells from one float edge array ``start + k * step`` and
  ``searchsorted`` after whole 360-degree shifts of the longitude;
* HEALPix NEST pixels from healpy itself;
* line crossings with exact sides in rational arithmetic: the longitude of a
  line carried continuously along it (zero-length pieces dropped, a piece
  ending on the start of the next, a closed line -- last vertex = first within
  two units in the last place, in any longitude branch -- ending on its first
  vertex plus whole turns), every image of the step; a crossing when the step
  ends lie on different sides of the piece's line and the piece's vertices on
  different sides of the step's line, an exact zero decided as if both step
  ends were moved east, then north; ``frac`` in the float chart of the piece's
  start, exact endpoints at ``frac`` 0 and 1; every piece tested against every
  step (no hash);
* horizon crossings with ``frac = (depth - z0) / (z1 - z0)`` and the area at
  the interpolated point;
* the status contract: counts at the post-hook status, events from a
  pre-step ALIVE particle that moved and ends ALIVE or BEACHED, failures as
  the transitions ALIVE->BEACHED, ALIVE->OUTSIDE, BEACHED->ALIVE;
* half-open bins everywhere, one ``outside`` count for a contribution with
  any key outside its bins; a missing per-particle summary entry is
  ``count == 0``;
* snapshots at ages: each particle meets age ``k`` once, at the step
  ``g = r + n_k - 1`` (``n_k = round(ages_days[k] * 86400 / dt)``, ``r`` the
  release step, at least 0), skipped when ``g`` lies after the last step; a
  particle without a cohort goes to ``no_cohort``, a counted post-hook status
  to ``count`` at the post-hook position (``outside`` with a key -1), BEACHED
  and OUTSIDE otherwise to ``ended`` (``end_state`` beached, outside);
* particle weights: an item with ``weighted`` keeps a twin of each of its
  count arrays (``weight``, ``outside_weight``, ``ended_weight``,
  ``no_cohort_weight``) that adds ``q_p = rint(w_p / quantum)`` (half to
  even, formed here from the raw float weights) where the count adds 1.

From the statistics package it imports only :class:`StatsClock`, to read the
clock attributes of a store (``t_g0`` from its hex text); every rule is
re-implemented here.  The release block of the records gives each particle's
release step and position (the first point of its release step).
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from kelp.core.particles import ParticleStatus
from kelp.statistics.clock import StatsClock

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: The observable transitions of the ``failures`` item, in the order of its axis.
TRANSITIONS = (("alive_to_beached", ALIVE, BEACHED), ("alive_to_outside", ALIVE, OUTSIDE),
               ("beached_to_alive", BEACHED, ALIVE))
#: The failure reason codes of the ``reason`` axis.
N_REASONS = 5
#: Columns of a logged crossings item and their dtypes, in order.
ROW_COLUMNS = (("particle", np.int64), ("line", np.int32), ("segment", np.int32),
               ("piece", np.int32), ("g", np.int64), ("frac", np.float64),
               ("ordinal", np.int32), ("direction", np.int8), ("lon", np.float64),
               ("lat", np.float64), ("z", np.float64))
#: Columns of the per-particle crossing summary, their dtypes and the value of a missing entry.
TABLE_COLUMNS = (("count", np.int64, 0), ("net", np.int64, 0), ("first_g", np.int64, 0),
                 ("first_frac", np.float64, np.nan), ("first_direction", np.int8, 0),
                 ("first_segment", np.int32, 0), ("last_g", np.int64, 0),
                 ("last_frac", np.float64, np.nan), ("last_direction", np.int8, 0),
                 ("last_segment", np.int32, 0))


# ---------------------------------------------------------------------------
# Records -> steps
# ---------------------------------------------------------------------------

def steps_from_records(traj: dict, *, t_g0: float, dt: float, direction: int) -> dict:
    """The pre-step and post-hook view of every global step from the records.

    Parameters
    ----------
    traj : dict
        ``load_trajectories(path)`` of a run written at ``output_freq: 1``
        from global step 0 (arrays ``(particle, record)``, the release block
        of output format 2 included).
    t_g0, dt : float
        The record clock: start of global step 0 and the step length.
    direction : int
        +1 or -1.

    Returns
    -------
    dict
        ``status0``, ``status1`` (int32), ``lon0``, ``lat0``, ``z0``,
        ``lon1``, ``lat1``, ``z1`` (float64), ``moved`` (bool), all
        ``(step, particle)``; ``release_step`` (int64, ``(particle,)``);
        ``release_lon``, ``release_lat``, ``release_z``; ``reason1`` (int8
        ``(step, particle)``) when the records carry ``failure_reason``.
        Step ``g`` of a particle released at step ``r`` starts at the release
        position with status ALIVE when ``g == r``, at the record of
        ``g - 1`` when ``g > r``; before ``r`` the particle sits at its
        release position, NOT_RELEASED.
    """
    lon_r = np.asarray(traj["lon"], dtype=np.float64).T
    lat_r = np.asarray(traj["lat"], dtype=np.float64).T
    z_r = np.asarray(traj["z"], dtype=np.float64).T
    st_r = np.asarray(traj["status"], dtype=np.int32).T
    n_steps, n_part = lon_r.shape
    want = np.array([t_g0 + (g + 1) * dt * direction for g in range(n_steps)])
    if not np.array_equal(np.asarray(traj["time"], dtype=np.float64), want):
        raise AssertionError("steps_from_records: the records are not every step from "
                             "global step 0 (output_freq 1)")
    rel_t = np.asarray(traj["release_time"], dtype=np.float64)
    rel = np.rint((rel_t - t_g0) / (dt * direction)).astype(np.int64)
    if not np.array_equal(t_g0 + rel.astype(np.float64) * dt * direction, rel_t):
        raise AssertionError("steps_from_records: a release time is not a step start")
    rlon = np.asarray(traj["release_lon"], dtype=np.float64)
    rlat = np.asarray(traj["release_lat"], dtype=np.float64)
    rz = np.asarray(traj["release_z"], dtype=np.float64)

    out = {k: np.empty((n_steps, n_part), dtype=np.float64)
           for k in ("lon0", "lat0", "z0", "lon1", "lat1", "z1")}
    status0 = np.empty((n_steps, n_part), dtype=np.int32)
    status1 = np.empty((n_steps, n_part), dtype=np.int32)
    for p in range(n_part):
        r = int(rel[p])
        for g in range(n_steps):
            status1[g, p] = st_r[g, p]
            if g < r:
                status0[g, p] = NOT_RELEASED
                start = end = (rlon[p], rlat[p], rz[p])
            else:
                end = (lon_r[g, p], lat_r[g, p], z_r[g, p])
                if g == r:
                    status0[g, p] = ALIVE
                    start = (rlon[p], rlat[p], rz[p])
                else:
                    status0[g, p] = st_r[g - 1, p]
                    start = (lon_r[g - 1, p], lat_r[g - 1, p], z_r[g - 1, p])
            out["lon0"][g, p], out["lat0"][g, p], out["z0"][g, p] = start
            out["lon1"][g, p], out["lat1"][g, p], out["z1"][g, p] = end
    moved = ((out["lon1"] != out["lon0"]) | (out["lat1"] != out["lat0"])
             | (out["z1"] != out["z0"]))
    out.update(status0=status0, status1=status1, moved=moved, release_step=rel,
               release_lon=rlon, release_lat=rlat, release_z=rz)
    if "failure_reason" in traj:
        out["reason1"] = np.asarray(traj["failure_reason"], dtype=np.int8).T.copy()
    return out


# ---------------------------------------------------------------------------
# Clock, windows, ages
# ---------------------------------------------------------------------------

class _Clock:
    """The record clock of a store (attributes read through ``StatsClock``)."""

    def __init__(self, attrs: dict) -> None:
        c = StatsClock.from_attrs(attrs)
        self.t_g0 = float(c.t_g0)
        self.dt = float(c.dt)
        self.direction = int(c.direction)
        self.units = c.units
        self.calendar = c.calendar

    def time(self, g: int, frac: float) -> float:
        return (self.t_g0 + (int(g) * self.direction) * self.dt) + (float(frac) * self.dt) * self.direction

    def step_end(self, g: int) -> float:
        return self.time(g, 1.0)


class _Windows:
    """One window family: the window of a time and the window bounds."""

    def __init__(self, spec: dict, clock: _Clock) -> None:
        self.clock = clock
        if "every" in spec:
            if spec["every"] != "1D":
                raise NotImplementedError("oracle: calendar windows other than 1D")
            if clock.units is None:
                raise ValueError("oracle: a calendar window needs a calendar axis")
            self.kind = "calendar_day"
        else:
            self.kind = "fixed"
            self.width = float(spec["every_days"]) * 86400.0
            if spec.get("origin") is not None:
                raise NotImplementedError("oracle: an ISO origin of fixed windows")
            self.origin = clock.t_g0

    def _day(self, y: int, m: int, d: int, shift: int = 0) -> Tuple[int, float]:
        import cftime
        day = cftime.datetime(y, m, d, calendar=self.clock.calendar)
        if shift:
            import datetime
            day = day + datetime.timedelta(days=shift)
        num = float(cftime.date2num(day, self.clock.units, calendar=self.clock.calendar))
        return day.year * 10000 + day.month * 100 + day.day, num

    def locate(self, t: float) -> Tuple[int, float, float]:
        """``(key, start, end)`` of the window with ``start <= t < end``."""
        if self.kind == "fixed":
            k = math.floor((t - self.origin) / self.width)
            return k, self.origin + k * self.width, self.origin + (k + 1) * self.width
        import cftime
        d = cftime.num2date(t, self.clock.units, calendar=self.clock.calendar,
                            only_use_cftime_datetimes=True)
        shift = 0
        while True:
            key, start = self._day(d.year, d.month, d.day, shift)
            _, end = self._day(d.year, d.month, d.day, shift + 1)
            if t < start:
                shift -= 1
            elif t >= end:
                shift += 1
            else:
                return key, start, end

    def meeting(self, a: float, b: float) -> List[Tuple[int, float, float]]:
        """Every window that meets the closed time range ``[a, b]``."""
        lo, hi = min(a, b), max(a, b)
        out = [self.locate(lo)]
        while out[-1][2] <= hi:
            out.append(self.locate(out[-1][2]))
        return out


def _age_seconds(g: int, frac: float, r: int, dt: float) -> float:
    return (int(g) - int(r)) * dt + float(frac) * dt


class _AgeBins:
    def __init__(self, spec: dict) -> None:
        self.width_days = float(spec["every_days"])
        self.n = int(round(float(spec["max_days"]) / self.width_days))

    def index(self, age_s: float) -> int:
        k = math.floor(age_s / (self.width_days * 86400.0))
        return k if 0 <= k < self.n else -1


class _DepthBins:
    def __init__(self, edges: Sequence[float]) -> None:
        self.edges = np.asarray(edges, dtype=np.float64)
        self.n = self.edges.size - 1

    def index(self, z: float) -> int:
        if not (z >= self.edges[0]) or z >= self.edges[-1]:
            return -1
        return int(np.searchsorted(self.edges, z, side="right")) - 1


# ---------------------------------------------------------------------------
# Geometry: wrap, grids, labels
# ---------------------------------------------------------------------------

def wrap180(x: float) -> float:
    """``x`` minus a whole multiple of 360, exactly, in ``(-180, 180]``."""
    r = math.remainder(float(x), 360.0)
    return 180.0 if r == -180.0 else r


def _lon_pm180(x: float) -> float:
    """``x`` minus a whole multiple of 360, exactly, in ``[-180, 180)``."""
    r = wrap180(x)
    return -180.0 if r == 180.0 else r


def _in_box(lon: float, lat: float, box: Sequence[float]) -> bool:
    lon0, lon1, lat0, lat1 = (float(b) for b in box)
    width = (lon1 - lon0) % 360.0 or 360.0
    return ((lon - lon0) % 360.0) < width and lat0 <= lat < lat1


class _LonLatGrid:
    def __init__(self, spec: dict) -> None:
        (lo0, lo1, los), (la0, la1, las) = spec["lon"], spec["lat"]
        self.nlon = int(round((lo1 - lo0) / los))
        self.nlat = int(round((la1 - la0) / las))
        self.lon_edges = float(lo0) + np.arange(self.nlon + 1) * float(los)
        self.lat_edges = float(la0) + np.arange(self.nlat + 1) * float(las)
        self.n_cells = self.nlon * self.nlat

    def cell_of(self, lon: float, lat: float) -> int:
        if not (math.isfinite(lon) and math.isfinite(lat)):
            return -1
        e0 = float(self.lon_edges[0])
        k = math.floor((lon - e0) / 360.0)
        lon_s = lon - 360.0 * k
        if lon_s < e0:
            lon_s += 360.0
        elif lon_s >= e0 + 360.0:
            lon_s -= 360.0
        i = int(np.searchsorted(self.lon_edges, lon_s, side="right")) - 1
        j = int(np.searchsorted(self.lat_edges, lat, side="right")) - 1
        if 0 <= i < self.nlon and 0 <= j < self.nlat:
            return j * self.nlon + i
        return -1

    def centres(self) -> Tuple[np.ndarray, np.ndarray]:
        cl = 0.5 * (self.lon_edges[:-1] + self.lon_edges[1:])
        ca = 0.5 * (self.lat_edges[:-1] + self.lat_edges[1:])
        return np.tile(cl, self.nlat), np.repeat(ca, self.nlon)

    def coords(self) -> Dict[str, np.ndarray]:
        lon, lat = self.centres()
        return {"cell_lon": lon, "cell_lat": lat}


class _HealpixGrid:
    """NEST pixels from healpy; a box keeps the pixels whose centre is inside."""

    def __init__(self, spec: dict) -> None:
        import healpy
        self.hp = healpy
        self.nside = int(spec["healpix"])
        npix = 12 * self.nside * self.nside
        box = spec.get("box")
        if box is None:
            self.pixel = np.arange(npix, dtype=np.int64)
            self.lookup = None
        else:
            clon, clat = healpy.pix2ang(self.nside, np.arange(npix), nest=True, lonlat=True)
            keep = [p for p in range(npix) if _in_box(float(clon[p]), float(clat[p]), box)]
            self.pixel = np.asarray(keep, dtype=np.int64)
            self.lookup = {int(p): c for c, p in enumerate(keep)}
        self.n_cells = int(self.pixel.size)

    def cell_of(self, lon: float, lat: float) -> int:
        if not (math.isfinite(lon) and math.isfinite(lat)):
            return -1
        pix = int(self.hp.ang2pix(self.nside, lon, lat, nest=True, lonlat=True))
        if self.lookup is None:
            return pix
        return self.lookup.get(pix, -1)

    def coords(self) -> Dict[str, np.ndarray]:
        return {"pixel": self.pixel.copy()}


def _grid(spec: dict):
    if "lonlat" in spec:
        return _LonLatGrid(spec["lonlat"])
    return _HealpixGrid(spec)


class _Labels:
    """Integer labels ``(layer, cell)`` on a grid; -1 = none."""

    def __init__(self, spec: dict, grids: Dict[str, Any]) -> None:
        self.grid = grids[spec["grid"]]
        self.names: Optional[List[str]] = None
        if "file" in spec:
            import xarray as xr
            with xr.open_dataset(spec["file"]) as ds:
                a = np.asarray(ds[spec["var"]].values)
            if a.ndim == 2:
                a = a[None]
            self.data = a.reshape(a.shape[0], -1).astype(np.int64)
        else:
            boxes = list(spec["boxes"].items())
            self.names = [n for n, _ in boxes]
            clon, clat = self.grid.centres()
            lab = np.full(self.grid.n_cells, -1, dtype=np.int64)
            for c in range(self.grid.n_cells):
                for k, (_n, box) in enumerate(boxes):
                    if _in_box(float(clon[c]), float(clat[c]), box):
                        lab[c] = k
                        break
            self.data = lab[None]
        self.n_layers = int(self.data.shape[0])
        self.n_labels = max(int(self.data.max()) + 1, 1)

    def at(self, lon: float, lat: float) -> List[int]:
        c = self.grid.cell_of(lon, lat)
        if c < 0:
            return [-1] * self.n_layers
        return [int(self.data[layer, c]) for layer in range(self.n_layers)]


def _boxes_label(lon: float, lat: float, boxes: dict) -> int:
    for k, box in enumerate(boxes.values()):
        if _in_box(lon, lat, box):
            return k
    return -1


# ---------------------------------------------------------------------------
# Lines and the crossing rule
# ---------------------------------------------------------------------------

class _Pieces:
    """The pieces of an item's polylines (inline lines); ``xa``, ``xb`` are the
    exact lifted longitudes (``Fraction``) of each piece's two vertices."""

    def __init__(self, lines: List[dict], max_piece_km: float) -> None:
        self.names = [ln["name"] for ln in lines]
        a, b, line, seg, owns, xa, xb = [], [], [], [], [], [], []
        depth_lo, depth_hi, n_seg = [], [], 0
        for li, ln in enumerate(lines):
            v = np.asarray(ln["coords"], dtype=np.float64)
            ids = ln.get("segment_ids")
            n_seg = max(n_seg, (max(ids) if ids is not None else v.shape[0] - 2) + 1)
            closed = (v[-1, 1] == v[0, 1] and abs(wrap180(float(v[-1, 0]) - float(v[0, 0])))
                      <= 2.0 * math.ulp(max(abs(float(v[0, 0])), abs(float(v[-1, 0])), 360.0)))
            last = None
            first = len(a)
            turn = 0
            for e in range(v.shape[0] - 1):
                dlon = wrap180(v[e + 1, 0] - v[e, 0])
                dlat = v[e + 1, 1] - v[e, 1]
                lat_mid = 0.5 * (v[e, 1] + v[e + 1, 1])
                turn_a = turn
                turn += _short_turns(Fraction(float(v[e + 1, 0])) - Fraction(float(v[e, 0])))
                length = 111.12 * math.sqrt((dlon * math.cos(math.radians(lat_mid))) ** 2
                                            + dlat ** 2)
                if length == 0.0:
                    continue                                  # zero-length: no piece
                if math.ceil(length / max_piece_km) != 1:
                    raise NotImplementedError("oracle: densified lines (use max_piece_km "
                                              "above every edge length)")
                a.append(v[e])
                b.append(v[e + 1])
                xa.append(Fraction(float(v[e, 0])) + 360 * turn_a)
                xb.append(Fraction(float(v[e + 1, 0])) + 360 * turn)
                line.append(li)
                seg.append(int(ids[e]) if ids is not None else e)
                owns.append(False)
                last = len(a) - 1
            if last is not None and not closed:
                owns[last] = True
            if last is not None:
                # a piece ends on the start of the next; a closed line on its first vertex plus whole turns
                for k in range(first, last):
                    xb[k] = xa[k + 1]
                if closed:
                    xb[last] = xa[first] + 360 * round((xb[last] - xa[first]) / 360)
            rng = ln.get("depth_range")
            depth_lo.append(-math.inf if rng is None else float(rng[0]))
            depth_hi.append(math.inf if rng is None else float(rng[1]))
        self.a = np.asarray(a)
        self.b = np.asarray(b)
        self.line = line
        self.segment = seg
        self.owns_end = owns
        self.xa = xa
        self.xb = xb
        self.n = len(a)
        self.n_segments = n_seg
        self.depth_lo = depth_lo
        self.depth_hi = depth_hi


def _endpoint_or_interior(frac: float, p0: Tuple[float, float, float],
                          p1: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """The event position at ``frac``: the endpoint itself at 0 and 1."""
    lon0, lat0, z0 = p0
    lon1, lat1, z1 = p1
    if frac == 0.0:
        lon, lat, z = lon0, lat0, z0
    elif frac == 1.0:
        lon, lat, z = lon1, lat1, z1
    else:
        lon = lon0 + frac * wrap180(lon1 - lon0)
        lat = lat0 + frac * (lat1 - lat0)
        z = z0 + frac * (z1 - z0)
    return _lon_pm180(lon), lat, z


def _side(d: float) -> int:
    return 1 if d >= 0.0 else -1


def _short_turns(d: Fraction) -> int:
    """The whole turns ``n`` that bring the exact difference ``d`` into (-180, 180]."""
    return -math.ceil((d - 180) / 360)


def _orient(ax, ay, bx, by, px, py) -> int:
    d = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    return (d > 0) - (d < 0)


def _plus(ax, ay, bx, by, px, py) -> bool:
    """The side of a step end, moved by (+eps, +eps**2), of the piece A -> B."""
    s = _orient(ax, ay, bx, by, px, py)
    if s:
        return s > 0
    return by < ay if by != ay else bx > ax


def _left(x0, y0, x1, y1, vx, vy) -> bool:
    """The side of a vertex of the step moved by (+eps, +eps**2)."""
    s = _orient(x0, y0, x1, y1, vx, vy)
    if s:
        return s > 0
    return y1 > y0 if y1 != y0 else x0 > x1


def step_crossings(pieces: _Pieces, p0: Tuple[float, float, float],
                   p1: Tuple[float, float, float]) -> List[dict]:
    """Every crossing of one step from ``p0`` to ``p1`` with every piece, in
    the order ``(frac, piece)``; ``ordinal`` is that rank.  The sides are exact
    (rational arithmetic on the lifted vertices and on every image of the
    step, ties as if both step ends were moved east, then north); ``frac`` is
    the float arithmetic of the chart of the piece's start."""
    lon0, lat0, _z0 = p0
    lon1, lat1, _z1 = p1
    dlon = wrap180(lon1 - lon0)
    x0, x1 = Fraction(lon0), Fraction(lon1)
    x1 += 360 * _short_turns(x1 - x0)
    y0, y1 = Fraction(lat0), Fraction(lat1)
    events = []
    for k in range(pieces.n):
        ax, bx = pieces.xa[k], pieces.xb[k]
        ay, by = Fraction(float(pieces.a[k, 1])), Fraction(float(pieces.b[k, 1]))
        lon_a, lat_a = float(pieces.a[k, 0]), float(pieces.a[k, 1])
        lon_b, lat_b = float(pieces.b[k, 0]), float(pieces.b[k, 1])
        for image in range(math.ceil((min(ax, bx) - max(x0, x1)) / 360),
                           math.floor((max(ax, bx) - min(x0, x1)) / 360) + 1):
            s0, s1 = x0 + 360 * image, x1 + 360 * image
            plus0 = _plus(ax, ay, bx, by, s0, y0)
            if plus0 == _plus(ax, ay, bx, by, s1, y1):
                continue
            if _left(s0, y0, s1, y1, ax, ay) == _left(s0, y0, s1, y1, bx, by):
                continue
            u0 = wrap180(lon0 - lon_a)
            v0 = lat0 - lat_a
            ud = wrap180(lon1 - lon_a)
            m = round((u0 + dlon - ud) / 360.0)
            v1 = lat1 - lat_a
            ub = wrap180(lon_b - lon_a)
            vb = lat_b - lat_a
            kk = round((u0 - float(s0 - ax)) / 360.0)          # the chart image of this image of the step
            a0 = u0 if kk == 0 else u0 - 360.0 * kk
            a1 = ud + 360.0 * m if kk == 0 else ud + 360.0 * (m - kk)
            d0 = ub * v0 - vb * a0
            d1 = ub * v1 - vb * a1
            frac = d0 / (d0 - d1) if d0 != d1 else 0.0
            frac = 0.0 if not frac > 0.0 else min(frac, 1.0)
            lon, lat, z = _endpoint_or_interior(frac, p0, p1)
            events.append({"piece": k, "frac": frac, "image": kk,
                           "step_direction": 1 if plus0 else 0,
                           "lon": lon, "lat": lat, "z": z})
    events.sort(key=lambda e: (e["frac"], e["piece"], e.pop("image")))
    for i, e in enumerate(events):
        e["ordinal"] = i
    return events


def step_crossings_by_piece_parameter(pieces: _Pieces, p0: Tuple[float, float, float],
                                      p1: Tuple[float, float, float]) -> List[dict]:
    """A second formulation of the crossings of one step, in the order
    ``(frac, piece)``: float sides in the chart of the step lifted from its
    start (a position on a line on the ``+`` side), a crossing owned by the
    piece whose parameter of the meeting point is ``0 <= s < 1`` (``s == 1``
    on the last piece of an open line), the piece images ``k = -1, +1``.  It
    gives the events of :func:`step_crossings` value for value for every step
    with no end on a line and no vertex within rounding of the step's line."""
    lon0, lat0, _z0 = p0
    lon1, lat1, _z1 = p1
    dlon = wrap180(lon1 - lon0)
    events = []
    for k in range(pieces.n):
        lon_a, lat_a = float(pieces.a[k, 0]), float(pieces.a[k, 1])
        lon_b, lat_b = float(pieces.b[k, 0]), float(pieces.b[k, 1])
        u0 = wrap180(lon0 - lon_a)
        v0 = lat0 - lat_a
        ud = wrap180(lon1 - lon_a)
        m = round((u0 + dlon - ud) / 360.0)
        u1 = ud + 360.0 * m
        v1 = lat1 - lat_a
        ub = wrap180(lon_b - lon_a)
        vb = lat_b - lat_a
        images = [0]
        lo, hi = min(u0, u1), max(u0, u1)
        if not (lo > -180.0 and hi <= 180.0):
            for kk in (-1, 1):
                plo, phi = min(0.0, ub) + 360.0 * kk, max(0.0, ub) + 360.0 * kk
                if plo <= hi and lo <= phi:
                    images.append(kk)
        for kk in images:
            u0k = u0 if kk == 0 else u0 - 360.0 * kk
            u1k = u1 if kk == 0 else ud + 360.0 * (m - kk)
            d0 = ub * v0 - vb * u0k
            d1 = ub * v1 - vb * u1k
            s0, s1 = _side(d0), _side(d1)
            if s0 == s1:
                continue
            frac = d0 / (d0 - d1)
            if frac == 0.0:
                uq, vq = u0k, v0
            elif frac == 1.0:
                uq, vq = u1k, v1
            else:
                uq = u0k + frac * (u1k - u0k)
                vq = v0 + frac * (v1 - v0)
            s = uq / ub if abs(ub) >= abs(vb) else vq / vb
            if not ((0.0 <= s < 1.0) or (pieces.owns_end[k] and s == 1.0)):
                continue
            lon, lat, z = _endpoint_or_interior(frac, p0, p1)
            events.append({"piece": k, "frac": frac,
                           "step_direction": 0 if (s0 == -1 and s1 == 1) else 1,
                           "lon": lon, "lat": lat, "z": z})
    events.sort(key=lambda e: (e["frac"], e["piece"]))
    for i, e in enumerate(events):
        e["ordinal"] = i
    return events


def step_horizon(depth: float, p0: Tuple[float, float, float],
                 p1: Tuple[float, float, float]) -> Optional[dict]:
    """The horizon crossing of one step, or None (side = +1 at or below)."""
    z0, z1 = p0[2], p1[2]
    s0 = 1 if z0 >= depth else -1
    s1 = 1 if z1 >= depth else -1
    if s0 == s1:
        return None
    frac = (depth - z0) / (z1 - z0)
    lon, lat, z = _endpoint_or_interior(frac, p0, p1)
    return {"frac": frac, "step_direction": 0 if z0 < depth else 1,
            "lon": lon, "lat": lat, "z": z}


# ---------------------------------------------------------------------------
# Cohorts
# ---------------------------------------------------------------------------

def _cohorts(spec: Optional[dict], steps: dict, clock: _Clock, labels: Dict[str, _Labels]
             ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """Per-particle cohort index (int32, -1 none) and the cohort table."""
    if spec is None:
        return None, None
    by = list(spec["by"])
    r = np.maximum(steps["release_step"], 0)
    n = r.size
    cols: List[Tuple[str, list]] = []
    if "release_time" in by:
        rt = spec.get("release_time")
        if rt is None:
            cols.append(("release_step", [int(x) for x in r]))
        else:
            if rt.get("origin") is not None:
                raise NotImplementedError("oracle: an ISO origin of release time bins")
            width = float(rt["bins_days"]) * 86400.0
            vals = []
            for x in r:
                t_rel = clock.t_g0 + int(x) * clock.dt * clock.direction
                vals.append(math.floor((t_rel - clock.t_g0) / width))
            cols.append(("release_bin", vals))
    if "release_depth" in by:
        rd = spec.get("release_depth")
        z = steps["release_z"]
        if rd is None:
            cols.append(("release_depth", [float(x) for x in z]))
        else:
            edges = np.asarray(rd["edges_m"], dtype=np.float64)
            vals = []
            for x in z:
                if not (x >= edges[0]) or x >= edges[-1]:
                    vals.append(None)
                else:
                    vals.append(float(edges[int(np.searchsorted(edges, x, side="right")) - 1]))
            cols.append(("release_depth", vals))
    if "release_label" in by:
        rl = spec["release_label"]
        lab = labels[rl["labels"]]
        layer = int(rl.get("layer") or 0)
        vals = []
        for p in range(n):
            v = lab.at(float(steps["release_lon"][p]), float(steps["release_lat"][p]))[layer]
            vals.append(None if v < 0 else v)
        cols.append(("release_label", vals))
    rows = [tuple(c[1][p] for c in cols) for p in range(n)]
    table_rows = sorted({row for row in rows if None not in row})
    at = {row: i for i, row in enumerate(table_rows)}
    cohort = np.array([at.get(row, -1) for row in rows], dtype=np.int32)
    dtypes = {"release_step": np.int64, "release_bin": np.int64,
              "release_depth": np.float64, "release_label": np.int32}
    table = {name: np.array([row[i] for row in table_rows], dtype=dtypes[name])
             for i, (name, _v) in enumerate(cols)}
    if "release_step" in table:
        table["release_time"] = np.array(
            [clock.t_g0 + (int(x) * clock.direction) * clock.dt for x in table["release_step"]],
            dtype=np.float64)
    return cohort, table


# ---------------------------------------------------------------------------
# The oracle
# ---------------------------------------------------------------------------

class _Dense:
    """One item's dense ``count`` (named dims) and ``outside`` (per layer or
    scalar); a weighted item also keeps their twins ``weight`` and
    ``outside_weight``, which add the particle's integer weight where the
    counts add 1."""

    def __init__(self, dims: List[Tuple[str, int]], n_layers: Optional[int],
                 weighted: bool = False) -> None:
        self.dims = tuple(d for d, _ in dims)
        self.count = np.zeros(tuple(n for _, n in dims), dtype=np.int64)
        self.outside = np.zeros((n_layers,) if n_layers is not None else (), dtype=np.int64)
        self.weighted = bool(weighted)
        self.weight = np.zeros_like(self.count)
        self.outside_weight = np.zeros_like(self.outside)

    def add(self, keys: Sequence[int], layer: Optional[int] = None, q: int = 0) -> None:
        if any(k < 0 for k in keys):
            at = () if layer is None else (layer,)
            self.outside[at] += 1
            self.outside_weight[at] += q
        else:
            self.count[tuple(keys)] += 1
            self.weight[tuple(keys)] += q

    def arrays(self, outside_dims: Tuple[str, ...]) -> Dict[str, Tuple[np.ndarray, tuple]]:
        """``{name: (data, dims)}``: the counts, and their twins when weighted."""
        out = {"count": (self.count, self.dims), "outside": (self.outside, outside_dims)}
        if self.weighted:
            out["weight"] = (self.weight, self.dims)
            out["outside_weight"] = (self.outside_weight, outside_dims)
        return out


def integer_weights(section: dict, particle_weights) -> Optional[np.ndarray]:
    """The integer weights ``q_p = rint(w_p / quantum)`` (int64, half to even)
    of the raw float weights, with the section's quantum; None without
    ``statistics.weights``."""
    spec = section.get("weights")
    if spec is None:
        return None
    if particle_weights is None:
        raise ValueError("oracle: statistics.weights without particle_weights")
    w = np.asarray(particle_weights, dtype=np.float64)
    return np.rint(w / float(spec["quantum"])).astype(np.int64)


def oracle(section: dict, steps: dict, *, clock_attrs: dict, planned_steps: int,
           particle_offset: int, three_d: bool, reason: Optional[np.ndarray],
           particle_weights: Optional[np.ndarray] = None) -> dict:
    """Every item of a ``statistics:`` section from the every-step view.

    Parameters
    ----------
    section : dict
        The raw ``statistics:`` section (file paths absolute; lines inline).
    steps : dict
        :func:`steps_from_records` of the run.
    clock_attrs : dict
        The clock attributes of the run's store (``t_g0_hex``, ``dt``,
        ``direction``, ``time_units``, ``time_calendar``).
    planned_steps : int
        The steps of the whole configured run (follow-up cutoff).
    particle_offset : int
        Global index of the run's first particle.
    three_d : bool
        A 3-D run (depth keys allowed).
    reason : numpy.ndarray or None
        The post-hook failure reason ``(step, particle)`` when tracked.
    particle_weights : numpy.ndarray, optional
        The raw float weights of the run's particles (with
        ``statistics.weights``); the oracle forms ``q_p = rint(w_p /
        quantum)`` itself (:func:`integer_weights`), and every item with
        ``weighted`` gets the twins ``weight``, ``outside_weight``,
        ``ended_weight``, ``no_cohort_weight`` of its count arrays.

    Returns
    -------
    dict
        ``{"dense": {item: {name: (data, dims)}}, "coords": {item: {name:
        values}}, "rows": {item: {column: array}}`` (canonical order:
        particle, line, g, ordinal), ``"tables": {"_set" or item: {name:
        array}}}``.
    """
    clock = _Clock(clock_attrs)
    n_steps, n_part = steps["status1"].shape
    grids = {n: _grid(s) for n, s in section.get("grids", {}).items()}
    labels = {n: _Labels(s, grids) for n, s in section.get("labels", {}).items()}
    depth_bins = {n: _DepthBins(e) for n, e in section.get("depth_bins", {}).items()}
    age_bins = {n: _AgeBins(s) for n, s in section.get("age_bins", {}).items()}
    windows = {n: _Windows(s, clock) for n, s in section.get("windows", {}).items()}
    cohort, cohort_table = _cohorts(section.get("cohorts"), steps, clock, labels)
    r_all = np.maximum(steps["release_step"], 0)
    g_last = n_steps - 1
    wq = integer_weights(section, particle_weights)
    if wq is not None and wq.shape != (n_part,):
        raise ValueError(f"oracle: {wq.size} weights for {n_part} particles")

    dense: Dict[str, Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]] = {}
    coords: Dict[str, Dict[str, np.ndarray]] = {}
    rows: Dict[str, Dict[str, np.ndarray]] = {}
    tables: Dict[str, Dict[str, np.ndarray]] = {}
    set_table = {"particle": particle_offset + np.arange(n_part, dtype=np.int64)}
    if cohort is not None:
        set_table["cohort"] = cohort
        set_table.update(cohort_table)
    tables["_set"] = set_table

    def pos(which: str, g: int, p: int) -> Tuple[float, float, float]:
        return (float(steps["lon" + which][g, p]), float(steps["lat" + which][g, p]),
                float(steps["z" + which][g, p]))

    for it in section["items"]:
        name, typ, by = it["name"], it["type"], list(it["by"])
        if not three_d and "depth" in by:
            raise ValueError("oracle: depth in a 2-D run")
        weighted = bool(it.get("weighted", False))
        if weighted and wq is None:
            raise ValueError(f"oracle: item {name!r} is weighted without statistics.weights")

        def q_of(p: int) -> int:
            """The weight term of particle ``p`` (0 in an unweighted item)."""
            return int(wq[p]) if weighted else 0
        win = windows.get(it.get("window")) if "window" in by else None
        ages = age_bins.get(it.get("age_bins")) if "age" in by else None
        dbins = depth_bins.get(it.get("depth_bins")) if "depth" in by else None

        # the window axis: windows with a counted step end (step-end items) or
        # windows that meet the covered time range (event items)
        counted = list(range(n_steps))
        if typ == "counts":
            if int(it.get("every_steps", 1)) != 1:
                raise NotImplementedError("oracle: every_steps > 1")
            mfu = it.get("min_follow_up_days")
            if mfu is not None:
                counted = [g for g in counted
                           if (planned_steps - (g + 1)) * clock.dt >= float(mfu) * 86400.0]
        win_list: List[Tuple[int, float, float]] = []
        if win is not None:
            if typ in ("counts", "failures", "snapshots"):
                found = {win.locate(clock.step_end(g)) for g in counted}
                win_list = sorted(found, key=lambda w: w[1])
            else:
                win_list = win.meeting(clock.time(0, 0.0), clock.time(g_last, 1.0))
        win_at = {w[0]: i for i, w in enumerate(win_list)}

        def window_index(t: float) -> int:
            return win_at.get(win.locate(t)[0], -1)

        def age_index(g: int, frac: float, p: int) -> int:
            return ages.index(_age_seconds(g, frac, int(r_all[p]), clock.dt))

        item_coords: Dict[str, np.ndarray] = {}
        if win is not None:
            item_coords["window"] = np.array([w[0] for w in win_list], dtype=np.int64)
            item_coords["window_start"] = np.array([w[1] for w in win_list], dtype=np.float64)
            item_coords["window_end"] = np.array([w[2] for w in win_list], dtype=np.float64)
        if ages is not None:
            item_coords["age_lo_days"] = np.arange(ages.n) * ages.width_days
            item_coords["age_hi_days"] = (np.arange(ages.n) + 1) * ages.width_days
        if dbins is not None:
            item_coords["depth_lo"] = dbins.edges[:-1].copy()
            item_coords["depth_hi"] = dbins.edges[1:].copy()
        n_cohorts = 0 if cohort_table is None else len(next(iter(cohort_table.values())))
        if "cohort" in by:
            item_coords.update({k: v.copy() for k, v in cohort_table.items()})

        # ---- snapshots at ages ---------------------------------------------
        if typ == "snapshots":
            grid = grids[it["grid"]] if "cell" in by else None
            lab = labels[it["labels"]] if "label" in by else None
            ages_days = [float(a) for a in it["ages_days"]]
            n_k = [int(round(a * 86400.0 / clock.dt)) for a in ages_days]
            if any(abs(n * clock.dt - a * 86400.0) > 1e-6 * clock.dt
                   for n, a in zip(n_k, ages_days)):
                raise NotImplementedError("oracle: ages off the step grid")
            n_ages = len(n_k)
            by_cohort = "cohort" in by
            sizes = []
            for key in by:
                if key == "cell":
                    sizes.append(("cell", grid.n_cells))
                    item_coords.update(grid.coords())
                elif key == "label":
                    sizes += [("layer", lab.n_layers), ("label", lab.n_labels)]
                    item_coords["label"] = np.arange(lab.n_labels)
                    if lab.names is not None:
                        item_coords["label_name"] = np.array(lab.names)
                elif key == "depth":
                    sizes.append(("depth", dbins.n))
                elif key == "window":
                    sizes.append(("window", len(win_list)))
                elif key == "cohort":
                    sizes.append(("cohort", n_cohorts))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r} of a snapshots item")
            sizes.append(("snapshot_age", n_ages))
            lead = [("snapshot_age", n_ages)] + ([("cohort", n_cohorts)] if by_cohort else [])
            o_sizes = lead + ([("layer", lab.n_layers)] if lab is not None else [])
            e_sizes = lead + [("end_state", 2)]
            count = np.zeros(tuple(n for _, n in sizes), dtype=np.int64)
            outside = np.zeros(tuple(n for _, n in o_sizes), dtype=np.int64)
            ended = np.zeros(tuple(n for _, n in e_sizes), dtype=np.int64)
            no_cohort = np.zeros(n_ages, dtype=np.int64)
            # the twins: the same bins, the particle's integer weight in place of 1
            count_w, outside_w = np.zeros_like(count), np.zeros_like(outside)
            ended_w, no_cohort_w = np.zeros_like(ended), np.zeros_like(no_cohort)
            alive_states = ((ALIVE,) if it.get("status", "alive") == "alive"
                            else (ALIVE, BEACHED))
            for p in range(n_part):
                r = int(r_all[p])
                q = q_of(p)
                for k, n in enumerate(n_k):
                    g = r + n - 1                     # the step whose end has age n * dt
                    if g > g_last:
                        continue                      # not reached within the run
                    if by_cohort and int(cohort[p]) < 0:
                        no_cohort[k] += 1
                        no_cohort_w[k] += q
                        continue
                    cpart = (int(cohort[p]),) if by_cohort else ()
                    s1 = int(steps["status1"][g, p])
                    if s1 not in alive_states:
                        if s1 == BEACHED:
                            ended[(k,) + cpart + (0,)] += 1
                            ended_w[(k,) + cpart + (0,)] += q
                        elif s1 == OUTSIDE:
                            ended[(k,) + cpart + (1,)] += 1
                            ended_w[(k,) + cpart + (1,)] += q
                        else:
                            raise AssertionError(f"oracle: particle {p} has status {s1} at "
                                                 f"step {g}, after its release")
                        continue
                    lon1, lat1, z1 = pos("1", g, p)
                    layers = lab.at(lon1, lat1) if lab is not None else [None]
                    for layer, lab_value in enumerate(layers):
                        keys: List[int] = []
                        for key in by:
                            if key == "cell":
                                keys.append(grid.cell_of(lon1, lat1))
                            elif key == "label":
                                keys += [layer, lab_value]
                            elif key == "depth":
                                keys.append(dbins.index(z1))
                            elif key == "window":
                                keys.append(window_index(clock.step_end(g)))
                            elif key == "cohort":
                                keys.append(int(cohort[p]))
                        if any(x < 0 for x in keys):
                            at = (k,) + cpart + ((layer,) if lab is not None else ())
                            outside[at] += 1
                            outside_w[at] += q
                        else:
                            count[tuple(keys) + (k,)] += 1
                            count_w[tuple(keys) + (k,)] += q
            item_coords["ages_days"] = np.array(ages_days, dtype=np.float64)
            item_coords["end_state"] = np.array(["beached", "outside"])
            c_dims = tuple(d for d, _ in sizes)
            o_dims = tuple(d for d, _ in o_sizes)
            e_dims = tuple(d for d, _ in e_sizes)
            dense[name] = {"count": (count, c_dims), "outside": (outside, o_dims),
                           "ended": (ended, e_dims)}
            if by_cohort:
                dense[name]["no_cohort"] = (no_cohort, ("snapshot_age",))
            if weighted:
                dense[name].update({"weight": (count_w, c_dims),
                                    "outside_weight": (outside_w, o_dims),
                                    "ended_weight": (ended_w, e_dims)})
                if by_cohort:
                    dense[name]["no_cohort_weight"] = (no_cohort_w, ("snapshot_age",))
            coords[name] = item_coords
            continue

        # ---- counts and failures -------------------------------------------
        if typ in ("counts", "failures"):
            grid = grids[it["grid"]] if "cell" in by else None
            lab = labels[it["labels"]] if "label" in by else None
            sizes = []
            for key in by:
                if key == "cell":
                    sizes.append(("cell", grid.n_cells))
                    item_coords.update(grid.coords())
                elif key == "label":
                    sizes += [("layer", lab.n_layers), ("label", lab.n_labels)]
                    item_coords["label"] = np.arange(lab.n_labels)
                    if lab.names is not None:
                        item_coords["label_name"] = np.array(lab.names)
                elif key == "depth":
                    sizes.append(("depth", dbins.n))
                elif key == "window":
                    sizes.append(("window", len(win_list)))
                elif key == "cohort":
                    sizes.append(("cohort", n_cohorts))
                elif key == "age":
                    sizes.append(("age", ages.n))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r}")
            if typ == "failures":
                sizes.append(("transition", len(TRANSITIONS)))
                if reason is not None:
                    sizes.append(("reason", N_REASONS))
            acc = _Dense(sizes, lab.n_layers if lab is not None else None, weighted)
            alive_states = ((ALIVE,) if it.get("status", "alive") == "alive"
                            else (ALIVE, BEACHED))
            counted_set = set(counted)
            for g in range(n_steps):
                for p in range(n_part):
                    s0, s1 = int(steps["status0"][g, p]), int(steps["status1"][g, p])
                    if typ == "counts":
                        if g not in counted_set or s1 not in alive_states:
                            continue
                        extra: List[int] = []
                    else:
                        tr = [k for k, (_n, a, b) in enumerate(TRANSITIONS) if s0 == a and s1 == b]
                        if not tr:
                            continue
                        extra = [tr[0]]
                        if reason is not None:
                            rc = int(reason[g, p])
                            extra.append(rc if 0 <= rc < N_REASONS else -1)
                    lon1, lat1, z1 = pos("1", g, p)
                    layers = lab.at(lon1, lat1) if lab is not None else [None]
                    for layer, lab_value in enumerate(layers):
                        keys: List[int] = []
                        for key in by:
                            if key == "cell":
                                keys.append(grid.cell_of(lon1, lat1))
                            elif key == "label":
                                keys += [layer, lab_value]
                            elif key == "depth":
                                keys.append(dbins.index(z1))
                            elif key == "window":
                                keys.append(window_index(clock.step_end(g)))
                            elif key == "cohort":
                                keys.append(int(cohort[p]))
                            elif key == "age":
                                keys.append(age_index(g, 1.0, p))
                        acc.add(keys + extra, layer if lab is not None else None, q_of(p))
            if typ == "failures":
                item_coords["transition"] = np.array([t[0] for t in TRANSITIONS])
                if reason is not None:
                    item_coords["reason"] = np.arange(N_REASONS)
            dense[name] = acc.arrays(("layer",) if lab is not None else ())
            coords[name] = item_coords
            continue

        # ---- crossings and horizon crossings ---------------------------------
        if typ == "crossings":
            pieces = _Pieces(it["lines"]["inline"], float(it.get("max_piece_km", 5.0)))
            per_particle = bool(it.get("per_particle", False))
            log = bool(it.get("log", False))
            n_lines = len(pieces.names)
            sizes = []
            for key in by:
                sizes.append((key, {"line": n_lines, "line_segment": pieces.n_segments,
                                    "direction": 2,
                                    "depth": dbins.n if dbins else 0,
                                    "window": len(win_list), "cohort": n_cohorts,
                                    "age": ages.n if ages else 0}[key]))
            item_coords["line"] = np.array(pieces.names)
            item_coords["line_segment"] = np.arange(pieces.n_segments)
            item_coords["direction"] = np.array([0, 1], dtype=np.int8)
        else:
            depth = float(it["depth"])
            area = it.get("area")
            per_particle = log = False
            area_labels = labels[area["labels"]] if area and "labels" in area else None
            area_layer = int(area.get("layer") or 0) if area_labels is not None else 0
            sizes = []
            for key in by:
                sizes.append((key, {"label": (area_labels.n_labels if area_labels is not None
                                              else len(area["boxes"]) if area else 0),
                                    "direction": 2, "window": len(win_list),
                                    "cohort": n_cohorts, "age": ages.n if ages else 0}[key]))
            item_coords["direction"] = np.array([0, 1], dtype=np.int8)
            if "label" in by:
                n_lab = dict(sizes)["label"]
                item_coords["label"] = np.arange(n_lab)
                names = (area_labels.names if area_labels is not None
                         else list(area["boxes"]))
                if names is not None:
                    item_coords["label_name"] = np.array(names)
        acc = _Dense(sizes, None, weighted)
        tab = None
        if per_particle:
            tab = {c: np.full((n_part, n_lines), fill, dtype=dt) for c, dt, fill in TABLE_COLUMNS}
        logged: List[tuple] = []
        for g in range(n_steps):
            for p in range(n_part):
                s0, s1 = int(steps["status0"][g, p]), int(steps["status1"][g, p])
                if s0 != ALIVE or s1 not in (ALIVE, BEACHED) or not steps["moved"][g, p]:
                    continue
                p0, p1 = pos("0", g, p), pos("1", g, p)
                if typ == "crossings":
                    evs = step_crossings(pieces, p0, p1)
                    kept = [e for e in evs
                            if pieces.depth_lo[pieces.line[e["piece"]]] <= e["z"]
                            < pieces.depth_hi[pieces.line[e["piece"]]]]
                    for i, e in enumerate(kept):
                        e["ordinal"] = i
                else:
                    e = step_horizon(depth, p0, p1)
                    kept = [] if e is None else [dict(e, piece=0, ordinal=0)]
                for e in kept:
                    phys = e["step_direction"] if clock.direction > 0 else 1 - e["step_direction"]
                    t_ev = clock.time(g, e["frac"])
                    keys = []
                    area_value = None
                    if typ == "horizon_crossings" and area:
                        if area_labels is not None:
                            area_value = area_labels.at(e["lon"], e["lat"])[area_layer]
                        else:
                            area_value = _boxes_label(e["lon"], e["lat"], area["boxes"])
                    for key in by:
                        if key == "line":
                            keys.append(pieces.line[e["piece"]])
                        elif key == "line_segment":
                            keys.append(pieces.segment[e["piece"]])
                        elif key == "direction":
                            keys.append(phys)
                        elif key == "depth":
                            keys.append(dbins.index(e["z"]))
                        elif key == "window":
                            keys.append(window_index(t_ev))
                        elif key == "cohort":
                            keys.append(int(cohort[p]))
                        elif key == "age":
                            keys.append(age_index(g, e["frac"], p))
                        elif key == "label":
                            keys.append(area_value)
                    if area_value is not None and area_value < 0:
                        keys.append(-1)                      # the area always restricts
                    acc.add(keys, None, q_of(p))
                    if typ != "crossings":
                        continue
                    li = pieces.line[e["piece"]]
                    seg = pieces.segment[e["piece"]]
                    if tab is not None:
                        if tab["count"][p, li] == 0:
                            tab["first_g"][p, li] = g
                            tab["first_frac"][p, li] = e["frac"]
                            tab["first_direction"][p, li] = phys
                            tab["first_segment"][p, li] = seg
                        tab["count"][p, li] += 1
                        tab["net"][p, li] += 1 if phys == 0 else -1
                        tab["last_g"][p, li] = g
                        tab["last_frac"][p, li] = e["frac"]
                        tab["last_direction"][p, li] = phys
                        tab["last_segment"][p, li] = seg
                    if log:
                        logged.append((particle_offset + p, li, seg, e["piece"], g, e["frac"],
                                       e["ordinal"], phys, e["lon"], e["lat"], e["z"]))
        dense[name] = acc.arrays(())
        coords[name] = item_coords
        if tab is not None:
            tables[name] = tab
        if log:
            logged.sort(key=lambda row: (row[0], row[1], row[4], row[6]))
            rows[name] = {c: np.array([row[i] for row in logged], dtype=dt)
                          for i, (c, dt) in enumerate(ROW_COLUMNS)}
    return {"dense": dense, "coords": coords, "rows": rows, "tables": tables}
