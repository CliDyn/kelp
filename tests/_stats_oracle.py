"""An every-step NumPy oracle of the in-run statistics (tests only).

The oracle recomputes the statistics items from the trajectory records of a run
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
* with ``time.max_age_days`` (``expiry``) status 5 (EXPIRED) as an end
  state of its own: the transitions ALIVE->EXPIRED and BEACHED->EXPIRED,
  ``end_state`` / cause ``expired`` in snapshots, age_moments, regions,
  field_events (closing the pending passes of an ALIVE particle, a status
  row ``expired``), pair_separation (outside > expired > beached) and the
  end record, a crossing step may end EXPIRED;
* half-open bins everywhere, one ``outside`` count for a contribution with
  any key outside its bins; a missing per-particle summary entry is
  ``count == 0``;
* snapshots at ages: each particle meets age ``k`` once, at the step
  ``g = r + n_k - 1`` (``n_k = round(ages_days[k] * 86400 / dt)``, ``r`` the
  release step, at least 0), skipped when ``g`` lies after the last step; a
  particle without a cohort goes to ``no_cohort``, a counted post-hook status
  to ``count`` at the post-hook position (``outside`` with a key -1), BEACHED
  and OUTSIDE otherwise to ``ended`` (``end_state`` beached, outside);
* face transports on a lon-lat grid: the edge counts of both step ends (the
  number of grid lines at or below each coordinate; unbounded longitude
  counts, ``nlon`` lines per turn on a full-turn grid and ``nlon + 1`` on a
  regional one), every line between them crossed once, the lines sorted by
  ``(frac, family, line)`` and walked from the start cell, so the transverse
  indices of a face are those of the walk's cell; signs ``+1`` toward larger
  longitude, latitude and depth in physical time; a crossing without a face
  (a transverse index or vertical bin outside, a ``by`` key of -1) adds 1
  (its twin the absolute weight) to ``outside`` of its family;
* the first line reached (``first_of_set``): the particle's first crossing
  row of the item in ``(g, ordinal)`` order, binned with that crossing's keys
  into ``first_hit`` or, with a key -1, ``first_hit_outside``;
* particle weights: an item with ``weighted`` keeps a twin of each of its
  count arrays (``weight``, ``outside_weight``, ``ended_weight``,
  ``no_cohort_weight``) that adds ``q_p = rint(w_p / quantum)`` (half to
  even, formed here from the raw float weights) where the count adds 1;
* ``field_events`` with ``log_instants``: each decided candidate takes the
  level crossing that began its interval (``x_*``, the properties there from
  the crossing step's samples at its ``frac``), the position and properties at
  its decision instant, and ``max_offset``, the largest ``|F - level|`` over 0,
  ``|F1 - level|`` of every crossing-eligible step whose end lies strictly
  after the crossing and at or before the decision, and the value at the
  decision instant (D for a pass confirmed at once or a decision at a return
  through D, 0 at a level crossing); the pending table takes the crossing
  and the maximum up to the last step end;
* ``change_sums``: per confirmed event that adds to ``count`` and property
  (``log_properties`` and, in 3-D, ``z``), ``rint(x_dec / q) - rint(x_cross /
  q)`` summed in Python integers, validity matched across the properties (a
  NaN endpoint: invalid, whatever else; a change above ``change_<p>.max``,
  default twice the property's max, or an endpoint at or beyond 2**53:
  beyond), binned at the pass with the keys of ``change_sums.by``;
* ``hold: home``: the side decisions of the hold in time order (gap
  closures, the crossing phase, the step-end scan, the closures inside one
  step) against home, the side of the first start with a finite value, never
  reset; a decision on the other side is kept (``count``, ``home_change`` 1)
  and moves home, one on the home side is ``returned`` (``home_change`` 0);
* ``delta_<name>`` quantities of ``sums``: ``rint(x1 / q) - rint(x0 / q)`` of
  the start and end samples of each counted step from ALIVE to ALIVE;
* ``field_excursions``: the intervals on one side of each level built from
  the every-step view by the five rules of a step (see
  :func:`_oracle_field_excursions`), not from the ``field_events`` streams;
* ``statistics.derived`` (``sigma2_teos10``): a derived name is computed from
  the dumped samples of its potential temperature (kelvin or degrees
  Celsius, from ``variable_units``) and practical salinity, the dump holding
  forcing scalars only.

From the statistics package it imports :class:`StatsClock`, to read the clock
attributes of a store (``t_g0`` from its hex text), and the TEOS-10 kernel
``eos.sigma2_teos10`` for a derived sigma2 (its own oracle is ``gsw``);
every other rule is re-implemented here (``excursion_rows_with_positions``
reads ``analysis.excursions`` by design).  The release block of the records
gives each particle's release step and position (the first point of its
release step).
"""
from __future__ import annotations

from decimal import Decimal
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
EXPIRED = int(ParticleStatus.EXPIRED)

#: The observable transitions of the ``failures`` item, in the order of its axis.
TRANSITIONS = (("alive_to_beached", ALIVE, BEACHED), ("alive_to_outside", ALIVE, OUTSIDE),
               ("beached_to_alive", BEACHED, ALIVE))
#: The transitions of a run with ``time.max_age_days`` (``expiry``): two more, into status 5.
TRANSITIONS_EXPIRY = TRANSITIONS + (("alive_to_expired", ALIVE, EXPIRED),
                                    ("beached_to_expired", BEACHED, EXPIRED))
#: The ``end_state`` axis of ``snapshots`` and ``age_moments``; with ``expiry`` index 2 is expired.
END_STATES = ("beached", "outside")
END_STATES_EXPIRY = END_STATES + ("expired",)
#: The failure reason codes of the ``reason`` axis.
N_REASONS = 5
#: Columns of a logged crossings item and their dtypes, in order.
ROW_COLUMNS = (("particle", np.int64), ("line", np.int32), ("segment", np.int32),
               ("piece", np.int32), ("g", np.int64), ("frac", np.float64),
               ("ordinal", np.int32), ("direction", np.int8), ("lon", np.float64),
               ("lat", np.float64), ("z", np.float64))
#: Columns of a logged horizon_crossings item and their dtypes, in order.
HORIZON_ROW_COLUMNS = (("particle", np.int64), ("g", np.int64), ("frac", np.float64),
                       ("ordinal", np.int32), ("direction", np.int8), ("lon", np.float64),
                       ("lat", np.float64), ("z", np.float64))
#: Columns of the per-particle crossing summary, their dtypes and the value of a missing entry.
TABLE_COLUMNS = (("count", np.int64, 0), ("net", np.int64, 0), ("first_g", np.int64, 0),
                 ("first_frac", np.float64, np.nan), ("first_direction", np.int8, 0),
                 ("first_segment", np.int32, 0), ("last_g", np.int64, 0),
                 ("last_frac", np.float64, np.nan), ("last_direction", np.int8, 0),
                 ("last_segment", np.int32, 0))
#: Columns of the field_events row streams and pending table.
HOLD_ROW_COLUMNS = (("particle", np.int64), ("field", np.int16), ("level", np.int16),
                    ("hold", np.int8), ("g", np.int64), ("frac", np.float64),
                    ("ordinal", np.int32), ("direction", np.int8), ("kind", np.int8),
                    ("at_g", np.int64), ("at_frac", np.float64), ("lon", np.float64),
                    ("lat", np.float64), ("z", np.float64))
VALUE_ROW_COLUMNS = (("particle", np.int64), ("field", np.int16), ("value", np.int16),
                     ("g", np.int64), ("frac", np.float64), ("ordinal", np.int32),
                     ("direction", np.int8), ("lon", np.float64), ("lat", np.float64),
                     ("z", np.float64))
STATUS_ROW_COLUMNS = (("particle", np.int64), ("field", np.int16), ("g", np.int64),
                      ("frac", np.float64), ("ordinal", np.int32), ("kind", np.int8),
                      ("reason", np.int8), ("value", np.float64), ("lon", np.float64),
                      ("lat", np.float64), ("z", np.float64))
PENDING_COLUMNS = (("particle", np.int64), ("field", np.int16), ("level", np.int16),
                   ("hold", np.int8), ("direction", np.int8), ("g", np.int64),
                   ("frac", np.float64), ("ordinal", np.int32), ("lon", np.float64),
                   ("lat", np.float64), ("z", np.float64))

#: Columns a hold row gains with ``log_instants`` (then ``x_prop_<p>``, ``at_prop_<p>``).
INSTANT_ROW_COLUMNS = (("x_g", np.int64), ("x_frac", np.float64), ("x_lon", np.float64),
                       ("x_lat", np.float64), ("x_z", np.float64), ("at_lon", np.float64),
                       ("at_lat", np.float64), ("at_z", np.float64), ("max_offset", np.float64))
#: Columns the pending table gains with ``log_instants`` (then ``x_prop_<p>``).
INSTANT_PENDING_COLUMNS = (("x_g", np.int64), ("x_frac", np.float64), ("x_lon", np.float64),
                           ("x_lat", np.float64), ("x_z", np.float64),
                           ("max_offset", np.float64))

STATUS_RELEASE = 0
STATUS_GAP = 1
STATUS_AFTER_GAP = 2
STATUS_RESUSPENDED = 3
STATUS_BEACHED = 4
STATUS_OUTSIDE = 5
STATUS_EXPIRED = 6

CAUSE_GAP = 0
CAUSE_BEACHED = 1
CAUSE_OUTSIDE = 2
UNRESOLVED_CAUSES = ("gap", "beached", "outside")
CAUSE_EXPIRED = 3
UNRESOLVED_CAUSES_EXPIRY = UNRESOLVED_CAUSES + ("expired",)

HOLD_KIND_CONFIRMED = 0
HOLD_KIND_GAP = 1
HOLD_KIND_BEACHED = 2
HOLD_KIND_OUTSIDE = 3
HOLD_KIND_EXPIRED = 4

PURPOSE_STREAM = 0x6B656C705F737472
PURPOSE_CLASS = 0x6B656C705F636C73
_MASK64 = (1 << 64) - 1
_BUDGET_STATUSES = ("not_released", "alive", "beached", "outside")
_BUDGET_STATUS_INDEX = {
    NOT_RELEASED: 0,
    ALIVE: 1,
    BEACHED: 2,
    OUTSIDE: 3,
}
#: The ``budget`` status axis of a run with ``time.max_age_days`` (``expiry``).
_BUDGET_STATUSES_EXPIRY = _BUDGET_STATUSES + ("expired",)
_BUDGET_STATUS_INDEX_EXPIRY = {**_BUDGET_STATUS_INDEX, int(ParticleStatus.EXPIRED): 4}
REFERENCE_INVALID = -(1 << 31)
_DEFAULT_QUANTITIES = {
    "u": (1e-3, 6.0),
    "v": (1e-3, 6.0),
    "w": (2e-6, 1e-2),
    "z": (2.0, 12000.0),
}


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
        release position, NOT_RELEASED.  An EXPIRED particle (status 5)
        whose record position is NaN (every record after its first one at
        status 5) is at the last finite position, as its live state: it
        does not move.
    """
    lon_r = np.asarray(traj["lon"], dtype=np.float64).T
    lat_r = np.asarray(traj["lat"], dtype=np.float64).T
    z_r = np.asarray(traj["z"], dtype=np.float64).T
    st_r = np.asarray(traj["status"], dtype=np.int32).T
    n_steps, n_part = lon_r.shape
    # an EXPIRED particle keeps its position: its records after the first one
    # at status 5 are NaN, the live state holds the last finite position
    hidden = (st_r == EXPIRED) & np.isnan(lon_r)
    if hidden.any():
        lon_r, lat_r, z_r = lon_r.copy(), lat_r.copy(), z_r.copy()
        for g, p in zip(*np.nonzero(hidden)):
            if g == 0:
                raise AssertionError("steps_from_records: an expired particle without a "
                                     "finite record")
            lon_r[g, p], lat_r[g, p], z_r[g, p] = lon_r[g - 1, p], lat_r[g - 1, p], z_r[g - 1, p]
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
        self.lon_c = 0.5 * (self.lon_edges[:-1] + self.lon_edges[1:])
        self.lat_c = 0.5 * (self.lat_edges[:-1] + self.lat_edges[1:])
        self.full_turn = abs((float(self.lon_edges[-1]) - float(self.lon_edges[0])) - 360.0) <= 1e-9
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


# ---------------------------------------------------------------------------
# Endpoint samples, fixed-point quantities, fields, references, hashing
# ---------------------------------------------------------------------------

class _SampleIndex:
    """Lookup of endpoint samples from a ``sample_dump`` list; ``z`` and
    ``age`` come from the step view directly."""

    def __init__(self, samples: Optional[Sequence[dict]], steps: dict,
                 r_all: np.ndarray) -> None:
        self.steps = steps
        self.r_all = r_all
        self._data: Dict[Tuple[int, str, str, int], float] = {}
        if samples is not None:
            for rec in samples:
                g = int(rec["g"])
                where = str(rec["where"])
                q = str(rec["quantity"])
                idx = np.asarray(rec["index"], dtype=np.int64)
                vals = np.asarray(rec["value"], dtype=np.float64)
                for p, v in zip(idx.tolist(), vals.tolist()):
                    key = (g, where, q, int(p))
                    fv = float(v)
                    if key in self._data:
                        prev = self._data[key]
                        if not ((math.isnan(prev) and math.isnan(fv)) or prev == fv):
                            raise AssertionError(f"oracle: conflicting dump values at {key}: {prev!r} vs {fv!r}")
                    else:
                        self._data[key] = fv

    #: Derived scalars ``{name: (theta, salinity, theta_offset)}``: computed
    #: from the dumped samples of their inputs (the dump holds forcing scalars only).
    derived: Dict[str, Tuple[str, str, float]] = {}

    def has(self, quantity: str, where: str, g: int, p: int) -> bool:
        if quantity in ("z", "age"):
            return True
        if quantity in self.derived:
            th, sal, _off = self.derived[quantity]
            return self.has(th, where, g, p) and self.has(sal, where, g, p)
        return (int(g), str(where), str(quantity), int(p)) in self._data

    def get(self, quantity: str, where: str, g: int, p: int) -> float:
        if quantity in self.derived:
            th, sal, off = self.derived[quantity]
            return _sigma2_of(self.get(th, where, g, p), self.get(sal, where, g, p), off)
        if quantity == "z":
            return float(self.steps["z0" if where == "start" else "z1"][g, p])
        if quantity == "age":
            return float(int(g) - int(self.r_all[p])) if where == "start" else float(int(g) + 1 - int(self.r_all[p]))
        key = (int(g), str(where), str(quantity), int(p))
        if key not in self._data:
            raise KeyError(f"oracle: missing sample {key} in sample_dump")
        return self._data[key]


#: ``units`` spellings of potential temperature read as kelvin and as degrees Celsius.
THETA_KELVIN_UNITS = ("K", "kelvin", "Kelvin")
THETA_CELSIUS_UNITS = ("degC", "deg_C", "degree_C", "degrees_C", "degree_Celsius", "degrees_Celsius",
                       "celsius", "Celsius", "C", "grad C", "°C")


def _sigma2_of(theta: float, salinity: float, offset: float) -> float:
    """TEOS-10 sigma2 of one potential temperature (minus ``offset``) and practical
    salinity, through the package's kernel (its own oracle is ``gsw``)."""
    from kelp.statistics.eos import sigma2_teos10
    pt = np.array([float(theta) - float(offset)], dtype=np.float64)
    sp = np.array([float(salinity)], dtype=np.float64)
    return float(sigma2_teos10(pt, sp)[0])


def derived_inputs(section: dict, variable_units: Optional[Dict[str, str]]
                   ) -> Dict[str, Tuple[str, str, float]]:
    """``{name: (theta, salinity, theta_offset)}`` of ``statistics.derived``; the
    offset is 273.15 for a theta in kelvin and 0.0 in degrees Celsius."""
    out: Dict[str, Tuple[str, str, float]] = {}
    for name, spec in (section.get("derived") or {}).items():
        if spec.get("formula") != "sigma2_teos10":
            raise NotImplementedError(f"oracle: derived formula {spec.get('formula')!r}")
        unit = (variable_units or {}).get(spec["theta"])
        if unit in THETA_KELVIN_UNITS:
            off = 273.15
        elif unit in THETA_CELSIUS_UNITS:
            off = 0.0
        else:
            raise ValueError(f"oracle: theta {spec['theta']!r} with units {unit!r}")
        out[str(name)] = (str(spec["theta"]), str(spec["salinity"]), off)
    return out


def _lazy_property(sample_idx: "_SampleIndex", quantity: str, g: int, p: int,
                   frac: float) -> float:
    """``_event_property`` of step ``g`` at ``frac``, reading only the end the
    instant needs (the start sample at frac 0, the end sample at frac 1)."""
    x0 = sample_idx.get(quantity, "start", g, p) if frac != 1.0 else math.nan
    x1 = sample_idx.get(quantity, "end", g, p) if frac != 0.0 else math.nan
    return _event_property(x0, x1, frac)


def _event_property(x0: float, x1: float, frac: float) -> float:
    """Linearly interpolate a property at ``frac``, returning the exact end at
    0.0 and 1.0."""
    if frac == 0.0:
        return float(x0)
    if frac == 1.0:
        return float(x1)
    return float(x0) + float(frac) * (float(x1) - float(x0))


class _Quantity:
    """Fixed-point quantization rule (half-to-even rounding and bound check)."""

    def __init__(self, name: str, quantum: float, max_val: float) -> None:
        self.name = str(name)
        self.quantum = float(quantum)
        self.max = float(max_val)
        self.i_max = int(np.rint(self.max / self.quantum))

    def rounded(self, x: float) -> float:
        if not math.isfinite(x):
            return math.nan
        return float(np.rint(float(x) / self.quantum))

    def integer_sample(self, x: float) -> Tuple[int, bool, bool]:
        if not math.isfinite(x):
            return 0, False, False
        r = float(np.rint(float(x) / self.quantum))
        beyond = not (abs(r) <= self.i_max)
        return (0 if beyond else int(r)), True, beyond


def _resolve_quantities(section: dict, scope_steps: int) -> Dict[str, _Quantity]:
    """Fixed-point rules for built-in and configured quantities."""
    cfg_q = section.get("quantities", {}) or {}
    out: Dict[str, _Quantity] = {}
    for name, (dq, dm) in _DEFAULT_QUANTITIES.items():
        ov = cfg_q.get(name, {}) or {}
        q = float(ov["quantum"]) if ov.get("quantum") is not None else dq
        m = float(ov["max"]) if ov.get("max") is not None else dm
        out[name] = _Quantity(name, q, m)
    ov_age = cfg_q.get("age", {}) or {}
    out["age"] = _Quantity(
        "age",
        float(ov_age["quantum"]) if ov_age.get("quantum") is not None else 1.0,
        float(ov_age["max"]) if ov_age.get("max") is not None else float(scope_steps),
    )
    for eddy, comp in (("u_eddy", "u"), ("v_eddy", "v")):
        ov = cfg_q.get(eddy, {}) or {}
        base = out[comp]
        m = float(ov["max"]) if ov.get("max") is not None else 2.0 * base.max
        out[eddy] = _Quantity(eddy, base.quantum, m)
    for name, ov in cfg_q.items():
        if name not in out:
            if name == "separation":
                continue
            if bound_parent(name) is not None and (ov or {}).get("quantum") is None:
                continue                      # a bound of change_<p> / delta_<name>
            out[name] = _Quantity(name, float(ov["quantum"]), float(ov["max"]))
    ov_sep = cfg_q.get("separation", {}) or {}
    out["separation"] = _Quantity(
        "separation",
        float(ov_sep["quantum"]) if ov_sep.get("quantum") is not None else 100.0,
        float(ov_sep["max"]) if ov_sep.get("max") is not None else 2.1e7,
    )
    return out


def bound_parent(name: str) -> Optional[str]:
    """The quantity whose quantum ``change_<p>`` / ``delta_<name>`` follow, else None."""
    for prefix in ("change_", "delta_"):
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):]
    return None


def bound_quantity(quantities: Dict[str, _Quantity], section: dict, name: str) -> _Quantity:
    """``change_<p>`` / ``delta_<name>``: the quantum of the parent, ``max`` from
    ``statistics.quantities.<name>.max``, by default twice the parent's max."""
    parent = quantities[bound_parent(name)]
    ov = (section.get("quantities") or {}).get(name) or {}
    m = float(ov["max"]) if ov.get("max") is not None else 2.0 * parent.max
    return _Quantity(name, parent.quantum, m)


#: Integer values from 2**53 on are not exact in float64: such an endpoint is beyond.
_EXACT_LIMIT = float(2 ** 53)


def change_integer(x0: float, x1: float, q: _Quantity) -> Tuple[int, bool, bool]:
    """``(dI, finite, beyond)`` of a change from ``x0`` to ``x1`` against the bound
    ``q``: ``dI = rint(x1 / quantum) - rint(x0 / quantum)`` from the two rounded
    endpoints; beyond when ``|dI| > i_max`` or an endpoint rounds to 2**53 or more."""
    if not (math.isfinite(x0) and math.isfinite(x1)):
        return 0, False, False
    r0 = float(np.rint(float(x0) / q.quantum))
    r1 = float(np.rint(float(x1) / q.quantum))
    if abs(r0) >= _EXACT_LIMIT or abs(r1) >= _EXACT_LIMIT:
        return 0, True, True
    d = r1 - r0
    if not (abs(d) <= q.i_max):
        return 0, True, True
    return int(d), True, False


class _Field:
    """Static lon-lat (bilinear) or HEALPix (nearest-pixel) field read with xarray."""

    def __init__(self, spec: dict, grid) -> None:
        import xarray as xr
        self.grid = grid
        with xr.open_dataset(spec["file"], mask_and_scale=True) as ds:
            arr = np.asarray(ds[spec["var"]].values)
        if isinstance(grid, _HealpixGrid):
            if arr.ndim == 1:
                arr = arr[None, :]
            self.data = arr[:, grid.pixel]
            self.n_entries = int(arr.shape[0])
        else:
            if arr.ndim == 2:
                arr = arr[None, :, :]
            self.data = arr
            self.n_entries = int(arr.shape[0])

    def at(self, entry: int, lon: float, lat: float) -> float:
        if not (math.isfinite(lon) and math.isfinite(lat)):
            return math.nan
        if isinstance(self.grid, _HealpixGrid):
            c = self.grid.cell_of(lon, lat)
            if c < 0:
                return math.nan
            return float(self.data[entry, c])
        lon_c = self.grid.lon_c
        lat_c = self.grid.lat_c
        nlon = lon_c.size
        nlat = lat_c.size
        k = math.floor((lon - lon_c[0]) / 360.0)
        ls = lon - 360.0 * k
        if ls < lon_c[0]:
            ls += 360.0
        if lat < lat_c[0] or lat > lat_c[-1]:
            return math.nan
        j = min(int(np.searchsorted(lat_c, lat, side="right")) - 1, nlat - 2)
        ty = (lat - lat_c[j]) / (lat_c[j + 1] - lat_c[j])
        if ls > lon_c[-1]:
            if not self.grid.full_turn:
                return math.nan
            i = nlon - 1
            i1 = 0
            tx = (ls - lon_c[-1]) / ((lon_c[0] + 360.0) - lon_c[-1])
        else:
            i = min(int(np.searchsorted(lon_c, ls, side="right")) - 1, nlon - 2)
            i1 = i + 1
            tx = (ls - lon_c[i]) / (lon_c[i1] - lon_c[i])
        d = self.data[entry]
        f00 = float(d[j, i])
        f10 = float(d[j, i1])
        f01 = float(d[j + 1, i])
        f11 = float(d[j + 1, i1])
        if math.isnan(f00) or math.isnan(f10) or math.isnan(f01) or math.isnan(f11):
            return math.nan
        return (1.0 - ty) * ((1.0 - tx) * f00 + tx * f10) + ty * ((1.0 - tx) * f01 + tx * f11)


class _Reference:
    """Mean-velocity reference quantized to int32 with ``REFERENCE_INVALID``."""

    def __init__(self, spec: dict, grid, dbins: Optional[_DepthBins],
                 q_u: _Quantity, q_v: _Quantity) -> None:
        import xarray as xr
        self.grid = grid
        self.dbins = dbins
        with xr.open_dataset(spec["file"], mask_and_scale=True) as ds:
            u_raw = np.asarray(ds[spec["u"]].values, dtype=np.float64)
            v_raw = np.asarray(ds[spec["v"]].values, dtype=np.float64)
        if dbins is None:
            u2 = u_raw.reshape(1, -1)
            v2 = v_raw.reshape(1, -1)
        else:
            u2 = u_raw.reshape(u_raw.shape[0], -1)
            v2 = v_raw.reshape(v_raw.shape[0], -1)
        if isinstance(grid, _HealpixGrid):
            u2 = u2[:, grid.pixel]
            v2 = v2[:, grid.pixel]
        self.iu = np.where(np.isfinite(u2), np.rint(u2 / q_u.quantum), REFERENCE_INVALID).astype(np.int32)
        self.iv = np.where(np.isfinite(v2), np.rint(v2 / q_v.quantum), REFERENCE_INVALID).astype(np.int32)

    def at(self, lon: float, lat: float, z: float) -> Tuple[int, int, bool]:
        c = self.grid.cell_of(lon, lat)
        layer = 0 if self.dbins is None else self.dbins.index(z)
        if c < 0 or layer < 0:
            return 0, 0, False
        ru = int(self.iu[layer, c])
        rv = int(self.iv[layer, c])
        if ru == REFERENCE_INVALID or rv == REFERENCE_INVALID:
            return 0, 0, False
        return ru, rv, True


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _hash_selected(seed: Optional[int], job: int, gid: int, p: float) -> bool:
    if p >= 1.0:
        return True
    s = 0 if seed is None else int(seed)
    h = _splitmix64(_splitmix64(s) ^ _splitmix64(int(job) + 1) ^ PURPOSE_STREAM ^ (int(gid) & _MASK64))
    thresh = int(Fraction(float(p)) * (1 << 64))
    return h < thresh


def _hash_class(seed: int, job: int, gid: int, count: int) -> int:
    """Particle hash class ``h mod count`` computed in Python integers."""
    h = _splitmix64(_splitmix64(int(seed)) ^ _splitmix64(int(job) + 1) ^ PURPOSE_CLASS ^ (int(gid) & _MASK64))
    return int(h % int(count))


def _elapsed(g_p: int, f_p: float, g: int, f: float) -> float:
    """Elapsed steps between pass ``(g_p, f_p)`` and instant ``(g, f)``."""
    return float(int(g) - int(g_p)) + (float(f) - float(f_p))


def _scan_confirm_step(g_p: int, f_p: float, t_steps: float) -> int:
    """Earliest step ``g >= g_p`` whose end ``(g + 1, 0.0)`` satisfies
    ``_elapsed(g_p, f_p, g + 1, 0.0) >= t_steps``."""
    g = int(g_p) + max(0, math.ceil(t_steps + float(f_p)) - 1)
    while g > g_p and _elapsed(g_p, f_p, g, 0.0) >= t_steps:
        g -= 1
    while _elapsed(g_p, f_p, g + 1, 0.0) < t_steps:
        g += 1
    return g


class _LevelSets:
    """Sorted distinct level-set values and their ``(level, sign, offset)`` pairs."""

    def __init__(self, levels: Sequence[float], offsets: Sequence[float],
                 store_values: Optional[np.ndarray] = None) -> None:
        self.levels = [float(lv) for lv in levels]
        pos_offsets = sorted({float(d) for d in offsets if float(d) > 0.0})
        raw_pairs: Dict[float, List[Tuple[int, int, float]]] = {}
        for k, lv in enumerate(self.levels):
            dl = Decimal(repr(lv))
            raw_pairs.setdefault(float(lv), []).append((k, 0, 0.0))
            for d in pos_offsets:
                dd = Decimal(repr(d))
                lo = float(dl - dd)
                hi = float(dl + dd)
                raw_pairs.setdefault(lo, []).append((k, -1, d))
                raw_pairs.setdefault(hi, []).append((k, +1, d))
        vals = np.array(sorted(raw_pairs), dtype=np.float64)
        if store_values is not None:
            sv = np.asarray(store_values, dtype=np.float64)
            if not np.array_equal(vals, sv):
                raise AssertionError(
                    f"oracle: level-set values differ from store coordinate: {vals!r} vs {sv!r}"
                )
            vals = sv
        self.values = vals
        val_idx = {float(v): j for j, v in enumerate(vals.tolist())}
        self.level_value = np.array([val_idx[lv] for lv in self.levels], dtype=np.int16)
        pv, pl, ps, po = [], [], [], []
        self.by_value: List[List[Tuple[int, int, float]]] = []
        for j, v in enumerate(vals.tolist()):
            pairs = sorted(raw_pairs[v], key=lambda t: t[0])
            self.by_value.append(pairs)
            for k, sign, off in pairs:
                pv.append(j)
                pl.append(k)
                ps.append(sign)
                po.append(off)
        self.pair_value = np.array(pv, dtype=np.int16)
        self.pair_level = np.array(pl, dtype=np.int16)
        self.pair_sign = np.array(ps, dtype=np.int8)
        self.pair_offset = np.array(po, dtype=np.float64)


def _band_of(values: np.ndarray, f_val: float) -> int:
    if not math.isfinite(f_val):
        return -1
    return int(np.searchsorted(values, f_val, side="right"))


def _sample_phase(clock: _Clock, every_steps: int, origin: Optional[float]) -> int:
    n = int(every_steps)
    if n == 1:
        return 0
    orig = 0.0 if origin is None else float(origin)
    k = round((clock.t_g0 - orig) / clock.dt)
    if clock.t_g0 - orig != k * clock.dt:
        raise ValueError(f"oracle: every_steps {n} off step grid")
    return k % n


def _step_sampled(g: int, every_steps: int, phase: int, direction: int) -> bool:
    if every_steps == 1:
        return True
    return (phase + direction * (int(g) + 1)) % every_steps == 0


def _decide_candidate(pass_ev: dict, stop_kind: str, stop_g: int, stop_f: float,
                      t_steps: float, g_last: int) -> Tuple[str, Optional[int], Optional[float]]:
    """Interval-by-interval outcome of one candidate pass against its stopping
    event (crossing, gap, beached, outside or end of run)."""
    g_p = pass_ev["g"]
    f_p = pass_ev["frac"]
    if t_steps == 0.0:
        return "confirmed", g_p, f_p
    g_scan = _scan_confirm_step(g_p, f_p, t_steps)
    if stop_kind == "crossing":
        if g_scan < stop_g:
            return "confirmed", g_scan, 1.0
        if _elapsed(g_p, f_p, stop_g, stop_f) >= t_steps:
            return "confirmed", stop_g, stop_f
        return "failed", None, None
    if stop_kind == "gap":
        if g_scan < stop_g:
            return "confirmed", g_scan, 1.0
        return "unresolved_gap", stop_g, 0.0
    if stop_kind in ("beached", "outside", "expired"):
        if g_scan <= stop_g:
            return "confirmed", g_scan, 1.0
        return f"unresolved_{stop_kind}", stop_g, 1.0
    # stop_kind == "eof"
    if g_scan <= g_last:
        return "confirmed", g_scan, 1.0
    return "pending", None, None


def _eval_interval_for_hold(interval: dict, hold: dict, t_steps: float,
                            g_last: int) -> Tuple[List[dict], List[dict]]:
    """Evaluate one level interval for one hold rule.

    Returns ``(from_start_events, candidate_decisions)`` where each candidate
    decision carries the pass dict plus ``outcome``, ``at_g`` and ``at_frac``.
    """
    d_off = hold["offset"]
    h_kind = hold["hold"]
    cand_mode = hold["candidate"]
    evs = interval["events"]
    end_kind = interval["end_kind"]
    end_g = interval["end_g"]
    end_f = interval["end_f"]

    if interval["from_start"]:
        if d_off == 0.0:
            return [], []
        for ev in evs:
            if ev["kind"] == "pass" and ev["offset"] == d_off:
                return [ev], []
        return [], []

    # Interval started by a level crossing.
    if d_off == 0.0:
        pass_ev = interval["start_cross"]
        outcome, at_g, at_f = _decide_candidate(pass_ev, end_kind, end_g, end_f, t_steps, g_last)
        return [], [dict(pass_ev, outcome=outcome, at_g=at_g, at_frac=at_f)]

    decisions: List[dict] = []
    pos = 0
    n_evs = len(evs)
    while pos < n_evs:
        # Find the next pass of offset d_off.
        idx_pass = None
        for i in range(pos, n_evs):
            if evs[i]["kind"] == "pass" and evs[i]["offset"] == d_off:
                idx_pass = i
                break
        if idx_pass is None:
            break
        pass_ev = evs[idx_pass]
        # Find stopping event: first return of d_off for hold="offset", else interval end.
        idx_ret = None
        if h_kind == "offset":
            for i in range(idx_pass + 1, n_evs):
                if evs[i]["kind"] == "return" and evs[i]["offset"] == d_off:
                    idx_ret = i
                    break
        if idx_ret is not None:
            stop_kind, stop_g, stop_f = "crossing", evs[idx_ret]["g"], evs[idx_ret]["frac"]
        else:
            stop_kind, stop_g, stop_f = end_kind, end_g, end_f
        outcome, at_g, at_f = _decide_candidate(pass_ev, stop_kind, stop_g, stop_f, t_steps, g_last)
        decisions.append(dict(pass_ev, outcome=outcome, at_g=at_g, at_frac=at_f))
        if outcome == "failed" and cand_mode == "any" and idx_ret is not None:
            pos = idx_ret + 1
            continue
        break
    return [], decisions


#: Order of the decision phases inside one step (chronological for one hold).
_PHASE_RANK = {"release": 0, "gap": 1, "crossing": 2, "scan": 3, "closure": 4, "start": 5}


def _decision_detail(dec: dict, interval: dict, hold: dict,
                     t_steps: float) -> Tuple[Optional[str], Optional[float]]:
    """The phase of a decision (``gap``, ``crossing``, ``scan``, ``closure``;
    None for a failed or pending candidate) and the offset at the decision
    instant that enters ``max_offset`` besides the step ends: D for a pass
    confirmed at once (``days: 0``) or a decision at a return through D, 0 at
    a level crossing, None at a step end or a start-of-step closure."""
    outc = dec["outcome"]
    d_off = float(hold["offset"])
    if outc in ("failed", "pending"):
        return None, None
    if outc.startswith("unresolved_"):
        return ("gap" if outc == "unresolved_gap" else "closure"), None
    if t_steps == 0.0:
        return "crossing", d_off
    stop_kind, stop_g, at_return = interval["end_kind"], interval["end_g"], False
    if hold["hold"] == "offset" and d_off > 0.0:
        evs = interval["events"]
        i_pass = next(i for i, ev in enumerate(evs)
                      if ev["kind"] == "pass" and ev["offset"] == d_off
                      and ev["g"] == dec["g"] and ev["travel"] == dec["travel"])
        for ev in evs[i_pass + 1:]:
            if ev["kind"] == "return" and ev["offset"] == d_off:
                stop_kind, stop_g, at_return = "crossing", ev["g"], True
                break
    g_scan = _scan_confirm_step(dec["g"], dec["frac"], t_steps)
    if stop_kind == "crossing" and not g_scan < stop_g:
        return "crossing", (d_off if at_return else 0.0)
    return "scan", None


def _max_offset(f1_steps: Dict[int, float], level: float, x_g: int, x_frac: float,
                t_g: int, t_frac: float, td: Optional[float]) -> float:
    """The largest ``|F - level|`` on the path from the level crossing ``(x_g,
    x_frac)`` to the instant ``(t_g, t_frac)``: 0, ``|F1 - level|`` of every
    crossing-eligible step with a finite F1 whose end lies strictly after the
    crossing and at or before the instant, and ``td`` (the value at the
    instant when it is not a step end)."""
    m = 0.0
    g_lo = int(x_g) if x_frac < 1.0 else int(x_g) + 1
    g_hi = int(t_g) if t_frac == 1.0 else int(t_g) - 1
    for g in range(g_lo, g_hi + 1):
        f1 = f1_steps.get(g)
        if f1 is not None:
            m = max(m, abs(f1 - level))
    if td is not None:
        m = max(m, float(td))
    return m


def _home_filter(timeline: List[dict], decisions: List[dict], level: float) -> None:
    """Mark each confirmed decision of one home hold of one (particle, entry,
    level) ``home_kept``: kept when the side of its interval differs from the
    side the particle calls home, which a kept decision then sets.  Home is
    the side of the first start with a finite value (release, after_gap,
    resuspended) and is never reset; decisions apply in time order, phases of
    one step in the order gap closure, crossing phase, step-end scan,
    closures."""
    items: List[Tuple[Tuple[int, int, float], int, Any]] = []
    for ev in timeline:
        if ev["kind"] == "start":
            rank = _PHASE_RANK["release" if ev["frac"] == 0.0 else "start"]
            items.append(((int(ev["g"]), rank, float(ev["frac"])), 0, ev))
    for j, dec in enumerate(decisions):
        if dec["outcome"] == "confirmed":
            items.append(((int(dec["at_g"]), _PHASE_RANK[dec["phase"]],
                           float(dec["at_frac"])), 1 + j, dec))
    items.sort(key=lambda t: (t[0], t[1]))
    home = -1
    for _key, kind, obj in items:
        if kind == 0:
            if home < 0:
                home = 1 if obj["value"] >= level else 0
            continue
        side = 1 if obj["rising"] else 0
        obj["home_kept"] = side != home
        if obj["home_kept"]:
            home = side


def oracle(section: dict, steps: dict, *, clock_attrs: dict, planned_steps: int,
           particle_offset: int, three_d: bool, reason: Optional[np.ndarray],
           particle_weights: Optional[np.ndarray] = None,
           samples: Optional[Sequence[dict]] = None,
           store_values: Optional[Dict[str, np.ndarray]] = None,
           pair_ids: Optional[np.ndarray] = None,
           n_pulses: int = 1, expiry: bool = False,
           variable_units: Optional[Dict[str, str]] = None) -> dict:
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
        quantum)`` itself (:func:`integer_weights`).
    samples : sequence of dict, optional
        The sampler's dump (``sample_dump``) when any item samples forcing
        quantities (``sums``, ``log_properties``).
    store_values : dict of str to numpy.ndarray, optional
        Optional ``{item_name: value_coord}`` read from the store for
        ``field_events`` items.
    pair_ids : numpy.ndarray, optional
        Per-particle cluster ids (tiled across pulses) for ``pair_separation``
        items.
    n_pulses : int, default 1
        Number of release pulses when resolving clusters from ``pair_ids``.
    expiry : bool, default False
        The run sets ``time.max_age_days``: every item carries the expired
        status (status 5) as an end state of its own (the ``budget`` status
        axis has the fifth entry ``expired``, ``failures`` the transitions
        into it, ``snapshots`` / ``age_moments`` the ``end_state`` and
        ``regions`` / ``field_events`` / ``pair_separation`` the cause
        ``expired``).
    variable_units : dict of str to str, optional
        The ``units`` attribute of each name of ``statistics.variables``; a
        section with ``derived`` needs the one of each theta (kelvin or degrees
        Celsius), and each derived name is computed from the dumped samples
        of its inputs.

    Returns
    -------
    dict
        ``{"dense": {item: {name: (data, dims)}}, "coords": {item: {name:
        values}}, "rows": {stream_id: {column: array}}, "tables": {"_set" or
        item: {name: array}}}``.
    """
    clock = _Clock(clock_attrs)
    n_steps, n_part = steps["status1"].shape
    grids = {n: _grid(s) for n, s in section.get("grids", {}).items()}
    labels = {n: _Labels(s, grids) for n, s in section.get("labels", {}).items()}
    depth_bins = {n: _DepthBins(e) for n, e in section.get("depth_bins", {}).items()}
    age_bins = {n: _AgeBins(s) for n, s in section.get("age_bins", {}).items()}
    windows = {n: _Windows(s, clock) for n, s in section.get("windows", {}).items()}
    quantities = _resolve_quantities(section, planned_steps)
    fields = {n: _Field(s, grids[s["grid"]]) for n, s in section.get("fields", {}).items()}
    references = {
        n: _Reference(
            s, grids[s["grid"]],
            depth_bins[s["depth_bins"]] if s.get("depth_bins") else None,
            quantities["u"], quantities["v"],
        )
        for n, s in section.get("references", {}).items()
    }
    beyond_max = str(section.get("beyond_max", "refuse"))
    job_id = int(section.get("job", 0))
    cohort, cohort_table = _cohorts(section.get("cohorts"), steps, clock, labels)
    group_idx, group_values = _load_oracle_groups(
        section.get("groups"), job_id=job_id,
        particle_offset=particle_offset, n_part=n_part,
    )
    cls_spec = section.get("classes")
    if cls_spec is not None:
        n_classes = int(cls_spec["count"])
        cls_seed = int(cls_spec["seed"])
        hash_class = np.array(
            [_hash_class(cls_seed, job_id, particle_offset + p, n_classes) for p in range(n_part)],
            dtype=np.uint8,
        )
    else:
        n_classes = 0
        hash_class = None
    r_all = np.maximum(steps["release_step"], 0)
    sample_idx = _SampleIndex(samples, steps, r_all)
    sample_idx.derived = derived_inputs(section, variable_units)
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
    if bool(section.get("end_record", False)):
        set_table.update(_oracle_end_record(steps, reason, expiry=expiry))
    if any(it.get("type") == "snapshots" and bool(it.get("per_particle", False))
           for it in section["items"]):
        set_table["release_lon"] = np.asarray(steps["release_lon"], dtype=np.float64).copy()
        set_table["release_lat"] = np.asarray(steps["release_lat"], dtype=np.float64).copy()
        set_table["release_z"] = np.asarray(steps["release_z"], dtype=np.float64).copy()
        set_table["release_n"] = np.asarray(steps["release_step"], dtype=np.int64).copy()
    tables["_set"] = set_table

    def pos(which: str, g: int, p: int) -> Tuple[float, float, float]:
        return (float(steps["lon" + which][g, p]), float(steps["lat" + which][g, p]),
                float(steps["z" + which][g, p]))

    for it in section["items"]:
        name, typ = it["name"], it["type"]
        by = list(it.get("by") or ())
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
        if typ in ("counts", "sums", "budget"):
            ev_steps = int(it.get("every_steps", 1))
            if ev_steps > 1:
                ev_orig = it.get("every_steps_origin")
                if ev_orig is not None and not isinstance(ev_orig, (int, float)):
                    raise NotImplementedError("oracle: ISO every_steps_origin")
                phase = _sample_phase(clock, ev_steps, ev_orig)
                counted = [g for g in counted if _step_sampled(g, ev_steps, phase, clock.direction)]
            if typ in ("counts", "sums"):
                mfu = it.get("min_follow_up_days")
                if mfu is not None:
                    counted = [g for g in counted
                               if (planned_steps - (g + 1)) * clock.dt >= float(mfu) * 86400.0]
        win_list: List[Tuple[int, float, float]] = []
        if win is not None:
            if typ in ("counts", "failures", "snapshots", "sums", "budget"):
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
        if "group" in by:
            if group_values is None:
                raise ValueError(f"oracle: item {name!r} uses by 'group' without statistics.groups")
            item_coords["group"] = group_values.copy()
        if "class" in by:
            if hash_class is None:
                raise ValueError(f"oracle: item {name!r} uses by 'class' without statistics.classes")
            item_coords["class"] = np.arange(n_classes, dtype=np.int32)

        # ---- along_path ----------------------------------------------------
        if typ == "along_path":
            _oracle_along_path(
                it, steps=steps, clock=clock, three_d=three_d,
                labels=labels, fields=fields, r_all=r_all,
                sample_idx=sample_idx, tables=tables,
            )
            continue

        # ---- budget --------------------------------------------------------
        if typ == "budget":
            by_cohort = "cohort" in by
            sizes_b: List[Tuple[str, int]] = []
            for key in by:
                if key == "window":
                    sizes_b.append(("window", len(win_list)))
                elif key == "cohort":
                    sizes_b.append(("cohort", n_cohorts))
                elif key == "group":
                    sizes_b.append(("group", int(group_values.size)))
                elif key == "class":
                    sizes_b.append(("class", n_classes))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r} of a budget item")
            b_statuses = _BUDGET_STATUSES_EXPIRY if expiry else _BUDGET_STATUSES
            b_status_index = _BUDGET_STATUS_INDEX_EXPIRY if expiry else _BUDGET_STATUS_INDEX
            n_status_b = len(b_statuses)
            sizes_b.append(("status", n_status_b))
            c_dims_b = tuple(d for d, _ in sizes_b)
            c_shape_b = tuple(n for _, n in sizes_b)
            b_count = np.zeros(c_shape_b, dtype=np.int64)
            b_outside = np.zeros((), dtype=np.int64)
            b_no_cohort = (np.zeros((len(win_list), n_status_b), dtype=np.int64)
                           if by_cohort else None)
            b_count_w = np.zeros_like(b_count)
            b_outside_w = np.zeros_like(b_outside)
            b_no_cohort_w = np.zeros_like(b_no_cohort) if by_cohort else None
            counted_set_b = set(counted)
            for g in range(n_steps):
                if g not in counted_set_b:
                    continue
                w_idx = window_index(clock.step_end(g))
                if w_idx < 0:
                    b_outside[()] += n_part
                    if weighted:
                        b_outside_w[()] += int(np.sum(wq))
                    continue
                for p in range(n_part):
                    s1 = int(steps["status1"][g, p])
                    st_idx = b_status_index[s1]
                    qp = q_of(p)
                    if by_cohort and int(cohort[p]) < 0:
                        b_no_cohort[w_idx, st_idx] += 1
                        b_no_cohort_w[w_idx, st_idx] += qp
                        continue
                    keys_b: List[int] = []
                    for key in by:
                        if key == "window":
                            keys_b.append(w_idx)
                        elif key == "cohort":
                            keys_b.append(int(cohort[p]))
                        elif key == "group":
                            keys_b.append(int(group_idx[p]))
                        elif key == "class":
                            keys_b.append(int(hash_class[p]))
                    idx_b = tuple(keys_b) + (st_idx,)
                    b_count[idx_b] += 1
                    b_count_w[idx_b] += qp
            item_coords["status"] = np.array(list(b_statuses))
            out_b: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {
                "count": (b_count, c_dims_b),
                "outside": (b_outside, ()),
            }
            if by_cohort:
                out_b["no_cohort"] = (b_no_cohort, ("window", "status"))
            if weighted:
                out_b["weight"] = (b_count_w, c_dims_b)
                out_b["outside_weight"] = (b_outside_w, ())
                if by_cohort:
                    out_b["no_cohort_weight"] = (b_no_cohort_w, ("window", "status"))
            dense[name] = out_b
            coords[name] = item_coords
            continue

        # ---- pair_separation -----------------------------------------------
        if typ == "pair_separation":
            _oracle_pair_separation(
                it, steps=steps, clock=clock,
                cohort=cohort, n_cohorts=n_cohorts,
                group_idx=group_idx, group_values=group_values,
                r_all=r_all, quantities=quantities, beyond_max=beyond_max,
                particle_offset=particle_offset, pair_ids=pair_ids,
                n_pulses=n_pulses,
                dense=dense, coords=coords, rows=rows, tables=tables,
                item_coords=item_coords, expiry=expiry,
            )
            continue

        # ---- regions -------------------------------------------------------
        if typ == "regions":
            _oracle_regions(
                it, steps=steps, clock=clock, labels=labels, age_bins=age_bins,
                win_list=win_list, window_index=window_index, age_index=age_index,
                cohort=cohort, n_cohorts=n_cohorts,
                group_idx=group_idx, group_values=group_values,
                hash_class=hash_class, n_classes=n_classes,
                r_all=r_all, wq=wq,
                particle_offset=particle_offset, samples=samples,
                dense=dense, coords=coords, rows=rows, tables=tables,
                item_coords=item_coords, expiry=expiry,
            )
            continue

        # ---- age_moments ---------------------------------------------------
        if typ == "age_moments":
            _oracle_age_moments(
                it, section=section, steps=steps, clock=clock, grids=grids,
                depth_bins=depth_bins, age_bins=age_bins, cohort=cohort,
                n_cohorts=n_cohorts,
                group_idx=group_idx, group_values=group_values,
                hash_class=hash_class, n_classes=n_classes,
                r_all=r_all, wq=wq, samples=samples,
                dense=dense, coords=coords, item_coords=item_coords, expiry=expiry,
            )
            continue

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
            by_group = "group" in by
            by_class = "class" in by
            per_particle = bool(it.get("per_particle", False))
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
                elif key == "group":
                    sizes.append(("group", int(group_values.size)))
                elif key == "class":
                    sizes.append(("class", n_classes))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r} of a snapshots item")
            sizes.append(("snapshot_age", n_ages))
            lead = [("snapshot_age", n_ages)]
            if by_cohort:
                lead.append(("cohort", n_cohorts))
            if by_group:
                lead.append(("group", int(group_values.size)))
            if by_class:
                lead.append(("class", n_classes))
            o_sizes = lead + ([("layer", lab.n_layers)] if lab is not None else [])
            end_states = END_STATES_EXPIRY if expiry else END_STATES
            e_sizes = lead + [("end_state", len(end_states))]
            count = np.zeros(tuple(n for _, n in sizes), dtype=np.int64)
            outside = np.zeros(tuple(n for _, n in o_sizes), dtype=np.int64)
            ended = np.zeros(tuple(n for _, n in e_sizes), dtype=np.int64)
            no_cohort = np.zeros(n_ages, dtype=np.int64)
            # the twins: the same bins, the particle's integer weight in place of 1
            count_w, outside_w = np.zeros_like(count), np.zeros_like(outside)
            ended_w, no_cohort_w = np.zeros_like(ended), np.zeros_like(no_cohort)
            if per_particle:
                pos_lon = np.full((n_part, n_ages), np.nan, dtype=np.float64)
                pos_lat = np.full((n_part, n_ages), np.nan, dtype=np.float64)
                pos_z = np.full((n_part, n_ages), np.nan, dtype=np.float64) if three_d else None
                pos_state = np.zeros((n_part, n_ages), dtype=np.int8)
            alive_states = ((ALIVE,) if it.get("status", "alive") == "alive"
                            else (ALIVE, BEACHED))
            for p in range(n_part):
                r = int(r_all[p])
                q = q_of(p)
                for k, n in enumerate(n_k):
                    g = r + n - 1                     # the step whose end has age n * dt
                    if g > g_last:
                        continue                      # not reached within the run
                    s1 = int(steps["status1"][g, p])
                    lon1, lat1, z1 = pos("1", g, p)
                    if per_particle:
                        pos_lon[p, k] = lon1
                        pos_lat[p, k] = lat1
                        if pos_z is not None:
                            pos_z[p, k] = z1
                        if s1 == ALIVE:
                            pos_state[p, k] = 1
                        elif s1 == BEACHED:
                            pos_state[p, k] = 2
                        elif s1 == OUTSIDE:
                            pos_state[p, k] = 3
                        elif s1 == EXPIRED and expiry:
                            pos_state[p, k] = 4
                        else:
                            raise AssertionError(f"oracle: particle {p} has status {s1} at "
                                                 f"step {g}, after its release")
                    if by_cohort and int(cohort[p]) < 0:
                        no_cohort[k] += 1
                        no_cohort_w[k] += q
                        continue
                    cpart = (
                        ((int(cohort[p]),) if by_cohort else ())
                        + ((int(group_idx[p]),) if by_group else ())
                        + ((int(hash_class[p]),) if by_class else ())
                    )
                    if s1 not in alive_states:
                        if s1 == BEACHED:
                            ended[(k,) + cpart + (0,)] += 1
                            ended_w[(k,) + cpart + (0,)] += q
                        elif s1 == OUTSIDE:
                            ended[(k,) + cpart + (1,)] += 1
                            ended_w[(k,) + cpart + (1,)] += q
                        elif s1 == EXPIRED and expiry:
                            ended[(k,) + cpart + (2,)] += 1
                            ended_w[(k,) + cpart + (2,)] += q
                        else:
                            raise AssertionError(f"oracle: particle {p} has status {s1} at "
                                                 f"step {g}, after its release")
                        continue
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
                            elif key == "group":
                                keys.append(int(group_idx[p]))
                            elif key == "class":
                                keys.append(int(hash_class[p]))
                        if any(x < 0 for x in keys):
                            at = (k,) + cpart + ((layer,) if lab is not None else ())
                            outside[at] += 1
                            outside_w[at] += q
                        else:
                            count[tuple(keys) + (k,)] += 1
                            count_w[tuple(keys) + (k,)] += q
            item_coords["ages_days"] = np.array(ages_days, dtype=np.float64)
            item_coords["end_state"] = np.array(list(end_states))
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
            if per_particle:
                ptab: Dict[str, np.ndarray] = {
                    "lon": pos_lon,
                    "lat": pos_lat,
                    "state": pos_state,
                    "ages_days": np.array(ages_days, dtype=np.float64),
                }
                if pos_z is not None:
                    ptab["z"] = pos_z
                tables[name] = ptab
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
                elif key == "group":
                    sizes.append(("group", int(group_values.size)))
                elif key == "class":
                    sizes.append(("class", n_classes))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r}")
            transitions = TRANSITIONS_EXPIRY if expiry else TRANSITIONS
            if typ == "failures":
                sizes.append(("transition", len(transitions)))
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
                        tr = [k for k, (_n, a, b) in enumerate(transitions) if s0 == a and s1 == b]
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
                            elif key == "group":
                                keys.append(int(group_idx[p]))
                            elif key == "class":
                                keys.append(int(hash_class[p]))
                        acc.add(keys + extra, layer if lab is not None else None, q_of(p))
            if typ == "failures":
                item_coords["transition"] = np.array([t[0] for t in transitions])
                if reason is not None:
                    item_coords["reason"] = np.arange(N_REASONS)
            dense[name] = acc.arrays(("layer",) if lab is not None else ())
            coords[name] = item_coords
            continue

        # ---- sums ----------------------------------------------------------
        if typ == "sums":
            grid = grids[it["grid"]] if "cell" in by else None
            lab = labels[it["labels"]] if "label" in by else None
            q_list = list(it["quantities"])
            p_list = [tuple(pair) for pair in (it.get("products") or ())]
            ref = references[it["reference"]] if it.get("reference") else None
            # delta_<name>: the change of <name> over one ALIVE -> ALIVE step
            delta_q = {qn: bound_quantity(quantities, section, qn) for qn in q_list
                       if qn.startswith("delta_")}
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
                elif key == "group":
                    sizes.append(("group", int(group_values.size)))
                elif key == "class":
                    sizes.append(("class", n_classes))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r} of a sums item")
            dims = tuple(d for d, _ in sizes)
            shape = tuple(n for _, n in sizes)
            out_dims = ("layer",) if lab is not None else ()
            out_shape = (lab.n_layers,) if lab is not None else ()

            arrs: Dict[str, np.ndarray] = {
                "n": np.zeros(shape, dtype=np.int64),
                "invalid": np.zeros(shape, dtype=np.int64),
                "beyond": np.zeros(shape, dtype=np.int64),
                "outside": np.zeros(out_shape, dtype=np.int64),
            }
            for qn in q_list:
                arrs[f"sum_{qn}"] = np.zeros(shape, dtype=np.int64)
            for qa, qb in p_list:
                arrs[f"sum_{qa}__{qb}"] = np.zeros(shape, dtype=np.int64)
            if weighted:
                arrs["n_weight"] = np.zeros(shape, dtype=np.int64)
                arrs["invalid_weight"] = np.zeros(shape, dtype=np.int64)
                arrs["beyond_weight"] = np.zeros(shape, dtype=np.int64)
                arrs["outside_weight"] = np.zeros(out_shape, dtype=np.int64)
                for qn in q_list:
                    arrs[f"wsum_{qn}"] = np.zeros(shape, dtype=np.int64)
                for qa, qb in p_list:
                    arrs[f"wsum_{qa}__{qb}"] = np.zeros(shape, dtype=np.int64)

            counted_set = set(counted)
            for g in range(n_steps):
                if g not in counted_set:
                    continue
                for p in range(n_part):
                    if int(steps["status1"][g, p]) != ALIVE:
                        continue
                    if delta_q and int(steps["status0"][g, p]) != ALIVE:
                        continue
                    lon1, lat1, z1 = pos("1", g, p)
                    ivals: Dict[str, int] = {}
                    all_finite = True
                    any_beyond = False
                    ref_cache: Optional[Tuple[int, int, bool]] = None
                    for qn in q_list:
                        if qn in ("u_eddy", "v_eddy"):
                            comp = "u" if qn == "u_eddy" else "v"
                            xc = sample_idx.get(comp, "end", g, p)
                            if ref_cache is None:
                                ref_cache = ref.at(lon1, lat1, z1)
                            ru, rv, ok = ref_cache
                            fin = math.isfinite(xc) and ok
                            if fin:
                                rc = quantities[comp].rounded(xc)
                                re = rc - float(ru if qn == "u_eddy" else rv)
                                bey = not (abs(re) <= quantities[qn].i_max)
                                iv = 0 if bey else int(re)
                            else:
                                bey = False
                                iv = 0
                        elif qn in delta_q:
                            base_q = bound_parent(qn)
                            iv, fin, bey = change_integer(sample_idx.get(base_q, "start", g, p),
                                                          sample_idx.get(base_q, "end", g, p),
                                                          delta_q[qn])
                        else:
                            xq = sample_idx.get(qn, "end", g, p)
                            iv, fin, bey = quantities[qn].integer_sample(xq)
                        if bey and beyond_max == "refuse":
                            raise ValueError(
                                f"oracle: item {name!r} quantity {qn!r} beyond max at step {g}, particle {p}"
                            )
                        ivals[qn] = iv
                        if not fin:
                            all_finite = False
                        if bey:
                            any_beyond = True

                    qp = q_of(p)
                    layers = lab.at(lon1, lat1) if lab is not None else [None]
                    for layer, lab_value in enumerate(layers):
                        keys = []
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
                            elif key == "group":
                                keys.append(int(group_idx[p]))
                            elif key == "class":
                                keys.append(int(hash_class[p]))
                        if any(k < 0 for k in keys):
                            at = () if lab is None else (layer,)
                            arrs["outside"][at] += 1
                            if weighted:
                                arrs["outside_weight"][at] += qp
                            continue
                        idx = tuple(keys)
                        if not all_finite:
                            arrs["invalid"][idx] += 1
                            if weighted:
                                arrs["invalid_weight"][idx] += qp
                        elif any_beyond:
                            arrs["beyond"][idx] += 1
                            if weighted:
                                arrs["beyond_weight"][idx] += qp
                        else:
                            arrs["n"][idx] += 1
                            for qn in q_list:
                                arrs[f"sum_{qn}"][idx] += ivals[qn]
                            for qa, qb in p_list:
                                arrs[f"sum_{qa}__{qb}"][idx] += ivals[qa] * ivals[qb]
                            if weighted:
                                arrs["n_weight"][idx] += qp
                                for qn in q_list:
                                    arrs[f"wsum_{qn}"][idx] += qp * ivals[qn]
                                for qa, qb in p_list:
                                    arrs[f"wsum_{qa}__{qb}"][idx] += qp * ivals[qa] * ivals[qb]

            dense[name] = {
                k: (v, out_dims if k in ("outside", "outside_weight") else dims)
                for k, v in arrs.items()
            }
            coords[name] = item_coords
            continue

        # ---- field_excursions ----------------------------------------------
        if typ == "field_excursions":
            _oracle_field_excursions(
                it, steps=steps, clock=clock, fields=fields, labels=labels, dbins=dbins,
                ages=ages, win_list=win_list, window_index=window_index, age_index=age_index,
                cohort=cohort, n_cohorts=n_cohorts, group_idx=group_idx,
                group_values=group_values, hash_class=hash_class, n_classes=n_classes,
                q_of=q_of, weighted=weighted, expiry=expiry,
                store_values=store_values, dense=dense, coords=coords,
                item_coords=item_coords,
            )
            continue

        # ---- field_events --------------------------------------------------
        if typ == "field_events":
            fld = fields[it["field"]]
            n_entries = fld.n_entries
            levels = [float(lv) for lv in it.get("levels", [0.0])]
            n_levels = len(levels)
            holds_raw = list(it.get("holds") or ())
            holds = [
                {
                    "offset": float(h["offset"]),
                    "days": float(h["days"]),
                    "hold": str(h.get("hold", "side")),
                    "candidate": str(h.get("candidate", "first")),
                    "log": bool(h.get("log", True)),
                }
                for h in holds_raw
            ]
            n_holds = len(holds)
            log_holds_item = bool(it.get("log", False))
            log_props = list(it.get("log_properties") or ())
            label_per_entry = bool(it.get("label_per_entry", False))
            # the three instants of a hold row, change sums and home holds
            log_instants = bool(it.get("log_instants", False))
            cs_raw = it.get("change_sums")
            has_change = bool(cs_raw)
            home_idx = [h_i for h_i, h in enumerate(holds) if h["hold"] == "home"]
            # F1 of every crossing-eligible step with a finite value, per (p, e)
            f1_elig: Dict[Tuple[int, int], Dict[int, float]] = {}

            stream_cfg = it.get("stream", False)
            has_stream = bool(stream_cfg)
            if isinstance(stream_cfg, dict):
                if "offsets" in stream_cfg and stream_cfg["offsets"] is not None:
                    stream_offsets = [float(o) for o in stream_cfg["offsets"] if float(o) > 0.0]
                else:
                    stream_offsets = [h["offset"] for h in holds if h["offset"] > 0.0]
                stream_sample = float(stream_cfg.get("sample", 1.0))
                stream_seed = stream_cfg.get("seed")
            elif has_stream:
                stream_offsets = [h["offset"] for h in holds if h["offset"] > 0.0]
                stream_sample = 1.0
                stream_seed = None
            else:
                stream_offsets = []
                stream_sample = 1.0
                stream_seed = None

            all_offsets = sorted({h["offset"] for h in holds if h["offset"] > 0.0} | set(stream_offsets))
            sv = store_values.get(name) if store_values is not None else None
            ls = _LevelSets(levels, all_offsets, store_values=sv)

            selected = [_hash_selected(stream_seed, job_id, particle_offset + p, stream_sample)
                        for p in range(n_part)]

            val_rows: List[tuple] = []
            stat_rows: List[tuple] = []

            # Collect per-(p, e, k) timeline events and stream rows in one pass.
            # Per-step stream events are ordered across all entries for (p, g).
            timelines: Dict[Tuple[int, int, int], List[dict]] = {}
            if n_holds > 0:
                for p in range(n_part):
                    for e in range(n_entries):
                        for k in range(n_levels):
                            timelines[(p, e, k)] = []

            for p in range(n_part):
                r_step = int(steps["release_step"][p])
                do_stream = has_stream and selected[p]
                for g in range(n_steps):
                    s0 = int(steps["status0"][g, p])
                    s1 = int(steps["status1"][g, p])
                    mv = bool(steps["moved"][g, p])
                    p0, p1 = pos("0", g, p), pos("1", g, p)
                    eligible = (s0 == ALIVE and s1 in (ALIVE, BEACHED, EXPIRED) and mv)

                    step_val_evs: List[Tuple[int, int, int, float, int, float, float, float]] = []
                    step_stat_evs: List[Tuple[int, float, int, int, float, float, float, float]] = []

                    for e in range(n_entries):
                        f0 = fld.at(e, p0[0], p0[1])
                        f1 = fld.at(e, p1[0], p1[1])
                        fin0 = math.isfinite(f0)
                        fin1 = math.isfinite(f1)

                        # 1. release at (r, 0.0)
                        if g == r_step and s0 == ALIVE:
                            if do_stream:
                                step_stat_evs.append((e, 0.0, STATUS_RELEASE, 0, f0,
                                                      _lon_pm180(p0[0]), p0[1], p0[2]))
                                if not fin0:
                                    step_stat_evs.append((e, 0.0, STATUS_GAP, 0, f0,
                                                          _lon_pm180(p0[0]), p0[1], p0[2]))
                            if n_holds > 0 and fin0:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({"kind": "start", "g": g,
                                                                 "frac": 0.0, "value": f0})

                        # 2. gap at (g, 0.0)
                        if eligible and fin0 and not fin1:
                            if do_stream:
                                step_stat_evs.append((e, 0.0, STATUS_GAP, 0, f0,
                                                      _lon_pm180(p0[0]), p0[1], p0[2]))
                            if n_holds > 0:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({
                                        "kind": "close", "cause": "gap", "g": g, "frac": 0.0,
                                    })

                        if eligible and fin1:
                            f1_elig.setdefault((p, e), {})[g] = f1

                        # 3. crossings during step g
                        if eligible and fin0 and fin1:
                            b0 = _band_of(ls.values, f0)
                            b1 = _band_of(ls.values, f1)
                            if b0 != b1:
                                rising = b1 > b0
                                j_seq = (range(b0, b1) if rising else range(b0 - 1, b1 - 1, -1))
                                step_dir = 0 if rising else 1
                                phys_dir = step_dir if clock.direction > 0 else 1 - step_dir
                                for t_idx, j in enumerate(j_seq):
                                    c_val = float(ls.values[j])
                                    frac = (c_val - f0) / (f1 - f0)
                                    if frac <= 0.0:
                                        frac = 0.0
                                    elif frac >= 1.0:
                                        frac = 1.0
                                    lon_e, lat_e, z_e = _endpoint_or_interior(frac, p0, p1)
                                    if do_stream:
                                        step_val_evs.append((e, t_idx, j, frac, phys_dir,
                                                             lon_e, lat_e, z_e))
                                    if n_holds > 0:
                                        for k, sign, off in ls.by_value[j]:
                                            if sign == 0:
                                                timelines[(p, e, k)].append({
                                                    "kind": "level_cross", "g": g, "frac": frac,
                                                    "field": e, "level": k, "travel": t_idx,
                                                    "phys_dir": phys_dir,
                                                    "lon": lon_e, "lat": lat_e, "z": z_e,
                                                    "rising": rising,
                                                })
                                            else:
                                                away = (sign > 0 and rising) or (sign < 0 and not rising)
                                                if away:
                                                    timelines[(p, e, k)].append({
                                                        "kind": "pass", "offset": off,
                                                        "g": g, "frac": frac,
                                                        "field": e, "level": k, "travel": t_idx,
                                                        "phys_dir": phys_dir,
                                                        "lon": lon_e, "lat": lat_e, "z": z_e,
                                                        "rising": rising,
                                                    })
                                                else:
                                                    timelines[(p, e, k)].append({
                                                        "kind": "return", "offset": off,
                                                        "g": g, "frac": frac, "travel": t_idx,
                                                    })

                        # 4. after_gap at (g, 1.0)
                        if eligible and not fin0 and fin1:
                            if do_stream:
                                step_stat_evs.append((e, 1.0, STATUS_AFTER_GAP, 0, f1,
                                                      _lon_pm180(p1[0]), p1[1], p1[2]))
                            if n_holds > 0:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({"kind": "start", "g": g,
                                                                 "frac": 1.0, "value": f1})

                        # 5. resuspended at (g, 1.0)
                        if s0 == BEACHED and s1 == ALIVE:
                            if do_stream:
                                step_stat_evs.append((e, 1.0, STATUS_RESUSPENDED, 0, f1,
                                                      _lon_pm180(p1[0]), p1[1], p1[2]))
                            if n_holds > 0 and fin1:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({"kind": "start", "g": g,
                                                                 "frac": 1.0, "value": f1})

                        # 6. beached / outside at (g, 1.0)
                        if s0 == ALIVE and s1 == BEACHED:
                            if do_stream:
                                step_stat_evs.append((e, 1.0, STATUS_BEACHED, 0, f1,
                                                      _lon_pm180(p1[0]), p1[1], p1[2]))
                            if n_holds > 0:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({
                                        "kind": "close", "cause": "beached", "g": g, "frac": 1.0,
                                    })
                        elif s0 == ALIVE and s1 == OUTSIDE:
                            rc = int(reason[g, p]) if reason is not None else 0
                            if do_stream:
                                step_stat_evs.append((e, 1.0, STATUS_OUTSIDE, rc, f1,
                                                      _lon_pm180(p1[0]), p1[1], p1[2]))
                            if n_holds > 0:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({
                                        "kind": "close", "cause": "outside", "g": g, "frac": 1.0,
                                    })

                        # 7. expired at (g, 1.0): a status row from ALIVE or BEACHED;
                        # an ALIVE particle's pending passes close (a BEACHED one's
                        # closed when it stranded)
                        if s0 in (ALIVE, BEACHED) and s1 == EXPIRED:
                            if not expiry:
                                raise AssertionError(f"oracle: status 5 of particle {p} in a "
                                                     "run without expiry")
                            if do_stream:
                                step_stat_evs.append((e, 1.0, STATUS_EXPIRED, 0, f1,
                                                      _lon_pm180(p1[0]), p1[1], p1[2]))
                            if n_holds > 0 and s0 == ALIVE:
                                for k in range(n_levels):
                                    timelines[(p, e, k)].append({
                                        "kind": "close", "cause": "expired", "g": g, "frac": 1.0,
                                    })

                    if do_stream and step_val_evs:
                        step_val_evs.sort(key=lambda t: (t[0], t[1]))
                        for ord_i, (e, _tidx, j, frac, phys_dir, lon_e, lat_e, z_e) in enumerate(step_val_evs):
                            pvals = tuple(
                                _event_property(sample_idx.get(pq, "start", g, p),
                                                sample_idx.get(pq, "end", g, p), frac)
                                for pq in log_props
                            )
                            val_rows.append((particle_offset + p, e, j, g, frac, ord_i,
                                             phys_dir, lon_e, lat_e, z_e) + pvals)
                    if do_stream and step_stat_evs:
                        step_stat_evs.sort(key=lambda t: (t[0], t[1], t[2]))
                        for ord_i, (e, frac, kind_c, rc, fval, lon_s, lat_s, z_s) in enumerate(step_stat_evs):
                            where = "start" if frac == 0.0 else "end"
                            pvals = tuple(sample_idx.get(pq, where, g, p) for pq in log_props)
                            stat_rows.append((particle_offset + p, e, g, frac, ord_i,
                                              kind_c, rc, fval, lon_s, lat_s, z_s) + pvals)

            # Base coordinates always present on field_events
            item_coords["field"] = np.arange(n_entries, dtype=np.int16)
            item_coords["level"] = np.array(levels, dtype=np.float64)
            item_coords["level_value"] = ls.level_value.copy()
            item_coords["value"] = ls.values.copy()
            item_coords["pair_value"] = ls.pair_value.copy()
            item_coords["pair_level"] = ls.pair_level.copy()
            item_coords["pair_sign"] = ls.pair_sign.copy()
            item_coords["pair_offset"] = ls.pair_offset.copy()

            if has_stream:
                val_cols = VALUE_ROW_COLUMNS + tuple((f"prop_{pq}", np.float64) for pq in log_props)
                val_rows.sort(key=lambda row: (row[0], row[1], row[3], row[5]))
                rows[f"{name}__values"] = {
                    c: np.array([row[i] for row in val_rows], dtype=dt)
                    for i, (c, dt) in enumerate(val_cols)
                }
                stat_cols = STATUS_ROW_COLUMNS + tuple((f"prop_{pq}", np.float64) for pq in log_props)
                stat_rows.sort(key=lambda row: (row[0], row[1], row[2], row[4]))
                rows[f"{name}__status"] = {
                    c: np.array([row[i] for row in stat_rows], dtype=dt)
                    for i, (c, dt) in enumerate(stat_cols)
                }

            if n_holds == 0:
                dense[name] = {}
                coords[name] = item_coords
                continue

            # Partition each (p, e, k) timeline into intervals and evaluate each hold.
            lab = labels[it["labels"]] if "label" in by else None
            sizes = []
            for key in by:
                if key == "hold":
                    sizes.append(("hold", n_holds))
                elif key == "field":
                    sizes.append(("field", n_entries))
                elif key == "level":
                    sizes.append(("level", n_levels))
                elif key == "direction":
                    sizes.append(("direction", 2))
                elif key == "depth":
                    sizes.append(("depth", dbins.n))
                elif key == "label":
                    if label_per_entry:
                        sizes.append(("label", lab.n_labels))
                    else:
                        sizes += [("layer", lab.n_layers), ("label", lab.n_labels)]
                    item_coords["label"] = np.arange(lab.n_labels)
                    if lab.names is not None:
                        item_coords["label_name"] = np.array(lab.names)
                elif key == "window":
                    sizes.append(("window", len(win_list)))
                elif key == "cohort":
                    sizes.append(("cohort", n_cohorts))
                elif key == "age":
                    sizes.append(("age", ages.n))
                elif key == "group":
                    sizes.append(("group", int(group_values.size)))
                elif key == "class":
                    sizes.append(("class", n_classes))
                else:
                    raise NotImplementedError(f"oracle: by key {key!r} of field_events")

            dims = tuple(d for d, _ in sizes)
            shape = tuple(n for _, n in sizes)
            unres_dims = dims + ("cause",)
            unres_causes = UNRESOLVED_CAUSES_EXPIRY if expiry else UNRESOLVED_CAUSES
            unres_shape = shape + (len(unres_causes),)
            layered_out = (lab is not None) and (not label_per_entry)
            out_dims = ("layer",) if layered_out else ()
            out_shape = (lab.n_layers,) if layered_out else ()

            fe_arrs: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {
                "count": (np.zeros(shape, dtype=np.int64), dims),
                "failed": (np.zeros(shape, dtype=np.int64), dims),
                "unresolved": (np.zeros(unres_shape, dtype=np.int64), unres_dims),
                "from_start": (np.zeros(shape, dtype=np.int64), dims),
                "count_outside": (np.zeros(out_shape, dtype=np.int64), out_dims),
                "failed_outside": (np.zeros(out_shape, dtype=np.int64), out_dims),
                "unresolved_outside": (np.zeros(out_shape, dtype=np.int64), out_dims),
                "from_start_outside": (np.zeros(out_shape, dtype=np.int64), out_dims),
            }
            if weighted:
                fe_arrs.update({
                    "weight": (np.zeros(shape, dtype=np.int64), dims),
                    "failed_weight": (np.zeros(shape, dtype=np.int64), dims),
                    "unresolved_weight": (np.zeros(unres_shape, dtype=np.int64), unres_dims),
                    "from_start_weight": (np.zeros(shape, dtype=np.int64), dims),
                    "count_outside_weight": (np.zeros(out_shape, dtype=np.int64), out_dims),
                    "failed_outside_weight": (np.zeros(out_shape, dtype=np.int64), out_dims),
                    "unresolved_outside_weight": (np.zeros(out_shape, dtype=np.int64), out_dims),
                    "from_start_outside_weight": (np.zeros(out_shape, dtype=np.int64), out_dims),
                })
            if home_idx:
                # the confirmed decisions of a home hold that do not change home
                fe_arrs["returned"] = (np.zeros(shape, dtype=np.int64), dims)
                fe_arrs["returned_outside"] = (np.zeros(out_shape, dtype=np.int64), out_dims)
                if weighted:
                    fe_arrs["returned_weight"] = (np.zeros(shape, dtype=np.int64), dims)
                    fe_arrs["returned_outside_weight"] = (np.zeros(out_shape, dtype=np.int64),
                                                          out_dims)
            if has_change:
                # change sums: the dims count would have for by = change_sums.by
                cs_spec = cs_raw if isinstance(cs_raw, dict) else {}
                cs_by = list(cs_spec.get("by") or by)
                cs_props = log_props + (["z"] if three_d else [])
                cs_prods = ([tuple(pr) for pr in cs_spec["products"]] if cs_spec.get("products")
                            else [(pn, pn) for pn in cs_props])
                cs_q = {pn: bound_quantity(quantities, section, f"change_{pn}") for pn in cs_props}
                size_by_dim = dict(sizes)
                cs_sizes: List[Tuple[str, int]] = []
                for key in cs_by:
                    if key == "label" and not label_per_entry:
                        cs_sizes += [("layer", lab.n_layers), ("label", lab.n_labels)]
                    else:
                        cs_sizes.append((key, size_by_dim[key]))
                cs_dims = tuple(d for d, _ in cs_sizes)
                cs_shape = tuple(n for _, n in cs_sizes)
                cs_layered = "label" in cs_by and not label_per_entry
                cs_out_dims = ("layer",) if cs_layered else ()
                cs_out_shape = (lab.n_layers,) if cs_layered else ()
                cs_names = (["change_n", "change_invalid", "change_beyond"]
                            + [f"change_sum_{pn}" for pn in cs_props]
                            + [f"change_sum_{a}__{b}" for a, b in cs_prods])
                if weighted:
                    cs_names += (["change_n_weight", "change_invalid_weight",
                                  "change_beyond_weight"]
                                 + [f"change_wsum_{pn}" for pn in cs_props]
                                 + [f"change_wsum_{a}__{b}" for a, b in cs_prods])
                for cn in cs_names:
                    fe_arrs[cn] = (np.zeros(cs_shape, dtype=np.int64), cs_dims)
                fe_arrs["change_outside"] = (np.zeros(cs_out_shape, dtype=np.int64), cs_out_dims)
                if weighted:
                    fe_arrs["change_outside_weight"] = (np.zeros(cs_out_shape, dtype=np.int64),
                                                        cs_out_dims)

            def _bin_fe(outcome_arr: str, ev: dict, p_i: int, h_i: int,
                        cause_c: Optional[int] = None) -> None:
                e_i = ev["field"]
                k_i = ev["level"]
                g_p = ev["g"]
                f_p = ev["frac"]
                lon_p, lat_p, z_p = ev["lon"], ev["lat"], ev["z"]
                phys_d = ev["phys_dir"]
                qp = q_of(p_i)
                w_arr = "weight" if outcome_arr == "count" else f"{outcome_arr}_weight"
                o_arr = f"{outcome_arr}_outside"
                ow_arr = f"{outcome_arr}_outside_weight"
                if lab is not None and label_per_entry:
                    layer_pairs = [(None, lab.at(lon_p, lat_p)[e_i])]
                elif lab is not None:
                    layer_pairs = list(enumerate(lab.at(lon_p, lat_p)))
                else:
                    layer_pairs = [(None, None)]
                for layer_idx, lab_val in layer_pairs:
                    keys = []
                    for key in by:
                        if key == "hold":
                            keys.append(h_i)
                        elif key == "field":
                            keys.append(e_i)
                        elif key == "level":
                            keys.append(k_i)
                        elif key == "direction":
                            keys.append(phys_d)
                        elif key == "depth":
                            keys.append(dbins.index(z_p))
                        elif key == "label":
                            if label_per_entry:
                                keys.append(lab_val)
                            else:
                                keys += [layer_idx, lab_val]
                        elif key == "window":
                            keys.append(window_index(clock.time(g_p, f_p)))
                        elif key == "cohort":
                            keys.append(int(cohort[p_i]))
                        elif key == "age":
                            keys.append(age_index(g_p, f_p, p_i))
                        elif key == "group":
                            keys.append(int(group_idx[p_i]))
                        elif key == "class":
                            keys.append(int(hash_class[p_i]))
                    if any(kv < 0 for kv in keys):
                        at = (layer_idx,) if layered_out else ()
                        fe_arrs[o_arr][0][at] += 1
                        if weighted:
                            fe_arrs[ow_arr][0][at] += qp
                    else:
                        idx = tuple(keys) + (() if cause_c is None else (cause_c,))
                        fe_arrs[outcome_arr][0][idx] += 1
                        if weighted:
                            fe_arrs[w_arr][0][idx] += qp

            def _keys_of(keys_list: Sequence[str], ev: dict, p_i: int, h_i: int,
                         layer_idx: Optional[int], lab_val: Optional[int]) -> List[int]:
                """The bin keys of an event at its pass for the keys ``keys_list``."""
                out_k: List[int] = []
                for key in keys_list:
                    if key == "hold":
                        out_k.append(h_i)
                    elif key == "field":
                        out_k.append(ev["field"])
                    elif key == "level":
                        out_k.append(ev["level"])
                    elif key == "direction":
                        out_k.append(ev["phys_dir"])
                    elif key == "depth":
                        out_k.append(dbins.index(ev["z"]))
                    elif key == "label":
                        if label_per_entry:
                            out_k.append(lab_val)
                        else:
                            out_k += [layer_idx, lab_val]
                    elif key == "window":
                        out_k.append(window_index(clock.time(ev["g"], ev["frac"])))
                    elif key == "cohort":
                        out_k.append(int(cohort[p_i]))
                    elif key == "age":
                        out_k.append(age_index(ev["g"], ev["frac"], p_i))
                    elif key == "group":
                        out_k.append(int(group_idx[p_i]))
                    elif key == "class":
                        out_k.append(int(hash_class[p_i]))
                return out_k

            def _instants(dec: dict, p_i: int, pending: bool = False) -> dict:
                """The level crossing of the decision's interval, the decision
                instant and ``max_offset`` (to the last step end when pending)."""
                xc = dec["interval"]["start_cross"]
                x_g, x_f = int(xc["g"]), float(xc["frac"])
                if pending:
                    t_g, t_f, td = g_last, 1.0, None
                else:
                    t_g, t_f, td = int(dec["at_g"]), float(dec["at_frac"]), dec["td"]
                mo = _max_offset(f1_elig.get((p_i, dec["field"]), {}), levels[dec["level"]],
                                 x_g, x_f, t_g, t_f, td)
                out_i = {"x_g": x_g, "x_frac": x_f, "x_lon": xc["lon"], "x_lat": xc["lat"],
                         "x_z": xc["z"], "max_offset": mo,
                         "x_prop": [_lazy_property(sample_idx, pq, x_g, p_i, x_f)
                                    for pq in log_props]}
                if not pending:
                    a_lon, a_lat, a_z = _endpoint_or_interior(t_f, pos("0", t_g, p_i),
                                                              pos("1", t_g, p_i))
                    out_i.update(at_lon=a_lon, at_lat=a_lat, at_z=a_z,
                                 at_prop=[_lazy_property(sample_idx, pq, t_g, p_i, t_f)
                                          for pq in log_props])
                return out_i

            def _row_extra(dec: dict, p_i: int, home_change: int) -> tuple:
                """The columns a hold row gains: the three instants, ``home_change``."""
                extra: tuple = ()
                if log_instants:
                    ins = _instants(dec, p_i)
                    extra += ((ins["x_g"], ins["x_frac"], ins["x_lon"], ins["x_lat"], ins["x_z"],
                               ins["at_lon"], ins["at_lat"], ins["at_z"], ins["max_offset"])
                              + tuple(ins["x_prop"]) + tuple(ins["at_prop"]))
                if home_idx:
                    extra += (home_change,)
                return extra

            def _change_event(dec: dict, p_i: int, h_i: int) -> None:
                """A confirmed event that adds to ``count``: the change of each
                property from the level crossing to the decision."""
                ins = _instants(dec, p_i)
                ends: List[Tuple[float, float]] = []
                for pn in cs_props:
                    if pn == "z":
                        ends.append((ins["x_z"], ins["at_z"]))
                    else:
                        j_l = log_props.index(pn)
                        ends.append((ins["x_prop"][j_l], ins["at_prop"][j_l]))
                ivals_c: Dict[str, int] = {}
                if not all(math.isfinite(a) and math.isfinite(b) for a, b in ends):
                    status = "invalid"
                else:
                    status = "n"
                    for pn, (a, b) in zip(cs_props, ends):
                        iv_c, _fin, bey = change_integer(a, b, cs_q[pn])
                        if bey:
                            if beyond_max == "refuse":
                                raise ValueError(f"oracle: item {name!r} change of {pn!r} "
                                                 f"beyond max, particle {p_i}")
                            status = "beyond"
                        ivals_c[pn] = iv_c
                qp = q_of(p_i)
                if "label" in cs_by and label_per_entry:
                    pairs = [(None, lab.at(dec["lon"], dec["lat"])[dec["field"]])]
                elif "label" in cs_by:
                    pairs = list(enumerate(lab.at(dec["lon"], dec["lat"])))
                else:
                    pairs = [(None, None)]
                for layer_idx, lab_val in pairs:
                    keys = _keys_of(cs_by, dec, p_i, h_i, layer_idx, lab_val)
                    if any(kv < 0 for kv in keys):
                        at = (layer_idx,) if cs_layered else ()
                        fe_arrs["change_outside"][0][at] += 1
                        if weighted:
                            fe_arrs["change_outside_weight"][0][at] += qp
                        continue
                    idx = tuple(keys)
                    if status != "n":
                        fe_arrs[f"change_{status}"][0][idx] += 1
                        if weighted:
                            fe_arrs[f"change_{status}_weight"][0][idx] += qp
                        continue
                    fe_arrs["change_n"][0][idx] += 1
                    for pn in cs_props:
                        fe_arrs[f"change_sum_{pn}"][0][idx] += ivals_c[pn]
                    for a, b in cs_prods:
                        fe_arrs[f"change_sum_{a}__{b}"][0][idx] += ivals_c[a] * ivals_c[b]
                    if weighted:
                        fe_arrs["change_n_weight"][0][idx] += qp
                        for pn in cs_props:
                            fe_arrs[f"change_wsum_{pn}"][0][idx] += qp * ivals_c[pn]
                        for a, b in cs_prods:
                            fe_arrs[f"change_wsum_{a}__{b}"][0][idx] += (
                                qp * ivals_c[a] * ivals_c[b])

            t_steps_all = [h["days"] * 86400.0 / clock.dt for h in holds]
            has_hold_rows = log_holds_item and any(h["log"] for h in holds)
            hold_props_kept = log_props if has_hold_rows else []
            hold_rows_out: List[tuple] = []
            pending_rows_out: List[tuple] = []

            for p in range(n_part):
                # Candidate passes grouped by step g_p so ordinals rank across
                # (field, travel, level, hold).
                cand_by_step: Dict[int, List[dict]] = {}
                for e in range(n_entries):
                    for k in range(n_levels):
                        # Build intervals for (p, e, k).
                        intervals: List[dict] = []
                        cur: Optional[dict] = None
                        for ev in timelines[(p, e, k)]:
                            ek = ev["kind"]
                            if ek == "start":
                                if cur is not None:
                                    # Should not happen unless consecutive starts; close previous cleanly.
                                    cur = None
                                cur = {"from_start": True, "start_cross": None, "events": [],
                                       "end_kind": "eof", "end_g": g_last, "end_f": 1.0}
                            elif ek == "level_cross":
                                if cur is not None:
                                    cur["end_kind"] = "crossing"
                                    cur["end_g"] = ev["g"]
                                    cur["end_f"] = ev["frac"]
                                    intervals.append(cur)
                                cur = {"from_start": False, "start_cross": ev, "events": [],
                                       "end_kind": "eof", "end_g": g_last, "end_f": 1.0}
                            elif ek in ("pass", "return"):
                                if cur is not None:
                                    cur["events"].append(ev)
                            elif ek == "close":
                                if cur is not None:
                                    cur["end_kind"] = ev["cause"]
                                    cur["end_g"] = ev["g"]
                                    cur["end_f"] = ev["frac"]
                                    intervals.append(cur)
                                    cur = None
                        if cur is not None:
                            intervals.append(cur)

                        home_decs: Dict[int, List[dict]] = {h_i: [] for h_i in home_idx}
                        for iv in intervals:
                            for h_i, hold in enumerate(holds):
                                fs_evs, decs = _eval_interval_for_hold(iv, hold, t_steps_all[h_i], g_last)
                                for fs in fs_evs:
                                    _bin_fe("from_start", fs, p, h_i)
                                for dec in decs:
                                    dec["hold_idx"] = h_i
                                    dec["interval"] = iv
                                    dec["phase"], dec["td"] = _decision_detail(
                                        dec, iv, hold, t_steps_all[h_i])
                                    if h_i in home_decs:
                                        home_decs[h_i].append(dec)
                                    cand_by_step.setdefault(dec["g"], []).append(dec)
                        for h_i, h_decs in home_decs.items():
                            _home_filter(timelines[(p, e, k)], h_decs, levels[k])

                # Assign candidate-pass ordinals per (p, g_p) and emit counts, hold rows, pending table.
                for g_p, decs in sorted(cand_by_step.items()):
                    decs.sort(key=lambda d: (d["field"], d["travel"], d["level"], d["hold_idx"]))
                    for ord_i, dec in enumerate(decs):
                        h_i = dec["hold_idx"]
                        outc = dec["outcome"]
                        e_i = dec["field"]
                        k_i = dec["level"]
                        f_p = dec["frac"]
                        phys_d = dec["phys_dir"]
                        lon_p, lat_p, z_p = dec["lon"], dec["lat"], dec["z"]
                        if outc == "confirmed":
                            kept = bool(dec.get("home_kept", True))
                            if kept:
                                _bin_fe("count", dec, p, h_i)
                                if has_change:
                                    _change_event(dec, p, h_i)
                            else:
                                _bin_fe("returned", dec, p, h_i)
                            if log_holds_item and holds[h_i]["log"]:
                                pvals = tuple(
                                    _event_property(sample_idx.get(pq, "start", g_p, p),
                                                    sample_idx.get(pq, "end", g_p, p), f_p)
                                    for pq in log_props
                                )
                                hc = (1 if kept else 0) if h_i in home_idx else -1
                                hold_rows_out.append((
                                    particle_offset + p, e_i, k_i, h_i, g_p, f_p, ord_i,
                                    phys_d, HOLD_KIND_CONFIRMED, dec["at_g"], dec["at_frac"],
                                    lon_p, lat_p, z_p,
                                ) + pvals + _row_extra(dec, p, hc))
                        elif outc == "failed":
                            _bin_fe("failed", dec, p, h_i)
                        elif outc.startswith("unresolved_"):
                            cname = outc.split("_", 1)[1]
                            cause_c = {"gap": CAUSE_GAP, "beached": CAUSE_BEACHED,
                                       "outside": CAUSE_OUTSIDE,
                                       "expired": CAUSE_EXPIRED}[cname]
                            hk = {"gap": HOLD_KIND_GAP, "beached": HOLD_KIND_BEACHED,
                                  "outside": HOLD_KIND_OUTSIDE,
                                  "expired": HOLD_KIND_EXPIRED}[cname]
                            _bin_fe("unresolved", dec, p, h_i, cause_c=cause_c)
                            if log_holds_item and holds[h_i]["log"]:
                                pvals = tuple(
                                    _event_property(sample_idx.get(pq, "start", g_p, p),
                                                    sample_idx.get(pq, "end", g_p, p), f_p)
                                    for pq in log_props
                                )
                                hold_rows_out.append((
                                    particle_offset + p, e_i, k_i, h_i, g_p, f_p, ord_i,
                                    phys_d, hk, dec["at_g"], dec["at_frac"],
                                    lon_p, lat_p, z_p,
                                ) + pvals + _row_extra(dec, p, 0 if h_i in home_idx else -1))
                        elif outc == "pending":
                            pvals = tuple(
                                _event_property(sample_idx.get(pq, "start", g_p, p),
                                                sample_idx.get(pq, "end", g_p, p), f_p)
                                for pq in hold_props_kept
                            )
                            p_extra: tuple = ()
                            if log_instants:
                                ins = _instants(dec, p, pending=True)
                                p_extra = ((ins["x_g"], ins["x_frac"], ins["x_lon"], ins["x_lat"],
                                            ins["x_z"], ins["max_offset"]) + tuple(ins["x_prop"]))
                            pending_rows_out.append((
                                particle_offset + p, e_i, k_i, h_i, phys_d, g_p, f_p,
                                ord_i, lon_p, lat_p, z_p,
                            ) + pvals + p_extra)

            item_coords["hold"] = np.arange(n_holds, dtype=np.int8)
            item_coords["hold_offset"] = np.array([h["offset"] for h in holds], dtype=np.float64)
            item_coords["hold_days"] = np.array([h["days"] for h in holds], dtype=np.float64)
            item_coords["hold_kind"] = np.array([h["hold"] for h in holds])
            item_coords["hold_candidate"] = np.array([h["candidate"] for h in holds])
            item_coords["hold_log"] = np.array([h["log"] for h in holds], dtype=bool)
            item_coords["cause"] = np.array(list(unres_causes))
            if "direction" in by:
                item_coords["direction"] = np.array([0, 1], dtype=np.int8)

            dense[name] = fe_arrs
            coords[name] = item_coords

            if has_hold_rows:
                h_cols = HOLD_ROW_COLUMNS + tuple((f"prop_{pq}", np.float64) for pq in log_props)
                if log_instants:
                    h_cols += INSTANT_ROW_COLUMNS + tuple(
                        (f"x_prop_{pq}", np.float64) for pq in log_props) + tuple(
                        (f"at_prop_{pq}", np.float64) for pq in log_props)
                if home_idx:
                    h_cols += (("home_change", np.int8),)
                hold_rows_out.sort(key=lambda row: (row[0], row[1], row[2], row[3], row[4], row[6]))
                rows[f"{name}__holds"] = {
                    c: np.array([row[i] for row in hold_rows_out], dtype=dt)
                    for i, (c, dt) in enumerate(h_cols)
                }

            if any(h["days"] > 0.0 for h in holds):
                p_cols = PENDING_COLUMNS + tuple((f"prop_{pq}", np.float64) for pq in hold_props_kept)
                if log_instants:
                    p_cols += INSTANT_PENDING_COLUMNS + tuple(
                        (f"x_prop_{pq}", np.float64) for pq in log_props)
                pending_rows_out.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
                tables[name] = {
                    c: np.array([row[i] for row in pending_rows_out], dtype=dt)
                    for i, (c, dt) in enumerate(p_cols)
                }
            continue

        # ---- face transports ------------------------------------------------
        if typ == "face_transports":
            _oracle_face_transports(
                it, steps=steps, clock=clock, grids=grids, depth_bins=depth_bins,
                win_list=win_list, window_index=window_index,
                cohort=cohort, n_cohorts=n_cohorts,
                group_idx=group_idx, group_values=group_values,
                hash_class=hash_class, n_classes=n_classes,
                wq=wq, sample_idx=sample_idx,
                dense=dense, coords=coords, item_coords=item_coords,
            )
            continue

        # ---- crossings and horizon crossings ---------------------------------
        log_props = list(it.get("log_properties") or ())
        first_of_set = typ == "crossings" and bool(it.get("first_of_set", False))
        first_rows: List[tuple] = []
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
                                    "age": ages.n if ages else 0,
                                    "group": int(group_values.size) if group_values is not None else 0,
                                    "class": n_classes}[key]))
            item_coords["line"] = np.array(pieces.names)
            if "line_segment" in by:
                item_coords["line_segment"] = np.arange(pieces.n_segments)
            if "direction" in by:
                item_coords["direction"] = np.array([0, 1], dtype=np.int8)
        else:
            depth = float(it["depth"])
            area = it.get("area")
            per_particle = False
            log = bool(it.get("log", False))
            area_labels = labels[area["labels"]] if area and "labels" in area else None
            area_layer = int(area.get("layer") or 0) if area_labels is not None else 0
            sizes = []
            for key in by:
                sizes.append((key, {"label": (area_labels.n_labels if area_labels is not None
                                              else len(area["boxes"]) if area else 0),
                                    "direction": 2, "window": len(win_list),
                                    "cohort": n_cohorts, "age": ages.n if ages else 0,
                                    "group": int(group_values.size) if group_values is not None else 0,
                                    "class": n_classes}[key]))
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
                if s0 != ALIVE or s1 not in (ALIVE, BEACHED, EXPIRED) or not steps["moved"][g, p]:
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
                        elif key == "group":
                            keys.append(int(group_idx[p]))
                        elif key == "class":
                            keys.append(int(hash_class[p]))
                    if area_value is not None and area_value < 0:
                        keys.append(-1)                      # the area always restricts
                    acc.add(keys, None, q_of(p))
                    if first_of_set:
                        first_rows.append((p, g, e["ordinal"], pieces.line[e["piece"]],
                                           e["frac"], phys, tuple(keys), q_of(p)))
                    if typ == "horizon_crossings":
                        if log:
                            pvals = tuple(
                                _event_property(sample_idx.get(pq, "start", g, p),
                                                sample_idx.get(pq, "end", g, p), e["frac"])
                                for pq in log_props
                            )
                            logged.append((particle_offset + p, g, e["frac"], e["ordinal"],
                                           phys, e["lon"], e["lat"], e["z"]) + pvals)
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
                        pvals = tuple(
                            _event_property(sample_idx.get(pq, "start", g, p),
                                            sample_idx.get(pq, "end", g, p), e["frac"])
                            for pq in log_props
                        )
                        logged.append((particle_offset + p, li, seg, e["piece"], g, e["frac"],
                                       e["ordinal"], phys, e["lon"], e["lat"], e["z"]) + pvals)
        dense[name] = acc.arrays(())
        coords[name] = item_coords
        if tab is not None:
            tables[name] = tab
        if first_of_set:
            # the first line reached: the particle's first row among the
            # item's crossing rows (kept: inside the line's depth range) in
            # (g, ordinal) order, binned with that crossing's keys
            first: Dict[int, tuple] = {}
            for row in first_rows:
                p_r = row[0]
                if p_r not in first or (row[1], row[2]) < (first[p_r][1], first[p_r][2]):
                    first[p_r] = row
            fh_line = np.full(n_part, -1, dtype=np.int32)
            fh_g = np.full(n_part, -1, dtype=np.int64)
            fh_frac = np.full(n_part, np.nan, dtype=np.float64)
            fh_dir = np.full(n_part, -1, dtype=np.int8)
            fh = _Dense(sizes, None, weighted)
            for p_r in sorted(first):
                _p, g_r, _o, li_r, f_r, d_r, keys_r, q_r = first[p_r]
                fh_line[p_r], fh_g[p_r], fh_frac[p_r], fh_dir[p_r] = li_r, g_r, f_r, d_r
                fh.add(list(keys_r), None, q_r)
            fh_arrays = fh.arrays(())
            dense[name]["first_hit"] = fh_arrays["count"]
            dense[name]["first_hit_outside"] = fh_arrays["outside"]
            if weighted:
                dense[name]["first_hit_weight"] = fh_arrays["weight"]
                dense[name]["first_hit_outside_weight"] = fh_arrays["outside_weight"]
            tab_fh = tables.setdefault(name, {})
            tab_fh.update(first_hit_line=fh_line, first_hit_g=fh_g,
                          first_hit_frac=fh_frac, first_hit_direction=fh_dir)
        if log:
            if typ == "crossings":
                row_cols = ROW_COLUMNS + tuple((f"prop_{pq}", np.float64) for pq in log_props)
                logged.sort(key=lambda row: (row[0], row[1], row[4], row[6]))
            else:
                row_cols = HORIZON_ROW_COLUMNS + tuple((f"prop_{pq}", np.float64) for pq in log_props)
                logged.sort(key=lambda row: (row[0], row[1], row[3]))
            rows[name] = {c: np.array([row[i] for row in logged], dtype=dt)
                          for i, (c, dt) in enumerate(row_cols)}
    return {"dense": dense, "coords": coords, "rows": rows, "tables": tables}


# ---------------------------------------------------------------------------
# Self-contained oracle branches: regions and age_moments
# ---------------------------------------------------------------------------

#: Metres per degree of latitude and radians per degree.
_M_PER_DEG = 111120.0
_DEG2RAD = float(np.pi / 180.0)
#: Reserved values for int32 release velocities in ``age_moments``.
_RELEASE_INVALID = -(2 ** 31)
_RELEASE_BEYOND = -(2 ** 31) + 1
#: Region exit causes and special entry sources, in axis order.
_REGION_CAUSES = ("left", "beached", "outside")
_REGION_SPECIAL_SOURCES = ("none", "released_inside", "resuspended")
#: Fixed columns of a logged ``regions`` item, before any ``prop_<name>``.
_REGION_ROW_COLUMNS = (
    ("particle", np.int64),
    ("layer", np.int16),
    ("region", np.int32),
    ("g", np.int64),
    ("frac", np.float64),
    ("ordinal", np.int32),
    ("kind", np.int8),
    ("code", np.int32),
    ("lon", np.float64),
    ("lat", np.float64),
    ("z", np.float64),
)
#: Per-particle ``regions`` table columns (dims ``(particle, region)``).
_REGION_TABLE_COLUMNS = (
    ("first_entry_n", np.int64, -1),
    ("first_source", np.int32, -1),
    ("first_exit_n", np.int64, -1),
    ("first_cause", np.int8, -1),
    ("last_entry_n", np.int64, -1),
    ("last_exit_n", np.int64, -1),
    ("steps_inside", np.int64, 0),
    ("entries", np.int32, 0),
    ("inside", np.int8, 0),
)


def _index_sample_dump(samples: Optional[Sequence[dict]]) -> Dict[Tuple[int, str, str, int], float]:
    """Map ``(g, where, quantity, local_particle) -> float`` from a sampler dump."""
    out: Dict[Tuple[int, str, str, int], float] = {}
    if not samples:
        return out
    for rec in samples:
        g = int(rec["g"])
        where = str(rec["where"])
        qty = str(rec["quantity"])
        for p, val in zip(np.asarray(rec["index"]).tolist(), np.asarray(rec["value"]).tolist()):
            out[(g, where, qty, int(p))] = float(val)
    return out


def _dump_lookup(sample_map: Dict[Tuple[int, str, str, int], float],
                 g: int, where: str, qty: str, p: int) -> float:
    key = (int(g), str(where), str(qty), int(p))
    if key not in sample_map:
        raise KeyError(f"oracle: sample dump lacks (g={g}, where={where!r}, "
                       f"quantity={qty!r}, particle={p})")
    return sample_map[key]


def _oracle_int_sample(x: float, quantum: float, i_max: int) -> Tuple[int, bool, bool]:
    """Fixed-point quantization: ``(I, finite, beyond)`` tested in float64."""
    if not math.isfinite(x):
        return 0, False, False
    r = float(np.rint(np.float64(x) / np.float64(quantum)))
    if not (abs(r) <= i_max):
        return 0, True, True
    return int(r), True, False


def _oracle_quantities(section: dict, field_names: Sequence[str],
                       *, has_reference: bool) -> Dict[str, Tuple[float, float, int]]:
    """Resolve ``{name: (quantum, max_val, i_max)}`` for ``age_moments``."""
    q_cfg = section.get("quantities", {})
    defaults = {
        "u": (1e-3, 6.0),
        "v": (1e-3, 6.0),
        "dx": (100.0, 5.0e7),
        "dy": (100.0, 5.0e7),
    }
    out: Dict[str, Tuple[float, float, int]] = {}
    for qname, (dq, dm) in defaults.items():
        ent = q_cfg.get(qname, {})
        q = float(ent.get("quantum", dq))
        m = float(ent.get("max", dm))
        out[qname] = (q, m, int(np.rint(np.float64(m) / np.float64(q))))
    if has_reference:
        for eddy, base in (("u_eddy", "u"), ("v_eddy", "v")):
            bq, bm, _ = out[base]
            ent = q_cfg.get(eddy, {})
            m = float(ent.get("max", 2.0 * bm))
            out[eddy] = (bq, m, int(np.rint(np.float64(m) / np.float64(bq))))
    for fname in field_names:
        ent = q_cfg[fname]
        q = float(ent["quantum"])
        m = float(ent["max"])
        out[fname] = (q, m, int(np.rint(np.float64(m) / np.float64(q))))
    return out


def _load_oracle_field(spec: dict, grids: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Read a lon-lat field file into ``(data (E, nlat, nlon), lon_c, lat_c, full_turn)``."""
    import xarray as xr

    grid = grids[spec["grid"]]
    if not isinstance(grid, _LonLatGrid):
        raise ValueError("oracle: age_moments field must lie on a lon-lat grid")
    with xr.open_dataset(spec["file"], mask_and_scale=True) as ds:
        arr = np.asarray(ds[spec["var"]].values)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    lon_c = 0.5 * (grid.lon_edges[:-1] + grid.lon_edges[1:])
    lat_c = 0.5 * (grid.lat_edges[:-1] + grid.lat_edges[1:])
    span = float(grid.lon_edges[-1] - grid.lon_edges[0])
    full_turn = abs(span - 360.0) <= 1e-6 * 360.0
    return arr, lon_c, lat_c, full_turn


def _oracle_bilinear_point(data2d: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray,
                           full_turn: bool, lon: float, lat: float) -> float:
    """Bilinear interpolation on cell centres with periodic full-turn seam."""
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return math.nan
    c0 = float(lon_c[0])
    k = math.floor((lon - c0) / 360.0)
    ls = lon - 360.0 * k
    if ls < c0:
        ls += 360.0
    if lat < float(lat_c[0]) or lat > float(lat_c[-1]):
        return math.nan
    nlat, nlon = lat_c.size, lon_c.size
    j = min(int(np.searchsorted(lat_c, lat, side="right")) - 1, nlat - 2)
    ty = (lat - float(lat_c[j])) / (float(lat_c[j + 1]) - float(lat_c[j]))
    if ls > float(lon_c[-1]):
        if not full_turn:
            return math.nan
        i = nlon - 1
        i1 = 0
        tx = (ls - float(lon_c[-1])) / ((c0 + 360.0) - float(lon_c[-1]))
    else:
        i = min(int(np.searchsorted(lon_c, ls, side="right")) - 1, nlon - 2)
        i1 = i + 1
        tx = (ls - float(lon_c[i])) / (float(lon_c[i1]) - float(lon_c[i]))
    f00 = float(data2d[j, i])
    f10 = float(data2d[j, i1])
    f01 = float(data2d[j + 1, i])
    f11 = float(data2d[j + 1, i1])
    if math.isnan(f00) or math.isnan(f10) or math.isnan(f01) or math.isnan(f11):
        return math.nan
    return (1.0 - ty) * ((1.0 - tx) * f00 + tx * f10) + ty * ((1.0 - tx) * f01 + tx * f11)


class _OracleReference:
    """Velocity reference loaded independently for ``age_moments``."""

    def __init__(self, spec: dict, grids: Dict[str, Any], depth_bins: Dict[str, _DepthBins],
                 q_u: Tuple[float, float, int], q_v: Tuple[float, float, int]) -> None:
        import xarray as xr

        self.grid = grids[spec["grid"]]
        self.dbins = depth_bins[spec["depth_bins"]] if spec.get("depth_bins") else None
        with xr.open_dataset(spec["file"], mask_and_scale=True) as ds:
            u_raw = np.asarray(ds[spec["u"]].values, dtype=np.float64)
            v_raw = np.asarray(ds[spec["v"]].values, dtype=np.float64)
        if isinstance(self.grid, _HealpixGrid):
            if self.dbins is None:
                u_2d = u_raw[self.grid.pixel][None, :]
                v_2d = v_raw[self.grid.pixel][None, :]
            else:
                u_2d = u_raw[:, self.grid.pixel]
                v_2d = v_raw[:, self.grid.pixel]
        else:
            if self.dbins is None:
                u_2d = u_raw.reshape(1, -1)
                v_2d = v_raw.reshape(1, -1)
            else:
                u_2d = u_raw.reshape(u_raw.shape[0], -1)
                v_2d = v_raw.reshape(v_raw.shape[0], -1)
        n_lay, n_cells = u_2d.shape
        self.iu = np.zeros((n_lay, n_cells), dtype=np.int64)
        self.iv = np.zeros((n_lay, n_cells), dtype=np.int64)
        self.ok = np.zeros((n_lay, n_cells), dtype=bool)
        for lay in range(n_lay):
            for c in range(n_cells):
                iu, fu, bu = _oracle_int_sample(float(u_2d[lay, c]), q_u[0], q_u[2])
                iv, fv, bv = _oracle_int_sample(float(v_2d[lay, c]), q_v[0], q_v[2])
                if fu and fv and not bu and not bv:
                    self.iu[lay, c] = iu
                    self.iv[lay, c] = iv
                    self.ok[lay, c] = True

    def at(self, lon: float, lat: float, z: float) -> Tuple[int, int, bool]:
        c = self.grid.cell_of(lon, lat)
        lay = self.dbins.index(z) if self.dbins is not None else 0
        if c < 0 or lay < 0 or not self.ok[lay, c]:
            return 0, 0, False
        return int(self.iu[lay, c]), int(self.iv[lay, c]), True


def _oracle_regions(
    it: dict,
    *,
    steps: dict,
    clock: _Clock,
    labels: Dict[str, _Labels],
    age_bins: Dict[str, _AgeBins],
    win_list: List[Tuple[int, float, float]],
    window_index,
    age_index,
    cohort: Optional[np.ndarray],
    n_cohorts: int,
    group_idx: Optional[np.ndarray],
    group_values: Optional[np.ndarray],
    hash_class: Optional[np.ndarray],
    n_classes: int,
    r_all: np.ndarray,
    wq: Optional[np.ndarray],
    particle_offset: int,
    samples: Optional[Sequence[dict]],
    dense: dict,
    coords: dict,
    rows: dict,
    tables: dict,
    item_coords: Dict[str, np.ndarray],
    expiry: bool = False,
) -> None:
    """Whole-track oracle for a ``regions`` item.

    Reconstructs every stay of every ``(particle, layer)`` as a maximal
    contiguous run of equal non-negative labels in the sequence
    ``[release instant, step end 1, ..., step end N]`` (not a step-by-step
    state machine), then derives every dense array, coordinate, table and
    canonical event row from those runs.
    """
    name = it["name"]
    by = list(it.get("by", ()))
    weighted = bool(it.get("weighted", False))
    first_entries_on = bool(it.get("first_entries", True))
    fe_range = it.get("first_entry_ages_days")
    fe_lo = float(fe_range[0]) * 86400.0 if fe_range is not None else None
    fe_hi = float(fe_range[1]) * 86400.0 if fe_range is not None else None
    dur_name = it.get("duration_bins")
    dur_bins = age_bins[dur_name] if dur_name is not None else None
    per_particle = bool(it.get("per_particle", False))
    log = bool(it.get("log", False))
    log_props = list(it.get("log_properties", ())) if log else []
    sample_map = _index_sample_dump(samples) if log_props else {}

    lab = labels[it["labels"]]
    sl_cfg = it.get("source_labels")
    if sl_cfg is None:
        src_lab, src_layer = lab, 0
    elif isinstance(sl_cfg, str):
        src_lab, src_layer = labels[sl_cfg], 0
    else:
        src_lab = labels[sl_cfg["labels"]]
        src_layer = 0 if sl_cfg.get("layer") is None else int(sl_cfg["layer"])

    n_steps, n_part = steps["status1"].shape
    n_layers, n_labels = lab.n_layers, lab.n_labels
    n_regions = n_layers * n_labels
    n_src_labels = src_lab.n_labels
    n_sources = n_src_labels + 3
    src_none = n_src_labels
    src_released = n_src_labels + 1
    src_resuspended = n_src_labels + 2

    # Coordinates
    item_coords["region_layer"] = np.array(
        [l_idx for l_idx in range(n_layers) for _ in range(n_labels)], dtype=np.int32)
    item_coords["region_label"] = np.array(
        [v for _ in range(n_layers) for v in range(n_labels)], dtype=np.int32)
    reg_names = ([lab.names[v] for _ in range(n_layers) for v in range(n_labels)]
                 if lab.names is not None
                 else [str(v) for _ in range(n_layers) for v in range(n_labels)])
    item_coords["region_name"] = np.array(reg_names)
    item_coords["source_label"] = np.array(
        list(range(n_src_labels)) + [-1, -2, -3], dtype=np.int32)
    src_base_names = (list(src_lab.names) if src_lab.names is not None
                      else [str(s) for s in range(n_src_labels)])
    item_coords["source_name"] = np.array(src_base_names + list(_REGION_SPECIAL_SOURCES))
    causes = _REGION_CAUSES + (("expired",) if expiry else ())
    item_coords["cause"] = np.array(list(causes))
    if dur_bins is not None:
        item_coords["duration_lo_days"] = np.arange(dur_bins.n, dtype=np.float64) * dur_bins.width_days
        item_coords["duration_hi_days"] = (np.arange(dur_bins.n, dtype=np.float64) + 1) * dur_bins.width_days

    by_sizes: List[Tuple[str, int]] = []
    for key in by:
        if key == "cohort":
            by_sizes.append(("cohort", n_cohorts))
        elif key == "window":
            by_sizes.append(("window", len(win_list)))
        elif key == "age":
            by_sizes.append(("age", age_bins[it["age_bins"]].n))
        elif key == "group":
            by_sizes.append(("group", int(group_values.size)))
        elif key == "class":
            by_sizes.append(("class", n_classes))
        else:
            raise NotImplementedError(f"oracle: regions by key {key!r}")

    by_dims = tuple(d for d, _ in by_sizes)
    by_shape = tuple(n for _, n in by_sizes)

    ent_dims = ("region", "source") + by_dims
    ext_dims = ("region", "cause") + by_dims
    entries = np.zeros((n_regions, n_sources) + by_shape, dtype=np.int64)
    entries_out = np.zeros((n_regions,), dtype=np.int64)
    exits = np.zeros((n_regions, len(causes)) + by_shape, dtype=np.int64)
    exits_out = np.zeros((n_regions,), dtype=np.int64)

    entries_w = np.zeros_like(entries)
    entries_out_w = np.zeros_like(entries_out)
    exits_w = np.zeros_like(exits)
    exits_out_w = np.zeros_like(exits_out)

    if first_entries_on:
        first_entries = np.zeros((n_regions, n_sources) + by_shape, dtype=np.int64)
        first_entries_out = np.zeros((n_regions,), dtype=np.int64)
        first_entries_w = np.zeros_like(first_entries)
        first_entries_out_w = np.zeros_like(first_entries_out)
    if dur_bins is not None:
        stay_dims = ("region", "cause", "duration") + by_dims
        stays = np.zeros((n_regions, len(causes), dur_bins.n) + by_shape, dtype=np.int64)
        stays_out = np.zeros((n_regions,), dtype=np.int64)
        stays_w = np.zeros_like(stays)
        stays_out_w = np.zeros_like(stays_out)

    open_region = np.full((n_part, n_layers), -1, dtype=np.int32)
    open_entry_n = np.full((n_part, n_layers), -1, dtype=np.int64)
    open_source = np.full((n_part, n_layers), -1, dtype=np.int32)

    tab: Dict[str, np.ndarray] = {
        "open_region": open_region,
        "open_entry_n": open_entry_n,
        "open_source": open_source,
    }
    if per_particle:
        for col, dt, fill in _REGION_TABLE_COLUMNS:
            tab[col] = np.full((n_part, n_regions), fill, dtype=dt)

    def by_keys_at(g: int, frac: float, p: int) -> List[int]:
        keys: List[int] = []
        for key in by:
            if key == "cohort":
                keys.append(int(cohort[p]))
            elif key == "window":
                keys.append(window_index(clock.time(g, frac)))
            elif key == "age":
                keys.append(age_index(g, frac, p))
            elif key == "group":
                keys.append(int(group_idx[p]))
            elif key == "class":
                keys.append(int(hash_class[p]))
        return keys

    logged: List[tuple] = []

    for p in range(n_part):
        r = int(r_all[p])
        if r >= n_steps:
            continue
        q = int(wq[p]) if weighted else 0
        # Collect per-step events of particle p across all layers to assign ordinals.
        step_events_by_g: Dict[int, List[Tuple[int, float, int, int, int, Tuple[float, float, float]]]] = {}

        # Precompute the whole-track label sequence for each layer:
        # seq[l][idx] for idx = n - r, n in r .. n_steps (length n_steps - r + 1).
        seq_len = n_steps - r + 1
        seq: List[List[int]] = [[-1] * seq_len for _ in range(n_layers)]
        if int(steps["status0"][r, p]) == ALIVE:
            labs0 = lab.at(float(steps["lon0"][r, p]), float(steps["lat0"][r, p]))
            for l_idx in range(n_layers):
                seq[l_idx][0] = labs0[l_idx]
        for g in range(r, n_steps):
            if int(steps["status1"][g, p]) == ALIVE:
                labs1 = lab.at(float(steps["lon1"][g, p]), float(steps["lat1"][g, p]))
                for l_idx in range(n_layers):
                    seq[l_idx][g + 1 - r] = labs1[l_idx]

        for l_idx in range(n_layers):
            s = seq[l_idx]
            # Partition non-negative values in s into maximal contiguous runs [n_start, n_end].
            runs_by_label: Dict[int, List[dict]] = {}
            idx = 0
            while idx < seq_len:
                v = s[idx]
                if v < 0:
                    idx += 1
                    continue
                start_idx = idx
                while idx + 1 < seq_len and s[idx + 1] == v:
                    idx += 1
                end_idx = idx
                idx += 1

                n_start = r + start_idx
                n_end = r + end_idx
                reg = l_idx * n_labels + v

                # Entry of this run
                if n_start == r:
                    g_ent, frac_ent = r, 0.0
                    s_ent = src_released
                    pos_ent = (float(steps["lon0"][r, p]), float(steps["lat0"][r, p]),
                               float(steps["z0"][r, p]))
                else:
                    g_ent, frac_ent = n_start - 1, 1.0
                    if int(steps["status0"][g_ent, p]) == BEACHED:
                        s_ent = src_resuspended
                    else:
                        sv = src_lab.at(float(steps["lon0"][g_ent, p]),
                                        float(steps["lat0"][g_ent, p]))[src_layer]
                        s_ent = sv if sv >= 0 else src_none
                    pos_ent = (float(steps["lon1"][g_ent, p]), float(steps["lat1"][g_ent, p]),
                               float(steps["z1"][g_ent, p]))

                # Bin entry
                ek = by_keys_at(g_ent, frac_ent, p)
                if any(k < 0 for k in ek):
                    entries_out[reg] += 1
                    entries_out_w[reg] += q
                else:
                    entries[(reg, s_ent) + tuple(ek)] += 1
                    entries_w[(reg, s_ent) + tuple(ek)] += q

                if log:
                    # (layer, frac, order_within_frac, kind, region, code, pos)
                    step_events_by_g.setdefault(g_ent, []).append(
                        (l_idx, frac_ent, 0 if frac_ent == 0.0 else 1, 0, reg, s_ent, pos_ent))

                # Exit of this run (if closed before n_steps) or open stay
                exited = n_end < n_steps
                n_exit = -1
                cause = -1
                if exited:
                    g_ext, frac_ext = n_end, 1.0
                    n_exit = n_end + 1
                    st1 = int(steps["status1"][g_ext, p])
                    if st1 == EXPIRED and not expiry:
                        raise AssertionError(
                            f"oracle: status 5 of particle {p} in a run without expiry")
                    cause = (0 if st1 == ALIVE else 1 if st1 == BEACHED
                             else 3 if st1 == EXPIRED else 2)
                    pos_ext = (float(steps["lon1"][g_ext, p]), float(steps["lat1"][g_ext, p]),
                               float(steps["z1"][g_ext, p]))

                    xk = by_keys_at(g_ext, frac_ext, p)
                    if any(k < 0 for k in xk):
                        exits_out[reg] += 1
                        exits_out_w[reg] += q
                    else:
                        exits[(reg, cause) + tuple(xk)] += 1
                        exits_w[(reg, cause) + tuple(xk)] += q

                    if dur_bins is not None:
                        dur_s = (n_exit - n_start) * clock.dt
                        d_idx = dur_bins.index(dur_s)
                        if d_idx < 0 or any(k < 0 for k in xk):
                            stays_out[reg] += 1
                            stays_out_w[reg] += q
                        else:
                            stays[(reg, cause, d_idx) + tuple(xk)] += 1
                            stays_w[(reg, cause, d_idx) + tuple(xk)] += q

                    if log:
                        step_events_by_g.setdefault(g_ext, []).append(
                            (l_idx, frac_ext, 0, 1, reg, cause, pos_ext))
                else:
                    open_region[p, l_idx] = v
                    open_entry_n[p, l_idx] = n_start
                    open_source[p, l_idx] = s_ent

                runs_by_label.setdefault(v, []).append({
                    "n_entry": n_start, "g_entry": g_ent, "frac_entry": frac_ent,
                    "source": s_ent, "exited": exited, "n_exit": n_exit, "cause": cause,
                })

            # First entries and per-particle table per region of this layer
            for v, runs in runs_by_label.items():
                reg = l_idx * n_labels + v
                if first_entries_on:
                    for run_info in runs:
                        age_s = _age_seconds(run_info["g_entry"], run_info["frac_entry"], r, clock.dt)
                        if fe_lo is None or (fe_lo <= age_s < fe_hi):
                            fk = by_keys_at(run_info["g_entry"], run_info["frac_entry"], p)
                            if any(k < 0 for k in fk):
                                first_entries_out[reg] += 1
                                first_entries_out_w[reg] += q
                            else:
                                first_entries[(reg, run_info["source"]) + tuple(fk)] += 1
                                first_entries_w[(reg, run_info["source"]) + tuple(fk)] += q
                            break

                if per_particle:
                    tab["entries"][p, reg] = len(runs)
                    tab["first_entry_n"][p, reg] = runs[0]["n_entry"]
                    tab["first_source"][p, reg] = runs[0]["source"]
                    if runs[0]["exited"]:
                        tab["first_exit_n"][p, reg] = runs[0]["n_exit"]
                        tab["first_cause"][p, reg] = runs[0]["cause"]
                    tab["last_entry_n"][p, reg] = runs[-1]["n_entry"]
                    exited_runs = [rn for rn in runs if rn["exited"]]
                    if exited_runs:
                        tab["last_exit_n"][p, reg] = exited_runs[-1]["n_exit"]
                    tab["inside"][p, reg] = 0 if runs[-1]["exited"] else 1
                    # Step ends in this region: s[1:] corresponds to g = r .. n_steps - 1.
                    tab["steps_inside"][p, reg] = sum(1 for x in s[1:] if x == v)

        if log:
            for g, evs in step_events_by_g.items():
                # Order within step g: layer, then release entry (frac 0), exit (frac 1, 0), entry (frac 1, 1).
                evs.sort(key=lambda e: (e[0], e[1], e[2]))
                for ordinal, (l_idx, frac, _ord_k, kind, reg, code, pos_xyz) in enumerate(evs):
                    where = "start" if frac == 0.0 else "end"
                    props = tuple(_dump_lookup(sample_map, g, where, prop, p) for prop in log_props)
                    logged.append((
                        particle_offset + p, l_idx, reg, g, frac, ordinal,
                        kind, code, pos_xyz[0], pos_xyz[1], pos_xyz[2],
                    ) + props)

    out_dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {
        "entries": (entries, ent_dims),
        "entries_outside": (entries_out, ("region",)),
        "exits": (exits, ext_dims),
        "exits_outside": (exits_out, ("region",)),
    }
    if weighted:
        out_dense["entries_weight"] = (entries_w, ent_dims)
        out_dense["entries_outside_weight"] = (entries_out_w, ("region",))
        out_dense["exits_weight"] = (exits_w, ext_dims)
        out_dense["exits_outside_weight"] = (exits_out_w, ("region",))
    if first_entries_on:
        out_dense["first_entries"] = (first_entries, ent_dims)
        out_dense["first_entries_outside"] = (first_entries_out, ("region",))
        if weighted:
            out_dense["first_entries_weight"] = (first_entries_w, ent_dims)
            out_dense["first_entries_outside_weight"] = (first_entries_out_w, ("region",))
    if dur_bins is not None:
        out_dense["stays"] = (stays, stay_dims)
        out_dense["stays_outside"] = (stays_out, ("region",))
        if weighted:
            out_dense["stays_weight"] = (stays_w, stay_dims)
            out_dense["stays_outside_weight"] = (stays_out_w, ("region",))

    dense[name] = out_dense
    coords[name] = item_coords
    tables[name] = tab
    if log:
        # Canonical order: (particle, layer, region, g, ordinal) -> indices 0, 1, 2, 3, 5.
        logged.sort(key=lambda row: (row[0], row[1], row[2], row[3], row[5]))
        all_cols = list(_REGION_ROW_COLUMNS) + [(f"prop_{pr}", np.float64) for pr in log_props]
        rows[name] = {c: np.array([row[i] for row in logged], dtype=dt)
                      for i, (c, dt) in enumerate(all_cols)}


def _oracle_age_moments(
    it: dict,
    *,
    section: dict,
    steps: dict,
    clock: _Clock,
    grids: Dict[str, Any],
    depth_bins: Dict[str, _DepthBins],
    age_bins: Dict[str, _AgeBins],
    cohort: Optional[np.ndarray],
    n_cohorts: int,
    group_idx: Optional[np.ndarray],
    group_values: Optional[np.ndarray],
    hash_class: Optional[np.ndarray],
    n_classes: int,
    r_all: np.ndarray,
    wq: Optional[np.ndarray],
    samples: Optional[Sequence[dict]],
    dense: dict,
    coords: dict,
    item_coords: Dict[str, np.ndarray],
    expiry: bool = False,
) -> None:
    """Every-step oracle for an ``age_moments`` item."""
    name = it["name"]
    by = list(it.get("by", ()))
    weighted = bool(it.get("weighted", False))
    has_disp = bool(it.get("displacement", False))
    across_name = it.get("across")
    along_name = it.get("along")
    has_field = across_name is not None
    has_vel = bool(it.get("velocity", False))
    ref_name = it.get("reference")
    has_davis = bool(it.get("davis", False))

    if "ages_days" in it and it["ages_days"] is not None:
        ages_days = [float(a) for a in it["ages_days"]]
    else:
        ab = age_bins[it["age_bins"]]
        ages_days = [ab.width_days * (k + 1) for k in range(ab.n)]
    n_k = [int(round(a * 86400.0 / clock.dt)) for a in ages_days]
    if any(abs(n * clock.dt - a * 86400.0) > 1e-6 * clock.dt for n, a in zip(n_k, ages_days)):
        raise NotImplementedError("oracle: age_moments ages off the step grid")
    n_ages = len(n_k)

    field_names = [fn for fn in (across_name, along_name) if fn is not None]
    quants = _oracle_quantities(section, field_names, has_reference=ref_name is not None)
    sample_map = _index_sample_dump(samples) if has_vel else {}

    n_steps, n_part = steps["status1"].shape
    rlon = steps["release_lon"]
    rlat = steps["release_lat"]

    # Load across / along fields and compute k0, c_r, a_r by plain loops.
    n_entries = 0
    k0 = np.full(n_part, -1, dtype=np.int32)
    c_r = np.full(n_part, np.nan, dtype=np.float64)
    a_r = np.full(n_part, np.nan, dtype=np.float64)
    if has_field:
        ac_data, ac_lon, ac_lat, ac_full = _load_oracle_field(section["fields"][across_name], grids)
        n_entries = int(ac_data.shape[0])
        if along_name is not None:
            al_data, al_lon, al_lat, al_full = _load_oracle_field(section["fields"][along_name], grids)
        for p in range(n_part):
            px, py = float(rlon[p]), float(rlat[p])
            best_k = -1
            best_abs = math.inf
            best_val = math.nan
            for k in range(n_entries):
                val = _oracle_bilinear_point(ac_data[k], ac_lon, ac_lat, ac_full, px, py)
                if math.isfinite(val):
                    av = abs(val)
                    if best_k < 0 or av < best_abs:
                        best_k = k
                        best_abs = av
                        best_val = val
            k0[p] = best_k
            c_r[p] = best_val
            if along_name is not None and best_k >= 0:
                a_r[p] = _oracle_bilinear_point(al_data[best_k], al_lon, al_lat, al_full, px, py)

    # Load velocity reference and compute release velocities u_rel, v_rel.
    ref_obj = None
    if ref_name is not None:
        ref_obj = _OracleReference(
            section["references"][ref_name], grids, depth_bins, quants["u"], quants["v"])

    def vel_int(x_u: float, x_v: float, lon: float, lat: float, z: float
                ) -> Tuple[int, bool, bool, int, bool, bool]:
        if ref_obj is None:
            iu, fu, bu = _oracle_int_sample(x_u, quants["u"][0], quants["u"][2])
            iv, fv, bv = _oracle_int_sample(x_v, quants["v"][0], quants["v"][2])
            return iu, fu, bu, iv, fv, bv
        ru_ref, rv_ref, rok = ref_obj.at(lon, lat, z)
        fu = math.isfinite(x_u) and rok
        fv = math.isfinite(x_v) and rok
        if fu:
            du = float(np.rint(np.float64(x_u) / np.float64(quants["u"][0]))) - float(ru_ref)
            bu = not (abs(du) <= quants["u_eddy"][2])
            iu = 0 if bu else int(du)
        else:
            iu, bu = 0, False
        if fv:
            dv = float(np.rint(np.float64(x_v) / np.float64(quants["v"][0]))) - float(rv_ref)
            bv = not (abs(dv) <= quants["v_eddy"][2])
            iv = 0 if bv else int(dv)
        else:
            iv, bv = 0, False
        return iu, fu, bu, iv, fv, bv

    u_rel = np.full(n_part, _RELEASE_INVALID, dtype=np.int64)
    v_rel = np.full(n_part, _RELEASE_INVALID, dtype=np.int64)
    if has_vel:
        for p in range(n_part):
            r = int(r_all[p])
            if 0 <= r < n_steps and int(steps["status0"][r, p]) == ALIVE:
                xu = _dump_lookup(sample_map, r, "start", "u", p)
                xv = _dump_lookup(sample_map, r, "start", "v", p)
                iu, fu, bu, iv, fv, bv = vel_int(
                    xu, xv, float(steps["lon0"][r, p]), float(steps["lat0"][r, p]),
                    float(steps["z0"][r, p]))
                u_rel[p] = _RELEASE_INVALID if not fu else (_RELEASE_BEYOND if bu else iu)
                v_rel[p] = _RELEASE_INVALID if not fv else (_RELEASE_BEYOND if bv else iv)

    # Dimensions and array allocation
    by_cohort = "cohort" in by
    by_fidx = "field_index" in by
    by_sizes: List[Tuple[str, int]] = []
    for key in by:
        if key == "cohort":
            by_sizes.append(("cohort", n_cohorts))
        elif key == "field_index":
            by_sizes.append(("field_index", n_entries))
        elif key == "group":
            by_sizes.append(("group", int(group_values.size)))
        elif key == "class":
            by_sizes.append(("class", n_classes))
        else:
            raise NotImplementedError(f"oracle: age_moments by key {key!r}")

    by_dims = tuple(d for d, _ in by_sizes)
    by_shape = tuple(n for _, n in by_sizes)
    main_dims = ("moment_age",) + by_dims
    main_shape = (n_ages,) + by_shape
    ended_dims = ("moment_age", "end_state") + by_dims
    end_states = END_STATES_EXPIRY if expiry else END_STATES
    ended_shape = (n_ages, len(end_states)) + by_shape

    count_names: List[str] = []
    sum_names: List[str] = []
    if has_disp:
        count_names += ["n_disp", "invalid_disp", "beyond_disp"]
        sum_names += ["sum_dx", "sum_dy", "sum_dx__dx", "sum_dy__dy", "sum_dx__dy"]
    if has_field:
        count_names += ["n_field", "invalid_field", "beyond_field"]
        sum_names += ["sum_c", "sum_c__c"]
        if along_name is not None:
            sum_names += ["sum_a", "sum_a__a", "sum_a__c"]
    if has_vel:
        count_names += ["n_vel", "invalid_vel", "beyond_vel"]
        sum_names += [
            "sum_ur", "sum_ut", "sum_ur__ur", "sum_ut__ut", "sum_ur__ut",
            "sum_vr", "sum_vt", "sum_vr__vr", "sum_vt__vt", "sum_vr__vt",
            "sum_ur__vt", "sum_vr__ut",
        ]
    if has_davis:
        count_names += ["n_davis", "invalid_davis", "beyond_davis"]
        sum_names += [
            "sum_ut__dx", "sum_ut__dy", "sum_vt__dx", "sum_vt__dy",
            "sum_ur__dx", "sum_ur__dy", "sum_vr__dx", "sum_vr__dy",
            "sum_davis_ut", "sum_davis_vt", "sum_davis_ur", "sum_davis_vr",
            "sum_davis_dx", "sum_davis_dy",
        ]

    arrs: Dict[str, np.ndarray] = {k: np.zeros(main_shape, dtype=np.int64) for k in count_names + sum_names}
    ended = np.zeros(ended_shape, dtype=np.int64)
    no_cohort = np.zeros((n_ages,), dtype=np.int64) if by_cohort else None
    no_field = np.zeros((n_ages,), dtype=np.int64) if by_fidx else None

    if weighted:
        wcounts: Dict[str, np.ndarray] = {f"{k}_weight": np.zeros(main_shape, dtype=np.int64) for k in count_names}
        wsums: Dict[str, np.ndarray] = {f"w{k}": np.zeros(main_shape, dtype=np.int64) for k in sum_names}
        ended_w = np.zeros(ended_shape, dtype=np.int64)
        no_cohort_w = np.zeros((n_ages,), dtype=np.int64) if by_cohort else None
        no_field_w = np.zeros((n_ages,), dtype=np.int64) if by_fidx else None

    def add_count(cname: str, idx: tuple, q: int) -> None:
        arrs[cname][idx] += 1
        if weighted:
            wcounts[f"{cname}_weight"][idx] += q

    def add_sum(sname: str, idx: tuple, val: int, q: int) -> None:
        arrs[sname][idx] += val
        if weighted:
            wsums[f"w{sname}"][idx] += q * val

    # Map step age n_k -> age index k for O(1) lookup.
    step_to_age = {n: k for k, n in enumerate(n_k)}
    turns = np.zeros(n_part, dtype=np.int16)
    coslat = np.cos(np.asarray(rlat, dtype=np.float64) * _DEG2RAD)

    for g in range(n_steps):
        for p in range(n_part):
            s0 = int(steps["status0"][g, p])
            s1 = int(steps["status1"][g, p])
            if has_disp and s0 == ALIVE and s1 in (ALIVE, BEACHED):
                l0 = float(steps["lon0"][g, p])
                l1 = float(steps["lon1"][g, p])
                if math.isfinite(l0) and math.isfinite(l1):
                    dlon = l1 - l0
                    if dlon < -180.0:
                        turns[p] += 1
                    elif dlon > 180.0:
                        turns[p] -= 1

            age_steps = g + 1 - int(r_all[p])
            k = step_to_age.get(age_steps)
            if k is None:
                continue

            q = int(wq[p]) if weighted else 0
            if by_cohort and int(cohort[p]) == -1:
                no_cohort[k] += 1
                if weighted:
                    no_cohort_w[k] += q
                continue
            if by_fidx and int(k0[p]) == -1:
                no_field[k] += 1
                if weighted:
                    no_field_w[k] += q
                continue

            by_vals = tuple(
                int(cohort[p]) if key == "cohort"
                else int(k0[p]) if key == "field_index"
                else int(group_idx[p]) if key == "group"
                else int(hash_class[p])
                for key in by
            )
            if s1 != ALIVE:
                if s1 == BEACHED:
                    es = 0
                elif s1 == OUTSIDE:
                    es = 1
                elif s1 == EXPIRED and expiry:
                    es = 2
                else:
                    raise AssertionError(f"oracle: unexpected status {s1} at age {k}, particle {p}")
                ended[(k, es) + by_vals] += 1
                if weighted:
                    ended_w[(k, es) + by_vals] += q
                continue

            idx = (k,) + by_vals
            lon1 = float(steps["lon1"][g, p])
            lat1 = float(steps["lat1"][g, p])
            z1 = float(steps["z1"][g, p])

            # Displacement block
            disp_fin = disp_bey = False
            i_dx = i_dy = 0
            if has_disp:
                dx = ((lon1 + 360.0 * float(turns[p])) - float(rlon[p])) * float(coslat[p]) * _M_PER_DEG
                dy = (lat1 - float(rlat[p])) * _M_PER_DEG
                i_dx, f_dx, b_dx = _oracle_int_sample(dx, quants["dx"][0], quants["dx"][2])
                i_dy, f_dy, b_dy = _oracle_int_sample(dy, quants["dy"][0], quants["dy"][2])
                disp_fin = f_dx and f_dy
                disp_bey = disp_fin and (b_dx or b_dy)
                if not disp_fin:
                    add_count("invalid_disp", idx, q)
                elif disp_bey:
                    add_count("beyond_disp", idx, q)
                else:
                    add_count("n_disp", idx, q)
                    add_sum("sum_dx", idx, i_dx, q)
                    add_sum("sum_dy", idx, i_dy, q)
                    add_sum("sum_dx__dx", idx, i_dx * i_dx, q)
                    add_sum("sum_dy__dy", idx, i_dy * i_dy, q)
                    add_sum("sum_dx__dy", idx, i_dx * i_dy, q)

            # Field block
            if has_field:
                kp = int(k0[p])
                if kp < 0:
                    c_val = math.nan
                    a_val = math.nan
                else:
                    c_val = _oracle_bilinear_point(ac_data[kp], ac_lon, ac_lat, ac_full, lon1, lat1) - float(c_r[p])
                    a_val = (
                        _oracle_bilinear_point(al_data[kp], al_lon, al_lat, al_full, lon1, lat1) - float(a_r[p])
                        if along_name is not None else 0.0
                    )
                i_c, f_c, b_c = _oracle_int_sample(c_val, quants[across_name][0], quants[across_name][2])
                if along_name is not None:
                    i_a, f_a, b_a = _oracle_int_sample(a_val, quants[along_name][0], quants[along_name][2])
                    fld_fin = f_c and f_a
                    fld_bey = fld_fin and (b_c or b_a)
                else:
                    i_a = 0
                    fld_fin = f_c
                    fld_bey = b_c
                if not fld_fin:
                    add_count("invalid_field", idx, q)
                elif fld_bey:
                    add_count("beyond_field", idx, q)
                else:
                    add_count("n_field", idx, q)
                    add_sum("sum_c", idx, i_c, q)
                    add_sum("sum_c__c", idx, i_c * i_c, q)
                    if along_name is not None:
                        add_sum("sum_a", idx, i_a, q)
                        add_sum("sum_a__a", idx, i_a * i_a, q)
                        add_sum("sum_a__c", idx, i_a * i_c, q)

            # Velocity block
            vel_fin = vel_bey = False
            i_ur = i_vr = i_ut = i_vt = 0
            if has_vel:
                xu = _dump_lookup(sample_map, g, "end", "u", p)
                xv = _dump_lookup(sample_map, g, "end", "v", p)
                i_ut, f_ut, b_ut, i_vt, f_vt, b_vt = vel_int(xu, xv, lon1, lat1, z1)
                ur_p, vr_p = int(u_rel[p]), int(v_rel[p])
                f_ur = ur_p != _RELEASE_INVALID
                f_vr = vr_p != _RELEASE_INVALID
                b_ur = ur_p == _RELEASE_BEYOND
                b_vr = vr_p == _RELEASE_BEYOND
                vel_fin = f_ur and f_vr and f_ut and f_vt
                vel_bey = vel_fin and (b_ur or b_vr or b_ut or b_vt)
                if not vel_fin:
                    add_count("invalid_vel", idx, q)
                elif vel_bey:
                    add_count("beyond_vel", idx, q)
                else:
                    i_ur, i_vr = ur_p, vr_p
                    add_count("n_vel", idx, q)
                    add_sum("sum_ur", idx, i_ur, q)
                    add_sum("sum_ut", idx, i_ut, q)
                    add_sum("sum_ur__ur", idx, i_ur * i_ur, q)
                    add_sum("sum_ut__ut", idx, i_ut * i_ut, q)
                    add_sum("sum_ur__ut", idx, i_ur * i_ut, q)
                    add_sum("sum_vr", idx, i_vr, q)
                    add_sum("sum_vt", idx, i_vt, q)
                    add_sum("sum_vr__vr", idx, i_vr * i_vr, q)
                    add_sum("sum_vt__vt", idx, i_vt * i_vt, q)
                    add_sum("sum_vr__vt", idx, i_vr * i_vt, q)
                    add_sum("sum_ur__vt", idx, i_ur * i_vt, q)
                    add_sum("sum_vr__ut", idx, i_vr * i_ut, q)

            # Davis block
            if has_davis:
                dav_fin = disp_fin and vel_fin
                dav_bey = dav_fin and (disp_bey or vel_bey)
                if not dav_fin:
                    add_count("invalid_davis", idx, q)
                elif dav_bey:
                    add_count("beyond_davis", idx, q)
                else:
                    add_count("n_davis", idx, q)
                    add_sum("sum_ut__dx", idx, i_ut * i_dx, q)
                    add_sum("sum_ut__dy", idx, i_ut * i_dy, q)
                    add_sum("sum_vt__dx", idx, i_vt * i_dx, q)
                    add_sum("sum_vt__dy", idx, i_vt * i_dy, q)
                    add_sum("sum_ur__dx", idx, i_ur * i_dx, q)
                    add_sum("sum_ur__dy", idx, i_ur * i_dy, q)
                    add_sum("sum_vr__dx", idx, i_vr * i_dx, q)
                    add_sum("sum_vr__dy", idx, i_vr * i_dy, q)
                    add_sum("sum_davis_ut", idx, i_ut, q)
                    add_sum("sum_davis_vt", idx, i_vt, q)
                    add_sum("sum_davis_ur", idx, i_ur, q)
                    add_sum("sum_davis_vr", idx, i_vr, q)
                    add_sum("sum_davis_dx", idx, i_dx, q)
                    add_sum("sum_davis_dy", idx, i_dy, q)

    item_coords["ages_days"] = np.array(ages_days, dtype=np.float64)
    item_coords["end_state"] = np.array(list(end_states))
    if by_fidx:
        item_coords["field_index"] = np.arange(n_entries, dtype=np.int32)

    out_dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {
        k: (v, main_dims) for k, v in arrs.items()
    }
    out_dense["ended"] = (ended, ended_dims)
    if by_cohort:
        out_dense["no_cohort"] = (no_cohort, ("moment_age",))
    if by_fidx:
        out_dense["no_field"] = (no_field, ("moment_age",))
    if weighted:
        for k, v in wcounts.items():
            out_dense[k] = (v, main_dims)
        for k, v in wsums.items():
            out_dense[k] = (v, main_dims)
        out_dense["ended_weight"] = (ended_w, ended_dims)
        if by_cohort:
            out_dense["no_cohort_weight"] = (no_cohort_w, ("moment_age",))
        if by_fidx:
            out_dense["no_field_weight"] = (no_field_w, ("moment_age",))

    dense[name] = out_dense
    coords[name] = item_coords


# ---------------------------------------------------------------------------
# Groups and pair_separation oracle
# ---------------------------------------------------------------------------

_PAIR_DEG2RAD = math.pi / 180.0
_PAIR_M_PER_DEG = 111120.0
_PAIR_R_ARC = _PAIR_M_PER_DEG * 180.0 / math.pi
_PAIR_CLOSE_CAUSES = ("beached", "outside")


def _pair_cause(sa: int, sb: int, expiry: bool) -> int:
    """Closure cause of a pair from its members' deciding statuses: 1 outside,
    else (with ``expiry``) 2 expired, else 0 beached."""
    if (sa == EXPIRED or sb == EXPIRED) and not expiry:
        raise AssertionError("oracle: status 5 of a pair member in a run without expiry")
    if sa == OUTSIDE or sb == OUTSIDE:
        return 1
    if sa == EXPIRED or sb == EXPIRED:
        return 2
    return 0

_PAIR_ROW_COLUMNS = (
    ("particle", np.int64),
    ("partner", np.int64),
    ("scale", np.int16),
    ("g", np.int64),
    ("frac", np.float64),
    ("ordinal", np.int32),
    ("tau_valid", np.int8),
)


def _load_oracle_groups(
    spec: Optional[dict],
    *,
    job_id: int,
    particle_offset: int,
    n_part: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load per-particle group indices (int32) and sorted group values (int32)."""
    if spec is None:
        return None, None
    import xarray as xr

    with xr.open_dataset(spec["file"], decode_times=False, mask_and_scale=False) as ds:
        all_vals = np.asarray(ds[spec["var"]].values, dtype=np.int64)
        values = np.unique(all_vals).astype(np.int32)
        part = np.asarray(ds["particle"].values, dtype=np.int64)
        if "job" in ds.variables:
            mask = np.asarray(ds["job"].values, dtype=np.int64) == int(job_id)
            part = part[mask]
            all_vals = all_vals[mask]
    val_to_idx = {int(v): i for i, v in enumerate(values.tolist())}
    idx = np.full(n_part, -1, dtype=np.int32)
    for gp, gv in zip(part.tolist(), all_vals.tolist()):
        loc = gp - int(particle_offset)
        if 0 <= loc < n_part:
            idx[loc] = val_to_idx[gv]
    if np.any(idx < 0):
        raise ValueError("oracle: groups file misses particles in this run's range")
    return idx, values


def _pair_separation(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    """Great-circle separation in metres on the 111 120 m/deg arc sphere."""
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    pa = lat_a * _PAIR_DEG2RAD
    pb = lat_b * _PAIR_DEG2RAD
    sp = math.sin(0.5 * (pb - pa))
    sl = math.sin(0.5 * (w * _PAIR_DEG2RAD))
    h = sp * sp + math.cos(pa) * math.cos(pb) * (sl * sl)
    if h > 1.0:
        h = 1.0
    return 2.0 * _PAIR_R_ARC * math.asin(math.sqrt(h))


def _pair_components(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> Tuple[float, float]:
    """Zonal and meridional separation components (m) for members ``a < b``."""
    w = lon_b - lon_a
    if w >= 180.0:
        w -= 360.0
    elif w < -180.0:
        w += 360.0
    dx = w * math.cos((0.5 * (lat_a + lat_b)) * _PAIR_DEG2RAD) * _PAIR_M_PER_DEG
    dy = (lat_b - lat_a) * _PAIR_M_PER_DEG
    return dx, dy


def _pair_list_from_ids(pair_ids: np.ndarray, *, n_part: int, n_pulses: int) -> List[Tuple[int, int]]:
    """Every pair ``(a, b)`` with ``a < b`` inside each pulse block, by double loop."""
    ids = np.asarray(pair_ids, dtype=np.int64)
    if ids.shape != (n_part,):
        raise ValueError(f"oracle: {ids.size} pair_ids for {n_part} particles")
    if n_pulses < 1 or n_part % n_pulses != 0:
        raise ValueError(f"oracle: n_part={n_part} is not a multiple of n_pulses={n_pulses}")
    block = n_part // n_pulses
    pairs_ab: List[Tuple[int, int]] = []
    for pulse in range(n_pulses):
        base = pulse * block
        end = base + block
        for i in range(base, end):
            cid = int(ids[i])
            if cid <= 0:
                continue
            for j in range(i + 1, end):
                if int(ids[j]) == cid:
                    pairs_ab.append((i, j))
    return pairs_ab


def _oracle_pair_separation(
    it: dict,
    *,
    steps: dict,
    clock: _Clock,
    cohort: Optional[np.ndarray],
    n_cohorts: int,
    group_idx: Optional[np.ndarray],
    group_values: Optional[np.ndarray],
    r_all: np.ndarray,
    quantities: Dict[str, _Quantity],
    beyond_max: str,
    particle_offset: int,
    pair_ids: Optional[np.ndarray],
    n_pulses: int,
    dense: dict,
    coords: dict,
    rows: dict,
    tables: dict,
    item_coords: Dict[str, np.ndarray],
    expiry: bool = False,
) -> None:
    """Every-step oracle for a ``pair_separation`` item.

    Forms pairs by a double loop inside each pulse block, finds each pair's
    active span and closure from its first inactive step, and reconstructs FSLE
    passages per scale as the first passage over the active span.
    """
    if pair_ids is None:
        raise ValueError("oracle: pair_separation requires pair_ids")

    name = it["name"]
    by = list(it.get("by") or ())
    by_cohort = "cohort" in by

    n_steps, n_part = steps["status1"].shape
    pairs_ab = _pair_list_from_ids(pair_ids, n_part=n_part, n_pulses=n_pulses)
    n_pairs = len(pairs_ab)

    by_sizes: List[Tuple[str, int]] = []
    for key in by:
        if key == "cohort":
            by_sizes.append(("cohort", n_cohorts))
        elif key == "group":
            if group_values is None:
                raise ValueError(f"oracle: pair_separation {name!r} uses by 'group' without groups")
            by_sizes.append(("group", int(group_values.size)))
        else:
            raise NotImplementedError(f"oracle: pair_separation by key {key!r}")
    by_dims = tuple(d for d, _ in by_sizes)
    by_shape = tuple(n for _, n in by_sizes)

    ages_raw = it.get("ages_days")
    has_ages = ages_raw is not None
    ages_days: List[float] = []
    n_k: List[int] = []
    if has_ages:
        ages_days = [float(a) for a in ages_raw]
        n_k = [int(round(a * 86400.0 / clock.dt)) for a in ages_days]
        if any(abs(n * clock.dt - a * 86400.0) > 1e-6 * clock.dt
               for n, a in zip(n_k, ages_days)):
            raise NotImplementedError("oracle: pair_separation ages off the step grid")
    n_ages = len(ages_days)

    sep_raw = it.get("separation_bins_km")
    has_hist = sep_raw is not None
    sep_edges_km = np.asarray(sep_raw, dtype=np.float64) if has_hist else np.empty(0, dtype=np.float64)
    sep_edges_m = sep_edges_km * 1000.0
    n_sep = max(sep_edges_km.size - 1, 0)

    has_moments = bool(it.get("moments", False))
    q_sep = quantities["separation"]

    scales_raw = it.get("scales_km")
    has_scales = scales_raw is not None
    scales_km = np.asarray(scales_raw, dtype=np.float64) if has_scales else np.empty(0, dtype=np.float64)
    scales_m = scales_km * 1000.0
    n_scales = int(scales_km.size)

    tau_raw = it.get("tau_bins_days")
    has_tau = tau_raw is not None
    tau_edges_days = np.asarray(tau_raw, dtype=np.float64) if has_tau else np.empty(0, dtype=np.float64)
    tau_edges_s = tau_edges_days * 86400.0
    n_tau = max(tau_edges_days.size - 1, 0)

    log = bool(it.get("log", False))

    # Allocate dense arrays
    if has_ages:
        invalid = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        closed = np.zeros((n_ages, 3 if expiry else 2) + by_shape, dtype=np.int64)
        no_cohort = np.zeros((n_ages,), dtype=np.int64) if by_cohort else None
    if has_hist:
        hist = np.zeros((n_ages, n_sep) + by_shape, dtype=np.int64)
        hist_outside = np.zeros((n_ages,) + by_shape, dtype=np.int64)
    if has_moments:
        n_arr = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        beyond = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        sum_d = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        sum_d__d = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        sum_dx__dx = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        sum_dy__dy = np.zeros((n_ages,) + by_shape, dtype=np.int64)
        sum_dx__dy = np.zeros((n_ages,) + by_shape, dtype=np.int64)
    if has_scales:
        reached = np.zeros((n_scales,) + by_shape, dtype=np.int64)
        completed = np.zeros((n_scales,) + by_shape, dtype=np.int64)
        sum_tau = np.zeros((n_scales,) + by_shape, dtype=np.int64)
        no_cohort_reached = np.zeros((n_scales,), dtype=np.int64) if by_cohort else None
    if has_tau:
        hist_tau = np.zeros((n_scales, n_tau) + by_shape, dtype=np.int64)
        tau_outside = np.zeros((n_scales,) + by_shape, dtype=np.int64)

    # Allocate pair table
    tab_a = np.empty(n_pairs, dtype=np.int64)
    tab_b = np.empty(n_pairs, dtype=np.int64)
    tab_k = np.zeros(n_pairs, dtype=np.int16)
    tab_last_g = np.full(n_pairs, -1, dtype=np.int64)
    tab_last_frac = np.zeros(n_pairs, dtype=np.float64)
    tab_started = np.zeros(n_pairs, dtype=np.uint8)
    tab_closed_n = np.full(n_pairs, -1, dtype=np.int64)
    tab_cause = np.full(n_pairs, -1, dtype=np.int8)

    logged: List[tuple] = []

    for m, (a, b) in enumerate(pairs_ab):
        ga = particle_offset + a
        gb = particle_offset + b
        tab_a[m] = ga
        tab_b[m] = gb

        ra = int(r_all[a])
        rb = int(r_all[b])
        if ra != rb:
            raise ValueError(f"oracle: pair ({ga}, {gb}) has mismatched release steps {ra} vs {rb}")
        r = ra

        coh = -1
        if cohort is not None:
            ca, cb = int(cohort[a]), int(cohort[b])
            if ca != cb:
                raise ValueError(f"oracle: pair ({ga}, {gb}) has mismatched cohorts {ca} vs {cb}")
            coh = ca
        grp = -1
        if group_idx is not None:
            gpa, gpb = int(group_idx[a]), int(group_idx[b])
            if gpa != gpb:
                raise ValueError(f"oracle: pair ({ga}, {gb}) has mismatched groups {gpa} vs {gpb}")
            grp = gpa
        by_vals = tuple(coh if key == "cohort" else grp for key in by)

        if r >= n_steps:
            continue

        tab_started[m] = 1
        s0a_r = int(steps["status0"][r, a])
        s0b_r = int(steps["status0"][r, b])

        if not (s0a_r == ALIVE and s0b_r == ALIVE):
            closed_n = r
            cause = _pair_cause(s0a_r, s0b_r, expiry)
            k0 = 0
            active_steps: List[int] = []
        else:
            k0 = 0
            if has_scales:
                d_rel = _pair_separation(
                    float(steps["lon0"][r, a]), float(steps["lat0"][r, a]),
                    float(steps["lon0"][r, b]), float(steps["lat0"][r, b]),
                )
                for sc in range(n_scales):
                    if float(scales_m[sc]) <= d_rel:
                        k0 += 1

            closed_n = -1
            cause = -1
            g_close = n_steps
            for g in range(r, n_steps):
                s0a = int(steps["status0"][g, a])
                s0b = int(steps["status0"][g, b])
                s1a = int(steps["status1"][g, a])
                s1b = int(steps["status1"][g, b])
                if not (s0a == ALIVE and s0b == ALIVE and s1a == ALIVE and s1b == ALIVE):
                    g_close = g
                    closed_n = g + 1
                    cause = _pair_cause(s1a, s1b, expiry)
                    break
            active_steps = list(range(r, g_close))

        tab_closed_n[m] = closed_n
        tab_cause[m] = cause

        # FSLE: first passage per scale over the active span
        if has_scales:
            span_d: List[Tuple[int, float, float]] = [
                (
                    g,
                    _pair_separation(
                        float(steps["lon0"][g, a]), float(steps["lat0"][g, a]),
                        float(steps["lon0"][g, b]), float(steps["lat0"][g, b]),
                    ),
                    _pair_separation(
                        float(steps["lon1"][g, a]), float(steps["lat1"][g, a]),
                        float(steps["lon1"][g, b]), float(steps["lat1"][g, b]),
                    ),
                )
                for g in active_steps
            ]
            passages: List[Tuple[int, int, float]] = []
            for sc in range(k0, n_scales):
                sm = float(scales_m[sc])
                hit = None
                for g, d0, d1 in span_d:
                    if d1 >= sm:
                        frac = 0.0 if d0 >= sm else (sm - d0) / (d1 - d0)
                        hit = (sc, g, frac)
                        break
                if hit is None:
                    break
                passages.append(hit)

            tab_k[m] = k0 + len(passages)
            if passages:
                tab_last_g[m] = passages[-1][1]
                tab_last_frac[m] = passages[-1][2]

            for idx_p, (sc, g_sc, frac_sc) in enumerate(passages):
                valid = idx_p > 0
                if by_cohort and coh == -1:
                    no_cohort_reached[sc] += 1
                else:
                    reached[(sc,) + by_vals] += 1
                    if valid:
                        _prev_sc, prev_g, prev_frac = passages[idx_p - 1]
                        tau = (float(g_sc - prev_g) + (frac_sc - prev_frac)) * clock.dt
                        completed[(sc - 1,) + by_vals] += 1
                        sum_tau[(sc - 1,) + by_vals] += int(np.rint(np.float64(tau)))
                        if has_tau:
                            t_bin = int(np.searchsorted(tau_edges_s, tau, side="right")) - 1
                            if 0 <= t_bin < n_tau:
                                hist_tau[(sc - 1, t_bin) + by_vals] += 1
                            else:
                                tau_outside[(sc - 1,) + by_vals] += 1

            if log and passages:
                by_g: Dict[int, List[Tuple[float, int, int]]] = {}
                for idx_p, (sc, g_sc, frac_sc) in enumerate(passages):
                    by_g.setdefault(g_sc, []).append((frac_sc, sc, 1 if idx_p > 0 else 0))
                for g_sc in sorted(by_g):
                    evs = sorted(by_g[g_sc], key=lambda e: (e[0], e[1]))
                    for ordinal, (frac_sc, sc, tv) in enumerate(evs):
                        logged.append((ga, gb, sc, g_sc, frac_sc, ordinal, tv))
        else:
            tab_k[m] = 0

        # Ages block
        if has_ages:
            for j, age_step in enumerate(n_k):
                g_age = r + age_step - 1
                if g_age < 0 or g_age >= n_steps:
                    continue
                if by_cohort and coh == -1:
                    no_cohort[j] += 1
                    continue
                if closed_n >= 0 and closed_n <= g_age + 1:
                    closed[(j, cause) + by_vals] += 1
                    continue
                la = float(steps["lon1"][g_age, a])
                pha = float(steps["lat1"][g_age, a])
                lb = float(steps["lon1"][g_age, b])
                phb = float(steps["lat1"][g_age, b])
                d = _pair_separation(la, pha, lb, phb)
                if not math.isfinite(d):
                    invalid[(j,) + by_vals] += 1
                    continue
                if has_hist:
                    s_bin = int(np.searchsorted(sep_edges_m, d, side="right")) - 1
                    if 0 <= s_bin < n_sep:
                        hist[(j, s_bin) + by_vals] += 1
                    else:
                        hist_outside[(j,) + by_vals] += 1
                if has_moments:
                    dx, dy = _pair_components(la, pha, lb, phb)
                    id_v, fd, bd = q_sep.integer_sample(d)
                    idx_v, fdx, bdx = q_sep.integer_sample(dx)
                    idy_v, fdy, bdy = q_sep.integer_sample(dy)
                    if not (fd and fdx and fdy):
                        invalid[(j,) + by_vals] += 1
                    elif bd or bdx or bdy:
                        if beyond_max == "refuse":
                            raise ValueError(
                                f"oracle: {name} separation beyond max at step {g_age} "
                                f"for pair ({ga}, {gb})"
                            )
                        beyond[(j,) + by_vals] += 1
                    else:
                        idx_t = (j,) + by_vals
                        n_arr[idx_t] += 1
                        sum_d[idx_t] += id_v
                        sum_d__d[idx_t] += id_v * id_v
                        sum_dx__dx[idx_t] += idx_v * idx_v
                        sum_dy__dy[idx_t] += idy_v * idy_v
                        sum_dx__dy[idx_t] += idx_v * idy_v

    # Coordinates
    if has_ages:
        item_coords["ages_days"] = np.array(ages_days, dtype=np.float64)
        item_coords["cause"] = np.array(_PAIR_CLOSE_CAUSES + (("expired",) if expiry else ()))
    if has_hist:
        item_coords["separation_lo_km"] = sep_edges_km[:-1].copy()
        item_coords["separation_hi_km"] = sep_edges_km[1:].copy()
    if has_scales:
        item_coords["scale_km"] = scales_km.copy()
    if has_tau:
        item_coords["tau_lo_days"] = tau_edges_days[:-1].copy()
        item_coords["tau_hi_days"] = tau_edges_days[1:].copy()

    # Dense outputs
    out_dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {}
    if has_hist:
        out_dense["hist"] = (hist, ("pair_age", "separation") + by_dims)
        out_dense["hist_outside"] = (hist_outside, ("pair_age",) + by_dims)
    if has_moments:
        age_dims = ("pair_age",) + by_dims
        out_dense["n"] = (n_arr, age_dims)
        out_dense["beyond"] = (beyond, age_dims)
        out_dense["sum_d"] = (sum_d, age_dims)
        out_dense["sum_d__d"] = (sum_d__d, age_dims)
        out_dense["sum_dx__dx"] = (sum_dx__dx, age_dims)
        out_dense["sum_dy__dy"] = (sum_dy__dy, age_dims)
        out_dense["sum_dx__dy"] = (sum_dx__dy, age_dims)
    if has_ages:
        out_dense["invalid"] = (invalid, ("pair_age",) + by_dims)
        out_dense["closed"] = (closed, ("pair_age", "cause") + by_dims)
        if by_cohort:
            out_dense["no_cohort"] = (no_cohort, ("pair_age",))
    if has_scales:
        scale_dims = ("scale",) + by_dims
        out_dense["reached"] = (reached, scale_dims)
        out_dense["completed"] = (completed, scale_dims)
        out_dense["sum_tau"] = (sum_tau, scale_dims)
        if by_cohort:
            out_dense["no_cohort_reached"] = (no_cohort_reached, ("scale",))
    if has_tau:
        out_dense["hist_tau"] = (hist_tau, ("scale", "tau_bin") + by_dims)
        out_dense["tau_outside"] = (tau_outside, ("scale",) + by_dims)

    dense[name] = out_dense
    coords[name] = item_coords
    tables[name] = {
        "a": tab_a,
        "b": tab_b,
        "k": tab_k,
        "last_g": tab_last_g,
        "last_frac": tab_last_frac,
        "started": tab_started,
        "closed_n": tab_closed_n,
        "cause": tab_cause,
    }
    if log:
        logged.sort(key=lambda row: (row[0], row[1], row[3], row[5]))
        rows[name] = {
            c: np.array([row[i] for row in logged], dtype=dt)
            for i, (c, dt) in enumerate(_PAIR_ROW_COLUMNS)
        }


# ---------------------------------------------------------------------------
# End record and along_path oracle
# ---------------------------------------------------------------------------

def _oracle_end_record(steps: dict, reason: Optional[np.ndarray], *,
                       expiry: bool = False) -> Dict[str, np.ndarray]:
    """Per-particle end record by definition: the last transition that stands."""
    n_steps, n_part = steps["status1"].shape
    end_n = np.full(n_part, -1, dtype=np.int64)
    end_status = np.zeros(n_part, dtype=np.int8)
    end_reason = np.zeros(n_part, dtype=np.int8) if reason is not None else None
    end_lon = np.full(n_part, np.nan, dtype=np.float64)
    end_lat = np.full(n_part, np.nan, dtype=np.float64)
    end_z = np.full(n_part, np.nan, dtype=np.float64)
    resusp = np.zeros(n_part, dtype=np.int32)

    for p in range(n_part):
        r = int(steps["release_step"][p])
        events: List[tuple] = []
        n_resusp = 0
        for g in range(n_steps):
            s0 = int(steps["status0"][g, p])
            s1 = int(steps["status1"][g, p])
            if g == r and s0 in (BEACHED, OUTSIDE):
                events.append((
                    "end", r, 1 if s0 == BEACHED else 2, 0,
                    float(steps["lon0"][g, p]),
                    float(steps["lat0"][g, p]),
                    float(steps["z0"][g, p]),
                ))
            if s0 == ALIVE and s1 in (BEACHED, OUTSIDE):
                rc = int(reason[g, p]) if reason is not None else 0
                events.append((
                    "end", g + 1, 1 if s1 == BEACHED else 2, rc,
                    float(steps["lon1"][g, p]),
                    float(steps["lat1"][g, p]),
                    float(steps["z1"][g, p]),
                ))
            elif s0 == BEACHED and s1 == ALIVE:
                n_resusp += 1
                events.append(("clear",))
            if s0 in (ALIVE, BEACHED) and s1 == EXPIRED:
                if not expiry:
                    raise AssertionError(
                        f"oracle: status 5 of particle {p} in a run without expiry")
                rc = int(reason[g, p]) if reason is not None else 0
                events.append((
                    "end", g + 1, 3, rc,
                    float(steps["lon1"][g, p]),
                    float(steps["lat1"][g, p]),
                    float(steps["z1"][g, p]),
                ))
        resusp[p] = n_resusp
        if events and events[-1][0] == "end":
            _, en, es, er, elon, elat, ez = events[-1]
            end_n[p] = en
            end_status[p] = es
            if end_reason is not None:
                end_reason[p] = er
            end_lon[p] = elon
            end_lat[p] = elat
            end_z[p] = ez

    out: Dict[str, np.ndarray] = {
        "end_n": end_n,
        "end_status": end_status,
        "end_lon": end_lon,
        "end_lat": end_lat,
        "end_z": end_z,
        "resuspensions": resusp,
    }
    if end_reason is not None:
        out["end_reason"] = end_reason
    return out


def _oracle_along_path(
    it: dict,
    *,
    steps: dict,
    clock: _Clock,
    three_d: bool,
    labels: Dict[str, _Labels],
    fields: Dict[str, _Field],
    r_all: np.ndarray,
    sample_idx: _SampleIndex,
    tables: dict,
) -> None:
    """Per-particle oracle for an ``along_path`` table-only item."""
    name = it["name"]
    n_steps, n_part = steps["status1"].shape
    tab: Dict[str, np.ndarray] = {}

    if bool(it.get("path_length", False)):
        path_m = np.zeros(n_part, dtype=np.float64)
        path_v = np.zeros(n_part, dtype=np.float64) if three_d else None
        for p in range(n_part):
            pm = 0.0
            pv = 0.0
            for g in range(n_steps):
                if int(steps["status0"][g, p]) == ALIVE and bool(steps["moved"][g, p]):
                    lon0 = float(steps["lon0"][g, p])
                    lat0 = float(steps["lat0"][g, p])
                    z0 = float(steps["z0"][g, p])
                    lon1 = float(steps["lon1"][g, p])
                    lat1 = float(steps["lat1"][g, p])
                    z1 = float(steps["z1"][g, p])
                    c = math.cos(math.radians(0.5 * (lat0 + lat1)))
                    dx = wrap180(lon1 - lon0) * c * _M_PER_DEG
                    dy = (lat1 - lat0) * _M_PER_DEG
                    d = math.sqrt(dx * dx + dy * dy)
                    pm = pm + d
                    if three_d:
                        pv = pv + abs(z1 - z0)
            path_m[p] = pm
            if path_v is not None:
                path_v[p] = pv
        tab["path_m"] = path_m
        if path_v is not None:
            tab["path_vertical_m"] = path_v

    for q in (it.get("extrema") or ()):
        mn_arr = np.full(n_part, np.nan, dtype=np.float64)
        mx_arr = np.full(n_part, np.nan, dtype=np.float64)
        mn_n_arr = np.full(n_part, -1, dtype=np.int64)
        mx_n_arr = np.full(n_part, -1, dtype=np.int64)
        is_field = q in fields
        fld = fields[q] if is_field else None
        for p in range(n_part):
            r = int(steps["release_step"][p])
            mn = math.nan
            mx = math.nan
            mn_n = -1
            mx_n = -1
            for g in range(n_steps):
                if g == r and int(steps["status0"][g, p]) == ALIVE:
                    if q == "z":
                        x = float(steps["z0"][g, p])
                    elif is_field:
                        x = fld.at(0, float(steps["lon0"][g, p]), float(steps["lat0"][g, p]))
                    else:
                        x = sample_idx.get(q, "start", g, p)
                    if not math.isnan(x):
                        if math.isnan(mn) or x < mn:
                            mn = x
                            mn_n = r
                        if math.isnan(mx) or x > mx:
                            mx = x
                            mx_n = r
                if int(steps["status1"][g, p]) == ALIVE:
                    if q == "z":
                        x = float(steps["z1"][g, p])
                    elif is_field:
                        x = fld.at(0, float(steps["lon1"][g, p]), float(steps["lat1"][g, p]))
                    else:
                        x = sample_idx.get(q, "end", g, p)
                    if not math.isnan(x):
                        if math.isnan(mn) or x < mn:
                            mn = x
                            mn_n = g + 1
                        if math.isnan(mx) or x > mx:
                            mx = x
                            mx_n = g + 1
            mn_arr[p] = mn
            mx_arr[p] = mx
            mn_n_arr[p] = mn_n
            mx_n_arr[p] = mx_n
        tab[f"min_{q}"] = mn_arr
        tab[f"max_{q}"] = mx_arr
        tab[f"min_n_{q}"] = mn_n_arr
        tab[f"max_n_{q}"] = mx_n_arr

    exp_cfg = it.get("exposure")
    if exp_cfg is not None:
        lab = labels[exp_cfg["labels"]]
        layer = 0 if exp_cfg.get("layer") is None else int(exp_cfg["layer"])
        decays = [float(lam) for lam in exp_cfg["decay_per_day"]]
        n_reg = lab.n_labels
        n_dec = len(decays)
        exp_arr = np.zeros((n_part, n_reg, n_dec), dtype=np.float64)
        dt = float(clock.dt)
        for p in range(n_part):
            r = int(r_all[p])
            for g in range(n_steps):
                if int(steps["status1"][g, p]) != ALIVE:
                    continue
                lbl = lab.at(float(steps["lon1"][g, p]), float(steps["lat1"][g, p]))[layer]
                if lbl < 0:
                    continue
                n = g + 1
                a = float(n - r) * dt / 86400.0
                for d_i, lam in enumerate(decays):
                    term = math.exp(-(lam * a)) * dt
                    exp_arr[p, lbl, d_i] = exp_arr[p, lbl, d_i] + term
        tab["exposure_s"] = exp_arr
        tab["region"] = np.arange(n_reg, dtype=np.int32)
        if lab.names is not None:
            tab["region_name"] = np.array(lab.names)
        tab["decay_per_day"] = np.array(decays, dtype=np.float64)

    sc_cfg = it.get("surface_contact")
    if sc_cfg is not None:
        z0c = float(sc_cfg["depth"]) if sc_cfg.get("depth") is not None else None
        mld_var = str(sc_cfg["mld"]) if sc_cfg.get("mld") is not None else None
        first_n = np.full(n_part, -1, dtype=np.int64)
        last_n = np.full(n_part, -1, dtype=np.int64)
        entries = np.zeros(n_part, dtype=np.int32)
        in_layer = np.zeros(n_part, dtype=np.int64)
        for p in range(n_part):
            r = int(steps["release_step"][p])
            contact_ns: List[int] = []
            n_end_in = 0
            for g in range(n_steps):
                if g == r and int(steps["status0"][g, p]) == ALIVE:
                    zv = float(steps["z0"][g, p])
                    lim = z0c if z0c is not None else sample_idx.get(mld_var, "start", g, p)
                    if zv <= lim:
                        contact_ns.append(r)
                if int(steps["status1"][g, p]) == ALIVE:
                    zv = float(steps["z1"][g, p])
                    lim = z0c if z0c is not None else sample_idx.get(mld_var, "end", g, p)
                    if zv <= lim:
                        contact_ns.append(g + 1)
                        n_end_in += 1
            in_layer[p] = n_end_in
            if contact_ns:
                first_n[p] = contact_ns[0]
                last_n[p] = contact_ns[-1]
                runs = 1
                for k in range(1, len(contact_ns)):
                    if contact_ns[k] != contact_ns[k - 1] + 1:
                        runs += 1
                entries[p] = runs
        tab["first_contact_n"] = first_n
        tab["last_contact_n"] = last_n
        tab["contact_entries"] = entries
        tab["steps_in_layer"] = in_layer

    tables[name] = tab


# ---------------------------------------------------------------------------
# Face transports: edge counts, the crossed lines, the walk
# ---------------------------------------------------------------------------

#: The face families of a ``face_transports`` item, in their stored order.
FACE_FAMILY_NAMES = ("east", "north", "down")


class FaceGeometry:
    """The lines of a lon-lat grid (and optionally depth edges) as counts.

    The count of a coordinate is the number of grid lines at or below it.
    Longitude counts are unbounded: a full-turn grid has ``nlon`` lines per
    turn (its last edge is the first edge of the next turn), a regional grid
    its ``nlon + 1`` edges (the stretch from its last edge to its first edge
    one turn on is one column outside the grid).  Line ``l`` of the
    longitude family is edge ``l mod M`` of turn ``l div M``.
    """

    def __init__(self, grid: _LonLatGrid, depth_edges: Optional[Sequence[float]]) -> None:
        self.lon_edges = [float(x) for x in grid.lon_edges]
        self.lat_edges = [float(x) for x in grid.lat_edges]
        self.nlon = int(grid.nlon)
        self.nlat = int(grid.nlat)
        self.full_turn = bool(grid.full_turn)
        self.M = self.nlon if self.full_turn else self.nlon + 1
        self.depth_edges = (None if depth_edges is None
                            else [float(x) for x in depth_edges])
        self.nd = 0 if depth_edges is None else len(self.depth_edges) - 1

    @staticmethod
    def _count(edges: Sequence[float], x: float) -> int:
        """The number of edges at or below ``x`` (bisection)."""
        lo, hi = 0, len(edges)
        while lo < hi:
            mid = (lo + hi) // 2
            if edges[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def lon_count(self, lon: float) -> int:
        """The unbounded longitude count of ``lon`` in its own branch."""
        e0 = self.lon_edges[0]
        k = math.floor((lon - e0) / 360.0)
        lon_s = lon - 360.0 * k
        if lon_s < e0:
            lon_s = lon_s + 360.0
            k = k - 1
        c = self._count(self.lon_edges, lon_s)
        if self.full_turn and c > self.nlon:
            c = self.nlon
        return c + self.M * k

    def lat_count(self, lat: float) -> int:
        return self._count(self.lat_edges, lat)

    def depth_count(self, z: float) -> int:
        return self._count(self.depth_edges, z)

    def line_lon(self, line: int) -> float:
        """The lifted longitude of longitude line ``line``."""
        return self.lon_edges[line % self.M] + 360.0 * (line // self.M)

    def column(self, count: int) -> int:
        i = (count - 1) % self.M
        return i if i < self.nlon else -1

    def row(self, count: int) -> int:
        return count - 1 if 1 <= count <= self.nlat else -1

    def depth_bin(self, count: int) -> int:
        if self.depth_edges is None:
            return 0
        return count - 1 if 1 <= count <= self.nd else -1

    def end_cell(self, lon: float, lat: float, z: float) -> Tuple[int, int, int]:
        """``(column, row, depth bin)`` of a point by its counts (-1 outside or
        not finite; depth bin 0 without depth edges)."""
        if not (math.isfinite(lon) and math.isfinite(lat)):
            return -1, -1, -1
        col = self.column(self.lon_count(lon))
        row = self.row(self.lat_count(lat))
        if self.depth_edges is None:
            return col, row, 0
        if not math.isfinite(z):
            return col, row, -1
        return col, row, self.depth_bin(self.depth_count(z))


def _face_frac(num: float, den: float) -> float:
    """``num / den`` clipped as a crossing fraction: 0 for a zero
    denominator, a quotient that is not finite or not above 0; 1 above 1."""
    if den == 0.0:
        return 0.0
    q = num / den
    if not math.isfinite(q) or not q > 0.0:
        return 0.0
    return q if q <= 1.0 else 1.0


def face_step_events(geom: FaceGeometry, lon0: float, lat0: float, z0: float,
                     lon1: float, lat1: float, z1: float) -> List[dict]:
    """The face events of one step, in walk order.

    Every grid line between the counts of the two step ends is crossed once,
    with sign +1 toward the larger coordinate in step order; the lines are
    ordered by ``(frac, family, line)`` (family 0 longitude, 1 latitude,
    2 depth); the walk starts at the counts of the step start and moves the
    count of a crossed line's family by its sign, so the transverse indices
    of each face are those of the cell the walk is in.

    Returns
    -------
    list of dict
        ``family`` (0, 1, 2), ``line`` (unbounded for longitude), ``sign``,
        ``frac``, ``walk_bin`` (the depth bin the walk is in; 0 without depth
        edges, -1 outside the bins) and ``index``: the face's indices in its
        family's own dims (east ``(row, edge)``, north ``(edge, column)``,
        down ``(edge, row, column)``), or None when a transverse index lies
        outside the grid.  Empty when an input is not finite.
    """
    use_depth = geom.depth_edges is not None
    vals = (lon0, lat0, lon1, lat1) + ((z0, z1) if use_depth else ())
    if not all(math.isfinite(v) for v in vals):
        return []
    dlon = wrap180(lon1 - lon0)
    n = int(np.rint((dlon - (lon1 - lon0)) / 360.0))
    c0 = geom.lon_count(lon0)
    c1 = geom.lon_count(lon1) + geom.M * n
    r0, r1 = geom.lat_count(lat0), geom.lat_count(lat1)
    if use_depth:
        d0, d1 = geom.depth_count(z0), geom.depth_count(z1)
    else:
        d0 = d1 = 0
    lines: List[Tuple[float, int, int, int]] = []
    for family, a, b in ((0, c0, c1), (1, r0, r1), (2, d0, d1)):
        if a == b:
            continue
        sign = 1 if b > a else -1
        for line in range(min(a, b), max(a, b)):
            if family == 0:
                frac = _face_frac(geom.line_lon(line) - lon0, dlon)
            elif family == 1:
                frac = _face_frac(geom.lat_edges[line] - lat0, lat1 - lat0)
            else:
                frac = _face_frac(geom.depth_edges[line] - z0, z1 - z0)
            lines.append((frac, family, line, sign))
    lines.sort(key=lambda t: (t[0], t[1], t[2]))
    out: List[dict] = []
    I, J, D = c0, r0, d0
    for frac, family, line, sign in lines:
        j = geom.row(J)
        i = geom.column(I)
        dbin = geom.depth_bin(D)
        if family == 0:
            index = None if j < 0 else (j, line % geom.M)
            I += sign
        elif family == 1:
            index = None if i < 0 else (line, i)
            J += sign
        else:
            index = None if (i < 0 or j < 0) else (line, j, i)
            D += sign
        out.append({"family": family, "line": line, "sign": sign, "frac": frac,
                    "walk_bin": dbin, "index": index})
    return out


def _face_eligible(steps: dict, g: int, p: int) -> bool:
    """An event step: a pre-step ALIVE particle that moved and ends ALIVE,
    BEACHED or EXPIRED."""
    return (int(steps["status0"][g, p]) == ALIVE
            and int(steps["status1"][g, p]) in (ALIVE, BEACHED, EXPIRED)
            and bool(steps["moved"][g, p]))


def _scalar_bin(edges: Sequence[float], x: float) -> int:
    """The half-open bin of ``x`` among ``edges``; -1 outside or not finite."""
    if not math.isfinite(x) or not (x >= edges[0]) or x >= edges[-1]:
        return -1
    k = 0
    while not (edges[k] <= x < edges[k + 1]):
        k += 1
    return k


def _oracle_face_transports(
    it: dict,
    *,
    steps: dict,
    clock: _Clock,
    grids: Dict[str, Any],
    depth_bins: Dict[str, _DepthBins],
    win_list: List[Tuple[int, float, float]],
    window_index,
    cohort: Optional[np.ndarray],
    n_cohorts: int,
    group_idx: Optional[np.ndarray],
    group_values: Optional[np.ndarray],
    hash_class: Optional[np.ndarray],
    n_classes: int,
    wq: Optional[np.ndarray],
    sample_idx: _SampleIndex,
    dense: dict,
    coords: dict,
    item_coords: Dict[str, np.ndarray],
) -> None:
    """Every dense array of a ``face_transports`` item from the every-step view.

    The signed count of a face adds ``sign of the walk x run direction`` per
    crossing (positive toward larger longitude, latitude and depth in
    physical time); its weight twin the particle's integer weight with that
    sign.  A crossing of a listed family without a face -- a transverse index
    outside the grid, a vertical bin of -1 for an east or north face of an
    item with a vertical axis, or a ``by`` key of -1 -- adds 1 to ``outside``
    at the family's position among the listed families, and the absolute
    weight to its twin.  The walk takes depth edges exactly when ``down`` is
    listed; the vertical bin of a horizontal face is the walk's depth bin
    with ``down``, the depth bin of the depth interpolated at ``frac``
    without it, or the bin of the scalar interpolated at ``frac`` between
    its step-start and step-end samples.
    """
    name = it["name"]
    n_steps, n_part = steps["status1"].shape
    grid = grids[it["grid"]]
    if not isinstance(grid, _LonLatGrid):
        raise ValueError(f"oracle: face_transports item {name!r} needs a lon-lat grid")
    listed = list(it.get("faces") or ("east", "north"))
    faces = [f for f in FACE_FAMILY_NAMES if f in listed]
    vertical = it.get("vertical")
    by = list(it.get("by") or ())
    weighted = bool(it.get("weighted", False))
    with_down = "down" in faces
    dbins: Optional[_DepthBins] = None
    var_name: Optional[str] = None
    var_edges: Optional[List[float]] = None
    if vertical is not None:
        if "depth_bins" in vertical:
            dbins = depth_bins[vertical["depth_bins"]]
        else:
            var_name = str(vertical["variable"])
            var_edges = [float(x) for x in vertical["edges"]]
    if with_down and dbins is None:
        raise ValueError(f"oracle: item {name!r}: down needs vertical.depth_bins")
    geom = FaceGeometry(grid, dbins.edges if with_down else None)
    n_v = None if vertical is None else (dbins.n if dbins is not None else len(var_edges) - 1)

    by_sizes: List[Tuple[str, int]] = []
    for key in by:
        if key == "window":
            by_sizes.append(("window", len(win_list)))
        elif key == "cohort":
            by_sizes.append(("cohort", n_cohorts))
        elif key == "group":
            by_sizes.append(("group", int(group_values.size)))
        elif key == "class":
            by_sizes.append(("class", n_classes))
        else:
            raise NotImplementedError(f"oracle: by key {key!r} of a face_transports item")
    by_dims = tuple(d for d, _ in by_sizes)
    by_shape = tuple(n for _, n in by_sizes)
    v_dims = ("vertical",) if n_v is not None else ()
    v_shape = (n_v,) if n_v is not None else ()
    own = {
        "east": (("lat", "lon_edge"), (geom.nlat, geom.M)),
        "north": (("lat_edge", "lon"), (geom.nlat + 1, geom.nlon)),
        "down": (("depth_edge", "lat", "lon"), (geom.nd + 1, geom.nlat, geom.nlon)),
    }
    arrays: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {}
    for f in faces:
        dims, shape = own[f]
        if f == "down":
            full_dims, full_shape = by_dims + dims, by_shape + shape
        else:
            full_dims, full_shape = by_dims + v_dims + dims, by_shape + v_shape + shape
        arrays[f] = (np.zeros(full_shape, dtype=np.int64), full_dims)
        arrays[f + "_weight"] = (np.zeros(full_shape, dtype=np.int64), full_dims)
    outside = np.zeros(len(faces), dtype=np.int64)
    outside_w = np.zeros(len(faces), dtype=np.int64)
    position = {f: k for k, f in enumerate(faces)}
    family_name = {0: "east", 1: "north", 2: "down"}

    for g in range(n_steps):
        for p in range(n_part):
            if not _face_eligible(steps, g, p):
                continue
            lon0, lat0, z0 = (float(steps[k][g, p]) for k in ("lon0", "lat0", "z0"))
            lon1, lat1, z1 = (float(steps[k][g, p]) for k in ("lon1", "lat1", "z1"))
            evs = [e for e in face_step_events(geom, lon0, lat0, z0, lon1, lat1, z1)
                   if family_name[e["family"]] in position]
            if not evs:
                continue
            q = int(wq[p]) if weighted else 0
            x0 = x1 = math.nan
            if var_name is not None and any(e["family"] < 2 for e in evs):
                x0 = sample_idx.get(var_name, "start", g, p)
                x1 = sample_idx.get(var_name, "end", g, p)
            for e in evs:
                fam = family_name[e["family"]]
                frac = e["frac"]
                keys: List[int] = []
                for key in by:
                    if key == "window":
                        keys.append(window_index(clock.time(g, frac)))
                    elif key == "cohort":
                        keys.append(int(cohort[p]))
                    elif key == "group":
                        keys.append(int(group_idx[p]))
                    elif key == "class":
                        keys.append(int(hash_class[p]))
                vbin: Optional[int] = None
                if fam != "down" and n_v is not None:
                    if with_down:
                        vbin = int(e["walk_bin"])
                    elif dbins is not None:
                        vbin = dbins.index(_event_property(z0, z1, frac))
                    else:
                        vbin = _scalar_bin(var_edges, _event_property(x0, x1, frac))
                no_face = (any(k < 0 for k in keys) or e["index"] is None
                           or (vbin is not None and vbin < 0))
                s = int(e["sign"]) * clock.direction
                if no_face:
                    outside[position[fam]] += 1
                    outside_w[position[fam]] += abs(q)
                    continue
                at = tuple(keys) + ((vbin,) if vbin is not None else ()) + tuple(e["index"])
                arrays[fam][0][at] += s
                arrays[fam + "_weight"][0][at] += s * q

    out: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {}
    for f in faces:
        out[f] = arrays[f]
        if weighted:
            out[f + "_weight"] = arrays[f + "_weight"]
    out["outside"] = (outside, ("face",))
    if weighted:
        out["outside_weight"] = (outside_w, ("face",))
    dense[name] = out

    c = dict(item_coords)
    lon_e = np.asarray(grid.lon_edges, dtype=np.float64)
    lat_e = np.asarray(grid.lat_edges, dtype=np.float64)
    c["lat"] = 0.5 * (lat_e[:-1] + lat_e[1:])
    c["lon"] = 0.5 * (lon_e[:-1] + lon_e[1:])
    c["lat_edge"] = lat_e.copy()
    c["lon_edge"] = lon_e[:geom.M].copy()
    if with_down:
        c["depth_edge"] = np.asarray(dbins.edges, dtype=np.float64).copy()
    if n_v is not None:
        e_v = (np.asarray(dbins.edges, dtype=np.float64) if dbins is not None
               else np.asarray(var_edges, dtype=np.float64))
        c["vertical_lo"] = e_v[:-1].copy()
        c["vertical_hi"] = e_v[1:].copy()
    c["face"] = np.array(faces)
    coords[name] = c


# ---------------------------------------------------------------------------
# field_excursions: intervals on one side of a level, from the every-step view
# ---------------------------------------------------------------------------

#: Begin kinds and end causes of an interval, in the order of the item's dims.
EXCURSION_BEGINS = ("crossing", "start")
EXCURSION_ENDS = ("crossing", "gap", "beached", "outside")
EXCURSION_ENDS_EXPIRY = EXCURSION_ENDS + ("expired",)


def _oracle_field_excursions(it: dict, *, steps: dict, clock: _Clock,
                             fields: Dict[str, _Field], labels: Dict[str, _Labels],
                             dbins: Optional[_DepthBins], ages: Optional[_AgeBins],
                             win_list: list, window_index, age_index,
                             cohort: Optional[np.ndarray], n_cohorts: int,
                             group_idx: Optional[np.ndarray],
                             group_values: Optional[np.ndarray],
                             hash_class: Optional[np.ndarray], n_classes: int,
                             q_of, weighted: bool, expiry: bool,
                             store_values: Optional[Dict[str, np.ndarray]],
                             dense: dict, coords: dict, item_coords: dict) -> None:
    """One ``field_excursions`` item.

    For each particle, entry and level an interval is the time on one side of
    the level, opened and closed in this order inside step g: a release
    (pre-step ALIVE at the release step) with a finite F0 begins one at
    ``(g, 0)`` (begin ``start``); a gap (a crossing-eligible step with F0
    finite and F1 not, or a release with F0 not finite) ends the open one at
    ``(g, 0)``; each level crossing in travel order ends the open one at
    ``(g, frac)`` and begins one there on the side moved to (begin
    ``crossing``), and a pass of ``level + s D_j`` away from the level raises
    the open interval's largest offset index to j; a step from ALIVE to
    BEACHED, OUTSIDE or EXPIRED ends the open one at ``(g, 1)``; otherwise an
    after_gap (crossing-eligible, F0 not finite, F1 finite) or a resuspension
    (BEACHED to ALIVE, F1 finite) begins one at ``(g, 1)``.  An ended
    interval lasts ``elapsed(begin, end) * dt`` with the end ``(g + 1, 0)``
    for the three closures; its duration bin is ``searchsorted(edges * 86400,
    duration, "right") - 1``.  It is binned with its side, the release side
    (the side at the release position), the label at its begin, the depth at
    its end, the window and age of its end instant (a closure at ``(g, 1)``)
    and the particle's cohort, class and group; a key outside its bins sends
    it to ``intervals_outside``.  Intervals open at the last step are not
    counted.
    """
    name = it["name"]
    by = list(it.get("by") or ())
    fld = fields[it["field"]]
    n_entries = fld.n_entries
    levels = [float(lv) for lv in it.get("levels", [0.0])]
    n_levels = len(levels)
    offsets = [float(d) for d in it["offsets"]]
    sv = store_values.get(name) if store_values is not None else None
    ls = _LevelSets(levels, offsets, store_values=sv)
    edges_days = [float(x) for x in it["duration_edges_days"]]
    edges_s = np.asarray(edges_days, dtype=np.float64) * 86400.0
    n_dur = len(edges_days) - 1
    ends = EXCURSION_ENDS_EXPIRY if expiry else EXCURSION_ENDS
    end_idx = {c: i for i, c in enumerate(ends)}
    label_per_entry = bool(it.get("label_per_entry", False))
    lab = labels[it["labels"]] if "label" in by else None
    if lab is not None and not label_per_entry and lab.n_layers != 1:
        raise ValueError(f"oracle: {name}: a label set of several layers without label_per_entry")
    dt = clock.dt

    sizes: List[Tuple[str, int]] = []
    for key in by:
        sizes.append((key, {
            "field": n_entries, "level": n_levels, "side": 2, "release_side": 2,
            "label": lab.n_labels if lab is not None else 0,
            "depth": dbins.n if dbins is not None else 0, "window": len(win_list),
            "cohort": n_cohorts, "age": ages.n if ages is not None else 0,
            "group": int(group_values.size) if group_values is not None else 0,
            "class": n_classes,
        }[key]))
    sizes += [("begin", len(EXCURSION_BEGINS)), ("end", len(ends)), ("duration", n_dur),
              ("offset", len(offsets) + 1)]
    dims = tuple(d for d, _ in sizes)
    shape = tuple(n for _, n in sizes)
    counts = np.zeros(shape, dtype=np.int64)
    weights = np.zeros(shape, dtype=np.int64)
    outside = np.zeros((), dtype=np.int64)
    outside_w = np.zeros((), dtype=np.int64)

    def side_of(f: float, k: int) -> int:
        return 1 if f >= levels[k] else 0

    def label_at(pt: Tuple[float, float, float], e: int) -> int:
        if lab is None:
            return 0
        vals = lab.at(pt[0], pt[1])
        return int(vals[e] if label_per_entry else vals[0])

    def close(p: int, e: int, k: int, iv: dict, cause: str, g: int, frac: float,
              pt: Tuple[float, float, float], rel_side: int) -> None:
        nonlocal outside, outside_w
        if cause in ("crossing", "gap"):
            eg, ef = g, frac
        else:
            eg, ef = g + 1, 0.0
        dur = _elapsed(iv["g"], iv["frac"], eg, ef) * dt
        j = int(np.searchsorted(edges_s, dur, side="right")) - 1
        keys: List[int] = []
        for key in by:
            if key == "field":
                keys.append(e)
            elif key == "level":
                keys.append(k)
            elif key == "side":
                keys.append(iv["side"])
            elif key == "release_side":
                keys.append(rel_side)
            elif key == "label":
                keys.append(iv["label"])
            elif key == "depth":
                keys.append(dbins.index(pt[2]))
            elif key == "window":
                keys.append(window_index(clock.time(g, frac)))
            elif key == "age":
                keys.append(age_index(g, frac, p))
            elif key == "cohort":
                keys.append(int(cohort[p]))
            elif key == "group":
                keys.append(int(group_idx[p]))
            elif key == "class":
                keys.append(int(hash_class[p]))
        q = q_of(p)
        if any(kv < 0 for kv in keys) or not 0 <= j < n_dur:
            outside[()] += 1
            outside_w[()] += q
            return
        idx = tuple(keys) + (EXCURSION_BEGINS.index(iv["kind"]), end_idx[cause], j,
                             iv["max_pass"])
        counts[idx] += 1
        weights[idx] += q

    n_steps, n_part = steps["status1"].shape
    for p in range(n_part):
        r_step = int(steps["release_step"][p])
        rel_side = [[(side_of(fv, k) if math.isfinite(fv) else -1) for k in range(n_levels)]
                    for fv in (fld.at(e, float(steps["release_lon"][p]),
                                      float(steps["release_lat"][p]))
                               for e in range(n_entries))]
        open_iv: List[List[Optional[dict]]] = [[None] * n_levels for _ in range(n_entries)]
        for g in range(n_steps):
            s0 = int(steps["status0"][g, p])
            s1 = int(steps["status1"][g, p])
            mv = bool(steps["moved"][g, p])
            p0 = (float(steps["lon0"][g, p]), float(steps["lat0"][g, p]), float(steps["z0"][g, p]))
            p1 = (float(steps["lon1"][g, p]), float(steps["lat1"][g, p]), float(steps["z1"][g, p]))
            eligible = s0 == ALIVE and s1 in (ALIVE, BEACHED, EXPIRED) and mv
            release = g == r_step and s0 == ALIVE
            for e in range(n_entries):
                cur = open_iv[e]
                f0 = fld.at(e, p0[0], p0[1])
                f1 = fld.at(e, p1[0], p1[1])
                fin0, fin1 = math.isfinite(f0), math.isfinite(f1)

                def end_all(cause: str, frac: float, pt: Tuple[float, float, float]) -> None:
                    for k in range(n_levels):
                        if cur[k] is not None:
                            close(p, e, k, cur[k], cause, g, frac, pt, rel_side[e][k])
                            cur[k] = None

                def begin_all(frac: float, f: float, pt: Tuple[float, float, float]) -> None:
                    lab_v = label_at(pt, e)
                    for k in range(n_levels):
                        cur[k] = {"g": g, "frac": frac, "kind": "start", "side": side_of(f, k),
                                  "label": lab_v, "max_pass": 0}

                # 1. release
                if release and fin0:
                    begin_all(0.0, f0, p0)
                # 2. gap
                if (eligible and fin0 and not fin1) or (release and not fin0):
                    end_all("gap", 0.0, p0)
                # 3. level crossings and passes in travel order
                if eligible and fin0 and fin1:
                    b0 = _band_of(ls.values, f0)
                    b1 = _band_of(ls.values, f1)
                    if b0 != b1:
                        rising = b1 > b0
                        j_seq = range(b0, b1) if rising else range(b0 - 1, b1 - 1, -1)
                        for j_v in j_seq:
                            c_val = float(ls.values[j_v])
                            frac = (c_val - f0) / (f1 - f0)
                            frac = 0.0 if frac <= 0.0 else (1.0 if frac >= 1.0 else frac)
                            pt = _endpoint_or_interior(frac, p0, p1)
                            for k, sign, off in ls.by_value[j_v]:
                                if sign == 0:
                                    if cur[k] is not None:
                                        close(p, e, k, cur[k], "crossing", g, frac, pt,
                                              rel_side[e][k])
                                    cur[k] = {"g": g, "frac": frac, "kind": "crossing",
                                              "side": 1 if rising else 0,
                                              "label": label_at(pt, e), "max_pass": 0}
                                elif ((sign > 0) == rising) and cur[k] is not None:
                                    cur[k]["max_pass"] = max(cur[k]["max_pass"],
                                                             offsets.index(off) + 1)
                # 4. stranding, leaving, expiry
                if s0 == ALIVE and s1 in (BEACHED, OUTSIDE, EXPIRED):
                    if s1 == EXPIRED and not expiry:
                        raise AssertionError(f"oracle: status 5 of particle {p} without expiry")
                    end_all({BEACHED: "beached", OUTSIDE: "outside", EXPIRED: "expired"}[s1],
                            1.0, p1)
                # 5. after a gap or a resuspension
                elif (eligible and not fin0 and fin1) or (s0 == BEACHED and s1 == ALIVE and fin1):
                    begin_all(1.0, f1, p1)

    arrs: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]] = {
        "intervals": (counts, dims), "intervals_outside": (outside, ())}
    if weighted:
        arrs["intervals_weight"] = (weights, dims)
        arrs["intervals_outside_weight"] = (outside_w, ())
    c = dict(item_coords)
    c["field"] = np.arange(n_entries, dtype=np.int16)
    c["level"] = np.array(levels, dtype=np.float64)
    c["level_value"] = ls.level_value.copy()
    c["begin"] = np.array(list(EXCURSION_BEGINS))
    c["end"] = np.array(list(ends))
    c["duration_lo_days"] = np.array(edges_days[:-1], dtype=np.float64)
    c["duration_hi_days"] = np.array(edges_days[1:], dtype=np.float64)
    c["offset_lo"] = np.array([0.0] + offsets, dtype=np.float64)
    c["offset_hi"] = np.array(offsets + [math.inf], dtype=np.float64)
    for key in ("side", "release_side"):
        if key in by:
            c[key] = np.array(["below", "above"])
    if lab is not None:
        c["label"] = np.arange(lab.n_labels)
        if lab.names is not None:
            c["label_name"] = np.array(lab.names)
    dense[name] = arrs
    coords[name] = c


# ---------------------------------------------------------------------------
# Excursion intervals of a field_events stream, with their begin and end points
# ---------------------------------------------------------------------------

#: Status row kinds of a ``field_events`` stream (the codes of its ``kind`` column).
_STATUS_KIND_CODES = {"release": 0, "gap": 1, "after_gap": 2, "resuspended": 3,
                      "beached": 4, "outside": 5, "expired": 6}


def excursion_rows_with_positions(result: Any, item: str, level: int,
                                  field: int = 0) -> Dict[str, np.ndarray]:
    """Every ended interval of one level of a ``field_events`` item with
    ``values`` and ``status`` streams, with the positions of its begin and end.

    The intervals are those of ``analysis.excursions`` with ``home = 1`` and
    ``home = -1`` (together every interval of the level), without the ones
    still open when the store ends.  The begin and end points are joined from
    the item's own rows by ``(particle, g, frac)``: the ``values`` row of the
    level's value for a level crossing, the ``status`` row of the begin kind
    (``release``, ``after_gap``, ``resuspended``) or of the end (``gap``,
    ``beached``, ``outside``, ``expired``) otherwise.

    Returns
    -------
    dict
        1-D arrays, one entry per interval: ``particle``, ``side`` (0 below,
        1 at or above), ``begin`` (0 at a level crossing, 1 at a start),
        ``begin_kind``, ``end_kind``, ``begin_g``, ``begin_frac``, ``end_g``,
        ``end_frac``, ``duration_s``, ``max_offset``, ``begin_lon``,
        ``begin_lat``, ``begin_z``, ``end_lon``, ``end_lat``, ``end_z`` and
        ``release_value`` (the field at the particle's release row, NaN
        without one).
    """
    from kelp.statistics import analysis

    parts = [analysis.excursions(result, item, level, home=h, field=field) for h in (1, -1)]
    ex = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keep = ex["end_kind"] != "open"
    ex = {k: v[keep] for k, v in ex.items()}
    lv = int(np.asarray(result.items[item].coords["level_value"].values)[level])

    def _rows(stream: str) -> Dict[str, np.ndarray]:
        blocks = list(result.rows(item, stream=stream))
        if not blocks:
            return {}
        out = {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}
        sel = out["field"] == field
        return {c: v[sel] for c, v in out.items()}

    vals = _rows("values")
    stat = _rows("status")
    at_value: Dict[Tuple[int, int, float], Tuple[float, float, float]] = {}
    if vals:
        for p, g, f, v, lo, la, z in zip(vals["particle"].tolist(), vals["g"].tolist(),
                                         vals["frac"].tolist(), vals["value"].tolist(),
                                         vals["lon"].tolist(), vals["lat"].tolist(),
                                         vals["z"].tolist()):
            if int(v) == lv:
                at_value[(int(p), int(g), float(f))] = (lo, la, z)
    at_status: Dict[Tuple[int, int, float, int], Tuple[float, float, float]] = {}
    release_value: Dict[int, float] = {}
    if stat:
        for p, g, f, k, lo, la, z, v in zip(stat["particle"].tolist(), stat["g"].tolist(),
                                            stat["frac"].tolist(), stat["kind"].tolist(),
                                            stat["lon"].tolist(), stat["lat"].tolist(),
                                            stat["z"].tolist(), stat["value"].tolist()):
            at_status[(int(p), int(g), float(f), int(k))] = (lo, la, z)
            if int(k) == _STATUS_KIND_CODES["release"]:
                release_value[int(p)] = float(v)

    n = int(ex["particle"].size)
    pts = {k: np.empty(n, dtype=np.float64) for k in
           ("begin_lon", "begin_lat", "begin_z", "end_lon", "end_lat", "end_z")}
    rel = np.full(n, np.nan, dtype=np.float64)
    for j in range(n):
        p = int(ex["particle"][j])
        bk, ek = str(ex["begin_kind"][j]), str(ex["end_kind"][j])
        bg, bf = int(ex["begin_g"][j]), float(ex["begin_frac"][j])
        eg, ef = int(ex["end_g"][j]), float(ex["end_frac"][j])
        b = (at_value[(p, bg, bf)] if bk == "crossing"
             else at_status[(p, bg, bf, _STATUS_KIND_CODES[bk])])
        e = (at_value[(p, eg, ef)] if ek == "crossing"
             else at_status[(p, eg, ef, _STATUS_KIND_CODES[ek])])
        pts["begin_lon"][j], pts["begin_lat"][j], pts["begin_z"][j] = b
        pts["end_lon"][j], pts["end_lat"][j], pts["end_z"][j] = e
        rel[j] = release_value.get(p, np.nan)
    offsets = sorted({float(x) for x in np.asarray(
        result.items[item].coords["pair_offset"].values) if float(x) > 0.0})
    off_bin = np.array([0 if m == 0.0 else offsets.index(float(m)) + 1
                        for m in ex["max_offset"].tolist()], dtype=np.int64)
    out: Dict[str, np.ndarray] = {
        "particle": ex["particle"],
        "side": np.where(ex["side"] > 0, 1, 0).astype(np.int64),
        "begin": np.where(ex["begin_kind"] == "crossing", 0, 1).astype(np.int64),
        "begin_kind": ex["begin_kind"], "end_kind": ex["end_kind"],
        "begin_g": ex["begin_g"], "begin_frac": ex["begin_frac"],
        "end_g": ex["end_g"], "end_frac": ex["end_frac"],
        "duration_s": ex["duration_s"], "max_offset": ex["max_offset"],
        "offset_bin": off_bin, "release_value": rel,
    }
    out.update(pts)
    return out
