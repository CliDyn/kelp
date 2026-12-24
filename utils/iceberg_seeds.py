#!/usr/bin/env python3
"""Seeds from the trajectory store of an iceberg run: the pieces that broke off, or the meltwater.

An iceberg run (``modules.iceberg``) counts the mass that leaves each berg, but follows the bergs
only.  This tool turns the counted masses into the seed file of a next run over the same dates:

- ``fragments``: one seed per berg and record in which pieces broke off (``berg_calved``), with
  the sizes of a piece, ``3 l`` by ``l``, in columns 7 to 9 and the number of pieces in column 10:
  the bergs of a second iceberg run;
- ``meltwater``: water particles of ``--mass`` kg each where the bergs melted: from the base at the
  depth of the draft (``berg_melt_basal``), from the sides at half the draft (``berg_melt_side``),
  from the erosion by waves at the surface (``berg_melt_erosion``): a run without the module.

Both write the mass of a seed in kg in the fifth column, for ``statistics.weights``.

**The mass is exact.**  A store holds whole numbers of a quantum (``mass_quantum_kg``), and the tool
works with these integers: for each store and source it prints ``in the store = in seeds + not
placed``.  The loss of a berg since its release is cut into portions of ``--mass`` and a lighter
rest, and each of them is released at the record in which half of it is lost: so a portion is on
average neither early nor late.  "Not placed" is, for ``fragments``, the loss of a berg that no
record shows with a size.  ``meltwater`` also compares the mass that broke off with the mass that
the runs of the fragments released, and prints how much is still ice at the last record.

**The clock.**  A record is the end of a step, and a seed starts at the record in which its loss
shows, at the position of the berg there: so times are known to the interval between records.
``--start`` is the instant at which the next run starts, in the calendar of the store: with temporal
interpolation its ``time.start_date``; without it, on time means, the middle of its first averaging
window (12:00 for daily means).  ``--dt`` is its ``numerics.dt``.  A seed that is released in the
last step or later never moves: the tool prints the smallest ``time.n_steps``.

**Sizes.**  A berg that melted out has no size in its last record; the one of the record before is
taken.  Pieces of a berg thinner than 1 m are made 1 m thick, the least the module accepts; column
10 carries the mass, so it does not change.  The next run gives each fragment the mass counted here
if it has the ``rho_berg`` and the ``mass_quantum_kg`` of the store; the header of the seed file
names them.

Several stores can be given (the shards of a run; the bergs and their fragments for ``meltwater``).
A run continued with ``--resume`` is one store; of a chain with a store per segment, join the
segments first (``docs/io_and_time/output.md``, section 5.7).

Usage::

    python utils/iceberg_seeds.py fragments bergs.zarr --output fragments.dat \\
        --start 2018-01-01 --dt 21600
    python utils/iceberg_seeds.py meltwater bergs.zarr fragments.zarr --output water.dat \\
        --start 2018-01-01 --dt 3600 --mass 1.0e+9
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cftime
import numpy as np
import xarray as xr

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from kelp.core.release import STEP_GRID_REL_BAND, parse_iso_date  # noqa: E402
from kelp.modules.iceberg import SIZE_RANGES, fragment_length  # noqa: E402

TOOL = "iceberg_seeds"
#: the most values of one variable in memory
BLOCK_VALUES = 20_000_000
MAX_PARTICLES = 2_000_000
#: the least thickness of a berg that the module accepts, m
THIN = SIZE_RANGES["thickness_m"][0]
#: the sources of the meltwater: the variable, and the depth as a part of the draft
SOURCES = {"base": ("berg_melt_basal", 1.0), "side": ("berg_melt_side", 0.5),
           "waves": ("berg_melt_erosion", 0.0)}


def _fail(key, problem: str, valid: str) -> None:
    raise ValueError(f"{key}: {problem}; valid: {valid}")


# ---------------------------------------------------------------------------
# A store
# ---------------------------------------------------------------------------

class Store:
    """The trajectory store of an iceberg run, NetCDF or Zarr, read in blocks of bergs.

    Attributes
    ----------
    path : Path
    attrs : dict
        The global attributes.
    quantum : float
        The mass quantum, kg.
    times : ndarray
        The records in seconds of the store's own time axis (``units``, ``calendar``).
    """

    def __init__(self, path, needs: Sequence[str]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            _fail(self.path, "no such store", "the trajectory output of an iceberg run")
        kw = {"engine": "zarr", "consolidated": False} if self.path.suffix == ".zarr" else {}
        self._ds = xr.open_dataset(self.path, decode_times=False, mask_and_scale=False,
                                   decode_coords=False, **kw)
        self.attrs: Dict[str, Any] = dict(self._ds.attrs)
        if "iceberg_mass_quantum_kg" not in self.attrs:
            _fail(self.path, "not the store of an iceberg run (no attribute "
                  "iceberg_mass_quantum_kg)", "the trajectory output of a run with modules.iceberg")
        self.quantum = float(self.attrs["iceberg_mass_quantum_kg"])
        for name in needs:
            if name not in self._ds:
                _fail(self.path, f"no variable {name}" + (
                    ": the bergs of this run do not break up" if name == "berg_calved" else ""),
                    "a run with modules.iceberg.breakup" if name == "berg_calved"
                    else "the trajectory output as the run wrote it")
        time = self._ds["time"]
        self.units, self.calendar = str(time.attrs.get("units")), time.attrs.get("calendar")
        if " since " not in self.units:
            _fail(self.path, f"its time has no calendar epoch (units {self.units!r})",
                  "a run on forcing with dates")
        self.times = np.asarray(time.values, dtype=np.float64)
        if self.times.size == 0:
            _fail(self.path, "no record", "a run with at least one record")
        if not (np.diff(self.times) > 0.0).all():
            _fail(self.path, "its time does not increase", "the store of a forward run, its "
                  "segments joined in order")
        self._released = np.asarray(self._ds["release_time"].values, dtype=np.float64)
        #: the start of the run: a record is the end of an interval (None: one record)
        self.begin = 2.0 * self.times[0] - self.times[1] if self.times.size > 1 else None

    def lost(self, name: str) -> int:
        """The quanta of the cumulative ``name`` over all bergs, with those that reached their
        maximum age before the last record; 0 without it."""
        if name not in self:
            return 0
        return sum(int(a[name][:, -1].sum()) for _here, a in self.blocks((name,)))

    def released(self) -> int:
        """The quanta of the bergs that are in a record: ``berg_q0`` also holds those released in
        the steps after the last record."""
        q0 = np.maximum(self._ds["berg_q0"].values, 0)
        return int(q0[self._released < self.times[-1]].sum())

    def ice(self) -> int:
        """The quanta that are still ice in the last record of each berg."""
        return self.released() - sum(self.lost(name) for name in (
            "berg_calved", *(variable for variable, _part in SOURCES.values())))

    def __contains__(self, name: str) -> bool:
        return name in self._ds

    def date(self, seconds: float) -> str:
        """An instant of the store's time axis as an ISO date."""
        return cftime.num2date(float(seconds), self.units, calendar=self.calendar).isoformat()

    def blocks(self, names: Sequence[str]) -> Iterator[Tuple[slice, Dict[str, np.ndarray]]]:
        """Blocks of bergs: their slice and the variables ``names`` as ``(bergs, records)``, at
        most :data:`BLOCK_VALUES` values each and whole chunks where these are smaller.  The
        cumulative masses (integers) come through :func:`cumulative`."""
        n_bergs = self._released.size
        rows = max(BLOCK_VALUES // self.times.size, 1)
        encoding = self._ds[names[0]].encoding
        chunk = (encoding.get("chunks") or encoding.get("chunksizes") or (1,))[0]
        rows -= rows % chunk if rows >= chunk else 0
        for first in range(0, n_bergs, rows):
            here = slice(first, min(first + rows, n_bergs))
            out = {}
            for name in names:
                var = self._ds[name]
                raw = var[here].values
                if raw.dtype.kind == "i":
                    raw = cumulative(raw, int(var.attrs["_FillValue"]))
                    self._check_begin(here, name, raw)
                out[name] = raw
            yield here, out

    def _check_begin(self, here: slice, name: str, total: np.ndarray) -> None:
        """Refuses a later segment of a chain: a berg on its way for more than one interval before
        the first record, with losses that the records before hold."""
        if self.times.size < 2:
            return
        interval = self.times[1] - self.times[0]
        before = self.times[0] - self._released[here] > interval * (1.0 + STEP_GRID_REL_BAND)
        bad = np.flatnonzero(before & (total[:, 0] > 0))
        if bad.size:
            berg = here.start + int(bad[0])
            _fail(self.path, f"the later part of a run: berg {berg} was released on "
                  f"{self.date(self._released[berg])}, and its first record, "
                  f"{self.date(self.times[0])}, already holds losses ({name}) of the records "
                  "before", "the whole run in one store (join the segments along time)")


def _start_seconds(store: Store, start: str) -> float:
    """``start`` on the time axis of the store; a date its calendar does not have is refused."""
    when = parse_iso_date(start, key="--start")
    try:
        return float(cftime.date2num(cftime.datetime(*when, calendar=store.calendar), store.units,
                                     calendar=store.calendar))
    except ValueError as exc:
        _fail("--start", f"{start} is not a date of the calendar {store.calendar} of {store.path} "
              f"({exc})", "the instant at which the next run starts")


def release_seconds(store: Store, start: str, dt: float, used=None) -> np.ndarray:
    """The release time of a seed born in each record, in seconds after ``start``.

    ``used`` (indices; default all) are the records with a seed: one before ``start``, or not a
    whole number of steps ``dt`` after it, is refused."""
    begin = _start_seconds(store, start)
    seconds = store.times - begin
    used = np.arange(seconds.size) if used is None else np.unique(used)
    early = used[seconds[used] < 0.0]
    if early.size:
        _fail("--start", f"{start} is after {store.date(store.times[early[0]])}, a record of "
              f"{store.path} with losses", "the start of the next run, not later than the first "
              "loss")
    steps = seconds[used] / dt
    off = np.abs(seconds[used] - np.rint(steps) * dt) > STEP_GRID_REL_BAND * max(dt, 1.0)
    if off.any():
        k = int(np.flatnonzero(off)[0])
        _fail("--dt", f"the record {store.date(store.times[used[k]])} of {store.path} is "
              f"{steps[k]:.6g} steps of {dt:g} s after --start {start}",
              "the numerics.dt of the next run, with whole steps from its start to the records")
    return seconds


def cumulative(raw: np.ndarray, fill: int) -> np.ndarray:
    """The quanta lost up to each record, ``(bergs, records)``: 0 before the first record of a
    berg, the last value after its last one.  ``fill`` marks the records without a value."""
    return np.maximum.accumulate(np.where(raw == fill, 0, raw), axis=1)


def portions(total: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cuts the cumulative losses ``total`` ``(bergs, records)`` into portions of ``m`` quanta.

    Returns ``n`` ``(bergs, records)``, the whole portions whose middle each record passes, ``rest``
    ``(bergs,)``, the quanta left over, and ``at`` ``(bergs,)``, the record that passes the middle
    of this rest (without a rest that of the last whole portion or later)."""
    whole = total[:, -1] // m
    rest = total[:, -1] - whole * m
    n = np.diff(np.minimum((2 * total + m) // (2 * m), whole[:, None]), axis=1, prepend=0)
    at = np.argmax(2 * total >= (2 * whole * m + rest)[:, None], axis=1)
    return n, rest, at


def last_size(values: np.ndarray) -> np.ndarray:
    """A size ``(bergs, records)``: the value of each record, or of the latest one before it that is
    above 0 (a berg that melted out has none); 0 where there is none."""
    known = np.where(values > 0.0, values, 0.0)
    at = np.where(known > 0.0, np.arange(known.shape[1]), 0)
    return np.take_along_axis(known, np.maximum.accumulate(at, axis=1), axis=1)


# ---------------------------------------------------------------------------
# What both commands share
# ---------------------------------------------------------------------------

def _open(stores, needs: Sequence[str], out, *, dt: float, force: bool) -> List[Store]:
    """The stores, checked together, and the output path."""
    if not (math.isfinite(dt) and dt > 0.0):
        _fail("--dt", f"{dt!r}", "the numerics.dt of the next run, a number above 0 (s)")
    out, seen = Path(out), set()
    for path in stores:
        if Path(path).resolve() in seen:
            _fail(path, "given twice", "each store once")
        seen.add(Path(path).resolve())
    if out.resolve() in seen or (out.exists() and not force):
        _fail("--output", f"{out} exists" if out.resolve() not in seen else f"{out} is a store",
              "a new path, or --force to replace a seed file")
    if not out.resolve().parent.is_dir():
        _fail("--output", f"the folder {out.resolve().parent} does not exist", "an existing folder")
    opened = [Store(path, needs) for path in stores]
    for store in opened[1:]:
        if store.calendar != opened[0].calendar:
            _fail(store.path, f"its calendar is {store.calendar}, that of {opened[0].path} is "
                  f"{opened[0].calendar}", "stores of runs on forcing with one calendar")
    return opened


def _portion(store: Store, mass: float) -> int:
    """``mass`` in quanta of the store."""
    m = mass / store.quantum
    if not (math.isfinite(m) and round(m) >= 1 and abs(m - round(m)) <= 1e-9 * m):
        _fail("--mass", f"{mass:g} kg is not a whole number of the mass quanta of {store.path}",
              f"a multiple of {store.quantum:g} kg")
    return round(m)


class _Seeds:
    """The rows of the seed file, block by block.  Above the limit seeds are counted only."""

    def __init__(self, limit: int) -> None:
        self.limit, self.count, self.rows = int(limit), 0, []
        # the mass, and the bergs (times sources) with a loss, for a proposal of --mass
        self.kg, self.origins = 0.0, 0

    def table(self, mass: float, sort: bool) -> np.ndarray:
        """All rows; refuses none and more than the limit."""
        if self.count == 0:
            raise ValueError("no seed: the stores hold no loss that can be placed; valid: a run "
                             "whose bergs lose mass")
        print(f"{self.count} seeds")
        if self.count > self.limit:
            valid = f"--max-particles {self.count} or more"
            if self.limit > self.origins:
                # a berg gives at most (its loss / mass) + 1 seeds
                fits = mass * math.ceil(self.kg / (self.limit - self.origins) / mass)
                valid += f", or --mass {fits:.17g} (kg), with which they fit"
            _fail("--max-particles", f"{self.count} seeds, more than {self.limit}", valid)
        table = np.concatenate(self.rows)
        return table[np.argsort(table[:, 3], kind="stable")] if sort else table


def _write(out, table: np.ndarray, header: Sequence[str]) -> None:
    """The seed file, written beside its name and moved there at the end; 17 digits, so that a run
    reads the numbers computed here."""
    out = Path(out)
    fd, tmp = tempfile.mkstemp(prefix=".seeds_", suffix=".tmp", dir=out.resolve().parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.writelines(f"# {line}\n" for line in header)
            np.savetxt(fh, table, fmt="%.17g")
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _header(command: str, stores: Sequence[Store], start: str, dt: float) -> List[str]:
    return [f"{command} of an iceberg run ({TOOL})",
            "stores: " + ", ".join(s.path.name for s in stores),
            f"the next run starts at {start}, with numerics.dt: {dt!r}"]


def _finish(out, table: np.ndarray, dt: float, result: Dict[str, Any], effect: str) -> None:
    """What the user has to know for the next run."""
    result["last_step"] = int(np.rint(table[:, 3].max() / dt))
    result["n_steps"] = result["last_step"] + 1
    print(f"wrote {out}")
    print(f"last release step {result['last_step']}: the next run needs time.n_steps of at least "
          f"{result['n_steps']}; with numerics.output_freq: f take a multiple of f, else "
          f"{effect}")


def _check_start(opened: Sequence[Store], start: str) -> None:
    """A note when the next run does not start with the run of the first store that tells it."""
    store = next((s for s in opened if s.begin is not None), None)
    if store is None:
        return
    days = (_start_seconds(store, start) - store.begin) / 86400.0
    if abs(days) > 1e-6:
        print(f"note: --start {start} is {abs(days):.6g} days {'after' if days > 0 else 'before'} "
              f"the start of the run in {store.path}, {store.date(store.begin)}; all seeds are "
              "misplaced in time unless the next run really starts there")


def _check_pieces(opened: Sequence[Store]) -> None:
    """Compares the mass that broke off with the mass that the runs of the fragments released."""
    broken = sum(s.lost("berg_calved") * s.quantum for s in opened)
    if not broken:
        return
    runs = [s for s in opened if "berg_calved" not in s]
    if not runs:
        print(f"warning: {broken:.6g} kg broke off the bergs, and no store of a run of the "
              "fragments is given: their meltwater is missing")
        return
    released = sum(s.released() * s.quantum for s in runs)
    if abs(released - broken) <= 1e-12 * broken:
        print(f"broken off and released again as fragments: {broken:.6g} kg")
    else:
        print(f"warning: {broken:.6g} kg broke off the bergs, but the runs of the fragments "
              f"released {released:.6g} kg ({100.0 * (released / broken - 1.0):+.3g} %) in their "
              "records: check their rho_berg, mass_quantum_kg, scale (column 10) and time.n_steps "
              "(a multiple of numerics.output_freq); every store without breakup counts as such a "
              "run")


def _account(name: str, total: int, seeds: int, count: int) -> str:
    return (f"  {name}: {total} quanta in the store = {seeds} in {count} seeds + {total - seeds} "
            "not placed")


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------

def fragments(stores, out, *, start: str, dt: float, mass: Optional[float] = None,
              max_particles: int = MAX_PARTICLES, sort: bool = False,
              force: bool = False) -> Dict[str, Any]:
    """Writes the pieces that broke off the bergs of ``stores`` as the seeds of an iceberg run.

    One row per berg and record with one or more portions of ``mass`` kg (default: one quantum, so
    each loss at its own record).  Rows in the order store, berg, time, or by release time with
    ``sort``.

    Returns the numbers that it prints: ``count`` (seeds), ``last_step``, ``n_steps`` and per store
    ``path``, ``quantum``, ``calved``, ``in_seeds`` and ``not_placed`` (quanta), ``count`` and
    ``thin`` (seeds made 1 m thick)."""
    dt = float(dt)
    opened = _open(stores, ("berg_calved", "berg_thickness"), out, dt=dt, force=force)
    same = ("iceberg_rho_berg", "iceberg_rho_water", "iceberg_mass_quantum_kg")
    for store in opened[1:]:
        for key in same:
            if store.attrs[key] != opened[0].attrs[key]:
                _fail(store.path, f"{key[8:]} is {store.attrs[key]:g}, that of {opened[0].path} is "
                      f"{opened[0].attrs[key]:g}", "stores with one value: the next run has one")
    rho, rho_water, quantum = (float(opened[0].attrs[key]) for key in same)
    mass = quantum if mass is None else float(mass)
    m = _portion(opened[0], mass)
    _check_start(opened, start)
    seeds, result = _Seeds(max_particles), {"stores": []}
    for store in opened:
        young = float(store.attrs["iceberg_breakup_youngs_modulus"])
        info = {"path": str(store.path), "quantum": quantum, "calved": 0, "in_seeds": 0, "count": 0,
                "thin": 0}
        for _here, a in store.blocks(("berg_calved", "berg_thickness", "lon", "lat")):
            total = a["berg_calved"]
            n, rest, at = portions(total, m)
            quanta = n * m
            quanta[np.arange(len(at)), at] += rest          # no loss: a rest of 0
            size = last_size(a["berg_thickness"])
            berg, record = np.nonzero((quanta > 0) & (size > 0.0))
            seconds = release_seconds(store, start, dt, record)
            quanta, h = quanta[berg, record], size[berg, record].astype(np.float64)
            info["thin"] += int(np.count_nonzero(h < THIN))
            h = np.maximum(h, THIN)
            width = fragment_length(h, young, rho_water)
            length = 3.0 * width
            zero, kg = np.zeros(h.size), quanta * quantum
            seeds.count += h.size
            if seeds.count <= seeds.limit:
                seeds.rows.append(np.column_stack((
                    a["lon"][berg, record], a["lat"][berg, record], zero, seconds[record], kg, zero,
                    length, width, h, kg / (rho * (length * width * h)))))
            seeds.kg += float(total[:, -1].sum()) * quantum
            seeds.origins += int(np.count_nonzero(total[:, -1]))
            info["calved"] += int(total[:, -1].sum())
            info["in_seeds"] += int(quanta.sum())
            info["count"] += h.size
        info["not_placed"] = info["calved"] - info["in_seeds"]
        result["stores"].append(info)
        print(f"{store.path}: mass quantum {quantum:g} kg")
        print(_account("calved", info["calved"], info["in_seeds"], info["count"])
              + (" (bergs that no record shows with a size)" if info["not_placed"] else ""))
        if info["thin"]:
            print(f"  {info['thin']} seeds from bergs thinner than {THIN:g} m are {THIN:g} m "
                  "thick; their mass is that of the store")
    table = seeds.table(mass, sort)
    _write(out, table, _header("fragments", opened, start, dt) + [
        "modules.iceberg of the next run: length_m column 7, width_m 8, thickness_m 9, scale 10, "
        "breakup: none",
        f"and, for the masses of the store, rho_berg: {rho!r}, mass_quantum_kg: {quantum!r}, "
        f"rho_water: {rho_water!r}",
        f"portion: {mass!r} kg",
        "columns: lon lat depth release_sec weight_kg cluster length_m width_m thickness_m scale"])
    result["count"] = seeds.count
    _finish(out, table, dt, result, "the last fragments are not in its store and their melt is "
            "missing in the run with the meltwater")
    return result


def meltwater(stores, out, *, start: str, dt: float, mass: float,
              sources: Sequence[str] = tuple(SOURCES), max_particles: int = MAX_PARTICLES,
              sort: bool = False, force: bool = False) -> Dict[str, Any]:
    """Writes the meltwater of the bergs of ``stores`` as particles of ``mass`` kg.

    ``sources``: any of ``base``, ``side``, ``waves``, each cut into portions of its own; the rest
    of each is one lighter particle.  Rows in the order store, berg, source,
    time, or by release time with ``sort``.

    Returns the numbers that it prints: ``count`` (seeds), ``last_step``, ``n_steps`` and per store
    ``path``, ``quantum``, ``sources`` (per source ``melted``, ``in_seeds`` and ``rests``, the part
    in the lighter particles, in quanta, and ``count``) and ``no_draft`` (seeds at the surface
    because no record shows the draft)."""
    dt, mass = float(dt), float(mass)
    if (not sources or len(set(sources)) != len(sources) or set(sources) - set(SOURCES)):
        _fail("--sources", ",".join(sources), "one or more of " + ",".join(SOURCES)
              + ", each once")
    sources = [name for name in SOURCES if name in sources]
    names = [SOURCES[name][0] for name in sources]
    opened = _open(stores, (*(variable for variable, _part in SOURCES.values()), "berg_draft",
                            "berg_water_depth", "berg_q0"), out, dt=dt, force=force)
    for store in opened:
        if store.attrs["iceberg_decay"] == "off":
            _fail(store.path, "its bergs do not melt (decay: false)", "a run with decay: true")
    _check_start(opened, start)
    seeds, result = _Seeds(max_particles), {"stores": []}
    for store, m in zip(opened, [_portion(store, mass) for store in opened]):
        info = {"path": str(store.path), "quantum": store.quantum, "no_draft": 0,
                "sources": {name: {"melted": 0, "in_seeds": 0, "rests": 0, "count": 0}
                            for name in sources}}
        for _here, a in store.blocks((*names, "berg_draft", "berg_water_depth", "lon", "lat")):
            draft, water = last_size(a["berg_draft"]), a["berg_water_depth"]
            deep = np.where(water > 0.0, np.minimum(draft, water), draft)
            parts = []
            for name in sources:
                variable, part = SOURCES[name]
                n, rest, at = portions(a[variable], m)
                left = rest > 0
                n[left, at[left]] += 1              # the particle with the rest
                berg, record = np.nonzero(n)
                times = n[berg, record]
                seconds = release_seconds(store, start, dt, record)
                account = info["sources"][name]
                account["melted"] += int(a[variable][:, -1].sum())
                account["in_seeds"] += int(times.sum()) * m - int((m - rest[left]).sum())
                account["count"] += int(times.sum())
                account["rests"] += int(rest.sum())
                if part > 0.0:                      # the waves melt at the surface anyway
                    info["no_draft"] += int(times[draft[berg, record] == 0.0].sum())
                seeds.kg += float(a[variable][:, -1].sum()) * store.quantum
                seeds.origins += int(np.count_nonzero(a[variable][:, -1]))
                seeds.count += int(times.sum())
                if seeds.count > seeds.limit:
                    continue                        # refused below: count, build no rows
                quanta = np.full(times.sum(), m, dtype=np.int64)
                ends = np.cumsum(times) - 1         # the last particle of each berg and record
                with_rest = left[berg] & (record == at[berg])
                quanta[ends[with_rest]] = rest[berg[with_rest]]
                berg, record = np.repeat(berg, times), np.repeat(record, times)
                parts.append((berg, np.column_stack((
                    a["lon"][berg, record], a["lat"][berg, record], part * deep[berg, record],
                    seconds[record], quanta * store.quantum))))
            if seeds.count <= seeds.limit:
                berg, table = (np.concatenate(x) for x in zip(*parts))
                seeds.rows.append(table[np.argsort(berg, kind="stable")])
        result["stores"].append(info)
        print(f"{store.path}: mass quantum {store.quantum:g} kg")
        for name, x in info["sources"].items():
            print(_account(name, x["melted"], x["in_seeds"], x["count"])
                  + (f"; {100.0 * x['rests'] / x['melted']:.3g} % of it in seeds lighter than "
                     "--mass" if x["melted"] else ""))
        print(f"  still ice at the last record: {store.ice()} of {store.released()} quanta "
              "released")
        if info["no_draft"]:
            print(f"  {info['no_draft']} seeds start at the surface: no record shows the draft of "
                  "their berg")
    _check_pieces(opened)
    skipped = [name for name in SOURCES if name not in sources]
    if skipped:
        print("left out by --sources: " + ", ".join(skipped))
    table = seeds.table(mass, sort)
    _write(out, table, _header("meltwater", opened, start, dt) + [
        f"particles of {mass!r} kg, one of each berg and source lighter; sources: "
        + ", ".join(sources),
        "columns: lon lat depth release_sec weight_kg"])
    result["count"] = seeds.count
    _finish(out, table, dt, result, "the last particles are not in its store")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line; returns 0 when the seed file is written, 1 on a refusal (printed)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, text in (("fragments", "the pieces that broke off, as bergs of a next iceberg run"),
                       ("meltwater", "the meltwater, as particles with a mass")):
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("stores", nargs="+", metavar="STORE",
                       help="trajectory store of an iceberg run (.nc or .zarr)")
        p.add_argument("--output", required=True, help="the seed file to write")
        p.add_argument("--start", required=True, help="ISO date at which the next run starts, in "
                       "the calendar of the store: its time.start_date; without temporal "
                       "interpolation, on time means, the middle of its first window")
        p.add_argument("--dt", required=True, type=float, help="numerics.dt of the next run, s")
        p.add_argument("--mass", type=float, required=name == "meltwater",
                       help="kg per seed, a multiple of mass_quantum_kg" + (
                           "" if name == "meltwater" else " (default: one quantum)"))
        if name == "meltwater":
            p.add_argument("--sources", default=",".join(SOURCES), type=lambda s: s.split(","),
                           help="any of " + ",".join(SOURCES) + " (default: all)")
        p.add_argument("--max-particles", type=int, default=MAX_PARTICLES,
                       help="refuse to write more seeds (default %(default)s)")
        p.add_argument("--sort", action="store_true", help="order the seeds by release time")
        p.add_argument("--force", action="store_true", help="replace an existing seed file")
    args = vars(ap.parse_args(argv))
    command = {"fragments": fragments, "meltwater": meltwater}[args.pop("command")]
    try:
        command(args.pop("stores"), args.pop("output"), **args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
