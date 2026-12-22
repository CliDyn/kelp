"""Reading a statistics store: :func:`open_statistics` and :class:`StatisticsResult`.

A store is read through one complete generation (the latest one by
default): its dense snapshot, its end-of-store tables and the event row
parts that its record lists.  Row parts beyond the record and generations
without a complete record are never read.

Every item becomes an :class:`xarray.Dataset`: the dense arrays (``count``,
``outside``) with the item's ``by`` keys as dims, the store's coordinates,
the item attributes, and the derived variables

- ``steps_in_window`` (dim ``window``): the number of covered step ends per
  window that the item counts (sampled, not after the follow-up cutoff),
  from the coverages of the record.  In a merged store it is the union of
  the covered steps of the legs and jobs on the common step grid (a step
  covered twice counts once).  It is the denominator of a particle-step
  count per window;
- ``steps_in_window_cohort`` (dims ``window``, ``cohort``; when
  ``release_step`` is a cohort key): the same, counted from each cohort's
  release step on.  In a jobs-merged store a cohort's steps are those of
  the jobs whose particles hold it.  A ``snapshots`` item (particles at
  given ages, not particle-steps) gets neither of the two;
- ``age_interval_start`` / ``age_interval_end`` (coordinates, dims
  ``cohort``, ``age``; when ``release_step`` is a cohort key): the instants
  at which age bin ``k`` of a cohort starts and ends, ``release_time + k*w``
  and ``release_time + (k + 1)*w`` with ``w = every_days * 86400`` s.  Age
  is counted in the run's direction, so in a backward run the instants run
  backward in time (``release_time - k*w`` ...).

On a calendar axis the instants (``window_start``, ``window_end``,
``release_time``, ``age_interval_start``, ``age_interval_end``) carry the
clock's CF ``units`` and ``calendar``.

The weight sums of an item with ``weighted: true`` (item attribute
``weight_quantum``: ``weight`` and every ``*_weight`` array) come decoded,
float64 ``raw * weight_quantum``, with the attribute ``units`` when the
item has ``weight_units``; the counts and ``sums`` integer accumulators
(``sum_*``, ``wsum_*``) stay int64.  For a ``sums`` item, derived float64
variables are added from the raw integers (``NaN`` where the denominator is
0): ``mean_<q>``, ``moment_<a>__<b>``, ``cov_<a>__<b>`` and, when weighted,
``wmean_<q>``, ``wmoment_<a>__<b>``, ``wcov_<a>__<b>`` (using raw
``n_weight``, so the weight quantum cancels).  The exact int64 sums are
``kelp.statistics.store.read_generation(path)["dense"][item][name][0]`` (each
entry is a pair ``(array, dims)``).  A ``field_events`` item with
``change_sums`` gets the same from its ``change_*`` arrays (item attribute
``change_quantities``: the quantum of each property): ``change_mean_<p>``,
``change_moment_<a>__<b>``, ``change_cov_<a>__<b>`` over ``change_n`` and,
when weighted, ``change_wmean_<p>``, ``change_wmoment_<a>__<b>``,
``change_wcov_<a>__<b>`` over raw ``change_n_weight``.

The event rows (:meth:`StatisticsResult.rows`, one stream of an item at a
time: its unnamed stream or a named one) come in canonical order with
a derived ``time`` column; the end-of-store tables
(:meth:`StatisticsResult.table`) hold state that is open at the store's
end, censored at the last covered step, which every table carries per row
along the row dim its item class declares.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import item_types as _registered_item_types  # noqa: F401  (registers the item types)
from . import store as _store
from .base import table_class
from .clock import Coverage, StatsClock, Windows, steps_in_window
from .flags import REASON_FLAGS, flag_attrs, table_flags

__all__ = ["StatisticsResult", "open_statistics"]

_SECONDS_PER_DAY = 86400.0
#: Coordinates that are instants on the clock axis (CF units on a calendar axis).
_INSTANTS = ("window_start", "window_end", "release_time")


@dataclass(frozen=True)
class _Job:
    """One job of a jobs-merged store: its own clock, its ``rebase`` onto the
    common grid and its covered steps on its own grid."""
    clock: StatsClock
    rebase: int
    covered: Tuple[int, int]


def _coverages(record: dict, item: str) -> List[Coverage]:
    """The coverages of an item: one in a store of a run, a list in a merged store."""
    cov = record["coverage"][item]
    return [Coverage(**c) for c in (cov if isinstance(cov, list) else [cov])]


def _jobs(attrs: Dict[str, Any], clock: StatsClock) -> Optional[Dict[int, _Job]]:
    """The jobs of a jobs-merged store by job key (None for any other store)."""
    if attrs.get("merged_kind") != "jobs":
        return None
    out: Dict[int, _Job] = {}
    for j in attrs["jobs"]:
        own = StatsClock(float.fromhex(str(j["t_g0_hex"])), clock.dt, clock.direction,
                         clock.units, clock.calendar)
        lo, hi = j["covered_steps"]
        out[int(j["job"])] = _Job(own, int(j["rebase"]), (int(lo), int(hi)))
    return out


def _of_job(cov: Coverage, job: _Job) -> bool:
    """Whether a coverage of a jobs-merged store belongs to ``job``: the job's
    rebase, inside the job's covered steps (on the job's own grid).

    Two jobs on one grid (equal rebase) may both claim a coverage that lies
    inside both their ranges; the union of the claimed steps is still the
    job's own, because the merge checked that such jobs share the sampling
    phase and the follow-up cutoff.
    """
    lo, hi = job.covered
    return cov.rebase == job.rebase and lo <= cov.g_first and cov.g_last <= hi


def _windows(name_dims: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]],
             definition: Dict[str, Any]) -> Windows:
    """The windows of an item's ``window`` coordinates and its ``window_definition``."""
    origin, every = definition.get("origin"), definition.get("every_days")
    return Windows(str(definition["name"]), str(definition["kind"]),
                   np.asarray(name_dims["window"][0], dtype=np.int64),
                   np.asarray(name_dims["window_start"][0], dtype=np.float64),
                   np.asarray(name_dims["window_end"][0], dtype=np.float64),
                   None if origin is None else float(origin),
                   None if every is None else float(every))


class StatisticsResult:
    """One complete generation of a statistics store, read.

    Build it with :func:`open_statistics`.

    Attributes
    ----------
    path : str
        The store.
    generation : int
        The generation read.
    record : dict
        Its record (covered steps, row parts, coverages, checksums).
    attrs : dict
        The store's root attributes (configuration text, clock, job,
        realization, particle range or ranges, the merge attributes of a
        merged store) and, from the record, ``kelp_statistics_generation``,
        ``covered_steps`` and ``coverage``.
    clock : StatsClock
        The store's clock; in a jobs-merged store the reference job's, whose
        steps are the common grid of every ``g`` in the store.
    items : dict
        Item name -> :class:`xarray.Dataset` (see the module docstring).
    """

    def __init__(self, path: str, generation: int, record: dict, attrs: Dict[str, Any],
                 clock: StatsClock, items: Dict[str, Any],
                 tables: Dict[str, Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]],
                 item_config: Dict[str, dict], age_bins: Dict[str, dict],
                 jobs: Optional[Dict[int, _Job]]) -> None:
        self.path = str(path)
        self.generation = int(generation)
        self.record = record
        self.attrs = attrs
        self.clock = clock
        self.items = items
        self._tables = tables
        self._item_config = item_config
        self._age_bins = age_bins
        self._jobs = jobs

    def __repr__(self) -> str:
        return (f"<StatisticsResult {self.path} generation {self.generation}, covered steps "
                f"{self.attrs.get('covered_steps')}, items {sorted(self.items)}, tables "
                f"{sorted(self._tables)}>")

    # -- tables --------------------------------------------------------------

    def table(self, item: str):
        """The end-of-store table of ``item`` (``"_set"``: the particles,
        their cohorts and the cohort table) as an :class:`xarray.Dataset`.

        The state in a table is the state at the store's last covered step:
        open state is censored there.  A table has its rows along the row
        dim its item class declares (``table_row_dim``: ``particle`` for
        ``_set`` and the per-particle tables; e.g. ``pending`` for a table of
        pending entries, whose key columns hold global particle indices).
        Every table carries ``last_covered_step`` (int64) along its row dim,
        also when it has no rows: the store's last covered step, or in a
        jobs-merged store the last covered step of the row's own job on the
        common grid (written by the merge, with the row's ``job``).  A
        ``crossings`` summary table carries ``valid = count > 0`` (an entry
        is missing exactly when its count is 0; no value of ``first_g`` or
        ``last_g`` marks a missing entry).  A coded column (``end_status``
        and ``end_reason`` of ``_set``, ``state`` of a ``snapshots`` table,
        ``first_cause`` of ``regions``, ``cause`` of ``pair_separation``)
        carries ``flag_values`` and ``flag_meanings``, also for a store
        written without them (:func:`kelp.statistics.flags.table_flags`).

        Raises
        ------
        KeyError
            ``item`` has no table in this store.
        ValueError
            The item's type is not a registered item type.
        """
        import xarray as xr

        if item not in self._tables:
            raise KeyError(f"statistics store {self.path}: generation {self.generation} has no "
                           f"table {item!r}; tables: {', '.join(sorted(self._tables)) or 'none'}")
        cls = table_class(item, self._item_config.get(item, {}).get("type"),
                          context=f"statistics store {self.path}")
        row_dim = str(cls.table_row_dim)
        arrays = self._tables[item]
        data: Dict[str, Any] = {name: (tuple(dims), a) for name, (a, dims) in arrays.items()}
        n_rows = next((a.shape[tuple(dims).index(row_dim)]
                       for a, dims in arrays.values() if row_dim in tuple(dims)), None)
        if n_rows is not None and "last_covered_step" not in arrays:
            last = int(self.record["covered_steps"][1])
            data["last_covered_step"] = ((row_dim,), np.full(n_rows, last, dtype=np.int64))
        if self._item_config.get(item, {}).get("type") == "crossings" and "count" in arrays:
            count, dims = arrays["count"]
            data["valid"] = (tuple(dims), np.asarray(count) > 0)
        out = xr.Dataset(data)
        item_type = self._item_config.get(item, {}).get("type")
        item_attrs = self.items[item].attrs if item in self.items else {}
        for name, (a, _dims) in arrays.items():
            flags = table_flags(item, name, item_type, root_attrs=self.attrs,
                                item_attrs=item_attrs)
            if flags:
                flags["flag_values"] = np.array(flags["flag_values"], dtype=np.asarray(a).dtype)
                out[name].attrs.update(flags)
        return out

    # -- rows ----------------------------------------------------------------

    def rows(self, item: str, stream: Optional[str] = None,
             chunk_rows: int = _store.EVENT_FLUSH_ROWS) -> Iterator[Dict[str, np.ndarray]]:
        """The rows of one stream of ``item`` in canonical order, in blocks.

        Only the row parts listed in the record of the generation read are
        read (see :func:`kelp.statistics.store.iter_canonical_rows`).  Each
        block gains the column ``time`` = ``clock.time(g, frac)``; in a
        jobs-merged store, where ``g`` is on the common grid and every block
        has the column ``job``, the time is that of the row's own job,
        ``job_clock.time(g - rebase, frac)``, bit for bit the time of the
        same row in the job's own store.

        Parameters
        ----------
        item : str
        stream : str, optional
            The stream's name; None (default) for the item's unnamed stream.
        chunk_rows : int
            About how many rows a block holds (one particle's rows are never
            split).

        Yields
        ------
        dict
            Column name -> 1-D array.
        """
        for block in _store.iter_canonical_rows(self.path, item, self.generation,
                                                stream=stream, chunk_rows=chunk_rows):
            if "g" in block and "frac" in block:
                block["time"] = self._row_time(block)
            yield block

    def _row_time(self, block: Dict[str, np.ndarray]) -> np.ndarray:
        g, frac = block["g"], block["frac"]
        if self._jobs is None:
            return np.asarray(self.clock.time(g, frac), dtype=np.float64)
        job = block["job"]
        out = np.empty(g.size, dtype=np.float64)
        for key in np.unique(job):
            m = job == key
            j = self._jobs[int(key)]
            out[m] = j.clock.time(g[m] - np.int64(j.rebase), frac[m])
        return out

    # -- calendar day ----------------------------------------------------------

    def calendar_day(self, item: str):
        """The calendar day (int64 ``YYYYMMDD``) of every ``(cohort, age)`` bin.

        Defined only where that day is exact: an item with the dims
        ``cohort`` and ``age``, the cohort key ``release_step``, a calendar
        axis, a forward run, age bins of one day, and every cohort released
        at a calendar midnight.  Age bin ``k`` is then the release date plus
        ``k`` days.  Otherwise a daily age bin spans two dates; the bins'
        instants are in ``age_interval_start`` / ``age_interval_end``, and
        calendar-day totals need a ``window`` axis in the item's ``by``.

        Returns
        -------
        xarray.DataArray
            int64, dims ``(cohort, age)``, with the item's cohort and age
            coordinates.

        Raises
        ------
        ValueError
            The day is not exact (the message names the first cohort not
            released at a midnight, or the bin width, and advises a
            ``window`` axis).
        """
        import cftime
        import xarray as xr

        ds = self.items[item]
        advice = ("for calendar-day totals add a window axis to the item (window in its by, "
                  "with a daily window: statistics.windows: {<name>: {every: 1D}})")

        def refuse(why: str) -> None:
            raise ValueError(f"statistics item {item!r}: calendar_day: {why}; {advice}")

        if not ("cohort" in ds.dims and "age" in ds.dims):
            refuse(f"the item has the dims {list(ds.dims)}, not cohort and age")
        if "release_step" not in ds.coords or "age_interval_start" not in ds.coords:
            refuse("its cohorts have no release step (statistics.cohorts.by needs "
                   "release_time without bins_days)")
        clock = self.clock
        if not clock.has_calendar:
            refuse("the store's time axis has no calendar")
        if clock.direction != 1:
            refuse("in a backward run a daily age bin ends at a midnight that belongs to the "
                   "next later date, so it spans two dates")
        every_days = self._age_every_days(item)
        if every_days != 1.0:
            refuse(f"the age bins are {every_days:g} days wide, so a bin spans {every_days:g} "
                   "dates; the day of a bin is exact only for bins of 1 day")
        units, cal = clock.units, clock.calendar
        release_step = ds["release_step"].values
        firsts = []
        for c, t in enumerate(ds["release_time"].values.tolist()):
            d = cftime.num2date(t, units, calendar=cal, only_use_cftime_datetimes=True)
            midnight = cftime.datetime(d.year, d.month, d.day, calendar=cal,
                                       has_year_zero=d.has_year_zero)
            if float(cftime.date2num(midnight, units, calendar=cal)) != float(t):
                refuse(f"cohort {c} (release step {int(release_step[c])}) is released at "
                       f"{d.isoformat()}, not at a calendar midnight, so each of its daily age "
                       "bins spans two dates")
            firsts.append(midnight)
        n_age = int(ds.sizes["age"])
        days = np.empty((len(firsts), n_age), dtype=np.int64)
        for c, first in enumerate(firsts):
            for k in range(n_age):
                d = first + _dt.timedelta(days=k)
                days[c, k] = d.year * 10000 + d.month * 100 + d.day
        coords = {name: ds.coords[name] for name in ds.coords
                  if ds.coords[name].dims in (("cohort",), ("age",))}
        return xr.DataArray(days, dims=("cohort", "age"), coords=coords, name="calendar_day")

    def _age_every_days(self, item: str) -> float:
        """The width in days of the age bins of ``item`` (from the store's configuration)."""
        name = self._item_config[item]["age_bins"]
        return float(self._age_bins[name]["every_days"])


# ---------------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------------

def _cohort_steps(covs: Sequence[Coverage], clock: StatsClock, windows: Windows,
                  release_step: np.ndarray, jobs: Optional[Dict[int, _Job]],
                  set_table: Optional[Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]]
                  ) -> np.ndarray:
    """int64 ``(W, C)``: per cohort ``c`` the covered step ends per window from
    ``release_step[c]`` on; in a jobs-merged store over the coverages of the
    jobs whose particles hold ``c`` (the pairs ``(job, cohort)`` of
    ``tables/_set``)."""
    n_c = int(release_step.size)
    out = np.zeros((windows.keys.size, n_c), dtype=np.int64)
    holders: Optional[Dict[int, List[Coverage]]] = None
    if jobs is not None:
        holders = {c: [] for c in range(n_c)}
        if set_table is not None and "cohort" in set_table and "job" in set_table:
            cohort = np.asarray(set_table["cohort"][0], dtype=np.int64)
            job = np.asarray(set_table["job"][0], dtype=np.int64)
            held = cohort >= 0
            pairs = np.unique(np.stack([cohort[held], job[held]]), axis=1)
            per_job = {key: [cv for cv in covs if _of_job(cv, j)] for key, j in jobs.items()}
            for c, key in pairs.T.tolist():
                holders[int(c)] += per_job[int(key)]
    for c in range(n_c):
        mine = covs if holders is None else holders[c]
        out[:, c] = steps_in_window(mine, clock, windows, from_g=int(release_step[c]))
    return out


def _div_or_nan(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """Element-wise ``num / denom`` in float64, ``NaN`` where ``denom == 0``."""
    out = np.full(denom.shape, np.nan, dtype=np.float64)
    nz = denom != 0.0
    out[nz] = num[nz] / denom[nz]
    return out


def _add_sums_derived(ds, dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]],
                      attrs: Dict[str, Any], item_cfg: dict) -> None:
    """Attach float64 means, second moments and covariances to a ``sums`` dataset."""
    qinfo = attrs.get("quantities") or {}
    opts = item_cfg.get("options") or {}
    qnames = list(opts.get("quantities") or qinfo.keys())
    products = [tuple(p) for p in (opts.get("products") or ())]
    n_raw, dims = dense["n"]
    dims = tuple(dims)
    n_f = np.asarray(n_raw, dtype=np.float64)

    means: Dict[str, np.ndarray] = {}
    for q in qnames:
        sname = f"sum_{q}"
        if sname not in dense or q not in qinfo:
            continue
        qq = float(qinfo[q]["quantum"])
        m = _div_or_nan(np.asarray(dense[sname][0], dtype=np.float64) * qq, n_f)
        means[q] = m
        u = qinfo[q].get("units")
        ds[f"mean_{q}"] = (dims, m, {} if u is None else {"units": str(u)})
    for a, b in products:
        sname = f"sum_{a}__{b}"
        if sname not in dense or a not in qinfo or b not in qinfo:
            continue
        qa, qb = float(qinfo[a]["quantum"]), float(qinfo[b]["quantum"])
        mom = _div_or_nan(np.asarray(dense[sname][0], dtype=np.float64) * qa * qb, n_f)
        ds[f"moment_{a}__{b}"] = (dims, mom)
        if a in means and b in means:
            ds[f"cov_{a}__{b}"] = (dims, mom - means[a] * means[b])

    if "n_weight" in dense:
        nw_raw = np.asarray(dense["n_weight"][0], dtype=np.float64)
        wmeans: Dict[str, np.ndarray] = {}
        for q in qnames:
            wname = f"wsum_{q}"
            if wname not in dense or q not in qinfo:
                continue
            qq = float(qinfo[q]["quantum"])
            wm = _div_or_nan(np.asarray(dense[wname][0], dtype=np.float64) * qq, nw_raw)
            wmeans[q] = wm
            u = qinfo[q].get("units")
            ds[f"wmean_{q}"] = (dims, wm, {} if u is None else {"units": str(u)})
        for a, b in products:
            wname = f"wsum_{a}__{b}"
            if wname not in dense or a not in qinfo or b not in qinfo:
                continue
            qa, qb = float(qinfo[a]["quantum"]), float(qinfo[b]["quantum"])
            wmom = _div_or_nan(np.asarray(dense[wname][0], dtype=np.float64) * qa * qb, nw_raw)
            ds[f"wmoment_{a}__{b}"] = (dims, wmom)
            if a in wmeans and b in wmeans:
                ds[f"wcov_{a}__{b}"] = (dims, wmom - wmeans[a] * wmeans[b])


def _add_change_derived(ds, dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]],
                        attrs: Dict[str, Any]) -> None:
    """Attach float64 means, second moments and covariances of the property
    changes to a ``field_events`` dataset with ``change_sums``."""
    qinfo = attrs.get("change_quantities") or {}
    products = [tuple(p) for p in (attrs.get("change_products") or ())]
    for n_name, prefix, sum_prefix in (("change_n", "change_", "change_sum_"),
                                       ("change_n_weight", "change_w", "change_wsum_")):
        if n_name not in dense:
            continue
        n_raw, dims = dense[n_name]
        dims = tuple(dims)
        n_f = np.asarray(n_raw, dtype=np.float64)
        means: Dict[str, np.ndarray] = {}
        for p, info in qinfo.items():
            sname = f"{sum_prefix}{p}"
            if sname not in dense:
                continue
            m = _div_or_nan(np.asarray(dense[sname][0], dtype=np.float64)
                            * float(info["quantum"]), n_f)
            means[p] = m
            u = info.get("units")
            ds[f"{prefix}mean_{p}"] = (dims, m, {} if u is None else {"units": str(u)})
        for a, b in products:
            sname = f"{sum_prefix}{a}__{b}"
            if sname not in dense or a not in qinfo or b not in qinfo:
                continue
            qa, qb = float(qinfo[a]["quantum"]), float(qinfo[b]["quantum"])
            mom = _div_or_nan(np.asarray(dense[sname][0], dtype=np.float64) * qa * qb, n_f)
            ds[f"{prefix}moment_{a}__{b}"] = (dims, mom)
            if a in means and b in means:
                ds[f"{prefix}cov_{a}__{b}"] = (dims, mom - means[a] * means[b])


def _add_age_moments_derived(ds, dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]],
                             attrs: Dict[str, Any]) -> None:
    """Attach float64 single-quantity means (and weighted means) to an ``age_moments`` dataset.

    Weighted means are formed from the raw integer count twin before decoding
    so that the weight quantum cancels exactly.
    """
    blocks = attrs.get("blocks") or {}
    symbols = attrs.get("symbols") or {}
    qinfo = attrs.get("quantities") or {}
    for binfo in blocks.values():
        cname = binfo["count"]
        if cname not in dense:
            continue
        n_raw, dims = dense[cname]
        dims = tuple(dims)
        n_f = np.asarray(n_raw, dtype=np.float64)
        wname_c = f"{cname}_weight"
        nw_raw = (np.asarray(dense[wname_c][0], dtype=np.float64)
                  if wname_c in dense else None)
        for sname in binfo.get("sums") or ():
            if not sname.startswith("sum_") or "__" in sname[4:]:
                continue
            sym = sname[4:]
            qname = symbols.get(sym)
            if qname is None or qname not in qinfo:
                continue
            qq = float(qinfo[qname]["quantum"])
            u = qinfo[qname].get("units")
            var_attrs = {} if u is None else {"units": str(u)}
            if sname in dense:
                m = _div_or_nan(np.asarray(dense[sname][0], dtype=np.float64) * qq, n_f)
                ds[f"mean_{sym}"] = (dims, m, dict(var_attrs))
            wsname = f"w{sname}"
            if nw_raw is not None and wsname in dense:
                wm = _div_or_nan(np.asarray(dense[wsname][0], dtype=np.float64) * qq, nw_raw)
                ds[f"wmean_{sym}"] = (dims, wm, dict(var_attrs))


def _add_regions_open_stays(
    ds,
    item_table: Optional[Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]],
    set_table: Optional[Dict[str, Tuple[np.ndarray, Tuple[str, ...]]]],
) -> None:
    """Attach int64 ``open_stays`` to a ``regions`` dataset from its open-stay table.

    Dims are ``("region", "cohort")`` when ``cohort`` is a dim of ``ds``, else
    ``("region",)``.  In the cohort form only particles with ``cohort >= 0``
    are counted so particles without a cohort fall into no column.
    """
    if item_table is None or "open_region" not in item_table or "region" not in ds.sizes:
        return
    open_reg = np.asarray(item_table["open_region"][0], dtype=np.int64)
    if open_reg.ndim != 2:
        return
    n_regions = int(ds.sizes["region"])
    n_layers = int(open_reg.shape[1])
    n_labels = n_regions // n_layers if n_layers > 0 else 0
    if "cohort" in ds.dims:
        n_cohorts = int(ds.sizes["cohort"])
        out = np.zeros((n_regions, n_cohorts), dtype=np.int64)
        if (set_table is not None and "cohort" in set_table
                and n_labels > 0 and n_cohorts > 0):
            cohort = np.asarray(set_table["cohort"][0], dtype=np.int64)
            valid_c = (cohort >= 0) & (cohort < n_cohorts)
            for lay in range(n_layers):
                lab = open_reg[:, lay]
                ok = valid_c & (lab >= 0) & (lab < n_labels)
                if ok.any():
                    reg = lay * n_labels + lab[ok]
                    flat = reg * n_cohorts + cohort[ok]
                    out += np.bincount(flat, minlength=n_regions * n_cohorts).astype(
                        np.int64, copy=False).reshape(n_regions, n_cohorts)
        ds["open_stays"] = (("region", "cohort"), out)
    else:
        out = np.zeros((n_regions,), dtype=np.int64)
        if n_labels > 0:
            for lay in range(n_layers):
                lab = open_reg[:, lay]
                ok = (lab >= 0) & (lab < n_labels)
                if ok.any():
                    reg = lay * n_labels + lab[ok]
                    out += np.bincount(reg, minlength=n_regions).astype(np.int64, copy=False)
        ds["open_stays"] = (("region",), out)


def _add_pair_separation_derived(ds, dense: Dict[str, Tuple[np.ndarray, Tuple[str, ...]]],
                                 attrs: Dict[str, Any]) -> None:
    """Attach float64 ``mean_d`` to a ``pair_separation`` dataset with moments."""
    if "n" not in dense or "sum_d" not in dense:
        return
    qinfo = (attrs.get("quantities") or {}).get("separation")
    if not qinfo or "quantum" not in qinfo:
        return
    n_raw, dims = dense["n"]
    qq = float(qinfo["quantum"])
    m = _div_or_nan(np.asarray(dense["sum_d"][0], dtype=np.float64) * qq,
                    np.asarray(n_raw, dtype=np.float64))
    u = qinfo.get("units")
    ds["mean_d"] = (tuple(dims), m, {} if u is None else {"units": str(u)})


def _item_dataset(item: str, gen: dict, clock: StatsClock, jobs: Optional[Dict[int, _Job]],
                  item_cfg: dict, age_bins: Dict[str, dict]):
    """The :class:`xarray.Dataset` of one item."""
    import xarray as xr

    dense = gen["dense"][item]
    coords = gen["coords"][item]
    attrs = dict(gen["item_attrs"].get(item, {}))
    cf = ({"units": clock.units, "calendar": clock.calendar} if clock.has_calendar else {})
    coord_vars = {name: (tuple(dims), a, dict(cf) if name in _INSTANTS else {})
                  for name, (a, dims) in coords.items()}
    if item_cfg.get("type") == "failures" and "reason" in coords:
        dims, codes, _none = coord_vars["reason"]
        names = dict(REASON_FLAGS)
        flags = flag_attrs([(c, names.get(c, f"code_{c}")) for c in np.asarray(codes).tolist()])
        flags["flag_values"] = np.array(flags["flag_values"], dtype=np.asarray(codes).dtype)
        coord_vars["reason"] = (dims, codes, flags)
    quantum = attrs.get("weight_quantum")
    units = attrs.get("weight_units")
    data_vars: Dict[str, Any] = {}
    for name, (a, dims) in dense.items():
        if quantum is not None and (name == "weight" or name.endswith("_weight")):
            # the fixed-point sums decoded: float64 raw * quantum
            data_vars[name] = (tuple(dims), np.asarray(a).astype(np.float64) * float(quantum),
                               {} if units is None else {"units": str(units)})
        else:
            data_vars[name] = (tuple(dims), a)
    ds = xr.Dataset(data_vars, coords=coord_vars, attrs=attrs)
    if item_cfg.get("type") == "sums" and "n" in dense:
        _add_sums_derived(ds, dense, attrs, item_cfg)
    if item_cfg.get("type") == "field_events" and "change_n" in dense:
        _add_change_derived(ds, dense, attrs)
    if item_cfg.get("type") == "age_moments":
        _add_age_moments_derived(ds, dense, attrs)
    if item_cfg.get("type") == "regions":
        _add_regions_open_stays(ds, gen["tables"].get(item), gen["tables"].get("_set"))
    if item_cfg.get("type") == "pair_separation":
        _add_pair_separation_derived(ds, dense, attrs)
    definition = attrs.get("window_definition")
    has_release_step = "release_step" in coords and tuple(coords["release_step"][1]) == ("cohort",)
    # snapshots and age_moments count particles at an age, not particle-steps: no step denominator
    step_counts = item_cfg.get("type") not in ("snapshots", "age_moments")
    if step_counts and "window" in ds.dims and definition and "window" in coords:
        windows = _windows(coords, definition)
        covs = _coverages(gen["record"], item)
        ds["steps_in_window"] = (("window",), steps_in_window(covs, clock, windows))
        if "cohort" in ds.dims and has_release_step:
            ds["steps_in_window_cohort"] = (
                ("window", "cohort"),
                _cohort_steps(covs, clock, windows, np.asarray(coords["release_step"][0]),
                              jobs, gen["tables"].get("_set")))
    if "cohort" in ds.dims and "age" in ds.dims and has_release_step:
        width = float(age_bins[item_cfg["age_bins"]]["every_days"]) * _SECONDS_PER_DAY
        rt = np.asarray(coords["release_time"][0], dtype=np.float64)[:, None]
        k = np.arange(int(ds.sizes["age"]), dtype=np.float64)[None, :]
        d = float(clock.direction)
        ds = ds.assign_coords(
            age_interval_start=(("cohort", "age"), rt + (k * width) * d, dict(cf)),
            age_interval_end=(("cohort", "age"), rt + ((k + 1.0) * width) * d, dict(cf)))
    return ds


def open_statistics(path: str, *, generation: Optional[int] = None,
                    verify: bool = True) -> StatisticsResult:
    """Open a statistics store through one complete generation.

    Parameters
    ----------
    path : str
        The store (a run's ``statistics.output_path``, or a merge's output).
    generation : int, optional
        The generation to read; default: the latest complete one.
    verify : bool
        Compare the checksums of the dense snapshot and of the tables with
        the generation's record.

    Returns
    -------
    StatisticsResult

    Raises
    ------
    ValueError
        No complete generation (also: no store at ``path``), generation
        ``generation`` not complete, a store of a format this version does not read, or
        (``verify``) a checksum that differs.
    """
    path = str(path)
    gen = _store.read_generation(path, generation, verify=verify)
    record = gen["record"]
    root = dict(gen["root_attrs"])
    fmt = root.get("kelp_statistics_format")
    if not _store.is_supported_format(fmt):
        raise ValueError(f"statistics store {path}: {_store.format_refusal(fmt)}")
    n = int(record["kelp_statistics_generation"])
    clock = StatsClock.from_attrs(root)
    jobs = _jobs(root, clock)
    cfg = json.loads(root["statistics_config"])
    item_config = {str(it["name"]): it for it in cfg.get("items", [])}
    age_bins = dict(cfg.get("age_bins") or {})
    items = {item: _item_dataset(item, gen, clock, jobs, item_config.get(item, {}), age_bins)
             for item in gen["dense"]}
    attrs = dict(root)
    attrs.update(kelp_statistics_generation=n, covered_steps=list(record["covered_steps"]),
                 coverage=record["coverage"])
    return StatisticsResult(path, n, record, attrs, clock, items, gen["tables"], item_config,
                            age_bins, jobs)
