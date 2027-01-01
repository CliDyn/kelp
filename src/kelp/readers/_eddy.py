"""``data.eddy_velocity``: the eddy-induced velocity of the ocean model, added to the current.

A model too coarse for eddies adds their effect as an extra velocity to the transport of heat and
salt (Gent and McWilliams 1990; Ferrari et al. 2010) and writes it apart from the current.  Here:
which runs refuse it, what they warn of, and between which of its records each record of the
current lies.  Imported only by a run with the block.

**Time.**  :func:`attach_eddy_velocity` opens the files beside those of the currents and puts the
records of both on one clock, that of the run.  Every record of the current gets a position
``k + a`` (the coordinate :data:`EDDY_POSITION`): between the records ``k`` and ``k + 1`` with the
weight ``a`` of ``k + 1``, linear between the middles of the windows.  Before the first middle and
after the last one the end record holds.  The coordinate stays with its record in a window of
records in memory, in a repeating and in a backward run.  :meth:`EddySource.at` returns the
velocity at a position; the reader adds it.

**What is told.**  :func:`eddy_velocity_line` for the run and ``kelp info``,
:func:`eddy_velocity_attributes` for the trajectories.
"""
from __future__ import annotations

import json
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.config import EddyVelocityConfig
from . import EDDY_POSITION
from ._w_source import no_water_w

if TYPE_CHECKING:
    import xarray as xr

    from ..engine.streams import PlacedAxis
    from .streams import SourceVar

_HEAD = EddyVelocityConfig.prefix

#: the key of ``ds.attrs`` that holds the :class:`EddySource`
EDDY_SOURCE_ATTR = "kelp_eddy_source"

#: a record this close to the middle of an eddy window lies on it, s
_ON_RECORD_S = 1e-3
#: the longest time before "first stamp minus first interval" that still counts as covered, s
_START_ALLOWANCE_S = 4 * 86400.0

#: name of a module in the capability table -> (how the configuration names it, why it is refused)
_REFUSED_MODULES = {
    "iceberg": ("modules.iceberg", "an iceberg does not follow the eddy-induced velocity, which "
                "the model adds for the properties of the water"),
    "buoyancy/resuspend": ("modules.buoyancy.resuspend", "the stress on the bed is computed from "
                           "the velocity of the run, and the bed feels the current alone"),
}
#: modules that move bodies at the surface with the velocity of the run
_WARNED_MODULES = ("oil", "stokes", "windage")


def refuse_eddy_velocity(config) -> None:
    """Refuse a run with the block ``data.eddy_velocity`` that cannot use it.  Its keys, and a
    reader that adds no such velocity, are refused where the block is parsed
    (:func:`kelp.core.config.parse_eddy_velocity`).

    Raises
    ------
    ValueError
        A 2-D run; ``mode.w_source: zero``; icebergs; grains lifted off the bed.
    """
    if not config.mode.Fdrift3D:
        raise ValueError(f"{_HEAD}a 2-D run stays in one layer of a flow that closes only over "
                         "the whole depth; valid: mode.Fdrift3D: true, or remove the block")
    if no_water_w(config.mode):
        raise ValueError(f"{_HEAD}mode.w_source: zero leaves out the vertical part, without which "
                         "the flow does not close; valid: the vertical velocity of the files, or "
                         "remove the block")
    if not config.modules:
        return
    from ..engine.registry import resolve_config
    for module in resolve_config(config).modules:
        row = _REFUSED_MODULES.get(module.optional["capability_name"])
        if row is not None:
            raise ValueError(f"{_HEAD}{row[0]}: {row[1]}; valid: a run without it, or remove the "
                             "block")


def eddy_velocity_warnings(config) -> List[str]:
    """What a run and ``kelp info`` warn of: modules that move bodies at the surface."""
    named = [f"modules.{name}" for name in _WARNED_MODULES if name in (config.modules or ())]
    if not named:
        return []
    return [f"{_HEAD}the eddy-induced velocity moves the properties of the water, not bodies at "
            f"the surface, but the particles of {', '.join(named)} get it too; remove the block "
            "unless this is wanted"]


# ---------------------------------------------------------------------------
# the records on the clock of the run
# ---------------------------------------------------------------------------

def _start_allowance(interval: float) -> float:
    """How much longer than the second window the first one may be, s: its start stands in no file.
    January is 3 days longer than February, a leap year a day longer than the next."""
    return min(_START_ALLOWANCE_S, interval / 8.0)


def covered_span(axis: "PlacedAxis", var: "SourceVar", averaging: Optional[str]
                 ) -> Tuple[float, float]:
    """The time the records stand for, in seconds of the run clock.

    Parameters
    ----------
    axis : PlacedAxis
        The records on the run clock (:func:`kelp.engine.streams.place_stream`).
    var : SourceVar
        The time axis they were placed from.
    averaging : str or None
        ``time_averaging`` of the block.

    Returns
    -------
    (float, float)
        ``mean``: from the first stamp minus the first interval, and up to 4 days more
        (:func:`_start_allowance`), to the last stamp.  With ``time_stamp`` and ``time_window``: the
        edges of the first and the last window.  Snapshots: the first and the last stamp.  One
        record alone is constant: minus to plus infinity.
    """
    if axis.seconds.size == 1:
        return -np.inf, np.inf
    first, last = float(axis.seconds[0]), float(axis.seconds[-1])
    if averaging == "mean":
        interval = float(axis.source_seconds[1] - axis.source_seconds[0])
        stamp = first + 0.5 * interval
        return (stamp - interval - _start_allowance(interval),
                stamp + float(axis.source_seconds[-1] - axis.source_seconds[0]))
    if var.windows is not None:
        return (first - (var.instants[0] - var.windows[0][0]).total_seconds(),
                last + (var.windows[-1][1] - var.instants[-1]).total_seconds())
    return first, last


def record_positions(records: np.ndarray, covered: Tuple[float, float], times: np.ndarray
                     ) -> np.ndarray:
    """Where each record of the current lies between the eddy records.

    Parameters
    ----------
    records : ndarray
        ``(M,)`` the eddy records, increasing, s of the run clock.
    covered : (float, float)
        :func:`covered_span`.
    times : ndarray
        ``(C,)`` the records of the current, increasing, on the same clock.

    Returns
    -------
    ndarray
        ``(C,)`` float64: ``k + a``; within 1 ms of a record its whole number; the end record before
        the first and after the last one.  NaN farther outside ``covered`` than two records of the
        current: a run inside also reads the record behind its end, and ``temporal_reconstruction:
        pchip`` two of them.
    """
    records, times = np.asarray(records, dtype=np.float64), np.asarray(times, dtype=np.float64)
    out = np.interp(times, records, np.arange(records.size, dtype=np.float64))
    near = np.rint(out).astype(np.int64)
    on = np.abs(times - records[near]) <= _ON_RECORD_S
    out[on] = near[on]
    first = np.searchsorted(times, covered[0] - _ON_RECORD_S, side="left")
    end = np.searchsorted(times, covered[1] + _ON_RECORD_S, side="right")
    index = np.arange(times.size)
    out[(index < first - 2) | (index >= end + 2)] = np.nan
    return out


class EddySource:
    """The open files of the eddy-induced velocity and the two records in use.

    Attributes
    ----------
    spec : EddyVelocityConfig
    ds : xarray.Dataset
        The variables of the block, the dimension ``time`` counting their records.
    axis : PlacedAxis
        The records on the run clock.
    covered : (float, float)
        :func:`covered_span`.
    reader : class
        The reader, with ``read_eddy_record``.
    """

    def __init__(self, spec: EddyVelocityConfig, ds: "xr.Dataset", axis: "PlacedAxis",
                 covered: Tuple[float, float], reader: Any) -> None:
        self.spec, self.ds, self.axis, self.covered, self.reader = spec, ds, axis, covered, reader
        self._held: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._key: Optional[tuple] = None

    def at(self, position: float, mesh, mode_cfg, layout: str, dtype
           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(u, v, w)`` at a position of :data:`EDDY_POSITION`, on the layout of the current, in
        the signs of KELP and on east and north.

        The two records in use are kept, so a call may return the kept arrays: the caller adds
        them and never writes into them.  The calls must not overlap in time (reader calls of a run
        never do).

        Raises
        ------
        ValueError
            The position is NaN: a record outside the eddy records.
        """
        position = float(position)
        if np.isnan(position):
            raise ValueError(f"{_HEAD}a record of the current lies outside the time its records "
                             "cover")
        k = int(np.floor(position))
        weight = position - k
        need = (k,) if weight == 0.0 else (k, k + 1)
        key = (layout, np.dtype(dtype), getattr(mode_cfg, "max_levels", None),
               int(np.size(mesh.sigma)))
        if key != self._key:
            self._held, self._key = {}, key
        for i in need:
            if i in self._held:
                continue
            while len(self._held) > 1:      # before the read: never three in memory
                self._held.pop(next(j for j in self._held if j not in need))
            self._held[i] = self.reader.read_eddy_record(self.ds, i, self.spec, mesh, mode_cfg,
                                                         layout, dtype)
        if weight == 0.0:
            return self._held[k]
        from ..core.io import _blend
        u, v, w = (_blend(a, b, weight).astype(dtype, copy=False)
                   for a, b in zip(self._held[k], self._held[k + 1]))
        return u, v, w

    def close(self) -> None:
        """Close the files and drop the records."""
        self._held = {}
        self.ds.close()


def eddy_source(ds) -> Optional[EddySource]:
    """The source :func:`attach_eddy_velocity` hung on the dataset, or None."""
    return ds.attrs.get(EDDY_SOURCE_ATTR)


def _own_keys(text: str) -> str:
    """A refusal of the shared time code, which names the keys of the currents, with the keys of
    this block in their place."""
    return re.sub(r"\bdata\.(?=time_)", f"{_HEAD.removesuffix(': ')}.", text)


def attach_eddy_velocity(ds: "xr.Dataset", reader, mesh, config) -> "xr.Dataset":
    """Open the eddy-induced velocity beside the currents and place its records.

    Parameters
    ----------
    ds : xarray.Dataset
        The currents as the run opened them, the record-time options already applied.
    reader : class
        With ``open_eddy_velocity(spec, paths, mesh, mode_cfg, currents) -> (dataset, SourceVar)``
        (``currents``: ``ds``, whose layout decides where the velocity is needed) and
        ``read_eddy_record(ds, index, spec, mesh, mode_cfg, layout, dtype) -> (u, v, w)``.
    mesh : Mesh
    config : AppConfig
        With ``data.eddy_velocity``.

    Returns
    -------
    xarray.Dataset
        ``ds`` with the coordinate :data:`EDDY_POSITION` and the :class:`EddySource` in its
        attributes; closing it closes both.

    Raises
    ------
    ValueError
        A refusal of the reader, of the files or of the clock, among them stamps of means with a
        gap (a yearly file left out); both datasets are closed first.

    Warns
    -----
    RuntimeWarning
        ``time_averaging: mean`` on files whose time bounds put the stamps at the middle of their
        windows (FESOM2 since late 2026): every record would lie half a window early.
    """
    from ..core.config import eddy_velocity_paths
    from ..engine.streams import check_mean_stamps, place_stream
    from . import (centred_mean_text, declared_window, extract_time_info, gap_verdict,
                   missing_records, resolved_time_averaging, run_record_axis, time_axis_epoch)

    spec = replace(config.data.eddy_velocity, fill_gaps=bool(config.data.fill_gaps))
    close_currents, eddy = ds._close, None
    try:
        try:
            eddy, var = reader.open_eddy_velocity(spec, eddy_velocity_paths(config.data), mesh,
                                                  config.mode, ds)
            # both clocks count from the first raw record of the currents
            axis = place_stream(spec.name, spec, var, *(time_axis_epoch(ds) or (None, None)))
            if spec.time_averaging == "mean":
                # what it returns warns that the middle of two stamps is not that of the month or
                # year: under two days, nothing for records of this length
                check_mean_stamps(axis.source_seconds, axis.months, axis.source_labels,
                                  np.arange(axis.seconds.size), name=spec.name,
                                  n_records=axis.seconds.size, where=spec.prefix.removesuffix(": "))
                if var.centred and spec.time_offset is None and axis.seconds.size > 1:
                    warnings.warn(centred_mean_text(f"{spec.prefix.removesuffix(': ')}.",
                                                    config.mesh.type, True),
                                  RuntimeWarning, stacklevel=2)
        except ValueError as exc:
            text = _own_keys(str(exc))
            if text == str(exc):
                raise
            raise ValueError(text) from None
        times, _ = run_record_axis(*extract_time_info(ds), int(ds.sizes["time"]),
                                   time_averaging=resolved_time_averaging(config)[0],
                                   file_dt=config.numerics.file_dt, window=declared_window(ds))
        source = EddySource(spec, eddy, axis, covered_span(axis, var, spec.time_averaging), reader)
        positions = record_positions(axis.seconds, source.covered, times)
        if spec.time_averaging == "instant" and np.isfinite(positions).any():
            read = int(np.floor(np.nanmin(positions))), int(np.ceil(np.nanmax(positions)))
            gap = missing_records(axis.source_seconds, axis.source_labels.__getitem__, read)
            if gap is not None:
                warnings.warn(gap_verdict(spec.prefix.removesuffix(": "), gap, fill=spec.fill_gaps),
                              RuntimeWarning, stacklevel=2)
        out = ds.assign_coords({EDDY_POSITION: ("time", positions)})
    except BaseException:
        if eddy is not None:
            eddy.close()
        ds.close()
        raise
    out.attrs[EDDY_SOURCE_ATTR] = source

    def close() -> None:
        try:
            if close_currents is not None:
                close_currents()
        finally:
            source.close()

    out.set_close(close)            # after assign_coords, which drops the hook
    return out


def eddy_velocity_line(ds: "xr.Dataset", mesh, mode_cfg) -> str:
    """One line for the run and ``kelp info``: the variables and their place, the axes, the records
    and the speed in the first of them, over all layers in the water, in the place and on the axes
    in which it is added.

    Raises
    ------
    ValueError
        The first record has no value.
    """
    source = eddy_source(ds)
    spec, axis = source.spec, source.axis
    place, current = (source.reader.probe_uv_layout(d, names, mesh)
                      for d, names in ((source.ds, spec), (ds, mode_cfg)))
    axes = ("axes geographic" if spec.axes is None else
            f"axes [{', '.join(f'{a:g}' for a in spec.axes)}] turned to geographic")
    first, last = (axis.iso(axis.seconds[k]).split("T")[0] for k in (0, -1))
    records = (f"one record {first}, constant" if axis.seconds.size == 1 else
               f"{axis.seconds.size} records {first} .. {last}")
    u, v, _ = source.at(0.0, mesh, mode_cfg, current, np.float64)
    top, bed = source.reader.water_layers(mesh, current)
    layer = np.arange(u.shape[0])[:, None]
    water = np.ones(u.shape, dtype=bool)
    if top is not None:
        water &= layer >= top
    if bed is not None:
        water &= layer <= bed
    speed = 100.0 * np.hypot(u, v)[water]
    return (f"  {'Eddy velocity:':<19}added to the current: {spec.var_u}, {spec.var_v} ({place}s"
            f"{'' if place == current else f', mean to the {current}s'}), {spec.var_w}; {axes}; "
            f"{axis.clock_text}, {records}; first record: median {np.median(speed):#.3g}, "
            f"largest {speed.max():#.3g} cm/s")


def eddy_velocity_attributes(ds: "xr.Dataset") -> Dict[str, str]:
    """The global attributes of the trajectories, as those of a stream
    (:func:`kelp.engine.streams.stream_attributes`): ``eddy_velocity``, the settings as canonical
    JSON with each entry of ``path`` reduced to its file name, so that shards and resumed legs with
    their files in another folder agree, and ``eddy_velocity_time``, ``"<clock>; <first> ..
    <last>; <interval>"``."""
    from ..engine.streams import _intervals_text
    source = eddy_source(ds)
    axis, settings = source.axis, source.spec.canonical()
    settings["path"] = [Path(p).name for p in settings["path"]]
    return {"eddy_velocity": json.dumps(settings, sort_keys=True, separators=(",", ":")),
            "eddy_velocity_time": f"{axis.clock_text}; {axis.iso(axis.seconds[0])} .. "
                                  f"{axis.iso(axis.seconds[-1])}; {_intervals_text(axis)}"}


def refuse_outside_eddy_records(config, ds, *, start_idx: int, sim_time_start: Optional[float],
                                file_times, n_time_total: int, temporal_interp: bool, dt: float,
                                cyc, n_steps: int) -> None:
    """Refuse a run that leaves the time the eddy records cover (:func:`covered_span`).

    Every record of the current a realization reaches must lie in it, from its start to its end; a
    run that starts and ends between two records must have it reach between them.  So the run itself
    leaves it by less than one interval of the currents.  ``time.on_exhausted: cycle`` repeats every
    record of the currents: all must lie in it.  The run, ``kelp info`` and
    ``kelp.statistics.FlowSampler`` call it with the clock they resolved, after the refusals of the
    starts and before any output exists.

    Raises
    ------
    ValueError
        Naming the time covered, the first record outside in the direction of the run, and the ways
        out.
    """
    from . import (_index_to_sim_time, _instant_text, _reached_records, _realization_starts,
                   time_axis_epoch)
    source = eddy_source(ds)
    low, high = source.covered
    ft = np.asarray(file_times, dtype=np.float64)[:n_time_total]
    direction = 1 if config.mode.time_dir >= 0 else -1
    repeats = config.time.on_exhausted == "cycle"
    starts = [(0, None)] if repeats else _realization_starts(
        start_idx, sim_time_start, num_runs=config.time.num_runs,
        run_interval=config.time.run_interval, file_times=ft, n_time_total=n_time_total,
        on_exhausted="stop", dt=dt, cyc=cyc)
    for number, (index, start) in enumerate(starts):
        if repeats:
            reached = ft
        elif temporal_interp:
            if start is None:
                start = _index_to_sim_time(index, ft, n_time_total, "stop", dt=dt, cycle=None)
            reached, _ = _reached_records(ft, on_exhausted="stop", cycle=None, dt=abs(float(dt)),
                                          sim_time=start, n_steps=n_steps, direction=direction)
            if not reached.size:            # the run lies between two records
                after = int(np.searchsorted(ft, start))
                pair = ft[after - 1:after + 1]
                reached = pair[:0] if pair[0] <= high and pair[1] >= low else pair
        else:                               # a record a step, and the one the last step moves to
            steps = index + direction * np.arange(int(n_steps) + 1)
            reached = ft[steps[(steps >= 0) & (steps < ft.size)]]
        outside = reached[(reached < low - _ON_RECORD_S) | (reached > high + _ON_RECORD_S)]
        if outside.size:
            break
    else:
        return
    epoch = time_axis_epoch(ds)
    if source.spec.time_averaging == "mean":        # shown without the allowance
        low += _start_allowance(float(source.axis.source_seconds[1]))
    if repeats:
        who = "time.on_exhausted: cycle repeats every record of the currents, also that of"
        valid = "currents of that time alone, files of the eddy-induced velocity for all currents"
    else:
        who = (f"realization {number}" if len(starts) > 1 else "the run") + " reads the current of"
        valid = "a run inside that time, files of the eddy-induced velocity for the whole run"
    raise ValueError(
        f"{_HEAD}its {source.axis.seconds.size} records cover {_instant_text(low, epoch)} to "
        f"{_instant_text(high, epoch)} ({source.axis.clock_text}), but {who} "
        f"{_instant_text(float(outside[0]), epoch)}; valid: {valid}, or one record alone, which "
        "stays constant")
