"""The record interval of the fields a module reads from the run's own output.

A module may limit the interval between the records of a scalar of the run's own
output or of the run's own velocity (``FieldRequirement(stream="primary",
max_interval_s=..., warn_interval_s=...)``, collected in
``ResolvedModules.primary_cadence``; ``source_var`` None: the velocity, checked on
the variable of u).  :func:`check_primary_cadence` checks
it for every realization before any output, on the source stamps: the time axis
as the files hold it, before the midpoint shift of ``data.time_averaging:
mean`` and before the record-time options place anything.  The FESOM 1.4
reader resolves its record times itself, so there the resolved times are used.

The rule is the one of the auxiliary streams
(:func:`kelp.engine.streams.check_cadence`).  Under ``time.on_exhausted:
cycle`` a realization that passes the end of the axis has every interval
checked, and the seam from the last record to the first of the next pass.

A run whose modules set no limit never imports this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["PrimaryAxis", "check_primary_cadence", "not_checked_lines", "primary_axis",
           "records_of_start"]


@dataclass(frozen=True)
class PrimaryAxis:
    """The source stamps of a scalar of the run's own output.

    Attributes
    ----------
    seconds : float64 array (N,)
        Seconds from the first record, in the calendar of the axis.
    labels : tuple of str
        The stamp of each record as printed.
    where : str
        The configuration key that names the source (``data.ncinput`` or
        ``data.ncinput_scalars``).
    """
    seconds: np.ndarray
    labels: Tuple[str, ...]
    where: str


def _variable_files(config, mesh_type: str, ds, var: str) -> List[Tuple[str, Callable]]:
    """``[(path, opener)]`` of the files whose time axis is the record axis of ``var``, in
    time order, opened by the reader's own opener with the time dimension named ``time``.

    FESOM2: the yearly files of ``var`` in a folder of the yearly layout; in any other
    folder the ``u`` file, onto whose records the reader re-positions every other file of
    it; else the single file or store.  HEALPix: the store that holds ``var``.  A reader
    with ``variable_files``: what it gives.  Else ``data.ncinput``.
    """
    from .primary_ice import _conc_sources
    if mesh_type == "fesom2":
        from ..readers import _detect_engine
        from ..readers.fesom2 import _is_exact_layout
        src = Path(config.data.ncinput).expanduser()
        if (src.is_dir() and _detect_engine(src) != "zarr"
                and not _is_exact_layout(src, config.mode)):
            import xarray as xr
            first = (sorted(src.glob("u*.nc")) or sorted(src.glob("u*.zarr")))[0]
            return [(str(first), lambda: xr.open_dataset(
                str(first), engine=_detect_engine(first), decode_times=False))]
    return _conc_sources(mesh_type, ds, config, var)


def _where(config, mesh_type: str, ds, var: str) -> str:
    if mesh_type == "healpix":
        from ..readers.healpix import _scalar_store_list, _variable_sources
        path = _variable_sources(ds).get(str(var))
        stores = [str(p) for p in _scalar_store_list(config.data.ncinput_scalars)]
        if path is not None and str(path) in stores:
            return "data.ncinput_scalars"
    from ..readers import scalar_sources
    return "data.ncinput_scalars" if str(var) in scalar_sources(ds) else "data.ncinput"


def primary_axis(config, mesh_type: str, ds, var: str, file_times) -> PrimaryAxis:
    """The source stamps of ``var`` (:class:`PrimaryAxis`).

    ``ds`` is the run's opened dataset, ``file_times`` its resolved record
    times (seconds; the stamps themselves for ``fesom14`` and, with
    ``numerics.file_dt``, for an axis without record times).  An axis without
    a calendar epoch gives its unshifted record times.

    Raises
    ------
    ValueError
        The axis holds no record times and ``numerics.file_dt`` is not set.
    """
    from ..readers import extract_time_info, time_axis_epoch
    from .primary_ice import _decoded, _instants, _iso, source_axis
    where = _where(config, mesh_type, ds, var)
    epoch = time_axis_epoch(ds)
    if mesh_type == "fesom14":
        seconds = np.asarray(file_times, dtype=np.float64)
        labels = _plain_labels(seconds)
        if epoch is not None:
            stamps, _ = _instants(_decoded(ds["time"], ds["time"], where, "time coordinate"),
                                  where, epoch[1])
            labels = tuple(_iso(t) for t in stamps)
        return PrimaryAxis(seconds, labels, where)
    if epoch is None:
        times, _ = extract_time_info(ds)
        if times is None and config.numerics.file_dt is not None:
            times = file_times
        if times is None:
            raise ValueError(f"the record interval of {var} cannot be established: the time "
                             "axis holds no record times; valid: a time coordinate, or "
                             "numerics.file_dt")
        seconds = np.asarray(times, dtype=np.float64)
        return PrimaryAxis(seconds, _plain_labels(seconds), where)
    opened = []
    try:
        for path, opener in _variable_files(config, mesh_type, ds, var):
            opened.append((path, opener()))
        axis = source_axis(opened)
    finally:
        for _, d in opened:
            d.close()
    return PrimaryAxis(axis.seconds, axis.labels, where)


def _velocity_name(config, mesh_type: str, ds) -> str:
    """The variable of the run's eastward velocity, as the reader of the mesh type names it."""
    if mesh_type == "healpix":
        from ..readers.healpix import _uv_names
        return str(_uv_names(ds, config.mode)[0])
    from ..readers.fesom2 import _resolve_uv_names
    return str(_resolve_uv_names(ds, config.mode)[0])


def _plain_labels(seconds: np.ndarray) -> Tuple[str, ...]:
    return tuple(f"{t:g} s" for t in seconds)


def _wrapped(*, temporal_interp: bool, idx0: int, n_steps: int, direction: int, n_time: int,
             t_last: float, file_times, snap: float) -> bool:
    """Whether a realization under ``time.on_exhausted: cycle`` passes the end of the axis:
    in discrete mode when the record after its last step's leaves ``[0, n_time)``, in
    interpolation mode when its last time lies beyond the last record (forward) or before
    the first (backward) by more than ``snap``."""
    if not temporal_interp:
        return not 0 <= int(idx0) + int(n_steps) * int(direction) < int(n_time)
    if direction >= 0:
        return float(t_last) > float(file_times[-1]) + float(snap)
    return float(t_last) < float(file_times[0]) - float(snap)


def records_of_start(start: tuple, *, n_records: int, file_times, n_time_total: int, n_steps: int,
                     dt: float, time_dir: int, integrator: str, temporal_interp: bool,
                     on_exhausted: str, cyc: Optional[Tuple[float, float]], mean: bool
                     ) -> Tuple[np.ndarray, bool]:
    """The records that a realization from ``start`` (``(start_idx, sim_time_start)``) reads,
    ascending, and whether it passes the end of the axis under ``time.on_exhausted: cycle``
    (then all of them).  With ``mean`` the record before the first too: the midpoint of a record
    is formed from its stamp and the one before."""
    from .preflight import preflight_clock
    from .primary_ice import _snap_band, records_read
    direction = 1 if time_dir >= 0 else -1
    snap = _snap_band(integrator, bool(temporal_interp), dt)
    cycling = on_exhausted == "cycle"
    start_idx, sim_time_start = start
    idx0, t_first, t_last = preflight_clock(
        temporal_interp=bool(temporal_interp), sim_time_start=sim_time_start,
        start_idx=start_idx, file_times=file_times, n_time_total=n_time_total,
        n_steps=n_steps, dt=dt, time_dir=direction, on_exhausted=on_exhausted, cycle=cyc)
    # a start outside the axis reads across the seam as an end outside it does
    if cycling and (
            _wrapped(temporal_interp=temporal_interp, idx0=idx0, n_steps=n_steps,
                     direction=direction, n_time=n_time_total, t_last=t_last,
                     file_times=file_times, snap=snap)
            or (bool(temporal_interp) and not (float(file_times[0]) - snap <= t_first
                                               <= float(file_times[-1]) + snap))):
        return np.arange(n_records, dtype=np.int64), True
    indices = np.sort(records_read(
        temporal_interp=bool(temporal_interp), start_idx=idx0 if cycling else start_idx,
        sim_time_start=sim_time_start, file_times=file_times, n_steps=n_steps, dt=dt,
        time_dir=direction, snap=snap))
    if mean and indices.size and indices[0] > 0:
        indices = np.concatenate([[indices[0] - 1], indices])
    return indices, False


def _seam_text(axis: PrimaryAxis, role: str, seam: float, first: int, last: int) -> str:
    from .streams import _interval_text
    return (f"{axis.where}: role {role}: the interval between the last record {last} "
            f"({axis.labels[last]}) and record {first} ({axis.labels[first]}) of the next cycle is "
            f"{_interval_text(seam)}")


def check_seam(axis: PrimaryAxis, role: str, seam: float, max_s: Optional[float],
               warn_s: Optional[float], module: str, key: Optional[str], *, first: int = 0,
               last: Optional[int] = None) -> Optional[str]:
    """The rule of ``check_cadence`` on the seam of ``on_exhausted: cycle``: ``seam`` seconds from
    the record ``last`` (None: the last of the axis) to the record ``first`` of the next pass.
    The auxiliary streams use it too (``engine.streams``)."""
    from .streams import INTERVAL_TOLERANCE_S, long_interval_text
    text = _seam_text(axis, role, seam, first, axis.seconds.size - 1 if last is None else last)
    if max_s is not None and seam > float(max_s) + INTERVAL_TOLERANCE_S:
        if key:
            raise ValueError(f"{text}, longer than the limit of "
                             f"{float(max_s):g} s of modules.{module}; give the records at the "
                             f"module's cadence, or raise modules.{module}.{key}")
        raise ValueError(f"{text}, longer than the module's limit of "
                         f"{float(max_s):g} s; give the records at the module's cadence")
    if warn_s is not None and seam > float(warn_s) + INTERVAL_TOLERANCE_S:
        return f"{text}, {long_interval_text(warn_s, module, key)}"
    return None


def check_primary_cadence(config, mesh_type: str, ds, resolved, *, starts: Sequence[tuple],
                          file_times, n_time_total: int, n_steps: int, dt: float,
                          time_dir: int, temporal_interp: bool, on_exhausted: str,
                          cyc: Optional[Tuple[float, float]]) -> List[str]:
    """Check the record interval of every field of ``resolved.primary_cadence`` over the
    records each realization reads.  A refusal names the entry's key
    (``resolved.primary_cadence_keys``), else the module's own (``streams.cadence_keys``).

    Parameters
    ----------
    config : AppConfig
    mesh_type : str
        ``mesh.type``.
    ds : xarray.Dataset
        The run's opened dataset.
    resolved : ResolvedModules
    starts : sequence of (int, float or None)
        ``(start_idx, sim_time_start)`` of each realization.
    file_times, n_time_total, n_steps, dt, time_dir, temporal_interp, on_exhausted, cyc
        The run clock, as :func:`kelp.engine.preflight.preflight_clock` takes it.

    Returns
    -------
    list of str
        The warnings, each once, one for the roles with the same interval.

    Raises
    ------
    ValueError
        ``modules.<m>: [realization <k>: ]<the refusal>``.
    """
    from ..readers import resolved_time_averaging
    from .preflight import _module_error
    from .streams import cadence_keys, check_cadence, merge_roles

    mean = resolved_time_averaging(config)[0] == "mean"
    keys = cadence_keys(resolved)
    axes = {}
    notes: List[str] = []

    def check(start, module, var, role, max_s, warn_s, key) -> List[Optional[str]]:
        if var not in axes:
            axes[var] = primary_axis(config, mesh_type, ds, var, file_times)
        axis = axes[var]
        n = int(axis.seconds.size)
        indices, wrapped = records_of_start(
            start, n_records=n, file_times=file_times, n_time_total=n_time_total,
            n_steps=n_steps, dt=dt, time_dir=time_dir, integrator=config.numerics.integrator,
            temporal_interp=temporal_interp, on_exhausted=on_exhausted, cyc=cyc, mean=mean)
        out = [check_cadence(axis.seconds, axis.labels, indices, max_interval_s=max_s,
                             warn_interval_s=warn_s, name=axis.where, role=role, n_records=n,
                             where=axis.where, module=module, key=key)]
        if wrapped and cyc is not None:
            # without the exact period the cycle repeats the last interval, checked above
            seam = float(cyc[0]) - float(axis.seconds[-1] - axis.seconds[0])
            out.append(check_seam(axis, role, seam, max_s, warn_s, module, key))
        return out

    for (module, role, var, max_s, warn_s), key in zip(
            resolved.primary_cadence, resolved.primary_cadence_keys, strict=True):
        if var is None:
            var = role = _velocity_name(config, mesh_type, ds)
        key = key or keys.get(module)
        for k, start in enumerate(starts):
            try:
                texts = check(start, module, var, role, max_s, warn_s, key)
            except ValueError as exc:
                text = str(exc)
                if int(getattr(config.time, "num_runs", 1) or 1) > 1:
                    text = f"realization {k}: {text}"
                raise _module_error(module, ValueError(text)) from exc
            for text in texts:
                if text is not None and f"modules.{module}: {text}" not in notes:
                    notes.append(f"modules.{module}: {text}")
    return merge_roles(notes)


def not_checked_lines(resolved, config=None, ds=None) -> List[str]:
    """The lines of ``kelp info`` when the step or the step count of the run is not known,
    so the records it reads are not known: one per variable.  With ``config`` and the opened
    dataset ``ds`` the velocity is named by its variable, else as "the velocity"."""
    names = dict.fromkeys(c[2] for c in resolved.primary_cadence)
    velocity = "the velocity"
    if None in names and config is not None:
        velocity = _velocity_name(config, config.mesh.type, ds)
    return [f"  the record interval of {var}: not checked (kelp info needs numerics.dt and the "
            "step count)" for var in dict.fromkeys(
                velocity if name is None else name for name in names)]
