"""The time step of the vertical ``A_z`` kick: its stability bound and its sub-steps.

The Euler step of the kick holds ``A_z`` and its slope over the whole step.  Where
the slope changes with depth (``A_z''``, the bottom of a mixed layer), a step that
is not short against ``1/|A_z''|`` carries particles out of the layers of strong
mixing by the numerics alone.  Shared by the vertical column step of the physics
modules (``engine/column.py``, ``engine/preflight.py``) and by the core kick of the
runs without one (``tracking.py``).
"""
from __future__ import annotations

import math
from typing import Iterable, NamedTuple, Optional, Tuple

import numpy as np

__all__ = ["DEFAULT_AZ_GUARD_F", "AzColumns", "AzRecordMonitor", "az_columns",
           "az_curvature_bound", "az_sub_steps", "az_warning_text"]

#: the factor of the A_z curvature bound when numerics.diffusion.az_guard_f is not set
DEFAULT_AZ_GUARD_F = 0.01


class AzColumns(NamedTuple):
    """The interfaces ``(K,)`` of an ``A_z`` field ``(K, N)`` and the bed of each of its ``N``
    columns (m, positive down); ``partial_bottom``: a bed may lie between two interfaces, with
    ``A_z`` falling to 0 there."""
    z_levels: np.ndarray
    depth: np.ndarray
    partial_bottom: bool


def az_columns(mesh) -> AzColumns:
    """The columns ``VelocityField.az`` lives on: the cells down to their floors on a 3-D mesh
    with velocities on the cell sides (``sides.az_columns``), else the nodes."""
    if mesh.sides is not None and mesh.sides.vertical is not None:
        return AzColumns(*mesh.sides.az_columns, partial_bottom=True)
    return AzColumns(mesh.z_levels, mesh.depth, partial_bottom=False)


def az_sub_steps(dt: float, dt_sub_max: Optional[float]) -> int:
    """The number of sub-steps of the kick in a step of ``dt`` seconds, none longer than
    ``dt_sub_max`` (None: 1)."""
    return 1 if dt_sub_max is None else max(1, math.ceil(abs(float(dt)) / float(dt_sub_max)))


def az_curvature_bound(az: np.ndarray, z_levels: np.ndarray, depth: np.ndarray, f: float,
                       dt_sub: Optional[float] = None, *,
                       partial_bottom: bool = False) -> Tuple[float, float, float]:
    """The stability bound of the ``A_z`` kick from the curvature of ``A_z``.

    ``A_z`` is piecewise linear between the interfaces, so its second
    derivative is the slope change at an interface ``k``:
    ``A'' = (s_k - s_{k-1}) / (0.5·(Δz_k + Δz_{k-1}))`` with ``s_j = (A[j+1] -
    A[j]) / Δz_j``.  Only interior interfaces (``1 <= k <= K-2``) whose two
    adjacent segments are wet at node ``n`` (``z_levels[k+1] <= depth[n]``)
    and whose ``A''`` is finite enter.  With ``partial_bottom`` also the
    interface above a bed between two interfaces: ``s_k`` is the slope of the
    stored line and ``Δz_k`` the part of the segment above the bed.

    Parameters
    ----------
    az : ndarray (K, N)
        ``A_z`` at the interfaces of every node, m² s⁻¹.
    z_levels : ndarray (K,)
        The interface depths, m, positive down.
    depth : ndarray (N,)
        The bed depth of every node, m.
    f : float
        The factor of the bound.
    dt_sub : float, optional
        The sub-step whose violations are counted.
    partial_bottom : bool
        As in :class:`AzColumns`.

    Returns
    -------
    (min_timescale, bound, violating_share) : three floats
        ``min 1/|A''|`` over the finite non-zero entries (``inf`` when there
        is none), ``f`` times it, and the share of the entries with
        ``dt_sub·|A''| > f`` (0.0 without ``dt_sub`` or without a finite
        non-zero entry).
    """
    from .diffusion import _az_curvature_scan
    az = np.ascontiguousarray(az, dtype=np.float64)
    z = np.ascontiguousarray(z_levels, dtype=np.float64)
    depth = np.ascontiguousarray(depth, dtype=np.float64)
    if az.ndim != 2 or az.shape[0] != z.shape[0] or az.shape[1] != depth.shape[0]:
        raise ValueError(f"az_curvature_bound: A_z of shape {az.shape} for {z.shape[0]} "
                         f"interfaces and {depth.shape[0]} nodes; valid: (interfaces, nodes)")
    if z.shape[0] < 3 or depth.shape[0] == 0:
        return math.inf, math.inf, 0.0
    of_node = np.zeros(depth.shape[0], dtype=np.float64)
    entries, violating = _az_curvature_scan(
        az, z, depth, 0.0 if dt_sub is None else float(dt_sub), float(f), of_node,
        bool(partial_bottom))
    largest = float(of_node.max())
    if largest == 0.0:
        return math.inf, math.inf, 0.0
    min_timescale = 1.0 / largest
    return (min_timescale, f * min_timescale,
            0.0 if dt_sub is None else int(violating) / int(entries))


def _two_digits_down(x: float) -> float:
    """``x`` > 0 rounded down to two significant digits."""
    unit = 10.0 ** (math.floor(math.log10(x)) - 1)
    return float(f"{math.floor(x / unit * (1.0 + 1e-12)) * unit:.2g}")


def az_warning_text(dt: float, dt_sub: float, bound: float, f: float, share: float,
                    where: str) -> str:
    """What the user should know when the kick's step ``dt_sub`` exceeds ``bound`` at the
    share ``share`` of the wet interior interfaces of ``where`` (a record)."""
    step = _two_digits_down(bound)
    return (f"the A_z kick: its step of {dt_sub:g} s is {dt_sub * f / bound:.2g} times the shortest "
            f"1/|A_z''| of {where}: particles leave the layers of strong mixing by the numerics "
            "alone (in test profiles 1 % of them at 0.01 times, 4 to 10 % at 0.1, 17 to 33 % at "
            "0.5); set numerics.diffusion.az_dt_sub_max: "
            f"{step:g} (N_sub = {az_sub_steps(dt, step)} sub-steps "
            f"of the kick in each step of {abs(float(dt)):g} s) or a smaller numerics.dt; the "
            f"bound az_guard_f = {f:g} times 1/|A_z''|, {bound:g} s, is exceeded at {share:.3%} of "
            "the wet interior interfaces (docs/diffusion.md §7)")


class AzRecordMonitor:
    """The bound of the ``A_z`` kick over the records a run reads.

    Parameters
    ----------
    z_levels, depth, partial_bottom
        As in :func:`az_curvature_bound`.
    dt, dt_sub : float
        The step and the sub-step of the kick (nominal, s).
    f : float or None
        ``numerics.diffusion.az_guard_f`` (None: ``DEFAULT_AZ_GUARD_F``).
    file_times : float array or None
        The record times (s), named in the texts.
    epoch : (str, str) or None
        ``(units, calendar)`` of those times (``readers.time_axis_epoch``): the
        records are then named by their date.
    warned : bool
        The run was warned of its first record already.
    """

    def __init__(self, z_levels, depth, *, dt: float, dt_sub: float, f: Optional[float],
                 file_times=None, epoch: Optional[Tuple[str, str]] = None,
                 warned: bool = False, partial_bottom: bool = False) -> None:
        self._z, self._depth, self._partial_bottom = z_levels, depth, partial_bottom
        self._dt, self._dt_sub = abs(float(dt)), float(dt_sub)
        self._f = DEFAULT_AZ_GUARD_F if f is None else float(f)
        self._file_times = None if file_times is None else np.asarray(file_times)
        self._epoch = epoch
        self._warned = bool(warned)
        self._checked: set = set()
        self._first = True
        #: (bound, share, record) of the record with the smallest bound
        self._worst: Tuple[float, float, int] = (math.inf, 0.0, -1)
        self._max_share = 0.0

    def _record_name(self, index: int) -> str:
        if self._file_times is not None and 0 <= index < len(self._file_times):
            t = float(self._file_times[index])
            if self._epoch is None:
                return f"the record at t = {t:g} s"
            import cftime
            date = cftime.num2date(round(t), self._epoch[0], calendar=self._epoch[1])
            return f"the record of {date.isoformat(' ', 'minutes')}"
        return f"record {index}"

    def _text(self) -> str:
        bound, share, index = self._worst
        return az_warning_text(self._dt, self._dt_sub, bound, self._f, share,
                               self._record_name(index))

    def visit(self, records: Iterable[Tuple[int, object]]) -> Optional[str]:
        """Check the ``A_z`` field of each record not checked before.

        ``records`` are ``(record index, payload)`` pairs: the payloads of the
        records a step reads (never a blend of two).  Returns the warning of the
        records of the first call when their bound is exceeded and the run was not
        warned yet, else None: a later record is told at the end
        (:meth:`end_warning`), so a run warns once.
        """
        for index, payload in records:
            index = int(index)
            if index in self._checked:
                continue
            az = getattr(payload, "az", None)
            if az is None:
                continue
            self._checked.add(index)
            _timescale, bound, share = az_curvature_bound(az, self._z, self._depth, self._f,
                                                          self._dt_sub,
                                                          partial_bottom=self._partial_bottom)
            if bound < self._worst[0]:
                self._worst = (bound, share, index)
            self._max_share = max(self._max_share, share)
        first, self._first = self._first, False
        if not first or self._warned or self._max_share == 0.0:
            return None
        self._warned = True
        return self._text()

    def end_warning(self) -> Optional[str]:
        """The warning of a run whose first records kept the bound and a later one did not,
        with the record of the smallest bound; else None."""
        if self._warned or self._max_share == 0.0:
            return None
        self._warned = True
        return self._text()

    def summary_line(self) -> Optional[str]:
        """The end-of-run line: the smallest bound, its record and the largest share over the
        records checked (None when none was)."""
        if not self._checked:
            return None
        bound, _share, index = self._worst
        text = (f"{bound:g} s at {self._record_name(index)}" if math.isfinite(bound)
                else "none (A_z linear)")
        line = (f"  {'A_z records:':<19}{len(self._checked)} checked, min bound {text} "
                f"(f {self._f:g}), largest share above it {self._max_share:.3%} "
                f"(dt_sub {self._dt_sub:g} s)")
        if self._max_share > 0.0:
            line += f"; numerics.diffusion.az_dt_sub_max: {_two_digits_down(bound):g} keeps it"
        return line
