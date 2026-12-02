"""Particle weights in fixed point (``statistics.weights``, items with ``weighted: true``).

The weight ``w_p`` of a particle is the fifth column of its seed row
(``core.release.read_seed_weights``; a pulsed release tiles it).  The items
add the integer ``q_p = rint(w_p / quantum)`` (int64, half to even) where a
count adds 1, so weighted sums stay exact integers like the counts and add
exactly across legs, shards and jobs.  :func:`resolve_weights` forms ``q_p``
once per leg and refuses, before any output, what fixed point cannot hold.

The module is import-light (NumPy only): ``kelp info`` uses it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import WeightsSpec

#: ``|w / quantum|`` must stay below this: every float64 below it rounds to an
#: exact int64, and 512 such terms add without wrapping int64.
_Q_LIMIT = 2.0 ** 53
#: The chunk of the exact sum: 512 values below 2**53 sum below 2**62 in int64.
_SUM_CHUNK = 512


@dataclass(frozen=True, eq=False)
class ParticleWeights:
    """The integer weights of one run's particles (:func:`resolve_weights`).

    Attributes
    ----------
    q : numpy.ndarray
        int64 ``(P,)``, ``rint(w_p / quantum)``; read-only.
    quantum : float
        The value of one integer unit (``statistics.weights.quantum``).
    units : str or None
        The unit of the weights (``statistics.weights.units``).
    max_abs_q : int
        ``max |q_p|`` (0 when every weight is zero).
    max_rel_error : float
        The largest relative rounding error ``|q_p * quantum - w_p| / |w_p|`` over
        the non-zero weights (0.0 when every weight is zero).
    sum_q : int
        ``sum of q_p``, an exact Python integer (never an int64 sum).
    sha256 : str
        Hex SHA-256 of ``q`` as little-endian int64 bytes.
    """
    q: np.ndarray
    quantum: float
    units: Optional[str]
    max_abs_q: int
    max_rel_error: float
    sum_q: int
    sha256: str

    @property
    def n(self) -> int:
        """The number of particles ``P``."""
        return int(self.q.size)

    @property
    def max_term(self) -> int:
        """The headroom term ``max(1, max |q_p|)`` (an all-zero run counts as 1)."""
        return max(1, int(self.max_abs_q))

    def summary_line(self) -> str:
        """The ``weights:`` line of the run's "Statistics:" summary and of
        ``kelp info``: the quantum and the units, ``max |q_p|`` and the
        largest relative rounding error (without the leading indent)."""
        units = "" if self.units is None else f" {self.units}"
        return (f"weights: quantum {self.quantum!r}{units}, max |q_p| = {self.max_abs_q}, "
                f"largest relative rounding error {self.max_rel_error:.3g}")

    def record(self) -> Dict[str, Any]:
        """The fields of the compatibility record: ``quantum``, ``units``,
        ``particles``, ``sum_q`` (exact) and ``sha256``."""
        return {"quantum": self.quantum, "units": self.units, "particles": self.n,
                "sum_q": self.sum_q, "sha256": self.sha256}


def _exact_sum(q: np.ndarray) -> int:
    """``sum(q)`` as a Python integer: int64 sums of chunks of :data:`_SUM_CHUNK`
    values (``|q| < 2**53``: no chunk wraps), added as Python integers."""
    full = q.size - q.size % _SUM_CHUNK
    total = sum(q[:full].reshape(-1, _SUM_CHUNK).sum(axis=1).tolist()) if full else 0
    return int(total) + int(q[full:].sum())


def resolve_weights(spec: WeightsSpec, weights, *, n_particles: int) -> ParticleWeights:
    """Form the integer weights ``q_p = rint(w_p / quantum)`` of a run's particles.

    Parameters
    ----------
    spec : WeightsSpec
        ``statistics.weights`` (``quantum``, ``units``).
    weights : array_like
        float, one weight per particle of the run, in the run's order (the
        fifth seed column; a pulsed release tiled by ``time.n_pulses``).
    n_particles : int
        The run's particles ``P``.

    Returns
    -------
    ParticleWeights
        ``q`` int64 and read-only (half to even, as :func:`numpy.rint`), with
        ``max |q_p|``, the largest relative rounding error, the exact sum and
        the SHA-256 of the ``q_p`` bytes.

    Raises
    ------
    ValueError
        Each message starts with ``statistics.weights:``, checked in this
        order: a number of weights other than ``n_particles``; a weight that
        is not finite (the first particle index); ``|w_p / quantum| >= 2**53``
        (the first particle index and its weight; a larger quantum is the way
        out); non-zero weights whose ``q_p`` is 0 (their count and the smallest
        ``|w|`` among them; a quantum at most that weight keeps them).
    """
    n = int(n_particles)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != n:
        got = f"{w.shape[0]} weights" if w.ndim == 1 else f"weights of shape {w.shape}"
        raise ValueError(f"statistics.weights: {got} for {n} particles; valid: one weight per "
                         "particle of the run, in its order (a pulsed release tiles the seed "
                         "column)")
    bad = ~np.isfinite(w)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"statistics.weights: the weight of particle {i} is not finite "
                         f"({float(w[i])!r}); valid: a finite number")
    quantum = float(spec.quantum)
    ratio = w / quantum
    big = np.abs(ratio) >= _Q_LIMIT
    if big.any():
        i = int(np.flatnonzero(big)[0])
        raise ValueError(f"statistics.weights: particle {i} has the weight {float(w[i])!r}, "
                         f"|w / quantum| = {abs(float(ratio[i]))!r} >= 2**53 at quantum "
                         f"{quantum!r}; valid: a larger quantum")
    q = np.rint(ratio).astype(np.int64)
    nonzero = w != 0.0
    lost = nonzero & (q == 0)
    if lost.any():
        idx = np.flatnonzero(lost)
        k = int(idx.size)
        j = int(idx[np.argmin(np.abs(w[idx]))])
        smallest = abs(float(w[j]))
        what = f"{k} non-zero weights round" if k != 1 else "1 non-zero weight rounds"
        raise ValueError(f"statistics.weights: {what} to 0 at quantum {quantum!r} (the smallest "
                         f"|w| among them is {smallest!r}, particle {j}); valid: quantum <= "
                         f"{smallest!r}")
    max_abs_q = int(np.abs(q).max()) if q.size else 0
    if nonzero.any():
        wn = w[nonzero]
        max_rel_error = float(np.max(np.abs(q[nonzero] * quantum - wn) / np.abs(wn)))
    else:
        max_rel_error = 0.0
    sha = hashlib.sha256(q.astype("<i8", copy=False).tobytes()).hexdigest()
    sum_q = _exact_sum(q)
    q.flags.writeable = False
    return ParticleWeights(q=q, quantum=quantum, units=spec.units, max_abs_q=max_abs_q,
                           max_rel_error=max_rel_error, sum_q=sum_q, sha256=sha)


def record_section(record: Mapping[str, Any]) -> Dict[str, str]:
    """A weights record as a section of the compatibility record.

    Parameters
    ----------
    record : mapping
        ``{"quantum", "units", "particles", "sum_q", "sha256"}`` (``ParticleWeights.record``
        or a merged record).

    Returns
    -------
    dict
        ``{"text": <canonical JSON: keys sorted, compact; sum_q an exact JSON
        integer>, "sha256": <hex SHA-256 of the text>}``, the form of the other
        sections.
    """
    text = json.dumps(dict(record), sort_keys=True, separators=(",", ":"), default=str)
    return {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def merged_record(kind: str,
                  parts: Sequence[Tuple[int, int, Mapping[str, Any]]]) -> Dict[str, Any]:
    """The weights record of a ``shards`` or ``jobs`` merge.

    Parameters
    ----------
    kind : str
        ``"shards"`` or ``"jobs"`` (a ``legs`` merge keeps its inputs' common
        record and needs none).
    parts : sequence of (int, int, mapping)
        ``(particle_offset, particle_count, record)`` of every input in the
        output order (shards: by particle range; a jobs part has offset 0);
        ``record`` is the input's weights record (``ParticleWeights.record``
        or a merged record).

    Returns
    -------
    dict
        ``quantum`` and ``units`` of the first part (the merge has compared
        them); ``particles`` and ``sum_q`` summed as Python integers (exact
        in JSON at any size); ``sha256``: for ``shards`` the hex SHA-256 of
        the compact JSON ``[[particle_offset, particle_count, sha256], ...]``
        of the parts (so a later ``legs`` merge of shard-merged stores
        compares every shard's weights; the shards of shard-merged stores
        give another digest than the flat merge of the same shards), for
        ``jobs`` None (a jobs merge is the last).

    Raises
    ------
    ValueError
        Another ``kind``, or no part.
    """
    if kind not in ("shards", "jobs"):
        raise ValueError(f"merged_record: kind {kind!r}; valid: shards, jobs (a legs merge keeps "
                         "the record of its inputs)")
    if not parts:
        raise ValueError("merged_record: no part; valid: one (offset, count, record) per input")
    first = parts[0][2]
    particles = sum(int(rec["particles"]) for _off, _n, rec in parts)
    sum_q = sum(int(rec["sum_q"]) for _off, _n, rec in parts)
    sha: Optional[str] = None
    if kind == "shards":
        triples = [[int(off), int(n), str(rec["sha256"])] for off, n, rec in parts]
        sha = hashlib.sha256(json.dumps(triples, separators=(",", ":")).encode("utf-8")
                             ).hexdigest()
    return {"quantum": first["quantum"], "units": first["units"], "particles": int(particles),
            "sum_q": int(sum_q), "sha256": sha}


__all__ = ["ParticleWeights", "resolve_weights", "record_section", "merged_record"]
