"""Particle clusters and pair indices (``statistics.pairs``).

Cluster identifiers live in the sixth column of the seed file
(``core.release.read_seed_pairs``; a pulsed release tiles the column by
``time.n_pulses``).  Within each pulse block, particles sharing a positive
cluster id form a cluster of 2 to ``max_cluster`` members, and every unordered
pair ``(a, b)`` with ``a < b`` in the run's particle order enters the pair
list.  Cluster id 0 marks an unpaired particle.

The pair list is recomputed from the seed column at every leg start and is
never checkpointed; its digest enters the ``pairs`` section of the
compatibility record so a resume or legs merge refuses a changed column.

The module is import-light (NumPy only): ``kelp info`` uses it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import PairsSpec

#: Exclusive upper limit for exact integer representation in float64 (2**53).
_FLOAT_INT_LIMIT = float(1 << 53)


@dataclass(frozen=True, eq=False)
class ParticlePairs:
    """The resolved pair list of one run or shard (:func:`resolve_pairs`).

    Attributes
    ----------
    a, b : numpy.ndarray
        int64 ``(N,)``, read-only: local particle indices with ``a < b``,
        lexicographically sorted by ``(a, b)``.
    n_particles : int
        Number of particles in this run or shard.
    n_clusters : int
        Number of clusters across all pulse blocks.
    max_cluster : int
        Configured ``statistics.pairs.max_cluster``.
    sha256 : str
        Hex SHA-256 of the tiled cluster-id array as little-endian int64 bytes
        (empty string for :func:`empty_pairs`).
    known : bool
        True when resolved from a cluster column (:func:`resolve_pairs`),
        False for :func:`empty_pairs` (when the seed file is not on disk).
    """
    a: np.ndarray
    b: np.ndarray
    n_particles: int
    n_clusters: int
    max_cluster: int
    sha256: str
    known: bool = True

    @property
    def n(self) -> int:
        """The number of pairs ``N``."""
        return int(self.a.size)

    def record(self) -> Dict[str, Any]:
        """The fields of the ``pairs`` compatibility section: ``max_cluster``,
        ``pairs`` and ``sha256``."""
        return {
            "max_cluster": int(self.max_cluster),
            "pairs": self.n,
            "sha256": self.sha256,
        }

    def summary_line(self) -> str:
        """The ``pairs:`` line of the run summary and of ``kelp info``
        (without the leading indent)."""
        return (f"pairs: {self.n} pairs in {self.n_clusters} clusters "
                f"(max_cluster {int(self.max_cluster)})")


def empty_pairs(spec: PairsSpec) -> ParticlePairs:
    """An unknown empty :class:`ParticlePairs` stand-in for ``kelp info``
    when the seed file does not exist on disk.

    Parameters
    ----------
    spec : PairsSpec
        ``statistics.pairs``.

    Returns
    -------
    ParticlePairs
        Zero pairs, ``known=False``, carrying ``spec.max_cluster``.
    """
    empty = np.empty(0, dtype=np.int64)
    empty.flags.writeable = False
    return ParticlePairs(
        a=empty, b=empty, n_particles=0, n_clusters=0,
        max_cluster=int(spec.max_cluster), sha256="", known=False,
    )


def _as_cluster_ids(ids, n_particles: int, particle_offset: int) -> np.ndarray:
    """Validate and convert ``ids`` to a 1-D int64 array of non-negative integers."""
    raw = np.asarray(ids)
    if raw.ndim != 1 or raw.shape[0] != n_particles:
        got = f"{raw.shape[0]} ids" if raw.ndim == 1 else f"ids of shape {raw.shape}"
        raise ValueError(
            f"statistics.pairs: {got} for {n_particles} particles; valid: one cluster id "
            "per particle of the run, in its order (a pulsed release tiles the sixth seed "
            "column)"
        )
    if n_particles == 0:
        return np.empty(0, dtype=np.int64)
    if np.issubdtype(raw.dtype, np.integer) and not np.issubdtype(raw.dtype, np.bool_):
        if np.issubdtype(raw.dtype, np.unsignedinteger):
            too_big = raw > np.uint64(np.iinfo(np.int64).max)
            if too_big.any():
                i = int(np.flatnonzero(too_big)[0])
                raise ValueError(
                    f"statistics.pairs: the cluster id of particle {particle_offset + i} "
                    f"is {int(raw[i])}; valid: a whole number >= 0"
                )
        arr = raw.astype(np.int64, copy=False)
        neg = arr < 0
        if neg.any():
            i = int(np.flatnonzero(neg)[0])
            raise ValueError(
                f"statistics.pairs: the cluster id of particle {particle_offset + i} "
                f"is {int(arr[i])}; valid: a whole number >= 0"
            )
        return arr
    if np.issubdtype(raw.dtype, np.floating):
        bad = (~np.isfinite(raw)) | (raw < 0) | (np.floor(raw) != raw) | (raw >= _FLOAT_INT_LIMIT)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"statistics.pairs: the cluster id of particle {particle_offset + i} "
                f"is {float(raw[i])!r}; valid: a whole number >= 0"
            )
        return raw.astype(np.int64)
    raise ValueError(
        f"statistics.pairs: the cluster id of particle {particle_offset} is {raw[0]!r}; "
        "valid: a whole number >= 0"
    )


def resolve_pairs(spec: PairsSpec, ids, *, n_particles: int, n_pulses: int = 1,
                  particle_offset: int = 0) -> ParticlePairs:
    """Resolve a run's cluster-id column into sorted local pairs ``(a, b)``.

    The id array is split into ``n_pulses`` equal blocks of ``S = n_particles //
    n_pulses`` rows and clusters are formed independently within each block so
    pairs never join particles of different pulses.

    Parameters
    ----------
    spec : PairsSpec
        ``statistics.pairs`` (``max_cluster``).
    ids : array_like
        Non-negative whole numbers, one per particle of the run (the sixth seed
        column tiled by ``time.n_pulses``); 0 means unpaired.
    n_particles : int
        Number of particles in the run or shard.
    n_pulses : int, default 1
        Number of pulses in the release.
    particle_offset : int, default 0
        Global index of the first particle of this run or shard (used for
        refusal messages only; returned ``a`` and ``b`` are local indices).

    Returns
    -------
    ParticlePairs
        Read-only ``a`` and ``b`` (int64, ``a < b``, sorted by ``(a, b)``),
        cluster count and SHA-256 of the tiled int64 ids.

    Raises
    ------
    ValueError
        Wrong id length, ``n_particles`` not divisible by ``n_pulses``, a
        non-whole or negative id, a cluster with one member in a pulse block,
        or a cluster with more than ``spec.max_cluster`` members.
    """
    n = int(n_particles)
    pulses = int(n_pulses)
    offset = int(particle_offset)
    max_cluster = int(spec.max_cluster)
    arr = _as_cluster_ids(ids, n, offset)
    if pulses < 1 or n % pulses != 0:
        raise ValueError(
            f"statistics.pairs: {n} particles are not {pulses} equal pulses; "
            "valid: a particle count that is a multiple of time.n_pulses"
        )

    block_len = n // pulses
    a_parts: List[np.ndarray] = []
    b_parts: List[np.ndarray] = []
    n_clusters = 0

    for pulse in range(pulses):
        base = pulse * block_len
        block = arr[base:base + block_len]
        pos_idx = np.flatnonzero(block > 0)
        if pos_idx.size == 0:
            continue
        pos_ids = block[pos_idx]
        order = np.argsort(pos_ids, kind="stable")
        s_ids = pos_ids[order]
        s_loc = pos_idx[order]

        diff = np.flatnonzero(s_ids[1:] != s_ids[:-1]) + 1
        n_runs = 1 + int(diff.size)
        starts = np.empty(n_runs, dtype=np.int64)
        starts[0] = 0
        if diff.size:
            starts[1:] = diff
        ends = np.empty(n_runs, dtype=np.int64)
        ends[:-1] = starts[1:]
        ends[-1] = s_ids.size
        sizes = ends - starts
        run_ids = s_ids[starts]

        ones = np.flatnonzero(sizes == 1)
        if ones.size:
            best = int(ones[int(np.argmin(s_loc[starts[ones]]))])
            cid = int(run_ids[best])
            loc_in_block = int(s_loc[starts[best]])
            g_idx = offset + base + loc_in_block
            seed_row = loc_in_block + 1
            raise ValueError(
                f"statistics.pairs: the cluster {cid} has one member in this run "
                f"(particle {g_idx}, seed row {seed_row}); valid: clusters of 2 to "
                f"{max_cluster} particles; a shard must be cut by "
                "utils/split_seeds.py --keep-pairs"
            )

        oversized = np.flatnonzero(sizes > max_cluster)
        if oversized.size:
            best = int(oversized[int(np.argmin(s_loc[starts[oversized]]))])
            cid = int(run_ids[best])
            sz = int(sizes[best])
            raise ValueError(
                f"statistics.pairs: the cluster {cid} has {sz} members, more than "
                f"max_cluster {max_cluster}; valid: statistics.pairs.max_cluster >= {sz} "
                "(at most 8)"
            )

        n_clusters += n_runs
        for sz in range(2, max_cluster + 1):
            mask = sizes == sz
            if not mask.any():
                continue
            st_s = starts[mask]
            cols = st_s[:, None] + np.arange(sz, dtype=np.int64)[None, :]
            members = s_loc[cols] + base
            ii, jj = np.triu_indices(sz, 1)
            a_parts.append(members[:, ii].ravel())
            b_parts.append(members[:, jj].ravel())

    if a_parts:
        a = np.concatenate(a_parts).astype(np.int64, copy=False)
        b = np.concatenate(b_parts).astype(np.int64, copy=False)
        lex = np.lexsort((b, a))
        a = np.ascontiguousarray(a[lex], dtype=np.int64)
        b = np.ascontiguousarray(b[lex], dtype=np.int64)
    else:
        a = np.empty(0, dtype=np.int64)
        b = np.empty(0, dtype=np.int64)
    a.flags.writeable = False
    b.flags.writeable = False
    sha = hashlib.sha256(arr.astype("<i8", copy=False).tobytes()).hexdigest()
    return ParticlePairs(
        a=a, b=b, n_particles=n, n_clusters=n_clusters,
        max_cluster=max_cluster, sha256=sha, known=True,
    )


def check_members(pairs: ParticlePairs, *, release_step: np.ndarray,
                  cohort: Optional[np.ndarray] = None,
                  group: Optional[np.ndarray] = None,
                  particle_offset: int = 0) -> None:
    """Verify that paired particles share their release step, cohort and group.

    Parameters
    ----------
    pairs : ParticlePairs
        Resolved pairs of the run or shard.
    release_step : numpy.ndarray
        int64 ``(P,)`` per-particle release steps.
    cohort : numpy.ndarray, optional
        int32 ``(P,)`` per-particle cohort indices (-1 for none).
    group : numpy.ndarray, optional
        int32 ``(P,)`` per-particle group indices.
    particle_offset : int, default 0
        Global index of the first particle (for refusal messages).

    Raises
    ------
    ValueError
        The first pair whose members disagree in release step, cohort or group,
        naming both global particle indices and both values.
    """
    if pairs.n == 0:
        return
    a, b = pairs.a, pairs.b
    off = int(particle_offset)
    checks = (("release steps", release_step), ("cohorts", cohort), ("groups", group))
    for what, arr in checks:
        if arr is None:
            continue
        vals = np.asarray(arr)
        if vals.ndim != 1 or vals.shape[0] != pairs.n_particles:
            raise ValueError(
                f"statistics.pairs: {what} array has shape {vals.shape} for "
                f"{pairs.n_particles} particles"
            )
        va = vals[a]
        vb = vals[b]
        diff = np.flatnonzero(va != vb)
        if diff.size:
            k = int(diff[0])
            ga, gb = off + int(a[k]), off + int(b[k])
            raise ValueError(
                f"statistics.pairs: particles {ga} and {gb} of one cluster have the "
                f"{what} {int(va[k])} and {int(vb[k])}; valid: one release time, "
                "cohort and group per cluster"
            )


def merged_record(kind: str,
                  parts: Sequence[Tuple[int, int, Mapping[str, Any]]]) -> Dict[str, Any]:
    """The ``pairs`` compatibility record of a ``shards`` or ``jobs`` merge.

    Parameters
    ----------
    kind : str
        ``"shards"`` or ``"jobs"`` (a ``legs`` merge keeps its inputs' common
        record and needs none).
    parts : sequence of (int, int, mapping)
        ``(particle_offset, particle_count, record)`` of every input in output
        order (shards by particle range; jobs with offset 0).

    Returns
    -------
    dict
        ``max_cluster`` of the first input, ``pairs`` summed as a Python
        integer, and ``sha256``: for ``shards`` the hex SHA-256 of compact JSON
        ``[[particle_offset, particle_count, sha256], ...]``, for ``jobs``
        ``None``.

    Raises
    ------
    ValueError
        Unsupported ``kind`` or empty ``parts``.
    """
    if kind not in ("shards", "jobs"):
        raise ValueError(
            f"merged_record: kind {kind!r}; valid: shards, jobs (a legs merge keeps "
            "the record of its inputs)"
        )
    if not parts:
        raise ValueError("merged_record: no part; valid: one (offset, count, record) per input")
    first = parts[0][2]
    total_pairs = sum(int(rec["pairs"]) for _off, _n, rec in parts)
    sha: Optional[str] = None
    if kind == "shards":
        triples = [[int(off), int(n), str(rec["sha256"])] for off, n, rec in parts]
        sha = hashlib.sha256(
            json.dumps(triples, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    return {
        "max_cluster": int(first["max_cluster"]),
        "pairs": int(total_pairs),
        "sha256": sha,
    }


__all__ = ["ParticlePairs", "resolve_pairs", "empty_pairs", "check_members", "merged_record"]
