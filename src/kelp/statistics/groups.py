"""Per-particle groups (``statistics.groups``) and trajectory-key checks.

A groups file is a NetCDF dataset with one row dimension (of any name),
integer ``particle`` (global index in its run, pulses included), optional
integer ``job`` (without it, every row belongs to the reading run's job),
and the configured integer group variable (values >= 0).  Optional global
attributes record ``group_values`` (the sorted distinct group values of the
whole file), ``trajectory_key`` (SHA-256 of the trajectory-determining
settings), ``kelp_version``, ``jobs`` (JSON list of per-job entries with
``job``, ``n_particles``, ``t_g0_hex`` and optional ``release_fingerprint``)
and ``realization`` (the realization of the first pass the groups come from).

The module is import-light: ``xarray`` and ``kelp.statistics.merge`` are
imported at call time, never at module import time.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from .config import GroupsSpec

__all__ = [
    "ParticleGroups",
    "read_group_values",
    "groups_meta",
    "load_groups",
    "trajectory_key",
    "release_fingerprint",
]


@dataclass(frozen=True, eq=False)
class ParticleGroups:
    """Resolved per-particle group indices for one run or shard.

    Attributes
    ----------
    index : numpy.ndarray
        int32 ``(P,)``, read-only: index of each particle's group value on
        :attr:`values`.
    values : numpy.ndarray
        int32 ``(K,)``, read-only: sorted distinct group values of the whole
        groups file.
    """
    index: np.ndarray
    values: np.ndarray


def _parse_jobs_attr(raw: Any, path: str) -> Dict[int, Dict[str, Any]]:
    """Decode the ``jobs`` JSON attribute into ``{job_id: entry_dict}``."""
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, list):
        raise ValueError(
            f"statistics.groups: attribute 'jobs' in {path} must be a JSON list of job "
            "entries; valid: [{job, n_particles, t_g0_hex}, ...]"
        )
    out: Dict[int, Dict[str, Any]] = {}
    for entry in data:
        if not isinstance(entry, Mapping) or "job" not in entry:
            raise ValueError(
                f"statistics.groups: malformed entry in attribute 'jobs' of {path}; "
                "valid: {job, n_particles, t_g0_hex}"
            )
        jid = int(entry["job"])
        item: Dict[str, Any] = {
            "n_particles": int(entry["n_particles"]),
            "t_g0_hex": str(entry["t_g0_hex"]),
        }
        if "release_fingerprint" in entry and entry["release_fingerprint"] is not None:
            item["release_fingerprint"] = str(entry["release_fingerprint"])
        out[jid] = item
    return out


def _check_int_dtype(dtype: np.dtype, name: str, path: str, config_path: str) -> None:
    if not np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.bool_):
        raise ValueError(
            f"{config_path}: variable {name!r} in {path} has dtype {dtype}; "
            "valid: an integer variable"
        )


def _check_structure(ds: Any, spec: GroupsSpec) -> Tuple[str, int]:
    """Verify required variables and common 1-D row dimension; return ``(dim, n_rows)``."""
    path = spec.file
    if "particle" not in ds.variables:
        raise ValueError(
            f"statistics.groups.file: {path} has no 'particle' variable; "
            "valid: a NetCDF file with 1-D integer variables 'particle' and the group variable"
        )
    if spec.var not in ds.variables:
        raise ValueError(
            f"statistics.groups.var: variable {spec.var!r} not found in {path}; "
            f"valid: {', '.join(sorted(str(k) for k in ds.variables))}"
        )
    p_var = ds["particle"]
    g_var = ds[spec.var]
    if p_var.ndim != 1:
        raise ValueError(
            f"statistics.groups.file: variable 'particle' in {path} must be 1-D, "
            f"got dims {p_var.dims}"
        )
    dim = str(p_var.dims[0])
    if g_var.dims != (dim,):
        raise ValueError(
            f"statistics.groups.var: variable {spec.var!r} in {path} has dims {g_var.dims}; "
            f"valid: ({dim!r},)"
        )
    _check_int_dtype(np.dtype(p_var.dtype), "particle", path, "statistics.groups.file")
    _check_int_dtype(np.dtype(g_var.dtype), spec.var, path, "statistics.groups.var")
    if "job" in ds.variables:
        j_var = ds["job"]
        if j_var.dims != (dim,):
            raise ValueError(
                f"statistics.groups.file: variable 'job' in {path} has dims {j_var.dims}; "
                f"valid: ({dim!r},)"
            )
        _check_int_dtype(np.dtype(j_var.dtype), "job", path, "statistics.groups.file")
    return dim, int(p_var.sizes[dim])


def _read_attr_group_values(attrs: Mapping[str, Any], path: str) -> Optional[np.ndarray]:
    if "group_values" not in attrs:
        return None
    raw = attrs["group_values"]
    arr = np.atleast_1d(np.asarray(raw, dtype=np.int32))
    if arr.ndim != 1 or arr.size == 0 or int(arr.min()) < 0:
        raise ValueError(
            f"statistics.groups: attribute group_values in {path} must be a non-empty 1-D "
            "sequence of integers >= 0"
        )
    arr = np.array(arr, dtype=np.int32, copy=True)
    arr.flags.writeable = False
    return arr


def _read_common_attrs(attrs: Mapping[str, Any], path: str) -> Dict[str, Any]:
    tkey = None if "trajectory_key" not in attrs else str(attrs["trajectory_key"])
    kver = None if "kelp_version" not in attrs else str(attrs["kelp_version"])
    jobs = None if "jobs" not in attrs else _parse_jobs_attr(attrs["jobs"], path)
    real = None if "realization" not in attrs else int(np.asarray(attrs["realization"]).item())
    return {"trajectory_key": tkey, "kelp_version": kver, "jobs": jobs, "realization": real}


def groups_meta(spec: GroupsSpec) -> Dict[str, Any]:
    """Read only the metadata and attributes of a groups file (no row data).

    Used by ``kelp info``: ``values`` is the int32 ``group_values`` attribute
    when present, else ``None``.

    Parameters
    ----------
    spec : GroupsSpec

    Returns
    -------
    dict
        ``{"values", "var", "path", "n_rows", "trajectory_key",
        "kelp_version", "jobs", "realization"}``.
    """
    import xarray as xr

    with xr.open_dataset(spec.file, decode_times=False, mask_and_scale=False) as ds:
        _dim, n_rows = _check_structure(ds, spec)
        values = _read_attr_group_values(ds.attrs, spec.file)
        common = _read_common_attrs(ds.attrs, spec.file)
    return {
        "values": values,
        "var": str(spec.var),
        "path": str(spec.file),
        "n_rows": int(n_rows),
        **common,
    }


def read_group_values(spec: GroupsSpec) -> Dict[str, Any]:
    """Read the sorted distinct group values and attributes of the whole file.

    Every group value must be an integer >= 0; when the file carries a
    ``group_values`` attribute it must equal the sorted distinct values of the
    group variable.

    Parameters
    ----------
    spec : GroupsSpec

    Returns
    -------
    dict
        ``{"values": int32 (K,) read-only, "var": str, "path": str,
        "n_rows": int, "trajectory_key": str or None,
        "kelp_version": str or None, "jobs": dict or None,
        "realization": int or None}``.
    """
    import xarray as xr

    with xr.open_dataset(spec.file, decode_times=False, mask_and_scale=False) as ds:
        _dim, n_rows = _check_structure(ds, spec)
        arr = np.asarray(ds[spec.var].values)
        if arr.size == 0:
            raise ValueError(
                f"statistics.groups.var: variable {spec.var!r} in {spec.file} has no rows; "
                "valid: at least one particle row"
            )
        min_v = int(arr.min())
        if min_v < 0:
            raise ValueError(
                f"statistics.groups.var: group values must be >= 0 (found {min_v} in "
                f"{spec.file}); valid: integer group values >= 0"
            )
        max_v = int(arr.max())
        if max_v > int(np.iinfo(np.int32).max):
            raise ValueError(
                f"statistics.groups.var: group value {max_v} in {spec.file} exceeds int32; "
                "valid: int32 values >= 0"
            )
        values = np.unique(arr).astype(np.int32)
        values.flags.writeable = False
        attr_vals = _read_attr_group_values(ds.attrs, spec.file)
        if attr_vals is not None and not np.array_equal(attr_vals, values):
            raise ValueError(
                f"statistics.groups: attribute group_values {attr_vals.tolist()} does not "
                f"equal the distinct values {values.tolist()} of {spec.var!r} in {spec.file}; "
                "valid: sorted distinct group values of the whole file"
            )
        common = _read_common_attrs(ds.attrs, spec.file)
    return {
        "values": values,
        "var": str(spec.var),
        "path": str(spec.file),
        "n_rows": int(n_rows),
        **common,
    }


def load_groups(spec: GroupsSpec, values: np.ndarray, *, job: int,
                particle_offset: int, n_particles: int) -> ParticleGroups:
    """Load the per-particle group indices for one job and particle range.

    Selects the rows with ``job == job`` (all rows when the file has no
    ``job`` variable) and ``particle_offset <= particle < particle_offset +
    n_particles``.  Every particle in the range must appear exactly once.

    Parameters
    ----------
    spec : GroupsSpec
    values : numpy.ndarray
        Sorted distinct int32 group values of the whole file (the ``group``
        coordinate).
    job : int
        Job key of the reading run.
    particle_offset : int
        Global index of the first particle of this run or shard.
    n_particles : int
        Number of particles of this run or shard.

    Returns
    -------
    ParticleGroups
    """
    import xarray as xr

    vals = np.array(values, dtype=np.int32, copy=True)
    vals.flags.writeable = False
    job_i = int(job)
    lo = int(particle_offset)
    n = int(n_particles)
    hi = lo + n

    with xr.open_dataset(spec.file, decode_times=False, mask_and_scale=False) as ds:
        _check_structure(ds, spec)
        particles = np.asarray(ds["particle"].values, dtype=np.int64)
        grp_vals = np.asarray(ds[spec.var].values, dtype=np.int64)
        has_job = "job" in ds.variables
        jobs = np.asarray(ds["job"].values, dtype=np.int64) if has_job else None

    mask = (particles >= lo) & (particles < hi)
    if has_job:
        mask &= jobs == job_i

    p_sel = particles[mask]
    g_sel = grp_vals[mask]
    loc = p_sel - lo

    counts = np.bincount(loc, minlength=n)
    missing = int(np.sum(counts == 0))
    doubled = int(np.sum(counts > 1))
    if missing > 0 or doubled > 0:
        raise ValueError(
            f"statistics.groups: {missing} particles of job {job_i} in [{lo}, {hi}) have no "
            f"row and {doubled} have more than one in {spec.file}; valid: one row per "
            "(job, particle) of the run"
        )

    ordered = np.empty(n, dtype=np.int32)
    ordered[loc] = g_sel.astype(np.int32, copy=False)

    if n == 0:
        index = np.empty(0, dtype=np.int32)
    else:
        idx = np.searchsorted(vals, ordered)
        ok = (idx < vals.size) & (vals[np.minimum(idx, vals.size - 1)] == ordered)
        if not bool(np.all(ok)):
            bad_v = int(ordered[int(np.flatnonzero(~ok)[0])])
            raise ValueError(
                f"statistics.groups: group value {bad_v} in {spec.file} is not in the "
                f"resolved group values {vals.tolist()}"
            )
        index = idx.astype(np.int32, copy=False)
    index.flags.writeable = False
    return ParticleGroups(index=index, values=vals)


def trajectory_key(compat: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of what determines the trajectories across jobs.

    Computed from the ``run``, ``resolved``, ``data_stat`` and (when present)
    ``modules`` sections of a compatibility record:

    - ``run`` without the ``time`` keys of
      :data:`~kelp.statistics.merge.JOB_TIME_KEYS`, with a set
      ``time.max_age_days`` counted only as set (jobs of one experiment may
      retire their particles at different ages; set and unset still
      differ), without
      ``mode.sample_vars``, without ``numerics.sample_interp``, and without
      ``data.ncinput_scalars`` unless ``numerics.beaching.enabled`` is true
      and ``numerics.beaching.dry_mask_var`` is set;
    - ``resolved`` without ``sample_interp`` and without ``kelp_version``;
    - ``data_stat`` without ``data.ncinput_scalars`` under the same dry-mask
      condition;
    - where ``resolved`` holds ``primary_scalars`` (modules that sample
      scalars of the run's own output, whose values may act on the
      particles), ``sample_interp`` (both) and ``data.ncinput_scalars``
      (both) are kept; ``data.ncinput_scalars`` (both) also where the
      vertical kick reads a field (``numerics.diffusion.var_az``), which
      these files may hold, and where ``resolved`` holds
      ``moving_layers_from`` (the motion of the layers is read from them);
    - ``modules`` as it is, only when the record holds it (a run with a
      non-empty ``modules:`` section), so the key of a run without modules
      is the one of earlier versions.

    Parameters
    ----------
    compat : mapping
        Compatibility record ``{section: {"text": str, "sha256": str}}``.

    Returns
    -------
    str
        64-character lowercase SHA-256 hex digest.
    """
    from .merge import JOB_TIME_KEYS

    run = json.loads(compat["run"]["text"])
    resolved = json.loads(compat["resolved"]["text"])
    data_stat = json.loads(compat["data_stat"]["text"])

    time_d = run.get("time")
    if isinstance(time_d, dict):
        for k in JOB_TIME_KEYS:
            time_d.pop(k, None)
        if time_d.get("max_age_days") is not None:
            time_d["max_age_days"] = "set"

    mode_d = run.get("mode")
    if isinstance(mode_d, dict):
        mode_d.pop("sample_vars", None)

    samples_primary = bool(isinstance(resolved, dict) and resolved.get("primary_scalars"))
    moves_layers = bool(isinstance(resolved, dict) and resolved.get("moving_layers_from"))
    num_d = run.get("numerics")
    uses_dry_mask = kicks_by_field = False
    if isinstance(num_d, dict):
        if not samples_primary:
            num_d.pop("sample_interp", None)
        beach = num_d.get("beaching")
        uses_dry_mask = bool(
            isinstance(beach, dict) and beach.get("enabled") and beach.get("dry_mask_var")
        )
        diff = num_d.get("diffusion")
        kicks_by_field = bool(isinstance(diff, dict) and diff.get("enabled")
                              and (diff.get("var_kh")
                                   or (diff.get("az_enabled") and diff.get("var_az"))))

    if not (uses_dry_mask or samples_primary or kicks_by_field or moves_layers):
        data_d = run.get("data")
        if isinstance(data_d, dict):
            data_d.pop("ncinput_scalars", None)
        if isinstance(data_stat, dict):
            data_stat.pop("data.ncinput_scalars", None)

    if isinstance(resolved, dict):
        if not samples_primary:
            resolved.pop("sample_interp", None)
        resolved.pop("kelp_version", None)

    payload = {"run": run, "resolved": resolved, "data_stat": data_stat}
    if "modules" in compat:
        payload["modules"] = json.loads(compat["modules"]["text"])
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: The tag between the release record and the seed columns of a fingerprint.
_SEED_COLUMNS_TAG = b"kelp seed columns\0"


def release_fingerprint(lon: np.ndarray, lat: np.ndarray, z: np.ndarray,
                        release_time: np.ndarray, *,
                        seed_columns: Optional[Mapping[int, np.ndarray]] = None) -> str:
    """SHA-256 hex digest of a job's release record in particle order.

    Hashes ``lon``, ``lat``, ``z`` and ``release_time`` as contiguous
    little-endian float64 arrays.  With ``seed_columns`` (the columns of the
    seed file that the run's physics modules read at release), the tag
    ``b"kelp seed columns\\0"`` follows, then for each column in ascending
    number its number as a little-endian int64 and its values as a
    little-endian float64 array; without them (``None`` or empty) the digest
    is the one of the release record alone.

    Parameters
    ----------
    lon, lat, z, release_time : array_like
        1-D float64 arrays of equal length in global particle order.
    seed_columns : mapping of int to array_like, optional
        Seed-file column number -> 1-D float64 values of equal length, in the
        same particle order.

    Returns
    -------
    str
        64-character lowercase SHA-256 hex digest.
    """
    h = hashlib.sha256()
    n: Optional[int] = None

    def add(arr) -> None:
        nonlocal n
        a = np.ascontiguousarray(arr, dtype="<f8")
        if a.ndim != 1:
            raise ValueError(f"release_fingerprint: expected 1-D array, got shape {a.shape}")
        if n is None:
            n = int(a.shape[0])
        elif int(a.shape[0]) != n:
            raise ValueError(
                f"release_fingerprint: mismatched lengths ({n} vs {a.shape[0]})"
            )
        h.update(a.tobytes())

    for arr in (lon, lat, z, release_time):
        add(arr)
    if seed_columns:
        h.update(_SEED_COLUMNS_TAG)
        for k in sorted(int(c) for c in seed_columns):
            h.update(np.array(k, dtype="<i8").tobytes())
            add(seed_columns[k])
    return h.hexdigest()
