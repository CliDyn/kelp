#!/usr/bin/env python3
"""Seed particles along a section, weighted by their share of the volume transport.

Reads a job file (``utils/seed_by_transport_example.yaml``), takes the
velocity the run of its configuration reads (``kelp.statistics.FlowSampler``:
the run's mesh, data, time axis and interpolation) on a section, and writes a
five-column seed file ``lon lat depth release_sec weight`` whose weights are
the volume transport (m3 s-1) each seed carries.  A run that reads the file
with ``statistics.weights`` (and weighted items) sums those weights where the
particles cross lines or faces: the crossing's sense gives each transport its
sign, so the weighted crossings of the release section add up to the section
transport.  For that each seed is written 1 cm before the section, on the side
the particle comes from: one that starts exactly on a line crosses it only when
it leaves to the west (or south).

**The quadrature** (``kelp.statistics.seeding``): the section is cut into
pieces of at most ``max_piece_km`` as a ``crossings`` item cuts it; every
piece x depth cell (``depth_edges``, 3-D) or piece (``thickness``, 2-D) x
release instant is a cell.  The velocity normal to the piece at the cell
centre fixes ``N``, the smallest integer with ``|T| / N**2 <= max_transport``
(``|T| / N`` in 2-D, where the split is along the piece only); the velocity
is then taken again at the centre of each of the ``N x N`` sub-cells, and
each gives one seed whose weight is the magnitude of its own transport
``u_n * ds * dz / N**2``.  The "+" side of the section is the left of its
vertex order; ``direction: positive | negative | both`` keeps the sub-cells
whose transport goes toward the "+" side, away from it, or both.  A sub-cell
without velocity (dry, outside the mesh) or with zero transport gives no
seed.  In 3-D each depth cell is clipped to the run's bed
(``FlowSampler.bed_depth``: the depth a particle of the run is kept above,
or with velocities on the cell sides the floor below which they are zero): only its
wet part ``[top, min(bottom, bed)]`` is split, and a cell wholly below the
bed gives no seed.  The weights converge to the transport of the run's interpolated
velocity as ``max_transport`` shrinks; they are not the model's own face
transports.

**Release instants are rows**: every entry of ``release_sec`` (an offset
from the run's start, a whole number of ``numerics.dt``) gives its own rows,
with the velocity of the run at that release step.  The run that reads the
file keeps ``time.n_pulses`` at 1, without ``time.release_dates`` and with
one realization (the tool refuses a configuration with any of them).  The
file may be sharded (``utils/split_seeds.py``) and sorted
(``utils/sort_seeds.py``); both keep each row whole.

Refused before any data are read, each naming its key: unknown keys; a
missing ``config``, ``section``, ``release_sec``, ``max_transport`` or
``output``; ``depth_edges`` in a 2-D run or ``thickness`` in a 3-D one, both,
or neither; values out of range (``depth_edges`` start at 0 or deeper:
depth is positive down); a ``numerics.dt`` that is not a finite step above
0; a release step at or past the run's last step (``time.n_steps`` or
``time.duration_days``); a 3-D run whose partial bottom cells span the full
reference layer in depth (porous cells: the depth of such a cell is then not
its thickness); a section line with a ``depth_range``; an existing
output without ``--force``.  After the sampling: a job that yields
no seed.

Usage::

    python utils/seed_by_transport.py job.yaml [--force]
"""
from __future__ import annotations

import argparse
import math
import numbers
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from kelp.core.config import load_config as _load_run_config  # noqa: E402
from kelp.core.config import resolve_n_steps  # noqa: E402
from kelp.readers._declare import declaration  # noqa: E402
from kelp.statistics.config import _parse_inline_lines  # noqa: E402
from kelp.statistics.lines import build_line_set, load_lines, short_way_text  # noqa: E402
from kelp.statistics.seeding import (DIRECTIONS, seeds_by_transport,  # noqa: E402
                                     write_seed_file)

TOOL = "seed_by_transport"
JOB_KEYS = ("config", "section", "max_piece_km", "depth_edges", "thickness", "release_sec",
            "max_transport", "direction", "output")
REQUIRED_KEYS = ("config", "section", "release_sec", "max_transport", "output")
#: A release offset is a whole step of numerics.dt when it lies within this
#: many steps of one (the tolerance of the run's rounding warning).
STEP_TOLERANCE = 1e-6
#: How far before the section a seed is written (m): far above the rounding of its position
#: (also on a rotated mesh), far below any distance that matters.
AHEAD_M = 0.01

_VALID = {
    "config": "the path of the run configuration (YAML), relative to the job file",
    "section": "{file: section.geojson} or {inline: [{name, coords: [[lon, lat], ...]}]}",
    "max_piece_km": "a finite number above 0 (km)",
    "depth_edges": "at least two finite, strictly increasing depths >= 0 (m, positive "
                   "down: 0 is the surface)",
    "thickness": "a finite number above 0 (m)",
    "release_sec": "a non-empty list of offsets from the run's start (s), each finite, >= 0, "
                   "a whole number of numerics.dt and before the run's last step",
    "max_transport": "a finite number above 0 (m3 s-1)",
    "direction": "one of " + ", ".join(DIRECTIONS),
    "output": "the path of the seed file to write, relative to the job file",
}


def _fail(key: str, problem: str, valid: Optional[str] = None) -> None:
    raise ValueError(f"{key}: {problem}; valid: {valid if valid is not None else _VALID[key]}")


def _number(v: Any, key: str) -> float:
    """A finite number above 0 (a bool or a text is not a number)."""
    if isinstance(v, str):
        _fail(key, f"{v!r} is text (YAML 1.1 reads 1e4 and 1.0e4 as text: write 10000.0 "
              "or 1.0e+4)")
    if not isinstance(v, numbers.Real) or isinstance(v, bool):
        _fail(key, f"got {v!r}")
    x = float(v)
    if not (math.isfinite(x) and x > 0.0):
        _fail(key, f"got {v!r}")
    return x


def _path(v: Any, key: str, base: Path) -> Path:
    if not isinstance(v, str) or not v:
        _fail(key, f"got {v!r}")
    p = Path(os.path.expanduser(v))
    return p if p.is_absolute() else (base / p)


@dataclass(frozen=True)
class Job:
    """A checked job: everything the job file and the run configuration decide.

    Attributes
    ----------
    path : Path
        The job file.
    config_path : Path
        The run configuration.
    config : AppConfig
        The run configuration, loaded (no data opened).
    section : dict
        The ``section`` entry as checked (a ``file`` path made absolute).
    lines : list of dict
        The section's polylines (:func:`kelp.statistics.lines.load_lines`).
    lon_a, lat_a, lon_b, lat_b : ndarray
        The pieces of the section, in the order of its lines.
    max_piece_km : float
    depth_edges : tuple of float or None
    thickness : float or None
    release_sec : tuple of float
    max_transport : float
    direction : str
    output : Path
    """
    path: Path
    config_path: Path
    config: Any
    section: Dict[str, Any]
    lines: List[Dict[str, Any]]
    lon_a: np.ndarray
    lat_a: np.ndarray
    lon_b: np.ndarray
    lat_b: np.ndarray
    max_piece_km: float
    depth_edges: Optional[Tuple[float, ...]]
    thickness: Optional[float]
    release_sec: Tuple[float, ...]
    max_transport: float
    direction: str
    output: Path


def load_job(path, *, force: bool = False) -> Job:
    """Read and check a job file; nothing of the run's data is opened.

    Parameters
    ----------
    path : path-like
        The job file (YAML; paths in it are relative to its folder).
    force : bool
        Allow an existing output to be replaced.

    Returns
    -------
    Job

    Raises
    ------
    ValueError
        Every refusal the job file and the run configuration decide, naming
        the key and its valid form.
    """
    path = Path(path).resolve()
    base = path.parent
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the job is not a mapping of keys; valid: the keys "
                         + ", ".join(JOB_KEYS))
    unknown = [k for k in raw if k not in JOB_KEYS]
    if unknown:
        raise ValueError(f"{unknown[0]}: unknown key in the job {path}; valid: "
                         + ", ".join(JOB_KEYS))
    for key in REQUIRED_KEYS:
        if key not in raw:
            _fail(key, "missing")

    # the run configuration (its YAML only)
    config_path = _path(raw["config"], "config", base)
    if not config_path.is_file():
        _fail("config", f"{config_path} is not a file")
    cfg = _load_run_config(str(config_path))
    three_d = bool(cfg.mode.Fdrift3D)
    if cfg.numerics.dt is None:
        raise ValueError("numerics.dt: missing in the run configuration: the release instants "
                         "are whole steps of dt; valid: the run's dt in seconds")
    try:
        dt = float(cfg.numerics.dt)
    except (TypeError, ValueError):
        dt = math.nan
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"numerics.dt: {cfg.numerics.dt!r} in the run configuration; valid: "
                         "a finite step above 0 (s)")
    if int(cfg.time.n_pulses) != 1:
        raise ValueError(f"time.n_pulses: {cfg.time.n_pulses} in the run configuration: the "
                         "seed file holds the release instants as rows, and a pulsed run "
                         "would release every row again; valid: time.n_pulses: 1")
    if cfg.time.release_dates is not None:
        raise ValueError("time.release_dates: set in the run configuration: the seed file "
                         "holds the release instants as rows (release_sec of the job); valid: "
                         "no time.release_dates")
    if int(cfg.time.num_runs) != 1:
        raise ValueError(f"time.num_runs: {cfg.time.num_runs} in the run configuration: the "
                         "weights are the transport at the release instants of the first "
                         "realization; valid: time.num_runs: 1")

    needs = declaration(cfg.mesh.type).needs
    if needs is not None:                       # in the words of the model's options
        needs(cfg)

    # the depth cells
    has_e, has_h = "depth_edges" in raw, "thickness" in raw
    if has_e and has_h:
        _fail("depth_edges", "given together with thickness",
              "depth_edges in a 3-D run, thickness in a 2-D run")
    if three_d and not has_e:
        _fail("thickness" if has_h else "depth_edges",
              "the run is 3-D (mode.Fdrift3D: true): " + (
                  "thickness is the layer of a 2-D run" if has_h else "missing"),
              "depth_edges: " + _VALID["depth_edges"])
    if not three_d and not has_h:
        _fail("depth_edges" if has_e else "thickness",
              "the run is 2-D (mode.Fdrift3D: false): " + (
                  "depth_edges are the depth cells of a 3-D run" if has_e else "missing"),
              "thickness: " + _VALID["thickness"])
    depth_edges = thickness = None
    if has_e:
        e = raw["depth_edges"]
        if (not isinstance(e, list) or len(e) < 2
                or not all(isinstance(x, numbers.Real) and not isinstance(x, bool)
                           and math.isfinite(float(x)) for x in e)
                or not all(float(b) > float(a) for a, b in zip(e[:-1], e[1:]))
                or float(e[0]) < 0.0):
            _fail("depth_edges", f"got {e!r}")
        depth_edges = tuple(float(x) for x in e)
    else:
        thickness = _number(raw["thickness"], "thickness")

    max_piece_km = _number(raw.get("max_piece_km", 5.0), "max_piece_km")
    max_transport = _number(raw["max_transport"], "max_transport")
    direction = raw.get("direction", "both")
    if direction not in DIRECTIONS:
        _fail("direction", f"got {direction!r}")

    # the release instants: whole steps of dt before the run's last step, one entry per
    # step (the run makes n_steps steps and releases a seed at the step rint(release_sec/dt))
    try:
        n_steps = int(resolve_n_steps(cfg.time, dt))
    except ValueError as exc:
        raise ValueError(f"time: {exc} (the run configuration); valid: time.n_steps or "
                         "time.duration_days") from None
    rs = raw["release_sec"]
    if not isinstance(rs, list) or not rs:
        _fail("release_sec", f"got {rs!r}")
    steps: Dict[int, float] = {}
    for x in rs:
        if not isinstance(x, numbers.Real) or isinstance(x, bool):
            _fail("release_sec", f"the entry {x!r} is not a number")
        x = float(x)
        if not (math.isfinite(x) and x >= 0.0):
            _fail("release_sec", f"the entry {x!r}")
        k = x / dt
        if abs(k - round(k)) > STEP_TOLERANCE:
            _fail("release_sec", f"the entry {x!r} is {k!r} steps of numerics.dt = {dt!r}, "
                  "not a whole number of them")
        if int(round(k)) >= n_steps:
            _fail("release_sec", f"the entry {x!r} is the release step {int(round(k))}, at or "
                  f"past the end of the run ({n_steps} steps of numerics.dt = {dt!r}, from "
                  "time.n_steps or time.duration_days), where no particle would move")
        if int(round(k)) in steps:
            _fail("release_sec", f"the entries {steps[int(round(k))]!r} and {x!r} are the "
                  f"same release step {int(round(k))}", "each release step once")
        steps[int(round(k))] = x
    release_sec = tuple(float(x) for x in rs)

    # the section
    sec = raw["section"]
    if not isinstance(sec, dict) or set(sec) - {"file", "inline"} or len(sec) != 1:
        _fail("section", f"got {sec!r}")
    if "file" in sec:
        spec: Dict[str, Any] = {"file": str(_path(sec["file"], "section.file", base))}
        if not Path(spec["file"]).is_file():
            _fail("section.file", f"{spec['file']} is not a file", _VALID["section"])
    else:
        spec = {"inline": _parse_inline_lines(sec["inline"], "section.inline")}
    lines = load_lines(spec)
    for n, line in enumerate(lines):
        if line["depth_range"] is not None:
            key = (f"section.inline[{n}].depth_range" if "inline" in spec
                   else f"section.file: line {line['name']!r}: depth_range")
            lo, hi = line["depth_range"]
            _fail(key, f"[{lo:g}, {hi:g}]: the depth cells of the seeds are depth_edges; a "
                  "line's depth_range is not read", "remove it or give the range as "
                  "depth_edges")
    try:
        ls = build_line_set(lines, max_piece_km)
    except ValueError as exc:
        raise ValueError(f"section: {exc}") from None
    if (text := short_way_text({"": lines})) is not None:
        warnings.warn(f"section: {text}", UserWarning, stacklevel=2)

    output = _path(raw["output"], "output", base)
    if output.exists() and not force:
        _fail("output", f"{output} exists", "a new path, or --force to replace it")
    if not output.parent.is_dir():
        _fail("output", f"the folder {output.parent} does not exist")
    return Job(path=path, config_path=config_path, config=cfg, section=spec, lines=lines,
               lon_a=np.asarray(ls.lon_a), lat_a=np.asarray(ls.lat_a),
               lon_b=np.asarray(ls.lon_b), lat_b=np.asarray(ls.lat_b),
               max_piece_km=max_piece_km, depth_edges=depth_edges, thickness=thickness,
               release_sec=release_sec, max_transport=max_transport, direction=direction,
               output=output)


def sampler_velocity(sampler: Any):
    """The four-argument velocity of :func:`kelp.statistics.seeding.seeds_by_transport`
    on a :class:`kelp.statistics.FlowSampler` (a depth only in a 3-D run)."""
    def velocity(lon, lat, z, rs):
        return sampler.velocity(lon, lat, z if sampler.three_d else None, release_sec=rs)
    return velocity


def sampler_bed(sampler: Any):
    """The ``bed`` of :func:`kelp.statistics.seeding.seeds_by_transport` on a
    :class:`kelp.statistics.FlowSampler`: the run's own bottom
    (:meth:`~kelp.statistics.FlowSampler.bed_depth`, the depth a particle of
    the run is kept above, or the floor below which its velocity is zero);
    ``None`` in a 2-D run."""
    if not sampler.three_d:
        return None

    def bed(lon, lat, rs):
        return sampler.bed_depth(lon, lat, release_sec=rs)
    return bed


def compute_rows(job: Job) -> Dict[str, np.ndarray]:
    """The seeds of a job, on the velocity its run reads.

    Raises
    ------
    ValueError
        The sampler's refusals of the run configuration; a job that yields
        no seed (the message says why).
    """
    from kelp.statistics import FlowSampler
    with FlowSampler(job.config) as sampler:
        sides = sampler._mesh.sides
        if (sampler.three_d and sides is not None and sides.vertical is not None
                and sides.vertical.cell_metres == "porous"):
            raise ValueError(
                "the run's mesh measures a partial bottom cell on the full reference layer in "
                "metres, so velocity x depth overstates its transport; valid: a mesh whose "
                "partial cells have their own thickness")
        rows = seeds_by_transport(
            sampler_velocity(sampler), lon_a=job.lon_a, lat_a=job.lat_a, lon_b=job.lon_b,
            lat_b=job.lat_b, depth_edges=job.depth_edges, thickness=job.thickness,
            release_sec=job.release_sec, max_transport=job.max_transport,
            direction=job.direction, bed=sampler_bed(sampler),
            ahead_m=math.copysign(AHEAD_M, job.config.mode.time_dir))
    if rows["weight"].size == 0:
        cells = int(rows["instant_cells"].sum())
        nan = int(rows["instant_nan"].sum())
        zero = int(rows["instant_zero"].sum())
        filt = int(rows["instant_filtered"].sum())
        below = int(rows["instant_below_bed"].sum())
        if below == cells:
            why = (f"every sub-cell lies below the run's bed ({below}): depth_edges start "
                   "below the bottom along the section")
        elif nan == cells:
            why = (f"every velocity was NaN ({nan} sub-cells): the section lies outside the "
                   "mesh or on land")
        elif filt and filt + nan + zero + below == cells:
            why = (f"the direction filter took all: direction {job.direction} removed {filt} "
                   f"sub-cells whose transport has the other sign ({nan} had no velocity, "
                   f"{zero} zero transport, {below} lay below the run's bed)")
        else:
            why = (f"{nan} sub-cells had no velocity, {zero} zero transport and {below} lay "
                   "below the run's bed")
        raise ValueError(f"section: the job yields no seed: {why}; valid: a section and "
                         "release instants where the run has velocity across it"
                         + (", or direction: both" if filt else ""))
    return rows


def summary_lines(job: Job, rows: Mapping[str, np.ndarray]) -> List[str]:
    """Per release instant the rows, the sum of the weights and the net transport,
    and the largest N."""
    out = []
    for q, rs in enumerate(job.release_sec):
        out.append(f"release_sec {rs!r}: {int(rows['instant_rows'][q])} rows, sum of weights "
                   f"{float(rows['instant_weight'][q]):.17g} m3 s-1, net transport toward the "
                   f"+ side {float(rows['instant_transport'][q]):.17g} m3 s-1")
    out.append(f"largest N: {int(rows['instant_max_n'].max())}")
    return out


def header_lines(job: Job, rows: Mapping[str, np.ndarray]) -> List[str]:
    """The comment lines of the seed file."""
    depth = (f"depth_edges: {list(job.depth_edges)!r}" if job.depth_edges is not None
             else f"thickness: {job.thickness!r}")
    section = (f"section: file {job.section['file']}" if "file" in job.section
               else "section: inline lines " + ", ".join(
                   repr(line["name"]) for line in job.lines))
    return [
        f"seeds weighted by their share of the volume transport through a section ({TOOL})",
        "columns: lon lat depth release_sec weight",
        "units: degrees_east, degrees_north, m (positive down), s (offset from the run's "
        "start), m3 s-1 (the volume transport the seed carries, >= 0; the sense of a "
        "crossing gives its sign)",
        "the release instants are rows: the run keeps time.n_pulses: 1, no "
        "time.release_dates and one realization",
        f"job: {job.path}",
        f"config: {job.config_path}",
        section,
        f"max_piece_km: {job.max_piece_km!r}",
        depth,
        f"release_sec: {list(job.release_sec)!r}",
        f"max_transport: {job.max_transport!r}",
        f"direction: {job.direction}",
        *summary_lines(job, rows),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line: ``seed_by_transport.py job.yaml [--force]``.

    Returns 0 when the seed file is written, 1 on a refusal (printed).
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job", help="YAML job file (see utils/seed_by_transport_example.yaml)")
    ap.add_argument("--force", action="store_true", help="replace an existing output")
    args = ap.parse_args(argv)
    try:
        job = load_job(args.job, force=args.force)
        rows = compute_rows(job)
        write_seed_file(job.output, rows, header_lines(job, rows))
    except (ValueError, NotImplementedError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for line in summary_lines(job, rows):
        print(line)
    print(f"wrote {job.output} ({rows['weight'].size} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
