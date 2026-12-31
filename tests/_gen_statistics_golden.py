"""The golden store of the in-run statistics: a statistics section of the five
original item types whose stores must stay the same byte for byte.

One 3-D case (``tests/_stats_synth.case_3d`` on a calendar axis, hourly
records, ``dt`` 1800 s, forward, RK2, beaching with resuspension on a shallow
strip that falls dry, one particle released after four steps, two particles
that leave the mesh, a flow east with a vertical velocity that oscillates
over 12 hours) and one section: ``counts`` by cell, depth, window and cohort
(weighted), ``counts`` by label and age sampled every second step,
``failures``, ``crossings`` with the per-particle summary and the row log on
two inline lines, ``horizon_crossings`` restricted to an area of boxes and
``snapshots``; cohorts by release time, particle weights and a declared
headroom scope.  Every configuration is built in process, without files, so
no text of a store holds a temporary path.

Three stores: the uncut run, the same run as two legs (the second resumed
from the standalone restart of the first) merged with ``--kind legs``, and
two particle shards merged with ``--kind shards``.  :func:`manifest_of`
describes a store at the level of its content: for the root, every group and
every array (in sorted path order) the group attributes, or the array's
dtype, shape, dimension names, attributes and the SHA-256 of its C-order
bytes (text arrays: of the UTF-8 JSON of their values); the generation record
is the attributes of its group.  Normalised before the description:
``store_uuid``, ``merged_from``, ``kelp_version`` (the root attribute and the
one inside the ``resolved`` section of the compatibility record, whose
``sha256`` is recomputed) and ``resumed_from.store_uuid``; the names of an
array's ``coordinates`` attribute are sorted (a merged store lists them in the
order the file system lists the coordinate arrays of its input).

The manifest also holds the shared-fields tag of a fixed configuration
without statistics variables (:func:`pinned_tag`, the engine version and the
run generation pinned) and the environment fingerprint
(``tests/_bitwise.env_fingerprint``); ``summary.txt`` holds the printed
"Statistics:" block of the uncut run, the store path replaced by
``<store>``.

:func:`build_sampled` builds a second golden manifest
(``manifest_sampled.json``) on the same 3-D case with linear scalars
``thetao`` and ``so``, a static scalar field, a 3-D velocity reference, a
small per-particle groups file and a section combining ``counts``,
``failures``, ``crossings`` (with ``log`` and ``log_properties``),
``horizon_crossings`` (with ``log`` and ``log_properties``), ``snapshots``
(by ``[cohort, group, label]``), weighted ``sums`` with eddy products,
``field_events`` (timed and zero-day holds, exploratory streams),
``regions`` (per-particle table and log) and ``age_moments``, with ``group``
across the dense items.  The temporary input directory is normalised to
``<tmp>`` in the root attributes and compatibility record so repeated builds
in different directories produce identical manifests.

:func:`build_tables` builds a third golden manifest
(``manifest_tables.json``) on the same 3-D case with the linear scalars, hash
classes ``{count: 4, seed: 11}``, the end record, a per-particle groups file
written by the builder and a section of the items with per-particle state:
weighted ``crossings`` by ``[line, direction, class, group]`` with the
per-particle summary and the row log, ``horizon_crossings`` by ``[direction,
class]``, ``counts`` by ``[cell, class]``, ``snapshots`` at three whole-step
ages with ``per_particle``, ``budget`` by ``[window, cohort]`` and
``along_path`` (path length, one extremum, surface contact).  The temporary
input directory is normalised to ``<tmp>`` as for the second manifest.

:func:`build_events` builds a fourth golden manifest
(``manifest_events.json``) on the same 3-D case with the linear scalars, 24
hourly records, 2500 particles spread over the mesh (300 of them released at
step 20), particle weights and ``time.max_age_days`` of 30 steps (the first
release expires at step 30): a three-entry static field with a gap and a
three-layer label file with ``label_per_entry: true``, weighted
``field_events`` with three holds (timed, zero-day, ``hold: offset`` with
``candidate: any``), the row log and two logged properties, and weighted
``sums`` with a product.  The steps without a release take the fast path of
``field_events``, the release steps its general path.  The legs are cut at
step 17, the shards at particle 400.  The temporary input directory is
normalised to ``<tmp>``.

``tests/test_statistics_golden.py`` builds the stores again and compares.
Regenerate the files only on a source whose statistics stores are the
reference, as a plain script from the repository root::

    python tests/_gen_statistics_golden.py --write
    python tests/_gen_statistics_golden.py --write --sampled
    python tests/_gen_statistics_golden.py --write --tables
    python tests/_gen_statistics_golden.py --write --events

All four manifests were written again when a step of the bed became a wall
(:mod:`kelp.engine.bed`): particles that met the bed of their element differ.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":
    # CLI only: the repository root (the ``tests.*`` helpers) and its ``src``
    # first, numba's threads capped like tests/conftest.py, before numba loads.
    _root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_root / "src"))
    sys.path.insert(0, str(_root))
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, os.cpu_count() or 8)))

import numpy as np  # noqa: E402

#: The directory of the golden files.
DATA = Path(__file__).resolve().parent / "data" / "statistics_golden"
#: Steps of the run and the first step of its second leg.
N_STEPS = 24
LEG_CUT = 12
#: Hourly records of the case (the run covers 12 hours).
N_TIME = 16
#: The particle shards: ``[0, SHARD_CUT)`` and ``[SHARD_CUT, n)``.
SHARD_CUT = 4
#: The value of the normalised fields.
NORMALISED = "<normalised>"
#: Vertical velocity per record: amplitude (m/s, positive up) and period (records).
W_AMP, W_PERIOD = 2e-3, 12.0
#: lon, lat, z (m), release step.
SEEDS = [(4.85, 4.80, 30.0, 0), (4.80, 4.90, 45.0, 4), (4.90, 5.10, 35.0, 0),
         (4.95, 5.20, 50.0, 0), (4.88, 4.85, 47.0, 0),                # cross the lines and 40 m
         (5.30, 4.60, 0.2, 0), (5.40, 5.40, 0.8, 0),                  # reach the strip
         (5.97, 4.30, 10.0, 0), (5.985, 5.70, 10.0, 0),               # leave the mesh east
         (4.03, 4.30, 10.0, 0)]
#: The raw particle weights (quantum 0.25: a tie at 1.125, a zero weight).
WEIGHTS = np.array([1.0, 1.125, 2.5, 0.0, 0.75, 3.0, 1.5, 0.5, 2.0, 1.25])

SECTION: Dict[str, Any] = {
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {
        "fine": {"lonlat": {"lon": [4.0, 6.0, 0.1], "lat": [4.0, 6.0, 0.1]}},
        "lab": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
    },
    "labels": {"sectors": {"grid": "lab", "boxes": {"west": [4.0, 5.0, 4.0, 6.0],
                                                    "east": [5.0, 6.0, 4.0, 6.0]}}},
    "depth_bins": {"layers": [0.0, 10.0, 25.0, 50.0, 100.0]},
    "age_bins": {"a": {"every_days": 0.125, "max_days": 0.5}},
    "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
    "cohorts": {"by": ["release_time"]},
    "weights": {"quantum": 0.25, "units": "kg"},
    "items": [
        {"name": "presence", "type": "counts", "grid": "fine", "depth_bins": "layers",
         "window": "q", "by": ["cell", "depth", "window", "cohort"], "weighted": True},
        {"name": "strips", "type": "counts", "labels": "sectors", "age_bins": "a",
         "by": ["label", "age"], "every_steps": 2},
        {"name": "lost", "type": "failures", "grid": "lab", "by": ["cell"]},
        {"name": "sections", "type": "crossings", "by": ["line", "direction"],
         "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "m491", "coords": [[4.91, 4.75], [4.91, 5.25]]},
                              {"name": "m497", "coords": [[4.97, 5.25], [4.97, 4.75]]}]}},
        {"name": "h40", "type": "horizon_crossings", "depth": 40.0, "window": "q",
         "by": ["label", "direction", "window"],
         "area": {"boxes": {"south": [4.5, 5.5, 4.5, 5.0], "north": [4.5, 5.5, 5.0, 5.5]}}},
        {"name": "at_age", "type": "snapshots", "grid": "lab", "by": ["cell"],
         "ages_days": [0.125, 0.25]},
    ],
}


#: Pending-hold buffer factor for the sampled golden ``field_events`` item
#: (three levels x two timed holds per particle <= 6; 8.0 leaves headroom).
SAMPLED_PENDING_CAPACITY = 8.0

#: Lon-lat edges for the static scalar field of the sampled golden section.
_FIELD_LON = [4.0, 6.0, 0.02]
_FIELD_LAT = [4.0, 6.0, 0.02]

SECTION_SAMPLED: Dict[str, Any] = {
    "variables": ["thetao", "so"],
    "quantities": {
        "thetao": {"quantum": 1e-3, "max": 50.0},
        "so": {"quantum": 1e-3, "max": 50.0},
        "f": {"quantum": 1e-3, "max": 50.0},
    },
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {
        "fine": {"lonlat": {"lon": [4.0, 6.0, 0.1], "lat": [4.0, 6.0, 0.1]}},
        "lab": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
        "fgrid": {"lonlat": {"lon": _FIELD_LON, "lat": _FIELD_LAT}},
    },
    "labels": {
        "sectors": {"grid": "lab", "boxes": {"west": [4.0, 5.0, 4.0, 6.0],
                                             "east": [5.0, 6.0, 4.0, 6.0]}},
        "zones": {"grid": "fine", "boxes": {"mid": [4.9, 5.0, 4.0, 6.0],
                                            "shelf": [5.0, 5.4, 4.0, 6.0]}},
    },
    "depth_bins": {"layers": [0.0, 10.0, 25.0, 50.0, 100.0]},
    "age_bins": {"a": {"every_days": 0.125, "max_days": 0.5}},
    "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
    "cohorts": {"by": ["release_time"]},
    "weights": {"quantum": 0.25, "units": "kg"},
    "fields": {"f": {"grid": "fgrid", "file": "field.nc", "var": "F"}},
    "references": {"r": {"grid": "lab", "depth_bins": "layers", "file": "ref.nc",
                         "u": "u_ref", "v": "v_ref"}},
    "groups": {"file": "groups.nc", "var": "group"},
    "items": [
        {"name": "strips", "type": "counts", "labels": "sectors",
         "by": ["label", "group"], "weighted": True},
        {"name": "lost", "type": "failures", "grid": "lab", "by": ["cell"]},
        {"name": "sections", "type": "crossings", "by": ["line", "direction", "group"],
         "per_particle": True, "log": True, "log_properties": ["thetao", "so"],
         "lines": {"inline": [{"name": "m491", "coords": [[4.91, 4.75], [4.91, 5.25]]},
                              {"name": "m497", "coords": [[4.97, 5.25], [4.97, 4.75]]}]}},
        {"name": "h40", "type": "horizon_crossings", "depth": 40.0, "window": "q",
         "by": ["label", "direction", "window"], "log": True, "log_properties": ["thetao"],
         "area": {"boxes": {"south": [4.5, 5.5, 4.5, 5.0], "north": [4.5, 5.5, 5.0, 5.5]}}},
        {"name": "at_age", "type": "snapshots", "labels": "sectors",
         "by": ["cohort", "group", "label"], "ages_days": [0.125, 0.25]},
        {"name": "moments", "type": "sums", "grid": "lab", "window": "q",
         "by": ["cell", "window", "group"],
         "quantities": ["u", "v", "u_eddy", "v_eddy", "thetao", "age"],
         "products": [["u_eddy", "u_eddy"], ["u_eddy", "v_eddy"]],
         "reference": "r", "weighted": True},
        {"name": "fronts", "type": "field_events", "field": "f",
         "levels": [0.2, 0.5, 0.9],
         "holds": [
             {"offset": 0.15, "days": 0.125},
             {"offset": 0.15, "days": 0.0},
             {"offset": 0.15, "days": 0.0625, "hold": "offset", "candidate": "any"},
         ],
         "stream": True, "log": True, "log_properties": ["thetao"],
         "by": ["hold", "level", "direction", "group"],
         "pending_capacity": SAMPLED_PENDING_CAPACITY},
        {"name": "stay", "type": "regions", "labels": "zones", "source_labels": "sectors",
         "window": "q", "duration_bins": "a", "by": ["cohort", "window", "group"],
         "first_entries": True, "first_entry_ages_days": [0.0, 0.25],
         "per_particle": True, "log": True, "log_properties": ["thetao"],
         "weighted": True},
        {"name": "disp", "type": "age_moments", "ages_days": [0.125, 0.25],
         "displacement": True, "across": "f", "velocity": True, "reference": "r",
         "davis": True, "by": ["cohort", "group"]},
    ],
}


#: The section of the third golden manifest: the items with per-particle
#: state, hash classes, the end record and a groups file.
SECTION_TABLES: Dict[str, Any] = {
    "variables": ["thetao"],
    "headroom": {"particles": 1000, "steps": 1000},
    "grids": {
        "lab": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
    },
    "windows": {"q": {"every_days": 0.125, "origin": "2001-01-31T00:00"}},
    "cohorts": {"by": ["release_time"]},
    "weights": {"quantum": 0.25, "units": "kg"},
    "groups": {"file": "groups.nc", "var": "group"},
    "classes": {"count": 4, "seed": 11},
    "end_record": True,
    "items": [
        {"name": "sections", "type": "crossings", "by": ["line", "direction", "class", "group"],
         "per_particle": True, "log": True, "weighted": True,
         "lines": {"inline": [{"name": "m491", "coords": [[4.91, 4.75], [4.91, 5.25]]},
                              {"name": "m497", "coords": [[4.97, 5.25], [4.97, 4.75]]}]}},
        {"name": "h40", "type": "horizon_crossings", "depth": 40.0,
         "by": ["direction", "class"]},
        {"name": "cells", "type": "counts", "grid": "lab", "by": ["cell", "class"]},
        {"name": "at_age", "type": "snapshots", "grid": "lab", "by": ["cell"],
         "ages_days": [0.125, 0.25, 0.375], "per_particle": True},
        {"name": "bgt", "type": "budget", "window": "q", "by": ["window", "cohort"]},
        {"name": "path", "type": "along_path", "path_length": True, "extrema": ["thetao"],
         "surface_contact": {"depth": 20.0}},
    ],
}


#: The ``field_events`` + ``sums`` section of the fourth golden manifest: steps
#: of the run, the first step of its second leg, hourly records, particles,
#: the step of the second release and its particle count, the particle shard
#: cut and the maximum particle age in steps.  The first release (step 0)
#: expires at step 30; the run has no release in steps 1 ... 19, so with
#: more than 2048 particles ``field_events`` takes its fast path there and its
#: general path at steps 0 and 20 (and in the small shard).
EVENTS_N_STEPS = 40
EVENTS_LEG_CUT = 17
EVENTS_N_TIME = 24
EVENTS_N_PARTICLES = 2500
EVENTS_SECOND_RELEASE = 20
EVENTS_N_SECOND = 300
EVENTS_SHARD_CUT = 400
EVENTS_MAX_AGE_STEPS = 30
#: Lon-lat edges of the static three-entry field and of the three-layer labels.
_EVENTS_FIELD_LON = [4.0, 6.0, 0.02]
_EVENTS_FIELD_LAT = [4.0, 6.0, 0.02]
_EVENTS_LABEL_LON = [4.0, 6.0, 0.25]
_EVENTS_LABEL_LAT = [4.0, 6.0, 0.25]

SECTION_EVENTS: Dict[str, Any] = {
    "variables": ["thetao", "so"],
    "quantities": {
        "thetao": {"quantum": 1e-3, "max": 50.0},
        "so": {"quantum": 1e-3, "max": 50.0},
    },
    "headroom": {"particles": 5000, "steps": 1000},
    "grids": {
        "lab": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
        "fgrid": {"lonlat": {"lon": _EVENTS_FIELD_LON, "lat": _EVENTS_FIELD_LAT}},
        "lgrid": {"lonlat": {"lon": _EVENTS_LABEL_LON, "lat": _EVENTS_LABEL_LAT}},
    },
    "labels": {"zones3": {"grid": "lgrid", "file": "labels3.nc", "var": "label"}},
    "weights": {"quantum": 0.25, "units": "kg"},
    "fields": {"f3": {"grid": "fgrid", "file": "field3.nc", "var": "F"}},
    "items": [
        {"name": "fronts", "type": "field_events", "field": "f3",
         "levels": [0.2, 0.5, 0.9],
         "holds": [
             {"offset": 0.15, "days": 0.125},
             {"offset": 0.15, "days": 0.0},
             {"offset": 0.15, "days": 0.0625, "hold": "offset", "candidate": "any"},
         ],
         "log": True, "log_properties": ["thetao", "so"],
         "labels": "zones3", "label_per_entry": True,
         "by": ["hold", "level", "direction", "label"], "weighted": True,
         "pending_capacity": 8.0},
        {"name": "moments", "type": "sums", "grid": "lab", "by": ["cell"],
         "quantities": ["thetao", "so"], "products": [["thetao", "so"]],
         "weighted": True},
    ],
}


# ---------------------------------------------------------------------------
# The case
# ---------------------------------------------------------------------------

def _case(*, scalars: bool = False, n_time: int = N_TIME):
    """``(case, init, numerics)`` of the golden run (``n_time`` hourly records)."""
    from kelp.core.config import BeachingConfig, NumericsConfig
    from kelp.core.particles import ParticleStatus
    from tests import _stats_synth as synth
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0     # the strip
        return d
    eta = ([0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 4)[:n_time]
    case = synth.case_3d(n_time=n_time, eta=eta, depth=depth, calendar="proleptic_gregorian",
                         scalars=scalars)
    ds = case.ds.copy(deep=True)
    ds["unod"][:] = 0.2
    ds["vnod"][:] = 0.0
    w = W_AMP * np.cos(2.0 * np.pi * np.arange(n_time) / W_PERIOD)
    ds["w"][:] = w[:, None, None]
    case = dataclasses.replace(case, ds=ds)
    lon, lat, z, rel = (np.array(c, dtype=np.float64) for c in zip(*SEEDS))
    rel = rel.astype(np.int32)
    init = _init_state(case.mesh, lon, lat, z)
    status = np.where(rel > 0, int(ParticleStatus.NOT_RELEASED), int(ParticleStatus.ALIVE))
    init = init.replace(release_step=rel, status=status.astype(np.int32))
    beach = BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
                           resuspension="auto", min_wet_steps=1)
    numerics = NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, beaching=beach)
    return case, init, numerics


def _subset(state, lo: int, hi: int):
    """The particles ``[lo, hi)`` of a state (every per-particle array sliced)."""
    kw = {}
    for f in dataclasses.fields(state):
        v = getattr(state, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == state.n_particles:
            kw[f.name] = v[lo:hi].copy()
    return state.replace(**kw)


def _set(case, numerics, tmp, store, *, n_particles: int, particle_offset: int = 0,
         start_step_i: int = 0, restart=None, shard: bool = False):
    """A statistics set of the golden section for ``n_particles`` particles from
    ``particle_offset`` (``shard``: built as a shard, without an expected range)."""
    from kelp.core.config import AppConfig, DataConfig, MeshConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    data = DataConfig(particle_offset=particle_offset) if shard else DataConfig()
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    data=data, statistics=parse_statistics(copy.deepcopy(SECTION), Path(tmp)))
    return build_statistics_set(
        cfg, case.mesh, case.ds, n_particles=n_particles, particle_offset=particle_offset,
        planned_steps=N_STEPS, start_step_i=start_step_i, output_path=str(store),
        restart=restart, particle_weights=WEIGHTS[particle_offset:particle_offset + n_particles])


def run_stores(tmp) -> Dict[str, Path]:
    """Write the three golden stores below ``tmp``: ``{"run", "legs", "shards"}``."""
    from kelp.statistics.merge import concat_statistics
    from kelp.writers import load_restart
    from tests import _stats_synth as synth

    tmp = Path(tmp)
    case, init, numerics = _case()
    n = init.n_particles
    dt = float(numerics.dt)

    run = tmp / "run_stats.zarr"
    synth.run(case, init, numerics, n_steps=N_STEPS,
              stats=_set(case, numerics, tmp, run, n_particles=n))

    leg1, leg2, restart = tmp / "leg1_stats.zarr", tmp / "leg2_stats.zarr", tmp / "leg1_r.nc"
    synth.run(case, init, numerics, n_steps=LEG_CUT, checkpoint_freq=LEG_CUT // 2,
              restart_path=str(restart), stats=_set(case, numerics, tmp, leg1, n_particles=n))
    r = load_restart(str(restart))
    if int(r["step_i"]) != LEG_CUT - 1:
        raise RuntimeError(f"the first leg's restart names step {r['step_i']}, not "
                           f"{LEG_CUT - 1}")
    synth.run(case, r["state"], numerics, n_steps=N_STEPS - LEG_CUT, start_step_i=LEG_CUT,
              sim_time_start=LEG_CUT * dt, wet_streak=r["wet_streak"],
              checkpoint_freq=LEG_CUT // 2, restart_path=str(tmp / "leg2_r.nc"),
              stats=_set(case, numerics, tmp, leg2, n_particles=n, start_step_i=LEG_CUT,
                         restart=r["statistics"]))
    legs = concat_statistics([str(leg2), str(leg1)], str(tmp / "legs_stats.zarr"), kind="legs")

    shard_paths = []
    for k, (lo, hi) in enumerate(((0, SHARD_CUT), (SHARD_CUT, n))):
        path = tmp / f"shard{k}_stats.zarr"
        synth.run(case, _subset(init, lo, hi), numerics, n_steps=N_STEPS, particle_offset=lo,
                  stats=_set(case, numerics, tmp, path, n_particles=hi - lo,
                             particle_offset=lo, shard=True))
        shard_paths.append(str(path))
    shards = concat_statistics(shard_paths[::-1], str(tmp / "shards_stats.zarr"),
                               kind="shards", expected_particles=n)
    return {"run": run, "legs": Path(legs), "shards": Path(shards)}


def _write_sampled_inputs(tmp: Path, n_particles: int) -> None:
    """Write the synthetic field, 3-D velocity reference and groups files into ``tmp``."""
    import xarray as xr
    from kelp.statistics.config import GridSpec
    from kelp.statistics.grids import build_grid

    tmp.mkdir(parents=True, exist_ok=True)
    # Static scalar field F(lat, lon) = 10*(lon - 4.85) + 0.5*(lat - 5.0)
    fg = build_grid(GridSpec("fgrid", "lonlat", lon=tuple(_FIELD_LON), lat=tuple(_FIELD_LAT)))
    lon_c, lat_c = fg.lon_centres(), fg.lat_centres()
    lon2d, lat2d = np.meshgrid(lon_c, lat_c)
    fvals = (10.0 * (lon2d - 4.85) + 0.5 * (lat2d - 5.0)).astype(np.float64)
    xr.Dataset(
        {"F": (("lat", "lon"), fvals, {"units": "m"})},
        coords={"lat": ("lat", lat_c), "lon": ("lon", lon_c)},
    ).to_netcdf(tmp / "field.nc", engine="scipy")

    # 3-D velocity reference on grid "lab" and 4 depth layers ("layers")
    rg = build_grid(GridSpec("lab", "lonlat", lon=(4.0, 6.0, 0.5), lat=(4.0, 6.0, 0.5)))
    rlon, rlat = rg.lon_centres(), rg.lat_centres()
    n_layers = len(SECTION_SAMPLED["depth_bins"]["layers"]) - 1
    u_ref = np.empty((n_layers, rg.nlat, rg.nlon), dtype=np.float64)
    for k in range(n_layers):
        u_ref[k] = 0.08 + 0.02 * k
    v_ref = np.full((n_layers, rg.nlat, rg.nlon), -0.02, dtype=np.float64)
    xr.Dataset(
        {"u_ref": (("layer", "lat", "lon"), u_ref),
         "v_ref": (("layer", "lat", "lon"), v_ref)},
        coords={"layer": ("layer", np.arange(n_layers, dtype=np.int32)),
                "lat": ("lat", rlat), "lon": ("lon", rlon)},
    ).to_netcdf(tmp / "ref.nc", engine="scipy")

    # Small groups file: one row per particle, three values by particle % 3, no attributes
    idx = np.arange(int(n_particles), dtype=np.int32)
    xr.Dataset(
        {"particle": ("row", idx), "group": ("row", (idx % 3).astype(np.int32))},
    ).to_netcdf(tmp / "groups.nc", engine="scipy")


def _set_sampled(case, numerics, tmp: Path, store: Path, *, n_particles: int,
                 particle_offset: int = 0, start_step_i: int = 0, restart=None,
                 shard: bool = False, section: Optional[Dict[str, Any]] = None,
                 time=None, weights: Optional[np.ndarray] = None,
                 planned_steps: int = N_STEPS):
    """A statistics set of ``section`` (default :data:`SECTION_SAMPLED`) for
    ``n_particles`` particles (``time``: a ``TimeConfig`` of the run;
    ``weights``: the raw weights of every particle, default :data:`WEIGHTS`)."""
    from kelp.core.config import AppConfig, DataConfig, MeshConfig
    from kelp.statistics.collection import build_statistics_set
    from kelp.statistics.config import parse_statistics

    section = SECTION_SAMPLED if section is None else section
    weights = WEIGHTS if weights is None else weights
    data = DataConfig(particle_offset=particle_offset) if shard else DataConfig()
    extra: Dict[str, Any] = {} if time is None else {"time": time}
    cfg = AppConfig(
        mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
        data=data, statistics=parse_statistics(copy.deepcopy(section), tmp.resolve()),
        **extra,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*trajectory_key.*", category=RuntimeWarning)
        return build_statistics_set(
            cfg, case.mesh, case.ds, n_particles=n_particles, particle_offset=particle_offset,
            planned_steps=planned_steps, start_step_i=start_step_i, output_path=str(store),
            restart=restart,
            particle_weights=weights[particle_offset:particle_offset + n_particles],
        )


def _run_sampled(case, init_state, numerics, stats, *, n_steps: int, start_step_i: int = 0,
                 checkpoint_freq: int = 0, restart_path=None, particle_offset: int = 0,
                 sim_time_start: Optional[float] = None, wet_streak=None,
                 max_age_steps: Optional[int] = None) -> None:
    """Preflight and run ``run_single_realization`` with ``stats.read_vars()``
    (``max_age_steps``: the resolved ``time.max_age_days``, passed only when set)."""
    from kelp.tracking import run_single_realization

    n_time = int(case.ds.sizes["time"])
    stats.preflight(
        state=init_state, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
        sim_time_start=sim_time_start, start_time_idx=0, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
        dt=float(numerics.dt), direction=1, start_step_i=start_step_i, n_steps=n_steps,
        particle_offset=particle_offset, realization_id=0,
    )
    kw: Dict[str, Any] = dict(
        start_time_idx=0, n_steps=n_steps, n_time_total=n_time, verbose=False,
        checkpoint_freq=checkpoint_freq, temporal_interp=True, file_times=case.file_times,
        file_dt=case.file_dt, sim_time_start=sim_time_start, start_step_i=start_step_i,
        start_wet_streak=wet_streak, particle_offset=particle_offset, realization_id=0,
        sample_vars=stats.read_vars() or None, stats=stats,
    )
    if restart_path is not None:
        kw["restart_path"] = restart_path
    if max_age_steps is not None:
        kw["max_age_steps"] = int(max_age_steps)
    run_single_realization(case.mesh, case.ds, case.reader, init_state, case.mode, numerics, **kw)


def run_sampled_stores(tmp) -> Dict[str, Path]:
    """Write the three sampled golden stores below ``tmp``: ``{"run", "legs", "shards"}``."""
    from kelp.statistics.merge import concat_statistics
    from kelp.writers import load_restart

    tmp = Path(tmp)
    case, init, numerics = _case(scalars=True)
    n = init.n_particles
    dt = float(numerics.dt)
    _write_sampled_inputs(tmp, n)

    run = tmp / "run_stats.zarr"
    _run_sampled(case, init, numerics,
                 _set_sampled(case, numerics, tmp, run, n_particles=n),
                 n_steps=N_STEPS)

    leg1, leg2, restart = tmp / "leg1_stats.zarr", tmp / "leg2_stats.zarr", tmp / "leg1_r.nc"
    _run_sampled(case, init, numerics,
                 _set_sampled(case, numerics, tmp, leg1, n_particles=n),
                 n_steps=LEG_CUT, checkpoint_freq=LEG_CUT // 2, restart_path=str(restart))
    r = load_restart(str(restart))
    if int(r["step_i"]) != LEG_CUT - 1:
        raise RuntimeError(f"the first leg's restart names step {r['step_i']}, not "
                           f"{LEG_CUT - 1}")
    _run_sampled(case, r["state"], numerics,
                 _set_sampled(case, numerics, tmp, leg2, n_particles=n,
                              start_step_i=LEG_CUT, restart=r["statistics"]),
                 n_steps=N_STEPS - LEG_CUT, start_step_i=LEG_CUT,
                 sim_time_start=LEG_CUT * dt, wet_streak=r["wet_streak"],
                 checkpoint_freq=LEG_CUT // 2, restart_path=str(tmp / "leg2_r.nc"))
    legs = concat_statistics([str(leg2), str(leg1)], str(tmp / "legs_stats.zarr"), kind="legs")

    shard_paths = []
    for k, (lo, hi) in enumerate(((0, SHARD_CUT), (SHARD_CUT, n))):
        path = tmp / f"shard{k}_stats.zarr"
        _run_sampled(case, _subset(init, lo, hi), numerics,
                     _set_sampled(case, numerics, tmp, path, n_particles=hi - lo,
                                  particle_offset=lo, shard=True),
                     n_steps=N_STEPS, particle_offset=lo)
        shard_paths.append(str(path))
    shards = concat_statistics(shard_paths[::-1], str(tmp / "shards_stats.zarr"),
                               kind="shards", expected_particles=n)
    return {"run": run, "legs": Path(legs), "shards": Path(shards)}


def _write_groups_file(tmp: Path, n_particles: int) -> None:
    """Write ``groups.nc`` into ``tmp``: one row per particle, the group
    ``particle % 3``, no attributes."""
    import xarray as xr

    tmp.mkdir(parents=True, exist_ok=True)
    idx = np.arange(int(n_particles), dtype=np.int32)
    xr.Dataset(
        {"particle": ("row", idx), "group": ("row", (idx % 3).astype(np.int32))},
    ).to_netcdf(tmp / "groups.nc", engine="scipy")


def run_table_stores(tmp) -> Dict[str, Path]:
    """Write the three stores of :data:`SECTION_TABLES` below ``tmp``:
    ``{"run", "legs", "shards"}``."""
    from kelp.statistics.merge import concat_statistics
    from kelp.writers import load_restart

    tmp = Path(tmp)
    case, init, numerics = _case(scalars=True)
    n = init.n_particles
    dt = float(numerics.dt)
    _write_groups_file(tmp, n)

    def make(store: Path, **kw):
        return _set_sampled(case, numerics, tmp, store, section=SECTION_TABLES, **kw)

    run = tmp / "run_stats.zarr"
    _run_sampled(case, init, numerics, make(run, n_particles=n), n_steps=N_STEPS)

    leg1, leg2, restart = tmp / "leg1_stats.zarr", tmp / "leg2_stats.zarr", tmp / "leg1_r.nc"
    _run_sampled(case, init, numerics, make(leg1, n_particles=n),
                 n_steps=LEG_CUT, checkpoint_freq=LEG_CUT // 2, restart_path=str(restart))
    r = load_restart(str(restart))
    if int(r["step_i"]) != LEG_CUT - 1:
        raise RuntimeError(f"the first leg's restart names step {r['step_i']}, not "
                           f"{LEG_CUT - 1}")
    _run_sampled(case, r["state"], numerics,
                 make(leg2, n_particles=n, start_step_i=LEG_CUT, restart=r["statistics"]),
                 n_steps=N_STEPS - LEG_CUT, start_step_i=LEG_CUT,
                 sim_time_start=LEG_CUT * dt, wet_streak=r["wet_streak"],
                 checkpoint_freq=LEG_CUT // 2, restart_path=str(tmp / "leg2_r.nc"))
    legs = concat_statistics([str(leg2), str(leg1)], str(tmp / "legs_stats.zarr"), kind="legs")

    shard_paths = []
    for k, (lo, hi) in enumerate(((0, SHARD_CUT), (SHARD_CUT, n))):
        path = tmp / f"shard{k}_stats.zarr"
        _run_sampled(case, _subset(init, lo, hi), numerics,
                     make(path, n_particles=hi - lo, particle_offset=lo, shard=True),
                     n_steps=N_STEPS, particle_offset=lo)
        shard_paths.append(str(path))
    shards = concat_statistics(shard_paths[::-1], str(tmp / "shards_stats.zarr"),
                               kind="shards", expected_particles=n)
    return {"run": run, "legs": Path(legs), "shards": Path(shards)}


def _events_case():
    """``(case, init, numerics, weights)`` of the events section: the golden
    3-D case on :data:`EVENTS_N_TIME` records with :data:`EVENTS_N_PARTICLES`
    seeds spread over the mesh (fixed generator seed), the last
    :data:`EVENTS_N_SECOND` released at step :data:`EVENTS_SECOND_RELEASE`,
    and raw weights on the quantum 0.25 (zeros included)."""
    from kelp.core.particles import ParticleStatus
    from tests._gen_golden_3d import _init_state

    case, _init, numerics = _case(scalars=True, n_time=EVENTS_N_TIME)
    n = EVENTS_N_PARTICLES
    rng = np.random.default_rng(4321)
    lon = rng.uniform(4.05, 5.98, n)
    lat = rng.uniform(4.05, 5.95, n)
    z = rng.uniform(0.2, 0.8, n)          # a fraction of 90 m away from the strip
    deep = ~((lon > 5.25) & (lon < 5.75) & (lat > 4.25) & (lat < 5.75))
    z = np.where(deep, z * 90.0, z)
    weights = 0.25 * rng.integers(0, 13, n).astype(np.float64)
    rel = np.zeros(n, dtype=np.int32)
    rel[n - EVENTS_N_SECOND:] = EVENTS_SECOND_RELEASE
    init = _init_state(case.mesh, lon, lat, z)
    status = np.where(rel > 0, int(ParticleStatus.NOT_RELEASED), int(ParticleStatus.ALIVE))
    init = init.replace(release_step=rel, status=status.astype(np.int32))
    return case, init, numerics, weights


def _write_events_inputs(tmp: Path) -> None:
    """Write ``field3.nc`` and ``labels3.nc`` into ``tmp``.

    The field has three entries, ``F_k = 0.55 + 0.5 sin(2 pi (lon - 4) / 0.08
    + 0.7 k) + 0.3 (lat - 5)``, NaN in a small box (gaps); the labels have
    three layers of different patterns, ``-1`` (outside) in parts."""
    import xarray as xr
    from kelp.statistics.config import GridSpec
    from kelp.statistics.grids import build_grid

    tmp.mkdir(parents=True, exist_ok=True)
    fg = build_grid(GridSpec("fgrid", "lonlat", lon=tuple(_EVENTS_FIELD_LON),
                             lat=tuple(_EVENTS_FIELD_LAT)))
    lon_c, lat_c = fg.lon_centres(), fg.lat_centres()
    xx, yy = np.meshgrid(lon_c, lat_c)
    hole = (xx > 5.1) & (xx < 5.2) & (yy > 4.2) & (yy < 4.6)
    ent = []
    for k in range(3):
        f = 0.55 + 0.5 * np.sin(2.0 * np.pi * (xx - 4.0) / 0.08 + 0.7 * k) + 0.3 * (yy - 5.0)
        ent.append(np.where(hole, np.nan, f))
    xr.Dataset(
        {"F": (("field", "lat", "lon"), np.stack(ent).astype(np.float64), {"units": "1"})},
        coords={"field": np.arange(3), "lat": ("lat", lat_c), "lon": ("lon", lon_c)},
    ).to_netcdf(tmp / "field3.nc", engine="scipy")

    lg = build_grid(GridSpec("lgrid", "lonlat", lon=tuple(_EVENTS_LABEL_LON),
                             lat=tuple(_EVENTS_LABEL_LAT)))
    lon_c, lat_c = lg.lon_centres(), lg.lat_centres()
    xx, yy = np.meshgrid(lon_c, lat_c)
    lab = np.empty((3, lat_c.size, lon_c.size), dtype=np.int32)
    lab[0] = np.where(xx < 5.0, 0, 1)
    lab[1] = np.where(yy < 5.0, 0, np.where(xx < 5.5, 1, -1))
    lab[2] = np.where(xx < 4.5, -1, np.where(yy < 4.75, 0, np.where(yy < 5.5, 1, 2)))
    xr.Dataset(
        {"label": (("layer", "lat", "lon"), lab)},
        coords={"lat": ("lat", lat_c), "lon": ("lon", lon_c)},
    ).to_netcdf(tmp / "labels3.nc", engine="scipy")


def run_event_stores(tmp) -> Dict[str, Path]:
    """Write the three stores of :data:`SECTION_EVENTS` below ``tmp``:
    ``{"run", "legs", "shards"}`` (legs cut at :data:`EVENTS_LEG_CUT`, shards
    cut at :data:`EVENTS_SHARD_CUT`), every run with ``time.max_age_days`` of
    :data:`EVENTS_MAX_AGE_STEPS` steps."""
    from kelp.core.config import TimeConfig
    from kelp.statistics.merge import concat_statistics
    from kelp.writers import load_restart

    tmp = Path(tmp)
    case, init, numerics, weights = _events_case()
    n = init.n_particles
    dt = float(numerics.dt)
    n_steps, cut = EVENTS_N_STEPS, EVENTS_LEG_CUT
    time = TimeConfig(max_age_days=EVENTS_MAX_AGE_STEPS * dt / 86400.0)
    age = EVENTS_MAX_AGE_STEPS
    _write_events_inputs(tmp)

    def make(store: Path, **kw):
        return _set_sampled(case, numerics, tmp, store, section=SECTION_EVENTS, time=time,
                            weights=weights, planned_steps=n_steps, **kw)

    run = tmp / "run_stats.zarr"
    _run_sampled(case, init, numerics, make(run, n_particles=n), n_steps=n_steps,
                 max_age_steps=age)

    leg1, leg2, restart = tmp / "leg1_stats.zarr", tmp / "leg2_stats.zarr", tmp / "leg1_r.nc"
    _run_sampled(case, init, numerics, make(leg1, n_particles=n),
                 n_steps=cut, checkpoint_freq=cut, restart_path=str(restart),
                 max_age_steps=age)
    r = load_restart(str(restart))
    if int(r["step_i"]) != cut - 1:
        raise RuntimeError(f"the first leg's restart names step {r['step_i']}, not {cut - 1}")
    _run_sampled(case, r["state"], numerics,
                 make(leg2, n_particles=n, start_step_i=cut, restart=r["statistics"]),
                 n_steps=n_steps - cut, start_step_i=cut,
                 sim_time_start=cut * dt, wet_streak=r["wet_streak"],
                 checkpoint_freq=cut, restart_path=str(tmp / "leg2_r.nc"),
                 max_age_steps=age)
    legs = concat_statistics([str(leg2), str(leg1)], str(tmp / "legs_stats.zarr"), kind="legs")

    shard_paths = []
    for k, (lo, hi) in enumerate(((0, EVENTS_SHARD_CUT), (EVENTS_SHARD_CUT, n))):
        path = tmp / f"shard{k}_stats.zarr"
        _run_sampled(case, _subset(init, lo, hi), numerics,
                     make(path, n_particles=hi - lo, particle_offset=lo, shard=True),
                     n_steps=n_steps, particle_offset=lo, max_age_steps=age)
        shard_paths.append(str(path))
    shards = concat_statistics(shard_paths[::-1], str(tmp / "shards_stats.zarr"),
                               kind="shards", expected_particles=n)
    return {"run": run, "legs": Path(legs), "shards": Path(shards)}


# ---------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------

def _jsonable(v: Any) -> Any:
    """An attribute value as plain JSON (numpy scalars and arrays as Python values)."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


_VERSION_IN_TEXT = re.compile(r'"kelp_version":"[^"]*"')


def _normalise_root(attrs: Dict[str, Any], *,
                    normalise_dir: Optional[Path] = None) -> Dict[str, Any]:
    """The root attributes without what differs from run to run or from version
    to version (see the module docstring)."""
    out = copy.deepcopy(attrs)
    for key in ("store_uuid", "merged_from", "kelp_version"):
        if key in out:
            out[key] = NORMALISED
    if isinstance(out.get("resumed_from"), dict) and "store_uuid" in out["resumed_from"]:
        out["resumed_from"]["store_uuid"] = NORMALISED
    resolved = (out.get("compat") or {}).get("resolved")
    if isinstance(resolved, dict) and "text" in resolved:
        text = _VERSION_IN_TEXT.sub(f'"kelp_version":"{NORMALISED}"', resolved["text"])
        resolved["text"] = text
        resolved["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if normalise_dir is not None:
        prefixes = sorted({str(Path(normalise_dir).resolve()), str(Path(normalise_dir))},
                          key=len, reverse=True)

        def _norm_path(s: str) -> str:
            for pref in prefixes:
                s = s.replace(pref, "<tmp>")
            return s

        for key in ("statistics_config", "input_provenance"):
            if isinstance(out.get(key), str):
                out[key] = _norm_path(out[key])
        stats_compat = (out.get("compat") or {}).get("statistics")
        if isinstance(stats_compat, dict) and isinstance(stats_compat.get("text"), str):
            text = _norm_path(stats_compat["text"])
            stats_compat["text"] = text
            stats_compat["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return out


def _normalise_array_attrs(attrs: Dict[str, Any]) -> Dict[str, Any]:
    """An array's attributes with the names of its ``coordinates`` attribute
    sorted: a merged store lists them in the order the file system lists the
    coordinate arrays of its input, which varies from run to run; without the
    names of the codes."""
    # the names of the codes of the tables (kelp.statistics.flags) are newer than the pinned
    # stores: left out here, pinned in tests/test_statistics_flags.py
    attrs = {k: v for k, v in attrs.items() if k not in ("flag_values", "flag_meanings")}
    coords = attrs.get("coordinates")
    if isinstance(coords, str):
        attrs = dict(attrs, coordinates=" ".join(sorted(coords.split())))
    return attrs


def _array_sha256(a: np.ndarray) -> str:
    if a.dtype.kind in "OUST":
        blob = json.dumps([str(x) for x in a.reshape(-1).tolist()],
                          ensure_ascii=False).encode("utf-8")
    else:
        blob = np.ascontiguousarray(a).tobytes()
    return hashlib.sha256(blob).hexdigest()


def manifest_of(store_path, *, normalise_dir: Optional[Path] = None) -> Dict[str, Any]:
    """The content-level description of a statistics store (see the module
    docstring): path -> group attributes, or array dtype, shape, dims,
    attributes and SHA-256, for the root (``"/"``) and everything below it."""
    import zarr

    out: Dict[str, Any] = {}

    def walk(group, path: str) -> None:
        attrs = _jsonable(dict(group.attrs))
        out[path or "/"] = {
            "attrs": _normalise_root(attrs, normalise_dir=normalise_dir) if not path else attrs,
        }
        for name, arr in sorted(group.arrays()):
            a = np.asarray(arr[...])
            dims = arr.metadata.dimension_names
            key = f"{path}/{name}" if path else name
            out[key] = {"dtype": a.dtype.str if a.dtype.kind not in "OUST" else "str",
                        "shape": list(a.shape),
                        "dims": [str(d) for d in dims] if dims is not None else [],
                        "attrs": _normalise_array_attrs(_jsonable(dict(arr.attrs))),
                        "sha256": _array_sha256(a)}
        for name, sub in sorted(group.groups()):
            walk(sub, f"{path}/{name}" if path else name)

    walk(zarr.open_group(str(store_path), mode="r"), "")
    return {k: out[k] for k in sorted(out)}


# ---------------------------------------------------------------------------
# The summary and the pinned shared-fields tag
# ---------------------------------------------------------------------------

def summary(tmp) -> str:
    """The "Statistics:" block of the uncut run (after its preflight), the store
    path replaced by ``<store>``."""
    tmp = Path(tmp)
    case, init, numerics = _case()
    store = tmp / "summary_stats.zarr"
    stats = _set(case, numerics, tmp, store, n_particles=init.n_particles)
    n_time = int(case.ds.sizes["time"])
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
                    dt=float(numerics.dt), direction=1, start_step_i=0, n_steps=N_STEPS,
                    particle_offset=0, realization_id=0)
    text = "\n".join(stats.summary_lines()) + "\n"
    return text.replace(str(store), "<store>")


def _tag_config():
    """The fixed configuration of the pinned shared-fields tag: a 3-D FESOM2
    run with beaching and the golden statistics section (no statistics
    variables), on paths that do not exist."""
    from kelp.core.config import (AppConfig, BeachingConfig, DataConfig, MeshConfig,
                                  ModeConfig, NumericsConfig)
    from kelp.statistics.config import parse_statistics

    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod", var_w="w",
                      var_eta="ssh")
    numerics = NumericsConfig(
        dt=1800.0, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, shared_fields_generation="golden-generation",
        beaching=BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3,
                                use_eta=True))
    return AppConfig(mode=mode, numerics=numerics,
                     mesh=MeshConfig(type="fesom2", meshpath="no_such_dir/fesom.mesh.diag.nc"),
                     data=DataConfig(ncinput="no_such_dir/forcing.nc"),
                     statistics=parse_statistics(copy.deepcopy(SECTION), Path(".")))


def pinned_tag(monkeypatch=None) -> str:
    """``tracking._shared_fields_tag`` of :func:`_tag_config` with the engine
    version pinned (``monkeypatch``: a pytest fixture; without it the version
    is replaced for the call and restored)."""
    from kelp import tracking

    fake = "0.0.0+golden"
    if monkeypatch is not None:
        monkeypatch.setattr(tracking, "_kelp_version", lambda: fake)
        monkeypatch.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)
        return tracking._shared_fields_tag(_tag_config())
    real = tracking._kelp_version
    tracking._kelp_version = lambda: fake
    try:
        return tracking._shared_fields_tag(_tag_config())
    finally:
        tracking._kelp_version = real


# ---------------------------------------------------------------------------
# Build and write
# ---------------------------------------------------------------------------

def build(tmp_dir) -> Dict[str, Any]:
    """The manifest of a fresh build in ``tmp_dir``: ``{"run", "legs", "shards"}``
    (one :func:`manifest_of` each), ``"shared_fields_tag"`` and ``"env"``."""
    from tests._bitwise import env_fingerprint

    stores = run_stores(tmp_dir)
    out: Dict[str, Any] = {name: manifest_of(path) for name, path in stores.items()}
    out["shared_fields_tag"] = pinned_tag()
    out["env"] = json.loads(json.dumps(env_fingerprint()))
    return out


def build_sampled(tmp_dir) -> Dict[str, Any]:
    """The manifest of a fresh sampled-section build in ``tmp_dir``:
    ``{"run", "legs", "shards"}`` (one :func:`manifest_of` each, temporary
    input directory normalised to ``<tmp>``) and ``"env"``."""
    from tests._bitwise import env_fingerprint

    tmp_dir = Path(tmp_dir)
    stores = run_sampled_stores(tmp_dir)
    out: Dict[str, Any] = {
        name: manifest_of(path, normalise_dir=tmp_dir) for name, path in stores.items()
    }
    out["env"] = json.loads(json.dumps(env_fingerprint()))
    return out


def build_tables(tmp_dir) -> Dict[str, Any]:
    """The manifest of a fresh build of :data:`SECTION_TABLES` in ``tmp_dir``:
    ``{"run", "legs", "shards"}`` (one :func:`manifest_of` each, temporary
    input directory normalised to ``<tmp>``) and ``"env"``."""
    from tests._bitwise import env_fingerprint

    tmp_dir = Path(tmp_dir)
    stores = run_table_stores(tmp_dir)
    out: Dict[str, Any] = {
        name: manifest_of(path, normalise_dir=tmp_dir) for name, path in stores.items()
    }
    out["env"] = json.loads(json.dumps(env_fingerprint()))
    return out


def build_events(tmp_dir) -> Dict[str, Any]:
    """The manifest of a fresh build of :data:`SECTION_EVENTS` in ``tmp_dir``:
    ``{"run", "legs", "shards"}`` (one :func:`manifest_of` each, temporary
    input directory normalised to ``<tmp>``) and ``"env"``."""
    from tests._bitwise import env_fingerprint

    tmp_dir = Path(tmp_dir)
    stores = run_event_stores(tmp_dir)
    out: Dict[str, Any] = {
        name: manifest_of(path, normalise_dir=tmp_dir) for name, path in stores.items()
    }
    out["env"] = json.loads(json.dumps(env_fingerprint()))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true",
                    help=f"write manifest.json and summary.txt to {DATA}")
    ap.add_argument("--sampled", action="store_true",
                    help="build manifest_sampled.json instead of manifest.json and summary.txt")
    ap.add_argument("--tables", action="store_true",
                    help="build manifest_tables.json instead of manifest.json and summary.txt")
    ap.add_argument("--events", action="store_true",
                    help="build manifest_events.json instead of manifest.json and summary.txt")
    ap.add_argument("--out", metavar="DIR", default=None,
                    help="write the files to DIR instead (a comparison build)")
    ap.add_argument("--workdir", metavar="DIR", default=None,
                    help="parent of the temporary run directory (default: $TMPDIR)")
    args = ap.parse_args(argv)
    if not args.write and args.out is None:
        ap.error("give --write or --out DIR")
    dest = DATA if args.out is None else Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kelp_golden_", dir=args.workdir) as tmp:
        if args.events:
            doc = build_events(Path(tmp) / "stores")
            (dest / "manifest_events.json").write_text(
                json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(f"wrote {dest / 'manifest_events.json'}")
        elif args.tables:
            doc = build_tables(Path(tmp) / "stores")
            (dest / "manifest_tables.json").write_text(
                json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(f"wrote {dest / 'manifest_tables.json'}")
        elif args.sampled:
            doc = build_sampled(Path(tmp) / "stores")
            (dest / "manifest_sampled.json").write_text(
                json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(f"wrote {dest / 'manifest_sampled.json'}")
        else:
            doc = build(Path(tmp) / "stores")
            text = summary(Path(tmp) / "summary")
            (dest / "manifest.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            (dest / "summary.txt").write_text(text)
            print(f"wrote {dest / 'manifest.json'} and {dest / 'summary.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
