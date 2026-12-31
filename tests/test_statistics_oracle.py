"""In-run statistics against an every-step NumPy oracle.

Each scenario runs the tracker once with a statistics set and a trajectory
file written at every step (``output_freq: 1``), on hourly records stamped
from 2001-01-31T00:00 (proleptic Gregorian), with delayed release (three
release steps), beaching with resuspension, RK2, no diffusion and the failure
reason tracked.  ``tests/_stats_oracle.py`` recomputes every item from the
trajectory records alone (the release block gives each particle's first
point), and the store of the run must equal it: integers exactly, event
steps and fractions, positions and coordinates bit for bit.

* 2-D: ``case_2d`` (a flat mesh from 3 to 7 degrees, ``u = 0.3`` m/s east,
  ``v = 0``), a shallow strip at 5.5 E that falls dry twice, particles that
  leave the mesh at the east and west edges, lines in two latitude bands on
  both sides of the crossing particles (the forward run meets the eastern
  ones, the backward run the western ones), and a pin: a particle released
  at the step whose later end in time is the midnight 2001-02-01T00:00 that
  crosses a line ``PIN_S`` seconds before that midnight;
* 3-D: ``case_3d`` with the beaching settings of
  ``tests/_gen_golden_3d.py::_beaching_resuspension_rk2``, the flow replaced
  by ``u = 0.2`` m/s east, ``v = 0`` and a vertical velocity uniform in space
  that oscillates with a 12-hour period, so the particles cross a 40-m
  horizon both ways.

``test_oracle_preconditions`` first checks, against numbers computed in the
test from the seeds, the analytic flow, ``dt`` and the geometry, that the
compared quantities are not empty.  ``test_snapshot_row_sum`` checks the row
sum of the three ``snapshots`` items (positions at five ages, the last one
not reached by the particles released late) against the particles that
reach each age, counted from the seeds.  The weighted runs repeat each
scenario with signed particle weights (a zero weight, a weight half a
quantum above an even number of quanta) on one item of every type: the
weight twins equal the oracle's, and weights of 1.0 at quantum 1.0 give twins
equal to the counts.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from kelp.core.config import BeachingConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from tests import _stats_oracle as O
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

ALIVE = int(ParticleStatus.ALIVE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
HAVE_HEALPY = importlib.util.find_spec("healpy") is not None
#: Metres per degree of latitude (the tracker's constant).
M_PER_DEG = 111120.0


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Scenario:
    three_d: bool
    direction: int
    case: Any
    init: Any
    numerics: NumericsConfig
    n_steps: int
    section: dict
    u: float                      # eastward speed of the flow (m/s)
    crossers: List[int]           # the particles that meet the lines and the horizon
    exiters: List[int]            # the particles that leave the mesh
    w: Optional[np.ndarray]       # w per record (positive up), 3-D only
    horizon: Optional[float]
    sectors: Optional[dict]       # the horizon area boxes
    pins: List[int] = dataclasses.field(default_factory=list)   # crossers placed PIN_S before midnight

    @property
    def dt(self) -> float:
        return float(self.numerics.dt)


def _vee(x: float, lat0: float, lat1: float, gap: float, step: int) -> List[List[float]]:
    """A northward and a southward piece ``gap`` degrees apart at their ends
    (``step = -1`` mirrors them westward)."""
    return [[x, lat0], [x + step * gap / 2, lat1], [x + step * gap, lat0]]


def _lines_2d() -> List[dict]:
    """South band 3.55-3.95 N: a vee (two crossings in one step), a meridian met
    after one day, a zigzag with segment ids; north band 6.05-6.45 N: a
    southward meridian.  ``_e`` lines lie east of the crossing particles,
    ``_w`` lines west."""
    out = []
    for tag, s, x_vee, x_late, x_zig, x_north in (("e", 1, 4.200, 4.345, 4.26, 4.30),
                                                   ("w", -1, 4.000, 3.855, 3.94, 3.90)):
        out += [
            {"name": f"vee_{tag}", "coords": _vee(x_vee, 3.55, 3.95, 0.008, s)},
            {"name": f"late_{tag}", "coords": [[x_late, 3.55], [x_late, 3.95]]},
            {"name": f"zig_{tag}", "coords": [[x_zig, 3.55], [x_zig, 3.75],
                                               [x_zig + s * 0.02, 3.95]],
             "segment_ids": [3, 7, 0]},
            {"name": f"north_{tag}", "coords": [[x_north, 6.45], [x_north, 6.05]]},
        ]
    return out


def _lines_3d() -> List[dict]:
    """Lines across 4.75-5.25 N: a vee, a meridian with a depth range [0, 40),
    a meridian met after one day (``_e`` east of the crossing particles, ``_w``
    west)."""
    out = []
    for tag, s, x_vee, x_shallow, x_late in (("e", 1, 4.985, 4.935, 5.035),
                                              ("w", -1, 4.775, 4.83, 4.69)):
        out += [
            {"name": f"vee_{tag}", "coords": _vee(x_vee, 4.75, 5.25, 0.002, s)},
            {"name": f"shallow_{tag}", "coords": [[x_shallow, 4.75], [x_shallow, 5.25]],
             "depth_range": [0.0, 40.0]},
            {"name": f"late_{tag}", "coords": [[x_late, 5.25], [x_late, 4.75]]},
        ]
    return out


def _write_layered_labels(path: Path, x0: float, x1: float) -> str:
    """Two label layers on the 0.5-degree grid over the mesh: layer 0 west 0 /
    east 1 of the mesh centre; layer 1 label 2 south of the centre, none north."""
    import xarray as xr
    mid = 0.5 * (x0 + x1)
    centres = x0 + 0.25 + 0.5 * np.arange(int(round((x1 - x0) / 0.5)))
    lon, lat = np.meshgrid(centres, centres)
    layer0 = np.where(lon < mid, 0, 1)
    layer1 = np.where(lat < mid, 2, -1)
    xr.Dataset({"label": (("layer", "lat", "lon"),
                          np.stack([layer0, layer1]).astype(np.int32))},
               coords={"lon": centres, "lat": centres}).to_netcdf(path)
    return str(path)


def _section(tmp: Path, three_d: bool) -> dict:
    """The full set of items of one dimensionality (absolute paths, inline lines)."""
    x0, x1 = (4.0, 6.0) if three_d else (3.0, 7.0)
    mid = 0.5 * (x0 + x1)
    depth = ["depth"] if three_d else []
    cell_step = 0.1 if three_d else 0.25
    sec: Dict[str, Any] = {
        "grids": {
            "west": {"lonlat": {"lon": [x0, mid, cell_step], "lat": [x0, x1, cell_step]}},
            "lab": {"lonlat": {"lon": [x0, x1, 0.5], "lat": [x0, x1, 0.5]}},
        },
        "labels": {"layered": {"grid": "lab", "var": "label",
                               "file": _write_layered_labels(tmp / "labels.nc", x0, x1)}},
        "windows": {"d": {"every": "1D"}},
        "age_bins": {"a": {"every_days": 1, "max_days": 2}},
        "cohorts": {"by": ["release_time"]},
        "items": [
            {"name": "presence", "type": "counts", "grid": "west", "window": "d",
             "age_bins": "a", "by": ["cell"] + depth + ["window", "cohort", "age"]},
            {"name": "strips", "type": "counts", "labels": "layered", "age_bins": "a",
             "by": ["label"] + depth + ["cohort", "age"]},
            {"name": "per_day", "type": "counts", "by": ["window"], "window": "d"},
            {"name": "followed", "type": "counts", "by": ["cohort", "age"], "age_bins": "a",
             "status": "alive_and_beached", "min_follow_up_days": 0.25},
            {"name": "lost", "type": "failures", "grid": "lab", "by": ["cell", "window"],
             "window": "d"},
            {"name": "sections", "type": "crossings", "window": "d", "age_bins": "a",
             "by": ["line", "line_segment", "direction"] + depth + ["window", "cohort", "age"],
             "per_particle": True, "log": True, "max_piece_km": 1000.0,
             "lines": {"inline": _lines_3d() if three_d else _lines_2d()}},
            # snapshots at ages: positions by cell, depth, day and cohort; at-age
            # connectivity on the two label layers; a plain map
            {"name": "at_age", "type": "snapshots", "grid": "west", "window": "d",
             "by": ["cell"] + depth + ["window", "cohort"], "ages_days": AGES},
            {"name": "conn", "type": "snapshots", "labels": "layered", "by": ["cohort", "label"],
             "status": "alive_and_beached", "ages_days": AGES},
            {"name": "plain", "type": "snapshots", "grid": "lab", "by": ["cell"],
             "ages_days": AGES},
        ],
    }
    if HAVE_HEALPY:
        sec["grids"]["hp"] = {"healpix": 64, "box": [x0, x1, x0, x1]}
        sec["items"].append({"name": "hp_presence", "type": "counts", "grid": "hp",
                             "by": ["cell"], "status": "alive_and_beached"})
    if three_d:
        sec["depth_bins"] = {"layers": [0.0, 10.0, 25.0, 50.0, 100.0]}
        for it in sec["items"]:
            if "depth" in it["by"]:
                it["depth_bins"] = "layers"
        sec["cohorts"] = {"by": ["release_time", "release_depth"],
                          "release_depth": {"edges_m": [0.0, 25.0, 60.0]}}
        sec["grids"]["g3"] = {"lonlat": {"lon": [4.0, 6.0, 0.05], "lat": [4.0, 6.0, 0.05]}}
        sec["labels"]["sectors"] = {"grid": "g3", "boxes": dict(SECTORS_3D)}
        sec["items"].append({"name": "h40", "type": "horizon_crossings", "depth": HORIZON,
                             "area": {"labels": "sectors"}, "window": "d",
                             "by": ["label", "direction", "window"]})
    return sec


#: Ages of the snapshots items (days): 3, 6, 12, 24, 27 steps of the 2-D run
#: (dt 3600 s), 6, 12, 24, 48, 54 of the 3-D run (dt 1800 s); the last one is
#: not reached by the particles released late.
AGES = [0.125, 0.25, 0.5, 1.0, 1.125]
HORIZON = 40.0
SECTORS_3D = {"south": [4.5, 5.5, 4.5, 5.0], "mid": [4.5, 5.5, 5.0, 5.15]}
#: 3-D w per record: amplitude (m/s) and period (records).
W_AMP, W_PERIOD = 2e-3, 12.0
#: The 2-D pin: its crossing lies PIN_S seconds before the midnight
#: 2001-02-01T00:00, in the first day's window.  A uniform time offset forward
#: by more than PIN_S moves it into the second day (an offset back moves the
#: step that ends at midnight into the first); step ends and the other events
#: lie at least FRAC_MARGIN * dt from every midnight and see neither.
PIN_S = 0.5


def _pin_seed(direction: int) -> Tuple[float, float, int]:
    """``(lon, lat, release step)`` of the 2-D pin, released at the step that
    ends at the midnight (global step 23 forward, 6 backward).  Forward it
    crosses ``late_e`` in that step, ``PIN_S`` seconds before its end;
    backward it crosses ``late_w`` in the next step (global step 7, which
    starts at the midnight), ``PIN_S`` seconds after that start; both events
    lie ``PIN_S`` seconds before the midnight in time, more than a minute of
    age after the release."""
    x_late = {ln["name"]: ln["coords"][0][0] for ln in _lines_2d()}
    lat = 3.62
    step_deg = 0.3 * 3600.0 / (math.cos(math.radians(lat)) * M_PER_DEG)
    f = PIN_S / 3600.0
    if direction > 0:
        return x_late["late_e"] - (1.0 - f) * step_deg, lat, 23
    return x_late["late_w"] + (1.0 + f) * step_deg, lat, 6


def _scenario_2d(tmp: Path, direction: int) -> Scenario:
    case = synth.case_2d(n_time=32, calendar="proleptic_gregorian")
    strip = (case.mesh.nodes_lon == 5.5) & (case.mesh.nodes_lat >= 4.5) & (case.mesh.nodes_lat <= 5.5)
    case.mesh.depth[strip] = 1.0
    eta = np.zeros(32)
    eta[6:10] = -0.9                       # the strip falls dry twice
    eta[18:22] = -0.9
    ds = case.ds.copy(deep=True)
    ds["ssh"][:] = eta[:, None]
    case = dataclasses.replace(case, ds=ds, mode=dataclasses.replace(case.mode, var_eta="ssh"))
    #            lon    lat   release step
    seeds = [(4.10, 3.80, 0), (4.115, 3.70, 2), (4.053, 3.65, 5),          # crossers, south band
             (4.10, 6.20, 0), (4.20, 6.30, 2), (4.15, 6.35, 5),          # crossers, north band
             (5.40, 4.70, 0), (5.45, 5.00, 2), (5.35, 5.30, 0),          # on the strip
             (6.94, 4.20, 0), (6.90, 5.80, 2),                           # leave the mesh east
             (3.06, 4.20, 0), (3.10, 5.80, 2),                           # leave the mesh west
             (4.60, 4.50, 5),
             _pin_seed(direction)]                                       # the pin
    pin = len(seeds) - 1
    lon, lat, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    status = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    init = make_state(lon, lat).replace(release_step=rel, status=status,
                                        failure_reason=np.zeros(lon.size, dtype=np.int8))
    beach = BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
                           resuspension="auto", min_wet_steps=1)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True,
                              beaching=beach, output_freq=1)
    exiters = [9, 10] if direction > 0 else [11, 12]
    return Scenario(False, direction, case, init, numerics, 30, _section(tmp, False), 0.3,
                    list(range(6)) + [pin], exiters, None, None, None, pins=[pin])


def _w_records(n: int) -> np.ndarray:
    return W_AMP * np.cos(2.0 * np.pi * np.arange(n) / W_PERIOD)


def _scenario_3d(tmp: Path, direction: int) -> Scenario:
    from tests._gen_golden_3d import RUN_DT

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0   # the strip
        return d
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 4
    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth, calendar="proleptic_gregorian")
    # 90 m deep up to the strip: particles below 1 m pass over it
    case.mesh.metadata["elem_bed"] = np.asarray(case.mesh.depth)[case.mesh.elem_nodes].max(axis=1)
    ds = case.ds.copy(deep=True)
    w = _w_records(len(eta))
    ds["unod"][:] = 0.2
    ds["vnod"][:] = 0.0
    ds["w"][:] = w[:, None, None]
    case = dataclasses.replace(case, ds=ds)
    #            lon    lat    z    release step
    seeds = [(4.85, 4.80, 30.0, 0), (4.80, 4.90, 45.0, 4), (4.90, 5.10, 35.0, 10),
             (4.95, 5.20, 50.0, 0), (4.88, 4.85, 47.0, 0),               # crossers
             (5.30, 4.60, 0.2, 0), (5.35, 4.60, 0.5, 4), (5.40, 5.40, 0.8, 0),
             (5.35, 5.40, 0.5, 10),                                       # on the strip
             (5.97, 4.30, 10.0, 0), (5.985, 5.70, 10.0, 4),              # leave the mesh east
             (4.03, 4.30, 10.0, 0), (4.015, 5.70, 10.0, 4),              # leave the mesh west
             (4.90, 5.30, 70.0, 4)]                                       # release depth off the cohort edges
    lon, lat, z, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    from tests._gen_golden_3d import _init_state
    init = _init_state(case.mesh, lon, lat, z)
    init = init.replace(release_step=rel,
                        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32))
    beach = BeachingConfig(
        enabled=True, criteria=["depth", "stochastic"], depth_min=0.3, use_eta=True,
        t_beach=10800.0, resuspension="auto_or_stochastic", t_resuspend=7200.0,
        min_wet_steps=1, seed=4242)
    numerics = NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, beaching=beach,
                              output_freq=1)
    exiters = [9, 10] if direction > 0 else [11, 12]
    return Scenario(True, direction, case, init, numerics, 60, _section(tmp, True), 0.2,
                    list(range(5)), exiters, w, HORIZON, SECTORS_3D)


def _build(tmp: Path, three_d: bool, direction: int) -> Scenario:
    return (_scenario_3d if three_d else _scenario_2d)(tmp, direction)


def _run(sc: Scenario, tmp: Path, *, name: str = "run", output_freq: int = 1,
         statistics: bool = True, section: Optional[dict] = None,
         particle_weights: Optional[np.ndarray] = None) -> Dict[str, Path]:
    """One run of the scenario: the trajectory file and the statistics store
    (``section``: another statistics section than the scenario's;
    ``particle_weights``: the raw weights of its particles)."""
    numerics = dataclasses.replace(sc.numerics, output_freq=output_freq)
    traj, store = tmp / f"{name}.nc", tmp / f"{name}_stats.zarr"
    stats = None
    if statistics:
        stats = synth.stats_for(sc.section if section is None else section, sc.case, tmp,
                                n_particles=sc.init.n_particles, planned_steps=sc.n_steps,
                                numerics=numerics, output_path=str(store),
                                particle_weights=particle_weights)
    synth.run(sc.case, sc.init, numerics, n_steps=sc.n_steps, direction=sc.direction,
              stats=stats, path=traj)
    return {"traj": traj, "store": store}


def _store_view(path: Path) -> dict:
    """The run's latest generation and its canonical rows per logged item."""
    from kelp.statistics.store import iter_canonical_rows, read_generation
    gen = read_generation(str(path))
    rows = {}
    for item in gen["record"]["rows"]:
        blocks = list(iter_canonical_rows(str(path), item))
        cols = [c for c, _ in gen["record"]["streams"][item]["columns"]]
        dtypes = dict(gen["record"]["streams"][item]["columns"])
        rows[item] = {c: (np.concatenate([b[c] for b in blocks]) if blocks
                          else np.zeros(0, dtype=np.dtype(dtypes[c]))) for c in cols}
    return {"gen": gen, "rows": rows}


_CACHE: Dict[Tuple[bool, int], dict] = {}


@pytest.fixture(scope="module")
def scenario_runs(tmp_path_factory):
    """``(three_d, direction) -> {"sc", "paths", "steps", "oracle", "store"}``,
    each scenario run once per module."""
    from kelp.writers import load_trajectories

    def get(three_d: bool, direction: int) -> dict:
        key = (three_d, direction)
        if key not in _CACHE:
            tmp = tmp_path_factory.mktemp(f"oracle_{'3d' if three_d else '2d'}_{direction:+d}")
            sc = _build(tmp, three_d, direction)
            paths = _run(sc, tmp)
            view = _store_view(paths["store"])
            attrs = view["gen"]["root_attrs"]
            traj = load_trajectories(str(paths["traj"]))
            steps = O.steps_from_records(traj, t_g0=float.fromhex(attrs["t_g0_hex"]),
                                         dt=float(attrs["dt"]), direction=int(attrs["direction"]))
            orc = O.oracle(sc.section, steps, clock_attrs=attrs, planned_steps=sc.n_steps,
                           particle_offset=0, three_d=three_d, reason=steps.get("reason1"))
            _CACHE[key] = {"sc": sc, "tmp": tmp, "paths": paths, "steps": steps,
                           "traj": traj, "oracle": orc, "store": view}
        return _CACHE[key]
    yield get
    _CACHE.clear()


DIRS = [pytest.param(1, id="forward"), pytest.param(-1, id="backward")]
DIMS = [pytest.param(False, id="2d"), pytest.param(True, id="3d")]


# ---------------------------------------------------------------------------
# The analytic flow: positions, crossings, horizon crossings, exits
# ---------------------------------------------------------------------------

#: Smallest distance of an analytic event from a step end, a bin edge or a
#: depth range end (fraction of a step / seconds / metres): the analytic
#: expectation is then decided far above the roundoff of the tracker.
FRAC_MARGIN = 0.02
AGE_MARGIN_S = 60.0
DEPTH_MARGIN_M = 0.25


def _w_at(sc: Scenario, k: int) -> float:
    """The uniform w at the boundary of global steps ``k - 1`` and ``k`` (linear
    between the hourly records; the forward run starts at record 0, the
    backward run at the last record)."""
    hours = k * sc.dt / 3600.0
    t = hours if sc.direction > 0 else (sc.w.size - 1) - hours
    i = int(math.floor(t))
    if i == t:
        return float(sc.w[i])
    a = t - i
    return float(sc.w[i] * (1.0 - a) + sc.w[i + 1] * a)


def _path(sc: Scenario, p: int) -> Tuple[np.ndarray, float, np.ndarray]:
    """``(lon, lat, z)`` of particle ``p`` at the boundaries of its steps: entry
    ``j`` is the start of global step ``r + j`` (lon and z ``(n - r + 1,)``)."""
    r = int(sc.init.release_step[p])
    lat = float(sc.init.lat[p])
    delta = sc.u * sc.dt / (math.cos(math.radians(lat)) * M_PER_DEG)
    n = sc.n_steps - r
    lon = float(sc.init.lon[p]) + sc.direction * delta * np.arange(n + 1)
    z = np.zeros(n + 1)
    z[0] = float(sc.init.z[p])
    if sc.three_d:
        for j in range(n):
            k = r + j
            z[j + 1] = z[j] - sc.direction * sc.dt * 0.5 * (_w_at(sc, k) + _w_at(sc, k + 1))
    return lon, lat, z


def _age_bin(sc: Scenario, g: int, r: int, frac: float) -> int:
    age = (g - r + frac) * sc.dt
    k = int(age // 86400.0)
    assert abs(age - round(age / 86400.0) * 86400.0) > AGE_MARGIN_S, (g, r, frac)
    return k


def analytic_crossings(sc: Scenario) -> List[dict]:
    """Every line crossing of the crossing particles from the analytic flow:
    particle, step, fraction, line, physical direction (1 for a northward
    piece, 0 for a southward one: the water moves east), depth and age bin.
    The design keeps every event away from step ends, depth range ends and
    age bin edges."""
    lines = sc.section["items"][5]["lines"]["inline"]
    out = []
    for p in sc.crossers:
        r = int(sc.init.release_step[p])
        lon, lat, z = _path(sc, p)
        for j in range(lon.size - 1):
            for line in lines:
                v = np.asarray(line["coords"], dtype=np.float64)
                lo, hi = line.get("depth_range", (-math.inf, math.inf))
                for e in range(v.shape[0] - 1):
                    (xa, ya), (xb, yb) = v[e], v[e + 1]
                    if not min(ya, yb) < lat < max(ya, yb):
                        continue
                    xc = xa + (xb - xa) * (lat - ya) / (yb - ya)
                    f = (xc - lon[j]) / (lon[j + 1] - lon[j])
                    if not 0.0 < f < 1.0:
                        continue
                    # the pin lies PIN_S seconds from a step end on purpose (still
                    # ~1e-6 degrees, far above the roundoff of the tracker)
                    margin = 0.5 * PIN_S / sc.dt if p in sc.pins else FRAC_MARGIN
                    assert margin < f < 1.0 - margin, (p, r + j, line["name"], f)
                    zc = z[j] + f * (z[j + 1] - z[j])
                    assert min(abs(zc - lo), abs(zc - hi)) > DEPTH_MARGIN_M, (p, line["name"], zc)
                    if not lo <= zc < hi:
                        continue
                    out.append({"particle": p, "g": r + j, "frac": f, "line": line["name"],
                                "direction": 1 if yb > ya else 0, "z": zc,
                                "age": _age_bin(sc, r + j, r, f)})
    return out


def analytic_horizon(sc: Scenario) -> List[dict]:
    """Every horizon crossing of the crossing particles: step, physical
    direction (0 downward), sector (-1 outside the area)."""
    out = []
    for p in sc.crossers:
        r = int(sc.init.release_step[p])
        lon, lat, z = _path(sc, p)
        for j in range(z.size - 1):
            s0, s1 = z[j] >= sc.horizon, z[j + 1] >= sc.horizon
            if s0 == s1:
                continue
            f = (sc.horizon - z[j]) / (z[j + 1] - z[j])
            assert FRAC_MARGIN < f < 1.0 - FRAC_MARGIN, (p, r + j, f)
            step_dir = 0 if z[j] < sc.horizon else 1
            sector = -1
            x = lon[j] + f * (lon[j + 1] - lon[j])
            for k, (x0, x1, y0, y1) in enumerate(sc.sectors.values()):
                if x0 <= x < x1 and y0 <= lat < y1:
                    sector = k
                    break
            out.append({"particle": p, "g": r + j, "frac": f, "sector": sector,
                        "direction": step_dir if sc.direction > 0 else 1 - step_dir})
    return out


def analytic_exits(sc: Scenario) -> Dict[int, int]:
    """The step at which each exiting particle leaves the mesh: the first step
    whose end would lie beyond the mesh edge."""
    edge = (6.0 if sc.direction > 0 else 4.0) if sc.three_d else (7.0 if sc.direction > 0 else 3.0)
    out = {}
    for p in sc.exiters:
        r = int(sc.init.release_step[p])
        lon, _lat, _z = _path(sc, p)
        beyond = np.nonzero((lon - edge) * sc.direction > 0)[0]
        assert beyond.size, p
        j = int(beyond[0])
        assert abs(lon[j] - edge) > FRAC_MARGIN * abs(lon[1] - lon[0])
        out[p] = r + j - 1
    return out


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

def _same_values(got: np.ndarray, want: np.ndarray, name: str) -> None:
    """Equal coordinate values: text as text, numbers exactly (bit for bit in
    float64; integers whatever their width)."""
    got, want = np.asarray(got), np.asarray(want)
    if want.dtype.kind in "US":
        assert got.astype(str).tolist() == want.astype(str).tolist(), name
    elif want.dtype.kind == "f":
        assert_bitwise(got.astype(np.float64), want.astype(np.float64), name)
    else:
        assert got.dtype.kind in "iu", (name, got.dtype)
        assert got.astype(np.int64).tolist() == want.astype(np.int64).tolist(), name


def assert_store_equals_oracle(view: dict, orc: dict) -> None:
    """Every dense array, coordinate, per-particle table and canonical row of
    the run's store equals the oracle's: integers exactly, floats bit for bit."""
    gen = view["gen"]
    assert sorted(gen["dense"]) == sorted(orc["dense"])
    for item, arrays in orc["dense"].items():
        assert sorted(gen["dense"][item]) == sorted(arrays), item
        for name, (want, dims) in arrays.items():
            got, got_dims = gen["dense"][item][name]
            assert tuple(got_dims) == tuple(dims), (item, name, got_dims, dims)
            assert_bitwise(got, want, f"{item}.{name}")
        assert sorted(gen["coords"][item]) == sorted(orc["coords"][item]), item
        for name, want in orc["coords"][item].items():
            _same_values(gen["coords"][item][name][0], want, f"{item}.{name}")
    assert sorted(gen["tables"]) == sorted(orc["tables"])
    for item, cols in orc["tables"].items():
        assert sorted(gen["tables"][item]) == sorted(cols), item
        for name, want in cols.items():
            assert_bitwise(gen["tables"][item][name][0], want, f"tables {item}.{name}")
    assert sorted(view["rows"]) == sorted(orc["rows"])
    for item, cols in orc["rows"].items():
        assert list(view["rows"][item]) == list(cols), item
        for name, want in cols.items():
            assert_bitwise(view["rows"][item][name], want, f"rows {item}.{name}")


def _sum_to(data: np.ndarray, dims, keep) -> np.ndarray:
    """``data`` summed over every dim not in ``keep`` (kept dims in their order)."""
    axes = tuple(i for i, d in enumerate(dims) if d not in keep)
    return data.sum(axis=axes)


def _dense(src: dict, item: str, name: str = "count") -> Tuple[np.ndarray, tuple]:
    """``(data, dims)`` of a dense array from a store generation or an oracle."""
    a = src["dense"][item][name]
    return np.asarray(a[0]), tuple(a[1])


# ---------------------------------------------------------------------------
# Preconditions: the compared numbers are the expected, non-zero ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("three_d", DIMS)
def test_oracle_preconditions(scenario_runs, three_d, direction):
    res = scenario_runs(three_d, direction)
    sc, gen, orc, traj = res["sc"], res["store"]["gen"], res["oracle"], res["traj"]
    sources = {"run": {"dense": gen["dense"], "rows": res["store"]["rows"],
                       "tables": {it: {k: v[0] for k, v in cols.items()}
                                  for it, cols in gen["tables"].items()}},
               "oracle": orc}

    # line crossings: the number per direction, the steps with two crossings of
    # one particle and the age bins, from the analytic flow
    want = analytic_crossings(sc)
    assert want
    want_dir = Counter(c["direction"] for c in want)
    assert want_dir[0] > 0 and want_dir[1] > 0
    want_double = {(c["particle"], c["g"]) for c in want
                   if sum((d["particle"], d["g"]) == (c["particle"], c["g"]) for d in want) > 1}
    assert want_double
    want_age = Counter(c["age"] for c in want)
    assert want_age[0] > 0 and want_age[1] > 0
    for label, src in sources.items():
        rows = src["rows"]["sections"]
        assert Counter(rows["direction"].tolist()) == want_dir, label
        pg = Counter(zip(rows["particle"].tolist(), rows["g"].tolist()))
        assert {k for k, v in pg.items() if v > 1} == want_double, label
        assert sorted(zip(rows["particle"].tolist(), rows["g"].tolist())) == sorted(
            (c["particle"], c["g"]) for c in want), label
        count, dims = _dense(src, "sections")
        assert _sum_to(count, dims, ("age",)).tolist() == [want_age[0], want_age[1]], label
        assert int(_dense(src, "sections", "outside")[0]) == 0, label
        # the per-particle net: some entries non-zero, and a particle that crossed a
        # line twice in opposite directions (count 2, net 0)
        net = np.asarray(src["tables"]["sections"]["net"])
        pcount = np.asarray(src["tables"]["sections"]["count"])
        assert np.count_nonzero(net) > 0, label
        assert ((pcount == 2) & (net == 0)).any(), label
    if three_d:
        lines = sc.section["items"][5]["lines"]["inline"]
        ranged = [ln["name"] for ln in lines if "depth_range" in ln]
        assert any(c["line"] in ranged for c in want)        # a crossing kept by the range ...
        # ... and one dropped by it: the same line met below 40 m
        assert any(c["line"] in ranged and c["z"] >= 40.0
                   for c in analytic_crossings(dataclasses.replace(
                       sc, section=_without_depth_ranges(sc.section))))

    # line crossings per daily window, from the analytic event times; the 2-D pin
    # lies PIN_S seconds before the midnight, in the first day (in the run and in
    # the oracle: a uniform time offset forward by more than PIN_S moves it)
    attrs = gen["root_attrs"]
    t_g0, dt, d = float.fromhex(attrs["t_g0_hex"]), float(attrs["dt"]), int(attrs["direction"])

    def before_midnight(g, frac) -> float:
        return 86400.0 - ((t_g0 + (int(g) * d) * dt) + (float(frac) * dt) * d)

    assert sum(c["particle"] in sc.pins for c in want) == len(sc.pins) == (0 if three_d else 1)
    for c in want:
        gap = before_midnight(c["g"], c["frac"])
        if c["particle"] in sc.pins:
            assert 0.0 < gap <= PIN_S + 1e-6, (c, gap)
        else:
            assert abs(gap) > 0.5 * FRAC_MARGIN * dt, (c, gap)
    want_win = Counter(int(before_midnight(c["g"], c["frac"]) <= 0.0) for c in want)
    for label, src in sources.items():
        count, dims = _dense(src, "sections")
        assert _sum_to(count, dims, ("window",)).tolist() == [want_win[0], want_win[1]], label
        rows = src["rows"]["sections"]
        for p in sc.pins:
            k = np.flatnonzero(rows["particle"] == p)
            assert k.size == 1, (label, p)
            gap = before_midnight(rows["g"][k[0]], rows["frac"][k[0]])
            assert 0.0 < gap <= PIN_S + 1e-6, (label, p, gap)

    # failures: the three transitions, two reason codes; the exits from the analytic flow
    exits = analytic_exits(sc)
    for label, src in sources.items():
        count, dims = _dense(src, "lost")
        by_tr = _sum_to(count, dims, ("transition", "reason"))
        assert (by_tr.sum(axis=1) > 0).all(), (label, by_tr)
        assert np.count_nonzero(by_tr.sum(axis=0)) >= 2, (label, by_tr)
        if not three_d:                    # deterministic beaching: no other way out
            assert int(by_tr[1].sum()) == len(exits), label
    st = np.asarray(traj["status"])
    for p, g in exits.items():
        if not three_d:
            assert st[p, g] == int(ParticleStatus.OUTSIDE) and st[p, g - 1] == ALIVE, (p, g)

    # the part-domain grid has an outside count: the particle-steps east of its
    # edge (and, in 3-D, those of the particle released below the cohort edges)
    lon = np.asarray(traj["lon"])
    alive = st == ALIVE
    has_cohort = res["oracle"]["tables"]["_set"]["cohort"] >= 0
    x0 = 4.0 if three_d else 3.0
    want_out = int(np.count_nonzero(alive & ~((lon >= x0) & (lon < 5.0) & has_cohort[:, None])))
    assert want_out > 0
    for label, src in sources.items():
        assert int(_dense(src, "presence", "outside")[0]) == want_out, label

    # counts in both daily windows, the step that ends at midnight in the second
    g_mid = int(round(abs(86400.0 - t_g0) / dt)) - 1
    assert t_g0 + (g_mid + 1) * dt * d == 86400.0          # step g_mid ends at 2001-02-01T00:00
    second = [g for g in range(sc.n_steps) if t_g0 + (g + 1) * dt * d >= 86400.0]
    assert g_mid in second
    want_day = [int(alive[:, [g for g in range(sc.n_steps) if g not in second]].sum()),
                int(alive[:, second].sum())]
    assert min(want_day) > 0
    for label, src in sources.items():
        assert _dense(src, "per_day")[0].tolist() == want_day, label

    # counts in age bins 0 and 1 (layer 0 of the labels covers the whole mesh)
    rel = np.maximum(np.asarray(sc.init.release_step, dtype=np.int64), 0)
    age = ((np.arange(sc.n_steps)[None, :] - rel[:, None] + 1) * dt) // 86400.0
    want_age_counts = [int((alive & (age == k) & has_cohort[:, None]).sum()) for k in (0, 1)]
    assert min(want_age_counts) > 0
    for label, src in sources.items():
        count, dims = _dense(src, "strips")
        layer0 = count[0]
        assert _sum_to(layer0, dims[1:], ("age",)).tolist() == want_age_counts, label

    # 3-D: horizon crossings in both directions, one outside the area
    if three_d:
        hz = analytic_horizon(sc)
        inside = Counter(h["direction"] for h in hz if h["sector"] >= 0)
        n_out = sum(h["sector"] < 0 for h in hz)
        assert inside[0] > 0 and inside[1] > 0 and n_out > 0
        for label, src in sources.items():
            count, dims = _dense(src, "h40")
            assert _sum_to(count, dims, ("direction",)).tolist() == [inside[0], inside[1]], label
            assert int(_dense(src, "h40", "outside")[0]) == n_out, label

    # snapshots: every age a whole number of steps, resolved by the run as here
    n_k = [a * 86400.0 / dt for a in AGES]
    assert all(n == round(n) for n in n_k)
    for item in ("at_age", "conn", "plain"):
        assert gen["item_attrs"][item]["snapshot_steps"] == [int(round(n)) for n in n_k], item
        assert gen["item_attrs"][item]["measure"] == "particles at age", item


def _per_age(data: np.ndarray, dims, keep=("snapshot_age",)) -> np.ndarray:
    """``data`` summed over every dim not in ``keep``, the kept dims in the
    order of ``keep``."""
    kept = [d for d in dims if d in keep]
    summed = _sum_to(data, dims, keep)
    return np.transpose(summed, [kept.index(d) for d in keep if d in kept])


#: Particles that reach each age of :data:`AGES` within the run, from the
#: release steps and the run length alone.
REACHED = {(False, 1): [15, 15, 14, 14, 11], (False, -1): [15, 15, 15, 15, 11],
           (True, 1): [14, 14, 14, 14, 12], (True, -1): [14, 14, 14, 14, 12]}


@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("three_d", DIMS)
def test_snapshot_row_sum(scenario_runs, three_d, direction):
    """Per age (and per cohort; per label layer for ``conn``) the four arrays
    of a snapshots item add up to the particles that reached the age within
    the run, in the store and in the oracle."""
    res = scenario_runs(three_d, direction)
    sc, gen, orc = res["sc"], res["store"]["gen"], res["oracle"]
    n_part = sc.init.n_particles
    rel = np.maximum(np.asarray(sc.init.release_step, dtype=np.int64), 0)
    n_k = np.array([int(round(a * 86400.0 / sc.dt)) for a in AGES], dtype=np.int64)
    hit = (rel[None, :] + n_k[:, None] - 1) <= sc.n_steps - 1          # (age, particle)
    reached = hit.sum(axis=1)
    assert reached.tolist() == REACHED[(three_d, direction)]
    assert reached.min() < n_part                                     # right-censoring is present
    for label, src in (("run", gen), ("oracle", orc)):
        cohort = np.asarray(gen["tables"]["_set"]["cohort"][0] if label == "run"
                            else orc["tables"]["_set"]["cohort"])
        n_coh = int(cohort.max()) + 1
        for item in ("at_age", "conn", "plain"):
            arrays = src["dense"][item]
            count, cd = _dense(src, item)
            outside, od = _dense(src, item, "outside")
            ended, ed = _dense(src, item, "ended")
            layered = "layer" in cd
            keep = ("snapshot_age", "layer") if layered else ("snapshot_age",)
            nc = (_dense(src, item, "no_cohort")[0] if "no_cohort" in arrays
                  else np.zeros(n_k.size, dtype=np.int64))
            if layered:
                nc = nc[:, None]
            total = (_per_age(count, cd, keep) + _per_age(outside, od, keep)
                     + _per_age(ended, ed, keep[:1])[(slice(None),) + (None,) * layered] + nc)
            want = reached[:, None] if layered else reached
            assert (total == want).all(), (label, item, total.tolist(), reached.tolist())
            if "cohort" not in cd:
                continue
            # the row-sum arrays of a cohort item carry the cohort dim
            assert od[:2] == ed[:2] == ("snapshot_age", "cohort"), (label, item, od, ed)
            # the row sum per cohort: the particles of the cohort that reached the age
            keep_c = ("snapshot_age", "cohort") + (("layer",) if layered else ())
            per_c = (_per_age(count, cd, keep_c) + _per_age(outside, od, keep_c)
                     + _per_age(ended, ed, keep_c[:2])[(slice(None),) * 2 + (None,) * layered])
            want_c = np.stack([(hit & (cohort == c)[None, :]).sum(axis=1)
                               for c in range(n_coh)], axis=1)
            assert per_c.shape[1] == n_coh, (label, item)
            if layered:
                want_c = want_c[:, :, None]
            assert (per_c == want_c).all(), (label, item, per_c.tolist(), want_c.tolist())
            assert (nc.ravel() == (hit & (cohort < 0)[None, :]).sum(axis=1)).all(), (label, item)

        def arr(item, name):
            return _dense(src, item, name)[0]
        at_end = arr("at_age", "ended")
        assert at_end[..., 0].sum() > 0 and at_end[..., 1].sum() > 0, label   # beached, outside
        assert arr("at_age", "outside").sum() > 0 and arr("at_age", "count").sum() > 0, label
        assert arr("conn", "ended")[..., 0].sum() == 0, label                 # alive_and_beached
        assert arr("conn", "ended")[..., 1].sum() > 0, label
        # the 3-D particle released below the cohort edges, at each of its five ages
        assert int(arr("at_age", "no_cohort").sum()) == (5 if three_d else 0), label


def _without_depth_ranges(section: dict) -> dict:
    """The section with the depth ranges of its lines removed (to find the
    crossings a range drops)."""
    import copy
    sec = copy.deepcopy(section)
    for ln in sec["items"][5]["lines"]["inline"]:
        ln.pop("depth_range", None)
    return sec


# ---------------------------------------------------------------------------
# The run equals the oracle
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", DIRS)
def test_oracle_2d(scenario_runs, direction):
    res = scenario_runs(False, direction)
    assert_store_equals_oracle(res["store"], res["oracle"])


@pytest.mark.parametrize("direction", DIRS)
def test_oracle_3d(scenario_runs, direction):
    res = scenario_runs(True, direction)
    assert_store_equals_oracle(res["store"], res["oracle"])


@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("three_d", DIMS)
def test_both_formulations_give_the_events_of_the_oracle_runs(scenario_runs, three_d, direction):
    """No step of these runs has an end on a line or passes a vertex within
    rounding of its line, so the ownership by the piece parameter gives the
    events of the rule, value for value; with ``test_oracle_2d`` and
    ``test_oracle_3d`` the stores equal both."""
    res = scenario_runs(three_d, direction)
    steps, sc = res["steps"], res["sc"]
    item = next(it for it in sc.section["items"] if it["type"] == "crossings")
    pieces = O._Pieces(item["lines"]["inline"], float(item.get("max_piece_km", 5.0)))
    n_events = 0
    for g in range(steps["lon0"].shape[0]):
        for p in range(steps["lon0"].shape[1]):
            if not steps["moved"][g, p]:
                continue
            p0 = tuple(float(steps[k + "0"][g, p]) for k in ("lon", "lat", "z"))
            p1 = tuple(float(steps[k + "1"][g, p]) for k in ("lon", "lat", "z"))
            new = O.step_crossings(pieces, p0, p1)
            assert new == O.step_crossings_by_piece_parameter(pieces, p0, p1), (g, p)
            n_events += len(new)
    assert n_events >= 14


# ---------------------------------------------------------------------------
# Particle weights against the oracle
# ---------------------------------------------------------------------------

#: The items that add the particle weights in the weighted runs (``h40``: 3-D only).
WEIGHTED_ITEMS = ("presence", "strips", "lost", "sections", "h40", "at_age", "conn")
#: The weight quantum of the weighted runs.
W_QUANTUM = 0.25
#: The particle whose weight lies half a quantum above an even number of quanta.
W_TIE = 1
#: The count arrays of an item and their weight twins.
TWINS = {"count": "weight", "outside": "outside_weight", "ended": "ended_weight",
         "no_cohort": "no_cohort_weight"}


def _weights(n: int) -> np.ndarray:
    """The weights of the weighted runs, ``k_p = (5 p) % 11 - 3`` quanta moved a
    quarter quantum towards zero: rounding to the nearest quantum gives
    ``k_p``, truncation ``k_p - sign(k_p)``; ``w_5 = 0``; signs of both kinds.
    Particle :data:`W_TIE` (``k = 2``) lies exactly half a quantum above
    ``k_p``: half to even gives ``k_p``, half up ``k_p + 1``."""
    k = ((5 * np.arange(n)) % 11 - 3).astype(np.float64)
    w = W_QUANTUM * k - 0.25 * W_QUANTUM * np.sign(k)
    w[W_TIE] = W_QUANTUM * k[W_TIE] + 0.5 * W_QUANTUM
    return w


def _weighted_section(section: dict, quantum: float) -> dict:
    """``section`` with ``statistics.weights`` and ``weighted`` on :data:`WEIGHTED_ITEMS`."""
    import copy
    sec = copy.deepcopy(section)
    sec["weights"] = {"quantum": quantum}
    for it in sec["items"]:
        if it["name"] in WEIGHTED_ITEMS:
            it["weighted"] = True
    return sec


_WCACHE: Dict[Tuple[bool, int, str], dict] = {}


@pytest.fixture(scope="module")
def weighted_runs(tmp_path_factory):
    """``(three_d, direction, kind) -> {"sc", "section", "weights", "store",
    "oracle"}``: the scenario run once per module with :data:`WEIGHTED_ITEMS`
    weighted; ``kind`` ``"weighted"``: :func:`_weights` at quantum
    :data:`W_QUANTUM`, ``"unit"``: every weight 1.0 at quantum 1.0.  The
    oracle reads the run's own records and the raw weights."""
    from kelp.writers import load_trajectories

    def get(three_d: bool, direction: int, kind: str = "weighted") -> dict:
        key = (three_d, direction, kind)
        if key not in _WCACHE:
            tmp = tmp_path_factory.mktemp(
                f"oracle_{kind}_{'3d' if three_d else '2d'}_{direction:+d}")
            sc = _build(tmp, three_d, direction)
            n = sc.init.n_particles
            if kind == "weighted":
                section, w = _weighted_section(sc.section, W_QUANTUM), _weights(n)
            else:
                section, w = _weighted_section(sc.section, 1.0), np.ones(n)
            paths = _run(sc, tmp, name=kind, section=section, particle_weights=w)
            view = _store_view(paths["store"])
            attrs = view["gen"]["root_attrs"]
            steps = O.steps_from_records(load_trajectories(str(paths["traj"])),
                                         t_g0=float.fromhex(attrs["t_g0_hex"]),
                                         dt=float(attrs["dt"]),
                                         direction=int(attrs["direction"]))
            orc = O.oracle(section, steps, clock_attrs=attrs, planned_steps=sc.n_steps,
                           particle_offset=0, three_d=three_d, reason=steps.get("reason1"),
                           particle_weights=w)
            _WCACHE[key] = {"sc": sc, "section": section, "weights": w, "store": view,
                            "oracle": orc}
        return _WCACHE[key]
    yield get
    _WCACHE.clear()


def _weighted_names(section: dict) -> List[str]:
    return [it["name"] for it in section["items"] if it.get("weighted")]


@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("three_d", DIMS)
def test_oracle_weighted(weighted_runs, three_d, direction):
    """Signed weights, a zero weight and a half-quantum tie: every count array
    and its weight twin equal the oracle's (which forms the integer weights
    from the raw ones itself)."""
    res = weighted_runs(three_d, direction)
    gen, orc, w = res["store"]["gen"], res["oracle"], res["weights"]
    q = np.rint(w / W_QUANTUM).astype(np.int64)
    assert q[5] == 0 and (q < 0).any() and q[W_TIE] == 2 and w[W_TIE] / W_QUANTUM == 2.5
    names = _weighted_names(res["section"])
    assert sorted(names) == sorted(n for n in WEIGHTED_ITEMS if three_d or n != "h40")
    for label, src in (("run", gen), ("oracle", orc)):
        for item in names:
            arrays = src["dense"][item]
            for count_name, twin in TWINS.items():
                assert (count_name in arrays) == (twin in arrays), (label, item, twin)
            # the weight twin is not identically zero and differs from its count array
            weight, count = _dense(src, item, "weight")[0], _dense(src, item)[0]
            assert np.any(weight != 0) and not np.array_equal(weight, count), (label, item)
        for item in src["dense"]:
            if item not in names:
                assert not any(t in src["dense"][item] for t in TWINS.values()), (label, item)
    assert_store_equals_oracle(res["store"], orc)


@pytest.mark.parametrize("three_d", DIMS)
def test_unit_weights_give_the_counts(weighted_runs, three_d):
    """Every weight 1.0 at quantum 1.0: every twin equals its count array bit
    for bit, for every item type (horizon crossings in 3-D)."""
    res = weighted_runs(three_d, 1, "unit")
    gen = res["store"]["gen"]
    types = set()
    for it in res["section"]["items"]:
        if not it.get("weighted"):
            continue
        arrays = gen["dense"][it["name"]]
        for count_name, twin in TWINS.items():
            if count_name not in arrays:
                continue
            assert tuple(arrays[twin][1]) == tuple(arrays[count_name][1]), (it["name"], twin)
            assert_bitwise(arrays[twin][0], arrays[count_name][0], f"{it['name']}.{twin}")
        assert int(arrays["count"][0].sum()) > 0, it["name"]
        types.add(it["type"])
    assert types == ({"counts", "failures", "crossings", "snapshots"}
                     | ({"horizon_crossings"} if three_d else set()))
    assert_store_equals_oracle(res["store"], res["oracle"])


@pytest.mark.parametrize("direction", DIRS)
def test_no_cohort_weight(weighted_runs, direction):
    """3-D: particle 13, released below the cohort depth edges, carries
    ``q = rint(6.75) = 7`` and reaches all five ages: ``no_cohort`` of
    ``at_age`` is 1 and ``no_cohort_weight`` 7 at each age."""
    res = weighted_runs(True, direction)
    assert int(np.rint(res["weights"][13] / W_QUANTUM)) == 7
    for label, src in (("run", res["store"]["gen"]), ("oracle", res["oracle"])):
        assert _dense(src, "at_age", "no_cohort")[0].tolist() == [1] * len(AGES), label
        assert _dense(src, "at_age", "no_cohort_weight")[0].tolist() == [7] * len(AGES), label


# ---------------------------------------------------------------------------
# The store does not depend on the output cadence or the thread count
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("three_d", DIMS)
def test_same_store_at_output_freq_24(scenario_runs, three_d, direction):
    from tests.test_statistics_merge import assert_stores_equal
    res = scenario_runs(three_d, direction)
    other = _run(res["sc"], res["tmp"], name="freq24", output_freq=24)
    assert_stores_equal(str(other["store"]), str(res["paths"]["store"]))


@pytest.mark.parametrize("three_d", DIMS)
def test_threads_1_and_8_identical_stores(tmp_path, three_d):
    import numba
    from tests.test_statistics_merge import assert_stores_equal
    many = min(8, numba.config.NUMBA_NUM_THREADS)
    if many < 2:
        pytest.skip("one thread only on this machine")
    sc = _build(tmp_path, three_d, 1)
    before = numba.get_num_threads()
    stores = []
    try:
        for threads in (1, many):
            numba.set_num_threads(threads)
            stores.append(_run(sc, tmp_path, name=f"threads{threads}")["store"])
    finally:
        numba.set_num_threads(before)
    assert_stores_equal(str(stores[1]), str(stores[0]))
    counts, _dims = _dense(_store_view(stores[0])["gen"], "presence")
    assert int(counts.sum()) > 0


# ---------------------------------------------------------------------------
# The trajectories do not change with the full set
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", DIRS)
@pytest.mark.parametrize("three_d", DIMS)
def test_trajectories_untouched_full_set(scenario_runs, three_d, direction):
    import json
    from tests import _gen_statistics_dormant_baseline as gen
    res = scenario_runs(three_d, direction)
    plain = _run(res["sc"], res["tmp"], name="plain", statistics=False)["traj"]
    a, b = gen.read_file(str(res["paths"]["traj"])), gen.read_file(str(plain))
    canon = lambda obj: json.dumps(obj, sort_keys=True)          # noqa: E731
    assert sorted(a["vars"]) == sorted(b["vars"])
    assert canon(a["attrs"]) == canon(b["attrs"])
    assert canon(a["var_attrs"]) == canon(b["var_attrs"])
    for name in b["vars"]:
        assert a["vars"][name]["dims"] == b["vars"][name]["dims"], name
        assert_bitwise(a["vars"][name]["data"], b["vars"][name]["data"], name)


# ---------------------------------------------------------------------------
# A rotated frame gives the statistics of the unrotated run
# ---------------------------------------------------------------------------

#: The rotated-frame experiment: one particle from (0 E, 5 N) in a 1 m/s
#: eastward flow, RK2, dt = 3600 s, three steps; its step ends lie at
#: 0.0325, 0.0650 and 0.0976 E.  Every cell edge and the line lie at least
#: 1e-2 degrees from them.
ROT_DX = 3600.0 / (math.cos(math.radians(5.0)) * M_PER_DEG)
ROT_SECTION = {
    "grids": {"g": {"lonlat": {"lon": [-0.5 * ROT_DX, 3.5 * ROT_DX, ROT_DX],
                               "lat": [4.95, 5.05, 0.1]}}},
    "windows": {"h": {"every_days": 0.0625}},           # 1.5 h: one step end in each
    "items": [
        {"name": "cells", "type": "counts", "grid": "g", "by": ["cell", "window"],
         "window": "h"},
        {"name": "fail", "type": "failures", "grid": "g", "by": ["cell"]},
        {"name": "sec", "type": "crossings", "by": ["line", "direction", "window"],
         "window": "h", "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "m", "coords": [[0.05, 4.9], [0.05, 5.1]]}]}},
        # ages of one and three steps: the step ends in cell 1 and cell 3
        {"name": "snap", "type": "snapshots", "grid": "g", "by": ["cell"],
         "ages_days": [1.0 / 24.0, 3.0 / 24.0]},
    ],
}


def _rotated_run(tmp: Path, rotation) -> dict:
    from kelp.core.config import MeshConfig, ModeConfig
    from kelp.readers import get_reader
    from kelp.tracking import _maybe_rotate_seeds
    from tests.test_rotated_frame import _midlat_fesom2_files
    mp, dp, _lon, _lat = _midlat_fesom2_files(tmp, tag="head", lat_centre=5.0,
                                               lon_centre=0.0, n_time=8)
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation=rotation))
    ds = reader.open_dataset(str(dp))
    case = synth.Case(mesh=mesh, ds=ds, reader=reader,
                      mode=ModeConfig(Fdrift2D=True, Fdrift3D=False),
                      file_times=np.arange(8, dtype=np.float64) * 3600.0, file_dt=3600.0)
    init = _maybe_rotate_seeds(make_state(np.array([0.0]), np.array([5.0])), mesh)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", temporal_interp=True, output_freq=1)
    store = tmp / "rot_stats.zarr"
    stats = synth.stats_for(ROT_SECTION, case, tmp, n_particles=1, planned_steps=3,
                            numerics=numerics, output_path=str(store))
    rec = synth.run(case, init, numerics, n_steps=3, stats=stats)["record"].to_arrays()
    ds.close()
    return {"view": _store_view(store), "lon": rec["lon"][:, 0]}


def test_rotated_frame_matches_the_unrotated_run(tmp_path):
    (tmp_path / "none").mkdir()
    (tmp_path / "rot").mkdir()
    plain = _rotated_run(tmp_path / "none", None)
    rot = _rotated_run(tmp_path / "rot", "fesom2")
    # the design: every step end at least 1e-2 degrees from every edge and the line
    edges = list(-0.5 * ROT_DX + ROT_DX * np.arange(5)) + [0.05]
    for lon in plain["lon"]:
        assert min(abs(lon - e) for e in edges) >= 1e-2, lon
    ga, gb = rot["view"]["gen"], plain["view"]["gen"]
    assert sorted(ga["dense"]) == sorted(gb["dense"])
    for item in gb["dense"]:
        for name, (want, dims) in gb["dense"][item].items():
            got, got_dims = ga["dense"][item][name]
            assert tuple(got_dims) == tuple(dims)
            np.testing.assert_array_equal(got, want, f"{item}.{name}")
        for name, (want, _d) in gb["coords"][item].items():
            _same_values(ga["coords"][item][name][0], want, f"{item}.{name}")
    assert int(_dense(gb, "cells")[0].sum()) == 3
    assert int(_dense(gb, "sec")[0].sum()) == 1
    snap, snap_dims = _dense(gb, "snap")
    assert snap_dims == ("cell", "snapshot_age")
    assert [int(c) for c in np.flatnonzero(snap[:, 0])] == [1]
    assert [int(c) for c in np.flatnonzero(snap[:, 1])] == [3]
    for item in gb["tables"]:
        for name, (want, _d) in gb["tables"][item].items():
            got = ga["tables"][item][name][0]
            if np.asarray(want).dtype.kind == "f":
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-3, err_msg=name)
            else:
                np.testing.assert_array_equal(got, want, name)
    ra, rb = rot["view"]["rows"]["sec"], plain["view"]["rows"]["sec"]
    assert list(ra) == list(rb) and rb["g"].size == 1
    for name in rb:
        tol = {"frac": 1e-3, "lon": 1e-4, "lat": 1e-4}.get(name)
        if tol is None:
            np.testing.assert_array_equal(ra[name], rb[name], name)
        else:
            np.testing.assert_allclose(ra[name], rb[name], rtol=0, atol=tol, err_msg=name)
