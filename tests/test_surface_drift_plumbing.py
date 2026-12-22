"""Windage and Stokes drift in configured runs: failures, the missing-sample counter,
seeds, cadence, attributes, ``kelp info``, other modules and the scope.

Every case is a run configured by YAML over a synthetic FESOM2 mesh (and once a
FESOM-C one) with ``cf_latlon`` wind and wave streams, all written to ``tmp_path``
by ``tests/_surface_drift_synth``.  Expected numbers come from the test's own
float64 arithmetic or from the configuration (counts from the seeds and the
masked records), never from the code under test.  Each test names the mutant
that turns it red.
"""
from __future__ import annotations

import copy
import io
import math
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.core.particles import FailureReason, ParticleStatus
from tests import _surface_drift_synth as sd

H = sd.H
M = sd.M
REPO = Path(__file__).resolve().parents[1]
ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
BEACHED, SURFACED = int(ParticleStatus.BEACHED), int(ParticleStatus.SURFACED)
SETTLED = int(ParticleStatus.SETTLED)
FAILED = int(FailureReason.INTERPOLATION_FAILED)
NO_REASON = int(FailureReason.NONE)
LEVELS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
ALPHA = 0.03
TOL_DEG = 1e-9
#: the coastal on_failure remap: every point of the mesh lies in the coastal zone
ON_FAILURE = {"enabled": True, "criteria": ["on_failure"], "zone_depth": 5000.0,
              "resuspension": "never"}


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp_generated"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _windage(**kw):
    return {"windage": {"stream": "atmos", "wind_factor": ALPHA, **kw}}


def _grid(lon=(-2.0, 3.0), lat=(-2.0, 2.0), step=0.5):
    return dict(lon=np.arange(lon[0], lon[1] + step / 2, step),
                lat=np.arange(lat[0], lat[1] + step / 2, step))


def _equator(data, *, three_d=False, n_rec=8, layout="node", name="mesh", flow="uv.nc"):
    """A FESOM2 patch over [-1, 2] x [-1, 1] (0.25-degree nodes) with a zero ocean on
    ``n_rec`` hourly records (3-D: the interfaces :data:`LEVELS`, ``w = 0``)."""
    mesh = sd.fesom2_mesh(data, lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25,
                          z_levels=LEVELS if three_d else None, name=name)
    times = sd.hourly(n_rec)
    f = sd.fesom2_flow(Path(data) / flow, mesh, times, 0.0, 0.0, 0.0 if three_d else None,
                       layout=layout)
    return mesh, f, times


def _edit(cfg, fn):
    doc = yaml.safe_load(Path(cfg).read_text())
    fn(doc)
    Path(cfg).write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def _quiet(fn, *args):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args)


def _tracking(cfg):
    """``run_tracking(load_config(cfg))``; returns the warning texts."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        run_tracking(load_config(str(cfg)))
    return [str(w.message) for w in got]


def _outputs(folder):
    return sorted(p.name for p in Path(folder).iterdir()
                  if p.name not in ("config.yaml", "seeds.dat", "kelp_generated"))


def _refused_by_run(cfg):
    """The text of the refusal of ``run_tracking``; no output written beside the YAML."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with pytest.raises(ValueError) as exc:
        _quiet(lambda: run_tracking(load_config(str(cfg))))
    assert _outputs(Path(cfg).parent) == [], _outputs(Path(cfg).parent)
    return str(exc.value)


def _info(cfg):
    """``kelp info <cfg>``: ``(exit status, stdout, stderr)``."""
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg)])
    return rc, out.getvalue(), err.getvalue()


def _load(cfg):
    from kelp.core.config import load_config
    return _quiet(load_config, str(cfg))


def _first(records, release):
    """Each particle's position before every step: the release, then the records."""
    return np.concatenate([release[:, None], records], axis=1)


# ---------------------------------------------------------------------------
# 1. a missing wind fails the stage; a missing Stokes sample under on_missing: fail
# ---------------------------------------------------------------------------

#: the wind grid point that is NaN: its four cells cover lon (0, 1), lat (-0.5, 0.5)
NAN_POINT = (0.5, 0.0)
NAN_BOX = (0.45, 0.55, -0.05, 0.05)
X0_ENTER = -0.031


def _first_failing_step(x0, lat, n):
    """The first RK4 step whose last stage reaches lon > 0 (the NaN wind's cells) for a
    particle at ``(x0, lat)`` moving east at ``alpha·10`` m/s (``v = 0``: every stage on
    one latitude)."""
    dx = 600.0 * ALPHA * 10.0 / (M * math.cos(math.radians(lat)))
    x = x0
    for k in range(n):
        if x + dx > 0.0:
            return k
        x = x + dx
    raise AssertionError("the particle never reaches the NaN cells")


def _wind_nan(data, times):
    return sd.wind_file(Path(data) / "wind.nc", times, 10.0, 0.0, **_grid(), nan_box=NAN_BOX)


def test_missing_wind_fails_and_remaps(tmp_path):
    """A 10 m/s east wind with one NaN grid point at (0.5 E, 0 N), zero ocean,
    ``alpha = 0.03``, RK4 steps of 600 s, ``mode.track_failure_reason: true``:

    - 2-D: a particle from (-0.031 E, 0.1 N) drifts east into the cells of the NaN point;
      the step whose last stage enters them (computed here from ``0.3 m/s``) ends
      ``OUTSIDE`` with ``INTERPOLATION_FAILED`` at its start position (bit for bit),
      every earlier record ``ALIVE``;
    - the same with ``beaching.criteria: [on_failure]``, ``resuspension: never`` in the
      coastal zone: ``BEACHED`` with reason 0 at the same step and position;
    - 3-D under the 0.1-m taper: a particle at 0.5 m in the NaN cells feels no wind and
      stays ``ALIVE`` where it is (within 1e-12 degrees); one at 0.05 m there fails in step 0;
    - ``stokes`` with ``on_missing: fail`` and ``ust0`` masked at the grid points of a box:
      a particle in the masked cells fails in step 0 at its release position, one outside
      moves.

    Mutants: ``fail`` ignoring the wind flags -> red (the 2-D particle crosses); a failure
    whenever the wind is missing, without the ``alpha·w(d) > 0`` rule -> red (the 0.5-m
    particle fails); ``on_missing: fail`` not flagging -> red (the Stokes particle moves)."""
    data = tmp_path / "data"
    mesh, flow, times = _equator(data)
    wind = _wind_nan(data, times)
    n = 24
    k = _first_failing_step(X0_ENTER, 0.1, n)
    assert 10 < k < n - 2
    for label, numerics, status, reason in (("outside", None, OUTSIDE, FAILED),
                                            ("beached", {"beaching": ON_FAILURE}, BEACHED,
                                             NO_REASON)):
        cfg = sd.config(tmp_path / label, mesh, flow, modules=_windage(),
                        streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, n_steps=n,
                        seeds=[(X0_ENTER, 0.1)], numerics=numerics,
                        track_failure_reason=True)
        t = sd.traj(sd.run(cfg)["traj"])
        lon = _first(t["lon"], t["release_lon"])
        assert (t["status"][0, :k] == ALIVE).all(), label
        assert (int(t["status"][0, k]), int(t["failure_reason"][0, k])) == (status, reason), (
            label, t["status"][0, :k + 2])
        assert lon[0, k] < 0.0 < lon[0, k] + (lon[0, k] - lon[0, k - 1]), label
        assert t["lon"][0, k] == lon[0, k], (label, t["lon"][0, k] - lon[0, k])

    mesh3, flow3, _ = _equator(data, three_d=True, name="mesh3", flow="uvw.nc")
    cfg = sd.config(tmp_path / "three_d", mesh3, flow3, three_d=True, modules=_windage(),
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, n_steps=4,
                    seeds=[(0.7, 0.1, 0.5), (0.7, 0.1, 0.05)], track_failure_reason=True)
    t = sd.traj(sd.run(cfg)["traj"])
    assert (t["status"][0] == ALIVE).all() and (t["failure_reason"][0] == NO_REASON).all()
    # at rest (the zero ocean's own rounding, 1e-14 degrees, aside)
    assert np.abs(t["lon"][0] - 0.7).max() < 1e-12 and (t["z"][0] == 0.5).all()
    assert (int(t["status"][1, 0]), int(t["failure_reason"][1, 0])) == (OUTSIDE, FAILED)

    waves = sd.wave_file(data / "waves.nc", times, 0.1, 0.0, lon=_grid()["lon"],
                         lat=_grid()["lat"], masks={"ust0": NAN_BOX})
    cfg = sd.config(tmp_path / "stokes", mesh, flow,
                    modules={"stokes": {"stream": "waves", "on_missing": "fail"}},
                    streams={"waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})},
                    n_steps=4, seeds=[(0.7, 0.1), (-0.7, 0.1)], track_failure_reason=True)
    t = sd.traj(sd.run(cfg)["traj"])
    assert (int(t["status"][0, 0]), int(t["failure_reason"][0, 0])) == (OUTSIDE, FAILED)
    assert t["lon"][0, 0] == 0.7
    assert (t["status"][1] == ALIVE).all() and t["lon"][1, -1] > -0.7


# ---------------------------------------------------------------------------
# 3. the counter reads the joint validity of the vector
# ---------------------------------------------------------------------------

def test_counter_joint_validity_through_stage2(tmp_path):
    """Four particles in four cells of a 1-degree wave grid whose corners hold
    ``(ust, vst)`` = ``(1, 1)``, ``(NaN, 1)``, ``(1, NaN)``, ``(NaN, NaN)``,
    ``on_missing: zero``, one RK4 step of 1 h: the counts are 0, 1, 1, 1 (a missing
    component makes the whole vector missing), stored as ``int32``; only the first
    particle moves (3600 m east and north).  Mutant: the validity of the east component
    alone (``isfinite(ust)``) -> red (the third particle counts 0)."""
    data = tmp_path / "data"
    mesh = sd.fesom2_mesh(data, lon0=-0.5, lat0=-1.0, nx=37, ny=9, step=0.25)
    times = sd.hourly(3)
    flow = sd.fesom2_flow(data / "uv.nc", mesh, times, 0.0, 0.0)
    glon, glat = np.arange(0.0, 8.01, 1.0), np.array([-1.0, 1.0])
    nan_u = lambda t, lo, la: (lo == 2.0) | (lo == 3.0) | (lo == 6.0) | (lo == 7.0)
    nan_v = lambda t, lo, la: (lo == 4.0) | (lo == 5.0) | (lo == 6.0) | (lo == 7.0)
    waves = sd.wave_file(data / "waves.nc", times, 1.0, 1.0, lon=glon, lat=glat,
                         masks={"ust0": nan_u, "vst0": nan_v})
    cfg = sd.config(tmp_path / "run", mesh, flow, modules={"stokes": {"stream": "waves"}},
                    streams={"waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})},
                    dt=H, n_steps=1, seeds=[(0.5 + 2.0 * p, 0.0) for p in range(4)])
    t = sd.traj(sd.run(cfg)["traj"])
    assert t["stokes_missing_steps"].dtype == np.int32
    assert t["stokes_missing_steps"].tolist() == [0, 1, 1, 1]
    assert (t["status"] == ALIVE).all()
    de, dn = sd.local_m(0.5, 0.0, t["lon"][0, -1], t["lat"][0, -1])
    assert abs(de - 3600.0) < 0.01 and abs(dn - 3600.0) < 0.01, (de, dn)
    assert (t["lon"][1:, -1] == t["release_lon"][1:]).all()


# ---------------------------------------------------------------------------
# 7. the forcing cadence
# ---------------------------------------------------------------------------

def _cadence_case(tmp_path):
    data = tmp_path / "data"
    mesh = sd.fesom2_mesh(data, lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25)
    times = np.arange(3, dtype=np.float64) * 12.0 * H
    flow = sd.fesom2_flow(data / "uv.nc", mesh, times, 0.0, 0.0)
    wind = sd.wind_file(data / "wind.nc", times, 5.0, 0.0, **_grid())
    return mesh, flow, {"atmos": sd.stream(wind, sd.WIND_ROLES)}


def test_forcing_cadence_limit(tmp_path):
    """A wind with records every 12 h: refused before any output under the default limit
    of 6 h (the stream ``atmos``, the role ``u10``, the 12-h interval and the limit
    21600 s named); accepted with ``max_forcing_interval_h: 12`` and recorded as
    ``windage_max_forcing_interval_s = 43200.0``.  Mutant: the limit not mapped (the
    default 6 h always) -> red (the 12-h run refused)."""
    mesh, flow, streams = _cadence_case(tmp_path)
    cfg = sd.config(tmp_path / "default", mesh, flow, modules=_windage(), streams=streams,
                    n_steps=2, seeds=[(0.0, 0.0)])
    msg = _refused_by_run(cfg)
    assert msg.startswith("data.aux_streams.atmos: role u10: the interval between records 0 "
                          "and 1"), msg
    assert "is 12 h (43200 s), longer than the limit of 21600 s of modules.windage" in msg, msg
    cfg = sd.config(tmp_path / "twelve", mesh, flow,
                    modules=_windage(max_forcing_interval_h=12), streams=streams, n_steps=2,
                    seeds=[(0.0, 0.0)])
    attrs = sd.attrs(sd.run(cfg)["traj"])
    assert attrs["windage_max_forcing_interval_s"] == 43200.0
    assert isinstance(attrs["windage_max_forcing_interval_s"], (float, np.floating))


def test_forcing_cadence_refusal_names_the_key(tmp_path):
    """The cadence refusal of a 12-hourly wind under the default limit names the module's
    key ``max_forcing_interval_h`` (and the module), so the user knows what to set."""
    mesh, flow, streams = _cadence_case(tmp_path)
    cfg = sd.config(tmp_path / "default", mesh, flow, modules=_windage(), streams=streams,
                    n_steps=2, seeds=[(0.0, 0.0)])
    msg = _refused_by_run(cfg)
    assert "or raise modules.windage.max_forcing_interval_h" in msg, msg


# ---------------------------------------------------------------------------
# 2. the missing-sample counter
# ---------------------------------------------------------------------------

#: the counter case: a 41 x 21 FESOM2 patch over [0, 4] x [0, 2] (0.1-degree nodes),
#: 49 hourly wave records, 48 steps of 1 h
COUNTER_STEPS = 48
#: patch A: wave grid points masked in records 1 .. 48 (valid in record 0)
PATCH_A = (0.95, 2.05, 0.45, 1.55)
#: patch B: wave grid points masked in every record, around the south-east mesh corner
PATCH_B = (3.45, 4.55, -0.55, 0.55)
#: the shallow nodes (0.1 m deep; every other node 100 m)
SHALLOW = (1.45, 1.75, 1.35, 1.65)
#: the south-east corner node (one adjacent element) and the particle beside it, outside
#: the mesh
CORNER = (4.0, 0.0)
CORNER_SEED = (4.003, -0.003)
#: (count forward, count backward) of each group, from the masked records
COUNTER_COUNTS = {"mobile": (47, 48), "outside": (0, 0), "shallow": (0, 1), "corner": (1, 1)}


def _counter_seeds():
    """Ten mobile patch-A particles (deep nodes), ten outside both patches' cells, three
    over the shallow nodes of patch A, one beside the south-east corner node (patch B)."""
    rng = np.random.default_rng(7)
    mobile = list(zip(rng.uniform(1.05, 1.35, 10), rng.uniform(0.6, 1.0, 10)))
    outside = list(zip(rng.uniform(0.1, 0.4, 10), rng.uniform(0.2, 1.8, 10)))
    shallow = [(1.6, 1.5), (1.58, 1.52), (1.62, 1.48)]
    rows = mobile + outside + shallow + [CORNER_SEED]
    groups = ["mobile"] * 10 + ["outside"] * 10 + ["shallow"] * 3 + ["corner"]
    return [tuple(float(x) for x in r) for r in rows], groups


def _counter_files(data):
    from tests._fesom2_synth import grid_geometry, write_meshdiag
    d = Path(data) / "mesh"
    d.mkdir(parents=True, exist_ok=True)
    lon, lat, tri = grid_geometry(41, 21, 0.0, 0.0, 0.1)
    x0, x1, y0, y1 = SHALLOW
    shallow = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
    bottom = np.where(shallow, -0.1, -100.0)
    mesh = write_meshdiag(d / "fesom.mesh.diag.nc", "ugrid", geometry=(lon, lat, tri),
                          zbar=np.array([0.0, -10.0, -100.0]), zbar_n_bottom=bottom)
    times = sd.hourly(COUNTER_STEPS + 1)
    flow = sd.fesom2_flow(Path(data) / "uv.nc", mesh, times, 0.0, 0.0, layout="elem")

    def in_a(t, lo, la):
        x0, x1, y0, y1 = PATCH_A
        return (t > 0.0) & (lo >= x0) & (lo <= x1) & (la >= y0) & (la <= y1)

    waves = sd.wave_file(Path(data) / "waves.nc", times, 0.0, 0.0, lon=np.arange(-0.5, 4.51, 0.5),
                         lat=np.arange(-0.5, 2.51, 0.5),
                         masks={"ust0": lambda t, lo, la: in_a(t, lo, la) | _box(PATCH_B, lo, la),
                                "vst0": lambda t, lo, la: in_a(t, lo, la) | _box(PATCH_B, lo, la)})
    return mesh, flow, {"waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})}


def _box(box, lo, la):
    x0, x1, y0, y1 = box
    return (lo >= x0) & (lo <= x1) & (la >= y0) & (la <= y1)


def _counter_config(tmp, mesh, flow, streams, direction, *, stokes=None, statistics=None,
               output="out.nc", seeds=None):
    stokes = {"stream": "waves", **(stokes or {})}
    cfg = sd.config(tmp, mesh, flow, modules={"stokes": stokes}, streams=streams, dt=H,
                    n_steps=COUNTER_STEPS, seeds=seeds if seeds is not None else _counter_seeds()[0],
                    start=0 if direction > 0 else COUNTER_STEPS, time_dir=float(direction),
                    uv_interp="leastsq", output=output, track_failure_reason=True,
                    numerics={"beaching": {"enabled": True, "criteria": ["depth"],
                                           "resuspension": "never"}})
    if statistics is not None:
        _edit(cfg, lambda d: d.update(statistics=statistics))
    return cfg


def _corner_stencil_fails(mesh_path):
    """The least-squares interpolation at :data:`CORNER_SEED` (outside the mesh) from the
    corner node's one element: no value (``ok`` false) with every element velocity finite (zero)."""
    from types import SimpleNamespace
    from kelp.numerics.interpolate import _interp_leastsq_core
    from kelp.readers import get_reader
    mesh = _quiet(get_reader("fesom2").load_mesh, SimpleNamespace(meshpath=str(mesh_path)))
    node = int(np.flatnonzero((np.asarray(mesh.nodes_lon) == CORNER[0])
                              & (np.asarray(mesh.nodes_lat) == CORNER[1]))[0])
    assert int(mesh.node_to_elems_count[node]) == 1
    zero = np.zeros(np.asarray(mesh.elem_center_lon).size)
    u, v, ok = _interp_leastsq_core(CORNER_SEED[0], CORNER_SEED[1], node, 1.0,
                                    mesh.node_to_elems_count, mesh.node_to_elems,
                                    mesh.elem_center_lon, mesh.elem_center_lat, zero, zero,
                                    mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat)
    return bool(ok), (u, v)


@pytest.mark.parametrize("direction", [1, -1])
def test_missing_sample_counter(tmp_path, direction):
    """``on_missing: zero``, element velocities with ``numerics.uv_interp: leastsq``, a
    finite zero ocean, a zero Stokes vector where valid, 49 hourly wave records, 48 steps
    of 1 h (every step starts on a record), ``beaching.criteria: [depth]`` with
    ``resuspension: never``; patch A valid in the first record only, patch B never valid.
    The counts, forward (starts t0 .. t47) and backward (starts t48 .. t1):

    - ten mobile patch-A particles: 47 / 48;
    - ten outside both patches: 0 / 0;
    - three patch-A particles over 0.1-m nodes, stranded by the depth criterion at the end
      of step 0 and ``BEACHED`` from then on: 0 / 1;
    - one patch-B particle outside the mesh beside the south-east corner node, whose
      one-element stencil supports no plane and which lies in no element, so that the
      least-squares interpolation has no value with every velocity finite (checked
      first): ``OUTSIDE`` with ``INTERPOLATION_FAILED`` after step 0, 1 / 1 (the step-start
      sample counted before the step fails).

    Mutants: the counter in the term pass from the stage-1 sample -> red (the corner
    particle counts 0); the counter on ``BEACHED`` particles -> red (47 / 48 for the
    stranded)."""
    data = tmp_path / "data"
    mesh, flow, streams = _counter_files(data)
    ok, uv = _corner_stencil_fails(mesh)
    assert not ok and np.isfinite(uv).all()
    seeds, groups = _counter_seeds()
    out = sd.run(_counter_config(tmp_path / "run", mesh, flow, streams, direction))
    t = sd.traj(out["traj"])
    col = 0 if direction > 0 else 1
    want = np.array([COUNTER_COUNTS[g][col] for g in groups], dtype=np.int32)
    assert t["stokes_missing_steps"].dtype == np.int32
    np.testing.assert_array_equal(t["stokes_missing_steps"], want)
    g = np.array(groups)
    st, rs = t["status"], t["failure_reason"]
    assert (st[(g == "mobile") | (g == "outside")] == ALIVE).all()
    assert (st[g == "shallow"] == BEACHED).all()
    assert (int(st[-1, 0]), int(rs[-1, 0])) == (OUTSIDE, FAILED)


# ---------------------------------------------------------------------------
# 4. the counter through cuts, shards and thinned output
# ---------------------------------------------------------------------------

SKIP_ATTRS = ("kelp_run_record", "sharded_from")
STATS_GRID = {"g": {"lonlat": {"lon": [0, 4, 0.5], "lat": [0, 2, 0.5]}}}


def _counts_section(trajectories):
    return {"trajectories": trajectories, "grids": STATS_GRID,
            "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}


def _restart_counts(path):
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        var = ds.variables["restart_extra_stokes_missing_steps"]
        var.set_auto_maskandscale(False)
        return np.array(var[...])


def _utils():
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    return split_seeds, concat_trajectories


def test_counter_resume_shards_thinning(tmp_path):
    """The forward counter case (``test_missing_sample_counter``):

    - cut by ``kelp run --resume --stop-every 20`` (legs of 20, 20 and 8 steps) and
      resumed: the trajectory store equals the uncut run bit for bit (``stokes_missing_steps``
      included, the run record aside), and so do the restarts' counts;
    - split into two shards (``utils/split_seeds.py``), each run alone, merged by
      ``utils/concat_trajectories.py``: equal to the unsharded Zarr store bit for bit (the
      run record and the merge note aside);
    - ``statistics.trajectories: {every_nth: 2}``: the file holds rows 0, 2, 4, ... with
      their counts;
    - ``statistics.trajectories: none``: no trajectory file; the standalone restart holds
      ``restart_extra_stokes_missing_steps`` for every particle slot, the counts of the
      uncut run;
    - ``on_missing: fail``: no ``stokes_missing_steps`` variable.

    Mutant: the property left out of the restart (``restart=False``) -> red (the resumed
    count restarts at 0)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    data = tmp_path / "data"
    mesh, flow, streams = _counter_files(data)
    seeds, groups = _counter_seeds()
    want = np.array([COUNTER_COUNTS[g][0] for g in groups], dtype=np.int32)

    whole = sd.run(_counter_config(tmp_path / "whole", mesh, flow, streams, 1))
    np.testing.assert_array_equal(sd.traj(whole["traj"])["stokes_missing_steps"], want)
    np.testing.assert_array_equal(_restart_counts(whole["restart"]), want)

    cfg = _counter_config(tmp_path / "legs", mesh, flow, streams, 1)
    rcs = []
    for _ in range(5):
        rcs.append(_quiet(main, ["run", str(cfg), "--resume", "--stop-every", "20"]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, EXIT_BUDGET, 0], rcs
    legs = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(legs[0], whole["traj"], skip_attrs=("kelp_run_record",),
                             label="legs")
    np.testing.assert_array_equal(_restart_counts(legs[2]), want)

    split_seeds, concat_trajectories = _utils()
    zwhole = sd.run(_counter_config(tmp_path / "zwhole", mesh, flow, streams, 1,
                               output="out.zarr"))
    shards = tmp_path / "shards"
    shards.mkdir()
    _quiet(split_seeds.main, [str(tmp_path / "zwhole" / "seeds.dat"), "--shards", "2",
                              "--outdir", str(shards)])
    files = sorted(shards.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    parts = []
    for k, sfile in enumerate(files):
        out = sd.run(_counter_config(tmp_path / f"shard_{k}", mesh, flow, streams, 1,
                                output="out.zarr", seeds=sfile))
        parts.append(out["traj"])
    merged = tmp_path / "merged.zarr"
    _quiet(concat_trajectories.main, [str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, zwhole["traj"], skip_attrs=SKIP_ATTRS, label="shards")

    thin = sd.run(_counter_config(tmp_path / "thin", mesh, flow, streams, 1,
                             statistics=_counts_section({"every_nth": 2})))
    tt = sd.traj(thin["traj"])
    np.testing.assert_array_equal(tt["trajectory"], np.arange(0, len(seeds), 2))
    np.testing.assert_array_equal(tt["stokes_missing_steps"], want[::2])

    none = sd.run(_counter_config(tmp_path / "none", mesh, flow, streams, 1,
                             statistics=_counts_section("none")))
    assert none["traj"] is None and none["restart"] is not None
    assert not list((tmp_path / "none").glob("out.nc"))
    np.testing.assert_array_equal(_restart_counts(none["restart"]), want)

    fail = sd.run(_counter_config(tmp_path / "fail", mesh, flow, streams, 1,
                             stokes={"on_missing": "fail"}))
    assert "stokes_missing_steps" not in sd.traj(fail["traj"])


# ---------------------------------------------------------------------------
# 5., 6. the wind factor from a seed column
# ---------------------------------------------------------------------------

WIND = (8.0, -6.0)
SEEDED = {"windage": {"stream": "atmos", "wind_factor": {"source": "seed_column", "column": 7}}}


def _seed_rows(alphas, points):
    return [(lo, la, 0.0, 0.0, 1.0, 0.0, a) for (lo, la), a in zip(points, alphas)]


def _uniform_wind(data):
    mesh, flow, times = _equator(data)
    wind = sd.wind_file(Path(data) / "wind.nc", times, WIND[0], WIND[1], **_grid())
    return mesh, flow, {"atmos": sd.stream(wind, sd.WIND_ROLES)}


def _check_ends(t, rows, durations):
    for p, ((lo, la, *_rest, a), T) in enumerate(zip(rows, durations)):
        want = sd.rk4_exact(lo, la, a * WIND[0], a * WIND[1], T)
        got = (float(t["lon"][p, -1]), float(t["lat"][p, -1]))
        assert abs(got[0] - want[0]) <= TOL_DEG and abs(got[1] - want[1]) <= TOL_DEG, (
            p, a, (got[0] - want[0]) * M, (got[1] - want[1]) * M)


def test_wind_factor_seed_column_runs(tmp_path):
    """A 2-D run, uniform wind (8, -6) m/s, zero ocean, eight particles whose seed column 7
    holds 0.01 and 0.03 in alternating rows, 12 RK4 steps of 600 s: each particle ends
    within 1e-9 degrees of the exact end of its own ``alpha`` x the wind over 7200 s;
    ``wind_factor`` is not in the trajectory store.  Split into two shards
    (``utils/split_seeds.py``), run alone and merged (``utils/concat_trajectories.py``):
    equal to the unsharded Zarr store bit for bit (the run record and the merge note
    aside).  Mutants: the init pass reading another column, or every particle the first
    row's factor -> red; ``wind_factor`` written -> red."""
    from tests import _resume_helpers as rh
    mesh, flow, streams = _uniform_wind(tmp_path / "data")
    points = [(-0.5 + 0.2 * k, -0.3 + 0.1 * k) for k in range(8)]
    rows = _seed_rows([0.01, 0.03] * 4, points)
    cfg = sd.config(tmp_path / "whole", mesh, flow, modules=SEEDED, streams=streams,
                    n_steps=12, seeds=rows, output="out.zarr")
    whole = sd.run(cfg)
    t = sd.traj(whole["traj"])
    assert "wind_factor" not in t
    _check_ends(t, rows, [7200.0] * len(rows))

    split_seeds, concat_trajectories = _utils()
    shards = tmp_path / "shards"
    shards.mkdir()
    _quiet(split_seeds.main, [str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                              "--outdir", str(shards)])
    parts = []
    for k, sfile in enumerate(sorted(shards.glob("seeds_shard*.dat"))):
        parts.append(sd.run(sd.config(tmp_path / f"shard_{k}", mesh, flow, modules=SEEDED,
                                      streams=streams, n_steps=12, seeds=sfile,
                                      output="out.zarr"))["traj"])
    assert len(parts) == 2
    merged = tmp_path / "merged.zarr"
    _quiet(concat_trajectories.main, [str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=SKIP_ATTRS, label="shards")


def _pulsed(cfg):
    return _edit(cfg, lambda d: d["time"].update(n_pulses=3, pulse_interval=3600.0))


def test_wind_factor_seed_column_pulsed_release(tmp_path):
    """``time.n_pulses: 3`` every hour from two seed rows with ``alpha`` 0.01 and 0.03 in
    column 7, uniform wind (8, -6) m/s, 18 RK4 steps of 600 s: the particle of pulse
    ``p`` and row ``r`` ends within 1e-9 degrees of the exact end of row ``r``'s ``alpha``
    over ``10800 - 3600 p`` s.  A second row holding 3.0 is refused before any output,
    naming seed row 2, its value and 3 particles (one per pulse); a ``nan`` in the column
    is refused with the seed reader's message, not the module's.  Mutants: the column not
    tiled over the pulses (every pulse after the first with the first row's factor) ->
    red; the seed row numbered from 0 -> red."""
    mesh, flow, streams = _uniform_wind(tmp_path / "data")
    points = [(-0.5, 0.2), (0.0, -0.2)]
    rows = _seed_rows([0.01, 0.03], points)
    cfg = _pulsed(sd.config(tmp_path / "run", mesh, flow, modules=SEEDED, streams=streams,
                            n_steps=18, seeds=rows))
    t = sd.traj(sd.run(cfg)["traj"])
    assert t["lon"].shape[0] == 6
    _check_ends(t, rows * 3, [10800.0 - 3600.0 * p for p in range(3) for _ in rows])

    bad = _pulsed(sd.config(tmp_path / "bad", mesh, flow, modules=SEEDED, streams=streams,
                            n_steps=18, seeds=_seed_rows([0.01, 3.0], points)))
    msg = _refused_by_run(bad)
    assert msg.endswith("modules.windage: wind_factor (seed column 7): 3 particles outside "
                        "[0, 0.1], the first at seed row 2 (3.0); valid: fractions (0.03 is "
                        "3 %)"), msg
    rc, _out, err = _info(bad)
    assert rc == 1 and "the first at seed row 2 (3.0)" in err, err

    nan = _pulsed(sd.config(tmp_path / "nan", mesh, flow, modules=SEEDED, streams=streams,
                            n_steps=18, seeds=_seed_rows([0.01, float("nan")], points)))
    msg = _refused_by_run(nan)
    seeds_path = str(tmp_path / "nan" / "seeds.dat")
    assert msg == (f"modules.windage: seed file {seeds_path!r}: line 2: column 7: 'nan' is "
                   "not finite; valid: a finite number in column 7"), msg


# ---------------------------------------------------------------------------
# 8. the global attributes and kelp info
# ---------------------------------------------------------------------------

#: the caveat texts (the design's prescribed public text)
CAVEAT_WAVES = (
    "The ocean velocity of this run is an Eulerian mean and does not contain the wave-induced "
    "Stokes drift, which is added from the wave stream. If the ocean model was coupled to a wave "
    "model, its currents already contain the wave-driven response that partly opposes the Stokes "
    "drift; if it was not, that response is missing and the added Stokes drift overstates the net "
    "wave transport.")
CAVEAT_WIND_FRACTION = (
    "The ocean velocity of this run is an Eulerian mean and does not contain the wave-induced "
    "Stokes drift, which is added as a fixed fraction of the 10-m wind (see "
    "stokes_wind_fraction), a rough estimate valid where the waves are in equilibrium with the "
    "local wind; swell and fetch-limited seas are not represented. If the ocean model was coupled "
    "to a wave model, its currents already contain the wave-driven response that partly opposes "
    "the Stokes drift; if it was not, that response is missing and the added Stokes drift "
    "overstates the net wave transport.")

#: the Modules block of ``kelp info`` for the 3-D run with both modules (constant alpha)
INFO_MODULES = """\
  Modules:           stokes, windage
    stokes 1 (id 36)
      properties:    stokes_missing_steps int32 initial 0
      per trajectory: stokes_missing_steps
      fields:        waves ust0/vst0 active_stage [m s-1], waves hs active_stage [m], waves tm01 active_stage [s], waves ust0/vst0 passive_step [m s-1]
      writes:        extras.stokes_missing_steps, velocity.add
      reads:         none
      backward:      allow
      capability:    allowed (row default)
    windage 1 (id 35)
      properties:    none
      fields:        atmos u10/v10 active_stage [m s-1]
      writes:        velocity.add
      reads:         none
      backward:      allow
      capability:    allowed (row default)
"""
INFO_TERMS = ("  Velocity terms:    stokes, windage through the generic RK driver (the family is "
              "chosen per step as without terms; fused families in blocks of 16384, unfused "
              "paths on the whole array)")


def _module_attrs(attrs):
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in attrs.items()
            if k.startswith(("stokes_", "windage_"))}


def _surface_files(data, *, three_d=False):
    """The equator patch with a uniform wind (8, -6) and uniform waves (0.08, 0.06), ``H_s =
    2``, ``T_m01 = 6`` on the same grid; ``(mesh, flow, wind, waves)``."""
    name, fname = ("mesh3", "uvw.nc") if three_d else ("mesh", "uv.nc")
    mesh, flow, times = _equator(data, three_d=three_d, name=name, flow=fname)
    wind = Path(data) / "wind.nc"
    if not wind.exists():
        sd.wind_file(wind, times, WIND[0], WIND[1], **_grid())
    waves = Path(data) / "waves.nc"
    if not waves.exists():
        sd.wave_file(waves, times, 0.08, 0.06, 2.0, 6.0, **_grid())
    return mesh, flow, wind, waves


def _wave_roles(three_d):
    return sd.WAVE_ROLES if three_d else {"ust0": "ust0", "vst0": "vst0"}


def _block(text, first, stop):
    lines = text.splitlines(keepends=True)
    i = next(n for n, ln in enumerate(lines) if ln.startswith(first))
    j = next(n for n in range(i + 1, len(lines)) if lines[n].startswith(stop))
    return "".join(lines[i:j])


def test_surface_drift_attributes_and_info(tmp_path):
    """The module attributes of the trajectory store (every ``stokes_*`` and ``windage_*``
    attribute, values and types) for (i) 2-D waves + windage with ``stokes_attribution:
    fitted_without_stokes``, (ii) 3-D Phillips + windage with the 0.1-m taper and a seed
    column, (iii) 2-D ``source: wind_fraction`` (0.015) alone; ``velocity_add_modules`` is
    ``stokes windage`` with both.  ``kelp info`` of the 3-D run with both modules prints
    the ``Modules:`` block and the ``Velocity terms:`` line exactly and names every module
    attribute on its ``Attributes:`` line; of a 2-D run, the stokes fields ``ust0/vst0``
    only.  The two refusal prefixes, each with exit status 1: the run-shape refusal of a
    2-D ``mode.sigma_mean: true`` run as it is, the preflight refusal of a missing
    attribution behind ``modules: ``.  Mutants: ``stokes_on_missing`` dropped -> red; the
    relative wind written as a bool -> red; the caveat text changed -> red."""
    data = tmp_path / "data"
    mesh, flow, wind, waves = _surface_files(data)
    mesh3, flow3, _, _ = _surface_files(data, three_d=True)

    def streams(three_d, both=True):
        out = {"waves": sd.stream(waves, _wave_roles(three_d))}
        if both:
            out["atmos"] = sd.stream(wind, sd.WIND_ROLES)
        return out

    common_s = {"stokes_source": "waves", "stokes_stream": "waves", "stokes_on_missing": "zero",
                "stokes_max_forcing_interval_s": 21600.0, "stokes_velocity_caveat": CAVEAT_WAVES}
    common_w = {"windage_stream": "atmos", "windage_relative_wind": 0,
                "windage_max_forcing_interval_s": 21600.0,
                "windage_stokes_attribution": "fitted_without_stokes"}
    two = sd.config(tmp_path / "two", mesh, flow, streams=streams(False), n_steps=1,
                    seeds=[(0.0, 0.0)],
                    modules={**_windage(stokes_attribution="fitted_without_stokes"),
                             "stokes": {"stream": "waves"}})
    a = sd.attrs(sd.run(two)["traj"])
    assert _module_attrs(a) == {**common_s, "stokes_depth_form": "surface", **common_w,
                                "windage_wind_factor_source": "constant",
                                "windage_wind_factor": 0.03, "windage_depth_form": "surface"}
    assert a["velocity_add_modules"] == "stokes windage"

    seeded = {"stream": "atmos", "wind_factor": {"source": "seed_column", "column": 7},
              "stokes_attribution": "fitted_without_stokes"}
    three = sd.config(tmp_path / "three", mesh3, flow3, three_d=True, streams=streams(True),
                      n_steps=1, seeds=[(0.0, 0.0, 0.05, 0.0, 1.0, 0.0, 0.02)],
                      modules={"windage": seeded, "stokes": {"stream": "waves"}})
    a = sd.attrs(sd.run(three)["traj"])
    got = _module_attrs(a)
    assert got == {**common_s, "stokes_depth_form": "profile", "stokes_profile": "phillips",
                   "stokes_transport_factor": 0.86, "stokes_period_kind": "tm01", **common_w,
                   "windage_wind_factor_source": "seed_column", "windage_wind_factor": 7,
                   "windage_depth_form": "taper", "windage_taper_depth_m": 0.1}
    assert isinstance(got["windage_wind_factor"], int)
    assert isinstance(got["windage_relative_wind"], int)
    assert isinstance(got["windage_taper_depth_m"], float)
    assert a["velocity_add_modules"] == "stokes windage"

    frac = sd.config(tmp_path / "frac", mesh, flow, n_steps=1, seeds=[(0.0, 0.0)],
                     streams={"atmos": sd.stream(wind, sd.WIND_ROLES)},
                     modules={"stokes": {"source": "wind_fraction", "stream": "atmos",
                                         "wind_fraction": 0.015}})
    a = sd.attrs(sd.run(frac)["traj"])
    assert _module_attrs(a) == {"stokes_source": "wind_fraction", "stokes_stream": "atmos",
                                "stokes_depth_form": "surface", "stokes_wind_fraction": 0.015,
                                "stokes_max_forcing_interval_s": 21600.0,
                                "stokes_velocity_caveat": CAVEAT_WIND_FRACTION}
    assert a["velocity_add_modules"] == "stokes"

    info3 = sd.config(tmp_path / "info3", mesh3, flow3, three_d=True, streams=streams(True),
                      n_steps=1, seeds=[(0.0, 0.0, 0.05)],
                      modules={**_windage(stokes_attribution="fitted_without_stokes"),
                               "stokes": {"stream": "waves"}})
    rc, out, err = _info(info3)
    assert rc == 0, err
    assert _block(out, "  Modules:", "Auxiliary streams") == INFO_MODULES, out
    assert INFO_TERMS + "\n" in out, out
    attrs_line = next(ln for ln in out.splitlines() if ln.startswith("  Attributes:"))
    assert len(got) == 17          # the attribute names of the 3-D run with both modules
    for name in got:
        assert f"{name} = " in attrs_line, name

    rc, out, err = _info(two)
    assert rc == 0, err
    fields = [ln.strip() for ln in _block(out, "    stokes 1", "    windage 1").splitlines()
              if ln.strip().startswith("fields:")]
    assert fields == ["fields:        waves ust0/vst0 active_stage [m s-1], waves ust0/vst0 "
                      "passive_step [m s-1]"], out

    mean = sd.config(tmp_path / "mean", mesh, flow, modules=_windage(),
                     streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, n_steps=1,
                     seeds=[(0.0, 0.0)], sigma_mean=True)
    rc, _out, err = _info(mean)
    assert rc == 1
    assert err.strip().splitlines()[-1] == (
        "error: modules.windage: the wind drag acts at the surface; this 2-D run asks for the "
        "vertical mean (mode.sigma_mean: true); valid: mode.sigma_mean false"), err
    plain = sd.config(tmp_path / "plain", mesh, flow, streams=streams(False), n_steps=1,
                      seeds=[(0.0, 0.0)], modules={**_windage(), "stokes": {"stream": "waves"}})
    rc, _out, err = _info(plain)
    assert rc == 1
    assert err.strip().splitlines()[-1] == (
        "error: modules.windage: stokes_attribution is required with the stokes "
        "module: a wind factor fitted to drifter tracks may already contain the Stokes drift; "
        "valid: fitted_with_stokes, fitted_without_stokes, unknown"), err


# ---------------------------------------------------------------------------
# 9. the rules between the modules and the run shape
# ---------------------------------------------------------------------------

ATTRIBUTION_REQUIRED = (
    "modules.windage: stokes_attribution is required with the stokes module: a wind factor "
    "fitted to drifter tracks may already contain the Stokes drift; valid: fitted_with_stokes, "
    "fitted_without_stokes, unknown")
WIND_FRACTION_PAIR = (
    "modules.windage: the stokes module with source wind_fraction adds a fixed fraction of the "
    "10-m wind along the wind, the same term as windage; use one of the two")
SHAPE_TEXT = {
    ("windage", "layer"): "modules.windage: the wind drag acts at the surface; this 2-D run "
                          "tracks layer 2 (mode.sigma_layer); valid: mode.sigma_layer null or 0",
    ("windage", "mean"): "modules.windage: the wind drag acts at the surface; this 2-D run asks "
                         "for the vertical mean (mode.sigma_mean: true); valid: mode.sigma_mean "
                         "false",
    ("stokes", "layer"): "modules.stokes: the Stokes drift is a surface value in a 2-D run; this "
                         "run tracks layer 2 (mode.sigma_layer); valid: mode.sigma_layer null or "
                         "0",
    ("stokes", "mean"): "modules.stokes: the Stokes drift is a surface value in a 2-D run; this "
                        "run asks for the vertical mean (mode.sigma_mean: true); valid: "
                        "mode.sigma_mean false",
}


def _shape_refused(cfg, text):
    """Refused by ``load_config``, ``kelp info`` (exit 1) and the run, with ``text``; no
    output."""
    from kelp.core.config import load_config
    with pytest.raises(ValueError) as exc:
        _quiet(load_config, str(cfg))
    assert str(exc.value) == text
    rc, _out, err = _info(cfg)
    assert rc == 1 and err.strip().splitlines()[-1] == f"error: {text}", err
    assert _refused_by_run(cfg) == text


def _pair_refused(cfg, text):
    """Loaded by ``load_config``; refused by ``kelp info`` (exit 1, one ``modules`` prefix) and
    by the run before any output."""
    _load(cfg)
    rc, _out, err = _info(cfg)
    assert rc == 1 and err.strip().splitlines()[-1] == f"error: {text}", err
    assert _refused_by_run(cfg).endswith(text)


@pytest.mark.parametrize("message, printed", [
    ("modules.windage: refused late", "error: modules.windage: refused late"),
    ("modules: refused late", "error: modules: refused late"),
    ("refused late", "error: modules: refused late"),
])
def test_info_resolution_refusal_has_one_prefix(tmp_path, monkeypatch, message, printed):
    """The resolution ``kelp info`` makes before it reads the mesh prints a refusal with one
    ``modules`` prefix.  The refusal is injected behind ``load_config``'s own resolution.

    Mutant: ``modules: `` always prepended -> red."""
    from kelp.engine import registry
    mesh, flow, wind, _waves = _surface_files(tmp_path / "data")
    cfg = sd.config(tmp_path / "run", mesh, flow, n_steps=1, seeds=[(0.0, 0.0)],
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, modules=_windage())
    real, calls = registry.resolve_config, []

    def second_refuses(config):
        calls.append(None)
        if len(calls) == 1:
            return real(config)
        raise ValueError(message)

    monkeypatch.setattr(registry, "resolve_config", second_refuses)
    rc, _out, err = _info(cfg)
    assert rc == 1 and err.strip().splitlines()[-1] == printed, err


def test_cross_module_rules_resolved(tmp_path):
    """``windage`` + ``stokes`` (waves) without ``stokes_attribution``: loads, then refused by
    ``kelp info`` and the run; each of the three attributions accepted and written;
    ``stokes_attribution`` without ``stokes`` refused; ``windage`` + ``stokes`` with ``source:
    wind_fraction`` refused; ``wind_fraction`` in a 3-D run refused at the load.  On a 2-D
    FESOM2 run ``mode.sigma_layer: 2`` and ``mode.sigma_mean: true`` refused for each module
    at the load, by ``kelp info`` and by the run before any output (the folder holds only
    the YAML and the seeds); ``mode.sigma_layer`` 0 and null accepted.  Mutants: the
    attribution not required -> red; the wind-fraction pair accepted -> red; a 2-D
    ``sigma_layer`` other than 0 accepted -> red; ``sigma_mean`` accepted -> red."""
    data = tmp_path / "data"
    mesh, flow, wind, waves = _surface_files(data)
    mesh3, flow3, _, _ = _surface_files(data, three_d=True)
    atmos = {"atmos": sd.stream(wind, sd.WIND_ROLES)}
    both = {**atmos, "waves": sd.stream(waves, _wave_roles(False))}
    n = iter(range(100))

    def cfg(modules, streams, **kw):
        return sd.config(tmp_path / f"c{next(n)}", mesh, flow, modules=modules,
                         streams=streams, n_steps=1, seeds=[(0.0, 0.0)], **kw)

    _pair_refused(cfg({**_windage(), "stokes": {"stream": "waves"}}, both),
                  ATTRIBUTION_REQUIRED)
    for value in ("fitted_with_stokes", "fitted_without_stokes", "unknown"):
        c = cfg({**_windage(stokes_attribution=value), "stokes": {"stream": "waves"}}, both)
        assert _info(c)[0] == 0
        assert sd.attrs(sd.run(c)["traj"])["windage_stokes_attribution"] == value
    _pair_refused(cfg(_windage(stokes_attribution="fitted_with_stokes"), atmos),
                  "modules.windage: stokes_attribution: fitted_with_stokes has no effect "
                  "without the stokes module; remove it")
    fraction = {"source": "wind_fraction", "stream": "atmos", "wind_fraction": 0.015}
    _pair_refused(cfg({**_windage(), "stokes": fraction}, atmos), WIND_FRACTION_PAIR)
    _shape_refused(sd.config(tmp_path / "frac3", mesh3, flow3, three_d=True,
                             modules={"stokes": fraction}, streams=atmos, n_steps=1,
                             seeds=[(0.0, 0.0, 0.5)]),
                   "modules.stokes: source wind_fraction has no depth scale and is refused in "
                   "3-D runs; valid: source waves")

    single = {"windage": (_windage(), atmos),
              "stokes": ({"stokes": {"stream": "waves"}},
                         {"waves": sd.stream(waves, _wave_roles(False))})}
    for name, (modules, streams) in single.items():
        _shape_refused(cfg(modules, streams, sigma_layer=2), SHAPE_TEXT[(name, "layer")])
        _shape_refused(cfg(modules, streams, sigma_mean=True), SHAPE_TEXT[(name, "mean")])
        for layer in (0, None):
            c = cfg(modules, streams, sigma_layer=layer)
            _load(c)
            assert _info(c)[0] == 0, (name, layer)


# ---------------------------------------------------------------------------
# 10. a wave archive without the height
# ---------------------------------------------------------------------------

def test_wave_archive_without_height_runs_in_2d(tmp_path):
    """A wave file holding only ``ust0`` and ``vst0``: a 2-D run moves the particle by the
    surface value (0.08, 0.06) m/s over 600 s; the same with ``hs`` also mapped gives one
    unused-role warning in the run, naming ``hs``, and none at the load; the file without ``hs`` in a 3-D run is
    refused naming the role ``hs`` and the stream's variables; ``period_kind: tp`` on a
    stream mapping ``tm01`` is refused naming ``tp``; a stream whose ``hs`` is in ``cm``
    (its ``units:`` entry) is refused naming the role and the units.  Mutants: the height
    and period required in 2-D -> red (the 2-D run refused); the period role fixed to
    ``tm01`` -> red; ``cm`` in the ``m`` class -> red."""
    from kelp.core.config import load_config
    data = tmp_path / "data"
    mesh, flow, times = _equator(data)
    mesh3, flow3, _ = _equator(data, three_d=True, name="mesh3", flow="uvw.nc")
    bare = sd.wave_file(data / "bare.nc", times, 0.08, 0.06, **_grid())
    full = sd.wave_file(data / "full.nc", times, 0.08, 0.06, 2.0, 6.0, **_grid())
    stokes = {"stokes": {"stream": "waves"}}
    uv = {"ust0": "ust0", "vst0": "vst0"}
    cfg = sd.config(tmp_path / "bare", mesh, flow, modules=stokes, n_steps=1,
                    streams={"waves": sd.stream(bare, uv)}, seeds=[(0.0, 0.0)])
    t = sd.traj(sd.run(cfg)["traj"])
    want = sd.rk4_exact(0.0, 0.0, 0.08, 0.06, 600.0)
    assert abs(t["lon"][0, -1] - want[0]) <= TOL_DEG and abs(t["lat"][0, -1] - want[1]) <= TOL_DEG

    cfg = sd.config(tmp_path / "with_hs", mesh, flow, modules=stokes, n_steps=1,
                    streams={"waves": sd.stream(full, {**uv, "hs": "hs"})}, seeds=[(0.0, 0.0)])
    with redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        load_config(str(cfg))
    assert not [w for w in got if "aux_streams" in str(w.message)]
    assert [t for t in _tracking(cfg) if "aux_streams" in t] == [
        "data.aux_streams.waves: no module reads the variables hs; they are not opened"]

    def three(name, roles, **module):
        return sd.config(tmp_path / name, mesh3, flow3, three_d=True,
                         modules={"stokes": {"stream": "waves", **module}}, n_steps=1,
                         streams={"waves": sd.stream(full if "hs" in roles else bare, roles)},
                         seeds=[(0.0, 0.0, 0.5)])

    msg = _refused_by_run(three("no_hs", uv))
    assert msg == (
        "modules.stokes: data.aux_streams.waves has no variable for the role 'hs', which the "
        "module reads; valid: add 'hs' under data.aux_streams.waves.variables (it has ust0, "
        "vst0)"), msg
    msg = _refused_by_run(three("tp", sd.WAVE_ROLES, period_kind="tp"))
    assert msg == (
        "modules.stokes: data.aux_streams.waves has no variable for the role 'tp', which the "
        "module reads; valid: add 'tp' under data.aux_streams.waves.variables (it has hs, "
        "tm01, ust0, vst0)"), msg
    msg = _refused_by_run(three("cm", {**sd.WAVE_ROLES, "hs": {"name": "hs", "units": "cm"}}))
    assert msg == ("data.aux_streams.waves: variables.hs: the role has the units 'cm' (its "
                   "units: entry), not a spelling KELP knows; the module needs m (valid: m, "
                   "meter, metre, meters, metres); set variables.hs.units when the field is in "
                   "m"), msg


# ---------------------------------------------------------------------------
# 11. - 13. the scope: pure ice, statistics of the velocity, FESOM-C
# ---------------------------------------------------------------------------

def test_pure_ice_with_terms_refused(tmp_path):
    """A 2-D pure-ice run (``sea_ice``, ``uice``/``vice``/``a_ice`` on the nodes) plus
    ``windage``, and plus ``stokes``: refused before any output by the pair rule
    ``masked_primary_add`` and by ``kelp info`` (exit 1), naming the writer.  Mutant: the
    rule dropped -> red (the run starts)."""
    import xarray as xr
    data = tmp_path / "data"
    mesh = sd.fesom2_mesh(data, lon0=-1.0, lat0=69.0, nx=9, ny=9, step=0.25)
    lon, _lat, _lev = sd.mesh_points(mesh)
    times = sd.hourly(4)
    ice = data / "ice.nc"
    xr.Dataset({nm: (("time", "nod2"), np.full((times.size, lon.size), val))
                for nm, val in (("uice", 0.1), ("vice", 0.0), ("a_ice", 0.9))},
               coords={"time": ("time", times, {"units": sd.EPOCH, "calendar": "standard"})}
               ).to_netcdf(ice)
    g = _grid(lon=(-2.0, 2.0), lat=(68.0, 72.0))
    wind = sd.wind_file(data / "wind.nc", times, 5.0, 0.0, **g)
    waves = sd.wave_file(data / "waves.nc", times, 0.1, 0.0, **g)
    terms = {"windage": (_windage(), {"atmos": sd.stream(wind, sd.WIND_ROLES)}),
             "stokes": ({"stokes": {"stream": "waves"}},
                        {"waves": sd.stream(waves, {"ust0": "ust0", "vst0": "vst0"})})}
    for name, (modules, streams) in terms.items():
        cfg = sd.config(tmp_path / name, mesh, ice, streams=streams, n_steps=1,
                        seeds=[(0.0, 70.0)], integrator="rk2", var_u="uice", var_v="vice",
                        modules={"sea_ice": {"conc_var": "a_ice"}, **modules})
        text = ("modules: rule 'masked_primary_add': the module holding the masked primary "
                f"field (sea_ice) and module '{name}' writes velocity.add: velocity terms would "
                "be added to a masked ice velocity, a combination this version does not define")
        assert _refused_by_run(cfg) == text
        rc, _out, err = _info(cfg)
        assert rc == 1 and text in err, err


def test_statistics_velocity_use_refused(tmp_path):
    """``windage`` with a ``statistics`` ``sums`` item over ``u``: refused at the load, by
    ``kelp info`` (exit 1) and by the run, naming ``statistics.items[0].quantities``, ``u``
    and the writer ``windage``.  Mutant: the module not counted as a velocity writer -> red
    (the configuration loads)."""
    data = tmp_path / "data"
    mesh, flow, wind, _waves = _surface_files(data)
    cfg = sd.config(tmp_path / "run", mesh, flow, modules=_windage(), n_steps=1,
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES)}, seeds=[(0.0, 0.0)])
    _edit(cfg, lambda d: d.update(statistics={
        "grids": {"g": {"lonlat": {"lon": [-1, 2, 0.5], "lat": [-1, 1, 0.5]}}},
        "items": [{"name": "s", "type": "sums", "by": ["cell"], "grid": "g",
                   "quantities": ["age", "u"]}]}))
    from kelp.core.config import load_config
    with pytest.raises(ValueError) as exc:
        _quiet(load_config, str(cfg))
    msg = str(exc.value)
    assert msg.startswith("statistics.items[0].quantities: u is ") and "(modules: windage)" in msg
    rc, _out, err = _info(cfg)
    assert rc == 1 and msg in err, err
    assert _refused_by_run(cfg) == msg


def test_fesomc_2d_windage_refused(tmp_path):
    """A 2-D run on a FESOM-C file (sigma levels, ``mode.sigma_layer`` null, no
    ``sigma_mean``) with ``windage``: refused before any output and by ``kelp info`` by the
    mesh scope of velocity terms.  Mutant: the mesh scope dropped -> red."""
    import xarray as xr
    from tests.test_fesomc_w_contract import SIG_U, _grid as fesomc_grid, _write
    data = tmp_path / "data"
    data.mkdir(parents=True)
    lon_n = fesomc_grid()[0]
    n_t = 4
    fesomc = _write(data / "fesomc.nc", np.arange(n_t) * H, np.zeros((n_t, lon_n.size)),
                    np.zeros((n_t, SIG_U.size, lon_n.size)), sig=SIG_U, depth=20.0)
    raw = sd.wind_file(data / "raw.nc", sd.hourly(n_t), 5.0, 0.0,
                       **_grid(lon=(-5.0, 5.0), lat=(-5.0, 5.0), step=1.0))
    with xr.open_dataset(raw, decode_times=False) as ds:
        ds = ds.load()
    ds["time"].attrs["units"] = "seconds since 2000-01-01 00:00:00"
    wind = data / "wind.nc"
    ds.to_netcdf(wind)
    cfg = sd.config(tmp_path / "run", fesomc, fesomc, modules=_windage(), n_steps=1,
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES)},
                    seeds=[(float(lon_n.mean()), float(fesomc_grid()[1].mean()))])
    _edit(cfg, lambda d: (d["mesh"].update(type="fesomc"), d["mode"].pop("var_u"),
                          d["mode"].pop("var_v")))
    text = ("modules.windage: velocity terms run on FESOM2 and HEALPix meshes and, in 2-D, with "
            "velocities on the cell sides in this version (mesh fesomc, vertical 2d); valid: "
            "mesh.type fesom2 or healpix, or a 2-D run with velocities on the cell sides")
    msg = _refused_by_run(cfg)
    assert msg.endswith(text), msg
    rc, _out, err = _info(cfg)
    assert rc == 1 and text in err, err


# ---------------------------------------------------------------------------
# 14. - 16. beside buoyancy, and one stream for both modules
# ---------------------------------------------------------------------------

#: the Phillips profile F(d) of the uniform waves (H_s = 2 m, T_m01 = 6 s, transport factor
#: 0.86): the design's east displacements over 21 600 s at d = 0.5 and 2 m divided by
#: 0.08 m/s x 21 600 s
F_HALF = 1021.0454445146983 / 1728.0
F_TWO = 549.202400955371 / 1728.0
US0 = (0.08, 0.06)


def _step_ends(t, p, steps, u, v, dt=600.0):
    """Each of ``steps``: record ``g`` within 1e-9 degrees of the exact end of a constant
    ``(u, v)`` over ``dt`` from record ``g - 1``."""
    for g in steps:
        want = sd.rk4_exact(float(t["lon"][p, g - 1]), float(t["lat"][p, g - 1]), u, v, dt)
        got = (float(t["lon"][p, g]), float(t["lat"][p, g]))
        assert abs(got[0] - want[0]) <= TOL_DEG and abs(got[1] - want[1]) <= TOL_DEG, (
            p, g, (got[0] - want[0]) * M, (got[1] - want[1]) * M)


def test_surfaced_buoyant_particle_full_surface_terms(tmp_path):
    """3-D z-level run, zero horizontal ocean, a downward ``w`` of 1e-4 m/s at the surface
    interface (0 from 1 m down), uniform wind (8, -6) m/s and waves (0.08, 0.06) m/s, ``H_s =
    2``, ``T_m01 = 6``; ``buoyancy`` with ``w_sink`` from seed column 7 and
    ``surface_outcome: to_surfaced``, ``windage`` 0.03 under the 0.1-m taper and Phillips
    ``stokes``; 6 RK4 steps of 600 s.  A particle at 0.05 m rising at 1 mm/s reaches the
    surface in step 0 and is ``SURFACED`` (``z = 0``) from then on: each later step moves
    it by ``alpha·U10 + u_s0`` = (0.32, -0.12) m/s (the exact end of that velocity over 600
    s, 1e-9 degrees), although its RK stages lie a few centimetres down in the sinking
    water.  An ``ALIVE`` particle at 2 m at rest (``w_sink = 0``, ``w = 0`` there) moves by
    ``u_s0·F(2)`` only (no windage below the taper), over the whole run.  Mutant: a
    ``SURFACED`` particle at its stage depth in place of ``d = 0`` -> red (the taper
    weakens its windage)."""
    import xarray as xr
    data = tmp_path / "data"
    mesh3, flow3, wind, waves = _surface_files(data, three_d=True)
    with xr.open_dataset(flow3, decode_times=False) as ds:
        ds = ds.load()
    w = ds["w"].values.copy()
    w[:, 0, :] = -1e-4                      # positive up: 0.1 mm/s down at the surface
    ds["w"] = (ds["w"].dims, w)
    flow3 = data / "uvw_sinking.nc"
    ds.to_netcdf(flow3)
    modules = {"buoyancy": {"w_sink": {"source": "seed_column", "column": 7},
                            "surface_outcome": "to_surfaced", "bed_outcome": "clamp_alive"},
               **_windage(stokes_attribution="unknown"), "stokes": {"stream": "waves"}}
    cfg = sd.config(tmp_path / "run", mesh3, flow3, three_d=True, modules=modules,
                    streams={"atmos": sd.stream(wind, sd.WIND_ROLES),
                             "waves": sd.stream(waves, sd.WAVE_ROLES)}, n_steps=6,
                    seeds=[(0.0, 0.0, 0.05, 0.0, 1.0, 0.0, -1e-3),
                           (0.2, 0.1, 2.0, 0.0, 1.0, 0.0, 0.0)])
    t = sd.traj(sd.run(cfg)["traj"])
    assert (t["status"][0] == SURFACED).all() and (t["z"][0] == 0.0).all()
    _step_ends(t, 0, range(1, 6), ALPHA * WIND[0] + US0[0], ALPHA * WIND[1] + US0[1])
    assert (t["status"][1] == ALIVE).all() and (t["z"][1] == 2.0).all()
    want = sd.rk4_exact(0.2, 0.1, US0[0] * F_TWO, US0[1] * F_TWO, 3600.0)
    assert abs(t["lon"][1, -1] - want[0]) <= TOL_DEG and abs(t["lat"][1, -1] - want[1]) <= TOL_DEG


def test_windage_and_stokes_share_one_stream(tmp_path):
    """One ``cf_latlon`` file holding ``u10``, ``v10``, ``ust0``, ``vst0``, ``hs`` and
    ``tm01`` (uniform: wind (8, -6), waves (0.08, 0.06), ``H_s = 2``, ``T_m01 = 6``) as the
    one stream of a 3-D run with ``windage`` (0.03, 0.1-m taper) and ``stokes``: accepted;
    over 12 RK4 steps of 600 s a particle at the surface ends at the exact end of the sum
    of the two terms (0.32, -0.12) m/s and one at 0.5 m at that of ``u_s0·F(0.5)`` alone
    (1e-9 degrees); the runs of each module alone on the same stream end at the exact ends
    of their own terms.  Mutant: a stream sampled once for both modules' roles under one
    module's name -> red."""
    import xarray as xr
    data = tmp_path / "data"
    mesh3, flow3, wind, waves = _surface_files(data, three_d=True)
    with xr.open_dataset(waves, decode_times=False) as ws, \
            xr.open_dataset(wind, decode_times=False) as wd:
        shared = ws.load().merge(wd.load()[["u10", "v10"]])
    path = data / "surface.nc"
    shared.to_netcdf(path)
    stream = {"surface": sd.stream(path, {**sd.WIND_ROLES, **sd.WAVE_ROLES})}
    seeds = [(0.0, 0.0, 0.0), (0.2, 0.1, 0.5)]
    T = 7200.0
    cases = {
        "both": ({**{"windage": {"stream": "surface", "wind_factor": ALPHA,
                                 "stokes_attribution": "unknown"}},
                  "stokes": {"stream": "surface"}},
                 [(ALPHA * WIND[0] + US0[0], ALPHA * WIND[1] + US0[1]),
                  (US0[0] * F_HALF, US0[1] * F_HALF)]),
        "windage": ({"windage": {"stream": "surface", "wind_factor": ALPHA}},
                    [(ALPHA * WIND[0], ALPHA * WIND[1]), (0.0, 0.0)]),
        "stokes": ({"stokes": {"stream": "surface"}},
                   [US0, (US0[0] * F_HALF, US0[1] * F_HALF)]),
    }
    for label, (modules, velocities) in cases.items():
        cfg = sd.config(tmp_path / label, mesh3, flow3, three_d=True, modules=modules,
                        streams=stream, n_steps=12, seeds=seeds)
        t = sd.traj(sd.run(cfg)["traj"])
        for p, (u, v) in enumerate(velocities):
            want = sd.rk4_exact(seeds[p][0], seeds[p][1], u, v, T)
            assert abs(t["lon"][p, -1] - want[0]) <= TOL_DEG, (label, p)
            assert abs(t["lat"][p, -1] - want[1]) <= TOL_DEG, (label, p)


def test_settled_particle_not_counted(tmp_path):
    """A 2-m z-level column (interfaces 0, 1, 2 m), ocean 0.1 m/s east, ``w = 0``;
    ``buoyancy`` sinking at 1 mm/s with ``bed_outcome: to_settled`` from 0.5 m; ``stokes``
    with every wave sample masked and ``on_missing: zero``; 8 RK4 steps of 600 s.  The
    particle reaches the bed in step 2 (0.5 + 3 x 0.6 m > 2 m) and is ``SETTLED`` from then
    on, at rest; its count is 3 (the starts of steps 0, 1 and 2), not 8.  Mutant: the
    counter on ``SETTLED`` particles -> red (8)."""
    data = tmp_path / "data"
    mesh = sd.fesom2_mesh(data, lon0=-1.0, lat0=-1.0, nx=13, ny=9, step=0.25,
                          z_levels=(0.0, 1.0, 2.0))
    times = sd.hourly(3)
    flow = sd.fesom2_flow(data / "uvw.nc", mesh, times, 0.1, 0.0, 0.0)
    everywhere = lambda t, lo, la: np.ones_like(lo, dtype=bool)
    waves = sd.wave_file(data / "waves.nc", times, 0.08, 0.06, 2.0, 6.0, **_grid(),
                         masks={"ust0": everywhere, "vst0": everywhere})
    modules = {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-3},
                            "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"},
               "stokes": {"stream": "waves"}}
    cfg = sd.config(tmp_path / "run", mesh, flow, three_d=True, modules=modules,
                    streams={"waves": sd.stream(waves, sd.WAVE_ROLES)}, n_steps=8,
                    seeds=[(0.0, 0.0, 0.5)])
    t = sd.traj(sd.run(cfg)["traj"])
    settle = next(k for k in range(8) if 0.5 + 1e-3 * 600.0 * (k + 1) >= 2.0)
    assert settle == 2
    assert (t["status"][0, :settle] == ALIVE).all()
    assert (t["status"][0, settle:] == SETTLED).all()
    assert t["stokes_missing_steps"].tolist() == [settle + 1]
    assert (t["lon"][0, settle:] == t["lon"][0, settle]).all()
    assert t["lon"][0, settle - 1] > t["lon"][0, 0] > t["release_lon"][0]
