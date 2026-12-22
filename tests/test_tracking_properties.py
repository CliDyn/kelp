"""Per-particle properties through a run: the beaching streak carried in
``state.extras["wet_streak"]``, module properties declared with
``run_single_realization(..., properties=...)``, their checkpoints, a cut
and resumed run, the refusals at the start, several realizations, shards
and their merge.

The mesh, the forcing and the run helpers are the ones of the 1.3.0
reference stores (``tests/_gen_golden_stores.py``): the 5x5-node beaching
mesh of ``tests/test_beaching.py``, element ``u`` and a uniform ssh series.

Each test names in its docstring the faulty implementation it turns red.
"""
from pathlib import Path

import numpy as np
import pytest

from kelp.core.particles import ParticleStatus as S
from kelp.core.properties import Extras, PropertySpec
from tests._bitwise import _numba_disable_jit, golden_env_matches
from tests._gen_golden_stores import (
    DT, _beach, _ds, _init, _mesh, _traj, _yaml_case, compare, load_golden, run_case)

_DATA = Path(__file__).resolve().parent / "data"

#: the ssh series and particles of the reference case ``beach_auto_nc``:
#: three shallow particles strand at step 1, rewet for one step, dry (the
#: streak resets), rewet for two steps and are released; one deep particle
#: never strands
ETA_1 = [0.0, -0.9, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
LON_1 = [0.1, 1.45, 2.55, 3.05]
LAT_1 = [2.05, 1.55, 2.45, 1.2]

PROPS = (PropertySpec("tag", "int32"), PropertySpec("dose", "float64", initial=0.5))


def _mesh_1():
    return _mesh(lambda lon, lat: np.where(lon == 0.0, 50.0, 1.0))


def _auto(min_wet_steps=2):
    return _beach(criteria=["depth"], use_eta=True, resuspension="auto",
                  min_wet_steps=min_wet_steps)


def _values(n):
    """Distinct per-particle values of ``PROPS``."""
    return {"tag": (np.arange(n, dtype=np.int32) + 1) * 11,
            "dose": np.linspace(0.125, 3.5, n)}


def _extras_equal(a, b) -> bool:
    if list(a) != list(b):
        return False
    return all(np.asarray(a[k]).dtype == np.asarray(b[k]).dtype
               and np.array_equal(a[k], b[k]) for k in a)


def _run(path, mesh, ds, init, beaching, *, n_steps, direction=1.0,
         integrator="euler", checkpoint_freq=1, particle_offset=0,
         start_time_idx=None, **kw):
    """``run_single_realization`` (discrete forcing) with a trajectory writer
    at ``path``; ``kw`` goes to the call unchanged (``properties=``,
    ``start_step_i=``, ``start_wet_streak=`` only when a test gives them)."""
    from kelp.core.config import ModeConfig, NumericsConfig
    from kelp.readers import get_reader
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=float(direction))
    numerics = NumericsConfig(dt=DT, integrator=integrator, beaching=beaching)
    n_time = int(ds.sizes["time"])
    if start_time_idx is None:
        start_time_idx = 0 if direction > 0 else n_time - 1
    writer = TrajectoryWriter(str(path), init.n_particles)
    writer.open()
    try:
        run_single_realization(
            mesh, ds, get_reader("fesom2"), init, mode, numerics,
            start_time_idx=start_time_idx, n_steps=n_steps, n_time_total=n_time,
            writer=writer, checkpoint_freq=checkpoint_freq,
            particle_offset=particle_offset, **kw)
    finally:
        writer.close()
    return Path(path)


class _HookSpy:
    """Stands in for ``kelp.tracking._apply_beaching_hook``: records, per
    call, the streak it receives (the object and a copy) and returns (the
    object and a copy), then calls the original."""

    def __init__(self, monkeypatch):
        import kelp.tracking as tracking
        self._orig = tracking._apply_beaching_hook
        self.calls = []
        monkeypatch.setattr(tracking, "_apply_beaching_hook", self)

    def __call__(self, state, prev_status, mesh, vel, run_cfg, wet_streak,
                 real_id, step_i, dt):
        rec = {"real": real_id, "step": step_i, "inp": wet_streak,
               "inp_copy": np.array(wet_streak, copy=True)}
        state, out = self._orig(state, prev_status, mesh, vel, run_cfg, wet_streak,
                                real_id, step_i, dt)
        rec.update(out=out, out_copy=np.array(out, copy=True))
        self.calls.append(rec)
        return state, out


def _arrays(traj, names=("lon", "lat", "z", "status")):
    t = _traj(traj)
    return {k: np.asarray(t[k]) for k in names}


def _assert_traj_equal(a, b, sl=slice(None)):
    for k in a:
        np.testing.assert_array_equal(a[k][:, sl] if a[k].ndim == 2 else a[k],
                                      b[k], err_msg=k)


# ---------------------------------------------------------------------------
# the beaching streak in state.extras
# ---------------------------------------------------------------------------

def test_wet_streak_in_extras_matches_legacy(tmp_path, monkeypatch):
    """The reference case ``beach_auto_nc`` run again: its stores equal the
    1.3.0 reference, and the final checkpoint's streak is the one the hook
    returned at the last step.  Faulty implementation that turns this red:
    a checkpoint that reads a stale streak (the one at the start of the
    run)."""
    from kelp.writers import load_restart
    spy = _HookSpy(monkeypatch)
    nojit = _numba_disable_jit()
    gdir = _DATA / ("golden_stores_nojit" if nojit else "golden_stores")
    compare(run_case("beach_auto_nc", tmp_path / "case"),
            load_golden(gdir / "beach_auto_nc.npz"), golden_env_matches(gdir))
    assert len(spy.calls) == 8
    np.testing.assert_array_equal(
        load_restart(str(tmp_path / "case" / "traj.nc"))["wet_streak"],
        spy.calls[-1]["out_copy"])
    # the same run stopped after step 4, where the shallow particles have
    # been wet for one step: the checkpointed streak is not zero
    spy.calls.clear()
    mesh = _mesh_1()
    path = _run(tmp_path / "five.nc", mesh, _ds(mesh, ETA_1, u=0.05),
                _init(LON_1, LAT_1, reasons=True), _auto(), n_steps=5)
    r = load_restart(str(path))
    assert spy.calls[-1]["out_copy"].tolist() == [0, 1, 1, 1]
    np.testing.assert_array_equal(r["wet_streak"], spy.calls[-1]["out_copy"])
    assert r["state"].extras == {}


def test_hook_input_not_mutated(tmp_path, monkeypatch):
    """Over a run that strands and rewets, each hook call receives the
    streak the previous call returned, and no streak array the hook was
    given is changed later.  Faulty loops that turn this red: the result
    copied into the old array (``np.copyto``); a fresh zeros array passed
    at every step."""
    spy = _HookSpy(monkeypatch)
    mesh = _mesh_1()
    _run(tmp_path / "t.nc", mesh, _ds(mesh, ETA_1, u=0.05),
         _init(LON_1, LAT_1, reasons=True), _auto(), n_steps=8)
    calls = spy.calls
    assert len(calls) == 8
    assert np.all(calls[0]["inp_copy"] == 0)
    for k in range(1, len(calls)):
        np.testing.assert_array_equal(calls[k]["inp_copy"], calls[k - 1]["out_copy"],
                                      err_msg=f"call {k}")
    for k, c in enumerate(calls):
        np.testing.assert_array_equal(c["inp"], c["inp_copy"], err_msg=f"input {k}")
        np.testing.assert_array_equal(c["out"], c["out_copy"], err_msg=f"output {k}")
    # the run strands (step 1), rewets (1), dries (reset to 0), rewets (1)
    # and is released at the second wet step (0 again)
    seen = [int(c["out_copy"][1]) for c in calls]
    assert seen[:6] == [0, 0, 1, 0, 1, 0], seen


def _beached_init(mesh, n=2):
    """``n`` stranded particles with their nearest node set (a stranded
    particle with no known node never counts as wet)."""
    from kelp.core.mesh import find_nearest_nodes
    st = _init(np.linspace(1.45, 2.55, n), np.linspace(1.55, 2.45, n))
    return st.replace(status=np.full(n, int(S.BEACHED), np.int32),
                      nearest_node=np.asarray(find_nearest_nodes(mesh, st.lon, st.lat),
                                              dtype=np.int32))


@pytest.mark.parametrize("source", ["keyword", "keyword_over_state", "state", "neither"])
def test_start_precedence(tmp_path, source):
    """The streak a run starts from: ``start_wet_streak`` over
    ``init_state.extras["wet_streak"]`` over zeros.  Two stranded particles
    in wet water (``min_wet_steps`` 10, so none is released): after one step
    the checkpointed streak is the start value plus one.  Faulty start
    that turns this red: the state wins over the keyword (and on the 1.3.0
    source: the state's streak ignored)."""
    from kelp.writers import load_restart
    mesh = _mesh(1.0)
    ds = _ds(mesh, [0.0] * 4, u=0.0)
    key = np.array([3, 4], np.int32)
    held = np.array([5, 7], np.int32)
    init = _beached_init(mesh)
    kw = {}
    if source in ("keyword", "keyword_over_state"):
        kw["start_wet_streak"] = key
    if source in ("keyword_over_state", "state"):
        init = init.replace(extras={"wet_streak": held})
    want = {"keyword": key, "keyword_over_state": key, "state": held,
            "neither": np.zeros(2, np.int32)}[source] + 1
    path = _run(tmp_path / "t.nc", mesh, ds, init, _auto(min_wet_steps=10),
                n_steps=1, **kw)
    r = load_restart(str(path))
    assert r["state"].status.tolist() == [int(S.BEACHED)] * 2
    np.testing.assert_array_equal(r["wet_streak"], want)
    if "wet_streak" in init.extras:
        np.testing.assert_array_equal(init.extras["wet_streak"], held)   # not changed


def test_beaching_off_drops_streak(tmp_path):
    """With beaching off a given streak (keyword or state) is not carried
    and not checkpointed (1.3.0 behaviour)."""
    import netCDF4
    from kelp.core.config import BeachingConfig
    from kelp.writers import load_restart
    mesh = _mesh(50.0)
    ds = _ds(mesh, [0.0] * 4, u=0.1)
    init = _init([1.45, 2.55], [1.55, 2.45]).replace(
        extras={"wet_streak": np.array([5, 7], np.int32)})
    path = _run(tmp_path / "t.nc", mesh, ds, init, BeachingConfig(), n_steps=2,
                start_wet_streak=np.array([1, 2], np.int32))
    with netCDF4.Dataset(str(path)) as nc:
        assert "restart_valid" in nc.variables
        assert "restart_wet_streak" not in nc.variables
    r = load_restart(str(path))
    assert r["wet_streak"] is None and r["state"].extras == {}


# ---------------------------------------------------------------------------
# module properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator", ["euler", "rk2"])
@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_properties_carried_and_checkpointed(tmp_path, integrator, direction):
    """Declared properties ride through the run unchanged, are checkpointed
    as ``restart_extra_dose`` / ``restart_extra_tag`` and change no motion:
    the trajectories and the restart arrays equal the same run without
    them bit for bit.  Red on the 1.3.0 source (``properties=`` unknown)."""
    from kelp.writers import load_restart
    mesh = _mesh_1()
    ds = _ds(mesh, ETA_1, u=0.05)
    plain = _init(LON_1, LAT_1, reasons=True)
    vals = _values(plain.n_particles)
    with_props = plain.replace(extras={k: v.copy() for k, v in vals.items()})
    a = _run(tmp_path / "a.nc", mesh, ds, with_props, _auto(), n_steps=8,
             direction=direction, integrator=integrator, properties=PROPS)
    b = _run(tmp_path / "b.nc", mesh, ds, plain, _auto(), n_steps=8,
             direction=direction, integrator=integrator)
    _assert_traj_equal(_arrays(a), _arrays(b))
    ra, rb = load_restart(str(a)), load_restart(str(b))
    assert ra["step_i"] == rb["step_i"] == 7
    for k in ("lon", "lat", "z", "status", "nearest_node", "failure_reason"):
        np.testing.assert_array_equal(getattr(ra["state"], k), getattr(rb["state"], k),
                                      err_msg=k)
    np.testing.assert_array_equal(ra["wet_streak"], rb["wet_streak"])
    assert (np.asarray(_traj(a)["status"]) == int(S.BEACHED)).any()
    assert _extras_equal(ra["state"].extras, Extras(vals))
    assert rb["state"].extras == {}
    assert _extras_equal(with_props.extras, Extras(vals))          # input untouched


def test_resume_with_properties_bitwise(tmp_path):
    """A run cut after step 2 and resumed from its checkpoint
    (``load_restart`` → ``r["state"]``, ``start_step_i``,
    ``start_wet_streak``) equals the uncut run: records, statuses, the
    streak and the properties.  Red on the 1.3.0 source."""
    from kelp.writers import load_restart
    mesh = _mesh_1()
    ds = _ds(mesh, ETA_1, u=0.05)
    init = _init(LON_1, LAT_1, reasons=True)
    init = init.replace(extras=_values(init.n_particles))
    whole = _run(tmp_path / "whole.nc", mesh, ds, init, _auto(), n_steps=8,
                 properties=PROPS)
    leg1 = _run(tmp_path / "leg1.nc", mesh, ds, init, _auto(), n_steps=3,
                properties=PROPS)
    r = load_restart(str(leg1))
    assert r["step_i"] == 2 and list(r["state"].extras) == ["dose", "tag"]
    leg2 = _run(tmp_path / "leg2.nc", mesh, ds, r["state"], _auto(), n_steps=5,
                start_time_idx=3, start_step_i=r["step_i"] + 1,
                start_wet_streak=r["wet_streak"], properties=PROPS)
    _assert_traj_equal(_arrays(whole), _arrays(leg2), sl=slice(3, None))
    rw, r2 = load_restart(str(whole)), load_restart(str(leg2))
    assert rw["step_i"] == r2["step_i"] == 7
    for k in ("lon", "lat", "status"):
        np.testing.assert_array_equal(getattr(rw["state"], k), getattr(r2["state"], k))
    np.testing.assert_array_equal(rw["wet_streak"], r2["wet_streak"])
    assert _extras_equal(rw["state"].extras, r2["state"].extras)
    assert _extras_equal(r2["state"].extras, Extras(_values(4)))


def _yaml_auto(workdir, **numerics):
    beach = {"enabled": True, "criteria": ["depth"], "depth_min": 0.3,
             "use_eta": True, "resuspension": "auto", "min_wet_steps": 2}
    return _yaml_case(workdir, eta=ETA_1, u=0.05,
                      seeds=[(1.45, 1.55), (2.55, 2.45), (0.1, 2.05)],
                      numerics={"beaching": beach, **numerics},
                      time_={"n_steps": 8}, statistics=_STATS)


_STATS = {"grids": {"g": {"lonlat": {"lon": [0.0, 4.0, 2.0], "lat": [0.0, 4.0, 2.0]}}},
          "items": [{"name": "presence", "type": "counts", "grid": "g", "by": ["cell"]}]}


@pytest.mark.parametrize("kind", ["resume", "statistics"])
def test_checkpoint_helpers_read_state(tmp_path, monkeypatch, kind):
    """Both standalone-restart helpers take the streak from the state: a
    resume-mode run (``numerics.resume: auto``, ``stop_every``; two jobs) and
    a run with a ``statistics:`` section and ``checkpoint_freq``, both with
    ``resuspension: auto``; the last standalone restart holds the streak the
    hook returned at the last step.  Faulty implementations that turn this
    red: a helper that still requires ``wet_streak`` while ``_ckpt_kw`` no
    longer passes it (``TypeError``); ``write_restart_file`` that ignores
    ``state.extras`` (no ``restart_wet_streak``)."""
    from tests import _resume_helpers as rh
    from kelp.writers import load_restart
    spy = _HookSpy(monkeypatch)
    if kind == "resume":
        cfg = _yaml_auto(tmp_path, resume="auto", stop_every=4)
        assert rh.jobs(cfg, ()) == [75, 0]
        restart = rh._discover_outputs(tmp_path)[2]
    else:
        from kelp.core.config import load_config
        from kelp.tracking import run_tracking
        cfg = _yaml_auto(tmp_path, checkpoint_freq=3)
        run_tracking(load_config(str(cfg)), output_path=str(tmp_path / "out.nc"))
        restart = rh._discover_outputs(tmp_path)[2]
    assert restart is not None
    r = load_restart(str(restart))
    assert r["step_i"] == 7
    assert r["wet_streak"] is not None
    np.testing.assert_array_equal(r["wet_streak"], spy.calls[-1]["out_copy"])
    assert any(c["out_copy"].max() > 0 for c in spy.calls)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _refused(tmp_path, init, match, **kw):
    from kelp.core.config import ModeConfig, NumericsConfig
    from kelp.readers import get_reader
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter
    mesh = _mesh_1()
    ds = _ds(mesh, ETA_1, u=0.05)
    tmp_path.mkdir(parents=True, exist_ok=True)
    writer = TrajectoryWriter(str(tmp_path / "t.nc"), init.n_particles).open()
    try:
        with pytest.raises(ValueError, match=match):
            run_single_realization(
                mesh, ds, get_reader("fesom2"), init,
                ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=1.0),
                NumericsConfig(dt=DT, integrator="euler", beaching=_auto()),
                start_time_idx=kw.pop("start_time_idx", 0), n_steps=3,
                n_time_total=len(ETA_1), writer=writer, checkpoint_freq=1, **kw)
        assert writer.n_obs == 0
    finally:
        writer.close()
    import netCDF4
    with netCDF4.Dataset(str(tmp_path / "t.nc")) as nc:
        assert "restart_valid" not in nc.variables
        if "release_lon" in nc.variables:
            assert np.ma.getmaskarray(nc.variables["release_lon"][:]).all()


def test_resume_refusals(tmp_path):
    """Refused before any record, naming the property: a resumed call
    (``start_step_i > 0``) whose state lacks a declared property; a state
    property the call does not declare; a module spec named
    ``wet_streak``.  Red on the 1.3.0 source (``properties=`` unknown)."""
    init = _init(LON_1, LAT_1)
    vals = _values(4)
    _refused(tmp_path / "a", init.replace(extras={"tag": vals["tag"]}), "'dose'",
             properties=PROPS, start_step_i=2, start_time_idx=2)
    _refused(tmp_path / "b", init.replace(extras=dict(vals, stray=np.zeros(4))), "'stray'",
             properties=PROPS)
    _refused(tmp_path / "c", init, "wet_streak",
             properties=(PropertySpec("wet_streak", "int32"),))


# ---------------------------------------------------------------------------
# several realizations
# ---------------------------------------------------------------------------

def test_multi_realization_fresh_streak(tmp_path, monkeypatch):
    """Two realizations through ``run_tracking`` with ``resuspension:
    auto``: each starts its streak from zeros (1.3.0 behaviour), so both
    see the same streaks.  Faulty start that turns this red: a streak not
    started from zeros."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    spy = _HookSpy(monkeypatch)
    beach = {"enabled": True, "criteria": ["depth"], "depth_min": 0.3,
             "use_eta": True, "resuspension": "auto", "min_wet_steps": 2}
    cfg = _yaml_case(tmp_path, eta=ETA_1 + [0.0] * 4, u=0.05,
                     seeds=[(1.45, 1.55), (2.55, 2.45)],
                     numerics={"beaching": beach},
                     time_={"n_steps": 8, "num_runs": 2, "run_interval": 0})
    run_tracking(load_config(str(cfg)), output_path=str(tmp_path / "out.nc"))
    by = {0: [], 1: []}
    for c in spy.calls:
        by[int(c["real"])].append(c)
    assert len(by[0]) == len(by[1]) == 8
    for real in (0, 1):
        assert np.all(by[real][0]["inp_copy"] == 0), real
    for c0, c1 in zip(by[0], by[1]):
        np.testing.assert_array_equal(c0["inp_copy"], c1["inp_copy"])
        np.testing.assert_array_equal(c0["out_copy"], c1["out_copy"])
    assert any(c["out_copy"].max() > 0 for c in by[1])


# ---------------------------------------------------------------------------
# shards and their merge
# ---------------------------------------------------------------------------

def _shard_slices(n, k):
    """``k`` contiguous shards of ``n`` particles (the slices of the global
    per-particle arrays each shard gets)."""
    step = n // k
    return [slice(i * step, (i + 1) * step) for i in range(k)]


def test_shards_with_properties(tmp_path):
    """Six particles with properties, stochastic stranding and
    resuspension, Zarr checkpoints, against two three-particle shards
    (``particle_offset`` 0 and 3, each given its slice of the per-particle
    values): every per-particle result equals the whole run, and
    ``utils/concat_trajectories.py`` merges the shard stores into a store
    equal to the whole run's outside ``restart_*``, without any
    ``restart_extra_*`` array.  Faulty shard set-up that turns this red: a
    shard given the property values of the global index range of another
    shard."""
    import sys
    import zarr
    from kelp.writers import load_restart
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
    from concat_trajectories import concat_trajectories
    mesh = _mesh(0.5)
    ds = _ds(mesh, [-0.9, 0.0, 0.0, -0.9, 0.0, 0.0, 0.0, 0.0], u=0.05)
    lon = np.array([1.45, 2.55, 3.05, 1.2, 2.2, 3.3])
    lat = np.array([1.55, 2.45, 1.2, 3.1, 0.9, 2.8])
    vals = _values(6)
    beach = _beach(criteria=["depth", "stochastic"], use_eta=True, t_beach=3600.0,
                   resuspension="stochastic", t_resuspend=3600.0, seed=5)
    whole_init = _init(lon, lat, reasons=True).replace(extras=vals)
    whole = _run(tmp_path / "whole.zarr", mesh, ds, whole_init, beach, n_steps=6,
                 properties=PROPS)
    shards = []
    for i, sl in enumerate(_shard_slices(6, 2)):
        init = _init(lon[sl], lat[sl], reasons=True).replace(
            extras={k: v[sl].copy() for k, v in vals.items()})
        shards.append(_run(tmp_path / f"shard{i}.zarr", mesh, ds, init, beach,
                           n_steps=6, particle_offset=sl.start, properties=PROPS))
    tw = _arrays(whole)
    st = tw["status"]
    assert (st == int(S.BEACHED)).any() and (st[:, 1:] == int(S.ALIVE)).any(), st
    rw = load_restart(str(whole))
    for sl, path in zip(_shard_slices(6, 2), shards):
        ts = _arrays(path)
        for k in tw:
            np.testing.assert_array_equal(tw[k][sl], ts[k], err_msg=k)
        rs = load_restart(str(path))
        np.testing.assert_array_equal(rw["wet_streak"][sl], rs["wet_streak"])
        assert _extras_equal(rs["state"].extras,
                             Extras({k: v[sl] for k, v in rw["state"].extras.items()}))
    merged = tmp_path / "merged.zarr"
    concat_trajectories(shards, merged)
    tm = _arrays(merged)
    for k in tw:
        np.testing.assert_array_equal(tw[k], tm[k], err_msg=k)
    g = zarr.open_group(str(merged), mode="r")
    assert not [k for k in g.array_keys() if k.startswith("restart_")]
    assert "restart_extra_tag" in zarr.open_group(str(shards[0]), mode="r")
